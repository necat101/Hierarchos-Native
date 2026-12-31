use std::{
    collections::{HashMap, HashSet, VecDeque},
    ffi::{CStr, CString, OsStr},
    hash::{BuildHasherDefault, Hasher},
    io::Cursor,
    ops::{Deref, DerefMut},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, Weak,
    },
    time::Instant,
};

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

use anyhow::{anyhow, bail, Context, Result};
use ash::{util::read_spv, vk, vk::Handle, Device, Entry, Instance};

#[cfg(target_os = "windows")]
use windows_sys::Win32::Foundation::CloseHandle;

include!(concat!(env!("OUT_DIR"), "/shader_debug_registry.rs"));

/// Observation hook for the shared completion lifecycle (queue submission
/// waits and resource retirement). Delivery is disabled by default: with no
/// observer enabled every wait pays one relaxed atomic load and nothing else.
/// The hook never changes wait, completion, retirement or error behavior.
/// All timestamps are `std::time::Instant` in the native monotonic domain.
#[derive(Clone, Copy, Debug)]
pub struct CompletionWaitEvent {
    /// Actual wait route: `"timeline"`, `"deferred"` or `"fence"`.
    pub route: &'static str,
    /// `"wait"` for an explicit completion wait, `"drop"` for the owned
    /// resource teardown wait of an uncompleted fence batch.
    pub context: &'static str,
    /// Timeline completion value (timeline/deferred routes) or raw fence
    /// handle (fence route).
    pub submission: u64,
    /// Raw timeline semaphore handle (timeline/deferred routes), 0 for fence.
    pub semaphore: u64,
    pub started: Instant,
    pub finished: Instant,
    pub ok: bool,
}

/// Resource-retirement pass observed by the shared lifecycle.
#[derive(Clone, Copy, Debug)]
pub struct CompletionRetireEvent {
    /// `"timeline_reap"` for arena reaping, `"fence"` for fence teardown.
    pub route: &'static str,
    pub items: usize,
    pub started: Instant,
    pub finished: Instant,
}

#[derive(Clone, Copy, Debug)]
pub enum CompletionLifecycleEvent {
    Wait(CompletionWaitEvent),
    Retire(CompletionRetireEvent),
}

static COMPLETION_OBSERVER: std::sync::OnceLock<fn(CompletionLifecycleEvent)> =
    std::sync::OnceLock::new();
static COMPLETION_OBSERVER_ENABLED: AtomicBool = AtomicBool::new(false);

/// Register the single completion-lifecycle observer (first registration wins).
pub fn set_completion_lifecycle_observer(observer: fn(CompletionLifecycleEvent)) {
    let _ = COMPLETION_OBSERVER.set(observer);
}

/// Enable or disable observer delivery. Disabled by default; production code
/// never enables it.
pub fn set_completion_lifecycle_observer_enabled(enabled: bool) {
    COMPLETION_OBSERVER_ENABLED.store(enabled, Ordering::Release);
}

/// Whether observer delivery is enabled.
pub fn completion_lifecycle_observer_enabled() -> bool {
    COMPLETION_OBSERVER_ENABLED.load(Ordering::Acquire)
}

#[inline]
fn observe_completion_lifecycle(event: CompletionLifecycleEvent) {
    if COMPLETION_OBSERVER_ENABLED.load(Ordering::Relaxed) {
        if let Some(observer) = COMPLETION_OBSERVER.get() {
            observer(event);
        }
    }
}

#[inline]
fn emit_completion_wait(
    route: &'static str,
    context: &'static str,
    submission: u64,
    semaphore: u64,
    started: Instant,
    finished: Instant,
    ok: bool,
) {
    observe_completion_lifecycle(CompletionLifecycleEvent::Wait(CompletionWaitEvent {
        route,
        context,
        submission,
        semaphore,
        started,
        finished,
        ok,
    }));
}

#[inline]
fn emit_completion_retire(
    route: &'static str,
    items: usize,
    started: Instant,
    finished: Instant,
) {
    observe_completion_lifecycle(CompletionLifecycleEvent::Retire(CompletionRetireEvent {
        route,
        items,
        started,
        finished,
    }));
}

/// Set to print where a session was still recording when something asked the
/// host to observe its results.
const SESSION_TRACE_ENV: &str = "HIERARCHOS_VULKAN_SESSION_TRACE";
/// `=0` disables layer recording, so one binary can measure both arms of the
/// submission-granularity change.
const SESSION_ENABLE_ENV: &str = "HIERARCHOS_VULKAN_LAYER_SESSION";

#[path = "spirv_access.rs"]
mod spirv_access;

struct DeviceInner {
    _entry: Entry,
    instance: Instance,
    physical_device: vk::PhysicalDevice,
    device: Device,
    timeline_semaphore_ext: Option<ash::khr::timeline_semaphore::Device>,
    queues: Vec<vk::Queue>,
    queue_locks: Vec<Mutex<()>>,
    queue_family_index: u32,
    command_pool: vk::CommandPool,
    command_pool_lock: Mutex<()>,
    host_memory_map_lock: Mutex<()>,
    command_buffer_ring: Mutex<CommandBufferRing>,
    /// Timeline completion points of watchdog slices submitted asynchronously
    /// on the deferred-wait pipeline whose host wait has not happened yet.
    /// Every non-pipeline submission drains this list first, so no later
    /// command buffer depends on cross-batch hazard tracking for memory an
    /// in-flight slice produced. Bounded by `DEFERRED_PIPELINE_DEPTH`.
    deferred_pipeline_submissions: Mutex<VecDeque<SubmissionTimelinePoint>>,
    submission_resource_arena: Mutex<TimelineSubmissionResourceArena>,
    /// Timeline completion points registered for every buffer bound by a
    /// submission, recyclable or not. The last host view takes them on Drop
    /// and retires the raw allocation behind those points instead of
    /// destroying it while the GPU may still read it.
    buffer_timeline_uses: Mutex<HashMap<u64, Vec<SubmissionTimelinePoint>>>,
    scratch_lease_timeline_uses: Mutex<HashMap<u64, Vec<SubmissionTimelinePoint>>>,
    scratch_buffer_arena: Mutex<ScratchBufferArena>,
    submission_timelines: Vec<Mutex<Option<QueueSubmissionTimeline>>>,
    submission_timeline_next_values: Vec<AtomicU64>,
    submission_timeline_enabled: bool,
    scheduler_kernel_timestamp_collection_enabled: AtomicBool,
    /// The widest slice-point measurement any batch on this device has taken, so
    /// a bound learned while a training graph is warming up is not re-learned by
    /// every batch after it. Monotone by construction: only
    /// `watchdog_slice_budget_after_retirement` writes it and that bound only
    /// ever widens, inside the device class's window.
    watchdog_slice_dispatch_budget_hint: AtomicUsize,
    /// Stable scheduling policy resolved once at device creation. Every
    /// command batch on this device clones it instead of re-reading the
    /// environment.
    watchdog_submission_policy: WatchdogSubmissionPolicy,
    /// High-water count of deferred pipeline slice completions awaiting their
    /// host wait.
    deferred_pipeline_peak: AtomicUsize,
    kernel_timestamp_profile_samples: AtomicU64,
    kernel_timestamp_profile_dispatches: AtomicU64,
    kernel_timestamp_profile_gpu_ns_total: AtomicU64,
    /// Every queue submission this logical device has issued. A profile harness
    /// reads it around a phase to attribute submissions without depending on
    /// the interleaving of a trace, which is the number the layer session is
    /// meant to move.
    submissions: AtomicU64,
    /// Queue submissions completed through the timeline route and through the
    /// genuine fence-backed synchronous route. Qualification reports these to
    /// prove which route actually ran.
    timeline_completion_submissions: AtomicU64,
    fence_completion_submissions: AtomicU64,
    /// Actual host wait calls on each completion route and successful deferred
    /// pipeline slice completions. Qualification reports these to prove which
    /// route executed and how many waits it performed.
    timeline_wait_calls: AtomicU64,
    fence_wait_calls: AtomicU64,
    deferred_wait_completions: AtomicU64,
    /// Test-only per-device route control. It never changes the detected
    /// hardware capability; it only makes submissions on this device decline
    /// the timeline completion route and use the genuine fence-backed
    /// synchronous fallback. Diagnostic builds select the route through
    /// `HIERARCHOS_VULKAN_COMPLETION_MODE`; production builds have no override.
    #[cfg(test)]
    force_fence_completion: AtomicBool,
    /// Per-device one-shot diagnostic fault slot. Only compiled in test builds
    /// and explicit `diagnostics` builds; production builds contain no fault
    /// admission and no injected error path.
    #[cfg(any(test, feature = "diagnostics"))]
    submission_fault: Mutex<Option<submission_faults::SubmissionFault>>,
    layout_interner: Mutex<LayoutInterner>,
    memory_allocator: Mutex<MemorySuballocator>,
    /// Reusable staging-buffer pool bounds parsed once when this device was
    /// created. `0` disables retention; see [`reusable_buffer_pool_limits`].
    reusable_buffer_pool_max_entries: usize,
    reusable_buffer_pool_max_bytes: usize,
    physical_device_index: usize,
    name: String,
    device_group_physical_device_count: u32,
    device_group_mask: u32,
    device_group_timeline_semaphore_enabled: bool,
    opaque_external_transport_enabled: bool,
    required_subgroup_size: Option<u32>,
    mixed_precision_capabilities: VulkanMixedPrecisionCapabilities,
    wmma_capabilities: crate::wmma::VulkanWmmaCapabilities,
    /// Buffers zeroed on the host but not yet cleared on the device. See
    /// [`GpuBuffer::zeros_f32`]: clearing is folded into the next command buffer
    /// that binds the buffer, so a fresh intermediate no longer costs a queue
    /// submission and a fence wait of its own. Every path that reads a buffer
    /// back or overwrites it flushes or cancels its clear first.
    pending_clears: Mutex<PendingClears>,
    pending_clear_count: AtomicUsize,
    device_lost: AtomicBool,
    /// Checks-only simulated terminal device state. Kept separate from the
    /// genuine `VK_ERROR_DEVICE_LOST` flag: a simulation refuses new
    /// submissions but the live GPU still owns and finishes work that was
    /// already in flight, so teardown never frees resources the GPU may use.
    #[cfg(any(test, feature = "diagnostics"))]
    simulated_device_lost: AtomicBool,
}

/// Bound the weak-entry metadata independently of how often graphs drain. The
/// normal T5 graph has hundreds of live entries and hundreds of drains per step;
/// scanning all of them on every bind is what this threshold avoids.
const PENDING_CLEAR_PRUNE_THRESHOLD: usize = 4096;

/// One `vkCmdFillBuffer(0)` owed to a buffer before anyone reads it.
///
/// The entry holds a weak allocation, not a strong `GpuBuffer`. A strong view
/// here would form a reference cycle with the device: `DeviceInner` owns the
/// pending-clear list, the clear owns the allocation, and the allocation owns
/// an `Arc<DeviceInner>`. Every zeroed intermediate dropped without being bound
/// would then pin a whole logical Vulkan device. The weak entry lets an
/// unreachable fill disappear with its last user instead.
struct PendingClear {
    allocation: Weak<GpuBufferAllocation>,
    size_bytes: usize,
    /// The thread that allocated the buffer. Only that thread's command buffers
    /// may consume the fill: another thread's batch could otherwise record the
    /// zero after the owner's writes and erase them.
    owner: std::thread::ThreadId,
}

#[derive(Default)]
struct PendingClears {
    /// Keyed by allocation address. A zeroed buffer has exactly one deferred
    /// fill, so a drain only has to probe the allocations its command buffer
    /// actually binds instead of walking every live entry in the device.
    entries: HashMap<usize, PendingClear>,
    enqueued: u64,
    scans: u64,
    scanned_entries: u64,
    pruned: u64,
    recorded: u64,
    max_entries: u64,
}

impl PendingClears {
    fn prune_unreachable(&mut self) -> u64 {
        let before = self.entries.len();
        self.entries
            .retain(|_, clear| clear.allocation.strong_count() > 0);
        let pruned = u64::try_from(before.saturating_sub(self.entries.len())).unwrap_or(u64::MAX);
        self.pruned = self.pruned.saturating_add(pruned);
        pruned
    }
}

/// Diagnostics-only, drop-owner final teardown observation. Compiled only with
/// the explicit `diagnostics` capability; production natives contain none of
/// this code. The owner of the last strong reference records the counters it
/// still holds when the device dies and the state left after its own release
/// pass, so post-release cleanup is measured by the real owner instead of by a
/// strong handle kept alive for observation.
#[cfg(feature = "diagnostics")]
mod teardown_diagnostics {
    use super::*;

    #[derive(Clone, Debug, Default)]
    pub struct VulkanDevicePreDropSnapshot {
        pub inner_pointer: usize,
        pub strong_count: usize,
        pub in_flight_submissions: usize,
        pub in_flight_buffer_allocations: usize,
        pub in_flight_bound_buffer_allocations: usize,
        pub in_flight_scratch_leases: usize,
        pub reusable_descriptor_pool_count: usize,
        pub reusable_buffer_count: usize,
        pub reusable_buffer_bytes: usize,
        pub scratch_slab_count: usize,
        pub scratch_slab_capacity_bytes: usize,
        pub scratch_live_leases: usize,
        pub live_buffer_count: usize,
        pub live_buffer_bytes: usize,
        pub peak_live_buffer_bytes: usize,
        pub reserved_bytes: usize,
        pub driver_allocation_count: usize,
        pub buffer_allocations_total: u64,
        pub buffer_frees_total: u64,
        pub pending_clear_entries: usize,
        pub deferred_pipeline_points: usize,
        pub timeline_semaphores: usize,
        pub pipeline_layouts: usize,
        pub descriptor_set_layouts: usize,
    }

    #[derive(Clone, Debug, Default)]
    pub struct VulkanDeviceTeardownRecord {
        pub sequence: u64,
        pub inner_pointer: usize,
        pub wait_idle: &'static str,
        pub in_flight_submissions_at_drop: usize,
        pub in_flight_buffer_allocations_at_drop: usize,
        pub in_flight_bound_buffer_allocations_at_drop: usize,
        pub in_flight_scratch_leases_at_drop: usize,
        pub reusable_descriptor_pools_at_drop: usize,
        pub reusable_buffer_allocations_at_drop: usize,
        pub reusable_buffer_retained_bytes_at_drop: usize,
        pub scratch_slabs_at_drop: usize,
        pub scratch_slab_capacity_bytes_at_drop: usize,
        pub deferred_points_at_drop: usize,
        pub timeline_semaphores_at_drop: usize,
        pub pipeline_layouts_at_drop: usize,
        pub descriptor_set_layouts_at_drop: usize,
        pub pending_clears_at_drop: usize,
        pub live_buffer_count_at_drop: usize,
        pub live_buffer_bytes_at_drop: usize,
        pub reserved_bytes_at_drop: usize,
        pub driver_allocation_count_at_drop: usize,
        pub buffer_allocations_total: u64,
        pub buffer_frees_total_at_drop: u64,
        pub device_lost: bool,
        pub in_flight_submissions_after_cleanup: usize,
        pub in_flight_buffer_allocations_after_cleanup: usize,
        pub in_flight_bound_buffer_allocations_after_cleanup: usize,
        pub in_flight_scratch_leases_after_cleanup: usize,
        pub reusable_descriptor_pools_after_cleanup: usize,
        pub reusable_buffer_allocations_after_cleanup: usize,
        pub reusable_buffer_retained_bytes_after_cleanup: usize,
        pub scratch_slabs_after_cleanup: usize,
        pub scratch_slab_capacity_bytes_after_cleanup: usize,
        pub deferred_points_after_cleanup: usize,
        pub timeline_semaphores_after_cleanup: usize,
        pub pipeline_layouts_after_cleanup: usize,
        pub descriptor_set_layouts_after_cleanup: usize,
        pub pending_clears_after_cleanup: usize,
        pub live_buffer_count_after_cleanup: usize,
        pub live_buffer_bytes_after_cleanup: usize,
        pub reserved_bytes_after_cleanup: usize,
        pub driver_allocation_count_after_cleanup: usize,
        pub buffer_frees_total_after_cleanup: u64,
        pub device_destroyed: bool,
        pub instance_destroyed: bool,
    }

    #[derive(Clone)]
    pub struct VulkanDeviceWeakObservation(Weak<DeviceInner>);

    impl VulkanDeviceWeakObservation {
        pub(super) fn new(inner: &Arc<DeviceInner>) -> Self {
            Self(Arc::downgrade(inner))
        }

        pub fn is_alive(&self) -> bool {
            self.0.strong_count() > 0
        }

        pub fn strong_count(&self) -> usize {
            self.0.strong_count()
        }

        pub fn inner_pointer(&self) -> usize {
            Weak::as_ptr(&self.0) as usize
        }
    }

    static TEARDOWN_SEQUENCE: AtomicU64 = AtomicU64::new(0);
    static TEARDOWN_LOG: Mutex<Vec<VulkanDeviceTeardownRecord>> = Mutex::new(Vec::new());
    const TEARDOWN_LOG_CAPACITY: usize = 64;

    pub(super) fn record(record: VulkanDeviceTeardownRecord) {
        if let Ok(mut log) = TEARDOWN_LOG.lock() {
            if log.len() >= TEARDOWN_LOG_CAPACITY {
                log.remove(0);
            }
            log.push(record);
        }
    }

    pub fn teardown_log() -> Vec<VulkanDeviceTeardownRecord> {
        TEARDOWN_LOG
            .lock()
            .map(|log| log.clone())
            .unwrap_or_default()
    }

    pub fn teardown_count() -> u64 {
        TEARDOWN_SEQUENCE.load(Ordering::SeqCst)
    }

    pub(super) fn next_sequence() -> u64 {
        TEARDOWN_SEQUENCE.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub(super) fn capture_at_drop(inner: &DeviceInner, wait_idle: &'static str) -> VulkanDeviceTeardownRecord {
        let arena = inner
            .submission_resource_arena
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = inner
            .scratch_buffer_arena
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let allocator = inner
            .memory_allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pending_clears = inner
            .pending_clears
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let deferred = inner
            .deferred_pipeline_submissions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let interner = inner
            .layout_interner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let timelines = inner
            .submission_timelines
            .iter()
            .filter(|slot| slot.lock().map(|s| s.is_some()).unwrap_or(false))
            .count();
        let scratch_capacity: usize = scratch.slabs.iter().map(|slab| slab.capacity_bytes).sum();
        VulkanDeviceTeardownRecord {
            inner_pointer: inner as *const DeviceInner as usize,
            wait_idle,
            in_flight_submissions_at_drop: arena.in_flight.len(),
            in_flight_buffer_allocations_at_drop: arena.in_flight_buffer_allocations.len(),
            in_flight_bound_buffer_allocations_at_drop: arena.in_flight_bound_buffer_allocations.len(),
            in_flight_scratch_leases_at_drop: arena.in_flight_scratch_leases.len(),
            reusable_descriptor_pools_at_drop: arena.reusable_descriptor_pools.len(),
            reusable_buffer_allocations_at_drop: arena.reusable_buffer_allocations.len(),
            reusable_buffer_retained_bytes_at_drop: arena.reusable_buffer_retained_bytes,
            scratch_slabs_at_drop: scratch.slabs.len(),
            scratch_slab_capacity_bytes_at_drop: scratch_capacity,
            deferred_points_at_drop: deferred.len(),
            timeline_semaphores_at_drop: timelines,
            pipeline_layouts_at_drop: interner.pipeline_layouts.len(),
            descriptor_set_layouts_at_drop: interner.descriptor_layouts.len(),
            pending_clears_at_drop: pending_clears.entries.len(),
            live_buffer_count_at_drop: allocator.live_buffer_count,
            live_buffer_bytes_at_drop: allocator.live_buffer_bytes,
            reserved_bytes_at_drop: allocator.reserved_bytes,
            driver_allocation_count_at_drop: allocator.blocks.len(),
            buffer_allocations_total: allocator.buffer_allocations,
            buffer_frees_total_at_drop: allocator.buffer_frees,
            device_lost: inner.device_lost.load(Ordering::Acquire),
            ..Default::default()
        }
    }

    pub(super) fn capture_after_cleanup(inner: &DeviceInner, record: &mut VulkanDeviceTeardownRecord) {
        let arena = inner
            .submission_resource_arena
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = inner
            .scratch_buffer_arena
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let allocator = inner
            .memory_allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pending_clears = inner
            .pending_clears
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let deferred = inner
            .deferred_pipeline_submissions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let interner = inner
            .layout_interner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let timelines = inner
            .submission_timelines
            .iter()
            .filter(|slot| slot.lock().map(|s| s.is_some()).unwrap_or(false))
            .count();
        let scratch_capacity: usize = scratch.slabs.iter().map(|slab| slab.capacity_bytes).sum();
        record.in_flight_submissions_after_cleanup = arena.in_flight.len();
        record.in_flight_buffer_allocations_after_cleanup = arena.in_flight_buffer_allocations.len();
        record.in_flight_bound_buffer_allocations_after_cleanup = arena.in_flight_bound_buffer_allocations.len();
        record.in_flight_scratch_leases_after_cleanup = arena.in_flight_scratch_leases.len();
        record.reusable_descriptor_pools_after_cleanup = arena.reusable_descriptor_pools.len();
        record.reusable_buffer_allocations_after_cleanup = arena.reusable_buffer_allocations.len();
        record.reusable_buffer_retained_bytes_after_cleanup = arena.reusable_buffer_retained_bytes;
        record.scratch_slabs_after_cleanup = scratch.slabs.len();
        record.scratch_slab_capacity_bytes_after_cleanup = scratch_capacity;
        record.deferred_points_after_cleanup = deferred.len();
        record.timeline_semaphores_after_cleanup = timelines;
        record.pipeline_layouts_after_cleanup = interner.pipeline_layouts.len();
        record.descriptor_set_layouts_after_cleanup = interner.descriptor_layouts.len();
        record.pending_clears_after_cleanup = pending_clears.entries.len();
        record.live_buffer_count_after_cleanup = allocator.live_buffer_count;
        record.live_buffer_bytes_after_cleanup = allocator.live_buffer_bytes;
        record.reserved_bytes_after_cleanup = allocator.reserved_bytes;
        record.driver_allocation_count_after_cleanup = allocator.blocks.len();
        record.buffer_frees_total_after_cleanup = allocator.buffer_frees;
    }

    pub(super) fn capture_device_snapshot(device: &VulkanDevice) -> Result<VulkanDevicePreDropSnapshot> {
        let memory = device.memory_stats()?;
        let arena = device.submission_arena_stats()?;
        let pending = device.pending_clear_stats()?;
        let inner = &device.inner;
        let (deferred_points, timeline_semaphores, pipeline_layouts, descriptor_set_layouts) = {
            let deferred = inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("Vulkan deferred pipeline list lock was poisoned"))?;
            let timelines = inner
                .submission_timelines
                .iter()
                .filter(|slot| slot.lock().map(|s| s.is_some()).unwrap_or(false))
                .count();
            let interner = inner
                .layout_interner
                .lock()
                .map_err(|_| anyhow!("Vulkan layout interner lock was poisoned"))?;
            (
                deferred.len(),
                timelines,
                interner.pipeline_layouts.len(),
                interner.descriptor_layouts.len(),
            )
        };
        Ok(VulkanDevicePreDropSnapshot {
            inner_pointer: Arc::as_ptr(inner) as usize,
            strong_count: Arc::strong_count(inner),
            in_flight_submissions: arena.in_flight_submissions,
            in_flight_buffer_allocations: arena.in_flight_buffer_allocations,
            in_flight_bound_buffer_allocations: arena.in_flight_bound_buffer_allocations,
            in_flight_scratch_leases: arena.in_flight_scratch_leases,
            reusable_descriptor_pool_count: arena.reusable_descriptor_pool_count,
            reusable_buffer_count: arena.reusable_buffer_count,
            reusable_buffer_bytes: arena.reusable_buffer_bytes,
            scratch_slab_count: arena.scratch_slab_count,
            scratch_slab_capacity_bytes: arena.scratch_slab_capacity_bytes,
            scratch_live_leases: arena.scratch_live_leases,
            live_buffer_count: memory.live_buffer_count,
            live_buffer_bytes: memory.live_buffer_bytes,
            peak_live_buffer_bytes: memory.peak_live_buffer_bytes,
            reserved_bytes: memory.reserved_bytes,
            driver_allocation_count: memory.driver_allocation_count,
            buffer_allocations_total: memory.buffer_allocations_total,
            buffer_frees_total: memory.buffer_frees_total,
            pending_clear_entries: pending.pending_entries,
            deferred_pipeline_points: deferred_points,
            timeline_semaphores,
            pipeline_layouts,
            descriptor_set_layouts,
        })
    }
}

#[cfg(feature = "diagnostics")]
pub use teardown_diagnostics::{
    teardown_count as diagnostic_device_teardown_count,
    teardown_log as diagnostic_device_teardowns, VulkanDevicePreDropSnapshot,
    VulkanDeviceTeardownRecord, VulkanDeviceWeakObservation,
};

#[cfg(feature = "diagnostics")]
impl VulkanDevice {
    /// Diagnostics-only weak ownership observation. It never keeps the device
    /// alive and reports the shared-owner count at query time.
    pub fn diagnostic_weak_observation(&self) -> VulkanDeviceWeakObservation {
        teardown_diagnostics::VulkanDeviceWeakObservation::new(&self.inner)
    }

    /// Diagnostics-only retained-resource snapshot of a live device. Taken
    /// before release so the drop-owner record can be compared with it.
    pub fn diagnostic_pre_drop_snapshot(&self) -> Result<VulkanDevicePreDropSnapshot> {
        teardown_diagnostics::capture_device_snapshot(self)
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        unsafe {
            // Once Vulkan has reported ERROR_DEVICE_LOST, do not enter another
            // unbounded driver wait during teardown. Several Linux amdgpu/RADV
            // failure paths otherwise spin in device_wait_idle() after the
            // scheduler has already killed the job.
            #[cfg(feature = "diagnostics")]
            let mut diagnostic_wait_idle = if self.device_lost.load(Ordering::Acquire) {
                "skipped_device_lost"
            } else {
                "ok"
            };
            if !self.device_lost.load(Ordering::Acquire) {
                if let Err(err) = self.device.device_wait_idle() {
                    #[cfg(feature = "diagnostics")]
                    {
                        diagnostic_wait_idle = "error";
                    }
                    if err == vk::Result::ERROR_DEVICE_LOST {
                        self.device_lost.store(true, Ordering::Release);
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            let mut diagnostic_record = teardown_diagnostics::capture_at_drop(self, diagnostic_wait_idle);
            let (
                pending_resources,
                pending_buffer_allocations,
                pending_bound_buffer_allocations,
                reusable_descriptor_pools,
                reusable_buffer_allocations,
            ) = self
                .submission_resource_arena
                .get_mut()
                .map(|arena| {
                    (
                        std::mem::take(&mut arena.in_flight),
                        std::mem::take(&mut arena.in_flight_buffer_allocations),
                        std::mem::take(&mut arena.in_flight_bound_buffer_allocations),
                        std::mem::take(&mut arena.reusable_descriptor_pools),
                        std::mem::take(&mut arena.reusable_buffer_allocations),
                    )
                })
                .unwrap_or_default();
            for mut retirement in pending_resources {
                if let Some(profile) = retirement.kernel_timestamp_profile.take() {
                    for chunk in profile.chunks {
                        self.device.destroy_query_pool(chunk.pool, None);
                    }
                    self.device.destroy_query_pool(profile.span_pool, None);
                }
                for chunk in retirement.descriptor_pools.drain(..) {
                    self.device.destroy_descriptor_pool(chunk.pool, None);
                }
                for allocation in retirement.local_upload_allocations.drain(..) {
                    self.release_detached_buffer_allocation(allocation);
                }
            }
            for retirement in pending_buffer_allocations {
                self.release_detached_buffer_allocation(retirement.allocation);
            }
            for retirement in pending_bound_buffer_allocations {
                self.release_detached_buffer_allocation(retirement.allocation);
            }
            for chunk in reusable_descriptor_pools {
                self.device.destroy_descriptor_pool(chunk.pool, None);
            }
            for allocation in reusable_buffer_allocations {
                self.release_detached_buffer_allocation(allocation);
            }
            // The device is idle (or already lost), and every in-flight arena
            // entry was taken above and released. Clear the deferred tracking
            // points before their timeline semaphores are destroyed: the
            // points own no resources of their own.
            if let Ok(deferred) = self.deferred_pipeline_submissions.get_mut() {
                deferred.clear();
            }
            for timeline in &mut self.submission_timelines {
                if let Ok(slot) = timeline.get_mut() {
                    if let Some(timeline) = slot.take() {
                        self.device.destroy_semaphore(timeline.semaphore, None);
                    }
                }
            }
            if let Ok(interner) = self.layout_interner.get_mut() {
                for pipeline_layout in interner.pipeline_layouts.values().copied() {
                    self.device.destroy_pipeline_layout(pipeline_layout, None);
                }
                for descriptor_layout in interner.descriptor_layouts.values().copied() {
                    self.device
                        .destroy_descriptor_set_layout(descriptor_layout, None);
                }
            }
            if let Ok(scratch) = self.scratch_buffer_arena.get_mut() {
                for slab in scratch.slabs.drain(..) {
                    self.device.destroy_buffer(slab.buffer, None);
                    if let Ok(allocator) = self.memory_allocator.get_mut() {
                        allocator.free(
                            &self.device,
                            slab.memory,
                            slab.memory_offset,
                            slab.allocation_span_bytes,
                            slab.capacity_bytes,
                        );
                    }
                }
            }
            if let Ok(allocator) = self.memory_allocator.get_mut() {
                allocator.release_all(&self.device);
            }
            #[cfg(feature = "diagnostics")]
            {
                teardown_diagnostics::capture_after_cleanup(self, &mut diagnostic_record);
            }
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            #[cfg(feature = "diagnostics")]
            {
                diagnostic_record.device_destroyed = true;
            }
            self.instance.destroy_instance(None);
            #[cfg(feature = "diagnostics")]
            {
                diagnostic_record.instance_destroyed = true;
                diagnostic_record.sequence = teardown_diagnostics::next_sequence();
                teardown_diagnostics::record(diagnostic_record);
            }
        }
    }
}

#[derive(Default)]
struct CommandBufferRing {
    reusable: VecDeque<vk::CommandBuffer>,
    allocated: u64,
    reused: u64,
    timeline_reaped: u64,
}

#[derive(Default)]
struct TimelineSubmissionResourceArena {
    in_flight: VecDeque<TimelineSubmissionRetirement>,
    in_flight_buffer_allocations: VecDeque<TimelineBufferRetirement>,
    in_flight_bound_buffer_allocations: VecDeque<TimelineBufferRetirement>,
    in_flight_scratch_leases: VecDeque<TimelineScratchLeaseRetirement>,
    reusable_descriptor_pools: Vec<DescriptorPoolArenaChunk>,
    reusable_buffer_allocations: VecDeque<DetachedGpuBufferAllocation>,
    /// Exact sum of `size_bytes` over `reusable_buffer_allocations`, updated on
    /// every push, eviction, recycle hit and trim.
    reusable_buffer_retained_bytes: usize,
    reusable_buffer_evictions: u64,
    reusable_buffer_trimmed: u64,
    buffer_allocation_reuse_misses: u64,
    timeline_reaped: u64,
    timeline_retirement_latency_ns_total: u64,
    timeline_retirement_latency_ns_max: u64,
    timeline_retirement_latency_samples: u64,
    buffer_timeline_reaped: u64,
    scratch_timeline_reaped: u64,
    descriptor_pool_allocated: u64,
    descriptor_pool_reused: u64,
    descriptor_pool_resets: u64,
    reusable_descriptor_pools_peak: usize,
    in_flight_submissions_peak: usize,
    in_flight_buffer_allocations_peak: usize,
    in_flight_bound_buffer_allocations_peak: usize,
    in_flight_scratch_leases_peak: usize,
    buffer_allocation_reused: u64,
}

struct TimelineSubmissionRetirement {
    #[cfg(target_os = "android")]
    android_dispatches: Vec<serde_json::Value>,
    command_buffer: vk::CommandBuffer,
    descriptor_pools: Vec<DescriptorPoolArenaChunk>,
    local_upload_allocations: Vec<DetachedGpuBufferAllocation>,
    kernel_timestamp_profile: Option<KernelTimestampProfile>,
    semaphore: vk::Semaphore,
    value: u64,
    submitted_at: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SubmissionTimelinePoint {
    semaphore: vk::Semaphore,
    value: u64,
}

struct TimelineBufferRetirement {
    allocation: DetachedGpuBufferAllocation,
    waits: Vec<SubmissionTimelinePoint>,
}

struct TimelineScratchLeaseRetirement {
    lease: ScratchLeaseToken,
    waits: Vec<SubmissionTimelinePoint>,
}

struct DetachedGpuBufferAllocation {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_offset: usize,
    allocation_span_bytes: usize,
    size_bytes: usize,
    memory_flags: vk::MemoryPropertyFlags,
    dedicated_memory: bool,
}

#[derive(Clone, Copy)]
struct QueueSubmissionTimeline {
    semaphore: vk::Semaphore,
}

#[derive(Clone, Copy)]
enum SubmissionCompletion {
    Fence(vk::Fence),
    Timeline {
        semaphore: vk::Semaphore,
        value: u64,
    },
}

/// Synchronization route attached to one recorded batch.
///
/// A batch without a [`DeferredPipelinePermit`] is a host-consumption boundary:
/// the one queue-submission choke point drains every deferred watchdog slice
/// before the batch can reach `vkQueueSubmit`. The permit is not `Clone` and is
/// issued only by [`DeviceInner::begin_deferred_pipeline_slice`], so a future
/// submission variant cannot skip the drain by setting a boolean flag.
enum SubmissionLifecycle {
    HostConsumption,
    DeferredPipeline(DeferredPipelinePermit),
}

/// One-shot capability to continue the deferred watchdog pipeline without
/// draining older slices. Only the device drain authority issues it.
pub(crate) struct DeferredPipelinePermit {
    _private: (),
}

/// Diagnostics-only queue-submission and completion-wait fault admission.
///
/// No production build compiles this module, so the production native has no
/// fault-injection entry point. Tests use the per-device slot; the Android
/// checks build arms one process-wide one-shot fault through a diagnostics op
/// and consumes it at the real submission boundary.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) mod submission_faults {
    use std::sync::Mutex;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum SubmissionFault {
        /// Synthetic failure before any submission is recorded.
        PreSubmit,
        /// Synthetic queue-submit failure with the driver call skipped.
        QueueSubmit,
        /// Synthetic error returned after a successful queue submission.
        PostSubmit,
        /// Synthetic failure of one deferred timeline wait; registration stays.
        DeferredWait,
        /// Synthetic failure of one fence wait; the batch retains its fence.
        FenceWait,
        /// Simulated terminal device-loss state (not a driver error).
        DeviceLost,
    }

    impl SubmissionFault {
        pub(crate) fn parse(name: &str) -> Option<Self> {
            match name.trim().to_ascii_lowercase().as_str() {
                "pre_submit" | "presubmit" => Some(Self::PreSubmit),
                "queue_submit" | "queuesubmit" => Some(Self::QueueSubmit),
                "post_submit" | "postsubmit" => Some(Self::PostSubmit),
                "deferred_wait" | "deferredwait" => Some(Self::DeferredWait),
                "fence_wait" | "fencewait" => Some(Self::FenceWait),
                "device_lost" | "devicelost" => Some(Self::DeviceLost),
                _ => None,
            }
        }

        pub(crate) fn label(self) -> &'static str {
            match self {
                Self::PreSubmit => "pre_submit",
                Self::QueueSubmit => "queue_submit",
                Self::PostSubmit => "post_submit",
                Self::DeferredWait => "deferred_wait",
                Self::FenceWait => "fence_wait",
                Self::DeviceLost => "device_lost",
            }
        }
    }

    static DIAGNOSTIC_ARMED: Mutex<Option<SubmissionFault>> = Mutex::new(None);

    pub(crate) fn arm_diagnostic(fault: Option<SubmissionFault>) {
        *DIAGNOSTIC_ARMED.lock().unwrap_or_else(|e| e.into_inner()) = fault;
    }

    pub(crate) fn take_diagnostic(fault: SubmissionFault) -> bool {
        let mut armed = DIAGNOSTIC_ARMED.lock().unwrap_or_else(|e| e.into_inner());
        if *armed == Some(fault) {
            *armed = None;
            true
        } else {
            false
        }
    }

    pub(crate) fn diagnostic_armed() -> Option<SubmissionFault> {
        *DIAGNOSTIC_ARMED.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Semaphore dependencies of one queue submission, grouped so every submit
/// variant reaches the single queue-submission choke point with the same typed
/// description.
struct SubmissionDependencies<'a> {
    raw_wait: Option<vk::Semaphore>,
    raw_signal: Option<vk::Semaphore>,
    submission_waits: &'a [SubmissionTimelineWait],
    device_group_waits: &'a [(&'a DeviceGroupSemaphore, u64)],
    device_group_signals: &'a [(&'a DeviceGroupSemaphore, u64)],
    error_context: &'static str,
}

impl DeviceInner {
    fn note_vulkan_error(&self, err: vk::Result) {
        if err == vk::Result::ERROR_DEVICE_LOST {
            self.device_lost.store(true, Ordering::Release);
        }
    }

    /// True after a genuine driver-reported device loss or a checks-only
    /// simulated terminal state. New submissions must be refused.
    fn terminal_device_unavailable(&self) -> bool {
        if self.device_lost.load(Ordering::Acquire) {
            return true;
        }
        #[cfg(any(test, feature = "diagnostics"))]
        {
            self.simulated_device_lost.load(Ordering::Acquire)
        }
        #[cfg(not(any(test, feature = "diagnostics")))]
        {
            false
        }
    }

    /// Arm one per-device diagnostic fault (test and diagnostics builds only).
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) fn arm_submission_fault(&self, fault: Option<submission_faults::SubmissionFault>) {
        *self.submission_fault.lock().unwrap_or_else(|e| e.into_inner()) = fault;
    }

    /// Consume one matching one-shot fault: the per-device slot first, then the
    /// checks-build process-wide admission slot.
    #[cfg(any(test, feature = "diagnostics"))]
    fn take_submission_fault(&self, fault: submission_faults::SubmissionFault) -> bool {
        {
            let mut slot = self.submission_fault.lock().unwrap_or_else(|e| e.into_inner());
            if *slot == Some(fault) {
                *slot = None;
                return true;
            }
        }
        submission_faults::take_diagnostic(fault)
    }

    fn with_command_pool_host_access<T>(&self, op: impl FnOnce() -> T) -> Result<T> {
        let _guard = self
            .command_pool_lock
            .lock()
            .map_err(|_| anyhow!("Vulkan command-pool host-access lock was poisoned"))?;
        Ok(op())
    }

    fn reap_completed_submission_resources(&self) -> Result<usize> {
        let retire_started = Instant::now();
        let result = self.reap_completed_submission_resources_inner();
        let retire_finished = Instant::now();
        if let Ok(items) = &result {
            emit_completion_retire("timeline_reap", *items, retire_started, retire_finished);
        }
        result
    }

    fn reap_completed_submission_resources_inner(&self) -> Result<usize> {
        let mut arena = self
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
        if arena.in_flight.is_empty()
            && arena.in_flight_buffer_allocations.is_empty()
            && arena.in_flight_bound_buffer_allocations.is_empty()
            && arena.in_flight_scratch_leases.is_empty()
        {
            return Ok(0);
        }

        let mut observed_timelines = HashMap::<u64, u64>::new();
        let mut still_in_flight = VecDeque::with_capacity(arena.in_flight.len());
        let mut completed = Vec::new();
        while let Some(retirement) = arena.in_flight.pop_front() {
            let semaphore_key = retirement.semaphore.as_raw();
            let observed = if let Some(observed) = observed_timelines.get(&semaphore_key) {
                *observed
            } else {
                let observed = self.submission_timeline_counter_value(retirement.semaphore)?;
                observed_timelines.insert(semaphore_key, observed);
                observed
            };
            if observed >= retirement.value {
                completed.push(retirement);
            } else {
                still_in_flight.push_back(retirement);
            }
        }
        arena.in_flight = still_in_flight;
        arena.timeline_reaped = arena.timeline_reaped.saturating_add(completed.len() as u64);
        let observed_at = Instant::now();
        for retirement in &completed {
            let latency_ns = u64::try_from(
                observed_at
                    .saturating_duration_since(retirement.submitted_at)
                    .as_nanos(),
            )
            .unwrap_or(u64::MAX);
            arena.timeline_retirement_latency_ns_total = arena
                .timeline_retirement_latency_ns_total
                .saturating_add(latency_ns);
            arena.timeline_retirement_latency_ns_max =
                arena.timeline_retirement_latency_ns_max.max(latency_ns);
            arena.timeline_retirement_latency_samples =
                arena.timeline_retirement_latency_samples.saturating_add(1);
        }

        let mut still_in_flight_buffers =
            VecDeque::with_capacity(arena.in_flight_buffer_allocations.len());
        let mut completed_buffers = Vec::new();
        while let Some(retirement) = arena.in_flight_buffer_allocations.pop_front() {
            let mut complete = true;
            for point in &retirement.waits {
                let semaphore_key = point.semaphore.as_raw();
                let observed = if let Some(observed) = observed_timelines.get(&semaphore_key) {
                    *observed
                } else {
                    let observed = self.submission_timeline_counter_value(point.semaphore)?;
                    observed_timelines.insert(semaphore_key, observed);
                    observed
                };
                if observed < point.value {
                    complete = false;
                    break;
                }
            }
            if complete {
                completed_buffers.push(retirement);
            } else {
                still_in_flight_buffers.push_back(retirement);
            }
        }
        arena.in_flight_buffer_allocations = still_in_flight_buffers;
        arena.buffer_timeline_reaped = arena
            .buffer_timeline_reaped
            .saturating_add(completed_buffers.len() as u64);

        let mut still_in_flight_bound_buffers =
            VecDeque::with_capacity(arena.in_flight_bound_buffer_allocations.len());
        let mut completed_bound_buffers = Vec::new();
        while let Some(retirement) = arena.in_flight_bound_buffer_allocations.pop_front() {
            let mut complete = true;
            for point in &retirement.waits {
                let semaphore_key = point.semaphore.as_raw();
                let observed = if let Some(observed) = observed_timelines.get(&semaphore_key) {
                    *observed
                } else {
                    let observed = self.submission_timeline_counter_value(point.semaphore)?;
                    observed_timelines.insert(semaphore_key, observed);
                    observed
                };
                if observed < point.value {
                    complete = false;
                    break;
                }
            }
            if complete {
                completed_bound_buffers.push(retirement);
            } else {
                still_in_flight_bound_buffers.push_back(retirement);
            }
        }
        arena.in_flight_bound_buffer_allocations = still_in_flight_bound_buffers;
        arena.buffer_timeline_reaped = arena
            .buffer_timeline_reaped
            .saturating_add(completed_bound_buffers.len() as u64);

        let mut still_in_flight_scratch =
            VecDeque::with_capacity(arena.in_flight_scratch_leases.len());
        let mut completed_scratch = Vec::new();
        while let Some(retirement) = arena.in_flight_scratch_leases.pop_front() {
            let mut complete = true;
            for point in &retirement.waits {
                let semaphore_key = point.semaphore.as_raw();
                let observed = if let Some(observed) = observed_timelines.get(&semaphore_key) {
                    *observed
                } else {
                    let observed = self.submission_timeline_counter_value(point.semaphore)?;
                    observed_timelines.insert(semaphore_key, observed);
                    observed
                };
                if observed < point.value {
                    complete = false;
                    break;
                }
            }
            if complete {
                completed_scratch.push(retirement);
            } else {
                still_in_flight_scratch.push_back(retirement);
            }
        }
        arena.in_flight_scratch_leases = still_in_flight_scratch;
        arena.scratch_timeline_reaped = arena
            .scratch_timeline_reaped
            .saturating_add(completed_scratch.len() as u64);
        drop(arena);

        let reaped = completed
            .len()
            .saturating_add(completed_buffers.len())
            .saturating_add(completed_bound_buffers.len())
            .saturating_add(completed_scratch.len());
        let mut first_error = None;
        for mut retirement in completed {
            #[cfg(target_os = "android")]
            android::completed(&mut retirement.android_dispatches);
            if let Some(profile) = retirement.kernel_timestamp_profile.take() {
                if let Err(err) = emit_kernel_timestamp_profile_for_inner(self, &profile) {
                    first_error.get_or_insert(err);
                }
                unsafe {
                    for chunk in profile.chunks {
                        self.device.destroy_query_pool(chunk.pool, None);
                    }
                    self.device.destroy_query_pool(profile.span_pool, None);
                }
            }
            for chunk in retirement.descriptor_pools.drain(..) {
                self.recycle_descriptor_pool_chunk(chunk);
            }
            for allocation in retirement.local_upload_allocations.drain(..) {
                self.recycle_detached_buffer_allocation(allocation);
            }
            if retirement.command_buffer != vk::CommandBuffer::null() {
                let mut ring = self
                    .command_buffer_ring
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                ring.reusable.push_back(retirement.command_buffer);
                ring.timeline_reaped = ring.timeline_reaped.saturating_add(1);
            }
        }
        for retirement in completed_buffers {
            self.recycle_detached_buffer_allocation(retirement.allocation);
        }
        for retirement in completed_bound_buffers {
            self.release_detached_buffer_allocation(retirement.allocation);
        }
        for retirement in completed_scratch {
            self.release_scratch_lease(retirement.lease);
        }
        if let Some(err) = first_error {
            return Err(err);
        }
        Ok(reaped)
    }

    fn recycle_descriptor_pool_chunk(&self, chunk: DescriptorPoolArenaChunk) {
        let mut arena = self
            .submission_resource_arena
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        arena.reusable_descriptor_pools.push(chunk);
        arena.reusable_descriptor_pools_peak = arena
            .reusable_descriptor_pools_peak
            .max(arena.reusable_descriptor_pools.len());
    }

    fn acquire_descriptor_pool_chunk(
        &self,
        required_descriptors: u32,
    ) -> Result<DescriptorPoolArenaChunk> {
        let recycled = {
            let mut arena = self
                .submission_resource_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
            let best = arena
                .reusable_descriptor_pools
                .iter()
                .enumerate()
                .filter(|(_, chunk)| chunk.storage_descriptor_capacity >= required_descriptors)
                .min_by_key(|(_, chunk)| chunk.storage_descriptor_capacity)
                .map(|(index, _)| index);
            best.map(|index| arena.reusable_descriptor_pools.swap_remove(index))
        };
        if let Some(mut chunk) = recycled {
            if let Err(err) = unsafe {
                self.device
                    .reset_descriptor_pool(chunk.pool, vk::DescriptorPoolResetFlags::empty())
            } {
                unsafe { self.device.destroy_descriptor_pool(chunk.pool, None) };
                return Err(anyhow!(
                    "resetting recycled Vulkan descriptor arena pool: {err:?}"
                ));
            }
            chunk.remaining_sets = DESCRIPTOR_ARENA_SETS_PER_POOL;
            chunk.remaining_storage_descriptors = chunk.storage_descriptor_capacity;
            let mut arena = self
                .submission_resource_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
            arena.descriptor_pool_reused = arena.descriptor_pool_reused.saturating_add(1);
            arena.descriptor_pool_resets = arena.descriptor_pool_resets.saturating_add(1);
            crate::profile::record_descriptor_pool(false);
            crate::profile::record_descriptor_pool_reset();
            return Ok(chunk);
        }

        let descriptor_capacity =
            DESCRIPTOR_ARENA_STORAGE_DESCRIPTORS_PER_POOL.max(required_descriptors);
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: descriptor_capacity,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(DESCRIPTOR_ARENA_SETS_PER_POOL)
            .pool_sizes(&pool_sizes);
        let pool = unsafe { self.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|err| anyhow!("creating Vulkan descriptor arena pool: {err:?}"))?;
        let mut arena = self
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
        arena.descriptor_pool_allocated = arena.descriptor_pool_allocated.saturating_add(1);
        crate::profile::record_descriptor_pool(true);
        Ok(DescriptorPoolArenaChunk {
            pool,
            remaining_sets: DESCRIPTOR_ARENA_SETS_PER_POOL,
            remaining_storage_descriptors: descriptor_capacity,
            storage_descriptor_capacity: descriptor_capacity,
        })
    }

    /// Retain one retired buffer allocation for reuse inside the configured
    /// bounds. The pool is a strict FIFO cache: an allocation that would push
    /// the pool past its entry or byte budget evicts the oldest retained
    /// allocations first, and an allocation larger than the whole budget is
    /// released instead of retained. Retained allocations were already reaped
    /// from every submission that referenced them, so eviction and trimming
    /// never touch GPU work in flight.
    fn recycle_detached_buffer_allocation(&self, allocation: DetachedGpuBufferAllocation) {
        let max_entries = self.reusable_buffer_pool_max_entries;
        let max_bytes = self.reusable_buffer_pool_max_bytes;
        if max_entries == 0 || max_bytes == 0 || allocation.size_bytes > max_bytes {
            let mut arena = self
                .submission_resource_arena
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            arena.reusable_buffer_evictions = arena.reusable_buffer_evictions.saturating_add(1);
            drop(arena);
            self.release_detached_buffer_allocation(allocation);
            return;
        }
        let mut evicted: Vec<DetachedGpuBufferAllocation> = Vec::new();
        {
            let mut arena = self
                .submission_resource_arena
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Strict FIFO over an exact retained-byte counter: evict the oldest
            // entries until this allocation fits both budgets. The allocation
            // itself is at most `max_bytes`, so the loop terminates with an
            // empty pool at worst.
            while arena.reusable_buffer_allocations.len() >= max_entries
                || arena
                    .reusable_buffer_retained_bytes
                    .saturating_add(allocation.size_bytes)
                    > max_bytes
            {
                let Some(oldest) = arena.reusable_buffer_allocations.pop_front() else {
                    break;
                };
                arena.reusable_buffer_retained_bytes = arena
                    .reusable_buffer_retained_bytes
                    .saturating_sub(oldest.size_bytes);
                arena.reusable_buffer_evictions = arena.reusable_buffer_evictions.saturating_add(1);
                evicted.push(oldest);
            }
            arena.reusable_buffer_retained_bytes = arena
                .reusable_buffer_retained_bytes
                .saturating_add(allocation.size_bytes);
            arena.reusable_buffer_allocations.push_back(allocation);
        }
        for allocation in evicted {
            self.release_detached_buffer_allocation(allocation);
        }
    }

    /// Release every pooled buffer allocation retained for reuse. Returns the
    /// number of allocations released. Retained allocations have already
    /// retired from the GPU timeline, so trimming is safe at any host
    /// boundary and never waits on GPU work.
    fn trim_reusable_buffer_pool_locked(&self) -> usize {
        let evicted: Vec<DetachedGpuBufferAllocation> = {
            let mut arena = self
                .submission_resource_arena
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let drained: Vec<DetachedGpuBufferAllocation> =
                std::mem::take(&mut arena.reusable_buffer_allocations)
                    .into_iter()
                    .collect();
            arena.reusable_buffer_retained_bytes = 0;
            arena.reusable_buffer_trimmed = arena
                .reusable_buffer_trimmed
                .saturating_add(drained.len() as u64);
            drained
        };
        let count = evicted.len();
        for allocation in evicted {
            self.release_detached_buffer_allocation(allocation);
        }
        count
    }

    fn register_buffer_timeline_use(
        &self,
        buffer: vk::Buffer,
        semaphore: vk::Semaphore,
        value: u64,
    ) {
        let mut uses = self
            .buffer_timeline_uses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let points = uses.entry(buffer.as_raw()).or_default();
        if let Some(point) = points.iter_mut().find(|point| point.semaphore == semaphore) {
            point.value = point.value.max(value);
        } else {
            points.push(SubmissionTimelinePoint { semaphore, value });
        }
    }

    fn take_buffer_timeline_uses(&self, buffer: vk::Buffer) -> Vec<SubmissionTimelinePoint> {
        self.buffer_timeline_uses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&buffer.as_raw())
            .unwrap_or_default()
    }

    /// Hold one detached buffer allocation whose last host view was released
    /// while the GPU may still reference it. The arena stores raw handles only,
    /// so it never owns a device reference back to `DeviceInner`.
    fn retire_bound_buffer_after_timelines(
        &self,
        allocation: DetachedGpuBufferAllocation,
        waits: Vec<SubmissionTimelinePoint>,
    ) {
        let mut arena = self
            .submission_resource_arena
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        arena
            .in_flight_bound_buffer_allocations
            .push_back(TimelineBufferRetirement { allocation, waits });
        arena.in_flight_bound_buffer_allocations_peak = arena
            .in_flight_bound_buffer_allocations_peak
            .max(arena.in_flight_bound_buffer_allocations.len());
    }

    fn retire_recyclable_buffer_after_timelines(
        &self,
        allocation: DetachedGpuBufferAllocation,
        waits: Vec<SubmissionTimelinePoint>,
    ) {
        if waits.is_empty() {
            self.recycle_detached_buffer_allocation(allocation);
            return;
        }
        let mut arena = self
            .submission_resource_arena
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        arena
            .in_flight_buffer_allocations
            .push_back(TimelineBufferRetirement { allocation, waits });
        arena.in_flight_buffer_allocations_peak = arena
            .in_flight_buffer_allocations_peak
            .max(arena.in_flight_buffer_allocations.len());
    }

    fn acquire_recycled_buffer_allocation(
        &self,
        required_size_bytes: usize,
        preferred_flags: vk::MemoryPropertyFlags,
        fallback_flags: vk::MemoryPropertyFlags,
    ) -> Result<Option<DetachedGpuBufferAllocation>> {
        let _ = self.reap_completed_submission_resources()?;
        let mut arena = self
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
        let choose = |required_flags: vk::MemoryPropertyFlags,
                      allocations: &VecDeque<DetachedGpuBufferAllocation>| {
            allocations
                .iter()
                .enumerate()
                .filter(|(_, allocation)| {
                    allocation.size_bytes >= required_size_bytes
                        && allocation.memory_flags.contains(required_flags)
                })
                .min_by_key(|(_, allocation)| allocation.size_bytes)
                .map(|(index, _)| index)
        };
        let index = choose(preferred_flags, &arena.reusable_buffer_allocations)
            .or_else(|| choose(fallback_flags, &arena.reusable_buffer_allocations));
        let Some(index) = index else {
            arena.buffer_allocation_reuse_misses =
                arena.buffer_allocation_reuse_misses.saturating_add(1);
            return Ok(None);
        };
        let Some(allocation) = arena.reusable_buffer_allocations.remove(index) else {
            return Ok(None);
        };
        arena.reusable_buffer_retained_bytes = arena
            .reusable_buffer_retained_bytes
            .saturating_sub(allocation.size_bytes);
        arena.buffer_allocation_reused = arena.buffer_allocation_reused.saturating_add(1);
        Ok(Some(allocation))
    }

    fn allocate_scratch_buffer(
        &self,
        device: &VulkanDevice,
        size_bytes: usize,
        class: ScratchMemoryClass,
        preferred_flags: vk::MemoryPropertyFlags,
        fallback_flags: vk::MemoryPropertyFlags,
    ) -> Result<GpuBuffer> {
        if size_bytes == 0 {
            bail!("Vulkan scratch lease size must be positive");
        }
        let _ = self.reap_completed_submission_resources()?;
        let limits = unsafe {
            self.instance
                .get_physical_device_properties(device.physical_device)
                .limits
        };
        let descriptor_alignment = usize::try_from(limits.min_storage_buffer_offset_alignment)
            .context("Vulkan storage-buffer offset alignment exceeds host usize range")?;
        let alignment = descriptor_alignment.max(SCRATCH_SLAB_MIN_ALIGNMENT);
        if !alignment.is_power_of_two() {
            bail!("Vulkan scratch alignment {alignment} is not a power of two");
        }

        let lease = {
            let mut arena = self
                .scratch_buffer_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan scratch-buffer arena lock was poisoned"))?;
            if let Some(lease) = arena.allocate_existing(class, size_bytes, alignment, true) {
                lease
            } else {
                let capacity = scratch_slab_bytes().max(
                    align_up(size_bytes, 1024 * 1024)
                        .context("Vulkan scratch slab size overflow")?,
                );
                let slab = {
                    let _phase = crate::profile::PhaseGuard::enter("scratch.allocate");
                    let slab = create_scratch_slab(
                        device,
                        class,
                        capacity,
                        preferred_flags,
                        fallback_flags,
                    )?;
                    crate::profile::record_scratch_slab();
                    slab
                };
                arena.push_slab(slab);
                arena
                    .allocate_existing(class, size_bytes, alignment, false)
                    .context("fresh Vulkan scratch slab cannot satisfy its first lease")?
            }
        };

        Ok(GpuBuffer {
            allocation: Arc::new(GpuBufferAllocation {
                inner: Arc::clone(&device.inner),
                device: device.clone(),
                buffer: lease.buffer,
                buffer_offset_bytes: lease.token.offset,
                memory: lease.memory,
                memory_offset: lease.memory_offset,
                allocation_span_bytes: lease.token.span_bytes,
                size_bytes,
                memory_flags: lease.memory_flags,
                dedicated_memory: false,
                recycle_on_drop: false,
                scratch_lease: Some(lease.token),
            }),
        })
    }

    fn register_scratch_lease_timeline_use(
        &self,
        lease_id: u64,
        semaphore: vk::Semaphore,
        value: u64,
    ) {
        let mut uses = self
            .scratch_lease_timeline_uses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let points = uses.entry(lease_id).or_default();
        if let Some(point) = points.iter_mut().find(|point| point.semaphore == semaphore) {
            point.value = point.value.max(value);
        } else {
            points.push(SubmissionTimelinePoint { semaphore, value });
        }
    }

    fn take_scratch_lease_timeline_uses(&self, lease_id: u64) -> Vec<SubmissionTimelinePoint> {
        self.scratch_lease_timeline_uses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&lease_id)
            .unwrap_or_default()
    }

    fn release_scratch_lease(&self, lease: ScratchLeaseToken) {
        self.scratch_buffer_arena
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .release(lease);
    }

    fn retire_scratch_lease_after_timelines(
        &self,
        lease: ScratchLeaseToken,
        waits: Vec<SubmissionTimelinePoint>,
    ) {
        if waits.is_empty() {
            self.release_scratch_lease(lease);
            return;
        }
        let mut arena = self
            .submission_resource_arena
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        arena
            .in_flight_scratch_leases
            .push_back(TimelineScratchLeaseRetirement { lease, waits });
        arena.in_flight_scratch_leases_peak = arena
            .in_flight_scratch_leases_peak
            .max(arena.in_flight_scratch_leases.len());
    }

    fn retire_submission_resources_on_timeline(
        &self,
        #[cfg(target_os = "android")]
        android_dispatches: Vec<serde_json::Value>,
        command_buffer: vk::CommandBuffer,
        descriptor_pools: Vec<DescriptorPoolArenaChunk>,
        local_upload_allocations: Vec<DetachedGpuBufferAllocation>,
        kernel_timestamp_profile: Option<KernelTimestampProfile>,
        semaphore: vk::Semaphore,
        value: u64,
    ) {
        // Registration happens after vkQueueSubmit succeeds. Recover a poisoned
        // bookkeeping mutex rather than risking early destruction of resources
        // referenced by the submitted command buffer.
        let mut arena = self
            .submission_resource_arena
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        arena.in_flight.push_back(TimelineSubmissionRetirement {
            #[cfg(target_os = "android")]
            android_dispatches,
            command_buffer,
            descriptor_pools,
            local_upload_allocations,
            kernel_timestamp_profile,
            semaphore,
            value,
            submitted_at: Instant::now(),
        });
        arena.in_flight_submissions_peak = arena
            .in_flight_submissions_peak
            .max(arena.in_flight.len());
    }

    fn acquire_compute_command_buffer(&self) -> Result<vk::CommandBuffer> {
        // Timeline submissions detach their raw command buffers into this
        // device-owned retirement ring immediately after queue submission. Reap
        // completed entries before allocating so steady-state async workloads
        // recycle buffers without waiting for higher-level submission owners to
        // be joined or dropped.
        let _ = self.reap_completed_submission_resources()?;
        let recycled = {
            let mut ring = self
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            ring.reusable.pop_front()
        };
        if let Some(command_buffer) = recycled {
            let reset_result = {
                let _command_pool_guard = self
                    .command_pool_lock
                    .lock()
                    .map_err(|_| anyhow!("Vulkan command-pool lock was poisoned"))?;
                unsafe {
                    self.device
                        .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())
                }
            };
            if let Err(err) = reset_result {
                if let Ok(_command_pool_guard) = self.command_pool_lock.lock() {
                    unsafe {
                        self.device
                            .free_command_buffers(self.command_pool, &[command_buffer]);
                    }
                }
                return Err(anyhow!(
                    "resetting recycled Vulkan compute command buffer: {err:?}"
                ));
            }
            let mut ring = self
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            ring.reused = ring.reused.saturating_add(1);
            crate::profile::record_command_buffer(false);
            return Ok(command_buffer);
        }

        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = {
            let _command_pool_guard = self
                .command_pool_lock
                .lock()
                .map_err(|_| anyhow!("Vulkan command-pool lock was poisoned"))?;
            unsafe { self.device.allocate_command_buffers(&allocate) }
                .map_err(|err| anyhow!("allocating Vulkan compute batch command buffer: {err:?}"))?
                [0]
        };
        let mut ring = self
            .command_buffer_ring
            .lock()
            .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
        ring.allocated = ring.allocated.saturating_add(1);
        crate::profile::record_command_buffer(true);
        Ok(command_buffer)
    }

    fn recycle_compute_command_buffer(&self, command_buffer: vk::CommandBuffer) {
        if command_buffer == vk::CommandBuffer::null() {
            return;
        }
        if let Ok(mut ring) = self.command_buffer_ring.lock() {
            ring.reusable.push_back(command_buffer);
        }
    }

    fn release_detached_buffer_allocation(&self, allocation: DetachedGpuBufferAllocation) {
        unsafe {
            self.device.destroy_buffer(allocation.buffer, None);
        }
        if allocation.dedicated_memory {
            unsafe { self.device.free_memory(allocation.memory, None) };
            if let Ok(mut allocator) = self.memory_allocator.lock() {
                allocator.note_dedicated_free(allocation.allocation_span_bytes);
            }
            return;
        }
        let mut allocator = self
            .memory_allocator
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        allocator.free(
            &self.device,
            allocation.memory,
            allocation.memory_offset,
            allocation.allocation_span_bytes,
            allocation.size_bytes,
        );
    }

    /// Reserve a monotonically increasing completion value for one queue. This
    /// is called while the queue's external-synchronization lock is held, so
    /// values are assigned in the exact order in which submissions reach the
    /// Vulkan queue.
    fn reserve_submission_timeline(
        &self,
        queue_index: usize,
    ) -> Result<Option<(vk::Semaphore, u64)>> {
        if !self.submission_timeline_enabled || self.fence_completion_route_selected() {
            return Ok(None);
        }
        self.timeline_semaphore_ext
            .as_ref()
            .context("Vulkan submission timeline was enabled without KHR dispatch support")?;
        let timeline_slot = self
            .submission_timelines
            .get(queue_index)
            .context("Vulkan submission timeline queue index is out of range")?;
        let mut timeline = timeline_slot
            .lock()
            .map_err(|_| anyhow!("Vulkan submission timeline lock was poisoned"))?;
        let semaphore = match *timeline {
            Some(timeline) => timeline.semaphore,
            None => {
                let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
                let semaphore = unsafe { self.device.create_semaphore(&create_info, None) }
                    .map_err(|err| {
                        anyhow!("creating Vulkan queue-completion timeline semaphore: {err:?}")
                    })?;
                crate::profile::record_synchronization();
                *timeline = Some(QueueSubmissionTimeline { semaphore });
                semaphore
            }
        };
        let next_values = self
            .submission_timeline_next_values
            .get(queue_index)
            .context("Vulkan submission timeline counter index is out of range")?;
        let previous = next_values
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| anyhow!("Vulkan queue-completion timeline value overflow"))?;
        let value = previous
            .checked_add(1)
            .context("Vulkan queue-completion timeline value overflow")?;
        Ok(Some((semaphore, value)))
    }

    fn submission_timeline_counter_value(&self, semaphore: vk::Semaphore) -> Result<u64> {
        let timeline = self
            .timeline_semaphore_ext
            .as_ref()
            .context("Vulkan submission timeline KHR dispatch is unavailable")?;
        unsafe { timeline.get_semaphore_counter_value(semaphore) }.map_err(|err| {
            self.note_vulkan_error(err);
            anyhow!("querying Vulkan compute-batch timeline status: {err:?}")
        })
    }

    fn wait_submission_timeline(&self, semaphore: vk::Semaphore, value: u64) -> Result<()> {
        let timeline = self
            .timeline_semaphore_ext
            .as_ref()
            .context("Vulkan submission timeline KHR dispatch is unavailable")?;
        let semaphores = [semaphore];
        let values = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        self.timeline_wait_calls.fetch_add(1, Ordering::Relaxed);
        unsafe { timeline.wait_semaphores(&wait_info, u64::MAX) }.map_err(|err| {
            self.note_vulkan_error(err);
            anyhow!("waiting for Vulkan compute-batch timeline: {err:?}")
        })
    }
}

#[derive(Clone)]
pub struct VulkanDevice {
    // Per-handle construction scope. Never modifies the shared device or other graphs.
    forward_only: bool,
    #[cfg(target_os = "android")]
    android_ordered: bool,
    #[cfg(target_os = "android")]
    android_vector: bool,
    /// Per-handle selection of the AVX2 matrix-oracle arithmetic contract.
    /// Only the projected-training job sets this: the C50 strict matrix
    /// reference manifest pins its CPU oracle to an AVX2 host, while the
    /// full-training and image oracles use the AVX-512 contract. It never
    /// modifies the shared device or another graph.
    #[cfg(target_os = "android")]
    android_avx2_oracle: bool,
    inner: Arc<DeviceInner>,
    physical_device: vk::PhysicalDevice,
    physical_device_index: usize,
    device_group_local_index: u32,
    device_mask: u32,
    queue_index: usize,
    name: Arc<str>,
    decision_name: Arc<str>,
}

/// Stable host-visible identity for one compute-capable Vulkan physical device.
/// `index` is the adapter's index in Vulkan's physical-device enumeration, so it
/// can be passed back to [`VulkanDevice::new_with_index`] without depending on
/// Hierarchos' default device-scoring policy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VulkanPhysicalDeviceInfo {
    pub index: usize,
    pub name: String,
    pub device_type: String,
    pub compute_queue_family_index: u32,
    pub device_uuid: String,
    pub driver_uuid: String,
    pub device_group: Option<VulkanDeviceGroupInfo>,
    pub external_buffer: VulkanExternalBufferCapabilities,
    pub external_semaphore: VulkanExternalSemaphoreCapabilities,
}

impl VulkanPhysicalDeviceInfo {
    /// True when both entries belong to the same multi-physical-device Vulkan
    /// group returned by one enumeration pass. This is the strongest portable
    /// candidate for a future host-free cross-adapter reduction path.
    pub fn device_group_transport_candidate_with(&self, peer: &Self) -> bool {
        match (self.device_group, peer.device_group) {
            (Some(lhs), Some(rhs)) => {
                lhs.group_index == rhs.group_index
                    && lhs.physical_device_count > 1
                    && rhs.physical_device_count > 1
                    && lhs.subset_allocation
                    && rhs.subset_allocation
            }
            _ => false,
        }
    }

    /// Opaque FD/Win32 external memory is only cross-instance compatible when
    /// both Vulkan device and driver UUIDs match. Keep that compatibility rule
    /// explicit so a pair of unrelated GPUs is never mislabeled as a direct
    /// external-memory transport candidate merely because each can export its
    /// own handles.
    pub fn opaque_external_memory_transport_candidate_with(&self, peer: &Self) -> bool {
        self.device_uuid == peer.device_uuid
            && self.driver_uuid == peer.driver_uuid
            && self.external_buffer.platform_bidirectional_candidate()
            && peer.external_buffer.platform_bidirectional_candidate()
    }

    /// A usable opaque external-memory data plane also needs cross-instance GPU
    /// synchronization. Keep the semaphore probe coupled to the memory probe so
    /// callers never advertise a direct route that would still require host
    /// polling or an implicit CPU serialization point.
    pub fn opaque_external_transport_candidate_with(&self, peer: &Self) -> bool {
        self.opaque_external_memory_transport_candidate_with(peer)
            && self.external_semaphore.platform_bidirectional_candidate()
            && peer.external_semaphore.platform_bidirectional_candidate()
    }

    /// Describe the reduction transport Hierarchos can use now and the strongest
    /// host-free Vulkan route worth probing next for this device pair. Candidate
    /// discovery never upgrades the active backend by itself: device-group and
    /// external-memory paths require a real allocation/import/synchronization
    /// probe before they are safe to select for gradient payloads.
    pub fn gradient_transport_plan_with(&self, peer: &Self) -> VulkanGradientTransportPlan {
        let direct_candidate = if self.device_group_transport_candidate_with(peer) {
            Some(VulkanGradientTransportBackend::DeviceGroup)
        } else if self.opaque_external_transport_candidate_with(peer) {
            Some(VulkanGradientTransportBackend::OpaqueExternalMemory)
        } else {
            None
        };
        VulkanGradientTransportPlan {
            active_backend: VulkanGradientTransportBackend::HostVisibleStagedV2Pipelined,
            direct_candidate,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VulkanGradientTransportBackend {
    HostVisibleStagedV2Pipelined,
    DeviceGroup,
    OpaqueExternalMemory,
    NetworkRdma,
    NetworkTcp,
}

impl VulkanGradientTransportBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::HostVisibleStagedV2Pipelined => "host-visible-staged-v2-pipelined",
            Self::DeviceGroup => "device-group",
            Self::OpaqueExternalMemory => "opaque-external-memory",
            Self::NetworkRdma => "network-rdma",
            Self::NetworkTcp => "network-tcp",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VulkanGradientTransportPlan {
    pub active_backend: VulkanGradientTransportBackend,
    pub direct_candidate: Option<VulkanGradientTransportBackend>,
}

/// Result of a live opaque external-memory/semaphore compatibility probe.
/// Success means a payload written by one logical device was imported by a
/// second logical device and read back only after the imported GPU semaphore
/// completed; capability bits alone are not enough to produce this result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VulkanOpaqueExternalTransportProbe {
    pub handle_name: &'static str,
    pub payload_bytes: usize,
    pub synchronized_roundtrip: bool,
}

/// Vulkan 1.1 physical-device-group membership. A shared group is a stronger
/// signal than two independent adapters exposing external-memory handles: it
/// permits a future single-logical-device, device-mask transport backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VulkanDeviceGroupInfo {
    pub group_index: usize,
    pub physical_device_count: usize,
    pub subset_allocation: bool,
}

/// Capability probe for the storage-buffer handle types relevant to an
/// inter-adapter gradient transport. These flags only establish candidacy;
/// Hierarchos must still perform a real export/import allocation probe before
/// selecting an external-memory backend for a device pair.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VulkanExternalBufferCapabilities {
    pub opaque_win32_extension_exposed: bool,
    pub opaque_win32_exportable: bool,
    pub opaque_win32_importable: bool,
    pub opaque_fd_extension_exposed: bool,
    pub opaque_fd_exportable: bool,
    pub opaque_fd_importable: bool,
}

impl VulkanExternalBufferCapabilities {
    pub fn platform_bidirectional_candidate(self) -> bool {
        #[cfg(target_os = "windows")]
        {
            return self.opaque_win32_extension_exposed
                && self.opaque_win32_exportable
                && self.opaque_win32_importable;
        }
        #[cfg(unix)]
        {
            return self.opaque_fd_extension_exposed
                && self.opaque_fd_exportable
                && self.opaque_fd_importable;
        }
        #[allow(unreachable_code)]
        false
    }

    pub fn platform_handle_name(self) -> Option<&'static str> {
        if !self.platform_bidirectional_candidate() {
            return None;
        }
        #[cfg(target_os = "windows")]
        {
            return Some("opaque-win32");
        }
        #[cfg(unix)]
        {
            return Some("opaque-fd");
        }
        #[allow(unreachable_code)]
        None
    }
}

/// Capability probe for the opaque external semaphore handle paired with an
/// external-memory transport. Like the buffer probe, this establishes
/// candidacy only; importing/exporting live handles is a separate backend step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VulkanExternalSemaphoreCapabilities {
    pub opaque_win32_extension_exposed: bool,
    pub opaque_win32_exportable: bool,
    pub opaque_win32_importable: bool,
    pub opaque_fd_extension_exposed: bool,
    pub opaque_fd_exportable: bool,
    pub opaque_fd_importable: bool,
}

impl VulkanExternalSemaphoreCapabilities {
    pub fn platform_bidirectional_candidate(self) -> bool {
        #[cfg(target_os = "windows")]
        {
            return self.opaque_win32_extension_exposed
                && self.opaque_win32_exportable
                && self.opaque_win32_importable;
        }
        #[cfg(unix)]
        {
            return self.opaque_fd_extension_exposed
                && self.opaque_fd_exportable
                && self.opaque_fd_importable;
        }
        #[allow(unreachable_code)]
        false
    }

    pub fn platform_handle_name(self) -> Option<&'static str> {
        if !self.platform_bidirectional_candidate() {
            return None;
        }
        #[cfg(target_os = "windows")]
        {
            return Some("opaque-win32");
        }
        #[cfg(unix)]
        {
            return Some("opaque-fd");
        }
        #[allow(unreachable_code)]
        None
    }
}

#[cfg(target_os = "windows")]
fn platform_external_memory_handle_type() -> vk::ExternalMemoryHandleTypeFlags {
    vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32
}

#[cfg(unix)]
fn platform_external_memory_handle_type() -> vk::ExternalMemoryHandleTypeFlags {
    vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
}

#[cfg(target_os = "windows")]
fn platform_external_semaphore_handle_type() -> vk::ExternalSemaphoreHandleTypeFlags {
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32
}

#[cfg(unix)]
fn platform_external_semaphore_handle_type() -> vk::ExternalSemaphoreHandleTypeFlags {
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD
}

#[cfg(target_os = "windows")]
fn platform_external_transport_handle_name() -> &'static str {
    "opaque-win32"
}

#[cfg(unix)]
fn platform_external_transport_handle_name() -> &'static str {
    "opaque-fd"
}

#[cfg(target_os = "windows")]
struct OwnedWin32Handle(vk::HANDLE);

#[cfg(target_os = "windows")]
impl OwnedWin32Handle {
    fn new(handle: vk::HANDLE) -> Result<Self> {
        if handle == 0 {
            bail!("Vulkan returned a null Win32 external handle");
        }
        Ok(Self(handle))
    }

    fn raw(&self) -> vk::HANDLE {
        self.0
    }
}

#[cfg(target_os = "windows")]
impl Drop for OwnedWin32Handle {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe {
                let _ = CloseHandle(self.0 as *mut core::ffi::c_void);
            }
            self.0 = 0;
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VulkanSubgroupCapabilities {
    pub subgroup_size: u32,
    pub compute_supported: bool,
    pub basic_supported: bool,
    pub arithmetic_supported: bool,
    pub shuffle_supported: bool,
    pub clustered_supported: bool,
}

/// Optional Vulkan features that can back the mixed-precision training path.
///
/// FP16 fields describe features that Hierarchos enabled on the logical
/// device. BF16 is intentionally exposure-only for now: the repository's
/// current `ash` bindings target Vulkan 1.3.281 and predate
/// `VK_KHR_shader_bfloat16`, so reporting the extension is useful for hardware
/// profiling without pretending the BF16 type feature has been queried or
/// enabled. Existing shaders, reductions, parameters, and optimizer slots stay
/// FP32 until a mixed-precision kernel explicitly opts into these capabilities.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VulkanMixedPrecisionCapabilities {
    pub storage_buffer_16_bit_access_enabled: bool,
    pub shader_float16_enabled: bool,
    pub shader_bfloat16_extension_exposed: bool,
}

impl VulkanMixedPrecisionCapabilities {
    pub fn native_fp16_storage_compute_ready(self) -> bool {
        self.storage_buffer_16_bit_access_enabled && self.shader_float16_enabled
    }
}

fn decision_device_name(name: &str, vendor: u32, device: u32, driver: u32) -> String {
    if vendor == 0x1002 {
        format!("{name} [pci={vendor:04x}:{device:04x};driver={driver:08x}]")
    } else {
        name.to_owned()
    }
}

impl VulkanDevice {
    #[cfg(target_os = "android")]
    pub fn with_android_ordered_inference(mut self) -> Result<Self> {
        android::admit(&self)?;
        self.android_ordered = true;
        Ok(self)
    }

    #[cfg(target_os = "android")]
    pub fn with_android_vector_math(mut self) -> Result<Self> {
        android::admit(&self)?;
        self.android_vector = true;
        Ok(self)
    }

    #[cfg(target_os = "android")]
    pub fn with_android_avx2_oracle(mut self) -> Result<Self> {
        android::admit(&self)?;
        self.android_avx2_oracle = true;
        Ok(self)
    }

    pub(crate) fn android_vector_math(&self) -> bool {
        #[cfg(target_os = "android")]
        return self.android_vector;
        #[cfg(not(target_os = "android"))]
        false
    }

    pub(crate) fn android_avx2_oracle(&self) -> bool {
        #[cfg(target_os = "android")]
        return self.android_avx2_oracle;
        #[cfg(not(target_os = "android"))]
        false
    }

    pub(crate) fn ordered_inference(&self) -> bool {
        #[cfg(target_os = "android")]
        return self.android_ordered && self.forward_only;
        #[cfg(not(target_os = "android"))]
        false
    }

    /// Return a handle to the same logical Vulkan device marked inference-only.
    ///
    /// Graph constructors and operators use this marker to omit gradient,
    /// optimizer-moment and training readback allocations that only a training
    /// graph can consume. The marker is carried by the handle, not the shared
    /// device state, so a training graph keeps its own training-capable handle.
    /// An inference-only handle must not be passed to a training entry point.
    pub fn into_forward_only(mut self) -> Self {
        self.forward_only = true;
        self
    }

    pub(crate) fn forward_only(&self) -> bool { self.forward_only }

    pub fn new() -> Result<Self> {
        Self::new_selected(None)
    }

    /// Create a logical device for an explicit cooperative-matrix policy.
    ///
    /// `off` behaves like [`Self::new`] except that it ignores
    /// `HIERARCHOS_WMMA_MODE`, so a harness can pin the policy regardless of the
    /// surrounding process environment.
    pub fn new_for_wmma(mode: crate::wmma::WmmaMode) -> Result<Self> {
        Self::new_selected_with_wmma(None, mode)
    }

    /// Open a device for a training graph that may execute WMMA.
    ///
    /// The cooperative-matrix extension, the Vulkan memory model and the
    /// half-precision storage features are requested only when `mode` asks for
    /// them, so an `Off` training run opens exactly the device it opened before
    /// this option existed.
    pub fn new_with_wmma(
        requested_physical_device_index: Option<usize>,
        mode: crate::wmma::WmmaMode,
    ) -> Result<Self> {
        Self::new_selected_with_wmma(requested_physical_device_index, mode)
    }

    /// Create a logical device on an explicitly addressed Vulkan physical
    /// device. This is the addressing primitive used by multi-device training:
    /// replicas can bind to deterministic adapters instead of all selecting the
    /// same highest-scored GPU through [`VulkanDevice::new`].
    pub fn new_with_index(physical_device_index: usize) -> Result<Self> {
        Self::new_selected(Some(physical_device_index))
    }

    /// Create one Vulkan 1.1 logical device spanning the physical-device group
    /// that contains every requested adapter, then return one execution view per
    /// requested adapter. Each view records a single-bit device mask while
    /// sharing the VkDevice, queue, command pool, layout cache, and allocator.
    ///
    /// This is intentionally separate from `new_with_index`: ordinary callers
    /// retain the mature one-physical-device path, while data-parallel training
    /// can opt into device-group semantics only after discovery proved that all
    /// requested adapters are members of the same Vulkan physical-device group.
    pub fn new_device_group_with_indices(physical_device_indices: &[usize]) -> Result<Vec<Self>> {
        if physical_device_indices.len() < 2 {
            bail!("Vulkan device-group creation requires at least two physical-device indices");
        }
        if physical_device_indices.len() > 32 {
            bail!("Vulkan device groups support at most 32 physical devices");
        }
        let unique = physical_device_indices
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        if unique.len() != physical_device_indices.len() {
            bail!("Vulkan device-group indices must be unique");
        }

        let entry = unsafe { Entry::load() }.context("loading the Vulkan loader")?;
        let app_name = CString::new("Hierarchos Vulkan Trainer")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(1)
            .engine_name(&app_name)
            .engine_version(1)
            .api_version(vk::API_VERSION_1_1);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|err| anyhow!("creating Vulkan instance: {err:?}"))?;

        let create_result = (|| -> Result<(Arc<DeviceInner>, Vec<(usize, vk::PhysicalDevice, u32, Arc<str>, Arc<str>)>)> {
            let devices = unsafe { instance.enumerate_physical_devices() }
                .map_err(|err| anyhow!("enumerating Vulkan devices for device-group creation: {err:?}"))?;
            let requested = physical_device_indices
                .iter()
                .map(|&index| {
                    devices
                        .get(index)
                        .copied()
                        .with_context(|| format!("Vulkan physical-device index {index} is out of range ({} devices)", devices.len()))
                        .map(|physical_device| (index, physical_device))
                })
                .collect::<Result<Vec<_>>>()?;

            let group_count = unsafe { instance.enumerate_physical_device_groups_len() }
                .map_err(|err| anyhow!("querying Vulkan physical-device-group count: {err:?}"))?;
            let mut groups = vec![vk::PhysicalDeviceGroupProperties::default(); group_count];
            unsafe { instance.enumerate_physical_device_groups(&mut groups) }
                .map_err(|err| anyhow!("enumerating Vulkan physical-device groups: {err:?}"))?;
            let group = groups
                .iter()
                .find(|group| {
                    let members = group.physical_devices_as_slice();
                    members.len() > 1
                        && requested
                            .iter()
                            .all(|(_, physical_device)| members.contains(physical_device))
                })
                .context("requested Vulkan adapters are not members of one multi-device physical-device group")?;
            if group.subset_allocation == vk::FALSE {
                bail!(
                    "selected Vulkan physical-device group does not support subsetAllocation; enabling one replica graph per device would replicate every model allocation across the entire group"
                );
            }
            let group_devices = group.physical_devices_as_slice().to_vec();
            if group_devices.len() > 32 {
                bail!("Vulkan physical-device group reports {} members; Hierarchos supports at most 32", group_devices.len());
            }
            let group_mask = if group_devices.len() == 32 {
                u32::MAX
            } else {
                (1u32 << group_devices.len()) - 1
            };

            let primary_physical_device = group_devices[0];
            let queue_families = unsafe {
                instance.get_physical_device_queue_family_properties(primary_physical_device)
            };
            let queue_family_index = queue_families
                .iter()
                .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .context("Vulkan device group exposes no compute queue family")? as u32;
            let mut common_queue_count = queue_families[queue_family_index as usize].queue_count;
            for &physical_device in &group_devices[1..] {
                let families = unsafe {
                    instance.get_physical_device_queue_family_properties(physical_device)
                };
                let family = families.get(queue_family_index as usize).with_context(|| {
                    format!("Vulkan device-group member lacks queue family {queue_family_index}")
                })?;
                if !family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    bail!("Vulkan device-group queue family {queue_family_index} is not compute-capable on every member");
                }
                common_queue_count = common_queue_count.min(family.queue_count);
            }
            let queue_lane_count = usize::try_from(common_queue_count)
                .context("Vulkan device-group queue count exceeds host usize range")?
                .min(requested.len())
                .max(1);

            let mut timeline_semaphore_enabled = true;
            for &physical_device in &group_devices {
                let extensions = unsafe {
                    instance.enumerate_device_extension_properties(physical_device)
                }
                .map_err(|err| {
                    anyhow!("enumerating Vulkan device-group member extensions: {err:?}")
                })?;
                let has_timeline_extension = extensions.iter().any(|extension| unsafe {
                    CStr::from_ptr(extension.extension_name.as_ptr())
                        == vk::KHR_TIMELINE_SEMAPHORE_NAME
                });
                if !has_timeline_extension {
                    timeline_semaphore_enabled = false;
                    break;
                }
                let mut timeline_features =
                    vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
                let mut features2 =
                    vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline_features);
                unsafe {
                    instance.get_physical_device_features2(physical_device, &mut features2)
                };
                if timeline_features.timeline_semaphore == vk::FALSE {
                    timeline_semaphore_enabled = false;
                    break;
                }
            }

            let priorities = vec![1.0f32; queue_lane_count];
            let queue_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities)];
            let enabled_extension_names = timeline_semaphore_enabled
                .then_some(vk::KHR_TIMELINE_SEMAPHORE_NAME.as_ptr())
                .into_iter()
                .collect::<Vec<_>>();
            let mut group_create_info =
                vk::DeviceGroupDeviceCreateInfo::default().physical_devices(&group_devices);
            let mut timeline_enable = vk::PhysicalDeviceTimelineSemaphoreFeatures::default()
                .timeline_semaphore(timeline_semaphore_enabled);
            let mut device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&enabled_extension_names);
            if timeline_semaphore_enabled {
                device_info = device_info.push_next(&mut timeline_enable);
            }
            device_info = device_info.push_next(&mut group_create_info);
            let device = unsafe { instance.create_device(primary_physical_device, &device_info, None) }
                .map_err(|err| anyhow!("creating multi-physical-device Vulkan logical device: {err:?}"))?;
            let timeline_semaphore_ext = timeline_semaphore_enabled
                .then(|| ash::khr::timeline_semaphore::Device::new(&instance, &device));
            let queues = (0..queue_lane_count)
                .map(|queue_index| unsafe {
                    device.get_device_queue(queue_family_index, queue_index as u32)
                })
                .collect::<Vec<_>>();
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
                Ok(pool) => pool,
                Err(err) => {
                    unsafe { device.destroy_device(None) };
                    return Err(anyhow!("creating Vulkan device-group command pool: {err:?}"));
                }
            };
            crate::profile::record_command_pool(true);

            let member_names = group_devices
                .iter()
                .map(|&physical_device| unsafe {
                    let properties = instance.get_physical_device_properties(physical_device);
                    CStr::from_ptr(properties.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                })
                .collect::<Vec<_>>();
            let primary_global_index = devices
                .iter()
                .position(|candidate| *candidate == primary_physical_device)
                .context("Vulkan device-group primary disappeared from physical-device enumeration")?;
            let logical_name = format!("device-group[{}]", member_names.join(" | "));
            let primary_properties =
                unsafe { instance.get_physical_device_properties(primary_physical_device) };
            let watchdog_submission_policy = WatchdogSubmissionPolicy::from_environment(
                WatchdogPlatform::current(),
                primary_properties.vendor_id,
                primary_properties.device_id,
                0,
            );
            let (reusable_buffer_pool_max_entries, reusable_buffer_pool_max_bytes) =
                reusable_buffer_pool_limits();
            let inner = Arc::new(DeviceInner {
                _entry: entry,
                instance: instance.clone(),
                physical_device: primary_physical_device,
                device,
                timeline_semaphore_ext,
                queues,
                queue_locks: (0..queue_lane_count).map(|_| Mutex::new(())).collect(),
                queue_family_index,
                command_pool,
                command_pool_lock: Mutex::new(()),
                host_memory_map_lock: Mutex::new(()),
                command_buffer_ring: Mutex::new(CommandBufferRing::default()),
                deferred_pipeline_submissions: Mutex::new(VecDeque::new()),
                submission_resource_arena: Mutex::new(TimelineSubmissionResourceArena::default()),
                buffer_timeline_uses: Mutex::new(HashMap::new()),
                scratch_lease_timeline_uses: Mutex::new(HashMap::new()),
                scratch_buffer_arena: Mutex::new(ScratchBufferArena::default()),
                submission_timelines: (0..queue_lane_count)
                    .map(|_| Mutex::new(None))
                    .collect(),
                submission_timeline_next_values: (0..queue_lane_count)
                    .map(|_| AtomicU64::new(0))
                    .collect(),
                submission_timeline_enabled: timeline_semaphore_enabled,
                scheduler_kernel_timestamp_collection_enabled: AtomicBool::new(false),
                watchdog_slice_dispatch_budget_hint: AtomicUsize::new(0),
                watchdog_submission_policy,
                deferred_pipeline_peak: AtomicUsize::new(0),
                pending_clears: Mutex::new(PendingClears::default()),
                pending_clear_count: AtomicUsize::new(0),
                kernel_timestamp_profile_samples: AtomicU64::new(0),
                kernel_timestamp_profile_dispatches: AtomicU64::new(0),
                kernel_timestamp_profile_gpu_ns_total: AtomicU64::new(0),
                submissions: AtomicU64::new(0),
                timeline_completion_submissions: AtomicU64::new(0),
                fence_completion_submissions: AtomicU64::new(0),
                timeline_wait_calls: AtomicU64::new(0),
                fence_wait_calls: AtomicU64::new(0),
                deferred_wait_completions: AtomicU64::new(0),
                #[cfg(test)]
                force_fence_completion: AtomicBool::new(false),
                #[cfg(any(test, feature = "diagnostics"))]
                submission_fault: Mutex::new(None),
                layout_interner: Mutex::new(LayoutInterner::default()),
                memory_allocator: Mutex::new(MemorySuballocator::default()),
                reusable_buffer_pool_max_entries,
                reusable_buffer_pool_max_bytes,
                physical_device_index: primary_global_index,
                name: logical_name,
                device_group_physical_device_count: group_devices.len() as u32,
                device_group_mask: group_mask,
                device_group_timeline_semaphore_enabled: timeline_semaphore_enabled,
                opaque_external_transport_enabled: false,
                required_subgroup_size: None,
                // A device group does not negotiate cooperative matrices: the
                // feature is per physical device, and every replica must satisfy
                // the contract on its own. Reporting `off` here makes an
                // explicit WMMA request fail at the per-device boundary instead
                // of implying that one member's matrix cores cover the group.
                wmma_capabilities: Default::default(),
                // Device-group enablement is correctness-first for this tranche.
                // Optional FP16 features remain disabled until we intersect the
                // feature/extension sets of every physical member explicitly.
                mixed_precision_capabilities: VulkanMixedPrecisionCapabilities::default(),
                device_lost: AtomicBool::new(false),
                #[cfg(any(test, feature = "diagnostics"))]
                simulated_device_lost: AtomicBool::new(false),
            });

            let views = requested
                .into_iter()
                .map(|(global_index, physical_device)| {
                    let local_index = group_devices
                        .iter()
                        .position(|candidate| *candidate == physical_device)
                        .context("requested Vulkan adapter disappeared from selected device group")? as u32;
                    let properties = unsafe { inner.instance.get_physical_device_properties(physical_device) };
                    let name: Arc<str> = Arc::from(unsafe {
                        CStr::from_ptr(properties.device_name.as_ptr())
                            .to_string_lossy()
                            .into_owned()
                    });
                    let decision_name = if properties.vendor_id == 0x1002 {
                        Arc::from(decision_device_name(&name, properties.vendor_id,
                            properties.device_id, properties.driver_version))
                    } else {
                        Arc::clone(&name)
                    };
                    Ok((global_index, physical_device, local_index, name, decision_name))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((inner, views))
        })();

        match create_result {
            Ok((inner, views)) => Ok(views
                .into_iter()
                .map(
                    |(physical_device_index, physical_device, local_index, name, decision_name)| {
                        Self {
                            inner: Arc::clone(&inner),
                            physical_device,
                            physical_device_index,
                            forward_only: false,
                            #[cfg(target_os = "android")]
                            android_ordered: false,
                            #[cfg(target_os = "android")]
                            android_vector: false,
                            #[cfg(target_os = "android")]
                            android_avx2_oracle: false,
                            device_group_local_index: local_index,
                            device_mask: 1u32 << local_index,
                            queue_index: (local_index as usize) % inner.queues.len(),
                            name,
                            decision_name,
                        }
                    },
                )
                .collect()),
            Err(err) => {
                unsafe { instance.destroy_instance(None) };
                Err(err)
            }
        }
    }

    /// Enumerate every Vulkan physical device that exposes a compute queue.
    /// The returned indices are physical-enumeration indices, not a rank after
    /// Hierarchos' discrete/integrated-GPU preference sorting.
    pub fn enumerate_compute_devices() -> Result<Vec<VulkanPhysicalDeviceInfo>> {
        let entry = unsafe { Entry::load() }.context("loading the Vulkan loader")?;
        let app_name = CString::new("Hierarchos Vulkan Trainer")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(1)
            .engine_name(&app_name)
            .engine_version(1)
            .api_version(vk::API_VERSION_1_1);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|err| anyhow!("creating Vulkan instance: {err:?}"))?;
        let result = unsafe { enumerate_compute_devices(&instance) };
        unsafe { instance.destroy_instance(None) };
        result
    }

    fn new_selected(requested_physical_device_index: Option<usize>) -> Result<Self> {
        let wmma_mode = crate::wmma::WmmaMode::from_env()?;
        Self::new_selected_with_wmma(requested_physical_device_index, wmma_mode)
    }

    fn new_selected_with_wmma(
        requested_physical_device_index: Option<usize>,
        wmma_mode: crate::wmma::WmmaMode,
    ) -> Result<Self> {
        let required_subgroup_size = match std::env::var_os(
            "HIERARCHOS_VULKAN_REQUIRED_SUBGROUP_SIZE",
        ) {
            Some(value) => {
                let value = value.to_string_lossy();
                let parsed = value.parse::<u32>().with_context(|| {
                    format!(
                        "HIERARCHOS_VULKAN_REQUIRED_SUBGROUP_SIZE must be a positive integer, got {value:?}"
                    )
                })?;
                if parsed == 0 || !parsed.is_power_of_two() {
                    bail!(
                        "HIERARCHOS_VULKAN_REQUIRED_SUBGROUP_SIZE must be a nonzero power of two, got {parsed}"
                    );
                }
                Some(parsed)
            }
            None => None,
        };

        let entry = unsafe { Entry::load() }.context("loading the Vulkan loader")?;
        let app_name = CString::new("Hierarchos Vulkan Trainer")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(1)
            .engine_name(&app_name)
            .engine_version(1)
            .api_version(vk::API_VERSION_1_1);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|err| anyhow!("creating Vulkan instance: {err:?}"))?;

        let selection =
            unsafe { select_physical_device(&instance, requested_physical_device_index) };
        let (physical_device_index, physical_device, queue_family_index, name) = match selection {
            Ok(value) => value,
            Err(err) => {
                unsafe { instance.destroy_instance(None) };
                return Err(err);
            }
        };

        let priorities = [1.0f32];
        let physical_properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let wmma_hardware_eligible = crate::device_policy::wmma_hardware_eligible(
            physical_properties.vendor_id, physical_properties.device_id);
        let probe_wmma = crate::device_policy::wmma_probe_requested(
            wmma_mode.requested(), physical_properties.vendor_id, physical_properties.device_id);
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];
        let extension_properties =
            match unsafe { instance.enumerate_device_extension_properties(physical_device) } {
                Ok(properties) => properties,
                Err(err) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(anyhow!("enumerating Vulkan device extensions: {err:?}"));
                }
            };
        let has_extension = |name: &CStr| {
            extension_properties.iter().any(|extension| unsafe {
                CStr::from_ptr(extension.extension_name.as_ptr()) == name
            })
        };
        let timeline_semaphore_extension_supported = has_extension(vk::KHR_TIMELINE_SEMAPHORE_NAME);
        let shader_float16_extension_supported = has_extension(vk::KHR_SHADER_FLOAT16_INT8_NAME);
        let cooperative_matrix_extension_exposed =
            has_extension(vk::KHR_COOPERATIVE_MATRIX_NAME);
        let subgroup_size_control_extension_exposed =
            has_extension(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME);
        let shader_bfloat16_extension_exposed =
            extension_properties.iter().any(|extension| unsafe {
                CStr::from_ptr(extension.extension_name.as_ptr()).to_bytes()
                    == b"VK_KHR_shader_bfloat16"
            });
        let external_buffer_capabilities = unsafe {
            external_buffer_capabilities(&instance, physical_device, &extension_properties)
        };
        let external_semaphore_capabilities = unsafe {
            external_semaphore_capabilities(&instance, physical_device, &extension_properties)
        };
        let opaque_external_transport_enabled = external_buffer_capabilities
            .platform_bidirectional_candidate()
            && external_semaphore_capabilities.platform_bidirectional_candidate();

        let mut storage16_support = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut shader_float16_support = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut timeline_semaphore_support = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut cooperative_matrix_support =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut memory_model_support = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut mixed_precision_features =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut storage16_support);
        if shader_float16_extension_supported {
            mixed_precision_features =
                mixed_precision_features.push_next(&mut shader_float16_support);
        }
        if timeline_semaphore_extension_supported {
            mixed_precision_features =
                mixed_precision_features.push_next(&mut timeline_semaphore_support);
        }
        // The cooperative-matrix feature is only queried when the driver exposes
        // the extension; chaining the struct for an absent extension is not a
        // valid query. The Vulkan memory model is a promoted Vulkan 1.2 feature,
        // so it is always queryable on this device's 1.4 implementation.
        if probe_wmma && cooperative_matrix_extension_exposed {
            mixed_precision_features =
                mixed_precision_features.push_next(&mut cooperative_matrix_support);
        }
        if probe_wmma {
            mixed_precision_features = mixed_precision_features.push_next(&mut memory_model_support);
        }
        unsafe {
            instance.get_physical_device_features2(physical_device, &mut mixed_precision_features)
        };
        let timeline_semaphore_enabled = timeline_semaphore_extension_supported
            && timeline_semaphore_support.timeline_semaphore != vk::FALSE;
        let storage_buffer_16_bit_access_enabled =
            storage16_support.storage_buffer16_bit_access != vk::FALSE;
        let shader_float16_enabled = shader_float16_extension_supported
            && shader_float16_support.shader_float16 != vk::FALSE;
        let mixed_precision_capabilities = VulkanMixedPrecisionCapabilities {
            storage_buffer_16_bit_access_enabled,
            shader_float16_enabled,
            shader_bfloat16_extension_exposed,
        };

        // --- Opt-in cooperative-matrix (RDNA3 WMMA) contract ---------------
        //
        // With `--wmma-mode off` (the default) nothing below enables an
        // extension or a feature, and no WMMA pipeline is ever created. An
        // explicit request this adapter cannot satisfy fails here with the
        // probed reason instead of silently running a fallback.
        let cooperative_matrix_feature_supported = cooperative_matrix_extension_exposed
            && cooperative_matrix_support.cooperative_matrix != vk::FALSE;
        let memory_model_supported = memory_model_support.vulkan_memory_model != vk::FALSE;
        let cooperative_matrix_tiles = if probe_wmma && cooperative_matrix_feature_supported {
            crate::wmma::probe_cooperative_matrix_tiles(&entry, &instance, physical_device)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let (wmma_mixed_tile, wmma_full_tile) =
            crate::wmma::select_tiles(&cooperative_matrix_tiles);
        let mut device_subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();
        let mut device_subgroup_query =
            vk::PhysicalDeviceProperties2::default().push_next(&mut device_subgroup_properties);
        if probe_wmma {
            unsafe {
                instance.get_physical_device_properties2(physical_device, &mut device_subgroup_query)
            };
        }
        let wmma_subgroup_supported = if probe_wmma && subgroup_size_control_extension_exposed {
            let mut control_features =
                vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
            let mut features_query =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut control_features);
            unsafe {
                instance.get_physical_device_features2(physical_device, &mut features_query)
            };
            let mut control_properties =
                vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut properties_query =
                vk::PhysicalDeviceProperties2::default().push_next(&mut control_properties);
            unsafe {
                instance.get_physical_device_properties2(physical_device, &mut properties_query)
            };
            control_features.subgroup_size_control != vk::FALSE
                && control_properties
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && crate::wmma::WMMA_SUBGROUP_SIZE >= control_properties.min_subgroup_size
                && crate::wmma::WMMA_SUBGROUP_SIZE <= control_properties.max_subgroup_size
        } else {
            false
        };
        let wmma_enabled = probe_wmma
            && cooperative_matrix_feature_supported
            && memory_model_supported
            && wmma_subgroup_supported
            && storage_buffer_16_bit_access_enabled
            && shader_float16_enabled;
        let wmma_capabilities = crate::wmma::VulkanWmmaCapabilities {
            rdna3_or_newer: wmma_hardware_eligible,
            probed: probe_wmma,
            extension_exposed: cooperative_matrix_extension_exposed,
            feature_supported: cooperative_matrix_feature_supported,
            memory_model_supported,
            subgroup_size_control_supported: wmma_subgroup_supported,
            storage_16bit: storage_buffer_16_bit_access_enabled,
            shader_float16: shader_float16_enabled,
            subgroup_size: device_subgroup_properties.subgroup_size,
            enabled: wmma_enabled,
            mixed_tile: wmma_mixed_tile,
            full_fp16_tile: wmma_full_tile,
            configuration_count: cooperative_matrix_tiles.len() as u32,
        };
        if wmma_mode.requested() && !wmma_capabilities.supports_mode(wmma_mode) {
            unsafe { instance.destroy_instance(None) };
            bail!(
                "--wmma-mode {} cannot run on Vulkan device {name:?}: {}\n{}",
                wmma_mode.label(),
                wmma_capabilities.unavailable_reason(wmma_mode),
                wmma_capabilities.diagnostics()
            );
        }

        let mut enabled_extension_names = Vec::new();
        if timeline_semaphore_enabled {
            enabled_extension_names.push(vk::KHR_TIMELINE_SEMAPHORE_NAME.as_ptr());
        }
        if shader_float16_enabled {
            enabled_extension_names.push(vk::KHR_SHADER_FLOAT16_INT8_NAME.as_ptr());
        }
        if wmma_enabled {
            enabled_extension_names.push(vk::KHR_COOPERATIVE_MATRIX_NAME.as_ptr());
        }
        if opaque_external_transport_enabled {
            #[cfg(target_os = "windows")]
            {
                enabled_extension_names.push(vk::KHR_EXTERNAL_MEMORY_WIN32_NAME.as_ptr());
                enabled_extension_names.push(vk::KHR_EXTERNAL_SEMAPHORE_WIN32_NAME.as_ptr());
            }
            #[cfg(unix)]
            {
                enabled_extension_names.push(vk::KHR_EXTERNAL_MEMORY_FD_NAME.as_ptr());
                enabled_extension_names.push(vk::KHR_EXTERNAL_SEMAPHORE_FD_NAME.as_ptr());
            }
        }
        let mut subgroup_size_control_enable =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        if let Some(required_size) = required_subgroup_size {
            let extension_supported = has_extension(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME);
            if !extension_supported {
                unsafe { instance.destroy_instance(None) };
                bail!(
                    "Vulkan device {name:?} does not expose VK_EXT_subgroup_size_control required by HIERARCHOS_VULKAN_REQUIRED_SUBGROUP_SIZE={required_size}"
                );
            }

            let mut subgroup_size_control_features =
                vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut subgroup_size_control_features);
            unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };

            let mut subgroup_size_control_properties =
                vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut properties2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut subgroup_size_control_properties);
            unsafe { instance.get_physical_device_properties2(physical_device, &mut properties2) };

            let feature_supported =
                subgroup_size_control_features.subgroup_size_control != vk::FALSE;
            let compute_stage_supported = subgroup_size_control_properties
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
            let size_supported = required_size
                >= subgroup_size_control_properties.min_subgroup_size
                && required_size <= subgroup_size_control_properties.max_subgroup_size;
            if !feature_supported || !compute_stage_supported || !size_supported {
                unsafe { instance.destroy_instance(None) };
                bail!(
                    "Vulkan device {name:?} cannot force compute subgroup size {required_size}: feature={} compute_stage={} supported_range={}..={}",
                    feature_supported,
                    compute_stage_supported,
                    subgroup_size_control_properties.min_subgroup_size,
                    subgroup_size_control_properties.max_subgroup_size
                );
            }

            enabled_extension_names.push(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME.as_ptr());
            subgroup_size_control_enable = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
                .subgroup_size_control(true);
        }
        if wmma_enabled && required_subgroup_size.is_none() {
            // WMMA needs a 32-wide compute subgroup while this device defaults
            // to 64. Per-pipeline requirements are the only correct scope: a
            // device-wide override would change every other kernel's geometry.
            enabled_extension_names.push(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME.as_ptr());
            subgroup_size_control_enable =
                vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
                    .subgroup_size_control(true);
        }
        let mut cooperative_matrix_enable =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                .cooperative_matrix(wmma_enabled);
        let mut memory_model_enable = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model(wmma_enabled);
        let mut storage16_enable = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(storage_buffer_16_bit_access_enabled);
        let mut shader_float16_enable = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(shader_float16_enabled);
        let mut timeline_semaphore_enable = vk::PhysicalDeviceTimelineSemaphoreFeatures::default()
            .timeline_semaphore(timeline_semaphore_enabled);
        let available_features = unsafe { instance.get_physical_device_features(physical_device) };
        let mut enabled_core_features = vk::PhysicalDeviceFeatures::default();
        enabled_core_features.shader_float64 = available_features.shader_float64;
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&enabled_extension_names)
            .enabled_features(&enabled_core_features);
        if timeline_semaphore_enabled {
            device_info = device_info.push_next(&mut timeline_semaphore_enable);
        }
        if storage_buffer_16_bit_access_enabled {
            device_info = device_info.push_next(&mut storage16_enable);
        }
        if shader_float16_enabled {
            device_info = device_info.push_next(&mut shader_float16_enable);
        }
        if required_subgroup_size.is_some() || (wmma_enabled && required_subgroup_size.is_none()) {
            device_info = device_info.push_next(&mut subgroup_size_control_enable);
        }
        if wmma_enabled {
            device_info = device_info
                .push_next(&mut memory_model_enable)
                .push_next(&mut cooperative_matrix_enable);
        }
        let device = match unsafe { instance.create_device(physical_device, &device_info, None) } {
            Ok(device) => device,
            Err(err) => {
                unsafe { instance.destroy_instance(None) };
                return Err(anyhow!("creating Vulkan logical device: {err:?}"));
            }
        };
        let timeline_semaphore_ext = timeline_semaphore_enabled
            .then(|| ash::khr::timeline_semaphore::Device::new(&instance, &device));
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("creating Vulkan command pool: {err:?}"));
            }
        };
        crate::profile::record_command_pool(true);

        let name: Arc<str> = Arc::from(name);
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let decision_name = if properties.vendor_id == 0x1002 {
            Arc::from(decision_device_name(
                &name,
                properties.vendor_id,
                properties.device_id,
                properties.driver_version,
            ))
        } else {
            Arc::clone(&name)
        };
        let watchdog_submission_policy = WatchdogSubmissionPolicy::from_environment(
            WatchdogPlatform::current(),
            properties.vendor_id,
            properties.device_id,
            0,
        );
        let (reusable_buffer_pool_max_entries, reusable_buffer_pool_max_bytes) =
            reusable_buffer_pool_limits();
        let inner = Arc::new(DeviceInner {
            _entry: entry,
            instance,
            physical_device,
            device,
            timeline_semaphore_ext,
            queues: vec![queue],
            queue_locks: vec![Mutex::new(())],
            queue_family_index,
            command_pool,
            command_pool_lock: Mutex::new(()),
            host_memory_map_lock: Mutex::new(()),
            command_buffer_ring: Mutex::new(CommandBufferRing::default()),
            deferred_pipeline_submissions: Mutex::new(VecDeque::new()),
            submission_resource_arena: Mutex::new(TimelineSubmissionResourceArena::default()),
            buffer_timeline_uses: Mutex::new(HashMap::new()),
            scratch_lease_timeline_uses: Mutex::new(HashMap::new()),
            scratch_buffer_arena: Mutex::new(ScratchBufferArena::default()),
            submission_timelines: vec![Mutex::new(None)],
            submission_timeline_next_values: vec![AtomicU64::new(0)],
            submission_timeline_enabled: timeline_semaphore_enabled,
            scheduler_kernel_timestamp_collection_enabled: AtomicBool::new(false),
            watchdog_slice_dispatch_budget_hint: AtomicUsize::new(0),
            watchdog_submission_policy,
            deferred_pipeline_peak: AtomicUsize::new(0),
            pending_clears: Mutex::new(PendingClears::default()),
            pending_clear_count: AtomicUsize::new(0),
            kernel_timestamp_profile_samples: AtomicU64::new(0),
            kernel_timestamp_profile_dispatches: AtomicU64::new(0),
            kernel_timestamp_profile_gpu_ns_total: AtomicU64::new(0),
            submissions: AtomicU64::new(0),
            timeline_completion_submissions: AtomicU64::new(0),
            fence_completion_submissions: AtomicU64::new(0),
            timeline_wait_calls: AtomicU64::new(0),
            fence_wait_calls: AtomicU64::new(0),
            deferred_wait_completions: AtomicU64::new(0),
            #[cfg(test)]
            force_fence_completion: AtomicBool::new(false),
            #[cfg(any(test, feature = "diagnostics"))]
            submission_fault: Mutex::new(None),
            layout_interner: Mutex::new(LayoutInterner::default()),
            memory_allocator: Mutex::new(MemorySuballocator::default()),
            reusable_buffer_pool_max_entries,
            reusable_buffer_pool_max_bytes,
            physical_device_index,
            name: name.to_string(),
            device_group_physical_device_count: 1,
            device_group_mask: 1,
            device_group_timeline_semaphore_enabled: false,
            opaque_external_transport_enabled,
            required_subgroup_size,
            mixed_precision_capabilities,
            wmma_capabilities,
            device_lost: AtomicBool::new(false),
            #[cfg(any(test, feature = "diagnostics"))]
            simulated_device_lost: AtomicBool::new(false),
        });
        Ok(Self {
            inner,
            physical_device,
            physical_device_index,
            forward_only: false,
            #[cfg(target_os = "android")]
            android_ordered: false,
            #[cfg(target_os = "android")]
            android_vector: false,
            #[cfg(target_os = "android")]
            android_avx2_oracle: false,
            device_group_local_index: 0,
            device_mask: 1,
            queue_index: 0,
            name,
            decision_name,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Queue submissions this logical device has issued, including those that
    /// are still in flight. A harness samples it before and after a phase to
    /// report how many submissions that phase cost.
    pub fn submission_count(&self) -> u64 {
        self.inner.submissions.load(Ordering::Relaxed)
    }

    /// Defer one `vkCmdFillBuffer(0)` for `buffer`; see [`GpuBuffer::zeros_f32`].
    fn enqueue_zero_clear(&self, buffer: &GpuBuffer, size_bytes: usize) -> Result<()> {
        if size_bytes % 4 != 0 || buffer.allocation.buffer_offset_bytes % 4 != 0 {
            // A fill has to be 4-byte aligned; such a buffer takes the staging
            // copy path instead of being left uninitialized.
            let values = vec![0u8; size_bytes];
            buffer.write_mapped_range(0, &values)?;
            return Ok(());
        }
        let mut pending = self
            .inner
            .pending_clears
            .lock()
            .map_err(|_| anyhow!("Vulkan pending-clear list was poisoned"))?;
        if pending.entries.len() >= PENDING_CLEAR_PRUNE_THRESHOLD {
            pending.prune_unreachable();
        }
        let key = Arc::as_ptr(&buffer.allocation) as usize;
        pending.entries.insert(key, PendingClear {
            allocation: Arc::downgrade(&buffer.allocation),
            size_bytes,
            owner: std::thread::current().id(),
        });
        pending.enqueued = pending.enqueued.saturating_add(1);
        pending.max_entries = pending
            .max_entries
            .max(u64::try_from(pending.entries.len()).unwrap_or(u64::MAX));
        self.inner
            .pending_clear_count
            .store(pending.entries.len(), Ordering::Relaxed);
        Ok(())
    }

    /// Consume the deferred zero fills owed to `buffers` and record them into
    /// `batch`, before anything else that batch does with those buffers.
    ///
    /// Only the allocating thread's clears are consumed, and only for buffers
    /// this batch actually binds, so a concurrent graph on the same device can
    /// neither steal nor reorder another worker's fill. Entries whose buffer has
    /// no owner left are unreachable and are pruned in bounded batches instead
    /// of pinning memory or making every bind scan the whole pending list.
    fn drain_pending_clears(&self, batch: &mut ComputeBatch, buffers: &[&GpuBuffer]) -> Result<()> {
        if self.inner.pending_clear_count.load(Ordering::Relaxed) == 0 {
            return Ok(());
        }
        let current = std::thread::current().id();
        let mut ready = Vec::new();
        {
            let mut pending = self
                .inner
                .pending_clears
                .lock()
                .map_err(|_| anyhow!("Vulkan pending-clear list was poisoned"))?;
            pending.scans = pending.scans.saturating_add(1);
            pending.scanned_entries = pending
                .scanned_entries
                .saturating_add(u64::try_from(buffers.len()).unwrap_or(u64::MAX));
            if pending.entries.len() >= PENDING_CLEAR_PRUNE_THRESHOLD {
                pending.prune_unreachable();
            }
            for buffer in buffers {
                let key = Arc::as_ptr(&buffer.allocation) as usize;
                let Some(clear) = pending.entries.get(&key) else {
                    continue;
                };
                // The key is an address. If the allocation that enqueued this
                // clear has expired, the address may already belong to a new,
                // unrelated allocation. A zero strong count proves the weak
                // entry cannot refer to the live buffer at this key, so drop it
                // instead of scheduling its fill against the new object.
                if clear.allocation.strong_count() == 0 {
                    pending.entries.remove(&key);
                    pending.pruned = pending.pruned.saturating_add(1);
                    continue;
                }
                if clear.owner != current {
                    continue;
                }
                let Some(clear) = pending.entries.remove(&key) else {
                    continue;
                };
                ready.push((Arc::clone(&buffer.allocation), clear.size_bytes));
            }
            pending.recorded = pending
                .recorded
                .saturating_add(u64::try_from(ready.len()).unwrap_or(u64::MAX));
            pending.max_entries = pending
                .max_entries
                .max(u64::try_from(pending.entries.len()).unwrap_or(u64::MAX));
            self.inner
                .pending_clear_count
                .store(pending.entries.len(), Ordering::Relaxed);
        }
        for (allocation, size_bytes) in &ready {
            batch.record_zero_fill(allocation, *size_bytes)?;
        }
        Ok(())
    }

    /// Diagnostic counters for the deferred zero-fill list. These never change
    /// fill ordering or retention; they only expose how much scanning, pruning
    /// and recording a graph's bind pattern costs.
    pub fn pending_clear_stats(&self) -> Result<VulkanPendingClearStats> {
        let pending = self
            .inner
            .pending_clears
            .lock()
            .map_err(|_| anyhow!("Vulkan pending-clear list was poisoned"))?;
        Ok(VulkanPendingClearStats {
            pending_entries: pending.entries.len(),
            enqueued: pending.enqueued,
            scans: pending.scans,
            scanned_entries: pending.scanned_entries,
            pruned: pending.pruned,
            recorded: pending.recorded,
            max_entries: pending.max_entries,
        })
    }

    /// Forget a deferred zero fill for `buffer` because it is about to be
    /// overwritten in full.
    fn cancel_zero_clear(&self, buffer: &GpuBuffer) {
        let Ok(mut pending) = self.inner.pending_clears.lock() else {
            return;
        };
        pending
            .entries
            .remove(&(Arc::as_ptr(&buffer.allocation) as usize));
        self.inner
            .pending_clear_count
            .store(pending.entries.len(), Ordering::Relaxed);
    }

    /// Offline route measurements on AMD must not be shared by unrelated parts
    /// reporting the same generic marketing name. Keep historical Intel keys.
    pub fn decision_device_name(&self) -> &str {
        &self.decision_name
    }

    /// PCI vendor ID from `VkPhysicalDeviceProperties::vendor_id`.
    ///
    /// This is the raw hardware identity used by [`crate::vendor`] to select
    /// per-vendor kernel variants. It is deliberately separate from `name()`,
    /// which is a marketing string that vendors may change between drivers.
    pub fn vendor_id(&self) -> u32 {
        unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        }
        .vendor_id
    }

    /// PCI device ID from `VkPhysicalDeviceProperties::device_id`.
    pub fn device_id(&self) -> u32 {
        unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        }
        .device_id
    }

    /// Driver-supplied version number for this physical device. Recorded with
    /// vendor-tuning evidence because Intel legacy/DCH drivers differ
    /// materially in their SPIR-V lowering even on identical silicon.
    pub fn driver_version(&self) -> u32 {
        unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        }
        .driver_version
    }

    /// Return the Vulkan physical-device / driver identity used to scope
    /// persistent runtime-performance evidence. Device names are not unique
    /// enough for learned scheduler state: the same marketing name may resolve
    /// to different physical adapters or materially different driver/compiler
    /// stacks across hosts.
    pub(crate) fn identity_uuids(&self) -> (String, String) {
        unsafe { physical_device_uuids(&self.inner.instance, self.physical_device) }
    }

    pub fn physical_device_index(&self) -> usize {
        self.physical_device_index
    }

    pub fn device_mask(&self) -> u32 {
        self.device_mask
    }

    pub fn device_group_mask(&self) -> u32 {
        self.inner.device_group_mask
    }

    pub fn device_group_physical_device_count(&self) -> u32 {
        self.inner.device_group_physical_device_count
    }

    /// Whether this device has reported `VK_ERROR_DEVICE_LOST`.
    ///
    /// The flag is sticky: once Vulkan reports it, no later submission can be
    /// trusted. Callers that would otherwise degrade gracefully must treat it
    /// as fatal rather than as a recoverable optimisation failure.
    pub fn is_device_lost(&self) -> bool {
        self.inner.terminal_device_unavailable()
    }

    /// True only when the terminal state came from the checks-only simulation,
    /// never from a driver-reported `VK_ERROR_DEVICE_LOST`.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn device_loss_is_simulated(&self) -> bool {
        self.inner
            .simulated_device_lost
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn is_multi_physical_device_logical_device(&self) -> bool {
        self.inner.device_group_physical_device_count > 1
    }

    pub fn shares_logical_device_with(&self, peer: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &peer.inner)
    }

    /// Enable timestamp-query collection for bounded runtime-scheduler scoring
    /// windows without requiring the process-wide diagnostic profiling
    /// environment variable. Unsupported timestamp queues fail closed to wall
    /// and timeline telemetry rather than making training fail.
    pub fn set_scheduler_kernel_timestamp_collection_enabled(&self, enabled: bool) {
        self.inner
            .scheduler_kernel_timestamp_collection_enabled
            .store(enabled, Ordering::Release);
    }

    /// Return whether bounded scheduler timestamp collection is already owned
    /// by this logical device. Runtime autotuners use this to avoid disabling a
    /// timestamp window that was opened by an outer scheduler layer.
    pub fn scheduler_kernel_timestamp_collection_enabled(&self) -> bool {
        self.inner
            .scheduler_kernel_timestamp_collection_enabled
            .load(Ordering::Acquire)
    }

    /// Time one isolated compute batch using queue timestamp queries when the
    /// selected compute queue supports them, falling back to host submit/wait
    /// latency otherwise. Scheduler-only timestamp collection stays quiet and
    /// restores the caller's prior collection ownership before returning.
    pub(crate) fn time_compute_batch_ms<F>(&self, record: F) -> Result<f64>
    where
        F: FnOnce(&mut ComputeBatch) -> Result<()>,
    {
        let timestamp_collection_was_enabled = self.scheduler_kernel_timestamp_collection_enabled();
        if !timestamp_collection_was_enabled {
            self.set_scheduler_kernel_timestamp_collection_enabled(true);
        }

        let result = (|| {
            let before = self.submission_arena_stats()?;
            let mut commands = ComputeBatch::new(self)?;
            record(&mut commands)?;
            let started = Instant::now();
            commands.submit()?;
            let wall_ms = started.elapsed().as_secs_f64() * 1_000.0;
            let after = self.submission_arena_stats()?;

            let sample_delta = after
                .kernel_timestamp_profile_samples
                .saturating_sub(before.kernel_timestamp_profile_samples);
            let gpu_ns_delta = after
                .kernel_timestamp_profile_gpu_ns_total
                .saturating_sub(before.kernel_timestamp_profile_gpu_ns_total);
            if sample_delta == 1 && gpu_ns_delta > 0 {
                Ok(gpu_ns_delta as f64 / 1_000_000.0)
            } else {
                Ok(wall_ms)
            }
        })();

        if !timestamp_collection_was_enabled {
            self.set_scheduler_kernel_timestamp_collection_enabled(false);
        }
        result
    }

    /// Clone this physical-device execution view while borrowing another view's
    /// queue lane. Device-group command buffers still execute under this view's
    /// device mask; only queue selection changes. This lets replica broadcast
    /// source reads run on a queue independent from primary AdamW, so AdamW may
    /// safely wait on a future timeline value before the worker submits the read.
    pub(crate) fn with_queue_lane_from(&self, lane_owner: &Self) -> Result<Self> {
        if !self.shares_logical_device_with(lane_owner)
            || !self.is_multi_physical_device_logical_device()
        {
            bail!("borrowing a Vulkan queue lane requires views of one multi-physical-device logical device");
        }
        if self.queue_index == lane_owner.queue_index {
            bail!("Vulkan device-group views do not expose independent queue lanes");
        }
        let mut view = self.clone();
        view.queue_index = lane_owner.queue_index;
        Ok(view)
    }

    pub(crate) fn opaque_external_transport_candidate_with(&self, peer: &Self) -> bool {
        if self.shares_logical_device_with(peer)
            || !self.inner.opaque_external_transport_enabled
            || !peer.inner.opaque_external_transport_enabled
        {
            return false;
        }
        let (device_uuid, driver_uuid) =
            unsafe { physical_device_uuids(&self.inner.instance, self.physical_device) };
        let (peer_device_uuid, peer_driver_uuid) =
            unsafe { physical_device_uuids(&peer.inner.instance, peer.physical_device) };
        device_uuid == peer_device_uuid && driver_uuid == peer_driver_uuid
    }

    pub fn queue_lane_count(&self) -> usize {
        self.inner.queues.len()
    }

    pub fn device_group_timeline_semaphore_enabled(&self) -> bool {
        self.inner.device_group_timeline_semaphore_enabled
    }

    /// Build two independent logical devices and prove that the selected pair
    /// can exchange an opaque external allocation under GPU semaphore control.
    /// This is intentionally separate from capability discovery: callers may
    /// use the result to decide whether an external-memory transport backend is
    /// safe to activate for the pair.
    pub fn probe_opaque_external_transport_indices(
        source_physical_device_index: usize,
        destination_physical_device_index: usize,
    ) -> Result<VulkanOpaqueExternalTransportProbe> {
        let source = Self::new_with_index(source_physical_device_index)?;
        let destination = Self::new_with_index(destination_physical_device_index)?;
        source.probe_opaque_external_transport_with(&destination)
    }

    /// Execute a live opaque external-memory + external-semaphore round trip
    /// between two independent Vulkan logical devices. The conservative UUID
    /// rule is rechecked here so a caller cannot bypass discovery and attempt
    /// opaque handles between unrelated physical identities.
    pub fn probe_opaque_external_transport_with(
        &self,
        peer: &Self,
    ) -> Result<VulkanOpaqueExternalTransportProbe> {
        if self.shares_logical_device_with(peer) {
            bail!(
                "opaque external transport probe requires two independent Vulkan logical devices"
            );
        }
        if !self.inner.opaque_external_transport_enabled
            || !peer.inner.opaque_external_transport_enabled
        {
            bail!("opaque external transport probe requires enabled bidirectional platform memory and semaphore extensions on both logical devices");
        }
        let (source_device_uuid, source_driver_uuid) =
            unsafe { physical_device_uuids(&self.inner.instance, self.physical_device) };
        let (peer_device_uuid, peer_driver_uuid) =
            unsafe { physical_device_uuids(&peer.inner.instance, peer.physical_device) };
        if source_device_uuid != peer_device_uuid || source_driver_uuid != peer_driver_uuid {
            bail!(
                "opaque external transport requires matching Vulkan device/driver UUIDs; source={source_device_uuid}/{source_driver_uuid} destination={peer_device_uuid}/{peer_driver_uuid}"
            );
        }

        let pattern = [
            0.125f32,
            -1.5,
            3.25,
            42.0,
            -0.0,
            8192.5,
            -17.75,
            std::f32::consts::PI,
        ];
        let source_payload = GpuBuffer::from_f32(self, &pattern)?;
        let source_external = create_exportable_opaque_external_f32_buffer(self, pattern.len())?;
        let destination_external =
            import_opaque_external_f32_buffer(peer, &source_external, pattern.len())?;
        let destination_readback = GpuBuffer::uninitialized_host_f32(peer, pattern.len())?;
        let semaphore_pair = OpaqueExternalSemaphorePair::new(self, peer)?;

        let mut source_commands = ComputeBatch::new(self)?;
        source_commands.copy_f32(&source_payload, &source_external, pattern.len())?;
        source_commands.release_buffer_to_external(&source_external, pattern.len())?;
        let source_submission = source_commands
            .submit_async_signal_raw_binary_semaphore(semaphore_pair.source_semaphore())?;

        let mut destination_commands = ComputeBatch::new(peer)?;
        destination_commands.acquire_buffer_from_external(&destination_external, pattern.len())?;
        destination_commands.copy_f32(
            &destination_external,
            &destination_readback,
            pattern.len(),
        )?;
        let destination_submission = destination_commands
            .submit_async_wait_raw_binary_semaphore(semaphore_pair.destination_semaphore())?;

        destination_submission.wait()?;
        source_submission.wait()?;
        let observed = destination_readback.read_f32(pattern.len())?;
        let bitwise_match = observed
            .iter()
            .map(|value| value.to_bits())
            .eq(pattern.iter().map(|value| value.to_bits()));
        if !bitwise_match {
            bail!(
                "opaque external transport round trip produced a mismatched payload: expected={pattern:?} observed={observed:?}"
            );
        }

        Ok(VulkanOpaqueExternalTransportProbe {
            handle_name: platform_external_transport_handle_name(),
            payload_bytes: pattern.len() * std::mem::size_of::<f32>(),
            synchronized_roundtrip: true,
        })
    }

    pub fn queue_family_index(&self) -> u32 {
        self.inner.queue_family_index
    }

    pub fn subgroup_capabilities(&self) -> VulkanSubgroupCapabilities {
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        unsafe {
            self.inner
                .instance
                .get_physical_device_properties2(self.physical_device, &mut properties);
        }
        VulkanSubgroupCapabilities {
            // A required size is a per-pipeline execution contract, but this
            // device applies it uniformly to every Hierarchos compute kernel.
            // Report the effective size so geometry selection and profiling use
            // the same subgroup width that shaders actually execute with.
            subgroup_size: self
                .inner
                .required_subgroup_size
                .unwrap_or(subgroup.subgroup_size),
            compute_supported: subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE),
            basic_supported: subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC),
            arithmetic_supported: subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC),
            shuffle_supported: subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::SHUFFLE),
            clustered_supported: subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::CLUSTERED),
        }
    }

    pub fn mixed_precision_capabilities(&self) -> VulkanMixedPrecisionCapabilities {
        self.inner.mixed_precision_capabilities
    }

    /// What this logical device negotiated for cooperative-matrix (WMMA) GEMM.
    ///
    /// `enabled` is only true when the policy asked for WMMA and every required
    /// feature was actually switched on, so a caller can never mistake an
    /// unsupported adapter for a hardware matrix-multiply path.
    pub fn wmma_capabilities(&self) -> crate::wmma::VulkanWmmaCapabilities {
        self.inner.wmma_capabilities
    }

    pub(crate) fn supports_compute_subgroup_arithmetic(&self) -> bool {
        // Android reports physical capabilities separately. No subgroup shapes qualified yet.
        if cfg!(target_os = "android") { return false; }
        let caps = self.subgroup_capabilities();
        caps.subgroup_size > 0
            && caps.compute_supported
            && caps.basic_supported
            && caps.arithmetic_supported
    }

    pub(crate) fn supports_compute_subgroup_clustered_arithmetic(&self) -> bool {
        // Android reports physical capabilities separately. No subgroup shapes qualified yet.
        if cfg!(target_os = "android") { return false; }
        let caps = self.subgroup_capabilities();
        caps.subgroup_size >= 4
            && caps.compute_supported
            && caps.basic_supported
            && caps.arithmetic_supported
            && caps.clustered_supported
    }

    pub(crate) fn supports_compute_subgroup_shuffle(&self) -> bool {
        // Android reports physical capabilities separately. No subgroup shapes qualified yet.
        if cfg!(target_os = "android") { return false; }
        let caps = self.subgroup_capabilities();
        caps.subgroup_size >= 2
            && caps.compute_supported
            && caps.basic_supported
            && caps.shuffle_supported
    }

    /// True when the physical device is an integrated GPU (device-local memory
    /// is host-visible system memory). Vendor tuning uses this for
    /// bandwidth-sensitive kernel choices.
    pub fn is_integrated_gpu(&self) -> bool {
        let properties = unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        };
        properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
    }

    pub(crate) fn supports_storage_buffer_bindings(&self, count: u32) -> bool {
        let properties = unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        };
        let limits = properties.limits;
        limits.max_per_stage_descriptor_storage_buffers >= count
            && limits.max_descriptor_set_storage_buffers >= count
    }

    pub(crate) fn supports_compute_work_group_size_x(&self, invocations: u32) -> bool {
        self.supports_compute_work_group_size([invocations, 1, 1])
    }

    pub(crate) fn supports_compute_work_group_size(&self, local_size: [u32; 3]) -> bool {
        if local_size.contains(&0) {
            return false;
        }
        let properties = unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        };
        let limits = properties.limits;
        let Some(invocations) = local_size
            .into_iter()
            .try_fold(1u32, |total, value| total.checked_mul(value))
        else {
            return false;
        };
        invocations <= limits.max_compute_work_group_invocations
            && local_size
                .into_iter()
                .zip(limits.max_compute_work_group_size)
                .all(|(requested, supported)| requested <= supported)
    }

    pub(crate) fn max_compute_shared_memory_bytes(&self) -> u32 {
        let properties = unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        };
        properties.limits.max_compute_shared_memory_size
    }

    /// Snapshot the allocator state used by Hierarchos storage buffers.
    ///
    /// Completed submission resources are reaped before the snapshot, so a
    /// release followed by this call reports the released state. The legacy
    /// fields keep their established meaning: `live_buffer_bytes` is the
    /// requested byte size of every buffer currently allocated in the
    /// suballocator (live application buffers, reusable pool entries, pending
    /// retirements and scratch slab capacity), while `reserved_bytes` is the
    /// backing block capacity. The accounting fields split those categories;
    /// see [`VulkanMemoryStats`].
    pub fn memory_stats(&self) -> Result<VulkanMemoryStats> {
        let _ = self.inner.reap_completed_submission_resources()?;
        self.memory_accounting()
    }

    /// Passive authoritative memory-accounting snapshot.
    ///
    /// Unlike [`Self::memory_stats`], this does not reap completed submission
    /// resources or trim reusable caches. Queued resources whose timeline wait
    /// is already satisfied are reported in `completed_unreaped_bytes` without
    /// changing device state. Every category is derived from the actual owner
    /// of that memory: the suballocator (backing blocks, logical live buffers,
    /// dedicated allocations), the submission-resource arena (reusable pool,
    /// in-flight and pending retirement) and the scratch arena (slab capacity).
    pub fn memory_accounting(&self) -> Result<VulkanMemoryStats> {
        // Coherent snapshot: hold the submission-resource arena, the
        // scratch-buffer arena and the memory allocator locks together in the
        // same order used by `capture_at_drop` and `submission_arena_stats`
        // (arena -> scratch -> allocator). No allocation, release, retirement,
        // pool recycle or trim can interleave between the three reads, so every
        // category comes from one consistent device state. These locks are
        // never taken in the reverse order on the hot recording path, and a
        // snapshot is a host observation, never a submission-path operation.
        let arena = self
            .inner
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
        let scratch = self
            .inner
            .scratch_buffer_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan scratch-buffer arena lock was poisoned"))?;
        let allocator = self
            .inner
            .memory_allocator
            .lock()
            .map_err(|_| anyhow!("Vulkan memory allocator lock was poisoned"))?;
        let pending_retirement_bytes = arena
            .in_flight_buffer_allocations
            .iter()
            .chain(arena.in_flight_bound_buffer_allocations.iter())
            .map(|retirement| retirement.allocation.size_bytes)
            .fold(0usize, usize::saturating_add);
        let upload_bytes = arena
            .in_flight
            .iter()
            .flat_map(|submission| submission.local_upload_allocations.iter())
            .map(|allocation| allocation.size_bytes)
            .fold(0usize, usize::saturating_add);
        let completed_unreaped_bytes = self.completed_unreaped_buffer_bytes(&arena)?;
        let scratch_slab_capacity_bytes = scratch.stats().1;
        let properties = unsafe {
            self.inner
                .instance
                .get_physical_device_properties(self.physical_device)
        };
        Ok(allocator.stats(
            properties.limits.max_memory_allocation_count,
            MemoryAccountingView {
                reusable_pool_bytes: arena.reusable_buffer_retained_bytes,
                in_flight_bytes: pending_retirement_bytes.saturating_add(upload_bytes),
                pending_retirement_bytes,
                scratch_slab_capacity_bytes,
                completed_unreaped_bytes,
            },
        ))
    }

    /// Bytes of queued retirements whose timeline wait points are already
    /// satisfied but which were not reaped before this passive snapshot.
    fn completed_unreaped_buffer_bytes(
        &self,
        arena: &TimelineSubmissionResourceArena,
    ) -> Result<usize> {
        let mut observed = HashMap::<u64, u64>::new();
        let mut completed = 0usize;
        for retirement in arena
            .in_flight_buffer_allocations
            .iter()
            .chain(arena.in_flight_bound_buffer_allocations.iter())
        {
            let mut ready = true;
            for point in &retirement.waits {
                let key = point.semaphore.as_raw();
                let value = match observed.get(&key) {
                    Some(value) => *value,
                    None => {
                        let value = self
                            .inner
                            .submission_timeline_counter_value(point.semaphore)?;
                        observed.insert(key, value);
                        value
                    }
                };
                if value < point.value {
                    ready = false;
                    break;
                }
            }
            if ready {
                completed = completed.saturating_add(retirement.allocation.size_bytes);
            }
        }
        for submission in &arena.in_flight {
            let key = submission.semaphore.as_raw();
            let value = match observed.get(&key) {
                Some(value) => *value,
                None => {
                    let value = self
                        .inner
                        .submission_timeline_counter_value(submission.semaphore)?;
                    observed.insert(key, value);
                    value
                }
            };
            if value >= submission.value {
                for allocation in &submission.local_upload_allocations {
                    completed = completed.saturating_add(allocation.size_bytes);
                }
            }
        }
        Ok(completed)
    }

    /// Snapshot the device-owned transient submission scheduler. Unlike
    /// `memory_stats`, these counters describe command/descriptor/buffer reuse
    /// after queue timeline epochs retire rather than persistent model storage.
    /// Report which queue-completion synchronization route this device selects
    /// for new submissions: `"timeline"` or the genuine fence-backed `"fence"`
    /// route. Diagnostic evidence records the actual selection.
    pub fn submission_completion_route(&self) -> &'static str {
        self.inner.submission_completion_route_label()
    }

    /// Terminal device state: true after a real `VK_ERROR_DEVICE_LOST` report
    /// or a checks-only simulated terminal device loss. Ordinary production
    /// builds have no simulation path and only a driver report sets this.
    pub fn device_is_lost(&self) -> bool {
        self.is_device_lost()
    }

    pub fn submission_arena_stats(&self) -> Result<VulkanSubmissionArenaStats> {
        let _ = self.inner.reap_completed_submission_resources()?;
        let arena = self
            .inner
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
        let reusable_buffer_bytes = arena.reusable_buffer_retained_bytes;
        let scratch = self
            .inner
            .scratch_buffer_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan scratch-buffer arena lock was poisoned"))?;
        let (
            scratch_slab_count,
            scratch_slab_capacity_bytes,
            scratch_slab_free_bytes,
            scratch_live_leases,
            scratch_slab_allocated,
            scratch_lease_allocated,
            scratch_lease_reused,
        ) = scratch.stats();
        let ring = self
            .inner
            .command_buffer_ring
            .lock()
            .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
        Ok(VulkanSubmissionArenaStats {
            in_flight_submissions: arena.in_flight.len(),
            in_flight_buffer_allocations: arena.in_flight_buffer_allocations.len(),
            in_flight_bound_buffer_allocations: arena.in_flight_bound_buffer_allocations.len(),
            in_flight_scratch_leases: arena.in_flight_scratch_leases.len(),
            in_flight_submissions_peak: arena.in_flight_submissions_peak,
            in_flight_buffer_allocations_peak: arena.in_flight_buffer_allocations_peak,
            in_flight_bound_buffer_allocations_peak: arena
                .in_flight_bound_buffer_allocations_peak,
            in_flight_scratch_leases_peak: arena.in_flight_scratch_leases_peak,
            deferred_pipeline_peak: self
                .inner
                .deferred_pipeline_peak
                .load(Ordering::Relaxed),
            timeline_reaped_submissions: arena.timeline_reaped,
            timeline_retirement_latency_ns_total: arena.timeline_retirement_latency_ns_total,
            timeline_retirement_latency_ns_max: arena.timeline_retirement_latency_ns_max,
            timeline_retirement_latency_samples: arena.timeline_retirement_latency_samples,
            timeline_retirement_latency_ns_average: if arena.timeline_retirement_latency_samples
                == 0
            {
                0
            } else {
                arena.timeline_retirement_latency_ns_total
                    / arena.timeline_retirement_latency_samples
            },
            kernel_timestamp_profile_samples: self
                .inner
                .kernel_timestamp_profile_samples
                .load(Ordering::Acquire),
            kernel_timestamp_profile_dispatches: self
                .inner
                .kernel_timestamp_profile_dispatches
                .load(Ordering::Acquire),
            kernel_timestamp_profile_gpu_ns_total: self
                .inner
                .kernel_timestamp_profile_gpu_ns_total
                .load(Ordering::Acquire),
            timeline_reaped_buffer_allocations: arena.buffer_timeline_reaped,
            timeline_reaped_scratch_leases: arena.scratch_timeline_reaped,
            reusable_descriptor_pool_count: arena.reusable_descriptor_pools.len(),
            reusable_descriptor_pools_peak: arena.reusable_descriptor_pools_peak,
            descriptor_pool_allocated: arena.descriptor_pool_allocated,
            descriptor_pool_reused: arena.descriptor_pool_reused,
            descriptor_pool_resets: arena.descriptor_pool_resets,
            reusable_buffer_count: arena.reusable_buffer_allocations.len(),
            reusable_buffer_bytes,
            reusable_buffer_max_entries: self.inner.reusable_buffer_pool_max_entries,
            reusable_buffer_max_bytes: self.inner.reusable_buffer_pool_max_bytes,
            reusable_buffer_evictions: arena.reusable_buffer_evictions,
            reusable_buffer_trimmed: arena.reusable_buffer_trimmed,
            buffer_allocation_reused: arena.buffer_allocation_reused,
            buffer_allocation_reuse_misses: arena.buffer_allocation_reuse_misses,
            scratch_slab_count,
            scratch_slab_capacity_bytes,
            scratch_slab_free_bytes,
            scratch_live_leases,
            scratch_slab_allocated,
            scratch_lease_allocated,
            scratch_lease_reused,
            reusable_command_buffer_count: ring.reusable.len(),
            command_buffer_allocated: ring.allocated,
            command_buffer_reused: ring.reused,
            command_buffer_timeline_reaped: ring.timeline_reaped,
            timeline_completion_submissions: self
                .inner
                .timeline_completion_submissions
                .load(Ordering::Acquire),
            fence_completion_submissions: self
                .inner
                .fence_completion_submissions
                .load(Ordering::Acquire),
            timeline_wait_calls: self.inner.timeline_wait_calls.load(Ordering::Acquire),
            fence_wait_calls: self.inner.fence_wait_calls.load(Ordering::Acquire),
            deferred_wait_completions: self
                .inner
                .deferred_wait_completions
                .load(Ordering::Acquire),
        })
    }

    /// Query the memory working-set envelope visible to the selected Vulkan
    /// physical device.
    ///
    /// When `VK_EXT_memory_budget` is available, `device_local_budget_bytes`
    /// and `device_local_usage_bytes` are the driver's live heap budget/usage
    /// values. On older implementations the physical device-local heap sizes
    /// are used as the budget and Hierarchos' own pooled reservations are used
    /// as a conservative usage floor. The fallback is intentionally marked by
    /// `budget_extension_supported == false` so callers can distinguish an OS-
    /// aware budget from a heap-size estimate.
    /// Release every pooled buffer allocation retained for reuse. Retained
    /// allocations have already retired from the GPU timeline. Returns the
    /// number of allocations released.
    pub fn trim_reusable_buffer_pool(&self) -> usize {
        self.inner.trim_reusable_buffer_pool_locked()
    }

    pub fn memory_budget(&self) -> Result<VulkanMemoryBudget> {
        let extension_properties = unsafe {
            self.inner
                .instance
                .enumerate_device_extension_properties(self.physical_device)
        }
        .map_err(|err| {
            anyhow!("enumerating Vulkan device extensions for memory budget: {err:?}")
        })?;
        let budget_extension_supported = extension_properties.iter().any(|extension| unsafe {
            CStr::from_ptr(extension.extension_name.as_ptr()) == vk::EXT_MEMORY_BUDGET_NAME
        });

        let allocator_reserved_bytes = self
            .inner
            .memory_allocator
            .lock()
            .map_err(|_| anyhow!("Vulkan memory allocator lock was poisoned"))?
            .reserved_bytes as u64;

        let mut budget_properties = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut memory_properties2 = if budget_extension_supported {
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_properties)
        } else {
            vk::PhysicalDeviceMemoryProperties2::default()
        };
        unsafe {
            self.inner.instance.get_physical_device_memory_properties2(
                self.physical_device,
                &mut memory_properties2,
            );
        }
        let memory_properties = memory_properties2.memory_properties;
        let heap_count = memory_properties.memory_heap_count as usize;
        let mut heaps = Vec::with_capacity(heap_count);
        let mut device_local_heap_size_bytes = 0u64;
        let mut device_local_budget_bytes = 0u64;
        let mut device_local_driver_usage_bytes = 0u64;
        for heap_index in 0..heap_count {
            let heap = memory_properties.memory_heaps[heap_index];
            let device_local = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            let heap_size_bytes = heap.size;
            let budget_bytes = if budget_extension_supported {
                budget_properties.heap_budget[heap_index]
            } else {
                heap_size_bytes
            };
            let usage_bytes = if budget_extension_supported {
                budget_properties.heap_usage[heap_index]
            } else {
                0
            };
            if device_local {
                device_local_heap_size_bytes = device_local_heap_size_bytes
                    .checked_add(heap_size_bytes)
                    .context("Vulkan device-local heap size overflow")?;
                device_local_budget_bytes = device_local_budget_bytes
                    .checked_add(budget_bytes)
                    .context("Vulkan device-local budget overflow")?;
                device_local_driver_usage_bytes = device_local_driver_usage_bytes
                    .checked_add(usage_bytes)
                    .context("Vulkan device-local usage overflow")?;
            }
            heaps.push(VulkanMemoryHeapBudget {
                heap_index: heap_index as u32,
                device_local,
                heap_size_bytes,
                budget_bytes,
                usage_bytes,
            });
        }

        let device_local_usage_bytes = if budget_extension_supported {
            device_local_driver_usage_bytes
        } else {
            allocator_reserved_bytes.min(device_local_budget_bytes)
        };
        let device_local_available_bytes =
            device_local_budget_bytes.saturating_sub(device_local_usage_bytes);
        Ok(VulkanMemoryBudget {
            budget_extension_supported,
            device_local_heap_size_bytes,
            device_local_budget_bytes,
            device_local_usage_bytes,
            device_local_available_bytes,
            hierarchos_reserved_bytes: allocator_reserved_bytes,
            heaps,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VulkanMemoryStats {
    /// Number of live Vulkan storage buffers suballocated by Hierarchos.
    pub live_buffer_count: usize,
    /// Sum of requested byte sizes for live storage buffers.
    pub live_buffer_bytes: usize,
    /// Largest logical storage-buffer allocation requested during this device's
    /// lifetime, including buffers already released. Excludes backing arena slack.
    pub largest_buffer_bytes: usize,
    /// Highest simultaneous sum of requested live buffer bytes on this device.
    pub peak_live_buffer_bytes: usize,
    /// Number of backing `VkDeviceMemory` allocations currently held.
    pub driver_allocation_count: usize,
    /// Total bytes reserved across the backing memory blocks.
    pub reserved_bytes: usize,
    /// Vulkan's device-wide limit for simultaneous memory allocations.
    pub max_driver_allocation_count: u32,
    /// Suballocated storage buffers created since device construction.
    pub buffer_allocations_total: u64,
    /// Suballocated storage buffers released since device construction.
    pub buffer_frees_total: u64,
    /// Requested bytes of live application-owned storage buffers whose host
    /// views are alive. Excludes reusable-pool entries, pending retirements
    /// and scratch slab capacity; includes dedicated allocations. Aliased
    /// views (`GpuBuffer` clones) share one allocation and count once.
    pub logical_live_buffer_bytes: usize,
    /// Requested bytes of detached buffer allocations retained in the bounded
    /// reusable buffer pool. This memory is already released logically and is
    /// reclaimable safely with `trim_reusable_buffer_pool`.
    pub reusable_pool_bytes: usize,
    /// Requested bytes of detached buffer allocations still referenced by
    /// incomplete GPU submissions: pending retirements plus submission-local
    /// upload allocations. Includes `pending_retirement_bytes`.
    pub in_flight_bytes: usize,
    /// Requested bytes of buffers whose last host view dropped while GPU work
    /// still referenced them and which wait on timeline completion before they
    /// can be recycled or released. Subset of `in_flight_bytes`.
    pub pending_retirement_bytes: usize,
    /// Committed device memory: suballocator backing blocks plus dedicated
    /// allocations.
    pub committed_allocation_bytes: usize,
    /// Capacity reserved by suballocator backing blocks, including scratch
    /// slab capacity and the backing blocks of pooled allocations.
    pub reserved_capacity_bytes: usize,
    /// Highest simultaneous `logical_live_buffer_bytes` observed.
    pub peak_logical_live_buffer_bytes: usize,
    /// Highest simultaneous `committed_allocation_bytes` observed.
    pub peak_committed_allocation_bytes: usize,
    /// Bytes held by dedicated (non-suballocated) Vulkan allocations.
    pub dedicated_allocation_bytes: usize,
    /// Capacity of scratch buffer slabs; included in `reserved_capacity_bytes`
    /// and excluded from `logical_live_buffer_bytes` to avoid double counting.
    pub scratch_slab_capacity_bytes: usize,
    /// Bytes queued for retirement whose timeline wait is already satisfied
    /// but which were not reaped before this snapshot. Always zero after
    /// `memory_stats()`; the passive `memory_accounting()` can report it.
    pub completed_unreaped_bytes: usize,
}

/// Diagnostic view of the deferred zero-fill list. See [`GpuBuffer::zeros_f32`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VulkanPendingClearStats {
    pub pending_entries: usize,
    pub enqueued: u64,
    pub scans: u64,
    pub scanned_entries: u64,
    pub pruned: u64,
    pub recorded: u64,
    pub max_entries: u64,
}

/// Device-local telemetry for Hierarchos' timeline-epoch transient scheduler.
/// These values are intentionally runtime-only and never enter checkpoint or
/// PyTorch interchange formats.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VulkanSubmissionArenaStats {
    pub in_flight_submissions: usize,
    pub in_flight_buffer_allocations: usize,
    pub in_flight_bound_buffer_allocations: usize,
    pub in_flight_scratch_leases: usize,
    pub in_flight_submissions_peak: usize,
    pub in_flight_buffer_allocations_peak: usize,
    pub in_flight_bound_buffer_allocations_peak: usize,
    pub in_flight_scratch_leases_peak: usize,
    pub deferred_pipeline_peak: usize,
    pub timeline_reaped_submissions: u64,
    /// Sum of host-observed submit-to-timeline-retirement latency for completed
    /// asynchronous command buffers. This includes device execution, queue
    /// backlog, and the bounded delay until Hierarchos next reaps the timeline.
    /// Consumers should normally difference two snapshots around a scheduler
    /// window rather than interpret this process-lifetime cumulative value.
    pub timeline_retirement_latency_ns_total: u64,
    /// Largest host-observed submit-to-retirement latency since device creation.
    pub timeline_retirement_latency_ns_max: u64,
    /// Number of asynchronous submissions contributing to the latency totals.
    pub timeline_retirement_latency_samples: u64,
    /// Integer mean of the cumulative submit-to-retirement samples.
    pub timeline_retirement_latency_ns_average: u64,
    /// Number of completed timestamp-query batches accumulated for bounded
    /// scheduler profiling or explicit diagnostic profiling.
    pub kernel_timestamp_profile_samples: u64,
    /// Number of timestamp-bracketed compute dispatches accumulated across the
    /// completed profile batches.
    pub kernel_timestamp_profile_dispatches: u64,
    /// Sum of timestamp-query GPU execution durations, in nanoseconds.
    pub kernel_timestamp_profile_gpu_ns_total: u64,
    pub timeline_reaped_buffer_allocations: u64,
    pub timeline_reaped_scratch_leases: u64,
    pub reusable_descriptor_pool_count: usize,
    pub reusable_descriptor_pools_peak: usize,
    pub descriptor_pool_allocated: u64,
    pub descriptor_pool_reused: u64,
    pub descriptor_pool_resets: u64,
    pub reusable_buffer_count: usize,
    pub reusable_buffer_bytes: usize,
    pub reusable_buffer_max_entries: usize,
    pub reusable_buffer_max_bytes: usize,
    pub reusable_buffer_evictions: u64,
    pub reusable_buffer_trimmed: u64,
    pub buffer_allocation_reused: u64,
    pub buffer_allocation_reuse_misses: u64,
    pub scratch_slab_count: usize,
    pub scratch_slab_capacity_bytes: usize,
    pub scratch_slab_free_bytes: usize,
    pub scratch_live_leases: usize,
    pub scratch_slab_allocated: u64,
    pub scratch_lease_allocated: u64,
    pub scratch_lease_reused: u64,
    pub reusable_command_buffer_count: usize,
    pub command_buffer_allocated: u64,
    pub command_buffer_reused: u64,
    pub command_buffer_timeline_reaped: u64,
    /// Queue submissions completed through the timeline route.
    pub timeline_completion_submissions: u64,
    /// Queue submissions completed through the genuine fence-backed path.
    pub fence_completion_submissions: u64,
    /// Host waits performed on the timeline completion route.
    pub timeline_wait_calls: u64,
    /// Host waits performed on the genuine fence-backed route.
    pub fence_wait_calls: u64,
    /// Deferred pipeline slices whose timeline wait succeeded.
    pub deferred_wait_completions: u64,
}

/// Per-heap memory telemetry used to construct the aggregate Vulkan working-set
/// budget. `budget_bytes`/`usage_bytes` are driver values when
/// `VK_EXT_memory_budget` is available; otherwise budget equals heap size and
/// usage is zero for the individual fallback heap entries.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VulkanMemoryHeapBudget {
    pub heap_index: u32,
    pub device_local: bool,
    pub heap_size_bytes: u64,
    pub budget_bytes: u64,
    pub usage_bytes: u64,
}

/// Aggregate memory budget for all device-local heaps visible to Hierarchos.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VulkanMemoryBudget {
    pub budget_extension_supported: bool,
    pub device_local_heap_size_bytes: u64,
    pub device_local_budget_bytes: u64,
    pub device_local_usage_bytes: u64,
    pub device_local_available_bytes: u64,
    /// Bytes currently reserved by Hierarchos' Vulkan suballocator across all
    /// memory types. This is useful alongside driver usage to see how much of
    /// the process working set is reusable pooled slack.
    pub hierarchos_reserved_bytes: u64,
    pub heaps: Vec<VulkanMemoryHeapBudget>,
}

impl VulkanMemoryBudget {
    /// Quantize live device-local memory pressure into eight coarse scheduler
    /// contexts. Coarse bins are deliberate: they let the contextual policy
    /// distinguish an idle GPU from a crowded one without fragmenting profile
    /// evidence on tiny driver-usage fluctuations.
    pub fn device_local_pressure_bucket(&self) -> Option<u8> {
        if self.device_local_budget_bytes == 0 {
            return None;
        }
        let scaled = self
            .device_local_usage_bytes
            .saturating_mul(8)
            .checked_div(self.device_local_budget_bytes)
            .unwrap_or(0);
        Some(u8::try_from(scaled.min(7)).unwrap_or(7))
    }
}

unsafe fn enumerate_compute_devices(instance: &Instance) -> Result<Vec<VulkanPhysicalDeviceInfo>> {
    let devices = instance
        .enumerate_physical_devices()
        .map_err(|err| anyhow!("enumerating Vulkan devices: {err:?}"))?;
    let group_count = instance
        .enumerate_physical_device_groups_len()
        .map_err(|err| anyhow!("querying Vulkan physical-device-group count: {err:?}"))?;
    let mut groups = vec![vk::PhysicalDeviceGroupProperties::default(); group_count];
    instance
        .enumerate_physical_device_groups(&mut groups)
        .map_err(|err| anyhow!("enumerating Vulkan physical-device groups: {err:?}"))?;
    let mut result = Vec::new();
    for (index, physical_device) in devices.into_iter().enumerate() {
        let properties = instance.get_physical_device_properties(physical_device);
        let queue_families = instance.get_physical_device_queue_family_properties(physical_device);
        let Some((queue_family_index, _)) = queue_families
            .iter()
            .enumerate()
            .find(|(_, family)| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            continue;
        };
        let name = CStr::from_ptr(properties.device_name.as_ptr())
            .to_string_lossy()
            .into_owned();
        let (device_uuid, driver_uuid) = physical_device_uuids(instance, physical_device);
        let device_group = groups.iter().enumerate().find_map(|(group_index, group)| {
            group
                .physical_devices_as_slice()
                .contains(&physical_device)
                .then_some(VulkanDeviceGroupInfo {
                    group_index,
                    physical_device_count: group.physical_device_count as usize,
                    subset_allocation: group.subset_allocation != vk::FALSE,
                })
        });
        let extension_properties = instance
            .enumerate_device_extension_properties(physical_device)
            .map_err(|err| {
                anyhow!("enumerating Vulkan device extensions for physical device {index}: {err:?}")
            })?;
        let external_buffer =
            external_buffer_capabilities(instance, physical_device, &extension_properties);
        let external_semaphore =
            external_semaphore_capabilities(instance, physical_device, &extension_properties);
        result.push(VulkanPhysicalDeviceInfo {
            index,
            name,
            device_type: format!("{:?}", properties.device_type),
            compute_queue_family_index: queue_family_index as u32,
            device_uuid,
            driver_uuid,
            device_group,
            external_buffer,
            external_semaphore,
        });
    }
    Ok(result)
}

unsafe fn physical_device_uuids(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
) -> (String, String) {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    instance.get_physical_device_properties2(physical_device, &mut properties);
    let format_uuid = |uuid: &[u8; vk::UUID_SIZE]| {
        uuid.iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    (format_uuid(&id.device_uuid), format_uuid(&id.driver_uuid))
}

unsafe fn external_buffer_capabilities(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    extension_properties: &[vk::ExtensionProperties],
) -> VulkanExternalBufferCapabilities {
    let has_extension = |name: &CStr| {
        extension_properties
            .iter()
            .any(|extension| CStr::from_ptr(extension.extension_name.as_ptr()) == name)
    };
    let query = |handle_type: vk::ExternalMemoryHandleTypeFlags| {
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .handle_type(handle_type);
        let mut properties = vk::ExternalBufferProperties::default();
        instance.get_physical_device_external_buffer_properties(
            physical_device,
            &info,
            &mut properties,
        );
        let features = properties
            .external_memory_properties
            .external_memory_features;
        (
            features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE),
            features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
        )
    };
    let (opaque_win32_exportable, opaque_win32_importable) =
        query(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
    let (opaque_fd_exportable, opaque_fd_importable) =
        query(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    VulkanExternalBufferCapabilities {
        opaque_win32_extension_exposed: has_extension(vk::KHR_EXTERNAL_MEMORY_WIN32_NAME),
        opaque_win32_exportable,
        opaque_win32_importable,
        opaque_fd_extension_exposed: has_extension(vk::KHR_EXTERNAL_MEMORY_FD_NAME),
        opaque_fd_exportable,
        opaque_fd_importable,
    }
}

unsafe fn external_semaphore_capabilities(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    extension_properties: &[vk::ExtensionProperties],
) -> VulkanExternalSemaphoreCapabilities {
    let has_extension = |name: &CStr| {
        extension_properties
            .iter()
            .any(|extension| CStr::from_ptr(extension.extension_name.as_ptr()) == name)
    };
    let query = |handle_type: vk::ExternalSemaphoreHandleTypeFlags| {
        let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(handle_type);
        let mut properties = vk::ExternalSemaphoreProperties::default();
        instance.get_physical_device_external_semaphore_properties(
            physical_device,
            &info,
            &mut properties,
        );
        (
            properties
                .external_semaphore_features
                .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE),
            properties
                .external_semaphore_features
                .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE),
        )
    };
    let (opaque_win32_exportable, opaque_win32_importable) =
        query(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
    let (opaque_fd_exportable, opaque_fd_importable) =
        query(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
    VulkanExternalSemaphoreCapabilities {
        opaque_win32_extension_exposed: has_extension(vk::KHR_EXTERNAL_SEMAPHORE_WIN32_NAME),
        opaque_win32_exportable,
        opaque_win32_importable,
        opaque_fd_extension_exposed: has_extension(vk::KHR_EXTERNAL_SEMAPHORE_FD_NAME),
        opaque_fd_exportable,
        opaque_fd_importable,
    }
}

unsafe fn select_physical_device(
    instance: &Instance,
    requested_index: Option<usize>,
) -> Result<(usize, vk::PhysicalDevice, u32, String)> {
    let devices = instance
        .enumerate_physical_devices()
        .map_err(|err| anyhow!("enumerating Vulkan devices: {err:?}"))?;
    let mut candidates = Vec::new();
    for (index, physical_device) in devices.into_iter().enumerate() {
        let properties = instance.get_physical_device_properties(physical_device);
        let queue_families = instance.get_physical_device_queue_family_properties(physical_device);
        let Some((queue_family_index, _)) = queue_families
            .iter()
            .enumerate()
            .find(|(_, family)| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            continue;
        };
        let score = match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
            _ => 0,
        };
        let name = CStr::from_ptr(properties.device_name.as_ptr())
            .to_string_lossy()
            .into_owned();
        candidates.push((
            score,
            index,
            physical_device,
            queue_family_index as u32,
            name,
        ));
    }
    if let Some(requested_index) = requested_index {
        return candidates
            .into_iter()
            .find(|(_, index, _, _, _)| *index == requested_index)
            .map(|(_, index, device, family, name)| (index, device, family, name))
            .with_context(|| {
                format!(
                    "Vulkan physical device index {requested_index} is unavailable or exposes no compute queue"
                )
            });
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates
        .into_iter()
        .next()
        .map(|(_, index, device, family, name)| (index, device, family, name))
        .context("no Vulkan device with a compute queue is available")
}

const DEFAULT_MEMORY_BLOCK_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_SCRATCH_SLAB_BYTES: usize = 16 * 1024 * 1024;
/// Default retention bounds for the reusable host-visible buffer pool.
const DEFAULT_REUSABLE_BUFFER_MAX_ENTRIES: usize = 64;
const DEFAULT_REUSABLE_BUFFER_MAX_BYTES: usize = 64 * 1024 * 1024;
const SCRATCH_SLAB_MIN_ALIGNMENT: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MemoryRange {
    offset: usize,
    size: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScratchMemoryClass {
    DeviceLocal,
    HostVisible,
}

#[derive(Clone, Copy, Debug)]
struct ScratchLeaseToken {
    lease_id: u64,
    slab_id: u64,
    offset: usize,
    span_bytes: usize,
}

struct ScratchBufferSlab {
    id: u64,
    class: ScratchMemoryClass,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_offset: usize,
    allocation_span_bytes: usize,
    capacity_bytes: usize,
    memory_flags: vk::MemoryPropertyFlags,
    free_ranges: Vec<MemoryRange>,
    live_leases: usize,
}

#[derive(Clone, Copy)]
struct ScratchLeaseAllocation {
    token: ScratchLeaseToken,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_offset: usize,
    memory_flags: vk::MemoryPropertyFlags,
}

#[derive(Default)]
struct ScratchBufferArena {
    slabs: Vec<ScratchBufferSlab>,
    next_slab_id: u64,
    next_lease_id: u64,
    slab_allocated: u64,
    lease_allocated: u64,
    lease_reused: u64,
}

impl ScratchBufferArena {
    fn allocate_existing(
        &mut self,
        class: ScratchMemoryClass,
        size_bytes: usize,
        alignment: usize,
        reused: bool,
    ) -> Option<ScratchLeaseAllocation> {
        for index in 0..self.slabs.len() {
            if self.slabs[index].class != class {
                continue;
            }
            let offset =
                take_aligned_range(&mut self.slabs[index].free_ranges, size_bytes, alignment);
            let Some(offset) = offset else {
                continue;
            };
            self.next_lease_id = self.next_lease_id.saturating_add(1).max(1);
            self.lease_allocated = self.lease_allocated.saturating_add(1);
            if reused {
                self.lease_reused = self.lease_reused.saturating_add(1);
            }
            let slab = &mut self.slabs[index];
            slab.live_leases = slab.live_leases.saturating_add(1);
            return Some(ScratchLeaseAllocation {
                token: ScratchLeaseToken {
                    lease_id: self.next_lease_id,
                    slab_id: slab.id,
                    offset,
                    span_bytes: size_bytes,
                },
                buffer: slab.buffer,
                memory: slab.memory,
                memory_offset: slab.memory_offset,
                memory_flags: slab.memory_flags,
            });
        }
        None
    }

    fn push_slab(&mut self, mut slab: ScratchBufferSlab) {
        self.next_slab_id = self.next_slab_id.saturating_add(1).max(1);
        slab.id = self.next_slab_id;
        self.slab_allocated = self.slab_allocated.saturating_add(1);
        self.slabs.push(slab);
    }

    fn release(&mut self, lease: ScratchLeaseToken) {
        let Some(slab) = self.slabs.iter_mut().find(|slab| slab.id == lease.slab_id) else {
            return;
        };
        insert_free_range(
            &mut slab.free_ranges,
            MemoryRange {
                offset: lease.offset,
                size: lease.span_bytes,
            },
        );
        slab.live_leases = slab.live_leases.saturating_sub(1);
    }

    fn stats(&self) -> (usize, usize, usize, usize, u64, u64, u64) {
        let mut capacity_bytes = 0usize;
        let mut free_bytes = 0usize;
        let mut live_leases = 0usize;
        for slab in &self.slabs {
            capacity_bytes = capacity_bytes.saturating_add(slab.capacity_bytes);
            free_bytes = free_bytes.saturating_add(
                slab.free_ranges
                    .iter()
                    .fold(0usize, |total, range| total.saturating_add(range.size)),
            );
            live_leases = live_leases.saturating_add(slab.live_leases);
        }
        (
            self.slabs.len(),
            capacity_bytes,
            free_bytes,
            live_leases,
            self.slab_allocated,
            self.lease_allocated,
            self.lease_reused,
        )
    }
}

struct MemoryBlock {
    memory: vk::DeviceMemory,
    memory_type_index: u32,
    device_mask: u32,
    size_bytes: usize,
    free_ranges: Vec<MemoryRange>,
    live_allocations: usize,
}

#[derive(Clone, Copy)]
struct MemoryLease {
    memory: vk::DeviceMemory,
    offset: usize,
    span_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct MemoryAccountingView {
    reusable_pool_bytes: usize,
    in_flight_bytes: usize,
    pending_retirement_bytes: usize,
    scratch_slab_capacity_bytes: usize,
    completed_unreaped_bytes: usize,
}

#[derive(Default)]
struct MemorySuballocator {
    blocks: Vec<MemoryBlock>,
    live_buffer_count: usize,
    live_buffer_bytes: usize,
    largest_buffer_bytes: usize,
    peak_live_buffer_bytes: usize,
    reserved_bytes: usize,
    buffer_allocations: u64,
    buffer_frees: u64,
    /// Requested bytes of live application-owned buffers with a live host
    /// view (suballocated and dedicated). Scratch leases are excluded because
    /// their slab capacity is reported separately. Maintained on every view
    /// creation and release, not derived from snapshots.
    logical_live_buffer_bytes: usize,
    peak_logical_live_buffer_bytes: usize,
    /// Actual memory held by dedicated allocations (not suballocated).
    dedicated_allocation_bytes: usize,
    dedicated_allocation_count: usize,
    peak_committed_allocation_bytes: usize,
}

impl MemorySuballocator {
    fn allocate(
        &mut self,
        device: &Device,
        memory_type_index: u32,
        device_mask: u32,
        use_device_mask: bool,
        requested_bytes: usize,
        span_bytes: usize,
        alignment: usize,
    ) -> Result<MemoryLease> {
        for index in 0..self.blocks.len() {
            if self.blocks[index].memory_type_index != memory_type_index
                || self.blocks[index].device_mask != device_mask
            {
                continue;
            }
            let lease = {
                let block = &mut self.blocks[index];
                take_aligned_range(&mut block.free_ranges, span_bytes, alignment).map(|offset| {
                    block.live_allocations = block.live_allocations.saturating_add(1);
                    MemoryLease {
                        memory: block.memory,
                        offset,
                        span_bytes,
                    }
                })
            };
            if let Some(lease) = lease {
                self.note_live_allocation(requested_bytes)?;
                return Ok(lease);
            }
        }

        let preferred_block_bytes = memory_block_bytes();
        let block_bytes = if span_bytes > preferred_block_bytes / 2 {
            align_up(span_bytes, 1024 * 1024).context("Vulkan memory block size overflow")?
        } else {
            preferred_block_bytes
        };
        let (memory, actual_block_bytes) = match allocate_memory_block(
            device,
            memory_type_index,
            device_mask,
            use_device_mask,
            block_bytes,
        ) {
            Ok(memory) => (memory, block_bytes),
            Err(primary_err) if block_bytes != span_bytes => {
                let memory = allocate_memory_block(
                    device,
                    memory_type_index,
                    device_mask,
                    use_device_mask,
                    span_bytes,
                )
                .map_err(|exact_err| {
                        anyhow!(
                            "allocating pooled Vulkan memory block ({block_bytes} bytes) failed: {primary_err:#}; exact {span_bytes}-byte retry failed: {exact_err:#}"
                        )
                    })?;
                (memory, span_bytes)
            }
            Err(err) => return Err(err),
        };

        let mut block = MemoryBlock {
            memory,
            memory_type_index,
            device_mask,
            size_bytes: actual_block_bytes,
            free_ranges: vec![MemoryRange {
                offset: 0,
                size: actual_block_bytes,
            }],
            live_allocations: 0,
        };
        let offset = take_aligned_range(&mut block.free_ranges, span_bytes, alignment)
            .context("fresh Vulkan memory block cannot satisfy its requested suballocation")?;
        block.live_allocations = 1;
        self.reserved_bytes = self
            .reserved_bytes
            .checked_add(actual_block_bytes)
            .context("Vulkan reserved-memory byte count overflow")?;
        self.refresh_committed_peak();
        self.note_live_allocation(requested_bytes)?;
        self.blocks.push(block);
        Ok(MemoryLease {
            memory,
            offset,
            span_bytes,
        })
    }

    fn free(
        &mut self,
        device: &Device,
        memory: vk::DeviceMemory,
        offset: usize,
        span_bytes: usize,
        requested_bytes: usize,
    ) {
        let Some(index) = self.blocks.iter().position(|block| block.memory == memory) else {
            return;
        };
        let memory_type_index = self.blocks[index].memory_type_index;
        let device_mask = self.blocks[index].device_mask;
        {
            let block = &mut self.blocks[index];
            insert_free_range(
                &mut block.free_ranges,
                MemoryRange {
                    offset,
                    size: span_bytes,
                },
            );
            block.live_allocations = block.live_allocations.saturating_sub(1);
        }
        self.live_buffer_count = self.live_buffer_count.saturating_sub(1);
        self.live_buffer_bytes = self.live_buffer_bytes.saturating_sub(requested_bytes);
        self.buffer_frees = self.buffer_frees.saturating_add(1);

        if self.blocks[index].live_allocations == 0 {
            let oversized = self.blocks[index].size_bytes > memory_block_bytes();
            let another_empty = self.blocks.iter().enumerate().any(|(other_index, block)| {
                other_index != index
                    && block.memory_type_index == memory_type_index
                    && block.device_mask == device_mask
                    && block.live_allocations == 0
            });
            if oversized || another_empty {
                let block = self.blocks.swap_remove(index);
                self.reserved_bytes = self.reserved_bytes.saturating_sub(block.size_bytes);
                unsafe { device.free_memory(block.memory, None) };
            }
        }
    }

    fn note_logical_alloc(&mut self, bytes: usize) {
        self.logical_live_buffer_bytes = self.logical_live_buffer_bytes.saturating_add(bytes);
        self.peak_logical_live_buffer_bytes = self
            .peak_logical_live_buffer_bytes
            .max(self.logical_live_buffer_bytes);
    }

    fn note_logical_release(&mut self, bytes: usize) {
        self.logical_live_buffer_bytes = self.logical_live_buffer_bytes.saturating_sub(bytes);
    }

    fn note_dedicated_alloc(&mut self, span_bytes: usize) {
        self.dedicated_allocation_count = self.dedicated_allocation_count.saturating_add(1);
        self.dedicated_allocation_bytes = self
            .dedicated_allocation_bytes
            .saturating_add(span_bytes);
        self.refresh_committed_peak();
    }

    fn note_dedicated_free(&mut self, span_bytes: usize) {
        self.dedicated_allocation_count = self.dedicated_allocation_count.saturating_sub(1);
        self.dedicated_allocation_bytes = self
            .dedicated_allocation_bytes
            .saturating_sub(span_bytes);
    }

    fn refresh_committed_peak(&mut self) {
        let committed = self
            .reserved_bytes
            .saturating_add(self.dedicated_allocation_bytes);
        self.peak_committed_allocation_bytes =
            self.peak_committed_allocation_bytes.max(committed);
    }

    fn note_live_allocation(&mut self, requested_bytes: usize) -> Result<()> {
        self.live_buffer_count = self
            .live_buffer_count
            .checked_add(1)
            .context("Vulkan live-buffer count overflow")?;
        self.live_buffer_bytes = self
            .live_buffer_bytes
            .checked_add(requested_bytes)
            .context("Vulkan live-buffer byte count overflow")?;
        self.largest_buffer_bytes = self.largest_buffer_bytes.max(requested_bytes);
        self.peak_live_buffer_bytes = self.peak_live_buffer_bytes.max(self.live_buffer_bytes);
        self.buffer_allocations = self.buffer_allocations.saturating_add(1);
        Ok(())
    }

    fn stats(&self, max_driver_allocation_count: u32, view: MemoryAccountingView) -> VulkanMemoryStats {
        VulkanMemoryStats {
            live_buffer_count: self.live_buffer_count,
            live_buffer_bytes: self.live_buffer_bytes,
            largest_buffer_bytes: self.largest_buffer_bytes,
            peak_live_buffer_bytes: self.peak_live_buffer_bytes,
            driver_allocation_count: self.blocks.len(),
            reserved_bytes: self.reserved_bytes,
            max_driver_allocation_count,
            buffer_allocations_total: self.buffer_allocations,
            buffer_frees_total: self.buffer_frees,
            logical_live_buffer_bytes: self.logical_live_buffer_bytes,
            reusable_pool_bytes: view.reusable_pool_bytes,
            in_flight_bytes: view.in_flight_bytes,
            pending_retirement_bytes: view.pending_retirement_bytes,
            committed_allocation_bytes: self
                .reserved_bytes
                .saturating_add(self.dedicated_allocation_bytes),
            reserved_capacity_bytes: self.reserved_bytes,
            peak_logical_live_buffer_bytes: self.peak_logical_live_buffer_bytes,
            peak_committed_allocation_bytes: self.peak_committed_allocation_bytes,
            dedicated_allocation_bytes: self.dedicated_allocation_bytes,
            scratch_slab_capacity_bytes: view.scratch_slab_capacity_bytes,
            completed_unreaped_bytes: view.completed_unreaped_bytes,
        }
    }

    unsafe fn release_all(&mut self, device: &Device) {
        for block in self.blocks.drain(..) {
            device.free_memory(block.memory, None);
        }
        self.live_buffer_count = 0;
        self.live_buffer_bytes = 0;
        self.reserved_bytes = 0;
        self.logical_live_buffer_bytes = 0;
        self.dedicated_allocation_bytes = 0;
        self.dedicated_allocation_count = 0;
    }
}

/// Explicit bounds for the reusable buffer-allocation pool. Retention is
/// bounded both by entry count and by bytes so pooling cannot grow resident
/// memory without limit. `0` disables retention: every retired allocation is
/// released immediately. `HIERARCHOS_VULKAN_BUFFER_POOL_ENTRIES` accepts
/// `0..=4096` and `HIERARCHOS_VULKAN_BUFFER_POOL_MIB` accepts `0..=1024`;
/// unparsable or out-of-range values fall back to the defaults so an
/// environment value can never request an unbounded pool. The bounds are
/// parsed once when a device is created, not on every recycle.
fn parse_reusable_buffer_pool_limits(entries: Option<&str>, mib: Option<&str>) -> (usize, usize) {
    let entries = entries
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&entries| entries <= 4096)
        .unwrap_or(DEFAULT_REUSABLE_BUFFER_MAX_ENTRIES);
    let bytes = mib
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&mib| mib <= 1024)
        .and_then(|mib| mib.checked_mul(1024 * 1024))
        .unwrap_or(DEFAULT_REUSABLE_BUFFER_MAX_BYTES);
    (entries, bytes)
}

fn reusable_buffer_pool_limits() -> (usize, usize) {
    let entries = std::env::var("HIERARCHOS_VULKAN_BUFFER_POOL_ENTRIES").ok();
    let mib = std::env::var("HIERARCHOS_VULKAN_BUFFER_POOL_MIB").ok();
    parse_reusable_buffer_pool_limits(entries.as_deref(), mib.as_deref())
}

fn memory_block_bytes() -> usize {
    std::env::var("HIERARCHOS_VULKAN_MEMORY_BLOCK_MIB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&mib| (1..=1024).contains(&mib))
        .and_then(|mib| mib.checked_mul(1024 * 1024))
        .unwrap_or(DEFAULT_MEMORY_BLOCK_BYTES)
}

fn scratch_slab_bytes() -> usize {
    std::env::var("HIERARCHOS_VULKAN_SCRATCH_SLAB_MIB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&mib| (1..=1024).contains(&mib))
        .and_then(|mib| mib.checked_mul(1024 * 1024))
        .unwrap_or(DEFAULT_SCRATCH_SLAB_BYTES)
}

fn create_scratch_slab(
    device: &VulkanDevice,
    class: ScratchMemoryClass,
    capacity_bytes: usize,
    preferred: vk::MemoryPropertyFlags,
    fallback: vk::MemoryPropertyFlags,
) -> Result<ScratchBufferSlab> {
    let buffer_info = vk::BufferCreateInfo::default()
        .size(capacity_bytes as u64)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.inner.device.create_buffer(&buffer_info, None) }
        .map_err(|err| anyhow!("creating Vulkan scratch slab buffer: {err:?}"))?;
    let requirements = unsafe { device.inner.device.get_buffer_memory_requirements(buffer) };
    let (memory_type_index, memory_flags) =
        match find_memory_type_prefer(device, requirements.memory_type_bits, preferred, fallback) {
            Ok(selection) => selection,
            Err(err) => {
                unsafe { device.inner.device.destroy_buffer(buffer, None) };
                return Err(err.context("selecting Vulkan scratch slab memory type"));
            }
        };
    let span_bytes = usize::try_from(requirements.size)
        .context("Vulkan scratch slab memory requirement exceeds host usize range")?;
    let alignment = usize::try_from(requirements.alignment)
        .context("Vulkan scratch slab memory alignment exceeds host usize range")?;
    let lease = {
        let mut allocator = device
            .inner
            .memory_allocator
            .lock()
            .map_err(|_| anyhow!("Vulkan memory allocator lock was poisoned"))?;
        match allocator.allocate(
            &device.inner.device,
            memory_type_index,
            device.device_mask,
            device.is_multi_physical_device_logical_device(),
            capacity_bytes,
            span_bytes,
            alignment,
        ) {
            Ok(lease) => lease,
            Err(err) => {
                unsafe { device.inner.device.destroy_buffer(buffer, None) };
                return Err(err.context("allocating Vulkan scratch slab backing memory"));
            }
        }
    };
    if let Err(err) = unsafe {
        device
            .inner
            .device
            .bind_buffer_memory(buffer, lease.memory, lease.offset as u64)
    } {
        if let Ok(mut allocator) = device.inner.memory_allocator.lock() {
            allocator.free(
                &device.inner.device,
                lease.memory,
                lease.offset,
                lease.span_bytes,
                capacity_bytes,
            );
        }
        unsafe { device.inner.device.destroy_buffer(buffer, None) };
        return Err(anyhow!("binding Vulkan scratch slab memory: {err:?}"));
    }
    Ok(ScratchBufferSlab {
        id: 0,
        class,
        buffer,
        memory: lease.memory,
        memory_offset: lease.offset,
        allocation_span_bytes: lease.span_bytes,
        capacity_bytes,
        memory_flags,
        free_ranges: vec![MemoryRange {
            offset: 0,
            size: capacity_bytes,
        }],
        live_leases: 0,
    })
}

fn allocate_memory_block(
    device: &Device,
    memory_type_index: u32,
    device_mask: u32,
    use_device_mask: bool,
    size_bytes: usize,
) -> Result<vk::DeviceMemory> {
    let mut allocation = vk::MemoryAllocateInfo::default()
        .allocation_size(size_bytes as u64)
        .memory_type_index(memory_type_index);
    let mut allocation_flags = vk::MemoryAllocateFlagsInfo::default()
        .flags(vk::MemoryAllocateFlags::DEVICE_MASK)
        .device_mask(device_mask);
    if use_device_mask {
        allocation = allocation.push_next(&mut allocation_flags);
    }
    unsafe { device.allocate_memory(&allocation, None) }.map_err(|err| {
        anyhow!("allocating {size_bytes} bytes of Vulkan memory type {memory_type_index} with device mask 0x{device_mask:08x}: {err:?}")
    })
}

fn take_aligned_range(
    free_ranges: &mut Vec<MemoryRange>,
    size: usize,
    alignment: usize,
) -> Option<usize> {
    if size == 0 || alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    for index in 0..free_ranges.len() {
        let range = free_ranges[index];
        let aligned = align_up(range.offset, alignment)?;
        let padding = aligned.checked_sub(range.offset)?;
        let consumed = padding.checked_add(size)?;
        if consumed > range.size {
            continue;
        }
        let tail_offset = aligned.checked_add(size)?;
        let tail_size = range.size - consumed;
        free_ranges.remove(index);
        if tail_size != 0 {
            free_ranges.insert(
                index,
                MemoryRange {
                    offset: tail_offset,
                    size: tail_size,
                },
            );
        }
        if padding != 0 {
            free_ranges.insert(
                index,
                MemoryRange {
                    offset: range.offset,
                    size: padding,
                },
            );
        }
        return Some(aligned);
    }
    None
}

fn insert_free_range(free_ranges: &mut Vec<MemoryRange>, range: MemoryRange) {
    if range.size == 0 {
        return;
    }
    free_ranges.push(range);
    free_ranges.sort_unstable_by_key(|range| range.offset);
    let mut merged: Vec<MemoryRange> = Vec::with_capacity(free_ranges.len());
    for range in free_ranges.drain(..) {
        if let Some(last) = merged.last_mut() {
            if let Some(last_end) = last.offset.checked_add(last.size) {
                if range.offset <= last_end {
                    let range_end = range.offset.saturating_add(range.size);
                    last.size = last.size.max(range_end.saturating_sub(last.offset));
                    continue;
                }
            }
        }
        merged.push(range);
    }
    *free_ranges = merged;
}

struct GpuBufferAllocation {
    inner: Arc<DeviceInner>,
    device: VulkanDevice,
    buffer: vk::Buffer,
    buffer_offset_bytes: usize,
    memory: vk::DeviceMemory,
    memory_offset: usize,
    allocation_span_bytes: usize,
    size_bytes: usize,
    memory_flags: vk::MemoryPropertyFlags,
    dedicated_memory: bool,
    recycle_on_drop: bool,
    scratch_lease: Option<ScratchLeaseToken>,
}

/// Reference-counted Vulkan storage buffer.
///
/// Cloning a `GpuBuffer` creates another safe view of the same Vulkan buffer
/// and device-memory allocation. The allocation is destroyed only after the
/// final view is dropped. This is the ownership primitive needed for tied
/// parameters such as `lm_head.weight`, which are consumed by multiple graph
/// branches but must retain one physical parameter identity.
/// Only reachable below the graph's training gate or on standalone operators.
/// The private forward-only handle cannot be obtained by standalone callers.
/// Absent buffers have no allocation, region, descriptor or pending clear.
pub(crate) struct ReverseBuffer(Option<GpuBuffer>);

impl ReverseBuffer {
    fn allocate(device: &VulkanDevice, make: impl FnOnce() -> Result<GpuBuffer>) -> Result<Self> {
        Ok(Self((!device.forward_only()).then(make).transpose()?))
    }
    pub(crate) fn zeros_f32(device: &VulkanDevice, len: usize) -> Result<Self> {
        Self::allocate(device, || GpuBuffer::zeros_f32(device, len))
    }
    pub(crate) fn zeros_host_f32(device: &VulkanDevice, len: usize) -> Result<Self> {
        Self::allocate(device, || GpuBuffer::zeros_host_f32(device, len))
    }
    pub(crate) fn zeros_u32(device: &VulkanDevice, len: usize) -> Result<Self> {
        Self::allocate(device, || GpuBuffer::zeros_u32(device, len))
    }
    pub(crate) fn from_u32(device: &VulkanDevice, values: &[u32]) -> Result<Self> {
        Self::allocate(device, || GpuBuffer::from_u32(device, values))
    }
}

impl std::ops::Deref for ReverseBuffer {
    type Target = GpuBuffer;
    fn deref(&self) -> &GpuBuffer {
        self.0.as_ref().expect("missing internal training capability")
    }
}

#[derive(Clone)]
pub struct GpuBuffer {
    allocation: Arc<GpuBufferAllocation>,
}

impl GpuBuffer {
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.allocation.size_bytes
    }

    /// Stable identity of this buffer's allocation.
    ///
    /// Two views of the same parameter - including clones handed to different
    /// graph branches - share this value, while unrelated buffers never do.
    /// Execution-mirror caches key on it so a cached copy can only ever be
    /// reused for the exact parameter it was made from.
    pub(crate) fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.allocation) as usize
    }

    pub(crate) fn belongs_to_device(&self, device: &VulkanDevice) -> bool {
        Arc::ptr_eq(&self.allocation.inner, &device.inner)
    }

    fn into_detached_allocation(self) -> DetachedGpuBufferAllocation {
        let allocation = Arc::try_unwrap(self.allocation).unwrap_or_else(|_| {
            panic!("local Vulkan upload chunk unexpectedly has shared ownership")
        });
        let allocation = std::mem::ManuallyDrop::new(allocation);
        if allocation.scratch_lease.is_none() {
            if let Ok(mut allocator) = allocation.inner.memory_allocator.lock() {
                allocator.note_logical_release(allocation.size_bytes);
            }
        }
        let detached = DetachedGpuBufferAllocation {
            buffer: allocation.buffer,
            memory: allocation.memory,
            memory_offset: allocation.memory_offset,
            allocation_span_bytes: allocation.allocation_span_bytes,
            size_bytes: allocation.size_bytes,
            memory_flags: allocation.memory_flags,
            dedicated_memory: allocation.dedicated_memory,
        };
        let device = unsafe { std::ptr::read(&allocation.device) };
        let inner = unsafe { std::ptr::read(&allocation.inner) };
        drop(device);
        drop(inner);
        detached
    }
}

fn create_exportable_opaque_external_f32_buffer(
    device: &VulkanDevice,
    len: usize,
) -> Result<GpuBuffer> {
    let size_bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .context("opaque external buffer size overflow")?;
    if size_bytes == 0 {
        bail!("opaque external buffer size must be positive");
    }
    if !device.inner.opaque_external_transport_enabled {
        bail!(
            "opaque external buffer allocation requires enabled platform external-memory support"
        );
    }

    let mut external_info = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(platform_external_memory_handle_type());
    let buffer_info = vk::BufferCreateInfo::default()
        .size(size_bytes as u64)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external_info);
    let buffer = unsafe { device.inner.device.create_buffer(&buffer_info, None) }
        .map_err(|err| anyhow!("creating exportable Vulkan storage buffer: {err:?}"))?;
    let requirements = unsafe { device.inner.device.get_buffer_memory_requirements(buffer) };
    let (memory_type_index, memory_flags) = match find_memory_type_prefer(
        device,
        requirements.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::empty(),
    ) {
        Ok(value) => value,
        Err(err) => {
            unsafe { device.inner.device.destroy_buffer(buffer, None) };
            return Err(err.context("selecting exportable Vulkan memory type"));
        }
    };

    let mut export_info = vk::ExportMemoryAllocateInfo::default()
        .handle_types(platform_external_memory_handle_type());
    let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let allocation_info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(memory_type_index)
        .push_next(&mut export_info)
        .push_next(&mut dedicated_info);
    let memory = match unsafe { device.inner.device.allocate_memory(&allocation_info, None) } {
        Ok(memory) => memory,
        Err(err) => {
            unsafe { device.inner.device.destroy_buffer(buffer, None) };
            return Err(anyhow!("allocating exportable Vulkan memory: {err:?}"));
        }
    };
    if let Err(err) = unsafe { device.inner.device.bind_buffer_memory(buffer, memory, 0) } {
        unsafe {
            device.inner.device.free_memory(memory, None);
            device.inner.device.destroy_buffer(buffer, None);
        }
        return Err(anyhow!("binding exportable Vulkan memory: {err:?}"));
    }

    let allocation_span_bytes = usize::try_from(requirements.size)
        .context("exportable Vulkan allocation exceeds host usize range")?;
    if let Ok(mut allocator) = device.inner.memory_allocator.lock() {
        allocator.note_logical_alloc(size_bytes);
        allocator.note_dedicated_alloc(allocation_span_bytes);
    }
    Ok(GpuBuffer {
        allocation: Arc::new(GpuBufferAllocation {
            inner: Arc::clone(&device.inner),
            device: device.clone(),
            buffer,
            buffer_offset_bytes: 0,
            memory,
            memory_offset: 0,
            allocation_span_bytes,
            size_bytes,
            memory_flags,
            dedicated_memory: true,
            recycle_on_drop: false,
            scratch_lease: None,
        }),
    })
}

#[cfg(target_os = "windows")]
fn export_opaque_memory_handle(source: &GpuBuffer) -> Result<OwnedWin32Handle> {
    if !source.allocation.dedicated_memory || source.allocation.memory_offset != 0 {
        bail!("opaque external-memory export requires a dedicated zero-offset allocation");
    }
    let external_memory = ash::khr::external_memory_win32::Device::new(
        &source.allocation.inner.instance,
        &source.allocation.inner.device,
    );
    let info = vk::MemoryGetWin32HandleInfoKHR::default()
        .memory(source.allocation.memory)
        .handle_type(platform_external_memory_handle_type());
    let handle = unsafe { external_memory.get_memory_win32_handle(&info) }
        .map_err(|err| anyhow!("exporting Vulkan opaque Win32 memory handle: {err:?}"))?;
    OwnedWin32Handle::new(handle)
}

#[cfg(unix)]
fn export_opaque_memory_handle(source: &GpuBuffer) -> Result<OwnedFd> {
    if !source.allocation.dedicated_memory || source.allocation.memory_offset != 0 {
        bail!("opaque external-memory export requires a dedicated zero-offset allocation");
    }
    let external_memory = ash::khr::external_memory_fd::Device::new(
        &source.allocation.inner.instance,
        &source.allocation.inner.device,
    );
    let info = vk::MemoryGetFdInfoKHR::default()
        .memory(source.allocation.memory)
        .handle_type(platform_external_memory_handle_type());
    let fd = unsafe { external_memory.get_memory_fd(&info) }
        .map_err(|err| anyhow!("exporting Vulkan opaque memory fd: {err:?}"))?;
    if fd < 0 {
        bail!("Vulkan returned an invalid opaque memory fd {fd}");
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn import_opaque_external_f32_buffer(
    destination: &VulkanDevice,
    source: &GpuBuffer,
    len: usize,
) -> Result<GpuBuffer> {
    let size_bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .context("imported opaque external buffer size overflow")?;
    if size_bytes == 0 || size_bytes > source.allocation.size_bytes {
        bail!(
            "imported opaque external buffer size {size_bytes} is invalid for source capacity {}",
            source.allocation.size_bytes
        );
    }
    if !destination.inner.opaque_external_transport_enabled {
        bail!("opaque external-memory import requires enabled platform external-memory support");
    }

    let mut external_info = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(platform_external_memory_handle_type());
    let buffer_info = vk::BufferCreateInfo::default()
        .size(size_bytes as u64)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external_info);
    let buffer = unsafe { destination.inner.device.create_buffer(&buffer_info, None) }
        .map_err(|err| anyhow!("creating imported Vulkan storage buffer: {err:?}"))?;
    let requirements = unsafe {
        destination
            .inner
            .device
            .get_buffer_memory_requirements(buffer)
    };
    if requirements.size > source.allocation.allocation_span_bytes as u64 {
        unsafe { destination.inner.device.destroy_buffer(buffer, None) };
        bail!(
            "destination external-buffer allocation requirement {} exceeds exported source allocation {}",
            requirements.size,
            source.allocation.allocation_span_bytes
        );
    }

    #[cfg(target_os = "windows")]
    let allocation_result: Result<(vk::DeviceMemory, u32, vk::MemoryPropertyFlags)> = (|| {
        let handle = export_opaque_memory_handle(source)?;
        let external_memory = ash::khr::external_memory_win32::Device::new(
            &destination.inner.instance,
            &destination.inner.device,
        );
        let mut handle_properties = vk::MemoryWin32HandlePropertiesKHR::default();
        unsafe {
            external_memory.get_memory_win32_handle_properties(
                platform_external_memory_handle_type(),
                handle.raw(),
                &mut handle_properties,
            )
        }
        .map_err(|err| anyhow!("querying imported opaque Win32 memory properties: {err:?}"))?;
        let compatible_bits = requirements.memory_type_bits & handle_properties.memory_type_bits;
        let (memory_type_index, memory_flags) = find_memory_type_prefer(
            destination,
            compatible_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )
        .context("selecting imported opaque Win32 memory type")?;
        let mut import_info = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(platform_external_memory_handle_type())
            .handle(handle.raw());
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let allocation_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index)
            .push_next(&mut import_info)
            .push_next(&mut dedicated_info);
        let memory = unsafe {
            destination
                .inner
                .device
                .allocate_memory(&allocation_info, None)
        }
        .map_err(|err| anyhow!("importing opaque Win32 Vulkan memory: {err:?}"))?;
        Ok((memory, memory_type_index, memory_flags))
    })();

    #[cfg(unix)]
    let allocation_result: Result<(vk::DeviceMemory, u32, vk::MemoryPropertyFlags)> = (|| {
        let handle = export_opaque_memory_handle(source)?;
        let external_memory = ash::khr::external_memory_fd::Device::new(
            &destination.inner.instance,
            &destination.inner.device,
        );
        let mut handle_properties = vk::MemoryFdPropertiesKHR::default();
        unsafe {
            external_memory.get_memory_fd_properties(
                platform_external_memory_handle_type(),
                handle.as_raw_fd(),
                &mut handle_properties,
            )
        }
        .map_err(|err| anyhow!("querying imported opaque memory-fd properties: {err:?}"))?;
        let compatible_bits = requirements.memory_type_bits & handle_properties.memory_type_bits;
        let (memory_type_index, memory_flags) = find_memory_type_prefer(
            destination,
            compatible_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )
        .context("selecting imported opaque memory-fd type")?;
        let raw_fd = handle.into_raw_fd();
        let mut import_info = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(platform_external_memory_handle_type())
            .fd(raw_fd);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let allocation_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index)
            .push_next(&mut import_info)
            .push_next(&mut dedicated_info);
        match unsafe {
            destination
                .inner
                .device
                .allocate_memory(&allocation_info, None)
        } {
            Ok(memory) => Ok((memory, memory_type_index, memory_flags)),
            Err(err) => {
                drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
                Err(anyhow!("importing opaque Vulkan memory fd: {err:?}"))
            }
        }
    })();

    let (memory, _memory_type_index, memory_flags) = match allocation_result {
        Ok(value) => value,
        Err(err) => {
            unsafe { destination.inner.device.destroy_buffer(buffer, None) };
            return Err(err);
        }
    };
    if let Err(err) = unsafe {
        destination
            .inner
            .device
            .bind_buffer_memory(buffer, memory, 0)
    } {
        unsafe {
            destination.inner.device.free_memory(memory, None);
            destination.inner.device.destroy_buffer(buffer, None);
        }
        return Err(anyhow!("binding imported opaque Vulkan memory: {err:?}"));
    }

    let allocation_span_bytes = usize::try_from(requirements.size)
        .context("imported Vulkan allocation exceeds host usize range")?;
    if let Ok(mut allocator) = destination.inner.memory_allocator.lock() {
        allocator.note_logical_alloc(size_bytes);
        allocator.note_dedicated_alloc(allocation_span_bytes);
    }
    Ok(GpuBuffer {
        allocation: Arc::new(GpuBufferAllocation {
            inner: Arc::clone(&destination.inner),
            device: destination.clone(),
            buffer,
            buffer_offset_bytes: 0,
            memory,
            memory_offset: 0,
            allocation_span_bytes,
            size_bytes,
            memory_flags,
            dedicated_memory: true,
            recycle_on_drop: false,
            scratch_lease: None,
        }),
    })
}

impl GpuBuffer {
    pub(crate) fn f32_capacity(&self) -> usize {
        self.allocation.size_bytes / std::mem::size_of::<f32>()
    }

    /// Create an independent Vulkan allocation containing the same FP32 payload.
    ///
    /// Unlike `Clone`, which intentionally aliases the same allocation for tied
    /// parameters, this is a device-to-device copy. PEFT uses it when a fresh
    /// `modules_to_save` wrapper needs an adapter-local parameter object without
    /// round-tripping the base tensor through host memory.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn duplicate_f32(&self, len: usize) -> Result<Self> {
        let size_bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .context("Vulkan FP32 duplicate size overflow")?;
        if size_bytes == 0 || size_bytes > self.allocation.size_bytes {
            bail!(
                "Vulkan FP32 duplicate of {size_bytes} bytes is invalid for source capacity {}",
                self.allocation.size_bytes
            );
        }
        let device = self.allocation.device.clone();
        let duplicate = Self::zeros_f32(&device, len)?;
        // A device-to-device snapshot inside a session is just another recorded
        // transfer. Waiting here would split the graph once per tape snapshot.
        if device.has_active_compute_session() {
            let mut commands = device.compute_batch()?;
            commands.copy_f32_range(self, 0, &duplicate, 0, len)?;
            commands.submit()?;
            return Ok(duplicate);
        }
        copy_buffer(&device, self, &duplicate, size_bytes, "duplicate_f32")?;
        Ok(duplicate)
    }

    fn buffer_region_key(&self) -> BufferRegionKey {
        BufferRegionKey {
            buffer: self.allocation.buffer.as_raw(),
            offset: self.allocation.buffer_offset_bytes as u64,
            size: self.allocation.size_bytes as u64,
        }
    }

    fn absolute_buffer_offset(&self, relative_offset: usize) -> Result<usize> {
        self.allocation
            .buffer_offset_bytes
            .checked_add(relative_offset)
            .context("Vulkan buffer-view offset overflow")
    }

    /// Allocate short-lived device scratch as an offset lease inside a
    /// persistent device-local slab `VkBuffer`. The lease is returned only
    /// after every timeline epoch that referenced it has completed.
    pub(crate) fn transient_f32(device: &VulkanDevice, len: usize) -> Result<Self> {
        let size_bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .context("transient Vulkan FP32 buffer size overflow")?;
        device.inner.allocate_scratch_buffer(
            device,
            size_bytes,
            ScratchMemoryClass::DeviceLocal,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        )
    }

    /// Allocate short-lived host-visible FP32 scratch as an offset lease inside
    /// a persistent mapped/readback-capable slab `VkBuffer`.
    pub(crate) fn transient_host_f32(device: &VulkanDevice, len: usize) -> Result<Self> {
        let size_bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .context("transient host-visible Vulkan FP32 buffer size overflow")?;
        device.inner.allocate_scratch_buffer(
            device,
            size_bytes,
            ScratchMemoryClass::HostVisible,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        )
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub fn zeros_f32(device: &VulkanDevice, len: usize) -> Result<Self> {
        Self::zeroed(device, len)
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub fn zeros_u32(device: &VulkanDevice, len: usize) -> Result<Self> {
        Self::zeroed(device, len)
    }

    /// Allocate `len` four-byte elements and leave them zero on the device.
    ///
    /// Zeroing is a direct host memset when the allocation is host-visible, and
    /// otherwise a `vkCmdFillBuffer` deferred to the next command buffer that
    /// binds the buffer. Neither path submits work of its own: on a graph like
    /// DeepSeek V4.1, which allocates hundreds of small intermediates per layer,
    /// a staging copy plus fence wait per zero was the largest single source of
    /// host submission cost. Every path that reads the buffer back or overwrites
    /// it flushes or cancels the pending fill first.
    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    fn zeroed(device: &VulkanDevice, len: usize) -> Result<Self> {
        let size_bytes = len.checked_mul(4).context("buffer size overflow")?;
        let buffer = Self::new(device, size_bytes)?;
        buffer.zero_contents(size_bytes)?;
        Ok(buffer)
    }

    fn zero_contents(&self, size_bytes: usize) -> Result<()> {
        if self
            .allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            return self.zero_mapped(size_bytes);
        }
        self.allocation.device.enqueue_zero_clear(self, size_bytes)
    }

    fn zero_mapped(&self, size_bytes: usize) -> Result<()> {
        if size_bytes > self.allocation.size_bytes {
            bail!(
                "zero fill of {size_bytes} bytes exceeds buffer size {}",
                self.allocation.size_bytes
            );
        }
        let _map_guard = self
            .allocation
            .inner
            .host_memory_map_lock
            .lock()
            .map_err(|_| anyhow!("Vulkan host-memory map lock was poisoned"))?;
        let mapped = unsafe {
            self.allocation.inner.device.map_memory(
                self.allocation.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(|err| anyhow!("mapping Vulkan memory for a zero fill: {err:?}"))?;
        unsafe {
            std::ptr::write_bytes(
                mapped
                    .cast::<u8>()
                    .add(self.allocation.memory_offset)
                    .add(self.allocation.buffer_offset_bytes),
                0,
                size_bytes,
            );
            if !self
                .allocation
                .memory_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                let range = [vk::MappedMemoryRange::default()
                    .memory(self.allocation.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                self.allocation
                    .inner
                    .device
                    .flush_mapped_memory_ranges(&range)
                    .map_err(|err| anyhow!("flushing a mapped Vulkan zero fill: {err:?}"))?;
            }
            self.allocation
                .inner
                .device
                .unmap_memory(self.allocation.memory);
        }
        Ok(())
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub(crate) fn zeros_host_f32(device: &VulkanDevice, len: usize) -> Result<Self> {
        let size_bytes = len.checked_mul(4).context("buffer size overflow")?;
        let buffer = Self::new_host_visible(device, size_bytes)?;
        buffer.write_mapped(bytemuck::cast_slice(&vec![0.0f32; len]))?;
        Ok(buffer)
    }

    /// Allocate a host-visible FP32 transport window without a temporary Rust
    /// heap payload. The cross-adapter streamer overwrites the active range only
    /// after the producer fence has completed.
    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub(crate) fn uninitialized_host_f32(device: &VulkanDevice, len: usize) -> Result<Self> {
        let size_bytes = len.checked_mul(4).context("buffer size overflow")?;
        Self::new_host_visible(device, size_bytes)
    }

    /// Allocate one device-local FP32 transport window on `source` and import
    /// the same opaque allocation into an independent destination VkDevice.
    /// Both returned buffers alias one physical allocation; ownership is moved
    /// between queue families with external-memory barriers and an external
    /// semaphore by the caller.
    pub(crate) fn uninitialized_opaque_external_pair_f32(
        source: &VulkanDevice,
        destination: &VulkanDevice,
        len: usize,
    ) -> Result<(Self, Self)> {
        if !source.opaque_external_transport_candidate_with(destination) {
            bail!(
                "opaque external transport requires independent logical devices with matching Vulkan device/driver UUIDs and enabled platform memory/semaphore support"
            );
        }
        let source_window = create_exportable_opaque_external_f32_buffer(source, len)?;
        let destination_window =
            import_opaque_external_f32_buffer(destination, &source_window, len)?;
        Ok((source_window, destination_window))
    }

    /// Allocate a device-group transport buffer whose resource on every
    /// physical member is bound to the destination view's memory instance.
    /// A replica can therefore DMA its gradient slice directly into memory that
    /// the primary reduction kernels consume, without mapping or copying it on
    /// the CPU. The allocation is accepted only when Vulkan reports COPY_DST
    /// peer-memory support from `source` to the destination memory heap.
    pub(crate) fn uninitialized_device_group_peer_f32(
        destination: &VulkanDevice,
        source: &VulkanDevice,
        len: usize,
    ) -> Result<Self> {
        if !destination.shares_logical_device_with(source)
            || !destination.is_multi_physical_device_logical_device()
        {
            bail!("device-group peer transport requires two views of one multi-physical-device Vulkan logical device");
        }
        if destination.device_mask == source.device_mask {
            bail!(
                "device-group peer transport requires distinct source and destination device masks"
            );
        }
        let size_bytes = len
            .checked_mul(4)
            .context("device-group buffer size overflow")?;
        if size_bytes == 0 {
            bail!("device-group transport buffer size must be positive");
        }
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size_bytes as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { destination.inner.device.create_buffer(&buffer_info, None) }
            .map_err(|err| anyhow!("creating Vulkan device-group transport buffer: {err:?}"))?;
        let requirements = unsafe {
            destination
                .inner
                .device
                .get_buffer_memory_requirements(buffer)
        };
        let memory_properties = unsafe {
            destination
                .inner
                .instance
                .get_physical_device_memory_properties(destination.physical_device)
        };
        let select_memory_type = |required: vk::MemoryPropertyFlags| {
            (0..memory_properties.memory_type_count).find_map(|memory_type_index| {
                if requirements.memory_type_bits & (1 << memory_type_index) == 0 {
                    return None;
                }
                let memory_type = memory_properties.memory_types[memory_type_index as usize];
                if !memory_type.property_flags.contains(required) {
                    return None;
                }
                let peer_features = unsafe {
                    destination
                        .inner
                        .device
                        .get_device_group_peer_memory_features(
                            memory_type.heap_index,
                            source.device_group_local_index,
                            destination.device_group_local_index,
                        )
                };
                peer_features
                    .contains(vk::PeerMemoryFeatureFlags::COPY_DST)
                    .then_some((memory_type_index, memory_type.property_flags))
            })
        };
        let Some((memory_type_index, memory_flags)) =
            select_memory_type(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| select_memory_type(vk::MemoryPropertyFlags::empty()))
        else {
            unsafe { destination.inner.device.destroy_buffer(buffer, None) };
            bail!(
                "Vulkan device-group pair {} -> {} exposes no compatible peer-memory heap with COPY_DST",
                source.physical_device_index,
                destination.physical_device_index
            );
        };

        let mut allocation_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_MASK)
            // subsetAllocation was required when the logical device was built,
            // so allocate only the destination/primary memory instance. Every
            // resource device index below is explicitly rebound to this one
            // instance; allocating the whole group here would duplicate the
            // transport window on every adapter for no benefit.
            .device_mask(destination.device_mask);
        let allocation_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index)
            .push_next(&mut allocation_flags);
        let memory = match unsafe {
            destination
                .inner
                .device
                .allocate_memory(&allocation_info, None)
        } {
            Ok(memory) => memory,
            Err(err) => {
                unsafe { destination.inner.device.destroy_buffer(buffer, None) };
                return Err(anyhow!(
                    "allocating Vulkan device-group transport memory: {err:?}"
                ));
            }
        };

        // Bind every resource device index to the primary/destination memory
        // instance. This is the crucial cross-adapter mapping: source-device
        // transfer commands write the same physical allocation that primary
        // compute descriptors subsequently read.
        let device_indices = vec![
            destination.device_group_local_index;
            destination.inner.device_group_physical_device_count as usize
        ];
        let mut group_bind =
            vk::BindBufferMemoryDeviceGroupInfo::default().device_indices(&device_indices);
        let bind = vk::BindBufferMemoryInfo::default()
            .buffer(buffer)
            .memory(memory)
            .memory_offset(0)
            .push_next(&mut group_bind);
        if let Err(err) = unsafe { destination.inner.device.bind_buffer_memory2(&[bind]) } {
            unsafe {
                destination.inner.device.free_memory(memory, None);
                destination.inner.device.destroy_buffer(buffer, None);
            }
            return Err(anyhow!(
                "binding Vulkan device-group transport memory: {err:?}"
            ));
        }

        let allocation_span_bytes = usize::try_from(requirements.size)
            .context("Vulkan device-group allocation exceeds host usize range")?;
        if let Ok(mut allocator) = destination.inner.memory_allocator.lock() {
            allocator.note_logical_alloc(size_bytes);
            allocator.note_dedicated_alloc(allocation_span_bytes);
        }
        Ok(Self {
            allocation: Arc::new(GpuBufferAllocation {
                inner: Arc::clone(&destination.inner),
                device: destination.clone(),
                buffer,
                buffer_offset_bytes: 0,
                memory,
                memory_offset: 0,
                allocation_span_bytes,
                size_bytes,
                memory_flags,
                dedicated_memory: true,
                recycle_on_drop: false,
                scratch_lease: None,
            }),
        })
    }

    #[cfg_attr(test, track_caller)]
    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub fn from_f32(device: &VulkanDevice, values: &[f32]) -> Result<Self> {
        // Inside a recording session the upload joins the session's command
        // buffer instead of retiring it and waiting. Any later host read
        // retires the session first, so the bytes are visible in order.
        if device.has_active_compute_session() {
            let mut commands = device.compute_batch()?;
            let value = Self::from_f32_in_upload_arena(device, &mut commands, values)?;
            commands.submit()?;
            return Ok(value);
        }
        let buffer = Self::new(
            device,
            values
                .len()
                .checked_mul(4)
                .context("buffer size overflow")?,
        )?;
        buffer.write_f32(values)?;
        Ok(buffer)
    }

    #[cfg_attr(test, track_caller)]
    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub fn from_u32(device: &VulkanDevice, values: &[u32]) -> Result<Self> {
        // Same session rule as `from_f32`: record the copy when the device is
        // already recording, so metadata uploads stop retiring the graph.
        if device.has_active_compute_session() {
            let buffer = Self::new(
                device,
                values
                    .len()
                    .checked_mul(4)
                    .context("buffer size overflow")?,
            )?;
            let mut commands = device.compute_batch()?;
            commands.upload_u32(&buffer, values)?;
            commands.submit()?;
            return Ok(buffer);
        }
        let buffer = Self::new(
            device,
            values
                .len()
                .checked_mul(4)
                .context("buffer size overflow")?,
        )?;
        buffer.write_u32(values)?;
        Ok(buffer)
    }

    pub(crate) fn from_u32_recorded(
        device: &VulkanDevice,
        commands: &mut ComputeBatch,
        values: &[u32],
    ) -> Result<Self> {
        let size_bytes = values
            .len()
            .checked_mul(4)
            .context("buffer size overflow")?;
        let buffer = Self::new(device, size_bytes)?;
        commands.upload_bytes_with_staging(&buffer, bytemuck::cast_slice(values), true)?;
        Ok(buffer)
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub(crate) fn from_f32_recorded(
        device: &VulkanDevice,
        commands: &mut ComputeBatch,
        values: &[f32],
    ) -> Result<Self> {
        let size_bytes = values
            .len()
            .checked_mul(4)
            .context("buffer size overflow")?;
        let buffer = Self::new(device, size_bytes)?;
        if values.iter().any(|value| !value.is_finite()) {
            bail!("refusing to upload non-finite FP32 values");
        }
        commands.upload_bytes_with_staging(&buffer, bytemuck::cast_slice(values), true)?;
        Ok(buffer)
    }

    /// Immutable parameters admitted as a bounded group can share the batch's
    /// reusable host staging arena. Streamed tensors keep from_f32_recorded's
    /// exact-size staging and its existing release boundary.
    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub(crate) fn from_f32_in_upload_arena(
        device: &VulkanDevice,
        commands: &mut ComputeBatch,
        values: &[f32],
    ) -> Result<Self> {
        let size_bytes = values
            .len()
            .checked_mul(4)
            .context("buffer size overflow")?;
        let buffer = Self::new(device, size_bytes)?;
        commands.upload_f32(&buffer, values)?;
        Ok(buffer)
    }

    /// Upload immutable stage metadata into the enclosing compute session.
    /// Staging preserves byte order without retiring earlier GPU work for a
    /// host write. Outside a session the owned batch still submits immediately.
    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    pub(crate) fn from_u32_scheduled(device: &VulkanDevice, values: &[u32]) -> Result<Self> {
        let buffer = Self::new(
            device,
            values
                .len()
                .checked_mul(4)
                .context("buffer size overflow")?,
        )?;
        let mut commands = device.compute_batch()?;
        commands.upload_u32(&buffer, values)?;
        commands.submit()?;
        Ok(buffer)
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    fn new(device: &VulkanDevice, size_bytes: usize) -> Result<Self> {
        Self::new_with_memory(
            device,
            size_bytes,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        )
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    fn new_host_visible(device: &VulkanDevice, size_bytes: usize) -> Result<Self> {
        Self::new_with_memory(
            device,
            size_bytes,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        )
    }

    fn new_recyclable_host_visible(device: &VulkanDevice, size_bytes: usize) -> Result<Self> {
        Self::new_with_memory_policy(
            device,
            size_bytes,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            true,
        )
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    fn new_with_memory(
        device: &VulkanDevice,
        size_bytes: usize,
        preferred: vk::MemoryPropertyFlags,
        fallback: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        Self::new_with_memory_policy(device, size_bytes, preferred, fallback, false)
    }

    #[cfg_attr(all(target_os = "android", debug_assertions), track_caller)]
    fn new_with_memory_policy(
        device: &VulkanDevice,
        size_bytes: usize,
        preferred: vk::MemoryPropertyFlags,
        fallback: vk::MemoryPropertyFlags,
        recycle_on_drop: bool,
    ) -> Result<Self> {
        if size_bytes == 0 {
            bail!("Vulkan storage buffer size must be positive");
        }
        crate::profile::record_buffer_request(size_bytes, recycle_on_drop);
        if recycle_on_drop {
            if let Some(allocation) = device
                .inner
                .acquire_recycled_buffer_allocation(size_bytes, preferred, fallback)?
            {
                crate::profile::record_buffer_recycled(size_bytes);
                if let Ok(mut allocator) = device.inner.memory_allocator.lock() {
                    allocator.note_logical_alloc(allocation.size_bytes);
                }
                return Ok(Self {
                    allocation: Arc::new(GpuBufferAllocation {
                        inner: Arc::clone(&device.inner),
                        device: device.clone(),
                        buffer: allocation.buffer,
                        buffer_offset_bytes: 0,
                        memory: allocation.memory,
                        memory_offset: allocation.memory_offset,
                        allocation_span_bytes: allocation.allocation_span_bytes,
                        size_bytes: allocation.size_bytes,
                        memory_flags: allocation.memory_flags,
                        dedicated_memory: allocation.dedicated_memory,
                        recycle_on_drop: true,
                        scratch_lease: None,
                    }),
                });
            }
        }
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size_bytes as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.inner.device.create_buffer(&buffer_info, None) }
            .map_err(|err| anyhow!("creating Vulkan storage buffer: {err:?}"))?;
        crate::profile::record_vk_buffer(size_bytes);
        let requirements = unsafe { device.inner.device.get_buffer_memory_requirements(buffer) };
        let (memory_type_index, memory_flags) =
            find_memory_type_prefer(device, requirements.memory_type_bits, preferred, fallback)?;
        let span_bytes = usize::try_from(requirements.size)
            .context("Vulkan buffer memory requirement exceeds host usize range")?;
        let alignment = usize::try_from(requirements.alignment)
            .context("Vulkan buffer alignment exceeds host usize range")?;
        let mut allocator = device
            .inner
            .memory_allocator
            .lock()
            .map_err(|_| anyhow!("Vulkan memory allocator lock was poisoned"))?;
        let profile_memory_before = if crate::profile::is_enabled() {
            let stats = allocator.stats(
                unsafe {
                    device
                        .inner
                        .instance
                        .get_physical_device_properties(device.physical_device)
                }
                .limits
                .max_memory_allocation_count,
                MemoryAccountingView::default(),
            );
            Some((stats.driver_allocation_count, stats.reserved_bytes))
        } else {
            None
        };
        let lease = match allocator.allocate(
            &device.inner.device,
            memory_type_index,
            device.device_mask,
            device.is_multi_physical_device_logical_device(),
            size_bytes,
            span_bytes,
            alignment,
        ) {
            Ok(lease) => lease,
            Err(err) => {
                let stats = allocator.stats(
                    unsafe {
                        device
                            .inner
                            .instance
                            .get_physical_device_properties(device.physical_device)
                    }
                    .limits
                    .max_memory_allocation_count,
                    MemoryAccountingView::default(),
                );
                unsafe { device.inner.device.destroy_buffer(buffer, None) };
                return Err(anyhow!(
                    "allocating Vulkan storage for {size_bytes} bytes: {err:#}; allocator has {} live buffers / {} bytes in {} driver allocations / {} reserved bytes (device allocation limit {}). Reduce batch/tape capacity or set HIERARCHOS_VULKAN_MEMORY_BLOCK_MIB to tune arena block size",
                    stats.live_buffer_count,
                    stats.live_buffer_bytes,
                    stats.driver_allocation_count,
                    stats.reserved_bytes,
                    stats.max_driver_allocation_count,
                ));
            }
        };
        let bind_result = {
            let _map_guard = device
                .inner
                .host_memory_map_lock
                .lock()
                .map_err(|_| anyhow!("Vulkan host-memory map lock was poisoned"))?;
            unsafe {
                device
                    .inner
                    .device
                    .bind_buffer_memory(buffer, lease.memory, lease.offset as u64)
            }
        };
        if let Err(err) = bind_result {
            allocator.free(
                &device.inner.device,
                lease.memory,
                lease.offset,
                lease.span_bytes,
                size_bytes,
            );
            unsafe { device.inner.device.destroy_buffer(buffer, None) };
            return Err(anyhow!("binding Vulkan buffer memory: {err:?}"));
        }
        if let Some((count_before, reserved_before)) = profile_memory_before {
            let stats = allocator.stats(
                unsafe {
                    device
                        .inner
                        .instance
                        .get_physical_device_properties(device.physical_device)
                }
                .limits
                .max_memory_allocation_count,
                MemoryAccountingView::default(),
            );
            let driver_bytes = if stats.driver_allocation_count > count_before {
                stats.reserved_bytes.saturating_sub(reserved_before).max(1) as u64
            } else {
                0
            };
            crate::profile::record_buffer_memory(size_bytes, driver_bytes);
        }
        allocator.note_logical_alloc(size_bytes);
        drop(allocator);
        let buffer = Self {
            allocation: Arc::new(GpuBufferAllocation {
                inner: Arc::clone(&device.inner),
                device: device.clone(),
                buffer,
                buffer_offset_bytes: 0,
                memory: lease.memory,
                memory_offset: lease.offset,
                allocation_span_bytes: lease.span_bytes,
                size_bytes,
                memory_flags,
                dedicated_memory: false,
                recycle_on_drop,
                scratch_lease: None,
            }),
        };
        #[cfg(all(target_os = "android", feature = "diagnostics"))]
        android::track(&buffer, std::panic::Location::caller());
        Ok(buffer)
    }

    #[cfg_attr(test, track_caller)]
    pub fn write_f32(&self, values: &[f32]) -> Result<()> {
        if values.iter().any(|value| !value.is_finite()) {
            bail!("refusing to upload non-finite FP32 values");
        }
        self.write_bytes(bytemuck::cast_slice(values))
    }

    #[cfg_attr(test, track_caller)]
    pub fn write_u32(&self, values: &[u32]) -> Result<()> {
        self.write_bytes(bytemuck::cast_slice(values))
    }

    #[cfg_attr(test, track_caller)]
    fn write_bytes(&self, bytes: &[u8]) -> Result<()> {
        let _profile_op = crate::profile::OpGuard::enter("upload");
        if bytes.len() > self.allocation.size_bytes {
            bail!(
                "upload of {} bytes exceeds buffer size {}",
                bytes.len(),
                self.allocation.size_bytes
            );
        }
        if self
            .allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            self.write_mapped(bytes)?;
        } else {
            let device = self.allocation.device.clone();
            // A real upload replaces whatever the buffer held, so a deferred
            // zero fill for it must not be recorded afterwards.
            device.cancel_zero_clear(self);
            // This staging buffer is consumed by one synchronous copy whose
            // wait completes before the staging buffer drops, so it can return
            // to the bounded reuse pool instead of forcing a driver allocation.
            let staging = Self::new_recyclable_host_visible(&device, bytes.len())?;
            staging.write_mapped(bytes)?;
            copy_buffer(&device, &staging, self, bytes.len(), "upload_bytes")?;
        }
        Ok(())
    }

    fn write_mapped(&self, bytes: &[u8]) -> Result<()> {
        self.write_mapped_range(0, bytes)
    }

    fn write_mapped_range(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        // A host write is the newest content for this range, so a deferred zero
        // fill for the buffer must never be recorded after it.
        self.allocation.device.cancel_zero_clear(self);
        let end = offset
            .checked_add(bytes.len())
            .context("mapped upload range overflow")?;
        if end > self.allocation.size_bytes {
            bail!(
                "mapped upload range {offset}..{end} exceeds buffer size {}",
                self.allocation.size_bytes
            );
        }
        let _map_guard = self
            .allocation
            .inner
            .host_memory_map_lock
            .lock()
            .map_err(|_| anyhow!("Vulkan host-memory map lock was poisoned"))?;
        let mapped = unsafe {
            self.allocation.inner.device.map_memory(
                self.allocation.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(|err| anyhow!("mapping Vulkan memory for upload: {err:?}"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                mapped
                    .cast::<u8>()
                    .add(self.allocation.memory_offset)
                    .add(self.allocation.buffer_offset_bytes)
                    .add(offset),
                bytes.len(),
            );
            if !self
                .allocation
                .memory_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                let range = [vk::MappedMemoryRange::default()
                    .memory(self.allocation.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                self.allocation
                    .inner
                    .device
                    .flush_mapped_memory_ranges(&range)
                    .map_err(|err| anyhow!("flushing Vulkan upload memory: {err:?}"))?;
            }
            self.allocation
                .inner
                .device
                .unmap_memory(self.allocation.memory);
        }
        Ok(())
    }

    /// Stable physical identity of this buffer allocation. Clones, tied
    /// aliases and ALBERT-shared parameters return the same value, so callers
    /// can deduplicate logical names onto one optimizer identity.
    pub(crate) fn allocation_identity(&self) -> usize {
        Arc::as_ptr(&self.allocation) as usize
    }

    /// Download one bounded FP32 window starting at `offset`. The staging
    /// allocation is exactly `len` elements, so a full-parameter checkpoint
    /// can stream a large tensor in bounded chunks instead of materializing
    /// the whole tensor on the host.
    #[cfg_attr(test, track_caller)]
    pub fn read_f32_range(&self, offset: usize, len: usize) -> Result<Vec<f32>> {
        let _profile_op = crate::profile::OpGuard::enter("readback");
        #[cfg(test)]
        submission_report::record(std::panic::Location::caller());
        retire_active_compute_session(&self.allocation.device)?;
        let end = offset
            .checked_add(len)
            .context("read range offset/length overflow")?;
        let bytes = end.checked_mul(4).context("read range size overflow")?;
        if bytes > self.allocation.size_bytes {
            bail!(
                "read range {offset}..{end} ({} bytes) exceeds buffer size {}",
                bytes,
                self.allocation.size_bytes
            );
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let device = self.allocation.device.clone();
        // Synchronous staging: the wait below finishes before this buffer is
        // dropped, so a retired allocation can be pooled safely.
        let staging = Self::new_recyclable_host_visible(&device, len * 4)?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.readback_f32_range(self, offset, &staging, 0, len)?;
        commands.submit()?;
        staging.read_mapped_f32(len)
    }

    /// Upload one bounded FP32 window starting at `offset` without replacing
    /// the rest of the buffer. A full-training checkpoint restore uses this to
    /// stream weights and optimizer moments in chunks.
    #[cfg_attr(test, track_caller)]
    pub fn write_f32_range(&self, offset: usize, values: &[f32]) -> Result<()> {
        let _profile_op = crate::profile::OpGuard::enter("upload");
        if values.iter().any(|value| !value.is_finite()) {
            bail!("refusing to upload non-finite FP32 values");
        }
        let bytes = values
            .len()
            .checked_mul(4)
            .context("range upload size overflow")?;
        let offset_bytes = offset
            .checked_mul(4)
            .context("range upload offset overflow")?;
        let end = offset_bytes
            .checked_add(bytes)
            .context("range upload range overflow")?;
        if end > self.allocation.size_bytes {
            bail!(
                "range upload {offset_bytes}..{end} exceeds buffer size {}",
                self.allocation.size_bytes
            );
        }
        if values.is_empty() {
            return Ok(());
        }
        if self
            .allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            return self.write_mapped_range(offset_bytes, bytemuck::cast_slice(values));
        }
        let device = self.allocation.device.clone();
        device.cancel_zero_clear(self);
        // Synchronous staging: submit waits before the buffer drops.
        let staging = Self::new_recyclable_host_visible(&device, bytes)?;
        staging.write_mapped(bytemuck::cast_slice(values))?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&staging, 0, self, offset, values.len())?;
        commands.submit()
    }

    /// Upload several FP32 buffers with one bounded submission per chunk.
    ///
    /// Every value is validated before any buffer is touched. Each chunk is
    /// written into one recyclable host-visible staging buffer and recorded as
    /// ordered buffer-to-buffer copies in a single `ComputeBatch`. The bytes
    /// written and the per-buffer offsets are identical to calling
    /// `write_f32` on each item in order; only the number of submissions and
    /// host waits changes.
    #[cfg_attr(test, track_caller)]
    pub fn write_many_f32(items: &[(&GpuBuffer, &[f32])]) -> Result<()> {
        #[cfg(test)]
        submission_report::record(std::panic::Location::caller());
        const MAX_BATCHED_UPLOAD_BYTES: usize = 16 * 1024 * 1024;
        if items.is_empty() {
            return Ok(());
        }
        let device = items[0].0.allocation.device.clone();
        for (buffer, values) in items {
            if !buffer.belongs_to_device(&device) {
                bail!("batched upload mixes buffers from different Vulkan devices");
            }
            let bytes = values
                .len()
                .checked_mul(4)
                .context("batched upload size overflow")?;
            if bytes > buffer.allocation.size_bytes {
                bail!(
                    "batched upload of {bytes} bytes exceeds buffer size {}",
                    buffer.allocation.size_bytes
                );
            }
            if values.iter().any(|value| !value.is_finite()) {
                bail!("refusing to upload non-finite FP32 values");
            }
        }
        let _profile_op = crate::profile::OpGuard::enter("upload");
        let mut index = 0usize;
        let mut item_offset = 0usize;
        while index < items.len() {
            // One chunk carries whole tensors up to the bound and splits a
            // single larger tensor across consecutive chunks. Each plan
            // entry is (destination buffer, source slice, destination
            // float offset, staging byte offset).
            let mut plan: Vec<(&GpuBuffer, &[f32], usize, usize)> = Vec::new();
            let mut chunk_bytes = 0usize;
            let mut scan_index = index;
            let mut scan_offset = item_offset;
            while scan_index < items.len() && chunk_bytes < MAX_BATCHED_UPLOAD_BYTES {
                let (buffer, values) = items[scan_index];
                let remaining = &values[scan_offset..];
                if remaining.is_empty() {
                    scan_index += 1;
                    scan_offset = 0;
                    continue;
                }
                let room = MAX_BATCHED_UPLOAD_BYTES - chunk_bytes;
                let take = remaining.len().min(room / 4);
                plan.push((buffer, &remaining[..take], scan_offset, chunk_bytes));
                chunk_bytes += take * 4;
                if take == remaining.len() {
                    scan_index += 1;
                    scan_offset = 0;
                } else {
                    scan_offset += take;
                }
            }
            if chunk_bytes > 0 {
                let staging = Self::new_recyclable_host_visible(&device, chunk_bytes)?;
                for (_, slice, _, staging_offset) in &plan {
                    staging.write_mapped_range(*staging_offset, bytemuck::cast_slice(*slice))?;
                }
                let mut commands = ComputeBatch::new(&device)?;
                for (buffer, slice, destination_offset, staging_offset) in &plan {
                    commands.copy_f32_range(
                        &staging,
                        staging_offset / 4,
                        buffer,
                        *destination_offset,
                        slice.len(),
                    )?;
                }
                // Copies do not pass through upload_bytes_with_staging; report
                // the same transferred bytes for profile attribution.
                commands.upload_bytes = commands.upload_bytes.saturating_add(chunk_bytes);
                commands.submit()?;
            }
            index = scan_index;
            item_offset = scan_offset;
            if index >= items.len() {
                break;
            }
        }
        Ok(())
    }

    #[cfg_attr(test, track_caller)]
    pub fn read_f32(&self, len: usize) -> Result<Vec<f32>> {
        let _profile_op = crate::profile::OpGuard::enter("readback");
        #[cfg(test)]
        submission_report::record(std::panic::Location::caller());
        // A session's stages are recorded, not submitted; a host read must see
        // them before it can report anything.
        retire_active_compute_session(&self.allocation.device)?;
        let bytes = len.checked_mul(4).context("read size overflow")?;
        if bytes > self.allocation.size_bytes {
            bail!(
                "read of {bytes} bytes exceeds buffer size {}",
                self.allocation.size_bytes
            );
        }
        if self
            .allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            return self.read_mapped_f32(len);
        }
        let device = self.allocation.device.clone();
        let staging = Self::new_recyclable_host_visible(&device, bytes)?;
        copy_buffer(&device, self, &staging, bytes, "read_f32")?;
        staging.read_mapped_f32(len)
    }

    /// Download several device-resident FP32 spans with one submission.
    ///
    /// [`Self::read_f32`] on a device-local buffer costs its own staging
    /// allocation, ``ComputeBatch``, queue submission and fence wait. The
    /// optimizer boundary reads hundreds of small adapter spans per step, so
    /// callers that already know every span group them here: all copies are
    /// recorded into one batch, submitted once, and the single host-visible
    /// slab is mapped once. The values are the same bytes a sequence of
    /// individual reads would return; only the number of submissions changes.
    #[cfg_attr(test, track_caller)]
    pub fn read_many_f32(items: &[(&GpuBuffer, usize)]) -> Result<Vec<Vec<f32>>> {
        let _profile_op = crate::profile::OpGuard::enter("batched_readback");
        #[cfg(test)]
        submission_report::record(std::panic::Location::caller());
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let device = items[0].0.allocation.device.clone();
        let mut total = 0usize;
        for (buffer, len) in items {
            if !buffer.belongs_to_device(&device) {
                bail!("batched read mixes buffers from different Vulkan devices");
            }
            let bytes = len.checked_mul(4).context("batched read size overflow")?;
            if bytes > buffer.allocation.size_bytes {
                bail!(
                    "batched read of {bytes} bytes exceeds buffer size {}",
                    buffer.allocation.size_bytes
                );
            }
            total = total
                .checked_add(*len)
                .context("batched read length overflow")?;
        }
        let slab_bytes = total.checked_mul(4).context("batched read size overflow")?;
        // The slab is fully read out before this call returns in every path
        // (the session slice and the standalone batch both wait), so a retired
        // allocation can return to the bounded pool.
        let slab = Self::new_recyclable_host_visible(&device, slab_bytes)?;
        // If this thread already has a matching recording session, put the
        // copies in that command buffer and retire it once. The old path
        // retired first and then allocated a second batch for the copies, so
        // every gathered read paid two submissions and two fence waits. The
        // copies carry their own compute->transfer and transfer->host
        // barriers; the one retirement below is the same host-visibility
        // boundary the old first retirement provided.
        let active = ACTIVE_COMPUTE_SESSION.with(|session| session.get());
        let mut submitted_session = false;
        if !active.is_null() {
            // SAFETY: the thread-local pointer is live until its scope finishes.
            let session = unsafe { &mut *active };
            if Arc::ptr_eq(&session.device.inner, &device.inner) {
                let mut offset = 0usize;
                for (buffer, len) in items {
                    session
                        .batch
                        .readback_f32_range(buffer, 0, &slab, offset, *len)?;
                    offset += *len;
                }
                session.batch.submit_and_restart()?;
                submitted_session = true;
            }
        }
        if !submitted_session {
            // A host read must observe work from another device's session (or
            // no session at all) before the separate read batch is recorded.
            retire_active_compute_session(&device)?;
            let mut commands = ComputeBatch::new(&device)?;
            let mut offset = 0usize;
            for (buffer, len) in items {
                commands.readback_f32_range(buffer, 0, &slab, offset, *len)?;
                offset += *len;
            }
            commands.submit()?;
        }
        let all = slab.read_mapped_f32(total)?;
        let mut out = Vec::with_capacity(items.len());
        let mut cursor = 0usize;
        for (_, len) in items {
            out.push(all[cursor..cursor + *len].to_vec());
            cursor += *len;
        }
        Ok(out)
    }

    #[cfg_attr(test, track_caller)]
    pub fn read_u32(&self, len: usize) -> Result<Vec<u32>> {
        let _profile_op = crate::profile::OpGuard::enter("readback");
        #[cfg(test)]
        submission_report::record(std::panic::Location::caller());
        retire_active_compute_session(&self.allocation.device)?;
        let bytes = len.checked_mul(4).context("read size overflow")?;
        if bytes > self.allocation.size_bytes {
            bail!(
                "read of {bytes} bytes exceeds buffer size {}",
                self.allocation.size_bytes
            );
        }
        if self
            .allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            return self.read_mapped_u32(len);
        }
        let device = self.allocation.device.clone();
        let staging = Self::new_recyclable_host_visible(&device, bytes)?;
        copy_buffer(&device, self, &staging, bytes, "read_u32")?;
        staging.read_mapped_u32(len)
    }

    fn read_mapped_f32(&self, len: usize) -> Result<Vec<f32>> {
        let _map_guard = self
            .allocation
            .inner
            .host_memory_map_lock
            .lock()
            .map_err(|_| anyhow!("Vulkan host-memory map lock was poisoned"))?;
        let mapped = unsafe {
            self.allocation.inner.device.map_memory(
                self.allocation.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(|err| anyhow!("mapping Vulkan memory for readback: {err:?}"))?;
        let mut values = vec![0.0f32; len];
        unsafe {
            if !self
                .allocation
                .memory_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                let range = [vk::MappedMemoryRange::default()
                    .memory(self.allocation.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                self.allocation
                    .inner
                    .device
                    .invalidate_mapped_memory_ranges(&range)
                    .map_err(|err| anyhow!("invalidating Vulkan readback memory: {err:?}"))?;
            }
            std::ptr::copy_nonoverlapping(
                mapped
                    .cast::<u8>()
                    .add(self.allocation.memory_offset)
                    .add(self.allocation.buffer_offset_bytes)
                    .cast::<f32>(),
                values.as_mut_ptr(),
                len,
            );
            self.allocation
                .inner
                .device
                .unmap_memory(self.allocation.memory);
        }
        Ok(values)
    }

    fn read_mapped_u32(&self, len: usize) -> Result<Vec<u32>> {
        let _map_guard = self
            .allocation
            .inner
            .host_memory_map_lock
            .lock()
            .map_err(|_| anyhow!("Vulkan host-memory map lock was poisoned"))?;
        let mapped = unsafe {
            self.allocation.inner.device.map_memory(
                self.allocation.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(|err| anyhow!("mapping Vulkan memory for readback: {err:?}"))?;
        let mut values = vec![0u32; len];
        unsafe {
            if !self
                .allocation
                .memory_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                let range = [vk::MappedMemoryRange::default()
                    .memory(self.allocation.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                self.allocation
                    .inner
                    .device
                    .invalidate_mapped_memory_ranges(&range)
                    .map_err(|err| anyhow!("invalidating Vulkan readback memory: {err:?}"))?;
            }
            std::ptr::copy_nonoverlapping(
                mapped
                    .cast::<u8>()
                    .add(self.allocation.memory_offset)
                    .add(self.allocation.buffer_offset_bytes)
                    .cast::<u32>(),
                values.as_mut_ptr(),
                len,
            );
            self.allocation
                .inner
                .device
                .unmap_memory(self.allocation.memory);
        }
        Ok(values)
    }

    /// Copy a bounded FP32 payload directly between two host-visible Vulkan
    /// allocations, including allocations owned by different logical devices.
    /// This is the CPU transport seam used by cross-adapter gradient streaming:
    /// no model-sized host snapshot or per-chunk heap `Vec<f32>` is created.
    pub(crate) fn copy_host_visible_f32_to(&self, dst: &Self, len: usize) -> Result<()> {
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .context("host-visible Vulkan copy size overflow")?;
        if bytes == 0 || bytes > self.allocation.size_bytes || bytes > dst.allocation.size_bytes {
            bail!(
                "host-visible Vulkan copy of {bytes} bytes exceeds source/destination capacities {}/{}",
                self.allocation.size_bytes,
                dst.allocation.size_bytes
            );
        }
        if !self
            .allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            || !dst
                .allocation
                .memory_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            bail!("cross-device host copy requires host-visible source and destination buffers");
        }

        if Arc::ptr_eq(&self.allocation.inner, &dst.allocation.inner) {
            let _map_guard = self
                .allocation
                .inner
                .host_memory_map_lock
                .lock()
                .map_err(|_| anyhow!("Vulkan host-memory map lock was poisoned"))?;
            return self.copy_host_visible_f32_to_locked(dst, bytes);
        }

        // Cross-adapter gradient transport can run in both directions. Acquire
        // the two device-owned map locks in a stable address order so concurrent
        // opposing copies cannot deadlock while each keeps both VkDeviceMemory
        // mappings alive for the duration of the memcpy.
        let source_key = Arc::as_ptr(&self.allocation.inner) as usize;
        let destination_key = Arc::as_ptr(&dst.allocation.inner) as usize;
        if source_key < destination_key {
            let _source_guard = self
                .allocation
                .inner
                .host_memory_map_lock
                .lock()
                .map_err(|_| anyhow!("Vulkan source host-memory map lock was poisoned"))?;
            let _destination_guard = dst
                .allocation
                .inner
                .host_memory_map_lock
                .lock()
                .map_err(|_| anyhow!("Vulkan destination host-memory map lock was poisoned"))?;
            self.copy_host_visible_f32_to_locked(dst, bytes)
        } else {
            let _destination_guard = dst
                .allocation
                .inner
                .host_memory_map_lock
                .lock()
                .map_err(|_| anyhow!("Vulkan destination host-memory map lock was poisoned"))?;
            let _source_guard = self
                .allocation
                .inner
                .host_memory_map_lock
                .lock()
                .map_err(|_| anyhow!("Vulkan source host-memory map lock was poisoned"))?;
            self.copy_host_visible_f32_to_locked(dst, bytes)
        }
    }

    fn copy_host_visible_f32_to_locked(&self, dst: &Self, bytes: usize) -> Result<()> {
        debug_assert!(bytes > 0);

        if Arc::ptr_eq(&self.allocation.inner, &dst.allocation.inner)
            && self.allocation.memory == dst.allocation.memory
        {
            let mapped = unsafe {
                self.allocation.inner.device.map_memory(
                    self.allocation.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
            }
            .map_err(|err| anyhow!("mapping shared Vulkan memory for host copy: {err:?}"))?;
            let copy_result = unsafe {
                if !self
                    .allocation
                    .memory_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
                {
                    let ranges = [vk::MappedMemoryRange::default()
                        .memory(self.allocation.memory)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)];
                    self.allocation
                        .inner
                        .device
                        .invalidate_mapped_memory_ranges(&ranges)
                        .map_err(|err| anyhow!("invalidating shared host-copy memory: {err:?}"))?;
                }
                std::ptr::copy(
                    mapped
                        .cast::<u8>()
                        .add(self.allocation.memory_offset)
                        .add(self.allocation.buffer_offset_bytes),
                    mapped
                        .cast::<u8>()
                        .add(dst.allocation.memory_offset)
                        .add(dst.allocation.buffer_offset_bytes),
                    bytes,
                );
                if !dst
                    .allocation
                    .memory_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
                {
                    let ranges = [vk::MappedMemoryRange::default()
                        .memory(dst.allocation.memory)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)];
                    dst.allocation
                        .inner
                        .device
                        .flush_mapped_memory_ranges(&ranges)
                        .map_err(|err| anyhow!("flushing shared host-copy memory: {err:?}"))?;
                }
                Ok::<(), anyhow::Error>(())
            };
            unsafe {
                self.allocation
                    .inner
                    .device
                    .unmap_memory(self.allocation.memory);
            }
            return copy_result;
        }

        let source_mapped = unsafe {
            self.allocation.inner.device.map_memory(
                self.allocation.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(|err| anyhow!("mapping Vulkan source memory for cross-device copy: {err:?}"))?;
        let destination_mapped = match unsafe {
            dst.allocation.inner.device.map_memory(
                dst.allocation.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )
        } {
            Ok(mapped) => mapped,
            Err(err) => {
                unsafe {
                    self.allocation
                        .inner
                        .device
                        .unmap_memory(self.allocation.memory);
                }
                return Err(anyhow!(
                    "mapping Vulkan destination memory for cross-device copy: {err:?}"
                ));
            }
        };

        let copy_result = unsafe {
            if !self
                .allocation
                .memory_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                let ranges = [vk::MappedMemoryRange::default()
                    .memory(self.allocation.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                self.allocation
                    .inner
                    .device
                    .invalidate_mapped_memory_ranges(&ranges)
                    .map_err(|err| anyhow!("invalidating cross-device source memory: {err:?}"))?;
            }
            std::ptr::copy_nonoverlapping(
                source_mapped
                    .cast::<u8>()
                    .add(self.allocation.memory_offset)
                    .add(self.allocation.buffer_offset_bytes),
                destination_mapped
                    .cast::<u8>()
                    .add(dst.allocation.memory_offset)
                    .add(dst.allocation.buffer_offset_bytes),
                bytes,
            );
            if !dst
                .allocation
                .memory_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                let ranges = [vk::MappedMemoryRange::default()
                    .memory(dst.allocation.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                dst.allocation
                    .inner
                    .device
                    .flush_mapped_memory_ranges(&ranges)
                    .map_err(|err| anyhow!("flushing cross-device destination memory: {err:?}"))?;
            }
            Ok::<(), anyhow::Error>(())
        };
        unsafe {
            dst.allocation
                .inner
                .device
                .unmap_memory(dst.allocation.memory);
            self.allocation
                .inner
                .device
                .unmap_memory(self.allocation.memory);
        }
        copy_result
    }

    pub fn is_device_local(&self) -> bool {
        self.allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    pub fn shares_allocation_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.allocation, &other.allocation)
    }

    /// Actual byte overlap, including distinct views into a shared scratch slab.
    pub(crate) fn overlaps_storage_with(&self, other: &Self) -> bool {
        if !Arc::ptr_eq(&self.allocation.inner, &other.allocation.inner)
            || self.allocation.memory != other.allocation.memory
        {
            return false;
        }
        let first = self
            .allocation
            .memory_offset
            .saturating_add(self.allocation.buffer_offset_bytes);
        let second = other
            .allocation
            .memory_offset
            .saturating_add(other.allocation.buffer_offset_bytes);
        first < second.saturating_add(other.allocation.size_bytes)
            && second < first.saturating_add(self.allocation.size_bytes)
    }
}

impl Drop for GpuBufferAllocation {
    fn drop(&mut self) {
        if let Some(lease) = self.scratch_lease {
            let waits = self.inner.take_scratch_lease_timeline_uses(lease.lease_id);
            self.inner
                .retire_scratch_lease_after_timelines(lease, waits);
            return;
        }
        if let Ok(mut allocator) = self.inner.memory_allocator.lock() {
            allocator.note_logical_release(self.size_bytes);
        }
        if self.recycle_on_drop {
            let waits = self.inner.take_buffer_timeline_uses(self.buffer);
            self.inner.retire_recyclable_buffer_after_timelines(
                DetachedGpuBufferAllocation {
                    buffer: self.buffer,
                    memory: self.memory,
                    memory_offset: self.memory_offset,
                    allocation_span_bytes: self.allocation_span_bytes,
                    size_bytes: self.size_bytes,
                    memory_flags: self.memory_flags,
                    dedicated_memory: self.dedicated_memory,
                },
                waits,
            );
            return;
        }
        let waits = self.inner.take_buffer_timeline_uses(self.buffer);
        if !waits.is_empty() {
            self.inner.retire_bound_buffer_after_timelines(
                DetachedGpuBufferAllocation {
                    buffer: self.buffer,
                    memory: self.memory,
                    memory_offset: self.memory_offset,
                    allocation_span_bytes: self.allocation_span_bytes,
                    size_bytes: self.size_bytes,
                    memory_flags: self.memory_flags,
                    dedicated_memory: self.dedicated_memory,
                },
                waits,
            );
            return;
        }
        unsafe {
            self.inner.device.destroy_buffer(self.buffer, None);
        }
        if self.dedicated_memory {
            unsafe { self.inner.device.free_memory(self.memory, None) };
            if let Ok(mut allocator) = self.inner.memory_allocator.lock() {
                allocator.note_dedicated_free(self.allocation_span_bytes);
            }
            return;
        }
        if let Ok(mut allocator) = self.inner.memory_allocator.lock() {
            allocator.free(
                &self.inner.device,
                self.memory,
                self.memory_offset,
                self.allocation_span_bytes,
                self.size_bytes,
            );
        }
    }
}

fn find_memory_type_prefer(
    device: &VulkanDevice,
    type_bits: u32,
    preferred: vk::MemoryPropertyFlags,
    fallback: vk::MemoryPropertyFlags,
) -> Result<(u32, vk::MemoryPropertyFlags)> {
    let properties = unsafe {
        device
            .inner
            .instance
            .get_physical_device_memory_properties(device.physical_device)
    };
    let mut fallback_match = None;
    for index in 0..properties.memory_type_count {
        let supported = type_bits & (1 << index) != 0;
        let flags = properties.memory_types[index as usize].property_flags;
        if supported && flags.contains(preferred) {
            return Ok((index, flags));
        }
        if supported && flags.contains(fallback) && fallback_match.is_none() {
            fallback_match = Some((index, flags));
        }
    }
    fallback_match.with_context(|| {
        format!("no Vulkan memory type satisfies preferred {preferred:?} or fallback {fallback:?}")
    })
}

#[cfg_attr(test, track_caller)]
fn copy_buffer(
    device: &VulkanDevice,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    size_bytes: usize,
    label: &'static str,
) -> Result<()> {
    // Attribute the retirement to the caller that requested the copy. A fixed
    // per-operation label hid whether uploads came from model construction, a
    // tape snapshot or a readback funnel.
    let _ = label;
    let mut commands = ComputeBatch::new(device)?;
    // A source that was zeroed but never dispatched on must be filled before
    // the copy reads it, or the readback would return uninitialized memory.
    device.drain_pending_clears(&mut commands, &[src, dst])?;
    let regions = [vk::BufferCopy::default()
        .src_offset(src.allocation.buffer_offset_bytes as u64)
        .dst_offset(dst.allocation.buffer_offset_bytes as u64)
        .size(size_bytes as u64)];
    commands.inner.with_command_pool_host_access(|| unsafe {
        commands.inner.device.cmd_copy_buffer(
            commands.command_buffer,
            src.allocation.buffer,
            dst.allocation.buffer,
            &regions,
        );
    })?;
    commands.submit()
}

pub(crate) struct ComputeBatch {
    #[cfg(target_os = "android")]
    android_dispatches: Vec<serde_json::Value>,
    inner: Arc<DeviceInner>,
    device: VulkanDevice,
    command_buffer: vk::CommandBuffer,
    descriptor_pools: Vec<DescriptorPoolArenaChunk>,
    descriptor_set_cache: HashMap<DescriptorSetCacheKey, vk::DescriptorSet>,
    descriptor_sets_allocated: usize,
    dispatch_count: usize,
    shader_barrier_count: usize,
    pipeline_bind_count: usize,
    descriptor_bind_count: usize,
    push_constant_write_count: usize,
    upload_count: usize,
    upload_bytes: usize,
    upload_arena: UploadArenaStorage,
    recyclable_buffer_keepalives: HashMap<u64, GpuBuffer>,
    /// Every buffer this command buffer binds, held until it retires.
    ///
    /// Bounds are checked against the owner's capacity, but the allocation
    /// itself can be released by the host as soon as the last `GpuBuffer`
    /// clone goes away. Per-stage submission made that safe because the wait
    /// preceded every drop; a layer session records a whole layer first, so an
    /// allocation another recorded dispatch still reads would be freed and its
    /// memory handed to a later allocation. Keeping the bound buffers here (the
    /// batch outlives submission until the wait completes) removes that
    /// lifetime assumption without changing any arithmetic.
    bound_buffer_keepalives: HashMap<usize, GpuBuffer>,
    scratch_lease_keepalives: HashMap<u64, GpuBuffer>,
    bound_pipeline: Option<vk::Pipeline>,
    bound_descriptor_pipeline_layout: Option<PipelineLayoutSignature>,
    bound_descriptor_layout: Option<DescriptorLayoutSignature>,
    bound_descriptor_set: Option<vk::DescriptorSet>,
    bound_descriptor_buffers: Vec<BufferRegionKey>,
    pushed_constant_layout: Option<PipelineLayoutSignature>,
    pushed_constants: Vec<u8>,
    pending_shader_buffers: PendingRegionSet,
    pending_shader_reads: PendingRegionSet,
    pending_shader_writes: PendingRegionSet,
    /// Set by `shader_barrier` and cleared by the next recorded dispatch, so the
    /// kernel profiler can label a bracket as following a barrier.
    barrier_since_last_dispatch: bool,
    dispatch_dependency_trace: Option<DispatchDependencyTrace>,
    kernel_timestamp_profile: Option<KernelTimestampProfile>,
    /// Authoritative scheduling configuration for this recording stream. It is
    /// resolved once when the stream is created and carried across every
    /// submission retirement, so one stream never mixes policies.
    watchdog_policy: WatchdogSubmissionPolicy,
    /// Whether this batch actually slices. The plain constructor leaves it
    /// false; the training-path constructor enables it from the policy.
    watchdog_submission_slicing: bool,
    /// Synchronization route for this batch's next submission. The default is
    /// a host-consumption boundary; the deferred slice path installs a permit
    /// issued by the device drain authority.
    submission_lifecycle: SubmissionLifecycle,
    /// Dispatches recorded since the last retirement. Separate from
    /// `dispatch_count`, which reports the whole recorded stream.
    dispatches_since_submission: usize,
    /// Exact per-operation membership of the dispatches this command buffer
    /// recorded, populated only while attribution is enabled. Passed to the
    /// profile submission event so a mixed submission is never assigned to one
    /// operation class.
    profile_membership: Vec<(&'static str, u64)>,
    /// This command buffer belongs to a layer session, which retires it. A
    /// retirement therefore never tries to retire the session ahead of itself,
    /// and the replacement buffer inherits the mark.
    session_owned: bool,
    finished: bool,
}

/// The structural counters of one recorded stream, carried across a watchdog
/// retirement so a caller (or a validation probe) still sees what it recorded
/// rather than the tail slice.
struct StreamCounters {
    dispatch_count: usize,
    shader_barrier_count: usize,
    pipeline_bind_count: usize,
    descriptor_bind_count: usize,
    push_constant_write_count: usize,
    descriptor_sets_allocated: usize,
}

impl StreamCounters {
    fn from_batch(batch: &ComputeBatch) -> Self {
        Self {
            dispatch_count: batch.dispatch_count,
            shader_barrier_count: batch.shader_barrier_count,
            pipeline_bind_count: batch.pipeline_bind_count,
            descriptor_bind_count: batch.descriptor_bind_count,
            push_constant_write_count: batch.push_constant_write_count,
            descriptor_sets_allocated: batch.descriptor_sets_allocated,
        }
    }

    fn carry_into(self, batch: &mut ComputeBatch) {
        batch.dispatch_count += self.dispatch_count;
        batch.shader_barrier_count += self.shader_barrier_count;
        batch.pipeline_bind_count += self.pipeline_bind_count;
        batch.descriptor_bind_count += self.descriptor_bind_count;
        batch.push_constant_write_count += self.push_constant_write_count;
        batch.descriptor_sets_allocated += self.descriptor_sets_allocated;
    }
}

/// One thread's open layer-recording session.
///
/// A layer's stages would otherwise each begin, submit and wait on their own
/// command buffer. Inside a session every stage appends to one command buffer
/// that the session retires once, so a layer costs one queue submission instead
/// of one per stage. The session is per thread and per device: a graph on
/// another thread cannot join it, and a stage on another physical device view
/// retires it first rather than recording out of order.
struct ComputeSession {
    device: VulkanDevice,
    batch: ComputeBatch,
    /// Stage handles currently holding this session open. A retirement may
    /// split the command buffer mid-stage: the handle keeps recording into the
    /// fresh buffer, so the split is invisible to the stage.
    outstanding: usize,
}

thread_local! {
    /// Non-null only while a [`ComputeSessionScope`] opened on this thread owns
    /// the boxed session, so it cannot dangle.
    static ACTIVE_COMPUTE_SESSION: std::cell::Cell<*mut ComputeSession> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
}

/// The recording target one stage writes into.
///
/// Outside a session this is a private command buffer retired by its own
/// `submit`, exactly as before. Inside a session it is the session's shared
/// command buffer: `submit` only releases the handle, because the session
/// retires the whole layer. Both variants expose the full `ComputeBatch` API,
/// so a stage takes the same code either way.
pub(crate) enum BatchHandle {
    Owned(Option<ComputeBatch>),
    Session {
        session: *mut ComputeSession,
        released: bool,
    },
}

impl Drop for BatchHandle {
    fn drop(&mut self) {
        // A stage that returns early without submitting still stops recording:
        // its recorded work stays in the session, but the session is no longer
        // mid-stage, so a later retirement is allowed to split there.
        if let Self::Session {
            session, released, ..
        } = self
        {
            if !*released {
                // SAFETY: `compute_batch` only builds this variant from a live
                // session pointer, and the session outlives the handle.
                unsafe { (**session).outstanding -= 1 };
                *released = true;
            }
        }
    }
}

impl Deref for BatchHandle {
    type Target = ComputeBatch;

    fn deref(&self) -> &ComputeBatch {
        match self {
            Self::Owned(batch) => batch.as_ref().expect("stage handle used after submit"),
            // SAFETY: `compute_batch` only builds this variant from a live
            // session pointer, and the session outlives the handle.
            Self::Session { session, .. } => unsafe { &(**session).batch },
        }
    }
}

impl DerefMut for BatchHandle {
    fn deref_mut(&mut self) -> &mut ComputeBatch {
        match self {
            Self::Owned(batch) => batch.as_mut().expect("stage handle used after submit"),
            // SAFETY: as in `deref`. The borrow ends with the call that used it,
            // so a retirement between calls (which reads back a routing
            // worklist, or flushes for a streamed table) never overlaps it and
            // simply continues in the replacement command buffer.
            Self::Session { session, .. } => unsafe { &mut (**session).batch },
        }
    }
}

impl BatchHandle {
    /// Complete a staging boundary even inside a layer session. Streaming uses
    /// this before releasing one expert and admitting the next payload.
    pub(crate) fn submit_and_wait(&mut self) -> Result<()> {
        let session = matches!(self, Self::Session { .. });
        let device = self.device.clone();
        self.submit()?;
        if session {
            retire_active_compute_session(&device)?;
        }
        Ok(())
    }

    /// Retire this stage. Inside a session the layer's own retirement carries
    /// the recorded work, so this records the stage's publication point and
    /// gives the handle back.
    pub(crate) fn submit(&mut self) -> Result<()> {
        match self {
            Self::Owned(batch) => {
                let batch = batch.take().expect("stage handle submitted twice");
                batch.submit()
            }
            Self::Session {
                session, released, ..
            } => {
                if !*released {
                    // SAFETY: `compute_batch` only builds this variant from a
                    // live session pointer, and the session outlives the handle.
                    let session = unsafe { &mut **session };
                    // A stage's `submit` used to be a queue submission, and the
                    // wait it performed made that stage's writes visible to
                    // everything after it. Recording a layer into one command
                    // buffer removes that wait, so the same publication point
                    // has to be recorded as a barrier: the per-dispatch elision
                    // only compares exact buffer keys, while two stages can
                    // alias one allocation through different views. Without
                    // this a later stage could read a value the earlier stage
                    // has not produced yet, which is exactly the nondeterminism
                    // a whole-layer submission otherwise exposes.
                    if session.outstanding <= 1 && !session.batch.pending_shader_writes.is_empty() {
                        session.batch.shader_barrier()?;
                        session.batch.pending_shader_buffers.clear();
                        session.batch.pending_shader_reads.clear();
                        session.batch.pending_shader_writes.clear();
                    }
                    session.outstanding -= 1;
                    *released = true;
                }
                Ok(())
            }
        }
    }
}

/// Owns the thread's session between [`VulkanDevice::begin_compute_session`]
/// and [`ComputeSessionScope::finish`]. Dropping an unfinished scope discards
/// the recorded layer instead of replaying a partial one.
pub(crate) struct ComputeSessionScope {
    session: *mut ComputeSession,
}

impl ComputeSessionScope {
    /// Close the session, letting one submission carry every recorded stage.
    /// A failed layer is discarded: the caller is abandoning those buffers.
    pub(crate) fn finish<T>(mut self, outcome: Result<T>) -> Result<T> {
        let ptr = std::mem::replace(&mut self.session, std::ptr::null_mut());
        if ptr.is_null() {
            return outcome;
        }
        ACTIVE_COMPUTE_SESSION.with(|active| active.set(std::ptr::null_mut()));
        // SAFETY: `begin_compute_session` boxed this session and published the
        // only pointer to it; `self` is its sole owner.
        let mut session = unsafe { *Box::from_raw(ptr) };
        debug_assert_eq!(
            session.outstanding, 0,
            "compute session closed while a stage was still recording"
        );
        session.batch.session_owned = false;
        match outcome {
            Ok(value) => {
                session.batch.submit()?;
                Ok(value)
            }
            Err(err) => Err(err),
        }
    }
}

impl Drop for ComputeSessionScope {
    fn drop(&mut self) {
        let ptr = std::mem::replace(&mut self.session, std::ptr::null_mut());
        if ptr.is_null() {
            return;
        }
        ACTIVE_COMPUTE_SESSION.with(|active| active.set(std::ptr::null_mut()));
        // SAFETY: as in `finish`; an unfinished layer's commands are discarded.
        drop(unsafe { *Box::from_raw(ptr) });
    }
}

/// Retire whatever the open session has recorded, so a submission or a host
/// read that follows can observe it.
fn retire_active_compute_session(device: &VulkanDevice) -> Result<()> {
    let ptr = ACTIVE_COMPUTE_SESSION.with(|active| active.get());
    if ptr.is_null() {
        return Ok(());
    }
    // SAFETY: non-null only while this thread's scope owns the boxed session.
    let session = unsafe { &mut *ptr };
    if !Arc::ptr_eq(&session.device.inner, &device.inner) {
        return Ok(());
    }
    if session.outstanding != 0 {
        if std::env::var_os(SESSION_TRACE_ENV).is_some() {
            eprintln!(
                "hierarchos_vulkan_session_trace outstanding={} backtrace=\n{}",
                session.outstanding,
                std::backtrace::Backtrace::force_capture()
            );
        }
    }
    // The split is invisible to the stage that asked: its handle dereferences
    // this session's batch field, so the commands it records next land in the
    // replacement while everything recorded so far retires here. Retirement is
    // synchronous, so the host read that follows observes those writes and the
    // later dispatches observe them in turn. A streamed Engram table upload and
    // the hash readback it needs are the reason this must work mid-stage rather
    // than at a stage boundary.
    //
    // Publish the retired slice's shader writes first, exactly as the watchdog
    // split does: `submit_and_restart` replaces the batch and therefore clears
    // the per-batch hazard sets, and a submission boundary alone is an execution
    // order, not a memory dependency.
    if !session.batch.pending_shader_writes.is_empty() {
        session.batch.shader_barrier()?;
    }
    session.batch.submit_and_restart()
}

impl VulkanDevice {
    /// Open a layer-recording session on this thread, or join the one already
    /// open for this device.
    ///
    /// Recording is the default. `HIERARCHOS_VULKAN_LAYER_SESSION=0` is the A/B
    /// arm that shows the session changes submission granularity and not
    /// arithmetic: same binary, same checkpoint, same tokens.
    pub(crate) fn begin_compute_session(&self) -> Result<ComputeSessionScope> {
        let disabled = std::env::var_os(SESSION_ENABLE_ENV).is_some_and(|value| value == "0");
        if disabled {
            return Ok(ComputeSessionScope {
                session: std::ptr::null_mut(),
            });
        }
        let existing = ACTIVE_COMPUTE_SESSION.with(|active| active.get());
        if !existing.is_null() {
            // SAFETY: as in `retire_active_compute_session`.
            let session = unsafe { &*existing };
            if !Arc::ptr_eq(&session.device.inner, &self.inner) {
                bail!("a compute session cannot span two Vulkan device views");
            }
            return Ok(ComputeSessionScope {
                session: std::ptr::null_mut(),
            });
        }
        let mut batch = ComputeBatch::new(self)?;
        batch.session_owned = true;
        let session = Box::into_raw(Box::new(ComputeSession {
            device: self.clone(),
            batch,
            outstanding: 0,
        }));
        ACTIVE_COMPUTE_SESSION.with(|active| active.set(session));
        Ok(ComputeSessionScope { session })
    }

    /// Whether this device currently owns the active recording session on
    /// this thread. A stage on another device does not.
    pub(crate) fn has_active_compute_session(&self) -> bool {
        let ptr = ACTIVE_COMPUTE_SESSION.with(|active| active.get());
        if ptr.is_null() {
            return false;
        }
        // SAFETY: non-null only while the scope owning this boxed session lives.
        let session = unsafe { &*ptr };
        Arc::ptr_eq(&session.device.inner, &self.inner)
    }

    /// The recording target for one stage: the enclosing session's command
    /// buffer when a session is open, otherwise a private one.
    pub(crate) fn compute_batch(&self) -> Result<BatchHandle> {
        let ptr = ACTIVE_COMPUTE_SESSION.with(|active| active.get());
        if ptr.is_null() {
            return Ok(BatchHandle::Owned(Some(ComputeBatch::new(self)?)));
        }
        // SAFETY: as in `retire_active_compute_session`.
        let session = unsafe { &mut *ptr };
        if !Arc::ptr_eq(&session.device.inner, &self.inner) {
            // This stage runs on another queue; retire the session so the two
            // orders cannot be observed out of sequence.
            retire_active_compute_session(&session.device)?;
            return Ok(BatchHandle::Owned(Some(ComputeBatch::new(self)?)));
        }
        session.outstanding += 1;
        Ok(BatchHandle::Session {
            session: ptr,
            released: false,
        })
    }
}

/// An in-flight Vulkan compute batch whose command-buffer resources remain
/// alive until its queue-completion primitive is observed. Timeline-capable
/// devices use a monotonically increasing per-queue semaphore and retain fences
/// only as a compatibility fallback. Cross-device transports can therefore
/// overlap independent queues while keeping command-buffer ownership explicit.
pub(crate) struct SubmittedComputeBatch {
    inner: Arc<DeviceInner>,
    batch: Option<ComputeBatch>,
    completion: SubmissionCompletion,
    completed: bool,
}

/// Lightweight queue-progress dependency detached from a submitted batch.
/// Timeline-capable callers can keep this token after dropping the submission
/// object; transient Vulkan resources remain owned by the device retirement
/// arena until the same timeline value is observed.
#[derive(Clone)]
pub(crate) struct SubmissionTimelineWait {
    inner: Arc<DeviceInner>,
    semaphore: vk::Semaphore,
    value: u64,
}

/// Shared ownership for one device-group semaphore. Timeline retirement waits
/// can outlive the transport slot that originally published them, so the raw
/// Vulkan semaphore must remain alive until the dependent optimizer submission
/// has consumed its wait value.
struct DeviceGroupSemaphoreShared {
    inner: Arc<DeviceInner>,
    semaphore: vk::Semaphore,
    timeline: bool,
}

/// Semaphore used to hand work between physical devices that belong to one
/// Vulkan logical device. Device groups prefer a timeline semaphore so each
/// reusable transport slot can advance monotonically without consuming a
/// one-shot binary payload. Older drivers retain the binary behavior.
#[derive(Clone)]
pub(crate) struct DeviceGroupSemaphore {
    shared: Arc<DeviceGroupSemaphoreShared>,
}

/// Cloneable GPU-side dependency published by a device-group transport after a
/// source read has been submitted. Consumers can attach this directly to a
/// later queue submission without waiting for a host fence or Condvar wakeup.
#[derive(Clone)]
pub(crate) struct DeviceGroupTimelineWait {
    semaphore: DeviceGroupSemaphore,
    value: u64,
}

impl DeviceGroupSemaphore {
    pub(crate) fn new(source: &VulkanDevice, destination: &VulkanDevice) -> Result<Self> {
        if !source.shares_logical_device_with(destination)
            || !source.is_multi_physical_device_logical_device()
            || source.device_mask == destination.device_mask
        {
            bail!(
                "device-group semaphore requires two distinct views of one multi-physical-device Vulkan logical device"
            );
        }
        let timeline = source.inner.device_group_timeline_semaphore_enabled;
        let semaphore = if timeline {
            let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
            unsafe { source.inner.device.create_semaphore(&create_info, None) }
        } else {
            unsafe {
                source
                    .inner
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }
        }
        .map_err(|err| anyhow!("creating Vulkan device-group semaphore: {err:?}"))?;
        crate::profile::record_synchronization();
        Ok(Self {
            shared: Arc::new(DeviceGroupSemaphoreShared {
                inner: Arc::clone(&source.inner),
                semaphore,
                timeline,
            }),
        })
    }

    pub(crate) fn is_timeline(&self) -> bool {
        self.shared.timeline
    }

    pub(crate) fn timeline_wait(&self, value: u64) -> Result<DeviceGroupTimelineWait> {
        if !self.is_timeline() {
            bail!("device-group GPU retirement wait requires a timeline semaphore");
        }
        if value == 0 {
            bail!("device-group timeline semaphore values must be positive");
        }
        Ok(DeviceGroupTimelineWait {
            semaphore: self.clone(),
            value,
        })
    }

    fn same_semaphore(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }
}

impl Drop for DeviceGroupSemaphoreShared {
    fn drop(&mut self) {
        unsafe { self.inner.device.destroy_semaphore(self.semaphore, None) };
    }
}

impl DeviceGroupTimelineWait {
    /// Derive a later value on the same monotonic device-group timeline.
    /// Replica-state retirement reserves one contiguous value span per model
    /// generation, so an optimizer run ending at range `n` only needs the
    /// range-`n` value: signaling it proves every earlier range on this
    /// semaphore has also retired.
    pub(crate) fn advanced_by(&self, delta: usize) -> Result<Self> {
        let delta =
            u64::try_from(delta).context("device-group timeline wait offset exceeds u64")?;
        let value = self
            .value
            .checked_add(delta)
            .context("device-group timeline wait value overflow")?;
        self.semaphore.timeline_wait(value)
    }

    fn coalesce(waits: &[Self]) -> Vec<Self> {
        let mut coalesced = Vec::<Self>::with_capacity(waits.len());
        for wait in waits {
            if let Some(existing) = coalesced
                .iter_mut()
                .find(|existing| existing.semaphore.same_semaphore(&wait.semaphore))
            {
                existing.value = existing.value.max(wait.value);
            } else {
                coalesced.push(wait.clone());
            }
        }
        coalesced
    }
}

/// Pair of binary semaphore objects whose payload is shared through an opaque
/// platform handle across two independent Vulkan logical devices.
pub(crate) struct OpaqueExternalSemaphorePair {
    source_inner: Arc<DeviceInner>,
    destination_inner: Arc<DeviceInner>,
    source: vk::Semaphore,
    destination: vk::Semaphore,
}

impl OpaqueExternalSemaphorePair {
    pub(crate) fn new(source: &VulkanDevice, destination: &VulkanDevice) -> Result<Self> {
        if source.shares_logical_device_with(destination) {
            bail!("opaque external semaphore probe requires independent logical devices");
        }
        if !source.inner.opaque_external_transport_enabled
            || !destination.inner.opaque_external_transport_enabled
        {
            bail!("opaque external semaphore probe requires enabled platform external-semaphore support");
        }

        let mut export_info = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(platform_external_semaphore_handle_type());
        let source_create = vk::SemaphoreCreateInfo::default().push_next(&mut export_info);
        let source_semaphore =
            unsafe { source.inner.device.create_semaphore(&source_create, None) }
                .map_err(|err| anyhow!("creating exportable Vulkan semaphore: {err:?}"))?;
        crate::profile::record_synchronization();

        let destination_semaphore = match unsafe {
            destination
                .inner
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        } {
            Ok(semaphore) => semaphore,
            Err(err) => {
                unsafe {
                    source
                        .inner
                        .device
                        .destroy_semaphore(source_semaphore, None)
                };
                return Err(anyhow!("creating imported Vulkan semaphore: {err:?}"));
            }
        };

        #[cfg(target_os = "windows")]
        let import_result: Result<()> = (|| {
            let source_external = ash::khr::external_semaphore_win32::Device::new(
                &source.inner.instance,
                &source.inner.device,
            );
            let get_info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(source_semaphore)
                .handle_type(platform_external_semaphore_handle_type());
            let raw_handle = unsafe { source_external.get_semaphore_win32_handle(&get_info) }
                .map_err(|err| {
                    anyhow!("exporting Vulkan opaque Win32 semaphore handle: {err:?}")
                })?;
            let handle = OwnedWin32Handle::new(raw_handle)?;
            let destination_external = ash::khr::external_semaphore_win32::Device::new(
                &destination.inner.instance,
                &destination.inner.device,
            );
            let import_info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
                .semaphore(destination_semaphore)
                .flags(vk::SemaphoreImportFlags::empty())
                .handle_type(platform_external_semaphore_handle_type())
                .handle(handle.raw());
            unsafe { destination_external.import_semaphore_win32_handle(&import_info) }.map_err(
                |err| anyhow!("importing Vulkan opaque Win32 semaphore handle: {err:?}"),
            )?;
            Ok(())
        })();

        #[cfg(unix)]
        let import_result: Result<()> = (|| {
            let source_external = ash::khr::external_semaphore_fd::Device::new(
                &source.inner.instance,
                &source.inner.device,
            );
            let get_info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(source_semaphore)
                .handle_type(platform_external_semaphore_handle_type());
            let fd = unsafe { source_external.get_semaphore_fd(&get_info) }
                .map_err(|err| anyhow!("exporting Vulkan opaque semaphore fd: {err:?}"))?;
            if fd < 0 {
                bail!("Vulkan returned an invalid opaque semaphore fd {fd}");
            }
            let handle = unsafe { OwnedFd::from_raw_fd(fd) };
            let raw_fd = handle.into_raw_fd();
            let destination_external = ash::khr::external_semaphore_fd::Device::new(
                &destination.inner.instance,
                &destination.inner.device,
            );
            let import_info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(destination_semaphore)
                .flags(vk::SemaphoreImportFlags::empty())
                .handle_type(platform_external_semaphore_handle_type())
                .fd(raw_fd);
            match unsafe { destination_external.import_semaphore_fd(&import_info) } {
                Ok(()) => Ok(()),
                Err(err) => {
                    drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
                    Err(anyhow!("importing Vulkan opaque semaphore fd: {err:?}"))
                }
            }
        })();

        if let Err(err) = import_result {
            unsafe {
                destination
                    .inner
                    .device
                    .destroy_semaphore(destination_semaphore, None);
                source
                    .inner
                    .device
                    .destroy_semaphore(source_semaphore, None);
            }
            return Err(err);
        }

        Ok(Self {
            source_inner: Arc::clone(&source.inner),
            destination_inner: Arc::clone(&destination.inner),
            source: source_semaphore,
            destination: destination_semaphore,
        })
    }

    pub(crate) fn source_semaphore(&self) -> vk::Semaphore {
        self.source
    }

    pub(crate) fn destination_semaphore(&self) -> vk::Semaphore {
        self.destination
    }
}

impl Drop for OpaqueExternalSemaphorePair {
    fn drop(&mut self) {
        unsafe {
            self.destination_inner
                .device
                .destroy_semaphore(self.destination, None);
            self.source_inner
                .device
                .destroy_semaphore(self.source, None);
        }
    }
}

const DESCRIPTOR_ARENA_SETS_PER_POOL: u32 = 128;
const DESCRIPTOR_ARENA_STORAGE_DESCRIPTORS_PER_POOL: u32 = 2048;
const UPLOAD_ARENA_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const UPLOAD_ARENA_ALIGNMENT: usize = 16;
const KERNEL_PROFILE_DISPATCHES_PER_POOL: usize = 4096;
const KERNEL_PROFILE_TOP_SHADERS: usize = 24;
const KERNEL_PROFILE_TOP_SHADERS_ENV: &str = "HIERARCHOS_VULKAN_PROFILE_TOP_SHADERS";
const KERNEL_PROFILE_ENV: &str = "HIERARCHOS_VULKAN_PROFILE_KERNELS";

/// Per-submission structural trace: one line per recorded batch with its
/// dispatch, upload and barrier counts. Kernel timestamps say what the GPU
/// spent time on; this says why the host submitted what it did, which is the
/// other half of a port's profile (an empty batch that still pays a fence wait
/// is invisible to a GPU-time ranking).
const SUBMIT_TRACE_ENV: &str = "HIERARCHOS_VULKAN_SUBMIT_TRACE";
const KERNEL_PROFILE_SAMPLE_STRIDE_ENV: &str = "HIERARCHOS_VULKAN_PROFILE_SAMPLE_STRIDE";
/// Prime, so that the sample does not phase-lock with a per-layer dispatch pattern: a
/// stride sharing a factor with the dispatches per layer would timestamp the same
/// positions in every layer and starve the rest. A shader's first dispatch is always
/// sampled, so no kernel can drop out of the ranking, and `stride=1` restores exact
/// timing for anyone who needs it.
const KERNEL_PROFILE_DEFAULT_SAMPLE_STRIDE: usize = 17;
const WATCHDOG_SUBMISSIONS_ENV: &str = "HIERARCHOS_VULKAN_WATCHDOG_SUBMISSIONS";
const WATCHDOG_SLICE_DISPATCHES_ENV: &str = "HIERARCHOS_VULKAN_WATCHDOG_SLICE_DISPATCHES";
const WATCHDOG_PHASE_COALESCE_DISPATCHES_ENV: &str =
    "HIERARCHOS_VULKAN_WATCHDOG_PHASE_COALESCE_DISPATCHES";
/// Deferred-wait submission pipeline for watchdog slices. When enabled, a
/// watchdog slice submits asynchronously (timeline completion on capable
/// devices) and its host wait is deferred to the next genuine host-consumption
/// boundary: a non-pipeline submission, a readback batch, or the step's final
/// submit. The slices are still separate, small queue submissions executed in
/// the same order, so the per-submission GPU job length (the driver-watchdog
/// safety property) is unchanged and only the host wait is moved. Off by
/// default; the Android native enables it for the Adreno 830 watchdog scope.
const WATCHDOG_ASYNC_PIPELINE_ENV: &str = "HIERARCHOS_VULKAN_WATCHDOG_ASYNC";
/// Maximum watchdog slices that may be in flight before the pipeline waits for
/// the oldest one. Bounds command-buffer growth and retained resources.
const DEFERRED_PIPELINE_DEPTH: usize = 4;
/// Diagnostics-only completion-route control. It selects the genuine
/// fence-backed synchronous submission path without changing the detected
/// hardware capability. The variable is read only in builds with the
/// `diagnostics` feature, so production natives have no override.
#[cfg(feature = "diagnostics")]
const COMPLETION_ROUTE_DIAGNOSTIC_ENV: &str = "HIERARCHOS_VULKAN_COMPLETION_MODE";

fn fence_completion_route_from_env() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        return matches!(
            std::env::var(COMPLETION_ROUTE_DIAGNOSTIC_ENV).as_deref(),
            Ok("fence" | "fence-backed" | "fence_backed")
        );
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// Environment overrides for the scheduling policy. Read once when a
/// recording stream is created so one stream never mixes policies.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WatchdogPolicyOverrides {
    pub submissions: Option<std::ffi::OsString>,
    pub slice_dispatch_budget: Option<std::ffi::OsString>,
    pub async_pipeline: Option<std::ffi::OsString>,
    pub phase_coalesce_dispatches: Option<std::ffi::OsString>,
}

impl WatchdogPolicyOverrides {
    fn from_environment() -> Self {
        Self {
            submissions: std::env::var_os(WATCHDOG_SUBMISSIONS_ENV),
            slice_dispatch_budget: std::env::var_os(WATCHDOG_SLICE_DISPATCHES_ENV),
            async_pipeline: std::env::var_os(WATCHDOG_ASYNC_PIPELINE_ENV),
            phase_coalesce_dispatches: std::env::var_os(WATCHDOG_PHASE_COALESCE_DISPATCHES_ENV),
        }
    }
}

fn watchdog_async_override_enabled(value: &OsStr) -> bool {
    let text = value.to_string_lossy();
    matches!(text.trim(), "1" | "true" | "on")
}

/// Which platform's scheduling defaults seed a scheduling policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WatchdogPlatform {
    Android,
    Desktop,
}

impl WatchdogPlatform {
    fn current() -> Self {
        if cfg!(target_os = "android") {
            Self::Android
        } else {
            Self::Desktop
        }
    }
}

/// Platform defaults for the scheduling policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WatchdogPlatformDefaults {
    /// Ordinary dispatch watchdog slicing request (`None` = vendor class).
    pub submissions: Option<bool>,
    /// Ordinary dispatch watchdog limit (`None` = vendor class).
    pub slice_dispatch_budget: Option<usize>,
    /// Deferred-wait completion pipeline.
    pub async_pipeline: bool,
    /// Optional phase-boundary flush coalescing limit.
    /// `0` flushes at every optional phase boundary.
    pub phase_coalesce_dispatches: usize,
}

pub(crate) const fn watchdog_platform_defaults(
    platform: WatchdogPlatform,
) -> WatchdogPlatformDefaults {
    match platform {
        // Android's Adreno 830 watchdog scope: slicing at the 1024-dispatch
        // limit with the deferred-wait completion route. Phase-boundary
        // coalescing is OFF by default: the experimental 128-dispatch bound
        // did not show a reliable user-visible benefit, so the default keeps
        // the established per-phase submission behavior.
        WatchdogPlatform::Android => WatchdogPlatformDefaults {
            submissions: Some(true),
            slice_dispatch_budget: Some(1024),
            async_pipeline: true,
            phase_coalesce_dispatches: 0,
        },
        WatchdogPlatform::Desktop => WatchdogPlatformDefaults {
            submissions: None,
            slice_dispatch_budget: None,
            async_pipeline: false,
            phase_coalesce_dispatches: 0,
        },
    }
}

/// One authoritative scheduling configuration for a recording stream.
///
/// `slice_dispatch_budget` is the ordinary dispatch watchdog limit;
/// `phase_coalesce_dispatches` is the optional phase-boundary coalescing limit
/// (`0` retires at every optional phase boundary). Mandatory boundaries --
/// the watchdog budget, resource lifetime, readback, cancellation and explicit
/// final completion -- never consult the coalescing limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WatchdogSubmissionPolicy {
    /// Ordinary dispatch watchdog slicing is requested for this stream.
    pub slicing_requested: bool,
    /// Retire watchdog slices through the deferred-wait completion pipeline.
    pub async_pipeline: bool,
    /// Ordinary dispatch watchdog limit in dispatches.
    pub slice_dispatch_budget: usize,
    /// Measurement window for an adaptive slice budget, or `None` when pinned
    /// by an explicit limit or by a device-class constant.
    pub slice_budget_window: Option<(usize, usize)>,
    /// Optional phase-boundary flush coalescing limit; `0` disables coalescing.
    pub phase_coalesce_dispatches: usize,
}


impl WatchdogSubmissionPolicy {
    /// Resolve one policy from platform defaults, the device class and the
    /// diagnostic environment overrides. Pure: tests call it directly.
    pub(crate) fn resolve(
        platform: WatchdogPlatform,
        vendor_id: u32,
        device_id: u32,
        slice_budget_hint: usize,
        overrides: &WatchdogPolicyOverrides,
    ) -> Self {
        let defaults = watchdog_platform_defaults(platform);
        let slicing_requested = match overrides.submissions.as_deref() {
            Some(value) => !matches!(
                value.to_string_lossy().trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no" | "disable" | "disabled"
            ),
            None => match defaults.submissions {
                Some(requested) => requested,
                None => watchdog_submission_slicing_enabled_for(
                    vendor_id,
                    device_id,
                    None,
                    AMD_WATCHDOG_PLATFORM,
                    INTEL_WATCHDOG_PLATFORM,
                    GEN9_WATCHDOG_SLICING_DEFAULT,
                ),
            },
        };
        let async_pipeline = match overrides.async_pipeline.as_deref() {
            Some(value) => watchdog_async_override_enabled(value),
            None => defaults.async_pipeline,
        };
        let (slice_dispatch_budget, slice_budget_window) = match (
            overrides.slice_dispatch_budget.as_deref(),
            defaults.slice_dispatch_budget,
        ) {
            (Some(value), _) => (
                watchdog_slice_dispatch_budget_for(vendor_id, device_id, Some(value)),
                None,
            ),
            (None, Some(budget)) => (budget, None),
            (None, None) => (
                watchdog_slice_dispatch_budget_for(vendor_id, device_id, None)
                    .max(slice_budget_hint),
                watchdog_slice_budget_window_for(vendor_id, device_id),
            ),
        };
        let phase_coalesce_dispatches = match overrides.phase_coalesce_dispatches.as_deref() {
            Some(value) => value
                .to_string_lossy()
                .trim()
                .parse::<usize>()
                .unwrap_or(defaults.phase_coalesce_dispatches),
            None => defaults.phase_coalesce_dispatches,
        };
        Self {
            slicing_requested,
            async_pipeline,
            slice_dispatch_budget,
            slice_budget_window,
            phase_coalesce_dispatches,
        }
    }

    fn from_environment(
        platform: WatchdogPlatform,
        vendor_id: u32,
        device_id: u32,
        slice_budget_hint: usize,
    ) -> Self {
        Self::resolve(
            platform,
            vendor_id,
            device_id,
            slice_budget_hint,
            &WatchdogPolicyOverrides::from_environment(),
        )
    }

    /// Whether an optional phase-boundary flush is due at this dispatch count.
    pub(crate) fn phase_boundary_due(&self, dispatches_since_submission: usize) -> bool {
        self.phase_coalesce_dispatches == 0
            || dispatches_since_submission >= self.phase_coalesce_dispatches
    }
}

const AMD_PCI_VENDOR_ID: u32 = 0x1002;
const INTEL_PCI_VENDOR_ID: u32 = 0x8086;

/// Platforms where the driver's watchdog is known to bound one submitted GPU
/// job: Linux's `amdgpu` scheduler timeout for the AMD target, and the Windows
/// display driver's timer, which is where the Gen9 target's resets were
/// measured. Both are inputs to the pure policy below rather than `cfg!` calls
/// inside it, so every platform combination is asserted by regression tests.
const AMD_WATCHDOG_PLATFORM: bool = cfg!(target_os = "linux");
const INTEL_WATCHDOG_PLATFORM: bool = cfg!(target_os = "windows");

/// Whether the ported Gen9 slice point is imposed or merely available.
///
/// The port was measured and kept opt-in while its slice point retired every
/// dispatch: that granularity cost about 5x per training step (state digests
/// byte-identical, 380.0 ms unsliced versus 1,928.3 ms sliced on the recorded
/// probe fixture) for a step whose submission is an order of magnitude short of
/// the driver's watchdog. The boundary now retires on accumulated submission
/// length *measured on the machine* (`watchdog_slice_budget_after_retirement`),
/// which the same fixture prices at +1% (384.3 ms) against the legacy 380.0 ms,
/// so this class runs the slice point by default and
/// `HIERARCHOS_VULKAN_WATCHDOG_SUBMISSIONS=0` is what restores the legacy
/// single-submit path. Flipping this constant is the whole of changing that.
const GEN9_WATCHDOG_SLICING_DEFAULT: bool = true;

/// Dispatches one submission may accumulate on the Gen9 class before the
/// automatic checkpoint retires it.
///
/// The AMD target retires every dispatch, the strictest bound and the one its
/// scheduler timeout wants. On the Gen9 target that granularity was measured at
/// about 5x per training step for a step that is nowhere near the watchdog, so
/// this class retires on accumulated length instead, and the budget is where the
/// measurement put it. Median step of `training_step_probe --batch 2 --tokens 8
/// --steps 6` with the budget forced, against the same binary's legacy
/// single-submit step of 380.0 ms:
///
/// | budget | median step | vs legacy |
/// | --- | --- | --- |
/// | 4096 | 384.3 ms | +1% |
/// | 1024 | 401.7 ms | +6% |
/// | 512 | 426.1 ms | +12% |
/// | 256 | 449.7 ms | +18% |
/// | 64 | 556.7 ms | +46% |
/// | 1 (the AMD slice point) | 1928.3 ms | +407% |
///
/// 1024 is the floor and the value the port shipped at, and the measured bound
/// below is what replaces it: at this fixture's measured per-dispatch cost it is
/// roughly 60 ms of work, and it keeps a submission under a three-second watchdog
/// for per-dispatch costs up to about 3 ms, which is the whole measured spread
/// here apart from the single-dispatch attention-backward class that only the
/// kernel-level split can shorten. The transformer recorders additionally retire
/// at their phase boundaries whatever this budget says, so a step's submission
/// count is the larger of its phase count and its dispatch count over this.
///
/// `HIERARCHOS_VULKAN_WATCHDOG_SLICE_DISPATCHES` overrides it (1 restores the AMD
/// target's per-dispatch granularity for an on-device A/B), and an override is
/// authoritative: it pins the budget instead of seeding the measurement below.
const GEN9_WATCHDOG_SLICE_DISPATCHES: usize = 1024;

/// Wall-clock target for one Gen9 submission, and the count window a measured
/// retirement may move the slice point within.
///
/// A driver watchdog bounds a submitted job in *time*, so a fixed dispatch count
/// can only approximate it: the count that is safe depends on what the kernels in
/// the submission cost, which changes with every kernel edit. This class therefore
/// retires on what a retirement is measured to cost. Each retirement is timed on
/// the host, and the budget becomes the count whose measured cost fits this
/// target, inside the window below. The measurement only ever *widens* the bound
/// from the floor, so this policy costs at most what the shipped 1024-dispatch
/// bound cost, and a device whose dispatches are slow keeps that bound rather
/// than having it loosened around it.
///
/// The floor (`GEN9_WATCHDOG_SLICE_DISPATCHES`, 1024) is where the port shipped,
/// and at the slowest per-dispatch class measured here
/// (`layer_norm_low_rank_producer_forward_fused`, 175.0 us) it prices a
/// submission at 179 ms.
///
/// The target is 400 ms because one training step of the canonical fixture is
/// about 320-350 ms of measured work at the rate its own retirements measure, and
/// a bound below that buys nothing: it forces a retirement on every step for a
/// submission that is already five times inside the driver's timeout, which is
/// exactly what the port's fixed count cost (0.5% per step, measured against the
/// same binary's unsliced path). Protection on this class is aimed where it is
/// needed instead -- multi-step accumulations, larger shapes, and any kernel that
/// makes a dispatch expensive -- and those still retire on their own measurement:
/// at the 512-row shape's measured 188 us per dispatch a submission is sized at
/// about 2100 dispatches, so it retires well inside a step.
///
/// The ceiling is a *mis-measurement* guard, not the safety bound: the target is
/// the safety bound, and the measurement is what sizes every submission against
/// it. It is set at 8192 so that it cannot bind a submission the measurement has
/// already priced -- the fixture's own step is 6,368 dispatches, so a ceiling any
/// lower makes a step pay a retirement it does not need, which is how the port's
/// fixed count came to cost 0.9% per step on a step that is nowhere near the
/// watchdog. What the ceiling still bounds is the composite where a cheap sample
/// sizes the submission and the dispatches after it are all the slowest class
/// measured here: 8192 x 175.0 us is 1.43 s, inside the driver's watchdog window,
/// and that class is 144 of a step's 6,368 dispatches (2.3%), so no real graph
/// composes a submission that way. Every submission a real graph sizes is priced
/// at the 400 ms target by its own measurement instead.
const GEN9_WATCHDOG_SLICE_MICROS: u64 = 400_000;
const GEN9_WATCHDOG_SLICE_DISPATCHES_CEILING: usize = 8192;

/// The window a measured retirement may move the Gen9 class's slice point
/// within, or `None` for a device whose budget is a policy constant rather than a
/// measured bound -- the AMD target's per-dispatch point, other Intel
/// generations, and every other vendor.
fn watchdog_slice_budget_window_for(vendor_id: u32, device_id: u32) -> Option<(usize, usize)> {
    is_intel_gen9_pci_id(vendor_id, device_id).then_some((
        GEN9_WATCHDOG_SLICE_DISPATCHES,
        GEN9_WATCHDOG_SLICE_DISPATCHES_CEILING,
    ))
}

/// The next slice budget after a submission of `dispatches` dispatches retired in
/// `elapsed_micros` of wall time.
///
/// The extrapolation is what makes the bound a time bound rather than a count
/// chosen once: if `dispatches` cost `elapsed_micros`, a submission may hold
/// `dispatches * target / elapsed_micros` and still be priced at the target. It is
/// clamped to the device's window, and `None` -- a pinned override or a device
/// outside the ported class -- leaves the budget untouched. A retirement that
/// recorded nothing, or was not timed, also leaves it untouched rather than
/// extrapolating from nothing.
///
/// The result is never narrower than the budget it was given. A sample is one
/// measurement of one submission, and the first retirement of a process is the
/// *cold* one -- it carries pipeline creation, descriptor allocation and uploads
/// the steady state does not repeat -- so letting a sample tighten the bound
/// would hold a whole run at a granularity set by its own warmup. Widening is
/// also the safe direction: the budget can only ever retire fewer submissions
/// than the count the port shipped, never more.
fn watchdog_slice_budget_after_retirement(
    budget: usize,
    dispatches: usize,
    elapsed_micros: u64,
    target_micros: u64,
    window: Option<(usize, usize)>,
) -> usize {
    let Some((floor, ceiling)) = window else {
        return budget;
    };
    if dispatches == 0 || elapsed_micros == 0 {
        return budget;
    }
    let fitted =
        u128::from(dispatches as u64) * u128::from(target_micros) / u128::from(elapsed_micros);
    (fitted.clamp(floor as u128, ceiling as u128) as usize).max(budget)
}

/// Pure Intel Gen9/Gen9.5 PCI device-ID test. The table lives in this file
/// rather than in `vendor.rs` because the shader harnesses compile this module
/// standalone and cannot resolve `crate::vendor`; `vendor::is_intel_gen9_pci_id`
/// is the vendor layer's public view of exactly this list, so the two cannot
/// drift. Skylake and its refresh share one Windows image compiler generation:
///
/// * Skylake GT1-GT4: `0x1902`, `0x1906`, `0x190B`, `0x1912`-`0x191E`, `0x1921`,
///   `0x1923`, `0x1926`, `0x1927`, `0x192A`, `0x192B`, `0x1932`, `0x193A`,
///   `0x193B`, `0x193D` (HD Graphics 510/515/520/530, Iris 540/550).
/// * Kaby Lake / Apollo Lake / Amber Lake refresh: `0x5900`-`0x593F` (which
///   includes `0x591C`), `0x5A84`, `0x5A85`, `0x87C0`.
///
/// Newer Intel generations (Gen11 Ice Lake `0x8A00`+, Xe `0x9A00`+, Arc) use a
/// different compiler and are deliberately not matched.
pub(crate) const fn is_intel_gen9_pci_id(vendor_id: u32, device_id: u32) -> bool {
    if vendor_id != INTEL_PCI_VENDOR_ID {
        return false;
    }
    matches!(device_id, 0x1900..=0x193F | 0x5900..=0x593F | 0x5A84 | 0x5A85 | 0x87C0)
}

/// Whether dispatch-granular submission slicing is the default for this device
/// on this platform.
///
/// The AMD target shipped this policy first, scoped to Linux, where `amdgpu`'s
/// scheduler timeout bounds one submitted GPU job. The failure it addresses --
/// a single submission long enough that the driver's watchdog resets the
/// device -- is measured on the Intel Gen9 target too, under the Windows
/// driver's timer, so the equivalent policy is ported onto the same Gen9/Gen9.5
/// part class the vendor layer already singles out. Everything else keeps the
/// legacy single-submit path: other vendors, other Intel generations, other
/// platforms, and any AMD device outside its measured platform. An explicit
/// `HIERARCHOS_VULKAN_WATCHDOG_SUBMISSIONS` still overrides every case both
/// ways, which is also how the unmeasured combinations above are A/B'd.
fn watchdog_submission_slicing_enabled_for(
    vendor_id: u32,
    device_id: u32,
    env_override: Option<&OsStr>,
    amd_watchdog_platform: bool,
    intel_watchdog_platform: bool,
    gen9_default: bool,
) -> bool {
    if let Some(value) = env_override {
        let value = value.to_string_lossy();
        return !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | "disable" | "disabled"
        );
    }
    if vendor_id == AMD_PCI_VENDOR_ID {
        return amd_watchdog_platform;
    }
    intel_watchdog_platform && is_intel_gen9_pci_id(vendor_id, device_id) && gen9_default
}

/// Dispatches one submission may accumulate before the automatic checkpoint
/// retires it. `1` is the AMD target's per-dispatch granularity, which every
/// other device keeps; the Gen9 class is the one that retires on accumulated
/// length. An explicit override wins in every case, and a value that does not
/// parse as a positive count falls back to the device's own policy rather than
/// silently disabling the bound.
impl DeviceInner {
    /// Register a deferred pipeline slice completion point. When the in-flight
    /// bound is exceeded, return the oldest point that must be waited on. The
    /// point stays registered until its wait succeeds, so an error path never
    /// loses ownership of in-flight GPU work.
    fn defer_pipeline_submission(
        &self,
        point: SubmissionTimelinePoint,
    ) -> Result<Option<SubmissionTimelinePoint>> {
        let mut deferred = self
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("Vulkan deferred pipeline submission lock was poisoned"))?;
        deferred.push_back(point);
        self.deferred_pipeline_peak
            .fetch_max(deferred.len(), Ordering::Relaxed);
        if deferred.len() > DEFERRED_PIPELINE_DEPTH {
            Ok(deferred.front().copied())
        } else {
            Ok(None)
        }
    }

    /// Wait for one registered deferred point and remove it only after its
    /// timeline value is observed. On error the point stays registered, so a
    /// later drain or device destruction still owns the in-flight work.
    fn wait_deferred_pipeline_point(&self, point: SubmissionTimelinePoint) -> Result<()> {
        #[cfg(any(test, feature = "diagnostics"))]
        if self.take_submission_fault(submission_faults::SubmissionFault::DeferredWait) {
            // The point stays registered: a later drain or device destruction
            // still owns the in-flight GPU work. Nothing is reported complete.
            return Err(anyhow!(
                "simulated deferred timeline wait diagnostic failure; registration retained"
            ));
        }
        let wait_started = Instant::now();
        let result = self.wait_submission_timeline(point.semaphore, point.value);
        let wait_finished = Instant::now();
        crate::profile::record_wait(
            wait_started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
        );
        emit_completion_wait(
            "deferred",
            "wait",
            point.value,
            point.semaphore.as_raw() as u64,
            wait_started,
            wait_finished,
            result.is_ok(),
        );
        result?;
        self.deferred_wait_completions
            .fetch_add(1, Ordering::Relaxed);
        let mut deferred = self
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("Vulkan deferred pipeline submission lock was poisoned"))?;
        if deferred.front() == Some(&point) {
            deferred.pop_front();
        } else if let Some(index) = deferred.iter().position(|queued| *queued == point) {
            deferred.remove(index);
        }
        Ok(())
    }

    /// Wait for every registered deferred pipeline slice and clear the pending
    /// list. This is the genuine host-consumption boundary: every non-pipeline
    /// submission (readback, inference, step completion) passes through
    /// [`DeviceInner::begin_submission`] before its own queue submission, so it
    /// never relies on another batch's hazard tracking for memory an in-flight
    /// slice produced.
    fn wait_deferred_pipeline_submissions(&self) -> Result<()> {
        loop {
            let point = {
                let deferred = self.deferred_pipeline_submissions.lock().map_err(|_| {
                    anyhow!("Vulkan deferred pipeline submission lock was poisoned")
                })?;
                deferred.front().copied()
            };
            let Some(point) = point else {
                break;
            };
            self.wait_deferred_pipeline_point(point)?;
            let _ = self.reap_completed_submission_resources()?;
        }
        Ok(())
    }

    /// Issue the one-shot capability that lets a submission continue the
    /// deferred watchdog pipeline instead of draining it.
    fn begin_deferred_pipeline_slice(&self) -> DeferredPipelinePermit {
        DeferredPipelinePermit { _private: () }
    }

    /// Authoritative drain gate for every queue submission. A batch without a
    /// deferred-pipeline permit is a host-consumption boundary and drains all
    /// deferred slices before it can reach the queue.
    fn begin_submission(&self, lifecycle: SubmissionLifecycle) -> Result<()> {
        match lifecycle {
            SubmissionLifecycle::HostConsumption => self.wait_deferred_pipeline_submissions(),
            SubmissionLifecycle::DeferredPipeline(_permit) => Ok(()),
        }
    }

    /// Whether this device's submissions decline the timeline completion route
    /// and use the genuine fence-backed synchronous fallback.
    fn fence_completion_route_selected(&self) -> bool {
        #[cfg(test)]
        if self.force_fence_completion.load(Ordering::Relaxed) {
            return true;
        }
        if !self.submission_timeline_enabled {
            return true;
        }
        fence_completion_route_from_env()
    }

    fn submission_completion_route_label(&self) -> &'static str {
        if self.fence_completion_route_selected() {
            "fence"
        } else {
            "timeline"
        }
    }
}

/// Arm or clear one process-wide diagnostics-only queue-submission fault.
/// Compiled only in test and explicit `diagnostics` builds.
#[cfg(any(test, feature = "diagnostics"))]
pub fn set_diagnostic_submission_fault(name: Option<&str>) -> Result<bool> {
    match name {
        None | Some("") | Some("none") | Some("clear") => {
            submission_faults::arm_diagnostic(None);
            Ok(false)
        }
        Some(name) => {
            let fault = submission_faults::SubmissionFault::parse(name)
                .with_context(|| format!("Unknown diagnostic submission fault {name:?}"))?;
            submission_faults::arm_diagnostic(Some(fault));
            Ok(true)
        }
    }
}

/// Report the currently armed process-wide diagnostics-only submission fault.
#[cfg(any(test, feature = "diagnostics"))]
pub fn diagnostic_submission_fault_armed() -> Option<&'static str> {
    submission_faults::diagnostic_armed().map(submission_faults::SubmissionFault::label)
}

#[cfg(any(test, feature = "diagnostics"))]
fn deferred_pipeline_len(device: &VulkanDevice) -> Result<usize> {
    Ok(device
        .inner
        .deferred_pipeline_submissions
        .lock()
        .map_err(|_| anyhow!("Vulkan deferred pipeline submission lock was poisoned"))?
        .len())
}

/// Lock the in-flight arena without reaping, so intermediate ownership state is
/// observed exactly as it stands after a failed wait or a refused submission.
#[cfg(any(test, feature = "diagnostics"))]
fn arena_ownership_counts(device: &VulkanDevice) -> Result<(usize, usize, usize)> {
    let arena = device
        .inner
        .submission_resource_arena
        .lock()
        .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
    Ok((
        arena.in_flight.len(),
        arena.in_flight_buffer_allocations.len(),
        arena.in_flight_bound_buffer_allocations.len(),
    ))
}

/// Checks-build only: drive the real deferred-wait boundary on one device.
///
/// The injected wait error fires inside the production hook, keeps the
/// registered slice and its in-flight resources owned, then a later successful
/// host-consumption wait drains the registration and retires the work once.
#[cfg(any(test, feature = "diagnostics"))]
pub fn diagnostic_deferred_wait_ownership_control() -> Result<serde_json::Value> {
    use anyhow::ensure;
    use serde_json::json;
    use submission_faults::SubmissionFault;
    let device = VulkanDevice::new()?;
    #[cfg(target_os = "android")]
    crate::android::admit(&device)?;
    ensure!(
        device.inner.submission_timeline_enabled,
        "diagnostic deferred-wait control requires timeline semaphores"
    );
    let route = device.submission_completion_route().to_string();
    let input = GpuBuffer::zeros_f32(&device, 4)?;
    let weight = GpuBuffer::zeros_f32(&device, 4)?;
    let output = GpuBuffer::zeros_f32(&device, 1)?;
    let kernel = ComputeKernel::new(
        &device,
        include_bytes!("../shaders/linear_forward.spv"),
        3,
        16,
    )?;
    let mut commands = ComputeBatch::new(&device)?;
    commands.watchdog_submission_slicing = true;
    commands.watchdog_policy.async_pipeline = true;
    commands.watchdog_policy.slice_dispatch_budget = 1;
    commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
    commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
    let push_words = [1u32, 4, 1, 0];
    kernel.record_dispatch(
        &mut commands,
        &[&input, &weight, &output],
        bytemuck::cast_slice(&push_words),
        [1, 1, 1],
    )?;
    let registered = deferred_pipeline_len(&device)?;
    ensure!(
        registered == 1,
        "deferred wait route was not selected: registered {registered}"
    );
    let before = device.submission_arena_stats()?;
    device
        .inner
        .arm_submission_fault(Some(SubmissionFault::DeferredWait));
    let mut host = ComputeBatch::new(&device)?;
    let destination = GpuBuffer::zeros_f32(&device, 1)?;
    host.copy_f32(&output, &destination, 1)?;
    let error = host
        .submit()
        .err()
        .context("deferred wait fault did not fire")?;
    let error_text = format!("{error:#}");
    ensure!(
        error_text.contains("simulated deferred timeline wait")
            && error_text.contains("registration retained"),
        "unexpected deferred wait error: {error_text}"
    );
    let retained = deferred_pipeline_len(&device)?;
    let (in_flight, in_flight_buffers, in_flight_bound) = arena_ownership_counts(&device)?;
    let completions_after_failure = device
        .inner
        .deferred_wait_completions
        .load(Ordering::Relaxed);
    let deferred_output = output.read_f32(1)?;
    let after_drain = device.submission_arena_stats()?;
    let drained = deferred_pipeline_len(&device)?;
    ensure!(
        deferred_output.first() == Some(&40.0),
        "deferred slice value after the failed wait: {deferred_output:?}"
    );
    ensure!(
        drained == 0,
        "later successful wait did not drain the registration"
    );
    ensure!(
        after_drain.deferred_wait_completions == before.deferred_wait_completions + 1,
        "later successful wait must complete one deferred point"
    );
    let mut valid = ComputeBatch::new(&device)?;
    valid.copy_f32(&input, &output, 1)?;
    valid.submit()?;
    let subsequent_output = output.read_f32(1)?;
    ensure!(
        subsequent_output.first() == Some(&1.0),
        "subsequent valid execution produced {subsequent_output:?}"
    );
    Ok(json!({
        "control": "deferred_wait_ownership",
        "route": "deferred_timeline",
        "completionRoute": route,
        "fault": "deferred_wait",
        "faultArmed": true,
        "faultFired": true,
        "faultError": error_text,
        "registeredBeforeFault": registered,
        "registrationRetainedAfterFailure": retained,
        "inFlightSubmissionsAfterFailure": in_flight,
        "inFlightBufferAllocationsAfterFailure": in_flight_buffers,
        "inFlightBoundBufferAllocationsAfterFailure": in_flight_bound,
        "deferredWaitCompletionsAfterFailure": completions_after_failure,
        "deferredWaitCompletionsBefore": before.deferred_wait_completions,
        "deferredWaitCompletionsAfterLaterWait": after_drain.deferred_wait_completions,
        "deferredRegistrationsAfterLaterWait": drained,
        "inFlightSubmissionsAfterLaterWait": after_drain.in_flight_submissions,
        "timelineReapedSubmissionsAfterLaterWait": after_drain.timeline_reaped_submissions,
        "producedValue": deferred_output.first().copied(),
        "subsequentValue": subsequent_output.first().copied(),
    }))
}

/// Checks-build only: exercise simulated terminal device loss on one live
/// device with real in-flight GPU work. The simulation never frees in-flight
/// resources, refuses later submissions before vkQueueSubmit, lets the live
/// GPU finish and retire the owned work, tears the device down on the live
/// wait-idle path, and proves recovery needs a new device/session.
#[cfg(any(test, feature = "diagnostics"))]
pub fn diagnostic_device_loss_control() -> Result<serde_json::Value> {
    use anyhow::ensure;
    use serde_json::json;
    use submission_faults::SubmissionFault;
    let device = VulkanDevice::new()?;
    #[cfg(target_os = "android")]
    crate::android::admit(&device)?;
    ensure!(
        device.inner.submission_timeline_enabled,
        "diagnostic device-loss control requires timeline semaphores"
    );
    let source = GpuBuffer::from_f32(&device, &[3.0, 1.0, 4.0, 1.5])?;
    let destination = GpuBuffer::zeros_f32(&device, 4)?;
    // Record every batch before the first submission so recording later
    // batches cannot reap the in-flight one before ownership is observed.
    let mut first = ComputeBatch::new(&device)?;
    first.copy_f32_range(&source, 0, &destination, 0, 4)?;
    let mut trigger = ComputeBatch::new(&device)?;
    trigger.copy_f32_range(&source, 0, &destination, 0, 4)?;
    let mut refused = ComputeBatch::new(&device)?;
    refused.copy_f32_range(&source, 0, &destination, 0, 4)?;
    let submitted = first.submit_async()?;
    let completion_is_timeline = submitted.timeline_wait().is_some();
    let submissions_before_loss = device.submission_count();
    let ownership_before_loss = arena_ownership_counts(&device)?;
    ensure!(
        ownership_before_loss.0 >= 1,
        "in-flight work was not registered before simulated loss: {ownership_before_loss:?}"
    );
    device
        .inner
        .arm_submission_fault(Some(SubmissionFault::DeviceLost));
    let fault_error = trigger
        .submit()
        .err()
        .context("simulated device loss did not fire")?;
    let fault_text = format!("{fault_error:#}");
    ensure!(
        fault_text.contains("simulated terminal device loss"),
        "unexpected device-loss error: {fault_text}"
    );
    let terminal_recorded = device.device_is_lost()
        && device.device_loss_is_simulated()
        && !device.inner.device_lost.load(Ordering::Acquire);
    ensure!(
        terminal_recorded,
        "simulated terminal state was not recorded distinctly from a genuine loss"
    );
    let ownership_after_loss = arena_ownership_counts(&device)?;
    ensure!(
        ownership_after_loss == ownership_before_loss,
        "simulated loss released in-flight ownership: {ownership_after_loss:?} != {ownership_before_loss:?}"
    );
    let refused_error = refused
        .submit()
        .err()
        .context("terminal device accepted a later submission")?;
    let refused_text = format!("{refused_error:#}");
    ensure!(
        refused_text.contains("terminal lost state"),
        "unexpected refused-submission error: {refused_text}"
    );
    let submissions_after_refusal = device.submission_count();
    let ownership_after_refusal = arena_ownership_counts(&device)?;
    ensure!(
        submissions_after_refusal == submissions_before_loss,
        "a refused submission reached vkQueueSubmit"
    );
    ensure!(
        ownership_after_refusal == ownership_before_loss,
        "a refused submission changed in-flight ownership: {ownership_after_refusal:?} != {ownership_before_loss:?}"
    );
    submitted
        .wait()
        .context("owned in-flight work did not complete after simulated loss")?;
    let after_completion = device.submission_arena_stats()?;
    let ownership_after_completion = arena_ownership_counts(&device)?;
    ensure!(
        ownership_after_completion == (0, 0, 0),
        "owned work was not retired exactly once: {ownership_after_completion:?}"
    );
    ensure!(
        after_completion.timeline_reaped_submissions >= 1,
        "owned completion was not reaped"
    );
    let teardown_values = after_completion.timeline_reaped_submissions;
    let simulated_flag = device.device_loss_is_simulated();
    drop(destination);
    drop(source);
    drop(device);
    let replacement = VulkanDevice::new()?;
    #[cfg(target_os = "android")]
    crate::android::admit(&replacement)?;
    ensure!(
        !replacement.device_is_lost(),
        "replacement device is unexpectedly terminal"
    );
    let replacement_source = GpuBuffer::from_f32(&replacement, &[5.0, 6.0, 7.0, 8.0])?;
    let replacement_destination = GpuBuffer::zeros_f32(&replacement, 4)?;
    let mut valid = ComputeBatch::new(&replacement)?;
    valid.copy_f32_range(&replacement_source, 0, &replacement_destination, 0, 4)?;
    valid.submit()?;
    let replacement_values = replacement_destination.read_f32(4)?;
    ensure!(
        replacement_values == vec![5.0, 6.0, 7.0, 8.0],
        "replacement device execution produced {replacement_values:?}"
    );
    Ok(json!({
        "control": "simulated_device_loss",
        "simulated": true,
        "genuineDriverErrorObserved": false,
        "fault": "device_lost",
        "faultFired": true,
        "faultError": fault_text,
        "terminalRecorded": terminal_recorded,
        "simulatedFlag": simulated_flag,
        "genuineDeviceLostFlag": false,
        "completionIsTimeline": completion_is_timeline,
        "submissionsBeforeLoss": submissions_before_loss,
        "submissionsAfterRefusal": submissions_after_refusal,
        "refusedError": refused_text,
        "ownershipBeforeLoss": {
            "inFlight": ownership_before_loss.0,
            "inFlightBuffers": ownership_before_loss.1,
            "inFlightBoundBuffers": ownership_before_loss.2,
        },
        "ownershipAfterLoss": {
            "inFlight": ownership_after_loss.0,
            "inFlightBuffers": ownership_after_loss.1,
            "inFlightBoundBuffers": ownership_after_loss.2,
        },
        "ownershipAfterRefusal": {
            "inFlight": ownership_after_refusal.0,
            "inFlightBuffers": ownership_after_refusal.1,
            "inFlightBoundBuffers": ownership_after_refusal.2,
        },
        "ownershipAfterCompletion": {
            "inFlight": ownership_after_completion.0,
            "inFlightBuffers": ownership_after_completion.1,
            "inFlightBoundBuffers": ownership_after_completion.2,
        },
        "timelineReapedSubmissions": teardown_values,
        "teardown": "live device_wait_idle path (simulated loss does not skip it)",
        "replacementDevice": "new device and session",
        "replacementValues": replacement_values,
    }))
}

fn watchdog_slice_dispatch_budget_for(
    vendor_id: u32,
    device_id: u32,
    env_override: Option<&OsStr>,
) -> usize {
    if let Some(value) = env_override {
        if let Some(parsed) = value
            .to_string_lossy()
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|budget| *budget > 0)
        {
            return parsed;
        }
    }
    if is_intel_gen9_pci_id(vendor_id, device_id) {
        GEN9_WATCHDOG_SLICE_DISPATCHES
    } else {
        1
    }
}

struct DescriptorPoolArenaChunk {
    pool: vk::DescriptorPool,
    remaining_sets: u32,
    remaining_storage_descriptors: u32,
    storage_descriptor_capacity: u32,
}

struct UploadArenaChunk {
    buffer: GpuBuffer,
    used_bytes: usize,
}

pub(crate) struct PersistentUploadArena {
    chunks: Mutex<Vec<UploadArenaChunk>>,
    in_use: AtomicBool,
}

impl PersistentUploadArena {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            chunks: Mutex::new(Vec::new()),
            in_use: AtomicBool::new(false),
        })
    }

    fn acquire(&self) -> Result<()> {
        self.in_use
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| anyhow!("persistent Vulkan upload arena already has an active batch"))
    }

    fn release(&self) {
        self.in_use.store(false, Ordering::Release);
    }

    pub(crate) fn buffer_count(&self) -> Result<usize> {
        self.chunks
            .lock()
            .map(|chunks| chunks.len())
            .map_err(|_| anyhow!("persistent Vulkan upload arena lock was poisoned"))
    }
}

enum UploadArenaStorage {
    Local(Vec<UploadArenaChunk>),
    Persistent(Arc<PersistentUploadArena>),
}

struct DispatchDependencyTrace {
    pending_shader_read_owners: HashMap<BufferRegionKey, u64>,
    pending_shader_write_owners: HashMap<BufferRegionKey, u64>,
    edges: HashMap<(u64, u64, DispatchHazard), usize>,
    overlapping_views: HashMap<OverlappingViewHazard, usize>,
    /// Same-buffer, different-key pairs examined, whether or not their ranges
    /// overlapped. Without this the zero-overlap case would be indistinguishable
    /// from a loop that never saw a comparable pair.
    distinct_view_pairs_examined: usize,
}

/// Whether two region keys describe byte ranges of the same `VkBuffer` that
/// overlap without being the same view. Equal keys are the case the elision check
/// already handles, so they are excluded here.
fn view_key_overlaps(current: BufferRegionKey, pending: BufferRegionKey) -> bool {
    current.buffer == pending.buffer
        && current != pending
        && current.offset < pending.offset + pending.size
        && pending.offset < current.offset + current.size
}

/// A binding whose byte range overlaps a region touched since the last shader
/// barrier without being *identical* to it.
///
/// The elision check compares `BufferRegionKey` equality, because two buffer
/// views of one allocation are the engine's unit of access. Overlapping but
/// unequal views are therefore invisible to it: the hazard is real, but the keys
/// do not match, so no barrier is inserted. Recording them is a diagnostic only —
/// the dispatcher does not act on it — because acting on it would change barrier
/// placement and needs its own numerical verification.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
struct OverlappingViewHazard {
    pending: BufferRegionKey,
    current: BufferRegionKey,
    pending_shader: Option<u64>,
    current_shader: u64,
}

struct KernelTimestampProfile {
    timestamp_period_ns: f64,
    timestamp_valid_bits: u32,
    report_diagnostics: bool,
    /// Every `sample_stride`-th dispatch of a shader is timestamped, and the first one
    /// always is, so no shader can be starved out of the profile by the stride.
    sample_stride: usize,
    /// A dedicated query pair covering the whole submission. It cannot be derived from
    /// the brackets once they are sampled, and the span is the one number that must
    /// stay exact for the unattributed share to mean anything.
    span_pool: vk::QueryPool,
    /// Exact per-shader dispatch counts, maintained whether or not brackets are taken.
    dispatches_by_shader: HashMap<u64, usize>,
    dispatches: usize,
    sampled: usize,
    pending_sample: bool,
    chunks: Vec<KernelTimestampQueryChunk>,
}

/// One timestamped dispatch, with the shape it ran at so that two brackets are only
/// ever compared when they describe the same work.
#[derive(Clone, Copy)]
struct KernelTimestampSample {
    shader: u64,
    /// Hash of the grid, push constants and binding count.
    shape: u64,
    groups: [u32; 3],
    /// Whether the dispatch was recorded directly after a memory barrier. A bracket
    /// that starts after a barrier can contain the barrier's flush and the dispatch's
    /// launch latency, while a bracket that follows another dispatch back to back
    /// contains execution only, so the two populations are kept apart instead of
    /// averaged together.
    after_barrier: bool,
    /// Operation class active when the dispatch was recorded, captured on the
    /// recording thread so later retirement attributes the interval correctly.
    op: &'static str,
    phase: Option<&'static str>,
}

struct KernelTimestampQueryChunk {
    pool: vk::QueryPool,
    samples: Vec<KernelTimestampSample>,
}

#[derive(Default)]
struct KernelTimestampStats {
    /// Every dispatch of this shader, sampled or not.
    dispatches: usize,
    sampled: usize,
    ticks: u128,
}

/// Sampled statistics for one (shader, shape) pair, split by placement.
#[derive(Default)]
struct KernelTimestampPlacement {
    groups: [u32; 3],
    after_barrier_dispatches: usize,
    after_barrier_ticks: u128,
    after_dispatch_dispatches: usize,
    after_dispatch_ticks: u128,
}

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq, Ord, PartialOrd)]
enum DispatchHazard {
    ReadAfterWrite,
    WriteAfterRead,
    WriteAfterWrite,
}

impl DispatchHazard {
    fn as_str(self) -> &'static str {
        match self {
            Self::ReadAfterWrite => "raw",
            Self::WriteAfterRead => "war",
            Self::WriteAfterWrite => "waw",
        }
    }
}

/// Structural signature for the descriptor ABI used by a compute kernel.
///
/// Vulkan descriptor set layouts do not need to have the same raw handle to be
/// compatible; they need to be identically defined. Hierarchos currently uses
/// one contiguous set of storage-buffer bindings starting at binding zero, so
/// the binding count fully defines that set-layout ABI.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
struct DescriptorLayoutSignature {
    binding_count: u32,
}

/// Structural signature for the pipeline-layout ABI relevant to descriptor
/// retention and push-constant state.
///
/// Descriptor bindings remain compatible across pipeline transitions only when
/// the set layouts and push-constant ranges are identically defined. Keeping a
/// semantic signature here lets the device interner share Vulkan layout handles
/// and lets the command recorder retain state across compatible kernels.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
struct PipelineLayoutSignature {
    descriptor: DescriptorLayoutSignature,
    push_constant_size: u32,
}

#[derive(Default)]
struct LayoutInterner {
    descriptor_layouts: HashMap<DescriptorLayoutSignature, vk::DescriptorSetLayout>,
    pipeline_layouts: HashMap<PipelineLayoutSignature, vk::PipelineLayout>,
    compute_pipelines: HashMap<ComputePipelineSignature, Weak<SharedComputePipeline>>,
}

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
struct ComputePipelineSignature {
    shader: u64,
    layout: PipelineLayoutSignature,
    /// Forced subgroup width for this pipeline, 0 when the device default (or
    /// device-wide override) applies. Part of the identity so a WMMA pipeline
    /// compiled for wave32 is never handed to a caller that wanted the default.
    subgroup: u32,
}

/// Layers and graphs on the same logical device often instantiate identical
/// kernels. Share their compiled pipeline, while keeping access annotations on
/// each kernel because those annotations belong to the command recorder.
/// Weak interner entries release driver memory when the last kernel is dropped.
struct SharedComputePipeline {
    #[cfg(target_os = "android")]
    trace: android::Pipeline,
    inner: Arc<DeviceInner>,
    pipeline: vk::Pipeline,
}

impl Drop for SharedComputePipeline {
    fn drop(&mut self) {
        unsafe { self.inner.device.destroy_pipeline(self.pipeline, None) };
    }
}

fn intern_kernel_layouts(
    device: &VulkanDevice,
    descriptor_signature: DescriptorLayoutSignature,
    pipeline_signature: PipelineLayoutSignature,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout)> {
    let mut interner = device
        .inner
        .layout_interner
        .lock()
        .map_err(|_| anyhow!("Vulkan layout interner lock was poisoned"))?;

    let descriptor_set_layout = if let Some(layout) = interner
        .descriptor_layouts
        .get(&descriptor_signature)
        .copied()
    {
        layout
    } else {
        let _descriptor_phase =
            crate::profile::PhaseGuard::enter("graph.open.kernels.descriptors");
        let bindings: Vec<_> = (0..descriptor_signature.binding_count)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let layout = unsafe {
            device
                .inner
                .device
                .create_descriptor_set_layout(&layout_info, None)
        }
        .map_err(|err| anyhow!("creating interned Vulkan descriptor set layout: {err:?}"))?;
        interner
            .descriptor_layouts
            .insert(descriptor_signature, layout);
        layout
    };

    let pipeline_layout =
        if let Some(layout) = interner.pipeline_layouts.get(&pipeline_signature).copied() {
            layout
        } else {
            let _pipeline_phase =
                crate::profile::PhaseGuard::enter("graph.open.kernels.pipelines");
            let set_layouts = [descriptor_set_layout];
            let push_ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(pipeline_signature.push_constant_size)];
            let mut pipeline_layout_info =
                vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            if pipeline_signature.push_constant_size != 0 {
                pipeline_layout_info = pipeline_layout_info.push_constant_ranges(&push_ranges);
            }
            let layout = unsafe {
                device
                    .inner
                    .device
                    .create_pipeline_layout(&pipeline_layout_info, None)
            }
            .map_err(|err| anyhow!("creating interned Vulkan pipeline layout: {err:?}"))?;
            interner.pipeline_layouts.insert(pipeline_signature, layout);
            layout
        };

    Ok((descriptor_set_layout, pipeline_layout))
}

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
struct BufferRegionKey {
    buffer: u64,
    offset: u64,
    size: u64,
}

/// FNV-1a, and the hasher the per-dispatch pending-region sets use.
///
/// Those sets are the hottest hashed structure in a recorded step: every
/// dispatch probes them once per binding for aliasing and inserts each binding's
/// region into them, which on the Gen9 target is thousands of dispatches at ~20
/// bindings each. FNV-1a over a 24-byte key is several times cheaper than the
/// default SipHash, needs no dependency (this crate already carries the same
/// function for shader signatures and `build.rs` uses it too), and is
/// membership-equivalent by construction: the sets are only ever probed for
/// containment and cleared as a whole, so a different hash cannot change which
/// barrier is emitted, only what the probe costs. Its fixed seed also makes the
/// set layout reproducible across runs, which the default randomized state does
/// not.
struct Fnv1a64Hasher(u64);

impl Default for Fnv1a64Hasher {
    fn default() -> Self {
        Self(0xcbf29ce484222325)
    }
}

impl Hasher for Fnv1a64Hasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut hash = self.0;
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        self.0 = hash;
    }
}

type PendingRegionSet = HashSet<BufferRegionKey, BuildHasherDefault<Fnv1a64Hasher>>;

#[derive(Hash, Eq, PartialEq)]
struct DescriptorSetCacheKey {
    layout: DescriptorLayoutSignature,
    buffers: Vec<BufferRegionKey>,
}

/// Test-only accounting of session retirements by caller. A retirement is a
/// host publication point, not necessarily a unique queue submission: it
/// records the session, submits it and waits before the caller can read host
/// memory or record a private batch. Keep both the event count and the measured
/// blocking cost so a high-frequency cheap retirement is not mistaken for the
/// dominant latency source.
#[cfg(test)]
pub(crate) mod retirement_report {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    #[derive(Default)]
    struct Row {
        count: u64,
        dispatches: u64,
        elapsed: Duration,
        host: Duration,
    }

    type Key = (&'static str, u32);

    fn rows() -> &'static Mutex<BTreeMap<Key, Row>> {
        static ROWS: OnceLock<Mutex<BTreeMap<Key, Row>>> = OnceLock::new();
        ROWS.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    pub(crate) fn enabled() -> bool {
        std::env::var_os("HIERARCHOS_VULKAN_SUBMISSION_REPORT").is_some()
    }

    pub(crate) fn record(
        location: &'static std::panic::Location<'static>,
        elapsed: Duration,
        dispatches: usize,
        host: Duration,
    ) {
        if !enabled() {
            return;
        }
        if let Ok(mut rows) = rows().lock() {
            let row = rows.entry((location.file(), location.line())).or_default();
            row.count += 1;
            row.dispatches += dispatches as u64;
            row.elapsed += elapsed;
            row.host += host;
        }
    }

    /// `(file, line, count, dispatches, submit_and_wait, host_rebuild)`.
    ///
    /// The two durations are disjoint: `host_rebuild` is the command-buffer and
    /// upload-arena replacement the retirement performs on the CPU, while the
    /// wait duration is the fence or timeline semaphore join. Reporting them
    /// separately is what separates removable host churn from GPU completion a
    /// caller genuinely depends on.
    pub(crate) fn take() -> Vec<(&'static str, u32, u64, u64, Duration, Duration)> {
        let mut rows = match rows().lock() {
            Ok(rows) => rows,
            Err(poisoned) => poisoned.into_inner(),
        };
        let report = rows
            .iter()
            .map(|(&(file, line), row)| {
                (
                    file,
                    line,
                    row.count,
                    row.dispatches,
                    row.elapsed,
                    row.host,
                )
            })
            .collect();
        rows.clear();
        report
    }
}

/// Test-only accounting of logical queue submissions by call site. Nothing is
/// recorded unless `HIERARCHOS_VULKAN_SUBMISSION_REPORT` is set, and the whole
/// module is compiled out of non-test builds.
#[cfg(test)]
pub(crate) mod submission_report {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};

    type Key = (&'static str, u32);

    fn counts() -> &'static Mutex<BTreeMap<Key, u64>> {
        static COUNTS: OnceLock<Mutex<BTreeMap<Key, u64>>> = OnceLock::new();
        COUNTS.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    pub(crate) fn enabled() -> bool {
        std::env::var_os("HIERARCHOS_VULKAN_SUBMISSION_REPORT").is_some()
    }

    pub(crate) fn record(location: &'static std::panic::Location<'static>) {
        if !enabled() {
            return;
        }
        if let Ok(mut counts) = counts().lock() {
            *counts
                .entry((location.file(), location.line()))
                .or_insert(0) += 1;
        }
    }

    pub(crate) fn take() -> Vec<(&'static str, u32, u64)> {
        let mut counts = match counts().lock() {
            Ok(counts) => counts,
            Err(poisoned) => poisoned.into_inner(),
        };
        let report = counts
            .iter()
            .map(|(&(file, line), &count)| (file, line, count))
            .collect();
        counts.clear();
        report
    }
}

impl DeviceInner {
    /// Scheduling policy for a new command batch on this device. The stable
    /// configuration was resolved once at device creation; only the adaptive
    /// slice-budget hint is folded in here, exactly as before.
    fn compute_batch_watchdog_policy(&self) -> WatchdogSubmissionPolicy {
        let mut policy = self.watchdog_submission_policy;
        if policy.slice_budget_window.is_some() {
            let hint = self
                .watchdog_slice_dispatch_budget_hint
                .load(Ordering::Relaxed);
            policy.slice_dispatch_budget = policy.slice_dispatch_budget.max(hint);
        }
        policy
    }
}

impl ComputeBatch {
    pub(crate) fn new(device: &VulkanDevice) -> Result<Self> {
        let policy = device.inner.compute_batch_watchdog_policy();
        Self::new_with_upload_storage_and_policy(
            device,
            UploadArenaStorage::Local(Vec::new()),
            policy,
        )
    }

    pub(crate) fn new_with_persistent_upload_arena(
        device: &VulkanDevice,
        upload_arena: Arc<PersistentUploadArena>,
    ) -> Result<Self> {
        let policy = device.inner.compute_batch_watchdog_policy();
        Self::new_with_persistent_upload_arena_and_policy(device, upload_arena, policy)
    }

    fn new_with_persistent_upload_arena_and_policy(
        device: &VulkanDevice,
        upload_arena: Arc<PersistentUploadArena>,
        policy: WatchdogSubmissionPolicy,
    ) -> Result<Self> {
        upload_arena.acquire()?;
        {
            let mut chunks = match upload_arena.chunks.lock() {
                Ok(chunks) => chunks,
                Err(_) => {
                    upload_arena.release();
                    bail!("persistent Vulkan upload arena lock was poisoned");
                }
            };
            for chunk in chunks.iter_mut() {
                chunk.used_bytes = 0;
            }
        }
        let mut batch = Self::new_with_upload_storage_and_policy(
            device,
            UploadArenaStorage::Persistent(Arc::clone(&upload_arena)),
            policy,
        );
        if batch.is_err() {
            upload_arena.release();
        }
        if let Ok(batch) = batch.as_mut() {
            batch.enable_watchdog_submission_slicing();
        }
        batch
    }

    fn new_with_upload_storage_and_policy(
        device: &VulkanDevice,
        upload_arena: UploadArenaStorage,
        watchdog_policy: WatchdogSubmissionPolicy,
    ) -> Result<Self> {
        let command_buffer = device.inner.acquire_compute_command_buffer()?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        if let Err(err) = device.inner.with_command_pool_host_access(|| unsafe {
            device
                .inner
                .device
                .begin_command_buffer(command_buffer, &begin)
        })? {
            device.inner.recycle_compute_command_buffer(command_buffer);
            return Err(anyhow!("beginning Vulkan compute batch: {err:?}"));
        }
        if device.is_multi_physical_device_logical_device() {
            device.inner.with_command_pool_host_access(|| unsafe {
                device
                    .inner
                    .device
                    .cmd_set_device_mask(command_buffer, device.device_mask);
            })?;
        }
        let explicit_kernel_profile = std::env::var_os(KERNEL_PROFILE_ENV).is_some();
        let scheduler_kernel_profile = device
            .inner
            .scheduler_kernel_timestamp_collection_enabled
            .load(Ordering::Acquire);
        let kernel_timestamp_profile = if explicit_kernel_profile || scheduler_kernel_profile {
            let queue_families = unsafe {
                device
                    .inner
                    .instance
                    .get_physical_device_queue_family_properties(device.physical_device)
            };
            let queue_family = queue_families
                .get(device.inner.queue_family_index as usize)
                .with_context(|| {
                    format!(
                        "selected Vulkan queue family {} disappeared while enabling kernel profiling",
                        device.inner.queue_family_index
                    )
                })?;
            if queue_family.timestamp_valid_bits == 0 {
                if explicit_kernel_profile {
                    device.inner.recycle_compute_command_buffer(command_buffer);
                    bail!(
                        "{KERNEL_PROFILE_ENV}=1 requires compute timestamp queries, but Vulkan device {:?} reports timestampValidBits=0 for queue family {}",
                        device.name(),
                        device.inner.queue_family_index
                    );
                }
                None
            } else {
                let properties = unsafe {
                    device
                        .inner
                        .instance
                        .get_physical_device_properties(device.physical_device)
                };
                // The scheduler consumes this profile's totals when it decides how to
                // schedule, so its collection stays exact; only the explicit diagnostic
                // run samples, because that is the one whose own timestamps distort the
                // step it is measuring.
                let sample_stride = if explicit_kernel_profile {
                    std::env::var(KERNEL_PROFILE_SAMPLE_STRIDE_ENV)
                        .ok()
                        .and_then(|value| value.trim().parse::<usize>().ok())
                        .filter(|&stride| stride > 0)
                        .unwrap_or(KERNEL_PROFILE_DEFAULT_SAMPLE_STRIDE)
                } else {
                    1
                };
                let span_pool = unsafe {
                    device.inner.device.create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(2),
                        None,
                    )
                }
                .map_err(|err| anyhow!("creating Vulkan kernel-profile span pool: {err:?}"))?;
                if let Err(err) = device.inner.with_command_pool_host_access(|| unsafe {
                    device
                        .inner
                        .device
                        .cmd_reset_query_pool(command_buffer, span_pool, 0, 2);
                    device.inner.device.cmd_write_timestamp(
                        command_buffer,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        span_pool,
                        0,
                    );
                }) {
                    unsafe { device.inner.device.destroy_query_pool(span_pool, None) };
                    device.inner.recycle_compute_command_buffer(command_buffer);
                    return Err(err);
                }
                Some(KernelTimestampProfile {
                    timestamp_period_ns: f64::from(properties.limits.timestamp_period),
                    timestamp_valid_bits: queue_family.timestamp_valid_bits,
                    report_diagnostics: explicit_kernel_profile,
                    sample_stride,
                    span_pool,
                    dispatches_by_shader: HashMap::new(),
                    dispatches: 0,
                    sampled: 0,
                    pending_sample: false,
                    chunks: Vec::new(),
                })
            }
        } else {
            None
        };
        Ok(Self {
            inner: Arc::clone(&device.inner),
            device: device.clone(),
            command_buffer,
            descriptor_pools: Vec::new(),
            descriptor_set_cache: HashMap::new(),
            #[cfg(target_os = "android")]
            android_dispatches: Vec::new(),
            descriptor_sets_allocated: 0,
            dispatch_count: 0,
            shader_barrier_count: 0,
            pipeline_bind_count: 0,
            descriptor_bind_count: 0,
            push_constant_write_count: 0,
            upload_count: 0,
            upload_bytes: 0,
            upload_arena,
            recyclable_buffer_keepalives: HashMap::new(),
            bound_buffer_keepalives: HashMap::new(),
            scratch_lease_keepalives: HashMap::new(),
            bound_pipeline: None,
            bound_descriptor_pipeline_layout: None,
            bound_descriptor_layout: None,
            bound_descriptor_set: None,
            bound_descriptor_buffers: Vec::new(),
            pushed_constant_layout: None,
            pushed_constants: Vec::new(),
            pending_shader_buffers: PendingRegionSet::default(),
            pending_shader_reads: PendingRegionSet::default(),
            pending_shader_writes: PendingRegionSet::default(),
            barrier_since_last_dispatch: false,
            dispatch_dependency_trace: std::env::var_os("HIERARCHOS_VULKAN_TRACE_DISPATCH_CHAINS")
                .map(|_| DispatchDependencyTrace {
                    pending_shader_read_owners: HashMap::new(),
                    pending_shader_write_owners: HashMap::new(),
                    edges: HashMap::new(),
                    overlapping_views: HashMap::new(),
                    distinct_view_pairs_examined: 0,
                }),
            kernel_timestamp_profile,
            watchdog_policy,
            watchdog_submission_slicing: false,
            submission_lifecycle: SubmissionLifecycle::HostConsumption,
            dispatches_since_submission: 0,
            profile_membership: Vec::new(),
            session_owned: false,
            finished: false,
        })
    }

    pub(crate) fn enable_watchdog_submission_slicing(&mut self) {
        self.watchdog_submission_slicing = self.watchdog_policy.slicing_requested;
    }

    /// Split long synchronous command streams at safe command boundaries on
    /// devices whose driver watchdog applies to a submitted GPU job: the AMD
    /// target on Linux (amdgpu's scheduler timeout) and the Intel Gen9/Gen9.5
    /// target on Windows, where the same pattern was ported after those parts
    /// were measured losing the device the other way. Waiting for each slice
    /// before recording the next preserves command and FP evaluation order
    /// while giving the kernel regular retirement points.
    ///
    /// Set HIERARCHOS_VULKAN_WATCHDOG_SUBMISSIONS=0 to restore the legacy
    /// single-submit path, or =1 to force this behavior on another platform.
    pub(crate) fn watchdog_checkpoint(&mut self) -> Result<()> {
        let due = self.dispatches_since_submission >= self.watchdog_policy.slice_dispatch_budget;
        self.watchdog_checkpoint_when(due)
    }

    /// Retire an optional phase boundary. This is the only checkpoint class the
    /// policy's `phase_coalesce_dispatches` bound may defer; a bound of zero
    /// retires every optional phase boundary, as the shipping default does.
    /// Host readback, cancellation and final completion retire the batch
    /// through their own unconditional submission paths, not through this
    /// optional phase hook.
    pub(crate) fn optional_phase_checkpoint(&mut self) -> Result<()> {
        let due = self
            .watchdog_policy
            .phase_boundary_due(self.dispatches_since_submission);
        self.watchdog_checkpoint_when(due)
    }

    fn watchdog_checkpoint_when(&mut self, due: bool) -> Result<()> {
        if self.watchdog_submission_slicing && due && self.dispatches_since_submission > 0 {
            if self.watchdog_policy.async_pipeline {
                // Deferred-wait route: publish this slice's memory effects with
                // one full compute-to-compute barrier (it covers read after
                // write, write after read and write after write across the
                // submission boundary), submit the slice asynchronously, and
                // keep recording into a fresh command buffer. The host wait is
                // deferred to the next genuine host-consumption boundary.
                self.slice_boundary_barrier()?;
                self.submit_and_restart_impl(true)?;
            } else {
                // `submit_and_restart` replaces the batch and therefore clears
                // the ordinary per-batch hazard sets. Publish shader writes
                // before the split so a dependent dispatch recorded in the next
                // submission still has an explicit Vulkan memory dependency.
                if !self.pending_shader_writes.is_empty() {
                    self.shader_barrier()?;
                }
                self.submit_and_restart_impl(false)?;
            }
        }
        Ok(())
    }

    /// Full compute-to-compute memory barrier used at a deferred-pipeline slice
    /// boundary. Unlike the elided `shader_barrier` (source access shader
    /// write only), it also orders a later write against an earlier read, so
    /// every hazard class across the submission split has an explicit Vulkan
    /// memory dependency; queue submission order alone is not relied on.
    fn slice_boundary_barrier(&mut self) -> Result<()> {
        if self.pending_shader_buffers.is_empty() {
            return Ok(());
        }
        let barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barriers,
                &[],
                &[],
            );
        })?;
        self.shader_barrier_count = self
            .shader_barrier_count
            .checked_add(1)
            .context("Vulkan compute-batch shader-barrier count overflow")?;
        self.barrier_since_last_dispatch = true;
        self.pending_shader_buffers.clear();
        self.pending_shader_reads.clear();
        self.pending_shader_writes.clear();
        Ok(())
    }

    pub(crate) fn upload_f32(&mut self, dst: &GpuBuffer, values: &[f32]) -> Result<()> {
        if values.iter().any(|value| !value.is_finite()) {
            bail!("refusing to upload non-finite FP32 values");
        }
        self.upload_bytes(dst, bytemuck::cast_slice(values))
    }

    pub(crate) fn upload_u32(&mut self, dst: &GpuBuffer, values: &[u32]) -> Result<()> {
        self.upload_bytes(dst, bytemuck::cast_slice(values))
    }

    fn upload_bytes(&mut self, dst: &GpuBuffer, bytes: &[u8]) -> Result<()> {
        self.upload_bytes_with_staging(dst, bytes, false)
    }

    fn upload_bytes_with_staging(
        &mut self,
        dst: &GpuBuffer,
        bytes: &[u8],
        transient: bool,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &dst.allocation.inner) {
            bail!("upload destination and compute batch belong to different Vulkan devices");
        }
        if bytes.is_empty() || bytes.len() > dst.allocation.size_bytes {
            bail!(
                "batch upload size {} is outside destination capacity 1..={}",
                bytes.len(),
                dst.allocation.size_bytes
            );
        }
        // Record any deferred zero fill first: this upload writes a prefix, and
        // the destination's remaining bytes must still be the zeros it
        // promised.
        let device = self.device.clone();
        device.drain_pending_clears(self, &[dst])?;
        self.retain_recyclable_buffers(&[dst]);
        // Always stage batch uploads, even when the destination allocation is
        // host-visible. A command batch can record several writes to the same
        // scratch buffer before submission; directly mapping the destination
        // would let a later host write overwrite data that an earlier recorded
        // dispatch has not consumed yet. Staging turns those writes into ordered
        // Vulkan copies and makes single-submit replay correct on integrated
        // GPUs where DEVICE_LOCAL memory is commonly HOST_VISIBLE as well.
        let (staging_buffer, staging_offset) = if transient {
            // Streamed weights have a strict one-expert lifetime. Keep exact-size
            // staging only until retirement, rather than retaining an arena chunk
            // in the device recycle pool after the expert has been released.
            let staging = GpuBuffer::new_host_visible(&device, bytes.len())?;
            staging.write_mapped(bytes)?;
            self.retain_bound_buffers(&[&staging, dst]);
            (staging.allocation.buffer, 0)
        } else {
            self.stage_upload(bytes)?
        };
        let regions = [vk::BufferCopy::default()
            .src_offset(staging_offset as u64)
            .dst_offset(dst.allocation.buffer_offset_bytes as u64)
            .size(bytes.len() as u64)];
        self.inner.with_command_pool_host_access(|| unsafe {
            // A tile may have been consumed by an earlier dispatch in this
            // batch. Its transfer overwrite must wait for those reads as well
            // as writes; the post-copy visibility barrier alone cannot order
            // this write-after-read hazard.
            let before = [vk::BufferMemoryBarrier::default()
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE,
                )
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(dst.allocation.buffer_offset_bytes as u64)
                .size(bytes.len() as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &before,
                &[],
            );
            self.inner.device.cmd_copy_buffer(
                self.command_buffer,
                staging_buffer,
                dst.allocation.buffer,
                &regions,
            );
            let barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(dst.allocation.buffer_offset_bytes as u64)
                .size(bytes.len() as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barriers,
                &[],
            );
        })?;
        self.upload_count = self
            .upload_count
            .checked_add(1)
            .context("Vulkan compute-batch upload count overflow")?;
        self.upload_bytes = self
            .upload_bytes
            .checked_add(bytes.len())
            .context("Vulkan compute-batch upload byte count overflow")?;
        Ok(())
    }

    fn stage_upload(&mut self, bytes: &[u8]) -> Result<(vk::Buffer, usize)> {
        match &mut self.upload_arena {
            UploadArenaStorage::Local(chunks) => {
                stage_upload_in_chunks(&self.device, chunks, bytes)
            }
            UploadArenaStorage::Persistent(arena) => {
                let mut chunks = arena
                    .chunks
                    .lock()
                    .map_err(|_| anyhow!("persistent Vulkan upload arena lock was poisoned"))?;
                stage_upload_in_chunks(&self.device, &mut chunks, bytes)
            }
        }
    }

    pub(crate) fn descriptor_pool_count(&self) -> usize {
        self.descriptor_pools.len()
    }

    fn uses_persistent_upload_arena(&self) -> bool {
        matches!(self.upload_arena, UploadArenaStorage::Persistent(_))
    }

    /// Hold `buffers` until this command buffer retires. Distinct views of one
    /// allocation share it, so the allocation pointer is the key.
    fn retain_bound_buffers(&mut self, buffers: &[&GpuBuffer]) {
        for buffer in buffers {
            let key = std::sync::Arc::as_ptr(&buffer.allocation) as usize;
            if !self.bound_buffer_keepalives.contains_key(&key) {
                self.bound_buffer_keepalives.insert(key, (*buffer).clone());
            }
        }
    }

    fn retain_recyclable_buffers(&mut self, buffers: &[&GpuBuffer]) {
        for buffer in buffers {
            if let Some(lease) = buffer.allocation.scratch_lease {
                self.scratch_lease_keepalives
                    .entry(lease.lease_id)
                    .or_insert_with(|| (*buffer).clone());
                continue;
            }
            if !buffer.allocation.recycle_on_drop {
                continue;
            }
            self.recyclable_buffer_keepalives
                .entry(buffer.allocation.buffer.as_raw())
                .or_insert_with(|| (*buffer).clone());
        }
    }

    fn validate_local_upload_arena_ownership(&self) -> Result<()> {
        if let UploadArenaStorage::Local(chunks) = &self.upload_arena {
            if chunks
                .iter()
                .any(|chunk| Arc::strong_count(&chunk.buffer.allocation) != 1)
            {
                bail!("local Vulkan upload arena unexpectedly contains a shared staging buffer");
            }
        }
        Ok(())
    }

    fn retire_recyclable_buffers_on_timeline(&mut self, semaphore: vk::Semaphore, value: u64) {
        for buffer in self.recyclable_buffer_keepalives.values() {
            self.inner.register_buffer_timeline_use(
                buffer.allocation.buffer,
                semaphore,
                value,
            );
        }
        self.recyclable_buffer_keepalives.clear();
        // Register every bound buffer against the completion point before the
        // batch releases its keepalive clones. If a caller already dropped the
        // last external view, the clone's Drop detaches the raw allocation into
        // the device arena behind this timeline point. The arena therefore
        // holds no `Arc<GpuBufferAllocation>`, which would keep `DeviceInner`
        // alive in a reference cycle.
        let bound = std::mem::take(&mut self.bound_buffer_keepalives);
        for buffer in bound.values() {
            self.inner
                .register_buffer_timeline_use(buffer.allocation.buffer, semaphore, value);
        }
        drop(bound);
        for buffer in self.scratch_lease_keepalives.values() {
            if let Some(lease) = buffer.allocation.scratch_lease {
                self.inner
                    .register_scratch_lease_timeline_use(lease.lease_id, semaphore, value);
            }
        }
        self.scratch_lease_keepalives.clear();
    }

    fn detach_timeline_submission_resources(&mut self, semaphore: vk::Semaphore, value: u64) {
        let local_upload_allocations = match &self.upload_arena {
            UploadArenaStorage::Local(chunks) => {
                let chunks = match std::mem::replace(
                    &mut self.upload_arena,
                    UploadArenaStorage::Local(Vec::new()),
                ) {
                    UploadArenaStorage::Local(chunks) => chunks,
                    UploadArenaStorage::Persistent(_) => unreachable!(),
                };
                chunks
                    .into_iter()
                    .map(|chunk| chunk.buffer.into_detached_allocation())
                    .collect()
            }
            UploadArenaStorage::Persistent(_) => Vec::new(),
        };
        let command_buffer = std::mem::replace(&mut self.command_buffer, vk::CommandBuffer::null());
        let descriptor_pools = std::mem::take(&mut self.descriptor_pools);
        let kernel_timestamp_profile = self.kernel_timestamp_profile.take();
        self.inner.retire_submission_resources_on_timeline(
            #[cfg(target_os = "android")]
            std::mem::take(&mut self.android_dispatches),
            command_buffer,
            descriptor_pools,
            local_upload_allocations,
            kernel_timestamp_profile,
            semaphore,
            value,
        );
    }
}

fn stage_upload_in_chunks(
    device: &VulkanDevice,
    chunks: &mut Vec<UploadArenaChunk>,
    bytes: &[u8],
) -> Result<(vk::Buffer, usize)> {
    let aligned_len = align_up(bytes.len(), UPLOAD_ARENA_ALIGNMENT)
        .context("Vulkan upload arena size overflow")?;
    let can_reuse = chunks.last().is_some_and(|chunk| {
        align_up(chunk.used_bytes, UPLOAD_ARENA_ALIGNMENT)
            .and_then(|offset| offset.checked_add(bytes.len()))
            .is_some_and(|end| end <= chunk.buffer.allocation.size_bytes)
    });
    if !can_reuse {
        let capacity = UPLOAD_ARENA_CHUNK_BYTES.max(aligned_len);
        chunks.push(UploadArenaChunk {
            buffer: GpuBuffer::new_recyclable_host_visible(device, capacity)?,
            used_bytes: 0,
        });
    }
    let chunk = chunks
        .last_mut()
        .context("Vulkan upload arena failed to retain its staging chunk")?;
    let offset = align_up(chunk.used_bytes, UPLOAD_ARENA_ALIGNMENT)
        .context("Vulkan upload arena offset overflow")?;
    chunk.buffer.write_mapped_range(offset, bytes)?;
    chunk.used_bytes = offset
        .checked_add(bytes.len())
        .context("Vulkan upload arena offset overflow")?;
    Ok((chunk.buffer.allocation.buffer, offset))
}

impl ComputeBatch {
    pub(crate) fn descriptor_set_count(&self) -> usize {
        self.descriptor_sets_allocated
    }

    pub(crate) fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    /// The device this batch records against, so a caller that must size or
    /// allocate a buffer at record time does not need a separate handle.
    pub(crate) fn device(&self) -> &VulkanDevice {
        &self.device
    }

    pub(crate) fn shader_barrier_count(&self) -> usize {
        self.shader_barrier_count
    }

    pub(crate) fn pipeline_bind_count(&self) -> usize {
        self.pipeline_bind_count
    }

    pub(crate) fn descriptor_bind_count(&self) -> usize {
        self.descriptor_bind_count
    }

    pub(crate) fn push_constant_write_count(&self) -> usize {
        self.push_constant_write_count
    }

    pub(crate) fn upload_count(&self) -> usize {
        self.upload_count
    }

    pub(crate) fn uploaded_bytes(&self) -> usize {
        self.upload_bytes
    }

    pub(crate) fn upload_arena_buffer_count(&self) -> usize {
        match &self.upload_arena {
            UploadArenaStorage::Local(chunks) => chunks.len(),
            UploadArenaStorage::Persistent(arena) => arena.buffer_count().unwrap_or_default(),
        }
    }

    pub(crate) fn readback_f32(
        &mut self,
        src: &GpuBuffer,
        dst: &GpuBuffer,
        len: usize,
    ) -> Result<()> {
        self.readback_f32_range(src, 0, dst, 0, len)
    }

    pub(crate) fn readback_f32_range(
        &mut self,
        src: &GpuBuffer,
        src_offset: usize,
        dst: &GpuBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &src.allocation.inner)
            || !Arc::ptr_eq(&self.inner, &dst.allocation.inner)
        {
            bail!("readback buffers and compute batch belong to different Vulkan devices");
        }
        if !dst
            .allocation
            .memory_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            bail!("readback destination must be host-visible");
        }
        let bytes = len.checked_mul(4).context("readback size overflow")?;
        let src_offset_bytes = src_offset
            .checked_mul(4)
            .context("readback source offset overflow")?;
        let dst_offset_bytes = dst_offset
            .checked_mul(4)
            .context("readback destination offset overflow")?;
        let src_end = src_offset_bytes
            .checked_add(bytes)
            .context("readback source range overflow")?;
        let dst_end = dst_offset_bytes
            .checked_add(bytes)
            .context("readback destination range overflow")?;
        if bytes == 0 || src_end > src.allocation.size_bytes || dst_end > dst.allocation.size_bytes
        {
            bail!(
                "readback ranges src={src_offset_bytes}..{src_end} dst={dst_offset_bytes}..{dst_end} exceed source/destination capacities {}/{}",
                src.allocation.size_bytes,
                dst.allocation.size_bytes
            );
        }
        let src_buffer_offset_bytes = src.absolute_buffer_offset(src_offset_bytes)?;
        let dst_buffer_offset_bytes = dst.absolute_buffer_offset(dst_offset_bytes)?;
        self.retain_recyclable_buffers(&[src, dst]);
        self.inner.with_command_pool_host_access(|| unsafe {
            let src_barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(src.allocation.buffer)
                .offset(src_buffer_offset_bytes as u64)
                .size(bytes as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &src_barriers,
                &[],
            );
            let regions = [vk::BufferCopy::default()
                .src_offset(src_buffer_offset_bytes as u64)
                .dst_offset(dst_buffer_offset_bytes as u64)
                .size(bytes as u64)];
            self.inner.device.cmd_copy_buffer(
                self.command_buffer,
                src.allocation.buffer,
                dst.allocation.buffer,
                &regions,
            );
            let dst_barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(dst_buffer_offset_bytes as u64)
                .size(bytes as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &dst_barriers,
                &[],
            );
        })?;
        Ok(())
    }

    pub(crate) fn copy_f32(&mut self, src: &GpuBuffer, dst: &GpuBuffer, len: usize) -> Result<()> {
        self.copy_f32_range(src, 0, dst, 0, len)
    }

    pub(crate) fn copy_f32_range(
        &mut self,
        src: &GpuBuffer,
        src_offset: usize,
        dst: &GpuBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &src.allocation.inner)
            || !Arc::ptr_eq(&self.inner, &dst.allocation.inner)
        {
            bail!("copy buffers and compute batch belong to different Vulkan devices");
        }
        let bytes = len.checked_mul(4).context("device copy size overflow")?;
        let src_offset_bytes = src_offset
            .checked_mul(4)
            .context("device copy source offset overflow")?;
        let dst_offset_bytes = dst_offset
            .checked_mul(4)
            .context("device copy destination offset overflow")?;
        let src_end = src_offset_bytes
            .checked_add(bytes)
            .context("device copy source range overflow")?;
        let dst_end = dst_offset_bytes
            .checked_add(bytes)
            .context("device copy destination range overflow")?;
        if bytes == 0 || src_end > src.allocation.size_bytes || dst_end > dst.allocation.size_bytes
        {
            bail!(
                "device copy ranges src={src_offset_bytes}..{src_end} dst={dst_offset_bytes}..{dst_end} exceed source/destination capacities {}/{}",
                src.allocation.size_bytes,
                dst.allocation.size_bytes
            );
        }
        let src_buffer_offset_bytes = src.absolute_buffer_offset(src_offset_bytes)?;
        let dst_buffer_offset_bytes = dst.absolute_buffer_offset(dst_offset_bytes)?;
        if src.allocation.buffer == dst.allocation.buffer
            && src_buffer_offset_bytes == dst_buffer_offset_bytes
        {
            return Ok(());
        }
        let device = self.device.clone();
        device.drain_pending_clears(self, &[src, dst])?;
        self.retain_recyclable_buffers(&[src, dst]);
        self.inner.with_command_pool_host_access(|| unsafe {
            let pre_barriers = [
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::HOST_WRITE
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(src.allocation.buffer)
                    .offset(src_buffer_offset_bytes as u64)
                    .size(bytes as u64),
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(dst.allocation.buffer)
                    .offset(dst_buffer_offset_bytes as u64)
                    .size(bytes as u64),
            ];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::HOST
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &pre_barriers,
                &[],
            );
            let regions = [vk::BufferCopy::default()
                .src_offset(src_buffer_offset_bytes as u64)
                .dst_offset(dst_buffer_offset_bytes as u64)
                .size(bytes as u64)];
            self.inner.device.cmd_copy_buffer(
                self.command_buffer,
                src.allocation.buffer,
                dst.allocation.buffer,
                &regions,
            );
            let post_barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ,
                )
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(dst_buffer_offset_bytes as u64)
                .size(bytes as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &post_barriers,
                &[],
            );
        })?;
        Ok(())
    }

    pub(crate) fn release_buffer_to_external(
        &mut self,
        buffer: &GpuBuffer,
        len: usize,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &buffer.allocation.inner) {
            bail!("external-memory release buffer and compute batch belong to different Vulkan devices");
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .context("external-memory release size overflow")?;
        if bytes == 0 || bytes > buffer.allocation.size_bytes {
            bail!(
                "external-memory release size {bytes} is outside buffer capacity 1..={}",
                buffer.allocation.size_bytes
            );
        }
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::HOST_WRITE,
            )
            .dst_access_mask(vk::AccessFlags::empty())
            .src_queue_family_index(self.inner.queue_family_index)
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .buffer(buffer.allocation.buffer)
            .offset(buffer.allocation.buffer_offset_bytes as u64)
            .size(bytes as u64)];
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        })?;
        Ok(())
    }

    pub(crate) fn acquire_buffer_from_external(
        &mut self,
        buffer: &GpuBuffer,
        len: usize,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &buffer.allocation.inner) {
            bail!("external-memory acquire buffer and compute batch belong to different Vulkan devices");
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .context("external-memory acquire size overflow")?;
        if bytes == 0 || bytes > buffer.allocation.size_bytes {
            bail!(
                "external-memory acquire size {bytes} is outside buffer capacity 1..={}",
                buffer.allocation.size_bytes
            );
        }
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .dst_queue_family_index(self.inner.queue_family_index)
            .buffer(buffer.allocation.buffer)
            .offset(buffer.allocation.buffer_offset_bytes as u64)
            .size(bytes as u64)];
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        })?;
        Ok(())
    }

    pub(crate) fn fill_f32(&mut self, dst: &GpuBuffer, len: usize, value: f32) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &dst.allocation.inner) {
            bail!("fill destination and compute batch belong to different Vulkan devices");
        }
        let bytes = len.checked_mul(4).context("device fill size overflow")?;
        if bytes == 0 || bytes > dst.allocation.size_bytes {
            bail!(
                "device fill of {bytes} bytes exceeds destination capacity {}",
                dst.allocation.size_bytes
            );
        }
        let device = self.device.clone();
        device.drain_pending_clears(self, &[dst])?;
        self.retain_recyclable_buffers(&[dst]);
        self.inner.with_command_pool_host_access(|| unsafe {
            let pre_barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(dst.allocation.buffer_offset_bytes as u64)
                .size(bytes as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &pre_barriers,
                &[],
            );
            self.inner.device.cmd_fill_buffer(
                self.command_buffer,
                dst.allocation.buffer,
                dst.allocation.buffer_offset_bytes as u64,
                bytes as u64,
                value.to_bits(),
            );
            let post_barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(dst.allocation.buffer_offset_bytes as u64)
                .size(bytes as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &post_barriers,
                &[],
            );
        })?;
        Ok(())
    }

    pub(crate) fn fill_zero_f32(&mut self, dst: &GpuBuffer, len: usize) -> Result<()> {
        self.fill_f32(dst, len, 0.0)
    }

    pub(crate) fn update_f32_at(
        &mut self,
        dst: &GpuBuffer,
        index: usize,
        value: f32,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &dst.allocation.inner) {
            bail!("update destination and compute batch belong to different Vulkan devices");
        }
        if !value.is_finite() {
            bail!("refusing to update a non-finite FP32 value");
        }
        let relative_offset = index
            .checked_mul(std::mem::size_of::<f32>())
            .context("device update offset overflow")?;
        let end = relative_offset
            .checked_add(std::mem::size_of::<f32>())
            .context("device update range overflow")?;
        if end > dst.allocation.size_bytes {
            bail!(
                "device FP32 update at index {index} exceeds destination capacity {} bytes",
                dst.allocation.size_bytes
            );
        }
        let device = self.device.clone();
        device.drain_pending_clears(self, &[dst])?;
        let absolute_offset = dst
            .allocation
            .buffer_offset_bytes
            .checked_add(relative_offset)
            .context("device update absolute offset overflow")?;
        self.retain_recyclable_buffers(&[dst]);
        let bytes = value.to_ne_bytes();
        self.inner.with_command_pool_host_access(|| unsafe {
            let pre_barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE,
                )
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(absolute_offset as u64)
                .size(bytes.len() as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &pre_barriers,
                &[],
            );
            self.inner.device.cmd_update_buffer(
                self.command_buffer,
                dst.allocation.buffer,
                absolute_offset as u64,
                &bytes,
            );
            let post_barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst.allocation.buffer)
                .offset(absolute_offset as u64)
                .size(bytes.len() as u64)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &post_barriers,
                &[],
            );
        })?;
        Ok(())
    }

    fn allocate_descriptor_set(
        &mut self,
        layout: vk::DescriptorSetLayout,
        binding_count: usize,
    ) -> Result<vk::DescriptorSet> {
        let required_descriptors = u32::try_from(binding_count)
            .context("descriptor binding count exceeds Vulkan u32 range")?;
        let needs_pool = self.descriptor_pools.last().is_none_or(|chunk| {
            chunk.remaining_sets == 0 || chunk.remaining_storage_descriptors < required_descriptors
        });
        if needs_pool {
            self.descriptor_pools.push(
                self.inner
                    .acquire_descriptor_pool_chunk(required_descriptors)?,
            );
        }

        let chunk = self
            .descriptor_pools
            .last_mut()
            .context("descriptor arena failed to retain its allocation pool")?;
        let set_layouts = [layout];
        let allocate_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(chunk.pool)
            .set_layouts(&set_layouts);
        let descriptor_set = unsafe { self.inner.device.allocate_descriptor_sets(&allocate_info) }
            .map_err(|err| anyhow!("allocating Vulkan descriptor arena set: {err:?}"))?[0];
        chunk.remaining_sets -= 1;
        chunk.remaining_storage_descriptors -= required_descriptors;
        crate::profile::record_descriptor_set();
        self.descriptor_sets_allocated = self
            .descriptor_sets_allocated
            .checked_add(1)
            .context("descriptor arena set-count overflow")?;
        Ok(descriptor_set)
    }

    fn descriptor_set_for(
        &mut self,
        layout: vk::DescriptorSetLayout,
        layout_signature: DescriptorLayoutSignature,
        binding_count: usize,
        buffers: &[&GpuBuffer],
    ) -> Result<vk::DescriptorSet> {
        let key = DescriptorSetCacheKey {
            layout: layout_signature,
            buffers: buffers
                .iter()
                .map(|buffer| buffer.buffer_region_key())
                .collect(),
        };
        if let Some(descriptor_set) = self.descriptor_set_cache.get(&key) {
            return Ok(*descriptor_set);
        }

        let _phase = crate::profile::PhaseGuard::enter("descriptor.prepare");
        let descriptor_set = self.allocate_descriptor_set(layout, binding_count)?;
        let infos: Vec<_> = buffers
            .iter()
            .map(|buffer| {
                vk::DescriptorBufferInfo::default()
                    .buffer(buffer.allocation.buffer)
                    .offset(buffer.allocation.buffer_offset_bytes as u64)
                    .range(buffer.allocation.size_bytes as u64)
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { self.inner.device.update_descriptor_sets(&writes, &[]) };
        crate::profile::record_descriptor_update();
        self.descriptor_set_cache.insert(key, descriptor_set);
        Ok(descriptor_set)
    }

    #[cfg_attr(test, track_caller)]
    pub(crate) fn submit(self) -> Result<()> {
        #[cfg(test)]
        submission_report::record(std::panic::Location::caller());
        let submitted = self.submit_async()?;
        let wait_started = std::time::Instant::now();
        let result = submitted.wait();
        crate::profile::record_wait(
            wait_started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
        );
        result
    }

    /// Submit the current command stream synchronously and immediately replace
    /// it with a fresh command buffer that keeps the same upload-arena policy.
    /// This supports both graph phase boundaries that require host-visible
    /// completion and watchdog-safe job slicing on drivers with short GPU job
    /// timeouts.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn submit_and_restart(&mut self) -> Result<()> {
        self.submit_and_restart_impl(false)
    }

    #[cfg_attr(test, track_caller)]
    fn submit_and_restart_impl(&mut self, defer_wait: bool) -> Result<()> {
        #[cfg(test)]
        let caller = std::panic::Location::caller();
        #[cfg(test)]
        submission_report::record(caller);
        let device = self.device.clone();
        let watchdog_policy = self.watchdog_policy;
        let session_owned = self.session_owned;
        let watchdog_submission_slicing = self.watchdog_submission_slicing;
        let persistent_arena = match &self.upload_arena {
            UploadArenaStorage::Persistent(arena) => Some(Arc::clone(arena)),
            UploadArenaStorage::Local(_) => None,
        };

        // A persistent upload arena is exclusively acquired by a live batch,
        // so install a short-lived local placeholder before submitting `current`.
        // Once submission/wait releases the arena, the replacement can acquire
        // that same arena for the reverse phase.
        // Structural counters describe the stream a caller recorded, not the slice
        // that happens to be open at the end of it, so they survive a retirement
        // and are carried into the replacement batch. Reporting only the last
        // slice made the numbers a validation script compares (`dispatch_count`,
        // barrier and bind counts) shrink to the tail of a sliced stream, which
        // reads as a regression in the recorded structure when it is only a change
        // of submission granularity. The gate below uses the since-retirement
        // count instead, so it is unaffected.
        let retired_counts = StreamCounters::from_batch(self);
        // What the retirement is about to cost, which is the bound's own input:
        // the length of the submission that is retiring, and the wall time its
        // submission and completion actually take. This is the one place where
        // "what one submission holds" is a measurement rather than an estimate.
        let retired_dispatches = self.dispatches_since_submission;
        let budget_is_measured = !defer_wait
            && watchdog_submission_slicing
            && watchdog_policy.slice_budget_window.is_some()
            && retired_dispatches > 0;
        #[cfg(test)]
        let host_started = Instant::now();
        let placeholder = Self::new_with_upload_storage_and_policy(
            &device,
            UploadArenaStorage::Local(Vec::new()),
            watchdog_policy,
        )?;
        let mut current = std::mem::replace(self, placeholder);
        #[cfg(test)]
        let mut host_elapsed = host_started.elapsed();
        let started = Instant::now();
        let completion = if defer_wait {
            let permit = self.inner.begin_deferred_pipeline_slice();
            current.submission_lifecycle = SubmissionLifecycle::DeferredPipeline(permit);
            let submitted = current.submit_async();
            let elapsed_micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            let submitted = submitted?;
            if let Some(wait) = submitted.timeline_wait() {
                let point = SubmissionTimelinePoint {
                    semaphore: wait.semaphore,
                    value: wait.value,
                };
                drop(wait);
                // Timeline-capable device: the device arena owns the slice's
                // command buffer, descriptor pools and keepalives until this
                // value is observed, so dropping the handle is safe.
                drop(submitted);
                let oldest = self.inner.defer_pipeline_submission(point)?;
                if let Some(oldest) = oldest {
                    self.inner.wait_deferred_pipeline_point(oldest)?;
                    let _ = self.inner.reap_completed_submission_resources()?;
                }
                Ok(())
            } else {
                // Genuine fence-backed route: keep the synchronous wait.
                let wait_started = Instant::now();
                let result = submitted.wait();
                crate::profile::record_wait(
                    wait_started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                );
                result
            }
            .map(|()| elapsed_micros)
        } else {
            let submitted = current.submit();
            let elapsed_micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            submitted.map(|()| elapsed_micros)
        };
        let elapsed_micros = completion?;
        if let Some(arena) = persistent_arena {
            #[cfg(test)]
            let arena_started = Instant::now();
            *self = Self::new_with_persistent_upload_arena_and_policy(
                &device,
                arena,
                watchdog_policy,
            )?;
            #[cfg(test)]
            {
                host_elapsed += arena_started.elapsed();
            }
        }
        #[cfg(test)]
        retirement_report::record(
            caller,
            started.elapsed(),
            retired_dispatches,
            host_elapsed,
        );
        retired_counts.carry_into(self);
        self.session_owned = session_owned;
        self.watchdog_submission_slicing = watchdog_submission_slicing;
        self.watchdog_policy = watchdog_policy;
        self.submission_lifecycle = SubmissionLifecycle::HostConsumption;
        self.watchdog_policy.slice_dispatch_budget = if budget_is_measured {
            let calibrated = watchdog_slice_budget_after_retirement(
                watchdog_policy.slice_dispatch_budget,
                retired_dispatches,
                elapsed_micros,
                GEN9_WATCHDOG_SLICE_MICROS,
                watchdog_policy.slice_budget_window,
            );
            // Publish it for the batches that follow this one, so a bound learned
            // while the graph warms up is not re-learned per step.
            self.inner
                .watchdog_slice_dispatch_budget_hint
                .fetch_max(calibrated, Ordering::Relaxed);
            calibrated
        } else {
            watchdog_policy.slice_dispatch_budget
        };
        Ok(())
    }

    /// Record one deferred buffer zero into this command buffer.
    ///
    /// A fill is inserted before the dispatch (or transfer) that needs it and
    /// bracketed by the same transfer/shader barriers the upload path uses, so
    /// the zero is visible to the shader that reads it without a submission of
    /// its own.
    fn record_zero_fill(
        &mut self,
        allocation: &GpuBufferAllocation,
        size_bytes: usize,
    ) -> Result<()> {
        if !Arc::ptr_eq(&allocation.inner, &self.inner) {
            bail!("deferred Vulkan zero fill belongs to a different device");
        }
        let offset = allocation.buffer_offset_bytes as u64;
        let size = size_bytes as u64;
        let buffer = allocation.buffer;
        self.inner.with_command_pool_host_access(|| unsafe {
            let before = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer)
                .offset(offset)
                .size(size)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &before,
                &[],
            );
            self.inner
                .device
                .cmd_fill_buffer(self.command_buffer, buffer, offset, size, 0u32);
            let after = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer)
                .offset(offset)
                .size(size)];
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &after,
                &[],
            );
        })?;
        Ok(())
    }

    pub(crate) fn submit_async(self) -> Result<SubmittedComputeBatch> {
        self.submit_async_with_device_group_semaphores_and_submission_waits(&[], &[], &[])
    }

    pub(crate) fn submit_async_signal_raw_binary_semaphore(
        self,
        semaphore: vk::Semaphore,
    ) -> Result<SubmittedComputeBatch> {
        self.submit_async_with_raw_binary_semaphores(None, Some(semaphore))
    }

    pub(crate) fn submit_async_wait_raw_binary_semaphore(
        self,
        semaphore: vk::Semaphore,
    ) -> Result<SubmittedComputeBatch> {
        self.submit_async_with_raw_binary_semaphores(Some(semaphore), None)
    }

    pub(crate) fn submit_async_wait_signal_raw_binary_semaphores(
        self,
        wait: vk::Semaphore,
        signal: vk::Semaphore,
    ) -> Result<SubmittedComputeBatch> {
        self.submit_async_with_raw_binary_semaphores(Some(wait), Some(signal))
    }

    fn submit_async_with_raw_binary_semaphores(
        self,
        wait: Option<vk::Semaphore>,
        signal: Option<vk::Semaphore>,
    ) -> Result<SubmittedComputeBatch> {
        if self.device.is_multi_physical_device_logical_device() {
            bail!("raw external semaphore submission is only valid for an independent single-physical-device logical device");
        }
        if wait == Some(vk::Semaphore::null()) || signal == Some(vk::Semaphore::null()) {
            bail!("raw external semaphore submission received a null semaphore");
        }
        self.submit_recorded_with_dependencies(SubmissionDependencies {
            raw_wait: wait,
            raw_signal: signal,
            submission_waits: &[],
            device_group_waits: &[],
            device_group_signals: &[],
            error_context: "submitting Vulkan compute batch with external semaphore",
        })
    }

    pub(crate) fn submit_async_signal_device_group(
        self,
        semaphore: &DeviceGroupSemaphore,
        value: u64,
    ) -> Result<SubmittedComputeBatch> {
        let signals = [(semaphore, value)];
        self.submit_async_with_device_group_semaphores_and_submission_waits(&[], &[], &signals)
    }

    pub(crate) fn submit_async_wait_signal_device_group(
        self,
        wait_semaphore: &DeviceGroupSemaphore,
        wait_value: u64,
        signal_semaphore: &DeviceGroupSemaphore,
        signal_value: u64,
    ) -> Result<SubmittedComputeBatch> {
        let waits = [(wait_semaphore, wait_value)];
        let signals = [(signal_semaphore, signal_value)];
        self.submit_async_with_device_group_semaphores_and_submission_waits(&[], &waits, &signals)
    }

    /// Submit one device-group batch with arbitrary semaphore waits/signals.
    /// Replica-state broadcast uses this to signal both the reusable transport
    /// handoff and a separately persistent AdamW-retirement timeline value from
    /// the same source-copy submission.
    pub(crate) fn submit_async_device_group(
        self,
        waits: &[(&DeviceGroupSemaphore, u64)],
        signals: &[(&DeviceGroupSemaphore, u64)],
    ) -> Result<SubmittedComputeBatch> {
        self.submit_async_with_device_group_semaphores_and_submission_waits(&[], waits, signals)
    }

    /// Submit a device-group batch behind a previously submitted queue timeline
    /// value as well as the ordinary device-group handoff dependencies. This is
    /// the bridge that lets a new optimizer generation become CPU-visible as soon
    /// as its mutation tail is queued while independent replica source queues
    /// still wait for the exact GPU completion point before reading that state.
    pub(crate) fn submit_async_device_group_after_submission_timeline(
        self,
        submission_waits: &[SubmissionTimelineWait],
        waits: &[(&DeviceGroupSemaphore, u64)],
        signals: &[(&DeviceGroupSemaphore, u64)],
    ) -> Result<SubmittedComputeBatch> {
        self.submit_async_with_device_group_semaphores_and_submission_waits(
            submission_waits,
            waits,
            signals,
        )
    }

    /// Submit this batch behind one or more timeline values published by
    /// device-group transport. Duplicate semaphore waits are collapsed to the
    /// largest value so a coalesced AdamW range run emits the minimal Vulkan
    /// dependency set.
    pub(crate) fn submit_async_wait_device_group_timeline(
        self,
        waits: &[DeviceGroupTimelineWait],
    ) -> Result<SubmittedComputeBatch> {
        if waits.is_empty() {
            return self.submit_async();
        }
        let waits = DeviceGroupTimelineWait::coalesce(waits);
        let wait_refs = waits
            .iter()
            .map(|wait| (&wait.semaphore, wait.value))
            .collect::<Vec<_>>();
        self.submit_async_with_device_group_semaphores_and_submission_waits(&[], &wait_refs, &[])
    }

    fn submit_async_with_device_group_semaphores_and_submission_waits(
        self,
        submission_waits: &[SubmissionTimelineWait],
        waits: &[(&DeviceGroupSemaphore, u64)],
        signals: &[(&DeviceGroupSemaphore, u64)],
    ) -> Result<SubmittedComputeBatch> {
        if !waits.is_empty() || !signals.is_empty() {
            if !self.device.is_multi_physical_device_logical_device() {
                bail!("device-group semaphore submission requires a multi-physical-device logical device");
            }
            for (semaphore, value) in waits.iter().copied().chain(signals.iter().copied()) {
                if !Arc::ptr_eq(&self.inner, &semaphore.shared.inner) {
                    bail!("device-group semaphore belongs to a different Vulkan logical device");
                }
                if semaphore.is_timeline() && value == 0 {
                    bail!("device-group timeline semaphore values must be positive");
                }
            }
        }
        for wait in submission_waits {
            if !Arc::ptr_eq(&self.inner, &wait.inner) {
                bail!("submission timeline wait belongs to a different Vulkan logical device");
            }
            if wait.value == 0 {
                bail!("submission timeline semaphore values must be positive");
            }
        }
        self.submit_recorded_with_dependencies(SubmissionDependencies {
            raw_wait: None,
            raw_signal: None,
            submission_waits,
            device_group_waits: waits,
            device_group_signals: signals,
            error_context: "submitting Vulkan compute batch",
        })
    }

    /// The single queue-submission choke point. Every submit variant reaches
    /// `vkQueueSubmit` through this function, so the drain contract is enforced
    /// in one place: a batch without a deferred-pipeline permit is a
    /// host-consumption boundary and drains every deferred slice first.
    fn submit_recorded_with_dependencies(
        mut self,
        dependencies: SubmissionDependencies<'_>,
    ) -> Result<SubmittedComputeBatch> {
        let lifecycle = std::mem::replace(
            &mut self.submission_lifecycle,
            SubmissionLifecycle::HostConsumption,
        );
        // Terminal device state refuses every later submission before any
        // command-buffer recording or queue handoff can reach an unsafe device.
        if self.inner.terminal_device_unavailable() {
            return Err(anyhow!(
                "Vulkan device is in a terminal lost state; submission refused"
            ));
        }
        #[cfg(any(test, feature = "diagnostics"))]
        if self
            .inner
            .take_submission_fault(submission_faults::SubmissionFault::PreSubmit)
        {
            // Synthetic pre-submit failure: no completion identity is
            // registered, no fence or timeline point exists, and the batch
            // owner releases its command resources through its normal drop.
            return Err(anyhow!(
                "simulated pre-submit diagnostic failure before vkQueueSubmit"
            ));
        }
        #[cfg(any(test, feature = "diagnostics"))]
        if self
            .inner
            .take_submission_fault(submission_faults::SubmissionFault::DeviceLost)
        {
            // Simulation only: record a terminal state distinct from a genuine
            // driver loss. In-flight GPU work is not freed by this flag; a
            // live device still awaits and retires it normally.
            self.inner.simulated_device_lost.store(true, Ordering::Release);
            return Err(anyhow!(
                "simulated terminal device loss diagnostic; submission refused"
            ));
        }
        let deferred_pipeline = matches!(lifecycle, SubmissionLifecycle::DeferredPipeline(_));
        self.inner.begin_submission(lifecycle)?;
        // Validate the local upload arena before any GPU work is queued, so
        // timeline resource detachment below cannot fail after vkQueueSubmit.
        self.validate_local_upload_arena_ownership()?;
        // A private batch recorded after a session's stages must not overtake
        // them on the queue.
        if !self.session_owned {
            retire_active_compute_session(&self.device)?;
        }
        self.record_kernel_timestamp_span_end()?;
        self.inner
            .with_command_pool_host_access(|| unsafe {
                self.inner.device.end_command_buffer(self.command_buffer)
            })?
            .map_err(|err| anyhow!("ending Vulkan compute batch: {err:?}"))?;

        if std::env::var_os(SUBMIT_TRACE_ENV).is_some() {
            eprintln!(
                "hierarchos_vulkan_submit_trace dispatches={} uploads={} upload_bytes={} shader_barriers={}",
                self.dispatch_count,
                self.upload_count,
                self.upload_bytes,
                self.shader_barrier_count
            );
        }
        let completion = {
            let queue_index = self.device.queue_index;
            let queue = self.inner.queues[queue_index];
            let _queue_guard = self.inner.queue_locks[queue_index]
                .lock()
                .map_err(|_| anyhow!("Vulkan queue lock was poisoned"))?;
            let completion_timeline = self.inner.reserve_submission_timeline(queue_index)?;
            let fence = if completion_timeline.is_some() {
                vk::Fence::null()
            } else {
                let fence = unsafe {
                    self.inner
                        .device
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                }
                .map_err(|err| anyhow!("creating Vulkan compute-batch fence: {err:?}"))?;
                crate::profile::record_synchronization();
                fence
            };
            let command_buffers = [self.command_buffer];
            let command_buffer_masks = [self.device.device_mask];
            let mut wait_semaphores = dependencies.raw_wait.into_iter().collect::<Vec<_>>();
            let mut wait_values = vec![0u64; wait_semaphores.len()];
            wait_semaphores.extend(
                dependencies
                    .device_group_waits
                    .iter()
                    .map(|(semaphore, _)| semaphore.shared.semaphore),
            );
            wait_values.extend(dependencies.device_group_waits.iter().map(|(_, value)| *value));
            wait_semaphores.extend(
                dependencies
                    .submission_waits
                    .iter()
                    .map(|wait| wait.semaphore),
            );
            wait_values.extend(dependencies.submission_waits.iter().map(|wait| wait.value));
            let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_semaphores.len()];
            let mut signal_semaphores = dependencies.raw_signal.into_iter().collect::<Vec<_>>();
            let mut signal_values = vec![0u64; signal_semaphores.len()];
            signal_semaphores.extend(
                dependencies
                    .device_group_signals
                    .iter()
                    .map(|(semaphore, _)| semaphore.shared.semaphore),
            );
            signal_values.extend(
                dependencies
                    .device_group_signals
                    .iter()
                    .map(|(_, value)| *value),
            );
            let wait_device_indices =
                vec![self.device.device_group_local_index; wait_semaphores.len()];
            let mut signal_device_indices =
                vec![self.device.device_group_local_index; signal_semaphores.len()];
            if let Some((semaphore, value)) = completion_timeline {
                signal_semaphores.push(semaphore);
                signal_values.push(value);
                signal_device_indices.push(self.device.device_group_local_index);
            }
            let uses_timeline = completion_timeline.is_some()
                || !dependencies.submission_waits.is_empty()
                || dependencies
                    .device_group_waits
                    .iter()
                    .any(|(semaphore, _)| semaphore.is_timeline())
                || dependencies
                    .device_group_signals
                    .iter()
                    .any(|(semaphore, _)| semaphore.is_timeline());
            let mut group_submit = vk::DeviceGroupSubmitInfo::default()
                .wait_semaphore_device_indices(&wait_device_indices)
                .command_buffer_device_masks(&command_buffer_masks)
                .signal_semaphore_device_indices(&signal_device_indices);
            let mut timeline_submit = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_values)
                .signal_semaphore_values(&signal_values);
            let mut submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&command_buffers)
                .signal_semaphores(&signal_semaphores);
            if uses_timeline {
                submit = submit.push_next(&mut timeline_submit);
            }
            if self.device.is_multi_physical_device_logical_device() {
                submit = submit.push_next(&mut group_submit);
            }
            let submits = [submit];
            #[cfg(any(test, feature = "diagnostics"))]
            if self
                .inner
                .take_submission_fault(submission_faults::SubmissionFault::QueueSubmit)
            {
                // Synthetic queue-submit failure: the driver call is skipped,
                // no submission or completion identity is registered, and the
                // fence created for this batch is destroyed exactly once.
                if fence != vk::Fence::null() {
                    unsafe { self.inner.device.destroy_fence(fence, None) };
                }
                return Err(anyhow!(
                    "{}: simulated queue-submit diagnostic failure (driver call skipped)",
                    dependencies.error_context
                ));
            }
            if let Err(err) = unsafe { self.inner.device.queue_submit(queue, &submits, fence) } {
                self.inner.note_vulkan_error(err);
                if fence != vk::Fence::null() {
                    unsafe { self.inner.device.destroy_fence(fence, None) };
                }
                return Err(anyhow!("{}: {err:?}", dependencies.error_context));
            }
            self.inner.submissions.fetch_add(1, Ordering::Relaxed);
            match completion_timeline {
                Some(_) => {
                    self.inner
                        .timeline_completion_submissions
                        .fetch_add(1, Ordering::Relaxed);
                }
                None => {
                    self.inner
                        .fence_completion_submissions
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            let default_op = if self.dispatches_since_submission > 0 {
                "compute"
            } else {
                "transfer"
            };
            let completion_route = match (deferred_pipeline, completion_timeline.is_some()) {
                (true, true) => "timeline_deferred",
                (true, false) => "fence_deferred_wait",
                (false, true) => "timeline_host_wait",
                (false, false) => "fence_host_wait",
            };
            crate::profile::record_submission(
                default_op,
                self.dispatches_since_submission as u64,
                self.upload_bytes as u64,
                &self.profile_membership,
                completion_route,
            );
            match completion_timeline {
                Some((semaphore, value)) => SubmissionCompletion::Timeline { semaphore, value },
                None => SubmissionCompletion::Fence(fence),
            }
        };
        let submitted = self.into_submitted(completion)?;
        #[cfg(any(test, feature = "diagnostics"))]
        if submitted
            .inner
            .take_submission_fault(submission_faults::SubmissionFault::PostSubmit)
        {
            // The driver accepted the work; the error is reported after the
            // submission. Dropping the batch handle keeps the completion
            // identity owned: the timeline route waits and reaps the detached
            // resources exactly once, and the fence route joins and destroys
            // its fence before returning.
            drop(submitted);
            return Err(anyhow!(
                "simulated post-submit diagnostic failure after successful vkQueueSubmit"
            ));
        }
        Ok(submitted)
    }

    fn into_submitted(mut self, completion: SubmissionCompletion) -> Result<SubmittedComputeBatch> {
        self.finished = true;
        let inner = Arc::clone(&self.inner);
        let batch = match completion {
            SubmissionCompletion::Timeline { semaphore, value } => {
                self.emit_dispatch_dependency_trace();
                self.retire_recyclable_buffers_on_timeline(semaphore, value);
                self.detach_timeline_submission_resources(semaphore, value);
                // Bound buffers were registered against the completion point
                // above, so the higher-level owner can still disappear
                // immediately while the arena retains any detached allocation.
                self.uses_persistent_upload_arena().then_some(self)
            }
            SubmissionCompletion::Fence(_) => Some(self),
        };
        Ok(SubmittedComputeBatch {
            inner,
            batch,
            completion,
            completed: false,
        })
    }

    fn finish_submission_diagnostics(&mut self) -> Result<()> {
        #[cfg(target_os = "android")]
        android::completed(&mut self.android_dispatches);
        self.emit_kernel_timestamp_profile()?;
        self.emit_dispatch_dependency_trace();
        Ok(())
    }

    fn emit_dispatch_dependency_trace(&mut self) {
        if let Some(trace) = self.dispatch_dependency_trace.take() {
            let mut overlapping = trace.overlapping_views.iter().collect::<Vec<_>>();
            overlapping.sort_unstable_by(|left, right| right.1.cmp(left.1));
            let total: usize = trace.overlapping_views.values().sum();
            for (&hazard, &count) in overlapping.into_iter().take(12) {
                let pending_shader = hazard
                    .pending_shader
                    .and_then(shader_debug_name)
                    .unwrap_or("unknown");
                let current_shader = shader_debug_name(hazard.current_shader).unwrap_or("unknown");
                eprintln!(
                    "hierarchos_vulkan_overlapping_view count={} pending_shader={} pending=buf:0x{:x}+{}:{} current_shader={} current=buf:0x{:x}+{}:{}",
                    count,
                    pending_shader,
                    hazard.pending.buffer,
                    hazard.pending.offset,
                    hazard.pending.size,
                    current_shader,
                    hazard.current.buffer,
                    hazard.current.offset,
                    hazard.current.size,
                );
            }
            // Only submissions that actually compared same-buffer views are worth a
            // line; the empty pool-cycling submissions around a step are not.
            if total > 0 || trace.distinct_view_pairs_examined > 0 {
                eprintln!(
                    "hierarchos_vulkan_overlapping_view_total overlapping_dispatch_pairs={} distinct_region_pairs={} same_buffer_distinct_view_pairs_examined={} (the exact-key elision check does not see the overlapping ones)",
                    total,
                    trace.overlapping_views.len(),
                    trace.distinct_view_pairs_examined
                );
            }

            let mut edges = trace.edges.iter().collect::<Vec<_>>();
            edges.sort_unstable_by(|left, right| right.1.cmp(left.1));
            for (&(producer, consumer, hazard), &count) in edges.into_iter().take(24) {
                let producer_name = shader_debug_name(producer).unwrap_or("unknown");
                let consumer_name = shader_debug_name(consumer).unwrap_or("unknown");
                eprintln!(
                    "hierarchos_vulkan_dependency_edge producer=0x{producer:016x} consumer=0x{consumer:016x} count={count} hazard={} producer_name={producer_name} consumer_name={consumer_name}",
                    hazard.as_str(),
                );
            }
        }
    }

    fn record_kernel_timestamp_begin(
        &mut self,
        shader_signature: u64,
        shape: u64,
        groups: [u32; 3],
        after_barrier: bool,
    ) -> Result<()> {
        let Some(profile) = self.kernel_timestamp_profile.as_mut() else {
            return Ok(());
        };
        let shader_dispatches = profile
            .dispatches_by_shader
            .entry(shader_signature)
            .or_insert(0);
        let sampled = profile.sample_stride <= 1
            || *shader_dispatches == 0
            || *shader_dispatches % profile.sample_stride == 0;
        *shader_dispatches += 1;
        profile.dispatches += 1;
        profile.pending_sample = false;
        if !sampled {
            return Ok(());
        }
        profile.sampled += 1;
        let needs_chunk = profile
            .chunks
            .last()
            .is_none_or(|chunk| chunk.samples.len() == KERNEL_PROFILE_DISPATCHES_PER_POOL);
        if needs_chunk {
            let query_count = u32::try_from(KERNEL_PROFILE_DISPATCHES_PER_POOL * 2)
                .context("Vulkan kernel-profile query count exceeds u32 range")?;
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(query_count);
            let pool = unsafe { self.inner.device.create_query_pool(&info, None) }
                .map_err(|err| anyhow!("creating Vulkan kernel-profile timestamp pool: {err:?}"))?;
            self.inner.with_command_pool_host_access(|| unsafe {
                self.inner
                    .device
                    .cmd_reset_query_pool(self.command_buffer, pool, 0, query_count);
            })?;
            profile.chunks.push(KernelTimestampQueryChunk {
                pool,
                samples: Vec::with_capacity(KERNEL_PROFILE_DISPATCHES_PER_POOL),
            });
        }
        let chunk = profile
            .chunks
            .last_mut()
            .context("Vulkan kernel profiler lost its active query pool")?;
        let query = u32::try_from(chunk.samples.len() * 2)
            .context("Vulkan kernel-profile query index exceeds u32 range")?;
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner.device.cmd_write_timestamp(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                chunk.pool,
                query,
            );
        })?;
        let (phase, op) = crate::profile::dispatch_sample_context();
        chunk.samples.push(KernelTimestampSample {
            shader: shader_signature,
            shape,
            groups,
            after_barrier,
            op,
            phase,
        });
        profile.pending_sample = true;
        Ok(())
    }

    fn record_kernel_timestamp_end(&mut self) -> Result<()> {
        let Some(profile) = self.kernel_timestamp_profile.as_mut() else {
            return Ok(());
        };
        if !profile.pending_sample {
            return Ok(());
        }
        profile.pending_sample = false;
        let chunk = profile
            .chunks
            .last()
            .context("Vulkan kernel profiler has no timestamp pool for dispatch end")?;
        let query = u32::try_from(chunk.samples.len() * 2 - 1)
            .context("Vulkan kernel-profile query index exceeds u32 range")?;
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner.device.cmd_write_timestamp(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                chunk.pool,
                query,
            );
        })?;
        Ok(())
    }

    fn emit_kernel_timestamp_profile(&self) -> Result<()> {
        let Some(profile) = self.kernel_timestamp_profile.as_ref() else {
            return Ok(());
        };
        emit_kernel_timestamp_profile_for_inner(&self.inner, profile)
    }

    /// Close the submission's span bracket before the command buffer is ended.
    /// Sampling may skip a dispatch's bracket but never this pair, so the span stays
    /// exact at any sample stride.
    fn record_kernel_timestamp_span_end(&self) -> Result<()> {
        let Some(profile) = self.kernel_timestamp_profile.as_ref() else {
            return Ok(());
        };
        let span_pool = profile.span_pool;
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner.device.cmd_write_timestamp(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                span_pool,
                1,
            );
        })?;
        Ok(())
    }

    /// Record a compute-to-compute barrier unconditionally.
    ///
    /// Crate-visible so a validation harness can *assign* a dispatch's placement
    /// (cold, directly after a barrier) instead of waiting for the hazard rules to
    /// choose it, which is what turns the profile's cold/warm split into a
    /// controlled comparison. This is the same command the elision check below
    /// records, so the command stream is unchanged.
    pub(crate) fn shader_barrier(&mut self) -> Result<()> {
        let barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barriers,
                &[],
                &[],
            );
        })?;
        self.shader_barrier_count = self
            .shader_barrier_count
            .checked_add(1)
            .context("Vulkan compute-batch shader-barrier count overflow")?;
        self.barrier_since_last_dispatch = true;
        Ok(())
    }

    /// Insert a compute-to-compute memory barrier only when the next dispatch
    /// can alias a buffer used by any dispatch recorded since the last shader
    /// barrier.
    ///
    /// Kernels default every storage binding to conservative read/write access;
    /// explicitly audited GLSL bindings can narrow that to read-only or
    /// write-only. This keeps the elision rule safe without shader reflection
    /// while allowing proven read/read overlaps to execute without a barrier.
    fn prepare_shader_dispatch(
        &mut self,
        shader_signature: u64,
        buffers: &[&GpuBuffer],
        binding_accesses: &[BindingAccess],
    ) -> Result<()> {
        self.record_overlapping_view_hazards(shader_signature, buffers);
        let overlaps_pending = buffers
            .iter()
            .zip(binding_accesses)
            .any(|(buffer, access)| {
                let region = buffer.buffer_region_key();
                (access.may_read() && self.pending_shader_writes.contains(&region))
                    || (access.may_write() && self.pending_shader_buffers.contains(&region))
            });
        if overlaps_pending {
            if let Some(trace) = self.dispatch_dependency_trace.as_mut() {
                for (buffer, access) in buffers.iter().zip(binding_accesses) {
                    let region = buffer.buffer_region_key();
                    if access.may_read() && self.pending_shader_writes.contains(&region) {
                        if let Some(&producer) = trace.pending_shader_write_owners.get(&region) {
                            let edge = trace
                                .edges
                                .entry((producer, shader_signature, DispatchHazard::ReadAfterWrite))
                                .or_default();
                            *edge = edge.saturating_add(1);
                        }
                    }
                    if access.may_write() && self.pending_shader_reads.contains(&region) {
                        if let Some(&producer) = trace.pending_shader_read_owners.get(&region) {
                            let edge = trace
                                .edges
                                .entry((producer, shader_signature, DispatchHazard::WriteAfterRead))
                                .or_default();
                            *edge = edge.saturating_add(1);
                        }
                    }
                    if access.may_write() && self.pending_shader_writes.contains(&region) {
                        if let Some(&producer) = trace.pending_shader_write_owners.get(&region) {
                            let edge = trace
                                .edges
                                .entry((
                                    producer,
                                    shader_signature,
                                    DispatchHazard::WriteAfterWrite,
                                ))
                                .or_default();
                            *edge = edge.saturating_add(1);
                        }
                    }
                }
            }
            self.shader_barrier()?;
            self.pending_shader_buffers.clear();
            self.pending_shader_reads.clear();
            self.pending_shader_writes.clear();
            if let Some(trace) = self.dispatch_dependency_trace.as_mut() {
                trace.pending_shader_read_owners.clear();
                trace.pending_shader_write_owners.clear();
            }
        }
        Ok(())
    }

    /// Record bindings whose byte range overlaps a region touched since the last
    /// barrier without being identical to it, which the exact-key elision check
    /// cannot see. Only runs while the dependency trace is enabled.
    fn record_overlapping_view_hazards(&mut self, shader_signature: u64, buffers: &[&GpuBuffer]) {
        let Some(trace) = self.dispatch_dependency_trace.as_mut() else {
            return;
        };
        for buffer in buffers {
            let current = buffer.buffer_region_key();
            for pending in self.pending_shader_buffers.iter() {
                if *pending == current {
                    continue;
                }
                trace.distinct_view_pairs_examined += 1;
                if !view_key_overlaps(current, *pending) {
                    continue;
                }
                let pending_shader = trace
                    .pending_shader_write_owners
                    .get(pending)
                    .or_else(|| trace.pending_shader_read_owners.get(pending))
                    .copied();
                *trace
                    .overlapping_views
                    .entry(OverlappingViewHazard {
                        pending: *pending,
                        current,
                        pending_shader,
                        current_shader: shader_signature,
                    })
                    .or_default() += 1;
            }
        }
    }

    fn finish_shader_dispatch(
        &mut self,
        shader_signature: u64,
        buffers: &[&GpuBuffer],
        binding_accesses: &[BindingAccess],
    ) {
        for (buffer, access) in buffers.iter().zip(binding_accesses) {
            let region = buffer.buffer_region_key();
            self.pending_shader_buffers.insert(region);
            if access.may_read() {
                self.pending_shader_reads.insert(region);
            }
            if access.may_write() {
                self.pending_shader_writes.insert(region);
            }
        }
        if let Some(trace) = self.dispatch_dependency_trace.as_mut() {
            for (buffer, access) in buffers.iter().zip(binding_accesses) {
                let region = buffer.buffer_region_key();
                if access.may_read() {
                    trace
                        .pending_shader_read_owners
                        .insert(region, shader_signature);
                }
                if access.may_write() {
                    trace
                        .pending_shader_write_owners
                        .insert(region, shader_signature);
                }
            }
        }
    }
}

impl SubmittedComputeBatch {
    pub(crate) fn timeline_wait(&self) -> Option<SubmissionTimelineWait> {
        match self.completion {
            SubmissionCompletion::Timeline { semaphore, value } => Some(SubmissionTimelineWait {
                inner: Arc::clone(&self.inner),
                semaphore,
                value,
            }),
            SubmissionCompletion::Fence(_) => None,
        }
    }

    pub(crate) fn wait(mut self) -> Result<()> {
        self.wait_inner()
    }

    fn wait_inner(&mut self) -> Result<()> {
        if self.completed {
            return Ok(());
        }
        match self.completion {
            SubmissionCompletion::Fence(fence) => unsafe {
                let batch = self
                    .batch
                    .as_mut()
                    .context("fence-backed Vulkan submission lost its batch resource owner")?;
                batch.inner.fence_wait_calls.fetch_add(1, Ordering::Relaxed);
                #[cfg(any(test, feature = "diagnostics"))]
                if batch
                    .inner
                    .take_submission_fault(submission_faults::SubmissionFault::FenceWait)
                {
                    // Synthetic fence wait failure: the fence stays owned by
                    // this batch and is joined and destroyed by the drop path,
                    // so GPU work is still awaited before its resources retire
                    // and completion is never reported from the failed wait.
                    return Err(anyhow!(
                        "simulated fence wait diagnostic failure; fence retained by the batch"
                    ));
                }
                let wait_started = Instant::now();
                let wait_result = batch
                    .inner
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|err| {
                        batch.inner.note_vulkan_error(err);
                        anyhow!("waiting for Vulkan compute-batch fence: {err:?}")
                    });
                let wait_finished = Instant::now();
                emit_completion_wait(
                    "fence",
                    "wait",
                    fence.as_raw() as u64,
                    0,
                    wait_started,
                    wait_finished,
                    wait_result.is_ok(),
                );
                let retire_started = Instant::now();
                batch.inner.device.destroy_fence(fence, None);
                emit_completion_retire("fence", 1, retire_started, Instant::now());
                self.completed = true;
                wait_result?;
                return batch.finish_submission_diagnostics();
            },
            SubmissionCompletion::Timeline { semaphore, value } => {
                let wait_started = Instant::now();
                let wait_result = self.inner.wait_submission_timeline(semaphore, value);
                let wait_finished = Instant::now();
                emit_completion_wait(
                    "timeline",
                    "wait",
                    value,
                    semaphore.as_raw() as u64,
                    wait_started,
                    wait_finished,
                    wait_result.is_ok(),
                );
                if wait_result.is_err() {
                    self.completed = true;
                }
                wait_result?;
                let _ = self.inner.reap_completed_submission_resources()?;
            }
        }
        self.completed = true;
        if let Some(batch) = self.batch.as_mut() {
            batch.finish_submission_diagnostics()?;
        }
        Ok(())
    }
}

impl SubmissionTimelineWait {
    pub(crate) fn is_complete(&self) -> Result<bool> {
        let observed = self
            .inner
            .submission_timeline_counter_value(self.semaphore)?;
        let complete = observed >= self.value;
        if complete {
            let _ = self.inner.reap_completed_submission_resources()?;
        }
        Ok(complete)
    }

    pub(crate) fn wait(&self) -> Result<()> {
        let wait_started = Instant::now();
        let result = self
            .inner
            .wait_submission_timeline(self.semaphore, self.value);
        let wait_finished = Instant::now();
        emit_completion_wait(
            "timeline",
            "wait",
            self.value,
            self.semaphore.as_raw() as u64,
            wait_started,
            wait_finished,
            result.is_ok(),
        );
        result?;
        let _ = self.inner.reap_completed_submission_resources()?;
        Ok(())
    }
}

impl Drop for SubmittedComputeBatch {
    fn drop(&mut self) {
        if !self.completed {
            // Resource safety is more important than surfacing a secondary
            // cleanup error: the explicit `wait()` path reports failures. On
            // timeline devices ordinary transient resources are owned by the
            // device arena, so dropping a lightweight submission handle does
            // not join the queue. Persistent upload arenas are the exception:
            // their staging chunks must not be reused before completion.
            match self.completion {
                SubmissionCompletion::Fence(fence) => {
                    if let Some(batch) = self.batch.as_ref() {
                        unsafe {
                            if !batch.inner.device_lost.load(Ordering::Acquire) {
                                batch.inner.fence_wait_calls.fetch_add(1, Ordering::Relaxed);
                                let wait_started = Instant::now();
                                let wait_result =
                                    batch.inner.device.wait_for_fences(&[fence], true, u64::MAX);
                                let wait_finished = Instant::now();
                                emit_completion_wait(
                                    "fence",
                                    "drop",
                                    fence.as_raw() as u64,
                                    0,
                                    wait_started,
                                    wait_finished,
                                    wait_result.is_ok(),
                                );
                                if let Err(err) = wait_result {
                                    batch.inner.note_vulkan_error(err);
                                }
                            }
                            let retire_started = Instant::now();
                            batch.inner.device.destroy_fence(fence, None);
                            emit_completion_retire("fence", 1, retire_started, Instant::now());
                        }
                    }
                }
                SubmissionCompletion::Timeline { semaphore, value } => {
                    if self.batch.is_some() && !self.inner.device_lost.load(Ordering::Acquire) {
                        let _ = self.inner.wait_submission_timeline(semaphore, value);
                    }
                    if !self.inner.device_lost.load(Ordering::Acquire) {
                        let _ = self.inner.reap_completed_submission_resources();
                    }
                }
            }
        }
    }
}

impl Drop for ComputeBatch {
    fn drop(&mut self) {
        unsafe {
            if let Some(profile) = self.kernel_timestamp_profile.as_mut() {
                for chunk in profile.chunks.drain(..) {
                    self.inner.device.destroy_query_pool(chunk.pool, None);
                }
                self.inner
                    .device
                    .destroy_query_pool(profile.span_pool, None);
            }
        }
        for chunk in self.descriptor_pools.drain(..) {
            self.inner.recycle_descriptor_pool_chunk(chunk);
        }
        self.inner
            .recycle_compute_command_buffer(self.command_buffer);
        self.command_buffer = vk::CommandBuffer::null();
        if let UploadArenaStorage::Persistent(arena) = &self.upload_arena {
            arena.release();
        }
    }
}

fn emit_kernel_timestamp_profile_for_inner(
    inner: &DeviceInner,
    profile: &KernelTimestampProfile,
) -> Result<()> {
    let mut by_shader = HashMap::<u64, KernelTimestampStats>::new();
    // Every dispatch is counted; only the sampled ones carry a bracket.
    for (&signature, &dispatches) in &profile.dispatches_by_shader {
        by_shader.entry(signature).or_default().dispatches = dispatches;
    }
    let mut placement = HashMap::<(u64, u64), KernelTimestampPlacement>::new();
    let mut by_op = std::collections::BTreeMap::<(Option<&'static str>, &'static str), (u128, u64)>::new();
    let mut total_ticks = 0u128;
    let mut total_dispatches = 0usize;
    for chunk in &profile.chunks {
        if chunk.samples.is_empty() {
            continue;
        }
        let query_count = chunk
            .samples
            .len()
            .checked_mul(2)
            .context("Vulkan kernel-profile result count overflow")?;
        let mut timestamps = vec![0u64; query_count];
        unsafe {
            inner
                .device
                .get_query_pool_results(
                    chunk.pool,
                    0,
                    &mut timestamps,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .map_err(|err| anyhow!("reading Vulkan kernel-profile timestamps: {err:?}"))?;
        }
        for (index, sample) in chunk.samples.iter().enumerate() {
            let ticks = timestamp_delta(
                timestamps[index * 2],
                timestamps[index * 2 + 1],
                profile.timestamp_valid_bits,
            ) as u128;
            let stats = by_shader.entry(sample.shader).or_default();
            stats.sampled = stats.sampled.saturating_add(1);
            stats.ticks = stats.ticks.saturating_add(ticks);
            let op_entry = by_op.entry((sample.phase, sample.op)).or_default();
            op_entry.0 = op_entry.0.saturating_add(ticks);
            op_entry.1 = op_entry.1.saturating_add(1);
            let entry = placement.entry((sample.shader, sample.shape)).or_default();
            entry.groups = sample.groups;
            if sample.after_barrier {
                entry.after_barrier_dispatches = entry.after_barrier_dispatches.saturating_add(1);
                entry.after_barrier_ticks = entry.after_barrier_ticks.saturating_add(ticks);
            } else {
                entry.after_dispatch_dispatches = entry.after_dispatch_dispatches.saturating_add(1);
                entry.after_dispatch_ticks = entry.after_dispatch_ticks.saturating_add(ticks);
            }
        }
    }
    // A sampled bracket is a mean, not a total: scale each shader's mean by its exact
    // dispatch count so every number below keeps the meaning it had when every dispatch
    // was timed. With the default stride of one this is exactly the old sum.
    for stats in by_shader.values_mut() {
        if stats.sampled > 0 && stats.dispatches > 0 {
            stats.ticks =
                stats.ticks.saturating_mul(stats.dispatches as u128) / stats.sampled as u128;
        }
        total_ticks = total_ticks.saturating_add(stats.ticks);
        total_dispatches = total_dispatches.saturating_add(stats.dispatches);
    }

    let total_gpu_ms = total_ticks as f64 * profile.timestamp_period_ns / 1_000_000.0;
    let total_gpu_ns = (total_ticks as f64 * profile.timestamp_period_ns)
        .round()
        .clamp(0.0, u64::MAX as f64) as u64;
    // Per-operation attribution has no per-operation dispatch count, so it is
    // reported only when every dispatch was sampled (the production stride of
    // one). A diagnostic stride above one would otherwise publish raw sampled
    // ticks as if they were totals; kernel categories below stay scaled by
    // their exact dispatch counts.
    let every_dispatch_sampled = by_shader
        .values()
        .all(|stats| stats.sampled == stats.dispatches);
    if every_dispatch_sampled {
        crate::profile::note_operation_gpu_timing_available();
        for ((phase, op), (ticks, sampled)) in by_op {
            let gpu_ns = (ticks as f64 * profile.timestamp_period_ns)
                .round()
                .clamp(0.0, u64::MAX as f64) as u64;
            crate::profile::record_gpu_dispatch(phase, op, gpu_ns, sampled);
        }
    } else {
        crate::profile::note_operation_gpu_timing_unavailable("timestamp_sampling_incomplete");
    }
    for (&signature, stats) in &by_shader {
        let name = shader_debug_name(signature).unwrap_or("unknown");
        let gpu_ns = (stats.ticks as f64 * profile.timestamp_period_ns)
            .round()
            .clamp(0.0, u64::MAX as f64) as u64;
        crate::profile::record_gpu_category(
            kernel_profile_category(name),
            gpu_ns,
            stats.dispatches as u64,
            stats.sampled as u64,
        );
    }
    inner
        .kernel_timestamp_profile_samples
        .fetch_add(1, Ordering::AcqRel);
    inner.kernel_timestamp_profile_dispatches.fetch_add(
        u64::try_from(total_dispatches).unwrap_or(u64::MAX),
        Ordering::AcqRel,
    );
    inner
        .kernel_timestamp_profile_gpu_ns_total
        .fetch_add(total_gpu_ns, Ordering::AcqRel);
    if !profile.report_diagnostics {
        return Ok(());
    }
    eprintln!(
        "hierarchos_vulkan_kernel_profile device={:?} dispatches={} gpu_ms={:.6} timestamp_period_ns={:.6}",
        inner.name,
        total_dispatches,
        total_gpu_ms,
        profile.timestamp_period_ns
    );
    let mut span_timestamps = [0u64; 2];
    let span_available = unsafe {
        inner
            .device
            .get_query_pool_results(
                profile.span_pool,
                0,
                &mut span_timestamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
            .is_ok()
    };
    if span_available {
        let span_ticks = timestamp_delta(
            span_timestamps[0],
            span_timestamps[1],
            profile.timestamp_valid_bits,
        ) as u128;
        let unattributed_ticks = unattributed_span_ticks(span_ticks, total_ticks);
        let span_ms = span_ticks as f64 * profile.timestamp_period_ns / 1_000_000.0;
        let unattributed_ms = unattributed_ticks as f64 * profile.timestamp_period_ns / 1_000_000.0;
        let unattributed_pct = if span_ticks == 0 {
            0.0
        } else {
            unattributed_ticks as f64 * 100.0 / span_ticks as f64
        };
        eprintln!(
            "hierarchos_vulkan_kernel_profile_span span_ms={:.6} dispatch_ms={:.6} unattributed_ms={:.6} unattributed_pct={:.3} dispatches={} sampled={} sample_stride={}",
            span_ms,
            total_gpu_ms,
            unattributed_ms,
            unattributed_pct,
            total_dispatches,
            profile.sampled,
            profile.sample_stride
        );
    }

    let mut by_category = HashMap::<&'static str, KernelTimestampStats>::new();
    for (&signature, stats) in &by_shader {
        let name = shader_debug_name(signature).unwrap_or("unknown");
        let category = kernel_profile_category(name);
        let aggregate = by_category.entry(category).or_default();
        aggregate.dispatches = aggregate.dispatches.saturating_add(stats.dispatches);
        aggregate.ticks = aggregate.ticks.saturating_add(stats.ticks);
    }
    let mut categories = by_category.into_iter().collect::<Vec<_>>();
    categories.sort_unstable_by(|left, right| right.1.ticks.cmp(&left.1.ticks));
    for (category, stats) in categories {
        let gpu_ms = stats.ticks as f64 * profile.timestamp_period_ns / 1_000_000.0;
        let pct = if total_ticks == 0 {
            0.0
        } else {
            stats.ticks as f64 * 100.0 / total_ticks as f64
        };
        eprintln!(
            "hierarchos_vulkan_kernel_profile_category category={} dispatches={} gpu_ms={:.6} pct={:.3}",
            category, stats.dispatches, gpu_ms, pct
        );
    }

    // A ranking run raises this so every kernel in the step is reported instead of
    // only the head of the distribution; the default keeps the diagnostic output
    // small, and the truncation is announced by the caller's summary line.
    let top_shaders = kernel_profile_top_shaders();
    let mut shaders = by_shader.into_iter().collect::<Vec<_>>();
    shaders.sort_unstable_by(|left, right| right.1.ticks.cmp(&left.1.ticks));
    for (signature, stats) in shaders.into_iter().take(top_shaders) {
        let name = shader_debug_name(signature).unwrap_or("unknown");
        let gpu_ms = stats.ticks as f64 * profile.timestamp_period_ns / 1_000_000.0;
        let pct = if total_ticks == 0 {
            0.0
        } else {
            stats.ticks as f64 * 100.0 / total_ticks as f64
        };
        eprintln!(
            "hierarchos_vulkan_kernel_profile_shader shader={} category={} dispatches={} gpu_ms={:.6} pct={:.3} samples={}",
            name,
            kernel_profile_category(name),
            stats.dispatches,
            gpu_ms,
            pct,
            stats.sampled
        );
    }

    // Kernels dispatched both immediately after a barrier and back to back with
    // another dispatch are the only ones whose own execution can be separated from
    // what they inherit, so only those are reported here.
    let mut placements = placement
        .into_iter()
        .filter(|(_, entry)| {
            entry.after_barrier_dispatches > 0 && entry.after_dispatch_dispatches > 0
        })
        .collect::<Vec<_>>();
    placements.sort_unstable_by(|left, right| {
        let left_total = left.1.after_barrier_ticks + left.1.after_dispatch_ticks;
        let right_total = right.1.after_barrier_ticks + right.1.after_dispatch_ticks;
        right_total.cmp(&left_total)
    });
    for ((signature, _shape), entry) in placements.into_iter().take(top_shaders) {
        let name = shader_debug_name(signature).unwrap_or("unknown");
        let microseconds = |ticks: u128| ticks as f64 * profile.timestamp_period_ns / 1000.0;
        // Both populations share this line's key, so they share a grid, push constants
        // and binding count: the comparison is of placement, not of workload.
        eprintln!(
            "hierarchos_vulkan_kernel_profile_placement shader={} category={} grid={}x{}x{} after_barrier_dispatches={} after_barrier_us_each={:.3} after_dispatch_dispatches={} after_dispatch_us_each={:.3}",
            name,
            kernel_profile_category(name),
            entry.groups[0],
            entry.groups[1],
            entry.groups[2],
            entry.after_barrier_dispatches,
            microseconds(entry.after_barrier_ticks) / entry.after_barrier_dispatches as f64,
            entry.after_dispatch_dispatches,
            microseconds(entry.after_dispatch_ticks) / entry.after_dispatch_dispatches as f64
        );
    }
    Ok(())
}

/// The GPU time inside a submission's span that no dispatch bracket covers:
/// barrier flushes, launch latency, and any genuine idle between dispatches.
/// Saturating because a wrapped or truncated bracket sum must report zero
/// unattributed time rather than a bogus underflow.
/// How many shaders a submission's profile prints, and how many placement lines.
///
/// The default keeps a diagnostic run's stderr short. A re-ranking run sets the
/// environment variable so that kernels outside the top of the distribution still
/// appear, because a priority list built from a truncated table silently omits the
/// long tail of cheap kernels — which is exactly the tail whose dispatch *count*
/// decides whether it is worth batching.
fn kernel_profile_top_shaders() -> usize {
    std::env::var(KERNEL_PROFILE_TOP_SHADERS_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(KERNEL_PROFILE_TOP_SHADERS)
}

fn unattributed_span_ticks(span_ticks: u128, dispatch_ticks: u128) -> u128 {
    span_ticks.saturating_sub(dispatch_ticks)
}

fn timestamp_delta(start: u64, end: u64, valid_bits: u32) -> u64 {
    if valid_bits >= 64 {
        return end.wrapping_sub(start);
    }
    let modulus = 1u64 << valid_bits;
    let mask = modulus - 1;
    end.wrapping_sub(start) & mask
}

fn kernel_profile_category(shader_name: &str) -> &'static str {
    if shader_name == "adamw_fp16_mirror" {
        "optimizer.adamw-fp16-mirror"
    } else if shader_name == "adamw" {
        "optimizer.adamw"
    } else if matches!(shader_name, "fp32_to_fp16_packed" | "fp32_to_bf16_packed") {
        "mixed-precision.mirror-pack"
    } else if matches!(shader_name, "fp16_packed_to_fp32" | "bf16_packed_to_fp32") {
        "mixed-precision.mirror-unpack"
    } else if matches!(
        shader_name,
        "gradient_accumulate" | "gradient_accumulate4" | "gradient_accumulate8" | "gradient_scale"
    ) {
        "optimizer.gradient-bookkeeping"
    } else if shader_name.starts_with("transformer_deepseek_v41_") {
        // V4.1's dedicated graph is a different arithmetic contract from the
        // generic transformer kernels, so its dispatches are ranked by graph
        // stage instead of falling into `other`. Streaming tiles, packed expert
        // GEMMs and the sparse attention contractions are the stages the Gen9
        // port is expected to reorder, and the ranking has to name them.
        if shader_name.contains("_grad") {
            "v41.backward"
        } else if shader_name.contains("_compress") {
            "v41.compressor"
        } else if shader_name.contains("_moe_")
            || shader_name.contains("_mixed_")
            || shader_name.contains("_packed_linear")
            || shader_name.contains("_weight_decode")
            || shader_name.contains("_quantize")
            || shader_name.contains("_lora_add")
        {
            "v41.moe-packed"
        } else if shader_name.contains("_attention_")
            || shader_name.contains("_index_")
            || shader_name.contains("_candidate_")
            || shader_name.contains("_window_cache")
            || shader_name.contains("_cache_write")
            || shader_name.contains("_grouped_output")
            || shader_name.contains("_rotary")
        {
            "v41.attention"
        } else if shader_name.contains("_hc_") {
            "v41.hyper-connection"
        } else if shader_name.contains("_engram_") {
            "v41.engram"
        } else if shader_name.contains("_rms_norm") {
            "v41.normalization"
        } else if shader_name.contains("_embedding") || shader_name.contains("_cross_entropy") {
            "v41.vocabulary"
        } else if shader_name.ends_with("_linear") || shader_name.ends_with("_linear_half") {
            "v41.projection"
        } else {
            "v41.other"
        }
    } else if shader_name.starts_with("cross_entropy_linear_") {
        "loss.lm-projection"
    } else if shader_name.starts_with("cross_entropy_")
        || shader_name.contains("cross_entropy")
        || shader_name == "ordered_f32_sum"
    {
        "loss.cross-entropy"
    } else if shader_name.starts_with("embedding_") {
        "token.embedding"
    } else if shader_name.starts_with("rwkv_") || shader_name.starts_with("packed_cell_") {
        "rwkv.recurrent"
    } else if shader_name.starts_with("layer_norm_") {
        "normalization.layer-norm"
    } else if shader_name.contains("rms_norm")
        || shader_name.starts_with("android_rms")
        || shader_name.starts_with("android_welford")
        || shader_name.starts_with("welford_")
    {
        "normalization.rms-norm"
    } else if shader_name.starts_with("transformer_attention")
        || shader_name.starts_with("android_attention")
        || shader_name.starts_with("attention_")
        || shader_name.contains("flash_attention")
    {
        "attention.core"
    } else if shader_name.contains("rope") {
        "attention.rope"
    } else if shader_name.contains("lora_scaled_add") || shader_name.starts_with("lora_") {
        "peft.lora"
    } else if shader_name.starts_with("transformer_scale_copy")
        || shader_name.starts_with("scale_copy")
        || shader_name.starts_with("fill_zero")
        || shader_name.starts_with("copy_")
    {
        "copies.clears"
    } else if shader_name.starts_with("transformer_qkv_concat")
        || shader_name.starts_with("qkv_concat")
    {
        "attention.qkv-concat"
    } else if shader_name.starts_with("linear") || shader_name.starts_with("parameter_matmul_") {
        "projection.linear"
    } else if shader_name.starts_with("rosa_") {
        "memory.rosa"
    } else if shader_name.starts_with("hard_act_")
        || shader_name.starts_with("context_lerp_")
        || shader_name.starts_with("drift_update_")
        || shader_name.starts_with("row_keep_")
        || shader_name.starts_with("worker_convergence")
        || shader_name.starts_with("commitment_")
        || shader_name.starts_with("indexed_step_")
    {
        "control"
    } else if shader_name.starts_with("bias_")
        || shader_name.starts_with("channel_reduce")
        || shader_name.starts_with("finite_clamp_")
        || shader_name.starts_with("gelu_")
        || shader_name.starts_with("relu2_")
        || shader_name.starts_with("sigmoid_")
        || shader_name.starts_with("silu_")
        || shader_name.starts_with("android_silu")
        || shader_name.starts_with("transformer_elementwise")
        || shader_name.starts_with("tanh_")
        || shader_name.starts_with("vector_add")
    {
        "elementwise-reduction"
    } else {
        "other"
    }
}

fn align_up(value: usize, alignment: usize) -> Option<usize> {
    debug_assert!(alignment.is_power_of_two());
    value
        .checked_add(alignment - 1)
        .map(|aligned| aligned & !(alignment - 1))
}

#[cfg(not(target_os = "android"))]
pub(crate) type ComputeKernel = CompiledKernel;
#[cfg(target_os = "android")]
pub(crate) type ComputeKernel = android::DeferredKernel;

pub(crate) struct CompiledKernel {
    inner: Arc<DeviceInner>,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    descriptor_layout_signature: DescriptorLayoutSignature,
    pipeline_layout_signature: PipelineLayoutSignature,
    shader_signature: u64,
    binding_accesses: Vec<BindingAccess>,
    pipeline: vk::Pipeline,
    _shared_pipeline: Arc<SharedComputePipeline>,
    binding_count: usize,
    push_constant_size: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BindingAccess {
    ReadOnly,
    WriteOnly,
    ReadWrite,
    MayWrite,
}

impl BindingAccess {
    fn may_read(self) -> bool {
        !matches!(self, Self::WriteOnly)
    }

    fn may_write(self) -> bool {
        !matches!(self, Self::ReadOnly)
    }
}

impl CompiledKernel {
    /// FNV-1a signature of the SPIR-V this kernel was built from.
    ///
    /// This value is the shader component of the pipeline cache key, so it is
    /// the stable identity a caller can use to prove two kernels did not share
    /// an interned pipeline.
    pub(crate) fn shader_signature(&self) -> u64 {
        self.shader_signature
    }

    /// Build-registered debug name of this kernel's SPIR-V, when it is one of
    /// the repository's committed shaders.
    pub(crate) fn shader_name(&self) -> Option<&'static str> {
        shader_debug_name(self.shader_signature)
    }

    #[cfg(test)]
    pub(crate) fn shares_interned_layouts_with(&self, other: &Self) -> bool {
        self.descriptor_set_layout == other.descriptor_set_layout
            && self.pipeline_layout == other.pipeline_layout
            && self.descriptor_layout_signature == other.descriptor_layout_signature
            && self.pipeline_layout_signature == other.pipeline_layout_signature
    }

    pub(crate) fn new(
        device: &VulkanDevice,
        spirv: &[u8],
        binding_count: usize,
        push_constant_size: u32,
    ) -> Result<Self> {
        let words = read_spv(&mut Cursor::new(spirv)).context("decoding embedded SPIR-V")?;
        Self::new_with_access(
            device,
            spirv,
            &spirv_access::binding_accesses(&words, binding_count),
            push_constant_size,
        )
    }

    pub(crate) fn new_with_access(
        device: &VulkanDevice,
        spirv: &[u8],
        binding_accesses: &[BindingAccess],
        push_constant_size: u32,
    ) -> Result<Self> {
        Self::new_with_access_and_subgroup(
            device,
            spirv,
            binding_accesses,
            push_constant_size,
            None,
        )
    }

    /// As [`Self::new_with_access`], with an optional per-pipeline subgroup
    /// width.
    ///
    /// Cooperative-matrix shaders must execute on a 32-wide subgroup on RDNA3,
    /// while this adapter reports 64 by default. The requirement is attached to
    /// the pipeline (VK_EXT_subgroup_size_control) rather than to the device, so
    /// no existing kernel changes its geometry. An explicit requirement wins
    /// over the device-wide `HIERARCHOS_VULKAN_REQUIRED_SUBGROUP_SIZE` override.
    pub(crate) fn new_with_access_and_subgroup(
        device: &VulkanDevice,
        spirv: &[u8],
        binding_accesses: &[BindingAccess],
        push_constant_size: u32,
        required_subgroup_size: Option<u32>,
    ) -> Result<Self> {
        let effective_subgroup_size = required_subgroup_size.or(device.inner.required_subgroup_size);
        #[cfg(target_os = "android")]
        android::admit_module(device, spirv, binding_accesses.len(), push_constant_size, effective_subgroup_size)?;
        let binding_count = binding_accesses.len();
        if binding_count == 0 {
            bail!("compute kernel requires at least one storage buffer binding");
        }
        let binding_count_u32 = u32::try_from(binding_count)
            .context("compute kernel binding count exceeds Vulkan u32 range")?;
        let descriptor_layout_signature = DescriptorLayoutSignature {
            binding_count: binding_count_u32,
        };
        let pipeline_layout_signature = PipelineLayoutSignature {
            descriptor: descriptor_layout_signature,
            push_constant_size,
        };
        let shader_signature = fnv1a64(spirv);
        let (descriptor_set_layout, pipeline_layout) = intern_kernel_layouts(
            device,
            descriptor_layout_signature,
            pipeline_layout_signature,
        )?;

        let pipeline_signature = ComputePipelineSignature {
            shader: shader_signature,
            layout: pipeline_layout_signature,
            subgroup: effective_subgroup_size.unwrap_or(0),
        };
        // Keep lookup and creation under one lock so concurrent graph builders
        // cannot compile the same pipeline twice. Subgroup requirements are
        // fixed by DeviceInner, and the interner is local to that device.
        let mut interner = device
            .inner
            .layout_interner
            .lock()
            .map_err(|_| anyhow!("Vulkan layout interner lock was poisoned"))?;
        if let Some(shared_pipeline) = interner
            .compute_pipelines
            .get(&pipeline_signature)
            .and_then(Weak::upgrade)
        {
            return Ok(Self {
                inner: Arc::clone(&device.inner),
                descriptor_set_layout,
                pipeline_layout,
                descriptor_layout_signature,
                pipeline_layout_signature,
                shader_signature,
                binding_accesses: binding_accesses.to_vec(),
                pipeline: shared_pipeline.pipeline,
                _shared_pipeline: shared_pipeline,
                binding_count,
                push_constant_size,
            });
        }

        let words = read_spv(&mut Cursor::new(spirv)).context("decoding embedded SPIR-V")?;
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&words);
        #[cfg(all(target_os = "android", debug_assertions))]
        eprintln!("creating pipeline {:?} {shader_signature:016x}", shader_debug_name(shader_signature));
        let shader_module =
            match unsafe { device.inner.device.create_shader_module(&shader_info, None) } {
                Ok(module) => module,
                Err(err) => return Err(anyhow!("creating Vulkan shader module: {err:?}")),
            };
        let entry_name = CString::new("main")?;
        let mut required_subgroup_size_info =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(effective_subgroup_size.unwrap_or_default());
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(&entry_name);
        if effective_subgroup_size.is_some() {
            stage = stage.push_next(&mut required_subgroup_size_info);
        }
        let pipeline_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        let pipeline_result = unsafe {
            device.inner.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &pipeline_info,
                None,
            )
        };
        unsafe {
            device
                .inner
                .device
                .destroy_shader_module(shader_module, None)
        };
        let pipeline = match pipeline_result {
            Ok(pipelines) => pipelines[0],
            Err((pipelines, err)) => {
                for pipeline in pipelines {
                    if pipeline != vk::Pipeline::null() {
                        unsafe { device.inner.device.destroy_pipeline(pipeline, None) };
                    }
                }
                return Err(anyhow!("creating Vulkan compute pipeline: {err:?}"));
            }
        };
        let shared_pipeline = Arc::new(SharedComputePipeline {
            #[cfg(target_os = "android")]
            trace: android::Pipeline::loaded(&words, shader_module, effective_subgroup_size),
            inner: Arc::clone(&device.inner),
            pipeline,
        });
        interner
            .compute_pipelines
            .insert(pipeline_signature, Arc::downgrade(&shared_pipeline));

        Ok(Self {
            inner: Arc::clone(&device.inner),
            descriptor_set_layout,
            pipeline_layout,
            descriptor_layout_signature,
            pipeline_layout_signature,
            shader_signature,
            binding_accesses: binding_accesses.to_vec(),
            pipeline,
            _shared_pipeline: shared_pipeline,
            binding_count,
            push_constant_size,
        })
    }

    pub(crate) fn record_dispatch(
        &self,
        batch: &mut ComputeBatch,
        buffers: &[&GpuBuffer],
        push_constants: &[u8],
        groups: [u32; 3],
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &batch.inner) {
            bail!("compute kernel and batch belong to different Vulkan devices");
        }
        let profile_dispatch = crate::profile::dispatch_record_start();
        #[cfg(target_os = "android")]
        android::validate_regions(batch, buffers, groups)?;
        // Zero any freshly allocated intermediate this dispatch is the first
        // reader of. The fill lands in this command buffer ahead of the
        // dispatch, so the kernel sees the zeros the allocation promised.
        let device = batch.device.clone();
        device.drain_pending_clears(batch, buffers)?;
        if buffers.len() != self.binding_count {
            bail!(
                "kernel expected {} buffers, got {}",
                self.binding_count,
                buffers.len()
            );
        }
        if push_constants.len() != self.push_constant_size as usize {
            let name = shader_debug_name(self.shader_signature).unwrap_or("unknown");
            bail!(
                "kernel {name} expected {} push-constant bytes, got {}",
                self.push_constant_size,
                push_constants.len()
            );
        }
        if groups.contains(&0) {
            bail!("Vulkan dispatch group counts must be positive");
        }

        batch.retain_recyclable_buffers(buffers);
        batch.retain_bound_buffers(buffers);

        batch.prepare_shader_dispatch(self.shader_signature, buffers, &self.binding_accesses)?;

        batch.dispatch_count = batch
            .dispatch_count
            .checked_add(1)
            .context("Vulkan compute-batch dispatch count overflow")?;
        batch.dispatches_since_submission = batch
            .dispatches_since_submission
            .checked_add(1)
            .context("Vulkan compute-batch slice dispatch count overflow")?;

        if batch.bound_pipeline != Some(self.pipeline) {
            self.inner.with_command_pool_host_access(|| unsafe {
                self.inner.device.cmd_bind_pipeline(
                    batch.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline,
                );
            })?;
            batch.bound_pipeline = Some(self.pipeline);
            batch.pipeline_bind_count = batch
                .pipeline_bind_count
                .checked_add(1)
                .context("Vulkan compute-batch pipeline-bind count overflow")?;
        }

        let descriptor_is_bound = batch.bound_descriptor_pipeline_layout
            == Some(self.pipeline_layout_signature)
            && batch.bound_descriptor_layout == Some(self.descriptor_layout_signature)
            && batch.bound_descriptor_set.is_some()
            && batch.bound_descriptor_buffers.len() == buffers.len()
            && batch
                .bound_descriptor_buffers
                .iter()
                .zip(buffers)
                .all(|(bound, buffer)| *bound == buffer.buffer_region_key());
        if !descriptor_is_bound {
            let descriptor_set = batch.descriptor_set_for(
                self.descriptor_set_layout,
                self.descriptor_layout_signature,
                self.binding_count,
                buffers,
            )?;
            self.inner.with_command_pool_host_access(|| unsafe {
                self.inner.device.cmd_bind_descriptor_sets(
                    batch.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
            })?;
            crate::profile::record_descriptor_bind();
            batch.bound_descriptor_pipeline_layout = Some(self.pipeline_layout_signature);
            batch.bound_descriptor_layout = Some(self.descriptor_layout_signature);
            batch.bound_descriptor_set = Some(descriptor_set);
            batch.bound_descriptor_buffers.clear();
            batch
                .bound_descriptor_buffers
                .extend(buffers.iter().map(|buffer| buffer.buffer_region_key()));
            batch.descriptor_bind_count = batch
                .descriptor_bind_count
                .checked_add(1)
                .context("Vulkan compute-batch descriptor-bind count overflow")?;
        }

        let push_constants_are_current = batch.pushed_constant_layout
            == Some(self.pipeline_layout_signature)
            && batch.pushed_constants.as_slice() == push_constants;
        if !push_constants_are_current {
            self.inner.with_command_pool_host_access(|| unsafe {
                self.inner.device.cmd_push_constants(
                    batch.command_buffer,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            })?;
            batch.pushed_constant_layout = Some(self.pipeline_layout_signature);
            batch.pushed_constants.clear();
            batch.pushed_constants.extend_from_slice(push_constants);
            batch.push_constant_write_count = batch
                .push_constant_write_count
                .checked_add(1)
                .context("Vulkan compute-batch push-constant write count overflow")?;
        }

        let dispatch_shape = if batch.kernel_timestamp_profile.is_some() {
            dispatch_shape_signature(groups, push_constants, self.binding_count)
        } else {
            0
        };
        batch.record_kernel_timestamp_begin(
            self.shader_signature,
            dispatch_shape,
            groups,
            batch.barrier_since_last_dispatch,
        )?;
        batch.barrier_since_last_dispatch = false;
        self.inner.with_command_pool_host_access(|| unsafe {
            self.inner
                .device
                .cmd_dispatch(batch.command_buffer, groups[0], groups[1], groups[2]);
        })?;
        batch.record_kernel_timestamp_end()?;
        #[cfg(target_os = "android")]
        android::record(self, batch, groups, push_constants);
        batch.finish_shader_dispatch(self.shader_signature, buffers, &self.binding_accesses);
        #[cfg(all(target_os = "android", feature = "diagnostics"))]
        android::snapshot(batch, buffers, &self.binding_accesses)?;
        // On the watchdog platforms (Linux AMD, and the Intel Gen9 target on
        // Windows), a single command buffer containing a full training phase can
        // run far beyond the driver's default job timeout even when each dispatch
        // is healthy. Retire at the device class's own slice point on the
        // watchdog-safe path: every dispatch on the AMD target, and every
        // its own measured length bound on the Gen9 class, whose per-dispatch
        // granularity was measured buying nothing. This intentionally
        // trades throughput for liveness only on the affected device classes;
        // every other device keeps the legacy batching behavior, and the
        // environment overrides can disable/force or re-granulate the policy for
        // diagnosis.
        if let Some(op) = crate::profile::dispatch_record_end(profile_dispatch) {
            note_profile_dispatch(&mut batch.profile_membership, op);
        }
        batch.watchdog_checkpoint()?;
        Ok(())
    }
}

/// Accumulate one recorded dispatch into its submission's exact operation
/// membership. Only called while attribution is enabled (the dispatch timer
/// returns the operation class only then), so production recording never pays
/// for this vector.
fn note_profile_dispatch(membership: &mut Vec<(&'static str, u64)>, op: &'static str) {
    if let Some(entry) = membership.iter_mut().find(|(name, _)| *name == op) {
        entry.1 = entry.1.saturating_add(1);
    } else {
        membership.push((op, 1));
    }
}

/// The shape a dispatch ran at: its grid, its push constants, and how many buffers it
/// bound. Two brackets are comparable only when their shapes match, which is what makes
/// a sampled cost comparison a comparison of placements rather than of workloads.
fn dispatch_shape_signature(groups: [u32; 3], push_constants: &[u8], binding_count: usize) -> u64 {
    let mut bytes = Vec::with_capacity(20 + push_constants.len());
    for group in groups {
        bytes.extend_from_slice(&group.to_le_bytes());
    }
    bytes.extend_from_slice(&(binding_count as u64).to_le_bytes());
    bytes.extend_from_slice(push_constants);
    fnv1a64(&bytes)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    #[test]
    fn reusable_buffer_pool_limits_parse_and_bound_overrides() {
        assert_eq!(
            super::parse_reusable_buffer_pool_limits(None, None),
            (64, 64 << 20)
        );
        assert_eq!(
            super::parse_reusable_buffer_pool_limits(Some("0"), Some("0")),
            (0, 0)
        );
        assert_eq!(
            super::parse_reusable_buffer_pool_limits(Some(" 16 "), Some(" 4 ")),
            (16, 4 << 20)
        );
        assert_eq!(
            super::parse_reusable_buffer_pool_limits(Some("4097"), Some("1025")),
            (64, 64 << 20)
        );
        assert_eq!(
            super::parse_reusable_buffer_pool_limits(Some("junk"), Some("-1")),
            (64, 64 << 20)
        );
        assert_eq!(
            super::parse_reusable_buffer_pool_limits(Some(""), Some("")),
            (64, 64 << 20)
        );
    }

    #[test]
    fn profile_membership_accumulates_dispatches_per_operation() {
        let mut membership = Vec::new();
        super::note_profile_dispatch(&mut membership, "forward.norm");
        super::note_profile_dispatch(&mut membership, "backward.base_linear_input_grad");
        super::note_profile_dispatch(&mut membership, "forward.norm");
        assert_eq!(
            membership,
            vec![
                ("forward.norm", 2),
                ("backward.base_linear_input_grad", 1),
            ]
        );
    }

    #[test]
    fn recycled_host_visible_buffers_reuse_trim_with_exact_contents() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let baseline_bytes = device.memory_stats()?.live_buffer_bytes;
        let before = device.submission_arena_stats()?;
        let first = super::GpuBuffer::new_recyclable_host_visible(&device, 64)?;
        first.write_f32(&[1.5, -2.25, 0.0, 7.0])?;
        assert_eq!(first.read_f32(4)?, vec![1.5, -2.25, 0.0, 7.0]);
        drop(first);
        let stats = device.submission_arena_stats()?;
        assert_eq!(stats.reusable_buffer_count, 1);
        assert_eq!(stats.reusable_buffer_bytes, 64);
        // A smaller request reuses the pooled allocation and must not observe
        // stale bytes from the previous user inside its own range.
        let second = super::GpuBuffer::new_recyclable_host_visible(&device, 32)?;
        let stats = device.submission_arena_stats()?;
        assert_eq!(
            stats.buffer_allocation_reused,
            before.buffer_allocation_reused + 1
        );
        assert_eq!(stats.reusable_buffer_count, 0);
        assert_eq!(stats.reusable_buffer_bytes, 0);
        second.write_f32(&[-5.0, 9.0])?;
        assert_eq!(second.read_f32(2)?, vec![-5.0, 9.0]);
        drop(second);
        let stats = device.submission_arena_stats()?;
        assert_eq!(stats.reusable_buffer_count, 1);
        assert_eq!(stats.reusable_buffer_bytes, 64);
        // Adaptive trimming releases the pooled allocation without counting
        // it as an eviction.
        let trimmed = device.trim_reusable_buffer_pool();
        assert_eq!(trimmed, 1);
        let stats = device.submission_arena_stats()?;
        assert_eq!(stats.reusable_buffer_count, 0);
        assert_eq!(stats.reusable_buffer_bytes, 0);
        assert_eq!(
            stats.reusable_buffer_trimmed,
            before.reusable_buffer_trimmed + 1
        );
        assert_eq!(stats.reusable_buffer_evictions, before.reusable_buffer_evictions);
        assert_eq!(device.memory_stats()?.live_buffer_bytes, baseline_bytes);
        Ok(())
    }

    #[test]
    fn recorded_weight_uploads_retire_together_inside_a_session() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let baseline = device.memory_stats()?;
        let session = device.begin_compute_session()?;
        let before = device.submission_count();
        let mut batch = device.compute_batch()?;
        let a = super::GpuBuffer::from_f32_recorded(&device, &mut batch, &[1.5, -2.25, 0.0])?;
        let b = super::GpuBuffer::from_u32_recorded(&device, &mut batch, &[u32::MAX, 7])?;
        assert_eq!(device.submission_count(), before);
        batch.submit_and_wait()?;
        assert_eq!(device.submission_count(), before + 1);
        assert_eq!(a.read_f32(3)?, vec![1.5, -2.25, 0.0]);
        assert_eq!(b.read_u32(2)?, vec![u32::MAX, 7]);
        session.finish(Ok(()))?;
        drop((a, b));
        // Logical accounting reports the release without trimming the
        // legitimate reuse cache: the retired upload buffers are gone while
        // readback staging stays pooled.
        let after = device.memory_stats()?;
        assert_eq!(
            after.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );
        assert!(after.reusable_pool_bytes >= baseline.reusable_pool_bytes);
        // Trimming the pool reclaims the cached staging and restores the legacy
        // total as well.
        let _ = device.trim_reusable_buffer_pool();
        assert_eq!(device.memory_stats()?.live_buffer_bytes, baseline.live_buffer_bytes);
        Ok(())
    }

    #[test]
    fn batched_uploads_complete_in_one_submission_with_exact_values() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let baseline_bytes = device.memory_stats()?.live_buffer_bytes;
        let a = super::GpuBuffer::new(&device, 4 * 4)?;
        let b = super::GpuBuffer::new(&device, 2 * 4)?;
        a.write_f32(&[9.0, 9.0, 9.0, 9.0])?;
        b.write_f32(&[8.0, 8.0])?;
        let before = device.submission_count();
        super::GpuBuffer::write_many_f32(&[
            (&a, &[1.0, -2.0, 3.5, 0.0]),
            (&b, &[4.25, -7.5]),
        ])?;
        assert_eq!(
            device.submission_count() - before,
            1,
            "batched upload must use one submission for the whole group"
        );
        assert_eq!(a.read_f32(4)?, vec![1.0, -2.0, 3.5, 0.0]);
        assert_eq!(b.read_f32(2)?, vec![4.25, -7.5]);
        // Non-finite input must be rejected before any buffer is modified.
        let error = super::GpuBuffer::write_many_f32(&[
            (&a, &[5.0, 5.0, 5.0, 5.0]),
            (&b, &[f32::NAN, 1.0]),
        ])
        .unwrap_err();
        assert!(error.to_string().contains("non-finite"));
        assert_eq!(a.read_f32(4)?, vec![1.0, -2.0, 3.5, 0.0]);
        assert_eq!(b.read_f32(2)?, vec![4.25, -7.5]);
        drop((a, b));
        // A single tensor larger than the 16 MiB chunk bound must split into
        // bounded submissions rather than allocate one oversized slab.
        let large_len = (4 * 1024 * 1024) + 1;
        let large = super::GpuBuffer::new(&device, large_len * 4)?;
        let mut large_values = vec![0.0f32; large_len];
        large_values[0] = 2.5;
        large_values[large_len - 1] = -3.5;
        let before_large = device.submission_count();
        super::GpuBuffer::write_many_f32(&[(&large, &large_values)])?;
        assert_eq!(device.submission_count() - before_large, 2);
        let large_read = large.read_f32(large_len)?;
        assert_eq!(large_read[0], 2.5);
        assert_eq!(large_read[large_len - 1], -3.5);
        drop((large, large_values, large_read));
        // The batched upload stages through recyclable host-visible slabs.
        // Trim the retired pool before comparing live device bytes.
        let _ = device.trim_reusable_buffer_pool();
        assert_eq!(device.memory_stats()?.live_buffer_bytes, baseline_bytes);
        Ok(())
    }

    #[test]
    fn batched_transfer_controls_cover_boundaries_pending_clears_and_errors() -> anyhow::Result<()>
    {
        let device = super::VulkanDevice::new()?;
        // Empty inputs cost no submission and return no spans.
        let before = device.submission_count();
        super::GpuBuffer::write_many_f32(&[])?;
        assert!(super::GpuBuffer::read_many_f32(&[])?.is_empty());
        assert_eq!(device.submission_count(), before);

        // Non-aligned logical lengths keep exact values in one submission.
        let one = super::GpuBuffer::new(&device, 4)?;
        let three = super::GpuBuffer::new(&device, 12)?;
        let seven = super::GpuBuffer::new(&device, 28)?;
        let before = device.submission_count();
        super::GpuBuffer::write_many_f32(&[
            (&one, &[-1.5]),
            (&three, &[2.0, -3.25, 4.5]),
            (&seven, &[0.5, -0.25, 8.0, -9.5, 10.25, -11.0, 12.75]),
        ])?;
        assert_eq!(device.submission_count() - before, 1);
        assert_eq!(one.read_f32(1)?, vec![-1.5]);
        assert_eq!(three.read_f32(3)?, vec![2.0, -3.25, 4.5]);
        assert_eq!(
            seven.read_f32(7)?,
            vec![0.5, -0.25, 8.0, -9.5, 10.25, -11.0, 12.75]
        );
        let before = device.submission_count();
        let spans = super::GpuBuffer::read_many_f32(&[(&seven, 7), (&one, 1), (&three, 3)])?;
        assert_eq!(device.submission_count() - before, 1);
        assert_eq!(
            spans,
            vec![
                vec![0.5, -0.25, 8.0, -9.5, 10.25, -11.0, 12.75],
                vec![-1.5],
                vec![2.0, -3.25, 4.5],
            ]
        );
        let error = super::GpuBuffer::read_many_f32(&[(&one, 2)]).unwrap_err();
        assert!(error.to_string().contains("exceeds buffer size"));

        // A repeated destination applies items in order (last write wins).
        let duplicate = super::GpuBuffer::new(&device, 16)?;
        let before = device.submission_count();
        super::GpuBuffer::write_many_f32(&[
            (&duplicate, &[1.0, 2.0, 3.0, 4.0]),
            (&duplicate, &[5.0, 6.0, 7.0, 8.0]),
        ])?;
        assert_eq!(device.submission_count() - before, 1);
        assert_eq!(duplicate.read_f32(4)?, vec![5.0, 6.0, 7.0, 8.0]);

        // Validation rejects the whole batch before touching any buffer.
        let small = super::GpuBuffer::new(&device, 8)?;
        small.write_f32(&[42.0, 43.0])?;
        let error = super::GpuBuffer::write_many_f32(&[
            (&small, &[1.0, 2.0]),
            (&small, &[3.0, 4.0, 5.0]),
        ])
        .unwrap_err();
        assert!(error.to_string().contains("exceeds buffer size"));
        assert_eq!(small.read_f32(2)?, vec![42.0, 43.0]);

        // Buffers from a different device are refused before any copy.
        let other = super::VulkanDevice::new()?;
        let foreign = super::GpuBuffer::new(&other, 8)?;
        let error = super::GpuBuffer::write_many_f32(&[
            (&small, &[9.0, 10.0]),
            (&foreign, &[1.0, 2.0]),
        ])
        .unwrap_err();
        assert!(error.to_string().contains("different Vulkan devices"));
        assert_eq!(small.read_f32(2)?, vec![42.0, 43.0]);

        // A pending zero clear must be consumed before the upload copy so the
        // deferred fill can never overwrite the uploaded values later.
        let clears_before = device.pending_clear_stats()?.pending_entries;
        let pending = super::GpuBuffer::zeros_f32(&device, 8)?;
        assert!(device.pending_clear_stats()?.pending_entries > clears_before);
        super::GpuBuffer::write_many_f32(&[(
            &pending,
            &[1.0, -2.0, 3.0, -4.0, 5.5, -6.5, 7.25, -8.75],
        )])?;
        assert_eq!(
            pending.read_f32(8)?,
            vec![1.0, -2.0, 3.0, -4.0, 5.5, -6.5, 7.25, -8.75]
        );
        // A later unrelated write and read must not re-run a stale clear.
        pending.write_f32(&[9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0])?;
        assert_eq!(pending.read_f32(8)?, vec![9.0; 8]);

        // Host-visible destinations are visible to the host after the batch.
        let host_visible = super::GpuBuffer::new_recyclable_host_visible(&device, 3 * 4)?;
        super::GpuBuffer::write_many_f32(&[(&host_visible, &[0.25, -0.5, 0.75])])?;
        assert_eq!(host_visible.read_f32(3)?, vec![0.25, -0.5, 0.75]);

        // Exact bound: 4 Mi words (16 MiB) fits one submission.
        let boundary_len = 4 * 1024 * 1024;
        let boundary = super::GpuBuffer::new(&device, boundary_len * 4)?;
        let mut boundary_values = vec![0.0f32; boundary_len];
        boundary_values[0] = 1.25;
        boundary_values[boundary_len - 1] = -2.25;
        let before = device.submission_count();
        super::GpuBuffer::write_many_f32(&[(&boundary, &boundary_values)])?;
        assert_eq!(device.submission_count() - before, 1);
        let boundary_read = boundary.read_f32(boundary_len)?;
        assert_eq!(boundary_read[0], 1.25);
        assert_eq!(boundary_read[boundary_len - 1], -2.25);
        drop(boundary_read);

        // Two tensors whose combined size crosses 16 MiB produce two bounded
        // submissions; values at the chunk split stay exact.
        let chunk_len = (5 * 1024 * 1024) / 2;
        let split = 4 * 1024 * 1024 - chunk_len;
        let first = super::GpuBuffer::new(&device, chunk_len * 4)?;
        let second = super::GpuBuffer::new(&device, chunk_len * 4)?;
        let mut first_values = vec![0.0f32; chunk_len];
        first_values[0] = 11.0;
        first_values[chunk_len - 1] = 12.0;
        let mut second_values = vec![0.0f32; chunk_len];
        second_values[0] = 21.0;
        second_values[split - 1] = 22.0;
        second_values[split] = 23.0;
        second_values[chunk_len - 1] = 24.0;
        let before = device.submission_count();
        super::GpuBuffer::write_many_f32(&[(&first, &first_values), (&second, &second_values)])?;
        assert_eq!(
            device.submission_count() - before,
            2,
            "the combined upload must split into two bounded submissions"
        );
        let first_read = first.read_f32(chunk_len)?;
        assert_eq!(first_read[0], 11.0);
        assert_eq!(first_read[chunk_len - 1], 12.0);
        drop(first_read);
        let second_read = second.read_f32(chunk_len)?;
        assert_eq!(second_read[0], 21.0);
        assert_eq!(second_read[split - 1], 22.0);
        assert_eq!(second_read[split], 23.0);
        assert_eq!(second_read[chunk_len - 1], 24.0);

        drop((
            one,
            three,
            seven,
            duplicate,
            small,
            foreign,
            pending,
            host_visible,
            boundary,
            boundary_values,
            first,
            first_values,
            second,
            second_values,
            second_read,
        ));
        let _ = device.trim_reusable_buffer_pool();
        let _ = other.trim_reusable_buffer_pool();
        Ok(())
    }

    #[test]
    fn batched_read_reuses_the_open_session_submission() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let session = device.begin_compute_session()?;
        let mut batch = device.compute_batch()?;
        let a = super::GpuBuffer::from_f32_recorded(&device, &mut batch, &[1.5, -2.25])?;
        let b = super::GpuBuffer::from_f32_recorded(&device, &mut batch, &[0.0, 7.25])?;
        let before = device.submission_count();
        let values = super::GpuBuffer::read_many_f32(&[(&a, 2), (&b, 2)])?;
        assert_eq!(
            device.submission_count() - before,
            1,
            "a gathered read must retire the open session once, not submit a second read batch"
        );
        assert_eq!(values, vec![vec![1.5, -2.25], vec![0.0, 7.25]]);
        drop(batch);
        session.finish(Ok(()))?;
        Ok(())
    }

    #[test]
    fn scheduled_u32_uploads_preserve_bits_without_retiring_the_layer() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let before = device.submission_count();
        let session = device.begin_compute_session()?;
        let mut values = vec![0, u32::MAX, 0x80000000, 0x7fc00001, 17];
        let expected = values.clone();
        let first = super::GpuBuffer::from_u32_scheduled(&device, &values)?;
        values.fill(42);
        let second = super::GpuBuffer::from_u32_scheduled(&device, &values)?;
        assert_eq!(
            device.submission_count(),
            before,
            "immutable metadata must join the pending layer rather than force a retirement"
        );
        session.finish(Ok(()))?;
        assert_eq!(device.submission_count(), before + 1);
        assert_eq!(first.read_u32(expected.len())?, expected);
        assert_eq!(second.read_u32(values.len())?, values);
        let standalone = super::GpuBuffer::from_u32_scheduled(&device, &expected)?;
        assert_eq!(standalone.read_u32(expected.len())?, expected);
        Ok(())
    }

    #[test]
    fn amd_route_keys_identify_the_pci_adapter_and_driver_and_keep_intel_keys() {
        let name = "AMD Radeon Graphics";
        let key = super::decision_device_name(name, 0x1002, 0x15bf, 0x00800184);
        assert_eq!(key, "AMD Radeon Graphics [pci=1002:15bf;driver=00800184]");
        assert_ne!(key, name);
        assert_ne!(
            key,
            super::decision_device_name(name, 0x1002, 0x164e, 0x00800184)
        );
        assert_ne!(
            key,
            super::decision_device_name(name, 0x1002, 0x15bf, 0x00800185)
        );
        let intel = "Intel(R) HD Graphics 520";
        assert_eq!(super::decision_device_name(intel, 0x8086, 0x1916, 1), intel);
        assert_eq!(super::decision_device_name(intel, 0x8086, 0x1916, 2), intel);
    }

    use super::{
        insert_free_range, intern_kernel_layouts, is_intel_gen9_pci_id, kernel_profile_category,
        take_aligned_range, timestamp_delta, view_key_overlaps, WatchdogPlatform,
        WatchdogPolicyOverrides, WatchdogSubmissionPolicy,
        watchdog_slice_budget_after_retirement, watchdog_slice_budget_window_for,
        watchdog_slice_dispatch_budget_for, watchdog_submission_slicing_enabled_for,
        BufferRegionKey, ComputeBatch, ComputeKernel, DescriptorLayoutSignature, GpuBuffer,
        MemoryRange, PersistentUploadArena, PipelineLayoutSignature, SubmissionCompletion,
        UploadArenaStorage, VulkanDevice, VulkanDeviceGroupInfo, VulkanExternalBufferCapabilities,
        VulkanExternalSemaphoreCapabilities, VulkanGradientTransportBackend, VulkanMemoryBudget,
        VulkanPhysicalDeviceInfo, AMD_PCI_VENDOR_ID, AMD_WATCHDOG_PLATFORM,
        GEN9_WATCHDOG_SLICE_DISPATCHES, GEN9_WATCHDOG_SLICE_DISPATCHES_CEILING,
        GEN9_WATCHDOG_SLICE_MICROS, GEN9_WATCHDOG_SLICING_DEFAULT, INTEL_PCI_VENDOR_ID,
        INTEL_WATCHDOG_PLATFORM, WATCHDOG_SLICE_DISPATCHES_ENV, WATCHDOG_SUBMISSIONS_ENV,
    };
    use std::sync::Arc;
    use anyhow::{anyhow, Context, Result};

    #[test]
    fn compute_pipelines_share_driver_objects_and_preserve_kernel_access() -> Result<()> {
        let device = VulkanDevice::new()?;
        let shader = include_bytes!("../shaders/linear_forward.spv");
        let first = ComputeKernel::new_with_access(
            &device,
            shader,
            &[super::BindingAccess::MayWrite; 3],
            16,
        )?;
        let second = ComputeKernel::new_with_access(
            &device,
            shader,
            &[
                super::BindingAccess::ReadOnly,
                super::BindingAccess::ReadOnly,
                super::BindingAccess::WriteOnly,
            ],
            16,
        )?;
        assert!(std::sync::Arc::ptr_eq(
            &first._shared_pipeline,
            &second._shared_pipeline
        ));
        assert_eq!(first.pipeline, second.pipeline);
        assert_eq!(first.binding_accesses[0], super::BindingAccess::MayWrite);
        assert_eq!(second.binding_accesses[0], super::BindingAccess::ReadOnly);

        let lifetime = std::sync::Arc::downgrade(&first._shared_pipeline);
        drop(first);
        let input = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let weight = GpuBuffer::from_f32(&device, &[2.0, 3.0, 4.0, 5.0])?;
        let output = GpuBuffer::zeros_f32(&device, 1)?;
        let mut commands = ComputeBatch::new(&device)?;
        second.record_dispatch(
            &mut commands,
            &[&input, &weight, &output],
            bytemuck::cast_slice(&[1u32, 4, 1, 0]),
            [1, 1, 1],
        )?;
        commands.submit()?;
        assert_eq!(output.read_f32(1)?, vec![40.0]);
        drop(second);
        assert!(
            lifetime.upgrade().is_none(),
            "unused pipelines must release driver memory"
        );

        // A dead weak entry must be replaceable when another graph is built.
        let replacement = ComputeKernel::new(&device, shader, 3, 16)?;
        assert!(lifetime.upgrade().is_none());
        assert!(std::sync::Arc::strong_count(&replacement._shared_pipeline) == 1);
        Ok(())
    }

    #[test]
    fn compute_pipeline_interning_distinguishes_shader_and_layout() -> Result<()> {
        let device = VulkanDevice::new()?;
        let shader = include_bytes!("../shaders/linear_forward.spv");
        let first = ComputeKernel::new(&device, shader, 3, 16)?;
        let different_layout = ComputeKernel::new(&device, shader, 3, 20)?;
        let different_shader =
            ComputeKernel::new(&device, include_bytes!("../shaders/vector_add.spv"), 3, 16)?;
        assert_ne!(first.pipeline, different_layout.pipeline);
        assert_ne!(first.pipeline, different_shader.pipeline);
        Ok(())
    }

    #[test]
    fn overlapping_view_detection_distinguishes_overlap_from_distinct_ranges() {
        let key = |buffer: u64, offset: u64, size: u64| BufferRegionKey {
            buffer,
            offset,
            size,
        };
        // Same buffer, ranges that share bytes: the case the exact-key check misses.
        assert!(view_key_overlaps(key(1, 0, 4096), key(1, 2048, 4096)));
        assert!(view_key_overlaps(key(1, 2048, 4096), key(1, 0, 4096)));
        assert!(view_key_overlaps(key(1, 0, 4096), key(1, 4095, 4096)));
        // Identical views are the exact-equality case, not this one.
        assert!(!view_key_overlaps(key(1, 0, 4096), key(1, 0, 4096)));
        // Disjoint ranges of the same buffer do not overlap, adjacent or not.
        assert!(!view_key_overlaps(key(1, 0, 1024), key(1, 1024, 1024)));
        assert!(!view_key_overlaps(key(1, 0, 1024), key(1, 2048, 1024)));
        // The same range in two different buffers is not a hazard.
        assert!(!view_key_overlaps(key(1, 0, 4096), key(2, 0, 4096)));
    }

    #[test]
    fn reflected_access_elides_shared_reads_and_orders_dependent_writes() -> Result<()> {
        let device = VulkanDevice::new()?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let input = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let weight = GpuBuffer::from_f32(&device, &[2.0, 3.0, 4.0, 5.0])?;
        let scale = GpuBuffer::from_f32(&device, &[2.0])?;
        let first = GpuBuffer::zeros_f32(&device, 1)?;
        let independent = GpuBuffer::zeros_f32(&device, 1)?;
        let dependent = GpuBuffer::zeros_f32(&device, 1)?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = false;
        for output in [&first, &independent] {
            kernel.record_dispatch(
                &mut commands,
                &[&input, &weight, output],
                bytemuck::cast_slice(&[1u32, 4, 1, 0]),
                [1, 1, 1],
            )?;
        }
        assert_eq!(commands.shader_barrier_count(), 0);
        kernel.record_dispatch(
            &mut commands,
            &[&first, &scale, &dependent],
            bytemuck::cast_slice(&[1u32, 1, 1, 0]),
            [1, 1, 1],
        )?;
        assert_eq!(commands.shader_barrier_count(), 1);
        commands.submit()?;
        assert_eq!(independent.read_f32(1)?, vec![40.0]);
        assert_eq!(dependent.read_f32(1)?, vec![80.0]);
        Ok(())
    }

    fn external_memory_test_device(
        index: usize,
        device_uuid: &str,
        driver_uuid: &str,
        group_index: usize,
    ) -> VulkanPhysicalDeviceInfo {
        VulkanPhysicalDeviceInfo {
            index,
            name: format!("test-gpu-{index}"),
            device_type: "DISCRETE_GPU".to_string(),
            compute_queue_family_index: 0,
            device_uuid: device_uuid.to_string(),
            driver_uuid: driver_uuid.to_string(),
            device_group: Some(VulkanDeviceGroupInfo {
                group_index,
                physical_device_count: 2,
                subset_allocation: true,
            }),
            external_buffer: VulkanExternalBufferCapabilities {
                opaque_win32_extension_exposed: true,
                opaque_win32_exportable: true,
                opaque_win32_importable: true,
                opaque_fd_extension_exposed: true,
                opaque_fd_exportable: true,
                opaque_fd_importable: true,
            },
            external_semaphore: VulkanExternalSemaphoreCapabilities {
                opaque_win32_extension_exposed: true,
                opaque_win32_exportable: true,
                opaque_win32_importable: true,
                opaque_fd_extension_exposed: true,
                opaque_fd_exportable: true,
                opaque_fd_importable: true,
            },
        }
    }

    #[test]
    fn timestamp_delta_handles_wrapped_queue_timestamps() {
        assert_eq!(timestamp_delta(12, 29, 64), 17);
        assert_eq!(timestamp_delta(250, 7, 8), 13);
    }

    #[test]
    fn deferred_zero_fill_is_visible_to_a_host_readback() -> Result<()> {
        let device = VulkanDevice::new()?;
        let buffer = GpuBuffer::zeros_f32(&device, 8)?;
        // Nothing has consumed the buffer, so the readback has to record the
        // deferred fill itself rather than observe uninitialized memory.
        assert_eq!(buffer.read_f32(8)?, vec![0.0; 8]);
        assert_eq!(
            device
                .inner
                .pending_clear_count
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        Ok(())
    }

    #[test]
    fn unreachable_pending_clear_is_pruned_without_retaining_its_device() -> Result<()> {
        let device = VulkanDevice::new()?;
        let buffer = GpuBuffer::zeros_f32(&device, 4)?;
        assert_eq!(device.pending_clear_stats()?.pending_entries, 1);

        drop(buffer);

        let mut pending = device
            .inner
            .pending_clears
            .lock()
            .map_err(|_| anyhow!("Vulkan pending-clear list was poisoned"))?;
        assert_eq!(pending.prune_unreachable(), 1);
        assert!(pending.entries.is_empty());
        drop(pending);
        assert_eq!(std::sync::Arc::strong_count(&device.inner), 1);
        Ok(())
    }

    #[test]
    fn deferred_zero_fill_does_not_pin_its_device() -> Result<()> {
        let device = VulkanDevice::new()?;
        let buffer = GpuBuffer::new(&device, 32)?;
        device.enqueue_zero_clear(&buffer, 32)?;
        assert_eq!(
            device
                .inner
                .pending_clear_count
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        assert!(std::sync::Arc::strong_count(&device.inner) > 1);

        drop(buffer);

        // The weak pending entry must not keep the allocation, and through its
        // cloned device handle, the logical Vulkan device alive.
        assert_eq!(std::sync::Arc::strong_count(&device.inner), 1);
        Ok(())
    }

    #[test]
    fn unbound_zero_fill_is_retained_until_its_owner_binds_it() -> Result<()> {
        let device = VulkanDevice::new()?;
        // `waiting` is zero-filled but never bound, so no batch can record its
        // fill yet. Draining for another buffer must keep the entry: pruning a
        // live owner's fill leaves uninitialised memory behind the read below.
        let waiting = GpuBuffer::zeros_f32(&device, 4)?;
        let published = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let written = GpuBuffer::zeros_f32(&device, 4)?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&published, 0, &written, 0, 4)?;
        commands.submit()?;
        assert_eq!(written.read_f32(4)?, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(
            device
                .inner
                .pending_clear_count
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 1,
            "an unbound zero fill owned by this thread was discarded"
        );
        assert_eq!(waiting.read_f32(4)?, vec![0.0; 4]);
        Ok(())
    }

    #[test]
    fn pending_clear_drain_probes_only_bound_buffers() -> Result<()> {
        let device = VulkanDevice::new()?;
        // Keep many live deferred fills that this batch will not bind. A linear
        // drain inspects every one of them; the index must only probe the
        // buffers the copies actually bind.
        let waiting = (0..64)
            .map(|_| GpuBuffer::zeros_f32(&device, 4))
            .collect::<Result<Vec<_>>>()?;
        let source = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let target = GpuBuffer::zeros_f32(&device, 4)?;
        let second_target = GpuBuffer::zeros_f32(&device, 4)?;
        let before = device.pending_clear_stats()?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &target, 0, 4)?;
        commands.copy_f32_range(&source, 0, &second_target, 0, 4)?;
        commands.submit()?;
        let after = device.pending_clear_stats()?;
        let probed = after
            .scanned_entries
            .saturating_sub(before.scanned_entries);
        assert!(
            probed < waiting.len() as u64,
            "drain probed {probed} entries for a two-buffer copy despite {} unbound fills",
            waiting.len()
        );
        assert_eq!(after.pending_entries, waiting.len());
        assert_eq!(target.read_f32(4)?, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(second_target.read_f32(4)?, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(waiting[0].read_f32(4)?, [0.0; 4]);
        Ok(())
    }

    #[test]
    fn stale_pending_clear_cannot_fill_an_address_reused_allocation() -> Result<()> {
        let device = VulkanDevice::new()?;
        let expired = GpuBuffer::zeros_f32(&device, 4)?;
        let expired_key = Arc::as_ptr(&expired.allocation) as usize;
        drop(expired);

        // Move the now-dead weak entry onto a live allocation's key to model
        // the allocator handing the same address to an unrelated buffer. The
        // live contents must survive: the stale clear must be pruned, not
        // recorded against the new allocation.
        let live = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let live_key = Arc::as_ptr(&live.allocation) as usize;
        {
            let mut pending = device
                .inner
                .pending_clears
                .lock()
                .map_err(|_| anyhow!("Vulkan pending-clear list was poisoned"))?;
            let stale = pending
                .entries
                .remove(&expired_key)
                .context("expired pending clear disappeared")?;
            assert_eq!(stale.allocation.strong_count(), 0);
            pending.entries.insert(live_key, stale);
        }
        let readback = GpuBuffer::uninitialized_host_f32(&device, 4)?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&live, 0, &readback, 0, 4)?;
        commands.submit()?;
        assert_eq!(readback.read_f32(4)?, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(device.pending_clear_stats()?.pending_entries, 0);
        Ok(())
    }

    #[test]
    fn abandoned_pending_clears_are_reclaimed_without_retaining_the_device() -> Result<()> {
        let device = VulkanDevice::new()?;
        for _ in 0..128 {
            drop(GpuBuffer::zeros_f32(&device, 4)?);
        }
        let mut pending = device
            .inner
            .pending_clears
            .lock()
            .map_err(|_| anyhow!("Vulkan pending-clear list was poisoned"))?;
        assert_eq!(pending.prune_unreachable(), 128);
        assert!(pending.entries.is_empty());
        drop(pending);
        assert_eq!(Arc::strong_count(&device.inner), 1);
        Ok(())
    }

    #[test]
    fn pending_clears_are_applied_once_per_allocation_without_cross_talk() -> Result<()> {
        let device = VulkanDevice::new()?;
        let source = GpuBuffer::from_f32(&device, &[1.5, -2.0, 3.25, 4.0])?;
        let targets = (0..16)
            .map(|_| GpuBuffer::zeros_f32(&device, 4))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(
            device.pending_clear_stats()?.pending_entries,
            targets.len()
        );
        let mut commands = ComputeBatch::new(&device)?;
        for target in &targets {
            commands.copy_f32_range(&source, 0, target, 0, 4)?;
        }
        commands.submit()?;
        for target in &targets {
            assert_eq!(target.read_f32(4)?, [1.5, -2.0, 3.25, 4.0]);
        }
        let stats = device.pending_clear_stats()?;
        assert_eq!(stats.pending_entries, 0);
        assert!(stats.recorded >= targets.len() as u64);
        Ok(())
    }

    #[test]
    fn bounded_pruning_reclaims_abandoned_entries_at_the_threshold() -> Result<()> {
        let device = VulkanDevice::new()?;
        let abandoned = GpuBuffer::new(&device, 16)?;
        let weak = Arc::downgrade(&abandoned.allocation);
        drop(abandoned);
        let threshold = super::PENDING_CLEAR_PRUNE_THRESHOLD;
        {
            let mut pending = device
                .inner
                .pending_clears
                .lock()
                .map_err(|_| anyhow!("Vulkan pending-clear list was poisoned"))?;
            let owner = std::thread::current().id();
            for index in 0..=threshold {
                pending.entries.insert(
                    usize::MAX - index,
                    super::PendingClear {
                        allocation: weak.clone(),
                        size_bytes: 16,
                        owner,
                    },
                );
            }
            pending.pruned = 0;
        }
        // Allocating one more fill crosses the threshold, so the insertion path
        // must reclaim every dead entry before it records the new one.
        let live = GpuBuffer::zeros_f32(&device, 4)?;
        let stats = device.pending_clear_stats()?;
        assert!(
            stats.pruned >= threshold as u64,
            "threshold prune reclaimed only {} entries",
            stats.pruned
        );
        assert_eq!(stats.pending_entries, 1);
        assert_eq!(live.read_f32(4)?, [0.0; 4]);
        Ok(())
    }

    #[test]
    fn pending_clear_is_consumed_only_by_its_allocating_thread() -> Result<()> {
        let device = VulkanDevice::new()?;
        let zeroed = GpuBuffer::zeros_f32(&device, 4)?;
        assert_eq!(device.pending_clear_stats()?.pending_entries, 1);
        std::thread::scope(|scope| -> Result<()> {
            let device = device.clone();
            let zeroed = zeroed.clone();
            scope
                .spawn(move || -> Result<()> {
                    // A non-owner bind must not consume the fill: it belongs to
                    // the allocating thread, and only that thread may order it
                    // against its own writes.
                    let other = GpuBuffer::zeros_f32(&device, 4)?;
                    let mut commands = ComputeBatch::new(&device)?;
                    commands.copy_f32_range(&other, 0, &zeroed, 0, 4)?;
                    commands.submit()?;
                    assert_eq!(device.pending_clear_stats()?.pending_entries, 1);
                    Ok(())
                })
                .join()
                .map_err(|_| anyhow!("pending-clear owner test thread panicked"))??;
            Ok(())
        })?;
        assert_eq!(zeroed.read_f32(4)?, [0.0; 4]);
        assert_eq!(device.pending_clear_stats()?.pending_entries, 0);
        Ok(())
    }

    #[test]
    fn deferred_zero_fill_is_visible_to_the_first_dispatch() -> Result<()> {
        let device = VulkanDevice::new()?;
        let zeroed = GpuBuffer::zeros_f32(&device, 4)?;
        let published = GpuBuffer::from_f32(&device, &[9.5, -3.25, 0.0, 7.0])?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&published, 0, &zeroed, 0, 4)?;
        commands.submit()?;
        assert_eq!(zeroed.read_f32(4)?, vec![9.5, -3.25, 0.0, 7.0]);
        Ok(())
    }

    #[test]
    fn zero_filled_buffer_keeps_an_overwriting_upload() -> Result<()> {
        let device = VulkanDevice::new()?;
        let buffer = GpuBuffer::zeros_f32(&device, 4)?;
        buffer.write_f32(&[1.0, 2.0, 3.0, 4.0])?;
        // The upload replaced the buffer's contents, so its pending fill was
        // cancelled and must not be recorded afterwards.
        assert_eq!(buffer.read_f32(4)?, vec![1.0, 2.0, 3.0, 4.0]);
        Ok(())
    }

    #[test]
    fn submitted_compute_batch_keeps_copy_resources_alive_until_completion_wait() -> Result<()> {
        let device = VulkanDevice::new()?;
        let source = GpuBuffer::from_f32(&device, &[1.25, -2.5, 3.75, 4.5])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let submitted = commands.submit_async()?;
        submitted.wait()?;
        assert_eq!(destination.read_f32(4)?, vec![1.25, -2.5, 3.75, 4.5]);
        Ok(())
    }

    #[test]
    fn completed_compute_batches_reuse_command_buffers() -> Result<()> {
        let device = VulkanDevice::new()?;
        let initial = {
            let ring = device
                .inner
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            (ring.allocated, ring.reused)
        };

        let first = ComputeBatch::new(&device)?.submit_async()?;
        if device.inner.submission_timeline_enabled {
            assert!(matches!(
                first.completion,
                SubmissionCompletion::Timeline { .. }
            ));
        }
        first.wait()?;
        let after_first = {
            let ring = device
                .inner
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            (ring.allocated, ring.reused, ring.reusable.len())
        };
        assert_eq!(after_first.0, initial.0.saturating_add(1));
        assert_eq!(after_first.1, initial.1);
        assert_eq!(after_first.2, 1);

        ComputeBatch::new(&device)?.submit()?;
        let after_second = {
            let ring = device
                .inner
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            (ring.allocated, ring.reused, ring.reusable.len())
        };
        assert_eq!(after_second.0, after_first.0);
        assert_eq!(after_second.1, after_first.1.saturating_add(1));
        assert_eq!(after_second.2, 1);
        Ok(())
    }

    #[test]
    fn timeline_command_buffer_ring_reclaims_before_submission_owner_drop() -> Result<()> {
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!(
                "skipping timeline command-buffer retirement test: timeline semaphore unavailable"
            );
            return Ok(());
        }

        let initial = {
            let ring = device
                .inner
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            (ring.allocated, ring.timeline_reaped)
        };
        let submitted = ComputeBatch::new(&device)?.submit_async()?;
        let completion = submitted
            .timeline_wait()
            .context("timeline submission did not expose a detached completion wait")?;
        {
            let arena = device
                .inner
                .submission_resource_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
            assert_eq!(arena.in_flight.len(), 1);
        }
        {
            let ring = device
                .inner
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            assert_eq!(ring.reusable.len(), 0);
        }

        while !completion.is_complete()? {
            std::thread::yield_now();
        }
        let reclaimed = {
            let ring = device
                .inner
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            (ring.allocated, ring.timeline_reaped, ring.reusable.len())
        };
        let arena_in_flight = device
            .inner
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?
            .in_flight
            .len();
        assert_eq!(reclaimed.0, initial.0.saturating_add(1));
        assert_eq!(reclaimed.1, initial.1.saturating_add(1));
        assert_eq!(arena_in_flight, 0);
        assert_eq!(reclaimed.2, 1);

        // Keep `submitted` alive while a second batch checks the recycled raw
        // command buffer back out. Timeline-owned transient resources are
        // already retired independently of the lightweight submission handle.
        let second = ComputeBatch::new(&device)?.submit_async()?;
        let after_second_submit = {
            let ring = device
                .inner
                .command_buffer_ring
                .lock()
                .map_err(|_| anyhow!("Vulkan command-buffer ring lock was poisoned"))?;
            (ring.allocated, ring.reused)
        };
        assert_eq!(after_second_submit.0, reclaimed.0);
        assert!(after_second_submit.1 >= 1);
        second.wait()?;
        submitted.wait()?;
        Ok(())
    }

    #[test]
    fn device_fill_f32_writes_pattern_without_upload_staging() -> Result<()> {
        let device = VulkanDevice::new()?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let mut commands = ComputeBatch::new(&device)?;

        commands.fill_f32(&destination, 4, 1.0)?;
        assert_eq!(commands.uploaded_bytes(), 0);
        assert_eq!(commands.upload_arena_buffer_count(), 0);
        commands.submit()?;

        assert_eq!(destination.read_f32(4)?, vec![1.0; 4]);
        Ok(())
    }

    #[test]
    fn device_update_f32_at_writes_scalar_without_upload_staging() -> Result<()> {
        let device = VulkanDevice::new()?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let mut commands = ComputeBatch::new(&device)?;

        commands.fill_zero_f32(&destination, 4)?;
        commands.update_f32_at(&destination, 2, 3.5)?;
        assert_eq!(commands.uploaded_bytes(), 0);
        assert_eq!(commands.upload_arena_buffer_count(), 0);
        commands.submit()?;

        assert_eq!(destination.read_f32(4)?, vec![0.0, 0.0, 3.5, 0.0]);
        Ok(())
    }

    #[test]
    fn timeline_submission_arena_detaches_local_upload_chunks_from_owner() -> Result<()> {
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!(
                "skipping timeline submission-resource retirement test: timeline semaphore unavailable"
            );
            return Ok(());
        }

        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.upload_f32(&destination, &[1.0, 2.0, 3.0, 4.0])?;
        assert_eq!(commands.upload_arena_buffer_count(), 1);
        let submitted = commands.submit_async()?;
        assert!(submitted.batch.is_none());
        let completion = submitted
            .timeline_wait()
            .context("timeline submission did not expose a detached completion wait")?;
        {
            let arena = device
                .inner
                .submission_resource_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
            assert_eq!(arena.in_flight.len(), 1);
            assert_eq!(arena.in_flight[0].local_upload_allocations.len(), 1);
        }
        // The higher-level owner can disappear immediately. The standalone
        // timeline dependency is sufficient to protect and later reclaim every
        // transient resource detached into the device arena.
        drop(submitted);
        completion.wait()?;
        assert_eq!(destination.read_f32(4)?, vec![1.0, 2.0, 3.0, 4.0]);
        let (recycled_buffer, reuse_before) = {
            let arena = device
                .inner
                .submission_resource_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
            assert!(arena.in_flight.is_empty());
            assert_eq!(arena.reusable_buffer_allocations.len(), 1);
            (
                arena.reusable_buffer_allocations[0].buffer,
                arena.buffer_allocation_reused,
            )
        };

        let mut reused = ComputeBatch::new(&device)?;
        reused.upload_f32(&destination, &[4.0, 3.0, 2.0, 1.0])?;
        match &reused.upload_arena {
            UploadArenaStorage::Local(chunks) => {
                assert_eq!(chunks.len(), 1);
                assert_eq!(chunks[0].buffer.allocation.buffer, recycled_buffer);
            }
            UploadArenaStorage::Persistent(_) => {
                panic!("plain compute batch unexpectedly used a persistent upload arena")
            }
        }
        let reuse_after = device
            .inner
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?
            .buffer_allocation_reused;
        assert_eq!(reuse_after, reuse_before.saturating_add(1));
        reused.submit()?;
        assert_eq!(destination.read_f32(4)?, vec![4.0, 3.0, 2.0, 1.0]);
        Ok(())
    }

    #[test]
    fn timeline_submission_arena_reuses_descriptor_pool_chunks() -> Result<()> {
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!(
                "skipping timeline descriptor-pool reuse test: timeline semaphore unavailable"
            );
            return Ok(());
        }

        let descriptor_signature = DescriptorLayoutSignature { binding_count: 4 };
        let pipeline_signature = PipelineLayoutSignature {
            descriptor: descriptor_signature,
            push_constant_size: 0,
        };
        let (layout, _) = intern_kernel_layouts(&device, descriptor_signature, pipeline_signature)?;

        let mut first = ComputeBatch::new(&device)?;
        let _ = first.allocate_descriptor_set(layout, 4)?;
        let first_pool = first.descriptor_pools[0].pool;
        let submitted = first.submit_async()?;
        let completion = submitted
            .timeline_wait()
            .context("timeline descriptor submission did not expose a completion wait")?;
        drop(submitted);
        completion.wait()?;

        let latency_stats = device.submission_arena_stats()?;
        assert!(latency_stats.timeline_retirement_latency_samples >= 1);
        assert!(
            latency_stats.timeline_retirement_latency_ns_total
                >= latency_stats.timeline_retirement_latency_ns_max
        );
        assert!(
            latency_stats.timeline_retirement_latency_ns_average
                <= latency_stats.timeline_retirement_latency_ns_max
        );

        let reuse_before = {
            let arena = device
                .inner
                .submission_resource_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
            assert!(arena
                .reusable_descriptor_pools
                .iter()
                .any(|chunk| chunk.pool == first_pool));
            arena.descriptor_pool_reused
        };

        let mut second = ComputeBatch::new(&device)?;
        let _ = second.allocate_descriptor_set(layout, 4)?;
        assert_eq!(second.descriptor_pools[0].pool, first_pool);
        let reuse_after = device
            .inner
            .submission_resource_arena
            .lock()
            .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?
            .descriptor_pool_reused;
        assert_eq!(reuse_after, reuse_before.saturating_add(1));
        second.submit()?;
        Ok(())
    }

    #[test]
    fn transient_optimizer_scratch_suballocates_persistent_device_slab() -> Result<()> {
        let device = VulkanDevice::new()?;
        let first = GpuBuffer::transient_f32(&device, 1024)?;
        let first_buffer = first.allocation.buffer;
        let first_offset = first.allocation.buffer_offset_bytes;
        let second = GpuBuffer::transient_f32(&device, 1024)?;
        assert_eq!(second.allocation.buffer, first_buffer);
        assert_ne!(second.allocation.buffer_offset_bytes, first_offset);
        let stats = device.submission_arena_stats()?;
        assert_eq!(stats.scratch_slab_count, 1);
        assert_eq!(stats.scratch_live_leases, 2);
        assert!(stats.scratch_slab_capacity_bytes >= 2 * 1024 * 4);

        drop(first);
        let reused = GpuBuffer::transient_f32(&device, 1024)?;
        assert_eq!(reused.allocation.buffer, first_buffer);
        assert_eq!(reused.allocation.buffer_offset_bytes, first_offset);
        Ok(())
    }

    #[test]
    fn scratch_slab_nonzero_offsets_bind_distinct_descriptor_ranges() -> Result<()> {
        let device = VulkanDevice::new()?;
        let input = GpuBuffer::transient_f32(&device, 4)?;
        let weight = GpuBuffer::transient_f32(&device, 4)?;
        let output = GpuBuffer::transient_f32(&device, 1)?;
        assert_eq!(input.allocation.buffer, weight.allocation.buffer);
        assert_eq!(input.allocation.buffer, output.allocation.buffer);
        assert_ne!(
            input.allocation.buffer_offset_bytes,
            weight.allocation.buffer_offset_bytes
        );
        assert_ne!(
            weight.allocation.buffer_offset_bytes,
            output.allocation.buffer_offset_bytes
        );

        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let push_words = [1u32, 4, 1, 0];
        let mut commands = ComputeBatch::new(&device)?;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
        kernel.record_dispatch(
            &mut commands,
            &[&input, &weight, &output],
            bytemuck::cast_slice(&push_words),
            [1, 1, 1],
        )?;
        commands.submit()?;

        let actual = output.read_f32(1)?[0];
        assert!(
            (actual - 40.0).abs() <= 1.0e-6,
            "nonzero-offset slab dispatch produced {actual}"
        );
        Ok(())
    }

    #[test]
    fn watchdog_submission_slicing_preserves_dependent_dispatch_results() -> Result<()> {
        let device = VulkanDevice::new()?;
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let first_weight = GpuBuffer::zeros_f32(&device, 4)?;
        let intermediate = GpuBuffer::zeros_f32(&device, 1)?;
        let second_weight = GpuBuffer::zeros_f32(&device, 1)?;
        let output = GpuBuffer::zeros_f32(&device, 1)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;

        let mut commands = ComputeBatch::new(&device)?;
        // Exercise the Linux-AMD mitigation on other platforms without
        // changing their default policy.
        commands.watchdog_submission_slicing = true;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&first_weight, &[2.0, 3.0, 4.0, 5.0])?;
        commands.upload_f32(&second_weight, &[2.0])?;

        let first_push_words = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &first_weight, &intermediate],
            bytemuck::cast_slice(&first_push_words),
            [1, 1, 1],
        )?;
        let second_push_words = [1u32, 1, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&intermediate, &second_weight, &output],
            bytemuck::cast_slice(&second_push_words),
            [1, 1, 1],
        )?;
        commands.submit()?;

        let actual = output.read_f32(1)?[0];
        assert!(
            (actual - 80.0).abs() <= 1.0e-6,
            "watchdog-sliced dependent dispatches produced {actual}"
        );
        Ok(())
    }

    #[test]
    fn deferred_pipeline_drain_choke_point_preserves_dependent_results() -> Result<()> {
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!("skipping deferred pipeline drain test: timeline semaphore unavailable");
            return Ok(());
        }
        assert_eq!(device.submission_completion_route(), "timeline");
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let first_weight = GpuBuffer::zeros_f32(&device, 4)?;
        let intermediate = GpuBuffer::zeros_f32(&device, 1)?;
        let second_weight = GpuBuffer::zeros_f32(&device, 1)?;
        let output = GpuBuffer::zeros_f32(&device, 1)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = true;
        commands.watchdog_policy.async_pipeline = true;
        commands.watchdog_policy.slice_dispatch_budget = 1;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&first_weight, &[2.0, 3.0, 4.0, 5.0])?;
        commands.upload_f32(&second_weight, &[2.0])?;
        let first_push_words = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &first_weight, &intermediate],
            bytemuck::cast_slice(&first_push_words),
            [1, 1, 1],
        )?;
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1,
            "the first slice wait must be deferred"
        );
        let second_push_words = [1u32, 1, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&intermediate, &second_weight, &output],
            bytemuck::cast_slice(&second_push_words),
            [1, 1, 1],
        )?;
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            2
        );
        // No permit: this ordinary submission is a host-consumption boundary
        // and must drain both deferred slices before queueing its own work.
        commands.submit()?;
        assert!(device
            .inner
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
            .is_empty());
        let actual = output.read_f32(1)?[0];
        assert!(
            (actual - 80.0).abs() <= 1.0e-6,
            "deferred-sliced dependent dispatches produced {actual}"
        );
        let stats = device.submission_arena_stats()?;
        assert_eq!(stats.in_flight_submissions, 0);
        assert!(stats.timeline_completion_submissions >= 3);
        Ok(())
    }

    #[test]
    fn fence_backed_deferred_fallback_executes_exact_work_and_reports_route() -> Result<()> {
        let device = VulkanDevice::new()?;
        // The hardware capability is unchanged; only the completion route is
        // declined so the production fence-backed fallback runs verbatim.
        assert!(device.inner.submission_timeline_enabled);
        device
            .inner
            .force_fence_completion
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(device.submission_completion_route(), "fence");
        let before = device.submission_arena_stats()?;
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let first_weight = GpuBuffer::zeros_f32(&device, 4)?;
        let intermediate = GpuBuffer::zeros_f32(&device, 1)?;
        let second_weight = GpuBuffer::zeros_f32(&device, 1)?;
        let output = GpuBuffer::zeros_f32(&device, 1)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = true;
        commands.watchdog_policy.async_pipeline = true;
        commands.watchdog_policy.slice_dispatch_budget = 1;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&first_weight, &[2.0, 3.0, 4.0, 5.0])?;
        commands.upload_f32(&second_weight, &[2.0])?;
        let first_push_words = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &first_weight, &intermediate],
            bytemuck::cast_slice(&first_push_words),
            [1, 1, 1],
        )?;
        // The fence-backed slice is joined synchronously: no deferred point.
        assert!(device
            .inner
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
            .is_empty());
        let second_push_words = [1u32, 1, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&intermediate, &second_weight, &output],
            bytemuck::cast_slice(&second_push_words),
            [1, 1, 1],
        )?;
        assert!(device
            .inner
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
            .is_empty());
        commands.submit()?;
        let actual = output.read_f32(1)?[0];
        assert!(
            (actual - 80.0).abs() <= 1.0e-6,
            "fence-backed deferred dispatches produced {actual}"
        );
        let after = device.submission_arena_stats()?;
        assert!(
            after.fence_completion_submissions > before.fence_completion_submissions,
            "the fence completion route must have executed"
        );
        assert_eq!(
            after.timeline_completion_submissions,
            before.timeline_completion_submissions,
            "the fence route must not signal a completion timeline"
        );
        assert_eq!(after.in_flight_submissions, 0);
        Ok(())
    }

    #[test]
    fn fence_backed_submission_waits_and_releases_when_dropped() -> Result<()> {
        let device = VulkanDevice::new()?;
        device
            .inner
            .force_fence_completion
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(device.submission_completion_route(), "fence");
        let source = GpuBuffer::from_f32(&device, &[1.25, -2.5, 3.75, 4.5])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let before = device.submission_arena_stats()?;
        {
            let mut commands = ComputeBatch::new(&device)?;
            commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
            let submitted = commands.submit_async()?;
            assert!(
                submitted.timeline_wait().is_none(),
                "the fence-backed route must expose no timeline wait"
            );
            // Drop without wait: the fence path joins the queue and releases
            // the batch and its fence before returning.
        }
        let after = device.submission_arena_stats()?;
        assert!(after.fence_completion_submissions > before.fence_completion_submissions);
        assert_eq!(after.in_flight_submissions, 0);
        assert_eq!(destination.read_f32(4)?, vec![1.25, -2.5, 3.75, 4.5]);
        Ok(())
    }

    #[test]
    fn dropped_deferred_pipeline_batch_keeps_in_flight_slice_owned() -> Result<()> {
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!("skipping deferred drop test: timeline semaphore unavailable");
            return Ok(());
        }
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let intermediate = GpuBuffer::zeros_f32(&device, 1)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = true;
        commands.watchdog_policy.async_pipeline = true;
        commands.watchdog_policy.slice_dispatch_budget = 1;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
        let push_words = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &weight, &intermediate],
            bytemuck::cast_slice(&push_words),
            [1, 1, 1],
        )?;
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1
        );
        // Simulate an error/cancellation path that drops the recording batch
        // after a deferred slice was queued, without its final submit.
        drop(commands);
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1,
            "the dropped batch must not lose ownership of the in-flight slice"
        );
        let pending = device.submission_arena_stats()?;
        assert!(
            pending.in_flight_submissions >= 1,
            "the slice resources stay owned by the device arena"
        );
        // The next genuine host read is a host-consumption boundary: it drains
        // the slice before submitting and the produced value is valid.
        assert_eq!(intermediate.read_f32(1)?[0], 40.0);
        assert!(device
            .inner
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
            .is_empty());
        Ok(())
    }

    #[test]
    fn device_release_drains_pending_deferred_slice() -> Result<()> {
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!("skipping device release test: timeline semaphore unavailable");
            return Ok(());
        }
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let output = GpuBuffer::zeros_f32(&device, 1)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = true;
        commands.watchdog_policy.async_pipeline = true;
        commands.watchdog_policy.slice_dispatch_budget = 1;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
        let push_words = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &weight, &output],
            bytemuck::cast_slice(&push_words),
            [1, 1, 1],
        )?;
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1
        );
        // Release every owner while the deferred slice is still unobserved:
        // DeviceInner::drop waits the device idle before destroying the
        // timeline semaphore and the arena resources.
        let queued = device.memory_accounting()?;
        assert!(
            queued.in_flight_bytes > 0,
            "pending deferred slice must hold in-flight upload accounting"
        );
        let weak_inner = Arc::downgrade(&device.inner);
        drop(commands);
        drop(kernel);
        drop(output);
        drop(weight);
        drop(input);
        drop(device);
        assert!(
            weak_inner.upgrade().is_none(),
            "releasing the last owner must drop DeviceInner after draining the deferred slice"
        );
        Ok(())
    }

    #[test]
    fn diagnostic_presubmit_failure_registers_no_completion_and_releases_resources() -> Result<()> {
        use super::submission_faults::SubmissionFault;
        let device = VulkanDevice::new()?;
        let source = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let before = device.submission_arena_stats()?;
        device
            .inner
            .arm_submission_fault(Some(SubmissionFault::PreSubmit));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let error = commands.submit().expect_err("pre-submit fault must fail");
        assert!(format!("{error:#}").contains("simulated pre-submit"));
        let after = device.submission_arena_stats()?;
        assert_eq!(
            after.timeline_completion_submissions, before.timeline_completion_submissions,
            "pre-submit failure must not register a timeline completion"
        );
        assert_eq!(
            after.fence_completion_submissions, before.fence_completion_submissions,
            "pre-submit failure must not register a fence submission"
        );
        assert_eq!(after.in_flight_submissions, 0);
        assert_eq!(after.in_flight_buffer_allocations, 0);
        assert_eq!(after.in_flight_bound_buffer_allocations, 0);
        // The same device accepts a later valid submission with exact results.
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        commands.submit()?;
        assert_eq!(destination.read_f32(4)?, vec![1.0, 2.0, 3.0, 4.0]);
        Ok(())
    }

    #[test]
    fn diagnostic_queue_submit_failure_skips_driver_and_keeps_resources_owned() -> Result<()> {
        use super::submission_faults::SubmissionFault;
        let device = VulkanDevice::new()?;
        let source = GpuBuffer::from_f32(&device, &[4.0, 3.0, 2.0, 1.0])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let before = device.submission_arena_stats()?;
        device
            .inner
            .arm_submission_fault(Some(SubmissionFault::QueueSubmit));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let error = commands.submit().expect_err("queue-submit fault must fail");
        let text = format!("{error:#}");
        assert!(text.contains("simulated queue-submit"));
        assert!(text.contains("driver call skipped"));
        let after = device.submission_arena_stats()?;
        assert_eq!(
            after.timeline_completion_submissions, before.timeline_completion_submissions
        );
        assert_eq!(
            after.fence_completion_submissions, before.fence_completion_submissions
        );
        assert_eq!(after.in_flight_submissions, 0);
        assert_eq!(after.in_flight_bound_buffer_allocations, 0);
        // A genuine fence-route batch also fails synthetically without leaking.
        device
            .inner
            .force_fence_completion
            .store(true, std::sync::atomic::Ordering::SeqCst);
        device
            .inner
            .arm_submission_fault(Some(SubmissionFault::QueueSubmit));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        assert!(commands.submit().is_err());
        let after_fence = device.submission_arena_stats()?;
        assert_eq!(
            after_fence.fence_completion_submissions, before.fence_completion_submissions,
            "synthetic queue-submit failure must not count as a fence submission"
        );
        assert_eq!(after_fence.in_flight_submissions, 0);
        device
            .inner
            .force_fence_completion
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        commands.submit()?;
        assert_eq!(destination.read_f32(4)?, vec![4.0, 3.0, 2.0, 1.0]);
        Ok(())
    }

    #[test]
    fn diagnostic_post_submit_error_keeps_completion_registered_and_retires_once() -> Result<()> {
        use super::submission_faults::SubmissionFault;
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!("skipping post-submit fault test: timeline semaphore unavailable");
            return Ok(());
        }
        let source = GpuBuffer::from_f32(&device, &[8.0, 7.0, 6.0, 5.0])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let before = device.submission_arena_stats()?;
        device
            .inner
            .arm_submission_fault(Some(SubmissionFault::PostSubmit));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let error = commands
            .submit_async()
            .err()
            .expect("post-submit fault must report an error");
        assert!(format!("{error:#}").contains("simulated post-submit"));
        let mut after = device.submission_arena_stats()?;
        assert_eq!(
            after.timeline_completion_submissions,
            before.timeline_completion_submissions + 1,
            "the queue submission itself must have succeeded"
        );
        assert!(
            after.in_flight_submissions <= before.in_flight_submissions + 1,
            "completion identity must stay registered or retire, never duplicate"
        );
        // The lightweight handle does not join the queue on Drop; the device
        // arena owns the registered completion until the GPU reaches it.
        let started = std::time::Instant::now();
        while after.in_flight_submissions > before.in_flight_submissions
            && started.elapsed() < std::time::Duration::from_secs(10)
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
            after = device.submission_arena_stats()?;
        }
        assert_eq!(after.in_flight_submissions, before.in_flight_submissions);
        assert_eq!(
            after.timeline_reaped_submissions,
            before.timeline_reaped_submissions + 1,
            "owned completion retires exactly once after the error"
        );
        assert_eq!(after.in_flight_bound_buffer_allocations, 0);
        assert_eq!(destination.read_f32(4)?, vec![8.0, 7.0, 6.0, 5.0]);
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        commands.submit()?;
        Ok(())
    }

    #[test]
    fn diagnostic_deferred_wait_failure_retains_registration_until_later_success() -> Result<()> {
        use super::submission_faults::SubmissionFault;
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!("skipping deferred wait fault test: timeline semaphore unavailable");
            return Ok(());
        }
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let output = GpuBuffer::zeros_f32(&device, 1)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = true;
        commands.watchdog_policy.async_pipeline = true;
        commands.watchdog_policy.slice_dispatch_budget = 1;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
        let push_words = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &weight, &output],
            bytemuck::cast_slice(&push_words),
            [1, 1, 1],
        )?;
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1
        );
        device
            .inner
            .arm_submission_fault(Some(SubmissionFault::DeferredWait));
        // A host-consumption boundary drains the deferred slice; the injected
        // wait error leaves the completion point registered.
        let mut host = ComputeBatch::new(&device)?;
        let destination = GpuBuffer::zeros_f32(&device, 1)?;
        host.copy_f32(&output, &destination, 1)?;
        let error = host.submit().expect_err("deferred wait fault must fail");
        assert!(format!("{error:#}").contains("simulated deferred timeline wait"));
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1,
            "failed deferred wait must retain the in-flight registration"
        );
        let pending = device.submission_arena_stats()?;
        // `submission_arena_stats` reaps completed GPU work, so on a fast host
        // the slice may already be complete while its failed wait registration
        // is retained in `deferred_pipeline_submissions` (asserted above). No
        // deferred completion may be reported until a later wait succeeds.
        assert_eq!(pending.deferred_wait_completions, 0);
        let before_drain = pending.deferred_wait_completions;
        assert_eq!(output.read_f32(1)?[0], 40.0);
        let after = device.submission_arena_stats()?;
        assert!(after.deferred_wait_completions > before_drain);
        assert!(device
            .inner
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
            .is_empty());
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32(&input, &output, 1)?;
        commands.submit()?;
        assert_eq!(output.read_f32(1)?[0], 1.0);
        Ok(())
    }

    #[test]
    fn diagnostic_fence_wait_failure_keeps_fence_owned_and_later_wait_retires() -> Result<()> {
        use super::submission_faults::SubmissionFault;
        let device = VulkanDevice::new()?;
        device
            .inner
            .force_fence_completion
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(device.submission_completion_route(), "fence");
        let source = GpuBuffer::from_f32(&device, &[9.0, 8.0, 7.0, 6.0])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let before = device.submission_arena_stats()?;
        device
            .inner
            .arm_submission_fault(Some(SubmissionFault::FenceWait));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let submitted = commands.submit_async()?;
        assert!(submitted.timeline_wait().is_none());
        let error = submitted.wait().expect_err("fence wait fault must fail");
        assert!(format!("{error:#}").contains("simulated fence wait"));
        let after = device.submission_arena_stats()?;
        assert_eq!(
            after.fence_completion_submissions,
            before.fence_completion_submissions + 1
        );
        assert!(
            after.fence_wait_calls >= before.fence_wait_calls + 2,
            "failed wait and owner drop join the fence before destroy"
        );
        assert_eq!(after.in_flight_submissions, 0);
        assert_eq!(
            destination.read_f32(4)?,
            vec![9.0, 8.0, 7.0, 6.0],
            "fence ownership kept the GPU work awaited before retirement"
        );
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        commands.submit()?;
        Ok(())
    }

    #[test]
    fn diagnostic_simulated_device_lost_refuses_further_submissions() -> Result<()> {
        use super::submission_faults::SubmissionFault;
        let device = VulkanDevice::new()?;
        assert!(!device.device_is_lost());
        let source = GpuBuffer::from_f32(&device, &[1.0, 1.0, 1.0, 1.0])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        device
            .inner
            .arm_submission_fault(Some(SubmissionFault::DeviceLost));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let error = commands
            .submit()
            .expect_err("simulated device loss must refuse the submission");
        assert!(format!("{error:#}").contains("simulated terminal device loss"));
        assert!(
            device.device_is_lost(),
            "simulated terminal device state must be recorded as terminal"
        );
        let before = device.submission_arena_stats()?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let terminal = commands
            .submit()
            .expect_err("terminal device must refuse further work");
        assert!(format!("{terminal:#}").contains("terminal lost state"));
        let after = device.submission_arena_stats()?;
        assert_eq!(
            after.timeline_completion_submissions + after.fence_completion_submissions,
            before.timeline_completion_submissions + before.fence_completion_submissions,
            "no work may enter a terminal device"
        );
        assert!(
            device.device_loss_is_simulated() && !device.inner.device_lost.load(std::sync::atomic::Ordering::Acquire),
            "simulation must stay distinct from a genuine driver-reported loss"
        );
        // A simulated loss keeps the live wait-idle teardown path; only a
        // genuine driver loss skips it.
        drop(destination);
        drop(source);
        drop(device);
        Ok(())
    }

    #[test]
    fn timeline_submission_arena_defers_transient_scratch_reuse_until_epoch() -> Result<()> {
        let device = VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!("skipping transient scratch epoch test: timeline semaphore unavailable");
            return Ok(());
        }

        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let scratch = GpuBuffer::transient_f32(&device, 4)?;
        let scratch_buffer = scratch.allocation.buffer;
        let scratch_offset = scratch.allocation.buffer_offset_bytes;
        let scratch_lease = scratch
            .allocation
            .scratch_lease
            .context("transient scratch did not carry a slab lease")?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.upload_f32(&scratch, &[1.0, 2.0, 3.0, 4.0])?;
        commands.copy_f32(&scratch, &destination, 4)?;
        let submitted = commands.submit_async()?;
        let completion = submitted
            .timeline_wait()
            .context("transient scratch submission did not expose a timeline wait")?;

        // Dropping the last logical view retires only its slab range. The
        // persistent VkBuffer remains device-owned while this offset stays
        // unavailable until the submission epoch completes.
        drop(submitted);
        drop(scratch);
        {
            let arena = device
                .inner
                .submission_resource_arena
                .lock()
                .map_err(|_| anyhow!("Vulkan submission-resource arena lock was poisoned"))?;
            assert!(arena
                .in_flight_scratch_leases
                .iter()
                .any(|retirement| retirement.lease.lease_id == scratch_lease.lease_id));
        }

        completion.wait()?;
        let stats = device.submission_arena_stats()?;
        assert_eq!(stats.in_flight_scratch_leases, 0);
        assert!(stats.timeline_reaped_scratch_leases >= 1);
        let reused = GpuBuffer::transient_f32(&device, 4)?;
        assert_eq!(reused.allocation.buffer, scratch_buffer);
        assert_eq!(reused.allocation.buffer_offset_bytes, scratch_offset);
        assert_eq!(destination.read_f32(4)?, vec![1.0, 2.0, 3.0, 4.0]);
        Ok(())
    }

    #[test]
    fn cloned_device_views_synchronize_shared_queue_and_command_pool_host_access() -> Result<()> {
        let device = VulkanDevice::new()?;
        std::thread::scope(|scope| -> Result<()> {
            let handles = (0..2usize)
                .map(|worker| {
                    let device = device.clone();
                    scope.spawn(move || -> Result<()> {
                        for round in 0..3usize {
                            let values = [
                                worker as f32,
                                round as f32,
                                (worker * 10 + round) as f32,
                                -((worker + round) as f32),
                            ];
                            let source = GpuBuffer::from_f32(&device, &values)?;
                            let destination = GpuBuffer::zeros_f32(&device, values.len())?;
                            let mut commands = ComputeBatch::new(&device)?;
                            commands.copy_f32_range(&source, 0, &destination, 0, values.len())?;
                            commands.submit()?;
                            assert_eq!(destination.read_f32(values.len())?, values);
                        }
                        Ok(())
                    })
                })
                .collect::<Vec<_>>();
            for handle in handles {
                handle.join().map_err(|_| {
                    anyhow::anyhow!("concurrent Vulkan submission worker panicked")
                })??;
            }
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn kernel_profile_categories_keep_optimizer_mirror_costs_distinct() {
        assert_eq!(
            kernel_profile_category("adamw_fp16_mirror"),
            "optimizer.adamw-fp16-mirror"
        );
        assert_eq!(
            kernel_profile_category("fp32_to_fp16_packed"),
            "mixed-precision.mirror-pack"
        );
        assert_eq!(
            kernel_profile_category("fp16_packed_to_fp32"),
            "mixed-precision.mirror-unpack"
        );
        assert_eq!(
            kernel_profile_category("cross_entropy_linear_input_grad_streaming_fp16_packed"),
            "loss.lm-projection"
        );
        assert_eq!(
            kernel_profile_category("rwkv_matrix_state_backward_fused_rkv_add3"),
            "rwkv.recurrent"
        );
    }

    #[test]
    fn device_group_transport_candidate_requires_shared_multi_device_group() {
        let primary = external_memory_test_device(0, "device-a", "driver-a", 4);
        let same_group = external_memory_test_device(1, "device-b", "driver-a", 4);
        let different_group = external_memory_test_device(2, "device-c", "driver-a", 5);

        assert!(primary.device_group_transport_candidate_with(&same_group));
        assert!(!primary.device_group_transport_candidate_with(&different_group));
    }

    #[test]
    fn opaque_external_memory_transport_candidate_requires_matching_uuids() {
        let primary = external_memory_test_device(0, "device-a", "driver-a", 4);
        let same_physical = external_memory_test_device(1, "device-a", "driver-a", 5);
        let different_device = external_memory_test_device(2, "device-b", "driver-a", 4);
        let different_driver = external_memory_test_device(3, "device-a", "driver-b", 4);

        assert!(primary.opaque_external_memory_transport_candidate_with(&same_physical));
        assert!(!primary.opaque_external_memory_transport_candidate_with(&different_device));
        assert!(!primary.opaque_external_memory_transport_candidate_with(&different_driver));
    }

    #[test]
    fn opaque_external_transport_requires_gpu_semaphore_sync() {
        let primary = external_memory_test_device(0, "device-a", "driver-a", 4);
        let mut peer = external_memory_test_device(1, "device-a", "driver-a", 5);
        assert!(primary.opaque_external_transport_candidate_with(&peer));

        peer.external_semaphore.opaque_win32_importable = false;
        peer.external_semaphore.opaque_fd_importable = false;
        assert!(primary.opaque_external_memory_transport_candidate_with(&peer));
        assert!(!primary.opaque_external_transport_candidate_with(&peer));
        assert_eq!(
            primary.gradient_transport_plan_with(&peer).direct_candidate,
            None
        );
    }

    #[test]
    fn gradient_transport_plan_keeps_staging_active_until_direct_probe_exists() {
        let primary = external_memory_test_device(0, "device-a", "driver-a", 4);
        let same_group = external_memory_test_device(1, "device-b", "driver-a", 4);
        let same_physical = external_memory_test_device(2, "device-a", "driver-a", 5);
        let unrelated = external_memory_test_device(3, "device-c", "driver-c", 6);

        let device_group = primary.gradient_transport_plan_with(&same_group);
        assert_eq!(
            device_group.active_backend,
            VulkanGradientTransportBackend::HostVisibleStagedV2Pipelined
        );
        assert_eq!(
            device_group.direct_candidate,
            Some(VulkanGradientTransportBackend::DeviceGroup)
        );

        let external = primary.gradient_transport_plan_with(&same_physical);
        assert_eq!(
            external.direct_candidate,
            Some(VulkanGradientTransportBackend::OpaqueExternalMemory)
        );

        let fallback = primary.gradient_transport_plan_with(&unrelated);
        assert_eq!(fallback.direct_candidate, None);
        assert_eq!(
            fallback.active_backend.label(),
            "host-visible-staged-v2-pipelined"
        );
    }

    #[test]
    fn memory_pressure_bucket_is_coarse_bounded_context() {
        let mut budget = VulkanMemoryBudget {
            device_local_budget_bytes: 800,
            ..Default::default()
        };
        assert_eq!(budget.device_local_pressure_bucket(), Some(0));
        budget.device_local_usage_bytes = 200;
        assert_eq!(budget.device_local_pressure_bucket(), Some(2));
        budget.device_local_usage_bytes = 799;
        assert_eq!(budget.device_local_pressure_bucket(), Some(7));
        budget.device_local_usage_bytes = 1_600;
        assert_eq!(budget.device_local_pressure_bucket(), Some(7));
        budget.device_local_budget_bytes = 0;
        assert_eq!(budget.device_local_pressure_bucket(), None);
    }

    #[test]
    fn gpu_job_boundary_policy_defaults_to_amd_and_scopes_the_gen9_port() {
        // AMD is unchanged: every AMD device, Linux only, and the Gen9 switch
        // cannot leak into it.
        assert!(watchdog_submission_slicing_enabled_for(
            AMD_PCI_VENDOR_ID,
            0x164E,
            None,
            true,
            true,
            true,
        ));
        assert!(!watchdog_submission_slicing_enabled_for(
            AMD_PCI_VENDOR_ID,
            0x164E,
            None,
            false,
            true,
            true,
        ));
        // The port's device class: the Gen9/Gen9.5 parts, on the Windows platform
        // whose timer the Gen9 resets were measured against, and nowhere else.
        assert!(watchdog_submission_slicing_enabled_for(
            INTEL_PCI_VENDOR_ID,
            0x1916,
            None,
            false,
            true,
            true,
        ));
        assert!(!watchdog_submission_slicing_enabled_for(
            INTEL_PCI_VENDOR_ID,
            0x1916,
            None,
            true,
            false,
            true,
        ));
        // With the switch off the same class on the same platform keeps the legacy
        // single-submit path, so the term that decides is the switch and not the
        // class, and the switch is on because the boundary it selects is now the
        // length-based one rather than the per-dispatch one.
        assert!(!watchdog_submission_slicing_enabled_for(
            INTEL_PCI_VENDOR_ID,
            0x1916,
            None,
            false,
            true,
            false,
        ));
        assert!(
            GEN9_WATCHDOG_SLICING_DEFAULT,
            "the default must follow the measured boundary, not the withdrawn one"
        );
        // Nothing wider: another Intel generation, and another vendor.
        assert!(!watchdog_submission_slicing_enabled_for(
            INTEL_PCI_VENDOR_ID,
            0x8A52,
            None,
            true,
            true,
            true,
        ));
        assert!(!watchdog_submission_slicing_enabled_for(
            INTEL_PCI_VENDOR_ID,
            0x56A0,
            None,
            true,
            true,
            true,
        ));
        assert!(!watchdog_submission_slicing_enabled_for(
            0x10de, 0x1C82, None, true, true, true
        ));
    }

    #[test]
    fn gpu_job_boundary_policy_honors_explicit_override() {
        assert!(watchdog_submission_slicing_enabled_for(
            0x10de,
            0x1C82,
            Some(std::ffi::OsStr::new("1")),
            false,
            false,
            false,
        ));
        assert!(!watchdog_submission_slicing_enabled_for(
            AMD_PCI_VENDOR_ID,
            0x164E,
            Some(std::ffi::OsStr::new("0")),
            true,
            true,
            true,
        ));
        // The override is what reaches the ported Gen9 slice point while its
        // default stays off, so it has to beat both terms.
        assert!(watchdog_submission_slicing_enabled_for(
            INTEL_PCI_VENDOR_ID,
            0x1916,
            Some(std::ffi::OsStr::new("1")),
            false,
            true,
            false,
        ));
        assert!(!watchdog_submission_slicing_enabled_for(
            INTEL_PCI_VENDOR_ID,
            0x1916,
            Some(std::ffi::OsStr::new("disabled")),
            true,
            true,
            true,
        ));
    }

    #[test]
    fn watchdog_slice_budget_is_per_dispatch_on_amd_and_length_based_on_gen9() {
        // AMD keeps the per-dispatch granularity its scheduler timeout wants, and
        // every other vendor keeps it too.
        assert_eq!(
            watchdog_slice_dispatch_budget_for(AMD_PCI_VENDOR_ID, 0x164E, None),
            1
        );
        assert_eq!(watchdog_slice_dispatch_budget_for(0x10de, 0x1C82, None), 1);
        assert_eq!(
            watchdog_slice_dispatch_budget_for(INTEL_PCI_VENDOR_ID, 0x8A52, None),
            1
        );
        assert_eq!(
            watchdog_slice_dispatch_budget_for(INTEL_PCI_VENDOR_ID, 0x56A0, None),
            1
        );
        // Only the ported class retires on accumulated length.
        assert_eq!(
            watchdog_slice_dispatch_budget_for(INTEL_PCI_VENDOR_ID, 0x1916, None),
            GEN9_WATCHDOG_SLICE_DISPATCHES
        );
        assert!(
            GEN9_WATCHDOG_SLICE_DISPATCHES > 1,
            "a length-based slice point that retires every dispatch is the AMD one"
        );
        // The override reaches every device, and an unusable value falls back to
        // the device's own policy instead of quietly removing the bound.
        assert_eq!(
            watchdog_slice_dispatch_budget_for(
                AMD_PCI_VENDOR_ID,
                0x164E,
                Some(std::ffi::OsStr::new("4")),
            ),
            4
        );
        assert_eq!(
            watchdog_slice_dispatch_budget_for(
                INTEL_PCI_VENDOR_ID,
                0x1916,
                Some(std::ffi::OsStr::new("1")),
            ),
            1
        );
        for unusable in ["0", "nope", "-3", ""] {
            assert_eq!(
                watchdog_slice_dispatch_budget_for(
                    INTEL_PCI_VENDOR_ID,
                    0x1916,
                    Some(std::ffi::OsStr::new(unusable)),
                ),
                GEN9_WATCHDOG_SLICE_DISPATCHES,
                "{unusable:?} must fall back to the policy"
            );
        }
    }

    #[test]
    fn watchdog_policy_platform_defaults_and_boundaries_are_explicit() {
        let overrides = WatchdogPolicyOverrides::default();
        let android = WatchdogSubmissionPolicy::resolve(
            WatchdogPlatform::Android,
            0x5143,
            0xffff,
            0,
            &overrides,
        );
        assert_eq!(
            android,
            WatchdogSubmissionPolicy {
                slicing_requested: true,
                async_pipeline: true,
                slice_dispatch_budget: 1024,
                slice_budget_window: None,
                phase_coalesce_dispatches: 0,
            },
            "Android keeps the 1024-dispatch watchdog limit and deferred waits, with phase coalescing off"
        );
        assert!(
            android.phase_boundary_due(1),
            "a zero coalescing bound retires every optional phase boundary"
        );
        let desktop = WatchdogSubmissionPolicy::resolve(
            WatchdogPlatform::Desktop,
            0x1002,
            0x164E,
            0,
            &overrides,
        );
        assert_eq!(desktop.slice_dispatch_budget, 1);
        assert!(!desktop.async_pipeline);
        assert_eq!(desktop.phase_coalesce_dispatches, 0);
        assert_eq!(desktop.slicing_requested, AMD_WATCHDOG_PLATFORM);
        assert_eq!(desktop.slice_budget_window, None);

        let experimental = WatchdogPolicyOverrides {
            phase_coalesce_dispatches: Some(std::ffi::OsString::from("128")),
            ..WatchdogPolicyOverrides::default()
        };
        let coalesced = WatchdogSubmissionPolicy::resolve(
            WatchdogPlatform::Android,
            0x5143,
            0xffff,
            0,
            &experimental,
        );
        assert_eq!(coalesced.phase_coalesce_dispatches, 128);
        assert!(!coalesced.phase_boundary_due(1));
        assert!(!coalesced.phase_boundary_due(127));
        assert!(coalesced.phase_boundary_due(128));
        assert_eq!(coalesced.slice_dispatch_budget, 1024);

        let invalid = WatchdogPolicyOverrides {
            phase_coalesce_dispatches: Some(std::ffi::OsString::from("nope")),
            ..WatchdogPolicyOverrides::default()
        };
        assert_eq!(
            WatchdogSubmissionPolicy::resolve(
                WatchdogPlatform::Android,
                0x5143,
                0xffff,
                0,
                &invalid,
            )
            .phase_coalesce_dispatches,
            0,
            "an unusable coalesce override falls back to the platform default"
        );

        let diagnostic = WatchdogPolicyOverrides {
            submissions: Some(std::ffi::OsString::from("0")),
            slice_dispatch_budget: Some(std::ffi::OsString::from("64")),
            async_pipeline: Some(std::ffi::OsString::from("0")),
            phase_coalesce_dispatches: Some(std::ffi::OsString::from("5")),
        };
        let overridden = WatchdogSubmissionPolicy::resolve(
            WatchdogPlatform::Android,
            0x5143,
            0xffff,
            0,
            &diagnostic,
        );
        assert!(!overridden.slicing_requested);
        assert_eq!(overridden.slice_dispatch_budget, 64);
        assert_eq!(overridden.slice_budget_window, None);
        assert!(!overridden.async_pipeline);
        assert_eq!(overridden.phase_coalesce_dispatches, 5);

    }

    #[test]
    fn watchdog_coalescing_defers_only_optional_phase_boundaries() -> Result<()> {
        let device = VulkanDevice::new()?;
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let output = GpuBuffer::zeros_f32(&device, 4)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let push_words = [1u32, 4, 1, 0];
        let record = |commands: &mut ComputeBatch| {
            kernel.record_dispatch(
                commands,
                &[&input, &weight, &output],
                bytemuck::cast_slice(&push_words),
                [1, 1, 1],
            )
        };
        let mut commands = ComputeBatch::new(&device)?;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
        commands.watchdog_submission_slicing = true;
        commands.watchdog_policy.async_pipeline = false;
        commands.watchdog_policy.slice_budget_window = None;
        commands.watchdog_policy.slice_dispatch_budget = 16;
        commands.watchdog_policy.phase_coalesce_dispatches = 3;

        record(&mut commands)?;
        commands.optional_phase_checkpoint()?;
        assert_eq!(
            commands.dispatches_since_submission, 1,
            "coalescing defers an optional phase flush below the bound"
        );
        assert_eq!(commands.dispatch_count, 1);

        commands.watchdog_policy.slice_dispatch_budget = 1;
        commands.watchdog_checkpoint()?;
        assert_eq!(
            commands.dispatches_since_submission, 0,
            "the ordinary watchdog budget retires even below the coalescing bound"
        );
        assert_eq!(commands.dispatch_count, 1, "counts survive the retirement");
        commands.watchdog_policy.slice_dispatch_budget = 16;

        for _ in 0..3 {
            record(&mut commands)?;
        }
        assert_eq!(commands.dispatches_since_submission, 3);
        commands.optional_phase_checkpoint()?;
        assert_eq!(
            commands.dispatches_since_submission, 0,
            "the optional phase flush retires at the coalescing bound"
        );
        assert_eq!(commands.dispatch_count, 4);

        commands.watchdog_policy.slice_dispatch_budget = 2;
        record(&mut commands)?;
        assert_eq!(commands.dispatches_since_submission, 1);
        record(&mut commands)?;
        assert_eq!(
            commands.dispatches_since_submission, 0,
            "the watchdog budget retires regardless of the coalescing bound"
        );
        assert_eq!(commands.dispatch_count, 6);
        commands.submit()?;
        assert_eq!(output.read_f32(1)?, vec![40.0]);
        Ok(())
    }

    #[test]
    fn watchdog_slice_budget_retires_on_accumulated_length() -> Result<()> {
        // The budget is a real gate, not a comment: below it a stream stays in one
        // submission, at it the submission is retired, and the replacement batch
        // keeps both the policy and its granularity. A forced checkpoint ignores
        // the budget, which is what the per-layer phase boundaries ask for.
        let device = VulkanDevice::new()?;
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let output = GpuBuffer::zeros_f32(&device, 4)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = true;
        // A budget the caller fixed -- the same thing an explicit
        // HIERARCHOS_VULKAN_WATCHDOG_SLICE_DISPATCHES produces -- is not a seed
        // for the measured bound, so this test pins it the way the constructor
        // does when that override is set.
        commands.watchdog_policy.slice_budget_window = None;
        commands.watchdog_policy.slice_dispatch_budget = 4;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
        let push_words = [1u32, 4, 1, 0];
        let record = |commands: &mut ComputeBatch| {
            kernel.record_dispatch(
                commands,
                &[&input, &weight, &output],
                bytemuck::cast_slice(&push_words),
                [1, 1, 1],
            )
        };
        for recorded in 1..=3u32 {
            record(&mut commands)?;
            assert_eq!(
                commands.dispatch_count, recorded as usize,
                "below the budget the stream stays batched"
            );
        }
        record(&mut commands)?;
        assert_eq!(
            commands.dispatches_since_submission, 0,
            "the budget's dispatch retires the submission"
        );
        assert_eq!(
            commands.dispatch_count, 4,
            "and the structural count still reports the whole recorded stream"
        );
        assert!(
            commands.watchdog_submission_slicing,
            "the replacement batch keeps the policy"
        );
        assert_eq!(commands.watchdog_policy.slice_dispatch_budget, 4);
        record(&mut commands)?;
        commands.optional_phase_checkpoint()?;
        assert_eq!(
            commands.dispatches_since_submission, 0,
            "a phase boundary retires without waiting for the budget"
        );
        assert_eq!(commands.dispatch_count, 5, "carried, not reset");
        commands.submit()?;
        let values = output.read_f32(4)?;
        assert!(values.iter().all(|value| value.is_finite()));
        Ok(())
    }

    #[test]
    fn profile_attribution_counts_each_watchdog_slice_once() -> anyhow::Result<()> {
        let _serial = crate::profile::TEST_SERIAL
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let device = VulkanDevice::new()?;
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let output = GpuBuffer::zeros_f32(&device, 4)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let push_words = [1u32, 4, 1, 0];
        let session = crate::profile::ProfileSession::start();
        let recorded;
        {
            let _phase = crate::profile::PhaseGuard::enter("profile_test.sliced");
            let _op = crate::profile::OpGuard::enter("compute");
            let mut commands = ComputeBatch::new(&device)?;
            commands.watchdog_submission_slicing = true;
            commands.watchdog_policy.slice_budget_window = None;
            commands.watchdog_policy.slice_dispatch_budget = 4;
            for _ in 0..9 {
                kernel.record_dispatch(
                    &mut commands,
                    &[&input, &weight, &output],
                    bytemuck::cast_slice(&push_words),
                    [1, 1, 1],
                )?;
            }
            recorded = commands.dispatch_count;
            commands.submit()?;
        }
        let snapshot = session.finish();
        assert_eq!(recorded, 9);
        assert_eq!(snapshot["schema"], "hierarchos-training-attribution-v2");
        // Three slices (4 + 4 + 1 dispatches): each submission reports only the
        // dispatches since the previous retirement. The cumulative
        // double-counting bug reported 4 + 8 + 9 = 21. The first two slices
        // retire inside the watchdog, the last one through the explicit submit.
        let phase = &snapshot["phases"]["profile_test.sliced"];
        assert_eq!(phase["submissionCount"], 3);
        assert_eq!(phase["submissionDispatches"], 9);
        assert_eq!(phase["recordedDispatches"], 9);
        assert_eq!(phase["ops"]["compute"]["recordedDispatches"], 9);
        assert_eq!(phase["ops"]["compute"]["submissionDispatches"], 9);
        assert_eq!(phase["ops"]["compute"]["submissionsContaining"], 3);
        let submissions = &snapshot["submissions"];
        assert_eq!(submissions["unique"], 3);
        assert_eq!(submissions["lastId"], 3);
        assert_eq!(submissions["mixed"], 0);
        assert_eq!(submissions["singleOp"], 3);
        assert_eq!(submissions["dispatches"], 9);
        let op = &snapshot["ops"]["compute"];
        assert_eq!(op["recordedDispatches"], 9);
        assert_eq!(op["submissionDispatches"], 9);
        assert_eq!(op["submissionsContaining"], 3);
        assert_eq!(op["firstSubmissionId"], 1);
        assert_eq!(op["lastSubmissionId"], 3);
        assert_eq!(op["mixedSubmissionsContaining"], 0);
        assert!(op["singleOpSubmissionWaitMs"].as_f64().unwrap() >= 0.0);
        // Timestamp collection is off by default: per-op GPU totals are null
        // with an explicit reason, never zero execution time.
        assert_eq!(snapshot["gpuTiming"]["operationTimings"], "unavailable");
        assert_eq!(snapshot["gpuTiming"]["reason"], "not_collected");
        assert!(op["gpuMs"].is_null());
        assert!(!crate::profile::is_enabled());

        // A later non-profiled job leaves collection disabled, and a new
        // profiled job starts from clean counters.
        let mut after = ComputeBatch::new(&device)?;
        kernel.record_dispatch(
            &mut after,
            &[&input, &weight, &output],
            bytemuck::cast_slice(&push_words),
            [1, 1, 1],
        )?;
        after.submit()?;
        assert!(crate::profile::snapshot_json().is_null());
        let session = crate::profile::ProfileSession::start();
        let fresh = session.finish();
        assert!(fresh["phases"].get("profile_test.sliced").is_none());
        Ok(())
    }

    #[test]
    fn watchdog_slice_budget_is_a_measured_bound_inside_a_measured_window() {
        // The Gen9 budget is derived from what a retirement actually cost rather
        // than chosen for one fixture: a submission that was cheap for its length
        // widens it, a slow one cannot tighten it below the shipped count, and
        // neither can leave the window. Devices outside the ported class have no
        // window at all, so their budget cannot drift away from their policy.
        let window = watchdog_slice_budget_window_for(INTEL_PCI_VENDOR_ID, 0x1916);
        assert_eq!(
            window,
            Some((
                GEN9_WATCHDOG_SLICE_DISPATCHES,
                GEN9_WATCHDOG_SLICE_DISPATCHES_CEILING
            ))
        );
        assert!(watchdog_slice_budget_window_for(AMD_PCI_VENDOR_ID, 0x164E).is_none());
        assert!(watchdog_slice_budget_window_for(INTEL_PCI_VENDOR_ID, 0x8A52).is_none());
        assert!(watchdog_slice_budget_window_for(0x10de, 0x1C82).is_none());

        let target = GEN9_WATCHDOG_SLICE_MICROS;
        // 1024 dispatches in 30 ms is 8533 at the target, past the ceiling, so the
        // window is what answers -- the bound is a time bound, not an extrapolation
        // without a limit.
        assert_eq!(
            watchdog_slice_budget_after_retirement(1024, 1024, 30_000, target, window),
            GEN9_WATCHDOG_SLICE_DISPATCHES_CEILING
        );
        // The same 1024 dispatches in 200 ms is 2048 at the target: inside the
        // window and above the floor, which is the case the port pays for.
        assert_eq!(
            watchdog_slice_budget_after_retirement(1024, 1024, 200_000, target, window),
            2048
        );
        // A retirement too slow for the target cannot tighten the shipped count,
        // and neither can one that is slower than a budget already wider than it:
        // a sample widens or it is ignored, which is what keeps a cold first
        // slice from pinning a whole run at its own warmup granularity.
        assert_eq!(
            watchdog_slice_budget_after_retirement(1024, 1024, 2_000_000, target, window),
            GEN9_WATCHDOG_SLICE_DISPATCHES
        );
        assert_eq!(
            watchdog_slice_budget_after_retirement(4000, 1024, 2_000_000, target, window),
            4000
        );
        // No measurement, no movement: an empty retirement or an unmeasurable
        // clock leaves the bound alone instead of extrapolating from nothing.
        for (dispatches, elapsed_micros) in [(0usize, 30_000u64), (1024, 0)] {
            assert_eq!(
                watchdog_slice_budget_after_retirement(
                    1024,
                    dispatches,
                    elapsed_micros,
                    target,
                    window
                ),
                GEN9_WATCHDOG_SLICE_DISPATCHES
            );
        }
        // No window is a device whose budget is a policy constant: the sample is
        // ignored outright, which is what keeps AMD at one dispatch per
        // submission even though its dispatches are cheap enough to extrapolate.
        assert_eq!(
            watchdog_slice_budget_after_retirement(1, 1024, 30_000, target, None),
            1
        );
    }

    #[test]
    fn watchdog_slice_budget_follows_the_measured_retirement_on_this_adapter() -> Result<()> {
        // The measurement is only a port if a real retirement moves the budget on
        // the adapter that is present. On the ported class a retirement that was
        // cheap for its length must leave the shipped floor behind and stay inside
        // the window; a pinned budget must survive the same retirement untouched.
        let device = VulkanDevice::new()?;
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let output = GpuBuffer::zeros_f32(&device, 4)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let push_words = [1u32, 4, 1, 0];
        let record = |commands: &mut ComputeBatch| {
            kernel.record_dispatch(
                commands,
                &[&input, &weight, &output],
                bytemuck::cast_slice(&push_words),
                [1, 1, 1],
            )
        };
        let window = watchdog_slice_budget_window_for(device.vendor_id(), device.device_id());
        assert_eq!(
            window.is_some(),
            is_intel_gen9_pci_id(device.vendor_id(), device.device_id()),
            "the window belongs to exactly the class the ported policy covers"
        );

        let mut pinned = ComputeBatch::new(&device)?;
        pinned.watchdog_submission_slicing = true;
        pinned.watchdog_policy.slice_budget_window = None;
        pinned.watchdog_policy.slice_dispatch_budget = 8;
        for _ in 0..8 {
            record(&mut pinned)?;
        }
        assert_eq!(
            pinned.dispatches_since_submission, 0,
            "a pinned budget still retires the submission"
        );
        assert_eq!(
            pinned.watchdog_policy.slice_dispatch_budget, 8,
            "a pinned budget is not a seed for a measurement"
        );
        pinned.submit()?;

        let Some((floor, ceiling)) = window else {
            // The other arms are the shipped policy's, and this adapter is not the
            // class that ports it. The pinned arm above is device-independent.
            return Ok(());
        };
        let mut measured = ComputeBatch::new(&device)?;
        measured.watchdog_submission_slicing = true;
        measured.watchdog_policy.slice_dispatch_budget = floor;
        // The floor is 1024 of these dispatches -- far cheaper than the 250 ms
        // target -- so the retirement has to widen the bound, and the window's
        // ceiling is what caps it.
        for _ in 0..floor {
            record(&mut measured)?;
        }
        assert_eq!(
            measured.dispatches_since_submission, 0,
            "the measured budget retires the submission at the floor"
        );
        assert!(
            measured.watchdog_policy.slice_dispatch_budget > floor,
            "a retirement this cheap for its length must widen the {floor}-dispatch floor, not pin it"
        );
        assert!(
            measured.watchdog_policy.slice_dispatch_budget <= ceiling,
            "the window is the ceiling, and {} exceeds it",
            measured.watchdog_policy.slice_dispatch_budget
        );
        // The bound is published for the batches that follow, which is what keeps
        // every step of a run from re-learning it at the floor.
        let hint = device
            .inner
            .watchdog_slice_dispatch_budget_hint
            .load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            hint, measured.watchdog_policy.slice_dispatch_budget,
            "the calibrated bound is what this device has measured"
        );
        let next_batch = ComputeBatch::new(&device)?;
        assert_eq!(
            next_batch.watchdog_policy.slice_dispatch_budget, hint,
            "a later batch starts from the device's measurement, not from the floor"
        );
        assert_eq!(
            next_batch.watchdog_policy.slice_budget_window, window,
            "and its window is the same class's"
        );
        measured.submit()?;
        Ok(())
    }

    #[test]
    fn watchdog_slicing_is_wired_into_the_training_path_on_this_adapter() {
        // A policy is only a port if the shipped batch constructors act on it.
        // `new_with_persistent_upload_arena` is the constructor the training
        // graph builds its phases with, so it must come out of construction with
        // slicing enabled exactly when the pure policy says so on the adapter
        // that is actually present -- which is the assertion that cannot pass
        // vacuously on a machine whose device class the policy does not cover.
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let expected = watchdog_submission_slicing_enabled_for(
            device.vendor_id(),
            device.device_id(),
            std::env::var_os(WATCHDOG_SUBMISSIONS_ENV).as_deref(),
            AMD_WATCHDOG_PLATFORM,
            INTEL_WATCHDOG_PLATFORM,
            GEN9_WATCHDOG_SLICING_DEFAULT,
        );
        let plain = ComputeBatch::new(&device).expect("compute batch");
        assert_eq!(plain.watchdog_policy.slicing_requested, expected);
        assert_eq!(
            plain.watchdog_policy.slice_dispatch_budget,
            watchdog_slice_dispatch_budget_for(
                device.vendor_id(),
                device.device_id(),
                std::env::var_os(WATCHDOG_SLICE_DISPATCHES_ENV).as_deref(),
            ),
            "the slice granularity must follow the same device class as the policy"
        );
        assert!(
            !plain.watchdog_submission_slicing,
            "the plain constructor must not slice a caller's stream unasked"
        );
        let arena = PersistentUploadArena::new();
        let training =
            ComputeBatch::new_with_persistent_upload_arena(&device, std::sync::Arc::clone(&arena))
                .expect("persistent-arena batch");
        assert_eq!(
            training.watchdog_submission_slicing,
            expected,
            "the training-path constructor and the pure policy disagree on {:?}",
            device.name(),
        );
        // Agreeing on `false` would prove nothing, so where the adapter really is
        // the ported part class, assert both directions of the slice point: the
        // unforced recommendation follows the shipped switch, and the override
        // reaches it. Without this the constructor wiring could pass vacuously on
        // a machine whose class the policy does not cover.
        if is_intel_gen9_pci_id(device.vendor_id(), device.device_id())
            && std::env::var_os(WATCHDOG_SUBMISSIONS_ENV).is_none()
        {
            assert!(
                INTEL_WATCHDOG_PLATFORM,
                "the Gen9 port is scoped to the platform its resets were measured on"
            );
            assert_eq!(expected, GEN9_WATCHDOG_SLICING_DEFAULT);
            assert!(
                watchdog_submission_slicing_enabled_for(
                    device.vendor_id(),
                    device.device_id(),
                    Some(std::ffi::OsStr::new("1")),
                    AMD_WATCHDOG_PLATFORM,
                    INTEL_WATCHDOG_PLATFORM,
                    GEN9_WATCHDOG_SLICING_DEFAULT,
                ),
                "the ported slice point must be reachable on the part it was ported to"
            );
        }
        // The key-range split's per-block loop calls `submit_and_restart` between
        // blocks, and with this policy live each block's single dispatch is
        // already retired by the checkpoint in `record_dispatch`, so that call
        // submits an empty command stream. Submitting both emptied batches here
        // keeps that path honest instead of discovering it on a training run.
        plain
            .submit()
            .expect("submitting a batch with no dispatches");
        training
            .submit()
            .expect("submitting the training batch with no dispatches");
    }

    #[test]
    fn pooled_range_allocation_respects_alignment_and_preserves_slack() {
        let mut free_ranges = vec![MemoryRange {
            offset: 3,
            size: 64,
        }];

        let offset = take_aligned_range(&mut free_ranges, 8, 16);

        assert_eq!(offset, Some(16));
        assert_eq!(
            free_ranges,
            vec![
                MemoryRange {
                    offset: 3,
                    size: 13,
                },
                MemoryRange {
                    offset: 24,
                    size: 43,
                },
            ]
        );
    }

    #[test]
    fn pooled_range_free_coalesces_adjacent_and_overlapping_ranges() {
        let mut free_ranges = vec![
            MemoryRange {
                offset: 0,
                size: 16,
            },
            MemoryRange {
                offset: 32,
                size: 16,
            },
        ];

        insert_free_range(
            &mut free_ranges,
            MemoryRange {
                offset: 16,
                size: 20,
            },
        );

        assert_eq!(
            free_ranges,
            vec![MemoryRange {
                offset: 0,
                size: 48,
            }]
        );
    }

    #[test]
    fn memory_accounting_separates_logical_pool_reuse_and_trim() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let baseline = device.memory_stats()?;
        assert_eq!(baseline.in_flight_bytes, 0);
        assert_eq!(baseline.pending_retirement_bytes, 0);
        assert_eq!(baseline.reusable_pool_bytes, 0);
        assert_eq!(
            baseline.committed_allocation_bytes,
            baseline.reserved_bytes + baseline.dedicated_allocation_bytes
        );
        assert_eq!(baseline.reserved_capacity_bytes, baseline.reserved_bytes);

        // Fresh allocation moves both logical and committed accounting.
        let fresh = super::GpuBuffer::new(&device, 256)?;
        let with_fresh = device.memory_accounting()?;
        assert_eq!(
            with_fresh.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes + 256
        );
        assert!(
            with_fresh.peak_logical_live_buffer_bytes >= with_fresh.logical_live_buffer_bytes
        );
        assert!(with_fresh.committed_allocation_bytes >= baseline.committed_allocation_bytes);
        assert!(
            with_fresh.peak_committed_allocation_bytes >= with_fresh.committed_allocation_bytes
        );
        drop(fresh);
        let after_fresh = device.memory_stats()?;
        assert_eq!(
            after_fresh.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );

        // Reusable-pool retention is not a logical leak, and reuse does not
        // grow physical allocation.
        let first = super::GpuBuffer::new_recyclable_host_visible(&device, 64)?;
        assert_eq!(
            device.memory_accounting()?.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes + 64
        );
        drop(first);
        let pooled = device.memory_accounting()?;
        assert_eq!(
            pooled.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );
        assert_eq!(pooled.reusable_pool_bytes, 64);
        assert!(pooled.live_buffer_bytes >= baseline.live_buffer_bytes + 64);
        let before_reuse = device.submission_arena_stats()?;
        let second = super::GpuBuffer::new_recyclable_host_visible(&device, 32)?;
        let reused = device.memory_accounting()?;
        let after_reuse = device.submission_arena_stats()?;
        assert_eq!(
            after_reuse.buffer_allocation_reused,
            before_reuse.buffer_allocation_reused + 1
        );
        assert_eq!(reused.reusable_pool_bytes, 0);
        assert_eq!(
            reused.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes + 64
        );
        assert_eq!(
            reused.committed_allocation_bytes,
            pooled.committed_allocation_bytes
        );
        drop(second);
        assert_eq!(device.memory_accounting()?.reusable_pool_bytes, 64);
        let trimmed = device.trim_reusable_buffer_pool();
        assert_eq!(trimmed, 1);
        let after_trim = device.memory_stats()?;
        assert_eq!(after_trim.reusable_pool_bytes, 0);
        assert_eq!(
            after_trim.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );
        assert_eq!(after_trim.live_buffer_bytes, baseline.live_buffer_bytes);
        Ok(())
    }

    #[test]
    fn memory_accounting_tracks_pending_retirement_and_reap() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!(
                "skipping memory accounting pending-retirement test: timeline semaphore unavailable"
            );
            return Ok(());
        }
        let input = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let weight = GpuBuffer::from_f32(&device, &[2.0, 3.0, 4.0, 5.0])?;
        let _ = device.trim_reusable_buffer_pool();
        let with_inputs = device.memory_stats()?;
        assert_eq!(with_inputs.reusable_pool_bytes, 0);
        let logical_with_inputs = with_inputs.logical_live_buffer_bytes;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let output = GpuBuffer::new_recyclable_host_visible(&device, 4)?;
        let mut commands = ComputeBatch::new(&device)?;
        let push = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &weight, &output],
            bytemuck::cast_slice(&push),
            [1, 1, 1],
        )?;
        let submitted = commands.submit_async()?;
        let completion = submitted
            .timeline_wait()
            .context("timeline submission did not expose a detached completion wait")?;
        drop(submitted);
        drop(output);
        let pending = device.memory_accounting()?;
        assert_eq!(pending.logical_live_buffer_bytes, logical_with_inputs);
        assert_eq!(pending.pending_retirement_bytes, 4);
        assert_eq!(pending.in_flight_bytes, pending.pending_retirement_bytes);
        assert_eq!(pending.reusable_pool_bytes, 0);
        assert!(pending.completed_unreaped_bytes <= pending.pending_retirement_bytes);
        // A satisfied wait is still owned by the arena until a reap: the
        // passive snapshot reports it as completed-but-unreaped, leaves the
        // retirement queued and moves nothing into the reusable pool. Drop the
        // detached completion handle without waiting through it, poll the
        // passive snapshot until the GPU timeline advances, and keep every
        // observed snapshot side-effect free (no wait, reap or trim calls).
        drop(completion);
        let mut satisfied = device.memory_accounting()?;
        for _ in 0..3000 {
            if satisfied.completed_unreaped_bytes == 4 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            satisfied = device.memory_accounting()?;
        }
        assert_eq!(satisfied.pending_retirement_bytes, 4);
        assert_eq!(satisfied.in_flight_bytes, 4);
        assert_eq!(satisfied.completed_unreaped_bytes, 4);
        assert_eq!(satisfied.reusable_pool_bytes, 0);
        assert_eq!(satisfied.logical_live_buffer_bytes, logical_with_inputs);
        // The passive snapshots above never reaped the completed retirement;
        // a second passive snapshot still sees it in flight.
        let still_queued = device.memory_accounting()?;
        assert_eq!(still_queued.pending_retirement_bytes, 4);
        assert_eq!(still_queued.completed_unreaped_bytes, 4);
        assert_eq!(still_queued.reusable_pool_bytes, 0);
        // memory_stats() reaps completed retirements before reporting.
        let reaped = device.memory_stats()?;
        assert_eq!(reaped.pending_retirement_bytes, 0);
        assert_eq!(reaped.in_flight_bytes, 0);
        assert_eq!(reaped.completed_unreaped_bytes, 0);
        assert_eq!(reaped.reusable_pool_bytes, 4);
        assert_eq!(reaped.logical_live_buffer_bytes, logical_with_inputs);
        let _ = device.trim_reusable_buffer_pool();
        drop((input, weight));
        let final_stats = device.memory_stats()?;
        assert_eq!(final_stats.logical_live_buffer_bytes, 0);
        assert_eq!(final_stats.reusable_pool_bytes, 0);
        assert_eq!(final_stats.in_flight_bytes, 0);
        Ok(())
    }

    #[test]
    fn memory_accounting_tracks_failed_submission_fence_and_reconstruction(
    ) -> anyhow::Result<()> {
        use std::sync::atomic::Ordering;
        let device = super::VulkanDevice::new()?;
        let baseline = device.memory_stats()?;
        assert_eq!(baseline.logical_live_buffer_bytes, 0);

        // A failed submission registers no in-flight accounting and its
        // buffers still release logically when dropped.
        let source = GpuBuffer::from_f32(&device, &[1.0, 2.0, 3.0, 4.0])?;
        let destination = GpuBuffer::new_recyclable_host_visible(&device, 16)?;
        let _ = device.trim_reusable_buffer_pool();
        let live = device.memory_accounting()?;
        let logical_with_buffers = live.logical_live_buffer_bytes;
        device
            .inner
            .arm_submission_fault(Some(super::submission_faults::SubmissionFault::PreSubmit));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        assert!(commands.submit().is_err());
        let failed = device.memory_accounting()?;
        assert_eq!(failed.in_flight_bytes, 0);
        assert_eq!(failed.pending_retirement_bytes, 0);
        assert_eq!(failed.logical_live_buffer_bytes, logical_with_buffers);
        drop((source, destination));
        let released = device.memory_stats()?;
        assert_eq!(released.logical_live_buffer_bytes, 0);
        assert_eq!(released.reusable_pool_bytes, 16);
        let _ = device.trim_reusable_buffer_pool();

        // Fence-backed completion joins synchronously: no in-flight or
        // pending retirement survives the call.
        device
            .inner
            .force_fence_completion
            .store(true, Ordering::SeqCst);
        assert_eq!(device.submission_completion_route(), "fence");
        let before = device.submission_arena_stats()?;
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::from_f32(&device, &[2.0, 3.0, 4.0, 5.0])?;
        let output = GpuBuffer::new_recyclable_host_visible(&device, 4)?;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        let push = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &weight, &output],
            bytemuck::cast_slice(&push),
            [1, 1, 1],
        )?;
        commands.submit()?;
        let after = device.submission_arena_stats()?;
        assert!(after.fence_completion_submissions > before.fence_completion_submissions);
        assert_eq!(after.in_flight_submissions, 0);
        assert_eq!(after.in_flight_buffer_allocations, 0);
        let fence_accounting = device.memory_accounting()?;
        assert_eq!(fence_accounting.in_flight_bytes, 0);
        assert_eq!(fence_accounting.pending_retirement_bytes, 0);
        assert!(fence_accounting.logical_live_buffer_bytes >= 4);
        device
            .inner
            .force_fence_completion
            .store(false, Ordering::SeqCst);
        drop((input, weight, output));
        let _ = device.trim_reusable_buffer_pool();
        let settled = device.memory_stats()?;
        assert_eq!(settled.logical_live_buffer_bytes, 0);
        assert_eq!(settled.in_flight_bytes, 0);
        assert_eq!(settled.reserved_capacity_bytes, settled.reserved_bytes);
        assert_eq!(
            settled.committed_allocation_bytes,
            settled.reserved_bytes + settled.dedicated_allocation_bytes
        );
        assert!(settled.peak_logical_live_buffer_bytes >= logical_with_buffers);
        assert!(
            settled.peak_committed_allocation_bytes >= settled.committed_allocation_bytes
        );
        drop(device);
        // Device reconstruction starts from clean accounting.
        let rebuilt = super::VulkanDevice::new()?;
        let fresh = rebuilt.memory_stats()?;
        assert_eq!(fresh.logical_live_buffer_bytes, 0);
        assert_eq!(fresh.reusable_pool_bytes, 0);
        assert_eq!(fresh.in_flight_bytes, 0);
        assert_eq!(fresh.pending_retirement_bytes, 0);
        assert_eq!(fresh.completed_unreaped_bytes, 0);
        assert_eq!(
            fresh.committed_allocation_bytes,
            fresh.reserved_bytes + fresh.dedicated_allocation_bytes
        );
        Ok(())
    }

    #[test]
    fn memory_accounting_tracks_dedicated_allocation() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        if !device.inner.opaque_external_transport_enabled {
            eprintln!(
                "skipping dedicated-allocation accounting test: opaque external transport is unavailable"
            );
            return Ok(());
        }
        let baseline = device.memory_stats()?;
        let payload = [1.0f32, -2.0, 3.5, 4.25];
        let dedicated = super::create_exportable_opaque_external_f32_buffer(&device, payload.len())?;
        assert!(
            dedicated.allocation.dedicated_memory,
            "external-memory export uses a dedicated allocation"
        );
        let with_dedicated = device.memory_accounting()?;
        assert_eq!(
            with_dedicated.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes + payload.len() * 4
        );
        assert!(
            with_dedicated.dedicated_allocation_bytes
                >= baseline.dedicated_allocation_bytes + payload.len() * 4,
            "dedicated allocation bytes must be accounted separately from suballocator blocks"
        );
        assert_eq!(
            with_dedicated.committed_allocation_bytes,
            with_dedicated.reserved_bytes + with_dedicated.dedicated_allocation_bytes,
            "dedicated memory is committed once, not counted as reserved capacity"
        );
        assert_eq!(
            with_dedicated.reserved_capacity_bytes, with_dedicated.reserved_bytes,
            "dedicated allocations are not suballocator backing blocks"
        );
        assert!(with_dedicated.in_flight_bytes == 0);
        assert!(
            with_dedicated.peak_committed_allocation_bytes
                >= with_dedicated.committed_allocation_bytes
        );
        drop(dedicated);
        let released = device.memory_stats()?;
        assert_eq!(
            released.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );
        assert_eq!(
            released.dedicated_allocation_bytes, baseline.dedicated_allocation_bytes
        );
        assert_eq!(
            released.committed_allocation_bytes,
            released.reserved_bytes + released.dedicated_allocation_bytes
        );
        Ok(())
    }

    #[test]
    fn memory_accounting_tracks_scratch_slab_leases() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let baseline = device.memory_stats()?;
        assert_eq!(baseline.scratch_slab_capacity_bytes, 0);
        let scratch = GpuBuffer::transient_f32(&device, 16)?;
        let lease_bytes = scratch.allocation.size_bytes;
        let slab_buffer = scratch.allocation.buffer;
        let with_slab = device.memory_accounting()?;
        assert!(
            with_slab.scratch_slab_capacity_bytes >= lease_bytes,
            "scratch lease must report its slab capacity"
        );
        assert_eq!(
            with_slab.logical_live_buffer_bytes, baseline.logical_live_buffer_bytes,
            "scratch leases live in slab capacity, not logical live storage"
        );
        assert_eq!(
            with_slab.committed_allocation_bytes,
            with_slab.reserved_bytes + with_slab.dedicated_allocation_bytes
        );
        assert!(with_slab.reserved_capacity_bytes >= with_slab.scratch_slab_capacity_bytes);
        assert_eq!(with_slab.in_flight_bytes, 0);
        let arena = device.submission_arena_stats()?;
        assert_eq!(arena.scratch_slab_count, 1);
        assert_eq!(arena.scratch_live_leases, 1);
        assert_eq!(
            arena.scratch_slab_capacity_bytes,
            with_slab.scratch_slab_capacity_bytes
        );
        assert_eq!(
            arena.scratch_slab_free_bytes + lease_bytes,
            arena.scratch_slab_capacity_bytes
        );

        drop(scratch);
        let after_release = device.memory_stats()?;
        assert_eq!(
            after_release.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );
        assert_eq!(
            after_release.scratch_slab_capacity_bytes,
            with_slab.scratch_slab_capacity_bytes,
            "releasing a lease keeps the persistent slab capacity"
        );
        let arena_after = device.submission_arena_stats()?;
        assert_eq!(arena_after.scratch_live_leases, 0);
        assert_eq!(arena_after.scratch_slab_free_bytes, arena_after.scratch_slab_capacity_bytes);

        // A second lease reuses the existing slab instead of adding capacity.
        let reused = GpuBuffer::transient_f32(&device, 16)?;
        assert_eq!(reused.allocation.buffer, slab_buffer);
        let with_reuse = device.memory_accounting()?;
        assert_eq!(
            with_reuse.scratch_slab_capacity_bytes,
            with_slab.scratch_slab_capacity_bytes
        );
        assert_eq!(
            with_reuse.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );
        assert_eq!(device.submission_arena_stats()?.scratch_slab_count, 1);
        drop(reused);
        Ok(())
    }

    #[test]
    fn memory_accounting_tracks_failed_fence_wait_ownership() -> anyhow::Result<()> {
        use std::sync::atomic::Ordering;
        let device = super::VulkanDevice::new()?;
        let baseline = device.memory_stats()?;
        device
            .inner
            .force_fence_completion
            .store(true, Ordering::SeqCst);
        assert_eq!(device.submission_completion_route(), "fence");
        let source = GpuBuffer::from_f32(&device, &[9.0, 8.0, 7.0, 6.0])?;
        let destination = GpuBuffer::zeros_f32(&device, 4)?;
        let _ = device.trim_reusable_buffer_pool();
        let live = device.memory_accounting()?;
        let logical_with_buffers = live.logical_live_buffer_bytes;
        device
            .inner
            .arm_submission_fault(Some(super::submission_faults::SubmissionFault::FenceWait));
        let mut commands = ComputeBatch::new(&device)?;
        commands.copy_f32_range(&source, 0, &destination, 0, 4)?;
        let submitted = commands.submit_async()?;
        assert!(submitted.timeline_wait().is_none());
        let error = submitted.wait().expect_err("fence wait fault must fail");
        assert!(format!("{error:#}").contains("simulated fence wait"));
        let failed = device.memory_accounting()?;
        assert_eq!(
            failed.in_flight_bytes, 0,
            "failed fence wait joins the queue before retiring: no arena bytes stay in flight"
        );
        assert_eq!(failed.pending_retirement_bytes, 0);
        assert_eq!(failed.completed_unreaped_bytes, 0);
        assert_eq!(failed.logical_live_buffer_bytes, logical_with_buffers);
        assert_eq!(destination.read_f32(4)?, vec![9.0, 8.0, 7.0, 6.0]);
        device
            .inner
            .force_fence_completion
            .store(false, Ordering::SeqCst);
        drop((source, destination));
        let _ = device.trim_reusable_buffer_pool();
        let settled = device.memory_stats()?;
        assert_eq!(
            settled.logical_live_buffer_bytes,
            baseline.logical_live_buffer_bytes
        );
        assert_eq!(settled.in_flight_bytes, 0);
        assert_eq!(settled.pending_retirement_bytes, 0);
        assert_eq!(settled.completed_unreaped_bytes, 0);
        Ok(())
    }

    #[test]
    fn memory_accounting_tracks_deferred_slice_cancellation_and_failed_wait(
    ) -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        if !device.inner.submission_timeline_enabled {
            eprintln!(
                "skipping deferred accounting test: timeline semaphore unavailable"
            );
            return Ok(());
        }
        let input = GpuBuffer::zeros_f32(&device, 4)?;
        let weight = GpuBuffer::zeros_f32(&device, 4)?;
        let intermediate = GpuBuffer::zeros_f32(&device, 1)?;
        let _ = device.trim_reusable_buffer_pool();
        let with_buffers = device.memory_stats()?;
        let logical_with_buffers = with_buffers.logical_live_buffer_bytes;
        let kernel = ComputeKernel::new(
            &device,
            include_bytes!("../shaders/linear_forward.spv"),
            3,
            16,
        )?;
        let mut commands = ComputeBatch::new(&device)?;
        commands.watchdog_submission_slicing = true;
        commands.watchdog_policy.async_pipeline = true;
        commands.watchdog_policy.slice_dispatch_budget = 1;
        commands.upload_f32(&input, &[1.0, 2.0, 3.0, 4.0])?;
        commands.upload_f32(&weight, &[2.0, 3.0, 4.0, 5.0])?;
        let push_words = [1u32, 4, 1, 0];
        kernel.record_dispatch(
            &mut commands,
            &[&input, &weight, &intermediate],
            bytemuck::cast_slice(&push_words),
            [1, 1, 1],
        )?;

        // Cancellation path: the recording batch is dropped after one deferred
        // slice reached the queue. The registration stays owned by the device
        // arena; upload staging may already be reaped once the GPU finished,
        // and the passive snapshot must never disturb or invent that state.
        drop(commands);
        let cancelled = device.memory_accounting()?;
        assert_eq!(cancelled.pending_retirement_bytes, 0);
        assert!(cancelled.in_flight_bytes >= cancelled.pending_retirement_bytes);
        assert!(cancelled.completed_unreaped_bytes <= cancelled.in_flight_bytes);
        assert_eq!(cancelled.logical_live_buffer_bytes, logical_with_buffers);
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1
        );

        // Deferred completion: the host boundary drains the slice. Inject a
        // failed deferred wait first; the registration must stay owned.
        device
            .inner
            .arm_submission_fault(Some(super::submission_faults::SubmissionFault::DeferredWait));
        let mut host = ComputeBatch::new(&device)?;
        let destination = GpuBuffer::zeros_f32(&device, 1)?;
        host.copy_f32(&intermediate, &destination, 1)?;
        let error = host.submit().expect_err("deferred wait fault must fail");
        assert!(format!("{error:#}").contains("simulated deferred timeline wait"));
        let failed = device.memory_accounting()?;
        // The failed host submission reaped whatever the GPU had already
        // finished, so in-flight bytes may legitimately be zero; the ordering
        // registration, not memory ownership, is what the failed wait retains.
        assert_eq!(failed.pending_retirement_bytes, 0);
        assert!(failed.completed_unreaped_bytes <= failed.in_flight_bytes);
        assert_eq!(
            device.submission_arena_stats()?.deferred_wait_completions,
            0,
            "failed deferred wait must not report a completed slice"
        );
        assert_eq!(
            device
                .inner
                .deferred_pipeline_submissions
                .lock()
                .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
                .len(),
            1,
            "failed deferred wait must retain the in-flight registration"
        );

        // A later successful wait completes the slice and retires it.
        assert_eq!(intermediate.read_f32(1)?[0], 40.0);
        let reaped = device.memory_stats()?;
        assert_eq!(
            reaped.in_flight_bytes, 0,
            "completed deferred slice must leave no in-flight accounting"
        );
        assert_eq!(reaped.pending_retirement_bytes, 0);
        assert_eq!(reaped.completed_unreaped_bytes, 0);
        assert!(device
            .inner
            .deferred_pipeline_submissions
            .lock()
            .map_err(|_| anyhow!("deferred pipeline lock poisoned"))?
            .is_empty());

        let _ = device.trim_reusable_buffer_pool();
        drop((destination, intermediate, weight, input, kernel));
        let settled = device.memory_stats()?;
        assert_eq!(settled.logical_live_buffer_bytes, 0);
        assert_eq!(settled.in_flight_bytes, 0);
        Ok(())
    }

    #[test]
    fn memory_accounting_snapshot_is_coherent_under_concurrent_mutation() -> anyhow::Result<()> {
        let device = super::VulkanDevice::new()?;
        let worker_device = device.clone();
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let worker = scope.spawn(|| -> anyhow::Result<()> {
                for round in 0..64usize {
                    let buffer = GpuBuffer::new_recyclable_host_visible(
                        &worker_device,
                        1024 + round * 8,
                    )?;
                    if round % 2 == 0 {
                        let _ = worker_device.trim_reusable_buffer_pool();
                    }
                    drop(buffer);
                }
                Ok(())
            });
            for _ in 0..512 {
                let snapshot = device.memory_accounting()?;
                assert_eq!(
                    snapshot.committed_allocation_bytes,
                    snapshot.reserved_bytes + snapshot.dedicated_allocation_bytes,
                    "committed bytes must equal reserved plus dedicated in one snapshot"
                );
                assert_eq!(snapshot.reserved_capacity_bytes, snapshot.reserved_bytes);
                assert!(snapshot.in_flight_bytes >= snapshot.pending_retirement_bytes);
                assert!(snapshot.completed_unreaped_bytes <= snapshot.in_flight_bytes);
                assert!(
                    snapshot.peak_logical_live_buffer_bytes >= snapshot.logical_live_buffer_bytes
                );
                assert!(
                    snapshot.peak_committed_allocation_bytes
                        >= snapshot.committed_allocation_bytes
                );
                assert!(
                    snapshot.reserved_capacity_bytes >= snapshot.scratch_slab_capacity_bytes
                );
            }
            worker.join().map_err(|_| anyhow!("accounting worker panicked"))??;
            Ok(())
        })?;
        let _ = device.trim_reusable_buffer_pool();
        let settled = device.memory_stats()?;
        assert_eq!(settled.logical_live_buffer_bytes, 0);
        assert_eq!(settled.reusable_pool_bytes, 0);
        assert_eq!(settled.in_flight_bytes, 0);
        Ok(())
    }
}

#[cfg(any(test, target_os = "android"))]
fn android_fp32_target(vendor: u32, name: &str, forced: bool) -> bool {
    !forced && vendor == 0x5143 && name == "Adreno830"
}

#[test]
fn graph_execution_mode_android_fp32_requires_actual_adreno() {
    assert!(android_fp32_target(0x5143, "Adreno830", false));
    for vendor in [0x1002, 0x8086, 0x10de, 0] {
        assert!(!android_fp32_target(vendor, "Adreno830", false));
    }
    assert!(!android_fp32_target(0x5143, "Adreno830", true));
    assert!(!android_fp32_target(0x5143, "Adreno740", false));
}

/// Capability probe for one embedded module: runs the Android module admission
/// without creating a pipeline. A caller that receives an error here can choose
/// a portable kernel instead of failing the model load.
#[cfg(target_os = "android")]
pub(crate) fn android_admit_module(
    device: &VulkanDevice,
    spirv: &[u8],
    bindings: usize,
    push_constant_size: u32,
) -> Result<()> {
    android::admit_module(device, spirv, bindings, push_constant_size, None)
}

#[cfg(target_os = "android")]
#[path = "android.rs"]
pub mod android;
