//! Opt-in, observation-only phase, operation and submission attribution.
//!
//! Disabled by default: every entry point checks one relaxed atomic and
//! returns immediately. When enabled (Android profile requests), the module
//! records one authoritative event model:
//!
//! * a **dispatch** event at command-recording time carries the operation
//!   class, the recording-time phase and the CPU recording time;
//! * a **submission** event at queue-submission time carries the physical
//!   submission identity, its dispatch and upload counts, the submission-time
//!   phase, and the exact per-operation membership of the dispatches recorded
//!   into that submission (mixed-operation submissions are expected);
//! * a **GPU interval** event carries the operation class and phase captured
//!   when the dispatch was recorded, and is only published for operation
//!   classes when every dispatch in the session was timestamped;
//! * a **shape** summary is a bounded per-operation aggregation of the
//!   geometry of the highest-value operations.
//!
//! Semantics that must not be conflated:
//!
//! * Recording-time phase counters (`recordedDispatches` per phase and per
//!   operation) and submission-time phase counters (`submissionCount`,
//!   `submissionDispatches`) are different timing concepts. A batch submitted
//!   at a phase boundary holds dispatches recorded in the previous phase, so
//!   both sets reconcile with the physical dispatch count independently.
//! * A physical submission can contain several operation classes.
//!   `submissions.unique` is the number of physical submissions;
//!   `submissionsContaining` is per-operation membership and can legitimately
//!   sum to more than the physical count. Host waits are submission-level:
//!   only single-operation submissions contribute `singleOpSubmissionWaitMs`
//!   to one operation; mixed-submission waits stay in the submission totals.
//! * Operation GPU time is `null` when complete per-dispatch timestamp
//!   sampling was not available. It is never reported as zero execution time.
//!   Kernel-category entries carry `estimated: true` when their value is a
//!   scaled sample rather than a measured sum.
//!
//! Nothing in this module changes arithmetic, queue ordering, synchronization
//! or resource lifetime. It only observes.

use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Schema version of the attribution snapshot. Version 2 replaced the legacy
/// `submissions`/`dispatches` operation fields (whole-submission assignment)
/// with recording-time dispatch counters and explicit submission membership.
pub const SCHEMA: &str = "hierarchos-training-attribution-v2";

/// Maximum distinct shape descriptors recorded per operation class. Further
/// distinct shapes are counted in `shapesTruncated` instead of emitting an
/// unbounded stream during extended training.
pub(crate) const MAX_SHAPES_PER_OP: usize = 16;

/// Serializes tests that toggle the process-wide attribution session.
#[cfg(test)]
pub(crate) static TEST_SERIAL: Mutex<()> = Mutex::new(());

#[derive(Default, Clone)]
struct OpCounters {
    /// Dispatches recorded while this operation class was active. This is the
    /// authoritative per-operation dispatch count.
    recorded_dispatches: u64,
    /// CPU time spent inside `ComputeKernel::record_dispatch` for this class.
    record_cpu_ns: u64,
    /// Dispatches of this class carried by physical submissions (membership
    /// sum). Equals `recorded_dispatches` when every recorded dispatch was
    /// submitted.
    submission_dispatches: u64,
    /// Physical submissions that contain at least one dispatch of this class
    /// (or the default operation of a dispatch-free transfer submission).
    /// Per-class membership counts can sum to more than `submissions.unique`.
    submissions_containing: u64,
    /// First and last 1-based physical submission ids whose membership contains
    /// this class. A bounded identity range; exact per-submission membership is
    /// aggregated as the counts beside it.
    first_submission_id: Option<u64>,
    last_submission_id: u64,
    /// Subset of `submissions_containing` where the submission also carries a
    /// different operation class.
    mixed_submissions_containing: u64,
    /// Host wait of single-operation submissions owned entirely by this class.
    /// Mixed-submission waits are never assigned to one operation.
    single_op_submission_wait_ns: u64,
    descriptor_set_allocations: u64,
    descriptor_updates: u64,
    descriptor_binds: u64,
    logical_requests: u64,
    logical_requested_bytes: u64,
    vk_buffer_creates: u64,
    /// Measured GPU timestamp interval sum. Only populated when complete
    /// per-dispatch sampling was available; otherwise `gpuMs` is `null`.
    gpu_ns: u64,
    gpu_intervals: u64,
    shape_events: u64,
    shapes_truncated: u64,
    shapes: BTreeMap<ShapeDescriptor, u64>,
}

/// Bounded tensor-shape descriptor for one operation class. Zero fields are
/// not applicable to that operation and are omitted from the JSON snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ShapeDescriptor {
    pub kernel_route: &'static str,
    pub dtype: &'static str,
    /// Matrix dimensions (rows, columns, reduction).
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batch: u32,
    pub seq: u32,
    pub kv_seq: u32,
    pub head_dim: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub lora_rank: u32,
    /// Input-gradient dimensions where they differ from `m`/`n`.
    pub grad_rows: u32,
    pub grad_cols: u32,
}

#[derive(Default, Clone)]
struct KernelCategoryStats {
    gpu_ns: u64,
    dispatches: u64,
    sampled_dispatches: u64,
}

#[derive(Default, Clone)]
struct PhaseStats {
    inclusive_ns: u64,
    exclusive_ns: u64,
    calls: u64,
    /// Submission-time phase attribution: physical submissions issued while
    /// this phase was innermost, and the dispatches they physically hold.
    submission_count: u64,
    submission_dispatches: u64,
    submission_bytes: u64,
    /// Recording-time dispatch count: dispatches recorded while this phase
    /// was innermost.
    recorded_dispatches: u64,
    /// Submission-level host wait attributed to the submission-time phase.
    wait_ns: u64,
    ops: BTreeMap<&'static str, OpCounters>,
}

const MAX_SUBMISSION_EVENTS: usize = 2048;

#[derive(Clone)]
struct SubmissionEvent {
    id: u64,
    phase: Option<&'static str>,
    completion: &'static str,
    default_op: &'static str,
    dispatches: u64,
    upload_bytes: u64,
    members: Vec<(&'static str, u64)>,
}

#[derive(Default, Clone)]
struct SubmissionSummary {
    unique: u64,
    mixed: u64,
    single_op: u64,
    dispatches: u64,
    upload_bytes: u64,
    wait_ns: u64,
    mixed_wait_ns: u64,
    single_op_wait_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpGpuTimingState {
    NotCollected,
    Available,
    Unavailable(&'static str),
}

impl Default for OpGpuTimingState {
    fn default() -> Self {
        Self::NotCollected
    }
}

#[derive(Default, Clone)]
struct AllocationStats {
    requests: u64,
    requested_bytes: u64,
    recycled_hits: u64,
    recycled_bytes: u64,
    vk_buffers: u64,
    vk_buffer_bytes: u64,
    vk_device_allocations: u64,
    vk_device_bytes: u64,
    suballocations: u64,
    suballocation_bytes: u64,
    staging_requests: u64,
    staging_bytes: u64,
    descriptor_pool_creates: u64,
    descriptor_pool_reuses: u64,
    descriptor_pool_resets: u64,
    descriptor_set_allocations: u64,
    descriptor_updates: u64,
    descriptor_binds: u64,
    command_pool_creates: u64,
    command_buffer_allocations: u64,
    command_buffer_reuses: u64,
    synchronization_objects: u64,
    scratch_slab_allocations: u64,
}

#[derive(Default)]
struct Totals {
    started: Option<Instant>,
    phases: BTreeMap<&'static str, PhaseStats>,
    ops: BTreeMap<&'static str, OpCounters>,
    unscoped: OpCounters,
    submissions: SubmissionSummary,
    submission_events: Vec<SubmissionEvent>,
    submission_events_truncated: u64,
    op_gpu_timing: OpGpuTimingState,
    allocations: AllocationStats,
    allocation_phases: BTreeMap<&'static str, AllocationStats>,
    /// Allocation events recorded outside every active phase. They are kept
    /// in an explicit category instead of being silently discarded.
    unclassified_allocations: AllocationStats,
    /// GPU timestamp totals grouped by shader category. Every timestamped
    /// dispatch lands in exactly one category (unknown shaders are explicit).
    kernel_categories: BTreeMap<&'static str, KernelCategoryStats>,
}

fn totals() -> &'static Mutex<Totals> {
    static TOTALS: OnceLock<Mutex<Totals>> = OnceLock::new();
    TOTALS.get_or_init(|| Mutex::new(Totals::default()))
}

struct Frame {
    name: &'static str,
    started: Instant,
    child_ns: u64,
}

#[derive(Clone, Copy)]
struct LastSubmission {
    phase: Option<&'static str>,
    /// `Some` only when the submission's dispatch membership is a single
    /// operation class (or it is a dispatch-free transfer submission).
    single_op: Option<&'static str>,
    mixed: bool,
}

#[derive(Default)]
struct Local {
    stack: Vec<Frame>,
    ops: Vec<&'static str>,
    last_submission: Option<LastSubmission>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::new(Local::default());
}

/// Enable attribution collection and clear all counters. Idempotent.
pub fn enable() {
    reset();
    ENABLED.store(true, Ordering::Release);
}

/// Disable attribution collection. Existing counters stay readable.
pub fn disable() {
    ENABLED.store(false, Ordering::Release);
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

/// RAII attribution session. Starting clears prior counters; finishing
/// snapshots and disables collection. Dropping an unfinished session,
/// including during unwinding, always disables collection.
pub struct ProfileSession {
    active: bool,
}

impl ProfileSession {
    pub fn start() -> Self {
        enable();
        Self { active: true }
    }

    pub fn finish(mut self) -> Value {
        let snapshot = snapshot_json();
        disable();
        self.active = false;
        snapshot
    }
}

impl Drop for ProfileSession {
    fn drop(&mut self) {
        if self.active {
            disable();
        }
    }
}

/// Clear counters and the active wall-clock origin. Does not change enabled state.
pub fn reset() {
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    *guard = Totals::default();
    guard.started = Some(Instant::now());
    drop(guard);
    LOCAL.with(|local| {
        let mut local = local.borrow_mut();
        local.stack.clear();
        local.ops.clear();
        local.last_submission = None;
    });
}

/// Monotonic inclusive/exclusive wall-time scope for one named phase.
///
/// Entering a phase nests it inside the currently active phase on this
/// thread. Dropping the guard records its inclusive duration and subtracts
/// that duration from its parent's exclusive duration. Sibling phases are
/// therefore never double-counted as exclusive time.
pub struct PhaseGuard {
    active: bool,
}

impl PhaseGuard {
    #[inline]
    pub fn enter(name: &'static str) -> Self {
        if !ENABLED.load(Ordering::Relaxed) {
            return Self { active: false };
        }
        LOCAL.with(|local| {
            let mut local = local.borrow_mut();
            local.stack.push(Frame {
                name,
                started: Instant::now(),
                child_ns: 0,
            });
        });
        Self { active: true }
    }
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let popped = LOCAL.with(|local| {
            let mut local = local.borrow_mut();
            let frame = local.stack.pop();
            if let Some(frame) = frame.as_ref() {
                if let Some(parent) = local.stack.last_mut() {
                    let elapsed = frame.started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    parent.child_ns = parent.child_ns.saturating_add(elapsed);
                }
            }
            frame
        });
        if let Some(frame) = popped {
            let elapsed = frame.started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let exclusive = elapsed.saturating_sub(frame.child_ns);
            let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
            let record = guard.phases.entry(frame.name).or_default();
            record.inclusive_ns = record.inclusive_ns.saturating_add(elapsed);
            record.exclusive_ns = record.exclusive_ns.saturating_add(exclusive);
            record.calls = record.calls.saturating_add(1);
        }
    }
}

/// Set the operation class active on this thread. It is captured by dispatch
/// recording events; it is never used to assign a whole submission to one
/// operation (submissions carry their recorded membership instead).
pub struct OpGuard {
    active: bool,
}

impl OpGuard {
    #[inline]
    pub fn enter(op: &'static str) -> Self {
        if !ENABLED.load(Ordering::Relaxed) {
            return Self { active: false };
        }
        LOCAL.with(|local| local.borrow_mut().ops.push(op));
        Self { active: true }
    }
}

impl Drop for OpGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        LOCAL.with(|local| {
            local.borrow_mut().ops.pop();
        });
    }
}

/// Record one physical queue submission with its exact recorded membership.
///
/// `membership` lists the `(operation class, dispatch count)` pairs recorded
/// into this command buffer. A submission can contain several classes
/// (mixed); if the membership sum is lower than the physical `dispatches`
/// count the difference is recorded explicitly as `unattributed`, and an
/// empty membership (transfer-only submission) is attributed to `default_op`
/// with zero dispatches.
#[inline]
pub(crate) fn record_submission(
    default_op: &'static str,
    dispatches: u64,
    bytes: u64,
    membership: &[(&'static str, u64)],
    completion: &'static str,
) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let phase = LOCAL.with(|local| local.borrow().stack.last().map(|frame| frame.name));
    // Keep only classes with recorded dispatches; add explicit unattributed
    // remainder so membership always sums to the physical dispatch count.
    let mut members: Vec<(&'static str, u64)> = membership
        .iter()
        .filter(|(_, count)| *count > 0)
        .copied()
        .collect();
    let recorded: u64 = members.iter().map(|(_, count)| *count).sum();
    if recorded < dispatches {
        members.push(("unattributed", dispatches - recorded));
    }
    if members.is_empty() {
        members.push((default_op, 0));
    }
    let mixed = members.len() > 1;
    let single_op = if mixed {
        None
    } else {
        Some(members[0].0)
    };
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let submission_id = guard.submissions.unique.saturating_add(1);
    guard.submissions.unique = submission_id;
    guard.submissions.dispatches = guard.submissions.dispatches.saturating_add(dispatches);
    guard.submissions.upload_bytes = guard.submissions.upload_bytes.saturating_add(bytes);
    if mixed {
        guard.submissions.mixed = guard.submissions.mixed.saturating_add(1);
    } else {
        guard.submissions.single_op = guard.submissions.single_op.saturating_add(1);
    }
    for &(op, count) in &members {
        let record = guard.ops.entry(op).or_default();
        record.submission_dispatches = record.submission_dispatches.saturating_add(count);
        record.submissions_containing = record.submissions_containing.saturating_add(1);
        if record.first_submission_id.is_none() {
            record.first_submission_id = Some(submission_id);
        }
        record.last_submission_id = submission_id;
        if mixed {
            record.mixed_submissions_containing =
                record.mixed_submissions_containing.saturating_add(1);
        }
    }
    match phase {
        Some(phase) => {
            let record = guard.phases.entry(phase).or_default();
            record.submission_count = record.submission_count.saturating_add(1);
            record.submission_dispatches = record.submission_dispatches.saturating_add(dispatches);
            record.submission_bytes = record.submission_bytes.saturating_add(bytes);
            for &(op, count) in &members {
                let op_record = record.ops.entry(op).or_default();
                op_record.submission_dispatches =
                    op_record.submission_dispatches.saturating_add(count);
                op_record.submissions_containing =
                    op_record.submissions_containing.saturating_add(1);
                if op_record.first_submission_id.is_none() {
                    op_record.first_submission_id = Some(submission_id);
                }
                op_record.last_submission_id = submission_id;
                if mixed {
                    op_record.mixed_submissions_containing =
                        op_record.mixed_submissions_containing.saturating_add(1);
                }
            }
        }
        None => {
            let unscoped = &mut guard.unscoped;
            unscoped.submission_dispatches =
                unscoped.submission_dispatches.saturating_add(dispatches);
            unscoped.submissions_containing = unscoped.submissions_containing.saturating_add(1);
            if mixed {
                unscoped.mixed_submissions_containing =
                    unscoped.mixed_submissions_containing.saturating_add(1);
            }
        }
    }
    if guard.submission_events.len() < MAX_SUBMISSION_EVENTS {
        guard.submission_events.push(SubmissionEvent {
            id: submission_id,
            phase,
            completion,
            default_op,
            dispatches,
            upload_bytes: bytes,
            members: members.clone(),
        });
    } else {
        guard.submission_events_truncated = guard.submission_events_truncated.saturating_add(1);
    }
    drop(guard);
    LOCAL.with(|local| {
        local.borrow_mut().last_submission = Some(LastSubmission {
            phase,
            single_op,
            mixed,
        });
    });
}

/// Record the host wait of the submission that was just issued on this
/// thread. The wait is submission-level: it is attributed to the submission's
/// phase, and to one operation only when the submission's membership is a
/// single operation class.
#[inline]
pub(crate) fn record_wait(wait_ns: u64) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let (current_phase, last) = LOCAL.with(|local| {
        let local = local.borrow();
        (
            local.stack.last().map(|frame| frame.name),
            local.last_submission,
        )
    });
    let phase = last.and_then(|submission| submission.phase).or(current_phase);
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    guard.submissions.wait_ns = guard.submissions.wait_ns.saturating_add(wait_ns);
    let single_op = if let Some(last) = last {
        if last.mixed {
            guard.submissions.mixed_wait_ns = guard.submissions.mixed_wait_ns.saturating_add(wait_ns);
            None
        } else {
            guard.submissions.single_op_wait_ns =
                guard.submissions.single_op_wait_ns.saturating_add(wait_ns);
            last.single_op
        }
    } else {
        None
    };
    if let Some(op) = single_op {
        let record = guard.ops.entry(op).or_default();
        record.single_op_submission_wait_ns = record
            .single_op_submission_wait_ns
            .saturating_add(wait_ns);
    }
    match phase {
        Some(phase) => {
            let record = guard.phases.entry(phase).or_default();
            record.wait_ns = record.wait_ns.saturating_add(wait_ns);
            if let Some(op) = single_op {
                let op_record = record.ops.entry(op).or_default();
                op_record.single_op_submission_wait_ns = op_record
                    .single_op_submission_wait_ns
                    .saturating_add(wait_ns);
            }
        }
        None => {
            if single_op.is_some() {
                let unscoped = &mut guard.unscoped;
                unscoped.single_op_submission_wait_ns = unscoped
                    .single_op_submission_wait_ns
                    .saturating_add(wait_ns);
            }
        }
    }
}

fn current_phase() -> Option<&'static str> {
    LOCAL.with(|local| local.borrow().stack.last().map(|frame| frame.name))
}

/// True when the innermost active phase has this exact name.
#[inline]
pub(crate) fn active_phase_is(name: &str) -> bool {
    if !ENABLED.load(Ordering::Relaxed) {
        return false;
    }
    LOCAL.with(|local| {
        local
            .borrow()
            .stack
            .last()
            .is_some_and(|frame| frame.name == name)
    })
}

fn current_op() -> Option<&'static str> {
    LOCAL.with(|local| local.borrow().ops.last().copied())
}

/// Capture the operation class and phase active at dispatch-recording time.
/// Dispatches recorded without an explicit `OpGuard` land in the explicit
/// `unclassified` category instead of being silently merged into another class.
#[inline]
pub(crate) fn dispatch_sample_context() -> (Option<&'static str>, &'static str) {
    if !ENABLED.load(Ordering::Relaxed) {
        return (None, "unclassified");
    }
    LOCAL.with(|local| {
        let local = local.borrow();
        (
            local.stack.last().map(|frame| frame.name),
            local.ops.last().copied().unwrap_or("unclassified"),
        )
    })
}

/// Start the CPU command-recording timer for one dispatch. Returns `None`
/// immediately when attribution is disabled.
#[inline]
pub(crate) fn dispatch_record_start() -> Option<Instant> {
    if !ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    Some(Instant::now())
}

/// Record one dispatch's CPU recording time and exact dispatch count against
/// the recording-time phase and operation class. Returns the operation class
/// so the command batch can carry exact membership to its submission.
#[inline]
pub(crate) fn dispatch_record_end(started: Option<Instant>) -> Option<&'static str> {
    let started = started?;
    let elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let (phase, op) = dispatch_sample_context();
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let global = guard.ops.entry(op).or_default();
    global.recorded_dispatches = global.recorded_dispatches.saturating_add(1);
    global.record_cpu_ns = global.record_cpu_ns.saturating_add(elapsed_ns);
    match phase {
        Some(phase) => {
            let record = guard.phases.entry(phase).or_default();
            record.recorded_dispatches = record.recorded_dispatches.saturating_add(1);
            let op_record = record.ops.entry(op).or_default();
            op_record.recorded_dispatches = op_record.recorded_dispatches.saturating_add(1);
            op_record.record_cpu_ns = op_record.record_cpu_ns.saturating_add(elapsed_ns);
        }
        None => {
            guard.unscoped.recorded_dispatches =
                guard.unscoped.recorded_dispatches.saturating_add(1);
            guard.unscoped.record_cpu_ns = guard
                .unscoped
                .record_cpu_ns
                .saturating_add(elapsed_ns);
        }
    }
    Some(op)
}

/// Record one bounded tensor-shape summary for the active operation class.
#[inline]
pub(crate) fn record_shape(shape: ShapeDescriptor) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let (_, op) = dispatch_sample_context();
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let record = guard.ops.entry(op).or_default();
    record.shape_events = record.shape_events.saturating_add(1);
    if let Some(count) = record.shapes.get_mut(&shape) {
        *count = count.saturating_add(1);
    } else if record.shapes.len() < MAX_SHAPES_PER_OP {
        record.shapes.insert(shape, 1);
    } else {
        record.shapes_truncated = record.shapes_truncated.saturating_add(1);
    }
}

/// Attribute one timestamped dispatch interval to its operation class.
#[inline]
pub(crate) fn record_gpu_dispatch(
    phase: Option<&'static str>,
    op: &'static str,
    gpu_ns: u64,
    sampled_intervals: u64,
) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let global = guard.ops.entry(op).or_default();
    global.gpu_ns = global.gpu_ns.saturating_add(gpu_ns);
    global.gpu_intervals = global.gpu_intervals.saturating_add(sampled_intervals);
    if let Some(phase) = phase {
        let record = guard.phases.entry(phase).or_default();
        let op_record = record.ops.entry(op).or_default();
        op_record.gpu_ns = op_record.gpu_ns.saturating_add(gpu_ns);
        op_record.gpu_intervals = op_record
            .gpu_intervals
            .saturating_add(sampled_intervals);
    }
}

/// Mark that complete per-dispatch timestamp sampling was available for this
/// session, so operation-level GPU intervals describe measured totals.
#[inline]
pub(crate) fn note_operation_gpu_timing_available() {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    if matches!(guard.op_gpu_timing, OpGpuTimingState::NotCollected) {
        guard.op_gpu_timing = OpGpuTimingState::Available;
    }
}

/// Mark that per-dispatch timestamp sampling was incomplete (for example a
/// diagnostic stride above one). Operation GPU timings become unavailable
/// (`null`) instead of publishing a sampled subset as a total.
#[inline]
pub(crate) fn note_operation_gpu_timing_unavailable(reason: &'static str) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    guard.op_gpu_timing = OpGpuTimingState::Unavailable(reason);
}

/// Attribute one shader-category GPU total from the kernel timestamp profile.
#[inline]
pub(crate) fn record_gpu_category(
    category: &'static str,
    gpu_ns: u64,
    dispatches: u64,
    sampled_dispatches: u64,
) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let record = guard.kernel_categories.entry(category).or_default();
    record.gpu_ns = record.gpu_ns.saturating_add(gpu_ns);
    record.dispatches = record.dispatches.saturating_add(dispatches);
    record.sampled_dispatches = record
        .sampled_dispatches
        .saturating_add(sampled_dispatches);
}

/// Record one logical buffer request, before any pooling or Vulkan call.
#[inline]
pub(crate) fn record_buffer_request(size_bytes: usize, recyclable: bool) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let phase = current_phase();
    let op = current_op().unwrap_or("unclassified");
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let apply = |stats: &mut AllocationStats| {
        stats.requests = stats.requests.saturating_add(1);
        stats.requested_bytes = stats.requested_bytes.saturating_add(size_bytes as u64);
        if recyclable {
            stats.staging_requests = stats.staging_requests.saturating_add(1);
            stats.staging_bytes = stats.staging_bytes.saturating_add(size_bytes as u64);
        }
    };
    apply(&mut guard.allocations);
    match phase {
        Some(phase) => apply(guard.allocation_phases.entry(phase).or_default()),
        None => apply(&mut guard.unclassified_allocations),
    }
    let op_record = guard.ops.entry(op).or_default();
    op_record.logical_requests = op_record.logical_requests.saturating_add(1);
    op_record.logical_requested_bytes = op_record
        .logical_requested_bytes
        .saturating_add(size_bytes as u64);
    if let Some(phase) = phase {
        let phase_op = guard.phases.entry(phase).or_default().ops.entry(op).or_default();
        phase_op.logical_requests = phase_op.logical_requests.saturating_add(1);
        phase_op.logical_requested_bytes = phase_op
            .logical_requested_bytes
            .saturating_add(size_bytes as u64);
    }
}

/// Record a recycled-pool hit, which returns without creating a VkBuffer.
#[inline]
pub(crate) fn record_buffer_recycled(size_bytes: usize) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let phase = current_phase();
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let apply = |stats: &mut AllocationStats| {
        stats.recycled_hits = stats.recycled_hits.saturating_add(1);
        stats.recycled_bytes = stats.recycled_bytes.saturating_add(size_bytes as u64);
    };
    apply(&mut guard.allocations);
    match phase {
        Some(phase) => apply(guard.allocation_phases.entry(phase).or_default()),
        None => apply(&mut guard.unclassified_allocations),
    }
}

/// Record one `vkCreateBuffer` call.
#[inline]
pub(crate) fn record_vk_buffer(size_bytes: usize) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let phase = current_phase();
    let op = current_op().unwrap_or("unclassified");
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let apply = |stats: &mut AllocationStats| {
        stats.vk_buffers = stats.vk_buffers.saturating_add(1);
        stats.vk_buffer_bytes = stats.vk_buffer_bytes.saturating_add(size_bytes as u64);
    };
    apply(&mut guard.allocations);
    match phase {
        Some(phase) => apply(guard.allocation_phases.entry(phase).or_default()),
        None => apply(&mut guard.unclassified_allocations),
    }
    let op_record = guard.ops.entry(op).or_default();
    op_record.vk_buffer_creates = op_record.vk_buffer_creates.saturating_add(1);
    if let Some(phase) = phase {
        let phase_op = guard.phases.entry(phase).or_default().ops.entry(op).or_default();
        phase_op.vk_buffer_creates = phase_op.vk_buffer_creates.saturating_add(1);
    }
}

/// Record a memory-allocator outcome: `driver_bytes > 0` means the allocator
/// created a new driver allocation (and/or dedicated block); otherwise the
/// request was suballocated from an existing block.
#[inline]
pub(crate) fn record_buffer_memory(size_bytes: usize, driver_bytes: u64) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let phase = current_phase();
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let apply = |stats: &mut AllocationStats| {
        if driver_bytes > 0 {
            stats.vk_device_allocations = stats.vk_device_allocations.saturating_add(1);
            stats.vk_device_bytes = stats.vk_device_bytes.saturating_add(driver_bytes);
        } else {
            stats.suballocations = stats.suballocations.saturating_add(1);
            stats.suballocation_bytes = stats.suballocation_bytes.saturating_add(size_bytes as u64);
        }
    };
    apply(&mut guard.allocations);
    match phase {
        Some(phase) => apply(guard.allocation_phases.entry(phase).or_default()),
        None => apply(&mut guard.unclassified_allocations),
    }
}

/// Record one non-buffer resource class in the same phase-aware buckets as
/// buffer allocations. Unclassified events stay counted, never dropped.
#[inline]
fn record_allocation_class(apply: impl Fn(&mut AllocationStats)) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let phase = current_phase();
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    apply(&mut guard.allocations);
    match phase {
        Some(phase) => apply(guard.allocation_phases.entry(phase).or_default()),
        None => apply(&mut guard.unclassified_allocations),
    }
}

#[inline]
pub(crate) fn record_descriptor_pool(created: bool) {
    record_allocation_class(|stats| {
        if created {
            stats.descriptor_pool_creates = stats.descriptor_pool_creates.saturating_add(1);
        } else {
            stats.descriptor_pool_reuses = stats.descriptor_pool_reuses.saturating_add(1);
        }
    });
}

#[inline]
pub(crate) fn record_descriptor_pool_reset() {
    record_allocation_class(|stats| {
        stats.descriptor_pool_resets = stats.descriptor_pool_resets.saturating_add(1);
    });
}

#[inline]
pub(crate) fn record_descriptor_bind() {
    record_descriptor_resource(
        |stats| {
            stats.descriptor_binds = stats.descriptor_binds.saturating_add(1);
        },
        |op| {
            op.descriptor_binds = op.descriptor_binds.saturating_add(1);
        },
    );
}

#[inline]
pub(crate) fn record_descriptor_set() {
    record_descriptor_resource(|stats| {
        stats.descriptor_set_allocations = stats.descriptor_set_allocations.saturating_add(1);
    }, |op| {
        op.descriptor_set_allocations = op.descriptor_set_allocations.saturating_add(1);
    });
}

#[inline]
pub(crate) fn record_descriptor_update() {
    record_descriptor_resource(|stats| {
        stats.descriptor_updates = stats.descriptor_updates.saturating_add(1);
    }, |op| {
        op.descriptor_updates = op.descriptor_updates.saturating_add(1);
    });
}

#[inline]
fn record_descriptor_resource(
    apply_stats: impl Fn(&mut AllocationStats),
    apply_op: impl Fn(&mut OpCounters),
) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let phase = current_phase();
    let op = current_op().unwrap_or("unclassified");
    let mut guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    apply_stats(&mut guard.allocations);
    match phase {
        Some(phase) => {
            apply_stats(guard.allocation_phases.entry(phase).or_default());
            apply_op(guard.phases.entry(phase).or_default().ops.entry(op).or_default());
        }
        None => apply_stats(&mut guard.unclassified_allocations),
    }
    apply_op(guard.ops.entry(op).or_default());
}

#[inline]
pub(crate) fn record_command_pool(created: bool) {
    record_allocation_class(|stats| {
        if created {
            stats.command_pool_creates = stats.command_pool_creates.saturating_add(1);
        }
    });
}

#[inline]
pub(crate) fn record_command_buffer(created: bool) {
    record_allocation_class(|stats| {
        if created {
            stats.command_buffer_allocations = stats.command_buffer_allocations.saturating_add(1);
        } else {
            stats.command_buffer_reuses = stats.command_buffer_reuses.saturating_add(1);
        }
    });
}

#[inline]
pub(crate) fn record_synchronization() {
    record_allocation_class(|stats| {
        stats.synchronization_objects = stats.synchronization_objects.saturating_add(1);
    });
}

#[inline]
pub(crate) fn record_scratch_slab() {
    record_allocation_class(|stats| {
        stats.scratch_slab_allocations = stats.scratch_slab_allocations.saturating_add(1);
    });
}

fn shape_json(shape: &ShapeDescriptor, dispatches: u64) -> Value {
    let mut object = serde_json::Map::new();
    object.insert("dispatches".into(), json!(dispatches));
    object.insert("kernelRoute".into(), json!(shape.kernel_route));
    if !shape.dtype.is_empty() {
        object.insert("dtype".into(), json!(shape.dtype));
    }
    for (name, value) in [
        ("m", shape.m),
        ("n", shape.n),
        ("k", shape.k),
        ("batch", shape.batch),
        ("seq", shape.seq),
        ("kvSeq", shape.kv_seq),
        ("headDim", shape.head_dim),
        ("qHeads", shape.q_heads),
        ("kvHeads", shape.kv_heads),
        ("loraRank", shape.lora_rank),
        ("gradRows", shape.grad_rows),
        ("gradCols", shape.grad_cols),
    ] {
        if value != 0 {
            object.insert(name.into(), json!(value));
        }
    }
    Value::Object(object)
}

fn op_json(op: &OpCounters, gpu_available: bool) -> Value {
    let shapes = op
        .shapes
        .iter()
        .map(|(shape, count)| shape_json(shape, *count))
        .collect::<Vec<_>>();
    json!({
        "recordedDispatches": op.recorded_dispatches,
        "recordCpuMs": op.record_cpu_ns as f64 / 1_000_000.0,
        "submissionDispatches": op.submission_dispatches,
        "submissionsContaining": op.submissions_containing,
        "firstSubmissionId": op.first_submission_id,
        "lastSubmissionId": op.last_submission_id,
        "mixedSubmissionsContaining": op.mixed_submissions_containing,
        "singleOpSubmissionWaitMs": op.single_op_submission_wait_ns as f64 / 1_000_000.0,
        "descriptorSetAllocations": op.descriptor_set_allocations,
        "descriptorUpdates": op.descriptor_updates,
        "descriptorBinds": op.descriptor_binds,
        "logicalRequests": op.logical_requests,
        "logicalRequestedBytes": op.logical_requested_bytes,
        "vkBufferCreates": op.vk_buffer_creates,
        "gpuMs": if gpu_available {
            json!(op.gpu_ns as f64 / 1_000_000.0)
        } else {
            Value::Null
        },
        "gpuIntervals": op.gpu_intervals,
        "shapeEvents": op.shape_events,
        "shapesTruncated": op.shapes_truncated,
        "shapes": shapes,
    })
}

fn allocation_json(a: &AllocationStats) -> Value {
    json!({
        "logicalRequests": a.requests,
        "logicalRequestedBytes": a.requested_bytes,
        "recycledHits": a.recycled_hits,
        "recycledBytes": a.recycled_bytes,
        "vkBufferCreates": a.vk_buffers,
        "vkBufferBytes": a.vk_buffer_bytes,
        "vkDeviceMemoryAllocations": a.vk_device_allocations,
        "vkDeviceMemoryBytes": a.vk_device_bytes,
        "suballocations": a.suballocations,
        "suballocationBytes": a.suballocation_bytes,
        "stagingRequests": a.staging_requests,
        "stagingRequestedBytes": a.staging_bytes,
        "descriptorPoolCreates": a.descriptor_pool_creates,
        "descriptorPoolReuses": a.descriptor_pool_reuses,
        "descriptorPoolResets": a.descriptor_pool_resets,
        "descriptorSetAllocations": a.descriptor_set_allocations,
        "descriptorUpdates": a.descriptor_updates,
        "descriptorBinds": a.descriptor_binds,
        "commandPoolCreates": a.command_pool_creates,
        "commandBufferAllocations": a.command_buffer_allocations,
        "commandBufferReuses": a.command_buffer_reuses,
        "synchronizationObjects": a.synchronization_objects,
        "scratchSlabAllocations": a.scratch_slab_allocations,
    })
}

/// Snapshot the collected attribution as a JSON object.
pub fn snapshot_json() -> Value {
    if !is_enabled() {
        return Value::Null;
    }
    let guard = totals().lock().unwrap_or_else(|e| e.into_inner());
    let wall_ms = guard
        .started
        .map(|started| started.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let (gpu_available, gpu_state, gpu_reason) = match guard.op_gpu_timing {
        OpGpuTimingState::Available => ("available", "available", "complete"),
        OpGpuTimingState::Unavailable(reason) => ("unavailable", "unavailable", reason),
        OpGpuTimingState::NotCollected => ("unavailable", "unavailable", "not_collected"),
    };
    let gpu_available_flag = gpu_available == "available";
    let phases = guard
        .phases
        .iter()
        .map(|(name, phase)| {
            let ops = phase
                .ops
                .iter()
                .map(|(op, counters)| (op.to_string(), op_json(counters, gpu_available_flag)))
                .collect::<serde_json::Map<_, _>>();
            (
                (*name).to_string(),
                json!({
                    "inclusiveMs": phase.inclusive_ns as f64 / 1_000_000.0,
                    "exclusiveMs": phase.exclusive_ns as f64 / 1_000_000.0,
                    "calls": phase.calls,
                    "submissionCount": phase.submission_count,
                    "submissionDispatches": phase.submission_dispatches,
                    "submissionUploadBytes": phase.submission_bytes,
                    "recordedDispatches": phase.recorded_dispatches,
                    "waitMs": phase.wait_ns as f64 / 1_000_000.0,
                    "ops": ops,
                }),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    let ops = guard
        .ops
        .iter()
        .map(|(op, counters)| {
            (
                op.to_string(),
                op_json(counters, gpu_available_flag),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    let allocation_phases = guard
        .allocation_phases
        .iter()
        .map(|(phase, stats)| ((*phase).to_string(), allocation_json(stats)))
        .collect::<serde_json::Map<_, _>>();
    let kernel_categories = guard
        .kernel_categories
        .iter()
        .map(|(category, stats)| {
            let estimated = stats.sampled_dispatches != stats.dispatches;
            (
                (*category).to_string(),
                json!({
                    "gpuMs": stats.gpu_ns as f64 / 1_000_000.0,
                    "dispatches": stats.dispatches,
                    "sampledDispatches": stats.sampled_dispatches,
                    "estimated": estimated,
                    "method": if estimated { "scaled_sample_mean" } else { "measured_sum" },
                }),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    let submissions = &guard.submissions;
    let submission_events = guard
        .submission_events
        .iter()
        .map(|event| {
            json!({
                "id": event.id,
                "phase": event.phase,
                "completion": event.completion,
                "defaultOp": event.default_op,
                "dispatches": event.dispatches,
                "uploadBytes": event.upload_bytes,
                "membership": event.members.iter().map(|(op, count)| json!({
                    "op": op,
                    "dispatches": count,
                })).collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "schema": SCHEMA,
        "wallMs": wall_ms,
        "gpuTiming": {
            "operationTimings": gpu_state,
            "reason": gpu_reason,
        },
        "submissions": {
            "unique": submissions.unique,
            "lastId": submissions.unique,
            "mixed": submissions.mixed,
            "singleOp": submissions.single_op,
            "dispatches": submissions.dispatches,
            "uploadBytes": submissions.upload_bytes,
            "waitMs": submissions.wait_ns as f64 / 1_000_000.0,
            "mixedWaitMs": submissions.mixed_wait_ns as f64 / 1_000_000.0,
            "singleOpWaitMs": submissions.single_op_wait_ns as f64 / 1_000_000.0,
        },
        "submissionEvents": {
            "capacity": MAX_SUBMISSION_EVENTS,
            "recorded": submission_events.len(),
            "truncated": guard.submission_events_truncated,
            "perEventWaitRecorded": false,
            "events": submission_events,
        },
        "phases": phases,
        "ops": ops,
        "kernelCategories": kernel_categories,
        "unscoped": op_json(&guard.unscoped, gpu_available_flag),
        "allocations": allocation_json(&guard.allocations),
        "allocationPhases": allocation_phases,
        "unclassifiedAllocations": allocation_json(&guard.unclassified_allocations),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock_serial() -> std::sync::MutexGuard<'static, ()> {
        TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn record_dispatch_in_context() -> &'static str {
        let started = dispatch_record_start().expect("profiling enabled");
        dispatch_record_end(Some(started)).expect("operation class returned")
    }

    #[test]
    fn session_finish_error_and_panic_cleanup_leave_no_stale_state() {
        let _serial = lock_serial();
        let session = ProfileSession::start();
        {
            let _phase = PhaseGuard::enter("profile_test.normal");
            let _op = OpGuard::enter("compute");
            record_submission("compute", 7, 12, &[("compute", 7)], "test_host_wait");
            record_wait(5_000_000);
        }
        let snapshot = session.finish();
        assert_eq!(snapshot["schema"], SCHEMA);
        let normal = &snapshot["phases"]["profile_test.normal"];
        assert_eq!(normal["submissionCount"], 1);
        assert_eq!(normal["submissionDispatches"], 7);
        assert!((normal["waitMs"].as_f64().unwrap() - 5.0).abs() < 0.001);
        assert_eq!(normal["ops"]["compute"]["submissionDispatches"], 7);
        assert_eq!(normal["ops"]["compute"]["submissionsContaining"], 1);
        assert!(!is_enabled(), "finish must disable collection");
        assert!(snapshot_json().is_null(), "a disabled snapshot carries no data");

        // A session dropped without finish models an error return.
        {
            let _session = ProfileSession::start();
            let _phase = PhaseGuard::enter("profile_test.error_drop");
            let _op = OpGuard::enter("compute");
            record_submission("compute", 3, 0, &[("compute", 3)], "test_host_wait");
        }
        assert!(!is_enabled(), "drop after an error must disable collection");
        assert!(snapshot_json().is_null());

        // Panic unwinding must disable collection as well.
        let panicked = std::panic::catch_unwind(|| {
            let _session = ProfileSession::start();
            let _phase = PhaseGuard::enter("profile_test.panic");
            let _op = OpGuard::enter("compute");
            record_submission("compute", 9, 0, &[("compute", 9)], "test_host_wait");
            panic!("synthetic attribution failure");
        });
        assert!(panicked.is_err());
        assert!(!is_enabled(), "unwinding must disable collection");
        assert!(snapshot_json().is_null());
        // Guard construction while disabled is inert.
        {
            let _phase = PhaseGuard::enter("profile_test.disabled");
            let _op = OpGuard::enter("compute");
            record_submission("compute", 11, 100, &[("compute", 11)], "test_host_wait");
            record_wait(1_000);
            record_buffer_request(64, true);
        }
        // A new session clears every previous counter and phase.
        let session = ProfileSession::start();
        let snapshot = session.finish();
        let phases = snapshot["phases"].as_object().unwrap();
        for stale in [
            "profile_test.normal",
            "profile_test.error_drop",
            "profile_test.panic",
            "profile_test.disabled",
        ] {
            assert!(
                !phases.contains_key(stale),
                "{stale} leaked into a new session"
            );
        }
        assert_eq!(snapshot["submissions"]["unique"], 0);
        assert_eq!(snapshot["submissions"]["dispatches"], 0);
        assert!(!is_enabled());
    }

    #[test]
    fn nested_phases_ops_waits_and_allocations_are_exact() {
        let _serial = lock_serial();
        let session = ProfileSession::start();
        {
            let _outer = PhaseGuard::enter("profile_test.outer");
            {
                let _inner = PhaseGuard::enter("profile_test.inner");
                let _op = OpGuard::enter("compute");
                for _ in 0..5 {
                    record_dispatch_in_context();
                }
                record_submission("compute", 5, 100, &[("compute", 5)], "test_host_wait");
                record_wait(2_000_000);
                for _ in 0..4 {
                    record_dispatch_in_context();
                }
                record_submission("compute", 4, 0, &[("compute", 4)], "test_host_wait");
            }
            record_submission("transfer", 0, 4096, &[], "test_host_wait");
            record_buffer_request(1024, true);
            record_buffer_recycled(1024);
            record_vk_buffer(2048);
            record_buffer_memory(2048, 0);
            record_buffer_memory(4096, 8192);
        }
        {
            let _other = PhaseGuard::enter("profile_test.second");
            record_submission("readback", 0, 0, &[], "test_host_wait");
            record_dispatch_in_context();
        }
        let snapshot = session.finish();

        let inner = &snapshot["phases"]["profile_test.inner"];
        assert_eq!(inner["submissionCount"], 2, "two physical submissions");
        assert_eq!(inner["submissionDispatches"], 9);
        assert_eq!(inner["recordedDispatches"], 9, "recording-time counter");
        assert_eq!(inner["ops"]["compute"]["submissionDispatches"], 9);
        assert_eq!(inner["ops"]["compute"]["recordedDispatches"], 9);
        assert_eq!(inner["ops"]["compute"]["submissionsContaining"], 2);
        assert!(
            (inner["ops"]["compute"]["singleOpSubmissionWaitMs"]
                .as_f64()
                .unwrap()
                - 2.0)
                .abs()
                < 0.001
        );
        assert_eq!(snapshot["submissions"]["unique"], 4);
        assert_eq!(snapshot["submissions"]["dispatches"], 9);
        assert_eq!(snapshot["submissions"]["mixed"], 0);
        assert_eq!(snapshot["submissions"]["singleOp"], 4);

        // The outer phase attributes only work recorded while it is innermost;
        // child dispatches are never double-counted into it.
        let outer = &snapshot["phases"]["profile_test.outer"];
        assert_eq!(outer["submissionCount"], 1, "the transfer submission");
        assert_eq!(outer["submissionDispatches"], 0);
        assert_eq!(outer["recordedDispatches"], 0);
        assert_eq!(outer["ops"]["transfer"]["submissionsContaining"], 1);
        assert_eq!(outer["ops"]["transfer"]["submissionDispatches"], 0);
        let outer_inclusive = outer["inclusiveMs"].as_f64().unwrap();
        let outer_exclusive = outer["exclusiveMs"].as_f64().unwrap();
        let inner_inclusive = inner["inclusiveMs"].as_f64().unwrap();
        assert!(outer_inclusive >= inner_inclusive);
        assert!(outer_exclusive <= outer_inclusive);
        assert!(
            (outer_exclusive + inner_inclusive - outer_inclusive).abs() <= 0.02,
            "outer exclusive {outer_exclusive} + inner inclusive {inner_inclusive} must equal outer inclusive {outer_inclusive}"
        );
        let alloc = &snapshot["allocationPhases"]["profile_test.outer"];
        assert_eq!(alloc["logicalRequests"], 1);
        assert_eq!(alloc["logicalRequestedBytes"], 1024);
        assert_eq!(alloc["stagingRequests"], 1);
        assert_eq!(alloc["stagingRequestedBytes"], 1024);
        assert_eq!(alloc["recycledHits"], 1);
        assert_eq!(alloc["recycledBytes"], 1024);
        assert_eq!(alloc["vkBufferCreates"], 1);
        assert_eq!(alloc["vkBufferBytes"], 2048);
        assert_eq!(alloc["vkDeviceMemoryAllocations"], 1);
        assert_eq!(alloc["vkDeviceMemoryBytes"], 8192);
        assert_eq!(alloc["suballocations"], 1);
        assert_eq!(alloc["suballocationBytes"], 2048);

        let second = &snapshot["phases"]["profile_test.second"];
        assert_eq!(second["submissionCount"], 1);
        assert_eq!(second["ops"]["readback"]["submissionsContaining"], 1);
        assert_eq!(second["recordedDispatches"], 1);
        assert_eq!(second["ops"]["unclassified"]["recordedDispatches"], 1);
    }

    #[test]
    fn mixed_submissions_and_recorded_versus_submission_phase_reconcile() {
        let _serial = lock_serial();
        let session = ProfileSession::start();
        // Dispatches are recorded in the forward phase, but the batch is
        // submitted while the backward phase is active (phase-boundary case).
        let (forward_dispatches, backward_dispatches, mixed_wait) = {
            let _forward = PhaseGuard::enter("profile_test.forward");
            let _a = OpGuard::enter("op.a");
            record_dispatch_in_context();
            record_dispatch_in_context();
            let _b = OpGuard::enter("op.b");
            record_dispatch_in_context();
            (3u64, 3u64, 4_000_000u64)
        };
        {
            let _backward = PhaseGuard::enter("profile_test.backward");
            record_submission(
                "compute",
                3,
                128,
                &[("op.a", 2), ("op.b", 1)],
                "test_host_wait",
            );
            record_wait(mixed_wait);
        }
        // A second, single-operation submission issued in the backward phase.
        {
            let _backward = PhaseGuard::enter("profile_test.backward");
            let _a = OpGuard::enter("op.a");
            for _ in 0..3 {
                record_dispatch_in_context();
            }
            record_submission("compute", 3, 64, &[("op.a", 3)], "test_host_wait");
            record_wait(1_500_000);
        }
        let snapshot = session.finish();
        assert_eq!(snapshot["submissions"]["unique"], 2);
        assert_eq!(snapshot["submissions"]["mixed"], 1);
        assert_eq!(snapshot["submissions"]["singleOp"], 1);
        assert_eq!(snapshot["submissions"]["dispatches"], 6);
        assert_eq!(snapshot["submissions"]["uploadBytes"], 192);
        assert!(
            (snapshot["submissions"]["waitMs"].as_f64().unwrap() - 5.5).abs() < 0.001
        );
        assert!(
            (snapshot["submissions"]["mixedWaitMs"].as_f64().unwrap() - 4.0).abs() < 0.001
        );
        assert!(
            (snapshot["submissions"]["singleOpWaitMs"].as_f64().unwrap() - 1.5).abs() < 0.001
        );

        // Recording-time phase attribution: all 3 forward dispatches belong to
        // op.a (2) and op.b (1) of the forward phase.
        let forward = &snapshot["phases"]["profile_test.forward"];
        assert_eq!(forward["recordedDispatches"], forward_dispatches);
        assert_eq!(forward["submissionCount"], 0);
        assert_eq!(forward["submissionDispatches"], 0);
        assert_eq!(forward["ops"]["op.a"]["recordedDispatches"], 2);
        assert_eq!(forward["ops"]["op.b"]["recordedDispatches"], 1);

        // Submission-time phase attribution: the forward dispatches physically
        // left during the backward phase, so backward reports 6 submitted
        // dispatches while its recording-time count is the second batch (3).
        let backward = &snapshot["phases"]["profile_test.backward"];
        assert_eq!(backward["submissionCount"], 2);
        assert_eq!(backward["submissionDispatches"], 6);
        assert_eq!(backward["recordedDispatches"], backward_dispatches);
        assert_eq!(backward["ops"]["op.a"]["submissionDispatches"], 2 + 3);
        assert_eq!(backward["ops"]["op.b"]["submissionDispatches"], 1);
        assert_eq!(backward["ops"]["op.a"]["submissionsContaining"], 2);

        // Operation membership: op.a appears in 2 submissions (one mixed, one
        // single-op); op.b appears once, in a mixed submission. Membership sums
        // to 3 > 2 physical submissions by design.
        assert_eq!(snapshot["submissions"]["lastId"], 2);
        let op_a = &snapshot["ops"]["op.a"];
        assert_eq!(op_a["recordedDispatches"], 5);
        assert_eq!(op_a["submissionDispatches"], 5);
        assert_eq!(op_a["submissionsContaining"], 2);
        assert_eq!(op_a["firstSubmissionId"], 1);
        assert_eq!(op_a["lastSubmissionId"], 2);
        assert_eq!(op_a["mixedSubmissionsContaining"], 1);
        let op_b = &snapshot["ops"]["op.b"];
        assert_eq!(op_b["recordedDispatches"], 1);
        assert_eq!(op_b["submissionDispatches"], 1);
        assert_eq!(op_b["submissionsContaining"], 1);
        assert_eq!(op_b["firstSubmissionId"], 1);
        assert_eq!(op_b["lastSubmissionId"], 1);
        assert_eq!(op_b["mixedSubmissionsContaining"], 1);
        let backward_op_a = &snapshot["phases"]["profile_test.backward"]["ops"]["op.a"];
        assert_eq!(backward_op_a["firstSubmissionId"], 1);
        assert_eq!(backward_op_a["lastSubmissionId"], 2);
        // Only the single-op submission's wait is assigned to op.a.
        assert!(
            (op_a["singleOpSubmissionWaitMs"].as_f64().unwrap() - 1.5).abs() < 0.001
        );
        assert_eq!(op_b["singleOpSubmissionWaitMs"], 0.0);
        // Totals reconcile under their documented semantics.
        let total_recorded: u64 = snapshot["ops"]
            .as_object()
            .unwrap()
            .values()
            .map(|op| op["recordedDispatches"].as_u64().unwrap())
            .sum();
        let total_submitted: u64 = snapshot["ops"]
            .as_object()
            .unwrap()
            .values()
            .map(|op| op["submissionDispatches"].as_u64().unwrap())
            .sum();
        assert_eq!(total_recorded, 6);
        assert_eq!(total_submitted, 6);
        let phase_recorded: u64 = snapshot["phases"]
            .as_object()
            .unwrap()
            .values()
            .map(|phase| phase["recordedDispatches"].as_u64().unwrap())
            .sum();
        let phase_submitted: u64 = snapshot["phases"]
            .as_object()
            .unwrap()
            .values()
            .map(|phase| phase["submissionDispatches"].as_u64().unwrap())
            .sum();
        assert_eq!(phase_recorded, 6);
        assert_eq!(phase_submitted, 6);
    }

    #[test]
    fn dispatch_gpu_shape_and_resource_attribution_are_exact() {
        let _serial = lock_serial();
        let session = ProfileSession::start();
        // Before any timestamp profile marks sampling complete, operation GPU
        // timing is explicitly unavailable (null), never zero.
        let early = snapshot_json();
        assert_eq!(early["gpuTiming"]["operationTimings"], "unavailable");
        assert_eq!(early["gpuTiming"]["reason"], "not_collected");
        {
            let _phase = PhaseGuard::enter("profile_test.dispatch");
            let _op = OpGuard::enter("backward.test_op");
            record_dispatch_in_context();
            record_descriptor_set();
            record_descriptor_update();
            record_buffer_request(2048, true);
            record_vk_buffer(4096);
            let shape = ShapeDescriptor {
                kernel_route: "test_route",
                dtype: "f32",
                m: 36,
                n: 64,
                k: 64,
                seq: 36,
                head_dim: 64,
                q_heads: 9,
                kv_heads: 3,
                lora_rank: 4,
                ..ShapeDescriptor::default()
            };
            record_shape(shape);
            record_shape(shape);
            note_operation_gpu_timing_available();
            record_gpu_dispatch(
                Some("profile_test.dispatch"),
                "backward.test_op",
                5_000_000,
                1,
            );
        }
        // A dispatch recorded without an explicit operation class is counted
        // in the explicit unclassified category.
        record_dispatch_in_context();
        record_gpu_category("projection.linear", 7_000_000, 3, 3);
        record_gpu_category("attention.core", 6_000_000, 3, 1);
        let snapshot = session.finish();
        assert_eq!(snapshot["gpuTiming"]["operationTimings"], "available");
        assert_eq!(snapshot["gpuTiming"]["reason"], "complete");
        let op = &snapshot["ops"]["backward.test_op"];
        assert_eq!(op["recordedDispatches"], 1);
        assert!(op["recordCpuMs"].as_f64().unwrap() >= 0.0);
        assert_eq!(op["descriptorSetAllocations"], 1);
        assert_eq!(op["descriptorUpdates"], 1);
        assert_eq!(op["logicalRequests"], 1);
        assert_eq!(op["logicalRequestedBytes"], 2048);
        assert_eq!(op["vkBufferCreates"], 1);
        assert!((op["gpuMs"].as_f64().unwrap() - 5.0).abs() < 0.001);
        assert_eq!(op["gpuIntervals"], 1);
        assert_eq!(op["shapeEvents"], 2);
        let shapes = op["shapes"].as_array().unwrap();
        assert_eq!(shapes.len(), 1);
        assert_eq!(shapes[0]["dispatches"], 2);
        assert_eq!(shapes[0]["m"], 36);
        assert_eq!(shapes[0]["n"], 64);
        assert_eq!(shapes[0]["seq"], 36);
        assert_eq!(shapes[0]["headDim"], 64);
        assert_eq!(shapes[0]["qHeads"], 9);
        assert_eq!(shapes[0]["kvHeads"], 3);
        assert_eq!(shapes[0]["loraRank"], 4);
        assert_eq!(shapes[0]["dtype"], "f32");
        assert_eq!(shapes[0]["kernelRoute"], "test_route");
        let phase_op = &snapshot["phases"]["profile_test.dispatch"]["ops"]["backward.test_op"];
        assert_eq!(phase_op["recordedDispatches"], 1);
        assert!((phase_op["gpuMs"].as_f64().unwrap() - 5.0).abs() < 0.001);
        assert_eq!(phase_op["descriptorUpdates"], 1);
        let unclassified = &snapshot["ops"]["unclassified"];
        assert_eq!(unclassified["recordedDispatches"], 1);
        assert_eq!(unclassified["gpuIntervals"], 0);
        let category = &snapshot["kernelCategories"]["projection.linear"];
        assert_eq!(category["dispatches"], 3);
        assert_eq!(category["sampledDispatches"], 3);
        assert_eq!(category["estimated"], false);
        assert_eq!(category["method"], "measured_sum");
        assert!((category["gpuMs"].as_f64().unwrap() - 7.0).abs() < 0.001);
        let sampled = &snapshot["kernelCategories"]["attention.core"];
        assert_eq!(sampled["dispatches"], 3);
        assert_eq!(sampled["sampledDispatches"], 1);
        assert_eq!(sampled["estimated"], true);
        assert_eq!(sampled["method"], "scaled_sample_mean");
    }

    #[test]
    fn partial_timestamp_sampling_marks_operation_gpu_time_unavailable() {
        let _serial = lock_serial();
        let session = ProfileSession::start();
        {
            let _phase = PhaseGuard::enter("profile_test.partial");
            let _op = OpGuard::enter("backward.test_op");
            record_dispatch_in_context();
            note_operation_gpu_timing_unavailable("timestamp_sampling_incomplete");
            record_gpu_dispatch(
                Some("profile_test.partial"),
                "backward.test_op",
                9_000_000,
                1,
            );
            record_gpu_category("attention.core", 9_000_000, 4, 1);
        }
        let snapshot = session.finish();
        assert_eq!(snapshot["gpuTiming"]["operationTimings"], "unavailable");
        assert_eq!(
            snapshot["gpuTiming"]["reason"],
            "timestamp_sampling_incomplete"
        );
        let op = &snapshot["ops"]["backward.test_op"];
        assert!(
            op["gpuMs"].is_null(),
            "partial sampling must not publish a total or a zero"
        );
        let phase_op =
            &snapshot["phases"]["profile_test.partial"]["ops"]["backward.test_op"];
        assert!(phase_op["gpuMs"].is_null());
        let category = &snapshot["kernelCategories"]["attention.core"];
        assert_eq!(category["estimated"], true);
        assert_eq!(category["sampledDispatches"], 1);
        assert_eq!(category["dispatches"], 4);
    }

    #[test]
    fn shape_attribution_is_bounded_per_operation() {
        let _serial = lock_serial();
        let session = ProfileSession::start();
        {
            let _op = OpGuard::enter("backward.test_op");
            for m in 0..(MAX_SHAPES_PER_OP as u32 + 3) {
                record_shape(ShapeDescriptor {
                    kernel_route: "r",
                    dtype: "f32",
                    m: m + 1,
                    ..ShapeDescriptor::default()
                });
            }
            // Repeating an already-recorded shape increments its count and is
            // not counted as truncated.
            record_shape(ShapeDescriptor {
                kernel_route: "r",
                dtype: "f32",
                m: 1,
                ..ShapeDescriptor::default()
            });
        }
        let snapshot = session.finish();
        let op = &snapshot["ops"]["backward.test_op"];
        assert_eq!(op["shapeEvents"], (MAX_SHAPES_PER_OP as u64) + 4);
        assert_eq!(op["shapes"].as_array().unwrap().len(), MAX_SHAPES_PER_OP);
        assert_eq!(op["shapesTruncated"], 3);
    }

    #[test]
    fn allocations_outside_phases_are_attributed_to_unclassified_bucket() {
        let _serial = lock_serial();
        let session = ProfileSession::start();
        // No PhaseGuard active: every allocation hook must still be counted in
        // the explicit unclassified category instead of being discarded.
        record_buffer_request(2048, true);
        record_buffer_recycled(2048);
        record_vk_buffer(4096);
        record_buffer_memory(4096, 8192);
        record_buffer_memory(1024, 0);
        record_descriptor_pool(true);
        record_descriptor_pool(false);
        record_descriptor_set();
        record_descriptor_update();
        record_command_pool(true);
        record_command_buffer(true);
        record_command_buffer(false);
        record_synchronization();
        record_scratch_slab();
        let snapshot = session.finish();
        let unclassified = &snapshot["unclassifiedAllocations"];
        assert_eq!(unclassified["logicalRequests"], 1);
        assert_eq!(unclassified["logicalRequestedBytes"], 2048);
        assert_eq!(unclassified["stagingRequests"], 1);
        assert_eq!(unclassified["recycledHits"], 1);
        assert_eq!(unclassified["recycledBytes"], 2048);
        assert_eq!(unclassified["vkBufferCreates"], 1);
        assert_eq!(unclassified["vkBufferBytes"], 4096);
        assert_eq!(unclassified["vkDeviceMemoryAllocations"], 1);
        assert_eq!(unclassified["vkDeviceMemoryBytes"], 8192);
        assert_eq!(unclassified["suballocations"], 1);
        assert_eq!(unclassified["suballocationBytes"], 1024);
        assert_eq!(unclassified["descriptorPoolCreates"], 1);
        assert_eq!(unclassified["descriptorPoolReuses"], 1);
        assert_eq!(unclassified["descriptorSetAllocations"], 1);
        assert_eq!(unclassified["descriptorUpdates"], 1);
        assert_eq!(unclassified["commandPoolCreates"], 1);
        assert_eq!(unclassified["commandBufferAllocations"], 1);
        assert_eq!(unclassified["commandBufferReuses"], 1);
        assert_eq!(unclassified["synchronizationObjects"], 1);
        assert_eq!(unclassified["scratchSlabAllocations"], 1);
        let phases = snapshot["allocationPhases"].as_object().unwrap();
        assert!(phases.is_empty(), "no phase was active for these events");
    }
}
