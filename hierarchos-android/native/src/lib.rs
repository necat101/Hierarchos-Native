#![cfg(target_os = "android")]
#![recursion_limit = "512"]
//! One synchronous, serialized JNI call on the app's worker. Only owned strings cross threads.
use anyhow::{anyhow, ensure, Context, Result};
use hierarchos_vulkan::{android, VulkanDevice};
use jni::{
    objects::{JClass, JString},
    sys::jstring,
    JNIEnv,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};
#[path = "../../../shared/chat_template.rs"]
mod chat_template;
#[path = "../../../shared/dataset_stream.rs"]
mod dataset_stream;
#[path = "../../../shared/studio_training.rs"]
mod studio_training;
#[path = "../../../shared/estimate.rs"]
mod estimate;
#[path = "../../../shared/adapter_identity.rs"]
mod adapter_identity;
#[path = "../../../shared/peft_capability.rs"]
mod peft_capability;
#[path = "../../../shared/hf_acquisition.rs"]
mod hf_acquisition;
#[path = "../../../shared/shard_index.rs"]
mod shard_index;
mod cancel_timeline;
mod jobs;

static JOB: Mutex<()> = Mutex::new(());
static STOP: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static PROGRESS: Mutex<String> = Mutex::new(String::new());

fn report(mut data: Value) {
    data["jobId"] = json!(ACTIVE.load(Ordering::Acquire));
    *PROGRESS.lock().unwrap_or_else(|e| e.into_inner()) = data.to_string();
}

/// Internal failure class for diagnostic logs. Ordering keeps a terminal
/// device loss distinct from an allocation failure reported with it, and keeps
/// memory preflight refusals distinct from actual Vulkan allocation failures.
fn failure_category(message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if lower.contains("requires more memory than your device can safely provide")
        || lower.contains("training budget")
        || lower.contains("mib exceeds")
        || lower.contains("inference needs")
        || (lower.contains("exceeds") && lower.contains("available"))
        || lower.contains("memory preflight")
    {
        return "memory_preflight_refusal";
    }
    if lower.contains("error_device_lost") || lower.contains("device_lost") {
        return "device_loss";
    }
    if lower.contains("waiting for vulkan compute-batch timeline")
        || lower.contains("deferred timeline")
        || lower.contains("deferred wait")
    {
        return "fence_deferred_wait_failure";
    }
    if lower.contains("waiting for vulkan compute-batch fence") || lower.contains("fence wait") {
        return "fence_deferred_wait_failure";
    }
    if lower.contains("submitting vulkan compute batch") || lower.contains("queue-submit") {
        return "submission_failure";
    }
    if lower.contains("error_out_of_device_memory")
        || lower.contains("error_out_of_host_memory")
        || lower.contains("creating vulkan storage buffer")
        || lower.contains("creating vulkan buffer")
        || lower.contains("allocating vulkan")
        || lower.contains("allocation failed")
    {
        return "allocation_failure";
    }
    "vulkan_or_job_failure"
}

/// Write one structured failure line to the internal Android diagnostic log
/// and stderr (the standalone qualification runner reads stderr). The line
/// keeps the failing operation and Vulkan result code; it is never shown as
/// the ordinary user-facing message.
fn log_internal_failure(op: &str, message: &str) {
    let detail = message.replace('\n', " ").replace('\r', " ");
    let line = format!(
        "HIDIAG failure category={} op={} detail={}",
        failure_category(message),
        op,
        detail
    );
    eprintln!("{line}");
    #[cfg(target_os = "android")]
    {
        use std::ffi::CString;
        #[link(name = "log")]
        extern "C" {
            fn __android_log_write(
                prio: i32,
                tag: *const std::os::raw::c_char,
                text: *const std::os::raw::c_char,
            ) -> i32;
        }
        if let (Ok(tag), Ok(text)) = (
            CString::new("HierarchOS.Native"),
            CString::new(line.replace('\0', " ")),
        ) {
            // ANDROID_LOG_ERROR = 6
            unsafe {
                __android_log_write(6, tag.as_ptr(), text.as_ptr());
            }
        }
    }
}
fn cancelled() -> Result<()> {
    if ACTIVE.load(Ordering::Acquire) != 0
        && STOP.load(Ordering::Acquire) == ACTIVE.load(Ordering::Acquire)
    {
        cancel_timeline::observe();
        return Err(studio_training::user_cancellation().context("Job stopped at a safe boundary"));
    }
    Ok(())
}

/// Diagnostics-only: publication boundary cancellation faults fire the real
/// worker cancellation signal for the active job. The production native has
/// no publication fault hook and never calls this function.
#[cfg(feature = "diagnostics")]
fn cancel_active_job() {
    let active = ACTIVE.load(Ordering::Acquire);
    if active != 0 {
        STOP.store(active, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
fn outcome_object(
    terminal: &str,
    reason: Option<&str>,
    last_completed_step: Option<u64>,
    steps_completed: Option<u64>,
    checkpoint_committed: bool,
    checkpoint_path: Option<&str>,
    checkpoint_identity: Option<&str>,
    continuation_permitted: bool,
    paused: bool,
    automatic_resume_permitted: bool,
    genuine_failure: bool,
) -> Value {
    json!({
        "terminal_outcome": terminal,
        "stop_reason": reason,
        "last_completed_step": last_completed_step,
        "steps_completed": steps_completed,
        "checkpoint_committed": checkpoint_committed,
        "checkpoint_path": checkpoint_path,
        "checkpoint_identity": checkpoint_identity,
        "continuation_permitted": continuation_permitted,
        "paused": paused,
        "automatic_resume_permitted": automatic_resume_permitted,
        "genuine_failure": genuine_failure,
    })
}

fn completed_outcome() -> Value {
    outcome_object(
        "completed",
        None,
        None,
        None,
        false,
        None,
        None,
        false,
        false,
        false,
        false,
    )
}

fn failed_outcome() -> Value {
    outcome_object(
        "failed",
        None,
        None,
        None,
        false,
        None,
        None,
        false,
        false,
        false,
        true,
    )
}

/// Authoritative machine-readable outcome for a failed job. Only typed shared
/// stop markers become controlled outcomes; every other error is a genuine
/// failure. Human-readable error text is never classified here.
fn stop_outcome(error: &anyhow::Error) -> Value {
    match studio_training::stop_reason(error) {
        Some(reason) => {
            let boundary = studio_training::safe_boundary(error);
            let checkpoint = boundary.and_then(|stop| stop.checkpoint.as_ref());
            outcome_object(
                reason.terminal_outcome(),
                Some(reason.label()),
                boundary.map(|stop| stop.last_saved_step),
                boundary.map(|stop| stop.steps_completed),
                checkpoint.is_some(),
                checkpoint.map(|record| record.path.as_str()),
                checkpoint.map(|record| record.identity.as_str()),
                checkpoint.is_some_and(|record| record.optimizer_committed),
                reason.paused(),
                reason.automatic_resume_permitted(),
                false,
            )
        }
        None => failed_outcome(),
    }
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key].as_str().with_context(|| format!("Missing {key}"))
}
fn bounded(v: &Value, key: &str, max: usize) -> Result<usize> {
    let n = v[key].as_u64().with_context(|| format!("Missing {key}"))?;
    ensure!(n > 0 && n <= max as u64, "{key} must be in 1..={max}");
    Ok(n as usize)
}

/// Canonical JSON projection of the authoritative Vulkan memory accounting.
///
/// Shared by the profile snapshot and job receipts so every surface reports
/// the same field set from the same source fields.
pub(crate) fn memory_stats_json(stats: &hierarchos_vulkan::VulkanMemoryStats) -> Value {
    json!({
        "liveBufferCount": stats.live_buffer_count,
        "liveBufferBytes": stats.live_buffer_bytes,
        "largestBufferBytes": stats.largest_buffer_bytes,
        "peakLiveBufferBytes": stats.peak_live_buffer_bytes,
        "driverAllocationCount": stats.driver_allocation_count,
        "reservedBytes": stats.reserved_bytes,
        "bufferAllocationsTotal": stats.buffer_allocations_total,
        "bufferFreesTotal": stats.buffer_frees_total,
        "logicalLiveBufferBytes": stats.logical_live_buffer_bytes,
        "reusablePoolBytes": stats.reusable_pool_bytes,
        "inFlightBytes": stats.in_flight_bytes,
        "pendingRetirementBytes": stats.pending_retirement_bytes,
        "completedUnreapedBytes": stats.completed_unreaped_bytes,
        "committedAllocationBytes": stats.committed_allocation_bytes,
        "reservedCapacityBytes": stats.reserved_capacity_bytes,
        "dedicatedAllocationBytes": stats.dedicated_allocation_bytes,
        "scratchSlabCapacityBytes": stats.scratch_slab_capacity_bytes,
        "peakLogicalLiveBufferBytes": stats.peak_logical_live_buffer_bytes,
        "peakCommittedAllocationBytes": stats.peak_committed_allocation_bytes,
    })
}

fn profile_snapshot(device: &VulkanDevice) -> Value {
    let memory = device
        .memory_stats()
        .ok()
        .map(|stats| memory_stats_json(&stats));
    let arena = device.submission_arena_stats().ok().map(|s| {
        json!({
            "inFlightSubmissions": s.in_flight_submissions,
            "inFlightSubmissionsPeak": s.in_flight_submissions_peak,
            "inFlightBufferAllocations": s.in_flight_buffer_allocations,
            "inFlightBufferAllocationsPeak": s.in_flight_buffer_allocations_peak,
            "inFlightScratchLeases": s.in_flight_scratch_leases,
            "inFlightScratchLeasesPeak": s.in_flight_scratch_leases_peak,
            "inFlightBoundBufferAllocations": s.in_flight_bound_buffer_allocations,
            "inFlightBoundBufferAllocationsPeak": s.in_flight_bound_buffer_allocations_peak,
            "deferredPipelinePeak": s.deferred_pipeline_peak,
            "timelineCompletionSubmissions": s.timeline_completion_submissions,
            "fenceCompletionSubmissions": s.fence_completion_submissions,
            "timelineWaitCalls": s.timeline_wait_calls,
            "fenceWaitCalls": s.fence_wait_calls,
            "deferredWaitCompletions": s.deferred_wait_completions,
            "timelineReapedSubmissions": s.timeline_reaped_submissions,
            "timelineRetirementLatencyNsTotal": s.timeline_retirement_latency_ns_total,
            "timelineRetirementLatencyNsMax": s.timeline_retirement_latency_ns_max,
            "timelineRetirementLatencySamples": s.timeline_retirement_latency_samples,
            "timelineReapedBufferAllocations": s.timeline_reaped_buffer_allocations,
            "timelineReapedScratchLeases": s.timeline_reaped_scratch_leases,
            "kernelTimestampSamples": s.kernel_timestamp_profile_samples,
            "kernelTimestampDispatches": s.kernel_timestamp_profile_dispatches,
            "kernelTimestampGpuNsTotal": s.kernel_timestamp_profile_gpu_ns_total,
            "descriptorPoolAllocated": s.descriptor_pool_allocated,
            "descriptorPoolReused": s.descriptor_pool_reused,
            "descriptorPoolResets": s.descriptor_pool_resets,
            "reusableDescriptorPoolCount": s.reusable_descriptor_pool_count,
            "reusableDescriptorPoolsPeak": s.reusable_descriptor_pools_peak,
            "bufferAllocationReused": s.buffer_allocation_reused,
            "bufferAllocationReuseMisses": s.buffer_allocation_reuse_misses,
            "reusableBufferCount": s.reusable_buffer_count,
            "reusableBufferBytes": s.reusable_buffer_bytes,
            "reusableBufferMaxEntries": s.reusable_buffer_max_entries,
            "reusableBufferMaxBytes": s.reusable_buffer_max_bytes,
            "reusableBufferEvictions": s.reusable_buffer_evictions,
            "reusableBufferTrimmed": s.reusable_buffer_trimmed,
            "scratchSlabCount": s.scratch_slab_count,
            "scratchSlabCapacityBytes": s.scratch_slab_capacity_bytes,
            "scratchSlabFreeBytes": s.scratch_slab_free_bytes,
            "scratchLiveLeases": s.scratch_live_leases,
            "scratchSlabAllocated": s.scratch_slab_allocated,
            "scratchLeaseAllocated": s.scratch_lease_allocated,
            "scratchLeaseReused": s.scratch_lease_reused,
            "commandBufferAllocated": s.command_buffer_allocated,
            "commandBufferReused": s.command_buffer_reused,
            "commandBufferTimelineReaped": s.command_buffer_timeline_reaped,
            "reusableCommandBufferCount": s.reusable_command_buffer_count,
        })
    });
    let clears = device.pending_clear_stats().ok().map(|s| {
        json!({
            "pendingEntries": s.pending_entries,
            "enqueued": s.enqueued,
            "scans": s.scans,
            "scannedEntries": s.scanned_entries,
            "pruned": s.pruned,
            "recorded": s.recorded,
            "maxEntries": s.max_entries,
        })
    });
    let budget = device.memory_budget().ok().map(|b| {
        json!({
            "budgetExtensionSupported": b.budget_extension_supported,
            "deviceLocalHeapSizeBytes": b.device_local_heap_size_bytes,
            "deviceLocalBudgetBytes": b.device_local_budget_bytes,
            "deviceLocalUsageBytes": b.device_local_usage_bytes,
            "deviceLocalAvailableBytes": b.device_local_available_bytes,
            "hierarchosReservedBytes": b.hierarchos_reserved_bytes,
        })
    });
    let diagnostic_submission_fault = {
        #[cfg(feature = "diagnostics")]
        {
            hierarchos_vulkan::diagnostic_submission_fault_armed()
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            None::<&'static str>
        }
    };
    let attention_forward = hierarchos_vulkan::attention_forward_dispatch_counts();
    let mut snapshot = json!({
        "submissions": device.submission_count(),
        "completionRoute": device.submission_completion_route(),
        "deviceLost": device.device_is_lost(),
        "diagnosticSubmissionFault": diagnostic_submission_fault,
        "attentionForward": {
            "generic": attention_forward.generic,
            "rowPacked": attention_forward.row_packed,
            "short": attention_forward.short,
            "total": attention_forward.total(),
        },
        "memory": memory,
        "arena": arena,
        "pendingClear": clears,
        "memoryBudget": budget,
    });
    #[cfg(feature = "diagnostics")]
    if let Some(object) = snapshot.as_object_mut() {
        object.insert(
            "deviceLostSimulated".to_string(),
            json!(device.device_loss_is_simulated()),
        );
    }
    snapshot
}

fn trace_summary(trace: &Value) -> Value {
    use std::collections::{BTreeMap, BTreeSet};
    let mut shaders: BTreeMap<String, usize> = BTreeMap::new();
    let mut modules = BTreeSet::new();
    let mut pipelines = BTreeSet::new();
    let mut descriptor_sets = BTreeSet::new();
    let mut command_buffers = BTreeSet::new();
    let mut items = 0usize;
    if let Some(completed) = trace["completed"].as_array() {
        items = completed.len();
        for item in completed {
            if let Some(shader) = item["shader"].as_str() {
                *shaders.entry(shader.to_string()).or_default() += 1;
            }
            for (key, set) in [
                ("module", &mut modules),
                ("pipeline", &mut pipelines),
                ("descriptorSet", &mut descriptor_sets),
                ("commandBuffer", &mut command_buffers),
            ] {
                if let Some(value) = item[key].as_u64() {
                    set.insert(value);
                }
            }
        }
    }
    let mut rows: Vec<(String, usize)> = shaders.into_iter().collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let shader_counts = rows
        .into_iter()
        .map(|(shader, dispatches)| (shader, json!(dispatches)))
        .collect::<serde_json::Map<String, Value>>();
    json!({
        "dispatches": items,
        "dropped": trace["dropped"],
        "uniqueModules": modules.len(),
        "uniquePipelines": pipelines.len(),
        "uniqueDescriptorSets": descriptor_sets.len(),
        "uniqueCommandBuffers": command_buffers.len(),
        "shaderDispatches": shader_counts,
    })
}

fn worker(request: String, qualification: bool) -> Result<Value> {
    let q: Value = jobs::parse_request(&request)?;
    let op = string(&q, "op")?;
    studio_training::set_timeline_observer(cancel_timeline::stage);
    hierarchos_vulkan::set_completion_lifecycle_observer(cancel_timeline::completion_event);
    jobs::admit_request(&q, op, qualification)?;
    ensure!(
        std::arch::is_aarch64_feature_detected!("fp16"),
        "This arm64 build requires CPU FP16 instructions for the PEFT dependency"
    );
    if op == "validate" {
        return jobs::inspect(Path::new(string(&q, "model")?), true);
    }
    if op == "release" {
        // Drop the session-scoped tokenizer parse and resident inference graph
        // on request. The application calls this when a model or session is
        // replaced; process death also releases them.
        return Ok(jobs::release_session_state());
    }
    if op == "trimPool" {
        // Release pooled staging-buffer retention on the resident device
        // without dropping the resident graph.
        return Ok(jobs::trim_resident_buffer_pool());
    }
    if op == "residentState" {
        // Read-only retained-resource snapshot (resident inference/training,
        // staging pools, caches, pending/deferred release state).
        return Ok(jobs::resident_state_report());
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_release_state" {
        // Check-harness only: read the last release observation (pre-drop
        // snapshots, weak ownership and drop-owner device teardown records).
        // Production builds compile no handler and never call this op.
        return Ok(jobs::diagnostic_release_state());
    }
    if let Some(result) = jobs::hf_contract(&q, op) {
        return result;
    }
    if op == "capabilities" {
        // Authoritative package capability report. Metadata and the shared
        // backend config parser only; no GPU job is started and no fixed
        // architecture list is kept in the application.
        return jobs::capabilities(&q);
    }
    if op == "adapter_check" {
        // Shared portable adapter identity verification. Desktop Studio uses
        // the same module, so both platforms apply equivalent semantics.
        return jobs::adapter_check(&q);
    }
    if op == "checkpoint_archive" {
        // Authoritative full-training archive member contract and base
        // identity check shared with Desktop Studio. Pure host metadata; no
        // Vulkan device is created.
        return jobs::checkpoint_archive(&q);
    }
    if op == "chat_template" {
        // Bounded template formatting for the private Studio chat route (used
        // by the application). It needs no Vulkan device.
        return jobs::render_chat(&q);
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_outcome_contract" {
        // Check-harness only: serialize the authoritative native outcome
        // producer for every supported shape. The checks build compares these
        // objects with shared/studio_outcome_contract.json and parses them with
        // the Java outcome parser, so producer and parser cannot drift.
        use crate::studio_training::{
            committed_safe_boundary_stop, safe_boundary_stop_uncommitted, thermal_hard_stop,
            thermal_pause_stop, user_cancellation, PublicationCancellation, StopCheckpoint,
        };
        let committed_path =
            "/data/user/0/dev.hierarchos.unified.studio/files/checkpoints/step-5";
        let committed_identity =
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let cases = vec![
            ("completed", completed_outcome()),
            ("genuine_failure", failed_outcome()),
            ("user_cancellation", stop_outcome(&user_cancellation())),
            (
                "publication_cancellation_before_publish",
                stop_outcome(&anyhow::Error::new(PublicationCancellation::BeforePublish)),
            ),
            (
                "publication_cancellation_after_rename",
                stop_outcome(&anyhow::Error::new(PublicationCancellation::AfterRename)),
            ),
            (
                "safe_boundary_committed",
                stop_outcome(&committed_safe_boundary_stop(
                    5,
                    3,
                    StopCheckpoint {
                        path: committed_path.to_string(),
                        identity: committed_identity.to_string(),
                        optimizer_committed: true,
                        complete_content: true,
                    },
                )),
            ),
            (
                "safe_boundary_committed_continuation_withheld",
                stop_outcome(&committed_safe_boundary_stop(
                    5,
                    3,
                    StopCheckpoint {
                        path: committed_path.to_string(),
                        identity: committed_identity.to_string(),
                        optimizer_committed: false,
                        complete_content: true,
                    },
                )),
            ),
            (
                "safe_boundary_uncommitted",
                stop_outcome(&safe_boundary_stop_uncommitted(4, 2)),
            ),
            ("thermal_pause", stop_outcome(&thermal_pause_stop())),
            ("thermal_hard_stop", stop_outcome(&thermal_hard_stop())),
        ];
        return Ok(json!({
            "cases": cases
                .into_iter()
                .map(|(name, outcome)| json!({"name": name, "outcome": outcome}))
                .collect::<Vec<_>>()
        }));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_android_shard_admission" {
        // Check-harness only: run the production Android shard-index admission
        // function over one shared golden fixture's raw index text.
        let text = q["indexText"]
            .as_str()
            .context("diagnostic_android_shard_admission requires string indexText")?;
        if text.len() > 16 << 20 {
            return Ok(json!({"accepted": false, "error": "Shard index exceeds its size limit"}));
        }
        return Ok(jobs::diagnostic_android_shard_admission(text.as_bytes()));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_cancel_wait_trace" {
        // Check-harness only: enable the shared completion-lifecycle observer
        // that attributes actual GPU completion waits and retirements to the
        // active job timeline. Production leaves it disabled.
        let enabled = q["enabled"]
            .as_bool()
            .context("diagnostic_cancel_wait_trace requires boolean enabled")?;
        hierarchos_vulkan::set_completion_lifecycle_observer_enabled(enabled);
        return Ok(json!({"diagnosticCancelWaitTrace": enabled}));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_attention_forward_policy" {
        // Check-harness only: scoped typed attention-forward policy override.
        // Production builds compile no handler and reject the operation in the
        // request-admission allowlist. Callers reset to automatic in a finally
        // path so no job can inherit a diagnostic route.
        let route = q["route"].as_str().unwrap_or("automatic");
        let policy = hierarchos_vulkan::AttentionForwardPolicy::parse(route)
            .ok_or_else(|| anyhow!("Unknown diagnostic attention-forward route {route:?}"))?;
        let applied = hierarchos_vulkan::set_attention_forward_policy_diagnostic_override(
            (policy != hierarchos_vulkan::AttentionForwardPolicy::Automatic).then_some(policy),
        );
        return Ok(json!({"diagnosticAttentionForwardPolicy": applied.label()}));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_projection_forward_policy" {
        // Check-harness only: scoped typed projection-forward policy override.
        // Production builds compile no handler and reject the op. Callers reset
        // to automatic in a finally path so no job inherits a diagnostic route.
        let route = q["route"].as_str().unwrap_or("automatic");
        let policy = hierarchos_vulkan::ProjectionForwardPolicy::parse(route)
            .ok_or_else(|| anyhow!("Unknown diagnostic projection-forward route {route:?}"))?;
        let applied = hierarchos_vulkan::set_projection_forward_policy_diagnostic_override(
            (policy != hierarchos_vulkan::ProjectionForwardPolicy::Automatic).then_some(policy),
        );
        return Ok(json!({"diagnosticProjectionForwardPolicy": applied.label()}));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_projection_forward_matrix" {
        // Check-harness only: run the data-driven projection selector and
        // exactness matrix on the admitted Android device.
        let devices = VulkanDevice::enumerate_compute_devices()?;
        let mut selected = None;
        for info in devices {
            if let Ok(device) = VulkanDevice::new_with_index(info.index) {
                if android::admit(&device).is_ok() {
                    selected = Some(device);
                    break;
                }
            }
        }
        let device = selected.context("No admitted Qualcomm Adreno 830")?;
        return hierarchos_vulkan::projection_forward_probe_matrix(&device);
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_attention_forward_matrix" {
        // Check-harness only: run the data-driven selector/equivalence matrix
        // on the admitted Android device. Production builds reject the op.
        let devices = VulkanDevice::enumerate_compute_devices()?;
        let mut selected = None;
        for info in devices {
            if let Ok(device) = VulkanDevice::new_with_index(info.index) {
                if android::admit(&device).is_ok() {
                    selected = Some(device);
                    break;
                }
            }
        }
        let device = selected.context("No admitted Qualcomm Adreno 830")?;
        return hierarchos_vulkan::attention_forward_probe_matrix(&device);
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_attention_backward_route" {
        // Check-harness only: select the attention-backward route for a
        // same-candidate A/B measurement. The application never sends this
        // operation; the production default and the documented environment
        // opt-out are unchanged.
        let route = match q["route"].as_str().unwrap_or("default") {
            "scalar" => Some(false),
            "two_pass" => Some(true),
            "default" => None,
            other => {
                return Err(anyhow!("Unknown diagnostic attention backward route {other:?}"))
            }
        };
        let applied = hierarchos_vulkan::set_attention_backward_two_pass_diagnostic_override(route);
        return Ok(json!({
            "diagnosticAttentionBackwardRoute": match applied {
                Some(false) => "scalar",
                Some(true) => "two_pass",
                None => "default",
            },
        }));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_linear_input_grad_route" {
        // Check-harness only: select the linear input-gradient route for a
        // same-candidate A/B measurement. The application never sends this
        // operation; the production default and the documented environment
        // opt-out are unchanged.
        let route = match q["route"].as_str().unwrap_or("default") {
            "tile16" => Some(false),
            "tile32" => Some(true),
            "default" => None,
            other => {
                return Err(anyhow!("Unknown diagnostic linear input grad route {other:?}"))
            }
        };
        let applied = hierarchos_vulkan::set_linear_input_grad_tile_diagnostic_override(route);
        return Ok(json!({
            "diagnosticLinearInputGradRoute": match applied {
                Some(false) => "tile16",
                Some(true) => "tile32",
                None => "default",
            },
        }));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_publication_fault" {
        // Check-harness only: arm one fault at a real boundary of the native
        // optimizer checkpoint-publication transaction. The next publication
        // consumes it inside the production `publish_checkpoint` path. The
        // real native cancellation hook is registered so cancellation
        // boundaries set the actual worker stop signal.
        let name = q["fault"].as_str().unwrap_or("none");
        let armed = crate::studio_training::set_diagnostic_publication_fault(name)?;
        crate::studio_training::set_diagnostic_publication_cancel_hook(Some(cancel_active_job));
        return Ok(json!({"diagnosticPublicationFault": name, "armed": armed}));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_device_loss_control" {
        // Check-harness only: simulated terminal device loss with real
        // in-flight GPU work, refusal of later submissions, safe retirement on
        // the live teardown path, and recovery on a new device/session.
        return hierarchos_vulkan::diagnostic_device_loss_control();
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_admission_barrier" {
        // Check-harness only: arm one deterministic private-package admission
        // barrier so a replacement can land at a fixed phase without timing.
        return jobs::arm_admission_barrier(&q);
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_deferred_wait_ownership" {
        // Check-harness only: real deferred-wait boundary with an injected
        // wait failure, retained registration/resources, later successful
        // drain and subsequent valid execution on the same device.
        return hierarchos_vulkan::diagnostic_deferred_wait_ownership_control();
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_submission_fault" {
        // Check-harness only: arm one one-shot queue-submission or completion
        // wait fault. The next matching real submission boundary consumes it.
        let name = q["fault"].as_str().unwrap_or("none");
        let armed = if name.is_empty() || name == "none" {
            hierarchos_vulkan::set_diagnostic_submission_fault(None)?
        } else {
            hierarchos_vulkan::set_diagnostic_submission_fault(Some(name))?
        };
        return Ok(json!({
            "diagnosticSubmissionFault": if armed { name } else { "none" },
            "armed": armed,
            "simulated": armed,
        }));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_dataset_index_contract" {
        // Check-harness only: native producer name for the shared dataset
        // index filename contract fixture.
        let pid = q["pid"]
            .as_u64()
            .context("diagnostic_dataset_index_contract requires pid")? as u32;
        let field_len = q["field_len"]
            .as_u64()
            .context("diagnostic_dataset_index_contract requires field_len")? as usize;
        let stamp: u128 = q["stamp"]
            .as_str()
            .context("diagnostic_dataset_index_contract requires string stamp")?
            .parse()
            .context("diagnostic_dataset_index_contract stamp is not an integer")?;
        return Ok(json!({
            "version": 1,
            "name": dataset_stream::dataset_index_file_name(pid, field_len, stamp),
        }));
    }
    #[cfg(feature = "diagnostics")]
    if op == "cancellation_timeline" {
        return Ok(cancel_timeline::report());
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_vulkan_completion_mode" {
        // Check-harness only: select the genuine fence-backed synchronous
        // completion route for a same-candidate A/B/C comparison. Detection of
        // the timeline hardware capability is unchanged; only the route this
        // process selects is switched. Production builds compile this branch
        // out and have no completion-route override.
        let mode = match q["mode"].as_str().unwrap_or("timeline") {
            "fence" | "fence-backed" | "fence_backed" => "fence",
            "timeline" | "default" => "timeline",
            other => {
                return Err(anyhow!("Unknown diagnostic Vulkan completion mode {other:?}"))
            }
        };
        if mode == "fence" {
            std::env::set_var("HIERARCHOS_VULKAN_COMPLETION_MODE", "fence");
        } else {
            std::env::remove_var("HIERARCHOS_VULKAN_COMPLETION_MODE");
        }
        return Ok(json!({"diagnosticVulkanCompletionMode": mode}));
    }
    #[cfg(feature = "diagnostics")]
    if op == "diagnostic_watchdog_async" {
        // Check-harness only: select the shared backend's deferred-wait
        // watchdog submission pipeline for a same-candidate A/B measurement.
        // The production default comes from the shared Android platform policy
        // (`WatchdogSubmissionPolicy`); "0" restores the original synchronous
        // per-slice wait for the baseline arm.
        let enabled = q["enabled"]
            .as_bool()
            .context("diagnostic_watchdog_async requires boolean enabled")?;
        std::env::set_var(
            "HIERARCHOS_VULKAN_WATCHDOG_ASYNC",
            if enabled { "1" } else { "0" },
        );
        return Ok(json!({"diagnosticWatchdogAsync": enabled}));
    }
    #[cfg(feature = "diagnostics")]
    if op == "loadstats" {
        return jobs::load_stats_session(&q);
    }
    let devices = VulkanDevice::enumerate_compute_devices()?;
    let mut inventory = vec![];
    let mut selected = None;
    for info in devices {
        match VulkanDevice::new_with_index(info.index) {
            Ok(device) => {
                let mut p = android::properties(&device);
                p["uuid"] = json!(info.device_uuid);
                p["driverUuid"] = json!(info.driver_uuid);
                if android::admit(&device).is_ok() && selected.is_none() {
                    selected = Some((device, p.clone()));
                }
                inventory.push(p);
            }
            Err(err) => inventory.push(json!({"name":info.name,"error":err.to_string()})),
        }
    }
    if op == "inspect" {
        return Ok(json!({"devices":inventory,"ready":selected.is_some()}));
    }
    ensure!(
        cfg!(debug_assertions),
        "Unqualified GPU jobs are unavailable in release builds"
    );
    let (device, identity) = selected.context("No admitted Qualcomm Adreno 830")?;
    let _ = android::take_trace();
    cancelled()?;
    if let Some(path) = q["traceFile"].as_str() {
        android::capture_to(Path::new(path))?;
    }
    let profile_requested = q["profile"] == true;
    if profile_requested {
        jobs::reset_admission_stats();
    }
    // A request either reuses the resident graph, which is owned by the device
    // that built it, or builds its own graph on this worker's device. Capture a
    // baseline on each candidate before execution, then report from the device
    // the request actually used: counters from two different devices cannot be
    // subtracted.
    let resident_before = profile_requested.then(jobs::resident_device).flatten();
    let resident_before_snapshot = resident_before
        .as_ref()
        .map(profile_snapshot)
        .unwrap_or(Value::Null);
    let worker_before_snapshot = if profile_requested {
        profile_snapshot(&device)
    } else {
        Value::Null
    };
    // Only profile-enabled requests pay for the wall-clock sample. Ordinary
    // execution still reports the exact peak live bytes and dispatch trace
    // contract; the elapsed sample exists only inside the opt-in profile
    // object below.
    //
    // Profile requests also enable the shared scheduler's timestamp-query
    // collection when the selected queue family reports timestampValidBits.
    // The writes ride in the existing command buffers (no added waits), and
    // the counters are read after each submission retires, so the profile
    // separates GPU execution time from host preparation and submission.
    let gpu_timestamps_supported = android::properties(&device)["queueTimestampValidBits"]
        .as_u64()
        .unwrap_or(0)
        > 0;
    let gpu_timestamp_collection = profile_requested && gpu_timestamps_supported;
    if gpu_timestamp_collection {
        // A resident training continuation records through the session's own
        // device view; enable collection there as well as on the worker view.
        if let Some(resident) = resident_before.as_ref() {
            resident.set_scheduler_kernel_timestamp_collection_enabled(true);
        }
        device.set_scheduler_kernel_timestamp_collection_enabled(true);
    }
    let profile_session = profile_requested
        .then(hierarchos_vulkan::profile::ProfileSession::start);
    let execute_started = profile_requested.then(std::time::Instant::now);
    let payload = jobs::execute(&q, op, &device, qualification);
    cancel_timeline::terminal();
    let execute_wall_seconds = execute_started.map(|started| started.elapsed().as_secs_f64());
    // `session.hit` is present only when the request ran on the retained graph.
    // Every other request (fresh build, streamed, adapter, training, lab) ran
    // on this worker's device, even when an unrelated resident graph exists.
    let resident_hit = payload
        .as_ref()
        .ok()
        .and_then(|value| value.pointer("/session/hit"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let report_device = if resident_hit {
        resident_before
            .clone()
            .unwrap_or_else(|| device.clone())
    } else {
        device.clone()
    };
    if gpu_timestamp_collection {
        // Completed submissions carry their timestamp-query profiles until the
        // arena reaps them. Reap now, while the attribution session is still
        // enabled, so GPU intervals are attributed to operation classes instead
        // of being dropped after the profile snapshot.
        let _ = report_device.submission_arena_stats();
    }
    let attribution = profile_session
        .map(hierarchos_vulkan::profile::ProfileSession::finish)
        .unwrap_or(Value::Null);
    if gpu_timestamp_collection {
        device.set_scheduler_kernel_timestamp_collection_enabled(false);
        if let Some(resident) = resident_before.as_ref() {
            resident.set_scheduler_kernel_timestamp_collection_enabled(false);
        }
    }
    let trace = android::take_trace();
    let profile_trace = profile_requested.then(|| trace_summary(&trace));
    let profile_before = if resident_hit {
        resident_before_snapshot
    } else {
        worker_before_snapshot
    };
    let peak = report_device.memory_stats()?.peak_live_buffer_bytes;
    let mut response =
        json!({"physical":identity,"trace":trace,"peakBytes":peak,"qualified":false});
    #[cfg(feature = "diagnostics")]
    if q["operands"] == true {
        // Drain even on a failed job so a reused worker retains no probe buffers.
        let bindings = android::take_operands()?;
        if payload.is_ok() {
            if q.get("operandWindow").is_some() {
                ensure!(bindings.as_array().is_some_and(|rows| !rows.is_empty()),
                    "Backward operand trigger did not execute");
            }
            response["operands"] = bindings;
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        // The status describes whether the window opened, closed at its boundary
        // or stopped on its budget. It never carries tensor words.
        response["operandStatus"] = android::take_operand_status();
    }
    // Studio responses omit the dispatch trace unless the caller explicitly
    // requests it (the sealed runner's boundary probes do).
    if cfg!(feature = "studio") && q["includeTrace"] != true {
        response.as_object_mut().unwrap().remove("trace");
    }
    let dispatch_count = trace["completed"].as_array().map_or(0, Vec::len);
    match payload {
        Ok(mut value) => {
            if let Some(inference) = value.get_mut("inference").and_then(|v| v.as_object_mut()) {
                inference
                    .entry("vulkanDispatches")
                    .or_insert_with(|| json!(dispatch_count));
            }
            if let Some(timings) = value.get_mut("timings").and_then(Value::as_object_mut) {
                timings
                    .entry("dispatchCount")
                    .or_insert_with(|| json!(dispatch_count));
            }
            response["result"] = value;
            response["outcome"] = completed_outcome();
        }
        Err(e) => {
            let text = format!("{e:#}");
            log_internal_failure(op, &text);
            response["error"] = json!(text);
            response["outcome"] = stop_outcome(&e);
        }
    }
    if profile_requested {
        let host = jobs::host_memory();
        response["profile"] = json!({
            "executeWallSeconds": execute_wall_seconds.unwrap_or(0.0),
            "hostPeakRssKb": host.map(|m| m.0),
            "hostRssKb": host.map(|m| m.1),
            "before": profile_before,
            "after": profile_snapshot(&report_device),
            "resident": jobs::resident_device_status(),
            "traceSummary": profile_trace,
            "gpuTimestampCollection": gpu_timestamp_collection,
            "gpuTimestampSupported": gpu_timestamps_supported,
            "admission": jobs::admission_stats(),
            "attribution": attribution,
        });
    }
    let timeline_report = cancel_timeline::report();
    if !timeline_report.is_null() {
        response["cancelTimeline"] = timeline_report;
    }
    Ok(response)
}

fn run(request: String, qualification: bool) -> Result<Value> {
    let parsed: Value = jobs::parse_request(&request)?;
    let op = parsed["op"].as_str().unwrap_or("");
    // Enforce the production admission policy before the active-job branch.
    // The deferred `release` fast path returned before `worker()` ran, so an
    // invalid release request sent while the job lock was held could bypass
    // the allowlist. The worker repeats this validation on the normal path.
    jobs::admit_request(&parsed, op, qualification)?;
    let guard = match JOB.try_lock() {
        Ok(guard) => guard,
        Err(_) => {
            if op == "release" {
                // The job lock is held by an active worker. Never drop a
                // release request: record it first, then try to honor it right
                // away if the worker finished in between. If the lock is
                // still held, the record is durable and the lock owner honors
                // it at its next boundary (job entry, worker boundary or
                // post-drop check), so no request can stay pending with no
                // job left to notice it.
                let reason = parsed["reason"]
                    .as_str()
                    .unwrap_or("release requested while a native job was active")
                    .to_owned();
                if jobs::mark_pending_release(&reason) {
                    schedule_deferred_release_honor();
                }
                if let Ok(_late) = JOB.try_lock() {
                    if let Some(mut release) = honor_pending_release() {
                        if let Some(object) = release.as_object_mut() {
                            object.insert("deferredRelease".into(), json!(true));
                            object.insert("deferredReleaseRequestedReason".into(), json!(reason));
                            object.insert(
                                "residentInference".into(),
                                jobs::resident_device_status(),
                            );
                            object.insert("outcome".into(), completed_outcome());
                        }
                        return Ok(release);
                    }
                }
                return Ok(json!({
                    "deferredRelease": true,
                    "pendingRelease": true,
                    "reason": reason,
                    "residentInference": jobs::resident_device_status(),
                    "outcome": completed_outcome(),
                }));
            }
            return Err(anyhow!("A native job is already active"));
        }
    };
    // A release may have been marked after the previous job's boundary check
    // (for example while that job was returning). No worker runs while this
    // thread holds `guard`, so honor it now before this job can touch any
    // retained resource.
    honor_pending_release();
    // A stop may arrive between Java dequeuing and JNI entry. Never clear
    // another thread's request here. Each queued job has its own ID.
    let id = parsed["jobId"].as_u64().unwrap_or(0);
    ACTIVE.store(id, Ordering::Release);
    // Reading the previous job's cancellation timeline is itself a native
    // job; it must not reset the record it is about to report.
    if op != "cancellation_timeline" {
        cancel_timeline::begin_job(id);
    }
    if let Err(error) = cancelled() {
        honor_pending_release();
        drop(guard);
        return Err(error);
    }
    report(json!({"state":"starting"}));
    // The shared constructor requires a larger stack than Android's Java or JNI default.
    let worker = match std::thread::Builder::new()
        .name("hierarchos-vulkan".into())
        // Driver-unsafe shaders must be excluded before pipeline creation.
        .stack_size(32 * 1024 * 1024)
        .spawn(move || worker(request, qualification))
    {
        Ok(worker) => worker,
        Err(error) => {
            honor_pending_release();
            drop(guard);
            return Err(anyhow!("Start native worker: {error}"));
        }
    };
    let joined = worker
        .join()
        .map_err(|_| anyhow!("Native job panicked and was discarded"));
    // Honor a deferred release at the earliest safe boundary. The worker
    // thread has finished (or panicked) and the job lock is still held, so no
    // GPU work from this job is outstanding and no new job can start until
    // every retained resource has been dropped.
    let deferred = honor_pending_release();
    drop(guard);
    // Every successful reply carries the structured completed outcome, including
    // operations that return before the GPU payload wrapper in `worker`.
    let mut result = joined.and_then(|inner| inner).map(|mut value| {
        if let Some(object) = value.as_object_mut() {
            object
                .entry("outcome")
                .or_insert_with(completed_outcome);
        }
        value
    });
    if let Some(release) = deferred {
        if let Ok(response) = result.as_mut() {
            if let Some(object) = response.as_object_mut() {
                object.insert("deferredRelease".into(), release);
            }
        }
    }
    // A release can arrive in the small window between the boundary check
    // above and dropping `guard`. If the lock is free, honor it now and
    // attach the receipt. If a new job already took the lock, that job's
    // entry check honors the pending release before it starts.
    if jobs::pending_release() {
        if let Ok(_late) = JOB.try_lock() {
            if let Some(release) = honor_pending_release() {
                if let Ok(response) = result.as_mut() {
                    if let Some(object) = response.as_object_mut() {
                        object.insert("deferredRelease".into(), release);
                    }
                }
            }
        }
    }
    result
}

/// Must be called with the job lock held (or while the caller owns the job
/// boundary), so no worker thread can reference retained GPU resources.
fn honor_pending_release() -> Option<Value> {
    jobs::pending_release().then(jobs::release_session_state)
}

/// Guarantee eventual honor of a deferred release request. A release that could
/// not acquire the job lock records its request and starts this coordinator
/// once. The coordinator blocks on the same job lock every job holds; as soon
/// as the active job finishes it releases every retained resource, and it keeps
/// looping while later requests are marked. This closes every window in which a
/// request could be marked after a job's last boundary check and stay pending
/// with no actor left to honor it. The job threads still honor at entry and at
/// the worker boundary for prompt release.
fn schedule_deferred_release_honor() {
    let spawned = std::thread::Builder::new()
        .name("hierarchos-release".into())
        .spawn(|| {
            while jobs::deferred_release_coordinator_has_work() {
                let guard = JOB.lock().unwrap_or_else(|e| e.into_inner());
                let _ = honor_pending_release();
                drop(guard);
            }
        });
    if spawned.is_err() {
        jobs::abandon_deferred_release_coordinator();
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_hierarchos_unified_Native_run(
    mut env: JNIEnv,
    _: JClass,
    input: JString,
) -> jstring {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<Value> {
        let req: String = env.get_string(&input)?.into();
        ensure!(req.len() <= 1_048_576, "Job request too large");
        // Application JNI admits diagnostic operations and fields only in a
        // checks build compiled with the explicit `diagnostics` feature.
        run(req, cfg!(feature = "diagnostics"))
    }));
    let answer = match result {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => json!({"error":format!("{e:#}"),"outcome":stop_outcome(&e)}),
        Err(_) => json!({"error":"JNI boundary panic","outcome":failed_outcome()}),
    };
    env.new_string(answer.to_string())
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub extern "system" fn Java_dev_hierarchos_unified_Native_cancel(_: JNIEnv, _: JClass, id: jni::sys::jlong) {
    if id > 0 {
        cancel_timeline::request(id as u64);
        STOP.store(id as u64, Ordering::Release);
    }
}
#[no_mangle]
pub extern "system" fn Java_dev_hierarchos_unified_Native_progress(
    env: JNIEnv,
    _: JClass,
) -> jstring {
    let s = PROGRESS.lock().unwrap_or_else(|e| e.into_inner());
    env.new_string(&*s)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// Standalone debug runner uses the APK library verbatim, without installing a package.
/// No native handles, caller pointers or ownership transfers cross this boundary.
#[cfg(debug_assertions)]
#[no_mangle]
pub extern "C" fn hierarchos_qualify() -> i32 {
    use std::io::{Read, Write};
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let mut request = String::new();
        std::io::stdin()
            .take(1_048_577)
            .read_to_string(&mut request)?;
        ensure!(request.len() <= 1_048_576, "Request too large");
        let answer = match run(request, true) {
            Ok(value) => value,
            Err(e) => json!({"error":format!("{e:#}"),"outcome":stop_outcome(&e)}),
        };
        let mut stdout = std::io::stdout().lock();
        serde_json::to_writer(&mut stdout, &answer)?;
        stdout.flush()?;
        Ok(())
    }));
    if matches!(result, Ok(Ok(()))) {
        0
    } else {
        1
    }
}
