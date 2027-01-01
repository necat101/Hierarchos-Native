use super::*;
use crate::chat_template::{parse_tokenizer_config, ChatMessage, ChatTemplate, ChatMetadata};
use hierarchos_inference::forward_schema::{
    parse_forward_request, reject_forward_only_fields,
};
use hierarchos_inference::{
    HierarchosModel, ModelConfig, PackageSnapshot, RuntimeStateSnapshot, SessionCache,
    SnapshotLookup, SnapshotRequest, VerifiedSnapshotCache,
};
use hierarchos_vulkan::{
    AdamWHyperParams, CpuAdamWHyperParams,
    HierarchosLabeledSequenceObjective,
    HierarchosRawTokenLabeledSequenceInput,
    HierarchosTokenTapeUpdateMode, HierarchosTrainingGraph,
    VulkanDevice, VulkanMemoryStats,
    VulkanTransformer as Graph,
    VulkanSeq2SeqTransformer, VulkanTransformerConfig as Config,
    VulkanTransformerGenerationConfig,
    phi_cpu_adamw_hyperparams, phi_cpu_adamw_selection,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use tokenizers::Tokenizer;
use crate::dataset_stream::{Dataset as StreamDataset, Options as DatasetOptions, RowCache};

#[cfg(feature = "diagnostics")]
mod seeded;
mod studio;
// `image`, `image_probe` and `projected` stay compiled with the dev profile
// assertions because the frozen qualification campaign drives them through the
// external `hierarchos_qualify` entry on the production native. JNI admission
// below rejects them for the production application.
#[cfg(debug_assertions)]
mod image;
#[cfg(debug_assertions)]
mod image_probe;
#[cfg(feature = "diagnostics")]
mod optimizer_probe;
#[cfg(debug_assertions)]
mod projected;

#[cfg(feature = "diagnostics")]
const PROBE: &[u8] = include_bytes!("../shaders/silu_mul.spv");

// Diagnostic counters for the tokenizer asset. They are incremented on the real
// read path, so a duplicated read changes the measured number instead of being
// assumed away. Reporting is gated on `HIERARCHOS_LOAD_STATS` and writes one
// stderr line, so ordinary job output and behaviour are unchanged.
static TOKENIZER_OPENS: AtomicU64 = AtomicU64::new(0);
static TOKENIZER_BYTES: AtomicU64 = AtomicU64::new(0);
static TOKENIZER_PARSES: AtomicU64 = AtomicU64::new(0);

fn load_stats_enabled() -> bool {
    std::env::var_os("HIERARCHOS_LOAD_STATS").is_some()
}

/// Operating-system read accounting, which is not the same as a logical read
/// call: `syscr` counts read syscalls and `rchar` counts bytes the kernel moved.
fn proc_io() -> Option<(u64, u64, u64)> {
    let text = fs::read_to_string("/proc/self/io").ok()?;
    let mut syscr = 0u64;
    let mut rchar = 0u64;
    let mut read_bytes = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let value = parts
            .next()
            .and_then(|raw| raw.parse::<u64>().ok())
            .unwrap_or(0);
        match key {
            "syscr:" => syscr = value,
            "rchar:" => rchar = value,
            "read_bytes:" => read_bytes = value,
            _ => {}
        }
    }
    Some((syscr, rchar, read_bytes))
}

#[derive(Clone, Copy, Default)]
struct TokenizerCosts {
    opens: u64,
    bytes: u64,
    read_micros: u64,
    parse_micros: u64,
    parses: u64,
    hits: u64,
}

fn report_load_stats(
    phase: &str,
    checkpoint: (usize, u64),
    tokenizer: Option<TokenizerCosts>,
    validate_micros: u64,
    io_before: Option<(u64, u64, u64)>,
) {
    if !load_stats_enabled() {
        return;
    }
    let io_after = proc_io();
    let io = match (io_before, io_after) {
        (Some(before), Some(after)) => json!({
            "syscr": after.0.saturating_sub(before.0),
            "rchar": after.1.saturating_sub(before.1),
            "readBytes": after.2.saturating_sub(before.2)
        }),
        _ => Value::Null,
    };
    let memory = host_memory();
    eprintln!(
        "LOADSTATS {}",
        json!({
            "schema": 1,
            "phase": phase,
            "checkpoint": {"opens": 1, "bytes": checkpoint.0, "readMicros": checkpoint.1},
            "tokenizer": tokenizer.map(|c| json!({
                "opens": c.opens,
                "bytes": c.bytes,
                "logicalReads": c.opens,
                "readMicros": c.read_micros,
                "parseMicros": c.parse_micros
            })),
            "parses": tokenizer.map(|c| c.parses),
            "cacheHits": tokenizer.map(|c| c.hits),
            "hostPeakRssKb": memory.map(|m| m.0),
            "hostRssKb": memory.map(|m| m.1),
            "validateMicros": validate_micros,
            "osIO": io,
            "note": "logicalReads counts asset reads; osIO counts kernel reads"
        })
    );
}

/// Peak and current resident set size of this process, in kibibytes.
/// The standalone runner is one process per call, so its high-water mark is a
/// per-operation measurement; the application process is not.
pub(super) fn host_memory() -> Option<(u64, u64)> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    let mut peak = 0u64;
    let mut rss = 0u64;
    for line in text.lines() {
        let value = line
            .split_once(':')
            .and_then(|(_, rest)| rest.trim().split_whitespace().next())
            .and_then(|word| word.parse::<u64>().ok());
        match value {
            Some(kib) if line.starts_with("VmHWM:") => peak = kib,
            Some(kib) if line.starts_with("VmRSS:") => rss = kib,
            _ => {}
        }
    }
    Some((peak, rss))
}

fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let m = path
        .symlink_metadata()
        .with_context(|| format!("Missing {}", path.display()))?;
    ensure!(
        m.is_file() && m.len() > 0 && m.len() <= limit,
        "Invalid file or size: {}",
        path.display()
    );
    let bytes = fs::read(path)?;
    if path.file_name().and_then(|name| name.to_str()) == Some("tokenizer.json") {
        TOKENIZER_OPENS.fetch_add(1, Ordering::Relaxed);
        TOKENIZER_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    }
    Ok(bytes)
}
/// One parsed tokenizer for the life of the process, keyed by the digest of the
/// exact bytes it was built from. The shared `SessionCache` enforces the bound:
/// capacity one, a failed build clears the slot, and `release_session_state`
/// drops it on request. The bytes are still re-read on every job, so a changed
/// asset is detected and replaced, never served under a stale key.
static TOKENIZER_CACHE: SessionCache<Tokenizer> = SessionCache::new();

/// Bounded, content-addressed cache of verified immutable job snapshots.
/// External files are re-read and re-hashed on every admission; a hit only
/// reuses the already verified private snapshot after revalidating it.
static SNAPSHOT_CACHE: VerifiedSnapshotCache = VerifiedSnapshotCache::new();

/// Bounded cache of verified internally-owned private packages.
///
/// The Studio importer publishes each private package as an owner-only
/// content-addressed directory under `files/models/<identity>` by one atomic
/// rename, and the serialized worker never replaces a published member.
/// Reusing the verified identity across jobs still requires positive evidence
/// that the exact same filesystem generation is in place: the package
/// directory and every member keep the same device, inode, size, mtime and
/// ctime observed before and after admission, are owned by this process uid,
/// and carry no group or other write permission. A member added, removed,
/// replaced or edited in place changes that generation (in-place edits change
/// ctime even when size and mtime are preserved), which drops the record and
/// forces full authoritative `inspect_package` validation. Packages that fail
/// the ownership contract are never cached and always use full validation.
/// `release_session_state` clears the record with the other session state.
#[derive(Clone, PartialEq, Eq)]
struct PackageMemberStamp {
    name: String,
    dev: u64,
    ino: u64,
    len: u64,
    mtime_s: i64,
    mtime_ns: i64,
    ctime_s: i64,
    ctime_ns: i64,
    mode: u32,
    uid: u32,
}

#[derive(Clone, PartialEq, Eq)]
struct PackageGeneration {
    dir_dev: u64,
    dir_ino: u64,
    dir_mtime_s: i64,
    dir_mtime_ns: i64,
    dir_ctime_s: i64,
    dir_ctime_ns: i64,
    members: Vec<PackageMemberStamp>,
}

struct VerifiedPrivatePackage {
    dir: PathBuf,
    expected: String,
    generation: PackageGeneration,
    meta: Value,
    tokenizer: Option<Arc<Tokenizer>>,
    tokenizer_digest: Option<String>,
}

static VERIFIED_PRIVATE_PACKAGE: std::sync::Mutex<Option<VerifiedPrivatePackage>> =
    std::sync::Mutex::new(None);
static ADMISSION_PRIVATE_HITS: AtomicU64 = AtomicU64::new(0);
static ADMISSION_PRIVATE_MISSES: AtomicU64 = AtomicU64::new(0);
static ADMISSION_PRIVATE_UNCACHEABLE: AtomicU64 = AtomicU64::new(0);
static ADMISSION_HASHED_BYTES: AtomicU64 = AtomicU64::new(0);
static ADMISSION_HASH_MICROS: AtomicU64 = AtomicU64::new(0);

/// Reset the per-profile admission counters before a profiled job.
pub(super) fn reset_admission_stats() {
    ADMISSION_PRIVATE_HITS.store(0, Ordering::Relaxed);
    ADMISSION_PRIVATE_MISSES.store(0, Ordering::Relaxed);
    ADMISSION_PRIVATE_UNCACHEABLE.store(0, Ordering::Relaxed);
    ADMISSION_HASHED_BYTES.store(0, Ordering::Relaxed);
    ADMISSION_HASH_MICROS.store(0, Ordering::Relaxed);
    TOKENIZER_OPENS.store(0, Ordering::Relaxed);
    TOKENIZER_BYTES.store(0, Ordering::Relaxed);
    TOKENIZER_PARSES.store(0, Ordering::Relaxed);
}

/// Admission counters reported in the profile object: cache outcomes, whether
/// the retained record is populated, and the bytes and time spent in model
/// checkpoint inspection during this profiled job.
pub(super) fn admission_stats() -> Value {
    let populated = VERIFIED_PRIVATE_PACKAGE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some();
    json!({
        "privatePackageCache": {
            "capacity": 1,
            "populated": populated,
            "hits": ADMISSION_PRIVATE_HITS.load(Ordering::Relaxed),
            "misses": ADMISSION_PRIVATE_MISSES.load(Ordering::Relaxed),
            "uncacheable": ADMISSION_PRIVATE_UNCACHEABLE.load(Ordering::Relaxed)
        },
        "inspection": {
            "checkpointBytes": ADMISSION_HASHED_BYTES.load(Ordering::Relaxed),
            "checkpointMicros": ADMISSION_HASH_MICROS.load(Ordering::Relaxed)
        },
        "tokenizerAssets": {
            "opens": TOKENIZER_OPENS.load(Ordering::Relaxed),
            "bytes": TOKENIZER_BYTES.load(Ordering::Relaxed),
            "parses": TOKENIZER_PARSES.load(Ordering::Relaxed)
        }
    })
}

/// Diagnostics-only deterministic admission barrier. Arming records one phase
/// and a release-file path; the next private-package admission that reaches
/// that phase publishes `admission_barrier` progress, writes `<readyFile>` and
/// waits until `<releaseFile>` exists (bounded by the timeout). The production
/// build compiles every hook out; it is a checks-native coordination primitive,
/// not a production request or a timing race.
#[cfg(feature = "diagnostics")]
#[derive(Clone)]
struct AdmissionBarrier {
    phase: String,
    ready_file: String,
    release_file: String,
    timeout_ms: u64,
}

#[cfg(feature = "diagnostics")]
static ADMISSION_BARRIER: std::sync::Mutex<Option<AdmissionBarrier>> =
    std::sync::Mutex::new(None);

#[cfg(feature = "diagnostics")]
pub(super) fn arm_admission_barrier(q: &Value) -> Result<Value> {
    let phase = string(q, "phase")?;
    ensure!(
        matches!(phase, "pre_hash" | "inspection" | "post_inspection" | "pre_cache_hit"),
        "diagnostic_admission_barrier phase is not supported"
    );
    let ready_file = string(q, "readyFile")?;
    let release_file = string(q, "releaseFile")?;
    let timeout_ms = q["timeoutMs"].as_u64().unwrap_or(5000).min(30000);
    *ADMISSION_BARRIER
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(AdmissionBarrier {
        phase: phase.to_owned(),
        ready_file: ready_file.to_owned(),
        release_file: release_file.to_owned(),
        timeout_ms,
    });
    Ok(json!({"admissionBarrier": phase, "armed": true}))
}

#[cfg(feature = "diagnostics")]
fn admission_barrier(phase: &str) {
    let armed = {
        let mut slot = ADMISSION_BARRIER.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_ref() {
            Some(barrier) if barrier.phase == phase => slot.take(),
            _ => None,
        }
    };
    let Some(barrier) = armed else { return };
    let _ = fs::write(&barrier.ready_file, b"ready");
    crate::report(json!({"phase": "admission_barrier", "barrier": phase}));
    let started = std::time::Instant::now();
    while !Path::new(&barrier.release_file).exists()
        && started.elapsed() < std::time::Duration::from_millis(barrier.timeout_ms)
    {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn admission_barrier(_phase: &str) {}

fn process_uid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt as _;
    fs::symlink_metadata(format!("/proc/{}", std::process::id()))
        .ok()
        .map(|meta| meta.uid())
}

/// Ownership admission for the in-process verified-identity cache: this
/// process owns the model library and package directory, and neither carries
/// group or other write permission.
fn private_package_owner(dir: &Path, library: &Path) -> Option<u32> {
    use std::os::unix::fs::MetadataExt as _;
    let uid = process_uid()?;
    for path in [library, dir] {
        let meta = fs::symlink_metadata(path).ok()?;
        if !meta.file_type().is_dir() || meta.uid() != uid || meta.mode() & 0o022 != 0 {
            return None;
        }
    }
    Some(uid)
}

/// Capture the current filesystem generation of the package directory and the
/// exact validated member list. Returns `None` on any ownership, type or
/// stat failure, which keeps the package on the full validation path.
fn capture_package_generation(dir: &Path, names: &[String], uid: u32) -> Option<PackageGeneration> {
    use std::os::unix::fs::MetadataExt as _;
    let dir_meta = fs::symlink_metadata(dir).ok()?;
    if !dir_meta.file_type().is_dir() || dir_meta.uid() != uid || dir_meta.mode() & 0o022 != 0 {
        return None;
    }
    let mut sorted: Vec<&String> = names.iter().collect();
    sorted.sort();
    sorted.dedup();
    if sorted.len() != names.len() {
        return None;
    }
    let mut members = Vec::with_capacity(sorted.len());
    for name in sorted {
        let meta = fs::symlink_metadata(dir.join(name)).ok()?;
        if !meta.file_type().is_file() || meta.uid() != uid || meta.mode() & 0o022 != 0 {
            return None;
        }
        members.push(PackageMemberStamp {
            name: name.clone(),
            dev: meta.dev(),
            ino: meta.ino(),
            len: meta.len(),
            mtime_s: meta.mtime(),
            mtime_ns: meta.mtime_nsec(),
            ctime_s: meta.ctime(),
            ctime_ns: meta.ctime_nsec(),
            mode: meta.mode(),
            uid: meta.uid(),
        });
    }
    Some(PackageGeneration {
        dir_dev: dir_meta.dev(),
        dir_ino: dir_meta.ino(),
        dir_mtime_s: dir_meta.mtime(),
        dir_mtime_ns: dir_meta.mtime_nsec(),
        dir_ctime_s: dir_meta.ctime(),
        dir_ctime_ns: dir_meta.ctime_nsec(),
        members,
    })
}

/// FP32 expanded parameter bytes from package metadata. Stored file bytes
/// (`meta["bytes"]`) are a separate field and must never substitute for this
/// value: a BF16/FP16 package expands to FP32 in device memory. Metadata from
/// an older build without the field is stale and never authorizes admission.
pub(super) fn model_fp32_weight_bytes(meta: &Value) -> Result<u64> {
    meta.get("fp32WeightBytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("Model memory metadata is stale; inspect the model again"))
}

fn mib_ceil(bytes: u64) -> u64 {
    bytes.saturating_add((1 << 20) - 1) >> 20
}

/// Plain-language memory refusal for Android training. The technical numbers
/// stay visible without exposing a Vulkan diagnostic dump, and the suggested
/// sequence comes from the same estimator and training budget as admission.
pub(super) fn training_refusal_message(
    estimate: u64,
    training_budget: u64,
    recommended: Option<usize>,
    lora: bool,
) -> String {
    let suggestion = match (recommended, lora) {
        (Some(seq), false) => format!(
            "Recommended: reduce the sequence length to {seq} or less, lower the batch size, or switch to LoRA fine-tuning."
        ),
        (Some(seq), true) => format!(
            "Recommended: reduce the sequence length to {seq} or less, or lower the batch size."
        ),
        (None, false) => "Try lowering the batch size, switching to LoRA fine-tuning, or choosing a smaller model.".to_string(),
        (None, true) => "Try lowering the batch size, reducing the sequence length, or choosing a smaller model.".to_string(),
    };
    format!(
        "This training configuration requires more memory than your device can safely provide. Estimated required memory: {} MiB. Currently available training budget: {} MiB. {}",
        mib_ceil(estimate),
        mib_ceil(training_budget),
        suggestion
    )
}

fn verified_private_package_lookup(
    dir: &Path,
    expected: &str,
    generation: &PackageGeneration,
) -> Option<Admission> {
    let mut slot = VERIFIED_PRIVATE_PACKAGE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // A cached record from a build before FP32 weight accounting cannot be
    // reused silently: drop it and force full authoritative inspection.
    if slot.as_ref().is_some_and(|record| {
        record.meta.get("fp32WeightBytes").and_then(Value::as_u64).is_none()
    }) {
        *slot = None;
        return None;
    }
    let record = slot.as_ref()?;
    if record.dir != dir || record.expected != expected || &record.generation != generation {
        // A changed generation or a different package never authorizes a hit;
        // drop the stale record so the full validation that follows replaces it.
        *slot = None;
        return None;
    }
    Some(Admission {
        meta: record.meta.clone(),
        tokenizer: record.tokenizer.clone(),
        tokenizer_digest: record.tokenizer_digest.clone(),
        admitted: None,
    })
}

/// One admitted private package generation bound to the job that admitted it.
/// The admission path captures the package generation before cache lookup and
/// binds the verified identity only when the generation after admission is
/// identical. The model loader then reads the weights from the package path,
/// so a replacement landing between admission and the load would pair the
/// admitted identity with different content. `verify` re-captures the same
/// generation after the load and fails the job closed when it changed.
struct PrivatePackageGuard {
    dir: PathBuf,
    uid: u32,
    generation: PackageGeneration,
    members: Vec<String>,
}

impl PrivatePackageGuard {
    fn verify(&self) -> Result<()> {
        let current = capture_package_generation(&self.dir, &self.members, self.uid);
        if current.as_ref() != Some(&self.generation) {
            *VERIFIED_PRIVATE_PACKAGE
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
            anyhow::bail!("Model package changed during job admission; retry the request");
        }
        Ok(())
    }
}

/// Bind the verified identity to the generation captured before admission only
/// when the generation observed after admission is identical.
fn remember_verified_private_package(
    dir: &Path,
    expected: &str,
    uid: u32,
    names: &[String],
    before: &PackageGeneration,
    admission: &Admission,
) {
    let mut slot = VERIFIED_PRIVATE_PACKAGE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if admission.meta.get("fp32WeightBytes").and_then(Value::as_u64).is_none() {
        *slot = None;
        return;
    }
    if capture_package_generation(dir, names, uid).as_ref() == Some(before) {
        *slot = Some(VerifiedPrivatePackage {
            dir: dir.to_owned(),
            expected: expected.to_owned(),
            generation: before.clone(),
            meta: admission.meta.clone(),
            tokenizer: admission.tokenizer.clone(),
            tokenizer_digest: admission.tokenizer_digest.clone(),
        });
    } else {
        *slot = None;
    }
}

/// One bounded resident inference graph reused by compatible sequential jobs.
///
/// The key binds the immutable package identity, model geometry, precision
/// configuration and physical device identity. Request activations and the KV
/// cache stay inside each generation call: the graph carries no conversation
/// state between requests. Capacity is one; an incompatible request or any
/// invalidating operation drops the slot before another graph is built.
struct ResidentInference {
    key: String,
    graph: Graph,
    device: VulkanDevice,
    hits: u64,
}

static RESIDENT_INFERENCE: Mutex<Option<ResidentInference>> = Mutex::new(None);
static RESIDENT_INFERENCE_HITS: AtomicU64 = AtomicU64::new(0);
static RESIDENT_INFERENCE_BUILDS: AtomicU64 = AtomicU64::new(0);
/// A release request that arrived while a native job was active. The job lock
/// rejects concurrent jobs, so `op=release` cannot run immediately in that
/// case. Instead of failing and losing the request, it is recorded here and
/// honored at the earliest safe boundary: the running job sees the flag and
/// never returns its graph to the resident slot, and the job entry point drops
/// every retained resource after the worker thread has finished.
/// Pending-release flag and reason in one lock. They always change together,
/// so a concurrent request can neither lose its reason nor be consumed twice.
struct PendingReleaseState {
    requested: bool,
    reason: Option<String>,
    /// True while a deferred-release coordinator thread owns eventual honor.
    coordinator_active: bool,
}
static PENDING_RELEASE: Mutex<PendingReleaseState> = Mutex::new(PendingReleaseState {
    requested: false,
    reason: None,
    coordinator_active: false,
});
static DEFERRED_RELEASES: AtomicU64 = AtomicU64::new(0);

/// Record a deferred release request. Returns true when the caller must start
/// the coordinator thread that guarantees eventual honor. Decision and claim
/// happen under the same lock as `requested`, so a request can never be marked
/// while no coordinator is active and no new coordinator is scheduled.
pub(super) fn mark_pending_release(reason: &str) -> bool {
    let mut pending = PENDING_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
    pending.requested = true;
    pending.reason = Some(reason.to_owned());
    if pending.coordinator_active {
        false
    } else {
        pending.coordinator_active = true;
        true
    }
}

/// Coordinator loop condition. Returns true while work remains; clears the
/// active claim under the same lock when it returns false, so a request marked
/// after this check always observes `coordinator_active == false` and starts a
/// new coordinator.
pub(super) fn deferred_release_coordinator_has_work() -> bool {
    let mut pending = PENDING_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
    if pending.requested {
        true
    } else {
        pending.coordinator_active = false;
        false
    }
}

/// Called when the coordinator thread could not be spawned. Clears the claim;
/// the pending request stays recorded and is honored by the next job entry.
pub(super) fn abandon_deferred_release_coordinator() {
    PENDING_RELEASE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .coordinator_active = false;
}

pub(super) fn pending_release() -> bool {
    PENDING_RELEASE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .requested
}

/// Atomically consume a pending release request. The caller that receives
/// `Some(reason)` owns honoring it; the flag and reason are cleared together.
fn take_pending_release() -> Option<String> {
    let mut pending = PENDING_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
    if !pending.requested {
        return None;
    }
    pending.requested = false;
    pending.reason.take()
}

/// Drop the resident inference graph. Returns true when a graph was resident.
fn resident_invalidate() -> bool {
    RESIDENT_INFERENCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .is_some()
}

/// Device handle of the resident inference graph, when one is kept. The worker
/// snapshots it before execution and reports from it only when the request
/// actually reuses the resident graph; all other requests ran on the worker's
/// own device.
pub(super) fn resident_device() -> Option<VulkanDevice> {
    RESIDENT_INFERENCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|resident| resident.device.clone())
        .or_else(crate::studio_training::training_session_device)
}

fn resident_status() -> Value {
    let snapshot = {
        let slot = RESIDENT_INFERENCE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        slot.as_ref()
            .map(|resident| (resident.key.clone(), resident.hits, resident.device.clone()))
    };
    let (resident, key, hits, memory) = match snapshot {
        Some((key, hits, device)) => {
            (json!(true), json!(key), json!(hits), device.memory_stats().ok())
        }
        None => (json!(false), Value::Null, json!(0), None),
    };
    json!({
        "resident": resident,
        "key": key,
        "hits": hits,
        "pendingRelease": pending_release(),
        "builds": RESIDENT_INFERENCE_BUILDS.load(Ordering::Relaxed),
        "totalHits": RESIDENT_INFERENCE_HITS.load(Ordering::Relaxed),
        "liveBufferCount": memory.as_ref().map(|s| s.live_buffer_count),
        "liveBufferBytes": memory.as_ref().map(|s| s.live_buffer_bytes),
        "peakLiveBufferBytes": memory.as_ref().map(|s| s.peak_live_buffer_bytes),
    })
}

pub(super) fn resident_device_status() -> Value {
    resident_status()
}

/// Read-only retained-resource snapshot used by the production memory-pressure
/// and release controls. No resource is dropped or trimmed here.
pub(super) fn resident_state_report() -> Value {
    let inference_device = RESIDENT_INFERENCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|resident| resident.device.clone());
    let arena = |device: Option<VulkanDevice>| -> Value {
        let Some(device) = device else {
            return Value::Null;
        };
        let memory = device.memory_stats().ok();
        match device.submission_arena_stats().ok() {
            Some(stats) => json!({
                "reusableBufferCount": stats.reusable_buffer_count,
                "reusableBufferBytes": stats.reusable_buffer_bytes,
                "reusableBufferEvictions": stats.reusable_buffer_evictions,
                "reusableBufferTrimmed": stats.reusable_buffer_trimmed,
                "reusableDescriptorPoolCount": stats.reusable_descriptor_pool_count,
                "reusableDescriptorPoolsPeak": stats.reusable_descriptor_pools_peak,
                "descriptorPoolAllocated": stats.descriptor_pool_allocated,
                "descriptorPoolReused": stats.descriptor_pool_reused,
                "descriptorPoolResets": stats.descriptor_pool_resets,
                "inFlightSubmissions": stats.in_flight_submissions,
                "inFlightSubmissionsPeak": stats.in_flight_submissions_peak,
                "inFlightBufferAllocations": stats.in_flight_buffer_allocations,
                "inFlightBufferAllocationsPeak": stats.in_flight_buffer_allocations_peak,
                "inFlightBoundBufferAllocations": stats.in_flight_bound_buffer_allocations,
                "inFlightBoundBufferAllocationsPeak": stats.in_flight_bound_buffer_allocations_peak,
                "inFlightScratchLeases": stats.in_flight_scratch_leases,
                "inFlightScratchLeasesPeak": stats.in_flight_scratch_leases_peak,
                "deferredPipelinePeak": stats.deferred_pipeline_peak,
                "liveBufferCount": memory.as_ref().map(|s| s.live_buffer_count),
                "liveBufferBytes": memory.as_ref().map(|s| s.live_buffer_bytes),
                "peakLiveBufferBytes": memory.as_ref().map(|s| s.peak_live_buffer_bytes),
                "reservedBytes": memory.as_ref().map(|s| s.reserved_bytes),
                "bufferAllocationsTotal": memory.as_ref().map(|s| s.buffer_allocations_total),
                "bufferFreesTotal": memory.as_ref().map(|s| s.buffer_frees_total),
            }),
            None => Value::Null,
        }
    };
    let training_device = crate::studio_training::training_session_device();
    let (builds, hits) = TOKENIZER_CACHE.stats();
    let (snapshot_builds, snapshot_hits, snapshot_revalidations, snapshot_evictions) =
        SNAPSHOT_CACHE.stats();
    json!({
        "residentInference": resident_status(),
        "residentTraining": crate::studio_training::training_session_status(),
        "pendingRelease": pending_release(),
        "deferredReleases": DEFERRED_RELEASES.load(Ordering::Relaxed),
        "tokenizerCache": {
            "populated": TOKENIZER_CACHE.is_populated(),
            "builds": builds,
            "hits": hits
        },
        "snapshotCache": {
            "populated": SNAPSHOT_CACHE.is_populated(),
            "retainedBytes": SNAPSHOT_CACHE.retained_bytes(),
            "maxRetainedBytes": SNAPSHOT_CACHE.max_retained_bytes(),
            "builds": snapshot_builds,
            "hits": snapshot_hits,
            "revalidations": snapshot_revalidations,
            "evictions": snapshot_evictions
        },
        "inferenceArena": arena(inference_device),
        "trainingArena": arena(training_device)
    })
}

/// Identity of a reusable graph. Every input that changes compiled resources,
/// weight contents, precision policy or the physical device is folded into the
/// key, so a different model or configuration can never reuse stale resources.
fn resident_session_key(
    work: &Path,
    expected: Option<&str>,
    meta: &Value,
    batch: usize,
    seq: usize,
    vector_math: bool,
    device: &VulkanDevice,
) -> String {
    let mut digest = Sha256::new();
    digest.update(b"hierarchos-resident-inference-v1\0");
    let mut part = |bytes: &[u8]| {
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(bytes);
    };
    part(work.to_string_lossy().as_bytes());
    part(expected.unwrap_or("").as_bytes());
    for key in [
        "architecture", "vocab", "context", "weights", "config", "tokenizer", "tokenizerConfig",
    ] {
        part(meta[key].to_string().as_bytes());
    }
    part(&(batch as u64).to_le_bytes());
    part(&(seq as u64).to_le_bytes());
    part(&[vector_math as u8]);
    let properties = android::properties(device);
    part(properties["name"].as_str().unwrap_or("").as_bytes());
    part(&properties["vendor"].as_u64().unwrap_or(0).to_le_bytes());
    part(&properties["device"].as_u64().unwrap_or(0).to_le_bytes());
    part(&properties["driver"].as_u64().unwrap_or(0).to_le_bytes());
    format!("{:x}", digest.finalize())
}

/// Load and admit the tokenizer for `vocab`. Every use goes through this
/// function, including the explicit-token-ID generation path that only needs a
/// decoder, so no route can use a tokenizer whose IDs exceed this model.
fn load_tokenizer(dir: &Path, vocab: usize) -> Result<(Arc<Tokenizer>, String, TokenizerCosts)> {
    let opens_before = TOKENIZER_OPENS.load(Ordering::Relaxed);
    let bytes_before = TOKENIZER_BYTES.load(Ordering::Relaxed);
    let read_started = std::time::Instant::now();
    let bytes = read(&dir.join("tokenizer.json"), 16 << 20)?;
    let read_micros = read_started.elapsed().as_micros() as u64;
    let digest_bytes = Sha256::digest(&bytes);
    let digest = format!("{:x}", digest_bytes);
    let mut key = [0u8; 32];
    key.copy_from_slice(&digest_bytes);
    let mut costs = TokenizerCosts {
        opens: TOKENIZER_OPENS.load(Ordering::Relaxed) - opens_before,
        bytes: TOKENIZER_BYTES.load(Ordering::Relaxed) - bytes_before,
        read_micros,
        parse_micros: 0,
        parses: 0,
        hits: 0,
    };
    let parse_started = std::time::Instant::now();
    // The admission rule is `every id < model vocab`, which is exactly
    // `max id < model vocab`; the cache computes the maximum once. The check is
    // repeated on every hit, so a cached parse never bypasses a model bound.
    let lookup = TOKENIZER_CACHE.lookup_or_build(
        key,
        |parsed| parsed.get_vocab(true).values().copied().max().unwrap_or(0),
        || Tokenizer::from_bytes(bytes).map_err(|e| anyhow!("Invalid tokenizer: {e}")),
    )?;
    ensure!(
        lookup.value.get_vocab_size(true) > 0 && (lookup.metric as usize) < vocab,
        "Tokenizer ID outside model vocabulary"
    );
    if lookup.hit {
        costs.hits = 1;
    } else {
        costs.parse_micros = parse_started.elapsed().as_micros() as u64;
        costs.parses = 1;
        TOKENIZER_PARSES.fetch_add(1, Ordering::Relaxed);
    }
    Ok((lookup.value, digest, costs))
}

/// Read one acquisition payload either inline as a string or from a bounded
/// file path. The file-backed form keeps large repository listings out of the
/// 1 MiB JNI request string; both forms apply the same size limit as the
/// shared contract, so a larger payload is rejected before parsing.
fn hf_request_text(
    request: &Value,
    inline: &str,
    file: &str,
    limit: u64,
    what: &str,
) -> std::result::Result<Option<String>, String> {
    if let Some(value) = request.get(inline) {
        if !value.is_null() {
            let text = value
                .as_str()
                .ok_or_else(|| format!("{what} must be a string."))?;
            if text.len() as u64 > limit {
                return Err(format!("{what} exceeds its size limit."));
            }
            return Ok(Some(text.to_owned()));
        }
    }
    if let Some(path) = request.get(file).and_then(Value::as_str) {
        // Check the on-disk size before reading so an oversized file is never
        // loaded into memory.
        let meta = fs::symlink_metadata(path).map_err(|e| format!("Read {what}: {e}"))?;
        if !meta.file_type().is_file() {
            return Err(format!("{what} is not a regular file."));
        }
        if meta.len() > limit {
            return Err(format!("{what} exceeds its size limit."));
        }
        let bytes = fs::read(path).map_err(|e| format!("Read {what}: {e}"))?;
        if bytes.len() as u64 > limit {
            return Err(format!("{what} exceeds its size limit."));
        }
        return String::from_utf8(bytes)
            .map(Some)
            .map_err(|_| format!("{what} is not UTF-8 text."));
    }
    Ok(None)
}

fn has_plan_inputs(has_metadata: bool, has_tree: bool) -> bool {
    has_metadata || has_tree
}

/// First planning stage: validate the repository and revision through the
/// shared contract and return the canonical URLs. Android uses this before it
/// performs any network request, so no Java copy of the identifier rules
/// decides whether a request is allowed.
fn hf_resolve_request(request: &Value) -> std::result::Result<Value, String> {
    use crate::hf_acquisition as contract;
    let repo = request
        .get("repo")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing required acquisition field 'repo'.".to_string())?;
    let requested = request
        .get("requested_revision")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(contract::DEFAULT_REVISION);
    contract::validate_repo_id(repo)?;
    contract::validate_revision(requested)?;
    Ok(json!({
        "format": "hierarchos-hf-resolve-v1",
        "repository": repo,
        "requested_revision": requested,
        "repository_url": format!("{}/{repo}", contract::API_BASE),
        "revision_url": contract::revision_url(repo, requested)?,
    }))
}

fn hf_plan_request(request: &Value) -> std::result::Result<Value, String> {
    let has_metadata = request.get("metadataFile").is_some()
        || !request.get("metadata").is_none_or(Value::is_null);
    let has_tree = request.get("treeFile").is_some()
        || !request.get("tree").is_none_or(Value::is_null);
    if !has_plan_inputs(has_metadata, has_tree) {
        return hf_resolve_request(request);
    }
    let repo = request
        .get("repo")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing required acquisition field 'repo'.".to_string())?;
    let requested = request
        .get("requested_revision")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing required acquisition field 'requested_revision'.".to_string())?;
    let metadata_text = hf_request_text(
        request,
        "metadata",
        "metadataFile",
        8 << 20,
        "repository metadata",
    )?
    .ok_or_else(|| "Missing repository metadata.".to_string())?;
    let metadata: Value = serde_json::from_str(&metadata_text)
        .map_err(|e| format!("repository metadata is not valid JSON: {e}"))?;
    if !has_tree {
        // Metadata-only stage: validate the repository, revision and commit
        // identity through the shared contract, then return the canonical URLs
        // Android needs to fetch the tree listing. No discovery decision is
        // made from Java-side parsing.
        use crate::hf_acquisition as contract;
        let resolved = contract::parse_revision_metadata(repo, requested, &metadata)?;
        return Ok(json!({
            "format": "hierarchos-hf-resolve-v1",
            "repository": resolved.repository,
            "requested_revision": resolved.requested_revision,
            "resolved_revision": resolved.resolved_revision,
            "gated": resolved.gated,
            "private": resolved.private,
            "revision_url": contract::revision_url(repo, requested)?,
            "tree_url": contract::tree_url(&resolved.repository, &resolved.resolved_revision)?,
            "repository_url": format!("{}/{}", contract::API_BASE, resolved.repository),
        }));
    }
    let tree_text = hf_request_text(
        request,
        "tree",
        "treeFile",
        64 << 20,
        "repository file listing",
    )?
    .ok_or_else(|| "Missing repository file listing.".to_string())?;
    let tree: Value = serde_json::from_str(&tree_text)
        .map_err(|e| format!("repository file listing is not valid JSON: {e}"))?;
    let config = hf_request_text(request, "config", "configFile", 2 << 20, "config.json")?
        .ok_or_else(|| "Missing required acquisition field 'config'.".to_string())?;
    let index =
        hf_request_text(request, "index", "indexFile", 16 << 20, "model.safetensors.index.json")?;
    let mut bridged = json!({
        "repo": repo,
        "requested_revision": requested,
        "metadata": metadata,
        "tree": tree,
        "config": config,
    });
    if let Some(index) = index {
        bridged["index"] = json!(index);
    }
    crate::hf_acquisition::plan_request(&bridged)
}

fn hf_finalize_request(request: &Value) -> std::result::Result<Value, String> {
    let mut bridged = request.clone();
    let inline_tree = !request.get("tree").is_none_or(Value::is_null);
    if !inline_tree {
        let tree_text = hf_request_text(
            request,
            "tree",
            "treeFile",
            64 << 20,
            "repository file listing",
        )?
        .ok_or_else(|| "Missing repository file listing.".to_string())?;
        let tree: Value = serde_json::from_str(&tree_text)
            .map_err(|e| format!("repository file listing is not valid JSON: {e}"))?;
        bridged["tree"] = tree;
    }
    if let Some(object) = bridged.as_object_mut() {
        object.remove("treeFile");
        object.remove("metadataFile");
        object.remove("configFile");
        object.remove("indexFile");
    }
    crate::hf_acquisition::finalize_request(&bridged)
}

/// Shared Hugging Face acquisition contract over JNI. Pure host metadata: no
/// Vulkan device is created and no network transport lives in the shared
/// layer. Android supplies the fetched metadata, tree and config/index payloads
/// in `request` (inline or as bounded file paths); the shared Rust
/// implementation owns repository and revision validation, discovery,
/// compatibility, manifest schema and verification.
pub(super) fn hf_contract(q: &Value, op: &str) -> Option<Result<Value>> {
    if !matches!(op, "hf_plan" | "hf_finalize" | "hf_verify") {
        return None;
    }
    let request = q.get("request").unwrap_or(q);
    let result = match op {
        "hf_plan" => hf_plan_request(request),
        "hf_finalize" => hf_finalize_request(request),
        _ => crate::hf_acquisition::verify_request(request),
    };
    Some(result.map(|value| json!({"contract": value})).map_err(|error| anyhow!(error)))
}

/// Diagnostics-only record of the last release observation. Production natives
/// compile none of this state.
#[cfg(feature = "diagnostics")]
static LAST_RELEASE_OBSERVATION: Mutex<Option<Value>> = Mutex::new(None);

/// Diagnostics-only record of the last resident-session invalidation performed
/// outside `release_session_state` (for example at a job boundary when a
/// deferred release or an incompatible job drops the training slot).
#[cfg(feature = "diagnostics")]
static LAST_SESSION_INVALIDATION: Mutex<Option<Value>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
pub(crate) fn record_session_invalidation(record: Value) {
    if let Ok(mut slot) = LAST_SESSION_INVALIDATION.lock() {
        *slot = Some(record);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn diagnostic_pre_drop_json(
    snapshot: &hierarchos_vulkan::VulkanDevicePreDropSnapshot,
) -> Value {
    json!({
        "innerPointer": snapshot.inner_pointer,
        "innerPointerHex": format!("{:x}", snapshot.inner_pointer as u64),
        "strongCount": snapshot.strong_count,
        "inFlightSubmissions": snapshot.in_flight_submissions,
        "inFlightBufferAllocations": snapshot.in_flight_buffer_allocations,
        "inFlightBoundBufferAllocations": snapshot.in_flight_bound_buffer_allocations,
        "inFlightScratchLeases": snapshot.in_flight_scratch_leases,
        "reusableDescriptorPoolCount": snapshot.reusable_descriptor_pool_count,
        "reusableBufferCount": snapshot.reusable_buffer_count,
        "reusableBufferBytes": snapshot.reusable_buffer_bytes,
        "scratchSlabCount": snapshot.scratch_slab_count,
        "scratchSlabCapacityBytes": snapshot.scratch_slab_capacity_bytes,
        "scratchLiveLeases": snapshot.scratch_live_leases,
        "liveBufferCount": snapshot.live_buffer_count,
        "liveBufferBytes": snapshot.live_buffer_bytes,
        "peakLiveBufferBytes": snapshot.peak_live_buffer_bytes,
        "reservedBytes": snapshot.reserved_bytes,
        "driverAllocationCount": snapshot.driver_allocation_count,
        "bufferAllocationsTotal": snapshot.buffer_allocations_total,
        "bufferFreesTotal": snapshot.buffer_frees_total,
        "pendingClearEntries": snapshot.pending_clear_entries,
        "deferredPipelinePoints": snapshot.deferred_pipeline_points,
        "timelineSemaphores": snapshot.timeline_semaphores,
        "pipelineLayouts": snapshot.pipeline_layouts,
        "descriptorSetLayouts": snapshot.descriptor_set_layouts,
    })
}

#[cfg(feature = "diagnostics")]
pub(crate) fn diagnostic_teardown_json(
    record: &hierarchos_vulkan::VulkanDeviceTeardownRecord,
) -> Value {
    json!({
        "sequence": record.sequence,
        "innerPointer": record.inner_pointer,
        "innerPointerHex": format!("{:x}", record.inner_pointer as u64),
        "waitIdle": record.wait_idle,
        "inFlightSubmissionsAtDrop": record.in_flight_submissions_at_drop,
        "inFlightBufferAllocationsAtDrop": record.in_flight_buffer_allocations_at_drop,
        "inFlightBoundBufferAllocationsAtDrop": record.in_flight_bound_buffer_allocations_at_drop,
        "inFlightScratchLeasesAtDrop": record.in_flight_scratch_leases_at_drop,
        "reusableDescriptorPoolsAtDrop": record.reusable_descriptor_pools_at_drop,
        "reusableBufferAllocationsAtDrop": record.reusable_buffer_allocations_at_drop,
        "reusableBufferRetainedBytesAtDrop": record.reusable_buffer_retained_bytes_at_drop,
        "scratchSlabsAtDrop": record.scratch_slabs_at_drop,
        "scratchSlabCapacityBytesAtDrop": record.scratch_slab_capacity_bytes_at_drop,
        "deferredPointsAtDrop": record.deferred_points_at_drop,
        "timelineSemaphoresAtDrop": record.timeline_semaphores_at_drop,
        "pipelineLayoutsAtDrop": record.pipeline_layouts_at_drop,
        "descriptorSetLayoutsAtDrop": record.descriptor_set_layouts_at_drop,
        "pendingClearsAtDrop": record.pending_clears_at_drop,
        "liveBufferCountAtDrop": record.live_buffer_count_at_drop,
        "liveBufferBytesAtDrop": record.live_buffer_bytes_at_drop,
        "reservedBytesAtDrop": record.reserved_bytes_at_drop,
        "driverAllocationCountAtDrop": record.driver_allocation_count_at_drop,
        "bufferAllocationsTotal": record.buffer_allocations_total,
        "bufferFreesTotalAtDrop": record.buffer_frees_total_at_drop,
        "deviceLost": record.device_lost,
        "inFlightSubmissionsAfterCleanup": record.in_flight_submissions_after_cleanup,
        "inFlightBufferAllocationsAfterCleanup": record.in_flight_buffer_allocations_after_cleanup,
        "inFlightBoundBufferAllocationsAfterCleanup": record.in_flight_bound_buffer_allocations_after_cleanup,
        "inFlightScratchLeasesAfterCleanup": record.in_flight_scratch_leases_after_cleanup,
        "reusableDescriptorPoolsAfterCleanup": record.reusable_descriptor_pools_after_cleanup,
        "reusableBufferAllocationsAfterCleanup": record.reusable_buffer_allocations_after_cleanup,
        "reusableBufferRetainedBytesAfterCleanup": record.reusable_buffer_retained_bytes_after_cleanup,
        "scratchSlabsAfterCleanup": record.scratch_slabs_after_cleanup,
        "scratchSlabCapacityBytesAfterCleanup": record.scratch_slab_capacity_bytes_after_cleanup,
        "deferredPointsAfterCleanup": record.deferred_points_after_cleanup,
        "timelineSemaphoresAfterCleanup": record.timeline_semaphores_after_cleanup,
        "pipelineLayoutsAfterCleanup": record.pipeline_layouts_after_cleanup,
        "descriptorSetLayoutsAfterCleanup": record.descriptor_set_layouts_after_cleanup,
        "pendingClearsAfterCleanup": record.pending_clears_after_cleanup,
        "liveBufferCountAfterCleanup": record.live_buffer_count_after_cleanup,
        "liveBufferBytesAfterCleanup": record.live_buffer_bytes_after_cleanup,
        "reservedBytesAfterCleanup": record.reserved_bytes_after_cleanup,
        "driverAllocationCountAfterCleanup": record.driver_allocation_count_after_cleanup,
        "bufferFreesTotalAfterCleanup": record.buffer_frees_total_after_cleanup,
        "deviceDestroyed": record.device_destroyed,
        "instanceDestroyed": record.instance_destroyed,
    })
}

#[cfg(feature = "diagnostics")]
pub(crate) fn diagnostic_teardown_for(
    pointer: usize,
    sequence_before: u64,
) -> Option<hierarchos_vulkan::VulkanDeviceTeardownRecord> {
    hierarchos_vulkan::diagnostic_device_teardowns()
        .into_iter()
        .find(|record| record.inner_pointer == pointer && record.sequence > sequence_before)
}

/// Diagnostics-only read of the last release observation and the global device
/// teardown log. Compiled only with the diagnostics feature; production
/// natives contain none of this state.
#[cfg(feature = "diagnostics")]
pub(super) fn diagnostic_release_state() -> Value {
    let last = LAST_RELEASE_OBSERVATION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let last_invalidation = LAST_SESSION_INVALIDATION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let records: Vec<Value> = hierarchos_vulkan::diagnostic_device_teardowns()
        .iter()
        .map(diagnostic_teardown_json)
        .collect();
    json!({
        "available": last.is_some(),
        "lastRelease": last,
        "lastSessionInvalidation": last_invalidation,
        "teardownCount": hierarchos_vulkan::diagnostic_device_teardown_count(),
        "teardowns": records,
    })
}

/// Release the retained tokenizer, snapshot and resident inference session.
/// The Android job layer calls this when a session or model is replaced;
/// process death releases them as well.
pub(super) fn release_session_state() -> Value {
    let released = TOKENIZER_CACHE.invalidate();
    let snapshot_released = SNAPSHOT_CACHE.invalidate();
    let private_package_released = VERIFIED_PRIVATE_PACKAGE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .is_some();
    crate::studio_training::clear_lora_base_fingerprint_cache();
    // Trim only pooled, already-retired staging buffers on the resident
    // device. Live graph buffers are untouched; the graph itself is dropped
    // below. This covers release on memory pressure, thermal hard stop,
    // backgrounding, model switch and explicit model release, which all reach
    // the native layer through `op=release`.
    let resident_device = RESIDENT_INFERENCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|resident| resident.device.clone());
    #[cfg(feature = "diagnostics")]
    let diagnostic_teardown_before = hierarchos_vulkan::diagnostic_device_teardown_count();
    #[cfg(feature = "diagnostics")]
    let diagnostic_resident_weak = resident_device
        .as_ref()
        .map(|device| device.diagnostic_weak_observation());
    #[cfg(feature = "diagnostics")]
    let diagnostic_resident_before_trim = resident_device
        .as_ref()
        .and_then(|device| device.diagnostic_pre_drop_snapshot().ok());
    let (reusable_before, reusable_trimmed, reusable_after) = match resident_device.as_ref() {
        Some(device) => trim_pool_on_device(device),
        None => (0, 0, 0),
    };
    let training_before = crate::studio_training::training_session_status();
    let training_device = crate::studio_training::training_session_device();
    #[cfg(feature = "diagnostics")]
    let diagnostic_training_weak = training_device
        .as_ref()
        .map(|device| device.diagnostic_weak_observation());
    #[cfg(feature = "diagnostics")]
    let diagnostic_training_before_trim = training_device
        .as_ref()
        .and_then(|device| device.diagnostic_pre_drop_snapshot().ok());
    let (training_reusable_before, training_reusable_trimmed, training_reusable_after) =
        match training_device.as_ref() {
            Some(device) => trim_pool_on_device(device),
            None => (0, 0, 0),
        };
    #[cfg(feature = "diagnostics")]
    let diagnostic_resident_before_drop = resident_device
        .as_ref()
        .and_then(|device| device.diagnostic_pre_drop_snapshot().ok());
    #[cfg(feature = "diagnostics")]
    let diagnostic_training_before_drop = training_device
        .as_ref()
        .and_then(|device| device.diagnostic_pre_drop_snapshot().ok());
    let training_released =
        crate::studio_training::invalidate_training_session_with_reason("release session state");
    let resident_before = resident_status();
    let resident_released = resident_invalidate();
    #[cfg(feature = "diagnostics")]
    let diagnostic_observation = {
        // Drop the local owner clones before observing the weak handles so the
        // real device owner performs the teardown in this release call.
        drop(training_device);
        drop(resident_device);
        let teardown_count_after = hierarchos_vulkan::diagnostic_device_teardown_count();
        let inference_teardown = diagnostic_resident_before_drop.as_ref().and_then(|snapshot| {
            diagnostic_teardown_for(snapshot.inner_pointer, diagnostic_teardown_before)
        });
        let training_teardown = diagnostic_training_before_drop.as_ref().and_then(|snapshot| {
            diagnostic_teardown_for(snapshot.inner_pointer, diagnostic_teardown_before)
        });
        let weak_json = |weak: &Option<hierarchos_vulkan::VulkanDeviceWeakObservation>| {
            weak.as_ref().map(|weak| {
                json!({
                    "alive": weak.is_alive(),
                    "strongCount": weak.strong_count(),
                    "innerPointer": weak.inner_pointer(),
                    "innerPointerHex": format!("{:x}", weak.inner_pointer() as u64),
                })
            })
        };
        json!({
            "inferenceBeforeRelease": diagnostic_resident_before_trim.as_ref().map(diagnostic_pre_drop_json),
            "inferenceBeforeDrop": diagnostic_resident_before_drop.as_ref().map(diagnostic_pre_drop_json),
            "trainingBeforeRelease": diagnostic_training_before_trim.as_ref().map(diagnostic_pre_drop_json),
            "trainingBeforeDrop": diagnostic_training_before_drop.as_ref().map(diagnostic_pre_drop_json),
            "inferenceWeakAfterRelease": weak_json(&diagnostic_resident_weak),
            "trainingWeakAfterRelease": weak_json(&diagnostic_training_weak),
            "teardownCountBefore": diagnostic_teardown_before,
            "teardownCountAfter": teardown_count_after,
            "inferenceTeardown": inference_teardown.as_ref().map(diagnostic_teardown_json),
            "trainingTeardown": training_teardown.as_ref().map(diagnostic_teardown_json),
        })
    };
    // Consume any deferred release that this call honors. The caller holds the
    // job lock and the worker thread has finished, so nothing can reclaim the
    // dropped graph from under GPU work.
    let deferred_reason = take_pending_release();
    let deferred = deferred_reason.is_some();
    if deferred {
        DEFERRED_RELEASES.fetch_add(1, Ordering::Relaxed);
    }
    let (builds, hits) = TOKENIZER_CACHE.stats();
    let (snapshot_builds, snapshot_hits, snapshot_revalidations, snapshot_evictions) =
        SNAPSHOT_CACHE.stats();
    let reply = json!({
        "released": released,
        "privatePackageCacheReleased": private_package_released,
        "cache": {
            "capacity": TOKENIZER_CACHE.capacity(),
            "populated": TOKENIZER_CACHE.is_populated(),
            "builds": builds,
            "hits": hits
        },
        "snapshotCache": {
            "released": snapshot_released,
            "populated": SNAPSHOT_CACHE.is_populated(),
            "maxEntries": SNAPSHOT_CACHE.max_entries(),
            "maxRetainedBytes": SNAPSHOT_CACHE.max_retained_bytes(),
            "retainedBytes": SNAPSHOT_CACHE.retained_bytes(),
            "builds": snapshot_builds,
            "hits": snapshot_hits,
            "revalidations": snapshot_revalidations,
            "evictions": snapshot_evictions
        },
        "residentInference": resident_before,
        "residentInferenceReleased": resident_released,
        "residentTraining": training_before,
        "residentTrainingReleased": training_released,
        "trainingReusableBufferBytesBeforeTrim": training_reusable_before,
        "trainingReusableBufferTrimmed": training_reusable_trimmed,
        "trainingReusableBufferBytesAfterTrim": training_reusable_after,
        "deferredReleaseHonored": deferred,
        "deferredReleaseReason": deferred_reason,
        "pendingRelease": false,
        "deferredReleases": DEFERRED_RELEASES.load(Ordering::Relaxed),
        "reusableBufferBytesBeforeTrim": reusable_before,
        "reusableBufferTrimmed": reusable_trimmed,
        "reusableBufferBytesAfterTrim": reusable_after
    });
    #[cfg(feature = "diagnostics")]
    let reply = {
        let mut reply = reply;
        reply["deviceReleaseDiagnostics"] = diagnostic_observation;
        if let Ok(mut slot) = LAST_RELEASE_OBSERVATION.lock() {
            *slot = Some(reply.clone());
        }
        reply
    };
    reply
}

/// Trim pooled staging-buffer retention for one device, returning the retained
/// byte count before and after and the number of allocations released.
fn trim_pool_on_device(device: &VulkanDevice) -> (usize, usize, usize) {
    let before = device
        .submission_arena_stats()
        .map(|stats| stats.reusable_buffer_bytes)
        .unwrap_or(0);
    let trimmed = device.trim_reusable_buffer_pool();
    let after = device
        .submission_arena_stats()
        .map(|stats| stats.reusable_buffer_bytes)
        .unwrap_or(0);
    (before, trimmed, after)
}

/// Trim the reusable staging-buffer pool retained by the resident inference
/// device without dropping the resident graph. Retained pooled allocations
/// have already retired from the GPU timeline, so trimming is safe at any host
/// boundary.
pub(super) fn trim_resident_buffer_pool() -> Value {
    let device = RESIDENT_INFERENCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|resident| resident.device.clone())
        .or_else(crate::studio_training::training_session_device);
    let (before, trimmed, after) = match device {
        Some(device) => trim_pool_on_device(&device),
        None => (0, 0, 0),
    };
    json!({
        "trimmed": trimmed,
        "reusableBufferBytesBeforeTrim": before,
        "reusableBufferBytesAfterTrim": after,
        "residentInference": resident_status(),
        "residentTraining": crate::studio_training::training_session_status()
    })
}

/// Bounded repeated package admission inside one process.
///
/// The application runs many jobs in one process. This reproduces that pattern
/// without a UI: every iteration performs the read, the hash, the admission and
/// the tokenizer check that `validate` performs, and reports the parse count and
/// host memory after each one.
#[cfg(feature = "diagnostics")]
pub(super) fn load_stats_session(q: &Value) -> Result<Value> {
    ensure!(cfg!(debug_assertions), "Load statistics are a debug operation");
    let dir = Path::new(string(q, "model")?);
    let repeats = bounded(q, "repeats", 8)?;
    // Optional snapshot materialization for measuring verified checkpoint
    // admission. Whole-file admission is required to materialize a snapshot.
    let materialize = q["materialize"] == true;
    let use_cache = q["cache"] != json!(false);
    let require_tokenizer = q["tokenizer"] != json!(false);
    let stream = q["stream"] != json!(false) && !materialize;
    // Debug control: drop the retained parse before every iteration. A run with
    // this set must parse every time, which shows that release is effective and
    // that a retained entry is the only difference in the other mode.
    let release_each = q["releaseEach"] == true;
    let mut iterations = vec![];
    let mut identity: Option<(Value, Value)> = None;
    for index in 0..repeats {
        if release_each {
            TOKENIZER_CACHE.invalidate();
            SNAPSHOT_CACHE.invalidate();
        }
        let parses_before = TOKENIZER_PARSES.load(Ordering::Relaxed);
        let started = std::time::Instant::now();
        let admission = inspect_package(dir, require_tokenizer, stream)?;
        let meta = &admission.meta;
        let admission_micros = started.elapsed().as_micros() as u64;
        let mut snapshot_micros = 0u64;
        let mut snapshot_hit = Value::Null;
        if materialize {
            let snapshot_started = std::time::Instant::now();
            if use_cache {
                let lookup = admission.snapshot_cached(dir)?;
                snapshot_hit = json!(lookup.hit);
                drop(lookup);
            } else {
                drop(admission.snapshot_fresh(dir)?);
                snapshot_hit = json!(false);
            }
            snapshot_micros = snapshot_started.elapsed().as_micros() as u64;
        }
        let micros = started.elapsed().as_micros() as u64;
        let parses = TOKENIZER_PARSES.load(Ordering::Relaxed) - parses_before;
        let digest = meta["weights"].clone();
        let tensors = meta["tensors"].clone();
        match &identity {
            Some(previous) => ensure!(
                previous.0 == digest && previous.1 == tensors,
                "Package identity changed between iterations"
            ),
            None => identity = Some((digest.clone(), tensors.clone())),
        }
        let (snapshot_builds, snapshot_hits, snapshot_revalidations, snapshot_evictions) =
            SNAPSHOT_CACHE.stats();
        iterations.push(json!({
            "iteration": index + 1,
            "micros": micros,
            "admissionMicros": admission_micros,
            "snapshotMicros": snapshot_micros,
            "snapshotMaterialized": materialize,
            "snapshotCache": use_cache,
            "snapshotCacheHit": snapshot_hit,
            "snapshotCacheStats": {
                "builds": snapshot_builds,
                "hits": snapshot_hits,
                "revalidations": snapshot_revalidations,
                "evictions": snapshot_evictions,
                "retainedBytes": SNAPSHOT_CACHE.retained_bytes()
            },
            "parses": parses,
            "releaseEach": release_each,
            "architecture": meta["architecture"],
            "vocab": meta["vocab"],
            "tensors": tensors,
            "weights": digest,
            "tokenizer": meta["tokenizer"].clone(),
            "tokenizerVocab": admission.tokenizer.as_ref().map(|t| t.get_vocab_size(true)),
            "peakRssKb": host_memory().map(|m| m.0),
            "rssKb": host_memory().map(|m| m.1)
        }));
    }
    let (snapshot_builds, snapshot_hits, snapshot_revalidations, snapshot_evictions) =
        SNAPSHOT_CACHE.stats();
    Ok(json!({
        "repeats": repeats,
        "stream": stream,
        "materialize": materialize,
        "snapshotCache": {
            "enabled": use_cache,
            "maxEntries": SNAPSHOT_CACHE.max_entries(),
            "maxRetainedBytes": SNAPSHOT_CACHE.max_retained_bytes(),
            "retainedBytes": SNAPSHOT_CACHE.retained_bytes(),
            "builds": snapshot_builds,
            "hits": snapshot_hits,
            "revalidations": snapshot_revalidations,
            "evictions": snapshot_evictions
        },
        "iterations": iterations
    }))
}

pub(super) fn inspect(dir: &Path, require_tokenizer: bool) -> Result<Value> {
    // The validation page needs the package identity, not the tensor bytes.
    // The shared importer calls this admission op before a private package is
    // published, so the member inventory must reject an unexpected shard here
    // instead of deferring it to the first model use.
    let meta = inspect_package(dir, require_tokenizer, true)?.meta;
    validate_private_package_members(dir)?;
    Ok(meta)
}

/// The validated checkpoint and config bytes of one whole-file admission.
struct AdmittedFiles {
    weights: Vec<u8>,
    weights_digest: String,
    config_name: String,
    config: Vec<u8>,
    config_digest: String,
}

/// One admitted package. Whole-file admission keeps the exact bytes it
/// validated, so a load consumes those bytes through a private snapshot instead
/// of reopening the path.
struct Admission {
    meta: Value,
    tokenizer: Option<Arc<Tokenizer>>,
    tokenizer_digest: Option<String>,
    admitted: Option<AdmittedFiles>,
}

impl Admission {
    fn snapshot_request<'a>(&'a self, dir: &'a Path) -> Result<SnapshotRequest<'a>> {
        let admitted = self
            .admitted
            .as_ref()
            .context("Package has no admitted bytes")?;
        Ok(SnapshotRequest {
            source_dir: dir,
            model_bytes: &admitted.weights,
            model_digest: &admitted.weights_digest,
            config_name: &admitted.config_name,
            config_bytes: &admitted.config,
            config_digest: &admitted.config_digest,
            tokenizer_digest: self.tokenizer_digest.as_deref(),
        })
    }

    /// Return the verified private job snapshot from the bounded cache,
    /// materializing it on a miss. The cache only retains a snapshot that was
    /// built from the exact bytes admitted for this job; a hit is revalidated
    /// before use and rebuilt when the cached copy no longer matches.
    fn snapshot_cached(&self, dir: &Path) -> Result<SnapshotLookup> {
        let cancel = || cancelled().is_err();
        match SNAPSHOT_CACHE.lookup_or_materialize(self.snapshot_request(dir)?, &cancel) {
            Ok(lookup) => Ok(lookup),
            Err(_) if cancel() => Err(crate::studio_training::user_cancellation()
                .context("Job stopped at a safe boundary")),
            Err(error) => Err(error.into()),
        }
    }

    /// Materialize a private snapshot without retaining it (measurement path).
    fn snapshot_fresh(&self, dir: &Path) -> Result<PackageSnapshot> {
        let cancel = || cancelled().is_err();
        match PackageSnapshot::materialize(self.snapshot_request(dir)?, &cancel) {
            Ok(snapshot) => Ok(snapshot),
            Err(_) if cancel() => Err(crate::studio_training::user_cancellation()
                .context("Job stopped at a safe boundary")),
            Err(error) => Err(error.into()),
        }
    }
}

// The tokenizer is admitted from the exact bytes that were read, and the
// session cache refuses any other digest, so a later decode cannot use bytes
// other than the ones whose digest admitted the selected package.
fn inspect_package(
    dir: &Path,
    require_tokenizer: bool,
    stream_checkpoint: bool,
) -> Result<Admission> {
    // Nothing here runs unless diagnostics were requested: an ordinary inspect
    // must not pay a /proc read to support a counter nobody asked for.
    let io_before = if load_stats_enabled() { proc_io() } else { None };
    let weights_phase = hierarchos_vulkan::profile::PhaseGuard::enter("admission.weights");
    let checkpoint_path = dir.join("model.safetensors");
    let shard_index_path = dir.join("model.safetensors.index.json");
    let sharded = fs::symlink_metadata(&shard_index_path).is_ok();
    let checkpoint_started = std::time::Instant::now();
    let cancel = || cancelled().is_err();
    let (checkpoint_bytes, tensor_count, weights_digest, checkpoint_fp32_bytes, admitted_checkpoint) = if sharded {
        // Sharded packages are inspected from headers and streamed digests
        // only; the shards are never concatenated into one host buffer.
        ensure!(
            stream_checkpoint,
            "Sharded SafeTensors packages load through the streaming package admission path"
        );
        let (bytes, tensors, digest, fp32_bytes) = inspect_sharded_package(dir, &shard_index_path, &cancel)?;
        (bytes, tensors, digest, fp32_bytes, None)
    } else if stream_checkpoint {
        let inspection = match hierarchos_inference::inspect_safetensors_file_cancellable(
            &checkpoint_path,
            if cfg!(feature = "studio") && stream_checkpoint { u64::MAX } else { 64 << 20 },
            &cancel,
        ) {
            Ok(inspection) => inspection,
            Err(_) if cancel() => {
                return Err(crate::studio_training::user_cancellation()
                    .context("Job stopped at a safe boundary"))
            }
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("Invalid checkpoint {}", checkpoint_path.display()))
            }
        };
        ensure!(inspection.tensors > 0, "Empty SafeTensors package");
        (
            inspection.bytes as usize,
            inspection.tensors,
            inspection.digest,
            inspection.fp32_bytes,
            None,
        )
    } else {
        // Inference and training need the tensor bytes. The whole-file
        // admission retains the exact validated bytes for the job snapshot.
        let admitted = match hierarchos_inference::admit_safetensors_file_cancellable(
            &checkpoint_path,
            if cfg!(feature = "studio") && stream_checkpoint { u64::MAX } else { 64 << 20 },
            &cancel,
        ) {
            Ok(admitted) => admitted,
            Err(_) if cancel() => {
                return Err(crate::studio_training::user_cancellation()
                    .context("Job stopped at a safe boundary"))
            }
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("Invalid checkpoint {}", checkpoint_path.display()))
            }
        };
        (
            admitted.bytes.len(),
            admitted.tensors,
            admitted.digest.clone(),
            admitted.fp32_bytes,
            Some(admitted),
        )
    };
    let checkpoint_read_micros = checkpoint_started.elapsed().as_micros() as u64;
    drop(weights_phase);
    ADMISSION_HASHED_BYTES.fetch_add(checkpoint_bytes as u64, Ordering::Relaxed);
    ADMISSION_HASH_MICROS.fetch_add(checkpoint_read_micros, Ordering::Relaxed);
    admission_barrier("inspection");
    let config_phase = hierarchos_vulkan::profile::PhaseGuard::enter("admission.config");
    let coherent = dir.join("hierarchos_rust_config.json").exists();
    ensure!(
        coherent != dir.join("config.json").exists(),
        "Provide exactly one model config"
    );
    let config_name = if coherent {
        "hierarchos_rust_config.json"
    } else {
        "config.json"
    };
    let config = read(&dir.join(config_name), 1 << 20)?;
    let config_digest = hash(&config);
    let (arch, vocab, context, eos) = if coherent {
        let c = ModelConfig::from_json_slice(&config)?;
        ensure!(
            c.context_dim <= 4096 && c.max_h_steps <= 32 && c.max_l_steps <= 32,
            "Exceeds coherent probe limits"
        );
        ("coherent-v9".to_string(), c.vocab_size, 0usize, Vec::new())
    } else {
        let value: serde_json::Value = serde_json::from_slice(&config)?;
        let c = Config::from_hf_value(&value)?;
        ensure!(
            if cfg!(feature = "studio") {
                c.validate()?;
                c.hidden_size <= 32768 && c.num_layers <= 256 && c.num_heads <= 512
                    && c.num_key_value_heads <= 512 && c.head_dim <= 2048 && c.intermediate_size <= 262144
            } else { c.hidden_size <= 2048 && c.num_layers <= 32 && c.num_heads <= 64 },
            "Model exceeds mobile qualification bounds"
        );
        let context = if cfg!(feature = "studio") { c.max_position_embeddings } else { 0 };
        let eos = if cfg!(feature = "studio") && !value["eos_token_id"].is_null() {
            let ids: Vec<u32> = if value["eos_token_id"].is_array() {
                serde_json::from_value(value["eos_token_id"].clone())?
            } else {
                vec![serde_json::from_value(value["eos_token_id"].clone())?]
            };
            ensure!(
                ids.iter().all(|&id| (id as usize) < c.vocab_size),
                "Invalid EOS token"
            );
            ids
        } else {
            Vec::new()
        };
        (c.architecture.model_type().to_string(), c.vocab_size, context, eos)
    };
        ensure!((1..=262144).contains(&vocab), "Invalid vocabulary");
    drop(config_phase);
    let mut meta = json!(
        {"architecture":arch,"vocab":vocab,"tensors":tensor_count,
        "bytes":checkpoint_bytes,"fp32WeightBytes":checkpoint_fp32_bytes,"weights":weights_digest,"config":config_digest.clone(),"qualified":false});
    if context > 0 {
        meta["context"] = json!(context);
    }
    if !eos.is_empty() {
        meta["eos"] = json!(eos);
    }
    // Optional tokenizer metadata: chat template text and special-token strings.
    // Its digest joins the Studio package identity when present so two packages
    // that differ only in conversation formatting cannot share a folder.
    let (template_meta, template_digest) = {
        let _phase =
            hierarchos_vulkan::profile::PhaseGuard::enter("admission.chat_metadata");
        chat_metadata(dir)?
    };
    if let Some(digest) = &template_digest {
        meta["tokenizerConfig"] = json!(digest);
        meta["chatTemplate"] = json!(template_meta.template.is_some());
        meta["templateNote"] = json!(template_meta.note);
    }
    cancelled()?;
    let mut tokenizer_costs = None;
    let mut tokenizer_digest = None;
    let validate_started = std::time::Instant::now();
    let tokenizer = if require_tokenizer {
        let _phase =
            hierarchos_vulkan::profile::PhaseGuard::enter("admission.tokenizer");
        let (t, digest, costs) = load_tokenizer(dir, vocab)?;
        meta["tokenizer"] = json!(digest.clone());
        tokenizer_digest = Some(digest);
        tokenizer_costs = Some(costs);
        Some(t)
    } else {
        None
    };
    let validate_micros = validate_started.elapsed().as_micros() as u64;
    report_load_stats(
        "inspect",
        (checkpoint_bytes, checkpoint_read_micros),
        tokenizer_costs,
        validate_micros,
        io_before,
    );
    cancelled()?;
    let admitted = admitted_checkpoint.map(|admitted| AdmittedFiles {
        weights: admitted.bytes,
        weights_digest: admitted.digest,
        config_name: config_name.to_string(),
        config,
        config_digest,
    });
    Ok(Admission {
        meta,
        tokenizer,
        tokenizer_digest,
        admitted,
    })
}

/// Validated shard index: the index digest bound into the package identity and
/// the exact shard file names its `weight_map` references.
struct ShardIndexInventory {
    index_digest: [u8; 32],
    shards: std::collections::BTreeSet<String>,
    tensors: std::collections::BTreeMap<String, String>,
}

/// Authoritative Android validation of `model.safetensors.index.json`. Package
/// admission (identity digest) and private member validation both use this one
/// inventory, so the shards bound into the package identity and the shards
/// allowed inside the package folder can never diverge.
///
/// Structural JSON parsing is the shared duplicate-aware reader in
/// `shared/shard_index.rs`: a duplicate top-level `weight_map` object (also
/// when spelled through JSON escapes), a tensor listed twice, a missing or
/// non-object `weight_map`, a non-string target and malformed JSON are
/// rejected before any model selection. Android then applies its own target
/// policy (flat package folder) and builds the tensor/shard inventory.
fn validate_shard_index_bytes(index_bytes: &[u8]) -> Result<ShardIndexInventory> {
    ensure!(
        !index_bytes.is_empty() && index_bytes.len() <= 16 << 20,
        "Shard index exceeds its size limit"
    );
    // Shared duplicate-aware reader plus the shared non-empty weight_map
    // invariant (`shared/shard_index.rs::parse_weight_map_non_empty`).
    let map = crate::shard_index::parse_weight_map_non_empty(index_bytes)
        .map_err(anyhow::Error::msg)?;
    let mut shards = std::collections::BTreeSet::new();
    let mut tensors = std::collections::BTreeMap::new();
    for (tensor, target) in map {
        ensure!(
            !tensor.is_empty() && tensor.len() <= 512,
            "Invalid tensor name in model.safetensors.index.json"
        );
        crate::hf_acquisition::validate_relative_path(&target).map_err(|e| anyhow!(e))?;
        ensure!(
            target.ends_with(".safetensors")
                && target != "model.safetensors"
                && target != "model.safetensors.index.json",
            "model.safetensors.index.json references unsupported shard '{target}'"
        );
        ensure!(
            !target.contains('/'),
            "Shard '{target}' must be stored directly in the package folder"
        );
        shards.insert(target.clone());
        tensors.insert(tensor, target);
    }
    let mut index_digest = [0u8; 32];
    index_digest.copy_from_slice(&Sha256::digest(index_bytes));
    Ok(ShardIndexInventory {
        index_digest,
        shards,
        tensors,
    })
}

/// Checks-build only: exercise the exact production Android shard-index
/// admission function over raw `model.safetensors.index.json` bytes. The
/// golden-inventory control sends every shared fixture case through this entry,
/// so Android admission (including the shared non-empty weight_map invariant
/// and the flat-package path policy) is verified against the same inventory as
/// the Desktop and HF consumers. There is no substitute algorithm here: the
/// real `validate_shard_index_bytes` runs, and the production build compiles
/// this function and its request operation out.
#[cfg(feature = "diagnostics")]
pub(super) fn diagnostic_android_shard_admission(index_bytes: &[u8]) -> Value {
    match validate_shard_index_bytes(index_bytes) {
        Ok(inventory) => json!({
            "accepted": true,
            "shards": inventory.shards.into_iter().collect::<Vec<_>>(),
            "tensorCount": inventory.tensors.len(),
        }),
        Err(error) => json!({"accepted": false, "error": format!("{error:#}")}),
    }
}

/// Validate a sharded SafeTensors package directory from headers and streamed
/// digests only. Weights are never concatenated or loaded into memory here.
///
/// The index contract is the shared one: `weight_map` must be a non-empty
/// object whose values are unique-ish safe relative `.safetensors` paths that
/// are not `model.safetensors` or the index itself. Android private packages
/// keep every shard directly in the package folder, so a nested shard path is
/// rejected instead of risking a package-layout mismatch. Each referenced shard
/// must be a regular file present at this revision and pass the same bounded
/// SafeTensors admission as a single-file checkpoint. The package digest binds
/// the index digest and each shard digest in sorted shard order.
fn inspect_sharded_package(
    dir: &Path,
    index_path: &Path,
    cancel: &dyn Fn() -> bool,
) -> Result<(usize, usize, String, u64)> {
    let index_meta = fs::symlink_metadata(index_path)?;
    ensure!(
        index_meta.file_type().is_file(),
        "Shard index is not a regular file"
    );
    ensure!(
        index_meta.len() > 0 && index_meta.len() <= 16 << 20,
        "Shard index exceeds its size limit"
    );
    let index_bytes = fs::read(index_path)?;
    let inventory = validate_shard_index_bytes(&index_bytes)?;
    let mut total_bytes = 0usize;
    let mut shard_fp32_bytes = Vec::with_capacity(inventory.shards.len());
    let mut seen_tensors = std::collections::BTreeSet::new();
    let mut digest = Sha256::new();
    digest.update(b"hierarchos-android-shards-v1\0");
    digest.update(inventory.index_digest);
    for shard in &inventory.shards {
        let path = dir.join(shard);
        let meta = fs::symlink_metadata(&path)
            .with_context(|| format!("model.safetensors.index.json references missing shard '{shard}'"))?;
        ensure!(
            meta.file_type().is_file(),
            "Shard '{shard}' is not a regular file"
        );
        let (inspection, metadata) = match
            hierarchos_inference::inspect_safetensors_metadata_cancellable(&path, u64::MAX, cancel)
        {
            Ok(value) => value,
            Err(_) if cancel() => {
                return Err(crate::studio_training::user_cancellation()
                    .context("Job stopped at a safe boundary"))
            }
            Err(error) => return Err(error).with_context(|| format!("Invalid shard {shard}")),
        };
        ensure!(inspection.tensors > 0, "Empty SafeTensors shard '{shard}'");
        let mut actual = std::collections::BTreeSet::new();
        for (name, _) in metadata.tensors() {
            ensure!(
                seen_tensors.insert(name.clone()),
                "Duplicate tensor definition across shards: '{name}'"
            );
            actual.insert(name.clone());
        }
        ensure!(
            actual.len() == inspection.tensors,
            "Shard '{shard}' tensor inventory does not match its header"
        );
        let expected: std::collections::BTreeSet<String> = inventory
            .tensors
            .iter()
            .filter(|(_, target)| target.as_str() == shard)
            .map(|(name, _)| name.clone())
            .collect();
        if let Some(name) = actual.difference(&expected).next() {
            anyhow::bail!(
                "Shard '{shard}' defines tensor '{name}' that model.safetensors.index.json maps elsewhere or does not list"
            );
        }
        if let Some(name) = expected.difference(&actual).next() {
            anyhow::bail!(
                "model.safetensors.index.json maps tensor '{name}' to shard '{shard}', but the shard does not contain it"
            );
        }
        total_bytes = total_bytes
            .checked_add(inspection.bytes as usize)
            .context("Shard byte total overflow")?;
        shard_fp32_bytes.push(inspection.fp32_bytes);
        digest.update(shard.as_bytes());
        digest.update([0u8]);
        digest.update(inspection.digest.as_bytes());
    }
    ensure!(
        seen_tensors.len() == inventory.tensors.len(),
        "Shard tensor total does not match model.safetensors.index.json"
    );
    let total_fp32_bytes = hierarchos_inference::checked_fp32_total(shard_fp32_bytes)?;
    Ok((
        total_bytes,
        seen_tensors.len(),
        format!("{:x}", digest.finalize()),
        total_fp32_bytes,
    ))
}

/// Private Studio package members. Acquisition provenance
/// (`hierarchos_hf_manifest.json`) and sharded SafeTensors layouts (index plus
/// the exact shards the index maps) are part of the package identity; every
/// other file is rejected so an acquired package can only contain loaded
/// material.
fn validate_private_package_members(dir: &Path) -> Result<Vec<String>> {
    // A package must not carry both a single-file model and a shard index:
    // the sharded digest would be admitted while the loader prefers
    // model.safetensors, so the two views of the package would disagree.
    let shard_index_path = dir.join("model.safetensors.index.json");
    let index_present = fs::symlink_metadata(&shard_index_path)
        .map(|meta| meta.file_type().is_file())
        .unwrap_or(false);
    ensure!(
        !(index_present && dir.join("model.safetensors").exists()),
        "Model package contains both model.safetensors and model.safetensors.index.json"
    );
    // Same authoritative inventory as package admission: the shards bound
    // into the identity and the shards allowed in the folder cannot diverge.
    let allowed_shards: std::collections::BTreeSet<String> = if index_present {
        let index_meta = fs::symlink_metadata(&shard_index_path)?;
        ensure!(
            index_meta.file_type().is_file()
                && index_meta.len() > 0
                && index_meta.len() <= 16 << 20,
            "Shard index exceeds its size limit"
        );
        let index_bytes = fs::read(&shard_index_path)?;
        validate_shard_index_bytes(&index_bytes)?.shards
    } else {
        std::collections::BTreeSet::new()
    };
    let mut names = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_str().context("Unexpected package member")?;
        let fixed = matches!(
            name,
            "config.json"
                | "hierarchos_rust_config.json"
                | "model.safetensors"
                | "model.safetensors.index.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "special_tokens_map.json"
                | "added_tokens.json"
                | "generation_config.json"
                | "chat_template.json"
                | "package.json"
                | "hierarchos_hf_manifest.json"
        );
        ensure!(
            entry.file_type()?.is_file() && (fixed || allowed_shards.contains(name)),
            "Unexpected package member"
        );
        names.push(name.to_owned());
    }
    Ok(names)
}

fn encoder_decoder_arch(architecture: &str, config: Option<&Value>) -> bool {
    config.and_then(|c| c.get("is_encoder_decoder")).and_then(Value::as_bool) == Some(true)
        || matches!(architecture, "t5" | "mt5" | "umt5" | "switch_transformers" | "t5gemma" | "bart"
            | "mbart" | "plbart" | "mvp" | "blenderbot" | "pegasus" | "m2m100" | "marian" | "fsmt"
            | "blenderbot-small" | "bigbird_pegasus" | "pegasus_x" | "trocr")
}

/// Flatten the first batch of inline rows into [x, y] pairs with the shared
/// padding and masking rule. The result is recorded in the checkpoint identity
/// so resume compares the actual training rows, not a placeholder.
fn flatten_inline_batch(rows: &[Vec<u32>], batch: usize, seq: usize) -> Result<Vec<u32>> {
    let mut bx = vec![0u32; batch * seq];
    let mut by = vec![0u32; batch * seq];
    let mut bm = vec![0f32; batch * seq];
    for slot in 0..batch {
        crate::dataset_stream::fill_batch_row(&rows[slot], slot, seq, &mut bx, &mut by, &mut bm)?;
    }
    let mut flat = Vec::with_capacity(batch * 2 * seq);
    for slot in 0..batch {
        flat.extend_from_slice(&bx[slot * seq..(slot + 1) * seq]);
        flat.extend_from_slice(&by[slot * seq..(slot + 1) * seq]);
    }
    Ok(flat)
}

/// Verify one saved adapter against the selected base package with the shared
/// portable identity implementation used by Desktop Studio.
pub(super) fn adapter_check(q: &Value) -> Result<Value> {
    let base = if q["package"].is_object() {
        crate::adapter_identity::BaseIdentity::from_package(&q["package"])?
    } else {
        let dir = Path::new(string(q, "model")?);
        ensure!(dir.is_absolute() && dir.is_dir(), "Select an imported package");
        let admission = inspect_package(dir, true, true)?;
        crate::adapter_identity::BaseIdentity::from_package(&admission.meta)?
    };
    let adapter = Path::new(string(q, "adapter")?);
    let shape = fs::symlink_metadata(adapter)?;
    ensure!(
        shape.file_type().is_dir() && !shape.file_type().is_symlink(),
        "Adapter path must be a regular directory"
    );
    let summary = crate::adapter_identity::verify(adapter, &base)?;
    Ok(json!({"ok": true, "adapter": summary}))
}

/// Authoritative full-training checkpoint archive check shared with Desktop.
///
/// The backend derives the permitted and required member set from the
/// validated manifest (manifest, declared SafeTensors shards and declared
/// extension payloads). Android import/export call this instead of keeping a
/// separate member allow-list.
pub(super) fn checkpoint_archive(q: &Value) -> Result<Value> {
    let dir = Path::new(string(q, "model")?);
    ensure!(dir.is_absolute() && dir.is_dir(), "Select an imported checkpoint");
    let verify = q["verify"].as_bool().unwrap_or(true);
    let strict = q["strict"].as_bool().unwrap_or(true);
    // Archive import stages exactly the declared members and validates with
    // `strict` (the default). Live Android checkpoints keep local sidecars
    // (package copies and android.json) beside the archive members, so export
    // asks for the live validator: every declared member is still verified
    // and only the declared member set is ever packed.
    let manifest = if strict {
        hierarchos_vulkan::validate_full_training_checkpoint_archive_directory(dir, verify)?
    } else {
        hierarchos_vulkan::validate_live_full_training_checkpoint_archive(dir, verify)?
    };
    if let Some(package) = q.get("package").filter(|package| package.is_object()) {
        let identity = manifest
            .base_model_identity
            .as_deref()
            .context("Checkpoint lacks portable model identity")?;
        let identity: Value =
            serde_json::from_str(identity).context("Checkpoint base identity is invalid")?;
        let identity = identity
            .as_object()
            .context("Checkpoint base identity is invalid")?;
        for key in ["architecture", "config", "weights", "tokenizer", "tokenizerConfig"] {
            let saved = identity.get(key).and_then(Value::as_str).unwrap_or("");
            let current = package.get(key).and_then(Value::as_str).unwrap_or("");
            ensure!(saved == current, "Checkpoint base mismatch: {key}");
        }
    }
    let members = hierarchos_vulkan::full_training_checkpoint_archive_members(&manifest)?;
    Ok(json!({
        "step": manifest.optimizer_step,
        "members": members
            .iter()
            .map(|member| json!({"name": member.name, "bytes": member.bytes, "sha256": member.sha256}))
            .collect::<Vec<_>>(),
    }))
}

/// Authoritative capability report for the selected package.
///
/// Derived from the shared backend config parser, the sealed graph's causal
/// attention support and the package metadata. The application does not keep
/// a separate architecture whitelist; a package the backend can parse and
/// validate reports its available objectives and parameter modes here.
pub(super) fn capabilities(q: &Value) -> Result<Value> {
    let dir = Path::new(string(q, "model")?);
    ensure!(dir.is_absolute() && dir.is_dir(), "Select an imported package");
    let admission = inspect_package(dir, true, true)?;
    let meta = admission.meta;
    let architecture = meta["architecture"].as_str().unwrap_or_default().to_string();
    let coherent = architecture == "coherent-v9";
    let raw: Option<Value> = if coherent {
        None
    } else {
        Some(serde_json::from_slice(&read(&dir.join("config.json"), 1 << 20)?)?)
    };
    let encoder_decoder = encoder_decoder_arch(&architecture, raw.as_ref());
    let mut training = json!({
        "available": false,
        "objectives": [],
        "parameterModes": [],
        "inputFormats": [],
        "reason": "",
    });
    let mut adapter_inference = false;
    let mut inference_streamed = false;
    let mut reason = String::new();
    if coherent {
        // coherent-v9 has no HF config; describe it through the same canonical
        // TrainingCapability serialization as every other package, then add
        // the transport metadata below.
        let report = hierarchos_vulkan::training_capability::TrainingCapability {
            architecture: architecture.clone(),
            inference: true,
            inference_modes: vec!["resident"],
            objectives: vec!["causal_lm"],
            parameter_modes: vec!["full"],
            lora_targets: Vec::new(),
            lora_rank: [1, 64],
            lora_unavailable: Some("LoRA is unavailable for this objective"),
            optimizer: "adamw",
            precision: vec!["FP32"],
            full_checkpoint: None,
            full_resume: false,
            peft_checkpoint: None,
            adapter_inference: false,
            adapter_export: false,
            input_modalities: vec!["text"],
            execution_modes: vec!["resident"],
            full_training_unavailable: None,
            training_unavailable: None,
        };
        training = report.to_json_value();
        training["available"] = json!(true);
        training["inputFormats"] = json!(["jsonl:text", "jsonl:input_ids", "plain:text"]);
        training["batch"] = json!([1, 1]);
        training["sequence"] = json!([1, 128]);
        training["steps"] = json!([1, 100000]);
        training["resume"] = json!("none");
    } else if let Some(raw) = raw.as_ref() {
        match Config::from_hf_value(raw).and_then(|c| {
            c.validate()?;
            Ok(c)
        }) {
            Ok(config) => {
                // Authoritative capability report from the shared backend.
                let report = hierarchos_vulkan::training_capability::package_training_capability(&config,raw);
                let causal = report.objectives.contains(&"causal_lm");
                let full_resume = report.full_resume;
                adapter_inference=report.adapter_inference;
                inference_streamed = causal;
                // Canonical serialization from the authoritative capability
                // report; transport metadata is added on top.
                training = report.to_json_value();
                training["available"] = json!(report.full_training());
                training["inputFormats"] = if causal {json!(["jsonl:text","jsonl:input_ids","plain:text"])}
                    else if report.objectives.contains(&"image_text"){json!(["jsonl:pixel_values,input_ids"])}
                    else if encoder_decoder {json!(["jsonl:source,target","jsonl:source_ids,target_ids"])}
                    else {json!(["jsonl:input_ids,labels","jsonl:text (requires mask token)"])};
                training["batch"] = json!([1, 8]);
                training["sequence"] = json!([2, config.max_position_embeddings]);
                training["context"] = json!(config.max_position_embeddings);
                training["steps"] = json!([1, 100000]);
                training["resume"] = json!(if report.peft_training() { "lora" } else if full_resume { "full" } else { "none" });
                if report.peft_training() {
                    training["loraCheckpoint"] = json!("adapter+adamw+dataset");
                }
                if !report.full_training() {
                    reason = report.training_unavailable.unwrap_or("No Studio objective").to_owned();
                }
            }
            Err(e) => reason = format!("{e:#}"),
        }
    }
    if !reason.is_empty() {
        training["reason"] = json!(reason);
    }
    Ok(json!({
        "architecture": architecture,
        "context": meta["context"],
        "vocab": meta["vocab"],
        "package": meta,
        "training": training,
        "inference": {
            "modes": if inference_streamed { json!(["resident", "streamed"]) } else { json!(["resident"]) },
            "adapterInference": adapter_inference,
            "generation": coherent || training["objectives"].as_array().is_some_and(|v|v.iter().any(|x|x=="causal_lm")),
            "adapterModes": if adapter_inference { json!(["resident"]) } else { json!([]) },
        },
        "dataset": {
            "format": "jsonl",
            "fields": ["text", "input_ids"],
            "aggregateSizeLimit": null,
            "recordLimitBytes": crate::dataset_stream::MAX_RECORD_BYTES,
            "streaming": true,
            "unknownLengthStreams": "staged",
        }
    }))
}

fn words(values: &[f32]) -> Result<Value> {
    ensure!(values.iter().all(|x| x.is_finite()), "Non-finite result");
    Ok(json!(values
        .iter()
        .map(|x| x.to_bits())
        .collect::<Vec<_>>()))
}

#[cfg(feature = "diagnostics")]
fn replay(dir: &Path, d: &VulkanDevice) -> Result<Value> {
    let load = |name: &str, expected: &str| -> Result<Vec<f32>> {
        let v = read(&dir.join(format!("step0_layer22.{name}.f32")), 155648)?;
        ensure!(hash(&v) == expected, "Unexpected cap-b22 input");
        Ok(v.chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect())
    };
    let gate = "cfd0986625e9a508715aa4e8411d50852fd26bc900bf5d6c34d6ea676ed7b0a4";
    let up = "d5b24cd3521011ac5d2e188c17be332ee94c02c67c351f5d4010328fcd70b172";
    let out = android::replay_silu(d, PROBE, &load("gate", gate)?, &load("up", up)?)?;
    Ok(json!({"gate":gate,"up":up,"bits":words(&out)?,"scope":"new replay, not original dispatch"}))
}

/// Compare the platform math library against the shared pure-Rust `libm`
/// implementations the deterministic policy uses. A difference here is direct
/// evidence that the CPU parity gap is a platform-libm effect, not a model
/// defect.
#[cfg(feature = "diagnostics")]
fn math_probe() -> Value {
    let mut x = -20.0f32;
    let mut samples = 0u64;
    let mut differing = [0u64; 4];
    let mut examples = vec![];
    while x < 20.0 {
        samples += 1;
        // `exp32`/`tanh32`/... are the shared deterministic implementations;
        // `x.exp()` is whatever this device's libm does.
        let pairs = [
            ("exp", x.exp(), hierarchos_inference::exp32(x)),
            ("tanh", x.tanh(), hierarchos_inference::tanh32(x)),
            ("ln_1p", x.ln_1p(), hierarchos_inference::ln_1p32(x)),
            (
                "powf_m05",
                x.powf(-0.5),
                hierarchos_inference::powf32(x, -0.5),
            ),
        ];
        for (index, (name, native, shared)) in pairs.into_iter().enumerate() {
            if native.to_bits() != shared.to_bits() {
                differing[index] += 1;
                if examples.len() < 6 {
                    examples.push(json!({
                        "fn": name,
                        "x": x,
                        "native": format!("{:08x}", native.to_bits()),
                        "libm": format!("{:08x}", shared.to_bits()),
                    }));
                }
            }
        }
        x += 0.0009765625;
    }
    json!({
        "samples": samples,
        "exp": differing[0],
        "tanh": differing[1],
        "ln_1p": differing[2],
        "powf_m05": differing[3],
        "policy": hierarchos_inference::TRANSCENDENTAL_POLICY,
        "examples": examples,
    })
}

/// Explicit admission for every route that can copy training tensors.
///
/// Ordinary execution, checkpoint export and optimizer serialization never ask
/// for these flags, so they need no token. A debug request must name the class
/// of capture it wants. The `legacy-` tokens replay a sealed historical request
/// without silently keeping the old unadmitted route.
fn admit_capture(q: &Value, purpose: &str) -> Result<()> {
    let diagnostics = q
        .get("diagnostics")
        .context("This capture needs an explicit diagnostic admission")?;
    let token = diagnostics
        .get("admission")
        .and_then(Value::as_str)
        .context("The diagnostic admission string is missing")?;
    let accepted: &[&str] = match purpose {
        "qualification" => &["qualification-capture/v2", "legacy-qualification-capture/v1"],
        "diagnostic" => &["diagnostic-capture/v2", "legacy-diagnostic-capture/v1"],
        _ => anyhow::bail!("Unknown capture purpose"),
    };
    ensure!(accepted.contains(&token), "Capture admission {token} is not valid for {purpose}");
    ensure!(
        diagnostics.get("purpose").and_then(Value::as_str) == Some(purpose),
        "Capture admission purpose does not match the requested route"
    );
    Ok(())
}

/// Explicit diagnostic capability admission at the worker boundary.
///
/// The regular production library is reached from the application through
/// JNI, which passes `qualification = false` unless the `diagnostics` build
/// feature is enabled. Qualification operations and diagnostic request fields
/// are admitted only through the external `hierarchos_qualify` entry (or a
/// checks build compiled with `diagnostics`), so the production native cannot
/// expose the test-only execution routes to the application even where they
/// remain compiled for the frozen qualification campaign.
/// Capability classification of a request operation or field that sits outside
/// the ordinary production request surface.
///
/// Admission consults this one table, so the production request surface, the
/// qualification boundary and any supported diagnostic capabilities have a
/// single owner. `Production` entries are the documented production request
/// operations and fields reachable through the Android JNI. `QualificationOnly`
/// entries are rejected on the production JNI unless the external `qualify`
/// entry admitted the request (or the checks build compiles `diagnostics`);
/// `SupportedDiagnostic` entries would be explicit, documented diagnostic
/// capabilities reachable through the production JNI (currently none: the two
/// former entries `captureLogits` and `compareHeads` are qualification-only).
/// The production gate is an allowlist: unknown operations and unknown request
/// fields are rejected, not ignored, and qualification controls are rejected at
/// every nesting level.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RequestCapability {
    Production,
    QualificationOnly,
    #[allow(dead_code)]
    SupportedDiagnostic,
}

pub(crate) struct RequestCapabilityEntry {
    pub name: &'static str,
    pub is_operation: bool,
    pub capability: RequestCapability,
    pub rationale: &'static str,
}

/// Authoritative request capability policy. One entry per operation or field
/// name; admission and its tests read this table only.
///
/// Threat model: this gate separates the production Studio request surface from
/// the qualification and diagnostic surfaces. It is not a sandbox against the
/// app's own process; the external `qualify` entry and the checks build keep
/// the full diagnostic surface for exact-production-native qualification.
pub(crate) const REQUEST_CAPABILITY_POLICY: &[RequestCapabilityEntry] = &[
    // Production operations: the documented Android Studio JNI request surface.
    RequestCapabilityEntry { name: "validate", is_operation: true, capability: RequestCapability::Production, rationale: "authoritative package validation (importer and acquisition)" },
    RequestCapabilityEntry { name: "release", is_operation: true, capability: RequestCapability::Production, rationale: "session release (model switch, memory pressure, thermal stop, backgrounding)" },
    RequestCapabilityEntry { name: "trimPool", is_operation: true, capability: RequestCapability::Production, rationale: "trim the resident staging buffer pool" },
    RequestCapabilityEntry { name: "residentState", is_operation: true, capability: RequestCapability::Production, rationale: "read-only retained-resource snapshot" },
    RequestCapabilityEntry { name: "inspect", is_operation: true, capability: RequestCapability::Production, rationale: "admitted GPU inventory" },
    RequestCapabilityEntry { name: "capabilities", is_operation: true, capability: RequestCapability::Production, rationale: "package training and inference capability report" },
    RequestCapabilityEntry { name: "adapter_check", is_operation: true, capability: RequestCapability::Production, rationale: "shared portable adapter identity verification" },
    RequestCapabilityEntry { name: "checkpoint_archive", is_operation: true, capability: RequestCapability::Production, rationale: "shared full-training checkpoint archive verification" },
    RequestCapabilityEntry { name: "chat_template", is_operation: true, capability: RequestCapability::Production, rationale: "Studio chat template rendering" },
    RequestCapabilityEntry { name: "hf_plan", is_operation: true, capability: RequestCapability::Production, rationale: "shared Hugging Face acquisition planning" },
    RequestCapabilityEntry { name: "hf_finalize", is_operation: true, capability: RequestCapability::Production, rationale: "shared Hugging Face acquisition finalization" },
    RequestCapabilityEntry { name: "hf_verify", is_operation: true, capability: RequestCapability::Production, rationale: "shared Hugging Face manifest verification" },
    RequestCapabilityEntry { name: "forward", is_operation: true, capability: RequestCapability::Production, rationale: "forward inference" },
    RequestCapabilityEntry { name: "generate", is_operation: true, capability: RequestCapability::Production, rationale: "streamed generation" },
    RequestCapabilityEntry { name: "predict", is_operation: true, capability: RequestCapability::Production, rationale: "Studio prediction" },
    RequestCapabilityEntry { name: "train", is_operation: true, capability: RequestCapability::Production, rationale: "full training" },
    RequestCapabilityEntry { name: "lora", is_operation: true, capability: RequestCapability::Production, rationale: "LoRA training" },
    RequestCapabilityEntry { name: "coherent_train", is_operation: true, capability: RequestCapability::Production, rationale: "coherent-v9 training" },
    RequestCapabilityEntry { name: "infer", is_operation: true, capability: RequestCapability::Production, rationale: "coherent-v9 inference" },
    // Production top-level request fields: every field the Studio request
    // builders in RuntimeState, Hf, Library and Native send.
    RequestCapabilityEntry { name: "op", is_operation: false, capability: RequestCapability::Production, rationale: "request operation name" },
    RequestCapabilityEntry { name: "jobId", is_operation: false, capability: RequestCapability::Production, rationale: "queued native job identity" },
    RequestCapabilityEntry { name: "model", is_operation: false, capability: RequestCapability::Production, rationale: "private package or checkpoint directory" },
    RequestCapabilityEntry { name: "expectedPackage", is_operation: false, capability: RequestCapability::Production, rationale: "content-addressed package identity" },
    RequestCapabilityEntry { name: "batch", is_operation: false, capability: RequestCapability::Production, rationale: "batch size" },
    RequestCapabilityEntry { name: "sequence", is_operation: false, capability: RequestCapability::Production, rationale: "sequence length" },
    RequestCapabilityEntry { name: "ids", is_operation: false, capability: RequestCapability::Production, rationale: "token IDs" },
    RequestCapabilityEntry { name: "mask", is_operation: false, capability: RequestCapability::Production, rationale: "attention mask" },
    RequestCapabilityEntry { name: "newTokens", is_operation: false, capability: RequestCapability::Production, rationale: "generation token budget" },
    RequestCapabilityEntry { name: "text", is_operation: false, capability: RequestCapability::Production, rationale: "inline text input" },
    RequestCapabilityEntry { name: "backend", is_operation: false, capability: RequestCapability::Production, rationale: "inference backend selection" },
    RequestCapabilityEntry { name: "adapter", is_operation: false, capability: RequestCapability::Production, rationale: "private adapter checkpoint directory" },
    RequestCapabilityEntry { name: "messages", is_operation: false, capability: RequestCapability::Production, rationale: "chat template messages" },
    RequestCapabilityEntry { name: "addGenerationPrompt", is_operation: false, capability: RequestCapability::Production, rationale: "chat template generation prompt flag" },
    RequestCapabilityEntry { name: "streamedParameters", is_operation: false, capability: RequestCapability::Production, rationale: "Studio weight streaming toggle" },
    RequestCapabilityEntry { name: "headBackend", is_operation: false, capability: RequestCapability::Production, rationale: "coherent-v9 head backend" },
    RequestCapabilityEntry { name: "hostOrderFrontend", is_operation: false, capability: RequestCapability::Production, rationale: "coherent-v9 host-order frontend flag" },
    RequestCapabilityEntry { name: "availableBytes", is_operation: false, capability: RequestCapability::Production, rationale: "host memory budget reading" },
    RequestCapabilityEntry { name: "rank", is_operation: false, capability: RequestCapability::Production, rationale: "LoRA rank" },
    RequestCapabilityEntry { name: "steps", is_operation: false, capability: RequestCapability::Production, rationale: "optimizer steps" },
    RequestCapabilityEntry { name: "lr", is_operation: false, capability: RequestCapability::Production, rationale: "learning rate" },
    RequestCapabilityEntry { name: "output", is_operation: false, capability: RequestCapability::Production, rationale: "private checkpoint destination" },
    RequestCapabilityEntry { name: "microbatches", is_operation: false, capability: RequestCapability::Production, rationale: "coherent-v9 microbatch count" },
    RequestCapabilityEntry { name: "objective", is_operation: false, capability: RequestCapability::Production, rationale: "selected training objective" },
    RequestCapabilityEntry { name: "sourceSequence", is_operation: false, capability: RequestCapability::Production, rationale: "encoder-decoder source length" },
    RequestCapabilityEntry { name: "validateOnly", is_operation: false, capability: RequestCapability::Production, rationale: "dataset validation without training" },
    RequestCapabilityEntry { name: "storageBytes", is_operation: false, capability: RequestCapability::Production, rationale: "host storage reading" },
    RequestCapabilityEntry { name: "dataset", is_operation: false, capability: RequestCapability::Production, rationale: "private staged dataset path" },
    RequestCapabilityEntry { name: "datasetField", is_operation: false, capability: RequestCapability::Production, rationale: "dataset text field name" },
    RequestCapabilityEntry { name: "indexDirectory", is_operation: false, capability: RequestCapability::Production, rationale: "dataset index cache directory" },
    RequestCapabilityEntry { name: "inlineJsonl", is_operation: false, capability: RequestCapability::Production, rationale: "inline JSONL training rows" },
    RequestCapabilityEntry { name: "resume", is_operation: false, capability: RequestCapability::Production, rationale: "private checkpoint to resume" },
    RequestCapabilityEntry { name: "profile", is_operation: false, capability: RequestCapability::Production, rationale: "opt-in profile snapshot" },
    RequestCapabilityEntry { name: "reason", is_operation: false, capability: RequestCapability::Production, rationale: "release request reason" },
    RequestCapabilityEntry { name: "request", is_operation: false, capability: RequestCapability::Production, rationale: "nested shared Hugging Face request" },
    RequestCapabilityEntry { name: "package", is_operation: false, capability: RequestCapability::Production, rationale: "nested model identity object" },
    RequestCapabilityEntry { name: "verify", is_operation: false, capability: RequestCapability::Production, rationale: "checkpoint archive verification toggle" },
    RequestCapabilityEntry { name: "strict", is_operation: false, capability: RequestCapability::Production, rationale: "checkpoint archive member strictness" },
    RequestCapabilityEntry { name: "projected_train", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "projected-training qualification surface" },
    RequestCapabilityEntry { name: "image_train", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "image-training qualification surface" },
    RequestCapabilityEntry { name: "image_probe", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "image-probe qualification surface" },
    RequestCapabilityEntry { name: "backward", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "seeded-backward qualification surface" },
    RequestCapabilityEntry { name: "optimizer_probe", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "optimizer-probe qualification surface" },
    RequestCapabilityEntry { name: "tokenize", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "tokenizer inspection qualification surface" },
    RequestCapabilityEntry { name: "loadstats", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "residency statistics qualification surface" },
    RequestCapabilityEntry { name: "mathprobe", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "numeric primitive probe qualification surface" },
    RequestCapabilityEntry { name: "silu", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "activation replay qualification surface" },
    RequestCapabilityEntry { name: "operands", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "operand capture for qualification" },
    RequestCapabilityEntry { name: "operandWindow", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "operand window capture for qualification" },
    RequestCapabilityEntry { name: "operandAdmission", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "operand admission trace for qualification" },
    RequestCapabilityEntry { name: "capturePlanes", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "intermediate plane capture for qualification" },
    RequestCapabilityEntry { name: "captureLoss", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "loss capture for qualification" },
    RequestCapabilityEntry { name: "captureBackward", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "backward capture for qualification" },
    RequestCapabilityEntry { name: "captureGradients", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "gradient capture for qualification" },
    RequestCapabilityEntry { name: "captureStages", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "stage capture for qualification" },
    RequestCapabilityEntry { name: "captureRouter", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "router capture for qualification" },
    RequestCapabilityEntry { name: "cacheContinuation", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "cached-generation continuation for qualification" },
    RequestCapabilityEntry { name: "probeVector", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "vector probe for qualification" },
    RequestCapabilityEntry { name: "frozenBaseCapture", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "frozen-base capture for qualification" },
    RequestCapabilityEntry { name: "resumeFull", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "full-checkpoint resume for qualification" },
    RequestCapabilityEntry { name: "backward_probe", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "backward probe for qualification" },
    RequestCapabilityEntry { name: "traceFile", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "dispatch trace file for qualification" },
    RequestCapabilityEntry { name: "includeTrace", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "dispatch trace flag for qualification" },
    RequestCapabilityEntry { name: "diagnostics", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "diagnostic envelope for qualification" },
    RequestCapabilityEntry { name: "diagnostic_android_shard_admission", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "Android golden shard-index admission control (checks build only)" },
    RequestCapabilityEntry { name: "diagnostic_cancel_wait_trace", is_operation: true, capability: RequestCapability::QualificationOnly, rationale: "shared completion wait observation toggle (checks build only)" },
    RequestCapabilityEntry { name: "captureLogits", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "raw decode logits bits (validation/android/run_device.py); qualification entry only" },
    RequestCapabilityEntry { name: "compareHeads", is_operation: false, capability: RequestCapability::QualificationOnly, rationale: "labCompare intent head comparison; qualification entry only" },
];

/// Nested request objects admitted on the production JNI and the exact fields
/// each may carry. Any other nested field is rejected. The production Android
/// callers always pass Hugging Face metadata as bounded file paths, never as
/// inline payload objects.
const HF_PRODUCTION_REQUEST_FIELDS: &[&str] = &[
    "repo", "requested_revision", "resolved_revision", "metadataFile", "treeFile",
    "configFile", "indexFile", "dir", "now_unix",
];
/// Model identity object sent by `adapter_check` and `checkpoint_archive`
/// (adapter identity fields plus the validated package metadata fields).
const PACKAGE_IDENTITY_FIELDS: &[&str] = &[
    "id", "architecture", "weights", "config", "tokenizer", "tokenizerConfig", "vocab",
    "tensors", "bytes", "fp32WeightBytes", "context", "eos", "chatTemplate", "templateNote",
    "qualified", "precision", "backend", "loaded", "cacheEligible", "recurrentLayers",
    "native", "source",
];
const MESSAGE_FIELDS: &[&str] = &["role", "content"];
/// Exact request shape the release operation accepts. `reason` is the only
/// payload field; `jobId` is the queued native job identity attached by the
/// application transport. Both are type-checked by `admit_request` before the
/// active-job deferred-release path records anything.
const RELEASE_REQUEST_FIELDS: &[&str] = &["op", "jobId", "reason"];

fn policy_has(name: &str, is_operation: bool, capability: RequestCapability) -> bool {
    REQUEST_CAPABILITY_POLICY.iter().any(|entry| {
        entry.name == name && entry.is_operation == is_operation && entry.capability == capability
    })
}

/// Reject a QualificationOnly field name or operation name at any nesting
/// level, so a nested object cannot smuggle a qualification control past the
/// top-level field check.
fn reject_nested_qualification(value: &Value, path: &str) -> Result<()> {
    match value {
        Value::Object(object) => {
            for (key, item) in object {
                let child = format!("{path}.{key}");
                ensure!(
                    !policy_has(key, false, RequestCapability::QualificationOnly),
                    "Request field '{key}' requires the external qualification entry (nested at {child})"
                );
                if key == "op" {
                    if let Some(name) = item.as_str() {
                        ensure!(
                            !policy_has(name, true, RequestCapability::QualificationOnly),
                            "Operation '{name}' requires the external qualification entry (nested at {child})"
                        );
                    }
                    anyhow::bail!(
                        "Nested request field 'op' at {child} is not part of the production request surface"
                    );
                }
                reject_nested_qualification(item, &child)?;
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                reject_nested_qualification(item, &format!("{path}[{index}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_nested_object_fields(value: &Value, allowed: &[&str], what: &str) -> Result<()> {
    let object = value
        .as_object()
        .with_context(|| format!("Request field '{what}' must be a JSON object"))?;
    for key in object.keys() {
        ensure!(
            allowed.contains(&key.as_str()),
            "Request field '{what}.{key}' is not part of the production request surface"
        );
    }
    Ok(())
}

/// Parse one JNI request with exact duplicate-key rejection at every object
/// level. `serde_json::Value` alone keeps the last value for a repeated key, so
/// two representations of the same field would pass admission on one value and
/// be read as the other. This is the single request parser for both production
/// and qualification entry points.
pub(super) fn parse_request(request: &str) -> Result<Value> {
    struct ExactValue(Value);
    impl<'de> serde::Deserialize<'de> for ExactValue {
        fn deserialize<D: serde::Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            struct ExactVisitor;
            impl<'de> serde::de::Visitor<'de> for ExactVisitor {
                type Value = ExactValue;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a JSON request value")
                }
                fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::Bool(value)))
                }
                fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::from(value)))
                }
                fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::from(value)))
                }
                fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::from(value)))
                }
                fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::String(value.to_owned())))
                }
                fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::String(value)))
                }
                fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::Null))
                }
                fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok(ExactValue(Value::Null))
                }
                fn visit_seq<A: serde::de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    let mut items = Vec::new();
                    while let Some(ExactValue(item)) = seq.next_element::<ExactValue>()? {
                        items.push(item);
                    }
                    Ok(ExactValue(Value::Array(items)))
                }
                fn visit_map<A: serde::de::MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    let mut object = serde_json::Map::new();
                    while let Some(key) = map.next_key::<String>()? {
                        let ExactValue(value) = map.next_value::<ExactValue>()?;
                        if object.insert(key.clone(), value).is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "Duplicate request field '{key}'"
                            )));
                        }
                    }
                    Ok(ExactValue(Value::Object(object)))
                }
            }
            deserializer.deserialize_any(ExactVisitor)
        }
    }
    let ExactValue(value) = serde_json::from_str::<ExactValue>(request)?;
    Ok(value)
}

pub(super) fn admit_request(q: &Value, op: &str, qualification: bool) -> Result<()> {
    if qualification || cfg!(feature = "diagnostics") {
        return Ok(());
    }
    let object = q.as_object().context("Request must be a JSON object")?;
    // 1. QualificationOnly operations and fields are rejected at the top
    // level with the established contract error text.
    for entry in REQUEST_CAPABILITY_POLICY {
        if entry.capability != RequestCapability::QualificationOnly {
            continue;
        }
        if entry.is_operation {
            ensure!(
                entry.name != op,
                "Operation '{op}' requires the external qualification entry"
            );
        } else {
            ensure!(
                q.get(entry.name).is_none(),
                "Request field '{}' requires the external qualification entry",
                entry.name
            );
        }
    }
    // 2. The operation must be an explicit Production entry (allowlist).
    ensure!(
        REQUEST_CAPABILITY_POLICY.iter().any(|entry| {
            entry.is_operation
                && entry.name == op
                && matches!(
                    entry.capability,
                    RequestCapability::Production | RequestCapability::SupportedDiagnostic
                )
        }),
        "Operation '{op}' is not part of the production request surface"
    );
    // 3. Every top-level request field must be an explicit Production entry.
    for key in object.keys() {
        ensure!(
            policy_has(key, false, RequestCapability::Production)
                || policy_has(key, false, RequestCapability::SupportedDiagnostic),
            "Request field '{key}' is not part of the production request surface"
        );
    }
    // 4. Nested objects: reject qualification controls anywhere, and validate
    // the exact shape of the documented nested objects.
    for (key, value) in object {
        if key != "op" {
            reject_nested_qualification(value, &format!("request.{key}"))?;
        }
    }
    if let Some(request) = object.get("request") {
        check_nested_object_fields(request, HF_PRODUCTION_REQUEST_FIELDS, "request")?;
    }
    if let Some(package) = object.get("package") {
        check_nested_object_fields(package, PACKAGE_IDENTITY_FIELDS, "package")?;
    }
    if let Some(messages) = object.get("messages") {
        let items = messages
            .as_array()
            .context("Request field 'messages' must be an array")?;
        for item in items {
            check_nested_object_fields(item, MESSAGE_FIELDS, "messages[]")?;
            let item = item.as_object().expect("checked object");
            for key in MESSAGE_FIELDS {
                ensure!(
                    item.get(*key).is_some_and(Value::is_string),
                    "Request field 'messages[].{key}' must be a string"
                );
            }
        }
    }
    // 5. Release is the only operation the active-job branch can admit while
    // a native job holds the job lock. Its shape is fixed and typed before that
    // deferred path can record a pending release or start a coordinator: a
    // wrong-typed or unrelated field must never become a deferred release.
    if op == "release" {
        for key in object.keys() {
            ensure!(
                RELEASE_REQUEST_FIELDS.contains(&key.as_str()),
                "Request field '{key}' is not part of the release request surface"
            );
        }
        if let Some(job) = object.get("jobId") {
            ensure!(
                job.is_u64(),
                "Request field 'jobId' must be a non-negative integer"
            );
        }
        if let Some(reason) = object.get("reason") {
            ensure!(
                reason.is_string(),
                "Request field 'reason' must be a string"
            );
        }
    }
    Ok(())
}

pub(super) fn execute(
    q: &Value,
    op: &str,
    d: &VulkanDevice,
    qualification: bool,
) -> Result<Value> {
    let _execute_phase = hierarchos_vulkan::profile::PhaseGuard::enter("job.execute");
    // Training, prediction, checkpoint and diagnostic operations never reuse
    // the inference session: they can change model state and need their own
    // request-scoped graph. Drop the resident graph before they allocate. A
    // pending release request invalidates the slot for inference too: a graph
    // whose release was requested must never satisfy a later request.
    if !matches!(op, "forward" | "generate") || pending_release() {
        resident_invalidate();
    }
    if pending_release() || !matches!(op, "train" | "lora") {
        // One large resident graph at most: inference, diagnostics and model
        // operations drop any retained training session before they allocate.
        crate::studio_training::invalidate_training_session_with_reason("job boundary");
    }
    // A failed job must never leave a window armed for the next request on a
    // reused worker, and a new job must never inherit stale operand copies.
    #[cfg(feature = "diagnostics")]
    android::reset_operands();
    #[cfg(feature = "diagnostics")]
    if op == "mathprobe" {
        return Ok(json!({"math": math_probe()}));
    }
    let dir = Path::new(string(q, "model")?);
    #[cfg(debug_assertions)]
    if op == "image_train" {
        return image::execute(q, d, dir);
    }
    #[cfg(debug_assertions)]
    if op == "image_probe" {
        return image_probe::execute(q, d, dir);
    }
    #[cfg(debug_assertions)]
    if op == "projected_train" {
        return projected::execute(q, d, dir);
    }
    #[cfg(feature = "diagnostics")]
    if op == "optimizer_probe" {
        return optimizer_probe::execute(q, d);
    }
    #[cfg(feature = "diagnostics")]
    if op == "silu" {
        return replay(dir, d);
    }
    #[cfg(feature = "diagnostics")]
    if op == "tokenize" {
        let admission = inspect_package(dir, true, false)?;
        let meta = admission.meta;
        let t = admission.tokenizer.context("Missing tokenizer")?;
        let prompts = q["prompts"].as_array().context("Missing prompts")?;
        ensure!(!prompts.is_empty() && prompts.len() <= 16, "Prompt count");
        let mut samples = vec![];
        for prompt in prompts {
            let text = prompt.as_str().context("Invalid prompt")?;
            ensure!(text.len() <= 256, "Prompt too long");
            let encoded = t.encode(text, true).map_err(|e| anyhow!("{e}"))?;
            let ids = encoded.get_ids();
            let prefix = (1..=ids.len()).map(|end| t.decode(&ids[..end],false)
                .map_err(|e| anyhow!("{e}"))).collect::<Result<Vec<_>>>()?;
            samples.push(json!({"text":text, "ids":ids, "prefix":prefix,
                "skip":t.decode(ids,true).map_err(|e| anyhow!("{e}"))?}));
        }
        return Ok(json!({"package":meta,"vocab":t.get_vocab_size(true),
            "examples":samples,"special":t.token_to_id("<|endoftext|>")}));
    }
    report(json!({"phase":"loading"}));
    let expected = q["expectedPackage"].as_str();
    // The Studio importer publishes content-addressed, immutable private folders
    // by atomic rename. Its serialized worker is the only writer and never
    // replaces a published file. Stream the identity check without allocating
    // another checkpoint or copying it back to disk. Other callers still use
    // the validated job snapshot (including the complete lab workflow).
    let private = cfg!(feature = "studio") && expected.is_some();
    let mut package_guard: Option<PrivatePackageGuard> = None;
    let admission = {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("job.admission");
        let require_tokenizer = q["ids"].is_null() || expected.is_some();
        if private {
            let expected_name = expected.context("Missing expected package")?;
            // Android can expose the same files directory under /data/user and
            // /data/data. Check the library and model themselves without comparing
            // the OS-owned prefix to its realpath spelling.
            let library = dir.parent().context("Missing model library")?;
            ensure!(dir.is_absolute() && dir.file_name().and_then(|n| n.to_str()) == expected,
                "Model directory must match the selected package identity");
            ensure!(library.file_name().and_then(|n| n.to_str()) == Some("models")
                && library.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some("files")
                && fs::symlink_metadata(library)?.is_dir() && fs::symlink_metadata(dir)?.is_dir(),
                "Expected regular directories under private files/models");
            let members = {
                let _phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                    "job.admission.members",
                );
                validate_private_package_members(dir)?
            };
            let owned = private_package_owner(dir, library)
                .and_then(|uid| capture_package_generation(dir, &members, uid).map(|g| (uid, g)));
            if let Some((uid, generation)) = owned.as_ref() {
                package_guard = Some(PrivatePackageGuard {
                    dir: dir.to_owned(),
                    uid: *uid,
                    generation: generation.clone(),
                    members: members.clone(),
                });
                admission_barrier("pre_cache_hit");
                if let Some(hit) = verified_private_package_lookup(dir, expected_name, generation)
                {
                    ADMISSION_PRIVATE_HITS.fetch_add(1, Ordering::Relaxed);
                    hit
                } else {
                    ADMISSION_PRIVATE_MISSES.fetch_add(1, Ordering::Relaxed);
                    let _identity_phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                        "job.admission.identity",
                    );
                    admission_barrier("pre_hash");
                    let admission = inspect_package(dir, require_tokenizer, true)?;
                    admission_barrier("post_inspection");
                    remember_verified_private_package(
                        dir,
                        expected_name,
                        *uid,
                        &members,
                        generation,
                        &admission,
                    );
                    admission
                }
            } else {
                // An external, non-owned or non-stat-able package stays on the
                // full authoritative validation path and is never cached.
                ADMISSION_PRIVATE_UNCACHEABLE.fetch_add(1, Ordering::Relaxed);
                let _identity_phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                    "job.admission.identity",
                );
                inspect_package(dir, require_tokenizer, true)?
            }
        } else {
            let _identity_phase =
                hierarchos_vulkan::profile::PhaseGuard::enter("job.admission.identity");
            inspect_package(dir, require_tokenizer, false)?
        }
    };
    let meta = admission.meta.clone();
    let tokenizer = admission.tokenizer.clone();
    // Classify the package for the forward request schema before the whole
    // admission is dropped. Encoder-decoder packages require source ids and an
    // explicit architecture check; token-type streams are admitted only when
    // the architecture owns a token-type embedding table.
    let (encoder_decoder, token_type_vocab) = {
        let config: Value = if private {
            let name = if meta["architecture"] == "coherent-v9" { "hierarchos_rust_config.json" } else { "config.json" };
            let bytes = read(&dir.join(name), 1 << 20)?;
            ensure!(hash(&bytes) == string(&meta, "config")?, "Model config changed");
            serde_json::from_slice(&bytes)?
        } else {
            serde_json::from_slice(&admission.admitted.as_ref().context("Package has no admitted bytes")?.config)?
        };
        let encoder_decoder = config.get("is_encoder_decoder").and_then(Value::as_bool)
            == Some(true)
            || matches!(
                meta["architecture"].as_str(),
                Some(
                    "t5" | "mt5" | "umt5" | "switch_transformers" | "t5gemma" | "bart"
                        | "mbart" | "plbart" | "mvp" | "blenderbot" | "pegasus" | "m2m100"
                )
            );
        let token_type_vocab = config
            .get("type_vocab_size")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value > 0);
        (encoder_decoder, token_type_vocab)
    };
    if let Some(expected) = expected {
        let mut identity = format!("{}-{}-{}", string(&meta,"weights")?,
            string(&meta,"config")?, string(&meta,"tokenizer")?);
        if let Some(template) = meta["tokenizerConfig"].as_str() {
            // Library.java folds the fourth digest to 128 bits so the Android
            // folder name stays below the 255-byte path component limit; the
            // full digest is still verified by inspect_package above.
            ensure!(template.len() >= 32, "Invalid chat metadata digest");
            identity.push('-');
            identity.push_str(&template[..32]);
        }
        ensure!(expected == identity, "Selected package integrity failure");
    }
    cancelled()?;
    let lookup = if private { None } else { Some(admission.snapshot_cached(dir)?) };
    let snapshot_cache_hit = lookup.as_ref().is_some_and(|l| l.hit);
    drop(admission);
    let work = lookup.as_ref().map_or(dir, |l| l.snapshot.dir());
    if private && op=="predict" {
        if let Some(guard) = package_guard.as_ref() {
            guard.verify()?;
        }
        let mut result=json!({"package":meta});
        let adapter=q["adapter"].as_str().map(Path::new);
        if let Some(root)=adapter{
            let files=work.parent().and_then(Path::parent).context("Missing private files directory")?;
            ensure!(root.parent()==Some(files.join("checkpoints").as_path()) && root.symlink_metadata()?.is_dir(),
                "Choose a private adapter");
            crate::adapter_identity::verify(root,&crate::adapter_identity::BaseIdentity::from_package(&meta)?)?;
        }
        crate::studio_training::predict(d.clone(),work,tokenizer.as_deref().context("Missing tokenizer")?,
            string(q,"text")?,bounded(q,"newTokens",studio_generation_limit(work)?)?,
            q["availableBytes"].as_u64().context("Missing memory budget")?,adapter,|tokens,text|{
                cancelled()?;
                result["tokens"]=json!(tokens);
                result["text"]=json!(text);
                report(json!({"phase":"prediction","text":text,"tokens":tokens.len()}));
                Ok(())
            })?;
        if let Some(guard) = package_guard.as_ref() {
            guard.verify()?;
        }
        return Ok(result);
    }
    // Older LoRA jobs predate the structured dataset metadata. Keep their
    // original resume validation and sampler for those checkpoints alone.
    let legacy_lora=if private && op=="lora" && q["resume"].is_string(){
        let prior=Path::new(string(q,"resume")?);
        let files=work.parent().and_then(Path::parent).context("Missing private files directory")?;
        ensure!(prior.parent()==Some(files.join("checkpoints").as_path()) && prior.symlink_metadata()?.is_dir(),
            "Choose a private LoRA checkpoint");
        let previous:Value=serde_json::from_slice(&read(&prior.join("android.json"),64<<20)?)?;
        previous.get("objective").is_none()
    }else{false};
    if private && (op=="train" || (op=="lora" && !legacy_lora)) {
        if let Some(guard) = package_guard.as_ref() {
            guard.verify()?;
        }
        let out = studio::train(
            q,
            d,
            work,
            &meta,
            tokenizer.as_deref().context("Missing tokenizer")?,
            package_guard.as_ref(),
        )?;
        if let Some(guard) = package_guard.as_ref() {
            guard.verify()?;
        }
        return Ok(out);
    }
    if matches!(op, "train" | "lora") {
        // Nonresident and legacy training paths never share the resident
        // training session slot.
        crate::studio_training::invalidate_training_session_with_reason(
            "nonresident training path",
        );
    }
    let mut template_rendered = None;
    let mut dataset_summary: Option<Value> = None;
    let mut dataset_training: Option<(StreamDataset, usize, usize)> = None;
    let mut inline_training: Option<(Vec<Vec<u32>>, usize, usize)> = None;
    let inline_encode = |tok: Arc<Tokenizer>, vocab: usize| {
        move |text: &str| -> Result<Vec<u32>> {
            let enc = tok.encode(text, true).map_err(|e| anyhow!("{e}"))?;
            let ids = enc.get_ids().to_vec();
            ensure!(
                !ids.is_empty() && ids.iter().all(|&i| (i as usize) < vocab),
                "Tokenizer returned missing or incompatible IDs"
            );
            Ok(ids)
        }
    };
    let ids: Vec<u32> = if private && matches!(op, "train" | "lora") && q["dataset"].is_string() {
        let path = Path::new(string(q, "dataset")?);
        let files = dir.parent().and_then(Path::parent).context("Missing private files directory")?;
        let datasets = files.join("datasets");
        ensure!(path.is_absolute() && path.parent() == Some(datasets.as_path()),
            "Dataset must be a private staged file under files/datasets");
        let shape = fs::symlink_metadata(path)?;
        ensure!(shape.file_type().is_file(), "Dataset must be a regular file");
        let context = studio_generation_limit(work)?;
        let seq = bounded(q, "sequence", context)?;
        let batch = bounded(q, "batch", 8)?;
        let field = q["datasetField"].as_str().unwrap_or("text").trim();
        ensure!(!field.is_empty() && field.len() <= 64, "Invalid dataset field name");
        let vocab = meta["vocab"].as_u64().context("Missing vocabulary")? as usize;
        let index_dir = q["indexDirectory"].as_str().map(PathBuf::from)
            .unwrap_or_else(|| datasets.clone());
        ensure!(index_dir.is_dir(), "Dataset index directory is unavailable");
        let tok = tokenizer.clone().context("Missing tokenizer")?;
        let options = DatasetOptions::new(field, seq, vocab);
        let mut encode = |text: &str| -> Result<Vec<u32>> {
            let enc = tok.encode(text, true).map_err(|e| anyhow!("{e}"))?;
            let ids = enc.get_ids().to_vec();
            ensure!(!ids.is_empty() && ids.iter().all(|&i| (i as usize) < vocab),
                "Tokenizer returned missing or incompatible IDs");
            Ok(ids)
        };
        let mut check = || -> Result<()> { cancelled() };
        let mut progress = |bytes: u64, _: u64| {
            report(json!({"phase":"dataset","bytes":bytes}));
        };
        let dataset = StreamDataset::open(path, Some(&index_dir), options, &mut encode, &mut check, &mut progress)?;
        let summary = dataset.summary().clone();
        if !summary.ready() {
            let issues = summary.issues.join("; ");
            anyhow::bail!("{} of {} dataset records are invalid. First issues: {}",
                summary.invalid, summary.records, issues);
        }
        ensure!(summary.valid >= batch as u64, "Dataset has fewer usable records than the batch size");
        let mut cache = RowCache::new(64);
        let mut first_rows = Vec::with_capacity(batch);
        for row in 0..batch as u64 {
            first_rows.push(cache.get(&dataset, row, &mut encode)?);
        }
        // Padded [x, y] pairs with the shared rule; the step loop refills
        // every slot on demand with fill_batch_row.
        let ids = flatten_inline_batch(&first_rows, batch, seq)?;
        dataset_summary = Some(json!({
            "digest": summary.digest, "records": summary.valid, "bytes": summary.bytes,
            "tokens": summary.tokens, "field": field, "minTokens": summary.min,
            "maxTokens": summary.max, "invalid": summary.invalid,
            "streaming": true, "aggregateSizeLimit": null,
            "recordLimitBytes": crate::dataset_stream::MAX_RECORD_BYTES
        }));
        dataset_training = Some((dataset, seq, batch));
        ids
    } else if private && q["messages"].is_array() {
        let rendered = render_messages(work, &q["messages"], q["addGenerationPrompt"] != false)?;
        let encoding = tokenizer
            .as_ref()
            .context("Missing tokenizer")?
            .encode(rendered.as_str(), false)
            .map_err(|e| anyhow!("{e}"))?;
        template_rendered = Some(rendered);
        encoding.get_ids().to_vec()
    } else if private && matches!(op, "train" | "lora") && q["inlineJsonl"].is_string() {
        // Inline JSONL goes through the same authoritative parser and row rule
        // as imported and streamed datasets. Records of 2..=seq+1 tokens are
        // right-padded and masked identically by fill_batch_row.
        let raw = string(q, "inlineJsonl")?;
        ensure!(
            raw.len() <= (64 << 20),
            "Inline JSONL sample exceeds 64 MiB. Import it as a dataset file instead."
        );
        let context = studio_generation_limit(work)?;
        let seq = bounded(q, "sequence", context)?;
        let batch = bounded(q, "batch", 8)?;
        let vocab = meta["vocab"].as_u64().context("Missing vocabulary")? as usize;
        let tok = tokenizer.clone().context("Missing tokenizer")?;
        let options = DatasetOptions::new("text", seq, vocab);
        let mut encode = inline_encode(tok, vocab);
        let rows = crate::dataset_stream::parse_inline_jsonl(raw, &options, &mut encode)?;
        ensure!(
            rows.len() >= batch,
            "JSONL requires at least one row per batch item. Found {} rows.",
            rows.len()
        );
        let flat = flatten_inline_batch(&rows, batch, seq)?;
        inline_training = Some((rows, seq, batch));
        flat
    } else if private && q["texts"].is_array() {
        // Inline text rows share validate_row with the inline JSONL, imported
        // and streamed readers: 2..=seq+1 tokens, right-padded and masked.
        let texts = q["texts"].as_array().context("Expected JSONL records")?;
        let seq = bounded(q, "sequence", 64)?;
        let batch = bounded(q, "batch", 2)?;
        ensure!(texts.len() == batch, "Row count must match batch size");
        let vocab = meta["vocab"].as_u64().context("Missing vocabulary")? as usize;
        let tok = tokenizer.clone().context("Missing tokenizer")?;
        let options = DatasetOptions::new("text", seq, vocab);
        let mut encode = inline_encode(tok, vocab);
        let mut rows = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let ids = encode(text.as_str().context("Expected a string")?)
                .map_err(|e| anyhow!("Line {}: {e}", i+1))?;
            crate::dataset_stream::validate_row(&ids, (i + 1) as u64, &options)?;
            rows.push(ids);
        }
        let flat = flatten_inline_batch(&rows, batch, seq)?;
        inline_training = Some((rows, seq, batch));
        flat
    } else if q["ids"].is_array() {
        serde_json::from_value(q["ids"].clone())?
    } else {
        tokenizer.as_ref().context("Missing tokenizer")?
            .encode(string(q, "text")?, true)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec()
    };
    // Studio derives its generation envelope from the model context window,
    // derived from the imported model context and checked against device
    // memory below. Lab and qualification jobs keep the original 32/64/128 bounds.
    let studio_limit = if private && op == "generate" && meta["architecture"] != "coherent-v9" {
        studio_generation_limit(work)?
    } else {
        0
    };
    let private_training = private && matches!(op, "train" | "lora");
    let batch = bounded(q, "batch", if private_training { 8 } else { 2 })?;
    let seq_limit = if studio_limit > 0 { studio_limit } else { 64 };
    let seq = if op == "generate" && q["sequence"].is_null() {
        let new_limit = if studio_limit > 0 { studio_limit } else { 32 };
        let requested = if studio_limit > 0 {
            studio_bounded(q, "newTokens", new_limit, "New tokens")?
        } else {
            bounded(q, "newTokens", new_limit)?
        };
        let size = ids.len().checked_add(requested).context("Token count overflow")?;
        ensure!(size <= seq_limit, if studio_limit > 0 {
            format!("Prompt and output exceed {seq_limit} tokens (model context: {} input tokens + {} requested output). Shorten the prompt or reduce new tokens.", ids.len(), requested)
        } else {
            "Keep the prompt and generation within 64 tokens".to_string()
        });
        if studio_limit > 0 && seq_limit >= 64 {
            studio_resident_capacity(
                work, &meta, q, d, batch, size, q["streamedParameters"] == true,
            )
        } else {
            size
        }
    } else if op == "generate" {
        bounded(q, "sequence", seq_limit)?
    } else if private_training {
        bounded(q, "sequence", studio_generation_limit(work)?)?
    } else {
        bounded(q, "sequence", 64)?
    };
    // Context the request actually needs before whole-graph capacity rounding:
    // prompt tokens plus requested output for generation, the capacity itself
    // for every other operation. Reported per turn next to the allocated
    // capacity so growth and rebuilds are observable.
    let required_sequence = if op == "generate" && q["sequence"].is_null() {
        let requested = if studio_limit > 0 {
            studio_bounded(q, "newTokens", studio_limit, "New tokens")?
        } else {
            bounded(q, "newTokens", 32)?
        };
        ids.len().checked_add(requested).context("Token count overflow")?
    } else {
        seq
    };
    let id_limit = if studio_limit > 0 { studio_limit } else { 128 };
    // Dataset and inline rows are validated by the shared parser and padded
    // per slot by fill_batch_row. `ids` holds the padded [x, y] pairs of the
    // first batch, so its geometry is batch * 2 * seq.
    let length_ok = if dataset_training.is_some() || inline_training.is_some() {
        !ids.is_empty()
            && ids.len()
                == batch
                    .checked_mul(seq)
                    .and_then(|v| v.checked_mul(2))
                    .context("Token count overflow")?
    } else {
        !ids.is_empty() && ids.len() <= id_limit
    };
    ensure!(
        length_ok && ids.iter().all(|&i| u64::from(i) < meta["vocab"].as_u64().unwrap()),
        if dataset_training.is_some() {
            "Dataset row token count mismatch".to_string()
        } else if studio_limit > 0 {
            format!("Use 1 to {id_limit} valid tokens for this model context")
        } else {
            "Use at most 128 valid tokens".to_string()
        }
    );
    // Explicit-ID diagnostics can omit the tokenizer entirely.
    let decode = if op == "generate" {
        match tokenizer.clone() {
            Some(t) => Some(t),
            None if work.join("tokenizer.json").exists() => {
                let vocab = meta["vocab"].as_u64().context("Missing vocabulary")? as usize;
                Some(load_tokenizer(work, vocab)?.0)
            }
            None => None,
        }
    } else {
        None
    };
    let rows = seq * batch;
    ensure!(q["resumeFull"] != true || (cfg!(debug_assertions) && qualification && op=="train"
        && q["capturePlanes"] == true), "Full resume requires a scaled debug training checkpoint");
    let mut out = json!({"package":meta,"ids":ids,"operation":op,"batch":batch,"sequence":seq});
    if let Some(dataset) = dataset_summary {
        out["dataset"] = dataset;
    }
    out["snapshotCacheHit"] = json!(snapshot_cache_hit);
    if let Some(rendered) = template_rendered {
        out["chatTemplate"] = json!(true);
        out["templatePromptBytes"] = json!(rendered.len());
    }
    reject_forward_only_fields(q, op)?;
    cancelled()?;
    #[cfg(feature = "diagnostics")]
    if op == "backward" {
        return seeded::execute(q, d, work, &meta, &ids, batch, seq);
    }
    if op == "coherent_train" {
        ensure!(
            batch == 1 && ids.len() == seq + 1 && meta["architecture"] == "coherent-v9",
            "Expected one coherent-v9 sequence plus its next label"
        );
        out["training"] = coherent(q, d, work, &ids)?;
        return Ok(out);
    }
    if meta["architecture"] == "coherent-v9" {
        ensure!(
            matches!(op, "infer" | "generate"),
            "Unsupported coherent-v9 operation"
        );
        ensure!(batch == 1, "Coherent-v9 inference is batch one");
        out["inference"] = if q["backend"] == "vulkan" {
            coherent_vulkan_infer(q, d, work, &ids, op == "generate", decode)?
        } else {
            coherent_infer(q, work, &ids)?
        };
        return Ok(out);
    }
    ensure!(
        !ids.is_empty() || inline_training.is_some(),
        "Use 1 to 128 valid tokens"
    );
    ensure!(
        matches!(op, "forward" | "generate" | "train" | "lora"),
        "Unsupported operation"
    );
    let streamed = q["streamedParameters"] == true;
    ensure!(
        !streamed || matches!(op, "forward" | "generate"),
        "streamedParameters is only admitted with forward or generate"
    );
    ensure!(
        !streamed || cfg!(debug_assertions),
        "Streamed parameter diagnostics require the debug runner"
    );
    let vocab = meta["vocab"].as_u64().context("Missing vocabulary")? as usize;
    ensure!(
        private || rows * vocab <= 1_048_576,
        "Logit memory limit exceeded"
    );
    if private {
        let c = Config::from_hf_config(work.join("config.json"))?;
        let host = q["availableBytes"].as_u64().context("Missing memory reading")?;
        let budget = d.memory_budget().ok().filter(|b| b.budget_extension_supported)
            .map_or(host, |b| host.min(b.device_local_available_bytes));
        // Shared FP32 working estimate (shared/estimate.rs), identical to
        // the desktop Studio admission arithmetic. `meta["fp32WeightBytes"]`
        // is the FP32 byte size of the stored parameters; `meta["bytes"]` is
        // the stored file size, which may hold BF16/FP16 weights.
        let _stored = meta["bytes"]
            .as_u64()
            .context("Missing model size")?;
        let weights = model_fp32_weight_bytes(&meta)? as u128;
        let mode = match op {
            "train" => crate::estimate::Mode::Full,
            "lora" => crate::estimate::Mode::Lora {
                rank: if private { bounded(q, "rank", 64)? } else { bounded(q, "rank", 16)? },
            },
            _ => crate::estimate::Mode::Inference,
        };
        let training = matches!(
            mode,
            crate::estimate::Mode::Full | crate::estimate::Mode::Lora { .. }
        );
        let reserve = if training {
            crate::estimate::android_training_reserve_bytes(budget)
        } else {
            0
        };
        let admission_budget = if training {
            crate::estimate::android_training_budget_bytes(budget)
        } else {
            budget
        };
        let estimate = crate::estimate::working_set_bytes(
            vocab,
            c.hidden_size,
            c.num_layers,
            c.num_heads,
            c.num_key_value_heads,
            c.head_dim,
            weights,
            seq,
            batch,
            streamed,
            mode,
        );
        if training {
            let recommended = crate::estimate::recommended_training_sequence(
                vocab,
                c.hidden_size,
                c.num_layers,
                c.num_heads,
                c.num_key_value_heads,
                c.head_dim,
                weights,
                seq,
                batch,
                streamed,
                mode,
                admission_budget,
            );
            out["reserveBytes"] = json!(reserve);
            out["trainingBudgetBytes"] = json!(admission_budget);
            out["wouldAdmit"] = json!(estimate <= admission_budget);
            out["recommendedSequence"] = recommended.map_or(Value::Null, |seq| json!(seq));
            ensure!(
                estimate <= admission_budget,
                "{}",
                training_refusal_message(
                    estimate,
                    admission_budget,
                    recommended,
                    matches!(mode, crate::estimate::Mode::Lora { .. }),
                )
            );
        } else {
            ensure!(estimate <= admission_budget, "Estimated {} MiB exceeds {} MiB available. The fixed Vulkan graph preallocates layer tape for the full context; shorten the prompt or output, use parameter streaming for inference or close other apps.", estimate >> 20, admission_budget >> 20);
        }
        out["estimatedBytes"] = json!(estimate);
    }
    // Encoder-decoder forward consumes the checkpoint's native encoder graph
    // and cross-attention decoder; it never constructs a decoder-only graph and
    // never silently ignores the source inputs.
    if encoder_decoder {
        ensure!(
            op == "forward",
            "Encoder-decoder {op} is not admitted by the Android runner"
        );
        let mut forward_q = q.clone();
        if !q["ids"].is_array() {
            forward_q["ids"] = json!(ids);
        }
        let schema =
            parse_forward_request(&forward_q, batch, seq, vocab, true, token_type_vocab)?;
        let encoder_ids = schema
            .encoder_ids
            .clone()
            .context("encoderInputIds required")?;
        let encoder_mask = schema
            .encoder_mask
            .clone()
            .unwrap_or_else(|| vec![1.0; encoder_ids.len()]);
        let encoder_seq = encoder_ids.len() / batch;
        cancelled()?;
        // Seq2seq graphs have their own geometry and resource lifetime; do not
        // hold a decoder-only resident graph while building one.
        resident_invalidate();
        let mut graph = if streamed {
            VulkanSeq2SeqTransformer::from_hf_package_with_streamed_parameters(
                d.clone(),
                work,
                batch,
                encoder_seq,
                seq,
            )?
        } else {
            VulkanSeq2SeqTransformer::from_hf_package_with_batch_size(
                d.clone(),
                work,
                batch,
                encoder_seq,
                seq,
            )?
        };
        if streamed {
            out["streamedParameters"] = json!(true);
            out["streamedLinearCount"] = json!(graph.streamed_linear_count());
            out["retiredParameterBytes"] = json!(graph.streaming_retired_parameter_bytes());
            let io = graph.streamed_linear_package_io()?;
            out["streamedPackageIoLoading"] = json!(io
                .into_iter()
                .map(|(root, ledger)| json!({"root": root.display().to_string(), "ledger": ledger}))
                .collect::<Vec<_>>());
        }
        report(json!({"phase": "ready"}));
        cancelled()?;
        let logits = graph.forward_logits(
            &encoder_ids,
            Some(&encoder_mask),
            &schema.ids,
            &schema.mask,
        )?;
        if streamed {
            let io = graph.streamed_linear_package_io()?;
            out["streamedPackageIoFinal"] = json!(io
                .into_iter()
                .map(|(root, ledger)| json!({"root": root.display().to_string(), "ledger": ledger}))
                .collect::<Vec<_>>());
        }
        ensure!(
            logits.len() == schema.expected_logits(vocab),
            "Forward logits do not match the requested output tensor geometry"
        );
        out["logits_bits"] = words(&logits)?;
        out["mask"] = json!(schema.mask);
        out["encoderAttentionMask"] = json!(encoder_mask);
        out["outputTensor"] = json!("logits");
        return Ok(out);
    }
    let probe_gemma2 = cfg!(feature = "diagnostics") && meta["architecture"] == "gemma2"
        && q["probeVector"] == true;
    // Keep generation and the independently passing GPT-2 adapter on their existing routes.
    let scaled_training = matches!((op, meta["architecture"].as_str()),
        ("train", Some("qwen2" | "gpt2")) | ("lora", Some("qwen2")));
    let small_training = op == "train" && Config::android_small_training(
        meta["architecture"].as_str().unwrap_or_default(), rows, vocab);
    let vector_math = (scaled_training || probe_gemma2 || small_training || matches!(meta["architecture"].as_str(),
        Some("llama" | "mistral" | "qwen3" | "gemma" | "smollm3"))
        || (op == "lora" && matches!(meta["architecture"].as_str(),
            Some("gemma3_text" | "gemma4_text" | "gpt_oss" | "minimax_m2" | "mixtral" | "phi3" | "falcon_h1"))))
        && meta["bytes"].as_u64().is_some_and(|b| b <= 1_048_576)
        && rows <= 16 && q["originalMath"] != true;
    let scoped = if vector_math { d.clone().with_android_vector_math()? } else { d.clone() };
    let d = &scoped;
    out["vectorMath"] = json!(vector_math);
    let adapter_requested =
        private && matches!(op, "forward" | "generate") && q["adapter"].is_string();
    // A resident graph is retained only for plain forward/generate requests
    // without request-scoped adapters, streaming, capture or operand windows.
    let resident_eligible = matches!(op, "forward" | "generate")
        && !streamed
        && !encoder_decoder
        && !adapter_requested
        && !pending_release()
        && q["residentSession"] != false
        && q["captureLogits"] != true
        && q["captureRouter"] != true
        && q["operands"] != true
        && !q["cacheContinuation"].is_array();
    if adapter_requested {
        // Adapter attach or replacement invalidates the cached base graph. The
        // adapted graph is request-scoped and is never retained.
        resident_invalidate();
    }
    let resident_key = resident_eligible.then(|| {
        resident_session_key(work, expected, &meta, batch, seq, vector_math, d)
    });
    let graph_load_started = std::time::Instant::now();
    let reused = resident_key.as_deref().and_then(|key| {
        RESIDENT_INFERENCE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .filter(|resident| resident.key == key)
    });
    let (mut graph, graph_load_ms, resident_hit, resident_hits, mut owner_device) = match reused {
        Some(mut resident) => {
            resident.hits += 1;
            RESIDENT_INFERENCE_HITS.fetch_add(1, Ordering::Relaxed);
            let hits = resident.hits;
            (resident.graph, 0.0, true, hits, resident.device)
        }
        None => {
            // A stale graph is already dropped above, before this allocation.
            // Inference-only graphs omit gradient and AdamW moment buffers.
            // Only training jobs (train/lora) use the training-capable device;
            // every other op keeps the forward-only device, including the
            // infer route. Every architecture uses this same rule: the shared
            // Mamba kernel binds a valid forward descriptor for its unused
            // gradient output, so no architecture needs a device exception.
            let training_graph = matches!(op, "train" | "lora");
            let graph_device = if training_graph {
                d.clone()
            } else {
                d.clone().into_forward_only()
            };
            let graph = if streamed {
                let config = Config::from_hf_config(work.join("config.json"))?;
                Graph::from_hf_package_with_streamed_parameters(
                    graph_device, work, config, batch, seq,
                )?
            } else {
                Graph::from_hf_package(graph_device, work, batch, seq)?
            };
            let graph_load_ms = graph_load_started.elapsed().as_secs_f64() * 1000.0;
            if resident_key.is_some() {
                RESIDENT_INFERENCE_BUILDS.fetch_add(1, Ordering::Relaxed);
            }
            (graph, graph_load_ms, false, 0, d.clone())
        }
    };
    // The model loader reads the weights from the admitted package path. A
    // concurrent replacement between admission and this point is rejected so
    // no result can pair the admitted identity with different content.
    if let Some(guard) = package_guard.as_ref() {
        guard.verify()?;
    }
    if let Some(key) = resident_key.as_deref() {
        out["session"] = json!({
            "resident": true,
            "hit": resident_hit,
            "key": key,
            "graphLoadMs": graph_load_ms,
            "hits": resident_hits,
            "builds": RESIDENT_INFERENCE_BUILDS.load(Ordering::Relaxed),
            "totalHits": RESIDENT_INFERENCE_HITS.load(Ordering::Relaxed),
            "adapterScoped": false,
        });
    }
    if private && matches!(op, "forward" | "generate") {
        if let Some(path) = q["adapter"].as_str() {
            let files = dir.parent().and_then(Path::parent).context("Missing private files directory")?;
            let checkpoints = files.join("checkpoints");
            let root = Path::new(path);
            ensure!(root.is_absolute() && root.parent() == Some(checkpoints.as_path()),
                "Adapter must be a private checkpoint under files/checkpoints");
            let shape = fs::symlink_metadata(root)?;
            ensure!(shape.file_type().is_dir(), "Adapter path must be a regular directory");
            for name in ["adapter_config.json", "adapter_model.safetensors"] {
                let member = fs::symlink_metadata(root.join(name))
                    .with_context(|| format!("Adapter is missing {name}"))?;
                ensure!(member.file_type().is_file() && member.len() > 0, "Adapter {name} is invalid");
            }
            let base = crate::adapter_identity::BaseIdentity::from_package(&meta)?;
            let identity = crate::adapter_identity::verify(root, &base)?;
            let count = graph.load_lora_adapter(root)
                .with_context(|| format!("Load adapter {}", root.display()))?;
            ensure!(count > 0, "Adapter has no compatible LoRA tensors for this model");
            out["adapter"] = json!({
                "id": root.file_name().and_then(|n| n.to_str()).unwrap_or(""),
                "tensors": count,
                "baseMatched": true,
                "resident": !streamed,
                "identity": identity["identity"].clone(),
                "format": identity["format"].clone(),
                "rank": identity["rank"].clone(),
                "targetModules": identity["targetModules"].clone(),
            });
        }
    }
    // Report eligibility from the constructed graph, independently of a
    // particular request's cache policy or a numerical qualification claim.
    if streamed {
        out["streamedParameters"] = json!(true);
        out["streamedLinearCount"] = json!(graph.streamed_linear_count());
        out["sourceFirstParameters"] = json!(graph.parameters_streamed_during_loading());
        out["retiredParameterBytes"] = json!(graph.streaming_retired_parameter_bytes());
        out["constructionLiveBytes"] = json!(d.memory_stats()?.live_buffer_bytes);
        out["constructionPeakBytes"] = json!(d.memory_stats()?.peak_live_buffer_bytes);
        let io = graph.streamed_linear_package_io()?;
        out["streamedPackageIoLoading"] = json!(io
            .into_iter()
            .map(|(root, ledger)| json!({"root": root.display().to_string(), "ledger": ledger}))
            .collect::<Vec<_>>());
    }
    macro_rules! finish_streamed {
        () => {{
            if streamed {
                let io = graph.streamed_linear_package_io()?;
                out["streamedPackageIoFinal"] = json!(io
                    .into_iter()
                    .map(|(root, ledger)| json!({"root": root.display().to_string(), "ledger": ledger}))
                    .collect::<Vec<_>>());
                out["finalLiveBytes"] = json!(d.memory_stats()?.live_buffer_bytes);
            }
            Ok(Some(graph))
        }};
    }
    let executed: Result<Option<Graph>> = (|| {
    out["cacheEligible"] = json!(graph.generation_cache_eligible());
    out["recurrentLayers"] = json!(graph.config().linear_attention_layers.iter().any(|&linear| linear));
    report(json!({"phase":"ready"}));
    cancelled()?;
    #[cfg(feature = "diagnostics")]
    if q["operands"] == true && matches!(op, "forward" | "generate") {
        let spec = q.get("operandWindow")
            .context("The forward operand window needs its versioned admission")?;
        ensure!(
            spec.get("admission").and_then(Value::as_str) == Some("forward-operand-window/v1"),
            "The forward operand window needs its versioned admission"
        );
        let dispatches = match spec.get("dispatches") {
            None | Some(Value::Null) => 32,
            Some(value) => value.as_u64().context("Invalid forward operand budget")? as usize,
        };
        ensure!((1..=128).contains(&dispatches), "Forward operand dispatch budget exceeded");
        android::capture_operands(android::OperandWindow::bounded(dispatches)?)?;
    }
    match op {
        "forward" => {
            let mut forward_q = q.clone();
            if !q["ids"].is_array() {
                forward_q["ids"] = json!(ids);
            }
            let schema =
                parse_forward_request(&forward_q, batch, seq, vocab, false, token_type_vocab)?;
            let mask = schema.mask.clone();
            let logits = graph.forward_logits_with_token_type_ids(
                &schema.ids,
                schema.token_type_ids.as_deref(),
                &mask,
            )?;
            ensure!(
                logits.len() == schema.expected_logits(vocab),
                "Forward logits do not match the requested output tensor geometry"
            );
            out["logits_bits"] = words(&logits)?;
            out["outputTensor"] = json!("logits");
            if let Some(types) = schema.token_type_ids.as_ref() {
                out["tokenTypeIds"] = json!(types);
            }
            // Frozen qualification captures stay compiled under
            // `debug_assertions` for the `qualify` entry; JNI admission rejects
            // `captureRouter` in the production application.
            #[cfg(debug_assertions)]
            if q["captureRouter"] == true {
                admit_capture(q, "diagnostic")?;
                let mut router = json!({});
                for (name, data) in graph.debug_android_router()? {
                    router[name] = words(&data)?;
                }
                out["routerBits"] = router;
            }
            out["mask"] = json!(mask);
            if streamed {
                let io = graph.streamed_linear_package_io()?;
                out["streamedPackageIoFinal"] = json!(io
                    .into_iter()
                    .map(|(root, ledger)| json!({"root": root.display().to_string(), "ledger": ledger}))
                    .collect::<Vec<_>>());
                out["finalLiveBytes"] = json!(d.memory_stats()?.live_buffer_bytes);
            }
            Ok(Some(graph))
        }
        "generate" => {
            let n = if studio_limit > 0 {
                studio_bounded(q, "newTokens", studio_limit, "New tokens")?
            } else {
                bounded(q, "newTokens", 32)?
            };
            ensure!(
                batch == 1 && ids.len().checked_add(n).is_some_and(|total| total <= seq),
                "Prompt plus generated tokens exceeds sequence capacity"
            );
            let mut config = VulkanTransformerGenerationConfig::default();
            config.max_new_tokens = Some(n);
            config.use_cache = true;
            if let Some(ids) = meta["eos"].as_array() {
                config.eos_token_ids = ids
                    .iter()
                    .filter_map(|v| v.as_u64())
                    .filter_map(|v| u32::try_from(v).ok())
                    .collect();
            }
            // Frozen maintained-generation contract: retained under
            // `debug_assertions` for the `qualify` entry. JNI admission rejects
            // `cacheContinuation` in the production application.
            #[cfg(debug_assertions)]
            if q["cacheContinuation"].is_array() {
                let history: Vec<u32> = serde_json::from_value(q["cacheContinuation"].clone())?;
                ensure!(
                    history.len() + 1 == n,
                    "Expected one shorter teacher-forced continuation"
                );
                let (logits, states) = graph.debug_android_cached_logits(&ids, &history)?;
                let mut snapshots = Vec::new();
                for state in states {
                    let mut snapshot = json!({});
                    for (name, data) in state {
                        snapshot[name] = words(&data)?;
                    }
                    snapshots.push(snapshot);
                }
                out["cacheStateBits"] = Value::Array(snapshots);
                out["decode_bits"] =
                    Value::Array(logits.iter().map(|row| words(row)).collect::<Result<_>>()?);
                out["cacheContinuation"] = json!(history);
                return finish_streamed!();
            }
            if q["captureLogits"] == true {
                config.return_dict_in_generate = true;
                config.output_logits = true;
                let results = graph.generate_output(&ids, &config)?;
                let stream = results.sequences.first().context("No generated sequence")?;
                let logits = stream.logits.as_ref().context("No decoder logits")?;
                out["decode_bits"] =
                    Value::Array(logits.iter().map(|row| words(row)).collect::<Result<_>>()?);
                out["tokens"] = json!(stream.generated_ids());
                out["cacheRequested"] = json!(true);
                return finish_streamed!();
            }
            let mut emitted = vec![];
            let t = decode;
            let generation_started = std::time::Instant::now();
            let mut first_token_ms: Option<f64> = None;
            let mut last_token_ms = 0.0f64;
            let tokens = graph.generate_ids_streaming(&ids, &config, |id| {
                cancelled()?;
                emitted.push(id);
                let elapsed = generation_started.elapsed().as_secs_f64() * 1000.0;
                if first_token_ms.is_none() {
                    first_token_ms = Some(elapsed);
                }
                last_token_ms = elapsed;
                let text = t.as_ref().and_then(|t| t.decode(&emitted, true).ok());
                report(json!({"tokens":emitted,"text":text}));
                Ok(())
            })?;
            let generation_ms = generation_started.elapsed().as_secs_f64() * 1000.0;
            let first_ms = first_token_ms.unwrap_or(generation_ms);
            let decode_ms = (last_token_ms - first_ms).max(0.0);
            let prompt_tokens = ids.len();
            let generated_tokens = tokens.len();
            let prefill_tps = if first_ms > 0.0 { prompt_tokens as f64 / (first_ms / 1000.0) } else { 0.0 };
            let decode_tps = if generated_tokens > 1 && decode_ms > 0.0 {
                (generated_tokens - 1) as f64 / (decode_ms / 1000.0)
            } else {
                0.0
            };
            let memory = owner_device.memory_stats().ok();
            let graph_state = if resident_hit {
                "reused"
            } else if adapter_requested {
                "adapter"
            } else if resident_key.is_some() {
                "rebuilt"
            } else if streamed {
                "streamed"
            } else {
                "request"
            };
            let mut timings = json!({
                "graphLoadMs": graph_load_ms,
                "firstTokenMs": first_ms,
                "generationMs": generation_ms,
                "decodeMs": decode_ms,
                "promptTokens": prompt_tokens,
                "generatedTokens": generated_tokens,
                "requestedOutputTokens": n,
                "requiredSequenceCapacity": required_sequence,
                "sequenceCapacity": seq,
                "residentGraphReused": resident_hit,
                "residentGraphRebuilt": resident_key.is_some() && !resident_hit,
                "adapterScopedGraph": adapter_requested && !resident_hit,
                "graphState": graph_state,
                "prefillTokensPerSecond": prefill_tps,
                "decodeTokensPerSecond": decode_tps,
                "vectorMath": vector_math,
                "streamedParameters": streamed
            });
            if let Some(memory) = memory.as_ref() {
                // Project every timing field from the shared memory accounting
                // mapping so the field names cannot drift from profile_snapshot.
                let fields = memory_json(memory);
                timings["liveGpuBytes"] = fields["liveBufferBytes"].clone();
                timings["peakGpuBytes"] = fields["peakLiveBufferBytes"].clone();
                timings["reservedGpuBytes"] = fields["reservedBytes"].clone();
                timings["allocationCount"] = fields["bufferAllocationsTotal"].clone();
                timings["logicalLiveGpuBytes"] = fields["logicalLiveBufferBytes"].clone();
                timings["reusablePoolGpuBytes"] = fields["reusablePoolBytes"].clone();
                timings["inFlightGpuBytes"] = fields["inFlightBytes"].clone();
                timings["pendingRetirementGpuBytes"] =
                    fields["pendingRetirementBytes"].clone();
                timings["completedUnreapedGpuBytes"] = fields["completedUnreapedBytes"].clone();
                timings["committedGpuBytes"] = fields["committedAllocationBytes"].clone();
                timings["reservedCapacityGpuBytes"] = fields["reservedCapacityBytes"].clone();
                timings["dedicatedGpuBytes"] = fields["dedicatedAllocationBytes"].clone();
                timings["scratchSlabGpuBytes"] = fields["scratchSlabCapacityBytes"].clone();
                timings["peakLogicalGpuBytes"] = fields["peakLogicalLiveBufferBytes"].clone();
                timings["peakCommittedGpuBytes"] = fields["peakCommittedAllocationBytes"].clone();
            }
            timings["submissionCount"] = json!(owner_device.submission_count());
            timings["vulkanResult"] =
                json!(if owner_device.device_is_lost() { "device_lost" } else { "ok" });
            out["timings"] = timings;
            out["text"] = json!(t.as_ref().and_then(|t| t.decode(&emitted,true).ok()));
            out["tokens"] = json!(tokens);
            out["cacheRequested"] = json!(true);
            return finish_streamed!();
        }
        _ => {
            ensure!(
                dataset_training.is_some()
                    || inline_training.is_some()
                    || ids.len() == batch * (seq + 1),
                "Each training row requires one additional next-token label"
            );
            let mut hyper = optimizer(q)?;
            let steps = if private_training {
                let n = q["steps"].as_u64().context("Missing steps")?;
                ensure!((1..=100_000).contains(&n), "steps must be in 1..=100000");
                n as usize
            } else {
                bounded(q, "steps", 4)?
            };
            let mut dataset_tokenizer = tokenizer.clone();
            let mut encode_dataset_row = |text: &str| -> Result<Vec<u32>> {
                let tok = dataset_tokenizer.as_ref().context("Missing tokenizer")?;
                let enc = tok.encode(text, true).map_err(|e| anyhow!("{e}"))?;
                let ids = enc.get_ids().to_vec();
                let vocab = meta["vocab"].as_u64().context("Missing vocabulary")? as usize;
                ensure!(!ids.is_empty() && ids.iter().all(|&i| (i as usize) < vocab),
                    "Tokenizer returned missing or incompatible IDs");
                Ok(ids)
            };
            let mut row_cache = RowCache::new(64);
            let dest = fresh(q)?;
            let lora = op == "lora";
            if phi_cpu_adamw_selection(
                op,
                vector_math,
                meta["architecture"].as_str().unwrap_or(""),
            ) {
                graph.set_cpu_adamw_policy(Some(phi_cpu_adamw_policy(q)?))?;
            }
            if lora {
                if let Some(path) = q["resume"].as_str() {
                    let prior: Value = serde_json::from_slice(&read(
                        &Path::new(path).join("android.json"),
                        1 << 20,
                    )?)?;
                    let data_matches = if dataset_training.is_some() {
                        prior["dataset"] == out["dataset"]
                    } else {
                        prior["ids"] == out["ids"]
                    };
                    ensure!(
                        prior["package"] == meta
                            && data_matches
                            && prior["batch"] == batch
                            && prior["sequence"] == seq,
                        "Checkpoint base model or training data mismatch"
                    );
                    if private_training {
                        let base = crate::adapter_identity::BaseIdentity::from_package(&meta)?;
                        crate::adapter_identity::verify(Path::new(path), &base)?;
                    }
                    graph.load_lora_adapter_for_training(path)?;
                    let restored = graph.load_lora_optimizer_state(path)?;
                    if private {
                        ensure!(restored.lr == hyper.lr && graph.lora_config().is_some_and(|c|
                            Some(c.r as u64) == q["rank"].as_u64()),
                            "Use the checkpoint's original learning rate and LoRA rank");
                    }
                    hyper = restored;
                } else {
                    let rank = bounded(q, "rank", if private_training { 64 } else { 16 })?;
                    let arch = graph.config().architecture;
                    ensure!(
                        crate::peft_capability::lora_unavailable_reason(arch.model_type()).is_none(),
                        "{}",
                        crate::peft_capability::lora_unavailable_reason(arch.model_type()).unwrap_or_default()
                    );
                    let cfg = crate::studio_training::lora_config(graph.config(), rank, rank * 2)?;
                    graph.enable_lora(cfg, 42)?;
                }
            } else {
                ensure!(!q["resume"].is_string(),"Full checkpoint resume requires the verified Studio package");
            }
            let frozen_capture = q["frozenBaseCapture"] == true;
            if frozen_capture {
                admit_capture(q, "diagnostic")?;
                ensure!(
                    lora && cfg!(debug_assertions),
                    "Frozen-base capture requires the debug runner and a LoRA job"
                );
            }
            let resumed = q["resume"].is_string();
            let mut frozen_captures: Vec<Value> = Vec::new();
            if frozen_capture {
                frozen_captures.push(json!({
                    "point": if resumed { "resume-initial" } else { "initial" },
                    "step": graph.step(),
                    "tensors": graph.frozen_base_digests()?,
                }));
            }
            // Inline and streamed rows are padded and masked inside the step
            // loop by fill_batch_row; raw ID and text rows fill slot by slot.
            let mut x = vec![0u32; rows];
            let mut y = vec![0u32; rows];
            if inline_training.is_none() && dataset_training.is_none() {
                for (slot, row) in ids.chunks_exact(seq + 1).enumerate() {
                    if slot < batch {
                        x[slot * seq..(slot + 1) * seq].copy_from_slice(&row[..seq]);
                        y[slot * seq..(slot + 1) * seq].copy_from_slice(&row[1..]);
                    }
                }
            }
            let mut mask: Vec<f32> = if q["trainMask"].is_array() {
                serde_json::from_value(q["trainMask"].clone())?
            } else { vec![1.; rows] };
            ensure!(mask.len()==rows && mask.iter().all(|&m| m==0. || m==1.)
                && mask.chunks_exact(seq).all(|row| row.contains(&1.)), "Invalid supervision mask");
            out["labels"] = json!(y);
            out["mask"] = json!(mask);
            #[cfg(debug_assertions)]
            if q["capturePlanes"] == true {
                admit_capture(q, "qualification")?;
                ensure!(!lora && meta["bytes"].as_u64().unwrap_or(u64::MAX) <= 1_048_576,
                    "training capture needs a scaled full-training package");
                if q["resumeFull"] == true {
                    let prior: Value = serde_json::from_slice(&read(&work.join("android.json"), 32 << 20)?)?;
                    let moments = read(&work.join("adamw-native.json"), 16 << 20)?;
                    let clock = prior["optimizerStep"].as_u64().context("Missing clock")?;
                    ensure!(prior["format"] == "android-full-fp32-v1"
                        && prior["exportWeights"] == meta["weights"] && prior["package"]["config"] == meta["config"]
                        && prior["ids"] == out["ids"] && prior["mask"] == out["mask"]
                        && prior["batch"] == batch && prior["sequence"] == seq
                        && prior["vectorMath"] == vector_math && prior["learningRate"] == json!(hyper.lr)
                        && prior["momentsSha256"] == hash(&moments)
                        && (1..=3).contains(&clock) && clock + steps as u64 <= 4, "Full checkpoint mismatch");
                    let raw: std::collections::BTreeMap<String, Vec<f32>> = serde_json::from_slice(&moments)?;
                    graph.debug_restore_full_moments(clock as u32, &raw)?;
                    ensure!(graph.debug_full_moments()? == raw, "Optimizer reload mismatch");
                    out["restoredStep"] = json!(graph.step());
                    out["restoredMoments"] = prior["momentsSha256"].clone();
                }
                out["initial_bits"] = words(&graph.forward_logits(&x,&mask)?)?;
                #[cfg(feature = "diagnostics")]
                if q["operands"] == true {
                    ensure!(steps == 1 && rows <= 16, "Expected one bounded training step");
                    // Start after the independent reload check. Snapshot the actual
                    // training forward and reverse passes before scratch reuse.
                    // Split long hybrid tapes at actual producer boundaries.
                    // Each request retains the existing per-dispatch and byte caps.
                    let window = match q.get("operandWindow") {
                        None => {
                            ensure!(q["operandAdmission"].as_str()
                                == Some("legacy-backward-operand-window/v1"),
                                "The legacy operand window needs its versioned admission");
                            android::OperandWindow::bounded(128)?
                        }
                        Some(Value::String(name)) => {
                            ensure!(q["captureBackward"] == true && q["captureLoss"] == true
                                && vector_math && vocab <= 320, "Expected a bounded backward capture");
                            let shader = match name.as_str() {
                                "loss" => "android_cross_entropy",
                                "recurrent" if meta["architecture"] == "kimi_linear" =>
                                    "transformer_glm5_kda_recurrent_packed_backward",
                                _ => anyhow::bail!("Unknown backward operand window"),
                            };
                            android::OperandWindow::named(shader, 1, 256)?
                        }
                        Some(Value::Object(spec)) => {
                            const KEYS: [&str; 11] = [
                                "admission", "trigger", "dispatch", "occurrence", "dispatches",
                                "words", "bindingWords", "roles", "layer", "tensor", "logical",
                            ];
                            if let Some(key) = spec.keys().find(|key| !KEYS.contains(&key.as_str())) {
                                anyhow::bail!("Unknown backward operand window key {key}");
                            }
                            ensure!(spec.get("admission").and_then(Value::as_str)
                                == Some(android::OPERAND_ADMISSION),
                                "The backward operand window needs its admission string");
                            ensure!(q["captureBackward"] == true && q["captureLoss"] == true
                                && vector_math && vocab <= 320, "Expected a bounded backward capture");
                            let trigger = match spec.get("trigger") {
                                None | Some(Value::Null) => None,
                                Some(Value::String(name)) => Some(name.clone()),
                                Some(_) => anyhow::bail!("Invalid operand trigger"),
                            };
                            let dispatch = match spec.get("dispatch") {
                                None | Some(Value::Null) => None,
                                Some(value) => Some(value.as_u64().context("Invalid operand dispatch")?),
                            };
                            ensure!(trigger.is_some() || dispatch.is_some(),
                                "The operand window needs a trigger or a dispatch");
                            let occurrence = match spec.get("occurrence") {
                                None => 1,
                                Some(value) => value.as_u64().context("Invalid occurrence")? as usize,
                            };
                            let dispatches = match spec.get("dispatches") {
                                None => 8,
                                Some(value) => value.as_u64().context("Invalid dispatch budget")? as usize,
                            };
                            let words = match spec.get("words") {
                                None => 65_536,
                                Some(value) => value.as_u64().context("Invalid word budget")? as usize,
                            };
                            let binding_words = match spec.get("bindingWords") {
                                None => 16_384,
                                Some(value) => value.as_u64().context("Invalid binding budget")? as usize,
                            };
                            let roles = match spec.get("roles") {
                                None => android::Roles::All,
                                Some(value) => android::Roles::parse(
                                    value.as_str().context("Invalid role filter")?)?,
                            };
                            let layer = match spec.get("layer") {
                                None | Some(Value::Null) => None,
                                Some(value) => Some(value.as_u64()
                                    .context("Invalid operand layer")? as usize),
                            };
                            let tensor = match spec.get("tensor") {
                                None | Some(Value::Null) => None,
                                Some(value) => Some(value.as_str()
                                    .context("Invalid operand tensor")?.to_owned()),
                            };
                            let logical = match spec.get("logical") {
                                None | Some(Value::Null) => Vec::new(),
                                Some(Value::Array(rows)) => {
                                    ensure!(rows.len() <= 256, "Too many operand declarations");
                                    rows.iter()
                                        .map(android::Declaration::parse)
                                        .collect::<Result<Vec<_>>>()?
                                }
                                Some(_) => anyhow::bail!("Invalid operand declarations"),
                            };
                            android::OperandWindow::checked(trigger, occurrence, dispatch,
                                dispatches, words, binding_words, roles)?
                                .with_logical(layer, tensor, logical)?
                        }
                        Some(_) => anyhow::bail!("Invalid backward operand window"),
                    };
                    android::capture_operands(window)?;
                }
            }
            let mut losses = vec![];
            let mut gradients = vec![];
            for completed in 0..steps {
                if let Err(stop) = cancelled() {
                    if completed > 0 {
                        // Publish the completed optimizer steps atomically before
                        // reporting the stop so recovery never loses finished work.
                        let stage = dest.with_extension("partial");
                        ensure!(!stage.exists(), "Incomplete staging directory already exists");
                        if lora {
                            graph.save_lora_training_checkpoint(&stage, hyper)?;
                        } else {
                            graph.export_hf_package(work, &stage)?;
                        }
                        out["losses"] = json!(losses);
                        out["optimizerStep"] = json!(graph.step());
                        out["learningRate"] = json!(hyper.lr);
                        out["stoppedAtStepBoundary"] = json!(true);
                        if lora && private_training {
                            let base = crate::adapter_identity::BaseIdentity::from_package(&meta)?;
                            crate::adapter_identity::write(&stage, &base)?;
                        }
                        fs::write(stage.join("android.json"), serde_json::to_vec(&out)?)?;
                        fs::rename(&stage, &dest)?;
                        return Err(crate::studio_training::safe_boundary_stop_uncommitted(
                            graph.step() as u64,
                            completed as u64,
                        )
                        .context(format!(
                            "Job stopped at a safe boundary · checkpoint {} · step {} · completed {}",
                            dest.display(),
                            graph.step(),
                            completed
                        )));
                    }
                    return Err(stop);
                }
                if let Some((dataset, _dataset_seq, dataset_batch)) = dataset_training.as_ref() {
                    let count = dataset.records();
                    ensure!(count >= *dataset_batch as u64,
                        "Dataset has fewer usable records than the batch size");
                    let step = graph.step();
                    x.fill(0);
                    y.fill(0);
                    mask.fill(0.);
                    for slot in 0..*dataset_batch {
                        let (index,_) = crate::studio_training::cursor(step,*dataset_batch,slot,count)?;

                        let row = row_cache.get(dataset, index, &mut encode_dataset_row)?;
                        crate::dataset_stream::fill_batch_row(&row, slot, seq, &mut x, &mut y, &mut mask)?;
                    }
                } else if let Some((rows, _inline_seq, inline_batch)) = inline_training.as_ref() {
                    let count = rows.len() as u64;
                    ensure!(count >= *inline_batch as u64,
                        "Dataset has fewer usable records than the batch size");
                    let step = graph.step();
                    x.fill(0);
                    y.fill(0);
                    mask.fill(0.);
                    for slot in 0..*inline_batch {
                        let (index,_) = crate::studio_training::cursor(step,*inline_batch,slot,count)?;

                        crate::dataset_stream::fill_batch_row(
                            &rows[index as usize], slot, seq, &mut x, &mut y, &mut mask)?;
                    }
                }
                let r = graph.train_step(&x, &y, &mask, &mask, hyper)?;
                ensure!(r.loss.is_finite(), "Non-finite loss");
                losses.push(r.loss);
                #[cfg(debug_assertions)]
                if q["captureLoss"] == true {
                    admit_capture(q, if q["capturePlanes"] == true {
                        "qualification"
                    } else {
                        "diagnostic"
                    })?;
                    let [logits, rows, grad] = graph.debug_android_loss_inputs()?;
                    let mut backward = json!({});
                    if q["captureBackward"] == true {
                        for (name, tensor) in graph.debug_android_backward_inputs()? {
                            backward[name] = words(&tensor)?;
                        }
                    }
                    if out["lossTape"].is_null() { out["lossTape"] = json!([]); }
                    out["lossTape"].as_array_mut().context("loss tape")?.push(json!({
                        "logits":words(&logits)?, "rows":words(&rows)?, "grad":words(&grad)?,
                        "step":r.step, "backward":backward
                    }));
                }
                if lora && q["captureGradients"] == true {
                    admit_capture(q, "diagnostic")?;
                    let values = graph.lora_gradient_values()?;
                    ensure!(
                        values.values().map(Vec::len).sum::<usize>() <= 65536,
                        "Gradient capture exceeds probe budget"
                    );
                    let mut named = json!({});
                    for (name, values) in values {
                        named[name] = words(&values)?;
                    }
                    gradients.push(named);
                }
                if frozen_capture {
                    frozen_captures.push(json!({
                        "point": if resumed {
                            format!("resume-step-{}", r.step)
                        } else {
                            format!("step-{}", r.step)
                        },
                        "step": r.step,
                        "tensors": graph.frozen_base_digests()?,
                    }));
                }
                report(json!({"losses":losses,"step":r.step}));
            }
            let stop_after = cancelled().is_err();
            if frozen_capture {
                out["frozenBaseCaptures"] = json!(frozen_captures);
            }
            out["losses"] = json!(losses);
            out["optimizerStep"] = json!(graph.step());
            out["learningRate"] = json!(hyper.lr);
            #[cfg(debug_assertions)]
            if q["capturePlanes"] == true {
                admit_capture(q, "qualification")?;
                let mut planes = json!({});
                for (name, values) in graph.debug_android_training_planes()? {
                    planes[name] = words(&values)?;
                }
                out["training_bits"] = planes;
            }
            let stage = dest.with_extension("partial");
            ensure!(
                !stage.exists(),
                "Incomplete staging directory already exists"
            );
            if lora {
                graph.save_lora_training_checkpoint(&stage, hyper)?;
                out["gradient_bits"] = Value::Array(gradients);
            } else {
                graph.export_hf_package(work, &stage)?;
                #[cfg(debug_assertions)]
                if q["capturePlanes"] == true {
                    let raw = graph.debug_full_moments()?;
                    let expected: usize = out["training_bits"].as_object().context("Missing planes")?
                        .iter().filter(|(k,_)| !k.starts_with("grad."))
                        .map(|(_,v)| v.as_array().map_or(0,Vec::len)).sum();
                    let physical: usize = raw.values().map(Vec::len).sum();
                    // Keep both inventories before the gate so a failed coverage
                    // check names the missing slot instead of only the totals.
                    let bytes = serde_json::to_vec(&raw)?;
                    fs::write(stage.join("adamw-native.json"), &bytes)?;
                    let inventory: serde_json::Map<String, Value> = raw.iter()
                        .map(|(k,v)| (k.clone(), json!(v.len()))).collect();
                    fs::write(stage.join("moment-inventory.json"),
                        serde_json::to_vec(&inventory)?)?;
                    ensure!(physical==expected,
                        "Incomplete moment coverage: physical {physical} logical {expected}");
                    out["momentsSha256"] = json!(hash(&bytes));
                    out["format"] = json!("android-full-fp32-v1");
                    out["exportWeights"] = json!(hash(&read(&stage.join("model.safetensors"),2 << 20)?));
                }
                let before = words(&graph.forward_logits(&x, &mask)?)?;
                drop(graph);
                let reload = Graph::from_hf_package(d.clone(), &stage, batch, seq)?;
                let after = words(&reload.forward_logits(&x, &mask)?)?;
                ensure!(before == after, "Checkpoint reload changed logits");
                #[cfg(debug_assertions)]
                if q["capturePlanes"] == true { out["reload_bits"] = after.clone(); }
                out["reload_words"] = json!(after.as_array().unwrap().len());
                out["reload_sha256"] = json!(hash(&serde_json::to_vec(&after)?));
            }
            if lora && private_training {
                let base = crate::adapter_identity::BaseIdentity::from_package(&meta)?;
                crate::adapter_identity::write(&stage, &base)?;
            }
            fs::write(stage.join("android.json"), serde_json::to_vec(&out)?)?;
            fs::rename(stage, dest)?;
            let _ = stop_after;
            Ok(None)
        }
    }
    })();
    let retained = executed?;
    if let (Some(key), Some(graph)) = (resident_key, retained) {
        if pending_release() {
            // A release request arrived while this job ran. Drop the completed
            // graph at this safe boundary instead of returning it to the
            // resident slot; the job entry point clears the flag and reports
            // the honored release.
            drop(graph);
        } else {
            // The graph owns a device handle created when it was built. Keep
            // that handle with the graph; the per-job device of a reuse request
            // is a different Vulkan device instance and reports no graph
            // memory.
            let mut slot = RESIDENT_INFERENCE
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *slot = Some(ResidentInference {
                key,
                graph,
                device: owner_device,
                hits: resident_hits,
            });
        }
    }
    Ok(out)
}
/// In-memory continuation state of the explicit Vulkan forward route.
struct VulkanCoherentState {
    position: usize,
    history: Vec<u32>,
    h_state: Vec<f32>,
    l_state: Vec<f32>,
    previous_context: Vec<f32>,
    target_context: Vec<f32>,
    ltm_fast_vals: Vec<f32>,
    rosa_token_histories: Vec<Vec<u32>>,
}

impl VulkanCoherentState {
    fn zero(h_len: usize, l_len: usize, context_len: usize, ltm_len: usize) -> Self {
        Self {
            position: 0,
            history: Vec::new(),
            h_state: vec![0.0; h_len],
            l_state: vec![0.0; l_len],
            previous_context: vec![0.0; context_len],
            target_context: vec![0.0; context_len],
            ltm_fast_vals: vec![0.0; ltm_len],
            rosa_token_histories: Vec::new(),
        }
    }

    fn from_json(
        value: &Value,
        h_len: usize,
        l_len: usize,
        context_len: usize,
        ltm_len: usize,
    ) -> Result<Self> {
        ensure!(
            value["kind"] == "hierarchos-vulkan-coherent-running-state"
                && value["schema"] == 1,
            "Not a Vulkan coherent running-state file"
        );
        let state = Self {
            position: value["position"].as_u64().context("Missing position")? as usize,
            history: serde_json::from_value(value["history"].clone())?,
            h_state: serde_json::from_value(value["h_state"].clone())?,
            l_state: serde_json::from_value(value["l_state"].clone())?,
            previous_context: serde_json::from_value(value["previous_context"].clone())?,
            target_context: serde_json::from_value(value["target_context"].clone())?,
            ltm_fast_vals: serde_json::from_value(value["ltm_fast_vals"].clone())?,
            rosa_token_histories: serde_json::from_value(
                value["rosa_token_histories"].clone(),
            )?,
        };
        ensure!(
            state.position == state.history.len()
                && state.h_state.len() == h_len
                && state.l_state.len() == l_len
                && state.previous_context.len() == context_len
                && state.target_context.len() == context_len
                && state.ltm_fast_vals.len() == ltm_len,
            "Vulkan coherent running-state geometry mismatch"
        );
        Ok(state)
    }

    fn to_json(&self, layout: &str, word: usize) -> Value {
        json!({
            "kind": "hierarchos-vulkan-coherent-running-state",
            "schema": 1,
            "position": self.position,
            "history": self.history,
            "h_state": self.h_state,
            "l_state": self.l_state,
            "previous_context": self.previous_context,
            "target_context": self.target_context,
            "ltm_fast_vals": self.ltm_fast_vals,
            "rosa_token_histories": self.rosa_token_histories,
            "layout": layout,
            "vocabulary": word,
        })
    }
}

/// Host LayerNorm rows for the device head diagnostic. The formula matches
/// `hierarchos-inference::math::layer_norm` and the graph's `out_norm` kernel
/// (FP32, epsilon 1e-5, separate multiply/add).
fn coherent_normed_hidden(
    hidden: &[f32],
    norm_weight: &[f32],
    norm_bias: &[f32],
    dim: usize,
    clamp: f32,
) -> Result<Vec<f32>> {
    ensure!(
        hidden.len() == dim && norm_weight.len() == dim && norm_bias.len() == dim,
        "Coherent norm geometry mismatch"
    );
    let inv_n = 1.0 / dim as f32;
    let mean = hidden.iter().copied().sum::<f32>() * inv_n;
    let variance = hidden
        .iter()
        .map(|&value| {
            let delta = value - mean;
            delta * delta
        })
        .sum::<f32>()
        * inv_n;
    let inv_std = 1.0 / (variance + 1.0e-5).sqrt();
    let mut normed = Vec::with_capacity(dim);
    for index in 0..dim {
        let mut value = (hidden[index] - mean) * inv_std;
        value *= norm_weight[index];
        value += norm_bias[index];
        normed.push(value.clamp(-clamp, clamp));
    }
    Ok(normed)
}

/// Tied projection from an already normalized hidden row. This is the host
/// arithmetic used only to test the device kernel's projection independently
/// of its LayerNorm.
fn coherent_logits_from_normed(
    normed: &[f32],
    lm_head: &[f32],
    vocab: usize,
    dim: usize,
    portable: bool,
) -> Result<Vec<f32>> {
    ensure!(
        normed.len() == dim && lm_head.len() == vocab * dim,
        "Coherent projection geometry mismatch"
    );
    let mut logits = Vec::with_capacity(vocab);
    for row in 0..vocab {
        let weights = &lm_head[row * dim..(row + 1) * dim];
        if portable {
            logits.push(hierarchos_inference::projection_dot(weights, normed));
            continue;
        }
        let mut acc = 0.0f32;
        for (value, weight) in normed.iter().zip(weights) {
            acc += value * weight;
        }
        logits.push(acc);
    }
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "Non-finite coherent projection"
    );
    Ok(logits)
}

/// LayerNorm + tied LM head on the host from the device-produced final hidden
/// state. The formula matches `hierarchos-inference::math::layer_norm` and the
/// graph's `out_norm` kernel (FP32, epsilon 1e-5).
fn coherent_logits_from_hidden(
    hidden: &[f32],
    norm_weight: &[f32],
    norm_bias: &[f32],
    lm_head: &[f32],
    vocab: usize,
    dim: usize,
    clamp: f32,
    portable: bool,
) -> Result<Vec<f32>> {
    ensure!(
        hidden.len() == dim
            && norm_weight.len() == dim
            && norm_bias.len() == dim
            && lm_head.len() == vocab * dim,
        "Coherent head geometry mismatch"
    );
    let normed = coherent_normed_hidden(hidden, norm_weight, norm_bias, dim, clamp)?;
    coherent_logits_from_normed(&normed, lm_head, vocab, dim, portable)
}

/// Exact per-token words used by the first-divergence ladder. Every field is a
/// device buffer read back after this token's forward pass.
struct StageCapture {
    norm_probe: Vec<f32>,
    projection: Vec<(&'static str, Vec<f32>)>,
    target_context: Vec<f32>,
    previous_context: Vec<f32>,
    h_selected: Vec<f32>,
    h_first_candidate: Vec<f32>,
    h_input: Vec<f32>,
    h_input_raw: Vec<f32>,
    h_enc: Vec<f32>,
    l_feedback: Vec<f32>,
    selected_index: Vec<f32>,
    executed_steps: Vec<f32>,
}

/// Outcome of one forward step: the host out-norm/head reference logits, the
/// optional device-produced logits, and which one the caller selected.
struct ForwardStep {
    /// Host out-norm/head reference. Present only when the hidden state was
    /// read back, which the pure device-head route does not need.
    host: Option<Vec<f32>>,
    device: Option<Vec<f32>>,
    /// Empty when the hidden state stayed on the device.
    hidden: Vec<f32>,
    /// Device-normalized row from the device kernel, read only for the
    /// operand-matched vs host LayerNorm diagnostic.
    normed: Option<Vec<f32>>,
    /// Host LayerNorm of the same hidden row.
    host_normed: Option<Vec<f32>>,
    /// Host tied projection of the device-normalized row. Comparing this with
    /// the device logits isolates the projection from the LayerNorm.
    projection_from_device_normed: Option<Vec<f32>>,
    /// Per-token boundary capture for the first-divergence ladder.
    stage: Option<StageCapture>,
}

impl ForwardStep {
    fn selected(&self) -> Result<&[f32]> {
        self.device
            .as_deref()
            .or(self.host.as_deref())
            .context("No logits route was selected")
    }
}

fn vulkan_forward_step(
    graph: &mut HierarchosTrainingGraph,
    state: &mut VulkanCoherentState,
    token: u32,
    norm_weight: &[f32],
    norm_bias: &[f32],
    lm_head: &[f32],
    config: &ModelConfig,
    device_head: bool,
    portable: bool,
    compare_heads: bool,
    capture_stages: bool,
) -> Result<ForwardStep> {
    // The hidden state is read back only when the host head is the selected
    // route or when an operand-matched comparison was asked for.
    let read_hidden = !device_head || compare_heads;
    // One lookahead label keeps the shared shifted-supervision contract valid;
    // inference consumes only the forward hidden state, not the loss.
    let labels = [token as i64, token as i64];
    let mut tape = graph.create_token_tape(1, 1, &state.h_state, &state.l_state)?;
    let input = HierarchosRawTokenLabeledSequenceInput {
        tokens: 1,
        input_ids: std::slice::from_ref(&token),
        labels: &labels,
        attention_mask: None,
        loss_weights: None,
        initial_previous_context: &state.previous_context,
        initial_target_context: &state.target_context,
        global_pos_offset: state.position as u64,
        reset_rosa_at_start: state.position == 0,
        pytorch_tbptt_chunk_size: None,
    };
    let output = if capture_stages {
        graph.forward_raw_token_captured(&mut tape, &input, read_hidden)?
    } else if read_hidden {
        graph.forward_raw_token_labeled_sequence(&mut tape, &input)?
    } else {
        graph.forward_raw_token_labeled_sequence_keeping_hidden(&mut tape, &input)?
    };
    let hidden = output.pre_norm_hidden.clone();
    let host = if read_hidden {
        Some(coherent_logits_from_hidden(
            &output.pre_norm_hidden,
            norm_weight,
            norm_bias,
            lm_head,
            config.vocab_size,
            config.context_dim,
            config.activation_clamp,
            portable,
        )?)
    } else {
        None
    };
    // The device head consumes the same hidden state directly from the graph's
    // final hidden buffer; the host reference above is kept as the diagnostic
    // route and as the operand-matched comparison for the device kernel. The
    // comparison route also reads the kernel's normalized row so a head delta
    // can be split into normalization vs tied projection.
    let mut norm_probe = vec![];
    let (device, normed) = if device_head {
        if compare_heads {
            let (normed, logits, stats) = graph.probe_inference_head(1)?;
            norm_probe = stats;
            (Some(logits), Some(normed))
        } else {
            (Some(graph.device_logits_from_final_hidden(1)?), None)
        }
    } else {
        (None, None)
    };
    let host_normed = if normed.is_some() && read_hidden {
        Some(coherent_normed_hidden(
            &output.pre_norm_hidden,
            norm_weight,
            norm_bias,
            config.context_dim,
            config.activation_clamp,
        )?)
    } else {
        None
    };
    let projection_from_device_normed = match (normed.as_deref(), device.as_deref()) {
        (Some(normed), Some(_)) => Some(coherent_logits_from_normed(
            normed,
            lm_head,
            config.vocab_size,
            config.context_dim,
            portable,
        )?),
        _ => None,
    };
    let stage = capture_stages.then(|| StageCapture {
        norm_probe,
        projection: output.projection,
        target_context: output.target_context.clone(),
        previous_context: output.previous_context.clone(),
        h_selected: output.h_output.clone(),
        h_first_candidate: output.h_first_candidate_output.clone(),
        h_input: output.h_input.clone(),
        h_input_raw: output.h_input_raw.clone(),
        h_enc: output.h_enc.clone(),
        l_feedback: output.l_feedback.clone(),
        selected_index: output.h_selected_index.clone(),
        executed_steps: output.h_executed_steps.clone(),
    });
    state.h_state = output.h_packed_state;
    state.l_state = output.l_packed_state;
    state.previous_context = output.previous_context;
    state.target_context = output.target_context;
    state.ltm_fast_vals = output.ltm_fast_vals;
    state.rosa_token_histories = output.rosa_token_histories;
    state.history.push(token);
    state.position += 1;
    Ok(ForwardStep {
        host,
        device,
        hidden,
        normed,
        host_normed,
        projection_from_device_normed,
        stage,
    })
}

/// Accumulate operand-matched differences between the host out-norm/head
/// reference and the device head for the same hidden state.
fn record_head_parity(head: &mut Value, step: &ForwardStep) -> Result<()> {
    let (Some(device), Some(host)) = (step.device.as_ref(), step.host.as_ref()) else {
        return Ok(());
    };
    ensure!(device.len() == host.len(), "Head route geometry mismatch");
    let n = device.len();
    let mut max_abs = 0.0f32;
    let mut sumsq = 0.0f64;
    let mut bit_exact = 0usize;
    let mut first: Option<usize> = None;
    for (index, (a, b)) in host.iter().zip(device.iter()).enumerate() {
        if a.to_bits() == b.to_bits() {
            bit_exact += 1;
        } else if first.is_none() {
            first = Some(index);
        }
        let delta = (*a - *b).abs() as f64;
        if delta as f32 > max_abs {
            max_abs = delta as f32;
        }
        sumsq += delta * delta;
    }
    if let (Some(device_normed), Some(host_normed)) =
        (step.normed.as_ref(), step.host_normed.as_ref())
    {
        let norm = head["norm"].as_object_mut().context("Missing norm parity slot")?;
        let rows = norm["rows"].as_u64().unwrap_or(0) + 1;
        let mut max_abs = 0.0f32;
        let mut bit_exact = 0usize;
        let mut first: Option<usize> = None;
        for (index, (a, b)) in host_normed.iter().zip(device_normed.iter()).enumerate() {
            if a.to_bits() == b.to_bits() {
                bit_exact += 1;
            } else if first.is_none() {
                first = Some(index);
            }
            max_abs = max_abs.max((*a - *b).abs());
        }
        norm["rows"] = json!(rows);
        norm["maxAbs"] = json!(norm["maxAbs"].as_f64().unwrap_or(0.0).max(max_abs as f64));
        norm["bitExact"] = json!(norm["bitExact"].as_u64().unwrap_or(0) + bit_exact as u64);
        norm["differing"] = json!(
            norm["differing"].as_u64().unwrap_or(0)
                + (device_normed.len().saturating_sub(bit_exact)) as u64
        );
        if norm["firstIndex"].is_null() {
            if let Some(index) = first {
                norm["firstIndex"] = json!(index);
            }
        }
    }
    if let (Some(host_projection), Some(device_logits)) =
        (step.projection_from_device_normed.as_ref(), step.device.as_ref())
    {
        let projection = head["projection"]
            .as_object_mut()
            .context("Missing projection parity slot")?;
        let rows = projection["rows"].as_u64().unwrap_or(0) + 1;
        let mut max_abs = 0.0f32;
        let mut bit_exact = 0usize;
        let mut first: Option<usize> = None;
        for (index, (a, b)) in host_projection.iter().zip(device_logits.iter()).enumerate() {
            if a.to_bits() == b.to_bits() {
                bit_exact += 1;
            } else if first.is_none() {
                first = Some(index);
            }
            max_abs = max_abs.max((*a - *b).abs());
        }
        projection["rows"] = json!(rows);
        projection["maxAbs"] = json!(
            projection["maxAbs"]
                .as_f64()
                .unwrap_or(0.0)
                .max(max_abs as f64)
        );
        projection["bitExact"] = json!(
            projection["bitExact"].as_u64().unwrap_or(0) + bit_exact as u64
        );
        projection["differing"] = json!(
            projection["differing"].as_u64().unwrap_or(0)
                + (device_logits.len().saturating_sub(bit_exact)) as u64
        );
        if projection["firstIndex"].is_null() {
            if let Some(index) = first {
                projection["firstIndex"] = json!(index);
            }
        }
    }
    let rows = head["rows"].as_u64().unwrap_or(0) + 1;
    let prior_max = head["maxAbs"].as_f64().unwrap_or(0.0) as f32;
    let prior_rms = head["rms"].as_f64().unwrap_or(0.0);
    let prior_count = (rows - 1) as f64 * n as f64;
    let rms = ((prior_rms * prior_rms * prior_count + sumsq) / (rows as f64 * n as f64)).sqrt();
    head["rows"] = json!(rows);
    head["maxAbs"] = json!(prior_max.max(max_abs));
    head["rms"] = json!(rms);
    head["bitExact"] = json!(head["bitExact"].as_u64().unwrap_or(0) + bit_exact as u64);
    head["differing"] = json!(head["differing"].as_u64().unwrap_or(0) + (n - bit_exact) as u64);
    if head["firstIndex"].is_null() {
        if let Some(index) = first {
            head["firstIndex"] = json!(index);
        }
    }
    Ok(())
}

fn memory_json(stats: &VulkanMemoryStats) -> Value {
    memory_stats_json(stats)
}

/// Group a dispatch trace by shader module, largest first.
///
/// The trace records handles for pipelines, so the stable identity across
/// runs is the module hash, not a pointer.
fn trace_names(trace: &Value) -> Vec<Value> {
    let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
    if let Some(items) = trace["completed"].as_array() {
        for item in items {
            let name = item["moduleSha256"].as_str().unwrap_or("unknown");
            *counts.entry(name.to_string()).or_default() += 1;
        }
    }
    let mut rows: Vec<(String, usize)> = counts.into_iter().collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    rows.truncate(24);
    rows.into_iter()
        .map(|(pipeline, dispatches)| json!({"pipeline":pipeline,"dispatches":dispatches}))
        .collect()
}

/// Explicit Vulkan forward inference for coherent-v9.
///
/// Every token runs through the shared `HierarchosTrainingGraph` forward
/// recording path with `forward_checkpoint_only` semantics: the raw-token
/// frontend, ROSA/LTM read, hard-ACT manager, worker refinement and context
/// recurrence all execute on the phone GPU. No backward kernel, optimizer
/// step or gradient write is recorded. The out-norm and tied LM head run on
/// the host from the device-produced hidden state; the response labels that
/// split instead of claiming a fully device-resident head.
fn coherent_vulkan_infer(
    q: &Value,
    d: &VulkanDevice,
    dir: &Path,
    ids: &[u32],
    generate: bool,
    decode: Option<Arc<Tokenizer>>,
) -> Result<Value> {
    let config = ModelConfig::from_model_dir(dir)?;
    ensure!(
        config.architecture_revision == "coherent-v9",
        "Not a coherent-v9 package"
    );
    ensure!(
        ids.len() * config.vocab_size <= 1_048_576,
        "Coherent logit memory limit exceeded"
    );
    let host_order_frontend = q["hostOrderFrontend"] == true;
    let scoped = if host_order_frontend {
        d.clone().with_android_ordered_inference()?
    } else { d.clone() };
    #[cfg(feature = "diagnostics")]
    if q["operands"] == true { android::begin_inventory(); }
    let init_start = std::time::Instant::now();
    let mut graph =
        HierarchosTrainingGraph::from_model_package_with_token_frontend_for_inference(
            scoped,
            dir,
            1,
            config.max_h_steps,
            config.max_l_steps,
            1,
            1,
        )?;
    if host_order_frontend { graph.enable_experimental_host_order_frontend()?; }
    let init_us = init_start.elapsed().as_micros() as u64;
    let (h_len, l_len, context_len) = graph.running_state_geometry(1)?;
    let ltm_len = config
        .ltm_slots
        .checked_mul(config.ltm_val_dim)
        .context("LTM geometry overflow")?;
    let mut state = match q["stateIn"].as_str() {
        Some(path) => {
            let bytes = read(Path::new(path), 16 << 20)?;
            let value: Value = serde_json::from_slice(&bytes)?;
            let state = VulkanCoherentState::from_json(&value, h_len, l_len, context_len, ltm_len)?;
            graph.restore_frontend_running_state(
                &state.ltm_fast_vals,
                &state.rosa_token_histories,
            )?;
            state
        }
        None => VulkanCoherentState::zero(h_len, l_len, context_len, ltm_len),
    };
    let construction = android::take_trace();
    let construction_dispatches = construction["completed"].as_array().map_or(0, Vec::len)
        + construction["dropped"].as_u64().unwrap_or(0) as usize;
    let construction_memory = d.memory_stats()?;
    #[cfg(feature = "diagnostics")]
    let inventory = android::take_inventory();
    #[cfg(not(feature = "diagnostics"))]
    let inventory = Value::Null;
    let portable = q["headBackend"] == "portable";
    if portable { graph.enable_portable_device_projection()?; }
    let device_head = match q["headBackend"].as_str() {
        None | Some("host") => false,
        Some("device" | "portable") => graph.device_head_available(),
        Some(other) => return Err(anyhow!("Unsupported headBackend {other:?}")),
    };
    let compare_heads = q["compareHeads"] == true;
    ensure!(!compare_heads || device_head, "head comparison requires admitted device route");
    let capture_stages = cfg!(feature = "diagnostics") && q["captureStages"] == true;
    if capture_stages {
        admit_capture(q, "diagnostic")?;
    }
    let mut rejection = Value::Null;
    if capture_stages {
        let before = graph.training_step();
        let mut tape = graph.create_zero_token_tape(1,1)?;
        let token = ids[0];
        let labels = [token as i64, token as i64];
        let input = HierarchosRawTokenLabeledSequenceInput {
            tokens: 1, input_ids: &[token], labels: &labels, attention_mask: None,
            loss_weights: None, initial_previous_context: &state.previous_context,
            initial_target_context: &state.target_context, global_pos_offset: 0,
            reset_rosa_at_start: true, pytorch_tbptt_chunk_size: None,
        };
        let errors = [
            graph.set_training_step(17).err(),
            graph.set_trainable_parameter_prefixes(&[]).err(),
            graph.full_model_optimizer_state().err(),
            graph.finish_full_model_accumulation(AdamWHyperParams::default()).err(),
            graph.train_raw_token_labeled_sequence(&mut tape, &input,
                HierarchosLabeledSequenceObjective {
        z_loss_weight: 0.,
        ponder_loss_weight: 0.,
        commitment_loss_weight: 0.,
        max_ce_loss_for_backward: 100.,
        max_ponder_cost_for_backward: 100.,
        max_commitment_cost_for_backward: 100.,
    }, AdamWHyperParams::default()).err(),
        ].map(|err| err.map(|e| e.to_string()).unwrap_or_default());
        let trace = android::take_trace();
        ensure!(errors.iter().all(|e| e.contains("inference-only")) && before == graph.training_step()
            && !graph.optimizer_state_allocated() && graph.training_working_set_plan().slots.is_empty()
            && trace["completed"].as_array().is_some_and(Vec::is_empty) && trace["dropped"] == 0,
            "inference rejection probe failed: {errors:?}");
        rejection = json!({"errors": errors, "beforeStep":before, "afterStep":graph.training_step(), "trace":trace});
    }
    let (norm_weight, norm_bias, lm_head) = if !device_head || compare_heads {
        let (weight, bias) = graph.out_norm_parameters()?;
        let lm = graph.shared_lm_head().weights()?;
        ensure!(lm.len() == config.vocab_size * config.context_dim, "Shared LM head geometry mismatch");
        (weight, bias, lm)
    } else { (vec![], vec![], vec![]) };
    let mut head = json!({"rows":0,"maxAbs":0.0,"rms":0.0,"bitExact":0,"differing":0,"firstIndex":null,
        "norm":{"rows":0,"maxAbs":0.0,"bitExact":0,"differing":0,"firstIndex":null},
        "projection":{"rows":0,"maxAbs":0.0,"bitExact":0,"differing":0,"firstIndex":null}});
    let mut hidden_rows: Vec<Value> = vec![];
    #[cfg(feature = "diagnostics")]
    if q["operands"] == true {
        // This is a diagnostic route: it must name its admission here as well,
        // so it cannot depend on an earlier check elsewhere in the job.
        ensure!(
            q.get("operandWindow")
                .and_then(|spec| spec.get("admission"))
                .and_then(Value::as_str) == Some("forward-operand-window/v1"),
            "The ROSA operand window needs its versioned admission"
        );
        android::capture_operands(android::OperandWindow::named(
            "rosa_predict_bounded_lanes", 1, 110)?)?;
    }
    let mut stage_captures: Vec<Value> = vec![];
    let progress = q["progressOut"].as_str().map(Path::new);
    if let Some(path) = progress {
        ensure!(path.is_absolute(), "Use an absolute progress output path");
        fs::write(path, b"")?;
    }
    let started = std::time::Instant::now();

    let mut prompt_timings = Vec::new();
    let mut first_token_us = None;
    let mut rows = vec![];
    for &token in ids {
        cancelled()?;
        let token_start = std::time::Instant::now();
        let step = vulkan_forward_step(
            &mut graph,
            &mut state,
            token,
            &norm_weight,
            &norm_bias,
            &lm_head,
            &config,
            device_head,
            portable,
            compare_heads,
            capture_stages,
        )?;
        prompt_timings.push(token_start.elapsed().as_micros() as u64);
        first_token_us.get_or_insert_with(|| started.elapsed().as_micros() as u64);
        record_head_parity(&mut head, &step)?;
        if !step.hidden.is_empty() {
            hidden_rows.push(words(&step.hidden)?);
        }
        if let Some(stage) = &step.stage {
            let mut projection = json!({});
            for (name, values) in &stage.projection {
                projection[*name] = words(values)?;
            }
            stage_captures.push(json!({
                "projection": projection,
                "normProbe": words(&stage.norm_probe)?,
                "hostNorm": step.host_normed.as_deref().map(words).transpose()?,
                "deviceNorm": step.normed.as_deref().map(words).transpose()?,
                "token": token,
                "position": state.position,
                "targetContext": words(&stage.target_context)?,
                "previousContext": words(&stage.previous_context)?,
                "hSelectedOutput": words(&stage.h_selected)?,
                "hFirstCandidate": words(&stage.h_first_candidate)?,
                "hInput": words(&stage.h_input)?,
                "hInputRaw": words(&stage.h_input_raw)?,
                "hEnc": words(&stage.h_enc)?,
                "lFeedback": words(&stage.l_feedback)?,
                "hSelectedIndex": stage.selected_index,
                "hExecutedSteps": stage.executed_steps,
            }));
        }
        rows.push(words(step.selected()?)?);
    }
    let mut generated = vec![];
    let mut last = rows.last().cloned().context("No prompt row")?;
    if generate {
        let count = bounded(q, "newTokens", 32)?;
        for _ in 0..count {
            cancelled()?;
            let token = last
                .as_array()
                .context("Broken logits row")?
                .iter()
                .enumerate()
                .map(|(index, bits)| {
                    (
                        index,
                        f32::from_bits(bits.as_u64().unwrap_or(0) as u32),
                    )
                })
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(index, _)| index as u32)
                .context("Empty logits")?;
            generated.push(token);
            // Real token-by-token streaming: the UI reads this progress slot
            // while the job is still running. The optional sidecar makes the
            // same event observable after the job without trusting the UI.
            let text = decode.as_ref().and_then(|t| t.decode(&generated,true).ok());
            report(json!({"phase":"decode","tokens":generated,"text":text,"position":state.position + 1}));
            if let Some(path) = progress {
                use std::io::Write;
                let event = json!({
                    "event":"token",
                    "index":generated.len() - 1,
                    "token":token,
                    "position":state.position,
                    "t_ms":started.elapsed().as_millis() as u64,
                });
                let mut file = std::fs::OpenOptions::new().append(true).open(path)?;
                writeln!(file, "{event}")?;
                file.flush()?;
            }
            cancelled()?;
            let step = vulkan_forward_step(
                &mut graph,
                &mut state,
                token,
                &norm_weight,
                &norm_bias,
                &lm_head,
                &config,
                device_head,
                portable,
                compare_heads,
                capture_stages,
            )?;
            record_head_parity(&mut head, &step)?;
            if !step.hidden.is_empty() {
                hidden_rows.push(words(&step.hidden)?);
            }
            last = words(step.selected()?)?;
        }
    }
    let encoded_state = state.to_json(
        hierarchos_inference::RWKV_V8_MATRIX_PACKED_LAYOUT,
        config.vocab_size,
    );
    let encoded = serde_json::to_vec(&encoded_state)?;
    let mut inference = json!({
        "backend": "vulkan-forward",
        "hostOrderFrontend":host_order_frontend,
        "orderedRwkv":host_order_frontend,
        "promptForwardUs":prompt_timings,
        "constructionBuffers":inventory,
        "initializationUs": init_us, "firstForwardUs": first_token_us,
        "trainingRejection": rejection,
        "tiedIdentity": graph.summary().shared_lm_head_identity,
        "trainingScratchSlots": graph.training_working_set_plan().slots.len(),
        "logitsCompute": if portable { "vulkan-portable-dot-v1" } else if device_head { "vulkan-host-order-out-norm-head" } else { "cpu-out-norm-head" },
        "headParity": head,
        // Final pre-norm hidden state words. Present only when the hidden
        // state was read back for the host route or for a comparison.
        "hiddenBits": hidden_rows,
        "hiddenReadback": !hidden_rows.is_empty(),
        "graphConstructionDispatches": construction_dispatches,
        "graphConstructionTrace": trace_names(&construction),
        "graphConstructionMemory": memory_json(&construction_memory),
        "finalMemory": memory_json(&d.memory_stats()?),
        "graphExecutionMode": graph.execution_mode().label(),
        "optimizerStateAllocated": graph.optimizer_state_allocated(),
        "stageCaptures": stage_captures,
        "progressOut": progress.map(|path| path.to_string_lossy()),
        "progressEvents": generated.len(),
        "qualified": false,
        "logits_bits": rows,
        "tokens": generated,
        "text": decode.as_ref().and_then(|t| t.decode(&generated,true).ok()),
        "position": state.position,
        "history": state.history,
        "stateSha256": hash(&encoded),
        "stateBytes": encoded.len(),
        "state": {
            "h_state": state.h_state.len(),
            "l_state": state.l_state.len(),
            "previous_context": state.previous_context.len(),
            "target_context": state.target_context.len(),
            "ltm_fast_vals": state.ltm_fast_vals.len(),
            "rosa_tokens": state.rosa_token_histories.iter().map(Vec::len).sum::<usize>(),
        }
    });
    if let Some(path) = q["stateOut"].as_str() {
        let target = Path::new(path);
        ensure!(
            target.is_absolute() && !target.exists(),
            "Use a new absolute state file"
        );
        fs::write(target, &encoded)?;
        inference["stateOut"] = json!(target.to_string_lossy());
    }
    Ok(inference)
}

/// Bounded coherent-v9 inference through the shared pure-Rust runtime.
///
/// This is the same `HierarchosModel` implementation the native CLI uses. It
/// is labelled CPU-NATIVE in the response and never claims Vulkan dispatch.
fn coherent_infer(q: &Value, dir: &Path, ids: &[u32]) -> Result<Value> {
    let model = HierarchosModel::load(dir)?;
    ensure!(
        model.config().architecture_revision == "coherent-v9",
        "Not a coherent-v9 package"
    );
    let mut state = if let Some(path) = q["stateIn"].as_str() {
        let bytes = read(Path::new(path), 16 << 20)?;
        let snapshot: RuntimeStateSnapshot = serde_json::from_slice(&bytes)?;
        model.restore_runtime_state(&snapshot)?
    } else {
        model.new_state()
    };
    ensure!(
        ids.len() * model.config().vocab_size <= 1_048_576,
        "Coherent logit memory limit exceeded"
    );
    let capture = cfg!(feature = "diagnostics") && q["captureStages"] == true;
    if capture {
        admit_capture(q, "diagnostic")?;
    }
    let mut rows = vec![];
    let mut captures = vec![];
    for &id in ids {
        cancelled()?;
        let logits = if capture {
            let mut trace = hierarchos_inference::StageTrace::default();
            let logits = model.step_captured(id, &mut state, &mut trace)?;
            captures.push(json!({
                "token": id,
                "stages": trace
                    .stages
                    .iter()
                    .filter(|(name, _)| *name != "logits")
                    .map(|(name, values)| json!({
                        "name": name,
                        "bits": values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    }))
                    .collect::<Vec<_>>(),
            }));
            logits
        } else {
            model.step(id, &mut state)?
        };
        ensure!(
            logits.len() == model.config().vocab_size && logits.iter().all(|x| x.is_finite()),
            "Invalid coherent-v9 logits"
        );
        rows.push(words(&logits)?);
    }
    let mut generated = vec![];
    if q["newTokens"].is_u64() {
        let count = bounded(q, "newTokens", 32)?;
        let mut last: Vec<f32> = rows
            .last()
            .context("No prompt row")?
            .as_array()
            .context("Broken prompt row")?
            .iter()
            .map(|value| {
                f32::from_bits(value.as_u64().unwrap_or(0) as u32)
            })
            .collect();
        for _ in 0..count {
            cancelled()?;
            let token = last
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(index, _)| index)
                .context("Empty logits")? as u32;
            generated.push(token);
            last = model.step(token, &mut state)?;
            ensure!(last.iter().all(|x| x.is_finite()), "Non-finite decode");
        }
    }
    let snapshot = model.snapshot_runtime_state(&state)?;
    let encoded = serde_json::to_vec(&snapshot)?;
    let mut inference = json!({
        "backend":"cpu-native",
        "policy": hierarchos_inference::TRANSCENDENTAL_POLICY,
        "captures": captures,
        "vulkanDispatches":0,
        "logits_bits":rows,
        "tokens":generated,
        "position":state.position(),
        "history":state.history(),
        "stateSha256":hash(&encoded),
        "stateBytes":encoded.len(),
        "state":{
            "h_state":snapshot.h_state.values.len(),
            "l_state":snapshot.l_state.values.len(),
            "prev_context":snapshot.prev_context.len(),
            "target_context":snapshot.target_context.len(),
            "fast_vals":snapshot.fast_vals.len(),
            "rosa_tokens":snapshot.rosa.tokens.len(),
            "layout":snapshot.h_state.layout,
        }
    });
    if let Some(path) = q["stateOut"].as_str() {
        let target = Path::new(path);
        ensure!(
            target.is_absolute() && !target.exists(),
            "Use a new absolute state file"
        );
        fs::write(target, &encoded)?;
        inference["stateOut"] = json!(target.to_string_lossy());
    }
    Ok(inference)
}

/// Read optional chat metadata from a package folder. A missing
/// `tokenizer_config.json` is normal for base completion models.
fn chat_metadata(dir: &Path) -> Result<(ChatMetadata, Option<String>)> {
    let path = dir.join("tokenizer_config.json");
    match path.symlink_metadata() {
        Ok(meta) => {
            ensure!(
                meta.is_file() && meta.len() > 0 && meta.len() <= 1 << 20,
                "Invalid tokenizer_config.json"
            );
            let bytes = fs::read(&path)?;
            let digest = hash(&bytes);
            let parsed = parse_tokenizer_config(&bytes).map_err(|e| anyhow!("{e}"))?;
            Ok((parsed, Some(digest)))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parsed = parse_tokenizer_config(b"{}").map_err(|e| anyhow!("{e}"))?;
            Ok((parsed, None))
        }
        Err(error) => Err(error.into()),
    }
}

fn parse_chat_messages(value: &Value) -> Result<Vec<ChatMessage>> {
    let rows = value.as_array().context("messages must be an array")?;
    ensure!(
        !rows.is_empty() && rows.len() <= 512,
        "Conversation must contain 1 to 512 messages"
    );
    let mut messages = Vec::with_capacity(rows.len());
    for row in rows {
        let role = row["role"].as_str().context("Each message needs a role")?;
        let content = row["content"].as_str().context("Each message needs content")?;
        messages.push(ChatMessage {
            role: role.to_owned(),
            content: content.to_owned(),
        });
    }
    Ok(messages)
}

fn render_messages(work: &Path, messages: &Value, add_generation_prompt: bool) -> Result<String> {
    let (meta, _) = chat_metadata(work)?;
    let source = meta
        .template
        .as_deref()
        .context("This model package has no supported chat template. Use raw completion mode.")?;
    let template = ChatTemplate::parse(source).map_err(|e| anyhow!("Chat template: {e}"))?;
    let messages = parse_chat_messages(messages)?;
    let rendered = template
        .render(&messages, add_generation_prompt, &meta.tokens)
        .map_err(|e| anyhow!("Chat template: {e}"))?;
    ensure!(
        !rendered.trim().is_empty() && rendered.len() <= 4 << 20,
        "Rendered chat prompt is empty or exceeds 4 MiB"
    );
    Ok(rendered)
}

/// Bounded debug check for the shared chat-template formatter. It uses the
/// exact private package validation and tokenizer admission as generation.
pub(super) fn render_chat(q: &Value) -> Result<Value> {
    let dir = Path::new(string(q, "model")?);
    let expected = string(q, "expectedPackage")?;
    let library = dir.parent().context("Missing model library")?;
    ensure!(
        dir.is_absolute() && dir.file_name().and_then(|n| n.to_str()) == Some(expected),
        "Model directory must match the selected package identity"
    );
    ensure!(
        library.file_name().and_then(|n| n.to_str()) == Some("models")
            && library.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some("files")
            && fs::symlink_metadata(library)?.is_dir()
            && fs::symlink_metadata(dir)?.is_dir(),
        "Expected regular directories under private files/models"
    );
    let admission = inspect_package(dir, true, true)?;
    let meta = admission.meta;
    let mut identity = format!(
        "{}-{}-{}",
        string(&meta, "weights")?,
        string(&meta, "config")?,
        string(&meta, "tokenizer")?
    );
    if let Some(template) = meta["tokenizerConfig"].as_str() {
        ensure!(template.len() >= 32, "Invalid chat metadata digest");
        identity.push('-');
        identity.push_str(&template[..32]);
    }
    ensure!(expected == identity, "Selected package integrity failure");
    let tokenizer = admission.tokenizer.context("Missing tokenizer")?;
    let rendered = render_messages(dir, &q["messages"], q["addGenerationPrompt"] != false)?;
    let encoding = tokenizer
        .encode(rendered.as_str(), false)
        .map_err(|e| anyhow!("{e}"))?;
    let ids = encoding.get_ids().to_vec();
    ensure!(!ids.is_empty(), "Rendered prompt has no tokens");
    Ok(json!({"package":meta,"rendered":rendered,"ids":ids,"promptTokens":ids.len()}))
}

/// Studio generation capacity. The model context window is the only static
/// ceiling; device memory admission below decides whether a request can run.
/// The lab route is not affected and keeps its original 64-token total and
/// 32-token generation bounds.
fn studio_generation_limit(work: &Path) -> Result<usize> {
    let config = Config::from_hf_config(work.join("config.json"))?;
    ensure!(
        (2..=1_048_576).contains(&config.max_position_embeddings),
        "Model context is outside Studio limits"
    );
    Ok(config.max_position_embeddings)
}

/// Studio generation graph capacity. The sealed graph preallocates layer tape
/// for its full fixed sequence capacity, so sizing it to the exact prompt plus
/// output length rebuilds graph state for every different prompt. Round the
/// request up to a 64-token resident bucket so consecutive Studio prompts can
/// share one compatible graph. The bucket is used only when the shared working
/// set estimate fits the same admission budget; otherwise the exact size is
/// kept. Laboratory and qualification requests are unaffected.
fn studio_resident_capacity(
    work: &Path,
    meta: &Value,
    q: &Value,
    d: &VulkanDevice,
    batch: usize,
    needed: usize,
    streamed: bool,
) -> usize {
    let Ok(config) = Config::from_hf_config(work.join("config.json")) else {
        return needed;
    };
    let context = config.max_position_embeddings;
    if context < 64 || needed == 0 {
        return needed;
    }
    let Some(host) = q["availableBytes"].as_u64() else {
        return needed;
    };
    let Ok(weights) = model_fp32_weight_bytes(meta) else {
        return needed;
    };
    let Some(vocab) = meta["vocab"].as_u64() else {
        return needed;
    };
    let budget = d
        .memory_budget()
        .ok()
        .filter(|b| b.budget_extension_supported)
        .map_or(host, |b| host.min(b.device_local_available_bytes));
    let mut bucket = needed
        .checked_add(63)
        .map(|value| value / 64 * 64)
        .unwrap_or(context)
        .min(context);
    if bucket < needed {
        bucket = needed;
    }
    if bucket <= needed {
        return needed;
    }
    let estimate = crate::estimate::working_set_bytes(
        vocab as usize,
        config.hidden_size,
        config.num_layers,
        config.num_heads,
        config.num_key_value_heads,
        config.head_dim,
        weights as u128,
        bucket,
        batch,
        streamed,
        crate::estimate::Mode::Inference,
    );
    if estimate <= budget {
        bucket
    } else {
        needed
    }
}
fn studio_bounded(v: &Value, key: &str, max: usize, what: &str) -> Result<usize> {
    let n = v[key].as_u64().with_context(|| format!("Missing {key}"))?;
    ensure!(n > 0 && n <= max as u64, "{what} must be in 1..={max}");
    Ok(n as usize)
}

fn fresh(q: &Value) -> Result<PathBuf> {
    let path = PathBuf::from(string(q, "output")?);
    ensure!(
        !path.exists() && path.extension().is_none() && path.is_absolute(),
        "Use a new private checkpoint directory"
    );
    Ok(path)
}
fn optimizer(q: &Value) -> Result<AdamWHyperParams> {
    let lr = q["lr"].as_f64().context("Learning rate required")? as f32;
    ensure!(lr > 0. && lr <= 0.01, "Learning rate out of bounds");
    Ok(AdamWHyperParams {
        lr,
        ..Default::default()
    })
}
fn phi_cpu_adamw_policy(q: &Value) -> Result<CpuAdamWHyperParams> {
    let lr = q["lr"].as_f64().context("Learning rate required")?;
    phi_cpu_adamw_hyperparams(lr)
}
fn coherent(q: &Value, d: &VulkanDevice, dir: &Path, ids: &[u32]) -> Result<Value> {
    let c = ModelConfig::from_model_dir(dir)?;
    let mut g = HierarchosTrainingGraph::from_model_package_with_token_frontend(
        d.clone(),
        dir,
        1,
        c.max_h_steps,
        c.max_l_steps,
        1,
        1,
    )?;
    if dir.join("training_state.json").exists() {
        g.load_training_checkpoint_package_state(dir)?;
    }
    let seq = ids.len() - 1;
    let zeros = vec![0.; c.context_dim];
    // The shared graph shifts labels internally. Include the extra lookahead column.
    let labels: Vec<_> = ids.iter().map(|&x| x as i64).collect();
    let input = HierarchosRawTokenLabeledSequenceInput {
        tokens: seq,
        input_ids: &ids[..seq],
        labels: &labels,
        attention_mask: None,
        loss_weights: None,
        initial_previous_context: &zeros,
        initial_target_context: &zeros,
        global_pos_offset: 0,
        reset_rosa_at_start: true,
        pytorch_tbptt_chunk_size: None,
    };
    let objective: HierarchosLabeledSequenceObjective = HierarchosLabeledSequenceObjective {
        z_loss_weight: 0.,
        ponder_loss_weight: 0.,
        commitment_loss_weight: 0.,
        max_ce_loss_for_backward: 100.,
        max_ponder_cost_for_backward: 100.,
        max_commitment_cost_for_backward: 100.,
    };
    let dest = fresh(q)?;
    let count = bounded(q, "microbatches", 4)?;
    let mut losses = vec![];
    for i in 0..count {
        cancelled()?;
        let mode = match (i, count) {
            (_, 1) => HierarchosTokenTapeUpdateMode::Step,
            (0, _) => HierarchosTokenTapeUpdateMode::BeginAccumulation,
            (i, n) if i + 1 == n => HierarchosTokenTapeUpdateMode::FinishAccumulation,
            _ => HierarchosTokenTapeUpdateMode::Accumulate,
        };
        let mut tape = g.create_zero_token_tape(1, seq)?;
        let r = g.train_raw_token_labeled_sequence_with_update_mode(
            &mut tape,
            &input,
            objective,
            optimizer(q)?,
            mode,
        )?;
        losses.push(words(&r.losses)?);
        report(json!({"losses":r.losses,"microbatch":i+1,"step":usize::from(i+1==count)}));
        cancelled()?;
    }
    let stage = dest.with_extension("partial");
    ensure!(!stage.exists(), "Checkpoint staging path already exists");
    g.synchronize_ltm_alignment_controller_metadata()?;
    g.export_training_checkpoint_package(dir, &stage)?;
    fs::rename(stage, dest)?;
    Ok(json!({"loss_bits":losses,"microbatches":count,"sameSequence":true}))
}
