//! Authoritative training-session identity, compatibility decisions and the
//! durable checkpoint publication boundary.
//!
//! The resident training session owner reuses one graph across compatible
//! sequential jobs. These rules are pure and host-testable so every reuse
//! level fails closed on its own:
//!
//! * [`graph_compatible`] authorizes only reuse of compiled graph resources.
//! * [`training_state_compatible`] authorizes reuse of the attached adapter
//!   and optimizer state for the requested job.
//! * [`durable_continuation_compatible`] authorizes skipping authoritative
//!   checkpoint restoration only when the retained in-memory state was
//!   published as the exact on-disk checkpoint requested now.
//! * [`workspace_compatible`] authorizes reuse of retained scratch resources.
//!
//! A matching graph key never authorizes state reuse, and a matching state key
//! never authorizes skipping restoration of an externally mutable checkpoint.
//! [`PublicationTracker`] enforces the durable publication boundary so a
//! checkpoint is advertised as committed only after publication is verified.

use crate::{AdamWHyperParams, VulkanDevice, VulkanTransformerConfig, VulkanTransformerLoraConfig};
use anyhow::{anyhow, bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Marker file carried by a staged checkpoint between rename and verified
/// commit. `publish_checkpoint` writes it before the rename and clears it
/// only after the published content is verified and committed. Discovery and
/// restore reject any directory that still carries it, so an unverified or
/// failed publication is never restorable even when filesystem cleanup fails.
pub const PUBLICATION_PENDING_FILE: &str = ".hierarchos-publication-pending";

/// Hidden prefix used to quarantine a failed checkpoint publication whose
/// pending marker could not be restored and whose rollback/removal failed.
/// Discovery ignores hidden entries; direct restore also rejects any path with
/// this prefix.
pub const FAILED_PUBLICATION_PREFIX: &str = ".failed-publication-";

fn failed_publication_poison() -> &'static Mutex<BTreeSet<PathBuf>> {
    static POISON: OnceLock<Mutex<BTreeSet<PathBuf>>> = OnceLock::new();
    POISON.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn normalized_publication_path(directory: &Path) -> PathBuf {
    // Prefer the canonical directory when it exists. After the directory has
    // been removed, canonicalize its parent and append the exact file name so
    // the key is identical before and after removal (a canonicalized directory
    // on Windows carries a `\\?\` prefix that a raw fallback path does not).
    if let Ok(canonical) = fs::canonicalize(directory) {
        return canonical;
    }
    if let (Some(parent), Some(name)) = (directory.parent(), directory.file_name()) {
        if !parent.as_os_str().is_empty() {
            if let Ok(canonical_parent) = fs::canonicalize(parent) {
                return canonical_parent.join(name);
            }
        }
    }
    directory.to_path_buf()
}

/// Durable guard file written beside a destination whose failed publication
/// could not be quarantined even though marker restoration, rollback and
/// removal all failed. It lets direct restore reject the markerless directory
/// after a process restart. A new publication to the same destination clears
/// the guard before it starts.
pub fn failed_publication_guard_path(destination: &Path) -> PathBuf {
    let name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("checkpoint");
    destination.with_file_name(format!("{FAILED_PUBLICATION_PREFIX}{name}.guard"))
}

/// Record in-process that a directory is a failed publication that could not
/// be removed, moved or marked. Direct restore in this process rejects it even
/// when no filesystem mutation succeeds.
pub fn poison_failed_publication(directory: &Path) {
    let mut guard = failed_publication_poison()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    guard.insert(normalized_publication_path(directory));
}

/// Remove the in-process failed-publication record for a directory.
pub fn clear_failed_publication_poison(directory: &Path) {
    let mut guard = failed_publication_poison()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    guard.remove(&normalized_publication_path(directory));
    guard.remove(directory);
}

/// Clear both the in-process failed-publication record and any durable guard
/// file for a destination. Called when a directory is confirmed gone and at
/// the start and verified end of a new publication to the same path.
pub fn clear_failed_publication_record(directory: &Path) {
    clear_failed_publication_poison(directory);
    let _ = fs::remove_file(failed_publication_guard_path(directory));
}

fn ensure_publication_not_quarantined(directory: &Path) -> Result<()> {
    if directory
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with(FAILED_PUBLICATION_PREFIX))
    {
        bail!("Checkpoint directory is a quarantined failed publication");
    }
    let normalized = normalized_publication_path(directory);
    let poisoned = failed_publication_poison()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .contains(&normalized);
    if poisoned {
        bail!(
            "Checkpoint publication failed and could not be cleaned up: failed publication directory"
        );
    }
    match fs::symlink_metadata(failed_publication_guard_path(directory)) {
        Ok(_) => bail!(
            "Checkpoint publication failed and left a durable failed-publication guard"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(anyhow!("Inspecting failed-publication guard: {error}")),
    }
}

/// Authoritative pending-publication marker admission gate shared by every
/// checkpoint discovery, restore, import, verification and export path.
///
/// * Quarantine prefix, poisoned destination or durable failed-publication
///   guard present: reject (failed publication that could not be cleaned up).
/// * Marker present (file, directory, symlink or any other entry): reject.
/// * Marker definitely absent (`NotFound`): continue applicable validation.
/// * Any other stat error: fail closed with the error context.
///
pub fn ensure_publication_committed(directory: &Path) -> Result<()> {
    ensure_publication_not_quarantined(directory)?;
    ensure_publication_committed_with(directory, |marker| fs::symlink_metadata(marker))
}

fn ensure_publication_committed_with(
    directory: &Path,
    stat: impl FnOnce(&Path) -> std::io::Result<std::fs::Metadata>,
) -> Result<()> {
    match stat(&directory.join(PUBLICATION_PENDING_FILE)) {
        Ok(_) => bail!("Checkpoint publication is not committed: unverified artifact"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(anyhow!(
            "Inspecting checkpoint publication marker: {error}"
        )),
    }
}

/// Hardware and driver identity that scopes one reusable training graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
}

impl DeviceIdentity {
    pub fn from_device(device: &VulkanDevice) -> Self {
        Self {
            name: device.name().to_owned(),
            vendor_id: device.vendor_id(),
            device_id: device.device_id(),
            driver_version: device.driver_version(),
        }
    }
}

/// Authoritative inputs for one training job's session identity.
///
/// `base_signature` is the verified package identity produced by
/// `shared/adapter_identity.rs` from the immutable package content digests;
/// path equality is never an identity. The graph key covers everything that
/// determines compiled resources and base weight content. The state key adds
/// everything that determines adapter and optimizer state for the job.
pub struct SessionIdentity<'a> {
    pub base_signature: &'a str,
    pub config: &'a VulkanTransformerConfig,
    pub device: &'a DeviceIdentity,
    pub layout_policy: &'a str,
    /// Label of the graph's resolved typed attention-forward policy. A
    /// diagnostic route must never reuse a resident graph built under another
    /// policy, so this enters the graph key.
    pub attention_forward_policy: &'a str,
    pub streamed: bool,
    pub vector_math: bool,
    pub batch: usize,
    pub seq: usize,
    pub source_seq: Option<usize>,
    pub objective: &'a str,
    pub dataset_digest: &'a str,
    pub dataset_records: u64,
    pub field: &'a str,
    pub lora: Option<&'a VulkanTransformerLoraConfig>,
    pub hyper: AdamWHyperParams,
    /// Deterministic training-mode state that can change numerical results
    /// without changing compiled graph resources. Dropout uses the fixed
    /// Philox seed, gradient accumulation and a loss scaler are excluded from
    /// resident continuation, and the precision policy is explicit. These
    /// values still enter the state key so a mode change can never silently
    /// continue state computed under another mode.
    pub dropout_seed: u32,
    pub gradient_accumulation: u32,
    pub loss_scaler: bool,
    pub precision: &'a str,
}

/// Length-prefixed digest helper: field boundaries are unambiguous.
struct FieldHasher(Sha256);

impl FieldHasher {
    fn new(tag: &[u8]) -> Self {
        let mut digest = Sha256::new();
        digest.update((tag.len() as u64).to_le_bytes());
        digest.update(tag);
        Self(digest)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.0.update((bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
    }

    fn u64(&mut self, value: u64) {
        self.0.update(value.to_le_bytes());
    }

    fn finish(self) -> String {
        format!("{:x}", self.0.finalize())
    }
}

fn hyper_bytes(hyper: AdamWHyperParams) -> [u8; 20] {
    let mut out = [0u8; 20];
    for (index, value) in [
        hyper.lr,
        hyper.beta1,
        hyper.beta2,
        hyper.eps,
        hyper.weight_decay,
    ]
    .into_iter()
    .enumerate()
    {
        out[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    out
}

/// Graph and state identity digests for one training job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionKeys {
    /// Compiled graph resources, device, precision policy, geometry, base
    /// package content and objective. Reusing a graph requires equality.
    pub graph: String,
    /// Graph key plus dataset identity and position semantics, adapter
    /// configuration and optimizer hyperparameters. Reusing adapter/optimizer
    /// state requires equality and independent proof of the committed
    /// checkpoint.
    pub state: String,
}

impl SessionKeys {
    pub fn compute(identity: &SessionIdentity<'_>) -> Result<Self> {
        ensure!(
            !identity.base_signature.is_empty(),
            "Training session identity requires a verified base package signature"
        );
        ensure!(
            !identity.dataset_digest.is_empty(),
            "Training session identity requires a dataset digest"
        );
        ensure!(
            !identity.field.is_empty() && !identity.objective.is_empty(),
            "Training session identity requires the selected field and objective"
        );
        ensure!(
            identity.batch > 0 && identity.seq > 0,
            "Training session identity requires positive batch and sequence geometry"
        );
        ensure!(
            identity.gradient_accumulation > 0,
            "Training session identity requires positive gradient accumulation"
        );
        ensure!(
            !identity.precision.is_empty(),
            "Training session identity requires an explicit numerical precision policy"
        );
        let config = serde_json::to_vec(identity.config)
            .context("Serializing model config for session identity")?;
        let mut graph = FieldHasher::new(b"hierarchos-training-session-graph-v1");
        graph.bytes(identity.base_signature.as_bytes());
        graph.bytes(&config);
        graph.bytes(identity.device.name.as_bytes());
        graph.u64(identity.device.vendor_id as u64);
        graph.u64(identity.device.device_id as u64);
        graph.u64(identity.device.driver_version as u64);
        graph.bytes(identity.layout_policy.as_bytes());
        ensure!(
            !identity.attention_forward_policy.is_empty(),
            "Training session identity requires an explicit attention-forward policy"
        );
        graph.bytes(identity.attention_forward_policy.as_bytes());
        graph.u64(u64::from(identity.streamed));
        graph.u64(u64::from(identity.vector_math));
        graph.u64(identity.batch as u64);
        graph.u64(identity.seq as u64);
        match identity.source_seq {
            Some(value) => {
                graph.u64(1);
                graph.u64(value as u64);
            }
            None => graph.u64(0),
        }
        graph.bytes(identity.objective.as_bytes());
        let graph = graph.finish();

        // Version 2 adds the deterministic training-mode state. Job identity
        // is intentionally not a key field: it names a request, not math. The
        // completed optimizer step and dataset position are bound separately
        // through the committed checkpoint and dataset digest/records/field.
        let mut state = FieldHasher::new(b"hierarchos-training-session-state-v2");
        state.bytes(graph.as_bytes());
        state.bytes(identity.dataset_digest.as_bytes());
        state.u64(identity.dataset_records);
        state.bytes(identity.field.as_bytes());
        state.bytes(identity.objective.as_bytes());
        match identity.lora {
            Some(lora) => {
                state.u64(1);
                let bytes = serde_json::to_vec(lora)
                    .context("Serializing adapter config for session identity")?;
                state.bytes(&bytes);
            }
            None => state.u64(0),
        }
        state.bytes(&hyper_bytes(identity.hyper));
        state.u64(identity.gradient_accumulation as u64);
        state.u64(u64::from(identity.loss_scaler));
        state.u64(identity.dropout_seed as u64);
        state.bytes(identity.precision.as_bytes());
        state.u64(identity.batch as u64);
        state.u64(identity.seq as u64);
        match identity.source_seq {
            Some(value) => {
                state.u64(1);
                state.u64(value as u64);
            }
            None => state.u64(0),
        }
        Ok(Self {
            graph,
            state: state.finish(),
        })
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Independent decision: may the retained graph and its allocations be reused?
pub fn graph_compatible(retained_graph_key: Option<&str>, requested_graph_key: &str) -> bool {
    !requested_graph_key.is_empty() && retained_graph_key == Some(requested_graph_key)
}

/// Independent decision: does the retained adapter and optimizer state
/// correspond to the requested job configuration?
pub fn training_state_compatible(retained_state_key: Option<&str>, requested_state_key: &str) -> bool {
    !requested_state_key.is_empty() && retained_state_key == Some(requested_state_key)
}

/// Independent decision: can retained scratch resources be reused with the
/// correct shape/usage/device semantics? The graph key binds device, shape
/// and precision policy; the explicit device check keeps the answer separate
/// from graph retention.
pub fn workspace_compatible(
    retained_graph_key: Option<&str>,
    requested_graph_key: &str,
    same_device: bool,
) -> bool {
    same_device && graph_compatible(retained_graph_key, requested_graph_key)
}

/// A checkpoint whose publication completed and whose content identity was
/// verified after publication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommittedCheckpoint {
    /// Digest of every published file (LoRA checkpoints) or the verified
    /// manifest binding every shard (full checkpoints).
    pub content_identity: String,
    /// True only when `content_identity` covers the complete checkpoint
    /// content. Exact in-memory continuation requires this.
    pub complete_content: bool,
    pub step: u32,
    pub state_key: String,
    /// Base mutation epoch of the graph that published this checkpoint. A
    /// checkpoint published before a base mutation can never authorize exact
    /// in-memory continuation of the mutated graph.
    pub base_mutation_epoch: u64,
}

/// The durable checkpoint a job asks to continue from, identified by content
/// read from disk at admission time, never by its path.
#[derive(Clone, Copy, Debug)]
pub struct ContinuationRequest<'a> {
    pub checkpoint_identity: &'a str,
    pub state_key: &'a str,
    pub step: u32,
}

/// Independent decision: does the retained in-memory state correspond
/// exactly to the requested committed checkpoint on disk? Fails closed when
/// the session is dirty, a step differs, the job state differs, the content
/// identity differs, or the committed checkpoint did not cover complete
/// content.
pub fn durable_continuation_compatible(
    committed: Option<&CommittedCheckpoint>,
    session_state_key: Option<&str>,
    session_step: u32,
    session_base_mutation_epoch: u64,
    session_dirty: bool,
    request: &ContinuationRequest<'_>,
) -> bool {
    let Some(committed) = committed else {
        return false;
    };
    !session_dirty
        && committed.complete_content
        && is_sha256_hex(&committed.content_identity)
        && committed.content_identity == request.checkpoint_identity
        && committed.state_key == request.state_key
        && training_state_compatible(session_state_key, request.state_key)
        && committed.step == session_step
        && session_step == request.step
        && committed.base_mutation_epoch == session_base_mutation_epoch
}

/// Explicit durable checkpoint publication boundary.
///
/// 1. Valid committed continuation state.
/// 2. Optimizer step in progress.
/// 3. Optimizer step completed.
/// 4. Checkpoint serialization in progress.
/// 5. Checkpoint publication verified.
/// 6. New committed continuation state.
///
/// A failure at any step is terminal for this session state: the previous
/// checkpoint stays on disk, but the in-memory continuation must not be
/// reused until a new authoritative restore succeeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationState {
    Committed,
    Stepping,
    StepCompleted,
    Serializing,
    Published,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicationTracker {
    state: PublicationState,
}

impl Default for PublicationTracker {
    fn default() -> Self {
        Self::committed()
    }
}

impl PublicationTracker {
    pub fn committed() -> Self {
        Self {
            state: PublicationState::Committed,
        }
    }

    pub fn state(&self) -> PublicationState {
        self.state
    }

    pub fn is_committed(&self) -> bool {
        self.state == PublicationState::Committed
    }

    pub fn begin_step(&mut self) -> Result<()> {
        match self.state {
            PublicationState::Committed | PublicationState::StepCompleted => {
                self.state = PublicationState::Stepping;
                Ok(())
            }
            other => bail!("optimizer step is not allowed while publication state is {other:?}"),
        }
    }

    pub fn finish_step(&mut self) -> Result<()> {
        ensure!(
            self.state == PublicationState::Stepping,
            "optimizer step completion requires an in-progress step"
        );
        self.state = PublicationState::StepCompleted;
        Ok(())
    }

    pub fn begin_serialization(&mut self) -> Result<()> {
        match self.state {
            PublicationState::StepCompleted | PublicationState::Committed => {
                self.state = PublicationState::Serializing;
                Ok(())
            }
            other => bail!("checkpoint serialization is not allowed while publication state is {other:?}"),
        }
    }

    pub fn verify_publication(&mut self) -> Result<()> {
        ensure!(
            self.state == PublicationState::Serializing,
            "checkpoint publication verification requires serialization in progress"
        );
        self.state = PublicationState::Published;
        Ok(())
    }

    pub fn commit(&mut self) -> Result<()> {
        ensure!(
            self.state == PublicationState::Published,
            "a checkpoint cannot become committed before publication is verified"
        );
        self.state = PublicationState::Committed;
        Ok(())
    }

    /// Terminal failure: the session must be discarded or re-restored.
    pub fn fail(&mut self) -> PublicationState {
        self.state = PublicationState::Failed;
        self.state
    }
}

fn relative_name(root: &Path, path: &Path) -> Result<String> {
    let relative = path
        .strip_prefix(root)
        .context("Checkpoint entry escaped its root directory")?;
    let mut parts = Vec::new();
    for component in relative.components() {
        match component {
            Component::Normal(part) => parts.push(
                part.to_str()
                    .context("Checkpoint entry name is not valid UTF-8")?
                    .to_owned(),
            ),
            _ => bail!("Checkpoint entry has an unsupported path component"),
        }
    }
    ensure!(!parts.is_empty(), "Checkpoint entry has an empty relative path");
    Ok(parts.join("/"))
}

fn collect_checkpoint_files(root: &Path, directory: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries = fs::read_dir(directory)
        .with_context(|| format!("Reading checkpoint directory {}", directory.display()))?
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)?;
        let kind = metadata.file_type();
        if kind.is_symlink() {
            bail!(
                "Checkpoint entry {} is a symbolic link",
                path.display()
            );
        }
        if kind.is_dir() {
            collect_checkpoint_files(root, &path, files)?;
        } else if kind.is_file() {
            files.push(path);
        } else {
            bail!(
                "Checkpoint entry {} is not a regular file or directory",
                path.display()
            );
        }
    }
    Ok(())
}

/// Content identity of a complete checkpoint directory: every regular file is
/// hashed, including its relative name and length, in sorted order. Symlinks
/// and special files fail closed. A checkpoint replaced at the same path with
/// any changed, added or removed byte gets a different identity. The
/// pending-publication marker is publication metadata, not checkpoint content,
/// and is excluded so the committed identity does not depend on whether the
/// marker is still present during post-rename verification.
pub fn checkpoint_content_identity(directory: &Path) -> Result<String> {
    let metadata = fs::symlink_metadata(directory)
        .with_context(|| format!("Missing checkpoint directory {}", directory.display()))?;
    ensure!(
        metadata.file_type().is_dir() && !metadata.file_type().is_symlink(),
        "Checkpoint path is not a regular directory"
    );
    let mut files = Vec::new();
    collect_checkpoint_files(directory, directory, &mut files)?;
    ensure!(!files.is_empty(), "Checkpoint directory is empty");
    let mut names = files
        .iter()
        .map(|path| relative_name(directory, path))
        .collect::<Result<Vec<_>>>()?;
    let mut ordered = names
        .drain(..)
        .zip(files)
        .collect::<Vec<(String, PathBuf)>>();
    ordered.retain(|(name, _)| name != PUBLICATION_PENDING_FILE);
    ensure!(
        !ordered.is_empty(),
        "Checkpoint directory has no content files"
    );
    ordered.sort_by(|a, b| a.0.cmp(&b.0));
    let mut digest = FieldHasher::new(b"hierarchos-training-checkpoint-content-v1");
    let mut buffer = vec![0u8; 64 * 1024];
    for (name, path) in ordered {
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(
            metadata.file_type().is_file(),
            "Checkpoint entry changed type during identification"
        );
        let mut file = File::open(&path)
            .with_context(|| format!("Opening checkpoint entry {}", path.display()))?;
        let mut file_digest = Sha256::new();
        loop {
            let read = file.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            file_digest.update(&buffer[..read]);
        }
        digest.bytes(name.as_bytes());
        digest.u64(metadata.len());
        digest.bytes(file_digest.finalize().as_slice());
    }
    Ok(digest.finish())
}

/// Manifest-bound identity for a full-training checkpoint. This is a complete
/// identity of the manifest and declared shard names, sizes and hashes, but it
/// does not re-read every shard payload; callers therefore mark
/// `complete_content = false` and never use it to skip restoration.
pub fn full_checkpoint_manifest_identity(directory: &Path) -> Result<String> {
    const MANIFEST: &str = "hierarchos_full_training.json";
    let manifest_path = directory.join(MANIFEST);
    let bytes = fs::read(&manifest_path)
        .with_context(|| format!("Missing full checkpoint manifest {}", manifest_path.display()))?;
    let manifest: serde_json::Value =
        serde_json::from_slice(&bytes).context("Invalid full checkpoint manifest")?;
    let shards = manifest
        .get("shards")
        .and_then(serde_json::Value::as_array)
        .context("Full checkpoint manifest has no shard inventory")?;
    ensure!(!shards.is_empty(), "Full checkpoint manifest has no shards");
    let mut digest = FieldHasher::new(b"hierarchos-full-checkpoint-manifest-v1");
    digest.bytes(&bytes);
    for shard in shards {
        let file = shard
            .get("file")
            .and_then(serde_json::Value::as_str)
            .context("Full checkpoint shard has no file name")?;
        ensure!(
            !file.is_empty()
                && file != "."
                && file != ".."
                && !file.contains('/')
                && !file.contains('\\'),
            "Full checkpoint shard file name is invalid"
        );
        let metadata = fs::symlink_metadata(directory.join(file))
            .with_context(|| format!("Missing full checkpoint shard {file}"))?;
        ensure!(
            metadata.file_type().is_file(),
            "Full checkpoint shard {file} is not a regular file"
        );
        let declared_bytes = shard
            .get("bytes")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(metadata.len());
        let declared_sha = shard
            .get("sha256")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        digest.bytes(file.as_bytes());
        digest.u64(metadata.len());
        digest.u64(declared_bytes);
        digest.bytes(declared_sha.as_bytes());
    }
    Ok(digest.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(label: &str) -> Scratch {
        let path = std::env::temp_dir().join(format!(
            "hierarchos-session-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }

    fn config() -> VulkanTransformerConfig {
        VulkanTransformerConfig::from_hf_value(&json!({
            "model_type": "gpt2", "vocab_size": 32, "n_positions": 8,
            "n_embd": 16, "n_layer": 2, "n_head": 2, "n_inner": 32,
            "activation_function": "gelu_new", "layer_norm_epsilon": 1.0e-5,
            "tie_word_embeddings": true
        }))
        .unwrap()
    }

    fn lora() -> VulkanTransformerLoraConfig {
        VulkanTransformerLoraConfig::gpt2(2, 4, vec!["c_attn".to_owned()]).unwrap()
    }

    struct Inputs {
        config: VulkanTransformerConfig,
        lora: VulkanTransformerLoraConfig,
        device: DeviceIdentity,
        hyper: AdamWHyperParams,
        objective: String,
        field: String,
        signature: String,
        dataset: String,
        batch: usize,
        seq: usize,
        records: u64,
        source_seq: Option<usize>,
        layout: String,
        attention_forward_policy: String,
        streamed: bool,
        vector_math: bool,
        use_lora: bool,
        dropout_seed: u32,
        gradient_accumulation: u32,
        loss_scaler: bool,
        precision: String,
    }

    impl Inputs {
        fn new() -> Self {
            Self {
                config: config(),
                lora: lora(),
                device: DeviceIdentity {
                    name: "Test Adapter".into(),
                    vendor_id: 0x1002,
                    device_id: 0x1234,
                    driver_version: 1,
                },
                hyper: AdamWHyperParams::default(),
                objective: "causal_lm".into(),
                field: "text".into(),
                signature: "{\"weights\":\"a\"}".into(),
                dataset: "dataset-digest".into(),
                batch: 1,
                seq: 8,
                records: 64,
                source_seq: None,
                layout: "studio-fp32".into(),
                attention_forward_policy: "automatic".into(),
                streamed: false,
                vector_math: false,
                use_lora: true,
                dropout_seed: 0x4849_4552,
                gradient_accumulation: 1,
                loss_scaler: false,
                precision: "fp32".into(),
            }
        }

        fn keys(&self) -> SessionKeys {
            let identity = SessionIdentity {
                base_signature: &self.signature,
                config: &self.config,
                device: &self.device,
                layout_policy: &self.layout,
                attention_forward_policy: &self.attention_forward_policy,
                streamed: self.streamed,
                vector_math: self.vector_math,
                batch: self.batch,
                seq: self.seq,
                source_seq: self.source_seq,
                objective: &self.objective,
                dataset_digest: &self.dataset,
                dataset_records: self.records,
                field: &self.field,
                lora: self.use_lora.then_some(&self.lora),
                hyper: self.hyper,
                dropout_seed: self.dropout_seed,
                gradient_accumulation: self.gradient_accumulation,
                loss_scaler: self.loss_scaler,
                precision: &self.precision,
            };
            SessionKeys::compute(&identity).unwrap()
        }
    }

    fn adjust(change: impl FnOnce(&mut Inputs)) -> SessionKeys {
        let mut inputs = Inputs::new();
        change(&mut inputs);
        inputs.keys()
    }

    fn baseline() -> SessionKeys {
        Inputs::new().keys()
    }

    #[test]
    fn graph_key_ignores_job_state_components_and_state_key_tracks_them() {
        let base = baseline();
        // Job-only changes must preserve graph compatibility but change the
        // state key: dataset, field, records, adapter config, optimizer hyper.
        let dataset = adjust(|i| i.dataset = "other-dataset".into());
        assert_eq!(dataset.graph, base.graph);
        assert_ne!(dataset.state, base.state);
        let field = adjust(|i| i.field = "body".into());
        assert_eq!(field.graph, base.graph);
        assert_ne!(field.state, base.state);
        let records = adjust(|i| i.records = 65);
        assert_eq!(records.graph, base.graph);
        assert_ne!(records.state, base.state);
        let rank = adjust(|i| i.lora = VulkanTransformerLoraConfig::gpt2(4, 8, vec!["c_attn".to_owned()]).unwrap());
        assert_eq!(rank.graph, base.graph);
        assert_ne!(rank.state, base.state);
        let alpha = adjust(|i| i.lora = VulkanTransformerLoraConfig::gpt2(2, 8, vec!["c_attn".to_owned()]).unwrap());
        assert_eq!(alpha.graph, base.graph);
        assert_ne!(alpha.state, base.state);
        let targets = adjust(|i| i.lora = VulkanTransformerLoraConfig::gpt2(2, 4, vec!["c_proj".to_owned()]).unwrap());
        assert_eq!(targets.graph, base.graph);
        assert_ne!(targets.state, base.state);
        let dora = adjust(|i| i.lora.use_dora = true);
        assert_eq!(dora.graph, base.graph);
        assert_ne!(dora.state, base.state);
        let hyper = adjust(|i| i.hyper.lr = 0.002);
        assert_eq!(hyper.graph, base.graph);
        assert_ne!(hyper.state, base.state);
        let no_lora = adjust(|i| i.use_lora = false);
        assert_eq!(no_lora.graph, base.graph);
        assert_ne!(no_lora.state, base.state);
        // Deterministic training-mode state is part of the state key, never
        // the compiled graph key.
        let seed = adjust(|i| i.dropout_seed = 7);
        assert_eq!(seed.graph, base.graph);
        assert_ne!(seed.state, base.state);
        let accumulation = adjust(|i| i.gradient_accumulation = 4);
        assert_eq!(accumulation.graph, base.graph);
        assert_ne!(accumulation.state, base.state);
        let scaler = adjust(|i| i.loss_scaler = true);
        assert_eq!(scaler.graph, base.graph);
        assert_ne!(scaler.state, base.state);
        let precision = adjust(|i| i.precision = "tf32".into());
        assert_eq!(precision.graph, base.graph);
        assert_ne!(precision.state, base.state);
    }

    #[test]
    fn graph_key_tracks_every_graph_component() {
        let base = baseline();
        let cases: Vec<(&str, SessionKeys)> = vec![
            ("signature", adjust(|i| i.signature = "{\"weights\":\"b\"}".into())),
            ("batch", adjust(|i| i.batch = 2)),
            ("seq", adjust(|i| i.seq = 4)),
            ("streamed", adjust(|i| i.streamed = true)),
            ("vector_math", adjust(|i| i.vector_math = true)),
            ("layout", adjust(|i| i.layout = "other".into())),
            ("objective", adjust(|i| i.objective = "masked_lm".into())),
            ("source_seq", adjust(|i| i.source_seq = Some(4))),
            ("device name", adjust(|i| i.device.name = "Other".into())),
            ("device vendor", adjust(|i| i.device.vendor_id = 0x10de)),
            ("device id", adjust(|i| i.device.device_id = 0x99)),
            ("device driver", adjust(|i| i.device.driver_version = 2)),
            ("config", adjust(|i| i.config.max_position_embeddings += 1)),
        ];
        for (label, keys) in cases {
            assert_ne!(keys.graph, base.graph, "{label} must change the graph key");
            assert_ne!(keys.state, base.state, "{label} must change the state key");
        }
        // Every optimizer hyperparameter is part of the state identity.
        let cases: Vec<(&str, SessionKeys)> = vec![
            ("lr", adjust(|i| i.hyper.lr = 0.003)),
            ("beta1", adjust(|i| i.hyper.beta1 = 0.8)),
            ("beta2", adjust(|i| i.hyper.beta2 = 0.98)),
            ("eps", adjust(|i| i.hyper.eps = 1.0e-6)),
            ("weight_decay", adjust(|i| i.hyper.weight_decay = 0.07)),
        ];
        for (label, keys) in cases {
            assert_eq!(keys.graph, base.graph, "{label} must not rebuild the graph");
            assert_ne!(keys.state, base.state, "{label} must change the state key");
        }
    }

    #[test]
    fn compatibility_decisions_fail_closed_independently() {
        let a = baseline();
        let b = adjust(|i| i.dataset = "other".into());
        let graph_b = adjust(|i| i.batch = 2);
        assert!(graph_compatible(Some(&a.graph), &a.graph));
        assert!(!graph_compatible(None, &a.graph));
        assert!(!graph_compatible(Some(&graph_b.graph), &a.graph));
        assert!(!graph_compatible(Some(""), &a.graph));
        // Same graph does not authorize state reuse when the state differs.
        assert!(!training_state_compatible(Some(&b.state), &a.state));
        assert!(training_state_compatible(Some(&a.state), &a.state));
        let request = ContinuationRequest {
            checkpoint_identity: &"a".repeat(64),
            state_key: &a.state,
            step: 3,
        };
        let committed = CommittedCheckpoint {
            content_identity: "a".repeat(64),
            complete_content: true,
            step: 3,
            state_key: a.state.clone(),
            base_mutation_epoch: 0,
        };
        assert!(durable_continuation_compatible(
            Some(&committed),
            Some(&a.state),
            3,
            0,
            false,
            &request
        ));
        // A dirty session, different step, different state, incomplete content,
        // base mutation or different on-disk content identity all refuse the
        // fast path.
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(&a.state),
            3,
            0,
            true,
            &request
        ));
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(&a.state),
            4,
            0,
            false,
            &request
        ));
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(&a.state),
            3,
            1,
            false,
            &request
        ));
        let other_request = ContinuationRequest {
            checkpoint_identity: &"b".repeat(64),
            state_key: &a.state,
            step: 3,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(&a.state),
            3,
            0,
            false,
            &other_request
        ));
        let other_step = ContinuationRequest { step: 4, ..request };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(&a.state),
            3,
            0,
            false,
            &other_step
        ));
        let other_state = ContinuationRequest {
            state_key: &b.state,
            ..request
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(&a.state),
            3,
            0,
            false,
            &other_state
        ));
        let mut incomplete = committed.clone();
        incomplete.complete_content = false;
        assert!(!durable_continuation_compatible(
            Some(&incomplete),
            Some(&a.state),
            3,
            0,
            false,
            &request
        ));
        // A matching state key alone (without a committed checkpoint) never
        // authorizes skipping restoration.
        assert!(!durable_continuation_compatible(
            None,
            Some(&a.state),
            3,
            0,
            false,
            &request
        ));
        // Workspace compatibility requires the graph key and the same device.
        assert!(workspace_compatible(Some(&a.graph), &a.graph, true));
        assert!(!workspace_compatible(Some(&a.graph), &a.graph, false));
        assert!(!workspace_compatible(Some(&graph_b.graph), &a.graph, true));
    }

    #[test]
    fn publication_boundary_enforces_order_and_is_terminal_on_failure() {
        let mut tracker = PublicationTracker::committed();
        assert_eq!(tracker.state(), PublicationState::Committed);
        // Cannot commit before publication is verified.
        tracker.begin_serialization().unwrap();
        assert!(tracker.commit().is_err());
        assert!(tracker.verify_publication().is_ok());
        tracker.commit().unwrap();
        assert_eq!(tracker.state(), PublicationState::Committed);

        tracker.begin_step().unwrap();
        assert_eq!(tracker.state(), PublicationState::Stepping);
        assert!(tracker.begin_serialization().is_err());
        tracker.finish_step().unwrap();
        assert_eq!(tracker.state(), PublicationState::StepCompleted);
        tracker.begin_step().unwrap();
        tracker.finish_step().unwrap();
        tracker.begin_serialization().unwrap();
        assert_eq!(tracker.state(), PublicationState::Serializing);
        // A failed serialization can never reach Published/Committed.
        assert_eq!(tracker.fail(), PublicationState::Failed);
        assert!(tracker.finish_step().is_err());
        assert!(tracker.begin_serialization().is_err());
        assert!(tracker.verify_publication().is_err());
        assert!(tracker.commit().is_err());
        assert!(!tracker.is_committed());
    }

    #[test]
    fn checkpoint_content_identity_detects_replacement_at_same_path() {
        let dir = scratch("checkpoint");
        let first = dir.0.join("a.bin");
        fs::write(&first, b"first").unwrap();
        fs::write(dir.0.join("b.json"), b"{}").unwrap();
        let initial = checkpoint_content_identity(&dir.0).unwrap();
        assert!(is_sha256_hex(&initial));
        // Identical content at the same path gives the same identity.
        assert_eq!(checkpoint_content_identity(&dir.0).unwrap(), initial);
        // A single changed byte at the same path gives a different identity.
        fs::write(&first, b"secnd").unwrap();
        let replaced = checkpoint_content_identity(&dir.0).unwrap();
        assert_ne!(replaced, initial);
        // Restoring the old bytes restores the old identity; adding a file or
        // renaming a file changes it.
        fs::write(&first, b"first").unwrap();
        assert_eq!(checkpoint_content_identity(&dir.0).unwrap(), initial);
        fs::write(dir.0.join("extra"), b"x").unwrap();
        let extra = checkpoint_content_identity(&dir.0).unwrap();
        assert_ne!(extra, initial);
        fs::remove_file(dir.0.join("extra")).unwrap();
        fs::rename(dir.0.join("b.json"), dir.0.join("c.json")).unwrap();
        assert_ne!(checkpoint_content_identity(&dir.0).unwrap(), initial);
        // Missing and empty directories fail closed.
        assert!(checkpoint_content_identity(&dir.0.join("missing")).is_err());
        let empty = scratch("empty");
        assert!(checkpoint_content_identity(&empty.0).is_err());
        // A nested file is part of the identity.
        let nested = scratch("nested");
        fs::create_dir(nested.0.join("sub")).unwrap();
        fs::write(nested.0.join("sub").join("x"), b"1").unwrap();
        let with_nested = checkpoint_content_identity(&nested.0).unwrap();
        fs::write(nested.0.join("sub").join("x"), b"2").unwrap();
        assert_ne!(checkpoint_content_identity(&nested.0).unwrap(), with_nested);
    }

    #[test]
    fn same_path_replacement_corruption_and_step_change_reject_continuation() {
        // Two different valid checkpoints, and corrupt replacements, at the
        // same path all change the content identity or fail closed.
        let first = scratch("replace-a");
        fs::write(first.0.join("adapter_model.safetensors"), b"adapter-A").unwrap();
        fs::write(first.0.join("adapter_config.json"), br#"{"r":4}"#).unwrap();
        fs::write(first.0.join("hierarchos_adapter_optimizer.safetensors"), b"opt-A").unwrap();
        let identity_a = checkpoint_content_identity(&first.0).unwrap();
        let state = "state-key";
        let committed = CommittedCheckpoint {
            content_identity: identity_a.clone(),
            complete_content: true,
            step: 2,
            state_key: state.to_owned(),
            base_mutation_epoch: 0,
        };
        let request = ContinuationRequest {
            checkpoint_identity: &identity_a,
            state_key: state,
            step: 2,
        };
        assert!(durable_continuation_compatible(
            Some(&committed),
            Some(state),
            2,
            0,
            false,
            &request
        ));

        // Replace the checkpoint at the same path with a different valid
        // checkpoint (new adapter bytes, optimizer bytes and step).
        let replacement = scratch("replace-b");
        fs::write(replacement.0.join("adapter_model.safetensors"), b"adapter-B").unwrap();
        fs::write(replacement.0.join("adapter_config.json"), br#"{"r":4}"#).unwrap();
        fs::write(replacement.0.join("hierarchos_adapter_optimizer.safetensors"), b"opt-B").unwrap();
        fs::remove_dir_all(&first.0).unwrap();
        fs::create_dir(&first.0).unwrap();
        for entry in fs::read_dir(&replacement.0).unwrap() {
            let entry = entry.unwrap();
            fs::copy(entry.path(), first.0.join(entry.file_name())).unwrap();
        }
        let identity_b = checkpoint_content_identity(&first.0).unwrap();
        assert_ne!(identity_b, identity_a);
        let replaced_request = ContinuationRequest {
            checkpoint_identity: &identity_b,
            state_key: state,
            step: 2,
        };
        // Path equality never authorizes continuation: the retained committed
        // identity no longer matches the content now at that path.
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(state),
            2,
            0,
            false,
            &replaced_request
        ));
        // Corrupted replacement: removing a required shard changes the
        // identity, and an empty directory fails closed.
        fs::remove_file(first.0.join("adapter_model.safetensors")).unwrap();
        let identity_missing = checkpoint_content_identity(&first.0).unwrap();
        assert_ne!(identity_missing, identity_b);
        let missing_request = ContinuationRequest {
            checkpoint_identity: &identity_missing,
            state_key: state,
            step: 2,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(state),
            2,
            0,
            false,
            &missing_request
        ));
        // Changed optimizer step and changed dataset position (step) reject.
        let step_request = ContinuationRequest {
            checkpoint_identity: &identity_b,
            state_key: state,
            step: 3,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(state),
            2,
            0,
            false,
            &step_request
        ));
        // Changed dataset field / adapter config changes the state key.
        let other_state = adjust(|i| i.field = "other".into());
        let state_request = ContinuationRequest {
            checkpoint_identity: &identity_b,
            state_key: &other_state.state,
            step: 2,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(&other_state.state),
            2,
            0,
            false,
            &state_request
        ));
        // A full checkpoint with a missing shard fails closed through its
        // manifest inventory identity.
        let full = scratch("replace-full");
        fs::write(full.0.join("shard-000.safetensors"), b"0123456789").unwrap();
        let manifest = json!({
            "shards": [{"file": "shard-000.safetensors", "bytes": 10, "sha256": "f".repeat(64)}]
        });
        fs::write(
            full.0.join("hierarchos_full_training.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(full_checkpoint_manifest_identity(&full.0).is_ok());
        fs::remove_file(full.0.join("shard-000.safetensors")).unwrap();
        assert!(full_checkpoint_manifest_identity(&full.0).is_err());
    }

    #[test]
    fn full_checkpoint_manifest_identity_binds_shard_inventory() {
        let dir = scratch("full");
        fs::write(dir.0.join("shard-000.safetensors"), b"0123456789").unwrap();
        let manifest = json!({
            "shards": [{
                "file": "shard-000.safetensors",
                "bytes": 10,
                "sha256": "f".repeat(64)
            }]
        });
        fs::write(
            dir.0.join("hierarchos_full_training.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let identity = full_checkpoint_manifest_identity(&dir.0).unwrap();
        assert!(is_sha256_hex(&identity));
        assert_eq!(full_checkpoint_manifest_identity(&dir.0).unwrap(), identity);
        // Shard size change, missing shard and manifest change alter identity
        // or fail closed.
        fs::write(dir.0.join("shard-000.safetensors"), b"0123456789A").unwrap();
        assert_ne!(full_checkpoint_manifest_identity(&dir.0).unwrap(), identity);
        fs::remove_file(dir.0.join("shard-000.safetensors")).unwrap();
        assert!(full_checkpoint_manifest_identity(&dir.0).is_err());
        let mut bad = manifest;
        bad["shards"][0]["file"] = json!("../escape");
        fs::write(
            dir.0.join("hierarchos_full_training.json"),
            serde_json::to_vec(&bad).unwrap(),
        )
        .unwrap();
        assert!(full_checkpoint_manifest_identity(&dir.0).is_err());
    }

    #[test]
    fn publication_marker_gate_rejects_present_accepts_absent_and_fails_closed_on_stat_error() {
        let dir = scratch("marker-gate");
        // A definitely absent marker continues applicable validation.
        ensure_publication_committed(&dir.0).unwrap();
        // A marker file, directory or symlink rejects the directory.
        let marker = dir.0.join(PUBLICATION_PENDING_FILE);
        fs::write(&marker, b"pending publication\n").unwrap();
        let error = ensure_publication_committed(&dir.0)
            .expect_err("marker file must reject")
            .to_string();
        assert!(error.contains("not committed"), "{error}");
        fs::remove_file(&marker).unwrap();
        ensure_publication_committed(&dir.0).unwrap();
        fs::create_dir(&marker).unwrap();
        assert!(
            ensure_publication_committed(&dir.0).is_err(),
            "marker directory must reject"
        );
        fs::remove_dir(&marker).unwrap();
        // Unexpected stat errors fail closed with context instead of reading
        // as marker absence.
        for kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::InvalidInput,
            std::io::ErrorKind::Other,
        ] {
            let error = ensure_publication_committed_with(&dir.0, |_| {
                Err(std::io::Error::new(kind, "injected stat failure"))
            })
            .expect_err("stat error must fail closed")
            .to_string();
            assert!(
                error.contains("Inspecting checkpoint publication marker"),
                "{kind:?}: {error}"
            );
            assert!(error.contains("injected stat failure"), "{kind:?}: {error}");
        }
        // Only `NotFound` is treated as marker absence.
        ensure_publication_committed_with(&dir.0, |_| {
            Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "absent",
            ))
        })
        .unwrap();
    }

    #[test]
    fn quarantine_prefix_poison_and_guard_all_reject_direct_restore() {
        let root = scratch("quarantine-gate");
        // Hidden quarantine directory is rejected by name even when it carries
        // no pending marker.
        let quarantine = root
            .0
            .join(format!("{FAILED_PUBLICATION_PREFIX}step-000002-1-0"));
        fs::create_dir_all(&quarantine).unwrap();
        let error = ensure_publication_committed(&quarantine)
            .expect_err("quarantined directory must be rejected directly")
            .to_string();
        assert!(error.contains("quarantined failed publication"), "{error}");

        // A markerless failed destination can be rejected in-process without
        // any filesystem evidence, and a durable guard rejects it after a
        // process restart.
        let destination = root.0.join("step-000003");
        fs::create_dir_all(&destination).unwrap();
        ensure_publication_committed(&destination).unwrap();
        poison_failed_publication(&destination);
        let error = ensure_publication_committed(&destination)
            .expect_err("poisoned destination must be rejected")
            .to_string();
        assert!(error.contains("could not be cleaned up"), "{error}");
        clear_failed_publication_poison(&destination);
        ensure_publication_committed(&destination).unwrap();

        let guard = failed_publication_guard_path(&destination);
        fs::write(&guard, b"failed publication guard\n").unwrap();
        let error = ensure_publication_committed(&destination)
            .expect_err("durable guard must reject the destination")
            .to_string();
        assert!(error.contains("durable failed-publication guard"), "{error}");
        clear_failed_publication_record(&destination);
        ensure_publication_committed(&destination).unwrap();
    }

    #[test]
    fn failed_publication_poison_clears_after_directory_removal() {
        let root = scratch("poison-removal");
        let destination = root.0.join("step-000004");
        fs::create_dir_all(&destination).unwrap();
        poison_failed_publication(&destination);
        assert!(ensure_publication_committed(&destination).is_err());
        // The directory is gone; clearing must still match the poisoned key.
        fs::remove_dir_all(&destination).unwrap();
        clear_failed_publication_poison(&destination);
        fs::create_dir_all(&destination).unwrap();
        ensure_publication_committed(&destination)
            .expect("poison must be cleared after the directory is removed");
    }
}
