//! Production full-training checkpoint serialization and exact recovery.
//!
//! A full-training checkpoint stores every trainable physical parameter
//! (weights and both AdamW moments), optimizer step counters, AdamW
//! configuration, scheduler state, dataset identity and cursor, RNG state,
//! precision mode, loss-scaler state and architecture/config identity.
//!
//! The representation is portable across devices wherever the same
//! architecture, precision mode and optimizer are supported: it never stores
//! Vulkan handles or device addresses. Parameters are keyed by stable logical
//! identities derived from the graph structure, and physical aliases (tied
//! embeddings, ALBERT shared layers) collapse onto one serialized identity.
//!
//! Serialization is bounded-memory: device readback and file I/O proceed in
//! chunks, shards are written incrementally with checked 64-bit offsets, and
//! no single host allocation covers the model or optimizer. A staging
//! directory is published atomically only after every shard and manifest is
//! complete and hashed.
use super::*;
use crate::training_capability::{
    FULL_TRAINING_CHECKPOINT_FORMAT, FULL_TRAINING_CHECKPOINT_SCHEMA,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::qwen4_checkpoint;
use super::qwen4_checkpoint::Qwen4PleCheckpointSpec;
pub use super::qwen4_checkpoint::{
    Qwen4SparsePleLayer, Qwen4SparsePleManifest, Qwen4SparsePleStep, QWEN4_SPARSE_PLE_EXTENSION,
    QWEN4_SPARSE_PLE_EXTENSION_VERSION,
};

/// Manifest filename inside a full-training checkpoint directory.
pub const FULL_TRAINING_CHECKPOINT_MANIFEST_FILE: &str = "hierarchos_full_training.json";
/// Manifest kind marker.
pub const FULL_TRAINING_CHECKPOINT_KIND: &str = "hierarchos-full-training-checkpoint";
const MAX_MANIFEST_BYTES: u64 = 64 << 20;
const MAX_SHARD_HEADER_BYTES: u64 = 64 << 20;
const DEFAULT_CHUNK_ELEMENTS: usize = 1_048_576; // 4 MiB of FP32 per read.
const DEFAULT_SHARD_BYTES: u64 = 256 << 20;
const HASH_BUFFER_BYTES: usize = 1 << 20;

/// Dataset identity and deterministic sampling cursor stored in a checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainingDatasetState {
    /// Stable digest of the dataset contents (for example the dataset
    /// summary SHA-256 computed by the shared streaming reader).
    pub identity: String,
    /// Usable record count.
    pub records: u64,
    /// Next record index in the deterministic sample order.
    pub cursor: u64,
    /// Epoch counter derived from the cursor.
    pub epoch: u64,
    /// Optional seed used to derive the sample order.
    pub order_seed: Option<u64>,
    /// Optional dataset field name that was selected.
    pub field: Option<String>,
}

impl TrainingDatasetState {
    pub fn new(identity: impl Into<String>, records: u64, cursor: u64, epoch: u64) -> Self {
        Self {
            identity: identity.into(),
            records,
            cursor,
            epoch,
            order_seed: None,
            field: None,
        }
    }
}

/// Caller-owned learning-rate schedule state.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainingSchedulerState {
    pub kind: String,
    pub step: u64,
    #[serde(default)]
    pub total_steps: Option<u64>,
    pub learning_rate: f32,
    #[serde(default)]
    pub state: serde_json::Value,
}

/// Random-number state that is not already part of the graph (the graph
/// stores its own dropout seed). `extra` holds policy-specific counters.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainingRngState {
    pub dropout_seed: u32,
    #[serde(default)]
    pub sample_seed: Option<u64>,
    #[serde(default)]
    pub extra: serde_json::Value,
}

impl Default for TrainingRngState {
    fn default() -> Self {
        Self {
            dropout_seed: 0,
            sample_seed: None,
            extra: serde_json::Value::Null,
        }
    }
}

/// Options for writing one full-training checkpoint.
#[derive(Clone, Debug)]
pub struct FullCheckpointOptions {
    pub dataset: TrainingDatasetState,
    pub scheduler: Option<TrainingSchedulerState>,
    pub rng: TrainingRngState,
    pub hyper: [f32; 5],
    /// Application-level base-model identity (for example the imported
    /// package weights digest). Validated on resume when present.
    pub base_model_identity: Option<String>,
    /// Device-to-host readback chunk in FP32 elements.
    pub chunk_elements: usize,
    /// Maximum shard size target in bytes. A single larger tensor gets its
    /// own shard; there is no checkpoint file-size ceiling.
    pub shard_bytes: u64,
}

impl FullCheckpointOptions {
    pub fn new(dataset: TrainingDatasetState, hyper: [f32; 5]) -> Self {
        Self {
            dataset,
            scheduler: None,
            rng: TrainingRngState::default(),
            hyper,
            base_model_identity: None,
            chunk_elements: DEFAULT_CHUNK_ELEMENTS,
            shard_bytes: DEFAULT_SHARD_BYTES,
        }
    }
}

/// Caller-side expectations for exact checkpoint recovery.
#[derive(Clone, Debug, Default)]
pub struct FullCheckpointExpectation {
    /// Dataset identity that must match the saved dataset.
    pub dataset_identity: Option<String>,
    /// AdamW configuration that must match the saved optimizer configuration.
    pub hyper: Option<[f32; 5]>,
    pub base_model_identity: Option<String>,
    /// Expected completed optimizer step, when the caller knows it.
    pub optimizer_step: Option<u32>,
}

/// Progress callback payload. Returning an error cancels the operation.
#[derive(Clone, Debug, Serialize)]
pub struct FullCheckpointProgress {
    /// `save`, `verify` or `restore`.
    pub phase: &'static str,
    pub tensor_index: usize,
    pub tensor_count: usize,
    pub tensor: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ManifestTensor {
    pub shard: String,
    pub offset: u64,
    pub bytes: u64,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ManifestShard {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    /// Offset of the tensor data section (8-byte length + padded header).
    pub data_start: u64,
    pub tensors: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FullTrainingCheckpointManifest {
    pub schema: u64,
    pub kind: String,
    pub format: String,
    /// Explicit extension tags present in this checkpoint. Empty for the
    /// original full-training format.
    #[serde(default)]
    pub extensions: Vec<String>,
    /// Present only when the checkpoint was written by a Qwen4-Exp graph with
    /// PLE layers. Generic checkpoints keep `None`.
    #[serde(default)]
    pub qwen4_sparse_ple: Option<Qwen4SparsePleManifest>,
    pub architecture: String,
    pub config_sha256: String,
    pub parameter_inventory_sha256: String,
    pub batch_size: usize,
    pub seq_len: usize,
    pub rows: usize,
    pub encoder_seq_len: Option<usize>,
    pub encoder_hidden_size: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layers: usize,
    pub optimizer_step: u32,
    pub embedding_step: u32,
    /// Optimizer step stored on each shared embedding table (token, token-type,
    /// auxiliary, RoCBERT shape/pronunciation). Tables that are not stepped on
    /// every update keep their own counter across resume.
    #[serde(default)]
    pub embedding_steps: BTreeMap<String, u32>,
    pub dropout_seed: u32,
    pub hyper: [f32; 5],
    /// FP32 master buffers are independent of the arithmetic kernel.
    #[serde(default)]
    pub storage_precision: String,
    #[serde(default)]
    pub objective: String,
    #[serde(default)]
    pub optimizer: String,
    #[serde(default)]
    pub encoder_config_sha256: Option<String>,
    #[serde(default)]
    pub encoder_dropout_seed: Option<u32>,
    pub wmma_mode: Option<String>,
    pub loss_scaler: Option<TransformerLossScaleState>,
    pub gradient_accumulation_steps: u32,
    pub pending_microbatches: u32,
    pub pending_gradients_scaled: bool,
    pub dataset: TrainingDatasetState,
    pub scheduler: Option<TrainingSchedulerState>,
    pub rng: TrainingRngState,
    pub base_model_identity: Option<String>,
    pub tensor_count: usize,
    pub total_tensor_bytes: u64,
    pub shards: Vec<ManifestShard>,
    pub tensors: BTreeMap<String, ManifestTensor>,
}

#[derive(Clone, Debug)]
pub struct FullCheckpointSummary {
    pub manifest: FullTrainingCheckpointManifest,
    pub total_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct LoadedFullCheckpoint {
    pub manifest: FullTrainingCheckpointManifest,
    pub toc_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Weight,
    First,
    Second,
}

impl Role {
    fn tag(self) -> &'static str {
        match self {
            Role::Weight => "w",
            Role::First => "m",
            Role::Second => "v",
        }
    }
}

impl std::str::FromStr for Role {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "w" => Ok(Role::Weight),
            "m" => Ok(Role::First),
            "v" => Ok(Role::Second),
            other => bail!("unknown checkpoint tensor role {other:?}"),
        }
    }
}

/// One physical trainable parameter with its optimizer state.
struct RegistryEntry {
    name: String,
    len: usize,
    weight: GpuBuffer,
    moments: Option<(GpuBuffer, GpuBuffer)>,
    shared: Option<SharedLmHeadParameter>,
}

impl RegistryEntry {
    fn buffer(&self, role: Role) -> Result<&GpuBuffer> {
        match role {
            Role::Weight => Ok(&self.weight),
            Role::First => Ok(&self.moments.as_ref().context("missing first moment")?.0),
            Role::Second => Ok(&self.moments.as_ref().context("missing second moment")?.1),
        }
    }
    fn write_weight_range(&self, offset: usize, values: &[f32]) -> Result<()> {
        if let Some(shared) = self.shared.as_ref() {
            shared.write_weight_range(offset, values)
        } else {
            self.weight.write_f32_range(offset, values)
        }
    }
}

/// Deterministic parameter inventory builder: physical aliases (tied tables,
/// shared ALBERT layers, shared pre-norm residuals) collapse onto one entry so
/// no optimizer identity is serialized or stepped twice.
#[derive(Default)]
struct RegistryBuilder {
    entries: Vec<RegistryEntry>,
    seen: BTreeSet<usize>,
    names: BTreeSet<String>,
}

impl RegistryBuilder {
    fn push_parameter(&mut self, name: String, parameter: &TrainableParameter) -> Result<()> {
        ensure!(
            parameter.tiered.is_none(),
            "parameter {name} is streamed and cannot be saved in a full-training checkpoint"
        );
        let identity = parameter.values.allocation_identity();
        if !self.seen.insert(identity) {
            return Ok(());
        }
        let mut unique = name;
        if self.names.contains(&unique) {
            let base = unique.clone();
            let mut suffix = 2usize;
            loop {
                unique = format!("{base}.alias{suffix}");
                if !self.names.contains(&unique) {
                    break;
                }
                suffix += 1;
            }
        }
        self.names.insert(unique.clone());
        let moments = match (parameter.exp_avg.as_ref(), parameter.exp_avg_sq.as_ref()) {
            (Some(first), Some(second)) => Some((first.clone(), second.clone())),
            (None, None) => None,
            _ => bail!("parameter {unique} has a partially allocated optimizer state"),
        };
        self.entries.push(RegistryEntry {
            name: unique,
            len: parameter.len,
            weight: parameter.values.clone(),
            moments,
            shared: None,
        });
        Ok(())
    }
    fn push_shared(&mut self, name: String, shared: SharedLmHeadParameter) -> Result<()> {
        let weight = shared
            .weight_buffer()
            .with_context(|| format!("parameter {name} is not resident"))?
            .clone();
        let identity = weight.allocation_identity();
        if !self.seen.insert(identity) {
            return Ok(());
        }
        ensure!(
            !self.names.contains(&name),
            "duplicate shared parameter identity {name}"
        );
        self.names.insert(name.clone());
        let len = shared
            .context_dim()
            .checked_mul(shared.vocab_size())
            .context("shared embedding size overflow")?;
        let (first, second) = shared
            .peft_optimizer_buffers()
            .with_context(|| format!("parameter {name} has no allocated optimizer state"))?;
        self.entries.push(RegistryEntry {
            name,
            len,
            weight,
            moments: Some((first, second)),
            shared: Some(shared),
        });
        Ok(())
    }
    fn push_linear(&mut self, linear: &VulkanLinear, name: &str) -> Result<()> {
        if linear.train_base {
            self.push_parameter(format!("{name}.weight"), &linear.weight)?;
        }
        if linear.has_bias && linear.train_bias {
            self.push_parameter(format!("{name}.bias"), &linear.bias)?;
        }
        Ok(())
    }
    fn push_norm(&mut self, norm: &VulkanLayerNorm, name: &str) -> Result<()> {
        if norm.trainable {
            self.push_parameter(format!("{name}.weight"), &norm.weight)?;
        }
        if norm.train_bias && norm.has_bias && !norm.rms {
            self.push_parameter(format!("{name}.bias"), &norm.bias)?;
        }
        Ok(())
    }
}

pub(super) fn validate_hyper([lr, beta1, beta2, eps, weight_decay]: [f32; 5]) -> Result<()> {
    if ![lr, beta1, beta2, eps, weight_decay]
        .iter()
        .all(|value| value.is_finite())
        || lr < 0.0
        || eps <= 0.0
        || weight_decay < 0.0
        || !(0.0..1.0).contains(&beta1)
        || !(0.0..1.0).contains(&beta2)
    {
        bail!("invalid AdamW configuration in full-training checkpoint");
    }
    Ok(())
}

fn json_bytes<T: Serialize>(value: &T, label: &str) -> Result<Vec<u8>> {
    serde_json::to_vec(value).with_context(|| format!("encoding {label}"))
}

pub(super) fn hex_bytes(bytes: &[u8]) -> String {
    hex(bytes)
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn read_limited(path: &Path, limit: u64, label: &str) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)
        .with_context(|| format!("{label} {} is missing", path.display()))?;
    ensure!(
        metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
        "{label} {} must be a regular file",
        path.display()
    );
    ensure!(
        metadata.len() <= limit,
        "{label} {} exceeds the {limit} byte metadata limit",
        path.display()
    );
    let mut file =
        File::open(path).with_context(|| format!("opening {label} {}", path.display()))?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

// Observe the actual AdamW dispatch, including packed and AMP parameters.
// Allocation identities stay local. Only stable graph names go on disk.
#[derive(Default)]
pub(super) struct OptimizerInventory {
    step: u32,
    buffers: BTreeMap<usize, (usize, usize, usize)>,
}

impl TransformerKernels {
    pub(super) fn register_adamw(&self, p: &TrainableParameter, step: u32) -> Result<()> {
        let mut seen = self
            .optimizer_inventory
            .lock()
            .map_err(|_| anyhow!("optimizer registry lock"))?;
        if seen.step != step {
            seen.buffers.clear();
            seen.step = step;
        }
        let pair = (
            p.exp_avg
                .as_ref()
                .context("missing first moment")?
                .allocation_identity(),
            p.exp_avg_sq
                .as_ref()
                .context("missing second moment")?
                .allocation_identity(),
            p.len,
        );
        if let Some(previous) = seen.buffers.insert(p.values.allocation_identity(), pair) {
            ensure!(
                previous == pair,
                "aliased parameter has distinct AdamW state"
            );
        }
        Ok(())
    }
}

fn verify_inventory(graph: &VulkanTransformer, entries: &[RegistryEntry]) -> Result<()> {
    // Fail closed at step zero: the optimizer dispatch inventory is only
    // authoritative after at least one completed optimizer step. Publishing a
    // full checkpoint before that could omit a trainable parameter that has
    // never been observed by AdamW.
    ensure!(
        graph.step > 0,
        "full-training checkpoint publication requires at least one completed optimizer step"
    );
    let seen = graph
        .kernels
        .optimizer_inventory
        .lock()
        .map_err(|_| anyhow!("optimizer registry lock"))?;
    let mut registered = BTreeMap::new();
    let mut unique = BTreeSet::new();
    for entry in entries {
        let id = entry.weight.allocation_identity();
        ensure!(
            unique.insert(id),
            "duplicate checkpoint weight {}",
            entry.name
        );
        if let Some((m, v)) = &entry.moments {
            let pair = (m.allocation_identity(), v.allocation_identity(), entry.len);
            ensure!(
                unique.insert(pair.0) && unique.insert(pair.1),
                "aliased optimizer buffers for {}",
                entry.name
            );
            if entry.shared.is_none() {
                registered.insert(id, pair);
            }
        }
    }
    ensure!(
        seen.step == graph.step,
        "cannot establish AdamW inventory for step {}",
        graph.step
    );
    for (id, pair) in &seen.buffers {
        ensure!(
            registered.get(id) == Some(pair),
            "checkpoint inventory omits a stepped AdamW parameter ({} elements)",
            pair.2
        );
    }
    for entry in entries {
        if entry.shared.is_none() && entry.moments.is_some() {
            ensure!(
                seen.buffers
                    .contains_key(&entry.weight.allocation_identity()),
                "checkpoint parameter {} was absent from AdamW dispatch",
                entry.name
            );
        }
    }
    Ok(())
}

fn push_qwen4_gated_residual(
    builder: &mut RegistryBuilder,
    name: &str,
    residual: &VulkanQwen4GatedResidual,
) -> Result<()> {
    builder.push_norm(&residual.norm, &format!("{name}.hc_norm"))?;
    builder.push_linear(
        &residual.input_mix_weight_down,
        &format!("{name}.input_mix_weight_down"),
    )?;
    builder.push_linear(
        &residual.input_mix_weight_up,
        &format!("{name}.input_mix_weight_up"),
    )?;
    if let Some(inject) = residual.block_inject_weight.as_ref() {
        builder.push_linear(inject, &format!("{name}.block_inject_weight"))?;
    }
    Ok(())
}

fn checkpoint_registry(transformer: &VulkanTransformer) -> Result<Vec<RegistryEntry>> {
    let config = &transformer.config;
    ensure!(
        crate::training_capability::supports_full_checkpoint(config.architecture)
            && (!config.architecture.uses_encoder_decoder_generation()
                || crate::training_capability::supports_seq2seq_training(config.architecture)),
        "{} does not support full-training checkpoint recovery",
        config.architecture.model_type()
    );
    ensure!(
        transformer.lora_config.is_none() && !transformer.lora_adapters_enabled,
        "full-training checkpoint requires full-parameter mode; unload the LoRA adapter first"
    );
    ensure!(
        transformer.streamed_linears == 0
            && transformer.tiered_tied_head.is_none()
            && !transformer
                .lm_head
                .as_ref()
                .is_some_and(|head| head.weight.tiered.is_some()),
        "full-training checkpoint requires resident parameters; streamed projections cannot be saved"
    );
    // `qwen4_initial_hyper` is forward scratch rebuilt from the layer-0 input on
    // every step; it holds no persistent state. The trainable Qwen4
    // hyper-connection modules and PLE projections are ordinary registry
    // parameters below, and the sparse PLE row state is serialized by the
    // explicit `hierarchos-qwen4-sparse-ple-v1` extension.
    ensure!(
        transformer.qwen4_final_mixer.is_some() == transformer.qwen4_initial_hyper.is_some(),
        "Qwen4 hyper-connection state is incomplete"
    );
    if config.architecture == VulkanTransformerArchitecture::Qwen4Exp {
        ensure!(
            transformer.qwen4_final_mixer.is_some(),
            "Qwen4 graph is missing its terminal hyper-connection mixer"
        );
        for (index, layer) in transformer.layers.iter().enumerate() {
            ensure!(
                layer.qwen4_attn_hyper_connection.is_some()
                    && layer.qwen4_mlp_hyper_connection.is_some(),
                "Qwen4 layer {index} is missing its hyper-connection state"
            );
        }
    }
    let mut builder = RegistryBuilder::default();
    builder.push_shared(
        "embedding.weight".to_owned(),
        transformer.shared_embedding.clone(),
    )?;
    if let Some(position) = transformer.position_embedding.as_ref() {
        if transformer.position_embeddings_trainable {
            builder.push_parameter("position_embedding.weight".to_owned(), position)?;
        }
    }
    if let Some(embedding) = transformer.token_type_embedding.as_ref() {
        builder.push_shared(
            "token_type_embedding.weight".to_owned(),
            embedding.shared_parameter(),
        )?;
    }
    if let Some(embedding) = transformer.auxiliary_embedding.as_ref() {
        builder.push_shared(
            "auxiliary_embedding.weight".to_owned(),
            embedding.shared_parameter(),
        )?;
    }
    if let Some(frontend) = transformer.roc_bert_embedding_frontend.as_ref() {
        builder.push_shared(
            "roc_bert.shape_embedding.weight".to_owned(),
            frontend.shape_embedding.shared_parameter(),
        )?;
        builder.push_shared(
            "roc_bert.pronunciation_embedding.weight".to_owned(),
            frontend.pronunciation_embedding.shared_parameter(),
        )?;
        for (name, linear) in [
            ("roc_bert.map_word", frontend.map_word.as_ref()),
            ("roc_bert.map_shape", frontend.map_shape.as_ref()),
            (
                "roc_bert.map_pronunciation",
                frontend.map_pronunciation.as_ref(),
            ),
        ] {
            if let Some(linear) = linear {
                builder.push_linear(linear, name)?;
            }
        }
    }
    if let Some(norm) = transformer.embedding_norm.as_ref() {
        builder.push_norm(norm, "embedding_norm")?;
    }
    if let Some(project) = transformer.embedding_project.as_ref() {
        builder.push_linear(project, "embedding_project")?;
    }
    if let Some(project) = transformer.output_project.as_ref() {
        builder.push_linear(project, "output_project")?;
    }
    fn push_expert_into(
        builder: &mut RegistryBuilder,
        expert: &VulkanMoeExpert,
        base: &str,
    ) -> Result<()> {
        if let Some(gate) = expert.gate.as_ref() {
            builder.push_linear(gate, &format!("{base}.gate"))?;
        }
        builder.push_linear(&expert.up, &format!("{base}.up"))?;
        builder.push_linear(&expert.down, &format!("{base}.down"))?;
        Ok(())
    }
    if let Some(stack) = &transformer.kimi_attn_res {
        let mut residual = |name: String, r: &VulkanKimiAttnRes| -> Result<()> {
            builder.push_norm(&r.norm, &format!("{name}.norm"))?;
            builder.push_linear(&r.proj, &format!("{name}.proj"))
        };
        for (i, layer) in stack.layers.iter().enumerate() {
            residual(format!("attn_res.{i}.attention"), &layer.self_attention)?;
            residual(format!("attn_res.{i}.mlp"), &layer.mlp)?;
        }
        residual("attn_res.output".to_owned(), &stack.output)?;
    }
    if let Some(head) = &transformer.deepseek_v4_hyper_head {
        builder.push_linear(&head.function, "hyper_head.function")?;
        builder.push_parameter("hyper_head.base".into(), &head.base)?;
        builder.push_parameter("hyper_head.scale".into(), &head.scale)?;
    }
    for (index, layer) in transformer.layers.iter().enumerate() {
        let p = format!("layers.{index}");
        for (name, hc) in [
            ("attn_hc", &layer.deepseek_v4_attn_hc),
            ("ffn_hc", &layer.deepseek_v4_ffn_hc),
        ] {
            if let Some(hc) = hc {
                builder.push_linear(&hc.function, &format!("{p}.{name}.function"))?;
                builder.push_parameter(format!("{p}.{name}.base"), &hc.base)?;
                builder.push_parameter(format!("{p}.{name}.scale"), &hc.scale)?;
            }
        }
        // MiniMax lightning and DeepSeek CSA indexers are frozen routing
        // inputs. They are reloaded from the digest-bound base package.
        if let Some(attn) = &layer.deepseek_v4_attention {
            let base = format!("{p}.deepseek_v4");
            for (name, linear) in [
                ("q_a", &attn.q_a_proj),
                ("q_b", &attn.q_b_proj),
                ("kv", &attn.kv_proj),
                ("o_b", &attn.o_b_proj),
            ] {
                builder.push_linear(linear, &format!("{base}.{name}"))?;
            }
            for (group, linear) in attn.o_a_proj.group_linears.iter().enumerate() {
                builder.push_linear(linear, &format!("{base}.o_a.{group}"))?;
            }
            builder.push_norm(&attn.q_a_norm, &format!("{base}.q_a_norm"))?;
            builder.push_norm(&attn.kv_norm, &format!("{base}.kv_norm"))?;
            builder.push_parameter(format!("{base}.sinks"), &attn.sinks)?;
            let compressor = if let Some(c) = &attn.csa_compressor {
                let c = &c.compressor;
                Some((&c.kv_proj, &c.gate_proj, &c.position_bias, &c.kv_norm))
            } else {
                attn.hca_compressor
                    .as_ref()
                    .map(|c| (&c.kv_proj, &c.gate_proj, &c.position_bias, &c.kv_norm))
            };
            if let Some((kv, gate, bias, norm)) = compressor {
                builder.push_linear(kv, &format!("{base}.compressor.kv"))?;
                builder.push_linear(gate, &format!("{base}.compressor.gate"))?;
                builder.push_parameter(format!("{base}.compressor.position_bias"), bias)?;
                builder.push_norm(norm, &format!("{base}.compressor.norm"))?;
            }
        }
        if let Some(mixer) = layer.falcon_h1.as_ref() {
            for (key, parameter) in mixer.trainable_parameters() {
                builder.push_parameter(format!("{p}.mamba.{key}"), parameter)?;
            }
        }
        for (key, module) in [
            ("self_attn.c_attn", layer.c_attn.as_ref()),
            ("self_attn.q_proj", layer.q_proj.as_ref()),
            ("self_attn.k_proj", layer.k_proj.as_ref()),
            ("self_attn.v_proj", layer.v_proj.as_ref()),
            ("self_attn.o_proj", Some(&layer.c_proj)),
            ("mlp.c_fc", Some(&layer.c_fc)),
            ("mlp.c_gate", layer.c_gate.as_ref()),
            ("mlp.c_proj", Some(&layer.c_mlp_proj)),
        ] {
            // Even with a separately owned expert zero, layer.record_step
            // advances the ordinary MLP tensors and both AdamW moments.
            if let Some(module) = module {
                builder.push_linear(module, &format!("{p}.{key}"))?;
            }
        }
        for (key, norm) in [("q_norm", &layer.q_norm), ("k_norm", &layer.k_norm)] {
            if let Some(norm) = norm {
                builder.push_norm(norm, &format!("{p}.{key}"))?;
            }
        }
        if let Some(gate) = layer.attention_gate.as_ref() {
            builder.push_linear(gate, &format!("{p}.attention_gate"))?;
        }
        if let Some(mla) = layer.mla_attention.as_ref() {
            for (key, module) in [
                ("q_proj", mla.q_proj.as_ref()),
                ("q_a_proj", mla.q_a_proj.as_ref()),
                ("q_b_proj", mla.q_b_proj.as_ref()),
                ("kv_a_proj", Some(&mla.kv_a_proj)),
                ("kv_b_proj", Some(&mla.kv_b_proj)),
            ] {
                if let Some(module) = module {
                    ensure!(
                        !module.has_bias,
                        "unsupported MLA bias in full-training checkpoint"
                    );
                    builder.push_linear(module, &format!("{p}.mla.{key}"))?;
                }
            }
            if let Some(norm) = mla.q_a_norm.as_ref() {
                builder.push_norm(norm, &format!("{p}.mla.q_norm"))?;
            }
            builder.push_norm(&mla.kv_a_norm, &format!("{p}.mla.kv_norm"))?;
        }
        if let Some(kda) = layer.qwen_gated_delta.as_ref() {
            match &kda.projection {
                VulkanQwenGatedDeltaProjection::Glm5 {
                    q,
                    k,
                    v,
                    forget_a,
                    forget_b,
                    beta,
                    gate_a,
                    gate_b,
                    ..
                } => {
                    for (key, module) in [
                        ("q_proj", q),
                        ("k_proj", k),
                        ("v_proj", v),
                        ("b_proj", beta),
                        ("f_a_proj", forget_a),
                        ("f_b_proj", forget_b),
                        ("g_a_proj", gate_a),
                        ("g_b_proj", gate_b),
                    ] {
                        ensure!(
                            !module.has_bias,
                            "unsupported KDA bias in full-training checkpoint"
                        );
                        builder.push_linear(module, &format!("{p}.kda.{key}"))?;
                    }
                }
                VulkanQwenGatedDeltaProjection::Qwen3Next { qkvz, ba, .. } => {
                    for (key, module) in [("qkvz", qkvz), ("ba", ba)] {
                        ensure!(
                            !module.has_bias,
                            "unsupported KDA bias in full-training checkpoint"
                        );
                        builder.push_linear(module, &format!("{p}.kda.{key}"))?;
                    }
                }
                VulkanQwenGatedDeltaProjection::OlmoHybrid {
                    q, k, v, z, b, a, ..
                } => {
                    for (key, module) in
                        [("q", q), ("k", k), ("v", v), ("g", z), ("b", b), ("a", a)]
                    {
                        ensure!(
                            !module.has_bias,
                            "unsupported KDA bias in full-training checkpoint"
                        );
                        builder.push_linear(module, &format!("{p}.kda.{key}_proj"))?;
                    }
                }
                VulkanQwenGatedDeltaProjection::Qwen35 { qkv, z, b, a } => {
                    for (key, module) in [("qkv", qkv), ("z", z), ("b", b), ("a", a)] {
                        ensure!(
                            !module.has_bias,
                            "unsupported KDA bias in full-training checkpoint"
                        );
                        builder.push_linear(module, &format!("{p}.kda.in_proj_{key}"))?;
                    }
                }
                VulkanQwenGatedDeltaProjection::Kimi {
                    q,
                    k,
                    v,
                    forget_a,
                    forget_b,
                    beta,
                    gate,
                    ..
                } => {
                    for (name, module) in [
                        ("q", q),
                        ("k", k),
                        ("v", v),
                        ("forget_a", forget_a),
                        ("forget_b", forget_b),
                        ("beta", beta),
                        ("gate", gate),
                    ] {
                        builder.push_linear(module, &format!("{p}.kda.{name}"))?;
                    }
                }
            }
            for (key, parameter) in [
                ("conv", &kda.conv_weight),
                ("dt_bias", &kda.dt_bias),
                ("A_log", &kda.a_log),
                ("o_norm", &kda.norm_weight),
            ] {
                builder.push_parameter(format!("{p}.kda.{key}"), parameter)?;
            }
        }
        if let Some(ple) = layer.qwen4_ple.as_ref() {
            // The file-backed PLE embedding table is sparse state (extension
            // below); its resident projections, grouped RMSNorms and depthwise
            // convolution are ordinary AdamW parameters.
            let base = format!("{p}.ple");
            builder.push_linear(&ple.key_proj, &format!("{base}.key_proj"))?;
            builder.push_linear(&ple.value_proj, &format!("{base}.value_proj"))?;
            builder.push_norm(&ple.norm_key, &format!("{base}.norm_key"))?;
            builder.push_norm(&ple.norm_query, &format!("{base}.norm_query"))?;
            builder.push_norm(&ple.norm_conv, &format!("{base}.norm_conv"))?;
            ensure!(
                ple.train_conv_weight,
                "full-training checkpoint requires trainable Qwen4 PLE convolution weights"
            );
            builder.push_parameter(format!("{base}.conv1d.weight"), &ple.conv_weight)?;
        }
        for (name, residual) in [
            (
                "attn_hyper_connection",
                layer.qwen4_attn_hyper_connection.as_ref(),
            ),
            (
                "mlp_hyper_connection",
                layer.qwen4_mlp_hyper_connection.as_ref(),
            ),
        ] {
            if let Some(residual) = residual {
                push_qwen4_gated_residual(&mut builder, &format!("{p}.{name}"), residual)?;
            }
        }
        if layer.train_attention_sink {
            builder.push_parameter(format!("{p}.attention_sink"), &layer.attention_sink)?;
        }
        if let Some(xielu) = layer.xielu.as_ref() {
            builder.push_parameter(format!("{p}.xielu.alpha_p"), &xielu.alpha_p)?;
            builder.push_parameter(format!("{p}.xielu.alpha_n"), &xielu.alpha_n)?;
        }
        if let Some(cross) = layer.cross_attention.as_ref() {
            for (key, linear) in [
                ("q_proj", &cross.q_proj),
                ("k_proj", &cross.k_proj),
                ("v_proj", &cross.v_proj),
                ("o_proj", &cross.out_proj),
            ] {
                builder.push_linear(linear, &format!("{p}.cross_attention.{key}"))?;
            }
            builder.push_norm(&cross.norm, &format!("{p}.cross_attention.norm"))?;
            if let Some(norm) = cross.post_norm.as_ref() {
                builder.push_norm(norm, &format!("{p}.cross_attention.post_norm"))?;
            }
        }
        for (kind, moe) in [
            ("moe", layer.moe.as_ref()),
            ("shortcut_moe", layer.shortcut_moe.as_ref()),
        ] {
            let Some(moe) = moe else { continue };
            let base = format!("{p}.{kind}");
            builder.push_linear(&moe.router, &format!("{base}.router"))?;
            if let Some(expert) = moe.owned_expert0.as_ref() {
                push_expert_into(&mut builder, expert, &format!("{base}.expert0"))?;
            }
            for (id, expert) in moe.experts.iter().enumerate() {
                push_expert_into(&mut builder, expert, &format!("{base}.experts.{id}"))?;
            }
            if let Some(expert) = moe.shared_expert.as_ref() {
                push_expert_into(&mut builder, expert, &format!("{base}.shared"))?;
            }
            if let Some(gate) = moe.shared_expert_gate.as_ref() {
                builder.push_linear(gate, &format!("{base}.shared_gate"))?;
            }
            for (key, projection) in [
                ("latent_down", moe.latent_down_proj.as_ref()),
                ("latent_up", moe.latent_up_proj.as_ref()),
            ] {
                if let Some(projection) = projection {
                    builder.push_linear(projection, &format!("{base}.{key}"))?;
                }
            }
            if let Some(norm) = moe.latent_norm.as_ref() {
                builder.push_norm(norm, &format!("{base}.latent_norm"))?;
            }
        }
    }
    // Layer norms (input, post-attention, pre-feedforward, post-MLP and the
    // final norm) come from the shared PEFT view so every architecture uses
    // the same naming and shared-pre-norm placeholders are skipped.
    for (key, norm) in transformer.peft_graph_norms() {
        if !config.uses_final_norm() && std::ptr::eq(norm, &transformer.final_norm) {
            continue;
        }
        if config.shared_pre_norm
            && transformer
                .layers
                .iter()
                .any(|layer| layer.shared_pre_norm && std::ptr::eq(norm, &layer.ln2))
        {
            continue;
        }
        builder.push_norm(norm, &key)?;
    }
    if let Some(mixer) = transformer.qwen4_final_mixer.as_ref() {
        push_qwen4_gated_residual(&mut builder, "hyper_connection_mixer", mixer)?;
    }
    if let Some(head) = transformer.lm_head.as_ref() {
        builder.push_linear(head, "lm_head")?;
    }
    // BART final_logits_bias is an immutable source buffer.
    if let Some(bias) = transformer
        .lm_head_bias
        .as_ref()
        .filter(|_| config.architecture != VulkanTransformerArchitecture::Bart)
    {
        builder.push_parameter("lm_head_bias".to_owned(), bias)?;
    }
    if let Some(head) = transformer.prediction_head.as_ref() {
        builder.push_linear(&head.dense, "prediction_head.dense")?;
        builder.push_norm(&head.norm, "prediction_head.norm")?;
    }
    if let Some(bias) = transformer.relative_attention_bias.as_ref() {
        builder.push_parameter("relative_attention_bias".to_owned(), bias)?;
    }
    for (index, bias) in transformer
        .per_layer_relative_attention_bias
        .iter()
        .enumerate()
    {
        builder.push_parameter(format!("relative_attention_bias.layer{index}"), bias)?;
    }
    ensure!(
        !builder.entries.is_empty(),
        "full-training checkpoint has no trainable parameters"
    );
    // Canonical order independent of layout traversal: the inventory digest
    // and tensor keys must agree between save and load.
    let mut entries = builder.entries;
    entries.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(entries)
}

impl VulkanTransformer {
    fn checkpoint_registry(&self) -> Result<Vec<RegistryEntry>> {
        checkpoint_registry(self)
    }

    #[cfg(test)]
    pub(super) fn checkpoint_registry_identities(&self) -> Result<Vec<(String, usize, usize)>> {
        Ok(self
            .checkpoint_registry()?
            .into_iter()
            .map(|entry| (entry.name, entry.len, entry.weight.allocation_identity()))
            .collect())
    }

    fn joint_registry(
        &self,
        encoder: Option<&Self>,
        vision: Option<&vision::VulkanClipImageAdapter>,
        saving: bool,
    ) -> Result<Vec<RegistryEntry>> {
        ensure!(
            encoder.is_some() == self.config.architecture.uses_encoder_decoder_generation(),
            "encoder-decoder checkpoint requires both graphs"
        );
        let mut entries = self.checkpoint_registry()?;
        if let Some(vision) = vision {
            let mut builder = RegistryBuilder::default();
            for (name, _, parameter) in vision.checkpoint_parameters() {
                builder.push_parameter(format!("vision.{name}"), parameter)?;
            }
            entries.extend(builder.entries);
            entries.sort_by(|a, b| a.name.cmp(&b.name));
        }
        if saving {
            verify_inventory(self, &entries)?;
        }
        if let Some(encoder) = encoder {
            ensure!(
                self.shared_embedding
                    .shares_identity_with(&encoder.shared_embedding)
                    && self.step == encoder.step
                    && self.encoder_seq_len == Some(encoder.seq_len)
                    && encoder.loss_scaler_state()?.is_none()
                    && self.loss_scaler_state()?.is_none(),
                "incompatible encoder/decoder checkpoint state"
            );
            let mut source = encoder.checkpoint_registry()?;
            if saving {
                verify_inventory(encoder, &source)?;
            }
            for mut e in source.drain(..) {
                if e.name == "embedding.weight" {
                    continue;
                }
                e.name = format!("encoder.{}", e.name);
                entries.push(e);
            }
            entries.sort_by(|a, b| a.name.cmp(&b.name));
        }
        Ok(entries)
    }

    fn checkpoint_config_sha256(&self) -> Result<String> {
        let bytes = json_bytes(&self.config, "Transformer config")?;
        Ok(hex(&Sha256::digest(&bytes)))
    }

    fn checkpoint_inventory_sha256(
        entries: &[RegistryEntry],
        ple_specs: &[Qwen4PleCheckpointSpec],
    ) -> String {
        let mut digest = Sha256::new();
        for entry in entries {
            digest.update((entry.name.len() as u64).to_le_bytes());
            digest.update(entry.name.as_bytes());
            digest.update((entry.len as u64).to_le_bytes());
            digest.update([entry.moments.is_some() as u8]);
        }
        // Only Qwen4 PLE checkpoints bind the sparse geometry into the
        // inventory digest; the original format keeps its exact digest.
        if !ple_specs.is_empty() {
            digest.update(b"hierarchos-qwen4-sparse-ple-v1\0");
            digest.update((ple_specs.len() as u64).to_le_bytes());
            for spec in ple_specs {
                digest.update((spec.layer as u64).to_le_bytes());
                digest.update((spec.parameter.len() as u64).to_le_bytes());
                digest.update(spec.parameter.as_bytes());
                digest.update((spec.embedding_name.len() as u64).to_le_bytes());
                digest.update(spec.embedding_name.as_bytes());
                digest.update((spec.source_shape.len() as u64).to_le_bytes());
                for dim in &spec.source_shape {
                    digest.update((*dim as u64).to_le_bytes());
                }
                digest.update((spec.row_width as u64).to_le_bytes());
                digest.update((spec.ngram_heads as u64).to_le_bytes());
                digest.update((spec.total_vocab_size as u64).to_le_bytes());
            }
        }
        hex(&digest.finalize())
    }

    /// Write a complete full-training checkpoint to a new directory. The
    /// staging directory is published atomically; the destination must not
    /// exist, so a valid previous checkpoint is never overwritten in place.
    pub fn save_full_training_checkpoint<F>(
        &self,
        output: impl AsRef<Path>,
        options: &FullCheckpointOptions,
        progress: F,
    ) -> Result<FullCheckpointSummary>
    where
        F: FnMut(&FullCheckpointProgress) -> Result<()>,
    {
        self.save_joint(None, None, output, options, progress)
    }

    fn save_joint<F>(
        &self,
        encoder: Option<&Self>,
        vision: Option<&vision::VulkanClipImageAdapter>,
        output: impl AsRef<Path>,
        options: &FullCheckpointOptions,
        mut progress: F,
    ) -> Result<FullCheckpointSummary>
    where
        F: FnMut(&FullCheckpointProgress) -> Result<()>,
    {
        let output = output.as_ref();
        if output.exists() {
            bail!(
                "training checkpoint destination already exists: {}",
                output.display()
            );
        }
        ensure!(
            !options.dataset.identity.is_empty(),
            "full-training checkpoint requires a dataset identity"
        );
        if options.dataset.records > 0 {
            ensure!(
                options.dataset.cursor <= options.dataset.records,
                "dataset cursor {} is outside {} records",
                options.dataset.cursor,
                options.dataset.records
            );
        }
        validate_hyper(options.hyper)?;
        ensure!(
            self.step > 0,
            "full-training checkpoint publication requires at least one completed optimizer step"
        );
        if let Some(encoder) = encoder {
            ensure!(
                encoder.step == self.step,
                "encoder and decoder optimizer steps disagree"
            );
            ensure!(
                self.shared_embedding
                    .shares_identity_with(&encoder.shared_embedding),
                "encoder and decoder embeddings are not shared"
            );
        }
        let ple_specs = qwen4_checkpoint::sparse_ple_specs(self)?;
        if !ple_specs.is_empty() {
            ensure!(
                options.base_model_identity.is_some(),
                "Qwen4 sparse PLE checkpoint requires a base model identity"
            );
        }
        let entries = self.joint_registry(encoder, vision, true)?;
        let loss_scaler = self.loss_scaler_state()?;
        if let Some(state) = loss_scaler {
            ensure!(
                state.pending_microbatches == 0,
                "finish the gradient accumulation window before saving an exact checkpoint"
            );
        }
        let embedding_step = self.shared_embedding.optimizer_step();
        ensure!(
            embedding_step == self.step,
            "tied embedding optimizer step {embedding_step} diverged from Transformer step {}",
            self.step
        );
        ensure!(
            options.rng.dropout_seed == self.dropout_seed,
            "checkpoint RNG state dropout seed {} does not match graph dropout seed {}",
            options.rng.dropout_seed,
            self.dropout_seed
        );

        // Deterministic tensor order: sorted by parameter name, weight then
        // first/second moments.
        let mut entries = entries;
        entries.sort_by(|left, right| left.name.cmp(&right.name));
        let mut planned: Vec<(String, Role, usize)> = Vec::with_capacity(entries.len() * 3);
        let mut total_tensor_bytes = 0u64;
        for (index, entry) in entries.iter().enumerate() {
            for role in [Role::Weight, Role::First, Role::Second] {
                if role != Role::Weight && entry.moments.is_none() {
                    continue;
                }
                let bytes = (entry.len as u64)
                    .checked_mul(4)
                    .context("checkpoint tensor size overflow")?;
                total_tensor_bytes = total_tensor_bytes
                    .checked_add(bytes)
                    .context("checkpoint total size overflow")?;
                planned.push((format!("{}.{}", role.tag(), entry.name), role, index));
            }
        }
        let tensor_count = planned.len();
        let chunk_elements = options.chunk_elements.max(1);
        let shard_target = options.shard_bytes.max(1);

        // Plan shards before writing so safetensors offsets are fixed.
        struct ShardPlan {
            tensors: Vec<(String, Role, usize, u64)>,
            data_bytes: u64,
        }
        let mut shard_plans: Vec<ShardPlan> = Vec::new();
        for (key, role, index) in &planned {
            let bytes = (entries[*index].len as u64) * 4;
            let needs_new = match shard_plans.last() {
                None => true,
                Some(plan) => plan.data_bytes > 0 && plan.data_bytes + bytes > shard_target,
            };
            if needs_new {
                shard_plans.push(ShardPlan {
                    tensors: Vec::new(),
                    data_bytes: 0,
                });
            }
            let plan = shard_plans.last_mut().expect("planned shard");
            let offset = plan.data_bytes;
            plan.data_bytes += bytes;
            plan.tensors.push((key.clone(), *role, *index, offset));
        }

        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("creating checkpoint parent {}", parent.display()))?;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let stage_name = output
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("checkpoint");
        let staging = parent.join(format!(
            ".{stage_name}.partial-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&staging)
            .with_context(|| format!("creating checkpoint staging dir {}", staging.display()))?;

        let result = (|| -> Result<FullTrainingCheckpointManifest> {
            let mut manifest_shards = Vec::with_capacity(shard_plans.len());
            let mut manifest_tensors = BTreeMap::new();
            let mut bytes_done = 0u64;
            let shard_total = shard_plans.len();
            for (shard_index, plan) in shard_plans.iter().enumerate() {
                let file_name = format!(
                    "model-{:05}-of-{:05}.safetensors",
                    shard_index + 1,
                    shard_total
                );
                let header = {
                    let mut map = serde_json::Map::new();
                    for (key, _role, index, offset) in &plan.tensors {
                        let bytes = (entries[*index].len as u64) * 4;
                        map.insert(
                            key.clone(),
                            serde_json::json!({
                                "dtype": "F32",
                                "shape": [entries[*index].len],
                                "data_offsets": [offset, offset + bytes],
                            }),
                        );
                    }
                    map.insert(
                        "__metadata__".to_owned(),
                        serde_json::json!({
                            "format": "pt",
                            "hierarchos_full_training": FULL_TRAINING_CHECKPOINT_FORMAT,
                        }),
                    );
                    map
                };
                let mut header_bytes = serde_json::to_vec(&header)?;
                while header_bytes.len() % 8 != 0 {
                    header_bytes.push(b' ');
                }
                let data_start = 8u64
                    .checked_add(header_bytes.len() as u64)
                    .context("checkpoint header size overflow")?;
                let shard_path = staging.join(&file_name);
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&shard_path)?;
                let mut digest = Sha256::new();
                let mut shard_written = 0u64;
                let mut write_chunk = |file: &mut File,
                                       digest: &mut Sha256,
                                       bytes: &[u8],
                                       shard_written: &mut u64|
                 -> Result<()> {
                    file.write_all(bytes)?;
                    digest.update(bytes);
                    *shard_written = shard_written
                        .checked_add(bytes.len() as u64)
                        .context("checkpoint shard size overflow")?;
                    Ok(())
                };
                write_chunk(
                    &mut file,
                    &mut digest,
                    &(header_bytes.len() as u64).to_le_bytes(),
                    &mut shard_written,
                )?;
                write_chunk(&mut file, &mut digest, &header_bytes, &mut shard_written)?;
                for (key, role, index, offset) in &plan.tensors {
                    let entry = &entries[*index];
                    let buffer = entry.buffer(*role)?;
                    let tensor_offset = *offset;
                    let mut done = 0usize;
                    while done < entry.len {
                        let count = chunk_elements.min(entry.len - done);
                        let values = buffer
                            .read_f32_range(done, count)
                            .with_context(|| format!("reading checkpoint tensor {key}"))?;
                        ensure!(
                            values.len() == count,
                            "checkpoint tensor {key} readback returned {} values; expected {count}",
                            values.len()
                        );
                        let bytes = bytemuck::cast_slice(&values);
                        write_chunk(&mut file, &mut digest, bytes, &mut shard_written)?;
                        done += count;
                        bytes_done += (count as u64) * 4;
                        progress(&FullCheckpointProgress {
                            phase: "save",
                            tensor_index: *index,
                            tensor_count,
                            tensor: key.clone(),
                            bytes_done,
                            bytes_total: total_tensor_bytes,
                        })?;
                    }
                    manifest_tensors.insert(
                        key.clone(),
                        ManifestTensor {
                            shard: file_name.clone(),
                            offset: tensor_offset,
                            bytes: (entry.len as u64) * 4,
                            shape: vec![entry.len],
                        },
                    );
                }
                file.flush()?;
                file.sync_all()?;
                drop(file);
                let expected_bytes = data_start
                    .checked_add(plan.data_bytes)
                    .context("checkpoint shard end overflow")?;
                ensure!(
                    shard_written == expected_bytes,
                    "checkpoint shard {file_name} wrote {shard_written} bytes; expected {expected_bytes}"
                );
                manifest_shards.push(ManifestShard {
                    file: file_name,
                    bytes: shard_written,
                    sha256: hex(&digest.finalize()),
                    data_start,
                    tensors: plan.tensors.len(),
                });
            }
            let embedding_steps = entries
                .iter()
                .filter_map(|entry| {
                    entry
                        .shared
                        .as_ref()
                        .map(|shared| (entry.name.clone(), shared.optimizer_step()))
                })
                .collect::<BTreeMap<_, _>>();
            let mut ple_layers = Vec::with_capacity(ple_specs.len());
            for spec in &ple_specs {
                ple_layers.push(qwen4_checkpoint::write_layer(
                    &staging, self, spec, self.step,
                )?);
            }
            let qwen4_sparse_ple = if ple_layers.is_empty() {
                None
            } else {
                Some(Qwen4SparsePleManifest {
                    version: QWEN4_SPARSE_PLE_EXTENSION_VERSION,
                    layers: ple_layers,
                })
            };
            let extensions = if qwen4_sparse_ple.is_some() {
                vec![QWEN4_SPARSE_PLE_EXTENSION.to_owned()]
            } else {
                Vec::new()
            };
            let manifest = FullTrainingCheckpointManifest {
                schema: FULL_TRAINING_CHECKPOINT_SCHEMA,
                kind: FULL_TRAINING_CHECKPOINT_KIND.to_owned(),
                format: FULL_TRAINING_CHECKPOINT_FORMAT.to_owned(),
                extensions,
                qwen4_sparse_ple,
                architecture: self.config.architecture.model_type().to_owned(),
                config_sha256: self.checkpoint_config_sha256()?,
                parameter_inventory_sha256: Self::checkpoint_inventory_sha256(&entries, &ple_specs),
                batch_size: self.batch_size,
                seq_len: self.seq_len,
                rows: self.rows,
                encoder_seq_len: self.encoder_seq_len,
                encoder_hidden_size: self.encoder_hidden_size,
                hidden_size: self.config.hidden_size,
                vocab_size: self.config.vocab_size,
                layers: self.layers.len(),
                optimizer_step: self.step,
                embedding_step,
                embedding_steps,
                dropout_seed: self.dropout_seed,
                hyper: options.hyper,
                storage_precision: "f32".into(),
                optimizer: "adamw".into(),
                objective: if vision.is_some() {
                    "image_text".into()
                } else {
                    self.production_objectives()
                        .first()
                        .context("unknown objective")?
                        .to_string()
                },
                encoder_config_sha256: encoder.map(Self::checkpoint_config_sha256).transpose()?,
                encoder_dropout_seed: encoder.map(|g| g.dropout_seed),
                wmma_mode: Some(self.kernels.wmma_mode.label().to_owned()),
                loss_scaler,
                gradient_accumulation_steps: loss_scaler.map(|s| s.accumulation_steps).unwrap_or(1),
                pending_microbatches: 0,
                pending_gradients_scaled: false,
                dataset: options.dataset.clone(),
                scheduler: options.scheduler.clone(),
                rng: options.rng.clone(),
                base_model_identity: options.base_model_identity.clone(),
                tensor_count,
                total_tensor_bytes,
                shards: manifest_shards,
                tensors: manifest_tensors,
            };
            let manifest_path = staging.join(FULL_TRAINING_CHECKPOINT_MANIFEST_FILE);
            let mut manifest_file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&manifest_path)?;
            manifest_file.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
            manifest_file.flush()?;
            manifest_file.sync_all()?;
            drop(manifest_file);
            Ok(manifest)
        })();

        let manifest = match result {
            Ok(manifest) => manifest,
            Err(error) => {
                let _ = fs::remove_dir_all(&staging);
                return Err(error);
            }
        };
        // Publish atomically. Windows can transiently deny the rename after
        // the newly created shard handles close; retry only PermissionDenied.
        let mut publish_error = None;
        for attempt in 0..8 {
            match fs::rename(&staging, output) {
                Ok(()) => {
                    publish_error = None;
                    break;
                }
                Err(error)
                    if cfg!(windows)
                        && error.kind() == std::io::ErrorKind::PermissionDenied
                        && attempt < 7 =>
                {
                    publish_error = Some(error);
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(error) => {
                    publish_error = Some(error);
                    break;
                }
            }
        }
        if let Some(error) = publish_error {
            let _ = fs::remove_dir_all(&staging);
            return Err(error).with_context(|| {
                format!(
                    "publishing full-training checkpoint {} -> {}",
                    staging.display(),
                    output.display()
                )
            });
        }
        let mut total_bytes = manifest.shards.iter().map(|shard| shard.bytes).sum::<u64>()
            + fs::metadata(output.join(FULL_TRAINING_CHECKPOINT_MANIFEST_FILE))
                .map(|metadata| metadata.len())
                .unwrap_or(0);
        if let Some(extension) = manifest.qwen4_sparse_ple.as_ref() {
            for layer in &extension.layers {
                total_bytes = total_bytes
                    .checked_add(layer.bytes)
                    .context("checkpoint total size overflow")?;
            }
        }
        Ok(FullCheckpointSummary {
            manifest,
            total_bytes,
        })
    }

    /// Restore a full-training checkpoint after validating the model identity,
    /// configuration, geometry, optimizer settings, dataset identity, tensor
    /// inventory, shard integrity and every FP32 payload value. Device state is
    /// written only after all validation passes.
    pub fn load_full_training_checkpoint<F>(
        &mut self,
        checkpoint: impl AsRef<Path>,
        expectation: &FullCheckpointExpectation,
        progress: F,
    ) -> Result<LoadedFullCheckpoint>
    where
        F: FnMut(&FullCheckpointProgress) -> Result<()>,
    {
        // Restored full-parameter weights are new frozen-base content for any
        // adapter attached later to this graph. Bump before applying chunks so
        // a mid-restore upload error or cancellation cannot leave partially
        // changed weights under an unchanged fingerprint-cache key.
        self.base_mutation_epoch = self.base_mutation_epoch.wrapping_add(1);
        self.load_joint(None, None, checkpoint, expectation, progress)
    }

    fn load_joint<F>(
        &mut self,
        encoder: Option<&mut Self>,
        vision: Option<&vision::VulkanClipImageAdapter>,
        checkpoint: impl AsRef<Path>,
        expectation: &FullCheckpointExpectation,
        mut progress: F,
    ) -> Result<LoadedFullCheckpoint>
    where
        F: FnMut(&FullCheckpointProgress) -> Result<()>,
    {
        let checkpoint = checkpoint.as_ref();
        let manifest = read_full_training_manifest(checkpoint)?;
        ensure!(
            manifest.architecture == self.config.architecture.model_type(),
            "full-training checkpoint model identity mismatch: saved={} current={}",
            manifest.architecture,
            self.config.architecture.model_type()
        );
        let current_config = self.checkpoint_config_sha256()?;
        ensure!(
            manifest.config_sha256 == current_config,
            "full-training checkpoint config identity mismatch"
        );
        ensure!(
            self.lora_config.is_none(),
            "exact full-training resume requires full-parameter mode; unload the LoRA adapter first"
        );
        ensure!(
            self.streamed_linears == 0 && self.tiered_tied_head.is_none(),
            "exact full-training resume requires resident parameters"
        );
        ensure!(
            manifest.batch_size == self.batch_size
                && manifest.seq_len == self.seq_len
                && manifest.rows == self.rows
                && manifest.encoder_seq_len == self.encoder_seq_len
                && manifest.encoder_hidden_size == self.encoder_hidden_size,
            "full-training checkpoint training geometry mismatch"
        );
        ensure!(
            manifest.hidden_size == self.config.hidden_size
                && manifest.vocab_size == self.config.vocab_size
                && manifest.layers == self.layers.len(),
            "full-training checkpoint model geometry mismatch"
        );
        validate_hyper(manifest.hyper)?;
        if let Some(expected) = expectation.hyper {
            ensure!(
                expected == manifest.hyper,
                "full-training checkpoint optimizer configuration mismatch"
            );
        }
        if let Some(expected) = expectation.base_model_identity.as_deref() {
            ensure!(
                manifest.base_model_identity.as_deref() == Some(expected),
                "full-training checkpoint base model identity mismatch"
            );
        }
        if manifest.qwen4_sparse_ple.is_some() {
            ensure!(
                manifest.base_model_identity.is_some(),
                "Qwen4 sparse PLE checkpoint has no base model identity"
            );
            ensure!(
                expectation.base_model_identity.is_some(),
                "Qwen4 sparse PLE exact resume requires a base model identity"
            );
        }
        if let Some(expected) = expectation.dataset_identity.as_deref() {
            ensure!(
                manifest.dataset.identity == expected,
                "full-training checkpoint dataset identity mismatch: saved={} current={}",
                manifest.dataset.identity,
                expected
            );
        }
        if let Some(expected) = expectation.optimizer_step {
            ensure!(
                manifest.optimizer_step == expected,
                "full-training checkpoint optimizer step mismatch: saved={} expected={expected}",
                manifest.optimizer_step
            );
        }
        ensure!(
            manifest.embedding_step == manifest.optimizer_step,
            "full-training checkpoint optimizer step counters do not agree"
        );
        ensure!(
            manifest
                .embedding_steps
                .get("embedding.weight")
                .copied()
                .unwrap_or(manifest.embedding_step)
                == manifest.embedding_step,
            "full-training checkpoint shared embedding step counters do not agree"
        );
        ensure!(
            manifest.pending_microbatches == 0,
            "full-training checkpoint contains a partially applied optimizer step"
        );
        ensure!(
            manifest.storage_precision == "f32"
                && manifest.optimizer == "adamw"
                && if vision.is_some() {
                    manifest.objective == "image_text"
                } else {
                    self.production_objectives()
                        .contains(&manifest.objective.as_str())
                },
            "missing or incompatible checkpoint objective, optimizer or storage precision"
        );
        ensure!(
            manifest.encoder_config_sha256
                == encoder
                    .as_deref()
                    .map(Self::checkpoint_config_sha256)
                    .transpose()?
                && manifest.encoder_dropout_seed.is_some() == encoder.is_some(),
            "encoder identity mismatch"
        );
        ensure!(
            manifest.rng.dropout_seed == manifest.dropout_seed
                && !manifest.pending_gradients_scaled
                && manifest.gradient_accumulation_steps
                    == manifest.loss_scaler.map_or(1, |s| s.accumulation_steps),
            "inconsistent checkpoint RNG or accumulation state"
        );
        // The label identifies operand and accumulation precision, not a GPU.
        // Equal labels admit exact FP32 state restoration across vendors.
        ensure!(
            manifest.wmma_mode.as_deref() == Some(self.kernels.wmma_mode.label()),
            "checkpoint execution precision mismatch: saved={:?} current={}",
            manifest.wmma_mode,
            self.kernels.wmma_mode.label()
        );
        let current_scaler = self.loss_scaler_state()?;
        if current_scaler.is_some_and(|state| state.pending_microbatches != 0) {
            bail!("finish the current gradient accumulation window before restoring a checkpoint");
        }
        if manifest.loss_scaler.is_some() {
            ensure!(
                self.supports_loss_scaler()?,
                "full-training checkpoint loss scaler is not supported by this graph"
            );
        }

        let ple_specs = qwen4_checkpoint::sparse_ple_specs(self)?;
        qwen4_checkpoint::validate_qwen4_sparse_ple_manifest(&manifest, &ple_specs)?;
        let entries = self.joint_registry(encoder.as_deref(), vision, false)?;
        let shared = entries
            .iter()
            .filter(|e| e.shared.is_some())
            .map(|e| &e.name)
            .collect::<BTreeSet<_>>();
        ensure!(
            manifest.embedding_steps.keys().collect::<BTreeSet<_>>() == shared
                && manifest
                    .embedding_steps
                    .values()
                    .all(|&v| v <= manifest.optimizer_step),
            "incomplete or invalid shared embedding counters"
        );
        ensure!(
            manifest.parameter_inventory_sha256
                == Self::checkpoint_inventory_sha256(&entries, &ple_specs),
            "full-training checkpoint parameter inventory mismatch"
        );
        // Tensor inventory must cover every physical parameter and moment
        // exactly; missing optimizer tensors are never silently reinitialized.
        let mut expected_tensors = BTreeMap::new();
        for (index, entry) in entries.iter().enumerate() {
            expected_tensors.insert(format!("w.{}", entry.name), (Role::Weight, index));
            if entry.moments.is_some() {
                expected_tensors.insert(format!("m.{}", entry.name), (Role::First, index));
                expected_tensors.insert(format!("v.{}", entry.name), (Role::Second, index));
            }
        }
        for key in expected_tensors.keys() {
            if !manifest.tensors.contains_key(key) {
                let kind = if key.starts_with("w.") {
                    "weight tensor"
                } else {
                    "optimizer tensor"
                };
                bail!("full-training checkpoint is missing {kind} {key}");
            }
        }
        for key in manifest.tensors.keys() {
            if !expected_tensors.contains_key(key) {
                bail!("full-training checkpoint has an unexpected tensor {key}");
            }
        }
        for (key, (_, index)) in &expected_tensors {
            let tensor = &manifest.tensors[key];
            ensure!(
                tensor.shape == vec![entries[*index].len],
                "full-training checkpoint parameter shape mismatch for {key}"
            );
            ensure!(
                tensor.bytes == (entries[*index].len as u64) * 4,
                "full-training checkpoint parameter byte size mismatch for {key}"
            );
        }
        ensure!(
            manifest.tensor_count == manifest.tensors.len(),
            "full-training checkpoint tensor count does not match its inventory"
        );
        let total_tensor_bytes = manifest
            .tensors
            .values()
            .try_fold(0u64, |total, tensor| total.checked_add(tensor.bytes))
            .context("full-training checkpoint tensor byte total overflow")?;
        ensure!(
            manifest.total_tensor_bytes == total_tensor_bytes,
            "full-training checkpoint tensor byte total mismatch"
        );

        // Map shard files to their tensors in file order.
        let mut shard_tensors: BTreeMap<&str, Vec<(String, u64)>> = BTreeMap::new();
        for (key, tensor) in &manifest.tensors {
            shard_tensors
                .entry(tensor.shard.as_str())
                .or_default()
                .push((key.clone(), tensor.offset));
        }
        for tensors in shard_tensors.values_mut() {
            tensors.sort_by_key(|(_, offset)| *offset);
        }

        // Validation pass: shard integrity, safetensors header agreement and
        // every FP32 payload value. Nothing is written to the device here.
        let chunk_elements = DEFAULT_CHUNK_ELEMENTS;
        let mut bytes_done = 0u64;
        for shard in &manifest.shards {
            let path: PathBuf = checkpoint.join(&shard.file);
            let metadata = fs::symlink_metadata(&path).with_context(|| {
                format!("full-training checkpoint shard {} is missing", shard.file)
            })?;
            ensure!(
                metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
                "full-training checkpoint shard {} must be a regular file",
                shard.file
            );
            ensure!(
                metadata.len() == shard.bytes,
                "full-training checkpoint shard {} is truncated: {} bytes, expected {}",
                shard.file,
                metadata.len(),
                shard.bytes
            );
            let mut file = File::open(&path)?;
            let mut digest = Sha256::new();
            let mut buffer = vec![0u8; HASH_BUFFER_BYTES];
            loop {
                let count = file.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                digest.update(&buffer[..count]);
            }
            ensure!(
                hex(&digest.finalize()) == shard.sha256,
                "full-training checkpoint shard {} failed SHA-256 integrity verification",
                shard.file
            );
            // Parse the safetensors header and check each manifest tensor.
            let header_len_bytes = {
                let mut len = [0u8; 8];
                file.seek(SeekFrom::Start(0))?;
                file.read_exact(&mut len).with_context(|| {
                    format!(
                        "full-training checkpoint shard {} header is truncated",
                        shard.file
                    )
                })?;
                u64::from_le_bytes(len)
            };
            ensure!(
                header_len_bytes > 0
                    && header_len_bytes <= MAX_SHARD_HEADER_BYTES
                    && 8 + header_len_bytes == shard.data_start,
                "full-training checkpoint shard {} has an invalid safetensors header length",
                shard.file
            );
            let mut header = vec![0u8; header_len_bytes as usize];
            file.seek(SeekFrom::Start(8))?;
            file.read_exact(&mut header).with_context(|| {
                format!(
                    "full-training checkpoint shard {} header is truncated",
                    shard.file
                )
            })?;
            let header: serde_json::Value = serde_json::from_slice(&header).with_context(|| {
                format!(
                    "full-training checkpoint shard {} header is invalid",
                    shard.file
                )
            })?;
            let header = header
                .as_object()
                .context("full-training checkpoint shard header must be an object")?;
            let shard_data_bytes = shard
                .bytes
                .checked_sub(shard.data_start)
                .context("full-training checkpoint shard data range underflow")?;
            for (key, offset) in shard_tensors.get(shard.file.as_str()).into_iter().flatten() {
                let tensor = &manifest.tensors[key];
                let entry = &header[key.as_str()];
                ensure!(
                    entry.get("dtype").and_then(serde_json::Value::as_str) == Some("F32"),
                    "full-training checkpoint tensor {key} has a non-FP32 dtype"
                );
                let dims = entry
                    .get("shape")
                    .and_then(serde_json::Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .map(|value| value.as_u64().map(|v| v as usize))
                            .collect::<Option<Vec<_>>>()
                    })
                    .flatten();
                ensure!(
                    dims.as_deref() == Some(tensor.shape.as_slice()),
                    "full-training checkpoint tensor {key} header shape mismatch"
                );
                let offsets = entry
                    .get("data_offsets")
                    .and_then(serde_json::Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .map(|value| value.as_u64())
                            .collect::<Option<Vec<_>>>()
                    })
                    .flatten()
                    .context("full-training checkpoint tensor header is missing offsets")?;
                ensure!(
                    offsets.len() == 2
                        && offsets[0] == *offset
                        && offsets[1] == offset.saturating_add(tensor.bytes)
                        && offsets[1] <= shard_data_bytes,
                    "full-training checkpoint tensor {key} offsets do not match the manifest"
                );
                // Payload validation.
                let (_, index) = expected_tensors[key];
                let entry = &entries[index];
                let mut tensor_bytes_done = 0u64;
                for chunk_start in (0..entry.len).step_by(chunk_elements) {
                    let count = chunk_elements.min(entry.len - chunk_start);
                    let mut raw = vec![0u8; count * 4];
                    file.seek(SeekFrom::Start(
                        shard.data_start + tensor.offset + (chunk_start as u64) * 4,
                    ))?;
                    file.read_exact(&mut raw).with_context(|| {
                        format!("full-training checkpoint tensor {key} is truncated")
                    })?;
                    for (position, word) in raw.chunks_exact(4).enumerate() {
                        let value = f32::from_le_bytes(word.try_into().unwrap());
                        let positive_required = key.starts_with("v.");
                        ensure!(
                            value.is_finite() && (!positive_required || value >= 0.0),
                            "full-training checkpoint tensor {key} contains an invalid value at element {}",
                            chunk_start + position
                        );
                    }
                    tensor_bytes_done += (count as u64) * 4;
                    bytes_done += (count as u64) * 4;
                    progress(&FullCheckpointProgress {
                        phase: "verify",
                        tensor_index: index,
                        tensor_count: expected_tensors.len(),
                        tensor: key.clone(),
                        bytes_done,
                        bytes_total: total_tensor_bytes * 2,
                    })?;
                    let _ = tensor_bytes_done;
                }
            }
        }
        let manifest_shard_names: BTreeSet<&str> = manifest
            .shards
            .iter()
            .map(|shard| shard.file.as_str())
            .collect();
        ensure!(
            manifest_shard_names.len() == manifest.shards.len(),
            "full-training checkpoint lists a shard more than once"
        );
        for shard in manifest.tensors.values() {
            ensure!(
                manifest_shard_names.contains(shard.shard.as_str()),
                "full-training checkpoint tensor references a missing shard"
            );
        }

        // Single validated decode pass over the sparse PLE payloads: each file
        // is hashed, structurally decoded and semantically verified (complete
        // optimizer history, reconstructed untouched decay and row state)
        // before any device or optimizer state is changed.
        let qwen4_sparse_ple_states = manifest
            .qwen4_sparse_ple
            .as_ref()
            .map(|extension| {
                qwen4_checkpoint::decode_layers(checkpoint, extension, manifest.optimizer_step)
            })
            .transpose()?;

        // Apply pass: everything above succeeded, so stream the same bytes
        // into the device buffers in bounded chunks.
        let mut apply_done = 0u64;
        for shard in &manifest.shards {
            let path = checkpoint.join(&shard.file);
            let mut file = File::open(&path)?;
            for (key, offset) in shard_tensors.get(shard.file.as_str()).into_iter().flatten() {
                let (role, index) = expected_tensors[key];
                let entry = &entries[index];
                let mut tensor_done = 0u64;
                for chunk_start in (0..entry.len).step_by(chunk_elements) {
                    let count = chunk_elements.min(entry.len - chunk_start);
                    let mut raw = vec![0u8; count * 4];
                    file.seek(SeekFrom::Start(
                        shard.data_start + *offset + (chunk_start as u64) * 4,
                    ))?;
                    file.read_exact(&mut raw).with_context(|| {
                        format!("full-training checkpoint tensor {key} is truncated during restore")
                    })?;
                    let values = raw
                        .chunks_exact(4)
                        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    match role {
                        Role::Weight => entry.write_weight_range(chunk_start, &values)?,
                        Role::First | Role::Second => {
                            entry.buffer(role)?.write_f32_range(chunk_start, &values)?
                        }
                    }
                    // Compare device contents before committing counters. This also
                    // verifies transferred AdamW buffers, including signed zeros.
                    let restored = entry.buffer(role)?.read_f32_range(chunk_start, count)?;
                    ensure!(
                        restored.len() == values.len()
                            && restored
                                .iter()
                                .zip(&values)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "checkpoint GPU readback mismatch for {key} at element {chunk_start}"
                    );
                    tensor_done += (count as u64) * 4;
                    apply_done += (count as u64) * 4;
                    progress(&FullCheckpointProgress {
                        phase: "restore",
                        tensor_index: index,
                        tensor_count: expected_tensors.len(),
                        tensor: key.clone(),
                        bytes_done: total_tensor_bytes + apply_done,
                        bytes_total: total_tensor_bytes * 2,
                    })?;
                    let _ = tensor_done;
                }
            }
        }
        // Commit optimizer metadata only after every tensor was restored.
        for entry in &entries {
            if let Some(shared) = entry.shared.as_ref() {
                let step = if entry.name == "embedding.weight" {
                    manifest.embedding_step
                } else {
                    manifest
                        .embedding_steps
                        .get(&entry.name)
                        .copied()
                        .unwrap_or(manifest.optimizer_step)
                };
                shared.restore_peft_optimizer_step(step);
            }
        }
        drop(entries);
        if let Some(states) = qwen4_sparse_ple_states {
            for (layer_index, state) in states {
                let ple = self
                    .layers
                    .get_mut(layer_index)
                    .and_then(|layer| layer.qwen4_ple.as_mut())
                    .context("Qwen4 sparse PLE layer disappeared during restore")?;
                *ple
                    .sparse_embedding_state
                    .lock()
                    .map_err(|_| anyhow!("Qwen4 sparse PLE optimizer state mutex is poisoned"))? = state;
            }
        }
        if let Some(encoder) = encoder {
            encoder.step = manifest.optimizer_step;
            encoder.dropout_seed = manifest
                .encoder_dropout_seed
                .context("missing encoder seed")?;
            encoder.kernels.bump_wmma_epoch();
        }
        self.step = manifest.optimizer_step;
        self.dropout_seed = manifest.dropout_seed;
        self.set_loss_scaler(manifest.loss_scaler)?;
        self.kernels.bump_wmma_epoch();
        Ok(LoadedFullCheckpoint {
            manifest,
            toc_bytes: total_tensor_bytes,
        })
    }
}

/// One member of the portable full-training checkpoint archive contract.
///
/// The backend derives this set from the validated manifest: the manifest
/// itself, every declared SafeTensors shard and every manifest-declared format
/// extension payload. Desktop and Android archive import/export consume this
/// list instead of keeping their own membership rules.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CheckpointArchiveMember {
    pub name: String,
    pub bytes: Option<u64>,
    pub sha256: Option<String>,
}

fn valid_shard_file_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("model-") else {
        return false;
    };
    let Some((first, second)) = rest
        .strip_suffix(".safetensors")
        .and_then(|value| value.split_once("-of-"))
    else {
        return false;
    };
    !first.is_empty()
        && !second.is_empty()
        && first.len() <= 12
        && second.len() <= 12
        && first.bytes().all(|byte| byte.is_ascii_digit())
        && second.bytes().all(|byte| byte.is_ascii_digit())
}

fn validate_archive_manifest_structure(manifest: &FullTrainingCheckpointManifest) -> Result<()> {
    qwen4_checkpoint::validate_qwen4_sparse_ple_structure(manifest)?;
    ensure!(
        manifest.shards.len() <= 1_000_000,
        "full-training checkpoint declares too many shards"
    );
    let mut names = BTreeSet::new();
    for shard in &manifest.shards {
        ensure!(
            valid_shard_file_name(&shard.file),
            "full-training checkpoint shard name {:?} is not a portable SafeTensors shard name",
            shard.file
        );
        ensure!(
            names.insert(shard.file.as_str()),
            "full-training checkpoint lists shard {} more than once",
            shard.file
        );
        ensure!(
            shard.sha256.len() == 64
                && shard
                    .sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "full-training checkpoint shard {} checksum is invalid",
            shard.file
        );
        ensure!(
            shard.bytes > shard.data_start,
            "full-training checkpoint shard {} has an invalid byte range",
            shard.file
        );
    }
    if let Some(extension) = manifest.qwen4_sparse_ple.as_ref() {
        for layer in &extension.layers {
            ensure!(
                names.insert(layer.file.as_str()),
                "full-training checkpoint archive member {} is declared more than once",
                layer.file
            );
        }
    }
    Ok(())
}

/// Authoritative portable archive member list for a validated manifest.
pub fn full_training_checkpoint_archive_members(
    manifest: &FullTrainingCheckpointManifest,
) -> Result<Vec<CheckpointArchiveMember>> {
    validate_archive_manifest_structure(manifest)?;
    let mut members = vec![CheckpointArchiveMember {
        name: FULL_TRAINING_CHECKPOINT_MANIFEST_FILE.to_owned(),
        bytes: None,
        sha256: None,
    }];
    for shard in &manifest.shards {
        members.push(CheckpointArchiveMember {
            name: shard.file.clone(),
            bytes: Some(shard.bytes),
            sha256: Some(shard.sha256.clone()),
        });
    }
    if let Some(extension) = manifest.qwen4_sparse_ple.as_ref() {
        for layer in &extension.layers {
            members.push(CheckpointArchiveMember {
                name: layer.file.clone(),
                bytes: Some(layer.bytes),
                sha256: Some(layer.sha256.clone()),
            });
        }
    }
    Ok(members)
}

fn sha256_regular_file(path: &Path, label: &str) -> Result<String> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
        "{label} must be a regular file"
    );
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; HASH_BUFFER_BYTES];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex(&digest.finalize()))
}

fn verify_declared_archive_members(
    checkpoint: &Path,
    members: &[CheckpointArchiveMember],
    verify_digests: bool,
) -> Result<()> {
    for member in members {
        let path = checkpoint.join(&member.name);
        let metadata = fs::symlink_metadata(&path).with_context(|| {
            format!(
                "checkpoint archive is missing required member {}",
                member.name
            )
        })?;
        ensure!(
            metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
            "checkpoint archive member {} is not a regular file",
            member.name
        );
        if let Some(bytes) = member.bytes {
            ensure!(
                metadata.len() == bytes,
                "checkpoint archive member {} has {} bytes; expected {bytes}",
                member.name,
                metadata.len()
            );
        }
        if verify_digests {
            if let Some(expected) = member.sha256.as_deref() {
                let actual = sha256_regular_file(&path, &member.name)?;
                ensure!(
                    actual == expected,
                    "checkpoint archive member {} failed SHA-256 integrity verification",
                    member.name
                );
            }
        }
    }
    Ok(())
}

/// Validate every manifest-declared member of a live checkpoint directory:
/// the manifest, declared shards and declared extension payloads must be
/// regular files with the declared sizes and, when requested, SHA-256
/// digests. Local sidecar files kept beside a live checkpoint (for example
/// Android package copies and job metadata) are ignored and never become
/// archive members. Portable archive import must use the strict
/// `validate_full_training_checkpoint_archive_directory` instead.
pub fn validate_live_full_training_checkpoint_archive(
    checkpoint: impl AsRef<Path>,
    verify_digests: bool,
) -> Result<FullTrainingCheckpointManifest> {
    let checkpoint = checkpoint.as_ref();
    let manifest = read_full_training_manifest(checkpoint)?;
    let members = full_training_checkpoint_archive_members(&manifest)?;
    verify_declared_archive_members(checkpoint, &members, verify_digests)?;
    Ok(manifest)
}

/// Validate a directory that is expected to hold exactly one portable
/// full-training archive: manifest, declared shards and declared extension
/// payloads, with no undeclared, duplicate, missing, non-regular or symlinked
/// members. `verify_digests` additionally re-hashes every member whose
/// manifest entry carries a SHA-256.
pub fn validate_full_training_checkpoint_archive_directory(
    checkpoint: impl AsRef<Path>,
    verify_digests: bool,
) -> Result<FullTrainingCheckpointManifest> {
    let checkpoint = checkpoint.as_ref();
    let manifest = read_full_training_manifest(checkpoint)?;
    let members = full_training_checkpoint_archive_members(&manifest)?;
    let required = members
        .iter()
        .map(|member| (member.name.as_str(), member))
        .collect::<BTreeMap<_, _>>();
    let mut found = BTreeSet::new();
    for entry in fs::read_dir(checkpoint)
        .with_context(|| format!("reading checkpoint directory {}", checkpoint.display()))?
    {
        let entry = entry?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| anyhow!("checkpoint archive contains a non-UTF-8 member name"))?;
        let metadata = fs::symlink_metadata(entry.path())?;
        ensure!(
            metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
            "checkpoint archive member {name} is not a regular file"
        );
        ensure!(
            required.contains_key(name.as_str()),
            "undeclared checkpoint archive member {name}"
        );
        ensure!(
            found.insert(name.clone()),
            "duplicate checkpoint archive member {name}"
        );
    }
    verify_declared_archive_members(checkpoint, &members, verify_digests)?;
    Ok(manifest)
}

/// Read and structurally validate a full-training checkpoint manifest without
/// touching any device state.
pub fn read_full_training_manifest(
    checkpoint: impl AsRef<Path>,
) -> Result<FullTrainingCheckpointManifest> {
    let path = checkpoint
        .as_ref()
        .join(FULL_TRAINING_CHECKPOINT_MANIFEST_FILE);
    let bytes = read_limited(
        &path,
        MAX_MANIFEST_BYTES,
        "full-training checkpoint manifest",
    )?;
    let manifest: FullTrainingCheckpointManifest =
        serde_json::from_slice(&bytes).with_context(|| {
            format!(
                "decoding full-training checkpoint manifest {}",
                path.display()
            )
        })?;
    ensure!(
        manifest.kind == FULL_TRAINING_CHECKPOINT_KIND,
        "unsupported full-training checkpoint kind"
    );
    ensure!(
        manifest.format == FULL_TRAINING_CHECKPOINT_FORMAT,
        "unsupported full-training checkpoint format"
    );
    ensure!(
        manifest.schema == FULL_TRAINING_CHECKPOINT_SCHEMA,
        "unsupported full-training checkpoint schema"
    );
    ensure!(
        !manifest.dataset.identity.is_empty(),
        "full-training checkpoint manifest has no dataset identity"
    );
    ensure!(
        manifest.optimizer_step > 0,
        "full-training checkpoint has no completed optimizer step"
    );
    validate_hyper(manifest.hyper)?;
    validate_archive_manifest_structure(&manifest)?;
    Ok(manifest)
}

impl VulkanSeq2SeqTransformer {
    /// A single transaction covers both graphs and the one physical embedding.
    pub fn save_full_training_checkpoint(
        &self,
        path: impl AsRef<Path>,
        options: &FullCheckpointOptions,
        progress: impl FnMut(&FullCheckpointProgress) -> Result<()>,
    ) -> Result<FullCheckpointSummary> {
        self.decoder
            .save_joint(Some(&self.encoder), None, path, options, progress)
    }

    pub fn load_full_training_checkpoint(
        &mut self,
        path: impl AsRef<Path>,
        expected: &FullCheckpointExpectation,
        progress: impl FnMut(&FullCheckpointProgress) -> Result<()>,
    ) -> Result<LoadedFullCheckpoint> {
        if !self
            .decoder
            .shared_embedding
            .shares_identity_with(&self.encoder.shared_embedding)
        {
            self.decoder.share_encoder_embedding(&self.encoder)?;
        }
        self.decoder
            .load_joint(Some(&mut self.encoder), None, path, expected, progress)
    }
}

impl vision::VulkanLlava {
    pub fn save_full_training_checkpoint(
        &self,
        path: impl AsRef<Path>,
        options: &FullCheckpointOptions,
        progress: impl FnMut(&FullCheckpointProgress) -> Result<()>,
    ) -> Result<FullCheckpointSummary> {
        self.language
            .save_joint(None, Some(&self.image), path, options, progress)
    }

    pub fn load_full_training_checkpoint(
        &mut self,
        path: impl AsRef<Path>,
        expected: &FullCheckpointExpectation,
        progress: impl FnMut(&FullCheckpointProgress) -> Result<()>,
    ) -> Result<LoadedFullCheckpoint> {
        self.language
            .load_joint(None, Some(&self.image), path, expected, progress)
    }
}
