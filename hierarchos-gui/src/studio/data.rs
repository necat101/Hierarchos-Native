use crate::chat_template::{
    parse_tokenizer_config, ChatMessage, ChatTemplate, TemplateTokens,
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use hierarchos_vulkan::VulkanTransformerConfig as Config;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use crate::dataset_stream;
pub use crate::dataset_stream::{RowCache, Summary};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use tokenizers::Tokenizer;

pub const MIB: u64 = 1 << 20;
pub fn stamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}
pub fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("Open {}", path.display()))?;
    ensure!(file.metadata()?.is_file(), "Expected a regular file");
    let mut bytes = vec![];
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{} exceeds {} KiB",
        path.display(),
        limit / 1024
    );
    Ok(bytes)
}
pub fn atomic_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("Choose a file")?;
    fs::create_dir_all(parent)?;
    let stage = parent.join(format!(".writing-{}", stamp()));
    let result = (|| -> Result<()> {
        let mut f = File::create_new(&stage)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&stage, path)?;
        Ok(())
    })();
    if result.is_err() {
        // Never leave a staging file behind when the publish rename fails
        // (for example, a read-only destination keeps the original intact).
        let _ = fs::remove_file(&stage);
    }
    result
}
#[cfg(test)]
thread_local! {
    static DISK_OVERRIDE: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
}
/// Test-only controlled storage reading. `Some(None)` means unknown.
#[cfg(test)]
pub fn override_disk(free: Option<u64>) {
    DISK_OVERRIDE.with(|cell| cell.set(Some(free)));
}
#[cfg(test)]
pub fn clear_disk_override() {
    DISK_OVERRIDE.with(|cell| cell.set(None));
}
pub fn disk(path: &Path) -> Option<u64> {
    #[cfg(test)]
    if let Some(override_value) = DISK_OVERRIDE.with(|cell| cell.get()) {
        return override_value;
    }
    let path = path.canonicalize().ok()?;
    sysinfo::Disks::new_with_refreshed_list()
        .iter()
        .filter(|d| {
            path.starts_with(d.mount_point())
                || path
                    .to_string_lossy()
                    .trim_start_matches(r"\\?\")
                    .starts_with(d.mount_point().to_string_lossy().as_ref())
        })
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}
pub fn ram() -> u64 {
    let mut s = sysinfo::System::new();
    s.refresh_memory();
    s.available_memory()
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Shapes {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub num_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
}
#[derive(Clone, Debug, Default)]
pub struct Package {
    pub path: PathBuf,
    pub architecture: String,
    pub bytes: u64,
    pub params: u64,
    pub vocab: usize,
    pub context: usize,
    pub shapes: Shapes,
    pub target: String,
    pub eos: Vec<u32>,
    pub signature: String,
    pub precision: String,
    /// Backend capability: exact full-training checkpoint and resume are
    /// available for this architecture. Derived from `training_capability`.
    pub full_checkpoint: bool,
    pub objective: &'static str,
    pub peft: bool,
    /// Chat template source from `tokenizer_config.json`, only when the
    /// documented template subset parsed it.
    pub chat_template: Option<String>,
    pub template_tokens: TemplateTokens,
    pub template_note: String,
    /// True when weights are stored as SafeTensors shards with an index.
    pub sharded: bool,
    /// Recorded Hugging Face acquisition provenance when the folder carries a
    /// well-formed acquisition manifest.
    pub source_repo: Option<String>,
    pub source_revision: Option<String>,
    pub source_requested: Option<String>,
}
impl Package {
    /// Approximate FP32 working memory. Used before loading in the GUI and for
    /// the admission check in the worker. The same arithmetic serves both.
    pub fn estimate(
        &self,
        seq: usize,
        batch: usize,
        training: Option<&Recipe>,
        stream: bool,
    ) -> u64 {
        let seq = if self.objective == "seq2seq" {
            seq.saturating_add(training.map_or(seq, |r| r.source_seq))
        } else { seq };
        let c = &self.shapes;
        let mode = match training {
            None => crate::estimate::Mode::Inference,
            Some(r) if r.full => crate::estimate::Mode::Full,
            Some(r) => crate::estimate::Mode::Lora { rank: r.rank },
        };
        crate::estimate::working_set_bytes(
            c.vocab,
            c.hidden,
            c.layers,
            c.num_heads,
            c.kv_heads,
            c.head_dim,
            (self.params as u128).saturating_mul(4),
            seq,
            batch,
            stream,
            mode,
        )
    }
    /// Full portable base identity: architecture and SHA-256 of the weights,
    /// config, tokenizer and optional tokenizer_config. The same definition is
    /// used by Android Studio, so adapters verify equivalently on both
    /// platforms. Weights are hashed in bounded chunks.
    pub fn base_identity(
        &self,
        check: impl Fn() -> Result<()>,
    ) -> Result<crate::adapter_identity::BaseIdentity> {
        let hash = |name: &str, limit: u64, required: bool| -> Result<Option<String>> {
            let path = self.path.join(name);
            if !path.exists() {
                ensure!(!required, "Missing regular file {name}");
                return Ok(None);
            }
            ensure!(
                path.symlink_metadata()?.is_file(),
                "{name} must be a regular file"
            );
            let mut file = File::open(&path)?;
            let mut digest = Sha256::new();
            let mut buf = vec![0u8; 256 * 1024];
            let mut total = 0u64;
            loop {
                check()?;
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                total = total.checked_add(n as u64).context("Model size overflow")?;
                ensure!(total <= limit, "{name} exceeds its size limit");
                digest.update(&buf[..n]);
            }
            Ok(Some(format!("{:x}", digest.finalize())))
        };
        let weights = if self.sharded {
            let mut digest = Sha256::new();
            digest.update(b"hierarchos-sharded-weights-v1\0");
            self.hash_sharded_weights(&mut digest, &check)?;
            format!("{:x}", digest.finalize())
        } else {
            hash("model.safetensors", self.bytes, true)?.unwrap()
        };
        Ok(crate::adapter_identity::BaseIdentity {
            architecture: self.architecture.clone(),
            weights,
            config: hash("config.json", 2 * MIB, true)?.unwrap(),
            tokenizer: hash("tokenizer.json", 64 * MIB, true)?.unwrap(),
            tokenizer_config: hash("tokenizer_config.json", MIB, false)?,
        })
    }
    /// Deterministic stream of the shard index and every shard, used for the
    /// portable base identity and the training signature of sharded packages.
    fn hash_sharded_weights(
        &self,
        digest: &mut Sha256,
        check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        let (sharded, shards, index) = weight_layout(&self.path)?;
        ensure!(sharded, "Sharded weight layout expected");
        digest.update(index.as_deref().context("Missing shard index bytes")?);
        let mut remaining = self.bytes;
        let mut buf = vec![0u8; 256 * 1024];
        for shard in &shards {
            check()?;
            digest.update(shard.as_bytes());
            digest.update([0u8]);
            let path = crate::hf_acquisition::safe_join(&self.path, shard).map_err(|e| anyhow!(e))?;
            let mut file = File::open(&path).with_context(|| format!("Open shard {shard}"))?;
            loop {
                check()?;
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                remaining = remaining
                    .checked_sub(n as u64)
                    .with_context(|| format!("Shard {shard} grew. Import the model again."))?;
                digest.update(&buf[..n]);
            }
        }
        ensure!(
            remaining == 0,
            "Sharded weights shrank. Import the model again."
        );
        Ok(())
    }
    /// Check the full base once per training job, outside the UI thread.
    /// Keep the import fast and never duplicate the weights in memory.
    pub fn training_signature(&self, check: impl Fn() -> Result<()>) -> Result<String> {
        if self.path.join("model.safetensors.index.json").exists() {
            let mut digest = Sha256::new().chain_update(self.signature.as_bytes());
            digest.update(b"sharded\0");
            self.hash_sharded_weights(&mut digest, &check)?;
            return Ok(format!("sha256:{:x}", digest.finalize()));
        }
        let path = self.path.join("model.safetensors");
        ensure!(
            path.symlink_metadata()?.is_file(),
            "Reimport a regular weights file"
        );
        let mut file = File::open(path)?;
        let mut digest = Sha256::new().chain_update(self.signature.as_bytes());
        let mut buf = vec![0; 256 * 1024];
        let mut remaining = self.bytes;
        loop {
            check()?;
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            remaining = remaining
                .checked_sub(n as u64)
                .context("Model grew. Import it again.")?;
            digest.update(&buf[..n]);
        }
        ensure!(remaining == 0, "Model shrank. Import it again.");
        Ok(format!("sha256:{:x}", digest.finalize()))
    }
    /// Render a conversation using the template recorded in the inspected
    /// package metadata. Shared with Android through `chat_template.rs`.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let source = self
            .chat_template
            .as_deref()
            .context("This package has no supported chat template. Use raw completion mode.")?;
        let template = ChatTemplate::parse(source).map_err(|e| anyhow!("Chat template: {e}"))?;
        let rendered = template
            .render(messages, add_generation_prompt, &self.template_tokens)
            .map_err(|e| anyhow!("Chat template: {e}"))?;
        ensure!(
            !rendered.trim().is_empty() && rendered.len() <= 4 * MIB as usize,
            "Rendered chat prompt is empty or exceeds 4 MiB"
        );
        Ok(rendered)
    }
}
pub struct Model {
    pub meta: Package,
    pub config: Config,
    pub tokenizer: Tokenizer,
    #[allow(dead_code)]
    pub template: Option<ChatTemplate>,
}
/// Derive the Studio package fields from the authoritative capability report.
/// Shared with the JSON report (`TrainingCapability::to_json_value`) so the
/// desktop GUI cannot drift from the Android/CLI capability shape.
pub(super) fn package_capability_fields(
    capability: &hierarchos_vulkan::training_capability::TrainingCapability,
    architecture: hierarchos_vulkan::VulkanTransformerArchitecture,
) -> (&'static str, bool, bool, String) {
    (
        capability.objectives.first().copied().unwrap_or(""),
        capability.full_resume,
        capability.peft_training(),
        if capability.lora_targets.is_empty() {
            architecture.default_lora_target_module().to_owned()
        } else {
            capability.lora_targets.join(",")
        },
    )
}

/// SafeTensors weight layout of a model folder: either one `model.safetensors`
/// file or a `model.safetensors.index.json` with validated `.safetensors` shards.
/// Returns `(sharded, shard paths in deterministic order, index bytes)`.
pub fn weight_layout(dir: &Path) -> Result<(bool, Vec<String>, Option<Vec<u8>>)> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.symlink_metadata().is_ok() {
        ensure!(
            index_path.symlink_metadata()?.is_file(),
            "model.safetensors.index.json must be a regular file"
        );
        let index_bytes = read(&index_path, 16 * MIB)?;
        // One authoritative duplicate-aware reader with the shared non-empty
        // weight_map invariant for Android, Desktop and HF acquisition
        // planning (`shared/shard_index.rs`).
        let map = crate::shard_index::parse_weight_map_non_empty(&index_bytes)
            .map_err(anyhow::Error::msg)?;
        let mut shards = std::collections::BTreeSet::new();
        for (_, target) in map {
            crate::hf_acquisition::validate_relative_path(&target).map_err(|e| anyhow!(e))?;
            ensure!(
                target.ends_with(".safetensors")
                    && target != "model.safetensors"
                    && target != "model.safetensors.index.json",
                "SafeTensors shard index references unsupported shard '{target}'"
            );
            shards.insert(target);
        }
        return Ok((true, shards.into_iter().collect(), Some(index_bytes)));
    }
    ensure!(
        dir.join("model.safetensors")
            .symlink_metadata()
            .is_ok_and(|m| m.is_file()),
        "Missing regular file model.safetensors (or model.safetensors.index.json with shards)."
    );
    Ok((false, vec!["model.safetensors".to_owned()], None))
}

pub fn inspect(dir: &Path) -> Result<Model> {
    ensure!(dir.is_dir(), "Choose a local Hugging Face model folder");
    for name in ["config.json", "tokenizer.json"] {
        ensure!(
            dir.join(name).symlink_metadata().is_ok_and(|m| m.is_file()),
            "Missing regular file {name}. Use a Hugging Face SafeTensors package."
        );
    }
    let (sharded, shard_paths, index_bytes) = weight_layout(dir)?;
    let config_bytes = read(&dir.join("config.json"), 2 * MIB)?;
    let raw: Value = serde_json::from_slice(&config_bytes)?;
    let config = Config::from_hf_value(&raw)?;
    config.validate()?;
    let capability = hierarchos_vulkan::training_capability::package_training_capability(&config,&raw);
    ensure!(capability.inference || capability.full_training(), "No available workflows");
    ensure!(
        (1..=1_048_576).contains(&config.vocab_size)
            && config.num_layers <= 256
            && config.hidden_size <= 32768
            && config.intermediate_size <= 262144
            && config.num_heads <= 512
            && config.head_dim <= 2048
            && (2..=1_048_576).contains(&config.max_position_embeddings),
        "Model dimensions exceed Studio limits"
    );
    let tok = read(&dir.join("tokenizer.json"), 64 * MIB)?;
    let mut tokenizer = Tokenizer::from_bytes(&tok).map_err(|e| anyhow!("Tokenizer: {e}"))?;
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow!("{e}"))?
        .with_padding(None);
    ensure!(
        tokenizer.get_vocab_size(true) > 0
            && tokenizer
                .get_vocab(true)
                .values()
                .all(|&v| (v as usize) < config.vocab_size),
        "Tokenizer IDs exceed model vocabulary"
    );
    // `tokenizer_config.json` is optional: it carries chat-template text and
    // special-token strings. Missing metadata means raw completion mode.
    let chat = if dir.join("tokenizer_config.json").symlink_metadata().is_ok() {
        ensure!(
            dir.join("tokenizer_config.json")
                .symlink_metadata()?
                .is_file(),
            "tokenizer_config.json must be a regular file"
        );
        let bytes = read(&dir.join("tokenizer_config.json"), MIB)?;
        parse_tokenizer_config(&bytes).map_err(|e| anyhow!("{e}"))?
    } else {
        parse_tokenizer_config(b"{}").map_err(|e| anyhow!("{e}"))?
    };
    let template = chat
        .template
        .as_deref()
        .map(ChatTemplate::parse)
        .transpose()
        .map_err(|e| anyhow!("Chat template: {e}"))?;
    let mut bytes = 0u64;
    let mut params = 0u64;
    let mut dtypes = std::collections::BTreeSet::new();
    let mut header_digest = Sha256::new();
    if sharded {
        header_digest.update(b"sharded\0");
        header_digest.update(index_bytes.as_deref().context("Missing shard index")?);
    }
    for shard in &shard_paths {
        let shard_path = crate::hf_acquisition::safe_join(dir, shard).map_err(|e| anyhow!(e))?;
        let meta = shard_path
            .symlink_metadata()
            .with_context(|| format!("Missing SafeTensors shard {shard}"))?;
        ensure!(
            meta.file_type().is_file(),
            "SafeTensors shard {shard} must be a regular file"
        );
        let shard_bytes = meta.len();
        bytes = bytes.checked_add(shard_bytes).context("Model size overflow")?;
        let mut weights = File::open(&shard_path)?;
        let mut len = [0; 8];
        weights.read_exact(&mut len)?;
        let n = u64::from_le_bytes(len);
        ensure!(
            n <= 16 * MIB && n + 8 < shard_bytes,
            "Invalid SafeTensors header length in {shard}"
        );
        let mut header = vec![0; n as usize];
        weights.read_exact(&mut header)?;
        let tensors: serde_json::Map<String, Value> = serde_json::from_slice(&header)?;
        for (name, t) in &tensors {
            if name == "__metadata__" {
                continue;
            }
            let dtype = t["dtype"].as_str().context("Missing tensor dtype")?;
            dtypes.insert(dtype.to_owned());
            let count = t["shape"]
                .as_array()
                .context("Missing shape")?
                .iter()
                .try_fold(1u64, |a, v| a.checked_mul(v.as_u64()?))
                .context("Invalid shape")?;
            params = params
                .checked_add(count)
                .context("Invalid parameter count")?;
        }
        if sharded {
            header_digest.update(shard.as_bytes());
            header_digest.update([0u8]);
        }
        header_digest.update(&header);
    }
    ensure!(
        params > 0 && params <= bytes.saturating_mul(2),
        "Invalid tensor storage"
    );
    let mut eos: Vec<u32> = vec![];
    if !raw["eos_token_id"].is_null() {
        eos = if raw["eos_token_id"].is_array() {
            serde_json::from_value(raw["eos_token_id"].clone())?
        } else {
            vec![serde_json::from_value(raw["eos_token_id"].clone())?]
        };
        ensure!(
            eos.iter().all(|&id| (id as usize) < config.vocab_size),
            "Invalid EOS token"
        );
    }
    let signature = format!(
        "{:x}",
        Sha256::new()
            .chain_update(&config_bytes)
            .chain_update(&tok)
            .chain_update(header_digest.finalize())
            .finalize()
    );
    let (objective, full_checkpoint, peft, target) =
        package_capability_fields(&capability, config.architecture);
    // Provenance comes only from a well-formed acquisition manifest; a
    // malformed manifest never turns a folder into a remotely acquired model.
    let source = crate::hf_acquisition::read_manifest(dir).ok().flatten();
    let meta = Package {
        path: dir.to_owned(),
        architecture: config.architecture.model_type().into(),
        bytes,
        params,
        vocab: config.vocab_size,
        context: config.max_position_embeddings,
        shapes: Shapes {
            vocab: config.vocab_size,
            hidden: config.hidden_size,
            layers: config.num_layers,
            num_heads: config.num_heads,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            intermediate: config.intermediate_size,
        },
        target,
        eos,
        signature,
        precision: dtypes.into_iter().collect::<Vec<_>>().join(", "),
        full_checkpoint,
        objective,
        peft,
        chat_template: chat.template.clone(),
        template_tokens: chat.tokens.clone(),
        template_note: chat.note.clone(),
        sharded,
        source_repo: source.as_ref().map(|m| m.repository.clone()),
        source_revision: source.as_ref().map(|m| m.resolved_revision.clone()),
        source_requested: source.as_ref().map(|m| m.requested_revision.clone()),
    };
    Ok(Model {
        meta,
        config,
        tokenizer,
        template,
    })
}
impl Package {
    /// Backend reason when LoRA/PEFT is not implemented for this architecture.
    pub fn lora_unavailable(&self) -> Option<&'static str> {
        crate::peft_capability::lora_unavailable_reason(&self.architecture)
            .or_else(|| (!self.peft).then_some("LoRA is unavailable for this objective"))
    }
}
impl Model {
    /// Backend reason when LoRA/PEFT is not implemented for this architecture.
    pub fn lora_unavailable(&self) -> Option<&'static str> {
        self.meta.lora_unavailable()
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with(text, true)
    }
    pub fn encode_with(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        ensure!(
            !text.trim().is_empty() && text.len() <= 4 * MIB as usize,
            "Enter nonblank text up to 4 MiB"
        );
        let e = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| anyhow!("{e}"))?;
        ensure!(
            !e.is_empty() && e.get_ids().iter().all(|&i| (i as usize) < self.meta.vocab),
            "Tokenizer returned missing or incompatible IDs"
        );
        Ok(e.get_ids().to_vec())
    }
    /// Render a conversation with the package chat template. Special tokens
    /// are part of the rendered text, so callers tokenize without additional
    /// special-token insertion.
    #[allow(dead_code)]
    pub fn chat_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let template = self
            .template
            .as_ref()
            .context("This package has no supported chat template. Use raw completion mode.")?;
        let rendered = template
            .render(messages, add_generation_prompt, &self.meta.template_tokens)
            .map_err(|e| anyhow!("Chat template: {e}"))?;
        ensure!(
            !rendered.trim().is_empty() && rendered.len() <= 4 * MIB as usize,
            "Rendered chat prompt is empty or exceeds 4 MiB"
        );
        Ok(rendered)
    }
    pub fn estimate(
        &self,
        seq: usize,
        batch: usize,
        training: Option<&Recipe>,
        stream: bool,
    ) -> u64 {
        self.meta.estimate(seq, batch, training, stream)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Recipe {
    pub source_seq: usize,
    pub field: String,
    pub seq: usize,
    pub batch: usize,
    pub rank: usize,
    pub alpha: usize,
    pub lr: f32,
    pub full: bool,
    pub steps: u32,
    pub interval: u32,
}
impl Default for Recipe {
    fn default() -> Self {
        Self {
            field: "text".into(),
            source_seq: 32,
            seq: 32,
            batch: 1,
            rank: 4,
            alpha: 8,
            lr: 0.0001,
            full: false,
            steps: 10,
            interval: 5,
        }
    }
}
impl Recipe {
    pub fn validate(&self, meta: &Package) -> Result<()> {
        ensure!(
            !self.field.trim().is_empty()
                && (2..=meta.context.min(2048)).contains(&self.seq)
                && (1..=8).contains(&self.batch),
            "Check the field name, batch (1–8) and sequence length (2–2048, within model context)"
        );
        ensure!(
            self.lr > 0.0
                && self.lr <= 0.01
                && (1..=100000).contains(&self.steps)
                && self.interval > 0,
            "Use a learning rate in (0, 0.01], 1–100000 steps and a positive save interval"
        );
        ensure!(
            self.full || ((1..=64).contains(&self.rank) && (1..=256).contains(&self.alpha)),
            "Use rank 1–64 and alpha 1–256"
        );
        Ok(())
    }
}
/// A validated dataset description plus an optional disk-backed index.
/// Records are tokenized on demand; no aggregate record, token or file-size
/// ceiling is applied and the complete dataset never has to fit in memory.
pub struct Dataset {
    pub info: Summary,
    pub source: Option<dataset_stream::Dataset>,
}
impl Dataset {
    pub fn records(&self) -> u64 {
        self.info.valid
    }
    /// Fetch a tokenized row by index from the disk-backed index.
    pub fn row(&self, index: u64, encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>) -> Result<Vec<u32>> {
        self.source
            .as_ref()
            .context("Dataset was validated without a record index")?
            .row(index, encode)
    }
    /// Fetch a row through a bounded token cache without cloning the dataset.
    pub fn row_cached(
        &self,
        cache: &mut dataset_stream::RowCache,
        index: u64,
        encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    ) -> Result<Vec<u32>> {
        cache.get(
            self.source
                .as_ref()
                .context("Dataset was validated without a record index")?,
            index,
            encode,
        )
    }
}
/// Tokenize one dataset text record without the short prompt-input limit.
pub fn encode_record(model: &Model, text: &str) -> Result<Vec<u32>> {
    let encoded = model
        .tokenizer
        .encode(text, true)
        .map_err(|e| anyhow!("{e}"))?;
    let ids = encoded.get_ids().to_vec();
    ensure!(
        !ids.is_empty() && ids.iter().all(|&i| (i as usize) < model.meta.vocab),
        "Tokenizer returned missing or incompatible IDs"
    );
    Ok(ids)
}
/// Scan a reader for validation only. Bounded memory: one record at a time.
pub fn scan(
    reader: impl Read,
    model: &Model,
    r: &Recipe,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Dataset> {
    r.validate(&model.meta)?;
    let options = crate::studio_training::options(&model.meta.path, &model.config, &model.tokenizer, &r.field, r.seq, r.source_seq)?;
    let mut encode = |text: &str| encode_record(model, text);
    let info = dataset_stream::scan_reader(
        reader,
        &options,
        &mut encode,
        &mut check,
        &mut |_, _| {},
    )?;
    Ok(Dataset { info, source: None })
}
pub fn dataset(
    path: &Path,
    model: &Model,
    r: &Recipe,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Dataset> {
    r.validate(&model.meta)?;
    let options = crate::studio_training::options(&model.meta.path, &model.config, &model.tokenizer, &r.field, r.seq, r.source_seq)?;
    let mut encode = |text: &str| encode_record(model, text);
    let source = dataset_stream::Dataset::open(
        path,
        Some(&std::env::temp_dir()),
        options,
        &mut encode,
        &mut check,
        &mut |_, _| {},
    )?;
    let info = source.summary().clone();
    Ok(Dataset {
        info,
        source: Some(source),
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub recipe: Recipe,
    pub model: PathBuf,
    pub signature: String,
    pub dataset: PathBuf,
    pub digest: String,
    #[serde(default)]
    pub records: u64,
    pub step: u32,
    pub loss: f32,
    pub target: String,
    /// Training objective recorded at publication time. Older checkpoints omit it.
    #[serde(default)]
    pub objective: String,
    /// Portable base identity for adapter exports. Older checkpoints have none.
    #[serde(default)]
    pub identity: Option<Value>,
}
pub fn record(path: &Path) -> Result<Record> {
    crate::studio_training::ensure_committed_checkpoint(path)?;
    let rec: Record = serde_json::from_slice(&read(&path.join("studio.json"), 65536)?)?;
    let required: &[&str] = if rec.recipe.full {
        if path
            .join(hierarchos_vulkan::FULL_TRAINING_CHECKPOINT_MANIFEST_FILE)
            .is_file()
        {
            &[
                "config.json",
                "model.safetensors",
                hierarchos_vulkan::FULL_TRAINING_CHECKPOINT_MANIFEST_FILE,
            ]
        } else {
            &["config.json", "model.safetensors"]
        }
    } else {
        &[
            "adapter_model.safetensors",
            "adapter_config.json",
            "hierarchos_adapter_optimizer.safetensors",
        ]
    };
    for name in required {
        ensure!(
            path.join(name)
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0),
            "Incomplete checkpoint · {name}"
        )
    }
    // Discovery authority: a record that names a base-model identity must
    // carry a well-formed identity, and a LoRA checkpoint must carry portable
    // adapter identity metadata for that same base. A checkpoint with corrupt
    // or missing identity metadata is not advertised as a resumable checkpoint.
    if let Some(identity) = rec.identity.as_ref() {
        let base = crate::adapter_identity::BaseIdentity::from_package(identity)
            .context("Checkpoint record has an invalid base identity")?;
        if !rec.recipe.full {
            let portable = path.join(crate::adapter_identity::IDENTITY_FILE);
            let bytes = read(&portable, 1 << 20)
                .context("Checkpoint adapter identity metadata is missing or unreadable")?;
            let meta: Value = serde_json::from_slice(&bytes)
                .context("Checkpoint adapter identity metadata is invalid")?;
            ensure!(
                meta.get("schema").and_then(Value::as_u64)
                    == Some(crate::adapter_identity::SCHEMA)
                    && meta.get("kind").and_then(Value::as_str)
                        == Some(crate::adapter_identity::KIND)
                    && meta.get("format").and_then(Value::as_str)
                        == Some(crate::adapter_identity::FORMAT),
                "Checkpoint adapter identity metadata has an unsupported format"
            );
            let recorded = meta
                .get("base")
                .and_then(|base| crate::adapter_identity::BaseIdentity::from_package(base).ok())
                .context("Checkpoint adapter identity metadata is missing the base identity")?;
            ensure!(
                recorded == base,
                "Checkpoint adapter identity does not match the recorded base model"
            );
        }
    }
    Ok(rec)
}
pub fn library(root: &Path) -> Result<Vec<(PathBuf, Record, u64)>> {
    let mut out = vec![];
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() || !entry.file_name().to_string_lossy().starts_with("step-")
        {
            continue;
        }
        let path = entry.path();
        if let Ok(rec) = record(&path) {
            let bytes = fs::read_dir(&path)?
                .flatten()
                .filter_map(|f| f.metadata().ok())
                .map(|m| m.len())
                .sum();
            out.push((path, rec, bytes));
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0));
    out.truncate(100);
    Ok(out)
}
