//! One Studio contract for dataset admission, batches, Vulkan dispatch and resume.
use crate::adapter_identity::BaseIdentity;
use crate::dataset_stream::{self, Dataset, Options, RowCache};
use anyhow::{anyhow, bail, ensure, Context, Result};
use hierarchos_vulkan::{
    read_full_training_manifest, AdamWHyperParams, FullCheckpointExpectation,
    FullCheckpointOptions, ProductionTextBatch, ProductionTrainingObjective as Objective,
    TrainingDatasetState, VulkanDevice, VulkanSeq2SeqTransformer, VulkanTransformer,
    VulkanTransformerConfig as Config,
};
use hierarchos_vulkan::training_session::{
    checkpoint_content_identity, durable_continuation_compatible, full_checkpoint_manifest_identity,
    graph_compatible, training_state_compatible, CommittedCheckpoint, ContinuationRequest,
    DeviceIdentity, PublicationState, PublicationTracker, SessionIdentity, SessionKeys,
    FAILED_PUBLICATION_PREFIX, PUBLICATION_PENDING_FILE,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

#[derive(Default, Clone, Debug)]
pub enum Schema {
    #[default]
    Causal,
    CausalRecord,
    Masked {
        mask: Option<u32>,
        special: Vec<u32>,
    },
    Image {
        elements: usize,
        features: usize,
        token: u32,
    },
    Pairs {
        source: usize,
        start: u32,
        pad: u32,
    },
}

impl Schema {
    pub fn objective(&self) -> Objective {
        match self {
            Self::Causal | Self::CausalRecord => Objective::CausalLm,
            Self::Image { .. } => Objective::ImageText,
            Self::Masked { .. } => Objective::MaskedLm,
            Self::Pairs { .. } => Objective::Seq2Seq,
        }
    }

    pub fn source_len(&self) -> Option<usize> {
        match self {
            Self::Pairs { source, .. } => Some(*source),
            _ => None,
        }
    }
}

pub fn options(
    dir: &Path,
    config: &Config,
    tok: &Tokenizer,
    field: &str,
    seq: usize,
    source: usize,
) -> Result<Options> {
    let raw: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let report = hierarchos_vulkan::training_capability::package_training_capability(config, &raw);
    let objective = report
        .objectives
        .first()
        .context("No production training objective for this package")?;
    let mut o = Options::new(field, seq, config.vocab_size);
    ensure!(
        (1..=config.max_position_embeddings).contains(&seq),
        "Target length outside model context"
    );
    o.schema = match Objective::parse(objective)? {
        Objective::CausalLm => Schema::CausalRecord,
        Objective::MaskedLm => {
            let path = dir.join("tokenizer_config.json");
            let meta: Value = if path.is_file() {
                serde_json::from_slice(&std::fs::read(path)?)?
            } else {
                Value::Null
            };
            let mask = meta["mask_token"]
                .as_str()
                .or_else(|| meta["mask_token"]["content"].as_str())
                .and_then(|s| tok.token_to_id(s))
                .filter(|&id| (id as usize) < o.vocab);
            let special = tok
                .get_added_tokens_decoder()
                .into_iter()
                .filter_map(|(id, t)| t.special.then_some(id))
                .collect();
            Schema::Masked { mask, special }
        }
        Objective::ImageText => {
            let vision = &raw["vision_config"];
            let side = usize::try_from(
                vision["image_size"]
                    .as_u64()
                    .context("Missing image_size")?,
            )?;
            let patch = usize::try_from(
                vision["patch_size"]
                    .as_u64()
                    .context("Missing patch_size")?,
            )?;
            let elements = side
                .checked_pow(2)
                .and_then(|n| n.checked_mul(3))
                .context("Image geometry overflow")?;
            let features = (side / patch)
                .checked_pow(2)
                .and_then(|n| {
                    n.checked_add(usize::from(raw["vision_feature_select_strategy"] == "full"))
                })
                .context("Patch geometry overflow")?;
            ensure!(
                features < seq && elements <= u32::MAX as usize,
                "Increase sequence length to include {features} image features and text"
            );
            Schema::Image {
                elements,
                features,
                token: raw["image_token_index"]
                    .as_u64()
                    .context("Missing image_token_index")? as u32,
            }
        }
        Objective::Seq2Seq => {
            ensure!(
                (1..=config.max_position_embeddings).contains(&source),
                "Source length outside model context"
            );

            let id = |key: &str| {
                raw[key]
                    .as_u64()
                    .filter(|&v| v < o.vocab as u64)
                    .map(|v| v as u32)
            };
            let start = id("decoder_start_token_id")
                .context("Missing or invalid decoder_start_token_id")?;
            let pad = id("pad_token_id").context("Missing or invalid pad_token_id")?;
            Schema::Pairs { source, start, pad }
        }
    };
    Ok(o)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub inputs: Vec<u32>,
    pub labels: Vec<u32>,
    pub attention: Vec<f32>,
    pub weights: Vec<f32>,
}

impl Text {
    fn padded(n: usize, pad: u32) -> Self {
        Self {
            inputs: vec![pad; n],
            labels: vec![pad; n],
            attention: vec![0.; n],
            weights: vec![0.; n],
        }
    }
    fn copy(&mut self, offset: usize, row: &Text) {
        let range = offset..offset + row.inputs.len();
        self.inputs[range.clone()].copy_from_slice(&row.inputs);
        self.labels[range.clone()].copy_from_slice(&row.labels);
        self.attention[range.clone()].copy_from_slice(&row.attention);
        self.weights[range].copy_from_slice(&row.weights);
    }
    fn batch(&self) -> ProductionTextBatch<'_> {
        ProductionTextBatch {
            input_ids: &self.inputs,
            token_type_ids: None,
            targets: &self.labels,
            attention_mask: &self.attention,
            loss_weights: &self.weights,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Row {
    Causal(Text, usize),
    Masked(Text),
    Image {
        text: Text,
        pixels: Vec<f32>,
    },
    Seq2Seq {
        source: Vec<u32>,
        mask: Vec<f32>,
        decoder: Text,
    },
}

impl Row {
    pub fn tokens(&self) -> usize {
        match self {
            Self::Causal(_, n) => *n,
            Self::Masked(t) | Self::Image { text: t, .. } => t.inputs.len(),
            Self::Seq2Seq {
                source, decoder, ..
            } => source.len() + decoder.inputs.len(),
        }
    }
}

fn binary(v: &Value, key: &str, n: usize) -> Result<Vec<f32>> {
    let Some(value) = v.get(key) else {
        return Ok(vec![1.; n]);
    };
    let mask: Vec<f32> =
        serde_json::from_value(value.clone()).with_context(|| format!("Invalid {key}"))?;
    ensure!(
        mask.len() == n && mask.iter().all(|&w| w == 0. || w == 1.),
        "{key} must contain {n} binary values"
    );
    Ok(mask)
}

pub fn parse(
    bytes: &[u8],
    o: &Options,
    encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
) -> Result<Row> {
    let v: Value = serde_json::from_slice(bytes)?;
    let mut tokens = |key: &str, max: usize| -> Result<Vec<u32>> {
        let ids = if let Some(s) = v[key].as_str() {
            encode(s)?
        } else {
            serde_json::from_value::<Vec<u32>>(v[key].clone())
                .with_context(|| format!("Invalid or missing {key}"))?
        };
        ensure!(
            !ids.is_empty() && ids.len() <= max && ids.iter().all(|&id| (id as usize) < o.vocab),
            "{key} must contain 1 to {max} valid token IDs"
        );
        Ok(ids)
    };
    match &o.schema {
        Schema::Causal => bail!("Use the causal row reader"),
        Schema::CausalRecord => {
            let explicit = v.get("target_ids").is_some();
            let key = if explicit { "input_ids" } else { &o.field };
            let mut inputs = tokens(key, o.seq + usize::from(!explicit))?;
            let source_tokens = inputs.len();
            let labels = if explicit {
                let targets = tokens("target_ids", o.seq)?;
                ensure!(
                    targets.len() == inputs.len(),
                    "target_ids length must equal input_ids"
                );
                targets
            } else {
                dataset_stream::validate_row(&inputs, 0, o)?;
                let y = inputs[1..].to_vec();
                inputs.pop();
                y
            };
            let attention = binary(&v, "attention_mask", inputs.len())?;
            let mut weights = binary(&v, "loss_mask", inputs.len())?;
            for (w, a) in weights.iter_mut().zip(&attention) {
                *w *= a;
            }
            ensure!(weights.contains(&1.), "No supervised causal tokens");
            Ok(Row::Causal(
                Text {
                    inputs,
                    labels,
                    attention,
                    weights,
                },
                source_tokens,
            ))
        }
        Schema::Image {
            elements,
            features,
            token,
        } => {
            let pixels: Vec<f32> = serde_json::from_value(v["pixel_values"].clone())
                .context("Expected flat normalized CHW pixel_values")?;
            ensure!(
                pixels.len() == *elements && pixels.iter().all(|x| x.is_finite()),
                "Expected {elements} finite normalized CHW values"
            );
            let ids = tokens(
                if v.get("input_ids").is_some() {
                    "input_ids"
                } else {
                    &o.field
                },
                o.seq + 1,
            )?;
            let explicit = ids.contains(token);
            let mut inputs = if explicit {
                vec![]
            } else {
                vec![*token; *features]
            };
            inputs.extend(ids);
            ensure!(
                inputs.len() >= 2 && inputs.len() <= o.seq + 1,
                "Image and text exceed sequence length"
            );
            let labels = inputs[1..].to_vec();
            inputs.pop();
            let n = inputs.len();
            let attention = binary(&v, "attention_mask", n)?;
            let modality = binary(&v, "image_mask", *features)?;
            ensure!(
                modality.iter().all(|&x| x == 1.)
                    && inputs.iter().filter(|&x| x == token).count() == *features
                    && inputs
                        .iter()
                        .zip(&attention)
                        .all(|(x, &a)| x != token || a == 1.),
                "All {features} CLIP features must be visible"
            );
            let mut weights = binary(&v, "loss_mask", n)?;
            for i in 0..n {
                if labels[i] == *token || attention[i] == 0. {
                    weights[i] = 0.;
                }
            }
            ensure!(
                weights.contains(&1.),
                "No supervised text after image features"
            );
            Ok(Row::Image {
                text: Text {
                    inputs,
                    labels,
                    attention,
                    weights,
                },
                pixels,
            })
        }
        Schema::Masked { mask, special } => {
            let explicit = v.get("input_ids").is_some();
            let mut inputs = tokens(if explicit { "input_ids" } else { &o.field }, o.seq)?;
            let n = inputs.len();
            let attention = binary(&v, "attention_mask", n)?;
            let mut labels = vec![0; n];
            let mut weights = vec![0.; n];
            if explicit {
                let ids: Vec<i64> = serde_json::from_value(v["labels"].clone())
                    .context("input_ids require labels (-100 to ignore)")?;
                ensure!(ids.len() == n, "labels length must match input_ids");
                for (i, id) in ids.into_iter().enumerate() {
                    if id == -100 {
                        continue;
                    }
                    ensure!(
                        id >= 0 && (id as usize) < o.vocab && attention[i] == 1.,
                        "Invalid or hidden label at position {i}"
                    );
                    labels[i] = id as u32;
                    weights[i] = 1.;
                }
            } else {
                ensure!(
                    v.get("labels").is_none() && v[&o.field].is_string(),
                    "Use input_ids with labels or an unmasked text field"
                );
                let mask=mask.context("Text masking requires a declared tokenizer mask_token. Use input_ids and labels.")?;
                // Stable per-row selection independent of cache hits, epoch and device.
                let mut seed = inputs
                    .iter()
                    .fold(2166136261u32, |h, &id| (h ^ id).wrapping_mul(16777619));
                let mut candidates = Vec::new();
                for i in 0..n {
                    if attention[i] == 1. && inputs[i] != mask && !special.contains(&inputs[i]) {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        candidates.push((seed, i));
                    }
                }
                candidates.sort_unstable();
                let take = (candidates.len() * 15).div_ceil(100);
                for (_, i) in candidates.into_iter().take(take) {
                    labels[i] = inputs[i];
                    inputs[i] = mask;
                    weights[i] = 1.;
                }
            }
            ensure!(weights.contains(&1.), "No supervised masked tokens");
            Ok(Row::Masked(Text {
                inputs,
                labels,
                attention,
                weights,
            }))
        }
        Schema::Pairs { source, start, pad } => {
            let src = tokens(
                if v.get("source_ids").is_some() {
                    "source_ids"
                } else {
                    "source"
                },
                *source,
            )?;
            let mask = binary(&v, "source_attention_mask", src.len())?;
            ensure!(mask.contains(&1.), "All source tokens are hidden");
            let labels = tokens(
                if v.get("target_ids").is_some() {
                    "target_ids"
                } else {
                    "target"
                },
                o.seq,
            )?;
            let n = labels.len();
            let mut inputs = vec![*start];
            inputs.extend_from_slice(&labels[..n - 1]);
            if v.get("decoder_input_ids").is_some() {
                ensure!(
                    tokens("decoder_input_ids", o.seq)? == inputs,
                    "Decoder inputs must be shifted targets with the configured start token"
                );
            }
            let mut attention = binary(&v, "decoder_attention_mask", n)?;
            let mut weights = binary(&v, "loss_mask", n)?;
            for i in 0..n {
                if labels[i] == *pad {
                    weights[i] = 0.;
                    if v.get("decoder_attention_mask").is_none() {
                        attention[i] = 0.;
                    }
                }
                weights[i] *= attention[i];
            }
            ensure!(weights.contains(&1.), "No supervised target tokens");
            Ok(Row::Seq2Seq {
                source: src,
                mask,
                decoder: Text {
                    inputs,
                    labels,
                    attention,
                    weights,
                },
            })
        }
    }
}

pub fn cursor(step: u32, batch: usize, slot: usize, count: u64) -> Result<(u64, u64)> {
    ensure!(
        count > 0 && batch > 0 && slot < batch,
        "Invalid dataset geometry"
    );
    let consumed = (step as u64)
        .checked_mul(batch as u64)
        .and_then(|n| n.checked_add(slot as u64))
        .context("Dataset cursor overflow")?;
    Ok((consumed % count, consumed / count))
}

pub struct Batches {
    cache: RowCache,
    structured: std::collections::VecDeque<(u64, Row)>,
}

impl Default for Batches {
    fn default() -> Self {
        Self {
            cache: RowCache::new(64),
            structured: Default::default(),
        }
    }
}

impl Batches {
    pub fn next(
        &mut self,
        ds: &Dataset,
        step: u32,
        batch: usize,
        encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    ) -> Result<Row> {
        let o = ds.options();
        let n = batch.checked_mul(o.seq).context("Batch overflow")?;
        let mut output = match o.schema {
            Schema::Causal | Schema::CausalRecord => Row::Causal(Text::padded(n, 0), n),
            Schema::Image { .. } => Row::Image {
                text: Text::padded(n, 0),
                pixels: Vec::new(),
            },
            Schema::Masked { .. } => Row::Masked(Text::padded(n, 0)),
            Schema::Pairs { source, pad, .. } => {
                let size = batch.checked_mul(source).context("Source batch overflow")?;
                Row::Seq2Seq {
                    source: vec![pad; size],
                    mask: vec![0.; size],
                    decoder: Text::padded(n, pad),
                }
            }
        };
        for slot in 0..batch {
            let (index, _) = cursor(step, batch, slot, ds.records())?;
            if let (Schema::Causal, Row::Causal(t, _)) = (&o.schema, &mut output) {
                let ids = self.cache.get(ds, index, encode)?;
                dataset_stream::fill_batch_row(
                    &ids,
                    slot,
                    o.seq,
                    &mut t.inputs,
                    &mut t.labels,
                    &mut t.attention,
                )?;
                t.weights.copy_from_slice(&t.attention);
                continue;
            }
            if let Row::Image { text, pixels } = &mut output {
                let Row::Image {
                    text: row,
                    pixels: values,
                } = ds.structured_row(index, encode)?
                else {
                    bail!("Missing image")
                };
                text.copy(slot * o.seq, &row);
                pixels.extend(values);
                continue;
            }
            let row = if let Some((_, r)) = self.structured.iter().find(|(k, _)| *k == index) {
                r.clone()
            } else {
                let r = ds.structured_row(index, encode)?;
                if self.structured.len() >= 64 {
                    self.structured.pop_front();
                }
                self.structured.push_back((index, r.clone()));
                r
            };
            match (&mut output, row) {
                (Row::Causal(t, _), Row::Causal(r, _)) | (Row::Masked(t), Row::Masked(r)) => {
                    t.copy(slot * o.seq, &r)
                }
                (
                    Row::Seq2Seq {
                        source,
                        mask,
                        decoder,
                    },
                    Row::Seq2Seq {
                        source: src,
                        mask: m,
                        decoder: r,
                    },
                ) => {
                    let offset = slot * o.schema.source_len().unwrap();
                    source[offset..offset + src.len()].copy_from_slice(&src);
                    mask[offset..offset + m.len()].copy_from_slice(&m);
                    decoder.copy(slot * o.seq, &r);
                }
                _ => bail!("Record does not match the selected objective"),
            }
        }
        Ok(output)
    }
}

/// Canonical PEFT task metadata for a production training objective.
///
/// Causal decoder training records `CAUSAL_LM`; masked-LM training on a
/// bidirectional encoder records `FEATURE_EXTRACTION`. This is the single
/// objective-aware metadata rule used by both Studio applications.
pub fn lora_task_type(config: &Config) -> &'static str {
    if config.uses_causal_attention() {
        "CAUSAL_LM"
    } else {
        "FEATURE_EXTRACTION"
    }
}

/// One shared objective-aware LoRA configuration for Desktop Studio and the
/// Android job layer. Targets, rank, alpha and `fan_in_fan_out` come from the
/// backend capability helper so both platforms attach identical adapters and
/// export identical metadata.
pub fn lora_config(
    config: &Config,
    rank: usize,
    alpha: usize,
) -> Result<hierarchos_vulkan::VulkanTransformerLoraConfig> {
    ensure!(
        hierarchos_vulkan::training_capability::supports_lora_attachment(config),
        "The selected objective does not support LoRA attachment"
    );
    let targets =
        hierarchos_vulkan::training_capability::default_lora_target_modules(config.architecture);
    let fan_in_fan_out = targets.len() == 1 && targets[0] == "c_attn";
    let mut cfg = hierarchos_vulkan::VulkanTransformerLoraConfig::causal_lm(
        rank,
        alpha,
        targets,
        fan_in_fan_out,
    )?;
    cfg.task_type = lora_task_type(config).into();
    Ok(cfg)
}

/// Bounded process-wide cache of frozen-base fingerprints. Each entry holds
/// only an opaque verified cache entry created by the training graph; it never
/// retains tensors, graphs or optimizer state. The cache key is the graph's
/// authoritative cache slot (verified package signature, config, precision
/// policy, base-mutation epoch and eligibility), so an ineligible
/// configuration never stores or consults an entry and a mutated or replaced
/// base can never alias an older digest.
const LORA_FINGERPRINT_CACHE_CAPACITY: usize = 4;
static LORA_BASE_FINGERPRINT_CACHE: Mutex<Vec<(String, hierarchos_vulkan::BaseFingerprintCache)>> =
    Mutex::new(Vec::new());

fn lock_lora_fingerprint_cache(
) -> std::sync::MutexGuard<'static, Vec<(String, hierarchos_vulkan::BaseFingerprintCache)>> {
    LORA_BASE_FINGERPRINT_CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Return the memoized frozen-base fingerprint for an authoritative cache
/// slot, if present and valid. A malformed or mismatched entry is treated as
/// absent.
pub fn cached_lora_base_fingerprint(
    slot: &str,
) -> Option<hierarchos_vulkan::BaseFingerprintCache> {
    let cache = lock_lora_fingerprint_cache();
    cache
        .iter()
        .find(|(key, entry)| key == slot && entry.is_valid_for(slot))
        .map(|(_, entry)| entry.clone())
}

/// Remember a frozen-base fingerprint for an authoritative cache slot. The
/// cache is bounded; re-inserting refreshes recency and older entries are
/// evicted. Entries that do not validate for their slot are refused.
pub fn remember_lora_base_fingerprint(
    slot: &str,
    entry: hierarchos_vulkan::BaseFingerprintCache,
) {
    if !entry.is_valid_for(slot) {
        return;
    }
    let mut cache = lock_lora_fingerprint_cache();
    cache.retain(|(key, _)| key != slot);
    cache.insert(0, (slot.to_owned(), entry));
    cache.truncate(LORA_FINGERPRINT_CACHE_CAPACITY);
}

/// Drop every memoized fingerprint (session/model release). The entries
/// are tiny, but releasing them keeps invalidation semantics explicit.
pub fn clear_lora_base_fingerprint_cache() {
    lock_lora_fingerprint_cache().clear();
}

pub fn signature(base: &BaseIdentity) -> Result<String> {
    for digest in [&base.weights, &base.config, &base.tokenizer]
        .into_iter()
        .chain(base.tokenizer_config.iter())
    {
        ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid base package SHA-256"
        );
    }
    // Fixed field ordering even when serde_json's preserve_order feature differs.
    Ok(serde_json::to_string(
        &base
            .to_json()
            .as_object()
            .unwrap()
            .iter()
            .collect::<std::collections::BTreeMap<_, _>>(),
    )?)
}

pub struct Contract<'a> {
    pub dataset: &'a Dataset,
    pub batch: usize,
    pub signature: &'a str,
    pub hyper: AdamWHyperParams,
}

impl Contract<'_> {
    fn hyper(&self) -> [f32; 5] {
        let h = self.hyper;
        [h.lr, h.beta1, h.beta2, h.eps, h.weight_decay]
    }
    fn state(&self, step: u32) -> Result<TrainingDatasetState> {
        let count = self.dataset.records();
        let (cursor, epoch) = cursor(step, self.batch, 0, count)?;
        Ok(TrainingDatasetState {
            identity: self.dataset.summary().digest.clone(),
            records: count,
            cursor,
            epoch,
            order_seed: None,
            field: Some(self.dataset.options().field.clone()),
        })
    }
    fn expected(&self, path: &Path) -> Result<FullCheckpointExpectation> {
        let m = read_full_training_manifest(path).context(
            "Exact resume requires hierarchos_full_training.json and all optimizer shards",
        )?;
        let id = m
            .base_model_identity
            .context("Legacy checkpoint has no base identity. Exact resume is unavailable.")?;
        ensure!(
            id.starts_with('{'),
            "Legacy checkpoint lacks portable base digests. Exact resume is unavailable."
        );
        ensure!(
            id == self.signature,
            "Checkpoint base weights, config or tokenizer differ"
        );
        let o = self.dataset.options();
        ensure!(
            m.objective == o.schema.objective().as_str()
                && m.batch_size == self.batch
                && m.seq_len == o.seq
                && m.encoder_seq_len == o.schema.source_len(),
            "Checkpoint objective or sequence geometry differs"
        );
        ensure!(
            m.dataset == self.state(m.optimizer_step)?,
            "Dataset digest, field, sample order or cursor differs"
        );
        ensure!(m.rng.sample_seed.is_none() && m.rng.extra.is_null() && m.scheduler.is_none()
            && m.loss_scaler.is_none() && m.wmma_mode.as_deref()==Some("off"),
            "This Studio workflow requires deterministic file order, constant AdamW and FP32 execution");
        Ok(FullCheckpointExpectation {
            dataset_identity: Some(m.dataset.identity),
            hyper: Some(self.hyper()),
            base_model_identity: Some(id),
            optimizer_step: Some(m.optimizer_step),
        })
    }
}

/// Deterministic training-mode identity for the resident training session.
///
/// The Studio path trains in FP32 without a loss scaler or gradient
/// accumulation and uses the fixed Philox dropout seed. Those values still
/// enter the state key, so a graph with an enabled scaler, accumulation or a
/// different seed can never continue state through the exact resident path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionMode {
    pub dropout_seed: u32,
    pub gradient_accumulation: u32,
    pub loss_scaler: bool,
    pub precision: &'static str,
}

/// Default deterministic dropout seed of a fresh Vulkan Transformer graph
/// (`DEFAULT_TRANSFORMER_DROPOUT_SEED` in hierarchos-vulkan). A fresh Studio
/// graph is verified against this mode after construction.
pub const STUDIO_DROPOUT_SEED: u32 = 0x4849_4552;

pub fn studio_session_mode() -> SessionMode {
    SessionMode {
        dropout_seed: STUDIO_DROPOUT_SEED,
        gradient_accumulation: 1,
        loss_scaler: false,
        precision: "fp32",
    }
}

pub enum Trainer {
    Text(Box<VulkanTransformer>),
    Pair(VulkanSeq2SeqTransformer),
    Image(Box<hierarchos_vulkan::VulkanLlava>),
}
impl Trainer {
    pub fn open(
        device: VulkanDevice,
        path: &Path,
        config: &Config,
        ds: &Dataset,
        batch: usize,
        streamed: bool,
        attention_forward_policy: hierarchos_vulkan::AttentionForwardPolicy,
    ) -> Result<Self> {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("graph.open");
        let o = ds.options();
        {
            let _config_phase =
                hierarchos_vulkan::profile::PhaseGuard::enter("graph.open.model_config");
            let raw: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
            let report =
                hierarchos_vulkan::training_capability::package_training_capability(config, &raw);
            ensure!(
                report.objectives.contains(&o.schema.objective().as_str()),
                "Objective not available for this model"
            );
        }
        if matches!(o.schema, Schema::Image { .. }) {
            ensure!(!streamed, "Image training requires resident parameters");
            Ok(Self::Image(Box::new(
                hierarchos_vulkan::VulkanLlava::from_hf_package(device, path, batch, o.seq, batch)?,
            )))
        } else if let Some(source) = o.schema.source_len() {
            ensure!(!streamed, "Seq2seq requires resident parameters");
            Ok(Self::Pair(
                VulkanSeq2SeqTransformer::from_hf_package_with_batch_size(
                    device, path, batch, source, o.seq,
                )?,
            ))
        } else {
            let graph = if streamed {
                VulkanTransformer::from_hf_package_with_streamed_parameters(
                    device,
                    path,
                    config.clone(),
                    batch,
                    o.seq,
                )?
            } else {
                VulkanTransformer::from_hf_package_with_config_and_attention_policy(
                    device,
                    path,
                    config.clone(),
                    batch,
                    o.seq,
                    attention_forward_policy,
                )?
            };
            Ok(Self::Text(Box::new(graph)))
        }
    }
    pub fn text(&mut self) -> Result<&mut VulkanTransformer> {
        match self {
            Self::Text(g) => Ok(g),
            _ => bail!("LoRA is unavailable for this objective"),
        }
    }
    pub fn enable_lora(&mut self, rank: usize, alpha: usize) -> Result<usize> {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("enable_lora");
        let g = self.text()?;
        let cfg = lora_config(g.config(), rank, alpha)?;
        let count = g.enable_lora(cfg, 42)?;
        ensure!(count > 0, "LoRA did not attach to any parameters");
        Ok(count)
    }
    pub fn step(&self) -> u32 {
        match self {
            Self::Text(g) => g.step(),
            Self::Image(g) => g.step(),
            Self::Pair(g) => g.decoder().step(),
        }
    }
    pub fn update(&mut self, row: &Row, hyper: AdamWHyperParams) -> Result<f32> {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("optimizer_step");
        let before = self.step();
        let result = match (self, row) {
            (Self::Image(g), Row::Image { text: t, pixels }) => {
                g.train_step(
                    &t.inputs,
                    &t.attention,
                    pixels,
                    &t.labels,
                    &t.weights,
                    hyper,
                )?
                .text
            }
            (Self::Text(g), Row::Causal(t, _)) => {
                g.train_production_step(Objective::CausalLm, &t.batch(), hyper)?
            }
            (Self::Text(g), Row::Masked(t)) => {
                g.train_production_step(Objective::MaskedLm, &t.batch(), hyper)?
            }
            (
                Self::Pair(g),
                Row::Seq2Seq {
                    source,
                    mask,
                    decoder: t,
                },
            ) => g.train_seq2seq_step(
                source,
                mask,
                &t.inputs,
                &t.attention,
                &t.labels,
                &t.weights,
                hyper,
            )?,
            _ => bail!("Training graph and batch objective differ"),
        };
        ensure!(
            before.checked_add(1) == Some(result.step)
                && result.loss.is_finite()
                && result.supervised_tokens > 0,
            "Vulkan optimizer did not commit a finite supervised update"
        );
        Ok(result.loss)
    }
    pub fn restore(
        &mut self,
        path: &Path,
        c: &Contract,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<u32> {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("full_checkpoint_restore");
        let expected = c.expected(path)?;
        let loaded = match self {
            Self::Text(g) => g.load_full_training_checkpoint(path, &expected, |_| check())?,
            Self::Image(g) => g.load_full_training_checkpoint(path, &expected, |_| check())?,
            Self::Pair(g) => g.load_full_training_checkpoint(path, &expected, |_| check())?,
        };
        ensure!(
            self.step() == loaded.manifest.optimizer_step,
            "Optimizer metadata mismatch"
        );
        Ok(self.step())
    }
    pub fn save(&self, path: &Path, c: &Contract) -> Result<()> {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("full_checkpoint_save");
        let mut options = FullCheckpointOptions::new(c.state(self.step())?, c.hyper());
        options.rng.dropout_seed = match self {
            Self::Text(g) => g.dropout_seed(),
            Self::Image(g) => g.dropout_seed(),
            Self::Pair(g) => g.decoder().dropout_seed(),
        };
        options.base_model_identity = Some(c.signature.to_string());
        match self {
            Self::Text(g) => g.save_full_training_checkpoint(path, &options, |_| Ok(()))?,
            Self::Image(g) => g.save_full_training_checkpoint(path, &options, |_| Ok(()))?,
            Self::Pair(g) => g.save_full_training_checkpoint(path, &options, |_| Ok(()))?,
        };
        Ok(())
    }
    pub fn export(&self, source: &Path, stage: &Path) -> Result<()> {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("full_checkpoint_export");
        match self {
            Self::Text(g) => g.export_hf_package(source, stage),
            Self::Image(g) => g.export_hf_package(source, stage),
            Self::Pair(g) => g.export_hf_package(source, stage),
        }
    }
}

impl Trainer {
    /// True when an adapter is attached to the text graph.
    pub fn has_lora(&self) -> bool {
        self.lora_config().is_some()
    }
    /// Attached adapter configuration, when this trainer is a text graph with
    /// LoRA. Other objectives do not use the persistent training session.
    pub fn lora_config(&self) -> Option<&hierarchos_vulkan::VulkanTransformerLoraConfig> {
        match self {
            Self::Text(graph) => graph.lora_config(),
            _ => None,
        }
    }
    /// Monotone base mutation count; non-text variants fail closed with the
    /// maximum value so the session never treats them as unmutated.
    pub fn base_mutation_epoch(&self) -> u64 {
        match self {
            Self::Text(graph) => graph.base_mutation_epoch(),
            _ => u64::MAX,
        }
    }
    /// Deterministic training-mode state derived from the live graph. Only
    /// decoder-only text graphs define it; seq2seq, image and other paths
    /// keep their existing correct nonresident implementations.
    pub fn session_mode(&self) -> Result<SessionMode> {
        match self {
            Self::Text(graph) => {
                let scaler = graph.loss_scaler_state()?;
                let (loss_scaler, gradient_accumulation) = match scaler {
                    Some(state) => (true, state.accumulation_steps.max(1)),
                    None => (false, 1),
                };
                Ok(SessionMode {
                    dropout_seed: graph.dropout_seed(),
                    gradient_accumulation,
                    loss_scaler,
                    precision: "fp32",
                })
            }
            _ => bail!("Training session mode is only defined for decoder-only text graphs"),
        }
    }
    /// Only decoder-only text graphs in the deterministic Studio mode
    /// participate in exact resident continuation. Loss scaling, gradient
    /// accumulation and non-default dropout seeds stay on the authoritative
    /// restore path.
    pub fn session_reusable(&self) -> bool {
        self.session_mode()
            .is_ok_and(|mode| mode == studio_session_mode())
    }
    pub fn text_ref(&self) -> Result<&VulkanTransformer> {
        match self {
            Self::Text(graph) => Ok(graph),
            _ => bail!("LoRA is unavailable for this objective"),
        }
    }
}

/// Capacity-one owner of the resident training session.
///
/// The session owns the training graph, its device, the authoritative graph
/// and state keys, the last committed checkpoint, and the publication state
/// boundary. It is taken by a job only when the graph key matches; the job
/// returns it only after all steps completed and any checkpoint was published
/// and verified. A stale, failed, cancelled or invalidated session is dropped
/// at a safe boundary before another graph is built.
pub struct ResidentTraining {
    trainer: Trainer,
    device: VulkanDevice,
    keys: SessionKeys,
    committed: Option<CommittedCheckpoint>,
    publication: PublicationTracker,
}

impl ResidentTraining {
    pub fn new(trainer: Trainer, device: VulkanDevice, keys: SessionKeys) -> Self {
        Self {
            trainer,
            device,
            keys,
            committed: None,
            publication: PublicationTracker::committed(),
        }
    }
    pub fn keys(&self) -> &SessionKeys {
        &self.keys
    }
    pub fn graph_key(&self) -> &str {
        &self.keys.graph
    }
    pub fn state_key(&self) -> &str {
        &self.keys.state
    }
    pub fn trainer(&self) -> &Trainer {
        &self.trainer
    }
    pub fn trainer_mut(&mut self) -> &mut Trainer {
        &mut self.trainer
    }
    pub fn step(&self) -> u32 {
        self.trainer.step()
    }
    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }
    pub fn publication_state(&self) -> PublicationState {
        self.publication.state()
    }
    pub fn committed(&self) -> Option<&CommittedCheckpoint> {
        self.committed.as_ref()
    }

    /// Fresh LoRA adapter attachment is safe only on an unmutated text graph
    /// with no adapter and no committed job state.
    pub fn can_attach_fresh_adapter(&self) -> bool {
        self.trainer.session_reusable()
            && !self.trainer.has_lora()
            && self.trainer.base_mutation_epoch() == 0
            && self.trainer.step() == 0
            && self.publication.is_committed()
            && self.committed.is_none()
    }

    /// Authoritative adapter/optimizer restoration can reuse an unmutated
    /// text graph only when no adapter is attached (the engine rejects
    /// loading a second adapter under the same name).
    pub fn can_restore_adapter_state(&self) -> bool {
        self.trainer.session_reusable()
            && !self.trainer.has_lora()
            && self.trainer.base_mutation_epoch() == 0
    }

    /// Full-training restoration overwrites weights and optimizer state, so a
    /// plain text graph may be reused even after mutations as long as no
    /// adapter is attached.
    pub fn can_restore_full(&self) -> bool {
        self.trainer.session_reusable() && !self.trainer.has_lora()
    }

    /// A fresh full-training job needs an unmutated graph at step zero.
    pub fn can_run_fresh_full(&self) -> bool {
        self.can_attach_fresh_adapter()
    }

    /// Exact in-memory continuation requires the retained state to match the
    /// requested on-disk checkpoint content, the same job state identity, the
    /// same step, and a clean committed publication state.
    pub fn exact_continuation(&self, request: &ContinuationRequest<'_>) -> bool {
        durable_continuation_compatible(
            self.committed.as_ref(),
            Some(&self.keys.state),
            self.trainer.step(),
            self.trainer.base_mutation_epoch(),
            !self.publication.is_committed(),
            request,
        )
    }

    /// True only when this session's live graph is in the requested
    /// deterministic training mode and its publication boundary is clean.
    pub fn eligible_for_job_mode(&self, mode: SessionMode) -> bool {
        self.publication_is_committed()
            && self
                .trainer
                .session_mode()
                .is_ok_and(|actual| actual == mode)
    }

    /// True only when the last publication committed cleanly.
    pub fn publication_is_committed(&self) -> bool {
        self.publication.is_committed()
    }

    /// Adopt the requested job's keys after a graph-compatible session was
    /// prepared for it (authoritative restore, fresh adapter attach, or exact
    /// hit). The graph key must match. Any earlier committed checkpoint is
    /// cleared because durable continuation is re-established only at the next
    /// verified publication.
    pub fn adopt_job_state(&mut self, keys: SessionKeys) -> Result<()> {
        ensure!(
            graph_compatible(Some(&self.keys.graph), &keys.graph),
            "Training session graph key mismatch"
        );
        ensure!(
            self.publication.is_committed(),
            "Training session publication state is not clean"
        );
        self.keys = keys;
        self.committed = None;
        Ok(())
    }

    /// Commit one optimizer step through the publication boundary. A failed
    /// step leaves the publication state terminal so the session is dropped
    /// instead of reused.
    pub fn update(&mut self, row: &Row, hyper: AdamWHyperParams) -> Result<f32> {
        if let Err(error) = self.publication.begin_step() {
            return Err(error);
        }
        match self.trainer.update(row, hyper) {
            Ok(loss) => {
                if let Err(error) = self.publication.finish_step() {
                    self.publication.fail();
                    return Err(error);
                }
                Ok(loss)
            }
            Err(error) => {
                self.publication.fail();
                Err(error)
            }
        }
    }

    /// Enter the checkpoint serialization phase before writing staged files.
    pub fn begin_publication(&mut self) -> Result<()> {
        self.publication.begin_serialization()
    }

    /// Verify a completed publication and commit the new continuation state.
    /// `identity` must be read from the published checkpoint directory; the
    /// in-memory state matches it only after all steps completed and the
    /// staged directory was atomically published. The committed step is read
    /// from the trainer, and completeness must match the training mode, so a
    /// caller cannot advertise a state the session does not hold.
    pub fn commit_publication(&mut self, identity: String, complete_content: bool) -> Result<()> {
        let step = self.trainer.step();
        if complete_content != self.trainer.has_lora() {
            self.fail_publication();
            bail!("Checkpoint completeness does not match the training mode");
        }
        let result = (|| -> Result<()> {
            self.publication.verify_publication()?;
            self.publication.commit()?;
            Ok(())
        })();
        if let Err(error) = result {
            self.fail_publication();
            return Err(error);
        }
        self.committed = Some(CommittedCheckpoint {
            content_identity: identity,
            complete_content,
            step,
            state_key: self.keys.state.clone(),
            base_mutation_epoch: self.trainer.base_mutation_epoch(),
        });
        Ok(())
    }

    /// Mark publication as failed and invalidate any in-memory committed
    /// identity. A failed publication can never leave stale exact-hit state
    /// behind: the session must be discarded or re-restored, and continuation
    /// requires a clean committed publication state again.
    pub fn fail_publication(&mut self) {
        self.committed = None;
        self.publication.fail();
    }
}

/// Minimal publication target used by the shared staged-publication owner.
/// [`ResidentTraining`] implements it in production; tests exercise the same
/// orchestration path with a deterministic in-memory target and injected
/// failures.
pub trait PublicationCommit {
    fn begin_publication(&mut self) -> Result<()>;
    fn commit_publication(&mut self, identity: String, complete_content: bool) -> Result<()>;
    fn fail_publication(&mut self);
}

impl PublicationCommit for ResidentTraining {
    fn begin_publication(&mut self) -> Result<()> {
        ResidentTraining::begin_publication(self)
    }
    fn commit_publication(&mut self, identity: String, complete_content: bool) -> Result<()> {
        ResidentTraining::commit_publication(self, identity, complete_content)
    }
    fn fail_publication(&mut self) {
        ResidentTraining::fail_publication(self);
    }
}

#[cfg(any(test, feature = "diagnostics"))]
pub(crate) mod publication_faults {
    use anyhow::{bail, Result};
    #[cfg(test)]
    use std::cell::Cell;
    use std::sync::Mutex;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PublicationFault {
        Begin,
        Serialize,
        Manifest,
        /// Simulated failure inside the manifest file write itself: partial
        /// manifest output is written before the error is returned.
        ManifestWrite,
        StagingVerify,
        Rename,
        Verify,
        Commit,
        Cleanup,
        VerifyThenCleanup,
        RollbackRename,
        RollbackRenameThenCleanup,
        MarkerRemoval,
        MarkerVerify,
        MarkerVerifyThenStuck,
        MarkerRestore,
        MarkerRestoreThenStuck,
        /// Marker verification, marker restoration, rollback, removal and the
        /// quarantine rename all fail: the worst-case combined failure.
        MarkerRestoreThenStuckQuarantine,
        CancelBeforeRename,
        CancelAfterRename,
        /// Cancellation arrives at serialization start; serialization still
        /// runs and the pre-rename cancellation check rejects publication.
        CancelDuringSerialize,
        /// Cancellation arrives after the verified commit and marker removal.
        CancelAfterCommit,
    }

    // Host tests isolate faults per test thread. The Android checks build runs
    // every request on a fresh worker thread, so the diagnostic capability
    // keeps one process-wide armed fault that the real publication consumes.
    #[cfg(test)]
    thread_local! {
        static FAULT: Cell<Option<PublicationFault>> = const { Cell::new(None) };
    }
    #[cfg(all(not(test), feature = "diagnostics"))]
    static FAULT: Mutex<Option<PublicationFault>> = Mutex::new(None);

    fn current() -> Option<PublicationFault> {
        #[cfg(test)]
        {
            FAULT.with(|slot| slot.get())
        }
        #[cfg(all(not(test), feature = "diagnostics"))]
        {
            *FAULT.lock().unwrap_or_else(|error| error.into_inner())
        }
    }

    fn store(fault: Option<PublicationFault>) {
        #[cfg(test)]
        {
            FAULT.with(|slot| slot.set(fault));
        }
        #[cfg(all(not(test), feature = "diagnostics"))]
        {
            *FAULT.lock().unwrap_or_else(|error| error.into_inner()) = fault;
        }
    }

    /// Real native cancellation signal registered by the Android checks build
    /// so a publication boundary fault cancels the actual active job.
    static CANCELLATION_HOOK: Mutex<Option<fn()>> = Mutex::new(None);

    pub fn set_cancel_hook(hook: Option<fn()>) {
        *CANCELLATION_HOOK
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = hook;
    }

    pub fn fire_cancel_hook() {
        let hook = *CANCELLATION_HOOK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(hook) = hook {
            hook();
        }
    }

    pub fn set(fault: Option<PublicationFault>) {
        store(fault);
    }

    pub fn take(expected: PublicationFault) -> Result<()> {
        let armed = current();
        let hit = match armed {
            Some(current) if current == expected => {
                store(None);
                true
            }
            // Verify fails first, then the cleanup of the post-rename output
            // also fails once when the hook is consumed by cleanup_fault().
            Some(PublicationFault::VerifyThenCleanup)
                if expected == PublicationFault::Verify =>
            {
                true
            }
            // Marker verification fails after the marker was removed; the
            // fault stays armed so rollback and cleanup also fail, leaving the
            // destination to prove the marker-restoration invariant.
            Some(
                PublicationFault::MarkerVerifyThenStuck
                | PublicationFault::MarkerRestoreThenStuck
                | PublicationFault::MarkerRestoreThenStuckQuarantine,
            ) if expected == PublicationFault::MarkerVerify =>
            {
                true
            }
            Some(
                PublicationFault::MarkerRestoreThenStuck
                | PublicationFault::MarkerRestoreThenStuckQuarantine,
            ) if expected == PublicationFault::MarkerRestore =>
            {
                true
            }
            Some(PublicationFault::MarkerRestore)
                if expected == PublicationFault::MarkerRestore =>
            {
                store(None);
                true
            }
            _ => false,
        };
        if hit {
            bail!("injected publication fault: {expected:?}");
        }
        Ok(())
    }

    pub fn cleanup_fault() -> bool {
        let armed = current();
        if matches!(
            armed,
            Some(
                PublicationFault::Cleanup
                    | PublicationFault::VerifyThenCleanup
                    | PublicationFault::RollbackRenameThenCleanup
                    | PublicationFault::MarkerVerifyThenStuck
                    | PublicationFault::MarkerRestoreThenStuck
            )
        ) {
            store(None);
            true
        } else if matches!(
            armed,
            Some(PublicationFault::MarkerRestoreThenStuckQuarantine)
        ) {
            // The combined-failure fault stays armed through cleanup so
            // `quarantine_fault()` can fail the final rename as well.
            true
        } else {
            false
        }
    }

    /// Injected failure of the quarantine rename attempted after marker
    /// restoration, rollback and removal all failed.
    pub fn quarantine_fault() -> bool {
        if matches!(
            current(),
            Some(PublicationFault::MarkerRestoreThenStuckQuarantine)
        ) {
            store(None);
            true
        } else {
            false
        }
    }

    /// Injected failure of the post-rename rollback move back to staging. The
    /// one-shot variant fails only the rollback move; the chained variant also
    /// fails the fallback removal so the unverified destination stays on disk
    /// (with its pending marker) for discovery/restore rejection controls.
    pub fn rollback_rename_fault() -> bool {
        match current() {
            Some(PublicationFault::RollbackRename) => {
                store(None);
                true
            }
            Some(PublicationFault::RollbackRenameThenCleanup)
            | Some(PublicationFault::MarkerVerifyThenStuck)
            | Some(PublicationFault::MarkerRestoreThenStuck)
            | Some(PublicationFault::MarkerRestoreThenStuckQuarantine) => true,
            _ => false,
        }
    }

    /// Deterministic diagnostic hook for the cancel-before-rename boundary.
    /// It consumes the fault and fires the real native cancellation signal at
    /// the exact point where the real cancel check runs before rename.
    pub fn take_cancel_before_rename() -> bool {
        if current() == Some(PublicationFault::CancelBeforeRename) {
            store(None);
            true
        } else {
            false
        }
    }

    /// Deterministic diagnostic hook for cancellation requested during
    /// serialization: fires the real native cancel signal at serialization
    /// start, while serialization still runs to its real boundary check.
    pub fn take_cancel_during_serialize() -> bool {
        if current() == Some(PublicationFault::CancelDuringSerialize) {
            store(None);
            true
        } else {
            false
        }
    }

    /// Deterministic test hook for the cancel-between-rename-and-verify
    /// boundary. It consumes the fault and reports cancellation exactly where
    /// the real cancel check runs after rename.
    pub fn take_cancel_after_rename() -> bool {
        if current() == Some(PublicationFault::CancelAfterRename) {
            store(None);
            true
        } else {
            false
        }
    }

    /// Deterministic diagnostic hook for a cancellation that arrives after the
    /// verified commit and pending-marker removal. The commit must stay valid.
    pub fn take_cancel_after_commit() -> bool {
        if current() == Some(PublicationFault::CancelAfterCommit) {
            store(None);
            true
        } else {
            false
        }
    }
}

/// Arm or clear one real-publication fault for the Android checks build. The
/// production build compiles this function out; the regular native contains no
/// fault parser or injection hook.
#[cfg(feature = "diagnostics")]
pub fn set_diagnostic_publication_fault(name: &str) -> Result<bool> {
    use publication_faults::PublicationFault as Fault;
    let fault = match name {
        "none" | "clear" => None,
        "begin" => Some(Fault::Begin),
        "serialize" => Some(Fault::Serialize),
        "manifest" => Some(Fault::Manifest),
        "manifest_write" => Some(Fault::ManifestWrite),
        "staging_verify" => Some(Fault::StagingVerify),
        "rename" => Some(Fault::Rename),
        "verify" => Some(Fault::Verify),
        "commit" => Some(Fault::Commit),
        "cleanup" => Some(Fault::Cleanup),
        "verify_then_cleanup" => Some(Fault::VerifyThenCleanup),
        "marker_removal" => Some(Fault::MarkerRemoval),
        "marker_verify" => Some(Fault::MarkerVerify),
        "marker_restore_then_stuck" => Some(Fault::MarkerRestoreThenStuck),
        "marker_restore_then_stuck_quarantine" => Some(Fault::MarkerRestoreThenStuckQuarantine),
        "cancel_during_serialize" => Some(Fault::CancelDuringSerialize),
        "cancel_before_rename" => Some(Fault::CancelBeforeRename),
        "cancel_after_rename" => Some(Fault::CancelAfterRename),
        "cancel_after_commit" => Some(Fault::CancelAfterCommit),
        other => bail!("Unknown diagnostic publication fault {other:?}"),
    };
    publication_faults::set(fault);
    Ok(fault.is_some())
}

/// Register the real native cancellation hook for diagnostics-only publication
/// boundary cancellation faults.
#[cfg(feature = "diagnostics")]
pub fn set_diagnostic_publication_cancel_hook(hook: Option<fn()>) {
    publication_faults::set_cancel_hook(hook);
}

#[cfg(any(test, feature = "diagnostics"))]
fn injected_fault(fault: publication_faults::PublicationFault) -> Result<()> {
    publication_faults::take(fault)
}

fn remove_publication_directory(path: &Path) -> Result<()> {
    #[cfg(any(test, feature = "diagnostics"))]
    {
        if publication_faults::cleanup_fault() {
            bail!("injected publication fault: Cleanup");
        }
    }
    match std::fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(anyhow!(
            "removing failed checkpoint path {}: {error}",
            path.display()
        )),
    }
}

fn check_staging_entries(directory: &Path, entries: &mut usize) -> Result<()> {
    for entry in std::fs::read_dir(directory)
        .with_context(|| format!("Reading checkpoint staging directory {}", directory.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path)?;
        let kind = metadata.file_type();
        ensure!(
            !kind.is_symlink(),
            "Checkpoint staging contains a symbolic link: {}",
            path.display()
        );
        if kind.is_dir() {
            check_staging_entries(&path, entries)?;
        } else {
            ensure!(
                kind.is_file(),
                "Checkpoint staging contains a non-regular entry: {}",
                path.display()
            );
            ensure!(metadata.len() > 0, "Checkpoint staging contains an empty file");
            *entries += 1;
        }
    }
    Ok(())
}

/// Optional platform cancellation-timeline observer. Android native installs
/// this once so publication boundaries are recorded on the same monotonic
/// clock as its job lifecycle. Other platforms leave it unset.
static TIMELINE_OBSERVER: std::sync::OnceLock<fn(&'static str)> = std::sync::OnceLock::new();

/// Install the platform monotonic-stage observer once.
pub fn set_timeline_observer(observer: fn(&'static str)) {
    let _ = TIMELINE_OBSERVER.set(observer);
}

#[inline]
pub(crate) fn timeline_mark(stage: &'static str) {
    if let Some(observer) = TIMELINE_OBSERVER.get() {
        observer(stage);
    }
}

/// Verify the staged checkpoint before it is renamed into place: regular
/// non-empty files, no symlinks, every required member present.
pub fn verify_staged_checkpoint(stage: &Path, required: &[&str]) -> Result<()> {
    let metadata = std::fs::symlink_metadata(stage)
        .with_context(|| format!("Missing checkpoint staging directory {}", stage.display()))?;
    ensure!(
        metadata.file_type().is_dir() && !metadata.file_type().is_symlink(),
        "Checkpoint staging path is not a regular directory"
    );
    for name in required {
        let path = stage.join(name);
        let metadata = std::fs::symlink_metadata(&path)
            .with_context(|| format!("Incomplete checkpoint staging · missing {name}"))?;
        ensure!(
            metadata.file_type().is_file(),
            "Incomplete checkpoint staging · {name} is not a regular file"
        );
        ensure!(
            metadata.len() > 0,
            "Incomplete checkpoint staging · {name} is empty"
        );
    }
    let mut entries = 0usize;
    check_staging_entries(stage, &mut entries)?;
    ensure!(entries > 0, "Checkpoint staging directory is empty");
    Ok(())
}

/// Reject a checkpoint directory that still carries the pending-publication
/// marker. Discovery and restore call this before treating a directory as a
/// committed checkpoint, so an unverified or failed publication can never be
/// restored even when filesystem cleanup did not remove it.
pub fn ensure_committed_checkpoint(directory: &Path) -> Result<()> {
    hierarchos_vulkan::training_session::ensure_publication_committed(directory)
}

/// Clear the pending-publication marker as the final filesystem publication
/// step and confirm it is definitely absent. `removed` records that the
/// marker file was deleted, so any later failure can restore it before
/// rollback and keep a leftover destination undiscoverable.
fn clear_publication_marker(destination: &Path, removed: &mut bool) -> Result<()> {
    #[cfg(any(test, feature = "diagnostics"))]
    if let Err(error) = injected_fault(publication_faults::PublicationFault::MarkerRemoval) {
        return Err(error.context("Clearing checkpoint publication marker failed"));
    }
    std::fs::remove_file(destination.join(PUBLICATION_PENDING_FILE))
        .context("Clearing checkpoint publication marker failed")?;
    *removed = true;
    #[cfg(any(test, feature = "diagnostics"))]
    if let Err(error) = injected_fault(publication_faults::PublicationFault::MarkerVerify) {
        return Err(error.context("Verifying checkpoint publication marker removal failed"));
    }
    hierarchos_vulkan::training_session::ensure_publication_committed(destination)
        .context("Verifying checkpoint publication marker removal failed")?;
    Ok(())
}

/// Typed marker for a controlled stop that aborted a checkpoint publication.
///
/// A cancellation before the rename or between the rename and the verified
/// commit rolls back the unverified destination and keeps any earlier
/// committed checkpoint; a cancellation after the verified commit leaves that
/// checkpoint valid. The marker lets the UI report a cancellation instead of a
/// failure without parsing error text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicationCancellation {
    /// The stop arrived before the staged directory was renamed into place.
    BeforePublish,
    /// The stop arrived after the rename and before the published checkpoint
    /// was verified and committed. The unverified destination is rolled back.
    AfterRename,
}

impl std::fmt::Display for PublicationCancellation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforePublish => write!(f, "Checkpoint publication cancelled before publish"),
            Self::AfterRename => write!(f, "Checkpoint publication cancelled after rename"),
        }
    }
}

impl std::error::Error for PublicationCancellation {}

impl PublicationCancellation {
    fn into_error(self) -> anyhow::Error {
        anyhow::Error::new(self)
    }
}

/// Classify a controlled publication cancellation carried by an error chain.
/// Returns `None` for every failure that is not a publication cancellation.
pub fn publication_cancellation(error: &anyhow::Error) -> Option<PublicationCancellation> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<PublicationCancellation>())
        .copied()
}

/// Typed marker for an ordinary cancellation at a safe boundary (before the
/// next optimizer step, between phases, during model acquisition or import).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserCancellation;

impl std::fmt::Display for UserCancellation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Stopped at a safe boundary")
    }
}

impl std::error::Error for UserCancellation {}

/// Authoritative record of a checkpoint whose publication was verified and
/// committed by [`publish_checkpoint`]. Only a checkpoint reported here may be
/// exposed to consumers as committed; an unverified publication never builds
/// this record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopCheckpoint {
    /// Published checkpoint directory.
    pub path: String,
    /// Verified content identity returned by the publication verification.
    pub identity: String,
    /// True when the published checkpoint carries exact optimizer state and
    /// therefore permits direct continuation.
    pub optimizer_committed: bool,
    /// True when the identity covers the complete published content.
    pub complete_content: bool,
}

/// Typed marker for a stop at a safe optimizer boundary after the checkpoint of
/// `last_saved_step` was verified and committed, or (with `checkpoint: None`)
/// after an uncommitted stop whose output must not be treated as a committed
/// checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeBoundaryStop {
    pub last_saved_step: u64,
    /// Optimizer steps completed by the stopped job.
    pub steps_completed: u64,
    /// Present only when publication was verified and committed.
    pub checkpoint: Option<StopCheckpoint>,
}

impl std::fmt::Display for SafeBoundaryStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Stopped at a safe boundary · last saved step {}",
            self.last_saved_step
        )
    }
}

impl std::error::Error for SafeBoundaryStop {}

/// Typed marker for a thermal-pause stop. The variant exists in the shared
/// stop-reason contract so a thermal policy can report a controlled pause
/// without being classified as a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThermalPauseStop;

impl std::fmt::Display for ThermalPauseStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Paused at a safe boundary for thermal relief")
    }
}

impl std::error::Error for ThermalPauseStop {}

/// Typed marker for a thermal hard-stop stop. The variant exists in the shared
/// stop-reason contract so a hard stop is never reported as an execution
/// failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThermalHardStop;

impl std::fmt::Display for ThermalHardStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Stopped by a thermal hard stop")
    }
}

impl std::error::Error for ThermalHardStop {}

/// Typed reason a Studio job stopped before normal completion. The UI classifies
/// job outcomes through this contract; it never parses error text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The user cancelled at a safe boundary before the next step or phase.
    UserCancellation,
    /// The job stopped after a verified checkpoint at an optimizer boundary.
    SafeBoundaryStop,
    /// Checkpoint publication was cancelled before or after the rename.
    PublicationCancellation(PublicationCancellation),
    /// A thermal pause policy paused the job at a safe boundary.
    ThermalPause,
    /// A thermal hard-stop policy stopped the job.
    HardStop,
}

impl StopReason {
    /// Stable machine label for receipts.
    pub const fn label(self) -> &'static str {
        match self {
            Self::UserCancellation => "user_cancellation",
            Self::SafeBoundaryStop => "safe_boundary_stop",
            Self::PublicationCancellation(_) => "publication_cancellation",
            Self::ThermalPause => "thermal_pause",
            Self::HardStop => "hard_stop",
        }
    }

    /// Stable machine terminal outcome for receipts.
    pub const fn terminal_outcome(self) -> &'static str {
        match self {
            Self::UserCancellation | Self::SafeBoundaryStop | Self::PublicationCancellation(_) => {
                "cancelled"
            }
            Self::ThermalPause => "paused",
            Self::HardStop => "stopped",
        }
    }

    /// True when the stop pauses the job at a safe boundary for later resume.
    pub const fn paused(self) -> bool {
        matches!(self, Self::ThermalPause)
    }

    /// True when the stop policy permits automatic resume after the pause
    /// condition clears. Only a thermal pause permits automatic resume.
    pub const fn automatic_resume_permitted(self) -> bool {
        matches!(self, Self::ThermalPause)
    }
}

/// Single authoritative constructor for an ordinary user cancellation stop.
pub fn user_cancellation() -> anyhow::Error {
    anyhow::Error::new(UserCancellation)
}

/// Single authoritative constructor for an uncommitted safe-boundary stop at
/// `last_saved_step`. Its output is never exposed as a committed checkpoint.
pub fn safe_boundary_stop(last_saved_step: u64) -> anyhow::Error {
    safe_boundary_stop_uncommitted(last_saved_step, 0)
}

/// Uncommitted safe-boundary stop that records the optimizer steps completed
/// by the stopped job. The output is not a verified committed checkpoint.
pub fn safe_boundary_stop_uncommitted(last_saved_step: u64, steps_completed: u64) -> anyhow::Error {
    anyhow::Error::new(SafeBoundaryStop {
        last_saved_step,
        steps_completed,
        checkpoint: None,
    })
}

/// Single authoritative constructor for a safe-boundary stop after the
/// checkpoint at `last_saved_step` was verified and committed.
pub fn committed_safe_boundary_stop(
    last_saved_step: u64,
    steps_completed: u64,
    checkpoint: StopCheckpoint,
) -> anyhow::Error {
    anyhow::Error::new(SafeBoundaryStop {
        last_saved_step,
        steps_completed,
        checkpoint: Some(checkpoint),
    })
}

/// Single authoritative constructor for a thermal-pause stop.
pub fn thermal_pause_stop() -> anyhow::Error {
    anyhow::Error::new(ThermalPauseStop)
}

/// Single authoritative constructor for a thermal hard-stop.
pub fn thermal_hard_stop() -> anyhow::Error {
    anyhow::Error::new(ThermalHardStop)
}

/// Classify the typed stop reason carried by an error chain. Returns `None` for
/// every genuine execution failure. Text is never inspected.
pub fn stop_reason(error: &anyhow::Error) -> Option<StopReason> {
    for cause in error.chain() {
        if let Some(publication) = cause.downcast_ref::<PublicationCancellation>() {
            return Some(StopReason::PublicationCancellation(*publication));
        }
        if cause.downcast_ref::<SafeBoundaryStop>().is_some() {
            return Some(StopReason::SafeBoundaryStop);
        }
        if cause.downcast_ref::<UserCancellation>().is_some() {
            return Some(StopReason::UserCancellation);
        }
        if cause.downcast_ref::<ThermalPauseStop>().is_some() {
            return Some(StopReason::ThermalPause);
        }
        if cause.downcast_ref::<ThermalHardStop>().is_some() {
            return Some(StopReason::HardStop);
        }
    }
    None
}

/// True when an error is a controlled stop (any [`StopReason`]) rather than an
/// execution failure. The caller still gates on the job's cancellation signal
/// so a stopped context and a real failure are never conflated.
pub fn is_controlled_stop(error: &anyhow::Error) -> bool {
    stop_reason(error).is_some()
}

/// Typed safe-boundary stop carried by an error chain, if any. Consumers read
/// step counts and committed checkpoint data only from this typed record.
pub fn safe_boundary(error: &anyhow::Error) -> Option<&SafeBoundaryStop> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<SafeBoundaryStop>())
}

/// Result of a verified, committed checkpoint publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedCheckpoint {
    /// Verified content identity that was committed to the session.
    pub identity: String,
    /// True when the identity covers the complete published content.
    pub complete_content: bool,
}

/// The single authoritative checkpoint publication sequence used by Android
/// and Desktop.
///
/// 1. begin the session publication boundary;
/// 2. serialize checkpoint files into the staging directory;
/// 3. write the checkpoint manifest;
/// 4. verify the staged content;
/// 5. rename into place;
/// 6. verify the published content identity;
/// 7. commit the session identity.
///
/// Any failure marks the session publication terminal, removes the staged and
/// (if already renamed) published directory, keeps any earlier checkpoint
/// untouched and returns the error including cleanup failures. A cancellation
/// that arrives during serialization or between rename and verified commit
/// aborts the new publication the same way; a cancellation already pending
/// before serialization begins still lets the completed step publish, and a
/// verified commit stays committed. Test-only fault injection is compiled only
/// under `cfg(test)` and never changes production behavior.
#[allow(clippy::too_many_arguments)]
pub fn publish_checkpoint<S: PublicationCommit>(
    session: &mut S,
    stage: &Path,
    destination: &Path,
    cancelled: impl Fn() -> bool,
    serialize: impl FnOnce(&mut S, &Path) -> Result<()>,
    write_manifest: impl FnOnce(&Path) -> Result<()>,
    verify_staged: impl FnOnce(&Path) -> Result<()>,
    verify_published: impl FnOnce(&Path) -> Result<(String, bool)>,
) -> Result<PublishedCheckpoint> {
    ensure!(
        stage != destination,
        "Checkpoint staging path equals its destination"
    );
    ensure!(
        !destination.exists(),
        "Checkpoint destination already exists"
    );
    // A new publication to a destination name clears any stale failed-
    // publication record from an earlier attempt whose directory is now gone.
    hierarchos_vulkan::training_session::clear_failed_publication_record(destination);
    let cancelled_before = cancelled();
    #[cfg(any(test, feature = "diagnostics"))]
    if let Err(error) = injected_fault(publication_faults::PublicationFault::Begin) {
        session.fail_publication();
        return Err(error.context("Checkpoint serialization cannot start"));
    }
    if let Err(error) = session.begin_publication() {
        session.fail_publication();
        return Err(error.context("Checkpoint serialization cannot start"));
    }
    let mut renamed = false;
    let mut marker_removed = false;
    let mut published: Option<PublishedCheckpoint> = None;
    let result = (|| -> Result<()> {
        timeline_mark("publication.start");
        #[cfg(any(test, feature = "diagnostics"))]
        injected_fault(publication_faults::PublicationFault::Serialize)?;
        timeline_mark("publication.serialize_start");
        #[cfg(any(test, feature = "diagnostics"))]
        if publication_faults::take_cancel_during_serialize() {
            publication_faults::fire_cancel_hook();
        }
        serialize(session, stage).context("Checkpoint serialization failed")?;
        timeline_mark("publication.serialize_end");
        #[cfg(any(test, feature = "diagnostics"))]
        injected_fault(publication_faults::PublicationFault::Manifest)?;
        #[cfg(any(test, feature = "diagnostics"))]
        if let Err(error) = injected_fault(publication_faults::PublicationFault::ManifestWrite) {
            // The manifest write itself failed after a partial file reached the
            // staging directory. The real transaction must remove the staging
            // directory and never publish the destination.
            let _ = std::fs::write(stage.join("android.json"), b"{\"partial\":");
            return Err(error.context("Checkpoint manifest file write failed"));
        }
        write_manifest(stage).context("Checkpoint manifest serialization failed")?;
        #[cfg(any(test, feature = "diagnostics"))]
        injected_fault(publication_faults::PublicationFault::StagingVerify)?;
        verify_staged(stage).context("Checkpoint staging verification failed")?;
        // The marker travels with the directory through the rename and is
        // cleared only after verified publication and session commit.
        std::fs::write(
            stage.join(PUBLICATION_PENDING_FILE),
            b"pending publication\n",
        )
        .context("Writing checkpoint publication marker failed")?;
        #[cfg(any(test, feature = "diagnostics"))]
        if publication_faults::take_cancel_before_rename() {
            publication_faults::fire_cancel_hook();
        }
        if !cancelled_before && cancelled() {
            return Err(PublicationCancellation::BeforePublish.into_error());
        }
        #[cfg(any(test, feature = "diagnostics"))]
        injected_fault(publication_faults::PublicationFault::Rename)?;
        std::fs::rename(stage, destination).context("Checkpoint publication rename failed")?;
        renamed = true;
        #[cfg(any(test, feature = "diagnostics"))]
        if publication_faults::take_cancel_after_rename() {
            publication_faults::fire_cancel_hook();
            return Err(PublicationCancellation::AfterRename.into_error());
        }
        if !cancelled_before && cancelled() {
            return Err(PublicationCancellation::AfterRename.into_error());
        }
        #[cfg(any(test, feature = "diagnostics"))]
        injected_fault(publication_faults::PublicationFault::Verify)?;
        timeline_mark("publication.verify_start");
        let (identity, complete_content) = verify_published(destination)
            .context("Checkpoint publication verification failed")?;
        timeline_mark("publication.verify_end");
        #[cfg(any(test, feature = "diagnostics"))]
        injected_fault(publication_faults::PublicationFault::Commit)?;
        // The session commit is the in-memory continuation transition. Any
        // failure before the marker is cleared marks publication failed and
        // clears any committed identity (`fail_publication` below).
        let identity = {
            session
                .commit_publication(identity.clone(), complete_content)
                .context("Checkpoint publication commit failed")?;
            identity
        };
        let committed_record = PublishedCheckpoint {
            identity,
            complete_content,
        };
        // The publication becomes discoverable as a committed checkpoint only
        // here, after verification and the session commit. Clearing the marker
        // is the final filesystem step and is verified fail-closed. If it
        // fails, `fail_publication` invalidates the in-memory committed state
        // and rollback removes or re-marks the destination.
        clear_publication_marker(destination, &mut marker_removed)?;
        published = Some(committed_record);
        #[cfg(any(test, feature = "diagnostics"))]
        if publication_faults::take_cancel_after_commit() {
            // A cancellation that arrives after the verified commit and marker
            // removal fires the real native stop signal. The commit stays valid
            // and the caller returns the committed checkpoint; only resident
            // retention is suppressed.
            publication_faults::fire_cancel_hook();
        }
        Ok(())
    })();
    if let Err(error) = result {
        // Invalidate first: a failed publication must never leave a committed
        // exact-hit identity in memory.
        session.fail_publication();
        let mut cleanup_errors = Vec::new();
        let mut marker_restore_failed = false;
        // If the marker was already deleted before a later failure (marker
        // verification or any future post-removal step), restore it before
        // any rollback so a destination that survives a failed cleanup is
        // never discoverable. Failure to restore is reported in cleanup_errors
        // and triggers the quarantine fallback below if rollback/removal fail.
        if marker_removed && destination.is_dir() {
            let restore = (|| -> std::io::Result<()> {
                #[cfg(any(test, feature = "diagnostics"))]
                if let Err(error) =
                    injected_fault(publication_faults::PublicationFault::MarkerRestore)
                {
                    return Err(std::io::Error::new(std::io::ErrorKind::Other, error.to_string()));
                }
                std::fs::write(
                    destination.join(PUBLICATION_PENDING_FILE),
                    b"pending publication\n",
                )
            })();
            if let Err(restore) = restore {
                marker_restore_failed = true;
                cleanup_errors.push(format!(
                    "restoring checkpoint publication marker: {restore}"
                ));
            }
        }
        if renamed {
            // Move the unverified output out of the discoverable destination
            // path first, so even a cleanup failure cannot leave a failed
            // publication at the final checkpoint path. Should this rollback
            // move fail, the destination still carries the pending marker,
            // which discovery and restore reject even if removal also fails.
            #[cfg(any(test, feature = "diagnostics"))]
            let rollback_injected = publication_faults::rollback_rename_fault();
            #[cfg(not(any(test, feature = "diagnostics")))]
            let rollback_injected = false;
            let rolled_back = if rollback_injected {
                Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    "injected publication fault: RollbackRename",
                ))
            } else {
                std::fs::rename(destination, stage)
            };
            match rolled_back {
                Ok(()) => {
                    renamed = false;
                }
                Err(move_error) => {
                    cleanup_errors.push(format!(
                        "moving unverified checkpoint out of destination: {move_error}"
                    ));
                    if let Err(cleanup) = remove_publication_directory(destination) {
                        cleanup_errors.push(format!("{cleanup:#}"));
                    } else {
                        renamed = false;
                    }
                }
            }
        }
        if renamed && marker_restore_failed && destination.exists() {
            // Marker restoration, rollback and removal all failed. Move the
            // unverified directory to a hidden quarantine name so it cannot
            // remain markerless at the destination path or be discovered as a
            // checkpoint. If that rename also fails, the publication falls
            // back to fail-closed records: an in-process poison and a durable
            // hidden guard file beside the destination, both rejected by
            // direct restore. No filesystem guarantee is possible when every
            // mutation fails; the cleanup error reports the limitation.
            {
                let mut quarantined = false;
                #[cfg(any(test, feature = "diagnostics"))]
                let quarantine_injected = publication_faults::quarantine_fault();
                #[cfg(not(any(test, feature = "diagnostics")))]
                let quarantine_injected = false;
                if quarantine_injected {
                    cleanup_errors.push(
                        "quarantining failed checkpoint publication: injected publication fault: QuarantineRename"
                            .to_string(),
                    );
                } else {
                    let base = destination
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("checkpoint");
                    for attempt in 0..8u32 {
                        let quarantine = destination.with_file_name(format!(
                            "{FAILED_PUBLICATION_PREFIX}{base}-{}-{attempt}",
                            std::process::id()
                        ));
                        match std::fs::rename(destination, &quarantine) {
                            Ok(()) => {
                                renamed = false;
                                quarantined = true;
                                cleanup_errors.push(format!(
                                    "quarantined failed checkpoint publication at {}",
                                    quarantine.display()
                                ));
                                break;
                            }
                            Err(quarantine_error) if attempt == 7 => {
                                cleanup_errors.push(format!(
                                    "quarantining failed checkpoint publication: {quarantine_error}"
                                ));
                            }
                            Err(_) => {}
                        }
                    }
                }
                if !quarantined {
                    hierarchos_vulkan::training_session::poison_failed_publication(destination);
                    let guard = hierarchos_vulkan::training_session::
                        failed_publication_guard_path(destination);
                    match std::fs::write(
                        &guard,
                        b"failed checkpoint publication could not be cleaned up\n",
                    ) {
                        Ok(()) => cleanup_errors.push(format!(
                            "recorded durable failed-publication guard at {}",
                            guard.display()
                        )),
                        Err(guard_error) => cleanup_errors.push(format!(
                            "recording durable failed-publication guard failed: {guard_error}"
                        )),
                    }
                }
            }
        } else if !renamed {
            // The destination is confirmed gone; drop any stale record.
            hierarchos_vulkan::training_session::clear_failed_publication_record(destination);
        }
        if !renamed {
            if let Err(cleanup) = remove_publication_directory(stage) {
                cleanup_errors.push(format!("{cleanup:#}"));
            }
        }
        timeline_mark("publication.end");
        if cleanup_errors.is_empty() {
            return Err(error);
        }
        return Err(error.context(format!(
            "Checkpoint publication cleanup failed: {}",
            cleanup_errors.join("; ")
        )));
    }
    timeline_mark("publication.end");
    hierarchos_vulkan::training_session::clear_failed_publication_record(destination);
    published.context("Checkpoint publication finished without a committed record")
}

struct TrainingSlotState {
    session: Option<ResidentTraining>,
    builds: u64,
    graph_hits: u64,
    exact_state_hits: u64,
    restores: u64,
    rebuilds: u64,
    invalidations: u64,
    last_invalidation: Option<&'static str>,
}

static TRAINING_SLOT: Mutex<TrainingSlotState> = Mutex::new(TrainingSlotState {
    session: None,
    builds: 0,
    graph_hits: 0,
    exact_state_hits: 0,
    restores: 0,
    rebuilds: 0,
    invalidations: 0,
    last_invalidation: None,
});

fn lock_training_slot() -> std::sync::MutexGuard<'static, TrainingSlotState> {
    TRAINING_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Take the retained session when its graph key matches the requested graph.
/// A retained session with a different graph key is invalidated and dropped
/// before another graph is built, so two large graphs are never retained at
/// once. The returned session is owned by the caller; it returns to the slot
/// only through [`retain_resident_training`].
pub fn take_resident_training(keys: &SessionKeys) -> Option<ResidentTraining> {
    let removed = {
        let mut slot = lock_training_slot();
        let candidate = slot.session.take();
        match candidate {
            Some(session) if graph_compatible(Some(&session.keys.graph), &keys.graph) => {
                slot.graph_hits += 1;
                Some((session, true))
            }
            Some(session) => {
                let _ = session;
                slot.rebuilds += 1;
                slot.invalidations += 1;
                slot.last_invalidation = Some("graph key mismatch");
                Some((session, false))
            }
            None => None,
        }
    };
    match removed {
        Some((session, true)) => Some(session),
        Some((session, false)) => {
            drop(session);
            None
        }
        None => None,
    }
}

/// Take the retained session only when it also matches the requested
/// deterministic training mode. An ineligible retained session is dropped and
/// counted as an invalidation before any new graph is built.
pub fn take_resident_training_for_job(
    keys: &SessionKeys,
    mode: SessionMode,
) -> Option<ResidentTraining> {
    let session = take_resident_training(keys)?;
    if session.eligible_for_job_mode(mode) {
        return Some(session);
    }
    {
        let mut slot = lock_training_slot();
        slot.invalidations += 1;
        slot.last_invalidation = Some("training mode ineligible");
    }
    drop(session);
    None
}

pub fn note_training_graph_build() {
    lock_training_slot().builds += 1;
}

pub fn note_training_restore() {
    lock_training_slot().restores += 1;
}

pub fn note_training_exact_state_hit() {
    lock_training_slot().exact_state_hits += 1;
}

/// Return a session to the capacity-one slot. Any previously retained session
/// (there should be none) is dropped first.
pub fn retain_resident_training(session: ResidentTraining) {
    let mut slot = lock_training_slot();
    if slot.session.is_some() {
        slot.invalidations += 1;
        slot.last_invalidation = Some("replaced");
    }
    let previous = slot.session.replace(session);
    drop(previous);
}

/// Drop the retained training session at a safe job boundary.
pub fn invalidate_training_session() -> bool {
    invalidate_training_session_with_reason("explicit invalidate")
}

pub fn invalidate_training_session_with_reason(reason: &'static str) -> bool {
    let taken = {
        let mut slot = lock_training_slot();
        let session = slot.session.take();
        if session.is_some() {
            slot.invalidations += 1;
            slot.last_invalidation = Some(reason);
        }
        session
    };
    #[cfg(feature = "diagnostics")]
    let captured = taken.as_ref().map(|session| {
        (
            session.device.diagnostic_pre_drop_snapshot().ok(),
            session.device.diagnostic_weak_observation(),
            hierarchos_vulkan::diagnostic_device_teardown_count(),
        )
    });
    let released = taken.is_some();
    drop(taken);
    #[cfg(feature = "diagnostics")]
    if let Some((before, weak, teardown_before)) = captured {
        let teardown_after = hierarchos_vulkan::diagnostic_device_teardown_count();
        let teardown = before.as_ref().and_then(|snapshot| {
            crate::jobs::diagnostic_teardown_for(snapshot.inner_pointer, teardown_before)
        });
        crate::jobs::record_session_invalidation(json!({
            "reason": reason,
            "beforeDrop": before.as_ref().map(crate::jobs::diagnostic_pre_drop_json),
            "teardown": teardown.as_ref().map(crate::jobs::diagnostic_teardown_json),
            "weakAfterDrop": {
                "alive": weak.is_alive(),
                "strongCount": weak.strong_count(),
                "innerPointer": weak.inner_pointer(),
                "innerPointerHex": format!("{:x}", weak.inner_pointer() as u64),
            },
            "teardownCountBefore": teardown_before,
            "teardownCountAfter": teardown_after,
        }));
    }
    released
}

/// Device of the retained training session, when one is kept. Profiling uses
/// it to sample the device that actually executed a warm continuation.
pub fn training_session_device() -> Option<VulkanDevice> {
    lock_training_slot()
        .session
        .as_ref()
        .map(|session| session.device.clone())
}

/// Bounded status of the resident training session.
pub fn training_session_status() -> Value {
    let snapshot = {
        let slot = lock_training_slot();
        slot.session.as_ref().map(|session| {
            (
                session.keys.graph.clone(),
                session.keys.state.clone(),
                session.trainer.step(),
                session.trainer.has_lora(),
                session.committed.clone(),
                session.publication.state(),
                session.device.clone(),
            )
        })
    };
    let (resident, graph_key, state_key, step, lora, committed, publication, memory) =
        match snapshot {
            Some((graph_key, state_key, step, lora, committed, publication, device)) => (
                true,
                json!(graph_key),
                json!(state_key),
                json!(step),
                lora,
                committed.map(|c| {
                    json!({
                        "contentIdentity": c.content_identity,
                        "completeContent": c.complete_content,
                        "step": c.step,
                        "stateKey": c.state_key,
                    })
                }),
                json!(format!("{publication:?}")),
                device.memory_stats().ok(),
            ),
            None => (
                false,
                Value::Null,
                Value::Null,
                json!(0),
                false,
                None,
                json!("None"),
                None,
            ),
        };
    let slot = lock_training_slot();
    json!({
        "resident": resident,
        "graphKey": graph_key,
        "stateKey": state_key,
        "step": step,
        "loraAttached": lora,
        "committed": committed,
        "publicationState": publication,
        "builds": slot.builds,
        "graphHits": slot.graph_hits,
        "exactStateHits": slot.exact_state_hits,
        "restores": slot.restores,
        "rebuilds": slot.rebuilds,
        "invalidations": slot.invalidations,
        "lastInvalidation": slot.last_invalidation,
        "liveBufferBytes": memory.as_ref().map(|s| s.live_buffer_bytes),
        "peakLiveBufferBytes": memory.as_ref().map(|s| s.peak_live_buffer_bytes),
    })
}

/// Build authoritative session keys for one job. The caller passes the
/// verified package signature, loaded config, the effective device, and the
/// job's dataset/adapter/optimizer identity.
pub fn session_keys(
    signature: &str,
    config: &Config,
    device: &VulkanDevice,
    layout_policy: &str,
    attention_forward_policy: &str,
    streamed: bool,
    vector_math: bool,
    batch: usize,
    seq: usize,
    source_seq: Option<usize>,
    objective: &str,
    dataset_digest: &str,
    dataset_records: u64,
    field: &str,
    lora: Option<&hierarchos_vulkan::VulkanTransformerLoraConfig>,
    hyper: AdamWHyperParams,
    mode: SessionMode,
) -> Result<SessionKeys> {
    let device = DeviceIdentity::from_device(device);
    let identity = SessionIdentity {
        base_signature: signature,
        config,
        device: &device,
        layout_policy,
        attention_forward_policy,
        streamed,
        vector_math,
        batch,
        seq,
        source_seq,
        objective,
        dataset_digest,
        dataset_records,
        field,
        lora,
        hyper,
        dropout_seed: mode.dropout_seed,
        gradient_accumulation: mode.gradient_accumulation,
        loss_scaler: mode.loss_scaler,
        precision: mode.precision,
    };
    SessionKeys::compute(&identity)
}

/// Domain-separated SHA-256 identity of a byte payload, used for
/// manifest-less publication receipts where full content identity is not
/// applicable.
pub fn bytes_identity(domain: &str, bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update((domain.len() as u64).to_le_bytes());
    digest.update(domain.as_bytes());
    digest.update((bytes.len() as u64).to_le_bytes());
    digest.update(bytes);
    format!("{:x}", digest.finalize())
}

/// Content identity of a complete checkpoint directory, for exact in-memory
/// continuation decisions and post-publication verification.
pub fn training_checkpoint_identity(directory: &Path) -> Result<String> {
    checkpoint_content_identity(directory)
}

/// Manifest-bound identity of a full-training checkpoint (does not hash every
/// shard payload; callers mark `complete_content = false`).
pub fn training_full_checkpoint_identity(directory: &Path) -> Result<String> {
    full_checkpoint_manifest_identity(directory)
}

/// True when the requested job state matches a retained session state key.
pub fn session_state_matches(session: &ResidentTraining, keys: &SessionKeys) -> bool {
    training_state_compatible(Some(&session.keys.state), &keys.state)
}

/// FP32-equivalent byte size of a SafeTensors checkpoint, from its header
/// parameter count. The stored file may be BF16/FP16, while the loader expands
/// weights to FP32 on the device; admission must budget the expanded size.
fn safetensors_fp32_weight_bytes(path: &Path) -> Result<u128> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes)?;
    let header_len = usize::try_from(u64::from_le_bytes(header_len_bytes))?;
    ensure!(
        header_len > 0 && header_len <= 64 * 1024 * 1024,
        "Invalid SafeTensors header length"
    );
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    let value: Value = serde_json::from_slice(&header)?;
    let tensors = value.as_object().context("Invalid SafeTensors header")?;
    let mut parameters: u128 = 0;
    for (name, info) in tensors {
        if name == "__metadata__" {
            continue;
        }
        let shape = info
            .get("shape")
            .and_then(Value::as_array)
            .context("Missing tensor shape")?;
        let mut count: u128 = 1;
        for dim in shape {
            count = count
                .checked_mul(dim.as_u64().context("Invalid tensor dimension")? as u128)
                .context("Parameter count overflow")?;
        }
        parameters = parameters
            .checked_add(count)
            .context("Parameter count overflow")?;
    }
    parameters
        .checked_mul(4)
        .context("FP32 weight byte count overflow")
}

/// Non-chat text workflows run on a short-lived graph sized to the actual input.
pub fn predict(
    device: VulkanDevice,
    path: &Path,
    tok: &Tokenizer,
    text: &str,
    limit: usize,
    available: u64,
    adapter: Option<&Path>,
    mut emit: impl FnMut(&[u32], &str) -> Result<()>,
) -> Result<()> {
    let raw: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
    let config = Config::from_hf_value(&raw)?;
    let mut ids = if text.trim().starts_with('[')
        && text.trim().ends_with(']')
        && text
            .trim()
            .as_bytes()
            .get(1)
            .is_some_and(u8::is_ascii_digit)
    {
        serde_json::from_str::<Vec<u32>>(text)?
    } else {
        tok.encode(text, true)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec()
    };
    ensure!(
        !ids.is_empty()
            && ids.len() <= config.max_position_embeddings
            && ids.iter().all(|&id| (id as usize) < config.vocab_size),
        "Invalid input length or token IDs"
    );
    let schema = options(path, &config, tok, "text", ids.len(), ids.len())?.schema;
    let decoder = if matches!(schema, Schema::Pairs { .. }) {
        ensure!(
            limit > 0 && limit < config.max_position_embeddings,
            "Output must leave room for the decoder start token"
        );
        limit + 1
    } else {
        0
    };
    let estimate = crate::estimate::working_set_bytes(
        config.vocab_size,
        config.hidden_size,
        config.num_layers,
        config.num_key_value_heads,
        config.head_dim,
        safetensors_fp32_weight_bytes(&path.join("model.safetensors"))?,
        ids.len() + decoder,
        1,
        false,
        crate::estimate::Mode::Inference,
    );
    let budget = device
        .memory_budget()
        .ok()
        .filter(|b| b.budget_extension_supported)
        .map_or(available, |b| available.min(b.device_local_available_bytes));
    ensure!(
        estimate <= budget,
        "Inference needs {} MiB, {} MiB available",
        estimate >> 20,
        budget >> 20
    );
    let decode = |ids: &[u32]| tok.decode(ids, true).map_err(|e| anyhow!("{e}"));
    emit(&[], "")?;
    match schema {
        Schema::Masked { mask, .. } => {
            let mask =
                mask.context("Prediction needs a declared mask_token in tokenizer_config.json")?;
            ensure!(
                ids.contains(&mask),
                "Include the tokenizer's mask token (ID {mask})"
            );
            let mut graph = VulkanTransformer::from_hf_package(device, path, 1, ids.len())?;
            if let Some(adapter) = adapter {
                ensure!(
                    hierarchos_vulkan::training_capability::supports_lora_attachment(&config)
                        && graph.load_lora_adapter(adapter)? > 0,
                    "No compatible masked-LM adapter"
                );
            }
            let logits = graph.forward_logits(&ids, &vec![1.; ids.len()])?;
            for (i, id) in ids.iter_mut().enumerate() {
                if *id == mask {
                    let row = &logits[i * config.vocab_size..(i + 1) * config.vocab_size];
                    ensure!(row.iter().all(|v| v.is_finite()), "Non-finite mask scores");
                    *id = row
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0 as u32;
                }
            }
            emit(&ids, &decode(&ids)?)
        }
        Schema::Pairs { start, .. } => {
            ensure!(
                adapter.is_none(),
                "Seq2seq adapters require paired attachment"
            );
            let graph =
                VulkanSeq2SeqTransformer::from_hf_package(device, path, ids.len(), decoder)?;
            let mut settings = hierarchos_vulkan::VulkanTransformerGenerationConfig::default();
            settings.max_new_tokens = Some(limit);
            settings.do_sample = false;
            settings.decoder_start_token_id = Some(
                hierarchos_vulkan::VulkanTransformerDecoderStartTokenId::Single(start),
            );
            if let Some(id) = raw["eos_token_id"].as_u64() {
                settings.eos_token_ids = vec![u32::try_from(id)?];
            }
            let mut result = Vec::new();
            graph.generate_sequences_ids_streaming(&ids, None, &settings, |_, id| {
                result.push(id);
                emit(&result, &decode(&result)?)
            })?;
            Ok(())
        }
        _ => bail!("Choose the appropriate package workflow"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record(schema: Schema, line: &str) -> Result<Row> {
        let mut options = Options::new("input_ids", 4, 32);
        options.schema = schema;
        parse(line.as_bytes(), &options, &mut |_| {
            bail!("Explicit IDs required")
        })
    }
    #[test]
    fn causal_masks_and_invalid_objectives() {
        let Row::Causal(t,_)=record(Schema::CausalRecord,r#"{"input_ids":[1,2,3],"target_ids":[3,4,5],"attention_mask":[1,1,0],"loss_mask":[0,1,1]}"#).unwrap() else {panic!()};
        assert_eq!(t.weights, [0., 1., 0.]);
        assert_ne!(t.attention, t.weights);
        let masked = Schema::Masked {
            mask: None,
            special: vec![],
        };
        for line in [
            r#"{"input_ids":[1,2],"labels":[-100,-100]}"#,
            r#"{"input_ids":[1,2],"labels":[-100,2],"attention_mask":[1,0]}"#,
            r#"{"input_ids":[1,2],"labels":[1,33]}"#,
        ] {
            assert!(record(masked.clone(), line).is_err());
        }
    }
    #[test]
    fn shared_lora_config_is_objective_aware_and_consistent() {
        let causal = Config::from_hf_value(&serde_json::json!({
            "model_type": "gpt2", "vocab_size": 32, "n_positions": 8,
            "n_embd": 16, "n_layer": 2, "n_head": 2, "n_inner": 32,
            "activation_function": "gelu_new", "layer_norm_epsilon": 1.0e-5,
            "tie_word_embeddings": true
        }))
        .unwrap();
        let cfg = lora_config(&causal, 2, 4).unwrap();
        assert_eq!(cfg.task_type, "CAUSAL_LM");
        assert_eq!(lora_task_type(&causal), "CAUSAL_LM");
        assert_eq!(cfg.r, 2);
        assert_eq!(cfg.lora_alpha, 4);
        assert_eq!(cfg.target_modules, vec!["c_attn"]);
        assert!(cfg.fan_in_fan_out);
        assert_eq!(cfg.base_model_name_or_path, None);

        let masked = Config::from_hf_value(&serde_json::json!({
            "model_type": "bert", "vocab_size": 37, "max_position_embeddings": 8,
            "type_vocab_size": 2, "num_hidden_layers": 2, "num_attention_heads": 4,
            "hidden_size": 16, "intermediate_size": 28,
            "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
            "hidden_act": "gelu", "layer_norm_eps": 1.0e-12,
            "position_embedding_type": "absolute", "pad_token_id": 0,
            "tie_word_embeddings": true, "is_decoder": false,
            "add_cross_attention": false
        }))
        .unwrap();
        let cfg = lora_config(&masked, 3, 6).unwrap();
        assert_eq!(cfg.task_type, "FEATURE_EXTRACTION");
        assert_eq!(lora_task_type(&masked), "FEATURE_EXTRACTION");
        assert_eq!(cfg.r, 3);
        assert_eq!(cfg.lora_alpha, 6);
        assert_eq!(cfg.target_modules, vec!["query"]);
        assert!(!cfg.fan_in_fan_out);
        // The capability report names the same task family.
        let report = hierarchos_vulkan::training_capability::training_capability(&masked);
        assert_eq!(report.objectives, vec!["masked_lm"]);
        assert_eq!(cfg.task_type, "FEATURE_EXTRACTION");

        // ALBERT stays full-only and fails closed through the same helper.
        let albert = Config::from_hf_value(&serde_json::json!({
            "model_type": "albert", "vocab_size": 37, "max_position_embeddings": 8,
            "type_vocab_size": 2, "num_hidden_layers": 4, "num_attention_heads": 4,
            "hidden_size": 16, "embedding_size": 8, "intermediate_size": 28,
            "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
            "hidden_act": "gelu", "layer_norm_eps": 1.0e-12,
            "num_hidden_groups": 2, "inner_group_num": 2,
            "position_embedding_type": "absolute", "pad_token_id": 0,
            "tie_word_embeddings": true, "is_decoder": false,
            "add_cross_attention": false
        }))
        .unwrap();
        let error = lora_config(&albert, 2, 4).expect_err("ALBERT stays full-only");
        assert!(error.to_string().contains("does not support LoRA"));
    }

    struct FakePublicationSession {
        tracker: PublicationTracker,
        committed: Option<String>,
        completed: bool,
    }
    impl FakePublicationSession {
        fn new() -> Self {
            Self {
                tracker: PublicationTracker::committed(),
                committed: None,
                completed: false,
            }
        }
    }
    impl PublicationCommit for FakePublicationSession {
        fn begin_publication(&mut self) -> Result<()> {
            self.tracker.begin_serialization()
        }
        fn commit_publication(&mut self, identity: String, complete_content: bool) -> Result<()> {
            self.tracker.verify_publication()?;
            self.tracker.commit()?;
            self.committed = Some(identity);
            self.completed = complete_content;
            Ok(())
        }
        fn fail_publication(&mut self) {
            // Mirror the real session invariant: failure invalidates any
            // committed continuation identity and completeness claim.
            self.committed = None;
            self.completed = false;
            self.tracker.fail();
        }
    }

    struct TestScratch(std::path::PathBuf);
    impl Drop for TestScratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn test_scratch(label: &str) -> TestScratch {
        let path = std::env::temp_dir().join(format!(
            "hierarchos-publish-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        TestScratch(path)
    }

    fn publish_fixture(
        root: &Path,
        session: &mut FakePublicationSession,
        cancelled: impl Fn() -> bool,
        serialize_ok: bool,
        verify_staged_ok: bool,
    ) -> Result<()> {
        publish_fixture_record(root, session, cancelled, serialize_ok, verify_staged_ok).map(|_| ())
    }

    fn publish_fixture_record(
        root: &Path,
        session: &mut FakePublicationSession,
        cancelled: impl Fn() -> bool,
        serialize_ok: bool,
        verify_staged_ok: bool,
    ) -> Result<PublishedCheckpoint> {
        let stage = root.join("new.partial");
        let destination = root.join("new");
        publish_checkpoint(
            session,
            &stage,
            &destination,
            cancelled,
            |_session, stage| {
                if !serialize_ok {
                    bail!("injected serialization failure");
                }
                std::fs::create_dir_all(stage)?;
                std::fs::write(stage.join("adapter_model.safetensors"), b"adapter")?;
                std::fs::write(stage.join("adapter_config.json"), br#"{"r":4}"#)?;
                Ok(())
            },
            |stage| {
                std::fs::write(stage.join("studio.json"), br#"{"step":2}"#)?;
                Ok(())
            },
            |stage| {
                if !verify_staged_ok {
                    bail!("injected staging verification failure");
                }
                verify_staged_checkpoint(
                    stage,
                    &["adapter_model.safetensors", "adapter_config.json", "studio.json"],
                )
            },
            |published| Ok((checkpoint_content_identity(published)?, true)),
        )
    }

    #[test]
    fn typed_stop_outcome_fields_distinguish_committed_and_uncommitted_stops() {
        let failure = anyhow::anyhow!("genuine execution failure");
        assert_eq!(stop_reason(&failure), None);
        assert!(!is_controlled_stop(&failure));
        assert!(safe_boundary(&failure).is_none());

        let user = user_cancellation();
        assert_eq!(stop_reason(&user), Some(StopReason::UserCancellation));
        assert_eq!(StopReason::UserCancellation.label(), "user_cancellation");
        assert_eq!(StopReason::UserCancellation.terminal_outcome(), "cancelled");
        assert!(!StopReason::UserCancellation.paused());
        assert!(!StopReason::UserCancellation.automatic_resume_permitted());
        assert!(is_controlled_stop(&user));
        assert!(safe_boundary(&user).is_none());

        let pause = thermal_pause_stop();
        assert_eq!(stop_reason(&pause), Some(StopReason::ThermalPause));
        assert_eq!(StopReason::ThermalPause.label(), "thermal_pause");
        assert_eq!(StopReason::ThermalPause.terminal_outcome(), "paused");
        assert!(StopReason::ThermalPause.paused());
        assert!(StopReason::ThermalPause.automatic_resume_permitted());

        let hard = thermal_hard_stop();
        assert_eq!(stop_reason(&hard), Some(StopReason::HardStop));
        assert_eq!(StopReason::HardStop.label(), "hard_stop");
        assert_eq!(StopReason::HardStop.terminal_outcome(), "stopped");
        assert!(!StopReason::HardStop.paused());
        assert!(!StopReason::HardStop.automatic_resume_permitted());

        let uncommitted = safe_boundary_stop_uncommitted(12, 3);
        assert_eq!(stop_reason(&uncommitted), Some(StopReason::SafeBoundaryStop));
        let stop = safe_boundary(&uncommitted).expect("typed marker");
        assert_eq!(stop.last_saved_step, 12);
        assert_eq!(stop.steps_completed, 3);
        assert!(stop.checkpoint.is_none(), "uncommitted path must expose no checkpoint");

        let committed = committed_safe_boundary_stop(
            12,
            3,
            StopCheckpoint {
                path: "/data/checkpoints/step-12".into(),
                identity: "abc123".into(),
                optimizer_committed: true,
                complete_content: true,
            },
        );
        assert_eq!(stop_reason(&committed), Some(StopReason::SafeBoundaryStop));
        let stop = safe_boundary(&committed).expect("typed marker");
        let checkpoint = stop
            .checkpoint
            .as_ref()
            .expect("verified committed checkpoint");
        assert_eq!(checkpoint.path, "/data/checkpoints/step-12");
        assert_eq!(checkpoint.identity, "abc123");
        assert!(checkpoint.optimizer_committed);
        assert!(checkpoint.complete_content);

        // Text that looks like the human message never classifies an error and
        // never fabricates a committed checkpoint.
        let fake = anyhow::anyhow!(
            "Job stopped at a safe boundary · checkpoint /tmp/fake · step 9 · completed 9"
        );
        assert_eq!(stop_reason(&fake), None);
        assert!(safe_boundary(&fake).is_none());
    }

    #[test]
    fn verified_publication_returns_committed_checkpoint_identity() {
        let root = test_scratch("published-record");
        let mut session = FakePublicationSession::new();
        let published =
            publish_fixture_record(&root.0, &mut session, || false, true, true)
                .expect("publication succeeds");
        let destination = root.0.join("new");
        let identity = checkpoint_content_identity(&destination).unwrap();
        assert_eq!(published.identity, identity);
        assert!(published.complete_content);
        assert_eq!(session.committed.as_deref(), Some(identity.as_str()));
        assert_eq!(session.tracker.state(), PublicationState::Committed);

        // A failed publication returns no committed record and exposes no
        // committed checkpoint through the typed stop accessor.
        let fault_root = test_scratch("published-record-fault");
        publication_faults::set(Some(publication_faults::PublicationFault::Verify));
        let mut failed = FakePublicationSession::new();
        let error = publish_fixture_record(&fault_root.0, &mut failed, || false, true, true)
            .expect_err("verify fault must fail publication");
        publication_faults::set(None);
        assert!(stop_reason(&error).is_none());
        assert!(safe_boundary(&error).is_none());
        assert_eq!(failed.tracker.state(), PublicationState::Failed);
        assert!(failed.committed.is_none());
    }

    #[test]
    fn publication_failure_at_every_stage_preserves_previous_and_invalidates() {
        use publication_faults::{set, PublicationFault::*};
        for fault in [
            Begin,
            Serialize,
            Manifest,
            StagingVerify,
            Rename,
            Verify,
            Commit,
            MarkerRemoval,
            MarkerVerify,
        ] {
            let root = test_scratch(&format!("fault-{fault:?}"));
            let previous = root.0.join("previous");
            std::fs::create_dir_all(&previous).unwrap();
            std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
            let mut session = FakePublicationSession::new();
            // Model a session that already held a committed checkpoint from
            // an earlier job: a failed publication must invalidate it.
            session.committed = Some("previous-committed".into());
            set(Some(fault));
            let error = publish_fixture(&root.0, &mut session, || false, true, true)
                .expect_err("injected fault must fail publication");
            set(None);
            let text = format!("{error:#}");
            assert!(
                text.contains("injected publication fault") || text.contains("publication"),
                "{fault:?}: {text}"
            );
            // Previous valid checkpoint stays byte-identical and discoverable.
            assert_eq!(
                std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
                b"last-valid",
                "{fault:?}"
            );
            // The failed output is not left at the published path or staging.
            assert!(!root.0.join("new").exists(), "{fault:?} left destination");
            assert!(!root.0.join("new.partial").exists(), "{fault:?} left staging");
            // The session publication state is terminal and has no ambiguous
            // committed continuation identity.
            assert_eq!(session.tracker.state(), PublicationState::Failed, "{fault:?}");
            assert!(session.committed.is_none(), "{fault:?}");
        }
    }

    #[test]
    fn publication_cleanup_failure_is_reported_and_destination_absent() {
        let root = test_scratch("cleanup");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        publication_faults::set(Some(publication_faults::PublicationFault::Cleanup));
        let error = publish_fixture(&root.0, &mut session, || false, false, true)
            .expect_err("serialization failure must propagate");
        publication_faults::set(None);
        let text = format!("{error:#}");
        assert!(text.contains("injected serialization failure"), "{text}");
        assert!(text.contains("cleanup failed"), "{text}");
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        // Failure happened before rename, so nothing is published. The partial
        // staging directory may remain when cleanup itself failed, but it is
        // never the published checkpoint path.
        assert!(!root.0.join("new").exists());
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
    }

    #[test]
    fn publication_rename_cleanup_failure_moves_output_out_of_destination() {
        let root = test_scratch("rename-cleanup");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        publication_faults::set(Some(publication_faults::PublicationFault::VerifyThenCleanup));
        let error = publish_fixture(&root.0, &mut session, || false, true, true)
            .expect_err("post-rename verify plus cleanup failure must fail publication");
        publication_faults::set(None);
        let text = format!("{error:#}");
        assert!(text.contains("Checkpoint publication cleanup failed"), "{text}");
        assert!(text.contains("injected publication fault: Cleanup"), "{text}");
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        // The unverified publication is never left at the final checkpoint path.
        assert!(!root.0.join("new").exists());
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
    }

    #[test]
    fn staged_verification_requires_every_named_member() {
        let root = test_scratch("staged-required");
        let stage = root.0.join("stage");
        std::fs::create_dir_all(&stage).unwrap();
        for name in ["adapter_model.safetensors", "adapter_config.json", "studio.json"] {
            std::fs::write(stage.join(name), b"data").unwrap();
        }
        let required = [
            "adapter_model.safetensors",
            "adapter_config.json",
            "adapter_identity.json",
            "studio.json",
        ];
        let error = verify_staged_checkpoint(&stage, &required)
            .expect_err("missing adapter identity must fail staged verification");
        assert!(format!("{error:#}").contains("adapter_identity.json"), "{error:#}");
        std::fs::write(stage.join("adapter_identity.json"), b"{}").unwrap();
        verify_staged_checkpoint(&stage, &required).unwrap();
    }


    #[test]
    fn publication_rollback_rename_failure_falls_back_to_removal() {
        let root = test_scratch("rollback-fallback");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        let stage = root.0.join("new.partial");
        let destination = root.0.join("new");
        publication_faults::set(Some(publication_faults::PublicationFault::RollbackRename));
        let error = publish_checkpoint(
            &mut session,
            &stage,
            &destination,
            || false,
            |_session, stage| {
                std::fs::create_dir_all(stage)?;
                std::fs::write(stage.join("adapter_model.safetensors"), b"adapter")?;
                Ok(())
            },
            |stage| {
                std::fs::write(stage.join("studio.json"), b"{}")?;
                Ok(())
            },
            |stage| verify_staged_checkpoint(stage, &["adapter_model.safetensors", "studio.json"]),
            |_published| anyhow::bail!("injected post-rename verification failure"),
        )
        .expect_err("post-rename verification failure must abort publication");
        publication_faults::set(None);
        let text = format!("{error:#}");
        assert!(text.contains("injected post-rename verification failure"), "{text}");
        assert!(text.contains("injected publication fault: RollbackRename"), "{text}");
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        // The fallback removal succeeds, so the unverified destination and the
        // staged copy are both gone.
        assert!(!destination.exists());
        assert!(!stage.exists());
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
    }

    #[test]
    fn publication_failed_rollback_keeps_pending_marker_and_blocks_discovery() {
        let root = test_scratch("rollback-stuck");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        let stage = root.0.join("new.partial");
        let destination = root.0.join("new");
        publication_faults::set(Some(
            publication_faults::PublicationFault::RollbackRenameThenCleanup,
        ));
        let error = publish_checkpoint(
            &mut session,
            &stage,
            &destination,
            || false,
            |_session, stage| {
                std::fs::create_dir_all(stage)?;
                std::fs::write(stage.join("adapter_model.safetensors"), b"adapter")?;
                Ok(())
            },
            |stage| {
                std::fs::write(stage.join("studio.json"), b"{}")?;
                Ok(())
            },
            |stage| verify_staged_checkpoint(stage, &["adapter_model.safetensors", "studio.json"]),
            |_published| anyhow::bail!("injected post-rename verification failure"),
        )
        .expect_err("failed publication with failed fallback cleanup must be reported");
        publication_faults::set(None);
        let text = format!("{error:#}");
        assert!(text.contains("Checkpoint publication cleanup failed"), "{text}");
        assert!(text.contains("injected post-rename verification failure"), "{text}");
        assert!(text.contains("RollbackRename"), "{text}");
        assert!(text.contains("injected publication fault: Cleanup"), "{text}");
        // Both rollback move and fallback removal failed: the unverified
        // destination remains on disk, still carrying the pending marker.
        assert!(destination.is_dir());
        assert!(destination.join(PUBLICATION_PENDING_FILE).is_file());
        let rejected = ensure_committed_checkpoint(&destination)
            .expect_err("pending publication must be rejected by discovery/restore");
        assert!(
            format!("{rejected:#}").contains("not committed"),
            "{rejected:#}"
        );
        // The marker is publication metadata, not content: its presence does
        // not alter the content identity, so restore paths must reject the
        // directory through ensure_committed_checkpoint (checked above).
        let identity = checkpoint_content_identity(&destination).unwrap();
        assert!(!identity.is_empty());
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
    }

    #[test]
    fn successful_publication_clears_marker_and_identity_excludes_marker() {
        let root = test_scratch("marker-clear");
        let mut session = FakePublicationSession::new();
        publish_fixture(&root.0, &mut session, || false, true, true).unwrap();
        let destination = root.0.join("new");
        assert_eq!(session.tracker.state(), PublicationState::Committed);
        let committed = session.committed.clone().expect("publication committed");
        assert!(session.completed);
        assert!(!destination.join(PUBLICATION_PENDING_FILE).exists());
        ensure_committed_checkpoint(&destination).unwrap();
        let identity = checkpoint_content_identity(&destination).unwrap();
        assert_eq!(identity, committed);
        // The marker is publication metadata and never enters the content
        // identity; its presence still rejects the directory.
        std::fs::write(destination.join(PUBLICATION_PENDING_FILE), b"pending\n").unwrap();
        assert_eq!(checkpoint_content_identity(&destination).unwrap(), identity);
        ensure_committed_checkpoint(&destination).expect_err("marker must reject the directory");
        std::fs::remove_file(destination.join(PUBLICATION_PENDING_FILE)).unwrap();
        ensure_committed_checkpoint(&destination).unwrap();
    }

    #[test]
    fn publication_marker_removal_failure_keeps_last_valid_checkpoint_for_continuation() {
        use publication_faults::{set, PublicationFault::*};
        let root = test_scratch("marker-removal");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        session.committed = Some("previous-committed".into());
        set(Some(MarkerRemoval));
        let error = publish_fixture(&root.0, &mut session, || false, true, true)
            .expect_err("marker removal failure must fail publication");
        set(None);
        let text = format!("{error:#}");
        assert!(text.contains("injected publication fault: MarkerRemoval"), "{text}");
        assert!(text.contains("Clearing checkpoint publication marker failed"), "{text}");
        // Publication fails closed: no in-memory committed state survives even
        // though the session commit ran before the marker removal step.
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none(), "stale committed state survived");
        assert!(!session.completed);
        // Failed destination is not discoverable or restorable and rollback
        // removed it; the previous valid checkpoint is byte-identical.
        let destination = root.0.join("new");
        assert!(!destination.exists());
        assert!(checkpoint_content_identity(&destination).is_err());
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        ensure_committed_checkpoint(&previous).unwrap();
        // Later continuation restores the last valid durable state and a fresh
        // publication reproduces the control content identity exactly.
        let control = test_scratch("marker-removal-control");
        let mut control_session = FakePublicationSession::new();
        publish_fixture(&control.0, &mut control_session, || false, true, true).unwrap();
        let control_identity = control_session.committed.clone().unwrap();
        let recovered = test_scratch("marker-removal-recovered");
        let mut recovered_session = FakePublicationSession::new();
        publish_fixture(&recovered.0, &mut recovered_session, || false, true, true).unwrap();
        assert_eq!(recovered_session.committed.as_deref(), Some(control_identity.as_str()));
        assert_eq!(
            checkpoint_content_identity(&recovered.0.join("new")).unwrap(),
            control_identity
        );
        assert!(!recovered.0.join("new").join(PUBLICATION_PENDING_FILE).exists());
        ensure_committed_checkpoint(&recovered.0.join("new")).unwrap();
    }

    #[test]
    fn publication_marker_verify_failure_restores_marker_even_when_rollback_and_cleanup_fail() {
        use publication_faults::{set, PublicationFault::*};
        // Marker removed, then verification fails: rollback removes the
        // destination and no marker-less failed directory survives.
        let root = test_scratch("marker-verify");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        session.committed = Some("previous-committed".into());
        set(Some(MarkerVerify));
        let error = publish_fixture(&root.0, &mut session, || false, true, true)
            .expect_err("marker verification failure must fail publication");
        set(None);
        let text = format!("{error:#}");
        assert!(text.contains("injected publication fault: MarkerVerify"), "{text}");
        assert!(
            text.contains("Verifying checkpoint publication marker removal failed"),
            "{text}"
        );
        assert!(!root.0.join("new").exists());
        assert!(checkpoint_content_identity(&root.0.join("new")).is_err());
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        // Worst case: marker verification fails, rollback move fails and
        // recursive cleanup fails. The restored marker keeps the leftover
        // destination rejected by every admission path.
        let stuck = test_scratch("marker-verify-stuck");
        let mut session = FakePublicationSession::new();
        set(Some(MarkerVerifyThenStuck));
        let error = publish_fixture(&stuck.0, &mut session, || false, true, true)
            .expect_err("stuck publication must fail closed");
        set(None);
        let text = format!("{error:#}");
        assert!(text.contains("Checkpoint publication cleanup failed"), "{text}");
        assert!(text.contains("injected publication fault: MarkerVerify"), "{text}");
        let destination = stuck.0.join("new");
        assert!(destination.is_dir(), "both rollback and cleanup were injected stuck");
        assert!(
            destination.join(PUBLICATION_PENDING_FILE).is_file(),
            "marker must be restored when the marker was already removed"
        );
        let rejected = ensure_committed_checkpoint(&destination)
            .expect_err("leftover destination must stay undiscoverable");
        assert!(format!("{rejected:#}").contains("not committed"), "{rejected:#}");
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
    }

    #[test]
    fn publication_marker_restore_failure_quarantines_stuck_destination() {
        use publication_faults::{set, PublicationFault::*};
        let root = test_scratch("marker-restore-stuck");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        session.committed = Some("previous-committed".into());
        set(Some(MarkerRestoreThenStuck));
        let error = publish_fixture(&root.0, &mut session, || false, true, true)
            .expect_err("marker restore plus stuck cleanup must fail publication");
        set(None);
        let text = format!("{error:#}");
        assert!(text.contains("Checkpoint publication cleanup failed"), "{text}");
        assert!(text.contains("injected publication fault: MarkerVerify"), "{text}");
        assert!(text.contains("injected publication fault: MarkerRestore"), "{text}");
        let destination = root.0.join("new");
        assert!(
            !destination.exists(),
            "markerless destination must not survive at the checkpoint path"
        );
        let quarantined: Vec<_> = std::fs::read_dir(&root.0)
            .unwrap()
            .flatten()
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".failed-publication-")
            })
            .collect();
        assert_eq!(quarantined.len(), 1, "expected one hidden quarantine folder");
        assert!(quarantined[0].path().is_dir());
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        ensure_committed_checkpoint(&previous).unwrap();
    }

    #[test]
    fn publication_combined_failure_is_fail_closed_with_poison_and_guard() {
        use publication_faults::{set, PublicationFault::*};
        let root = test_scratch("combined-failure");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("adapter_model.safetensors"), b"last-valid").unwrap();
        let mut session = FakePublicationSession::new();
        session.committed = Some("previous-committed".into());
        set(Some(MarkerRestoreThenStuckQuarantine));
        let error = publish_fixture(&root.0, &mut session, || false, true, true)
            .expect_err("total publication failure must fail closed");
        set(None);
        let text = format!("{error:#}");
        assert!(text.contains("Checkpoint publication cleanup failed"), "{text}");
        assert!(text.contains("MarkerVerify"), "{text}");
        assert!(text.contains("MarkerRestore"), "{text}");
        assert!(
            text.contains("quarantining failed checkpoint publication"),
            "{text}"
        );
        assert!(text.contains("durable failed-publication guard"), "{text}");
        let destination = root.0.join("new");
        assert!(
            destination.is_dir(),
            "every cleanup mutation was injected failed"
        );
        assert!(
            !destination.join(PUBLICATION_PENDING_FILE).exists(),
            "marker restoration was injected failed"
        );
        // Direct restore is rejected by the fail-closed publication records
        // even though the directory is markerless.
        let rejected = ensure_committed_checkpoint(&destination)
            .expect_err("combined failure must stay rejected");
        let message = format!("{rejected:#}");
        assert!(
            message.contains("could not be cleaned up")
                || message.contains("durable failed-publication guard"),
            "{message}"
        );
        let guard = hierarchos_vulkan::training_session::failed_publication_guard_path(&destination);
        assert!(
            guard.is_file(),
            "durable guard must exist beside the destination"
        );
        assert_eq!(session.tracker.state(), PublicationState::Failed);
        assert!(session.committed.is_none());
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
        ensure_committed_checkpoint(&previous).unwrap();
        // Simulate operator cleanup: the stuck directory is removed while the
        // poison and durable guard records remain. A retry to the same
        // destination path must clear the stale records (including the
        // canonical poison key after directory removal) and publish cleanly.
        std::fs::remove_dir_all(&destination).unwrap();
        let mut retry_session = FakePublicationSession::new();
        publish_fixture(&root.0, &mut retry_session, || false, true, true)
            .expect("retry to the same destination must succeed after cleanup");
        ensure_committed_checkpoint(&destination).unwrap();
        assert_eq!(retry_session.tracker.state(), PublicationState::Committed);
        assert!(!guard.exists(), "new publication must clear the stale guard");
        assert!(retry_session.committed.is_some());
        assert_eq!(
            std::fs::read(previous.join("adapter_model.safetensors")).unwrap(),
            b"last-valid"
        );
    }

    #[test]
    fn publication_marker_is_required_to_be_absent_for_empty_content() {
        let root = test_scratch("marker-only");
        let dir = root.0.join("only-marker");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(PUBLICATION_PENDING_FILE), b"pending\n").unwrap();
        let error = checkpoint_content_identity(&dir)
            .expect_err("marker-only directory must not have content identity");
        assert!(format!("{error:#}").contains("no content files"), "{error:#}");
    }

    #[test]
    fn publication_cancellation_boundaries_keep_durable_commit_and_drop_partial() {
        use std::cell::Cell;
        use std::rc::Rc;

        // Pending stop before serialization begins: the completed step still
        // publishes durably and the commit stays committed.
        let root = test_scratch("cancel-before");
        let mut session = FakePublicationSession::new();
        publish_fixture(&root.0, &mut session, || true, true, true).unwrap();
        assert!(root.0.join("new").exists());
        assert!(session.committed.is_some());
        assert_eq!(session.tracker.state(), PublicationState::Committed);
        let committed_identity = session.committed.clone().unwrap();
        let committed = CommittedCheckpoint {
            content_identity: committed_identity.clone(),
            complete_content: true,
            step: 2,
            state_key: "state".into(),
            base_mutation_epoch: 0,
        };
        let request = ContinuationRequest {
            checkpoint_identity: &committed_identity,
            state_key: "state",
            step: 2,
        };
        assert!(durable_continuation_compatible(
            Some(&committed),
            Some("state"),
            2,
            0,
            false,
            &request
        ));

        // Stop during serialization: stage is removed, previous checkpoint
        // remains the last durable state, and the session is not reusable.
        let root = test_scratch("cancel-during");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("keep"), b"durable").unwrap();
        let flag = Rc::new(Cell::new(false));
        let observer = Rc::clone(&flag);
        let mut session = FakePublicationSession::new();
        let stage = root.0.join("new.partial");
        let destination = root.0.join("new");
        let error = publish_checkpoint(
            &mut session,
            &stage,
            &destination,
            || flag.get(),
            |_session, stage| {
                std::fs::create_dir_all(stage)?;
                std::fs::write(stage.join("adapter_model.safetensors"), b"adapter")?;
                observer.set(true);
                Ok(())
            },
            |stage| {
                std::fs::write(stage.join("studio.json"), b"{}")?;
                Ok(())
            },
            |stage| verify_staged_checkpoint(stage, &[]),
            |published| Ok((checkpoint_content_identity(published)?, true)),
        )
        .expect_err("cancellation during serialization aborts publication");
        assert!(format!("{error:#}").contains("cancelled before publish"));
        assert_eq!(
            publication_cancellation(&error),
            Some(PublicationCancellation::BeforePublish)
        );
        assert!(safe_boundary(&error).is_none());
        assert_eq!(std::fs::read(previous.join("keep")).unwrap(), b"durable");
        assert!(!destination.exists());
        assert!(!stage.exists());
        assert_eq!(session.tracker.state(), PublicationState::Failed);

        // Stop after rename but before verified commit: the unverified new
        // directory is removed; the previous checkpoint stays intact.
        let root = test_scratch("cancel-after-rename");
        let previous = root.0.join("previous");
        std::fs::create_dir_all(&previous).unwrap();
        std::fs::write(previous.join("keep"), b"durable").unwrap();
        let mut session = FakePublicationSession::new();
        let stage = root.0.join("new.partial");
        let destination = root.0.join("new");
        publication_faults::set(Some(
            publication_faults::PublicationFault::CancelAfterRename,
        ));
        let error = publish_checkpoint(
            &mut session,
            &stage,
            &destination,
            || false,
            |_session, stage| {
                std::fs::create_dir_all(stage)?;
                std::fs::write(stage.join("adapter_model.safetensors"), b"adapter")?;
                Ok(())
            },
            |stage| {
                std::fs::write(stage.join("studio.json"), b"{}")?;
                Ok(())
            },
            |stage| verify_staged_checkpoint(stage, &[]),
            |published| Ok((checkpoint_content_identity(published)?, true)),
        )
        .expect_err("cancellation after rename aborts publication");
        publication_faults::set(None);
        assert!(format!("{error:#}").contains("cancelled after rename"));
        assert_eq!(
            publication_cancellation(&error),
            Some(PublicationCancellation::AfterRename)
        );
        assert!(safe_boundary(&error).is_none());
        assert_eq!(std::fs::read(previous.join("keep")).unwrap(), b"durable");
        assert!(!destination.exists());
        assert_eq!(session.tracker.state(), PublicationState::Failed);
    }

    #[test]
    fn same_path_replacement_after_publication_rejects_exact_continuation() {
        let root = test_scratch("replace");
        let mut session = FakePublicationSession::new();
        publish_fixture(&root.0, &mut session, || false, true, true).unwrap();
        let published = root.0.join("new");
        let identity = session.committed.clone().unwrap();
        assert_eq!(identity, checkpoint_content_identity(&published).unwrap());
        let committed = CommittedCheckpoint {
            content_identity: identity.clone(),
            complete_content: true,
            step: 2,
            state_key: "state".into(),
            base_mutation_epoch: 0,
        };
        let request = ContinuationRequest {
            checkpoint_identity: &identity,
            state_key: "state",
            step: 2,
        };
        assert!(durable_continuation_compatible(
            Some(&committed),
            Some("state"),
            2,
            0,
            false,
            &request
        ));
        // Replace the checkpoint at the same path with a different valid
        // checkpoint: identity changes, so continuation requires restore.
        std::fs::write(published.join("adapter_model.safetensors"), b"different").unwrap();
        let replaced = checkpoint_content_identity(&published).unwrap();
        assert_ne!(replaced, identity);
        let replaced_request = ContinuationRequest {
            checkpoint_identity: &replaced,
            state_key: "state",
            step: 2,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some("state"),
            2,
            0,
            false,
            &replaced_request
        ));
        // Corrupted (missing shard) and step/dataset-state changes reject too.
        std::fs::remove_file(published.join("adapter_model.safetensors")).unwrap();
        let missing = checkpoint_content_identity(&published).unwrap();
        assert_ne!(missing, replaced);
        let missing_request = ContinuationRequest {
            checkpoint_identity: &missing,
            state_key: "state",
            step: 2,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some("state"),
            2,
            0,
            false,
            &missing_request
        ));
        let step_request = ContinuationRequest {
            checkpoint_identity: &replaced,
            state_key: "state",
            step: 3,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some("state"),
            2,
            0,
            false,
            &step_request
        ));
        let state_request = ContinuationRequest {
            checkpoint_identity: &replaced,
            state_key: "other-state",
            step: 2,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some("state"),
            2,
            0,
            false,
            &state_request
        ));
    }

    #[test]
    fn outcome_contract_fixture_matches_shared_typed_stop_contract() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("studio_outcome_contract.json"))
                .expect("shared outcome contract fixture parses");
        assert_eq!(fixture["schema"], "hierarchos.studio.outcome_contract");
        assert_eq!(fixture["version"], 1);
        let keys: Vec<&str> = fixture["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_str().unwrap())
            .collect();
        assert_eq!(
            keys,
            [
                "terminal_outcome",
                "stop_reason",
                "last_completed_step",
                "steps_completed",
                "checkpoint_committed",
                "checkpoint_path",
                "checkpoint_identity",
                "continuation_permitted",
                "paused",
                "automatic_resume_permitted",
                "genuine_failure"
            ]
        );
        let valid = fixture["valid"].as_array().unwrap();
        assert_eq!(valid.len(), 10);
        let mut names = std::collections::BTreeSet::new();
        for entry in valid {
            let name = entry["name"].as_str().unwrap();
            assert!(names.insert(name.to_string()), "duplicate fixture {name}");
            let outcome = entry["outcome"].as_object().unwrap();
            let mut actual: Vec<&str> = outcome.keys().map(String::as_str).collect();
            actual.sort_unstable();
            let mut expected = keys.clone();
            expected.sort_unstable();
            assert_eq!(actual, expected, "fixture {name} key schema");
            for key in [
                "checkpoint_committed",
                "continuation_permitted",
                "paused",
                "automatic_resume_permitted",
                "genuine_failure",
            ] {
                assert!(outcome[key].is_boolean(), "fixture {name} {key} boolean");
            }
            let terminal = outcome["terminal_outcome"].as_str().unwrap();
            let reason = outcome["stop_reason"].as_str();
            let constructor = entry["producer"]["constructor"].as_str().unwrap();
            match constructor {
                "completed" => {
                    assert_eq!(terminal, "completed");
                    assert!(reason.is_none());
                    assert_eq!(outcome["genuine_failure"], false);
                    assert_eq!(outcome["paused"], false);
                    assert_eq!(outcome["checkpoint_committed"], false);
                }
                "failed" => {
                    assert_eq!(terminal, "failed");
                    assert!(reason.is_none());
                    assert_eq!(outcome["genuine_failure"], true);
                    assert!(outcome["last_completed_step"].is_null());
                }
                "user_cancellation" => {
                    assert_eq!(
                        reason,
                        Some(StopReason::UserCancellation.label()),
                        "fixture {name}"
                    );
                    assert_eq!(terminal, StopReason::UserCancellation.terminal_outcome());
                    assert_eq!(outcome["genuine_failure"], false);
                }
                "publication_cancellation" => {
                    let variant = match entry["producer"]["variant"].as_str().unwrap() {
                        "before_publish" => PublicationCancellation::BeforePublish,
                        "after_rename" => PublicationCancellation::AfterRename,
                        other => panic!("unknown variant {other}"),
                    };
                    let stop = StopReason::PublicationCancellation(variant);
                    assert_eq!(reason, Some(stop.label()));
                    assert_eq!(terminal, stop.terminal_outcome());
                    assert_eq!(outcome["checkpoint_committed"], false);
                }
                "committed_safe_boundary_stop" => {
                    assert_eq!(terminal, StopReason::SafeBoundaryStop.terminal_outcome());
                    assert_eq!(reason, Some(StopReason::SafeBoundaryStop.label()));
                    let last = outcome["last_completed_step"].as_u64().unwrap();
                    let steps = outcome["steps_completed"].as_u64().unwrap();
                    assert!(steps <= last, "fixture {name} step relationship");
                    assert_eq!(outcome["checkpoint_committed"], true);
                    let path = outcome["checkpoint_path"].as_str().unwrap();
                    let identity = outcome["checkpoint_identity"].as_str().unwrap();
                    assert!(path.starts_with('/'));
                    assert_eq!(identity.len(), 64);
                    assert!(identity
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
                    assert_eq!(
                        outcome["continuation_permitted"],
                        entry["producer"]["optimizer_committed"].as_bool().unwrap(),
                        "fixture {name} continuation follows optimizer_committed"
                    );
                    assert_eq!(outcome["paused"], false);
                }
                "safe_boundary_stop_uncommitted" => {
                    assert_eq!(terminal, StopReason::SafeBoundaryStop.terminal_outcome());
                    assert_eq!(reason, Some(StopReason::SafeBoundaryStop.label()));
                    let last = outcome["last_completed_step"].as_u64().unwrap();
                    let steps = outcome["steps_completed"].as_u64().unwrap();
                    assert!(steps <= last, "fixture {name} step relationship");
                    assert_eq!(outcome["checkpoint_committed"], false);
                    assert!(outcome["checkpoint_path"].is_null());
                    assert!(outcome["checkpoint_identity"].is_null());
                    assert_eq!(outcome["continuation_permitted"], false);
                }
                "thermal_pause_stop" => {
                    let stop = StopReason::ThermalPause;
                    assert_eq!(reason, Some(stop.label()));
                    assert_eq!(terminal, stop.terminal_outcome());
                    assert_eq!(outcome["paused"], stop.paused());
                    assert_eq!(
                        outcome["automatic_resume_permitted"],
                        stop.automatic_resume_permitted()
                    );
                    assert_eq!(outcome["checkpoint_committed"], false);
                }
                "thermal_hard_stop" => {
                    let stop = StopReason::HardStop;
                    assert_eq!(reason, Some(stop.label()));
                    assert_eq!(terminal, stop.terminal_outcome());
                    assert_eq!(outcome["paused"], stop.paused());
                    assert_eq!(
                        outcome["automatic_resume_permitted"],
                        stop.automatic_resume_permitted()
                    );
                    assert_eq!(outcome["checkpoint_committed"], false);
                }
                other => panic!("unknown fixture constructor {other}"),
            }
        }
        let invalid = fixture["invalid"].as_array().unwrap();
        assert!(invalid.len() >= 30, "invalid fixture coverage");
        let mut invalid_names = std::collections::BTreeSet::new();
        for entry in invalid {
            assert!(invalid_names.insert(entry["name"].as_str().unwrap().to_string()));
            assert!(entry["outcome"].is_object());
        }
    }

    #[test]
    fn independent_source_target_and_cursor() {
        let schema = Schema::Pairs {
            source: 2,
            start: 0,
            pad: 1,
        };
        let Row::Seq2Seq {
            source, decoder, ..
        } = record(
            schema,
            r#"{"source_ids":[3,5],"target_ids":[4,5,2,1],"loss_mask":[0,1,1,1]}"#,
        )
        .unwrap()
        else {
            panic!()
        };
        assert_eq!(source.len(), 2);
        assert_eq!(decoder.inputs, [0, 4, 5, 2]);
        assert_eq!(decoder.weights, [0., 1., 1., 0.]);
        assert_eq!(cursor(2, 3, 1, 5).unwrap(), (2, 1));
        assert!(cursor(u32::MAX, usize::MAX, 0, 2).is_err());
    }
}
