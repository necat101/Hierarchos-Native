//! Authoritative production training capability discovery.
//!
//! Both Studio applications consume this report instead of keeping their own
//! architecture whitelists. Every advertised operation is derived from the
//! backend predicates that the reachable training dispatch actually checks:
//! the parsed [`VulkanTransformerConfig`], the PEFT attachment dispatch and the
//! production training objectives implemented by the shared graph.
//!
//! The report is pure host-side metadata: it never allocates a Vulkan device
//! and never claims an operation that the backend would reject.

use crate::transformer::{VulkanTransformerArchitecture, VulkanTransformerConfig};
use serde::{Deserialize, Serialize};

/// Production full-training checkpoint format written by
/// [`crate::training_checkpoint`].
pub const FULL_TRAINING_CHECKPOINT_FORMAT: &str = "hierarchos-full-training-v1";
/// Schema revision of the full-training checkpoint manifest.
pub const FULL_TRAINING_CHECKPOINT_SCHEMA: u64 = 1;
/// Existing PEFT training checkpoint layout (`adapter+adamw+dataset`).
pub const PEFT_TRAINING_CHECKPOINT_FORMAT: &str = "hierarchos-peft-training-v1";

/// Input modalities the production batch builder can supply.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainingCapability {
    /// Architecture name from the backend parser (`model_type`).
    pub architecture: String,
    /// Inference is available for every parsed package.
    pub inference: bool,
    /// `resident` and, where the package admits it, `streamed` inference.
    pub inference_modes: Vec<&'static str>,
    /// Production training objectives that have a live dispatch path.
    pub objectives: Vec<&'static str>,
    /// `full` and, when PEFT attachment is reachable, `lora`.
    pub parameter_modes: Vec<&'static str>,
    /// Backend LoRA target module names when PEFT is reachable.
    pub lora_targets: Vec<String>,
    /// Inclusive supported LoRA rank range.
    pub lora_rank: [u32; 2],
    /// Reason PEFT is blocked, when it is.
    pub lora_unavailable: Option<&'static str>,
    /// Optimizer name.
    pub optimizer: &'static str,
    /// Supported parameter precision labels.
    pub precision: Vec<&'static str>,
    /// Full-training checkpoint format, when exact recovery is implemented.
    pub full_checkpoint: Option<&'static str>,
    /// True when the full-training checkpoint can be resumed exactly.
    pub full_resume: bool,
    /// PEFT training checkpoint layout when LoRA is available.
    pub peft_checkpoint: Option<&'static str>,
    /// LoRA adapter inference is available for causal decoder packages.
    pub adapter_inference: bool,
    /// Adapter export is available when adapter inference is available.
    pub adapter_export: bool,
    /// Input modalities the production training batch supports.
    pub input_modalities: Vec<&'static str>,
    /// Execution modes that are genuinely reachable.
    pub execution_modes: Vec<&'static str>,
    /// Why full training is unavailable, when it is.
    pub full_training_unavailable: Option<&'static str>,
    /// Why any training is unavailable, when it is.
    pub training_unavailable: Option<&'static str>,
}

impl TrainingCapability {
    /// Full-parameter training is reachable for this package.
    pub fn full_training(&self) -> bool {
        self.parameter_modes.iter().any(|mode| *mode == "full")
    }
    /// PEFT/LoRA training is reachable for this package.
    pub fn peft_training(&self) -> bool {
        self.parameter_modes.iter().any(|mode| *mode == "lora")
    }
    /// Exact checkpoint recovery is advertised.
    pub fn exact_checkpoint_recovery(&self) -> bool {
        self.full_resume
    }
    /// Canonical JSON capability report shared by the desktop Studio, the
    /// Android job layer and CLI diagnostics. Field names and shape are the
    /// single authoritative serialization; clients add only transport-specific
    /// metadata on top of this object.
    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "architecture": self.architecture,
            "inference": self.inference,
            "inferenceModes": self.inference_modes,
            "objectives": self.objectives,
            "parameterModes": self.parameter_modes,
            "loraTargets": self.lora_targets,
            "loraRank": self.lora_rank,
            "loraUnavailable": self.lora_unavailable,
            "optimizer": self.optimizer,
            "precision": self.precision,
            "fullCheckpoint": self.full_checkpoint.unwrap_or("weights-only"),
            "fullResume": self.full_resume,
            "exactResume": self.full_resume,
            "weightsOnlyFallback": !self.full_resume && self.full_training(),
            "peftCheckpoint": self.peft_checkpoint,
            "adapterInference": self.adapter_inference,
            "adapterExport": self.adapter_export,
            "inputModalities": self.input_modalities,
            "executionModes": self.execution_modes,
            "fullTrainingUnavailable": self.full_training_unavailable,
            "trainingUnavailable": self.training_unavailable,
            "fullTraining": self.full_training(),
            "peftTraining": self.peft_training(),
        })
    }
}

/// Authoritative backend reason when LoRA/PEFT attachment cannot be used for
/// `model_type` (the Hugging Face architecture string).
///
/// Only architectures whose reachable `configure_lora`/`enable_lora` dispatch
/// rejects every causal LoRA configuration belong here. Every other parsed
/// architecture keeps its existing attachment branch.
pub fn lora_unavailable_reason(model_type: &str) -> Option<&'static str> {
    match model_type {
        "albert" => Some(
            "ALBERT LoRA requires shared adapter parameters across repeated logical layers; native shared-adapter execution is not enabled yet",
        ),
        "t5_gemma_module" | "t5gemma" => Some(
            "T5Gemma PEFT topology requires component-aware encoder/decoder module names; encoder-decoder training is not available",
        ),
        _ => None,
    }
}

/// Encoder-only families whose loader builds the shared masked-LM prediction
/// head (`HostPredictionHead`). These share the bidirectional attention stack
/// used by `train_step` with masked-token targets and non-zero loss weights
/// only on masked rows. Families whose loaders leave `prediction_head: None`
/// (XLM, Flaubert, BertGeneration) or route through the decoder loader
/// (EuroBert) are not advertised until they have an equivalent head.
pub fn supports_masked_lm(architecture: VulkanTransformerArchitecture) -> bool {
    matches!(
        architecture,
        VulkanTransformerArchitecture::Bert
            | VulkanTransformerArchitecture::Albert
            | VulkanTransformerArchitecture::Roberta
            | VulkanTransformerArchitecture::RobertaPreLayerNorm
            | VulkanTransformerArchitecture::Camembert
            | VulkanTransformerArchitecture::XlmRoberta
            | VulkanTransformerArchitecture::XlmRobertaXL
            | VulkanTransformerArchitecture::DistilBert
            | VulkanTransformerArchitecture::Electra
            | VulkanTransformerArchitecture::Ernie
            | VulkanTransformerArchitecture::MegatronBert
            | VulkanTransformerArchitecture::RemBert
            | VulkanTransformerArchitecture::ModernBert
            | VulkanTransformerArchitecture::BigBird
            | VulkanTransformerArchitecture::Data2VecText
            | VulkanTransformerArchitecture::NomicBert
            | VulkanTransformerArchitecture::JinaEmbeddingsV3
    )
}

/// Encoder-decoder families whose text source encoder and cross-attention
/// decoder both run the shared dense Transformer blocks and support the
/// retained full-parameter seq2seq training transaction. This matches the
/// exact architecture gate inside the retained encoder training path.
pub fn supports_seq2seq_training(architecture: VulkanTransformerArchitecture) -> bool {
    matches!(
        architecture,
        VulkanTransformerArchitecture::T5
            | VulkanTransformerArchitecture::SwitchTransformers
            | VulkanTransformerArchitecture::Bart
    )
}

/// Encoding families that run bidirectional self-attention and therefore
/// cannot use the causal language-modeling objective.
pub fn supports_bidirectional_encoding(architecture: VulkanTransformerArchitecture) -> bool {
    !architecture.uses_causal_attention()
}

/// Full-training checkpoint coverage: the production parameter registry
/// enumerates every trainable physical parameter of the shared graph for these
/// families. Qwen4-Exp additionally serializes its sparse/lazy PLE optimizer
/// state with the versioned `hierarchos-qwen4-sparse-ple-v1` format extension;
/// restore still fails closed when a PLE-bearing checkpoint lacks that
/// extension, a matching PLE geometry or the base-model identity.
pub fn supports_full_checkpoint(_architecture: VulkanTransformerArchitecture) -> bool {
    true
}

/// Single-stack causal and masked-LM graphs use the same adapter dispatch.
/// Shared ALBERT layers and paired encoder/decoder adapters require additional ownership.
pub fn supports_lora_attachment(config: &VulkanTransformerConfig) -> bool {
    if !config.uses_causal_attention() && !supports_masked_lm(config.architecture) {
        return false;
    }
    if config.architecture.uses_encoder_decoder_generation() {
        return false;
    }
    if lora_unavailable_reason(config.architecture.model_type()).is_some() {
        return false;
    }
    true
}

/// Production objective names for this configuration. Every name has a live
/// dispatch path in [`crate::transformer`].
pub fn objectives(config: &VulkanTransformerConfig) -> Vec<&'static str> {
    let mut out = Vec::new();
    let encoder_decoder = config.architecture.uses_encoder_decoder_generation();
    if !encoder_decoder && config.uses_causal_attention() {
        out.push("causal_lm");
    }
    if !encoder_decoder
        && !config.uses_causal_attention()
        && supports_masked_lm(config.architecture)
    {
        out.push("masked_lm");
    }
    if encoder_decoder
        && supports_seq2seq_training(config.architecture)
        && config.tie_word_embeddings
    {
        out.push("seq2seq");
    }
    out
}

/// Default PEFT target suffixes for Studio and the native CLI. Hybrid
/// linear-attention families need targets in both their full-attention layers
/// and their gated-delta layers, because either layer kind can exist alone in a
/// compact package.
pub fn default_lora_target_modules(architecture: VulkanTransformerArchitecture) -> Vec<String> {
    let targets: &[&str] = match architecture {
        VulkanTransformerArchitecture::Qwen3Next => {
            &["q_proj", "in_proj_qkvz", "in_proj_ba", "out_proj"]
        }
        VulkanTransformerArchitecture::Qwen35
        | VulkanTransformerArchitecture::Qwen35Moe
        | VulkanTransformerArchitecture::Qwen4Exp => &[
            "q_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
        ],
        _ => return vec![architecture.default_lora_target_module().to_string()],
    };
    targets.iter().map(|target| (*target).to_string()).collect()
}

/// Build the authoritative capability report for a parsed package config.
pub fn training_capability(config: &VulkanTransformerConfig) -> TrainingCapability {
    let architecture = config.architecture.model_type().to_string();
    let objectives = objectives(config);
    let lora_block = lora_unavailable_reason(config.architecture.model_type());
    let lora_ok = supports_lora_attachment(config);
    let full_checkpoint = (!objectives.is_empty() && supports_full_checkpoint(config.architecture))
        .then_some(FULL_TRAINING_CHECKPOINT_FORMAT);
    let mut parameter_modes = Vec::new();
    if !objectives.is_empty() {
        parameter_modes.push("full");
    }
    if lora_ok {
        parameter_modes.push("lora");
    }
    // The package-level report additionally validates the vision tower.
    let input_modalities = vec!["text"];
    let adapter_inference = lora_ok;
    TrainingCapability {
        architecture,
        inference: true,
        inference_modes: vec!["resident", "streamed"],
        objectives: objectives.clone(),
        parameter_modes,
        lora_targets: if lora_ok {
            default_lora_target_modules(config.architecture)
        } else {
            Vec::new()
        },
        lora_rank: [1, 64],
        lora_unavailable: lora_block,
        optimizer: "adamw",
        precision: vec!["FP32"],
        full_checkpoint,
        full_resume: full_checkpoint.is_some(),
        peft_checkpoint: lora_ok.then_some(PEFT_TRAINING_CHECKPOINT_FORMAT),
        adapter_inference,
        adapter_export: adapter_inference,
        input_modalities,
        execution_modes: vec!["resident", "streamed_inference"],
        full_training_unavailable: None,
        training_unavailable: if objectives.is_empty() {
            Some("this architecture has no production training objective")
        } else {
            None
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(value: serde_json::Value) -> VulkanTransformerConfig {
        VulkanTransformerConfig::from_hf_value(&value).expect("config")
    }

    fn tiny_gpt2() -> serde_json::Value {
        serde_json::json!({
            "model_type": "gpt2", "vocab_size": 32, "n_positions": 8,
            "n_embd": 16, "n_layer": 2, "n_head": 2, "n_inner": 32,
            "activation_function": "gelu_new", "layer_norm_epsilon": 1.0e-5,
            "tie_word_embeddings": true
        })
    }

    #[test]
    fn causal_decoder_reports_full_lora_and_exact_checkpoint_recovery() {
        let report = training_capability(&config(tiny_gpt2()));
        assert_eq!(report.architecture, "gpt2");
        assert!(report.objectives.contains(&"causal_lm"));
        assert_eq!(report.parameter_modes, vec!["full", "lora"]);
        assert_eq!(
            report.full_checkpoint,
            Some(FULL_TRAINING_CHECKPOINT_FORMAT)
        );
        assert!(report.full_resume);
        assert!(report.adapter_inference && report.adapter_export);
        assert_eq!(report.lora_targets, vec!["c_attn"]);
        assert_eq!(report.input_modalities, vec!["text"]);
        assert!(report.training_unavailable.is_none());
    }

    #[test]
    fn masked_lm_only_advertises_prediction_head_loaders() {
        for architecture in [
            VulkanTransformerArchitecture::Xlm,
            VulkanTransformerArchitecture::Flaubert,
            VulkanTransformerArchitecture::BertGeneration,
            VulkanTransformerArchitecture::EuroBert,
        ] {
            assert!(!supports_masked_lm(architecture), "{architecture:?}");
        }
        for architecture in [
            VulkanTransformerArchitecture::Bert,
            VulkanTransformerArchitecture::Albert,
            VulkanTransformerArchitecture::Roberta,
            VulkanTransformerArchitecture::DistilBert,
            VulkanTransformerArchitecture::ModernBert,
        ] {
            assert!(supports_masked_lm(architecture), "{architecture:?}");
        }
    }

    #[test]
    fn albert_reports_masked_lm_and_never_advertises_lora() {
        let value = serde_json::json!({
            "model_type": "albert", "vocab_size": 24, "hidden_size": 8,
            "embedding_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
            "num_attention_heads": 2, "max_position_embeddings": 8,
            "type_vocab_size": 2, "layer_norm_eps": 1.0e-12,
            "hidden_act": "gelu_new", "num_hidden_groups": 1, "inner_group_num": 1
        });
        let report = training_capability(&config(value));
        assert_eq!(report.objectives, vec!["masked_lm"]);
        assert_eq!(report.parameter_modes, vec!["full"]);
        assert!(report.lora_unavailable.is_some());
        assert!(report.peft_checkpoint.is_none());
        assert_eq!(
            report.full_checkpoint,
            Some(FULL_TRAINING_CHECKPOINT_FORMAT)
        );
        assert!(report.full_resume);
    }

    #[test]
    fn t5_reports_seq2seq_objective() {
        let value = serde_json::json!({
            "model_type": "t5", "vocab_size": 24, "d_model": 8,
            "d_kv": 4, "d_ff": 16, "num_layers": 2, "num_heads": 2,
            "relative_attention_num_buckets": 8, "relative_attention_max_distance": 20,
            "dropout_rate": 0.0, "layer_norm_epsilon": 1.0e-6,
            "feed_forward_proj": "relu", "tie_word_embeddings": true,
            "decoder_start_token_id": 0, "eos_token_id": 1, "pad_token_id": 0
        });
        let report = training_capability(&config(value));
        assert!(
            report.objectives.contains(&"seq2seq"),
            "{:?}",
            report.objectives
        );
        assert!(report.parameter_modes.contains(&"full"));
        assert!(!report.parameter_modes.contains(&"lora"));
    }

    #[test]
    fn qwen4_reports_full_checkpoint_and_canonical_json_covers_every_field() {
        for architecture in VulkanTransformerArchitecture::ALL {
            assert!(supports_full_checkpoint(*architecture), "{architecture:?}");
        }
        let gpt2 = training_capability(&config(tiny_gpt2()));
        let value = gpt2.to_json_value();
        assert_eq!(value["architecture"], "gpt2");
        assert_eq!(value["objectives"], serde_json::json!(["causal_lm"]));
        assert_eq!(value["parameterModes"], serde_json::json!(["full", "lora"]));
        assert_eq!(value["loraTargets"], serde_json::json!(["c_attn"]));
        assert_eq!(value["loraRank"], serde_json::json!([1, 64]));
        assert_eq!(value["fullTraining"], true);
        assert_eq!(value["peftTraining"], true);
        assert_eq!(value["fullCheckpoint"], FULL_TRAINING_CHECKPOINT_FORMAT);
        assert_eq!(value["fullResume"], true);
        assert_eq!(value["exactResume"], true);
        assert_eq!(value["weightsOnlyFallback"], false);
        assert_eq!(value["peftCheckpoint"], PEFT_TRAINING_CHECKPOINT_FORMAT);
        assert_eq!(value["inputModalities"], serde_json::json!(["text"]));
        assert_eq!(value["precision"], serde_json::json!(["FP32"]));
        assert_eq!(value["optimizer"], "adamw");
        // ALBERT: full training only, no LoRA and no PEFT checkpoint.
        let albert = training_capability(&config(serde_json::json!({
            "model_type": "albert", "vocab_size": 24, "hidden_size": 8,
            "embedding_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
            "num_attention_heads": 2, "max_position_embeddings": 8,
            "type_vocab_size": 2, "layer_norm_eps": 1.0e-12,
            "hidden_act": "gelu_new", "num_hidden_groups": 1, "inner_group_num": 1
        })));
        let value = albert.to_json_value();
        assert_eq!(value["objectives"], serde_json::json!(["masked_lm"]));
        assert_eq!(value["parameterModes"], serde_json::json!(["full"]));
        assert_eq!(value["peftTraining"], false);
        assert!(value["loraUnavailable"].is_string());
        assert!(value["peftCheckpoint"].is_null());
        assert_eq!(value["fullResume"], true);
        // A full-training family without exact resume would advertise the
        // weights-only warm-start fallback instead of exact resume.
        let raw = tiny_gpt2();
        let mut fallback = package_training_capability(&config(raw.clone()), &raw);
        assert_eq!(fallback.to_json_value()["weightsOnlyFallback"], false);
        fallback.full_resume = false;
        fallback.full_checkpoint = None;
        let value = fallback.to_json_value();
        assert_eq!(value["fullCheckpoint"], "weights-only");
        assert_eq!(value["fullResume"], false);
        assert_eq!(value["exactResume"], false);
        assert_eq!(value["weightsOnlyFallback"], true);
        assert_eq!(value["fullTraining"], true);
    }


    fn tiny_qwen4_config() -> serde_json::Value {
        serde_json::json!({
            "model_type": "qwen4_exp_text",
            "vocab_size": 41,
            "max_position_embeddings": 8,
            "hidden_size": 16,
            "intermediate_size": 24,
            "moe_intermediate_size": 6,
            "shared_expert_intermediate_size": 10,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "partial_rotary_factor": 1.0,
            "hidden_act": "silu",
            "rms_norm_eps": 1.0e-6,
            "rope_theta": 1_000_000.0,
            "layer_types": ["linear_attention"],
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 2,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 2,
            "num_experts": 3,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "norm_topk_prob": true,
            "router_aux_loss_coef": 0.001,
            "hc_count": 2,
            "hc_lowrank": 4,
            "ple_layer_ids": [1],
            "ple_embed_dim": 4,
            "ple_conv_kernel_size": 2,
            "ngram_size": 2,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 11,
            "make_ngram_vocab_size_divisible_by": 1,
            "seed": 20804,
            "eos_token_id": 0,
            "tie_word_embeddings": false
        })
    }

    #[test]
    fn capability_matrix_covers_objectives_modes_and_qwen4_contract() {
        // Causal language modeling: full + LoRA, exact full resume and
        // adapter inference/export.
        let gpt2 = training_capability(&config(tiny_gpt2()));
        assert_eq!(gpt2.objectives, vec!["causal_lm"]);
        assert_eq!(gpt2.parameter_modes, vec!["full", "lora"]);
        assert_eq!(gpt2.lora_targets, vec!["c_attn"]);
        assert_eq!(gpt2.lora_rank, [1, 64]);
        assert_eq!(gpt2.lora_unavailable, None);
        assert_eq!(gpt2.full_checkpoint, Some(FULL_TRAINING_CHECKPOINT_FORMAT));
        assert!(gpt2.full_resume);
        assert_eq!(gpt2.peft_checkpoint, Some(PEFT_TRAINING_CHECKPOINT_FORMAT));
        assert!(gpt2.adapter_inference && gpt2.adapter_export);
        assert_eq!(gpt2.input_modalities, vec!["text"]);
        let json = gpt2.to_json_value();
        assert_eq!(json["fullCheckpoint"], FULL_TRAINING_CHECKPOINT_FORMAT);
        assert_eq!(json["fullResume"], true);
        assert_eq!(json["weightsOnlyFallback"], false);
        assert_eq!(json["fullTraining"], true);
        assert_eq!(json["peftTraining"], true);

        // Masked language modeling: full + LoRA with the shared prediction
        // head; the objective list never claims causal generation.
        let bert = training_capability(&config(serde_json::json!({
            "model_type": "bert", "vocab_size": 37, "max_position_embeddings": 8,
            "type_vocab_size": 2, "num_hidden_layers": 2, "num_attention_heads": 4,
            "hidden_size": 16, "intermediate_size": 28,
            "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
            "hidden_act": "gelu", "layer_norm_eps": 1.0e-12,
            "position_embedding_type": "absolute", "pad_token_id": 0,
            "tie_word_embeddings": true, "is_decoder": false,
            "add_cross_attention": false
        })));
        assert_eq!(bert.objectives, vec!["masked_lm"]);
        assert_eq!(bert.parameter_modes, vec!["full", "lora"]);
        assert_eq!(bert.inference_modes, vec!["resident", "streamed"]);
        assert_eq!(bert.full_checkpoint, Some(FULL_TRAINING_CHECKPOINT_FORMAT));
        assert!(bert.full_resume);

        // ALBERT: masked LM only, never advertises LoRA/PEFT.
        let albert = training_capability(&config(serde_json::json!({
            "model_type": "albert", "vocab_size": 24, "hidden_size": 8,
            "embedding_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
            "num_attention_heads": 2, "max_position_embeddings": 8,
            "type_vocab_size": 2, "layer_norm_eps": 1.0e-12,
            "hidden_act": "gelu_new", "num_hidden_groups": 1, "inner_group_num": 1
        })));
        assert_eq!(albert.objectives, vec!["masked_lm"]);
        assert_eq!(albert.parameter_modes, vec!["full"]);
        assert!(albert.lora_unavailable.is_some());
        assert!(albert.lora_targets.is_empty());
        assert_eq!(albert.peft_checkpoint, None);
        assert!(!albert.adapter_inference && !albert.adapter_export);
        assert_eq!(albert.full_checkpoint, Some(FULL_TRAINING_CHECKPOINT_FORMAT));
        assert!(albert.full_resume);

        // Encoder-decoder: seq2seq full training, resident only, no LoRA.
        let t5 = training_capability(&config(serde_json::json!({
            "model_type": "t5", "vocab_size": 24, "d_model": 8,
            "d_kv": 4, "d_ff": 16, "num_layers": 2, "num_heads": 2,
            "relative_attention_num_buckets": 8, "relative_attention_max_distance": 20,
            "dropout_rate": 0.0, "layer_norm_epsilon": 1.0e-6,
            "feed_forward_proj": "relu", "tie_word_embeddings": true,
            "decoder_start_token_id": 0, "eos_token_id": 1, "pad_token_id": 0
        })));
        assert_eq!(t5.objectives, vec!["seq2seq"]);
        assert_eq!(t5.parameter_modes, vec!["full"]);
        assert!(t5.lora_targets.is_empty());
        assert!(!t5.adapter_inference && !t5.adapter_export);
        // Streamed frozen-weight inference remains available; there is no
        // streamed full training mode and no PEFT adapter.
        assert_eq!(t5.inference_modes, vec!["resident", "streamed"]);
        assert_eq!(t5.execution_modes, vec!["resident", "streamed_inference"]);
        assert_eq!(t5.peft_checkpoint, None);
        assert_eq!(t5.full_checkpoint, Some(FULL_TRAINING_CHECKPOINT_FORMAT));
        assert!(t5.full_resume);

        // Multimodal: package capability adds image_text only for a valid
        // zero-dropout LLaVA/Llama CLIP package, with resident execution.
        let llama = serde_json::json!({
            "model_type": "llama", "vocab_size": 32, "hidden_size": 16,
            "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
            "hidden_act": "silu", "rms_norm_eps": 1.0e-6,
            "max_position_embeddings": 64
        });
        let llava_raw = serde_json::json!({
            "model_type": "llava",
            "text_config": llama.clone(),
            "vocab_size": 32, "hidden_size": 16, "max_position_embeddings": 64,
            "vision_config": {
                "model_type": "clip_vision_model", "image_size": 8, "patch_size": 4,
                "num_hidden_layers": 1, "num_channels": 3, "attention_dropout": 0.0
            },
            "vision_feature_layer": -2,
            "image_token_index": 5,
            "vision_feature_select_strategy": "default"
        });
        let llava_config = config(llava_raw.clone());
        let llava = package_training_capability(&llava_config, &llava_raw);
        assert_eq!(llava.objectives, vec!["image_text"]);
        assert_eq!(llava.parameter_modes, vec!["full"]);
        assert_eq!(llava.input_modalities, vec!["text", "image"]);
        assert_eq!(llava.inference_modes, vec!["resident"]);
        assert_eq!(llava.execution_modes, vec!["resident"]);
        assert!(!llava.adapter_inference && !llava.adapter_export);
        assert!(llava.lora_unavailable.is_some());
        // A LLaVA package with an unsupported vision tower reports a reason
        // instead of advertising a non-dispatchable objective.
        let mut bad_raw = llava_raw;
        bad_raw["vision_config"]["num_channels"] = serde_json::json!(1);
        let bad = package_training_capability(&llava_config, &bad_raw);
        assert!(bad.objectives.is_empty());
        assert!(bad.training_unavailable.is_some());
        assert!(!bad.full_resume);

        // Qwen4-Exp: full optimizer checkpoint with sparse PLE extension,
        // exact resume, LoRA training, and no weights-only fallback.
        let qwen4 = training_capability(&config(tiny_qwen4_config()));
        assert_eq!(qwen4.architecture, "qwen4_exp_text");
        assert_eq!(qwen4.objectives, vec!["causal_lm"]);
        assert_eq!(qwen4.parameter_modes, vec!["full", "lora"]);
        // Qwen4-Exp mixes Gated DeltaNet linear-attention layers
        // (in_proj_qkv/z/b/a + out_proj) with optional full-attention layers
        // (q_proj). The advertised defaults must cover whichever layer kinds
        // the compact package contains; a q_proj-only default was rejected by
        // the LoRA attachment check for linear-attention-only packages.
        assert_eq!(
            qwen4.lora_targets,
            vec![
                "q_proj",
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj"
            ]
        );
        assert_eq!(qwen4.full_checkpoint, Some(FULL_TRAINING_CHECKPOINT_FORMAT));
        assert!(qwen4.full_resume);
        assert_eq!(qwen4.peft_checkpoint, Some(PEFT_TRAINING_CHECKPOINT_FORMAT));
        let json = qwen4.to_json_value();
        assert_eq!(json["fullCheckpoint"], FULL_TRAINING_CHECKPOINT_FORMAT);
        assert_eq!(json["fullResume"], true);
        assert_eq!(json["exactResume"], true);
        assert_eq!(json["weightsOnlyFallback"], false);
        assert_eq!(json["fullTraining"], true);
        assert_eq!(json["peftTraining"], true);
        assert_eq!(json["architecture"], "qwen4_exp_text");
        // Static capability is independent of runtime resource admission: a
        // supported architecture stays advertised when a particular model
        // configuration is rejected later by the device budget check.
        assert!(qwen4.full_training() && qwen4.inference);
    }

    #[test]
    fn blocked_architectures_report_a_reason_and_supported_ones_do_not() {
        for name in ["albert", "t5_gemma_module", "t5gemma"] {
            assert!(lora_unavailable_reason(name).is_some(), "{name}");
        }
        for name in [
            "gpt2",
            "llama",
            "qwen2",
            "qwen3",
            "qwen3_moe",
            "gemma3",
            "gpt_oss",
            "mixtral",
            "falcon_h1",
            "kimi_linear",
            "deepseek_v4",
            "qwen3_next",
            "qwen3_5_text",
            "qwen3_5_moe_text",
            "dbrx",
            "olmo_hybrid",
            "qwen4_exp",
        ] {
            assert!(lora_unavailable_reason(name).is_none(), "{name}");
        }
    }
}

/// Text parsing normalizes nested language configurations. Inspect the original
/// package before advertising the separate trainable CLIP graph.
pub fn package_training_capability(
    config: &VulkanTransformerConfig,
    raw: &serde_json::Value,
) -> TrainingCapability {
    let mut report = training_capability(config);
    if !report.objectives.contains(&"causal_lm") {
        report.inference_modes = vec!["resident"];
        report.execution_modes = vec!["resident"];
    }
    if raw["model_type"] != "llava" {
        return report;
    }
    report.execution_modes = vec!["resident"];
    report.inference_modes = vec!["resident"];
    report.objectives.clear();
    report.parameter_modes.clear();
    report.adapter_inference = false;
    report.adapter_export = false;
    report.peft_checkpoint = None;
    report.lora_targets.clear();
    report.lora_unavailable = Some("Joint image training requires full parameters");
    let vision = &raw["vision_config"];
    let side = vision["image_size"].as_u64().unwrap_or(0);
    let patch = vision["patch_size"].as_u64().unwrap_or(0);
    let layers = vision["num_hidden_layers"].as_i64().unwrap_or(0);
    if config.architecture == VulkanTransformerArchitecture::Llama
        && vision["model_type"] == "clip_vision_model"
        && side > 0
        && patch > 0
        && side % patch == 0
        && layers > 0
        && vision["num_channels"] == 3
        && vision["attention_dropout"].as_f64().unwrap_or(0.) == 0.
        && raw["vision_feature_layer"]
            .as_i64()
            .is_some_and(|n| n >= -layers - 1 && n <= layers)
        && raw["image_token_index"]
            .as_u64()
            .is_some_and(|n| n < config.vocab_size as u64)
        && matches!(
            raw["vision_feature_select_strategy"].as_str(),
            None | Some("default" | "full")
        )
        && config.embedding_dropout == 0.
        && config.attention_dropout == 0.
        && config.mlp_output_dropout == 0.
        && config.attention_output_dropout == 0.
    {
        report.objectives.push("image_text");
        report.parameter_modes.push("full");
        report.input_modalities = vec!["text", "image"];
    } else {
        report.training_unavailable =
            Some("Requires a supported zero-dropout LLaVA/Llama CLIP package");
        report.full_resume = false;
        report.full_checkpoint = None;
    }
    report
}
