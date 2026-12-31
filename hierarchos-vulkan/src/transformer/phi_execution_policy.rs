//! Focused Phi reference-compatible execution policy.
//!
//! All Phi-specific arithmetic and dispatch decisions live here as one typed
//! policy plus one shared geometry contract. Orchestration in `transformer.rs`
//! only asks the policy which qualified kernel contract applies; it does not
//! repeat architecture or geometry predicates inline.

use anyhow::{ensure, Result};

use super::{AttentionPush, VulkanTransformerArchitecture};
use crate::CpuAdamWHyperParams;

// Shared Phi seq4 attention geometry contract. The numeric values are mirrored
// in `shaders/phi_attention_geometry_contract.glsl` and checked against both
// copies by `validation/check_phi_attention_contract.py`.
pub(crate) const PHI_ATTENTION_QUERY_SEQ_LEN: u32 = 4;
pub(crate) const PHI_ATTENTION_KEY_VALUE_SEQ_LEN: u32 = 4;
pub(crate) const PHI_ATTENTION_NUM_HEADS: u32 = 2;
pub(crate) const PHI_ATTENTION_NUM_KEY_VALUE_HEADS: u32 = 1;
pub(crate) const PHI_ATTENTION_QUERY_HIDDEN_SIZE: u32 = 16;
pub(crate) const PHI_ATTENTION_VALUE_HIDDEN_SIZE: u32 = 8;
pub(crate) const PHI_ATTENTION_SCALE_BITS: u32 = 0x3eb5_04f3;
pub(crate) const PHI_ATTENTION_CAUSAL: u32 = 1;
pub(crate) const PHI_ATTENTION_WINDOW_SIZE: u32 = 0;
pub(crate) const PHI_ATTENTION_UNFUSED_QK: u32 = 0;

/// Exact host-side boundary predicate. The shaders keep their own defensive
/// copy of the same checks; both sides draw their numeric bounds from the
/// declarative contract checked by the validation script.
pub(crate) fn phi_attention_geometry_supported(push: &AttentionPush) -> bool {
    push.batch_size > 0
        && push.query_seq_len == PHI_ATTENTION_QUERY_SEQ_LEN
        && push.key_value_seq_len == PHI_ATTENTION_KEY_VALUE_SEQ_LEN
        && push.num_heads == PHI_ATTENTION_NUM_HEADS
        && push.num_key_value_heads == PHI_ATTENTION_NUM_KEY_VALUE_HEADS
        && push.query_hidden_size == PHI_ATTENTION_QUERY_HIDDEN_SIZE
        && push.value_hidden_size == PHI_ATTENTION_VALUE_HIDDEN_SIZE
        && push.scale.to_bits() == PHI_ATTENTION_SCALE_BITS
        && push.causal == PHI_ATTENTION_CAUSAL
        && push.window_size == PHI_ATTENTION_WINDOW_SIZE
        && push.softcap == 0.0
        && push.value_scale == 1.0
        && push.dropout_p == 0.0
        && push.has_sink == 0
        && push.alibi_mode == 0
        && push.relative_bias_mode == 0
        && push.query_position_offset == 0
        && push.has_sparse_mask == 0
        && push.compressed_key_count == 0
        && push.paged_kv == 0
        && push.unfused_qk == PHI_ATTENTION_UNFUSED_QK
}

/// Typed execution policy for the bounded Phi reference-compatible contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PhiExecutionPolicy {
    /// True only for `VulkanTransformerArchitecture::Phi`.
    architecture: bool,
    /// Bounded Android vector-math request geometry (`rows <= 16`,
    /// `vocab <= 320`). Artifact selection remains gated to Android at the
    /// loading site; this flag expresses the policy precondition for tests.
    bounded_vector_assets: bool,
    /// Exact LayerNorm forward/backward artifacts (hidden size 16).
    exact_layernorm_assets: bool,
    /// Phi seq4 attention forward/backward artifacts.
    seq4_attention_assets: bool,
    /// VML-SINCOS backward RoPE artifact.
    vml_sincos_rope_backward_assets: bool,
    /// Narrow-output lane4 linear-bias artifact.
    narrow_linear_assets: bool,
}

impl PhiExecutionPolicy {
    pub(crate) const fn disabled() -> Self {
        Self {
            architecture: false,
            bounded_vector_assets: false,
            exact_layernorm_assets: false,
            seq4_attention_assets: false,
            vml_sincos_rope_backward_assets: false,
            narrow_linear_assets: false,
        }
    }

    pub(crate) fn for_model(
        architecture: VulkanTransformerArchitecture,
        hidden_size: usize,
        rows: usize,
        vocab_size: usize,
        vector_math: bool,
    ) -> Self {
        let is_phi = architecture == VulkanTransformerArchitecture::Phi;
        let bounded = vector_math && rows <= 16 && vocab_size <= 320;
        let phi_bounded = is_phi && bounded;
        Self {
            architecture: is_phi,
            bounded_vector_assets: bounded,
            exact_layernorm_assets: phi_bounded && hidden_size == 16,
            seq4_attention_assets: phi_bounded,
            vml_sincos_rope_backward_assets: phi_bounded,
            narrow_linear_assets: phi_bounded,
        }
    }

    pub(crate) fn seq4_attention_assets_enabled(&self) -> bool {
        self.seq4_attention_assets
    }

    pub(crate) fn exact_layernorm_assets_enabled(&self) -> bool {
        self.exact_layernorm_assets
    }

    pub(crate) fn vml_sincos_rope_backward_assets_enabled(&self) -> bool {
        self.vml_sincos_rope_backward_assets
    }

    /// Host dispatch gate for the Phi seq4 attention artifacts. Mirrors the
    /// shader's defensive geometry predicate.
    pub(crate) fn phi_attention_supported(&self, push: &AttentionPush) -> bool {
        self.seq4_attention_assets && phi_attention_geometry_supported(push)
    }

    /// Phi NewGELUActivation backward uses the compound autograd staging.
    pub(crate) fn gelu_new_backward_required(&self, activation: &str) -> bool {
        self.architecture && matches!(activation, "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast")
    }

    /// Select the branch-ordered NewGELU backward kernel. The shared
    /// image-text GPT-2 composition installs its own branch-ordered kernel in
    /// the tanh slot, so the generic compound kernel must not displace it.
    pub(crate) fn compound_gelu_new_backward_required(
        &self,
        activation: &str,
        dedicated_new_gelu_installed: bool,
    ) -> bool {
        self.gelu_new_backward_required(activation)
            || (activation == "gelu_new" && !dedicated_new_gelu_installed)
    }

    /// Phi's parallel decoder residual is `input + (attention + mlp)`; the
    /// branch sum is materialized first so the final association matches the
    /// reference without changing other pre-norm architectures.
    pub(crate) fn parallel_residual_association(
        &self,
        parallel_residual: bool,
        shared_pre_norm: bool,
        residual_connection_post_layernorm: bool,
        post_mlp_output_norm: bool,
        post_sublayer_norm: bool,
        post_residual_norm: bool,
        residual_multiplier: f32,
    ) -> bool {
        self.architecture
            && parallel_residual
            && shared_pre_norm
            && !residual_connection_post_layernorm
            && !post_mlp_output_norm
            && !post_sublayer_norm
            && !post_residual_norm
            && residual_multiplier == 1.0
    }

    /// Shared-pre-norm backward accumulation in reference eager-autograd
    /// order: `(((fc1_input + V_input) + K_input) + Q_input)`.
    pub(crate) fn reverse_shared_norm_accumulation(
        &self,
        attention_gate_is_none: bool,
        has_q_proj: bool,
        has_k_proj: bool,
        has_v_proj: bool,
    ) -> bool {
        self.architecture
            && attention_gate_is_none
            && has_q_proj
            && has_k_proj
            && has_v_proj
    }

    /// Narrow-output (N <= 8) lane4 exact-FMA linear bias artifact.
    pub(crate) fn narrow_linear_bias_supported(
        &self,
        projection_only: bool,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
    ) -> bool {
        self.narrow_linear_assets
            && !projection_only
            && (1..=8).contains(&output_dim)
            && (2..=16).contains(&rows)
            && (1..=256).contains(&input_dim)
            && output_dim <= 256
    }

    /// Phi CPU AdamW selection (single-tensor exact policy).
    pub fn cpu_adamw_selected(&self) -> bool {
        self.architecture
    }
}

/// Public selection predicate used by the Android job runner.
pub fn phi_cpu_adamw_selection(op: &str, vector_math: bool, architecture: &str) -> bool {
    op == "train" && vector_math && architecture == "phi"
}

/// Public default hyperparameter contract for the Phi CPU AdamW policy.
pub fn phi_cpu_adamw_hyperparams(lr: f64) -> Result<CpuAdamWHyperParams> {
    ensure!(lr > 0. && lr <= 0.01, "Learning rate out of bounds");
    let policy = CpuAdamWHyperParams {
        lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1.0e-8,
        weight_decay: 0.1,
    };
    policy.validate()?;
    Ok(policy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phi_push() -> AttentionPush {
        AttentionPush {
            batch_size: 1,
            query_seq_len: PHI_ATTENTION_QUERY_SEQ_LEN,
            key_value_seq_len: PHI_ATTENTION_KEY_VALUE_SEQ_LEN,
            query_hidden_size: PHI_ATTENTION_QUERY_HIDDEN_SIZE,
            value_hidden_size: PHI_ATTENTION_VALUE_HIDDEN_SIZE,
            num_heads: PHI_ATTENTION_NUM_HEADS,
            num_key_value_heads: PHI_ATTENTION_NUM_KEY_VALUE_HEADS,
            window_size: PHI_ATTENTION_WINDOW_SIZE,
            scale: f32::from_bits(PHI_ATTENTION_SCALE_BITS),
            value_scale: 1.0,
            softcap: 0.0,
            alibi_mode: 0,
            alibi_bias_max: 0.0,
            dropout_p: 0.0,
            rng_step: 0,
            rng_site: 0,
            rng_seed: 0,
            has_sink: 0,
            causal: PHI_ATTENTION_CAUSAL,
            relative_bias_mode: 0,
            relative_bias_num_buckets: 0,
            relative_bias_max_distance: 0,
            query_position_offset: 0,
            has_sparse_mask: 0,
            compressed_key_count: 0,
            compressed_key_rate: 0,
            paged_kv: 0,
            kv_page_size: 0,
            kv_page_table_stride: 0,
            unfused_qk: PHI_ATTENTION_UNFUSED_QK,
        }
    }

    #[test]
    fn accepts_qualified_seq4_geometry() {
        assert!(phi_attention_geometry_supported(&phi_push()));
        let policy = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Phi,
            16,
            12,
            64,
            true,
        );
        assert!(policy.phi_attention_supported(&phi_push()));
    }

    #[test]
    fn rejects_unsupported_sequence_and_head_boundaries() {
        let mut push = phi_push();
        push.query_seq_len = 3;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.key_value_seq_len = 5;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.query_hidden_size = 15;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.query_hidden_size = 32;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.value_hidden_size = 16;
        assert!(!phi_attention_geometry_supported(&push));
    }

    #[test]
    fn rejects_unsupported_grouping_masking_and_layout() {
        let mut push = phi_push();
        push.num_heads = 1;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.num_key_value_heads = 2;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.has_sparse_mask = 1;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.query_position_offset = 1;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.unfused_qk = 1;
        assert!(!phi_attention_geometry_supported(&push));
        let mut push = phi_push();
        push.scale = f32::from_bits(0x3e80_0000);
        assert!(!phi_attention_geometry_supported(&push));
    }

    #[test]
    fn rejects_when_policy_is_unavailable_or_not_phi() {
        let push = phi_push();
        assert!(!PhiExecutionPolicy::disabled().phi_attention_supported(&push));
        let non_phi = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Gpt2,
            64,
            12,
            320,
            true,
        );
        assert!(!non_phi.phi_attention_supported(&push));
        let non_vector = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Phi,
            16,
            12,
            64,
            false,
        );
        assert!(!non_vector.phi_attention_supported(&push));
    }

    #[test]
    fn enforces_capability_geometry_bounds_and_activation_routes() {
        // Backend capability restriction: vector math off disables every
        // bounded asset even for the Phi architecture.
        let no_vector = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Phi,
            16,
            12,
            64,
            false,
        );
        assert!(no_vector.architecture);
        assert!(!no_vector.exact_layernorm_assets_enabled());
        assert!(!no_vector.seq4_attention_assets_enabled());
        assert!(!no_vector.vml_sincos_rope_backward_assets_enabled());
        assert!(!no_vector.narrow_linear_bias_supported(false, 12, 16, 8));
        assert!(!no_vector.phi_attention_supported(&phi_push()));
        // Geometry bounds: rows > 16 or vocab > 320 disable the bounded
        // vector assets while the architecture flag stays Phi.
        for (rows, vocab) in [(17usize, 64usize), (12, 321)] {
            let policy = PhiExecutionPolicy::for_model(
                VulkanTransformerArchitecture::Phi,
                16,
                rows,
                vocab,
                true,
            );
            assert!(policy.architecture);
            assert!(!policy.exact_layernorm_assets_enabled());
            assert!(!policy.seq4_attention_assets_enabled());
            assert!(!policy.vml_sincos_rope_backward_assets_enabled());
            assert!(!policy.narrow_linear_bias_supported(false, 12, 16, 8));
        }
        // Hidden-size bound: exact LayerNorm is hidden-size 16 only, while
        // the other bounded Phi assets remain available.
        let hidden32 = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Phi,
            32,
            12,
            64,
            true,
        );
        assert!(!hidden32.exact_layernorm_assets_enabled());
        assert!(hidden32.seq4_attention_assets_enabled());
        assert!(hidden32.vml_sincos_rope_backward_assets_enabled());
        // Activation semantics: only the NewGELU-equivalent names select the
        // compound backward, and only for the Phi architecture.
        let phi = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Phi,
            16,
            12,
            64,
            true,
        );
        for activation in ["gelu_new", "gelu_pytorch_tanh", "gelu_fast"] {
            assert!(phi.gelu_new_backward_required(activation));
        }
        for activation in ["gelu", "silu", "relu"] {
            assert!(!phi.gelu_new_backward_required(activation));
        }
        let non_phi = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Llama,
            16,
            12,
            64,
            true,
        );
        assert!(!non_phi.gelu_new_backward_required("gelu_new"));
        assert!(non_phi.compound_gelu_new_backward_required("gelu_new", false));
        assert!(!non_phi.compound_gelu_new_backward_required("gelu_new", true));
        assert!(phi.compound_gelu_new_backward_required("gelu_pytorch_tanh", true));
        // The fin8 reversal removed the intermediate_size >= 128 selector:
        // outside Phi the generic compound kernel is chosen only for the
        // `gelu_new` name and only when the active slot does not already
        // hold a dedicated branch-ordered kernel (the shared image-text
        // GPT-2 composition). Other activations and aliases stay on the
        // slot kernel regardless of width.
        for activation in ["gelu", "silu", "relu", "gelu_pytorch_tanh", "gelu_fast"] {
            assert!(!non_phi.compound_gelu_new_backward_required(activation, false));
            assert!(!non_phi.compound_gelu_new_backward_required(activation, true));
        }
        assert!(!phi.compound_gelu_new_backward_required("silu", false));
        assert!(!phi.compound_gelu_new_backward_required("gelu", false));
        assert!(!non_phi.parallel_residual_association(
            true, true, false, false, false, false, 1.0
        ));
        assert!(!non_phi.reverse_shared_norm_accumulation(true, true, true, true));
        assert!(!non_phi.cpu_adamw_selected());
        assert!(phi.cpu_adamw_selected());
        // Narrow linear selection bounds: rows 2..=16, output <= 8, input <= 256.
        assert!(!phi.narrow_linear_bias_supported(false, 1, 16, 8));
        assert!(!phi.narrow_linear_bias_supported(false, 17, 16, 8));
        assert!(!phi.narrow_linear_bias_supported(false, 12, 257, 8));
        assert!(!phi.narrow_linear_bias_supported(false, 12, 16, 0));
    }

    #[test]
    fn policy_selects_layernorm_rope_linear_residual_and_optimizer() {
        let policy = PhiExecutionPolicy::for_model(
            VulkanTransformerArchitecture::Phi,
            16,
            12,
            64,
            true,
        );
        assert!(policy.exact_layernorm_assets_enabled());
        assert!(policy.seq4_attention_assets_enabled());
        assert!(policy.vml_sincos_rope_backward_assets_enabled());
        assert!(policy.gelu_new_backward_required("gelu_new"));
        assert!(!policy.gelu_new_backward_required("silu"));
        assert!(policy.parallel_residual_association(
            true,
            true,
            false,
            false,
            false,
            false,
            1.0
        ));
        assert!(!policy.parallel_residual_association(
            true,
            true,
            false,
            false,
            false,
            false,
            2.0
        ));
        assert!(policy.reverse_shared_norm_accumulation(true, true, true, true));
        assert!(!policy.reverse_shared_norm_accumulation(false, true, true, true));
        assert!(policy.narrow_linear_bias_supported(false, 12, 16, 8));
        assert!(!policy.narrow_linear_bias_supported(false, 12, 16, 9));
        assert!(!policy.narrow_linear_bias_supported(true, 12, 16, 8));
        assert!(phi_cpu_adamw_selection("train", true, "phi"));
        assert!(!phi_cpu_adamw_selection("infer", true, "phi"));
        assert!(!phi_cpu_adamw_hyperparams(0.0).is_ok());
        assert!(phi_cpu_adamw_hyperparams(0.001).is_ok());
    }
}
