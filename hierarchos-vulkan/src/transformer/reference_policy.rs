//! Owned policy for the bounded Android reference-arithmetic kernels.
//!
//! C65 added several exact-arithmetic kernel selections to the Android
//! projected-training path. They live here as pure decisions so
//! `transformer.rs` only asks which qualified kernel applies, and so unit
//! tests can check every boundary without a device.
//!
//! These decisions never change desktop selection. Most call paths are
//! compiled only for Android (`#[cfg(target_os = "android")]` blocks). One
//! exception is the attention-scale contract: its pure helper and the
//! geometry filter that calls it compile everywhere, and the caller reaches
//! them only through `#[cfg(target_os = "android")]`-gated kernel candidate
//! selection. Desktop evaluation is still gated off there. The protected
//! shared modules keep their baseline bytes (see `platform_shaders.rs`).

use super::{VulkanMoeRouterScoreFunction, VulkanTransformerArchitecture};

/// Android AVX2 exact top-2 router artifact selected for one architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AndroidMoeRouterKernel {
    /// GPT-OSS selects the two experts before normalizing their weights.
    SelectedSoftmax,
    /// Qwen3.5 MoE and Qwen4 mixed PLE normalize over the full expert
    /// softmax and keep the top-2 weights.
    Softmax,
}

impl AndroidMoeRouterKernel {
    pub(crate) const fn shader(self) -> &'static [u8] {
        match self {
            Self::SelectedSoftmax => {
                include_bytes!("../../shaders/android_avx2_moe_selected_softmax.spv")
            }
            Self::Softmax => include_bytes!("../../shaders/android_avx2_moe_softmax.spv"),
        }
    }
}

/// GPT-OSS expert MLPs use the clipped 1.702-SwiGLU pointwise transform only
/// on the Android AVX2 oracle. MiniMax-M3 dense MLPs keep the baseline pair.
pub(crate) fn gpt_oss_swiglu_selected(
    android_avx2_oracle: bool,
    architecture: VulkanTransformerArchitecture,
    activation_function: &str,
) -> bool {
    android_avx2_oracle
        && architecture == VulkanTransformerArchitecture::GptOss
        && activation_function == "gpt_oss_swiglu"
}

/// True when the pinned ATen AVX2 SGEMM weight-gradient kernel selects its
/// two-row scalar tail. The tail threshold is the output-row count of the
/// matrix; a fused gate_up projection uses twice the intermediate width.
pub(crate) fn android_linear_weight_grad_tail_selected(
    output_dim: usize,
    input_dim: usize,
) -> bool {
    output_dim >= 8 && output_dim % 6 == 2 && input_dim >= 16
}

/// MiniMax-M2's fused expert gate_up projection uses one linear over
/// `2 * intermediate_size` outputs. Its serial weight and input gradients are
/// exact over the zero-masked routed rows only when the fused weight-gradient
/// geometry does not select the split two-row tail.
pub(crate) fn minimax_m2_fused_moe_selected(
    android_avx2_oracle: bool,
    architecture: VulkanTransformerArchitecture,
    combined_rows: usize,
    input_dim: usize,
) -> bool {
    android_avx2_oracle
        && architecture == VulkanTransformerArchitecture::MiniMaxM2
        && combined_rows > 0
        && input_dim > 0
        && !android_linear_weight_grad_tail_selected(combined_rows, input_dim)
}

/// Exact Android router backward geometry for MiniMax-M2's selected sigmoid
/// scores with full selected-weight normalization and no scaling or cap.
pub(crate) fn minimax_m2_router_backward_supported(
    score_function: VulkanMoeRouterScoreFunction,
    normalize_top_k: bool,
    top_k: usize,
    routed_scaling_factor: f32,
    router_logit_softcapping: f32,
    router_group_count: usize,
    router_topk_group: usize,
) -> bool {
    matches!(score_function, VulkanMoeRouterScoreFunction::SigmoidGrouped)
        && normalize_top_k
        && top_k == 2
        && routed_scaling_factor == 1.0
        && router_logit_softcapping == 0.0
        && router_group_count == 1
        && router_topk_group == 1
}

/// Android AVX2 oracle gate for the dedicated MiniMax-M2 router backward.
pub(crate) fn minimax_m2_router_backward_selected(
    android_avx2_oracle: bool,
    architecture: VulkanTransformerArchitecture,
) -> bool {
    android_avx2_oracle && architecture == VulkanTransformerArchitecture::MiniMaxM2
}

/// Android AVX2 oracle gate for the reference ATen cascade-sum row dot used
/// by MiniMax-M2's 16-wide routed-expert routing weights.
pub(crate) fn minimax_m2_row_dot_selected(
    android_avx2_oracle: bool,
    architecture: VulkanTransformerArchitecture,
    dim: usize,
) -> bool {
    android_avx2_oracle
        && architecture == VulkanTransformerArchitecture::MiniMaxM2
        && dim == 16
}

/// Exact router artifact for the three C65 MoE architectures.
pub(crate) fn moe_router_kernel(
    android_avx2_oracle: bool,
    architecture: VulkanTransformerArchitecture,
) -> Option<AndroidMoeRouterKernel> {
    if !android_avx2_oracle {
        return None;
    }
    match architecture {
        VulkanTransformerArchitecture::GptOss => Some(AndroidMoeRouterKernel::SelectedSoftmax),
        VulkanTransformerArchitecture::Qwen35Moe
        | VulkanTransformerArchitecture::Qwen4Exp => Some(AndroidMoeRouterKernel::Softmax),
        _ => None,
    }
}

/// Qwen4 mixed-PLE hyper-connection gate pair.
pub(crate) fn qwen4_ple_selected(
    android_avx2_oracle: bool,
    architecture: VulkanTransformerArchitecture,
) -> bool {
    android_avx2_oracle && architecture == VulkanTransformerArchitecture::Qwen4Exp
}

/// Host gate for the Android AVX2 exact top-2 pair router artifact.
///
/// The artifact implements top-2 softmax selection with renormalized weights
/// over a small expert table, without grouping, capacity or softcapping. Any
/// other router geometry keeps the generic `moe_router_topk` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn android_pair_router_supported(
    score_is_softmax: bool,
    normalize_top_k: bool,
    top_k: usize,
    num_experts: usize,
    router_group_count: usize,
    router_topk_group: usize,
    expert_capacity: usize,
    router_logit_softcapping: f32,
) -> bool {
    score_is_softmax
        && normalize_top_k
        && top_k == 2
        && (2..8).contains(&num_experts)
        && router_group_count == 1
        && router_topk_group == 1
        && expert_capacity == 0
        && router_logit_softcapping == 0.0
}

/// True when the pair router artifact applies to a router configuration.
pub(crate) fn android_pair_router_selected(
    score_function: VulkanMoeRouterScoreFunction,
    normalize_top_k: bool,
    top_k: usize,
    num_experts: usize,
    router_group_count: usize,
    router_topk_group: usize,
    expert_capacity: usize,
    router_logit_softcapping: f32,
) -> bool {
    android_pair_router_supported(
        matches!(score_function, VulkanMoeRouterScoreFunction::Softmax),
        normalize_top_k,
        top_k,
        num_experts,
        router_group_count,
        router_topk_group,
        expert_capacity,
        router_logit_softcapping,
    )
}

/// Narrow-output (`N <= 8`) forward GEMM topology for the Android AVX2
/// oracle. The bounded projected-training profiles use the four-lane
/// interleaved product topology explicitly; desktop keeps the host-derived
/// selector.
pub(crate) const fn android_narrow_output_uses_lane2(
    android_target: bool,
    android_avx2_oracle: bool,
) -> bool {
    android_target && android_avx2_oracle
}

/// Android projected-training narrow-output Lane4 reroute scope. Full
/// training, PEFT, inference, and desktop keep their qualified routing.
pub(crate) const fn android_lane4_selected(
    android_target: bool,
    android_avx2_oracle: bool,
) -> bool {
    android_target && android_avx2_oracle
}

/// Bounded projected-training geometry shared by the Android exact kernels:
/// at most sixteen rows and a vocabulary of at most 320 entries.
pub(crate) const fn android_bounded_projected_geometry(rows: usize, vocab_size: usize) -> bool {
    rows <= 16 && vocab_size <= 320
}

/// Bounded projected-training geometry that requires the Android AVX2 oracle.
pub(crate) const fn android_avx2_bounded_projected_geometry(
    android_avx2_oracle: bool,
    rows: usize,
    vocab_size: usize,
) -> bool {
    android_avx2_oracle && android_bounded_projected_geometry(rows, vocab_size)
}

/// RMSNorm forward rsqrt refinement selection. Android vector-math clones and
/// the Android AVX2 oracle use three Newton refinement steps on aligned,
/// non-pow-RMS widths; every other norm keeps its default refinement.
pub(crate) const fn rmsnorm_extra_rsqrt_refinement(
    android_vector_math: bool,
    android_avx2_oracle: bool,
    pow_rstd: bool,
    dim: usize,
    default: u32,
) -> u32 {
    if (android_vector_math || android_avx2_oracle) && !pow_rstd && dim % 8 == 0 {
        3
    } else {
        default
    }
}

/// RMSNorm eight-lane vector reduction selection on widths that are a
/// multiple of eight under the Android AVX2 oracle.
pub(crate) const fn rmsnorm_vector_reduction(android_avx2_oracle: bool, dim: usize) -> bool {
    android_avx2_oracle && dim % 8 == 0
}

/// Residual join for the projected pow-RMS graph under the Android AVX2
/// oracle, where the identity contribution precedes the variance edge.
pub(crate) const fn rmsnorm_pow_residual_selected(
    rms: bool,
    pow_rstd: bool,
    android_avx2_oracle: bool,
) -> bool {
    rms && pow_rstd && android_avx2_oracle
}

/// Residual join for non-pow RMSNorm on aligned widths under the Android AVX2
/// oracle. Width alignment is the dispatch boundary, not a fixture gate.
pub(crate) const fn rmsnorm_non_pow_residual_selected(
    rms: bool,
    pow_rstd: bool,
    dim: usize,
    android_avx2_oracle: bool,
) -> bool {
    rms && !pow_rstd && dim % 8 == 0 && android_avx2_oracle
}

/// QKV eager-autograd join order on the Android AVX2 oracle. Separate Q/K/V
/// gradients join in V, K, Q order for every architecture except MiniMax-M3
/// VL text. Other targets keep the baseline join decisions.
pub(crate) fn android_eager_qkv_join_in_vkq_order(
    android_avx2_oracle: bool,
    architecture: VulkanTransformerArchitecture,
) -> bool {
    android_avx2_oracle && architecture != VulkanTransformerArchitecture::MiniMaxM3VLText
}

/// Android linear weight-gradient kernel selection: the projected-training
/// AVX2 oracle contract selects the two-row ATen tail; shared-image and
/// full-training jobs keep the serial FMA reduction.
pub(crate) const fn android_linear_weight_grad_uses_avx2_tail(
    android_avx2_oracle: bool,
) -> bool {
    android_avx2_oracle
}

/// Exact CPU-AVX2 attention scale contract per qualified head width.
///
/// The scales are the FP32 words the reference eager attention computes for
/// the hidden/head widths the oracle records: `1/16` for head_dim 4,
/// `1/sqrt(64)` and `1.0` for head_dim 8, and `1/4` for head_dim 16. Any
/// other width or scale keeps the generic attention kernels.
pub(crate) fn android_exact_attention_scale_supported(head_dim: u32, scale_bits: u32) -> bool {
    match head_dim {
        4 => scale_bits == 0x3f00_0000,
        8 => scale_bits == 0x3eb5_04f3 || scale_bits == 0x3f80_0000,
        16 => scale_bits == 0x3e80_0000,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use VulkanTransformerArchitecture as Arch;

    #[test]
    fn gpt_oss_swiglu_requires_oracle_architecture_and_activation() {
        assert!(gpt_oss_swiglu_selected(true, Arch::GptOss, "gpt_oss_swiglu"));
        // Policy off (desktop / no oracle) keeps the baseline pair.
        assert!(!gpt_oss_swiglu_selected(false, Arch::GptOss, "gpt_oss_swiglu"));
        // Other activations and architectures keep the baseline pair.
        for activation in ["silu", "swiglu", "gelu_new", "gpt_oss_swiglu_x"] {
            assert!(!gpt_oss_swiglu_selected(true, Arch::GptOss, activation));
        }
        for architecture in [Arch::Llama, Arch::Qwen2, Arch::MiniMaxM2] {
            assert!(!gpt_oss_swiglu_selected(
                true,
                architecture,
                "gpt_oss_swiglu"
            ));
        }
    }

    #[test]
    fn moe_router_kernel_selects_only_the_three_qualified_architectures() {
        assert_eq!(
            moe_router_kernel(true, Arch::GptOss),
            Some(AndroidMoeRouterKernel::SelectedSoftmax)
        );
        assert_eq!(
            moe_router_kernel(true, Arch::Qwen35Moe),
            Some(AndroidMoeRouterKernel::Softmax)
        );
        assert_eq!(
            moe_router_kernel(true, Arch::Qwen4Exp),
            Some(AndroidMoeRouterKernel::Softmax)
        );
        for architecture in [Arch::Llama, Arch::Qwen2, Arch::Gpt2, Arch::Phi, Arch::Qwen35] {
            assert_eq!(moe_router_kernel(true, architecture), None);
        }
        for architecture in [Arch::GptOss, Arch::Qwen35Moe, Arch::Qwen4Exp] {
            assert_eq!(moe_router_kernel(false, architecture), None);
        }
        assert!(!AndroidMoeRouterKernel::SelectedSoftmax.shader().is_empty());
        assert!(!AndroidMoeRouterKernel::Softmax.shader().is_empty());
        assert_ne!(
            AndroidMoeRouterKernel::SelectedSoftmax.shader(),
            AndroidMoeRouterKernel::Softmax.shader()
        );
    }

    #[test]
    fn qwen4_ple_requires_oracle_and_qwen4_architecture() {
        assert!(qwen4_ple_selected(true, Arch::Qwen4Exp));
        assert!(!qwen4_ple_selected(false, Arch::Qwen4Exp));
        for architecture in [Arch::Qwen35Moe, Arch::GptOss, Arch::Llama, Arch::Qwen2] {
            assert!(!qwen4_ple_selected(true, architecture));
        }
    }

    #[test]
    fn pair_router_accepts_only_the_qualified_top2_renormalized_geometry() {
        let qualified = (true, true, 2, 2, 1, 1, 0, 0.0);
        assert!(android_pair_router_supported(
            qualified.0, qualified.1, qualified.2, qualified.3, qualified.4, qualified.5,
            qualified.6, qualified.7
        ));
        // Existing 2..=7 expert boundary.
        for experts in 2..=7 {
            assert!(android_pair_router_supported(
                true, true, 2, experts, 1, 1, 0, 0.0
            ));
        }
        for experts in [0, 1, 8, 9, 16] {
            assert!(!android_pair_router_supported(
                true, true, 2, experts, 1, 1, 0, 0.0
            ));
        }
        // Top-k must be exactly two and renormalized.
        for top_k in [0, 1, 3, 4] {
            assert!(!android_pair_router_supported(
                true, true, top_k, 4, 1, 1, 0, 0.0
            ));
        }
        assert!(!android_pair_router_supported(
            true, false, 2, 4, 1, 1, 0, 0.0
        ));
        // Softmax only; grouped, capped or capacity routers keep the generic path.
        assert!(!android_pair_router_supported(
            false, true, 2, 4, 1, 1, 0, 0.0
        ));
        assert!(!android_pair_router_supported(
            true, true, 2, 4, 2, 1, 0, 0.0
        ));
        assert!(!android_pair_router_supported(
            true, true, 2, 4, 1, 2, 0, 0.0
        ));
        assert!(!android_pair_router_supported(
            true, true, 2, 4, 1, 1, 1, 0.0
        ));
        assert!(!android_pair_router_supported(
            true, true, 2, 4, 1, 1, 0, 30.0
        ));
        // Score-function wrapper accepts only the Softmax variant.
        assert!(android_pair_router_selected(
            VulkanMoeRouterScoreFunction::Softmax,
            true,
            2,
            4,
            1,
            1,
            0,
            0.0
        ));
        for score in [
            VulkanMoeRouterScoreFunction::SigmoidGrouped,
            VulkanMoeRouterScoreFunction::SparseMixer,
        ] {
            assert!(!android_pair_router_selected(
                score, true, 2, 4, 1, 1, 0, 0.0
            ));
        }
    }

    #[test]
    fn android_runtime_policies_keep_desktop_and_non_oracle_paths() {
        // Narrow-output and Lane4 reroutes require both the Android target and
        // the AVX2 oracle contract.
        assert!(android_narrow_output_uses_lane2(true, true));
        assert!(!android_narrow_output_uses_lane2(false, true));
        assert!(!android_narrow_output_uses_lane2(true, false));
        assert!(!android_narrow_output_uses_lane2(false, false));
        assert!(android_lane4_selected(true, true));
        assert!(!android_lane4_selected(false, true));
        assert!(!android_lane4_selected(true, false));
        assert!(!android_lane4_selected(false, false));
        // Bounded projected geometry is inclusive on both edges.
        for (rows, vocab) in [(1, 1), (16, 320), (6, 32), (16, 1), (1, 320)] {
            assert!(android_bounded_projected_geometry(rows, vocab));
            assert!(android_avx2_bounded_projected_geometry(true, rows, vocab));
            assert!(!android_avx2_bounded_projected_geometry(false, rows, vocab));
        }
        for (rows, vocab) in [(17, 32), (6, 321), (17, 321), (100, 1000)] {
            assert!(!android_bounded_projected_geometry(rows, vocab));
            assert!(!android_avx2_bounded_projected_geometry(true, rows, vocab));
        }
        // RMSNorm refinement/reduction policies.
        assert_eq!(rmsnorm_extra_rsqrt_refinement(true, false, false, 64, 0), 3);
        assert_eq!(rmsnorm_extra_rsqrt_refinement(false, true, false, 16, 0), 3);
        assert_eq!(rmsnorm_extra_rsqrt_refinement(false, false, false, 16, 0), 0);
        assert_eq!(rmsnorm_extra_rsqrt_refinement(true, true, true, 16, 1), 1);
        assert_eq!(rmsnorm_extra_rsqrt_refinement(true, true, false, 12, 2), 2);
        assert!(rmsnorm_vector_reduction(true, 16));
        assert!(!rmsnorm_vector_reduction(true, 12));
        assert!(!rmsnorm_vector_reduction(false, 16));
        // Residual join policies.
        assert!(rmsnorm_pow_residual_selected(true, true, true));
        assert!(!rmsnorm_pow_residual_selected(true, true, false));
        assert!(!rmsnorm_pow_residual_selected(true, false, true));
        assert!(!rmsnorm_pow_residual_selected(false, true, true));
        assert!(rmsnorm_non_pow_residual_selected(true, false, 16, true));
        assert!(!rmsnorm_non_pow_residual_selected(true, false, 12, true));
        assert!(!rmsnorm_non_pow_residual_selected(true, true, 16, true));
        assert!(!rmsnorm_non_pow_residual_selected(false, false, 16, true));
        assert!(!rmsnorm_non_pow_residual_selected(true, false, 16, false));
        // QKV join order: Android AVX2 oracle only, MiniMax-M3 VL text excluded.
        for architecture in [
            Arch::Llama,
            Arch::Qwen2,
            Arch::MiniMaxM2,
            Arch::Gpt2,
            Arch::Phi,
        ] {
            assert!(android_eager_qkv_join_in_vkq_order(true, architecture));
            assert!(!android_eager_qkv_join_in_vkq_order(false, architecture));
        }
        assert!(!android_eager_qkv_join_in_vkq_order(true, Arch::MiniMaxM3VLText));
        // Linear weight-gradient tail selection.
        assert!(android_linear_weight_grad_uses_avx2_tail(true));
        assert!(!android_linear_weight_grad_uses_avx2_tail(false));
    }

    #[test]
    fn attention_scale_contract_accepts_exact_words_only() {
        assert!(android_exact_attention_scale_supported(4, 0x3f00_0000));
        assert!(android_exact_attention_scale_supported(8, 0x3eb5_04f3));
        assert!(android_exact_attention_scale_supported(8, 0x3f80_0000));
        assert!(android_exact_attention_scale_supported(16, 0x3e80_0000));
        // A valid scale for one width is not valid for another.
        assert!(!android_exact_attention_scale_supported(4, 0x3e80_0000));
        assert!(!android_exact_attention_scale_supported(4, 0x3eb5_04f3));
        assert!(!android_exact_attention_scale_supported(8, 0x3e80_0000));
        assert!(!android_exact_attention_scale_supported(8, 0x3f00_0000));
        assert!(!android_exact_attention_scale_supported(16, 0x3eb5_04f3));
        assert!(!android_exact_attention_scale_supported(16, 0x3f80_0000));
        // Unqualified widths keep the generic kernels for any scale.
        for head_dim in [0, 1, 2, 3, 5, 6, 7, 9, 15, 17, 32, 64, 128] {
            for scale in [0x3f00_0000, 0x3eb5_04f3, 0x3f80_0000, 0x3e80_0000] {
                assert!(!android_exact_attention_scale_supported(head_dim, scale));
            }
        }
    }
}
