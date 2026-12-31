//! Backend-specific bytecode for operations with a shared descriptor ABI.
//! Keep the original portable modules and vendor selection on desktop.
//! Android compiles in its independently qualified arithmetic schedules.

#[cfg(not(target_os = "android"))]
pub(crate) use crate::vendor::silu_backward_kernel;

#[cfg(target_os = "android")]
pub(crate) fn silu_backward_kernel(
    device: &crate::VulkanDevice,
) -> anyhow::Result<crate::vulkan::ComputeKernel> {
    crate::vulkan::ComputeKernel::new(
        device,
        include_bytes!("../shaders/android_silu_backward.spv"),
        3,
        4,
    )
}

#[cfg(target_os = "android")]
pub(crate) const LINEAR_BIAS_FORWARD_LANE2_SPV: &[u8] =
    include_bytes!("../shaders/android_linear_bias_forward_lane2.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const LINEAR_BIAS_FORWARD_LANE2_SPV: &[u8] =
    include_bytes!("../shaders/linear_bias_forward_lane2.spv");

#[cfg(target_os = "android")]
pub(crate) const LINEAR_FORWARD_LANE2_SPV: &[u8] =
    include_bytes!("../shaders/android_linear_forward_lane2.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const LINEAR_FORWARD_LANE2_SPV: &[u8] =
    include_bytes!("../shaders/linear_forward_lane2.spv");

#[cfg(target_os = "android")]
pub(crate) const MOE_EXPERT_FORWARD_SPV: &[u8] =
    include_bytes!("../shaders/android_transformer_moe_expert_forward.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const MOE_EXPERT_FORWARD_SPV: &[u8] =
    include_bytes!("../shaders/transformer_moe_expert_forward.spv");

#[cfg(target_os = "android")]
pub(crate) const MOE_ROW_DOT_SPV: &[u8] =
    include_bytes!("../shaders/android_transformer_moe_row_dot.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const MOE_ROW_DOT_SPV: &[u8] =
    include_bytes!("../shaders/transformer_moe_row_dot.spv");

#[cfg(target_os = "android")]
pub(crate) const RMS_NORM_FORWARD_SPV: &[u8] =
    include_bytes!("../shaders/android_transformer_rms_norm_forward.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const RMS_NORM_FORWARD_SPV: &[u8] =
    include_bytes!("../shaders/transformer_rms_norm_forward.spv");

#[cfg(target_os = "android")]
pub(crate) const RMS_NORM_INPUT_GRAD_RESIDUAL_SPV: &[u8] =
    include_bytes!("../shaders/android_transformer_rms_norm_input_grad_residual.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const RMS_NORM_INPUT_GRAD_RESIDUAL_SPV: &[u8] =
    include_bytes!("../shaders/transformer_rms_norm_input_grad_residual.spv");

#[cfg(target_os = "android")]
pub(crate) const RMS_NORM_INPUT_GRAD_SPV: &[u8] =
    include_bytes!("../shaders/android_transformer_rms_norm_input_grad.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const RMS_NORM_INPUT_GRAD_SPV: &[u8] =
    include_bytes!("../shaders/transformer_rms_norm_input_grad.spv");

#[cfg(target_os = "android")]
pub(crate) const RMS_NORM_PARAM_GRAD_SPV: &[u8] =
    include_bytes!("../shaders/android_transformer_rms_norm_param_grad.spv");
#[cfg(not(target_os = "android"))]
pub(crate) const RMS_NORM_PARAM_GRAD_SPV: &[u8] =
    include_bytes!("../shaders/transformer_rms_norm_param_grad.spv");

/// Sigmoid and attention-gate modules with one shared descriptor ABI.
///
/// The portable modules under their original names are the protected
/// pre-WMMA baseline shared with desktop. Android selects its own relocated
/// copies, whose source matches ATen's sigmoid (`1 / (1 + SLEEF u10 exp(-x))`
/// with a correctly rounded FP32 division). The four operations are the only
/// ones this policy covers; every other shader keeps its existing selection.
#[derive(Clone, Copy)]
pub(crate) struct SigmoidGateShaders {
    pub(crate) sigmoid_forward: &'static [u8],
    pub(crate) sigmoid_backward: &'static [u8],
    pub(crate) attention_gate_forward: &'static [u8],
    pub(crate) attention_gate_backward: &'static [u8],
}

/// Android is the only platform that opts into the relocated exact sigmoid
/// and attention-gate modules. Desktop keeps the protected baseline bytes.
pub(crate) const fn exact_sigmoid_gate_policy(android_target: bool) -> bool {
    android_target
}

pub(crate) const fn sigmoid_gate_shaders(android_exact: bool) -> SigmoidGateShaders {
    if android_exact {
        SigmoidGateShaders {
            sigmoid_forward: include_bytes!("../shaders/android_sigmoid_forward.spv"),
            sigmoid_backward: include_bytes!("../shaders/android_sigmoid_backward.spv"),
            attention_gate_forward: include_bytes!(
                "../shaders/android_transformer_attention_gate_forward.spv"
            ),
            attention_gate_backward: include_bytes!(
                "../shaders/android_transformer_attention_gate_backward.spv"
            ),
        }
    } else {
        SigmoidGateShaders {
            sigmoid_forward: include_bytes!("../shaders/sigmoid_forward.spv"),
            sigmoid_backward: include_bytes!("../shaders/sigmoid_backward.spv"),
            attention_gate_forward: include_bytes!(
                "../shaders/transformer_attention_gate_forward.spv"
            ),
            attention_gate_backward: include_bytes!(
                "../shaders/transformer_attention_gate_backward.spv"
            ),
        }
    }
}

pub(crate) fn platform_sigmoid_gate_shaders() -> SigmoidGateShaders {
    sigmoid_gate_shaders(exact_sigmoid_gate_policy(cfg!(target_os = "android")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_spirv(name: &str, bytes: &[u8]) {
        assert!(bytes.len() >= 4 && bytes.len() % 4 == 0, "{name}: not a SPIR-V word stream");
        assert_eq!(&bytes[..4], &[0x03, 0x02, 0x23, 0x07], "{name}: bad SPIR-V magic");
    }

    #[test]
    fn desktop_policy_keeps_protected_baseline_modules() {
        assert!(!exact_sigmoid_gate_policy(false));
        let baseline = sigmoid_gate_shaders(false);
        let android = sigmoid_gate_shaders(true);
        assert_eq!(baseline.sigmoid_forward, include_bytes!("../shaders/sigmoid_forward.spv"));
        assert_eq!(baseline.sigmoid_backward, include_bytes!("../shaders/sigmoid_backward.spv"));
        assert_eq!(
            baseline.attention_gate_forward,
            include_bytes!("../shaders/transformer_attention_gate_forward.spv")
        );
        assert_eq!(
            baseline.attention_gate_backward,
            include_bytes!("../shaders/transformer_attention_gate_backward.spv")
        );
        for (name, module) in [
            ("sigmoid_forward", baseline.sigmoid_forward),
            ("sigmoid_backward", baseline.sigmoid_backward),
            ("attention_gate_forward", baseline.attention_gate_forward),
            ("attention_gate_backward", baseline.attention_gate_backward),
        ] {
            assert_spirv(name, module);
        }
        assert_ne!(baseline.sigmoid_forward, android.sigmoid_forward);
        assert_ne!(baseline.sigmoid_backward, android.sigmoid_backward);
        assert_ne!(baseline.attention_gate_forward, android.attention_gate_forward);
        assert_ne!(baseline.attention_gate_backward, android.attention_gate_backward);
    }

    #[test]
    fn android_policy_selects_relocated_exact_modules() {
        assert!(exact_sigmoid_gate_policy(true));
        let android = sigmoid_gate_shaders(true);
        assert_eq!(
            android.sigmoid_forward,
            include_bytes!("../shaders/android_sigmoid_forward.spv")
        );
        assert_eq!(
            android.sigmoid_backward,
            include_bytes!("../shaders/android_sigmoid_backward.spv")
        );
        assert_eq!(
            android.attention_gate_forward,
            include_bytes!("../shaders/android_transformer_attention_gate_forward.spv")
        );
        assert_eq!(
            android.attention_gate_backward,
            include_bytes!("../shaders/android_transformer_attention_gate_backward.spv")
        );
        for (name, module) in [
            ("sigmoid_forward", android.sigmoid_forward),
            ("sigmoid_backward", android.sigmoid_backward),
            ("attention_gate_forward", android.attention_gate_forward),
            ("attention_gate_backward", android.attention_gate_backward),
        ] {
            assert_spirv(name, module);
        }
    }

    #[test]
    fn platform_selection_matches_target_os() {
        let selected = platform_sigmoid_gate_shaders();
        let expected = sigmoid_gate_shaders(cfg!(target_os = "android"));
        assert_eq!(selected.sigmoid_forward, expected.sigmoid_forward);
        assert_eq!(selected.sigmoid_backward, expected.sigmoid_backward);
        assert_eq!(selected.attention_gate_forward, expected.attention_gate_forward);
        assert_eq!(selected.attention_gate_backward, expected.attention_gate_backward);
        if cfg!(target_os = "android") {
            assert_eq!(
                selected.sigmoid_forward,
                include_bytes!("../shaders/android_sigmoid_forward.spv")
            );
        } else {
            assert_eq!(
                selected.sigmoid_forward,
                include_bytes!("../shaders/sigmoid_forward.spv")
            );
        }
    }
}
