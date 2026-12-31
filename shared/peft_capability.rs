//! Honest PEFT capability for trainable causal graphs.
//!
//! The protected backend (`hierarchos-vulkan`) rejects LoRA attachment for a
//! few architectures inside `configure_lora` / `enable_lora`. Studio capability
//! discovery must not advertise a LoRA control that would fail at run time, so
//! both Desktop Studio and the Android runner consult this list before offering
//! LoRA. Full-parameter training remains available for these architectures where
//! the graph supports it.

/// Returns the backend's reason when LoRA/PEFT training is not implemented for
/// `model_type` (the Hugging Face architecture string).
///
/// This delegates to the shared backend authority so Desktop Studio, Android
/// Studio and the framework attachment paths cannot drift apart.
pub fn lora_unavailable_reason(model_type: &str) -> Option<&'static str> {
    hierarchos_vulkan::training_capability::lora_unavailable_reason(model_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_architectures_report_a_reason_and_supported_ones_do_not() {
        for name in ["albert", "t5_gemma_module"] {
            assert!(lora_unavailable_reason(name).is_some(), "{name}");
        }
        // Falcon-H1 and other special-cased causal hybrids have real PEFT
        // attachment branches and must stay advertised.
        for name in [
            "gpt2", "llama", "qwen2", "qwen3", "qwen3_moe", "gemma3", "gpt_oss", "mixtral",
            "falcon_h1", "kimi_linear", "deepseek_v4", "qwen3_next", "qwen3_5_text",
            "qwen3_5_moe_text", "dbrx", "olmo_hybrid", "qwen4_exp",
        ] {
            assert!(lora_unavailable_reason(name).is_none(), "{name}");
        }
    }
}
