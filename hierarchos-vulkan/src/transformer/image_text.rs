//! Trainable shared CLIP image adapter composed with an ordinary text package.
//! This composition has its own package identity; it does not impersonate an
//! upstream multimodal architecture or change the text checkpoint configuration.
use super::vision::{LlavaForward, LlavaTrainResult, VulkanLlava};
use super::*;

#[cfg(test)]
#[path = "shared_cpu_training_tests.rs"]
mod cpu_training_tests;

#[cfg(test)]
#[path = "rdna3_text_attention_tests.rs"]
mod rdna3_text_attention_tests;

/// A package contains `config.json` with model_type=hierarchos_image_text and
/// schema=1, an unchanged text HF package in `text/`, and a trainable
/// hierarchos_clip_adapter package in `image/`. Images are fixed-resolution NCHW.
pub struct VulkanImageText {
    graph: VulkanLlava,
    decoder: Option<Box<VulkanTransformer>>,
}

impl VulkanImageText {
    pub fn from_hf_package(
        device: VulkanDevice,
        directory: impl AsRef<Path>,
        batch_size: usize,
        seq_len: usize,
        image_count: usize,
    ) -> Result<Self> {
        // Batch the text and vision parameter uploads into one submission for
        // the whole image-text graph on Android; nested transformer
        // constructors join this open session instead of opening their own.
        // Desktop keeps the direct mapped-write path (LXXXIV Phase 15).
        #[cfg(target_os = "android")]
        let session = device.begin_compute_session()?;
        let outcome = Self::from_hf_package_inner(
            device.clone(),
            directory.as_ref(),
            batch_size,
            seq_len,
            image_count,
        );
        #[cfg(target_os = "android")]
        {
            session.finish(outcome)
        }
        #[cfg(not(target_os = "android"))]
        {
            outcome
        }
    }

    fn from_hf_package_inner(
        device: VulkanDevice,
        directory: &Path,
        batch_size: usize,
        seq_len: usize,
        image_count: usize,
    ) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.join("config.json"))?)?;
        if config["model_type"].as_str() != Some("hierarchos_image_text")
            || config["schema"].as_u64() != Some(1)
        {
            bail!("shared image-text package requires model_type=hierarchos_image_text, schema=1");
        }
        let joint = match config["text_mode"].as_str() {
            None | Some("causal") => false,
            Some("encoder_decoder") => true,
            Some(mode) => bail!("unsupported shared image-text mode {mode}"),
        };
        let mut text = if joint {
            VulkanTransformer::from_hf_dense_text_encoder_package(
                device.clone(),
                &directory.join("text"),
                batch_size,
                seq_len,
            )?
        } else {
            VulkanTransformer::from_hf_package(
                device.clone(),
                directory.join("text"),
                batch_size,
                seq_len,
            )?
        };
        let mut decoder = if joint {
            if !matches!(
                text.config.architecture,
                VulkanTransformerArchitecture::Bart
                    | VulkanTransformerArchitecture::T5
                    | VulkanTransformerArchitecture::SwitchTransformers
            ) {
                bail!("joint image training currently requires BART, T5 or Switch");
            }
            let mut decoder = Box::new(VulkanTransformer::from_hf_package_with_encoder_seq_len(
                device.clone(),
                directory.join("text"),
                batch_size,
                seq_len,
                seq_len,
            )?);
            decoder.share_encoder_embedding(&text)?;
            if aten_vector_width() == 8 {
                decoder.kernels.bias_grad = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/vision_bias_grad_cpu_avx2.spv"),
                    2,
                    8,
                )?;
            }
            Some(decoder)
        } else {
            None
        };
        // CPU arithmetic specializations are admitted only for the independently
        // measured AVX2 geometries. Other packages retain the general kernels.
        let measured_rows = batch_size == 2 && seq_len == 8;
        let wide = measured_rows
            && text.config.hidden_size == 64
            && text.config.num_heads == 4
            && matches!(text.config.num_key_value_heads, 2 | 4)
            && matches!(
                text.config.architecture,
                VulkanTransformerArchitecture::Gpt2 | VulkanTransformerArchitecture::Llama
            );
        let small_gemma4 = measured_rows
            && text.config.architecture == VulkanTransformerArchitecture::Gemma4
            && text.config.hidden_size == 16
            && text.config.num_heads == 2
            && matches!(text.config.num_key_value_heads, 1 | 2);
        // Android admission rejects the Float64 capability used by the CPU-parity
        // AVX2/AVX-512 modules. Android uses the shared generic FP32 kernels.
        if !cfg!(target_os = "android") && aten_vector_width() == 8 && (wide || small_gemma4) {
            let input_gradient_spv: &[u8] = if wide {
                include_bytes!("../../shaders/vision_linear_input_grad_wide_cpu_avx2.spv")
            } else {
                include_bytes!("../../shaders/vision_linear_input_grad_cpu_avx2.spv")
            };
            text.kernels.cpu_row_gemm = Some((
                vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/vision_linear_cpu_avx2.spv"),
                    4,
                    16,
                )?,
                vulkan::ComputeKernel::new(&device, input_gradient_spv, 4, 16)?,
            ));
            text.kernels.cpu_wide_row_gemm = wide;
            let weight_gradient_spv: &[u8] = if wide {
                include_bytes!("../../shaders/vision_linear_weight_grad_wide_cpu_avx2.spv")
            } else {
                include_bytes!("../../shaders/vision_linear_weight_grad_cpu_avx2.spv")
            };
            text.kernels.linear_weight_grad =
                vulkan::ComputeKernel::new(&device, weight_gradient_spv, 3, 12)?;
            if text.config.architecture == VulkanTransformerArchitecture::Gpt2 {
                for layer in &mut text.layers {
                    layer.ln1.cpu_welford = true;
                    layer.ln2.cpu_welford = true;
                }
                text.final_norm.cpu_welford = true;
                text.kernels.layer_norm_input_grad = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/vision_layer_norm_input_grad_cpu_avx2.spv"),
                    6,
                    8,
                )?;
                text.kernels.layer_norm_param_grad = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/vision_layer_norm_param_grad_cpu_avx2.spv"),
                    6,
                    8,
                )?;
                text.kernels.gelu_tanh_forward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/transformer_gelu_tanh_ha_forward.spv"),
                    2,
                    4,
                )?;
                text.kernels.gelu_tanh_backward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_new_gelu_cpu_avx2_backward.spv"),
                    3,
                    4,
                )?;
            }
            if !cfg!(target_os = "android") && text.config.architecture == VulkanTransformerArchitecture::Llama {
                text.kernels.rope_forward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rope_cpu_avx2_forward.spv"),
                    5,
                    std::mem::size_of::<RopePush>() as u32,
                )?;
                text.kernels.rope_backward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rope_cpu_avx2_backward.spv"),
                    5,
                    std::mem::size_of::<RopePush>() as u32,
                )?;
                text.kernels.rms_norm_forward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rms_wide_cpu_avx2.spv"),
                    5,
                    std::mem::size_of::<RmsNormForwardPush>() as u32,
                )?;
                text.kernels.rms_norm_input_grad = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rms_wide_cpu_avx2_backward.spv"),
                    6,
                    std::mem::size_of::<RmsNormBackwardPush>() as u32,
                )?;
                text.kernels.rms_norm_input_grad_residual = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rms_wide_cpu_avx2_residual.spv"),
                    8,
                    std::mem::size_of::<RmsNormBackwardPush>() as u32,
                )?;
                text.kernels.silu_backward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/silu_backward_cpu_avx2.spv"),
                    3,
                    4,
                )?;
            }
            if text.config.effective_attention_logit_softcap() == 0.0
                && text.config.attention_dropout == 0.0
                && text.config.query_hidden_size() == text.config.hidden_size
            {
                text.kernels.attention_forward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_sdpa_cpu_avx2.spv"),
                    11,
                    std::mem::size_of::<AttentionPush>() as u32,
                )?;
                text.kernels.attention_backward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_sdpa_cpu_avx2_backward.spv"),
                    15,
                    std::mem::size_of::<AttentionBackwardPush>() as u32,
                )?;
            }
        }
        // The AVX512 CPU flash schedule is a property of these 8x8 MHA
        // operands. Keep the opt-in local to the Android shared-image graph.
        let shared_mha = cfg!(target_os = "android")
            && measured_rows
            && text.config.hidden_size == 16
            && text.config.num_heads == 2
            && text.config.num_key_value_heads == 2;
        let shared_gpt2 = shared_mha && text.config.architecture == VulkanTransformerArchitecture::Gpt2;
        let shared_joint = shared_mha
            && joint
            && device.android_vector_math()
            && !device.android_avx2_oracle()
            && text.config.head_dim == 8
            && matches!(
                text.config.architecture,
                VulkanTransformerArchitecture::Bart
                    | VulkanTransformerArchitecture::T5
                    | VulkanTransformerArchitecture::SwitchTransformers
            );
        // T5 and Switch both use the exact eager attention arithmetic in the
        // shared Android graph; BART keeps the CPU flash arithmetic pair.
        let shared_switch_eager = shared_joint
            && matches!(
                text.config.architecture,
                VulkanTransformerArchitecture::SwitchTransformers
                    | VulkanTransformerArchitecture::T5
            );
        let shared_rotary = shared_mha
            && !joint
            && device.android_vector_math()
            && !device.android_avx2_oracle()
            && text.config.head_dim == 8
            && text.config.rotary_dim == 8
            && text.config.rope_scaling.uses_precomputed_frequencies()
            && !text.config.rope_interleaved_pairs()
            && text.config.uses_rms_norm()
            && !text.config.architecture.uses_pow_rms_norm()
            && text.config.activation_function == "silu"
            && !text.config.parallel_residual
            && !text.config.residual_connection_post_layernorm
            && text.config.uses_causal_attention()
            && text.config.attention_dropout == 0.0
            && text.config.effective_attention_logit_softcap() == 0.0
            && text.layers.iter().all(|layer| {
                layer.attention_window == 0 || layer.attention_window >= seq_len
            });
        if shared_rotary {
            text.kernels.android_image_rotary = true;
            if text.config.architecture == VulkanTransformerArchitecture::Phi3 {
                text.kernels.android_phi3_gate_up_input_grad = Some(
                    vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!("../../shaders/android_phi3_gate_up_input_grad.spv"),
                        5,
                        12,
                    )?,
                );
            }
            // The Android vector clone already uses the interleaved RMS
            // forward. Select the matching materialized rsqrt adjoint.
            text.final_norm.extra_rsqrt_refinement = 3;
            for layer in &mut text.layers {
                layer.ln1.extra_rsqrt_refinement = 3;
                layer.ln2.extra_rsqrt_refinement = 3;
            }
            // Both directions round the cosine and sine products before
            // adding them. These existing VML kernels use the 5-binding ABI.
            text.kernels.rope_forward = vulkan::ComputeKernel::new(
                &device,
                include_bytes!("../../shaders/transformer_rope_forward_android_avx2_short.spv"),
                5,
                std::mem::size_of::<RopePush>() as u32,
            )?;
            text.kernels.rope_backward = vulkan::ComputeKernel::new(
                &device,
                include_bytes!("../../shaders/transformer_rope_backward_phi.spv"),
                5,
                std::mem::size_of::<RopePush>() as u32,
            )?;
        }
        if shared_gpt2 || shared_rotary || shared_joint {
            text.kernels.rdna3_short_attention = Some(vulkan::ComputeKernel::new(
                &device,
                include_bytes!(
                    "../../shaders/transformer_attention_gpt2_cpu_flash_android.spv"
                ),
                11,
                std::mem::size_of::<AttentionPush>() as u32,
            )?);
            text.kernels.rdna3_short_attention_backward = Some(vulkan::ComputeKernel::new(
                &device,
                include_bytes!(
                    "../../shaders/android_transformer_attention_backward_short_gpt2.spv"
                ),
                15,
                std::mem::size_of::<AttentionBackwardPush>() as u32,
            )?);
            if shared_joint {
                text.kernels.android_seq2seq_attention = true;
                // Bounded observational MoE tape for the Switch diagnostic
                // probe on the tiny Android joint fixture geometry. It copies
                // already-computed expert scratch buffers and never feeds
                // model arithmetic.
                if text.config.architecture
                    == VulkanTransformerArchitecture::SwitchTransformers
                {
                    // Scoped Android Switch reference arithmetic policy. The
                    // shared kernels of every other architecture and model
                    // family stay untouched.
                    text.kernels.switch_reference = Some(SwitchReferenceKernels::new(&device)?);
                    text.enable_moe_debug_tape(
                        batch_size * seq_len,
                        text.config.intermediate_size,
                    )?;
                    if let Some(decoder) = decoder.as_mut() {
                        decoder.kernels.switch_reference = Some(SwitchReferenceKernels::new(&device)?);
                        decoder.enable_moe_debug_tape(
                            batch_size * seq_len,
                            decoder.config.intermediate_size,
                        )?;
                    }
                }
                // T5/Switch RMSNorm backward must use the CPU oracle's
                // eight-lane interleaved dot reduction; the scalar fold lands
                // one ulp away and compounds through the optimizer step.
                text.final_norm.extra_rsqrt_refinement = 3;
                // BART-layer LayerNorm uses the ATen eight-lane Welford
                // forward, matching the raw-x adjoint selected below. T5 and
                // Switch are RMSNorm and ignore `cpu_welford`.
                text.final_norm.cpu_welford = true;
                if let Some(norm) = text.embedding_norm.as_mut() {
                    norm.cpu_welford = true;
                }
                for layer in &mut text.layers {
                    layer.ln1.extra_rsqrt_refinement = 3;
                    layer.ln2.extra_rsqrt_refinement = 3;
                    layer.ln1.cpu_welford = true;
                    layer.ln2.cpu_welford = true;
                    if let Some(norm) = layer.post_attention_norm.as_mut() {
                        norm.cpu_welford = true;
                    }
                    if let Some(norm) = layer.post_mlp_norm.as_mut() {
                        norm.cpu_welford = true;
                    }
                    if let Some(cross) = layer.cross_attention.as_mut() {
                        cross.norm.extra_rsqrt_refinement = 3;
                        cross.norm.cpu_welford = true;
                        if let Some(post) = cross.post_norm.as_mut() {
                            post.extra_rsqrt_refinement = 3;
                            post.cpu_welford = true;
                        }
                    }
                }
                // Seq2seq text layers use standard LayerNorm; the generic
                // xhat adjoint rounds differently from ATen's raw-x schedule
                // and its 1-ulp seed compounds through the optimizer step.
                text.kernels.layer_norm_input_grad = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/vision_layer_norm_input_grad_cpu_avx2.spv"),
                    6,
                    8,
                )?;
                text.kernels.layer_norm_param_grad = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/vision_layer_norm_param_grad_cpu_avx2.spv"),
                    6,
                    8,
                )?;
                // BART exact GELU: PyTorch AVX512 vectorized_gelu uses the
                // A&S erf with hardware FMA and SLEEF u10 exp. The generic
                // gelu_erf pair uses plain exp and a non-FMA polynomial.
                if text.config.activation_function == "gelu" {
                    text.kernels.gelu_erf_forward = vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!("../../shaders/android_seq2seq_gelu_erf_forward.spv"),
                        2,
                        4,
                    )?;
                    text.kernels.gelu_erf_backward = vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!("../../shaders/android_seq2seq_gelu_erf_backward.spv"),
                        3,
                        4,
                    )?;
                }
                if shared_switch_eager {
                    text.kernels.android_seq2seq_eager_attention = Some(
                        vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!(
                                "../../shaders/android_seq2seq_eager_attention.spv"
                            ),
                            11,
                            std::mem::size_of::<AttentionPush>() as u32,
                        )?,
                    );
                    text.kernels.android_seq2seq_eager_attention_backward = Some(
                        vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!(
                                "../../shaders/android_seq2seq_eager_attention_backward.spv"
                            ),
                            15,
                            std::mem::size_of::<AttentionBackwardPush>() as u32,
                        )?,
                    );
                }
                if let Some(decoder) = decoder.as_mut() {
                    decoder.kernels.rdna3_short_attention = Some(vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!(
                            "../../shaders/transformer_attention_gpt2_cpu_flash_android.spv"
                        ),
                        11,
                        std::mem::size_of::<AttentionPush>() as u32,
                    )?);
                    decoder.kernels.rdna3_short_attention_backward =
                        Some(vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!(
                                "../../shaders/android_transformer_attention_backward_short_gpt2.spv"
                            ),
                            15,
                            std::mem::size_of::<AttentionBackwardPush>() as u32,
                        )?);
                    decoder.kernels.android_seq2seq_attention = true;
                    decoder.final_norm.extra_rsqrt_refinement = 3;
                    decoder.final_norm.cpu_welford = true;
                    if let Some(norm) = decoder.embedding_norm.as_mut() {
                        norm.cpu_welford = true;
                    }
                    for layer in &mut decoder.layers {
                        layer.ln1.extra_rsqrt_refinement = 3;
                        layer.ln2.extra_rsqrt_refinement = 3;
                        layer.ln1.cpu_welford = true;
                        layer.ln2.cpu_welford = true;
                        if let Some(norm) = layer.post_attention_norm.as_mut() {
                            norm.cpu_welford = true;
                        }
                        if let Some(norm) = layer.post_mlp_norm.as_mut() {
                            norm.cpu_welford = true;
                        }
                        if let Some(cross) = layer.cross_attention.as_mut() {
                            cross.norm.extra_rsqrt_refinement = 3;
                            cross.norm.cpu_welford = true;
                            if let Some(post) = cross.post_norm.as_mut() {
                                post.extra_rsqrt_refinement = 3;
                                post.cpu_welford = true;
                            }
                        }
                    }
                    decoder.kernels.layer_norm_input_grad = vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!("../../shaders/vision_layer_norm_input_grad_cpu_avx2.spv"),
                        6,
                        8,
                    )?;
                    decoder.kernels.layer_norm_param_grad = vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!("../../shaders/vision_layer_norm_param_grad_cpu_avx2.spv"),
                        6,
                        8,
                    )?;
                    if decoder.config.activation_function == "gelu" {
                        decoder.kernels.gelu_erf_forward = vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!(
                                "../../shaders/android_seq2seq_gelu_erf_forward.spv"
                            ),
                            2,
                            4,
                        )?;
                        decoder.kernels.gelu_erf_backward = vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!(
                                "../../shaders/android_seq2seq_gelu_erf_backward.spv"
                            ),
                            3,
                            4,
                        )?;
                    }
                    if shared_switch_eager {
                        decoder.kernels.android_seq2seq_eager_attention = Some(
                            vulkan::ComputeKernel::new(
                                &device,
                                include_bytes!(
                                    "../../shaders/android_seq2seq_eager_attention.spv"
                                ),
                                11,
                                std::mem::size_of::<AttentionPush>() as u32,
                            )?,
                        );
                        decoder.kernels.android_seq2seq_eager_attention_backward = Some(
                            vulkan::ComputeKernel::new(
                                &device,
                                include_bytes!(
                                    "../../shaders/android_seq2seq_eager_attention_backward.spv"
                                ),
                                15,
                                std::mem::size_of::<AttentionBackwardPush>() as u32,
                            )?,
                        );
                    }
                }
            }
        }
        if shared_gpt2 {
            // NewGELU materializes its three autograd branches in order;
            // the portable branch-ordered derivative uses the same CPU tanh
            // target as the forward kernel and requires no shaderFloat64.
            text.kernels.gelu_tanh_backward = vulkan::ComputeKernel::new(
                &device,
                include_bytes!("../../shaders/image_text_new_gelu_cpu_avx2_backward.spv"),
                3,
                4,
            )?;
            text.kernels.gelu_new_backward_in_tanh_slot = true;
        }
        // Separate RDNA3 family: a wave64 short-attention module that preserves
        // the generic width-16 arithmetic bit-for-bit. It is independent of the
        // AVX2 text block above and is never installed on other vendors.
        if crate::vendor::rdna3_avx512_variants(&device, aten_vector_width()) {
            text.kernels.rdna3_avx512_wide = wide;
            if small_gemma4 {
                text.kernels.install_rdna3_avx512_rope(&device)?;
                text.kernels.rms_norm_input_grad = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!(
                        "../../shaders/image_text_pow_rms_backward_avx512_amd_rdna3.spv"
                    ),
                    6,
                    std::mem::size_of::<RmsNormBackwardPush>() as u32,
                )?;
                text.kernels.rms_norm_input_grad_residual = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!(
                        "../../shaders/image_text_pow_rms_residual_avx512_amd_rdna3.spv"
                    ),
                    8,
                    std::mem::size_of::<RmsNormBackwardPush>() as u32,
                )?;
                text.kernels.attention_forward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!(
                        "../../shaders/image_text_attention_forward_avx512_amd_rdna3.spv"
                    ),
                    11,
                    std::mem::size_of::<AttentionPush>() as u32,
                )?;
                text.kernels.attention_backward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!(
                        "../../shaders/image_text_attention_backward_avx512_amd_rdna3.spv"
                    ),
                    15,
                    std::mem::size_of::<AttentionBackwardPush>() as u32,
                )?;
            }
            text.kernels.install_rdna3_avx512_layer_norm(&device)?;
            text.kernels.rdna3_avx512_input_grad = Some(vulkan::ComputeKernel::new(
                &device,
                include_bytes!("../../shaders/image_text_input_grad_avx512_amd_rdna3.spv"),
                3,
                12,
            )?);
            text.kernels.rdna3_avx512_rms = Some([
                vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rms_avx512_amd_rdna3.spv"),
                    5,
                    32,
                )?,
                vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rms_backward_avx512_amd_rdna3.spv"),
                    6,
                    28,
                )?,
                vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rms_residual_avx512_amd_rdna3.spv"),
                    8,
                    28,
                )?,
            ]);
            if wide && text.config.architecture == VulkanTransformerArchitecture::Llama {
                text.kernels.silu_forward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_silu_avx512_amd_rdna3.spv"),
                    2,
                    4,
                )?;
                text.kernels.silu_backward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_silu_backward_avx512_amd_rdna3.spv"),
                    3,
                    4,
                )?;
                text.kernels.rope_forward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rope_forward_avx512_amd_rdna3.spv"),
                    5,
                    std::mem::size_of::<RopePush>() as u32,
                )?;
                text.kernels.rope_backward = vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_rope_backward_avx512_amd_rdna3.spv"),
                    5,
                    std::mem::size_of::<RopePush>() as u32,
                )?;
            }
            if small_gemma4 {
                text.kernels.rdna3_avx512_sdpa = Some(vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_sdpa_avx512_amd_rdna3.spv"),
                    11,
                    std::mem::size_of::<AttentionPush>() as u32,
                )?);
                text.kernels.rdna3_avx512_sdpa_backward = Some(vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!("../../shaders/image_text_sdpa_backward_avx512_amd_rdna3.spv"),
                    10,
                    32,
                )?);
            }
            text.kernels.rdna3_short_attention = Some(vulkan::ComputeKernel::new(
                &device,
                if text.config.architecture == VulkanTransformerArchitecture::Gpt2 {
                    include_bytes!(
                        "../../shaders/transformer_attention_short_cpu_reciprocal_amd_rdna3.spv"
                    )
                } else {
                    include_bytes!("../../shaders/transformer_attention_short_amd_rdna3.spv")
                },
                11,
                std::mem::size_of::<AttentionPush>() as u32,
            )?);
            if text.config.architecture == VulkanTransformerArchitecture::Gpt2 {
                // The short forward kernel reconstructs softmax with SLEEF u10
                // and separately rounded QK products. Backward must start from
                // the identical probability seed or the first optimizer step
                // drifts even though every forward stage is bit-exact.
                text.kernels.rdna3_short_attention_backward = Some(vulkan::ComputeKernel::new(
                    &device,
                    include_bytes!(
                        "../../shaders/transformer_attention_backward_short_gpt2_amd_rdna3.spv"
                    ),
                    15,
                    std::mem::size_of::<AttentionBackwardPush>() as u32,
                )?);
                if crate::vendor::rdna3_zen4_cpu_profile() {
                    // CPU flash SDPA, Vec8 bias sums, MKL tanh and AdamW have
                    // separate measured contracts on this AVX512-capable host.
                    text.kernels.bias_grad = vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!("../../shaders/image_text_bias_grad_avx512_amd_rdna3.spv"),
                        2,
                        8,
                    )?;
                    text.kernels.cpu_adamw = crate::cpu_adamw::CpuAdamW::new_rdna3_avx512(&device)?;
                    text.kernels.rdna3_avx512_gpt2 = Some([
                        vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!("../../shaders/image_text_gpt2_avx512_amd_rdna3.spv"),
                            6,
                            36,
                        )?,
                        vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!(
                                "../../shaders/image_text_gpt2_backward_avx512_amd_rdna3.spv"
                            ),
                            10,
                            36,
                        )?,
                        vulkan::ComputeKernel::new(
                            &device,
                            include_bytes!(
                                "../../shaders/image_text_gpt2_packed8_avx512_amd_rdna3.spv"
                            ),
                            6,
                            36,
                        )?,
                    ]);
                    text.kernels.rdna3_avx512_cross_entropy = Some(vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!(
                            "../../shaders/image_text_cross_entropy_avx512_amd_rdna3.spv"
                        ),
                        5,
                        8,
                    )?);
                    text.kernels.gelu_tanh_backward = vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!(
                            "../../shaders/image_text_new_gelu_backward_avx512_amd_rdna3.spv"
                        ),
                        3,
                        4,
                    )?;
                    text.kernels.gelu_tanh_forward = vulkan::ComputeKernel::new(
                        &device,
                        include_bytes!(
                            "../../shaders/image_text_new_gelu_forward_avx512_amd_rdna3.spv"
                        ),
                        2,
                        4,
                    )?;
                }
            }
        }
        let image = directory.join("image");
        let adapter: serde_json::Value =
            serde_json::from_slice(&fs::read(image.join("config.json"))?)?;
        if adapter["model_type"].as_str() != Some("hierarchos_clip_adapter") {
            bail!("shared image-text package requires an explicit hierarchos_clip_adapter");
        }
        Ok(Self {
            graph: VulkanLlava::from_language(device, &image, image_count, text)?,
            decoder,
        })
    }

    pub fn config(&self) -> &VulkanTransformerConfig {
        self.decoder
            .as_ref()
            .map(|decoder| decoder.config())
            .unwrap_or_else(|| self.graph.language.config())
    }

    /// Observe the actual composed text forward without substituting any math.
    /// Intended for CPU localization; ordinary inference does not read tapes.
    pub fn debug_text_stages(
        &self,
        ids: &[u32],
        mask: &[f32],
        pixels: &[f32],
    ) -> Result<serde_json::Value> {
        let forward = self.forward(ids, mask, pixels)?;
        let text = &self.graph.language;
        let config = &text.config;
        let rows = ids.len();
        let dim = config.hidden_size;
        let qdim = config.query_hidden_size();
        let kdim = config.key_value_hidden_size();
        let mid = config.intermediate_size;
        let mut stages = serde_json::Map::new();
        stages.insert(
            "lookup".into(),
            serde_json::json!(text
                .token_embedding_output
                .read_f32(rows * config.effective_embedding_size())?),
        );
        stages.insert(
            "input".into(),
            serde_json::json!(text.input_hidden.read_f32(rows * dim)?),
        );
        for (i, layer) in text.layers.iter().enumerate() {
            let t = &layer.tape;
            for (name, buffer) in [
                ("n1/mean", &t.ln1_mean),
                ("n1/rstd", &t.ln1_rstd),
                ("n3/mean", &t.ln2_mean),
                ("n3/rstd", &t.ln2_rstd),
            ] {
                stages.insert(
                    format!("layer_{i}/{name}"),
                    serde_json::json!(buffer.read_f32(rows)?),
                );
            }
            for (name, buffer, width) in [
                ("n1", &t.ln1, dim),
                ("q", &t.q, qdim),
                ("k", &t.k, kdim),
                ("v", &t.v, kdim),
                ("qn", &t.q_norm, qdim),
                ("kn", &t.k_norm, kdim),
                ("qr", &t.q_rotary, qdim),
                ("kr", &t.k_rotary, kdim),
                ("vn", &t.v_norm, kdim),
                ("a", &t.attention, qdim),
                ("o", &t.attention_projection, dim),
                ("n2", &t.post_attention_norm, dim),
                ("r", &t.residual1, dim),
                ("n3", &t.ln2, dim),
                ("g", &t.mlp_gate_pre, mid),
                ("u", &t.mlp_pre, mid),
                ("activation", &t.mlp_activation, mid),
                ("p", &t.mlp_product, mid),
                ("d", &t.mlp_output, dim),
                ("n4", &t.post_mlp_norm, dim),
                ("out", &t.output, dim),
            ] {
                stages.insert(
                    format!("layer_{i}/{name}"),
                    serde_json::json!(buffer.read_f32(rows * width)?),
                );
            }
            if config.architecture == VulkanTransformerArchitecture::Gpt2 {
                stages.insert(
                    format!("layer_{i}/qkv"),
                    serde_json::json!(t.qkv.read_f32(rows * (qdim + 2 * kdim))?),
                );
            }
        }
        stages.insert(
            "final_norm".into(),
            serde_json::json!(text.final_norm_output.read_f32(rows * dim)?),
        );
        Ok(serde_json::json!({"stages":stages,"logits":forward.logits}))
    }

    /// Observe the real composed encoder/decoder forward without substituting
    /// any math. Intended for CPU localization of seq2seq arithmetic.
    pub fn debug_seq2seq_stages(
        &self,
        ids: &[u32],
        mask: &[f32],
        decoder_ids: &[u32],
        decoder_mask: &[f32],
        pixels: &[f32],
    ) -> Result<serde_json::Value> {
        let decoder = self
            .decoder
            .as_ref()
            .context("image package has no decoder")?;
        let rows = self.graph.validate(ids, mask, pixels)?;
        self.graph.encode_device(pixels)?;
        let hidden = self.graph.language.encode_with_device_modality_embeddings(
            ids,
            mask,
            &rows,
            &self.graph.image.projected,
        )?;
        let logits = decoder.forward_with_device_encoder_context(
            decoder_ids,
            decoder_mask,
            hidden,
            mask,
        )?;
        let forward = self.graph.forward_result(logits)?;
        fn text_stages(
            text: &VulkanTransformer,
            rows: usize,
            encoder_rows: Option<usize>,
        ) -> Result<serde_json::Map<String, serde_json::Value>> {
            let config = &text.config;
            let dim = config.hidden_size;
            let qdim = config.query_hidden_size();
            let kdim = config.key_value_hidden_size();
            let mid = config.intermediate_size;
            let mut stages = serde_json::Map::new();
            stages.insert(
                "lookup".into(),
                serde_json::json!(text
                    .token_embedding_output
                    .read_f32(rows * config.effective_embedding_size())?),
            );
            stages.insert(
                "input".into(),
                serde_json::json!(text.input_hidden.read_f32(rows * dim)?),
            );
            for (i, layer) in text.layers.iter().enumerate() {
                let t = &layer.tape;
                for (name, buffer) in [
                    ("n1/mean", &t.ln1_mean),
                    ("n1/rstd", &t.ln1_rstd),
                    ("n3/mean", &t.ln2_mean),
                    ("n3/rstd", &t.ln2_rstd),
                ] {
                    stages.insert(
                        format!("layer_{i}/{name}"),
                        serde_json::json!(buffer.read_f32(rows)?),
                    );
                }
                for (name, buffer, width) in [
                    ("n1", &t.ln1, dim),
                    ("q", &t.q, qdim),
                    ("k", &t.k, kdim),
                    ("v", &t.v, kdim),
                    ("a", &t.attention, qdim),
                    ("o", &t.attention_projection, dim),
                    ("r", &t.residual1, dim),
                    ("n3", &t.ln2, dim),
                    ("u", &t.mlp_pre, mid),
                    ("activation", &t.mlp_activation, mid),
                    ("d", &t.mlp_output, dim),
                    ("out", &t.output, dim),
                ] {
                    stages.insert(
                        format!("layer_{i}/{name}"),
                        serde_json::json!(buffer.read_f32(rows * width)?),
                    );
                }
                if let Some(moe) = layer.moe.as_ref() {
                    let exp = moe.num_experts;
                    stages.insert(
                        format!("layer_{i}/moe/router/logits"),
                        serde_json::json!(moe.routing_logits.read_f32(rows * exp)?),
                    );
                    stages.insert(
                        format!("layer_{i}/moe/router/weights"),
                        serde_json::json!(moe.routing_weights.read_f32(rows * exp)?),
                    );
                    stages.insert(
                        format!("layer_{i}/moe/router/expert_counts"),
                        serde_json::json!(moe.expert_counts.read_u32(exp)?),
                    );
                    if let Some(debug) = moe.debug_tape.as_ref() {
                        for e in 0..exp {
                            stages.insert(
                                format!("layer_{i}/moe/expert_{e}/up"),
                                serde_json::json!(debug.expert_up[e].read_f32(rows * mid)?),
                            );
                            stages.insert(
                                format!("layer_{i}/moe/expert_{e}/activation"),
                                serde_json::json!(debug.expert_activation[e]
                                    .read_f32(rows * mid)?),
                            );
                            stages.insert(
                                format!("layer_{i}/moe/expert_{e}/output"),
                                serde_json::json!(debug.expert_output[e].read_f32(rows * dim)?),
                            );
                        }
                    }
                }
                if let Some(cross) = layer.cross_attention.as_ref() {
                    let c = &cross.tape;
                    let kv_rows = encoder_rows.unwrap_or(rows);
                    for (name, buffer, width) in [
                        ("cross/nq", &c.normalized_query, dim),
                        ("cross/q", &c.q, qdim),
                        ("cross/a", &c.attention, qdim),
                        ("cross/o", &c.projection, dim),
                        ("cross/r", &c.residual, dim),
                        ("cross/out", &c.output, dim),
                    ] {
                        stages.insert(
                            format!("layer_{i}/{name}"),
                            serde_json::json!(buffer.read_f32(rows * width)?),
                        );
                    }
                    for (name, buffer, width) in [
                        ("cross/k", &c.k, kdim),
                        ("cross/v", &c.v, kdim),
                    ] {
                        stages.insert(
                            format!("layer_{i}/{name}"),
                            serde_json::json!(buffer.read_f32(kv_rows * width)?),
                        );
                    }
                    stages.insert(
                        format!("layer_{i}/cross/mean"),
                        serde_json::json!(c.norm_mean.read_f32(rows)?),
                    );
                    stages.insert(
                        format!("layer_{i}/cross/rstd"),
                        serde_json::json!(c.norm_rstd.read_f32(rows)?),
                    );
                }
            }
            stages.insert(
                "final_norm".into(),
                serde_json::json!(text.final_norm_output.read_f32(rows * dim)?),
            );
            Ok(stages)
        }
        let encoder = text_stages(&self.graph.language, ids.len(), None)?;
        let decoder_stages = text_stages(decoder, decoder_ids.len(), Some(decoder.encoder_rows))?;
        Ok(serde_json::json!({
            "encoder": encoder,
            "decoder": decoder_stages,
            "logits": forward.logits,
        }))
    }

    pub fn preprocess_rgb8(&self, rgb: &[u8]) -> Result<Vec<f32>> {
        self.graph.preprocess_rgb8(rgb)
    }

    /// Observe a real composed update and its retained native gradients.
    pub fn debug_train_stages(
        &mut self,
        ids: &[u32],
        mask: &[f32],
        pixels: &[f32],
        targets: &[u32],
        weights: &[f32],
        optimizer: crate::CpuAdamWHyperParams,
    ) -> Result<serde_json::Value> {
        let result =
            self.train_step_with_optimizer(ids, mask, pixels, targets, weights, optimizer)?;
        let text = &self.graph.language;
        let rows = ids.len();
        let c = &text.config;
        let mut stages = serde_json::Map::new();
        let mut parameters = serde_json::Map::new();
        fn parameter(
            out: &mut serde_json::Map<String, serde_json::Value>,
            name: String,
            p: &TrainableParameter,
            transpose: Option<(usize, usize)>,
        ) -> Result<()> {
            let values = p.grad_buffer()?.read_f32(p.len)?;
            let values = if let Some((input, output)) = transpose {
                (0..input)
                    .flat_map(|i| {
                        let v = &values;
                        (0..output).map(move |o| v[o * input + i])
                    })
                    .collect::<Vec<_>>()
            } else {
                values
            };
            out.insert(name, serde_json::json!(values));
            Ok(())
        }
        fn linear(
            out: &mut serde_json::Map<String, serde_json::Value>,
            prefix: String,
            l: &VulkanLinear,
            transpose: bool,
        ) -> Result<()> {
            parameter(
                out,
                format!("{prefix}.weight"),
                &l.weight,
                transpose.then_some((l.input_dim, l.output_dim)),
            )?;
            if l.has_bias {
                parameter(out, format!("{prefix}.bias"), &l.bias, None)?;
            }
            Ok(())
        }
        fn norm(
            out: &mut serde_json::Map<String, serde_json::Value>,
            prefix: String,
            n: &VulkanLayerNorm,
        ) -> Result<()> {
            parameter(out, format!("{prefix}.weight"), &n.weight, None)?;
            if n.has_bias {
                parameter(out, format!("{prefix}.bias"), &n.bias, None)?;
            }
            Ok(())
        }
        let gpt2 = c.architecture == VulkanTransformerArchitecture::Gpt2;
        if let Some(head) = text.lm_head.as_ref() {
            linear(&mut parameters, "lm_head".into(), head, false)?;
        }
        norm(
            &mut parameters,
            if gpt2 {
                "transformer.ln_f"
            } else {
                "model.norm"
            }
            .into(),
            &text.final_norm,
        )?;
        if gpt2 {
            if let Some(p) = text.position_embedding.as_ref() {
                parameter(&mut parameters, "transformer.wpe.weight".into(), p, None)?;
            }
        }
        parameters.insert(
            if gpt2 {
                "transformer.wte.weight"
            } else {
                "model.embed_tokens.weight"
            }
            .into(),
            serde_json::json!(text
                .shared_embedding
                .gradient_buffer()?
                .read_f32(c.vocab_size * c.effective_embedding_size())?),
        );
        for (name, buffer, width) in [
            ("final_norm", &text.grad_final_norm_output, c.hidden_size),
            ("logits", &text.grad_logits, c.vocab_size),
        ] {
            stages.insert(
                name.into(),
                serde_json::json!(buffer.read_f32(rows * width)?),
            );
        }
        for (i, layer) in text.layers.iter().enumerate() {
            let t = &layer.tape;
            let d = c.hidden_size;
            let q = c.query_hidden_size();
            let k = c.key_value_hidden_size();
            let m = c.intermediate_size;
            {
                let phi3 = c.architecture == VulkanTransformerArchitecture::Phi3;
                let prefix = if gpt2 {
                    format!("transformer.h.{i}")
                } else {
                    format!("model.layers.{i}")
                };
                norm(
                    &mut parameters,
                    format!("{prefix}.{}", if gpt2 { "ln_1" } else { "input_layernorm" }),
                    &layer.ln1,
                )?;
                norm(
                    &mut parameters,
                    format!(
                        "{prefix}.{}",
                        if gpt2 {
                            "ln_2"
                        } else {
                            "post_attention_layernorm"
                        }
                    ),
                    &layer.ln2,
                )?;
                if let Some(l) = layer.c_attn.as_ref() {
                    let name = if gpt2 { "attn.c_attn" } else { "self_attn.qkv_proj" };
                    linear(&mut parameters, format!("{prefix}.{name}"), l, gpt2)?;
                }
                for (name, l) in [
                    ("self_attn.q_proj", layer.q_proj.as_ref()),
                    ("self_attn.k_proj", layer.k_proj.as_ref()),
                    ("self_attn.v_proj", layer.v_proj.as_ref()),
                ] {
                    if let Some(l) = l {
                        linear(&mut parameters, format!("{prefix}.{name}"), l, gpt2)?;
                    }
                }
                if !phi3 {
                    if let Some(l) = layer.c_gate.as_ref() {
                        linear(&mut parameters, format!("{prefix}.mlp.gate_proj"), l, gpt2)?;
                    }
                }
                linear(
                    &mut parameters,
                    format!(
                        "{prefix}.{}",
                        if gpt2 { "attn.c_proj" } else { "self_attn.o_proj" }
                    ),
                    &layer.c_proj,
                    gpt2,
                )?;
                linear(
                    &mut parameters,
                    format!(
                        "{prefix}.{}",
                        if gpt2 { "mlp.c_fc" } else { "mlp.up_proj" }
                    ),
                    &layer.c_fc,
                    gpt2,
                )?;
                linear(
                    &mut parameters,
                    format!(
                        "{prefix}.{}",
                        if gpt2 { "mlp.c_proj" } else { "mlp.down_proj" }
                    ),
                    &layer.c_mlp_proj,
                    gpt2,
                )?;
                if phi3 {
                    if let Some(gate) = layer.c_gate.as_ref() {
                        let gw = gate.weight.grad_buffer()?.read_f32(gate.weight.len)?;
                        let uw = layer.c_fc.weight.grad_buffer()?.read_f32(layer.c_fc.weight.len)?;
                        let mut fused = Vec::with_capacity(gw.len() + uw.len());
                        fused.extend_from_slice(&gw);
                        fused.extend_from_slice(&uw);
                        parameters.insert(
                            format!("{prefix}.mlp.gate_up_proj.weight"),
                            serde_json::json!(fused),
                        );
                    }
                }
            }
            let incoming = if let Some(next) = text.layers.get(i + 1) {
                &next.tape.grad_input
            } else {
                &text.grad_final_norm_input
            };
            let grad_d = if layer.post_mlp_norm.is_some() {
                &t.grad_mlp_output
            } else {
                incoming
            };
            let grad_o = if layer.post_attention_norm.is_some() {
                &t.grad_attention_projection
            } else {
                &t.grad_residual1
            };
            let layer_buffers: [(&str, &GpuBuffer, usize); 17] = [
                ("n1", &t.grad_ln1, d),
                ("qkv", &t.grad_qkv, q + 2 * k),
                ("q", &t.grad_q, q),
                ("k", &t.grad_k, k),
                ("v", &t.grad_v, k),
                ("qr", &t.grad_q_rotary, q),
                ("kr", &t.grad_k_rotary, k),
                ("a", &t.grad_attention, q),
                ("o", grad_o, d),
                ("n3", &t.grad_ln2, d),
                ("u", &t.grad_mlp_pre, m),
                ("g", &t.grad_mlp_gate_pre, m),
                ("activation", &t.grad_mlp_activation, m),
                ("p", &t.grad_mlp_activation, m),
                ("d", grad_d, d),
                ("r", &t.grad_residual1, d),
                ("input", &t.grad_input, d),
            ];
            for (name, buffer, width) in layer_buffers {
                stages.insert(
                    format!("layer_{i}/{name}"),
                    serde_json::json!(buffer.read_f32(rows * width)?),
                );
            }
        }
        let mut forward = serde_json::Map::new();
        forward.insert(
            "lookup".into(),
            serde_json::json!(text
                .token_embedding_output
                .read_f32(rows * c.effective_embedding_size())?),
        );
        forward.insert(
            "input".into(),
            serde_json::json!(text.input_hidden.read_f32(rows * c.hidden_size)?),
        );
        for (i, layer) in text.layers.iter().enumerate() {
            let t = &layer.tape;
            let d = c.hidden_size;
            let q = c.query_hidden_size();
            let k = c.key_value_hidden_size();
            let m = c.intermediate_size;
            for (name, buffer, width) in [
                ("n1", &t.ln1, d),
                ("q", &t.q, q),
                ("k", &t.k, k),
                ("v", &t.v, k),
                ("qr", &t.q_rotary, q),
                ("kr", &t.k_rotary, k),
                ("a", &t.attention, q),
                ("o", &t.attention_projection, d),
                ("r", &t.residual1, d),
                ("n3", &t.ln2, d),
                ("u", &t.mlp_pre, m),
                ("activation", &t.mlp_activation, m),
                ("d", &t.mlp_output, d),
                ("out", &t.output, d),
            ] {
                forward.insert(
                    format!("layer_{i}/{name}"),
                    serde_json::json!(buffer.read_f32(rows * width)?),
                );
            }
            if gpt2 {
                forward.insert(
                    format!("layer_{i}/qkv"),
                    serde_json::json!(t.qkv.read_f32(rows * (q + 2 * k))?),
                );
            }
        }
        forward.insert(
            "final_norm".into(),
            serde_json::json!(text.final_norm_output.read_f32(rows * c.hidden_size)?),
        );
        Ok(
            serde_json::json!({"gradients":stages,"forward_stages":forward,"parameter_gradients":parameters,"result":result,"image":self.graph.debug_image_training_stages()?}),
        )
    }

    pub fn is_encoder_decoder(&self) -> bool {
        self.decoder.is_some()
    }

    pub fn forward(
        &self,
        input_ids: &[u32],
        attention_mask: &[f32],
        pixels: &[f32],
    ) -> Result<LlavaForward> {
        if self.decoder.is_some() {
            bail!("encoder/decoder image packages require explicit decoder inputs");
        }
        self.graph.forward(input_ids, attention_mask, pixels)
    }

    pub fn forward_seq2seq(
        &self,
        input_ids: &[u32],
        attention_mask: &[f32],
        decoder_ids: &[u32],
        decoder_mask: &[f32],
        pixels: &[f32],
    ) -> Result<LlavaForward> {
        let decoder = self
            .decoder
            .as_ref()
            .context("image package has no decoder")?;
        let rows = self.graph.validate(input_ids, attention_mask, pixels)?;
        self.graph.encode_device(pixels)?;
        let hidden = self.graph.language.encode_with_device_modality_embeddings(
            input_ids,
            attention_mask,
            &rows,
            &self.graph.image.projected,
        )?;
        let logits = decoder.forward_with_device_encoder_context(
            decoder_ids,
            decoder_mask,
            hidden,
            attention_mask,
        )?;
        self.graph.forward_result(logits)
    }

    pub fn train_step_with_optimizer(
        &mut self,
        input_ids: &[u32],
        attention_mask: &[f32],
        pixels: &[f32],
        targets: &[u32],
        loss_weights: &[f32],
        optimizer: crate::CpuAdamWHyperParams,
    ) -> Result<LlavaTrainResult> {
        if self.decoder.is_some() {
            bail!("encoder/decoder image packages require explicit decoder inputs");
        }
        self.graph.train_step_with_optimizer(
            input_ids,
            attention_mask,
            pixels,
            targets,
            loss_weights,
            optimizer,
        )
    }

    pub fn loss_scaler_state(&self) -> Result<Option<TransformerLossScaleState>> {
        self.graph.loss_scaler_state()
    }

    pub fn set_loss_scaler(&mut self,state:Option<TransformerLossScaleState>) -> Result<()> {
        if self.decoder.is_some() {
            bail!("automatic image loss scaling is not qualified for encoder/decoder transactions");
        }
        self.graph.set_loss_scaler(state)
    }

    pub fn train_seq2seq_with_optimizer(
        &mut self,
        input_ids: &[u32],
        attention_mask: &[f32],
        decoder_ids: &[u32],
        decoder_mask: &[f32],
        pixels: &[f32],
        targets: &[u32],
        weights: &[f32],
        optimizer: crate::CpuAdamWHyperParams,
    ) -> Result<LlavaTrainResult> {
        optimizer.validate()?;
        let decoder = self
            .decoder
            .as_mut()
            .context("image package has no decoder")?;
        #[cfg(test)]
        let phase_timing =
            std::env::var_os("HIERARCHOS_IMAGE_TEXT_PHASE_TIMING").is_some();
        #[cfg(test)]
        let mut phase_start = phase_timing.then(std::time::Instant::now);
        let rows = self.graph.validate(input_ids, attention_mask, pixels)?;
        #[cfg(test)]
        training_phase_mark(&mut phase_start, "validate", phase_timing);
        self.graph.language.set_cpu_adamw_policy(Some(optimizer))?;
        decoder.set_cpu_adamw_policy(Some(optimizer))?;
        let hyper = optimizer.as_f32();
        self.graph.encode_device(pixels)?;
        #[cfg(test)]
        training_phase_mark(&mut phase_start, "image_encode", phase_timing);
        let tape = self.graph.language.begin_encoder_image_training(
            input_ids,
            attention_mask,
            &rows,
            &self.graph.image.projected,
            hyper,
        )?;
        #[cfg(test)]
        training_phase_mark(&mut phase_start, "encoder_forward", phase_timing);
        let decoder_result = decoder.train_with_device_encoder_context(
            decoder_ids,
            decoder_mask,
            targets,
            weights,
            self.graph.language.training_terminal_output()?,
            attention_mask,
            hyper,
        )?;
        #[cfg(test)]
        training_phase_mark(&mut phase_start, "decoder_train", phase_timing);
        let mut encoder_result = self.graph.language.finish_encoder_image_training(
            tape,
            decoder.device_encoder_gradient()?,
            hyper,
        )?;
        #[cfg(test)]
        training_phase_mark(&mut phase_start, "encoder_backward", phase_timing);
        if encoder_result.text.step != decoder_result.text.step {
            bail!("joint encoder and decoder optimizer steps diverged");
        }
        encoder_result.text = decoder_result.text;
        let result = self.graph.backward_image(encoder_result, pixels, hyper);
        #[cfg(test)]
        training_phase_mark(&mut phase_start, "image_backward", phase_timing);
        result
    }

    /// Diagnostic-only: one seq2seq training step followed by the retained
    /// gradient buffers at key decoder/encoder boundaries and layer weights.
    #[allow(clippy::too_many_arguments)]
    pub fn debug_seq2seq_backward_stages(
        &mut self,
        input_ids: &[u32],
        attention_mask: &[f32],
        decoder_ids: &[u32],
        decoder_mask: &[f32],
        pixels: &[f32],
        targets: &[u32],
        weights: &[f32],
        optimizer: crate::CpuAdamWHyperParams,
    ) -> Result<serde_json::Value> {
        fn values(buffer: &GpuBuffer, len: usize) -> Result<serde_json::Value> {
            if len == 0 {
                return Ok(serde_json::json!([]));
            }
            Ok(serde_json::json!(buffer.read_f32(len)?))
        }
        fn parameter(p: &TrainableParameter) -> Result<serde_json::Value> {
            if p.len == 0 {
                return Ok(serde_json::json!([]));
            }
            Ok(serde_json::json!(p.grad_buffer()?.read_f32(p.len)?))
        }
        fn linear(
            out: &mut serde_json::Map<String, serde_json::Value>,
            name: String,
            l: &VulkanLinear,
        ) -> Result<()> {
            out.insert(format!("{name}.weight"), parameter(&l.weight)?);
            if l.has_bias {
                out.insert(format!("{name}.bias"), parameter(&l.bias)?);
            }
            Ok(())
        }
        fn norm(
            out: &mut serde_json::Map<String, serde_json::Value>,
            name: String,
            n: &VulkanLayerNorm,
        ) -> Result<()> {
            out.insert(format!("{name}.weight"), parameter(&n.weight)?);
            if n.has_bias {
                out.insert(format!("{name}.bias"), parameter(&n.bias)?);
            }
            Ok(())
        }
        let result = self.train_seq2seq_with_optimizer(
            input_ids, attention_mask, decoder_ids, decoder_mask, pixels, targets, weights,
            optimizer,
        )?;
        let decoder = self.decoder.as_ref().context("image package has no decoder")?;
        let encoder = &self.graph.language;
        let rows = decoder_ids.len();
        let enc_rows = input_ids.len();
        let hidden = decoder.config.hidden_size;
        let enc_hidden = encoder.config.hidden_size;
        let vocab = decoder.config.vocab_size;
        let query_hidden = decoder.config.query_hidden_size();
        let key_value_hidden = decoder.config.key_value_hidden_size();
        let mut stages = serde_json::Map::new();
        stages.insert("result/projected_gradient".into(), serde_json::json!(result.projected_gradient));
        stages.insert("result/pixel_gradient".into(), serde_json::json!(result.pixel_gradient));
        stages.insert("decoder/grad_logits".into(), values(&decoder.grad_logits, rows * vocab)?);
        stages.insert(
            "decoder/grad_final_norm_output".into(),
            values(&decoder.grad_final_norm_output, rows * hidden)?,
        );
        stages.insert(
            "decoder/grad_final_norm_input".into(),
            values(&decoder.grad_final_norm_input, rows * hidden)?,
        );
        if let Some(gradient) = decoder.grad_encoder_hidden.as_ref() {
            stages.insert(
                "decoder/grad_encoder_hidden".into(),
                values(gradient, enc_rows * encoder.encoder_hidden_size)?,
            );
        }
        stages.insert(
            "encoder/grad_final_norm_output".into(),
            values(&encoder.grad_final_norm_output, enc_rows * enc_hidden)?,
        );
        stages.insert(
            "encoder/grad_final_norm_input".into(),
            values(&encoder.grad_final_norm_input, enc_rows * enc_hidden)?,
        );
        stages.insert(
            "encoder/grad_input_hidden".into(),
            values(&encoder.grad_input_hidden, enc_rows * enc_hidden)?,
        );
        stages.insert(
            "encoder/shared_embedding_gradient".into(),
            serde_json::json!(encoder
                .shared_embedding
                .gradient_buffer()?
                .read_f32(encoder.config.vocab_size * encoder.config.effective_embedding_size())?),
        );
        for (label, model, is_encoder) in [("encoder", encoder, true), ("decoder", decoder, false)] {
            for (index, layer) in model.layers.iter().enumerate() {
                let prefix = format!("{label}/layer_{index}");
                let tape = &layer.tape;
                let r = if is_encoder { enc_rows } else { rows };
                let intermediate = layer.c_fc.output_dim;
                for (name, buffer, r, width) in [
                    ("grad_attention", &tape.grad_attention, r, query_hidden),
                    ("grad_attention_projection", &tape.grad_attention_projection, r, hidden),
                    ("grad_residual1", &tape.grad_residual1, r, hidden),
                    ("grad_residual1_mlp", &tape.grad_residual1_mlp, r, hidden),
                    ("grad_mlp_residual_branch", &tape.grad_mlp_residual_branch, r, hidden),
                    ("grad_mlp_output", &tape.grad_mlp_output, r, hidden),
                    ("grad_mlp_activation", &tape.grad_mlp_activation, r, intermediate),
                    ("grad_mlp_pre", &tape.grad_mlp_pre, r, intermediate),
                    ("grad_ln2", &tape.grad_ln2, r, hidden),
                    ("grad_ln1", &tape.grad_ln1, r, hidden),
                    ("grad_ln1_q", &tape.grad_ln1_q, r, hidden),
                    ("grad_ln1_k", &tape.grad_ln1_k, r, hidden),
                    ("grad_ln1_v", &tape.grad_ln1_v, r, hidden),
                    ("grad_ln1_qk", &tape.grad_ln1_qk, r, hidden),
                    ("grad_input_attention", &tape.grad_input_attention, r, hidden),
                    ("grad_q", &tape.grad_q, r, query_hidden),
                    ("grad_k", &tape.grad_k, r, key_value_hidden),
                    ("grad_v", &tape.grad_v, r, key_value_hidden),
                    ("grad_input", &tape.grad_input, r, hidden),
                ] {
                    stages.insert(format!("{prefix}/{name}"), values(buffer, r * width)?);
                }
                stages.insert(
                    format!("{prefix}/grad_qkv"),
                    values(&tape.grad_qkv, r * (query_hidden + 2 * key_value_hidden))?,
                );
                for (name, linear_ref) in [
                    ("q", layer.q_proj.as_ref()),
                    ("k", layer.k_proj.as_ref()),
                    ("v", layer.v_proj.as_ref()),
                ] {
                    if let Some(l) = linear_ref {
                        linear(&mut stages, format!("{prefix}/{name}"), l)?;
                    }
                }
                linear(&mut stages, format!("{prefix}/o"), &layer.c_proj)?;
                linear(&mut stages, format!("{prefix}/fc"), &layer.c_fc)?;
                if let Some(l) = layer.c_gate.as_ref() {
                    linear(&mut stages, format!("{prefix}/gate"), l)?;
                }
                linear(&mut stages, format!("{prefix}/mlp_proj"), &layer.c_mlp_proj)?;
                norm(&mut stages, format!("{prefix}/ln1"), &layer.ln1)?;
                norm(&mut stages, format!("{prefix}/ln2"), &layer.ln2)?;
                if let Some(moe) = layer.moe.as_ref() {
                    let exp = moe.num_experts;
                    for (name, buffer, len) in [
                        ("moe/grad_router_input", &moe.grad_router_input, r * hidden),
                        ("moe/grad_router_logits", &moe.grad_router_logits, r * exp),
                        ("moe/grad_routing_weights", &moe.grad_routing_weights, r * exp),
                        ("moe/grad_expert_input", &moe.grad_expert_input, r * hidden),
                        ("moe/grad_expert_output", &moe.grad_expert_output, r * hidden),
                    ] {
                        stages.insert(format!("{prefix}/{name}"), values(buffer, len)?);
                    }
                    if let Some(debug) = moe.debug_tape.as_ref() {
                        for e in 0..exp {
                            stages.insert(
                                format!("{prefix}/moe/expert_{e}/grad_expert_output"),
                                values(&debug.expert_grad_output[e], r * hidden)?,
                            );
                            stages.insert(
                                format!("{prefix}/moe/expert_{e}/grad_expert_input"),
                                values(&debug.expert_grad_input[e], r * hidden)?,
                            );
                        }
                    }
                    linear(&mut stages, format!("{prefix}/moe/router/classifier"), &moe.router)?;
                    for e in 1..exp {
                        let expert = &moe.experts[e - 1];
                        if let Some(g) = expert.gate.as_ref() {
                            linear(&mut stages, format!("{prefix}/moe/expert_{e}/gate"), g)?;
                        }
                        linear(&mut stages, format!("{prefix}/moe/expert_{e}/wi"), &expert.up)?;
                        linear(&mut stages, format!("{prefix}/moe/expert_{e}/wo"), &expert.down)?;
                    }
                }
                if let Some(cross) = layer.cross_attention.as_ref() {
                    let tape = &cross.tape;
                    let attention_hidden = cross.num_heads * cross.head_dim;
                    for (name, buffer, r, width) in [
                        ("cross/grad_output", &tape.grad_output, rows, hidden),
                        ("cross/grad_projection", &tape.grad_projection, rows, hidden),
                        ("cross/grad_normalized_query", &tape.grad_normalized_query, rows, hidden),
                        ("cross/grad_query_attention", &tape.grad_query_attention, rows, hidden),
                        ("cross/grad_attention", &tape.grad_attention, rows, attention_hidden),
                        ("cross/grad_query_input", &tape.grad_query_input, rows, hidden),
                        ("cross/grad_q", &tape.grad_q, rows, attention_hidden),
                        ("cross/grad_k", &tape.grad_k, enc_rows, key_value_hidden),
                        ("cross/grad_v", &tape.grad_v, enc_rows, key_value_hidden),
                        ("cross/grad_encoder_k", &tape.grad_encoder_k, enc_rows, decoder.encoder_hidden_size),
                        ("cross/grad_encoder_v", &tape.grad_encoder_v, enc_rows, decoder.encoder_hidden_size),
                        ("cross/grad_encoder_input", &tape.grad_encoder_input, enc_rows, decoder.encoder_hidden_size),
                    ] {
                        stages.insert(format!("{prefix}/{name}"), values(buffer, r * width)?);
                    }
                    linear(&mut stages, format!("{prefix}/cross/q"), &cross.q_proj)?;
                    linear(&mut stages, format!("{prefix}/cross/k"), &cross.k_proj)?;
                    linear(&mut stages, format!("{prefix}/cross/v"), &cross.v_proj)?;
                    linear(&mut stages, format!("{prefix}/cross/o"), &cross.out_proj)?;
                    norm(&mut stages, format!("{prefix}/cross/norm"), &cross.norm)?;
                }
            }
        }
        norm(&mut stages, "encoder/final_norm".into(), &encoder.final_norm)?;
        norm(&mut stages, "decoder/final_norm".into(), &decoder.final_norm)?;
        Ok(serde_json::json!(stages))
    }

    /// Export the actual trained tower/projector and the original text model
    /// namespace. Reloading needs no rewritten text model_type or key prefixes.
    pub fn export_hf_package(
        &self,
        source: impl AsRef<Path>,
        destination: impl AsRef<Path>,
    ) -> Result<()> {
        let source = source.as_ref();
        let destination = destination.as_ref();
        fs::create_dir(destination).context("image-text export destination must be new")?;
        fs::copy(source.join("config.json"), destination.join("config.json"))?;
        if let Some(decoder) = self.decoder.as_ref() {
            self.graph.language.export_joint_seq2seq_package(
                decoder,
                &source.join("text"),
                &destination.join("text"),
            )?;
        } else {
            self.graph
                .language
                .export_hf_package(source.join("text"), destination.join("text"))?;
        }
        let image = destination.join("image");
        fs::create_dir(&image)?;
        for name in ["config.json", "model.safetensors"] {
            fs::copy(source.join("image").join(name), image.join(name))?;
        }
        self.graph
            .export_image_parameters(&source.join("image"), &image)
    }
}

#[cfg(test)]
fn training_phase_mark(start: &mut Option<std::time::Instant>, name: &str, enabled: bool) {
    if !enabled {
        return;
    }
    if let Some(begin) = start.as_ref() {
        eprintln!(
            "hierarchos_image_text_phase stage={name} ms={:.6}",
            begin.elapsed().as_secs_f64() * 1000.0
        );
    }
    *start = Some(std::time::Instant::now());
}
