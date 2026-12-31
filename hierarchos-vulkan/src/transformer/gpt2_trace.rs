//! Read-only operation tape for independent GPT-2 parity diagnostics.
use super::*;

impl VulkanTransformer {
    #[doc(hidden)]
    pub fn debug_gpt2_forward_states(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        if self.config.architecture != VulkanTransformerArchitecture::Gpt2 {
            bail!("GPT-2 operation trace requires gpt2");
        }
        let rows = self.rows;
        let hidden = rows * self.config.hidden_size;
        let mut out = BTreeMap::new();
        out.insert("input".into(), self.input_hidden.read_f32(hidden)?);
        out.insert(
            "final_norm".into(),
            self.final_norm_output.read_f32(hidden)?,
        );
        out.insert(
            "logits".into(),
            self.logits.read_f32(rows * self.config.vocab_size)?,
        );
        for (index, layer) in self.layers.iter().enumerate() {
            for (name, buffer, len) in [
                ("ln1", &layer.tape.ln1, hidden),
                ("q", &layer.tape.q, rows * layer.query_hidden_size),
                ("k", &layer.tape.k, rows * layer.key_hidden_size),
                ("v", &layer.tape.v, rows * layer.value_hidden_size),
                ("attention", &layer.tape.attention, hidden),
                ("o", &layer.tape.attention_projection, hidden),
                ("residual", &layer.tape.residual1, hidden),
                ("ln2", &layer.tape.ln2, hidden),
                ("u", &layer.tape.mlp_pre, rows * layer.c_fc.output_dim),
                (
                    "activation",
                    &layer.tape.mlp_activation,
                    rows * layer.c_fc.output_dim,
                ),
                ("d", &layer.tape.mlp_output, hidden),
                ("out", &layer.tape.output, hidden),
            ] {
                out.insert(format!("layer_{index}/{name}"), buffer.read_f32(len)?);
            }
        }
        Ok(out)
    }
}

// Use the same cache methods as the parent's generation parity tests.
// Returning structured generation logits normally reruns the full prefix.
// Retained under `debug_assertions` for the frozen qualification campaign,
// which runs on the production native through `hierarchos_qualify`; the
// application JNI rejects `cacheContinuation` and `captureRouter`.
#[cfg(all(target_os = "android", debug_assertions))]
impl VulkanTransformer {
    #[doc(hidden)]
    pub fn debug_android_cached_logits(
        &self,
        prompt: &[u32],
        continuation: &[u32],
    ) -> Result<(Vec<Vec<f32>>, Vec<BTreeMap<String, Vec<f32>>>)> {
        // Gemma2 is probed only by this debug receipt. The production cache
        // selector remains closed until the soft-capped path qualifies.
        let probe_gemma2 = self.config.architecture == VulkanTransformerArchitecture::Gemma2
            && self.device.android_vector_math() && self.seq_len <= 16;
        // These two text decoders use the shared cached layer path (including
        // partial rotary dimensions and full-projection Q/K norms). Exercise
        // it only in the bounded probe, without enabling ordinary generation.
        let probe_decoder = matches!(self.config.architecture,
            VulkanTransformerArchitecture::Phi | VulkanTransformerArchitecture::Olmo2)
            && self.seq_len <= 16 && self.config.hidden_size <= 128 && self.layers.len() <= 8
            && self.config.vocab_size <= 320 && self.layers.iter().all(|l| l.cross_attention.is_none());
        if self.batch_size != 1 || prompt.is_empty()
            || !(self.supports_generation_kv_cache() || probe_gemma2 || probe_decoder)
            || prompt.len() + continuation.len() > self.seq_len
            || prompt.iter().chain(continuation).any(|&x| x as usize >= self.config.vocab_size)
        {
            bail!("Invalid or unsupported cached qualification request");
        }
        let (first, cache) = self.generation_prefill_kv_cache(prompt)?;
        let mut rows = vec![first];
        let mut states = Vec::new();
        let mut capture = |position: usize| -> Result<()> {
            if !matches!(self.config.architecture,
                VulkanTransformerArchitecture::KimiLinear | VulkanTransformerArchitecture::Qwen3Next
                | VulkanTransformerArchitecture::OlmoHybrid | VulkanTransformerArchitecture::Qwen35
                | VulkanTransformerArchitecture::Qwen35Moe)
            {
                return Ok(());
            }
            if self.seq_len > 16 || self.config.hidden_size > 128 || self.layers.len() > 8 {
                bail!("Cache snapshots require a scaled recurrent graph");
            }
            let mut snapshot = BTreeMap::new();
            for (i, layer) in self.layers.iter().enumerate() {
                let slot = &cache.layers[i];
                if let Some(kda) = &layer.qwen_gated_delta {
                    let conv = slot.qwen_gated_delta_conv_state.as_ref().context("missing history")?;
                    let state = slot.qwen_gated_delta_recurrent_state.as_ref().context("missing state")?;
                    snapshot.insert(format!("{i}.history"), conv.read_f32(kda.generation_conv_state_len())?);
                    snapshot.insert(format!("{i}.recurrent"), state.read_f32(kda.generation_recurrent_state_len()?)?);
                } else {
                    snapshot.insert(format!("{i}.key"), slot.key.read_f32(position * layer.key_hidden_size)?);
                    snapshot.insert(format!("{i}.value"), slot.value.read_f32(position * layer.value_hidden_size)?);
                }
            }
            states.push(snapshot);
            Ok(())
        };
        capture(prompt.len())?;
        for (index, &token) in continuation.iter().enumerate() {
            rows.push(self.generation_cached_step_logits(token, &cache, prompt.len() + index)?);
            capture(prompt.len() + index + 1)?;
        }
        Ok((rows, states))
    }

    pub fn debug_android_router(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        if self.config.architecture != VulkanTransformerArchitecture::DeepseekV2
            || self.rows > 16 || self.config.hidden_size > 128 || self.layers.len() > 8 {
            bail!("Router capture requires a scaled DeepSeek V2 graph");
        }
        let mut values = BTreeMap::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let Some(moe) = &layer.moe else { continue };
            if moe.shared_expert.is_none() || moe.shared_expert_gate.is_some() {
                bail!("Expected one ungated shared expert");
            }
            let hidden = self.rows * self.config.hidden_size;
            let routing = self.rows * moe.num_experts;
            values.insert(format!("{i}.logits"), moe.routing_logits.read_f32(routing)?);
            values.insert(format!("{i}.weights"), moe.routing_weights.read_f32(routing)?);
            // The ungated shared expert runs last and leaves its output in this tape.
            values.insert(format!("{i}.shared"), moe.expert_output.read_f32(hidden)?);
            values.insert(format!("{i}.aggregate"), layer.tape.mlp_output.read_f32(hidden)?);
        }
        Ok(values)
    }
}

// Keep the existing HF name, transpose, split and alias logic for all three
// diagnostic planes. Scope reads to this worker and restore on early errors.
#[cfg(all(target_os = "android", debug_assertions))]
#[derive(Clone, Copy)]
pub(super) enum Plane { Gradient, First, Second }

#[cfg(all(target_os = "android", debug_assertions))]
thread_local! {
    pub(super) static PLANE: std::cell::Cell<Option<Plane>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(target_os = "android", debug_assertions))]
impl VulkanTransformer {
    pub fn debug_android_backward_inputs(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        if self.rows > 16 || self.config.hidden_size > 128 || self.layers.len() > 8 {
            bail!("Backward replay needs a scaled graph");
        }
        let mut tape = BTreeMap::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let len = self.rows * self.config.hidden_size;
            if let Some(moe) = &layer.moe {
                let count = self.rows * moe.num_experts;
                tape.insert(format!("{i}.input"), layer.tape.ln2.read_f32(len)?);
                for (name, tensor) in [
                    ("logits", &moe.routing_logits), ("weights", &moe.routing_weights),
                    ("grad_weights", &moe.grad_routing_weights), ("grad_logits", &moe.grad_router_logits),
                ] {
                    tape.insert(format!("{i}.{name}"), tensor.read_f32(count)?);
                }
            }
            if layer.falcon_h1.is_some() {
                tape.insert(format!("{i}.input"), layer.tape.ln2.read_f32(len)?);
                tape.insert(format!("{i}.grad_up"), layer.tape.grad_mlp_pre.read_f32(self.rows * layer.c_fc.output_dim)?);
            }
        }
        Ok(tape)
    }

    pub fn debug_android_loss_inputs(&self) -> Result<[Vec<f32>; 3]> {
        if self.rows > 16 || self.config.vocab_size > 1024 {
            bail!("Loss replay requires a scaled vocabulary");
        }
        let size = self.rows * self.config.vocab_size;
        Ok([self.logits.read_f32(size)?, self.row_loss.read_f32(self.rows)?,
            self.grad_logits.read_f32(size)?])
    }

    // Export and restore must agree on the set of reversible layouts.
    fn supports_android_training_capture(&self) -> bool {
        matches!(self.config.architecture.model_type(),
            "gpt2" | "qwen2" | "llama" | "mistral" | "smollm3" | "qwen3" | "gemma" | "gemma2"
            | "falcon_h1" | "mixtral" | "gpt_oss" | "qwen2_moe" | "qwen3_moe" | "deepseek_v2"
            | "kimi_linear" | "phi3" | "phi" | "olmo2"
            // Gemma3 shares the Gemma2 block with QK norm and an interleaved
            // window schedule. Qwen3-Next adds the Qwen3-Next Gated DeltaNet
            // layout, whose projection slots are exported below.
            | "gemma3_text" | "qwen3_next" | "olmo_hybrid" | "qwen3_5_text"
            | "qwen3_5_moe_text"
            // Qwen4-Exp keeps its attention and MLP hyper-connections and
            // packed routed experts in the shared module slots. The discrete
            // QSA indexer stays frozen and is excluded from optimizer planes.
            | "qwen4_exp_text"
            // MiniMax-M3 reuses the Qwen2-MoE routed-expert slots, the GPT-OSS
            // clipped SwiGLU pointwise transform and the Mixtral export walk.
            // Two of its state classes are never optimizer identities and are
            // excluded in debug_android_training_planes below: the router
            // correction bias, which is a persistent buffer, and the Lightning
            // Indexer weights, which are frozen because their output only feeds
            // a discrete block selection.
            | "minimax_m3_vl_text")
    }

    pub fn debug_android_training_planes(&self) -> Result<BTreeMap<String,Vec<f32>>> {
        // Phi-3 keeps the published fused qkv_proj and gate_up_proj layout, so
        // one reversible name walk covers every trainable word of its export.
        if !self.supports_android_training_capture() {
            bail!("no debug training mapping for this architecture");
        }
        struct Restore(Option<Plane>);
        impl Drop for Restore {
            fn drop(&mut self) { PLANE.set(self.0); }
        }
        let mut result = BTreeMap::new();
        for (prefix, plane) in [("grad", Plane::Gradient), ("m", Plane::First), ("v", Plane::Second)] {
            let _restore = Restore(PLANE.replace(Some(plane)));
            let embedding = match plane {
                Plane::Gradient => self.shared_embedding.gradient_buffer()?,
                Plane::First => self.shared_embedding.peft_optimizer_buffers()?.0,
                Plane::Second => self.shared_embedding.peft_optimizer_buffers()?.1,
            };
            let mut values = self.parameter_values()?;
            let key = if self.config.architecture == VulkanTransformerArchitecture::Gpt2 {
                "transformer.wte.weight"
            } else { "model.embed_tokens.weight" };
            let table = values.get_mut(key).context("missing embedding")?;
            *table = embedding.read_f32(table.len())?;
            if self.config.tie_word_embeddings { values.remove("lm_head.weight"); }
            for (name, tensor) in values {
                // A router correction bias is a persistent routing buffer on
                // every architecture that keeps one. Kimi writes it as
                // block_sparse_moe.gate.<…>; MiniMax-M3 writes it as
                // mlp.gate.<…>; both end in the same suffix. It carries no
                // gradient and owns no AdamW slot, so no plane exists for it in
                // any role. The independent reference reports it outside its
                // value planes for the same reason.
                if matches!(self.config.architecture,
                        VulkanTransformerArchitecture::KimiLinear
                        | VulkanTransformerArchitecture::MiniMaxM3VLText)
                    && name.ends_with(".gate.e_score_correction_bias") {
                    continue;
                }
                // MiniMax-M3's Lightning Indexer scores key blocks and the
                // selection is discrete, so its four weights receive no
                // gradient. They stay in the value plane, because the
                // checkpoint stores them, but they must never be given a
                // synthetic optimizer plane: the reference oracle reports
                // exactly these four identities in no_gradient.
                if prefix != "value"
                    && self.config.architecture == VulkanTransformerArchitecture::MiniMaxM3VLText
                    && name.contains(".self_attn.indexer.") {
                    continue;
                }
                result.insert(format!("{prefix}.{name}"), tensor);
            }
        }
        Ok(result)
    }
}

// Full-state lab checkpoints are keyed by the native layout. HF tensors keep
// their usual transpose/split rules for the independent comparisons.
#[cfg(all(target_os = "android", debug_assertions))]
impl VulkanTransformer {
    fn full_moment_buffers(&self) -> Result<BTreeMap<String, (usize, GpuBuffer)>> {
        if !self.supports_android_training_capture()
            || self.lora_config.is_some() || self.step > 4 {
            bail!("unsupported lab full-state geometry");
        }
        let mut parameters: Vec<(String, &TrainableParameter)> = Vec::new();
        if let Some(p) = &self.position_embedding {
            parameters.push(("position".into(), p));
        }
        for i in 0..self.layers.len() {
            let layer = &self.layers[i];
            for (key, module) in [
                ("c_attn", layer.c_attn.as_ref()), ("q", layer.q_proj.as_ref()),
                ("k", layer.k_proj.as_ref()), ("v", layer.v_proj.as_ref()),
                ("projection", Some(&layer.c_proj)), ("fc", Some(&layer.c_fc)),
                ("gate", layer.c_gate.as_ref()), ("out", Some(&layer.c_mlp_proj)),
            ] {
                // Kimi sparse experts own expert zero separately. Dense MLP
                // placeholders are not parameters of that graph.
                if matches!(key, "fc" | "gate" | "out")
                    && layer.moe.as_ref().is_some_and(|m| m.owned_expert0.is_some()) {
                    continue;
                }
                if let Some(module) = module {
                    parameters.push((format!("{i}.{key}.weight"), &module.weight));
                    if module.has_bias {
                        parameters.push((format!("{i}.{key}.bias"), &module.bias));
                    }
                }
            }
            for (key, norm) in [("q_norm", &layer.q_norm), ("k_norm", &layer.k_norm)] {
                if let Some(norm) = norm {
                    parameters.push((format!("{i}.{key}"), &norm.weight));
                }
            }
            // Qwen4's learned residual mixers are TrainableParameters that
            // live outside the module slots walked above. Every mixer weight
            // is part of the exported optimizer state; the norm half is added
            // by peft_graph_norms() below.
            for (name, residual) in [
                ("attn_hyper_connection", layer.qwen4_attn_hyper_connection.as_ref()),
                ("mlp_hyper_connection", layer.qwen4_mlp_hyper_connection.as_ref()),
            ] {
                let Some(residual) = residual else { continue };
                let prefix = format!("{i}.{name}");
                parameters.push((
                    format!("{prefix}.input_mix_weight_down.weight"),
                    &residual.input_mix_weight_down.weight,
                ));
                parameters.push((
                    format!("{prefix}.input_mix_weight_up.weight"),
                    &residual.input_mix_weight_up.weight,
                ));
                if let Some(inject) = residual.block_inject_weight.as_ref() {
                    parameters.push((
                        format!("{prefix}.block_inject_weight.weight"),
                        &inject.weight,
                    ));
                }
            }
            // Dense Qwen hybrid layers keep the output half of the packed
            // q_proj in attention_gate. The exported q_proj is the two-half
            // pack, so its moments must cover both halves.
            if layer.mla_attention.is_none() {
                if let Some(gate) = &layer.attention_gate {
                    parameters.push((format!("{i}.attention_gate.weight"), &gate.weight));
                    if gate.has_bias {
                        parameters.push((format!("{i}.attention_gate.bias"), &gate.bias));
                    }
                }
            }
            if let Some(mla) = &layer.mla_attention {
                for (key, module) in [
                    ("q", mla.q_proj.as_ref()), ("q_a", mla.q_a_proj.as_ref()),
                    ("q_b", mla.q_b_proj.as_ref()), ("kv_a", Some(&mla.kv_a_proj)),
                    ("kv_b", Some(&mla.kv_b_proj)), ("gate", layer.attention_gate.as_ref()),
                ] {
                    if let Some(module) = module {
                        if module.has_bias { bail!("unsupported MLA bias"); }
                        parameters.push((format!("{i}.mla.{key}.weight"), &module.weight));
                    }
                }
                if let Some(norm) = &mla.q_a_norm {
                    parameters.push((format!("{i}.mla.q_norm"), &norm.weight));
                }
                parameters.push((format!("{i}.mla.kv_norm"), &mla.kv_a_norm.weight));
            }
            if let Some(kda) = &layer.qwen_gated_delta {
                match &kda.projection {
                    VulkanQwenGatedDeltaProjection::Glm5 {
                        q, k, v, forget_a, forget_b, beta, gate_a, gate_b, ..
                    } => {
                        for (key, module) in [
                            ("q_proj", q), ("k_proj", k), ("v_proj", v), ("b_proj", beta),
                            ("f_a_proj", forget_a), ("f_b_proj", forget_b),
                            ("g_a_proj", gate_a), ("g_b_proj", gate_b),
                        ] {
                            if module.has_bias { bail!("unsupported KDA bias"); }
                            parameters.push((format!("{i}.kda.{key}.weight"), &module.weight));
                        }
                    }
                    // Qwen3-Next fuses q/k/v/z and beta/alpha into two
                    // projections. Both are trainable, so the optimizer
                    // inventory must name each one exactly once.
                    VulkanQwenGatedDeltaProjection::Qwen3Next { qkvz, ba, .. } => {
                        for (key, module) in [("qkvz", qkvz), ("ba", ba)] {
                            if module.has_bias { bail!("unsupported KDA bias"); }
                            parameters.push((format!("{i}.kda.{key}.weight"), &module.weight));
                        }
                    }
                    VulkanQwenGatedDeltaProjection::Kimi { .. } => bail!("unsupported KDA optimizer layout"),
                    VulkanQwenGatedDeltaProjection::OlmoHybrid { q, k, v, z, b, a, .. } => {
                        for (key, module) in [("q", q), ("k", k), ("v", v), ("g", z), ("b", b), ("a", a)] {
                            if module.has_bias { bail!("unsupported OLMo Hybrid projection bias"); }
                            parameters.push((format!("{i}.kda.{key}_proj.weight"), &module.weight));
                        }
                    }
                    VulkanQwenGatedDeltaProjection::Qwen35 { qkv, z, b, a } => {
                        for (key, module) in [("qkv", qkv), ("z", z), ("b", b), ("a", a)] {
                            if module.has_bias { bail!("unsupported Qwen3.5 projection bias"); }
                            parameters.push((format!("{i}.kda.in_proj_{key}.weight"), &module.weight));
                        }
                    }
                }
                for (key, parameter) in [
                    ("conv", &kda.conv_weight), ("dt_bias", &kda.dt_bias),
                    ("A_log", &kda.a_log), ("o_norm", &kda.norm_weight),
                ] {
                    parameters.push((format!("{i}.kda.{key}"), parameter));
                }
            }
            if layer.has_attention_sink {
                // GPT-OSS keeps one learned sink per attention head; it is a
                // trainable parameter with its own optimizer state.
                parameters.push((format!("{i}.attention_sink"), &layer.attention_sink));
            }
            if let Some(mamba) = layer.falcon_h1.as_ref() {
                for (key, parameter) in mamba.trainable_parameters() {
                    parameters.push((format!("{i}.mamba.{key}"), parameter));
                }
            }
            // A sparse layer keeps routed expert 0 in the dense MLP slots (or,
            // for the Kimi ABI, in owned_expert0). The MoE view owns the router,
            // every other routed expert, the shared expert and the optional
            // latent projections, so walking it once per graph gives every
            // trainable word of the logical export exactly one slot.
            for (kind, moe) in [("moe", layer.moe.as_ref()), ("shortcut_moe", layer.shortcut_moe.as_ref())] {
                let Some(moe) = moe else { continue };
                let p = format!("{i}.{kind}");
                parameters.push((format!("{p}.router.weight"), &moe.router.weight));
                if moe.router.has_bias {
                    parameters.push((format!("{p}.router.bias"), &moe.router.bias));
                }
                fn push_expert<'a>(
                    parameters: &mut Vec<(String, &'a TrainableParameter)>,
                    slot: String,
                    expert: &'a VulkanMoeExpert,
                ) {
                    if let Some(gate) = expert.gate.as_ref() {
                        parameters.push((format!("{slot}.gate.weight"), &gate.weight));
                        if gate.has_bias {
                            parameters.push((format!("{slot}.gate.bias"), &gate.bias));
                        }
                    }
                    parameters.push((format!("{slot}.up.weight"), &expert.up.weight));
                    if expert.up.has_bias {
                        parameters.push((format!("{slot}.up.bias"), &expert.up.bias));
                    }
                    parameters.push((format!("{slot}.down.weight"), &expert.down.weight));
                    if expert.down.has_bias {
                        parameters.push((format!("{slot}.down.bias"), &expert.down.bias));
                    }
                }
                if let Some(expert) = moe.owned_expert0.as_ref() {
                    push_expert(&mut parameters, format!("{p}.expert0"), expert);
                }
                for (id, expert) in moe.experts.iter().enumerate() {
                    push_expert(&mut parameters, format!("{p}.experts.{id}"), expert);
                }
                if let Some(expert) = moe.shared_expert.as_ref() {
                    push_expert(&mut parameters, format!("{p}.shared"), expert);
                }
                if let Some(gate) = moe.shared_expert_gate.as_ref() {
                    parameters.push((format!("{p}.shared_gate.weight"), &gate.weight));
                    if gate.has_bias {
                        parameters.push((format!("{p}.shared_gate.bias"), &gate.bias));
                    }
                }
                for (key, projection) in [
                    ("latent_down", moe.latent_down_proj.as_ref()),
                    ("latent_up", moe.latent_up_proj.as_ref()),
                ] {
                    if let Some(projection) = projection {
                        parameters.push((format!("{p}.{key}.weight"), &projection.weight));
                        if projection.has_bias {
                            parameters.push((format!("{p}.{key}.bias"), &projection.bias));
                        }
                    }
                }
                if let Some(norm) = moe.latent_norm.as_ref() {
                    parameters.push((format!("{p}.latent_norm.weight"), &norm.weight));
                    if norm.has_bias {
                        parameters.push((format!("{p}.latent_norm.bias"), &norm.bias));
                    }
                }
            }
        }
        // The Qwen4 terminal hyper-connection mixer replaces model.norm. Its
        // trained projection planes belong to the full optimizer inventory.
        if let Some(mixer) = self.qwen4_final_mixer.as_ref() {
            parameters.push((
                "model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
                &mixer.input_mix_weight_down.weight,
            ));
            parameters.push((
                "model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
                &mixer.input_mix_weight_up.weight,
            ));
            if let Some(inject) = mixer.block_inject_weight.as_ref() {
                parameters.push((
                    "model.hyper_connection_mixer.block_inject_weight.weight".into(),
                    &inject.weight,
                ));
            }
        }
        // Gemma2 has both pre-feedforward and post-attention norms. The
        // PEFT view can repeat the same name, so use physical slot indices.
        for (index, (mut key, norm)) in self.peft_graph_norms().into_iter().enumerate() {
            // Shared pre-norm residual blocks use ln1 twice. The allocated
            // ln2 placeholder has neither a parameter export nor a step.
            if self.config.shared_pre_norm && self.layers.iter().any(|layer|
                layer.shared_pre_norm && std::ptr::eq(norm, &layer.ln2)) {
                continue;
            }
            if self.config.architecture == VulkanTransformerArchitecture::Gemma2 {
                key = format!("norm.{index}");
            }
            parameters.push((format!("{key}.weight"), &norm.weight));
            if norm.has_bias { parameters.push((format!("{key}.bias"), &norm.bias)); }
        }
        if let Some(head) = &self.lm_head {
            parameters.push(("head".into(), &head.weight));
            if head.has_bias { parameters.push(("head.bias".into(), &head.bias)); }
        }
        let mut buffers = BTreeMap::new();
        let (m, v) = self.shared_embedding.peft_optimizer_buffers()?;
        let len = self.shared_embedding.context_dim() * self.shared_embedding.vocab_size();
        buffers.insert("m.embedding".into(), (len,m));
        buffers.insert("v.embedding".into(), (len,v));
        for (name, p) in parameters {
            for (role, plane) in [("m",&p.exp_avg), ("v",&p.exp_avg_sq)] {
                let buffer = plane.as_ref().with_context(|| format!("missing moment {name}"))?;
                if buffers.insert(format!("{role}.{name}"), (p.len,buffer.clone())).is_some() {
                    bail!("duplicate optimizer slot");
                }
            }
        }
        Ok(buffers)
    }

    pub fn debug_full_moments(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        self.full_moment_buffers()?.into_iter()
            .map(|(key,(n,b))| Ok((key,b.read_f32(n)?))).collect()
    }

    pub fn debug_restore_full_moments(
        &mut self, step: u32, values: &BTreeMap<String, Vec<f32>>
    ) -> Result<()> {
        if self.step != 0 || !(1..=3).contains(&step) { bail!("invalid initial optimizer step"); }
        let buffers = self.full_moment_buffers()?;
        if values.len() != buffers.len() { bail!("optimizer inventory mismatch"); }
        for (key,(len,_)) in &buffers {
            let data = values.get(key).context("missing optimizer slot")?;
            if data.len() != *len || !data.iter().all(|&x| x.is_finite() && (!key.starts_with("v.") || x >= 0.0)) {
                bail!("invalid optimizer plane {key}");
            }
        }
        for (key,(_,buffer)) in buffers { buffer.write_f32(&values[&key])?; }
        self.shared_embedding.restore_peft_optimizer_step(step);
        self.step = step;
        self.kernels.bump_wmma_epoch();
        Ok(())
    }
}
