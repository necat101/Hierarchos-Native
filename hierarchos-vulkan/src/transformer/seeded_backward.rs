//! Android debug only. Consume a fresh graph so a tape, gradient or clock can
//! never leak back to a training session. No caller-provided GPU addresses.
use super::*;

type Planes = BTreeMap<String, Vec<f32>>;

fn check(x: &[f32], len: usize) -> Result<()> {
    if len == 0 || len > 65536 || x.len() != len || !x.iter().all(|v| v.is_finite()) {
        bail!("Invalid seeded tensor length or value");
    }
    Ok(())
}

impl VulkanTransformer {
    fn check_seed_graph(&self) -> Result<()> {
        if self.step != 0
            || self.lora_config.is_some()
            || self.loss_scaler_state()?.is_some()
            || self.layerdrop != 0.0
            || self.layers.is_empty()
            || self.layers.len() > 8
            || self.config.hidden_size > 128
            || self.batch_size != 1
            || !VulkanTransformerConfig::android_small_training(
                self.config.architecture.model_type(),
                self.rows,
                self.config.vocab_size,
            )
        {
            bail!("A fresh scaled full-parameter graph is required");
        }
        Ok(())
    }

    /// The tape is built once, internally, for exactly these ids and zero state.
    /// The only change to the ordinary graph is the producer of grad_logits.
    #[doc(hidden)]
    pub fn backward_seeded(
        mut self,
        ids: &[u32],
        shape: [usize; 3],
        seed: &[f32],
    ) -> Result<Planes> {
        self.check_seed_graph()?;
        if shape != [self.batch_size, self.seq_len, self.config.vocab_size]
            || ids.len() != self.rows
        {
            bail!("Invalid logits adjoint shape");
        }
        check(seed, self.rows * self.config.vocab_size)?;
        let before = self.parameter_values()?;
        let moments = self.debug_full_moments()?;
        let mask = vec![1.; self.rows];
        self.train_step_with_context_and_modality_embeddings(
            ids,
            None,
            None,
            None,
            None,
            ids,
            &mask,
            &mask,
            None,
            None,
            AdamWHyperParams::default(),
            None,
            ComposedTrainingOptions {
                logits_adjoint: Some(seed),
                ..Default::default()
            },
        )?;
        if self.step != 0
            || self.parameter_values()? != before
            || self.debug_full_moments()? != moments
        {
            bail!("Seeded backward changed training state");
        }
        let mut out = self.debug_android_training_planes()?;
        out.retain(|name, _| name.starts_with("grad."));
        out.insert("logits".into(), self.logits.read_f32(seed.len())?);
        out.insert("adjoint".into(), self.grad_logits.read_f32(seed.len())?);
        if out["adjoint"]
            .iter()
            .zip(seed)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            bail!("Adjoint upload mismatch");
        }
        let n = self.rows * self.config.hidden_size;
        for (i, l) in self.layers.iter().enumerate() {
            out.insert(
                format!("layer.{i}.input_grad"),
                l.backward_input_gradient().read_f32(n)?,
            );
            out.insert(format!("layer.{i}.output"), l.forward_output().read_f32(n)?);
            if let Some(g) = &l.qwen_gated_delta {
                if !g.uses_vector_decay_kda() {
                    g.read_recurrence(self.rows, &format!("gdn.{i}."), &mut out)?;
                    for (name, buf) in [
                        ("a", &g.a),
                        ("b", &g.b),
                        ("grad_a", &g.grad_a),
                        ("grad_b", &g.grad_b),
                    ] {
                        out.insert(
                            format!("gdn.{i}.{name}"),
                            buf.read_f32(self.rows * g.num_value_heads)?,
                        );
                    }
                }
            }
        }
        out.insert(
            "last_layer.output_grad".into(),
            self.grad_final_norm_input.read_f32(n)?,
        );
        Ok(out)
    }

    /// Matched-input VJP on the production GDN operators. When prefix > 0,
    /// check a true split forward using the actual prefix state. Reverse mode
    /// replays the complete prefix, since the shader always starts at zero.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn debug_gdn_seeded(
        self,
        layer: usize,
        shape: [usize; 4],
        packed: &[f32],
        decay: &[f32],
        beta: &[f32],
        seed: &[f32],
        prefix: usize,
    ) -> Result<Planes> {
        self.check_seed_graph()?;
        let g = self
            .layers
            .get(layer)
            .and_then(|l| l.qwen_gated_delta.as_ref())
            .context("Missing GDN layer")?;
        let r = self.rows;
        let h = g.num_value_heads;
        let v = g.value_dim();
        let c = g.conv_dim();
        if g.uses_vector_decay_kda() || shape != [1, r, h, g.value_head_dim] || prefix >= r {
            bail!("Invalid GDN geometry");
        }
        check(packed, r * c)?;
        check(decay, r * h)?;
        check(beta, r * h)?;
        check(seed, r * v)?;
        if seed[..prefix * v].iter().any(|&x| x != 0.)
            || decay.iter().any(|&x| x > 0.)
            || beta.iter().any(|&x| !(0.0..=2.0).contains(&x))
        {
            bail!("Invalid GDN prefix, decay or beta");
        }
        let mut out = Planes::new();
        let forward =
            |start: usize, end: usize, state: Option<&GpuBuffer>, backward: bool| -> Result<()> {
                let mut cmd = vulkan::ComputeBatch::new(&self.device)?;
                cmd.upload_f32(&g.convolved_qkv, &packed[start * c..end * c])?;
                cmd.upload_f32(&g.decay, &decay[start * h..end * h])?;
                cmd.upload_f32(&g.beta, &beta[start * h..end * h])?;
                g.record_recurrence(&mut cmd, &self.kernels, 1, end - start, state)?;
                if backward {
                    cmd.upload_f32(&g.grad_recurrent_output, seed)?;
                    g.record_recurrence_backward(&mut cmd, &self.kernels, 1, r)?;
                }
                cmd.submit()
            };
        let state_len = g.generation_recurrent_state_len()?;
        if prefix > 0 {
            forward(0, prefix, None, false)?;
            let state = g.final_state.read_f32(state_len)?;
            if state.iter().all(|&x| x == 0.) {
                bail!("Empty continuation state");
            }
            let initial = GpuBuffer::from_f32(&self.device, &state)?;
            out.insert("boundary_state".into(), state);
            forward(prefix, r, Some(&initial), false)?;
            out.insert(
                "suffix".into(),
                g.recurrent_output.read_f32((r - prefix) * v)?,
            );
            out.insert("suffix_state".into(), g.final_state.read_f32(state_len)?);
        }
        forward(0, r, None, true)?;
        g.read_recurrence(r, "", &mut out)?;
        if prefix > 0
            && (out["suffix"] != out["output"][prefix * v..]
                || out["suffix_state"] != out["final_state"])
        {
            bail!("Split recurrence did not reproduce full tape");
        }
        Ok(out)
    }
}

impl VulkanQwenGatedDeltaNet {
    fn read_recurrence(&self, r: usize, prefix: &str, out: &mut Planes) -> Result<()> {
        let state = self.generation_recurrent_state_len()?;
        let h = r * self.num_value_heads;
        let v = r * self.value_dim();
        let c = r * self.conv_dim();
        for (name, buf, n) in [
            ("packed", &self.convolved_qkv, c),
            ("decay", &self.decay, h),
            ("beta", &self.beta, h),
            ("output", &self.recurrent_output, v),
            ("final_state", &self.final_state, state),
            ("adjoint", &self.grad_recurrent_output, v),
            ("grad_packed", &self.grad_convolved_qkv, c),
            ("grad_decay", &self.grad_decay, h),
            ("grad_beta", &self.grad_beta, h),
            ("grad_initial", &self.grad_state, state),
        ] {
            out.insert(format!("{prefix}{name}"), buf.read_f32(n)?);
        }
        Ok(())
    }
}
