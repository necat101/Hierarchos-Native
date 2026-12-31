//! Shared production training entrypoints for the supported objectives.
//!
//! The dispatch keeps one implementation per objective instead of branching
//! on architecture names at every application call site. Causal and masked
//! language modeling share the existing trainable graph; encoder-decoder
//! training reuses the retained encoder tape and the decoder's cross-attention
//! training step in [`super::seq2seq_training`].
use super::*;
use anyhow::{bail, ensure, Result};

/// Production training objective requested by an application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProductionTrainingObjective {
    /// Next-token language modeling on a causal decoder graph.
    CausalLm,
    /// Masked-token language modeling on an encoder-only graph. `targets`
    /// holds the original token at masked positions and `loss_weights` is zero
    /// everywhere else.
    MaskedLm,
    /// Teacher-forced encoder-decoder training on a seq2seq facade.
    Seq2Seq,
    /// Causal text loss with trainable CLIP tower and projector.
    ImageText,
}

impl ProductionTrainingObjective {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CausalLm => "causal_lm",
            Self::MaskedLm => "masked_lm",
            Self::Seq2Seq => "seq2seq",
            Self::ImageText => "image_text",
        }
    }
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "causal_lm" => Ok(Self::CausalLm),
            "masked_lm" => Ok(Self::MaskedLm),
            "seq2seq" => Ok(Self::Seq2Seq),
            "image_text" => Ok(Self::ImageText),
            other => bail!("unknown production training objective {other:?}"),
        }
    }
}

/// Shared text batch for the single-graph objectives.
#[derive(Clone, Copy, Debug)]
pub struct ProductionTextBatch<'a> {
    pub input_ids: &'a [u32],
    /// Optional BERT-style segment ids.
    pub token_type_ids: Option<&'a [u32]>,
    /// Next-token labels (causal) or masked-token labels (masked LM).
    pub targets: &'a [u32],
    /// Padding-aware attention mask (1 = visible, 0 = padding).
    pub attention_mask: &'a [f32],
    /// Supervision mask; zero weights exclude a position from the loss.
    pub loss_weights: &'a [f32],
}

impl VulkanTransformer {
    /// Objectives reachable for this graph, from the authoritative backend
    /// capability report.
    pub fn production_objectives(&self) -> Vec<&'static str> {
        crate::training_capability::objectives(&self.config)
    }

    /// Run one production full-parameter optimizer step for `objective`.
    ///
    /// The mathematical step is the existing qualified training graph; this
    /// entrypoint only validates that the objective matches the graph topology
    /// before dispatching. PEFT mode keeps its existing adapter step.
    pub fn train_production_step(
        &mut self,
        objective: ProductionTrainingObjective,
        batch: &ProductionTextBatch<'_>,
        hyper: AdamWHyperParams,
    ) -> Result<VulkanTransformerStepResult> {
        match objective {
            ProductionTrainingObjective::CausalLm => {
                ensure!(
                    self.config.uses_causal_attention()
                        && !self.config.architecture.uses_encoder_decoder_generation(),
                    "causal_lm production training requires a causal decoder graph"
                );
                ensure!(
                    batch.targets.len() == self.rows
                        && batch.input_ids.len() == self.rows
                        && batch.attention_mask.len() == self.rows
                        && batch.loss_weights.len() == self.rows,
                    "causal_lm batch geometry mismatch"
                );
                self.train_step_with_token_type_ids(
                    batch.input_ids,
                    batch.token_type_ids,
                    batch.targets,
                    batch.attention_mask,
                    batch.loss_weights,
                    hyper,
                )
            }
            ProductionTrainingObjective::MaskedLm => {
                ensure!(
                    !self.config.uses_causal_attention()
                        && crate::training_capability::supports_masked_lm(self.config.architecture),
                    "{} does not define the masked_lm production objective",
                    self.config.architecture.model_type()
                );
                ensure!(
                    batch.targets.iter().zip(batch.loss_weights).any(
                        |(&target, &weight)| target != u32::MAX && weight > 0.0
                    ),
                    "masked_lm batch has no supervised masked tokens"
                );
                self.train_step_with_token_type_ids(
                    batch.input_ids,
                    batch.token_type_ids,
                    batch.targets,
                    batch.attention_mask,
                    batch.loss_weights,
                    hyper,
                )
            }
            ProductionTrainingObjective::ImageText => bail!("image_text requires a VulkanLlava graph"),
            ProductionTrainingObjective::Seq2Seq => {
                bail!(
                    "seq2seq production training uses VulkanSeq2SeqTransformer::train_seq2seq_step"
                )
            }
        }
    }
}

impl VulkanSeq2SeqTransformer {
    /// Objectives reachable for this seq2seq facade.
    pub fn production_objectives(&self) -> Vec<&'static str> {
        crate::training_capability::objectives(&self.decoder.config)
    }

    /// One full-parameter encoder-decoder training step.
    ///
    /// The source encoder runs its retained full-parameter forward, the
    /// decoder trains with cross-attention against the encoder terminal
    /// output, and the encoder consumes the decoder's encoder-hidden gradient.
    /// Encoder and decoder share one tied token embedding, which is stepped
    /// exactly once by the encoder after both gradient contributions have
    /// accumulated.
    #[allow(clippy::too_many_arguments)]
    pub fn train_seq2seq_step(
        &mut self,
        encoder_ids: &[u32],
        encoder_mask: &[f32],
        decoder_ids: &[u32],
        decoder_mask: &[f32],
        targets: &[u32],
        loss_weights: &[f32],
        hyper: AdamWHyperParams,
    ) -> Result<VulkanTransformerStepResult> {
        let architecture = self.decoder.config.architecture;
        ensure!(
            crate::training_capability::supports_seq2seq_training(architecture),
            "{} does not support production seq2seq training; the retained encoder path covers T5, BART and SwitchTransformers",
            architecture.model_type()
        );
        ensure!(
            self.decoder.config.tie_word_embeddings,
            "seq2seq production training requires tied encoder/decoder embeddings"
        );
        ensure!(
            self.encoder.config.architecture == architecture
                && self.encoder.config.uses_causal_attention() == self.encoder.causal_attention
                && !self.encoder.causal_attention
                && self.decoder.causal_attention,
            "seq2seq encoder and decoder topology mismatch"
        );
        ensure!(
            self.encoder.lora_config.is_none()
                && !self.encoder.lora_adapters_enabled
                && self.decoder.lora_config.is_none()
                && !self.decoder.lora_adapters_enabled,
            "seq2seq production training currently requires full-parameter mode"
        );
        ensure!(
            self.encoder.streamed_linears == 0 && self.decoder.streamed_linears == 0,
            "seq2seq production training requires resident parameters"
        );
        if !self
            .decoder
            .shared_embedding
            .shares_identity_with(&self.encoder.shared_embedding)
        {
            let encoder = &*self.encoder;
            self.decoder.share_encoder_embedding(encoder)?;
        }
        let tape = self
            .encoder
            .begin_encoder_text_training(encoder_ids, encoder_mask, hyper)?;
        let encoder_terminal = self.encoder.training_terminal_output()?;
        let decoder_result = self.decoder.train_with_device_encoder_context(
            decoder_ids,
            decoder_mask,
            targets,
            loss_weights,
            &encoder_terminal,
            encoder_mask,
            hyper,
        )?;
        let decoder_gradient = self.decoder.device_encoder_gradient()?;
        let mut encoder_result = self.encoder.finish_encoder_text_training(
            tape,
            &decoder_gradient,
            hyper,
        )?;
        if encoder_result.text.step != decoder_result.text.step {
            bail!("joint seq2seq encoder and decoder optimizer steps diverged");
        }
        encoder_result.text = decoder_result.text;
        Ok(encoder_result.text)
    }
}
