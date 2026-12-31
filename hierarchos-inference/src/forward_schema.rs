//! Platform-agnostic validation for the forward request schema.
//!
//! The Android runner accepts `ids`/`mask` decoder-only requests and, for
//! encoder-only models, an optional `tokenTypeIds` stream. Encoder-decoder
//! models additionally require `encoderInputIds` and accept an optional
//! `encoderAttentionMask`. This module decides admission before any graph is
//! constructed, so an unsupported or malformed field produces an explicit
//! refusal instead of a silently ignored input or a misleading numerical
//! comparison.

use crate::{Error, Result};
use serde_json::Value;

/// Version of the admission rules in this module.
pub const FORWARD_SCHEMA_VERSION: u32 = 1;

/// One admitted forward request.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardSchema {
    /// Flattened `[batch, sequence]` token ids.
    pub ids: Vec<u32>,
    /// Flattened `[batch, sequence]` attention mask (0.0 or 1.0).
    pub mask: Vec<f32>,
    /// Optional flattened `[batch, sequence]` token-type ids. `None` means
    /// the architecture default (all zeros) applies.
    pub token_type_ids: Option<Vec<u32>>,
    /// Flattened `[batch, encoder_sequence]` source ids for encoder-decoder
    /// models. Absent for decoder-only and encoder-only models.
    pub encoder_ids: Option<Vec<u32>>,
    /// Flattened `[batch, encoder_sequence]` source mask. `None` means every
    /// source position is visible.
    pub encoder_mask: Option<Vec<f32>>,
}

impl ForwardSchema {
    /// Rows the assembled logits tensor must contain (`batch * sequence`).
    pub fn rows(&self) -> usize {
        self.ids.len()
    }

    /// Expected number of assembled logits (`batch * sequence * vocab`).
    pub fn expected_logits(&self, vocab: usize) -> usize {
        self.ids.len().saturating_mul(vocab)
    }
}

fn unsigned_ids(q: &Value, key: &str) -> Result<Vec<u32>> {
    let value = q
        .get(key)
        .ok_or_else(|| Error::Invalid(format!("{key} is required")))?;
    let array = value
        .as_array()
        .ok_or_else(|| Error::Invalid(format!("{key} must be an array")))?;
    let mut ids = Vec::with_capacity(array.len());
    for entry in array {
        let raw = entry
            .as_u64()
            .ok_or_else(|| Error::Invalid(format!("{key} entries must be unsigned integers")))?;
        ids.push(
            u32::try_from(raw)
                .map_err(|_| Error::Invalid(format!("{key} entry {raw} exceeds u32")))?,
        );
    }
    Ok(ids)
}

fn optional_unsigned_ids(q: &Value, key: &str) -> Result<Option<Vec<u32>>> {
    match q.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => unsigned_ids(q, key).map(Some),
    }
}

fn mask_values(q: &Value, key: &str, required: bool) -> Result<Option<Vec<f32>>> {
    let value = match q.get(key) {
        None | Some(Value::Null) if !required => return Ok(None),
        None | Some(Value::Null) => {
            return Err(Error::Invalid(format!("{key} is required")))
        }
        Some(value) => value,
    };
    let array = value
        .as_array()
        .ok_or_else(|| Error::Invalid(format!("{key} must be an array")))?;
    let mut mask = Vec::with_capacity(array.len());
    for entry in array {
        let raw = entry
            .as_f64()
            .ok_or_else(|| Error::Invalid(format!("{key} entries must be numbers")))?;
        let value = raw as f32;
        if !value.is_finite() || (value != 0.0 && value != 1.0) {
            return Err(Error::Invalid(format!("{key} must contain only 0 or 1")));
        }
        mask.push(value);
    }
    Ok(Some(mask))
}

fn check_vocab(ids: &[u32], vocab: usize, what: &str) -> Result<()> {
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(Error::Invalid(format!(
            "{what} id {bad} is outside the model vocabulary {vocab}"
        )));
    }
    Ok(())
}

/// Reject forward-only fields on operations that do not consume them.
///
/// `op` is the runner operation name. Every field this schema adds is
/// meaningful only for `forward`; other operations must not accept and then
/// silently ignore them.
pub fn reject_forward_only_fields(q: &Value, op: &str) -> Result<()> {
    if op == "forward" {
        return Ok(());
    }
    for key in ["tokenTypeIds", "encoderInputIds", "encoderAttentionMask"] {
        if q.get(key).is_some_and(|value| !value.is_null()) {
            return Err(Error::Invalid(format!(
                "{key} is only admitted with the forward operation, not {op}"
            )));
        }
    }
    Ok(())
}

/// Validate one forward request against the graph geometry and architecture.
///
/// * `encoder_decoder` is true when the checkpoint declares an encoder-decoder
///   architecture. Such a request must provide `encoderInputIds`; encoder
///   fields on any other architecture are refused.
/// * `token_type_vocab` is `Some(n)` when the architecture owns a token-type
///   embedding table of `n` entries. `tokenTypeIds` on an architecture without
///   that table is refused, and encoder-decoder requests refuse it as well
///   because their graph has no token-type input; an omitted stream follows
///   Hugging Face and means all zeros.
pub fn parse_forward_request(
    q: &Value,
    batch: usize,
    seq: usize,
    vocab: usize,
    encoder_decoder: bool,
    token_type_vocab: Option<usize>,
) -> Result<ForwardSchema> {
    if batch == 0 || seq == 0 {
        return Err(Error::Invalid(
            "forward batch and sequence must be positive".into(),
        ));
    }
    let rows = batch
        .checked_mul(seq)
        .ok_or_else(|| Error::Invalid("forward geometry overflow".into()))?;
    let ids = unsigned_ids(q, "ids")?;
    if ids.len() != rows {
        return Err(Error::Invalid(format!(
            "ids contains {} values but the request geometry needs {rows}",
            ids.len()
        )));
    }
    check_vocab(&ids, vocab, "input")?;
    let mask = mask_values(q, "mask", true)?.expect("required mask");
    if mask.len() != rows {
        return Err(Error::Invalid(format!(
            "mask contains {} values but the request geometry needs {rows}",
            mask.len()
        )));
    }

    let token_type_ids = optional_unsigned_ids(q, "tokenTypeIds")?;
    if encoder_decoder && token_type_ids.is_some() {
        // The encoder-decoder graph has no token-type input; accepting the
        // field and dropping it would silently change the request contract.
        return Err(Error::Invalid(
            "tokenTypeIds is not supported for encoder-decoder models".into(),
        ));
    }
    if let Some(types) = token_type_ids.as_ref() {
        let Some(type_vocab) = token_type_vocab else {
            return Err(Error::Invalid(
                "tokenTypeIds is not supported by this architecture: it has no token_type embeddings"
                    .into(),
            ));
        };
        if types.len() != rows {
            return Err(Error::Invalid(format!(
                "tokenTypeIds contains {} values but the request geometry needs {rows}",
                types.len()
            )));
        }
        check_vocab(types, type_vocab, "token type")?;
    }

    let encoder_ids = optional_unsigned_ids(q, "encoderInputIds")?;
    let encoder_mask = mask_values(q, "encoderAttentionMask", false)?;
    let (encoder_ids, encoder_mask) = if encoder_decoder {
        let Some(encoder_ids) = encoder_ids else {
            return Err(Error::Invalid(
                "encoder-decoder forward requires encoderInputIds".into(),
            ));
        };
        if encoder_ids.is_empty() || encoder_ids.len() % batch != 0 {
            return Err(Error::Invalid(format!(
                "encoderInputIds contains {} values, which does not form a positive batch-{batch} sequence",
                encoder_ids.len()
            )));
        }
        let encoder_seq = encoder_ids.len() / batch;
        if encoder_seq > 128 {
            return Err(Error::Invalid(
                "encoderInputIds sequence exceeds the 128-token admission bound".into(),
            ));
        }
        check_vocab(&encoder_ids, vocab, "encoder input")?;
        if let Some(mask) = encoder_mask.as_ref() {
            if mask.len() != encoder_ids.len() {
                return Err(Error::Invalid(format!(
                    "encoderAttentionMask contains {} values but encoderInputIds needs {}",
                    mask.len(),
                    encoder_ids.len()
                )));
            }
        }
        (Some(encoder_ids), encoder_mask)
    } else {
        if encoder_ids.is_some() || encoder_mask.is_some() {
            return Err(Error::Invalid(
                "encoderInputIds/encoderAttentionMask require an encoder-decoder architecture"
                    .into(),
            ));
        }
        (None, None)
    };

    Ok(ForwardSchema {
        ids,
        mask,
        token_type_ids,
        encoder_ids,
        encoder_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn decoder_request() -> Value {
        json!({
            "ids": [1, 2, 3],
            "mask": [1.0, 1.0, 1.0],
        })
    }

    #[test]
    fn accepts_existing_decoder_only_request() {
        let schema = parse_forward_request(&decoder_request(), 1, 3, 32, false, None).unwrap();
        assert_eq!(schema.ids, vec![1, 2, 3]);
        assert_eq!(schema.mask, vec![1.0, 1.0, 1.0]);
        assert!(schema.token_type_ids.is_none());
        assert!(schema.encoder_ids.is_none());
        assert_eq!(schema.expected_logits(32), 96);
    }

    #[test]
    fn accepts_encoder_only_request_with_token_types() {
        let q = json!({
            "ids": [1, 5, 9, 3, 7, 2],
            "mask": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            "tokenTypeIds": [0, 0, 0, 1, 1, 1],
        });
        let schema = parse_forward_request(&q, 1, 6, 32, false, Some(2)).unwrap();
        assert_eq!(schema.token_type_ids, Some(vec![0, 0, 0, 1, 1, 1]));
    }

    #[test]
    fn encoder_only_request_without_token_types_defaults_to_none() {
        let schema = parse_forward_request(&decoder_request(), 1, 3, 32, false, Some(2)).unwrap();
        assert!(schema.token_type_ids.is_none());
    }

    #[test]
    fn accepts_encoder_decoder_request() {
        let q = json!({
            "ids": [1, 5, 9, 3, 7, 2],
            "mask": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "encoderInputIds": [4, 8, 12, 6, 2],
            "encoderAttentionMask": [1.0, 1.0, 1.0, 0.0, 0.0],
        });
        let schema = parse_forward_request(&q, 1, 6, 32, true, None).unwrap();
        assert_eq!(schema.encoder_ids.as_deref(), Some(&[4, 8, 12, 6, 2][..]));
        assert_eq!(
            schema.encoder_mask.as_deref(),
            Some(&[1.0, 1.0, 1.0, 0.0, 0.0][..])
        );
        assert_eq!(schema.expected_logits(32), 192);
    }

    #[test]
    fn encoder_decoder_request_accepts_omitted_encoder_mask() {
        let q = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "encoderInputIds": [4, 8],
        });
        let schema = parse_forward_request(&q, 1, 2, 32, true, None).unwrap();
        assert!(schema.encoder_mask.is_none());
    }

    #[test]
    fn refuses_token_types_on_encoder_decoder_request() {
        let q = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "tokenTypeIds": [0, 1],
            "encoderInputIds": [4, 8],
        });
        let error = parse_forward_request(&q, 1, 2, 32, true, Some(2)).unwrap_err();
        assert!(error.to_string().contains("encoder-decoder"));
    }

    #[test]
    fn encoder_decoder_batch_two_source_sequence() {
        let q = json!({
            "ids": [1, 2, 3, 4],
            "mask": [1.0, 1.0, 1.0, 1.0],
            "encoderInputIds": [4, 8, 12, 6, 2, 2, 6, 12, 8, 4],
            "encoderAttentionMask": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        });
        let schema = parse_forward_request(&q, 2, 2, 32, true, None).unwrap();
        assert_eq!(schema.encoder_ids.unwrap().len(), 10);
    }

    #[test]
    fn refuses_missing_encoder_inputs() {
        let q = json!({"ids": [1, 2], "mask": [1.0, 1.0]});
        let error = parse_forward_request(&q, 1, 2, 32, true, None).unwrap_err();
        assert!(error.to_string().contains("requires encoderInputIds"));
    }

    #[test]
    fn refuses_empty_or_misaligned_encoder_inputs() {
        let empty = json!({"ids": [1, 2], "mask": [1.0, 1.0], "encoderInputIds": []});
        assert!(parse_forward_request(&empty, 1, 2, 32, true, None).is_err());
        let misaligned = json!({
            "ids": [1, 2, 3, 4],
            "mask": [1.0, 1.0, 1.0, 1.0],
            "encoderInputIds": [4, 8, 12],
        });
        assert!(parse_forward_request(&misaligned, 2, 2, 32, true, None).is_err());
    }

    #[test]
    fn refuses_encoder_fields_on_decoder_only_architecture() {
        let q = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "encoderInputIds": [4, 8],
        });
        let error = parse_forward_request(&q, 1, 2, 32, false, None).unwrap_err();
        assert!(error.to_string().contains("encoder-decoder"));
        let mask_only = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "encoderAttentionMask": [1.0, 1.0],
        });
        assert!(parse_forward_request(&mask_only, 1, 2, 32, false, None).is_err());
    }

    #[test]
    fn refuses_token_types_without_embeddings() {
        let q = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "tokenTypeIds": [0, 1],
        });
        let error = parse_forward_request(&q, 1, 2, 32, false, None).unwrap_err();
        assert!(error.to_string().contains("no token_type embeddings"));
    }

    #[test]
    fn refuses_incorrect_tensor_lengths() {
        let short_ids = json!({"ids": [1, 2], "mask": [1.0, 1.0, 1.0]});
        assert!(parse_forward_request(&short_ids, 1, 3, 32, false, None).is_err());
        let short_mask = json!({"ids": [1, 2, 3], "mask": [1.0, 1.0]});
        assert!(parse_forward_request(&short_mask, 1, 3, 32, false, None).is_err());
        let short_types = json!({
            "ids": [1, 2, 3],
            "mask": [1.0, 1.0, 1.0],
            "tokenTypeIds": [0, 1],
        });
        assert!(parse_forward_request(&short_types, 1, 3, 32, false, Some(2)).is_err());
        let short_encoder_mask = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "encoderInputIds": [4, 8, 12],
            "encoderAttentionMask": [1.0, 1.0],
        });
        assert!(parse_forward_request(&short_encoder_mask, 1, 2, 32, true, None).is_err());
    }

    #[test]
    fn refuses_invalid_masks() {
        for mask in [json!([1.0, 0.5]), json!([1.0, -1.0]), json!([1.0, true])] {
            let q = json!({"ids": [1, 2], "mask": mask});
            assert!(parse_forward_request(&q, 1, 2, 32, false, None).is_err());
        }
        let source = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "encoderInputIds": [4, 8],
            "encoderAttentionMask": [1.0, 2.0],
        });
        assert!(parse_forward_request(&source, 1, 2, 32, true, None).is_err());
    }

    #[test]
    fn refuses_out_of_vocabulary_ids() {
        let bad_input = json!({"ids": [1, 32], "mask": [1.0, 1.0]});
        assert!(parse_forward_request(&bad_input, 1, 2, 32, false, None).is_err());
        let bad_encoder = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "encoderInputIds": [4, 40],
        });
        assert!(parse_forward_request(&bad_encoder, 1, 2, 32, true, None).is_err());
        let bad_type = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "tokenTypeIds": [0, 2],
        });
        assert!(parse_forward_request(&bad_type, 1, 2, 32, false, Some(2)).is_err());
        let negative = json!({"ids": [1, -2], "mask": [1.0, 1.0]});
        assert!(parse_forward_request(&negative, 1, 2, 32, false, None).is_err());
    }

    #[test]
    fn refuses_forward_only_fields_on_other_operations() {
        let q = json!({"tokenTypeIds": [0, 0]});
        assert!(reject_forward_only_fields(&q, "generate").is_err());
        assert!(reject_forward_only_fields(&q, "forward").is_ok());
        let encoder = json!({"encoderInputIds": [1, 2]});
        assert!(reject_forward_only_fields(&encoder, "train").is_err());
        let empty = decoder_request();
        assert!(reject_forward_only_fields(&empty, "generate").is_ok());
    }

    #[test]
    fn refuses_oversized_encoder_sequence() {
        let ids: Vec<u32> = (0..129).map(|i| i % 32).collect();
        let mask: Vec<f32> = vec![1.0; 129];
        let q = json!({
            "ids": [1, 2],
            "mask": [1.0, 1.0],
            "encoderInputIds": ids,
            "encoderAttentionMask": mask,
        });
        assert!(parse_forward_request(&q, 1, 2, 32, true, None).is_err());
    }

    #[test]
    fn output_identity_is_rows_times_vocab() {
        let q = json!({"ids": [1, 2, 3, 4, 5, 6], "mask": vec![1.0f32; 6]});
        let schema = parse_forward_request(&q, 2, 3, 320, false, None).unwrap();
        assert_eq!(schema.rows(), 6);
        assert_eq!(schema.expected_logits(320), 1920);
    }
}
