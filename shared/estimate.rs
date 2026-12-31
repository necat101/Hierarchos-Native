//! Shared FP32 working-memory estimate for Hierarchos Studio desktop and
//! Android. Both platforms pass the same model geometry and stored-weight
//! bytes, so admission arithmetic cannot drift between targets.

pub const UPLOAD_BYTES: u64 = 4 * 1024 * 1024;
const LAYER_TAPE_FLOATS: u128 = 53_768;
const HEADROOM: u128 = 103;

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Inference,
    Lora { rank: usize },
    Full,
}

/// Saturating estimate in bytes. `weight_bytes` is the FP32 byte size of the
/// stored parameters (`params * 4`). `streamed` releases the resident base.
/// The sealed unified Transformer graph preallocates dense layer forward and
/// gradient tape buffers for the fixed sequence (53,768 floats per token per
/// layer plus logits/gradient and embedding workspaces). Resident training
/// parameters retain eager gradient and AdamW moment state (6x weight bytes);
/// inference-only graphs use a forward-only device and omit that training
/// state, so resident inference uses a 3x weight-bytes allowance calibrated
/// from measured host SmolLM2-135M peak memory and preserved Android peaks.
/// Parameter streaming releases
/// that resident base while keeping the tape. A 3% margin covers arena block
/// rounding and generation scratch allocations.
pub fn working_set_bytes(
    vocab: usize,
    hidden: usize,
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    weight_bytes: u128,
    seq: usize,
    batch: usize,
    streamed: bool,
    mode: Mode,
) -> u64 {
    let rows = (seq as u128).saturating_mul(batch as u128);
    let w = hidden as u128;
    let layers = layers as u128;
    let vocab = vocab as u128;
    let top_floats = vocab
        .saturating_mul(2)
        .saturating_add(w.saturating_mul(23))
        .saturating_add(16);
    let per_token_floats = layers
        .saturating_mul(LAYER_TAPE_FLOATS)
        .saturating_add(top_floats);
    let graph_linear = rows
        .saturating_mul(per_token_floats)
        .saturating_mul(4);
    let kv = rows
        .saturating_mul(8)
        .saturating_mul(layers)
        .saturating_mul(kv_heads as u128)
        .saturating_mul(head_dim as u128);
    let resident_base = if streamed {
        0
    } else {
        match mode {
            // Inference-only graphs allocate no gradient or AdamW moments.
            Mode::Inference => weight_bytes.saturating_mul(3),
            Mode::Full | Mode::Lora { .. } => weight_bytes.saturating_mul(6),
        }
    };
    let extra = match mode {
        Mode::Inference => 0,
        Mode::Full => weight_bytes,
        Mode::Lora { rank } => layers
            .saturating_mul(4)
            .saturating_mul(w)
            .saturating_mul(rank as u128)
            .saturating_mul(16),
    };
    let total = (UPLOAD_BYTES as u128)
        .saturating_add(graph_linear)
        .saturating_add(kv)
        .saturating_add(resident_base)
        .saturating_add(extra)
        .saturating_mul(HEADROOM)
        / 100;
    total.min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_are_ordered_and_extremes_saturate() {
        let inference =
            working_set_bytes(320, 64, 2, 2, 32, 1_000_000, 4, 1, false, Mode::Inference);
        let lora = working_set_bytes(320, 64, 2, 2, 32, 1_000_000, 4, 1, false, Mode::Lora { rank: 2 });
        let full = working_set_bytes(320, 64, 2, 2, 32, 1_000_000, 4, 1, false, Mode::Full);
        assert!(inference > 0 && lora > inference && full > lora);
        let streamed =
            working_set_bytes(320, 64, 2, 2, 32, 1_000_000, 4, 1, true, Mode::Inference);
        assert!(streamed < inference);
        let huge = working_set_bytes(
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            u128::MAX,
            usize::MAX,
            usize::MAX,
            false,
            Mode::Full,
        );
        assert_eq!(huge, u64::MAX);
    }
}
