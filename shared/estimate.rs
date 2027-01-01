//! Shared FP32 working-memory estimate for Hierarchos Studio desktop and
//! Android. Both platforms pass the same model geometry and FP32 parameter
//! bytes (`params * 4`), so admission arithmetic cannot drift between targets.

pub const UPLOAD_BYTES: u64 = 4 * 1024 * 1024;
const LAYER_TAPE_FLOATS: u128 = 53_768;
const HEADROOM: u128 = 103;

/// Android training admission reserve: a minimum of 1 GiB plus one eighth of
/// the remaining budget, so larger-memory devices also keep proportional
/// headroom. The caller's available budget already subtracts Android's
/// platform-reported `ActivityManager.MemoryInfo.threshold`; this reserve is
/// on top of that threshold and covers system memory pressure, reclaimable
/// page-cache uncertainty, graphics allocator rounding and run-to-run variance
/// observed in the Phase 22 `SEQ 256` failure, where the old estimate left
/// only ~645 MiB of raw headroom above the workload.
pub const ANDROID_TRAINING_RESERVE_MIN_BYTES: u64 = 1024 * 1024 * 1024;
const ANDROID_TRAINING_RESERVE_DIVISOR: u64 = 8;

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Inference,
    Lora { rank: usize },
    Full,
}

/// Grouped-query two-pass attention geometries qualified for the optimized
/// backward route. This mirrors the single qualification table in
/// `hierarchos-vulkan/src/transformer.rs` (`QUALIFIED_GROUPED_GEOMETRIES`):
/// geometry is admitted only for the measured (heads, kv_heads, head_dim,
/// sequence) rows. MHA is handled separately by the sequence/head-dimension
/// gate in [`two_pass_attention_scratch_bytes`].
const QUALIFIED_GROUPED_GEOMETRIES: &[(usize, usize, usize, usize)] = &[
    (8, 2, 128, 64),
    (4, 2, 128, 64),
    (8, 4, 128, 64),
    (16, 4, 128, 64),
    (9, 3, 64, 36),
    (8, 2, 64, 64),
    (4, 2, 64, 36),
];

/// Conservative bytes for the per-layer two-pass attention scratch buffers.
///
/// The optimized backward route allocates two FP32 buffers per layer of
/// `batch * num_heads * query_seq * key_value_seq` elements each and retains
/// them for the graph lifetime once the first eligible backward dispatch runs.
/// The route is gated on the actual qualified geometry and exists only in
/// training modes: inference has no backward pass, and ineligible GQA/MHA
/// sequences keep the scalar kernel and allocate nothing. Decoder-only Studio
/// graphs use equal query and key/value sequence lengths (`seq`).
pub fn two_pass_attention_scratch_bytes(
    layers: usize,
    num_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    seq: usize,
    batch: usize,
    mode: Mode,
) -> u128 {
    if matches!(mode, Mode::Inference)
        || layers == 0
        || batch == 0
        || seq == 0
        || num_heads == 0
        || kv_heads == 0
        || head_dim == 0
        || num_heads % kv_heads != 0
    {
        return 0;
    }
    let eligible = if num_heads == kv_heads {
        // MHA: two-pass gate requires head_dim <= 128 and kv_seq <= head_dim.
        head_dim <= 128 && seq <= head_dim
    } else {
        // Grouped-query: only the exact qualified geometry rows allocate.
        QUALIFIED_GROUPED_GEOMETRIES.contains(&(num_heads, kv_heads, head_dim, seq))
    };
    if !eligible {
        return 0;
    }
    (layers as u128)
        .saturating_mul(2)
        .saturating_mul(batch as u128)
        .saturating_mul(num_heads as u128)
        .saturating_mul(seq as u128)
        .saturating_mul(seq as u128)
        .saturating_mul(4)
}

/// Training reserve in bytes for an already-threshold-adjusted Android memory
/// budget. Never zero; scales with the available budget.
pub fn android_training_reserve_bytes(available: u64) -> u64 {
    ANDROID_TRAINING_RESERVE_MIN_BYTES.max(available / ANDROID_TRAINING_RESERVE_DIVISOR)
}

/// Safe Android training budget after the reserve. Inference does not use this
/// reserve; training admission compares the working estimate against this
/// value and refuses before any GPU allocation when it does not fit.
pub fn android_training_budget_bytes(available: u64) -> u64 {
    available.saturating_sub(android_training_reserve_bytes(available))
}

/// Largest sequence length in `2..=requested_seq` whose working estimate fits
/// `budget_bytes` for the same model, batch, streaming mode and training mode.
/// Returns `None` when no sequence of at least two tokens fits. The scan is
/// descending because the two-pass scratch term is not monotone across
/// geometry qualification boundaries (a qualified short sequence can add
/// scratch that the next, unqualified sequence does not pay).
#[allow(clippy::too_many_arguments)]
pub fn recommended_training_sequence(
    vocab: usize,
    hidden: usize,
    layers: usize,
    num_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    weight_bytes: u128,
    requested_seq: usize,
    batch: usize,
    streamed: bool,
    mode: Mode,
    budget_bytes: u64,
) -> Option<usize> {
    if requested_seq < 2 || matches!(mode, Mode::Inference) {
        return None;
    }
    for candidate in (2..=requested_seq).rev() {
        if working_set_bytes(
            vocab,
            hidden,
            layers,
            num_heads,
            kv_heads,
            head_dim,
            weight_bytes,
            candidate,
            batch,
            streamed,
            mode,
        ) <= budget_bytes
        {
            return Some(candidate);
        }
    }
    None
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
/// Parameter streaming releases that resident base while keeping the tape.
/// Eligible training geometries also retain the per-layer two-pass attention
/// scratch buffers described above. A 3% margin covers arena block rounding
/// and generation scratch allocations.
#[allow(clippy::too_many_arguments)]
pub fn working_set_bytes(
    vocab: usize,
    hidden: usize,
    layers: usize,
    num_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    weight_bytes: u128,
    seq: usize,
    batch: usize,
    streamed: bool,
    mode: Mode,
) -> u64 {
    let scratch = two_pass_attention_scratch_bytes(
        layers, num_heads, kv_heads, head_dim, seq, batch, mode,
    );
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
        .saturating_add(scratch)
        .saturating_mul(HEADROOM)
        / 100;
    total.min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const SMOLLM_W: u128 = 134_515_008 * 4;

    fn smollm(seq: usize, mode: Mode) -> u64 {
        working_set_bytes(49_152, 576, 30, 9, 3, 64, SMOLLM_W, seq, 1, false, mode)
    }

    #[test]
    fn modes_are_ordered_and_extremes_saturate() {
        let inference =
            working_set_bytes(320, 64, 2, 2, 2, 32, 1_000_000, 4, 1, false, Mode::Inference);
        let lora = working_set_bytes(
            320, 64, 2, 2, 2, 32, 1_000_000, 4, 1, false, Mode::Lora { rank: 2 },
        );
        let full = working_set_bytes(320, 64, 2, 2, 2, 32, 1_000_000, 4, 1, false, Mode::Full);
        assert!(inference > 0 && lora > inference && full > lora);
        let streamed =
            working_set_bytes(320, 64, 2, 2, 2, 32, 1_000_000, 4, 1, true, Mode::Inference);
        assert!(streamed < inference);
        let huge = working_set_bytes(
            usize::MAX,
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

    #[test]
    fn scratch_is_charged_only_for_qualified_training_geometries() {
        // SmolLM2 9q/3kv hd64 is qualified only at sequence 36; at 128+ the
        // backward route falls back to the scalar kernel and allocates zero
        // two-pass scratch.
        assert_eq!(
            two_pass_attention_scratch_bytes(30, 9, 3, 64, 36, 1, Mode::Full),
            30 * 2 * 9 * 36 * 36 * 4
        );
        for seq in [37, 64, 128, 256, 384, 512, 1024] {
            assert_eq!(
                two_pass_attention_scratch_bytes(30, 9, 3, 64, seq, 1, Mode::Full),
                0,
                "SmolLM2 GQA must not be charged two-pass scratch at {seq}"
            );
        }
        // MHA is eligible only when kv_seq <= head_dim <= 128.
        assert_eq!(
            two_pass_attention_scratch_bytes(2, 8, 8, 128, 64, 1, Mode::Full),
            2 * 2 * 8 * 64 * 64 * 4
        );
        assert_eq!(
            two_pass_attention_scratch_bytes(2, 8, 8, 128, 128, 1, Mode::Full),
            2 * 2 * 8 * 128 * 128 * 4
        );
        assert_eq!(
            two_pass_attention_scratch_bytes(2, 8, 8, 128, 129, 1, Mode::Full),
            0
        );
        // Unqualified grouped geometry and inference allocate nothing.
        assert_eq!(
            two_pass_attention_scratch_bytes(30, 9, 3, 64, 128, 1, Mode::Lora { rank: 8 }),
            0
        );
        assert_eq!(
            two_pass_attention_scratch_bytes(30, 9, 3, 64, 36, 1, Mode::Inference),
            0
        );
    }

    #[test]
    fn smollm2_fp32_estimates_are_stable() {
        // FP32 parameter bytes = 134,515,008 elements * 4 = 538,060,032 B
        // (513.13 MiB); the SafeTensors file is 538,090,456 B because it also
        // carries the 30,424-byte length prefix and JSON header.
        assert_eq!(smollm(128, Mode::Full), 4_799_297_425);
        assert_eq!(smollm(256, Mode::Full), 5_714_861_888);
        assert_eq!(smollm(384, Mode::Full), 6_630_426_350);
        assert_eq!(smollm(512, Mode::Full), 7_545_990_812);
        assert_eq!(smollm(1024, Mode::Full), 11_208_248_660);
        assert_eq!(smollm(128, Mode::Lora { rank: 8 }), 4_254_208_373);
        assert_eq!(
            working_set_bytes(49_152, 576, 30, 9, 3, 64, SMOLLM_W, 128, 1, false, Mode::Inference),
            2_582_490_094
        );
        assert_eq!(
            working_set_bytes(49_152, 576, 30, 9, 3, 64, SMOLLM_W, 128, 1, true, Mode::Inference),
            919_884_595
        );
    }

    #[test]
    fn android_reserve_admits_128_and_refuses_unsafe_training() {
        let at = |mib: u64| mib * MIB;
        let est128 = smollm(128, Mode::Full) as u128;
        let est256 = smollm(256, Mode::Full) as u128;
        let est384 = smollm(384, Mode::Full) as u128;
        let est512 = smollm(512, Mode::Full) as u128;
        let est1024 = smollm(1024, Mode::Full) as u128;
        let lora128 = smollm(128, Mode::Lora { rank: 8 }) as u128;

        // Healthy Phase 21 reading: 6169 MiB available, 5145 MiB training budget.
        let healthy = android_training_budget_bytes(at(6169));
        assert_eq!(android_training_reserve_bytes(at(6169)), 1024 * MIB);
        assert_eq!(healthy, 5145 * MIB);
        assert!(est128 <= healthy as u128);
        assert!(lora128 <= healthy as u128);

        // Phase 22 marginal reading: 6095 MiB available, 5071 MiB budget.
        let marginal = android_training_budget_bytes(at(6095));
        assert_eq!(marginal, 5071 * MIB);
        assert!(est256 > marginal as u128);
        let recommended = recommended_training_sequence(
            49_152,
            576,
            30,
            9,
            3,
            64,
            SMOLLM_W,
            256,
            1,
            false,
            Mode::Full,
            marginal,
        )
        .expect("a smaller sequence must fit");
        assert!(recommended < 256);
        assert!(smollm(recommended, Mode::Full) <= marginal);
        assert!(smollm(recommended + 1, Mode::Full) > marginal);

        // Recorded lower-memory readings refuse 384 and 512; 1024 refuses
        // pre-allocation even at the 2816 MiB refusal sample.
        for available in [5921u64, 6095, 6169] {
            let budget = android_training_budget_bytes(at(available)) as u128;
            assert!(est384 > budget && est512 > budget, "{available}");
        }
        let low = android_training_budget_bytes(at(2816)) as u128;
        assert!(est1024 > low);

        // Larger budgets scale the reserve without banning large sequences.
        let large = at(20_000);
        assert_eq!(
            android_training_reserve_bytes(large),
            large / ANDROID_TRAINING_RESERVE_DIVISOR
        );
        assert!(est1024 <= android_training_budget_bytes(large) as u128);
    }

    #[test]
    fn lora_is_not_refused_when_full_training_is_refused() {
        let budget = android_training_budget_bytes(6095 * MIB) as u128;
        let full = smollm(256, Mode::Full) as u128;
        let lora = smollm(256, Mode::Lora { rank: 8 }) as u128;
        assert!(full > budget);
        assert!(lora <= budget);
        assert!(smollm(384, Mode::Lora { rank: 8 }) as u128 > budget);
    }
}
