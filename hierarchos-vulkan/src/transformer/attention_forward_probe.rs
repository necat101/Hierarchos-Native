//! LXXXIV Phase 3 data-driven attention-forward selector and equivalence probe.
//!
//! Compiled for test builds and diagnostics builds only. The diagnostics
//! Android native exposes this through `diagnostic_attention_forward_matrix`;
//! production builds compile neither the op nor this module. Every case runs
//! the committed generic kernel as the authoritative reference, then resolves
//! the requested typed policy through the same `record_text_attention_dispatch`
//! boundary production uses, and compares the output bit for bit.

use super::*;
use serde_json::{json, Value};

const PROBE_SENTINEL: f32 = -98_765.432_1_f32;

#[derive(Clone, Copy)]
struct ProbeGeometry {
    label: &'static str,
    batch: u32,
    query_seq: u32,
    key_seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    value_hidden_override: Option<u32>,
    causal: u32,
    unfused_qk: u32,
    scale_override: Option<f32>,
    masked_key_stride: u32,
    masked_query_stride: u32,
}

impl ProbeGeometry {
    const fn new(
        label: &'static str,
        batch: u32,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        causal: u32,
        unfused_qk: u32,
    ) -> Self {
        Self {
            label,
            batch,
            query_seq: seq,
            key_seq: seq,
            heads,
            kv_heads,
            head_dim,
            value_hidden_override: None,
            causal,
            unfused_qk,
            scale_override: None,
            masked_key_stride: 0,
            masked_query_stride: 0,
        }
    }

    const fn cached(
        label: &'static str,
        batch: u32,
        query_seq: u32,
        key_seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        causal: u32,
        unfused_qk: u32,
    ) -> Self {
        Self {
            label,
            batch,
            query_seq,
            key_seq,
            heads,
            kv_heads,
            head_dim,
            value_hidden_override: None,
            causal,
            unfused_qk,
            scale_override: None,
            masked_key_stride: 0,
            masked_query_stride: 0,
        }
    }

    const fn with_masks(mut self, key_stride: u32, query_stride: u32) -> Self {
        self.masked_key_stride = key_stride;
        self.masked_query_stride = query_stride;
        self
    }

    const fn with_scale(mut self, scale: f32) -> Self {
        self.scale_override = Some(scale);
        self
    }

    const fn with_value_hidden(mut self, value_hidden: u32) -> Self {
        self.value_hidden_override = Some(value_hidden);
        self
    }

    fn rows(&self) -> u64 {
        self.batch as u64 * self.heads as u64 * self.query_seq as u64
    }

    fn q_count(&self) -> usize {
        (self.batch * self.query_seq * self.heads * self.head_dim) as usize
    }

    fn kv_count(&self) -> usize {
        (self.batch * self.key_seq * self.kv_heads * self.head_dim) as usize
    }

    fn mask_count(&self) -> usize {
        (self.batch * self.query_seq.max(self.key_seq)) as usize
    }

    fn generic_grid(&self) -> [u32; 3] {
        [self.query_seq, self.heads, self.batch]
    }

    fn packed_grid(&self) -> [u32; 3] {
        [(self.rows().div_ceil(64)) as u32, 1, 1]
    }

    fn push(&self) -> AttentionPush {
        AttentionPush {
            batch_size: self.batch,
            query_seq_len: self.query_seq,
            key_value_seq_len: self.key_seq,
            query_hidden_size: self.heads * self.head_dim,
            value_hidden_size: self
                .value_hidden_override
                .unwrap_or(self.kv_heads * self.head_dim),
            num_heads: self.heads,
            num_key_value_heads: self.kv_heads,
            window_size: 0,
            scale: self
                .scale_override
                .unwrap_or_else(|| 1.0 / (self.head_dim as f32).sqrt()),
            value_scale: 1.0,
            softcap: 0.0,
            alibi_mode: 0,
            alibi_bias_max: 0.0,
            dropout_p: 0.0,
            rng_step: 0,
            rng_site: 0,
            rng_seed: 0,
            has_sink: 0,
            causal: self.causal,
            relative_bias_mode: 0,
            relative_bias_num_buckets: 0,
            relative_bias_max_distance: 0,
            query_position_offset: 0,
            has_sparse_mask: 0,
            compressed_key_count: 0,
            compressed_key_rate: 0,
            paged_kv: 0,
            kv_page_size: 1,
            kv_page_table_stride: 1,
            unfused_qk: self.unfused_qk,
        }
    }
}

struct ProbeBuffers {
    query: GpuBuffer,
    key: GpuBuffer,
    value: GpuBuffer,
    query_mask: GpuBuffer,
    key_mask: GpuBuffer,
    dummy: GpuBuffer,
}

fn probe_operands(salt: u32, count: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_u32 ^ salt.wrapping_mul(0x85eb_ca6b);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f32 / 16_777_216.0;
            unit * 2.0 - 1.0
        })
        .collect()
}

fn probe_masks(geometry: &ProbeGeometry) -> (Vec<f32>, Vec<f32>) {
    let mut query_mask = vec![1.0_f32; geometry.mask_count()];
    let mut key_mask = vec![1.0_f32; geometry.mask_count()];
    if geometry.masked_query_stride != 0 {
        for batch in 0..geometry.batch {
            for query in 0..geometry.query_seq {
                if (query + 1) % geometry.masked_query_stride == 0 {
                    query_mask[(batch * geometry.query_seq + query) as usize] = 0.0;
                }
            }
        }
    }
    if geometry.masked_key_stride != 0 {
        for batch in 0..geometry.batch {
            for key in 0..geometry.key_seq {
                if (key + 1) % geometry.masked_key_stride == 0 {
                    key_mask[(batch * geometry.key_seq + key) as usize] = 0.0;
                }
            }
        }
    }
    (query_mask, key_mask)
}

fn probe_buffers(device: &VulkanDevice, geometry: &ProbeGeometry) -> Result<ProbeBuffers> {
    let (query_mask, key_mask) = probe_masks(geometry);
    Ok(ProbeBuffers {
        query: GpuBuffer::from_f32(device, &probe_operands(21, geometry.q_count()))?,
        key: GpuBuffer::from_f32(device, &probe_operands(22, geometry.kv_count()))?,
        value: GpuBuffer::from_f32(device, &probe_operands(23, geometry.kv_count()))?,
        query_mask: GpuBuffer::from_f32(device, &query_mask)?,
        key_mask: GpuBuffer::from_f32(device, &key_mask)?,
        dummy: GpuBuffer::from_f32(device, &[0.0_f32])?,
    })
}

fn probe_bindings<'a>(buffers: &'a ProbeBuffers, output: &'a GpuBuffer) -> Vec<&'a GpuBuffer> {
    vec![
        &buffers.query,
        &buffers.key,
        &buffers.value,
        &buffers.query_mask,
        &buffers.key_mask,
        &buffers.dummy,
        output,
        &buffers.dummy,
        &buffers.dummy,
        &buffers.dummy,
        &buffers.dummy,
    ]
}

fn probe_generic_forward(
    device: &VulkanDevice,
    kernels: &TransformerKernels,
    geometry: &ProbeGeometry,
) -> Result<Vec<f32>> {
    let buffers = probe_buffers(device, geometry)?;
    let output = GpuBuffer::from_f32(device, &vec![PROBE_SENTINEL; geometry.q_count()])?;
    let mut commands = vulkan::ComputeBatch::new(device)?;
    kernels.attention_forward.record_dispatch(
        &mut commands,
        &probe_bindings(&buffers, &output),
        bytemuck::bytes_of(&geometry.push()),
        geometry.generic_grid(),
    )?;
    commands.submit()?;
    output.read_f32(geometry.q_count())
}

fn probe_selected_forward(
    device: &VulkanDevice,
    kernels: &TransformerKernels,
    geometry: &ProbeGeometry,
    policy: AttentionForwardPolicy,
) -> Result<Vec<f32>> {
    let buffers = probe_buffers(device, geometry)?;
    let output = GpuBuffer::from_f32(device, &vec![PROBE_SENTINEL; geometry.q_count()])?;
    let mut commands = vulkan::ComputeBatch::new(device)?;
    record_text_attention_dispatch_with_policy(
        kernels,
        policy,
        &mut commands,
        &probe_bindings(&buffers, &output),
        &geometry.push(),
        geometry.generic_grid(),
    )?;
    commands.submit()?;
    output.read_f32(geometry.q_count())
}

fn probe_oracle_owned(kernels: &TransformerKernels, push: &AttentionPush) -> bool {
    #[cfg(target_os = "android")]
    {
        // Exact-oracle and specialized-kernel ownership is decided by the
        // existing capability gates. Record the contract owner even when this
        // lightweight probe kernel set has not installed the oracle modules;
        // in production the automatic selector never displaces these paths.
        let avx2_exact = kernels.android_avx2_oracle
            && android_avx2_exact_attention_supported(push);
        let avx2_short = kernels.android_avx2_oracle
            && android_avx2_short_attention_forward_supported(push);
        let phi = kernels.phi_policy.phi_attention_supported(push);
        avx2_exact || avx2_short || phi
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (kernels, push);
        false
    }
}

fn probe_cases() -> Vec<(&'static str, AttentionForwardPolicy, ProbeGeometry)> {
    let mut cases = Vec::new();
    let promoted = |seq: u32, suffix: &'static str| ProbeGeometry {
        label: suffix,
        ..ProbeGeometry::new(suffix, 1, seq, 9, 3, 64, 1, 9)
    };

    cases.push((
        "promoted_automatic",
        AttentionForwardPolicy::Automatic,
        promoted(36, "promoted-seq36-automatic"),
    ));

    for seq in [1u32, 2, 3, 8, 16, 31, 32, 35, 37, 63, 64, 65, 96, 128] {
        let label = match seq {
            1 => "neighbor-seq1-automatic",
            2 => "neighbor-seq2-automatic",
            3 => "neighbor-seq3-automatic",
            8 => "neighbor-seq8-automatic",
            16 => "neighbor-seq16-automatic",
            31 => "neighbor-seq31-automatic",
            32 => "neighbor-seq32-automatic",
            35 => "neighbor-seq35-automatic",
            37 => "neighbor-seq37-automatic",
            63 => "neighbor-seq63-automatic",
            64 => "neighbor-seq64-automatic",
            65 => "neighbor-seq65-automatic",
            96 => "neighbor-seq96-automatic",
            _ => "neighbor-seq128-automatic",
        };
        cases.push((
            "automatic_neighbor",
            AttentionForwardPolicy::Automatic,
            promoted(seq, label),
        ));
    }
    let rowpacked_probe_labels = [
        (1u32, "probe-seq1-rowpacked"),
        (2, "probe-seq2-rowpacked"),
        (3, "probe-seq3-rowpacked"),
        (8, "probe-seq8-rowpacked"),
        (16, "probe-seq16-rowpacked"),
        (31, "probe-seq31-rowpacked"),
        (32, "probe-seq32-rowpacked"),
        (35, "probe-seq35-rowpacked"),
        (36, "probe-seq36-rowpacked"),
        (37, "probe-seq37-rowpacked"),
        (63, "probe-seq63-rowpacked"),
        (64, "probe-seq64-rowpacked"),
        (65, "probe-seq65-rowpacked"),
        (96, "probe-seq96-rowpacked"),
        (128, "probe-seq128-rowpacked"),
    ];
    for (seq, label) in rowpacked_probe_labels {
        cases.push((
            "experimental_probe",
            AttentionForwardPolicy::ExperimentalRowPacked,
            promoted(seq, label),
        ));
    }
    cases.push((
        "generic_reference_control",
        AttentionForwardPolicy::GenericReference,
        promoted(36, "promoted-seq36-generic-reference"),
    ));

    // Batch size, causality and masks at the promoted geometry.
    let mut batch2 = promoted(36, "neighbor-batch2-seq36-automatic");
    batch2.batch = 2;
    batch2.label = "neighbor-batch2-seq36-automatic";
    cases.push((
        "automatic_neighbor",
        AttentionForwardPolicy::Automatic,
        batch2,
    ));
    let mut batch2_probe = batch2;
    batch2_probe.label = "probe-batch2-seq36-rowpacked";
    cases.push((
        "experimental_probe",
        AttentionForwardPolicy::ExperimentalRowPacked,
        batch2_probe,
    ));

    let mut noncausal = promoted(36, "neighbor-noncausal-seq36-automatic");
    noncausal.causal = 0;
    noncausal.label = "neighbor-noncausal-seq36-automatic";
    cases.push((
        "automatic_neighbor",
        AttentionForwardPolicy::Automatic,
        noncausal,
    ));
    let mut noncausal_probe = noncausal;
    noncausal_probe.label = "probe-noncausal-seq36-rowpacked";
    cases.push((
        "experimental_probe",
        AttentionForwardPolicy::ExperimentalRowPacked,
        noncausal_probe,
    ));

    let mut masked = promoted(36, "promoted-masked-seq36-automatic");
    masked.masked_key_stride = 5;
    masked.masked_query_stride = 7;
    masked.label = "promoted-masked-seq36-automatic";
    cases.push((
        "promoted_automatic",
        AttentionForwardPolicy::Automatic,
        masked,
    ));
    let mut masked_probe = masked;
    masked_probe.label = "probe-masked-seq36-rowpacked";
    cases.push((
        "experimental_probe",
        AttentionForwardPolicy::ExperimentalRowPacked,
        masked_probe,
    ));

    // Cached/incremental and cross-attention shapes keep the generic route.
    cases.push((
        "cached_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::cached("cached-decode-q1-kv36-automatic", 1, 1, 36, 9, 3, 64, 1, 9),
    ));
    cases.push((
        "cached_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::cached("cached-decode-q4-kv128-automatic", 1, 4, 128, 9, 3, 64, 1, 9),
    ));
    cases.push((
        "cached_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::cached("cross-attn-q4-k8-automatic", 1, 4, 8, 9, 3, 64, 1, 9),
    ));

    // Head-count and head-dimension combinations outside the measured geometry.
    cases.push((
        "automatic_neighbor",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-mha-8q8kv-d64-automatic", 1, 36, 8, 8, 64, 1, 9),
    ));
    cases.push((
        "automatic_neighbor",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-gqa-12q4kv-d64-automatic", 1, 36, 12, 4, 64, 1, 9),
    ));
    cases.push((
        "automatic_neighbor",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-gqa-9q3kv-d32-automatic", 1, 36, 9, 3, 32, 1, 9),
    ));
    cases.push((
        "automatic_neighbor",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-value-hidden-mismatch-automatic", 1, 36, 9, 3, 64, 1, 9)
            .with_value_hidden(576),
    ));
    cases.push((
        "automatic_neighbor",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-ndiv-heads-automatic", 1, 36, 12, 8, 64, 1, 9),
    ));

    // Arithmetic modes.
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-mode0-seq36-automatic", 1, 36, 9, 3, 64, 1, 0),
    ));
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::ExperimentalRowPacked,
        ProbeGeometry::new("probe-mode0-seq36-rowpacked", 1, 36, 9, 3, 64, 1, 0),
    ));
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-mode1-seq36-automatic", 1, 36, 9, 3, 64, 1, 1),
    ));
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::ExperimentalRowPacked,
        ProbeGeometry::new("probe-mode1-seq36-rowpacked", 1, 36, 9, 3, 64, 1, 1),
    ));
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-mode4-seq36-automatic", 1, 36, 9, 3, 64, 1, 4),
    ));
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("neighbor-mode2-seq36-automatic", 1, 36, 9, 3, 64, 1, 2),
    ));
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::ExperimentalRowPacked,
        ProbeGeometry::new("probe-mode2-seq36-rowpacked", 1, 36, 9, 3, 64, 1, 2),
    ));
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::ExperimentalRowPacked,
        ProbeGeometry::new("probe-mode4-seq36-rowpacked", 1, 36, 9, 3, 64, 1, 4),
    ));

    // Scale and existing exact-oracle / specialized-kernel ownership controls.
    let mut scaled = promoted(36, "neighbor-scale0p2-seq36-automatic");
    scaled = scaled.with_scale(0.2);
    scaled.label = "neighbor-scale0p2-seq36-automatic";
    cases.push((
        "arithmetic_control",
        AttentionForwardPolicy::Automatic,
        scaled,
    ));
    let mut scaled_probe = scaled;
    scaled_probe.label = "probe-scale0p2-seq36-rowpacked";
    cases.push((
        "experimental_probe",
        AttentionForwardPolicy::ExperimentalRowPacked,
        scaled_probe,
    ));
    cases.push((
        "oracle_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("oracle-android-exact-seq6-h2-d16-automatic", 1, 6, 2, 2, 16, 1, 9),
    ));
    cases.push((
        "oracle_control",
        AttentionForwardPolicy::Automatic,
        ProbeGeometry::new("oracle-android-attn-seq8-h4-d16-automatic", 1, 8, 4, 4, 16, 1, 9),
    ));

    cases
}

fn probe_compare(expected: &[f32], actual: &[f32]) -> (usize, f32, usize) {
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    let mut nonfinite = 0usize;
    for (&left, &right) in expected.iter().zip(actual) {
        if !left.is_finite() {
            nonfinite += 1;
        }
        if !right.is_finite() {
            nonfinite += 1;
        }
        if left.to_bits() != right.to_bits() {
            mismatches += 1;
        }
        let difference = (left - right).abs();
        if difference.is_finite() {
            max_abs = max_abs.max(difference);
        }
    }
    (mismatches, max_abs, nonfinite)
}

/// Run the complete data-driven selector/equivalence matrix on `device`.
#[allow(dead_code)]
pub fn attention_forward_probe_matrix(device: &VulkanDevice) -> Result<Value> {
    let kernels = TransformerKernels::new_with_attention_policy(device, AttentionForwardPolicy::Automatic)?;
    let kernel_available = kernels.rdna3_row_packed_attention.is_some();
    let mut cases = Vec::new();
    let mut exact_cases = 0usize;
    let mut total_cases = 0usize;
    let mut total_elements = 0usize;
    let mut total_mismatches = 0usize;
    for (kind, policy, geometry) in probe_cases() {
        total_cases += 1;
        let push = geometry.push();
        let decision = select_row_packed_attention_forward(policy, device, kernel_available, &push);
        let expected = probe_generic_forward(device, &kernels, &geometry)?;
        let before = attention_forward_dispatch_counts();
        let actual = probe_selected_forward(device, &kernels, &geometry, policy)?;
        let after = attention_forward_dispatch_counts();
        let generic_delta = after.generic.saturating_sub(before.generic);
        let row_packed_delta = after.row_packed.saturating_sub(before.row_packed);
        let short_delta = after.short.saturating_sub(before.short);
        let (actual_shader, dispatch_geometry) = if row_packed_delta > 0 {
            (
                "transformer_attention_forward_rowpacked64_cached_rdna3",
                geometry.packed_grid(),
            )
        } else if short_delta > 0 {
            (
                "transformer_attention_forward_short64_cached_rdna3",
                geometry.packed_grid(),
            )
        } else if generic_delta > 0 {
            ("transformer_attention_forward", geometry.generic_grid())
        } else {
            ("unobserved_dispatch_family", geometry.generic_grid())
        };
        let (bit_mismatches, max_abs, nonfinite) = probe_compare(&expected, &actual);
        let unwritten = actual
            .iter()
            .filter(|value| value.to_bits() == PROBE_SENTINEL.to_bits())
            .count();
        let (query_mask, _) = probe_masks(&geometry);
        let mut masked_query_rows = 0usize;
        let mut masked_rows_zero = true;
        if geometry.masked_query_stride != 0 {
            for batch in 0..geometry.batch {
                for query in 0..geometry.query_seq {
                    let mask_index = (batch * geometry.query_seq + query) as usize;
                    if query_mask[mask_index].to_bits() != 0.0f32.to_bits() {
                        continue;
                    }
                    masked_query_rows += 1;
                    let row_start = ((batch * geometry.query_seq + query)
                        * geometry.heads
                        * geometry.head_dim) as usize;
                    let row_end = row_start + (geometry.heads * geometry.head_dim) as usize;
                    if actual[row_start..row_end]
                        .iter()
                        .any(|value| value.to_bits() != 0.0f32.to_bits())
                    {
                        masked_rows_zero = false;
                    }
                }
            }
        }
        let exact = bit_mismatches == 0 && nonfinite == 0 && unwritten == 0;
        if exact {
            exact_cases += 1;
        }
        total_elements += actual.len();
        total_mismatches += bit_mismatches;
        let short_precedence = short_delta > 0 && decision.route == AttentionForwardRoute::RowPacked;
        let oracle_owned = probe_oracle_owned(&kernels, &push);
        cases.push(json!({
            "label": geometry.label,
            "kind": kind,
            "requested_route": policy.label(),
            "actual_selected_shader": actual_shader,
            "eligible": decision.eligible,
            "rejection_reason": decision.reason,
            "short_precedence": short_precedence,
            "oracle_owned": oracle_owned,
            "dispatch_geometry": dispatch_geometry,
            "workgroups": dispatch_geometry[0] as u64
                * dispatch_geometry[1] as u64
                * dispatch_geometry[2] as u64,
            "compared_tensors": ["attention_output"],
            "element_count": actual.len(),
            "bit_mismatch_count": bit_mismatches,
            "max_abs_difference": max_abs,
            "nonfinite_count": nonfinite,
            "unwritten_count": unwritten,
            "masked_query_rows": masked_query_rows,
            "masked_rows_zero": masked_rows_zero,
            "batch": geometry.batch,
            "query_seq": geometry.query_seq,
            "key_seq": geometry.key_seq,
            "heads": geometry.heads,
            "kv_heads": geometry.kv_heads,
            "head_dim": geometry.head_dim,
            "causal": geometry.causal,
            "arithmetic_mode": geometry.unfused_qk,
            "scale_bits": push.scale.to_bits(),
            "dispatch_deltas": {
                "generic": generic_delta,
                "rowPacked": row_packed_delta,
                "short": short_delta,
            },
            "exact": exact,
        }));
    }
    Ok(json!({
        "platform": if cfg!(target_os = "android") { "android" } else { "desktop" },
        "device": device.name(),
        "vendor_id": device.vendor_id(),
        "device_id": device.device_id(),
        "kernel_available": kernel_available,
        "cases": cases,
        "summary": {
            "exact_cases": exact_cases,
            "total_cases": total_cases,
            "elements": total_elements,
            "bit_mismatches": total_mismatches,
            "all_exact": exact_cases == total_cases && total_mismatches == 0,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn promoted_push() -> AttentionPush {
        ProbeGeometry::new("promoted", 1, 36, 9, 3, 64, 1, 9).push()
    }

    #[test]
    fn android_promotion_geometry_and_named_rejections() {
        let base = promoted_push();
        assert_eq!(base.query_hidden_size, 576);
        assert_eq!(base.value_hidden_size, 192);
        assert_eq!(base.scale.to_bits(), 0.125f32.to_bits());
        assert_eq!(rdna3_row_packed_attention_rejection(&base), None);
        assert_eq!(
            android_promoted_row_packed_attention_rejection(&base),
            None
        );

        let cases: Vec<(&'static str, AttentionPush)> = vec![
            ("android_batch_not_promoted", { let mut p = base; p.batch_size = 2; p }),
            ("android_sequence_not_promoted", { let mut p = base; p.query_seq_len = 35; p.key_value_seq_len = 35; p }),
            ("android_hidden_not_promoted", { let mut p = base; p.query_hidden_size = 512; p }),
            ("android_value_hidden_not_promoted", { let mut p = base; p.value_hidden_size = 576; p }),
            ("android_heads_not_promoted", { let mut p = base; p.num_heads = 8; p }),
            ("android_non_causal_not_promoted", { let mut p = base; p.causal = 0; p }),
            ("android_arithmetic_mode_not_promoted", { let mut p = base; p.unfused_qk = 0; p }),
            ("android_scale_not_promoted", { let mut p = base; p.scale = 0.2; p }),
        ];
        for (expected, push) in cases {
            let observed = android_promoted_row_packed_attention_rejection(&push);
            assert_eq!(observed, Some(expected), "unexpected reason for {expected}");
        }
    }
}
