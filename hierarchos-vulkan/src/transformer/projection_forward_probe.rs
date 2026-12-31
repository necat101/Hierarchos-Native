//! LXXXIV Phase 4 forward-projection selector and equivalence probe.
//!
//! Compiled for diagnostics builds only. The diagnostics Android native
//! exposes this through `diagnostic_projection_forward_matrix`; production
//! builds compile neither the op nor this module. Every case runs the
//! production route as the authoritative reference, then resolves the
//! requested typed projection policy through the same
//! `record_linear_projection_with_policy` boundary production uses, and
//! compares the complete intermediate output tensor bit for bit.

use super::*;
use serde_json::{json, Value};

const PROBE_SENTINEL: f32 = -98_765.432_1_f32;

#[derive(Clone, Copy)]
struct Fixture {
    kind: &'static str,
    label: &'static str,
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    narrow_output: bool,
    bias: bool,
    pattern: &'static str,
}

impl Fixture {
    const fn new(
        kind: &'static str,
        label: &'static str,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
        pattern: &'static str,
    ) -> Self {
        Self {
            kind,
            label,
            rows,
            input_dim,
            output_dim,
            narrow_output: false,
            bias: false,
            pattern,
        }
    }

    const fn narrow(mut self) -> Self {
        self.narrow_output = true;
        self
    }

    const fn biased(mut self) -> Self {
        self.bias = true;
        self
    }
}

fn probe_operands(pattern: &str, count: usize, salt: u32) -> Vec<f32> {
    let mut state = 0x9e37_79b9_u32 ^ salt.wrapping_mul(0x85eb_ca6b);
    let mut next = || {
        state = state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
    };
    match pattern {
        "zero" => vec![0.0_f32; count],
        "positive" => (0..count).map(|_| 0.125 + 0.5 * next().abs()).collect(),
        "negative" => (0..count).map(|_| -(0.125 + 0.5 * next().abs())).collect(),
        "cancel" => (0..count)
            .map(|index| {
                let base = match index % 4 {
                    0 => 1024.0,
                    1 => 0.5,
                    2 => -1024.0,
                    _ => 0.5,
                };
                base * (1.0 + 0.001 * next())
            })
            .collect(),
        _ => (0..count).map(|_| next()).collect(),
    }
}

fn probe_compare(expected: &[f32], actual: &[f32]) -> (usize, f32, usize, Option<usize>, Option<(usize, f32)>) {
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    let mut nonfinite = 0usize;
    let mut first_mismatch = None;
    let mut max_mismatch: Option<(usize, f32)> = None;
    for (index, (&left, &right)) in expected.iter().zip(actual).enumerate() {
        if !left.is_finite() || !right.is_finite() {
            nonfinite += 1;
        }
        if left.to_bits() != right.to_bits() {
            mismatches += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some(index);
            }
            let difference = (left - right).abs();
            if difference.is_finite() && difference >= max_mismatch.map(|(_, d)| d).unwrap_or(-1.0) {
                max_mismatch = Some((index, difference));
            }
        }
        let difference = (left - right).abs();
        if difference.is_finite() {
            max_abs = max_abs.max(difference);
        }
    }
    (mismatches, max_abs, nonfinite, first_mismatch, max_mismatch)
}

fn probe_cases() -> Vec<Fixture> {
    let mut cases = Vec::new();

    // Dominant authentic SmolLM2 forward projection geometries.
    cases.push(Fixture::new("dominant", "smollm2-kv-36x576x192", 36, 576, 192, "alternating"));
    cases.push(Fixture::new("dominant", "smollm2-o-36x576x576", 36, 576, 576, "alternating"));
    cases.push(Fixture::new("dominant", "smollm2-gate-up-36x576x1536", 36, 576, 1536, "alternating"));
    cases.push(Fixture::new("dominant", "smollm2-down-36x1536x576", 36, 1536, 576, "alternating"));
    cases.push(Fixture::new("fallback", "lora-b-36x4x576", 36, 4, 576, "alternating"));
    cases.push(Fixture::new("fallback", "lora-a-shape-36x576x4", 36, 576, 4, "alternating"));

    // Required row coverage at 64x64.
    for (rows, label) in [
        (1, "rows1"), (2, "rows2"), (3, "rows3"), (4, "rows4"), (8, "rows8"),
        (12, "rows12"), (16, "rows16"), (18, "rows18"), (32, "rows32"),
        (35, "rows35"), (36, "rows36"), (37, "rows37"), (64, "rows64"),
    ] {
        cases.push(Fixture::new("row_coverage", label, rows, 64, 64, "alternating"));
    }
    // Rows at and below the threshold with widths that leave the android_linear
    // oracle, so the row gate itself is exercised on both sides.
    for rows in [1usize, 2, 4] {
        let label = match rows {
            1 => "rows1-wide-k576-n576",
            2 => "rows2-wide-k576-n576",
            _ => "rows4-wide-k576-n576",
        };
        cases.push(Fixture::new("row_coverage", label, rows, 576, 576, "alternating"));
    }
    cases.push(Fixture::new("row_coverage", "rows8-wide-k576-n576", 8, 576, 576, "alternating"));
    cases.push(Fixture::new("row_coverage", "rows16-wide-k576-n576", 16, 576, 576, "alternating"));
    cases.push(Fixture::new("row_coverage", "rows18-k64-n192", 18, 64, 192, "alternating"));

    // Aligned and unaligned widths, nonmultiple output dimensions, partial tiles.
    for (rows, k, n, label) in [
        (36, 64, 16, "aligned-36x64x16"),
        (36, 64, 17, "unaligned-n17"),
        (36, 65, 17, "unaligned-k65-n17"),
        (36, 96, 33, "nonmultiple-k96-n33"),
        (36, 127, 48, "nonmultiple-k127-n48"),
        (36, 576, 35, "nonmultiple-n35"),
        (36, 64, 33, "partial-tile-n33"),
        (36, 64, 48, "partial-tile-n48"),
        (36, 64, 63, "partial-tile-n63"),
        (36, 64, 65, "partial-tile-n65"),
        (36, 64, 129, "partial-tile-n129"),
        (36, 256, 257, "partial-tile-k256-n257"),
        (35, 96, 37, "partial-tile-35x96x37"),
        (37, 96, 33, "partial-tile-37x96x33"),
        (64, 96, 65, "partial-tile-64x96x65"),
        (33, 65, 129, "partial-tile-33x65x129"),
        (36, 64, 15, "fallback-n15"),
        (36, 63, 64, "fallback-k63"),
        (7, 576, 576, "fallback-rows7"),
    ] {
        cases.push(Fixture::new("geometry", label, rows, k, n, "alternating"));
    }

    // Value patterns, including cancellation-heavy inputs.
    for pattern in ["zero", "positive", "negative", "cancel"] {
        let label = match pattern {
            "zero" => "pattern-zero-36x64x64",
            "positive" => "pattern-positive-36x64x64",
            "negative" => "pattern-negative-36x64x64",
            _ => "pattern-cancel-36x64x64",
        };
        cases.push(Fixture::new("pattern", label, 36, 64, 64, pattern));
    }
    cases.push(Fixture::new("pattern", "pattern-cancel-36x576x576", 36, 576, 576, "cancel"));

    // Bias and narrow-output paths keep their established production routes.
    cases.push(Fixture::new("bias", "bias-36x576x576", 36, 576, 576, "alternating").biased());
    cases.push(Fixture::new("bias", "bias-16x64x65", 16, 64, 65, "alternating").biased());
    cases.push(Fixture::new("narrow", "narrow-n8-36x576x8", 36, 576, 8, "alternating").narrow());
    cases.push(Fixture::new("narrow", "narrow-n8-16x64x8", 16, 64, 8, "alternating").narrow());

    // Exact-oracle geometries (android_linear owns rows<=16, k<=256, n<=320).
    cases.push(Fixture::new("exact_oracle", "oracle-4x64x64", 4, 64, 64, "alternating"));
    cases.push(Fixture::new("exact_oracle", "oracle-8x64x64", 8, 64, 64, "alternating"));
    cases.push(Fixture::new("exact_oracle", "oracle-16x64x64", 16, 64, 64, "alternating"));
    cases.push(Fixture::new("exact_oracle", "oracle-8x64x256", 8, 64, 256, "alternating"));

    cases
}

fn probe_dispatch(
    device: &VulkanDevice,
    kernels: &TransformerKernels,
    fixture: &Fixture,
    policy: ProjectionForwardPolicy,
) -> Result<(Vec<f32>, ProjectionForwardDispatchCounts, ProjectionForwardDispatchCounts)> {
    let input = GpuBuffer::from_f32(
        device,
        &probe_operands(fixture.pattern, fixture.rows * fixture.input_dim, 31),
    )?;
    let weight = GpuBuffer::from_f32(
        device,
        &probe_operands("alternating", fixture.output_dim * fixture.input_dim, 32),
    )?;
    let bias_values = probe_operands("alternating", fixture.output_dim, 33);
    let bias = fixture
        .bias
        .then(|| GpuBuffer::from_f32(device, &bias_values))
        .transpose()?;
    let output = GpuBuffer::from_f32(
        device,
        &vec![PROBE_SENTINEL; fixture.rows * fixture.output_dim],
    )?;
    let push = LinearPush {
        rows: fixture.rows as u32,
        input_dim: fixture.input_dim as u32,
        output_dim: fixture.output_dim as u32,
    };
    let before = projection_forward_dispatch_counts();
    let mut commands = vulkan::ComputeBatch::new(device)?;
    record_linear_projection_with_policy(
        &mut commands,
        kernels,
        &input,
        &weight,
        bias.as_ref(),
        &output,
        fixture.rows,
        fixture.input_dim,
        fixture.output_dim,
        fixture.narrow_output,
        false,
        policy,
    )?;
    commands.submit()?;
    let after = projection_forward_dispatch_counts();
    Ok((
        output.read_f32(fixture.rows * fixture.output_dim)?,
        before,
        after,
    ))
}

/// Run the complete projection selector and exactness matrix on `device`.
#[allow(dead_code)]
pub fn projection_forward_probe_matrix(device: &VulkanDevice) -> Result<Value> {
    let kernels =
        TransformerKernels::new_with_attention_policy(device, AttentionForwardPolicy::Automatic)?;
    let kernel_available = linear_forward_blocked32x32_kernel_ref(&kernels).is_some();
    #[cfg(target_os = "android")]
    let android_linear_oracle_installed = kernels.android_linear.is_some();
    #[cfg(not(target_os = "android"))]
    let android_linear_oracle_installed = false;
    let android_lane4 = reference_policy::android_lane4_selected(
        cfg!(target_os = "android"),
        kernels.android_avx2_oracle,
    );
    let mut cases = Vec::new();
    let mut total_cases = 0usize;
    let mut exact_cases = 0usize;
    let mut total_elements = 0usize;
    let mut total_mismatches = 0usize;
    let mut blocked_cases = 0usize;
    let mut blocked_exact_cases = 0usize;
    let mut blocked_mismatches = 0usize;
    let mut blocked_elements = 0usize;
    let mut blocked_pattern_cases = 0usize;
    let mut blocked_pattern_exact = 0usize;

    let mut run = |fixture: Fixture, policy: ProjectionForwardPolicy| -> Result<Value> {
        let (reference, _, _) = probe_dispatch(device, &kernels, &fixture, ProjectionForwardPolicy::Automatic)?;
        let (actual, before, after) = probe_dispatch(device, &kernels, &fixture, policy)?;
        let portable_delta = after.portable.saturating_sub(before.portable);
        let blocked_delta = after.blocked32x32.saturating_sub(before.blocked32x32);
        // Ownership is the actual installed-kernel condition used by
        // `record_linear_projection_with_policy`, not only the geometry
        // envelope: a device without the android_linear exact-oracle module
        // (android_vector_math false) has no oracle owner to displace.
        let exact_oracle_owned = cfg!(target_os = "android")
            && android_linear_oracle_installed
            && !fixture.bias
            && (!fixture.narrow_output || !android_lane4)
            && fixture.rows <= 16
            && fixture.input_dim <= 256
            && fixture.output_dim <= 320;
        let decision = select_linear_forward_route(
            policy,
            fixture.rows,
            fixture.input_dim,
            fixture.output_dim,
            fixture.bias,
            fixture.narrow_output,
            exact_oracle_owned,
            cfg!(target_os = "android"),
            kernel_available,
        );
        let actual_shader = if blocked_delta > 0 {
            "linear_forward_blocked32x32"
        } else if portable_delta > 0 {
            "linear_forward"
        } else {
            "delegated_production_route"
        };
        let dispatch_geometry = if blocked_delta > 0 {
            [
                fixture.output_dim.div_ceil(32) as u32,
                fixture.rows.div_ceil(32) as u32,
                1,
            ]
        } else {
            [
                fixture.output_dim.div_ceil(16) as u32,
                fixture.rows.div_ceil(16) as u32,
                1,
            ]
        };
        let (bit_mismatches, max_abs, nonfinite, first_mismatch, max_mismatch) =
            probe_compare(&reference, &actual);
        let unwritten = actual
            .iter()
            .filter(|value| value.to_bits() == PROBE_SENTINEL.to_bits())
            .count();
        let exact = bit_mismatches == 0 && nonfinite == 0 && unwritten == 0;
        total_cases += 1;
        total_elements += actual.len();
        total_mismatches += bit_mismatches;
        if exact {
            exact_cases += 1;
        }
        if blocked_delta > 0 {
            blocked_cases += 1;
            blocked_elements += actual.len();
            blocked_mismatches += bit_mismatches;
            if exact {
                blocked_exact_cases += 1;
            }
            if fixture.kind == "pattern" {
                blocked_pattern_cases += 1;
                if exact {
                    blocked_pattern_exact += 1;
                }
            }
        }
        let workgroups = dispatch_geometry[0] as u64
            * dispatch_geometry[1] as u64
            * dispatch_geometry[2] as u64;
        Ok(json!({
            "label": fixture.label,
            "kind": fixture.kind,
            "rows": fixture.rows,
            "input_dim": fixture.input_dim,
            "output_dim": fixture.output_dim,
            "narrow_output": fixture.narrow_output,
            "bias": fixture.bias,
            "pattern": fixture.pattern,
            "requested_policy": policy.label(),
            "eligible": decision.eligible,
            "rejection_reason": decision.reason,
            "selected_shader": actual_shader,
            "dispatch_geometry": dispatch_geometry,
            "workgroups": workgroups,
            "dispatch_deltas": {
                "portable": portable_delta,
                "blocked32x32": blocked_delta,
            },
            "element_count": actual.len(),
            "bit_mismatch_count": bit_mismatches,
            "max_abs_difference": max_abs,
            "nonfinite_count": nonfinite,
            "unwritten_count": unwritten,
            "first_mismatch_index": first_mismatch,
            "max_mismatch": max_mismatch.map(|(index, difference)| json!({
                "index": index,
                "abs_difference": difference,
            })),
            "exact": exact,
        }))
    };

    for fixture in probe_cases() {
        cases.push(run(fixture, ProjectionForwardPolicy::ExperimentalBlocked32x32)?);
    }
    // Explicit generic-reference control at the dominant geometry.
    cases.push(run(
        Fixture::new("control", "generic-reference-36x576x576", 36, 576, 576, "alternating"),
        ProjectionForwardPolicy::GenericReference,
    )?);

    Ok(json!({
        "platform": if cfg!(target_os = "android") { "android" } else { "desktop" },
        "device": device.name(),
        "vendor_id": device.vendor_id(),
        "device_id": device.device_id(),
        "android_vector_math": device.android_vector_math(),
        "kernel_available": kernel_available,
        "android_linear_oracle_installed": android_linear_oracle_installed,
        "android_lane4": android_lane4,
        "cases": cases,
        "summary": {
            "exact_cases": exact_cases,
            "total_cases": total_cases,
            "elements": total_elements,
            "bit_mismatches": total_mismatches,
            "blocked32x32_cases": blocked_cases,
            "blocked32x32_exact_cases": blocked_exact_cases,
            "blocked32x32_elements": blocked_elements,
            "blocked32x32_bit_mismatches": blocked_mismatches,
            "blocked32x32_pattern_cases": blocked_pattern_cases,
            "blocked32x32_pattern_exact_cases": blocked_pattern_exact,
            "all_exact": exact_cases == total_cases && total_mismatches == 0,
        },
    }))
}
