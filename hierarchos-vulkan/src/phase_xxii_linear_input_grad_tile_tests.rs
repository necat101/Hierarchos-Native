//! Phase XXII — FP32 `linear_input_grad` output-tiling experiment (test builds
//! only).
//!
//! The candidate is a 32 x 32 output tile: four output elements per thread, with
//! each element reducing the vocabulary dimension in strictly ascending order
//! through the same single `fma` the production kernel uses. It is promoted for
//! 32-aligned shapes and keeps the original 16 x 16 kernel as its fallback. The
//! experiment copy of the artifact remains under
//! `validation/phase_xxii_linear_input_grad_tile_20261128/`; the production copy
//! is `shaders/linear_input_grad_output_tile32.spv`.
//!
//! The parity test dispatches the shipped kernel and the candidate on identical
//! operands and compares every output word bitwise. It covers the measured
//! 128 x 1024 x 1024 projection together with a 1024 -> 256 projection,
//! non-multiple-of-32 boundaries, a single row/column and a degenerate
//! 1 x 1 x 1 shape. Every element must be written, finite and exactly equal.

use super::*;
use crate::vulkan::{self, GpuBuffer, VulkanDevice};

/// The production FP32 input-gradient artifact.
const PHASE_XXII_CONTROL: &[u8] = include_bytes!("../shaders/linear_input_grad.spv");
/// The promoted candidate.
const PHASE_XXII_CANDIDATE: &[u8] = include_bytes!("../shaders/linear_input_grad_output_tile32.spv");
const PHASE_XXII_SENTINEL: f32 = -98_765.432_1_f32;

fn phase_xxii_operands(salt: u32, count: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_u32 ^ salt.wrapping_mul(0x85eb_ca6b);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f32 / 16_777_216.0;
            unit * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn phase_xxii_linear_input_grad_output_tile_parity() -> Result<()> {
    let device = VulkanDevice::new()?;
    let control = vulkan::ComputeKernel::new(&device, PHASE_XXII_CONTROL, 3, 12)?;
    let candidate = vulkan::ComputeKernel::new(&device, PHASE_XXII_CANDIDATE, 3, 12)?;

    let shapes = [
        ("measured-128x1024x1024", 128usize, 1024usize, 1024usize),
        ("head-1024x1024x256", 128, 1024, 256),
        ("square-64x128x128", 64, 128, 128),
        ("smollm-rows36-k1536", 36, 576, 1536),
        ("smollm-rows36-k192", 36, 576, 192),
        ("rows40-tail", 40, 576, 576),
        ("boundary-33x37x45", 33, 37, 45),
        ("narrow-5x96x160", 5, 96, 160),
        ("degenerate-1x1x1", 1, 1, 1),
    ];

    for (label, rows, input_dim, output_dim) in shapes {
        let grad_output = GpuBuffer::from_f32(
            &device,
            &phase_xxii_operands(0x21, rows * output_dim),
        )?;
        let weight =
            GpuBuffer::from_f32(&device, &phase_xxii_operands(0x22, output_dim * input_dim))?;
        let control_out =
            GpuBuffer::from_f32(&device, &vec![PHASE_XXII_SENTINEL; rows * input_dim])?;
        let candidate_out =
            GpuBuffer::from_f32(&device, &vec![PHASE_XXII_SENTINEL; rows * input_dim])?;
        let push = LinearPush {
            rows: rows as u32,
            input_dim: input_dim as u32,
            output_dim: output_dim as u32,
        };

        let mut commands = vulkan::ComputeBatch::new(&device)?;
        control.record_dispatch(
            &mut commands,
            &[&grad_output, &weight, &control_out],
            bytemuck::bytes_of(&push),
            [
                div_ceil_u32(input_dim, 16),
                div_ceil_u32(rows, 16),
                1,
            ],
        )?;
        candidate.record_dispatch(
            &mut commands,
            &[&grad_output, &weight, &candidate_out],
            bytemuck::bytes_of(&push),
            [
                div_ceil_u32(input_dim, 32),
                div_ceil_u32(rows, 32),
                1,
            ],
        )?;
        commands.submit()?;

        let len = rows * input_dim;
        let values = GpuBuffer::read_many_f32(&[(&control_out, len), (&candidate_out, len)])?;
        let expected = &values[0];
        let actual = &values[1];
        let mut bitwise = 0usize;
        let mut first = None;
        let mut sentinel = 0usize;
        let mut non_finite = 0usize;
        for (index, (&expected_value, &actual_value)) in expected.iter().zip(actual).enumerate() {
            if !expected_value.is_finite() || !actual_value.is_finite() {
                non_finite += 1;
            }
            if actual_value.to_bits() == PHASE_XXII_SENTINEL.to_bits() {
                sentinel += 1;
            }
            if expected_value.to_bits() == actual_value.to_bits() {
                bitwise += 1;
            } else if first.is_none() {
                first = Some((index, expected_value.to_bits(), actual_value.to_bits()));
            }
        }
        eprintln!(
            "[phase-xxii-parity] case={label} rows={rows} input_dim={input_dim} \
             output_dim={output_dim} elements={len} bitwise={bitwise} sentinel={sentinel} \
             non_finite={non_finite} first_divergence={first:?} verdict={}",
            if bitwise == len && sentinel == 0 && non_finite == 0 {
                "PASS"
            } else {
                "FAIL"
            }
        );
        assert_eq!(bitwise, len, "{label}: output words are not bitwise equal");
        assert_eq!(sentinel, 0, "{label}: the candidate left outputs unwritten");
        assert_eq!(non_finite, 0, "{label}: non-finite output");
    }
    Ok(())
}

#[test]
fn phase_xxii_linear_input_grad_output_tile_selector() -> Result<()> {
    use LinearInputGradArithmeticPolicy as Arithmetic;
    use LinearInputGradKernelIdentity as Identity;
    use LinearInputGradKernelOwner as Owner;
    use LinearInputGradRoute as Route;

    // LXXXI: the row count no longer needs to be a multiple of 32 because the
    // promoted kernel bounds-checks every row lane; the projection dimensions
    // stay 32-aligned.
    assert!(Owner::tile32_geometry_qualified(128, 1024, 1024));
    assert!(Owner::tile32_geometry_qualified(128, 1024, 256));
    assert!(Owner::tile32_geometry_qualified(36, 576, 1536));
    assert!(Owner::tile32_geometry_qualified(36, 576, 192));
    assert!(Owner::tile32_geometry_qualified(40, 576, 576));
    assert!(!Owner::tile32_geometry_qualified(36, 576, 100));
    assert!(!Owner::tile32_geometry_qualified(33, 37, 45));
    assert!(!Owner::tile32_geometry_qualified(0, 1024, 1024));
    // The compatibility helpers delegate to the owner's qualified geometry.
    assert!(Owner::tile32_geometry_qualified(36, 576, 1536));
    assert!(!Owner::tile32_geometry_qualified(33, 37, 45));

    // Ordinary eligible geometry selects tile32; unsupported geometry and a
    // missing optimized kernel select the tile16 fallback.
    let generic = Owner::generic();
    assert_eq!(generic.installed(), Identity::GenericTile16);
    assert_eq!(generic.arithmetic(), Arithmetic::SerialFma);
    assert!(!generic.exact_oracle_required());
    assert!(generic.tile32_available());
    assert_eq!(generic.select_route(33, 37, 45), Route::Tile16);
    assert_eq!(generic.select_route(0, 1024, 1024), Route::Tile16);
    assert_eq!(Owner::generic().without_tile32().select_route(36, 576, 1536), Route::Tile16);
    assert!(!Owner::generic().without_tile32().tile32_available());
    // With no opt-out requested, the promoted kernel is the default on the
    // qualified partition; the original kernel remains the fallback elsewhere.
    if std::env::var_os(HIERARCHOS_LINEAR_INPUT_GRAD_OUTPUT_TILE_ENV).is_none() {
        assert_eq!(generic.select_route(128, 1024, 1024), Route::Tile32);
        assert_eq!(generic.select_route(36, 576, 1536), Route::Tile32);
        assert_eq!(generic.select_route(36, 576, 192), Route::Tile32);
        assert_eq!(generic.select_route(36, 64, 320), Route::Tile32);
        assert_eq!(generic.select_route(36, 576, 1536), Route::Tile32);
        assert_eq!(generic.select_route(33, 37, 45), Route::Tile16);
    }

    // The Android bounded projected-geometry exact oracle (rows <= 16,
    // vocab <= 320) installs `android_linear_input_grad.spv`; the owner
    // derives its arithmetic policy and exact-oracle requirement from the
    // installed identity and rejects tile32 for every geometry, including
    // the rows 12/16 wide profiles that failed LXXXI first-attempt frozen
    // qualification and the rows 36 SmolLM2 shapes.
    let oracle = Owner::android_exact_oracle();
    assert_eq!(oracle.installed(), Identity::AndroidExactOracle);
    assert_eq!(oracle.arithmetic(), Arithmetic::AndroidAtenAvx2Oracle);
    assert!(oracle.exact_oracle_required());
    assert_eq!(oracle.select_route(12, 64, 320), Route::Tile16);
    assert_eq!(oracle.select_route(16, 64, 256), Route::Tile16);
    assert_eq!(oracle.select_route(36, 576, 1536), Route::Tile16);
    assert_eq!(oracle.select_route(128, 1024, 1024), Route::Tile16);
    // The exact-oracle installation mechanism derives the requirement from
    // the identity; an identity that requires the oracle cannot carry the
    // generic serial-FMA policy.
    assert!(Identity::AndroidExactOracle.requires_exact_oracle());
    assert!(!Identity::GenericTile16.requires_exact_oracle());
    assert!(!Identity::OutputTile32.requires_exact_oracle());
    assert_eq!(
        Identity::AndroidExactOracle.arithmetic_policy(),
        Arithmetic::AndroidAtenAvx2Oracle
    );

    // Route reporting and dispatch use the same route value; the label is a
    // pure function of the selected route.
    assert_eq!(Route::Tile16.label(), "linear_input_grad_tile16");
    assert_eq!(Route::Tile32.label(), "linear_input_grad_tile32");
    for (owner, rows, input_dim, output_dim) in [
        (generic, 36, 576, 1536),
        (generic, 33, 37, 45),
        (Owner::generic().without_tile32(), 36, 576, 1536),
        (oracle, 12, 64, 320),
        (oracle, 36, 576, 1536),
    ] {
        let route = owner.select_route(rows, input_dim, output_dim);
        let tile32_dispatched = route == Route::Tile32;
        assert_eq!(tile32_dispatched, route.label() == "linear_input_grad_tile32");
        if owner.exact_oracle_required() {
            assert!(!tile32_dispatched);
        }
    }

    // The checks-only diagnostic override cannot bypass the exact-oracle
    // requirement, and it still selects the documented route elsewhere.
    #[cfg(feature = "diagnostics")]
    {
        let _serial = selector_override_lock();
        set_linear_input_grad_tile_diagnostic_override(Some(true));
        assert_eq!(oracle.select_route(12, 64, 320), Route::Tile16);
        assert_eq!(oracle.select_route(36, 576, 1536), Route::Tile16);
        assert_eq!(Owner::generic().select_route(33, 37, 45), Route::Tile16);
        assert_eq!(Owner::generic().select_route(36, 576, 1536), Route::Tile32);
        assert_eq!(
            Owner::generic().without_tile32().select_route(36, 576, 1536),
            Route::Tile16
        );
        set_linear_input_grad_tile_diagnostic_override(Some(false));
        assert_eq!(Owner::generic().select_route(36, 576, 1536), Route::Tile16);
        set_linear_input_grad_tile_diagnostic_override(None);
    }
    Ok(())
}

#[cfg(feature = "diagnostics")]
fn selector_override_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}
