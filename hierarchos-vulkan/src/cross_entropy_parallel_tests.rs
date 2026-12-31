//! Cross-entropy parallel-module exactness controls.
//!
//! The workgroup-parallel cross-entropy module changes only how independent
//! work is distributed; the loss and complete gradient tensors must be
//! bit-identical to the sequential modules (`transformer_cross_entropy.spv`
//! and the materialized log-softmax modules `falcon_h1_cross_entropy*.spv`)
//! for every geometry and label pattern.  These tests run both routes on the
//! real host Vulkan device and compare every output word, including losses.
use crate::{vulkan, GpuBuffer, VulkanDevice};
use anyhow::{Context, Result};

fn shader(stem: &str) -> Result<Vec<u8>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("shaders")
        .join(format!("{stem}.spv"));
    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
}

struct Inputs {
    rows: usize,
    vocab: usize,
    logits: Vec<f32>,
    targets: Vec<u32>,
    weights: Vec<f32>,
}

impl Inputs {
    fn new(
        rows: usize,
        vocab: usize,
        logits: Vec<f32>,
        targets: Vec<u32>,
        weights: Vec<f32>,
    ) -> Self {
        assert_eq!(logits.len(), rows * vocab);
        assert_eq!(targets.len(), rows);
        assert_eq!(weights.len(), rows);
        Self {
            rows,
            vocab,
            logits,
            targets,
            weights,
        }
    }
}

fn run(kernel: &vulkan::ComputeKernel, device: &VulkanDevice, input: &Inputs) -> Result<(Vec<u32>, Vec<u32>)> {
    let logits = GpuBuffer::from_f32(device, &input.logits)?;
    let targets = GpuBuffer::from_u32(device, &input.targets)?;
    let weights = GpuBuffer::from_f32(device, &input.weights)?;
    let grad = GpuBuffer::zeros_f32(device, input.rows * input.vocab)?;
    let loss = GpuBuffer::zeros_f32(device, input.rows)?;
    let push = [input.rows as u32, input.vocab as u32];
    let mut commands = vulkan::ComputeBatch::new(device)?;
    kernel.record_dispatch(
        &mut commands,
        &[&logits, &targets, &weights, &grad, &loss],
        bytemuck::cast_slice(&push),
        [input.rows as u32, 1, 1],
    )?;
    commands.submit()?;
    Ok((
        grad.read_u32(input.rows * input.vocab)?,
        loss.read_u32(input.rows)?,
    ))
}

fn compare_exact(
    device: &VulkanDevice,
    sequential: &str,
    parallel: &str,
    input: &Inputs,
    label: &str,
) -> Result<()> {
    let seq_kernel = vulkan::ComputeKernel::new(device, &shader(sequential)?, 5, 8)?;
    let par_kernel = vulkan::ComputeKernel::new(device, &shader(parallel)?, 5, 8)?;
    let (seq_grad, seq_loss) = run(&seq_kernel, device, input)?;
    let (par_grad, par_loss) = run(&par_kernel, device, input)?;
    let grad_mismatches: Vec<usize> = seq_grad
        .iter()
        .zip(&par_grad)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(index, _)| index)
        .take(8)
        .collect();
    assert!(
        grad_mismatches.is_empty() && seq_grad.len() == par_grad.len(),
        "{label} ({sequential} vs {parallel}): gradient bit mismatch at {grad_mismatches:?}; \
         first actual={:?} expected={:?}",
        grad_mismatches.first().map(|&i| (par_grad[i], seq_grad[i])),
        grad_mismatches.first().map(|&i| (seq_grad[i], par_grad[i]))
    );
    let loss_mismatches: Vec<(usize, u32, u32)> = seq_loss
        .iter()
        .zip(&par_loss)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(index, (&a, &b))| (index, a, b))
        .collect();
    assert!(
        loss_mismatches.is_empty(),
        "{label} ({sequential} vs {parallel}): loss bit mismatch {loss_mismatches:?}"
    );
    Ok(())
}

fn lcg_values(state: &mut u64, count: usize, low: f32, high: f32) -> Vec<f32> {
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let unit = ((*state >> 33) as f32) / ((1u64 << 31) as f32);
        values.push(low + (high - low) * unit);
    }
    values
}

fn mixed_case(rows: usize, vocab: usize, seed: u64) -> Inputs {
    let mut state = seed;
    let logits = lcg_values(&mut state, rows * vocab, -12.0, 12.0);
    // Padded/ignored and out-of-range supervision mixed with valid rows.
    let mut targets = Vec::with_capacity(rows);
    let mut weights = Vec::with_capacity(rows);
    for row in 0..rows {
        match row % 4 {
            0 => targets.push((row * 37 + 1) as u32 % vocab as u32),
            1 => targets.push(0xffff_ffff),
            2 => targets.push(vocab as u32 + 3),
            _ => targets.push((vocab - 1) as u32),
        }
        weights.push(if row % 3 == 1 { 0.0 } else { 0.5 + row as f32 * 0.25 });
    }
    // Guarantee at least one valid row when the row count permits it.
    if rows > 0 {
        targets[0] = 0;
        weights[0] = 1.0;
    }
    Inputs::new(rows, vocab, logits, targets, weights)
}

#[test]
fn parallel_cross_entropy_geometry_gate_is_conservative() {
    assert!(crate::VulkanTransformerConfig::android_parallel_cross_entropy(36, 49152));
    assert!(crate::VulkanTransformerConfig::android_parallel_cross_entropy(64, 1024));
    assert!(!crate::VulkanTransformerConfig::android_parallel_cross_entropy(16, 320));
    assert!(!crate::VulkanTransformerConfig::android_parallel_cross_entropy(1, 65535));
    assert!(crate::VulkanTransformerConfig::android_parallel_cross_entropy(1, 65536));
}

#[test]
fn parallel_generic_cross_entropy_matches_sequential_bitwise() -> Result<()> {
    let Ok(device) = VulkanDevice::new() else {
        return Ok(());
    };
    let seq = "transformer_cross_entropy";
    let par = "transformer_cross_entropy_parallel";

    for (rows, vocab, seed) in [(1, 1, 1), (3, 17, 2), (2, 64, 3), (5, 65, 4), (2, 1000, 5)] {
        compare_exact(&device, seq, par, &mixed_case(rows, vocab, seed), "generic mixed")?;
    }
    // Extreme finite logits, repeated maxima and signed-zero ties.
    let vocab = 128usize;
    let mut logits = Vec::new();
    for v in 0..vocab {
        logits.push(match v % 6 {
            0 => 1.0e30,
            1 => -1.0e30,
            2 => 80.0,
            3 => -80.0,
            4 => if v % 12 == 4 { 0.0 } else { -0.0 },
            _ => (v as f32 - 60.0) * 0.5,
        });
    }
    let input = Inputs::new(
        2,
        vocab,
        logits.repeat(2),
        vec![0, 5],
        vec![1.0, 2.5],
    );
    compare_exact(&device, seq, par, &input, "generic extreme")?;

    // Repeated maxima at scattered indices.
    let mut logits = vec![0.25f32; 300];
    for index in [0usize, 7, 63, 64, 65, 128, 299] {
        logits[index] = 9.5;
    }
    let input = Inputs::new(1, 300, logits.clone(), vec![64], vec![1.0]);
    compare_exact(&device, seq, par, &input, "generic repeated maxima")?;
    let input = Inputs::new(3, 300, logits.repeat(3), vec![0, 299, 7], vec![1.0, 0.5, 2.0]);
    compare_exact(&device, seq, par, &input, "generic repeated maxima rows")?;

    // All rows ignored: the zero-weight-sum branch must match exactly.
    let input = Inputs::new(
        2,
        40,
        vec![0.5; 80],
        vec![0xffff_ffff, 99],
        vec![1.0, 1.0],
    );
    compare_exact(&device, seq, par, &input, "generic all invalid")?;
    Ok(())
}

#[test]
fn parallel_materialized_cross_entropy_matches_sequential_bitwise() -> Result<()> {
    let Ok(device) = VulkanDevice::new() else {
        return Ok(());
    };
    let lanes8 = ("falcon_h1_cross_entropy", "falcon_h1_cross_entropy_parallel");
    let lanes16 = (
        "falcon_h1_cross_entropy_lanes16",
        "falcon_h1_cross_entropy_parallel_lanes16",
    );

    for (rows, vocab, seed) in [(1, 1, 11), (3, 8, 12), (3, 17, 13), (2, 64, 14), (5, 65, 15), (2, 1000, 16)] {
        let input = mixed_case(rows, vocab, seed);
        compare_exact(&device, lanes8.0, lanes8.1, &input, "materialized mixed")?;
        compare_exact(&device, lanes16.0, lanes16.1, &input, "materialized lanes16 mixed")?;
    }

    // Authentic SmolLM2 geometry (batch 1, sequence 36, vocab 49152) with
    // single and multiple supervised positions.
    let mut state = 0x5eed_5eedu64;
    let rows = 36usize;
    let vocab = 49152usize;
    let logits = lcg_values(&mut state, rows * vocab, -9.0, 9.0);
    let targets: Vec<u32> = (0..rows).map(|r| ((r * 977 + 13) % vocab) as u32).collect();
    let weights: Vec<f32> = (0..rows).map(|r| if r == rows - 1 { 0.0 } else { 1.0 }).collect();
    let input = Inputs::new(rows, vocab, logits, targets, weights);
    compare_exact(&device, lanes8.0, lanes8.1, &input, "materialized smol geometry")?;
    compare_exact(&device, lanes16.0, lanes16.1, &input, "materialized smol geometry lanes16")?;

    // Single supervised position, padded/ignored rows in the same batch.
    let mut state = 0xabcdef12345u64;
    let rows = 5usize;
    let vocab = 4099usize;
    let logits = lcg_values(&mut state, rows * vocab, -20.0, 20.0);
    let input = Inputs::new(
        rows,
        vocab,
        logits,
        vec![4098, 0xffff_ffff, 4099, 17, 0],
        vec![1.0, 1.0, 0.75, 0.0, 0.25],
    );
    compare_exact(&device, lanes8.0, lanes8.1, &input, "materialized single supervised")?;
    compare_exact(&device, lanes16.0, lanes16.1, &input, "materialized single supervised lanes16")?;

    // Extreme finite logits and signed-zero maxima.
    let vocab = 130usize;
    let mut logits = Vec::new();
    for v in 0..vocab {
        logits.push(match v % 7 {
            0 => f32::MAX / 4.0,
            1 => -f32::MAX / 4.0,
            2 => 88.0,
            3 => -88.0,
            4 => 0.0,
            5 => -0.0,
            _ => (v as f32 - 33.0) * 0.125,
        });
    }
    for target in [0u32, 1, 2, 3, 4, 129] {
        let input = Inputs::new(
            2,
            vocab,
            logits.repeat(2),
            vec![target, 5],
            vec![1.0, 1.5],
        );
        compare_exact(&device, lanes8.0, lanes8.1, &input, "materialized extreme")?;
        compare_exact(&device, lanes16.0, lanes16.1, &input, "materialized extreme lanes16")?;
    }

    // Repeated maxima and signed zeros with several row weights.
    let mut logits = vec![0.125f32; 2048];
    for index in [0usize, 8, 15, 16, 63, 64, 1000, 2047] {
        logits[index] = 6.0;
    }
    let input = Inputs::new(
        4,
        2048,
        logits.repeat(4),
        vec![0, 2047, 63, 1],
        vec![1.0, 0.5, 2.0, 0.25],
    );
    compare_exact(&device, lanes8.0, lanes8.1, &input, "materialized repeated maxima")?;
    compare_exact(&device, lanes16.0, lanes16.1, &input, "materialized repeated maxima lanes16")?;

    // All rows ignored: zero-weight-sum branch.
    let input = Inputs::new(
        2,
        32,
        vec![0.25; 64],
        vec![0xffff_ffff, 0xffff_ffff],
        vec![1.0, 1.0],
    );
    compare_exact(&device, lanes8.0, lanes8.1, &input, "materialized all ignored")?;
    compare_exact(&device, lanes16.0, lanes16.1, &input, "materialized all ignored lanes16")?;
    Ok(())
}
