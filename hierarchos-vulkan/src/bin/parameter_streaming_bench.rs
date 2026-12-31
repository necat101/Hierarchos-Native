//! Observation-only warm inference/PEFT benchmark for frozen-base streaming.
use anyhow::{bail, Result};
use hierarchos_vulkan::{
    AdamWHyperParams, VulkanDevice, VulkanTransformer, VulkanTransformerConfig,
    VulkanTransformerLoraConfig,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

#[derive(Deserialize)]
struct Fixture {
    batch_size: usize,
    seq_len: usize,
    input_ids: Vec<u32>,
    attention_mask: Vec<f32>,
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(run)?
        .join()
        .map_err(|_| anyhow::anyhow!("streaming benchmark worker panicked"))?
}

fn run() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if !matches!(args.len(), 5 | 6) {
        bail!("expected MODEL FIXTURE WARMUP ITERATIONS inference|peft|train [resident|streaming]");
    }
    let model = PathBuf::from(&args[0]);
    let fixture: Fixture = serde_json::from_slice(&fs::read(PathBuf::from(&args[1]))?)?;
    let warmup: usize = args[2].to_string_lossy().parse()?;
    let iterations: usize = args[3].to_string_lossy().parse()?;
    let mode = args[4].to_string_lossy();
    let residency = args
        .get(5)
        .map(|value| value.to_string_lossy())
        .unwrap_or_else(|| "streaming".into());
    if !matches!(&*residency, "resident" | "streaming") {
        bail!("residency must be resident or streaming");
    }
    if warmup == 0 || iterations < 2 || !matches!(&*mode, "inference" | "peft" | "train") {
        bail!("positive warmup, >=2 iterations and inference|peft|train required");
    }
    let inference_only = std::env::var_os("HIERARCHOS_STREAMING_BENCH_INFERENCE_ONLY").is_some();
    let device = VulkanDevice::new()?;
    let device = if inference_only {
        device.into_forward_only()
    } else {
        device
    };
    let config = VulkanTransformerConfig::from_hf_config(model.join("config.json"))?;
    let started = Instant::now();
    let mut graph = if residency == "resident" {
        VulkanTransformer::from_hf_package_with_config(
            device.clone(),
            &model,
            config,
            fixture.batch_size,
            fixture.seq_len,
        )?
    } else {
        VulkanTransformer::from_hf_package_with_streamed_parameters(
            device.clone(),
            &model,
            config,
            fixture.batch_size,
            fixture.seq_len,
        )?
    };
    let streamed_linears = graph.streamed_linear_count();
    if (residency == "resident" && streamed_linears != 0)
        || (residency == "streaming" && streamed_linears == 0)
    {
        bail!("requested residency did not match the constructed graph");
    }
    if mode != "inference" {
        let config =
            VulkanTransformerLoraConfig::causal_lm(2, 4, vec!["all-linear".into()], false)?;
        graph.enable_lora(config, 187)?;
    }
    let construction_ms = started.elapsed().as_secs_f64() * 1000.0;
    let mut targets = fixture.input_ids.clone();
    targets.rotate_left(1);
    let hyper = AdamWHyperParams {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let mut digest = Sha256::new();
    let mut expected = None::<Vec<u32>>;
    let mut observe = |graph: &mut VulkanTransformer| -> Result<()> {
        if mode == "train" {
            let metrics = graph.train_step(
                &fixture.input_ids,
                &targets,
                &fixture.attention_mask,
                &fixture.attention_mask,
                hyper,
            )?;
            digest.update(metrics.loss.to_bits().to_le_bytes());
        } else {
            let logits = graph.forward_logits(&fixture.input_ids, &fixture.attention_mask)?;
            let bits = logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            if let Some(expected) = expected.as_ref() {
                if expected != &bits {
                    bail!("repeated forward changed a logit bit");
                }
            } else {
                expected = Some(bits);
            }
            for value in logits {
                digest.update(value.to_bits().to_le_bytes());
            }
        }
        Ok(())
    };
    for _ in 0..warmup {
        observe(&mut graph)?;
    }
    let before_io = graph.streamed_linear_package_io()?;
    let before_submissions = device.submission_count();
    let before_memory = device.memory_stats()?;
    let before_arena = device.submission_arena_stats()?;
    let mut samples = Vec::new();
    for _ in 0..iterations {
        let started = Instant::now();
        observe(&mut graph)?;
        samples.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    drop(observe);
    let after_io = graph.streamed_linear_package_io()?;
    let after_memory = device.memory_stats()?;
    let after_arena = device.submission_arena_stats()?;
    let submissions = device.submission_count() - before_submissions;
    let final_logits = graph.forward_logits(&fixture.input_ids, &fixture.attention_mask)?;
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    let compact_output = std::env::var_os("HIERARCHOS_STREAMING_BENCH_COMPACT").is_some();
    let mut report = serde_json::json!({
            "device": device.name(), "mode": mode, "residency": residency,
            "inference_only": inference_only,
            "vendor_id": device.vendor_id(), "device_id": device.device_id(),
            "streamed_linears": streamed_linears,
            "source_first_parameters": graph.parameters_streamed_during_loading(),
            "construction_ms": construction_ms,
            "warmup": warmup, "iterations": iterations, "samples_ms": samples,
            "median_ms": sorted[sorted.len()/2], "sequence_sha256": format!("{:x}", digest.finalize()),
            "logits_bits_length": final_logits.len(),
            "submissions": submissions,
            "memory_before": {"bytes": before_memory.live_buffer_bytes, "buffers": before_memory.live_buffer_count,
                "peak": before_memory.peak_live_buffer_bytes, "largest": before_memory.largest_buffer_bytes,
                "logical": before_memory.logical_live_buffer_bytes,
                "peak_logical": before_memory.peak_logical_live_buffer_bytes,
                "committed": before_memory.committed_allocation_bytes,
                "peak_committed": before_memory.peak_committed_allocation_bytes,
                "pool": before_memory.reusable_pool_bytes,
                "in_flight": before_memory.in_flight_bytes,
                "pending_retirement": before_memory.pending_retirement_bytes,
                "completed_unreaped": before_memory.completed_unreaped_bytes,
                "reserved_capacity": before_memory.reserved_capacity_bytes,
                "dedicated": before_memory.dedicated_allocation_bytes,
                "scratch_slab": before_memory.scratch_slab_capacity_bytes},
            "memory_after": {"bytes": after_memory.live_buffer_bytes, "buffers": after_memory.live_buffer_count,
                "peak": after_memory.peak_live_buffer_bytes, "largest": after_memory.largest_buffer_bytes,
                "logical": after_memory.logical_live_buffer_bytes,
                "peak_logical": after_memory.peak_logical_live_buffer_bytes,
                "committed": after_memory.committed_allocation_bytes,
                "peak_committed": after_memory.peak_committed_allocation_bytes,
                "pool": after_memory.reusable_pool_bytes,
                "in_flight": after_memory.in_flight_bytes,
                "pending_retirement": after_memory.pending_retirement_bytes,
                "completed_unreaped": after_memory.completed_unreaped_bytes,
                "reserved_capacity": after_memory.reserved_capacity_bytes,
                "dedicated": after_memory.dedicated_allocation_bytes,
                "scratch_slab": after_memory.scratch_slab_capacity_bytes},
            "arena_before": {"scratch_leases": before_arena.scratch_lease_allocated,
                "scratch_reused": before_arena.scratch_lease_reused, "commands": before_arena.command_buffer_allocated},
            "arena_after": {"scratch_leases": after_arena.scratch_lease_allocated,
                "scratch_reused": after_arena.scratch_lease_reused, "commands": after_arena.command_buffer_allocated},
            "io_before": before_io, "io_after": after_io,
    });
    if compact_output {
        let mut bits_hasher = Sha256::new();
        for value in &final_logits {
            bits_hasher.update(value.to_bits().to_le_bytes());
        }
        report["logits_bits_sha256"] = serde_json::json!(format!("{:x}", bits_hasher.finalize()));
        report["logits_omitted_for_compact_output"] = serde_json::json!(true);
    } else {
        report["logits_bits"] = serde_json::json!(final_logits.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
        report["logits"] = serde_json::json!(final_logits);
    }
    println!("{}", report);
    Ok(())
}
