//! Diagnostic-only one-step image training probe.
//!
//! Runs the shared image-text adapter once through `debug_train_stages` on a
//! fresh package and returns the retained parameter gradients and post-step
//! state. Used by the C57 U1-U4 joint-image isolation matrix; it is not part
//! of qualification routes.
use super::*;
use hierarchos_vulkan::{CpuAdamWHyperParams, VulkanImageText};

fn floats(q: &Value, key: &str) -> Result<Vec<f32>> {
    let values: Vec<f32> = serde_json::from_value(q[key].clone())?;
    ensure!(values.iter().all(|x| x.is_finite()), "{key} must be finite");
    Ok(values)
}

fn unsigned(q: &Value, key: &str) -> Result<Vec<u32>> {
    Ok(serde_json::from_value(q[key].clone())?)
}

pub(super) fn execute(q: &Value, device: &VulkanDevice, dir: &Path) -> Result<Value> {
    let batch = bounded(q, "batch", 8)?;
    let seq = bounded(q, "seq", 32)?;
    let image_count = bounded(q, "image_count", 8)?;
    ensure!(q["steps"].as_u64() == Some(1), "image_probe requires one step");
    let ids = unsigned(q, "input_ids")?;
    let mask = floats(q, "attention_mask")?;
    let decoder_ids: Option<Vec<u32>> = match q.get("decoder_input_ids") {
        None | Some(Value::Null) => None,
        Some(_) => Some(unsigned(q, "decoder_input_ids")?),
    };
    let decoder_mask: Option<Vec<f32>> = match q.get("decoder_attention_mask") {
        None | Some(Value::Null) => None,
        Some(_) => Some(floats(q, "decoder_attention_mask")?),
    };
    ensure!(
        decoder_ids.is_some() == decoder_mask.is_some(),
        "decoder_input_ids and decoder_attention_mask must be provided together"
    );
    let targets = unsigned(q, "targets")?;
    let weights = floats(q, "loss_weights")?;
    let rgb_u32 = unsigned(q, "rgb")?;
    let rgb = rgb_u32
        .iter()
        .map(|&v| u8::try_from(v).context("rgb must be 0..=255"))
        .collect::<Result<Vec<u8>>>()?;
    let lr = q["lr"].as_f64().context("learning rate required")?;
    ensure!(lr > 0.0 && lr <= 0.01, "learning rate out of bounds");
    let hyper = CpuAdamWHyperParams {
        lr,
        beta1: q["beta1"].as_f64().context("beta1 required")?,
        beta2: q["beta2"].as_f64().context("beta2 required")?,
        eps: q["eps"].as_f64().context("eps required")?,
        weight_decay: q["weight_decay"].as_f64().context("weight_decay required")?,
    };
    cancelled()?;
    let started = std::time::Instant::now();
    let scoped = device.clone().with_android_vector_math()?;
    let mut graph = VulkanImageText::from_hf_package(
        scoped.clone(),
        dir,
        batch,
        seq,
        image_count,
    )?;
    let pixels = graph.preprocess_rgb8(&rgb)?;
    let (scope, stages) = match (&decoder_ids, &decoder_mask) {
        (Some(decoder_ids), Some(decoder_mask)) => {
            ensure!(
                graph.is_encoder_decoder(),
                "decoder inputs supplied for a causal image package"
            );
            if q["backward_probe"].as_bool() == Some(true) {
                (
                    "c64_seq2seq_backward_probe",
                    graph.debug_seq2seq_backward_stages(
                        &ids,
                        &mask,
                        decoder_ids,
                        decoder_mask,
                        &pixels,
                        &targets,
                        &weights,
                        hyper,
                    )?,
                )
            } else {
                (
                    "c64_seq2seq_probe",
                    graph.debug_seq2seq_stages(&ids, &mask, decoder_ids, decoder_mask, &pixels)?,
                )
            }
        }
        _ => {
            ensure!(
                !graph.is_encoder_decoder(),
                "encoder/decoder image packages require decoder inputs"
            );
            (
                "c57_image_probe",
                graph.debug_train_stages(&ids, &mask, &pixels, &targets, &weights, hyper)?,
            )
        }
    };
    Ok(json!({
        "schema": 1,
        "scope": scope,
        "device": device.name(),
        "vendor_id": device.vendor_id(),
        "device_id": device.device_id(),
        "elapsed_seconds": started.elapsed().as_secs_f64(),
        "stages": stages,
    }))
}
