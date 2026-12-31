//! Debug-only Android execution of the shared CLIP image-text adapter.
//!
//! This is an experimental integration stage. It reuses the platform-agnostic
//! `VulkanImageText` implementation from `hierarchos-vulkan`; it does not create
//! a second multimodal engine and it writes no qualification receipt.
use super::*;
use hierarchos_vulkan::{CpuAdamWHyperParams, LlavaForward, VulkanImageText};

fn floats(q: &Value, key: &str) -> Result<Vec<f32>> {
    let values: Vec<f32> = serde_json::from_value(q[key].clone())?;
    ensure!(values.iter().all(|x| x.is_finite()), "{key} must be finite");
    Ok(values)
}

fn unsigned(q: &Value, key: &str) -> Result<Vec<u32>> {
    Ok(serde_json::from_value(q[key].clone())?)
}

fn forward_json(value: &LlavaForward) -> Value {
    json!({
        "logits": value.logits,
        "vision_features": value.vision_features,
        "projected_features": value.projected_features,
        "projector_pre": value.projector_pre,
        "projector_act": value.projector_act,
    })
}

pub(super) fn execute(q: &Value, device: &VulkanDevice, dir: &Path) -> Result<Value> {
    let batch = bounded(q, "batch", 8)?;
    let seq = bounded(q, "seq", 32)?;
    let image_count = bounded(q, "image_count", 8)?;
    let steps = bounded(q, "steps", 4)?;
    ensure!(steps == 2, "shared image training requires two composed updates");
    let ids = unsigned(q, "input_ids")?;
    let mask = floats(q, "attention_mask")?;
    let targets = unsigned(q, "targets")?;
    let weights = floats(q, "loss_weights")?;
    let rgb_u32 = unsigned(q, "rgb")?;
    let alternate_u32 = unsigned(q, "alternate_rgb")?;
    let rgb = rgb_u32
        .iter()
        .map(|&v| u8::try_from(v).context("rgb must be 0..=255"))
        .collect::<Result<Vec<u8>>>()?;
    let alternate_rgb = alternate_u32
        .iter()
        .map(|&v| u8::try_from(v).context("alternate_rgb must be 0..=255"))
        .collect::<Result<Vec<u8>>>()?;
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
    if let (Some(decoder_ids), Some(decoder_mask)) = (&decoder_ids, &decoder_mask) {
        ensure!(
            decoder_ids.len() == decoder_mask.len(),
            "decoder_input_ids and decoder_attention_mask must have equal lengths"
        );
    }
    let lr = q["lr"].as_f64().context("learning rate required")?;
    ensure!(lr > 0.0 && lr <= 0.01, "learning rate out of bounds");
    let hyper = CpuAdamWHyperParams {
        lr,
        beta1: q["beta1"].as_f64().context("beta1 required")?,
        beta2: q["beta2"].as_f64().context("beta2 required")?,
        eps: q["eps"].as_f64().context("eps required")?,
        weight_decay: q["weight_decay"].as_f64().context("weight_decay required")?,
    };
    let confirm = q["output"].as_str().context("output directory required")?;
    let output = PathBuf::from(confirm);
    ensure!(
        output.is_absolute() && !output.exists(),
        "Use a new private output directory"
    );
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
    ensure!(
        graph.is_encoder_decoder() == decoder_ids.is_some(),
        "encoder/decoder image packages require decoder_input_ids and decoder_attention_mask"
    );
    let pixels = graph.preprocess_rgb8(&rgb)?;
    let alternate_pixels = graph.preprocess_rgb8(&alternate_rgb)?;
    cancelled()?;
    // Keep the output tree private to this diagnostic call and remove it if any
    // later stage fails, matching the runner's bounded error cleanup contract.
    fs::create_dir(&output)?;
    let result = (|| -> Result<Value> {
        let forward_for = |g: &VulkanImageText, pixels: &[f32]| -> Result<LlavaForward> {
            match (&decoder_ids, &decoder_mask) {
                (Some(decoder_ids), Some(decoder_mask)) => {
                    g.forward_seq2seq(&ids, &mask, decoder_ids, decoder_mask, pixels)
                }
                _ => g.forward(&ids, &mask, pixels),
            }
        };
        let train_for = |g: &mut VulkanImageText, pixels: &[f32]| -> Result<_> {
            match (&decoder_ids, &decoder_mask) {
                (Some(decoder_ids), Some(decoder_mask)) => g.train_seq2seq_with_optimizer(
                    &ids,
                    &mask,
                    decoder_ids,
                    decoder_mask,
                    pixels,
                    &targets,
                    &weights,
                    hyper,
                ),
                _ => g.train_step_with_optimizer(
                    &ids,
                    &mask,
                    pixels,
                    &targets,
                    &weights,
                    hyper,
                ),
            }
        };
        let alternate = forward_for(&graph, &alternate_pixels)?;
        let mut captured_steps = Vec::new();
        for step in 1..=steps {
            let forward = forward_for(&graph, &pixels)?;
            let training = train_for(&mut graph, &pixels)?;
            graph.export_hf_package(dir, output.join(format!("step-{step}")))?;
            captured_steps.push(json!({
                "attempt": step,
                "forward": forward_json(&forward),
                "training": {
                    "text": {"loss": training.text.loss},
                    "pixel_gradient": training.pixel_gradient,
                    "projected_gradient": training.projected_gradient,
                },
            }));
            cancelled()?;
        }
        let final_forward = forward_for(&graph, &pixels)?;
        let reloaded = VulkanImageText::from_hf_package(
            scoped.clone(),
            output.join(format!("step-{steps}")),
            batch,
            seq,
            image_count,
        )?;
        let reload_pixels = reloaded.preprocess_rgb8(&rgb)?;
        let reload = forward_for(&reloaded, &reload_pixels)?;
        Ok(json!({
            "schema": 1,
            "scope": "android_shared_clip_full_parameter_image_text_training",
            "device": device.name(),
            "vendor_id": device.vendor_id(),
            "device_id": device.device_id(),
            "architecture": graph.config().architecture.model_type(),
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "output": output.to_string_lossy(),
            "pixels": pixels,
            "alternate": forward_json(&alternate),
            "steps": captured_steps,
            "final": forward_json(&final_forward),
            "reload": forward_json(&reload),
        }))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&output);
    }
    result
}
