//! Debug-only Android execution of projected-feature full-parameter training.
//!
//! Reuses the platform-agnostic `VulkanTransformer` modality-embedding bridge
//! and `LinearProjectionTrainer`; it does not create a second training engine.
use super::*;
use hierarchos_vulkan::{
    multimodal::ModalityEmbeddingRows, CpuAdamWHyperParams, LinearProjectionTrainer,
    VulkanTransformer as Graph,
};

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
    let rows = batch * seq;
    let steps = bounded(q, "steps", 4)?;
    let input_ids = unsigned(q, "input_ids")?;
    let targets = unsigned(q, "targets")?;
    let attention_mask = floats(q, "attention_mask")?;
    let loss_weights = floats(q, "loss_weights")?;
    let features = floats(q, "features")?;
    let projector_weight = floats(q, "projector_weight")?;
    let projector_bias: Option<Vec<f32>> = match q.get("projector_bias") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let values: Vec<f32> = serde_json::from_value(value.clone())?;
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "projector_bias must be finite"
            );
            Some(values)
        }
    };
    let modality_rows: Vec<usize> = serde_json::from_value(
        q["modality_rows"]
            .clone(),
    )?;
    let feature_dim = bounded(q, "feature_dim", 256)?;
    ensure!(
        input_ids.len() == rows
            && targets.len() == rows
            && attention_mask.len() == rows
            && loss_weights.len() == rows,
        "projected training inputs must match batch * seq"
    );
    ensure!(
        !modality_rows.is_empty()
            && features.len() == modality_rows.len() * feature_dim,
        "features must match modality_rows * feature_dim"
    );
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
    let config = Config::from_hf_config(dir.join("config.json"))?;
    let architecture = config.architecture.model_type();
    // Confirm package size against the same bounded Android policy used by the
    // shared full-training route before selecting vector arithmetic.
    let package_bytes: u64 = fs::read_dir(dir)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| entry.metadata().ok())
        .filter(|meta| meta.is_file())
        .map(|meta| meta.len())
        .sum();
    let vector_math = rows <= 16
        && config.vocab_size <= 320
        && package_bytes <= 1_048_576
        && (matches!(architecture, "qwen2" | "gpt2" | "llama" | "mistral" | "qwen3" | "gemma" | "smollm3")
            || Config::android_small_training(architecture, rows, config.vocab_size));
    // The strict matrix reference manifest pins the projected-training CPU
    // oracle to AVX2 (8-lane log-softmax and torch.sum reduction order), while
    // full-training, PEFT and joint-image oracles keep the AVX-512 contract.
    let scoped = if vector_math {
        device
            .clone()
            .with_android_vector_math()?
            .with_android_avx2_oracle()?
    } else {
        device.clone().with_android_avx2_oracle()?
    };
    let mut graph = Graph::from_hf_package(scoped.clone(), dir, batch, seq)?;
    let dim = if graph.config().embedding_size == 0 {
        graph.config().hidden_size
    } else {
        graph.config().embedding_size
    };
    let mut projector = LinearProjectionTrainer::new(
        scoped.clone(),
        feature_dim,
        dim,
        modality_rows.len(),
        &projector_weight,
        projector_bias.as_deref(),
        hyper.weight_decay as f32,
    )?;
    projector.set_cpu_reference_math(true)?;
    graph.set_cpu_adamw_policy(Some(hyper))?;
    cancelled()?;
    fs::create_dir(&output)?;
    #[cfg(feature = "diagnostics")]
    if q["operands"] == true {
        let spec = q.get("operandWindow").context("projected operand capture needs operandWindow")?;
        ensure!(
            spec.get("admission").and_then(Value::as_str) == Some(android::OPERAND_ADMISSION),
            "The projected operand window needs its admission string"
        );
        let trigger = spec.get("trigger").and_then(Value::as_str).map(str::to_owned);
        let occurrence = spec.get("occurrence").and_then(Value::as_u64).unwrap_or(1) as usize;
        let dispatches = spec.get("dispatches").and_then(Value::as_u64).unwrap_or(1) as usize;
        let words = spec.get("words").and_then(Value::as_u64).unwrap_or(1_048_576) as usize;
        let binding_words = spec.get("bindingWords").and_then(Value::as_u64).unwrap_or(65_536) as usize;
        let roles = match spec.get("roles").and_then(Value::as_str) {
            Some(name) => android::Roles::parse(name)?,
            None => android::Roles::All,
        };
        android::capture_operands(android::OperandWindow::checked(
            trigger, occurrence, None, dispatches, words, binding_words, roles,
        )?)?;
    }
    let result = (|| -> Result<Value> {
        #[cfg(debug_assertions)]
        let continuity = if q
            .get("continuity")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            Some(hierarchos_vulkan::continuity::begin()?)
        } else {
            None
        };
        let mut captured_steps = Vec::new();
        for _ in 0..steps {
            cancelled()?;
            let projected = projector.forward(&features)?;
            let modality = ModalityEmbeddingRows {
                rows: &modality_rows,
                values: &projected,
            };
            let logits = graph.forward_logits_with_modality_embeddings(
                &input_ids,
                &attention_mask,
                modality,
            )?;
            let trained = graph.train_step_with_modality_embeddings(
                &input_ids,
                &targets,
                &attention_mask,
                &loss_weights,
                hyper.as_f32(),
                modality,
            )?;
            let projection = projector.train_step_with_optimizer(
                &features,
                &trained.modality_embedding_grad,
                hyper,
            )?;
            ensure!(
                projection.step == trained.text.step && projection.output == projected,
                "composed projector trajectory diverged from its evaluation forward"
            );
            graph.export_hf_package(dir, output.join(format!("step-{}", trained.text.step)))?;
            let p_weight = projector.weights()?;
            let p_bias = projector.bias_values()?;
            let p_weight_bits = words(&p_weight)?;
            let p_bias_bits = match &p_bias {
                Some(values) => Some(words(values)?),
                None => None,
            };
            captured_steps.push(json!({
                "step": trained.text.step,
                "loss": trained.text.loss,
                "logits": logits,
                "logits_bits": words(&logits)?,
                "projected": projected,
                "projected_bits": words(&projected)?,
                "modality_embedding_grad": trained.modality_embedding_grad,
                "modality_embedding_grad_bits": words(&trained.modality_embedding_grad)?,
                "feature_grad": projection.input_grad,
                "feature_grad_bits": words(&projection.input_grad)?,
                "projector_weight": p_weight,
                "projector_weight_bits": p_weight_bits,
                "projector_bias": p_bias,
                "projector_bias_bits": p_bias_bits,
            }));
        }
        let projected = projector.forward(&features)?;
        let final_logits = graph.forward_logits_with_modality_embeddings(
            &input_ids,
            &attention_mask,
            ModalityEmbeddingRows {
                rows: &modality_rows,
                values: &projected,
            },
        )?;
        #[cfg(debug_assertions)]
        let continuity_report = match continuity {
            Some(guard) => {
                let report = guard.finish()?;
                hierarchos_vulkan::continuity::validate(&report)?;
                Some(report)
            }
            None => None,
        };
        #[cfg(not(debug_assertions))]
        let continuity_report: Option<Value> = None;
        Ok(json!({
            "schema": 1,
            "scope": "projected_features_full_parameter_training",
            "device": device.name(),
            "vendor_id": device.vendor_id(),
            "device_id": device.device_id(),
            "architecture": architecture,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "output": output.to_string_lossy(),
            "optimizer_policy": "cpu_single_tensor_f64_coefficients_vulkan_f32",
            "projection_math_policy": "cpu_avx2_small_row_gemm_vulkan_f32",
            "steps": captured_steps,
            "final_logits": final_logits,
            "final_logits_bits": words(&final_logits)?,
            "continuity": continuity_report,
        }))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&output);
    }
    result
}
