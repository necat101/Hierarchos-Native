//! Strict runner-only admission. Every tensor is little-endian IEEE-754 bits,
//! with an exact shape. This operation never takes a checkpoint destination.
use super::*;

fn tensor(q: &Value, key: &str) -> Result<Vec<f32>> {
    let a = q[key].as_array().context("Missing FP32 words")?;
    ensure!(
        (1..=65536).contains(&a.len()),
        "Tensor outside diagnostic budget"
    );
    a.iter()
        .map(|v| {
            let x = f32::from_bits(u32::try_from(v.as_u64().context("Expected FP32 bits")?)?);
            ensure!(x.is_finite(), "Nonfinite adjoint or operand");
            Ok(x)
        })
        .collect()
}

pub(super) fn execute(
    q: &Value,
    device: &VulkanDevice,
    dir: &Path,
    meta: &Value,
    ids: &[u32],
    batch: usize,
    seq: usize,
) -> Result<Value> {
    ensure!(
        q["diagnostics"]
            == json!({"admission":"diagnostic-seeded-backward/v1","purpose":"diagnostic"})
            && q["dtype"] == "float32-bits"
            && q["initialState"] == "zero"
            && q["weights"] == meta["weights"]
            && q["config"] == meta["config"],
        "Seeded backward requires exact diagnostic, state and package identity"
    );
    let local = q["target"] == "gdn";
    ensure!(local || q["target"] == "logits", "Unknown adjoint target");
    for key in q.as_object().context("Expected object")?.keys() {
        ensure!(
            matches!(
                key.as_str(),
                "op" | "diagnostics"
                    | "model"
                    | "weights"
                    | "config"
                    | "dtype"
                    | "target"
                    | "batch"
                    | "sequence"
                    | "ids"
                    | "shape"
                    | "adjoint"
                    | "initialState"
            ) || (local
                && matches!(
                    key.as_str(),
                    "layer" | "packed" | "decay" | "beta" | "prefix"
                )),
            "Unexpected seeded key {key}"
        );
    }
    let cfg = Config::from_hf_config(dir.join("config.json"))?;
    ensure!(
        batch == 1
            && ids.len() == seq
            && cfg.hidden_size <= 128
            && cfg.num_layers <= 8
            && cfg.num_heads <= 16
            && Config::android_small_training(cfg.architecture.model_type(), seq, cfg.vocab_size)
            && meta["bytes"].as_u64().is_some_and(|n| n <= 1_048_576),
        "Scaled package and exact ids required"
    );
    let available = fs::read_to_string("/proc/meminfo")?
        .lines()
        .find_map(|s| {
            s.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .context("Memory admission unavailable")?;
    ensure!(available >= 1_048_576, "Insufficient available memory");
    let seed = tensor(q, "adjoint")?;
    let shape: Vec<usize> = serde_json::from_value(q["shape"].clone())?;
    ensure!(
        shape.len() == if local { 4 } else { 3 }
            && shape[0] == batch
            && shape[1] == seq
            && shape.iter().all(|&n| (1..=320).contains(&n))
            && shape.iter().product::<usize>() == seed.len()
            && (local || shape[2] == cfg.vocab_size),
        "Invalid adjoint shape"
    );
    let device = device.clone().with_android_vector_math()?;
    cancelled()?;
    let graph = Graph::from_hf_package(device.clone(), dir, batch, seq)?;
    ensure!(
        device.memory_stats()?.live_buffer_bytes <= 128 << 20,
        "Graph exceeds memory budget"
    );
    cancelled()?;
    let result = if local {
        graph.debug_gdn_seeded(
            serde_json::from_value(q["layer"].clone())?,
            shape.try_into().unwrap(),
            &tensor(q, "packed")?,
            &tensor(q, "decay")?,
            &tensor(q, "beta")?,
            &seed,
            serde_json::from_value(q["prefix"].clone())?,
        )?
    } else {
        graph.backward_seeded(ids, shape.try_into().unwrap(), &seed)?
    };
    cancelled()?;
    ensure!(
        result.values().map(Vec::len).sum::<usize>() <= 524288,
        "Diagnostic readback exceeds budget"
    );
    let mut planes = json!({});
    for (name, data) in result {
        planes[name] = words(&data)?;
    }
    Ok(
        json!({"operation":"backward","diagnostic":true,"package":meta,"target":q["target"],
        "shape":q["shape"],"ids":ids,"initialState":"zero","planes":planes}),
    )
}
