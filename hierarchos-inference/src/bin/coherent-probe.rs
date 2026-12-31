//! Host-side coherent-v9 numerical probe.
//!
//! Runs the shared CPU runtime on a model package and prints one JSON object
//! with raw FP32 logit words, the portable running-state hash, and — when
//! asked — named stage tensors. The same binary is built for x86-64 and, from
//! the same source, for Android, so a comparison is operand-matched rather
//! than a comparison of two different implementations.
//!
//! Usage:
//!   coherent-probe --model DIR --ids 1,2,3 [--stages] [--new-tokens 2]
//!                  [--state-in FILE] [--state-out FILE] [--repeat 2]

use hierarchos_inference::{HierarchosModel, StageTrace, TRANSCENDENTAL_POLICY};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::ExitCode};

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn words(values: &[f32]) -> Value {
    json!(values.iter().map(|value| value.to_bits()).collect::<Vec<_>>())
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|value| value == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn main() -> ExitCode {
    let args = std::env::args().collect::<Vec<_>>();
    match run(&args) {
        Ok(value) => {
            println!("{}", value);
            ExitCode::SUCCESS
        }
        Err(error) => {
            println!("{}", json!({ "error": error }));
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<Value, String> {
    let model_dir = arg(args, "--model").ok_or("--model is required")?;
    let ids = arg(args, "--ids")
        .ok_or("--ids is required")?
        .split(',')
        .map(|part| part.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("bad --ids: {error}"))?;
    if ids.is_empty() || ids.len() > 128 {
        return Err("--ids must contain 1..=128 tokens".into());
    }
    let stages = args.iter().any(|value| value == "--stages");
    let new_tokens = arg(args, "--new-tokens")
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|error| format!("bad --new-tokens: {error}"))?
        .unwrap_or(0);
    let repeats = arg(args, "--repeat")
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|error| format!("bad --repeat: {error}"))?
        .unwrap_or(1)
        .max(1);

    let model = HierarchosModel::load(&model_dir).map_err(|error| error.to_string())?;
    let mut state = match arg(args, "--state-in") {
        Some(path) => model
            .load_runtime_state_json(PathBuf::from(&path))
            .map_err(|error| error.to_string())?,
        None => model.new_state(),
    };

    let mut rows = Vec::new();
    let mut captures: Vec<Value> = Vec::new();
    for &token in &ids {
        if stages {
            let mut trace = StageTrace::default();
            let logits = model
                .step_captured(token, &mut state, &mut trace)
                .map_err(|error| error.to_string())?;
            captures.push(json!({
                "token": token,
                "stages": trace
                    .stages
                    .iter()
                    .map(|(name, values)| json!({
                        "name": name,
                        "len": values.len(),
                        "bits": words(values),
                    }))
                    .collect::<Vec<_>>(),
            }));
            rows.push(words(&logits));
        } else {
            let logits = model
                .step(token, &mut state)
                .map_err(|error| error.to_string())?;
            rows.push(words(&logits));
        }
    }

    let mut generated = Vec::new();
    let mut last = rows
        .last()
        .and_then(|row| row.as_array().cloned())
        .ok_or("no prompt row")?;
    for _ in 0..new_tokens {
        let (index, _) = last
            .iter()
            .enumerate()
            .map(|(index, bits)| (index, f32::from_bits(bits.as_u64().unwrap_or(0) as u32)))
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .ok_or("empty logits")?;
        generated.push(index as u32);
        let logits = model
            .step(index as u32, &mut state)
            .map_err(|error| error.to_string())?;
        last = words(&logits).as_array().cloned().ok_or("broken row")?;
    }

    let snapshot = model
        .snapshot_runtime_state(&state)
        .map_err(|error| error.to_string())?;
    let encoded = serde_json::to_vec(&snapshot).map_err(|error| error.to_string())?;
    if let Some(path) = arg(args, "--state-out") {
        let target = PathBuf::from(path);
        if target.exists() {
            return Err("--state-out must be a new file".into());
        }
        fs::write(&target, &encoded).map_err(|error| error.to_string())?;
    }

    let mut result = json!({
        "policy": TRANSCENDENTAL_POLICY,
        "architecture": model.config().architecture_revision,
        "vocab": model.config().vocab_size,
        "ids": ids,
        "logits_bits": rows,
        "tokens": generated,
        "position": state.position(),
        "history": state.history(),
        "stateSha256": hash(&encoded),
        "stateBytes": encoded.len(),
    });
    if stages {
        result["captures"] = Value::Array(captures);
    }

    // Repeatability is a separate claim from parity: rerun from scratch and
    // report whether the second sweep reproduces the first bits exactly.
    if repeats > 1 {
        let mut again = Vec::new();
        for _ in 0..repeats - 1 {
            let mut rerun_state = match arg(args, "--state-in") {
                Some(path) => model
                    .load_runtime_state_json(PathBuf::from(&path))
                    .map_err(|error| error.to_string())?,
                None => model.new_state(),
            };
            let mut rerun_rows = Vec::new();
            for &token in &ids {
                rerun_rows.push(words(
                    &model
                        .step(token, &mut rerun_state)
                        .map_err(|error| error.to_string())?,
                ));
            }
            again.push(json!({
                "rows": rerun_rows,
                "stateSha256": hash(
                    &serde_json::to_vec(
                        &model
                            .snapshot_runtime_state(&rerun_state)
                            .map_err(|error| error.to_string())?
                    )
                    .map_err(|error| error.to_string())?
                ),
            }));
        }
        result["repeats"] = json!(again);
    }
    Ok(result)
}
