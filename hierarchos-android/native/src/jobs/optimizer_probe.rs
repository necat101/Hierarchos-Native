//! Diagnostic-only optimizer probe on caller-supplied operand bits.
//!
//! Used by the C57 first-step gradient/update isolation matrix (U1-U4). It
//! does not load a model, change graph state, or write a checkpoint: each
//! case copies the supplied parameter/gradient/moment words, runs exactly one
//! optimizer dispatch through either the graph's default AdamW kernel or the
//! exact CPU-coefficient policy, and returns the resulting words.
use super::*;
use hierarchos_vulkan::cpu_adamw::{CpuAdamW, CpuAdamWHyperParams, DefaultAdamW};
use hierarchos_vulkan::GpuBuffer;

fn words(q: &Value, key: &str) -> Result<Vec<u32>> {
    let values: Vec<u32> = serde_json::from_value(
        q.get(key)
            .cloned()
            .with_context(|| format!("optimizer_probe case is missing {key}"))?,
    )?;
    ensure!(!values.is_empty() && values.len() <= 65536, "{key} length out of bounds");
    Ok(values)
}

fn hex(words: &[u32]) -> Vec<String> {
    words.iter().map(|word| format!("{word:08x}")).collect()
}

pub(super) fn execute(q: &Value, device: &VulkanDevice) -> Result<Value> {
    let cases = q["cases"].as_array().context("optimizer_probe requires cases")?;
    ensure!(!cases.is_empty() && cases.len() <= 256, "optimizer_probe case count out of bounds");
    let default_adamw = DefaultAdamW::new(device)?;
    let cpu_adamw = CpuAdamW::new(device)?;
    // The AVX2-oracle scoped device selects the correctly rounded FP32 sqrt
    // schedule, allowing matched-operand differentials against the default
    // AVX-512-oracle MKL VML vsSqrt schedule without changing the graph.
    let avx2_oracle_device = device.clone().with_android_avx2_oracle()?;
    let cpu_adamw_avx2 = CpuAdamW::new(&avx2_oracle_device)?;
    let mut out = Vec::with_capacity(cases.len());
    for (index, case) in cases.iter().enumerate() {
        let implementation = case["implementation"]
            .as_str()
            .context("optimizer_probe case requires implementation")?;
        ensure!(
            matches!(implementation, "adamw" | "cpu_adamw"),
            "optimizer_probe implementation must be adamw or cpu_adamw"
        );
        let parameter = words(case, "parameter_bits")?;
        let gradient = words(case, "gradient_bits")?;
        let moment = words(case, "moment_bits")?;
        let square = words(case, "square_bits")?;
        let len = parameter.len();
        ensure!(
            gradient.len() == len && moment.len() == len && square.len() == len,
            "optimizer_probe case {index} operand lengths differ"
        );
        let step = u32::try_from(case["step"].as_u64().context("step required")?)
            .context("step out of range")?;
        let hyper = CpuAdamWHyperParams {
            lr: case["lr"].as_f64().context("lr required")?,
            beta1: case["beta1"].as_f64().context("beta1 required")?,
            beta2: case["beta2"].as_f64().context("beta2 required")?,
            eps: case["eps"].as_f64().context("eps required")?,
            weight_decay: case["weight_decay"].as_f64().context("weight_decay required")?,
        };
        hyper.validate()?;
        let decay = case["decay"].as_bool().context("decay required")?;
        let cpu_sqrt_schedule = case
            .get("cpu_sqrt_schedule")
            .and_then(Value::as_str)
            .unwrap_or("mkl_vml");
        ensure!(
            matches!(cpu_sqrt_schedule, "mkl_vml" | "correctly_rounded"),
            "optimizer_probe cpu_sqrt_schedule must be mkl_vml or correctly_rounded"
        );
        let p = GpuBuffer::from_u32(device, &parameter)?;
        let g = GpuBuffer::from_u32(device, &gradient)?;
        let m = GpuBuffer::from_u32(device, &moment)?;
        let v = GpuBuffer::from_u32(device, &square)?;
        match implementation {
            "adamw" => default_adamw.step(&p, &g, &m, &v, len, step, hyper.as_f32(), decay)?,
            "cpu_adamw" => {
                if cpu_sqrt_schedule == "correctly_rounded" {
                    cpu_adamw_avx2.step(&p, &g, &m, &v, len, step, hyper, decay)?
                } else {
                    cpu_adamw.step(&p, &g, &m, &v, len, step, hyper, decay)?
                }
            }
            _ => unreachable!(),
        }
        let parameter_out = p.read_u32(len)?;
        let moment_out = m.read_u32(len)?;
        let square_out = v.read_u32(len)?;
        let id = case["id"].as_str().map(str::to_owned).unwrap_or_else(|| format!("case-{index}"));
        out.push(json!({
            "id": id,
            "implementation": implementation,
            "cpu_sqrt_schedule": cpu_sqrt_schedule,
            "len": len,
            "step": step,
            "decay": decay,
            "parameter_words": parameter_out,
            "moment_words": moment_out,
            "square_words": square_out,
            "parameter_hex": hex(&parameter_out),
            "moment_hex": hex(&moment_out),
            "square_hex": hex(&square_out),
        }));
    }
    Ok(json!({
        "schema": 1,
        "scope": "c57_optimizer_probe",
        "device": device.name(),
        "vendor_id": device.vendor_id(),
        "device_id": device.device_id(),
        "cases": out,
    }))
}
