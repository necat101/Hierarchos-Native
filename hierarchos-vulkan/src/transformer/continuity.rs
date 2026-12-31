//! Debug-only, opt-in fingerprints for uninterrupted training state.
//!
//! A guard opens a bounded, observation-only capture window. Before and after
//! every optimizer update the parameter, gradient, first-moment and
//! second-moment slices are copied into private buffers recorded in the same
//! command buffer. These copies are never bound to a compute dispatch and can
//! never become parameter, gradient or optimizer inputs.
use crate::{vulkan::ComputeBatch, GpuBuffer, VulkanDevice};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const MAX_WORDS: usize = 8_388_608;
const MAX_ENTRIES: usize = 1024;
/// Logical identities reserved for the composed projector parameters.
pub(crate) const PROJECTION_WEIGHT_ID: u64 = 1 << 63;
pub(crate) const PROJECTION_BIAS_ID: u64 = (1 << 63) + 1;

struct Sample {
    logical_id: u64,
    step: u32,
    offset: usize,
    len: usize,
    before: bool,
    region: String,
    live_parameter: GpuBuffer,
    copies: Vec<GpuBuffer>,
}

#[derive(Default)]
struct State {
    words: usize,
    entries: Vec<Sample>,
}

thread_local! {
    static STATE: std::cell::RefCell<Option<State>> = const { std::cell::RefCell::new(None) };
}

/// Dropping the guard also drops any unfinished measurements on error.
pub struct Guard(std::marker::PhantomData<std::rc::Rc<()>>);

impl Drop for Guard {
    fn drop(&mut self) {
        STATE.with(|slot| {
            slot.take();
        });
    }
}

/// Arm the observation window on this thread. Nested windows are rejected so
/// two qualification paths can never share or overwrite one capture.
pub fn begin() -> Result<Guard> {
    STATE.with(|slot| {
        if slot.borrow().is_some() {
            bail!("nested continuity measurement");
        }
        slot.replace(Some(State::default()));
        Ok(Guard(std::marker::PhantomData))
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn snapshot(
    batch: &mut ComputeBatch,
    device: &VulkanDevice,
    inputs: [&GpuBuffer; 4],
    logical_id: u64,
    offset: usize,
    len: usize,
    step: u32,
    before: bool,
) -> Result<()> {
    STATE.with(|slot| {
        let mut state = slot.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        if logical_id == 0 {
            bail!("continuity snapshot needs a nonzero logical parameter identity");
        }
        if step == 0 || len == 0 {
            bail!("continuity snapshot needs a positive step and length");
        }
        let end = offset
            .checked_add(len)
            .context("continuity snapshot range overflow")?;
        for (index, src) in inputs.iter().enumerate() {
            if src.f32_capacity() < end {
                bail!(
                    "continuity snapshot binding {index} capacity {} is smaller than range {offset}..{end}",
                    src.f32_capacity()
                );
            }
        }
        let region = format!("{:x}:{}", inputs[0].allocation_id(), inputs[0].f32_capacity());
        let mut copies = Vec::new();
        for (i, src) in inputs.iter().enumerate() {
            // The post-update record adds parameter and both moments; the
            // gradient is already recorded by the pre-update record.
            if !before && i == 1 {
                continue;
            }
            let words = state
                .words
                .checked_add(len)
                .context("continuity length overflow")?;
            if words > MAX_WORDS || state.entries.len() >= MAX_ENTRIES {
                bail!("continuity measurement exceeds bounded debug budget");
            }
            state.words = words;
            let copy = GpuBuffer::zeros_f32(device, len)?;
            batch.copy_f32_range(src, offset, &copy, 0, len)?;
            copies.push(copy);
        }
        state.entries.push(Sample {
            logical_id,
            step,
            offset,
            len,
            before,
            region,
            live_parameter: inputs[0].clone(),
            copies,
        });
        Ok(())
    })
}

fn fingerprint(values: &[f32]) -> String {
    format!("{:x}", Sha256::digest(bytemuck::cast_slice::<f32, u8>(values)))
}

impl Guard {
    /// Called after the final evaluation and all training submissions complete.
    pub fn finish(self) -> Result<Value> {
        let state = STATE.with(|slot| slot.take()).context("continuity measurement not armed")?;
        let mut rows = Vec::new();
        let mut keys: Vec<(u64, usize, usize, String, GpuBuffer)> = Vec::new();
        for item in &state.entries {
            let mut hashes = Vec::new();
            for buf in &item.copies {
                hashes.push(fingerprint(&buf.read_f32(item.len)?));
            }
            let (moment, square) = if item.before {
                (hashes[2].clone(), hashes[3].clone())
            } else {
                (hashes[1].clone(), hashes[2].clone())
            };
            rows.push(json!({
                "id": item.logical_id,
                "step": item.step,
                "before": item.before,
                "offset": item.offset,
                "words": item.len,
                "region": item.region,
                "parameter": hashes[0],
                "gradient": if item.before { Some(hashes[1].clone()) } else { None },
                "moment": moment,
                "square": square,
            }));
            if !keys
                .iter()
                .any(|k| k.0 == item.logical_id && k.1 == item.offset && k.2 == item.len)
            {
                keys.push((
                    item.logical_id,
                    item.offset,
                    item.len,
                    item.region.clone(),
                    item.live_parameter.clone(),
                ));
            }
        }
        let mut finals = Vec::new();
        for (id, offset, len, region, live) in keys {
            let end = offset
                .checked_add(len)
                .context("continuity final range overflow")?;
            if live.f32_capacity() < end {
                bail!(
                    "continuity live parameter capacity {} is smaller than range {offset}..{end}",
                    live.f32_capacity()
                );
            }
            // The live parameter is read after the final evaluation forward,
            // so this fingerprint proves the final evaluation consumed the
            // candidate-produced final parameter state.
            let values = live.read_f32(end)?;
            finals.push(json!({
                "id": id,
                "offset": offset,
                "words": len,
                "region": region,
                "parameter": fingerprint(&values[offset..end]),
            }));
        }
        Ok(json!({
            "schema": 1,
            "entries": rows,
            "finals": finals,
        }))
    }
}

fn hash_field(entry: &Value, key: &str) -> Result<String> {
    let value = entry
        .get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("continuity record is missing {key}"))?;
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("continuity {key} is not a SHA-256 hex digest");
    }
    Ok(value.to_owned())
}

struct Record {
    parameter: String,
    moment: String,
    square: String,
}

#[derive(Default)]
struct StepRecord {
    before: Option<Record>,
    after: Option<Record>,
}

struct SliceRecord {
    region: String,
    steps: std::collections::BTreeMap<u32, StepRecord>,
}

/// Validate uninterrupted training state from a continuity report.
///
/// Rejects missing or duplicate captures, incorrect step order, changed
/// logical identities or buffer regions, altered parameter or moment
/// fingerprints, and a final evaluation that did not consume the last
/// post-update parameter state.
pub fn validate(report: &Value) -> Result<()> {
    let entries = report
        .get("entries")
        .and_then(Value::as_array)
        .context("continuity report needs entries")?;
    let finals = report
        .get("finals")
        .and_then(Value::as_array)
        .context("continuity report needs finals")?;
    if entries.is_empty() {
        bail!("continuity report has no entries");
    }
    if finals.is_empty() {
        bail!("continuity report has no finals");
    }
    let mut slices: std::collections::BTreeMap<(u64, usize, usize), SliceRecord> =
        std::collections::BTreeMap::new();
    let mut max_step = 0u32;
    for entry in entries {
        let id = entry
            .get("id")
            .and_then(Value::as_u64)
            .context("continuity record is missing id")?;
        if id == 0 {
            bail!("continuity record has logical id 0");
        }
        let step = entry
            .get("step")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .context("continuity record is missing step")?;
        if step == 0 {
            bail!("continuity record has step 0");
        }
        let offset = usize::try_from(
            entry
                .get("offset")
                .and_then(Value::as_u64)
                .context("continuity record is missing offset")?,
        )
        .context("continuity offset exceeds address space")?;
        let words = usize::try_from(
            entry
                .get("words")
                .and_then(Value::as_u64)
                .context("continuity record is missing words")?,
        )
        .context("continuity length exceeds address space")?;
        if words == 0 {
            bail!("continuity record has zero words");
        }
        let before = entry
            .get("before")
            .and_then(Value::as_bool)
            .context("continuity record is missing phase")?;
        let region = entry
            .get("region")
            .and_then(Value::as_str)
            .context("continuity record is missing region")?
            .to_owned();
        let parameter = hash_field(entry, "parameter")?;
        let moment = hash_field(entry, "moment")?;
        let square = hash_field(entry, "square")?;
        if before {
            hash_field(entry, "gradient")?;
        } else if entry
            .get("gradient")
            .map(|value| !value.is_null())
            .unwrap_or(false)
        {
            bail!("post-update continuity record must not carry a gradient");
        }
        let slice = slices
            .entry((id, offset, words))
            .or_insert_with(|| SliceRecord {
                region: region.clone(),
                steps: std::collections::BTreeMap::new(),
            });
        if slice.region != region {
            bail!(
                "logical parameter {id} changed buffer region between steps (checkpoint restoration?)"
            );
        }
        let slot = slice.steps.entry(step).or_default();
        let target = if before { &mut slot.before } else { &mut slot.after };
        if target.is_some() {
            bail!("duplicate continuity record for logical parameter {id} step {step}");
        }
        *target = Some(Record {
            parameter,
            moment,
            square,
        });
        max_step = max_step.max(step);
    }
    if max_step == 0 {
        bail!("continuity report has no steps");
    }
    for (&(id, offset, words), slice) in &slices {
        for step in 1..=max_step {
            let slot = slice.steps.get(&step).with_context(|| {
                format!(
                    "missing continuity step {step} for logical parameter {id} at {offset}..{}",
                    offset + words
                )
            })?;
            if slot.before.is_none() || slot.after.is_none() {
                bail!("incomplete continuity capture for logical parameter {id} step {step}");
            }
        }
    }
    for (&(id, _, _), slice) in &slices {
        for step in 1..max_step {
            let after = slice.steps[&step].after.as_ref().unwrap();
            let next = slice.steps[&(step + 1)].before.as_ref().unwrap();
            if after.parameter != next.parameter {
                bail!(
                    "parameter discontinuity for logical parameter {id} between step {step} and {}",
                    step + 1
                );
            }
            if after.moment != next.moment {
                bail!(
                    "first-moment discontinuity for logical parameter {id} between step {step} and {}",
                    step + 1
                );
            }
            if after.square != next.square {
                bail!(
                    "second-moment discontinuity for logical parameter {id} between step {step} and {}",
                    step + 1
                );
            }
        }
    }
    let mut seen_finals: std::collections::BTreeMap<(u64, usize, usize), (String, String)> =
        std::collections::BTreeMap::new();
    for final_entry in finals {
        let id = final_entry
            .get("id")
            .and_then(Value::as_u64)
            .context("continuity final is missing id")?;
        let offset = usize::try_from(
            final_entry
                .get("offset")
                .and_then(Value::as_u64)
                .context("continuity final is missing offset")?,
        )
        .context("continuity final offset exceeds address space")?;
        let words = usize::try_from(
            final_entry
                .get("words")
                .and_then(Value::as_u64)
                .context("continuity final is missing words")?,
        )
        .context("continuity final length exceeds address space")?;
        let region = final_entry
            .get("region")
            .and_then(Value::as_str)
            .context("continuity final is missing region")?
            .to_owned();
        let parameter = hash_field(final_entry, "parameter")?;
        let key = (id, offset, words);
        let slice = slices
            .get(&key)
            .with_context(|| format!("final record for unknown logical parameter {id}"))?;
        if slice.region != region {
            bail!("final record for logical parameter {id} changed buffer region");
        }
        if seen_finals.insert(key, (region, parameter)).is_some() {
            bail!("duplicate final record for logical parameter {id}");
        }
    }
    if seen_finals.len() != slices.len() {
        bail!(
            "continuity report has {} final records for {} logical parameter slices",
            seen_finals.len(),
            slices.len()
        );
    }
    for (key, (_, parameter)) in &seen_finals {
        let last = slices[key].steps[&max_step].after.as_ref().unwrap();
        if last.parameter != *parameter {
            bail!(
                "final evaluation did not consume the step {max_step} post-update parameter state for logical parameter {}",
                key.0
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(tag: &str) -> String {
        format!("{:x}", Sha256::digest(tag.as_bytes()))
    }

    fn state(tag: &str) -> (String, String, String) {
        (
            digest(&format!("{tag}:p")),
            digest(&format!("{tag}:m")),
            digest(&format!("{tag}:s")),
        )
    }

    fn synthetic_report(steps: u32) -> Value {
        let mut entries = Vec::new();
        let mut finals = Vec::new();
        for (id, words, region) in [(7u64, 4usize, "aa:4"), (9u64, 2usize, "bb:2")] {
            let mut current = state(&format!("{id}:initial"));
            for step in 1..=steps {
                entries.push(json!({
                    "id": id, "step": step, "before": true, "offset": 0, "words": words,
                    "region": region, "parameter": current.0,
                    "gradient": digest(&format!("{id}:g:{step}")),
                    "moment": current.1, "square": current.2,
                }));
                current = state(&format!("{id}:after:{step}"));
                entries.push(json!({
                    "id": id, "step": step, "before": false, "offset": 0, "words": words,
                    "region": region, "parameter": current.0, "gradient": Value::Null,
                    "moment": current.1, "square": current.2,
                }));
            }
            finals.push(json!({
                "id": id, "offset": 0, "words": words, "region": region,
                "parameter": current.0,
            }));
        }
        json!({"schema": 1, "entries": entries, "finals": finals})
    }

    #[test]
    fn accepts_consistent_two_step_capture() {
        validate(&synthetic_report(2)).unwrap();
    }

    #[test]
    fn accepts_three_step_capture() {
        validate(&synthetic_report(3)).unwrap();
    }

    #[test]
    fn rejects_altered_parameter_fingerprint() {
        let mut report = synthetic_report(2);
        let entries = report["entries"].as_array_mut().unwrap();
        let entry = entries
            .iter_mut()
            .find(|e| e["id"] == 7 && e["step"] == 2 && e["before"] == true)
            .unwrap();
        entry["parameter"] = json!(digest("tampered-parameter"));
        assert!(validate(&report).unwrap_err().to_string().contains("parameter discontinuity"));
    }

    #[test]
    fn rejects_altered_optimizer_moments() {
        for field in ["moment", "square"] {
            let mut report = synthetic_report(2);
            let entries = report["entries"].as_array_mut().unwrap();
            let entry = entries
                .iter_mut()
                .find(|e| e["id"] == 7 && e["step"] == 1 && e["before"] == false)
                .unwrap();
            entry[field] = json!(digest("tampered-moment"));
            assert!(validate(&report).is_err(), "{field}");
        }
    }

    #[test]
    fn rejects_missing_parameter_record() {
        let mut report = synthetic_report(2);
        report["entries"].as_array_mut().unwrap().remove(0);
        assert!(validate(&report).is_err());
    }

    #[test]
    fn rejects_wrong_step_order_and_duplicates() {
        let mut report = synthetic_report(2);
        let entries = report["entries"].as_array_mut().unwrap();
        let step = entries[0]["step"].as_u64().unwrap();
        entries[0]["step"] = json!(step + 2);
        assert!(validate(&report).is_err());
        let mut report = synthetic_report(2);
        let entries = report["entries"].as_array_mut().unwrap();
        entries[1]["step"] = entries[0]["step"].clone();
        entries[1]["before"] = entries[0]["before"].clone();
        assert!(validate(&report).is_err());
    }

    #[test]
    fn rejects_incorrect_logical_identity() {
        let mut report = synthetic_report(2);
        report["entries"][0]["id"] = json!(11);
        assert!(validate(&report).is_err());
        let mut report = synthetic_report(2);
        report["finals"][0]["id"] = json!(99);
        assert!(validate(&report).is_err());
    }

    #[test]
    fn rejects_incomplete_capture() {
        let mut report = synthetic_report(2);
        report["entries"].as_array_mut().unwrap().pop();
        assert!(validate(&report).is_err());
        let mut report = synthetic_report(2);
        report["finals"].as_array_mut().unwrap().pop();
        assert!(validate(&report).is_err());
    }

    #[test]
    fn rejects_buffer_restoration_discontinuity() {
        let mut report = synthetic_report(2);
        let entries = report["entries"].as_array_mut().unwrap();
        let entry = entries
            .iter_mut()
            .find(|e| e["id"] == 7 && e["step"] == 2 && e["before"] == true)
            .unwrap();
        entry["region"] = json!("cc:4");
        assert!(validate(&report).unwrap_err().to_string().contains("buffer region"));
    }

    #[test]
    fn rejects_final_evaluation_from_stale_parameters() {
        let mut report = synthetic_report(2);
        report["finals"][0]["parameter"] = json!(digest("stale-final"));
        assert!(validate(&report).is_err());
    }

    #[test]
    fn guard_rejects_nesting_and_clears_on_drop() {
        let guard = begin().unwrap();
        assert!(begin().is_err());
        drop(guard);
        let guard = begin().unwrap();
        assert!(guard.finish().is_ok());
        assert!(Guard::drop_guard_clears_for_test());
    }

    impl Guard {
        fn drop_guard_clears_for_test() -> bool {
            let guard = begin().unwrap();
            drop(guard);
            let guard = begin().unwrap();
            drop(guard);
            STATE.with(|slot| slot.borrow().is_none())
        }
    }
}
