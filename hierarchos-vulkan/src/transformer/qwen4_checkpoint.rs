//! Qwen4-Exp sparse/lazy PLE optimizer-state checkpoint codec.
//!
//! This module owns every format detail of the `hierarchos-qwen4-sparse-ple-v1`
//! extension: the manifest payload, the `HQ4PLE01` binary member, the
//! complete-history invariant, untouched-decay reconstruction, checked
//! decoding and the validated state handed to restore.
//!
//! The optimizer records one history entry for every completed optimizer step
//! with the exact AdamW hyperparameters used by that step. Its semantics are
//! authoritative:
//!
//! * A row that is untouched since it was first gathered replays the recorded
//!   history with a zero gradient.
//! * Each replay step multiplies the row weights by `1 - lr * weight_decay`.
//! * Every layer accumulates `untouched_decay` as the same left-to-right FP32
//!   product over the same steps.
//!
//! Because the recorded history is complete from step one, a checkpoint can
//! only be valid when its history is exactly `1..=optimizer_step` and its
//! stored `untouched_decay` equals the exact bit pattern produced by replaying
//! that history through the optimizer arithmetic. Gapped, duplicated,
//! reordered or incomplete histories are rejected instead of being silently
//! treated as complete.

use super::*;
use super::training_checkpoint::validate_hyper;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::Path;

/// Explicit format-extension tag for checkpoints that carry the Qwen4-Exp
/// sparse/lazy PLE optimizer state. Older manifests never contain it.
pub const QWEN4_SPARSE_PLE_EXTENSION: &str = "hierarchos-qwen4-sparse-ple-v1";
/// Schema revision of the sparse PLE extension payload.
pub const QWEN4_SPARSE_PLE_EXTENSION_VERSION: u32 = 1;
const QWEN4_SPARSE_PLE_FILE_MAGIC: [u8; 8] = *b"HQ4PLE01";
const QWEN4_SPARSE_PLE_FILE_HEADER_BYTES: u64 = 8 + 4 + 8 + 8;
const QWEN4_SPARSE_PLE_ROW_HEADER_BYTES: u64 = 8 + 8;
const READ_BUFFER_BYTES: usize = 256 * 1024;

/// One completed optimizer step recorded in the lazy PLE row history.
/// Untouched rows replay these entries with zero gradient, so the exact
/// per-step learning rate and weight decay are part of the state.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Qwen4SparsePleStep {
    pub step: u32,
    pub hyper: [f32; 5],
}

/// Sparse PLE row state for one Qwen4-Exp PLE layer. Only materialized rows
/// are stored; the file-backed base table is identified by the base-model
/// identity and embedding tensor identity instead of being copied densely.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Qwen4SparsePleLayer {
    pub layer: usize,
    pub parameter: String,
    pub embedding_name: String,
    pub source_shape: Vec<usize>,
    pub row_width: usize,
    pub ngram_heads: usize,
    pub total_vocab_size: usize,
    pub untouched_decay: f32,
    pub history: Vec<Qwen4SparsePleStep>,
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    pub row_count: u64,
}

/// Qwen4-Exp sparse/lazy PLE optimizer-state extension.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Qwen4SparsePleManifest {
    pub version: u32,
    pub layers: Vec<Qwen4SparsePleLayer>,
}

/// Architecture-specific sparse PLE optimizer state that the ordinary dense
/// parameter registry cannot represent.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Qwen4PleCheckpointSpec {
    pub(super) layer: usize,
    pub(super) parameter: String,
    pub(super) embedding_name: String,
    pub(super) source_shape: Vec<usize>,
    pub(super) row_width: usize,
    pub(super) ngram_heads: usize,
    pub(super) total_vocab_size: usize,
}

/// The single untouched-decay factor used by the PLE optimizer per recorded
/// step. Kept here so the optimizer and the validator cannot drift apart.
#[inline]
pub(super) fn sparse_ple_decay_factor(lr: f32, weight_decay: f32) -> f32 {
    1.0 - lr * weight_decay
}

/// Replay the recorded history with the optimizer's exact FP32 operation
/// order: start at 1.0 and multiply by `1 - lr * weight_decay` once per
/// recorded step, from the oldest to the newest.
pub(super) fn replay_untouched_decay(history: &[Qwen4SparsePleStep]) -> f32 {
    let mut decay = 1.0_f32;
    for entry in history {
        decay *= sparse_ple_decay_factor(entry.hyper[0], entry.hyper[4]);
    }
    decay
}

pub(super) fn sparse_ple_specs(
    transformer: &VulkanTransformer,
) -> Result<Vec<Qwen4PleCheckpointSpec>> {
    let mut specs = Vec::new();
    for (layer, model_layer) in transformer.layers.iter().enumerate() {
        let Some(ple) = model_layer.qwen4_ple.as_ref() else {
            continue;
        };
        ensure!(
            ple.train_embedding,
            "full-training checkpoint requires trainable Qwen4 PLE embeddings"
        );
        ensure!(
            ple.embedding_source.shape.len() == 2,
            "Qwen4 PLE embedding source must be rank 2"
        );
        let ngram_heads = ple.layout.ngram_heads();
        let head_dim = ple.embedding_source.shape[1];
        ensure!(
            ngram_heads > 0
                && ple.ple_embed_dim == ngram_heads.saturating_mul(head_dim)
                && ple.layout.total_vocab_size <= ple.embedding_source.shape[0],
            "Qwen4 PLE embedding geometry does not match its n-gram layout"
        );
        specs.push(Qwen4PleCheckpointSpec {
            layer,
            parameter: format!("layers.{layer}.ple.sparse_embedding"),
            embedding_name: ple.embedding_name.clone(),
            source_shape: ple.embedding_source.shape.clone(),
            row_width: head_dim,
            ngram_heads,
            total_vocab_size: ple.layout.total_vocab_size,
        });
    }
    Ok(specs)
}

fn row_bytes(row_width: usize) -> Result<u64> {
    let plane = (row_width as u64)
        .checked_mul(4)
        .context("Qwen4 sparse PLE row byte size overflow")?;
    plane
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_add(QWEN4_SPARSE_PLE_ROW_HEADER_BYTES))
        .context("Qwen4 sparse PLE row byte size overflow")
}

fn file_bytes(row_width: usize, row_count: u64) -> Result<u64> {
    row_bytes(row_width)?
        .checked_mul(row_count)
        .and_then(|bytes| bytes.checked_add(QWEN4_SPARSE_PLE_FILE_HEADER_BYTES))
        .context("Qwen4 sparse PLE file byte size overflow")
}

/// Complete-history invariant.
///
/// The production optimizer always records every completed step from step one
/// (`finish_step` receives `self.step + 1` and rejects non-advancing steps), so
/// a valid checkpoint history has length `optimizer_step` and entry `i` has
/// `step == i + 1`. This rejects missing first/middle/final entries, duplicate
/// steps, reordered steps and steps outside `1..=optimizer_step`.
pub(super) fn validate_ple_history(
    steps: &[Qwen4SparsePleStep],
    optimizer_step: u32,
) -> Result<()> {
    let expected_len = usize::try_from(optimizer_step)
        .context("Qwen4 sparse PLE optimizer step exceeds addressable history")?;
    ensure!(
        steps.len() == expected_len,
        "Qwen4 sparse PLE history has {} entries; optimizer is at step {optimizer_step} and requires a complete 1..={optimizer_step} history",
        steps.len()
    );
    for (index, entry) in steps.iter().enumerate() {
        let expected_step = u32::try_from(index + 1)
            .context("Qwen4 sparse PLE history step index exceeds u32")?;
        ensure!(
            entry.step == expected_step,
            "Qwen4 sparse PLE history entry {index} records step {}; expected step {expected_step} (history must be complete 1..={optimizer_step} with no gaps, duplicates or reordering)",
            entry.step
        );
        validate_hyper(entry.hyper).with_context(|| {
            format!("Qwen4 sparse PLE optimizer history step {expected_step} is invalid")
        })?;
    }
    Ok(())
}

/// Validate one layer's history and stored untouched decay against the exact
/// replay of that history.
pub(super) fn validate_layer_state(
    layer: &Qwen4SparsePleLayer,
    optimizer_step: u32,
) -> Result<()> {
    validate_ple_history(&layer.history, optimizer_step)?;
    ensure!(
        layer.untouched_decay.is_finite(),
        "Qwen4 sparse PLE layer {} untouched decay is not finite",
        layer.layer
    );
    let reconstructed = replay_untouched_decay(&layer.history);
    ensure!(
        layer.untouched_decay.to_bits() == reconstructed.to_bits(),
        "Qwen4 sparse PLE layer {} stored untouched decay {:?} (bits {:08x}) disagrees with the value reconstructed from its recorded optimizer history {:?} (bits {:08x})",
        layer.layer,
        layer.untouched_decay,
        layer.untouched_decay.to_bits(),
        reconstructed,
        reconstructed.to_bits()
    );
    Ok(())
}

fn sha256_hex_is_valid(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Structural validation of the sparse PLE extension that needs no graph.
pub(super) fn validate_qwen4_sparse_ple_structure(
    manifest: &super::training_checkpoint::FullTrainingCheckpointManifest,
) -> Result<()> {
    match (&manifest.qwen4_sparse_ple, manifest.extensions.as_slice()) {
        (None, []) => Ok(()),
        (Some(extension), [tag]) if tag == QWEN4_SPARSE_PLE_EXTENSION => {
            ensure!(
                extension.version == QWEN4_SPARSE_PLE_EXTENSION_VERSION,
                "unsupported Qwen4 sparse PLE extension version {}",
                extension.version
            );
            ensure!(
                !extension.layers.is_empty(),
                "Qwen4 sparse PLE extension has no layers"
            );
            let mut previous_layer: Option<usize> = None;
            for layer in &extension.layers {
                ensure!(
                    layer.row_width > 0
                        && layer.ngram_heads > 0
                        && layer.total_vocab_size >= layer.row_width,
                    "Qwen4 sparse PLE layer {} has invalid geometry",
                    layer.layer
                );
                ensure!(
                    layer.source_shape.len() == 2
                        && layer.source_shape[1] == layer.row_width
                        && layer.source_shape[0] >= layer.total_vocab_size,
                    "Qwen4 sparse PLE layer {} source shape is invalid",
                    layer.layer
                );
                ensure!(
                    layer.layer < manifest.layers,
                    "Qwen4 sparse PLE layer {} is outside the {} model layers",
                    layer.layer,
                    manifest.layers
                );
                validate_layer_state(layer, manifest.optimizer_step)?;
                let expected_file = format!("qwen4-ple-layer-{:04}.bin", layer.layer);
                ensure!(
                    layer.file == expected_file,
                    "Qwen4 sparse PLE layer {} file name is invalid",
                    layer.layer
                );
                let expected_bytes = file_bytes(layer.row_width, layer.row_count)?;
                ensure!(
                    layer.bytes == expected_bytes,
                    "Qwen4 sparse PLE layer {} byte size is invalid",
                    layer.layer
                );
                ensure!(
                    sha256_hex_is_valid(&layer.sha256),
                    "Qwen4 sparse PLE layer {} checksum is invalid",
                    layer.layer
                );
                if let Some(previous) = previous_layer {
                    ensure!(
                        layer.layer > previous,
                        "Qwen4 sparse PLE layers are not strictly ordered"
                    );
                }
                previous_layer = Some(layer.layer);
            }
            Ok(())
        }
        (Some(_), _) => bail!(
            "full-training checkpoint has an incomplete Qwen4 sparse PLE extension declaration"
        ),
        (None, _) => bail!("full-training checkpoint declares an unsupported format extension"),
    }
}

/// Bind the saved sparse PLE extension to the current graph's PLE layers.
pub(super) fn validate_qwen4_sparse_ple_manifest(
    manifest: &super::training_checkpoint::FullTrainingCheckpointManifest,
    specs: &[Qwen4PleCheckpointSpec],
) -> Result<()> {
    if specs.is_empty() {
        ensure!(
            manifest.qwen4_sparse_ple.is_none() && manifest.extensions.is_empty(),
            "full-training checkpoint contains unexpected Qwen4 sparse PLE optimizer state"
        );
        return Ok(());
    }
    let extension = manifest
        .qwen4_sparse_ple
        .as_ref()
        .context("full-training checkpoint is missing Qwen4 sparse PLE optimizer state")?;
    ensure!(
        manifest.extensions.as_slice() == [QWEN4_SPARSE_PLE_EXTENSION],
        "full-training checkpoint has an invalid Qwen4 sparse PLE extension declaration"
    );
    ensure!(
        extension.layers.len() == specs.len(),
        "Qwen4 sparse PLE layer count mismatch"
    );
    for (layer, spec) in extension.layers.iter().zip(specs) {
        ensure!(
            layer.layer == spec.layer && layer.parameter == spec.parameter,
            "Qwen4 sparse PLE layer identity mismatch: saved={} current={}",
            layer.parameter,
            spec.parameter
        );
        ensure!(
            layer.embedding_name == spec.embedding_name
                && layer.source_shape == spec.source_shape,
            "Qwen4 sparse PLE embedding identity mismatch for layer {}",
            spec.layer
        );
        ensure!(
            layer.row_width == spec.row_width
                && layer.ngram_heads == spec.ngram_heads
                && layer.total_vocab_size == spec.total_vocab_size,
            "Qwen4 sparse PLE geometry mismatch for layer {}",
            spec.layer
        );
    }
    Ok(())
}

/// Serialize one PLE layer into the staging directory. Fails closed when the
/// live optimizer state does not satisfy the checkpoint invariants.
pub(super) fn write_layer(
    staging: &Path,
    transformer: &VulkanTransformer,
    spec: &Qwen4PleCheckpointSpec,
    optimizer_step: u32,
) -> Result<Qwen4SparsePleLayer> {
    let layer = transformer
        .layers
        .get(spec.layer)
        .context("Qwen4 sparse PLE layer is missing")?;
    let ple = layer
        .qwen4_ple
        .as_ref()
        .context("Qwen4 sparse PLE state is missing")?;
    let state = ple
        .sparse_embedding_state
        .lock()
        .map_err(|_| anyhow!("Qwen4 sparse PLE optimizer state mutex is poisoned"))?;
    if !state.current_row_ids.is_empty() {
        bail!("Qwen4 sparse PLE optimizer is mid-step and cannot be checkpointed");
    }
    let history = state
        .history
        .iter()
        .map(|update| Qwen4SparsePleStep {
            step: update.step,
            hyper: [
                update.hyper.lr,
                update.hyper.beta1,
                update.hyper.beta2,
                update.hyper.eps,
                update.hyper.weight_decay,
            ],
        })
        .collect::<Vec<_>>();
    validate_ple_history(&history, optimizer_step)?;
    ensure!(
        state.untouched_decay.is_finite(),
        "Qwen4 sparse PLE untouched decay is not finite"
    );
    let reconstructed = replay_untouched_decay(&history);
    ensure!(
        state.untouched_decay.to_bits() == reconstructed.to_bits(),
        "live Qwen4 sparse PLE untouched decay disagrees with its recorded optimizer history"
    );
    let file_name = format!("qwen4-ple-layer-{:04}.bin", spec.layer);
    let path = staging.join(&file_name);
    let row_count = u64::try_from(state.rows.len())
        .context("Qwen4 sparse PLE row count exceeds u64")?;
    let expected_bytes = file_bytes(spec.row_width, row_count)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    let mut digest = Sha256::new();
    let mut written = 0u64;
    let mut write_all = |file: &mut File,
                         digest: &mut Sha256,
                         written: &mut u64,
                         bytes: &[u8]|
     -> Result<()> {
        file.write_all(bytes)?;
        digest.update(bytes);
        *written = written
            .checked_add(bytes.len() as u64)
            .context("Qwen4 sparse PLE file size overflow")?;
        Ok(())
    };
    write_all(
        &mut file,
        &mut digest,
        &mut written,
        &QWEN4_SPARSE_PLE_FILE_MAGIC,
    )?;
    write_all(
        &mut file,
        &mut digest,
        &mut written,
        &QWEN4_SPARSE_PLE_EXTENSION_VERSION.to_le_bytes(),
    )?;
    write_all(
        &mut file,
        &mut digest,
        &mut written,
        &(spec.row_width as u64).to_le_bytes(),
    )?;
    write_all(
        &mut file,
        &mut digest,
        &mut written,
        &row_count.to_le_bytes(),
    )?;
    let plane_bytes = spec
        .row_width
        .checked_mul(4)
        .context("Qwen4 sparse PLE row byte size overflow")?;
    let mut plane = vec![0u8; plane_bytes];
    let mut previous_row: Option<usize> = None;
    for (&row_id, row) in &state.rows {
        ensure!(
            row_id < spec.total_vocab_size,
            "Qwen4 sparse PLE row {row_id} is outside the {}-row layout",
            spec.total_vocab_size
        );
        if let Some(previous) = previous_row {
            ensure!(
                row_id > previous,
                "Qwen4 sparse PLE rows are not strictly ordered"
            );
        }
        previous_row = Some(row_id);
        ensure!(
            row.history_index <= history.len(),
            "Qwen4 sparse PLE row {row_id} lazy history index {} exceeds {} steps",
            row.history_index,
            history.len()
        );
        ensure!(
            row.values.len() == spec.row_width
                && row.exp_avg.len() == spec.row_width
                && row.exp_avg_sq.len() == spec.row_width,
            "Qwen4 sparse PLE row {row_id} width mismatch"
        );
        ensure!(
            row.values.iter().all(|value| value.is_finite())
                && row.exp_avg.iter().all(|value| value.is_finite())
                && row
                    .exp_avg_sq
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0),
            "Qwen4 sparse PLE row {row_id} contains invalid optimizer state"
        );
        write_all(
            &mut file,
            &mut digest,
            &mut written,
            &(row_id as u64).to_le_bytes(),
        )?;
        write_all(
            &mut file,
            &mut digest,
            &mut written,
            &(row.history_index as u64).to_le_bytes(),
        )?;
        for values in [&row.values, &row.exp_avg, &row.exp_avg_sq] {
            for (slot, value) in plane.chunks_exact_mut(4).zip(values.iter()) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
            write_all(&mut file, &mut digest, &mut written, &plane)?;
        }
    }
    ensure!(
        written == expected_bytes,
        "Qwen4 sparse PLE file wrote {written} bytes; expected {expected_bytes}"
    );
    file.flush()?;
    file.sync_all()?;
    drop(file);
    Ok(Qwen4SparsePleLayer {
        layer: spec.layer,
        parameter: spec.parameter.clone(),
        embedding_name: spec.embedding_name.clone(),
        source_shape: spec.source_shape.clone(),
        row_width: spec.row_width,
        ngram_heads: spec.ngram_heads,
        total_vocab_size: spec.total_vocab_size,
        untouched_decay: state.untouched_decay,
        history,
        file: file_name,
        bytes: written,
        sha256: super::training_checkpoint::hex_bytes(&digest.finalize()),
        row_count,
    })
}

/// Decode one sparse PLE payload in a single validated streaming pass.
///
/// The pass verifies the regular-file and size contract, hashes every byte
/// while decoding the header and rows, enforces strictly increasing in-range
/// row ids, bounded lazy history indices, finite weights/moments and
/// non-negative second moments, rejects trailing data and finally checks the
/// manifest SHA-256. Only after all of that succeeds is the host optimizer
/// state returned for the restore commit phase.
pub(super) fn decode_layer(
    checkpoint: &Path,
    layer: &Qwen4SparsePleLayer,
    optimizer_step: u32,
) -> Result<Qwen4SparseEmbeddingState> {
    validate_layer_state(layer, optimizer_step)?;
    let expected_bytes = file_bytes(layer.row_width, layer.row_count)?;
    ensure!(
        layer.bytes == expected_bytes,
        "Qwen4 sparse PLE layer {} byte size is invalid",
        layer.layer
    );
    let path = checkpoint.join(&layer.file);
    let metadata = fs::symlink_metadata(&path)
        .with_context(|| format!("Qwen4 sparse PLE file {} is missing", layer.file))?;
    ensure!(
        metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
        "Qwen4 sparse PLE file {} must be a regular file",
        layer.file
    );
    ensure!(
        metadata.len() == layer.bytes && layer.bytes == expected_bytes,
        "Qwen4 sparse PLE file {} is truncated or has the wrong size: {} bytes, expected {}",
        layer.file,
        metadata.len(),
        expected_bytes
    );
    let file = File::open(&path)
        .with_context(|| format!("opening Qwen4 sparse PLE file {}", layer.file))?;
    let mut reader = BufReader::with_capacity(READ_BUFFER_BYTES, file);
    let mut digest = Sha256::new();

    let mut header = [0u8; QWEN4_SPARSE_PLE_FILE_HEADER_BYTES as usize];
    reader.read_exact(&mut header).with_context(|| {
        format!("Qwen4 sparse PLE file {} header is truncated", layer.file)
    })?;
    digest.update(&header);
    ensure!(
        header[0..8] == QWEN4_SPARSE_PLE_FILE_MAGIC,
        "Qwen4 sparse PLE file {} has an invalid header",
        layer.file
    );
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let row_width = u64::from_le_bytes(header[12..20].try_into().unwrap());
    let row_count = u64::from_le_bytes(header[20..28].try_into().unwrap());
    ensure!(
        version == QWEN4_SPARSE_PLE_EXTENSION_VERSION
            && row_width == layer.row_width as u64
            && row_count == layer.row_count,
        "Qwen4 sparse PLE file {} header disagrees with the manifest",
        layer.file
    );

    let plane_bytes = layer
        .row_width
        .checked_mul(4)
        .context("Qwen4 sparse PLE row byte size overflow")?;
    let row_count_usize = usize::try_from(layer.row_count)
        .context("Qwen4 sparse PLE row count exceeds addressable memory")?;
    let mut rows = BTreeMap::new();
    let mut plane = if row_count_usize > 0 {
        vec![0u8; plane_bytes]
    } else {
        Vec::new()
    };
    let mut previous_row: Option<u64> = None;
    for _ in 0..row_count_usize {
        let mut record_header = [0u8; QWEN4_SPARSE_PLE_ROW_HEADER_BYTES as usize];
        reader.read_exact(&mut record_header).with_context(|| {
            format!("Qwen4 sparse PLE file {} is truncated", layer.file)
        })?;
        digest.update(&record_header);
        let row_id = u64::from_le_bytes(record_header[0..8].try_into().unwrap());
        let history_index = u64::from_le_bytes(record_header[8..16].try_into().unwrap());
        ensure!(
            row_id < layer.total_vocab_size as u64,
            "Qwen4 sparse PLE row {row_id} is outside the {}-row layout",
            layer.total_vocab_size
        );
        if let Some(previous) = previous_row {
            ensure!(
                row_id > previous,
                "Qwen4 sparse PLE contains duplicate or unordered row {row_id}"
            );
        }
        previous_row = Some(row_id);
        ensure!(
            history_index <= layer.history.len() as u64,
            "Qwen4 sparse PLE row {row_id} lazy history index {history_index} exceeds {} steps",
            layer.history.len()
        );
        let row_id_usize = usize::try_from(row_id)
            .context("Qwen4 sparse PLE row id exceeds addressable memory")?;
        let history_index_usize = usize::try_from(history_index)
            .context("Qwen4 sparse PLE history index exceeds addressable memory")?;
        let mut planes: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (plane_index, values) in planes.iter_mut().enumerate() {
            reader.read_exact(&mut plane).with_context(|| {
                format!(
                    "Qwen4 sparse PLE file {} is truncated at row {row_id}",
                    layer.file
                )
            })?;
            digest.update(&plane);
            values.reserve_exact(layer.row_width);
            for word in plane.chunks_exact(4) {
                let value = f32::from_le_bytes(word.try_into().unwrap());
                ensure!(
                    value.is_finite() && (plane_index != 2 || value >= 0.0),
                    "Qwen4 sparse PLE row {row_id} contains an invalid optimizer value"
                );
                values.push(value);
            }
        }
        let [values, exp_avg, exp_avg_sq] = planes;
        rows.insert(
            row_id_usize,
            Qwen4SparseEmbeddingRowState {
                values,
                exp_avg,
                exp_avg_sq,
                history_index: history_index_usize,
            },
        );
    }
    let mut trailing = [0u8; 1];
    ensure!(
        reader.read(&mut trailing)? == 0,
        "Qwen4 sparse PLE file {} has trailing data",
        layer.file
    );
    ensure!(
        super::training_checkpoint::hex_bytes(&digest.finalize()) == layer.sha256,
        "Qwen4 sparse PLE file {} failed SHA-256 integrity verification",
        layer.file
    );

    let history = layer
        .history
        .iter()
        .map(|entry| Qwen4SparseEmbeddingOptimizerStep {
            step: entry.step,
            hyper: AdamWHyperParams {
                lr: entry.hyper[0],
                beta1: entry.hyper[1],
                beta2: entry.hyper[2],
                eps: entry.hyper[3],
                weight_decay: entry.hyper[4],
            },
        })
        .collect();
    Ok(Qwen4SparseEmbeddingState {
        rows,
        history,
        current_row_ids: Vec::new(),
        untouched_decay: layer.untouched_decay,
    })
}

/// Decode every layer of a validated extension before any live state changes.
pub(super) fn decode_layers(
    checkpoint: &Path,
    extension: &Qwen4SparsePleManifest,
    optimizer_step: u32,
) -> Result<BTreeMap<usize, Qwen4SparseEmbeddingState>> {
    ensure!(
        !extension.layers.is_empty(),
        "Qwen4 sparse PLE extension has no layers"
    );
    let mut states = BTreeMap::new();
    for layer in &extension.layers {
        ensure!(
            !states.contains_key(&layer.layer),
            "Qwen4 sparse PLE layer {} is listed more than once",
            layer.layer
        );
        let state = decode_layer(checkpoint, layer, optimizer_step)?;
        states.insert(layer.layer, state);
    }
    Ok(states)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(step: u32, lr: f32, weight_decay: f32) -> Qwen4SparsePleStep {
        Qwen4SparsePleStep {
            step,
            hyper: [lr, 0.9, 0.99, 1.0e-8, weight_decay],
        }
    }

    #[test]
    fn history_must_be_complete_contiguous_and_ordered() -> Result<()> {
        let complete = vec![step(1, 0.01, 0.05), step(2, 0.005, 0.075), step(3, 0.002, 0.1)];
        validate_ple_history(&complete, 3)?;

        // Missing first, middle and final entries.
        for broken in [
            vec![step(2, 0.005, 0.075), step(3, 0.002, 0.1)],
            vec![step(1, 0.01, 0.05), step(3, 0.002, 0.1)],
            vec![step(1, 0.01, 0.05), step(2, 0.005, 0.075)],
        ] {
            assert!(validate_ple_history(&broken, 3).is_err(), "{broken:?}");
        }
        // Duplicate step.
        assert!(validate_ple_history(
            &[step(1, 0.01, 0.05), step(1, 0.005, 0.075), step(3, 0.002, 0.1)],
            3
        )
        .is_err());
        // Out-of-order steps.
        assert!(validate_ple_history(
            &[step(2, 0.01, 0.05), step(1, 0.005, 0.075), step(3, 0.002, 0.1)],
            3
        )
        .is_err());
        // Zero completed optimizer steps require (and accept) an empty history.
        validate_ple_history(&[], 0)?;
        assert!(validate_ple_history(&[step(0, 0.01, 0.05)], 1).is_err());
        assert!(validate_ple_history(&[step(1, 0.01, 0.05)], 2).is_err());
        assert!(validate_ple_history(&[step(1, 0.01, 0.05), step(3, 0.01, 0.05)], 2).is_err());
        // Invalid hyperparameters in a history entry.
        assert!(validate_ple_history(
            &[Qwen4SparsePleStep {
                step: 1,
                hyper: [f32::NAN, 0.9, 0.99, 1.0e-8, 0.05]
            }],
            1
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn untouched_decay_replay_uses_optimizer_fp32_order() {
        let history = vec![
            step(1, 1.0e-2, 0.05),
            step(2, 5.0e-3, 0.075),
            step(3, 2.0e-3, 0.1),
            step(4, 1.0e-3, 0.12),
        ];
        // The optimizer multiplies 1 - lr * wd sequentially in FP32.
        let mut expected = 1.0_f32;
        for entry in &history {
            expected *= 1.0_f32 - entry.hyper[0] * entry.hyper[4];
        }
        let actual = replay_untouched_decay(&history);
        assert_eq!(actual.to_bits(), expected.to_bits());
        assert_eq!(replay_untouched_decay(&[]).to_bits(), 1.0_f32.to_bits());
    }
}
