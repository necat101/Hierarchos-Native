#![recursion_limit = "512"]

//! Pure-Rust inference for Hierarchos.
//!
//! The first runtime contract deliberately targets the corrected coherent-v9
//! learned function and FP32 weights.  It has no Python, PyTorch, BLAS, CUDA, or
//! C/C++ runtime dependency, which keeps the core suitable for desktop and
//! future Android embedding.

mod bootstrap;
mod error;
pub mod forward_schema;
mod math;
mod model;
pub mod package;
mod rosa;
mod rwkv;
mod sampler;
pub mod session_cache;

pub use rwkv::rwkv_cell_step;

/// The same reduction as Matrix::matvec, for the Android head oracle.
#[cfg(target_os = "android")]
pub fn projection_dot(weights: &[f32], row: &[f32]) -> f32 {
    assert_eq!(weights.len(), row.len());
    math::dot(weights, row)
}
mod weights;

pub use bootstrap::{initialize_model_package, NativeBootstrapConfig};
pub use error::{Error, Result};
pub use math::{exp32, ln_1p32, powf32, tanh32, TRANSCENDENTAL_POLICY};
pub use model::{
    HierarchosModel, ModelConfig, RuntimeRwkvStateSnapshot, RuntimeState, RuntimeStateSnapshot,
    StageTrace, RUNTIME_STATE_INTERCHANGE_KIND, RUNTIME_STATE_INTERCHANGE_SCHEMA_VERSION,
    RWKV_V8_MATRIX_PACKED_LAYOUT,
};
pub use rosa::{RosaState, RosaStateSnapshot, RosaTransitionSnapshot};
pub use package::{
    admit_safetensors_file, admit_safetensors_file_cancellable, inspect_safetensors_file,
    inspect_safetensors_file_cancellable, inspect_safetensors_metadata,
    inspect_safetensors_metadata_cancellable, checked_fp32_total, AdmittedCheckpoint,
    CheckpointStamp, PackageInspection, PackageSnapshot, SnapshotLookup, SnapshotRequest,
    VerifiedSnapshotCache, VERIFIED_SNAPSHOT_CACHE_MAX_BYTES,
};
pub use sampler::{Sampler, SamplingConfig};
pub use session_cache::{CacheLookup, SessionCache};
