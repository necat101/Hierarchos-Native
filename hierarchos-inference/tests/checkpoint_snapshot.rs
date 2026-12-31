//! Deterministic controls for the validation-to-load contract.
//!
//! The loader consumes the bytes that admission validated, through a private
//! per-job snapshot. These controls mutate the source package between admission
//! and materialization at fixed points, then check the bytes the loader path
//! actually receives. No test relies on a timing window: every mutation happens
//! at a controlled step between calls.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use hierarchos_inference::package::{
    admit_safetensors_file, admit_safetensors_file_cancellable, inspect_safetensors_file,
    inspect_safetensors_file_cancellable, PackageSnapshot, SnapshotRequest,
};
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};

const LIMIT: u64 = 64 << 20;
const CONFIG: &[u8] = br#"{"model_type":"llama","vocab_size":64}"#;
const TOKENIZER: &[u8] = br#"{"version":"1.0","model":{"type":"BPE"}}"#;

static WORKSPACE_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Workspace {
    root: PathBuf,
}

impl Workspace {
    fn new(label: &str) -> Self {
        let sequence = WORKSPACE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "hierarchos-snapshot-{}-{}-{}",
            std::process::id(),
            label,
            sequence
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("workspace root");
        Self { root }
    }

    fn package(&self, label: &str) -> PathBuf {
        let dir = self.root.join(label);
        fs::create_dir_all(&dir).expect("package dir");
        dir
    }

    fn leftovers(&self) -> Vec<String> {
        fs::read_dir(&self.root)
            .expect("read workspace")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".hierarchos-load-"))
            .collect()
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Independent fixture builder: 8-byte little-endian header length, JSON
/// header and little-endian FP32 data.
fn safetensors_bytes(name: &str, values: &[f32]) -> Vec<u8> {
    let header = format!(
        "{{\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        name,
        values.len(),
        values.len() * 4
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    for value in values {
        file.extend_from_slice(&value.to_le_bytes());
    }
    file
}

fn tensor_words(bytes: &[u8]) -> Vec<u32> {
    let tensors = SafeTensors::deserialize(bytes).expect("snapshot parses as SafeTensors");
    let view = tensors.tensor("a").expect("tensor a");
    view.data()
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("four bytes")))
        .collect()
}

/// Every mutation that can happen to a package path after admission. None of
/// them may change what the loader consumes from the snapshot.
#[derive(Clone, Copy)]
enum Mutation {
    ReplacePath,
    HeaderBytes,
    TensorBytes,
    Truncate,
    SameLengthHeader,
    SameLengthTensor,
}

const MUTATIONS: [Mutation; 6] = [
    Mutation::ReplacePath,
    Mutation::HeaderBytes,
    Mutation::TensorBytes,
    Mutation::Truncate,
    Mutation::SameLengthHeader,
    Mutation::SameLengthTensor,
];

fn mutate(path: &Path, original: &[u8], mutation: Mutation) {
    let header_len = u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
    let mut changed = original.to_vec();
    match mutation {
        Mutation::ReplacePath => {
            // A different, valid checkpoint moved over the same path.
            let replacement = safetensors_bytes("a", &[9.0, 9.0, 9.0, 9.0]);
            fs::write(path, replacement).unwrap();
        }
                Mutation::HeaderBytes => {
            // Same length, still parseable: the tensor name inside the JSON
            // header changes from "a" to "b".
            let name_at = 8 + original[8..8 + header_len]
                .windows(3)
                .position(|w| w == b"\"a\"")
                .unwrap()
                + 1;
            changed[name_at] = b'b';
            fs::write(path, changed).unwrap();
        }
        Mutation::TensorBytes => {
            let last = changed.len() - 1;
            changed[last] ^= 0x40;
            fs::write(path, changed).unwrap();
        }
        Mutation::Truncate => {
            changed.truncate(changed.len() / 2);
            fs::write(path, changed).unwrap();
        }
        Mutation::SameLengthHeader => {
            let name_at = 8 + original[8..8 + header_len]
                .windows(3)
                .position(|w| w == b"\"a\"")
                .unwrap() + 1;
            changed[name_at] = b'c';
            fs::write(path, changed).unwrap();
        }
        Mutation::SameLengthTensor => {
            let target = changed.len() - 4;
            changed[target] ^= 0x01;
            fs::write(path, changed).unwrap();
        }
    }
    assert!(fs::metadata(path).is_ok());
}

#[test]
fn snapshot_loads_admitted_bytes_after_every_source_mutation() {
    let original = safetensors_bytes("a", &[1.0, 2.0, 3.0, 4.0]);
    let original_digest = digest(&original);
    let original_words = tensor_words(&original);
    for mutation in MUTATIONS {
        let workspace = Workspace::new("mutations");
        let dir = workspace.package("pkg");
        let model = dir.join("model.safetensors");
        fs::write(&model, &original).unwrap();
        fs::write(dir.join("config.json"), CONFIG).unwrap();
        fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();

        let admitted = admit_safetensors_file(&model, LIMIT).expect("admission");
        assert_eq!(admitted.digest, original_digest);
        assert_eq!(admitted.bytes, original);
        assert_eq!(admitted.tensors, 1);

        // The source is mutated after validation and before materialization.
        mutate(&model, &original, mutation);
        assert_ne!(fs::read(&model).unwrap_or_default(), original, "mutation took effect");

        let request = SnapshotRequest {
            source_dir: &dir,
            model_bytes: &admitted.bytes,
            model_digest: &admitted.digest,
            config_name: "config.json",
            config_bytes: CONFIG,
            config_digest: &digest(CONFIG),
            tokenizer_digest: Some(&digest(TOKENIZER)),
        };
        let snapshot = PackageSnapshot::materialize(request, &|| false).expect("snapshot");
        assert_eq!(snapshot.digest(), original_digest);
        let loaded = fs::read(snapshot.dir().join("model.safetensors")).unwrap();
        assert_eq!(loaded, original, "loader consumes admitted bytes");
        assert_eq!(digest(&loaded), original_digest);
        assert_eq!(tensor_words(&loaded), original_words);
        assert_eq!(fs::read(snapshot.dir().join("config.json")).unwrap(), CONFIG);
        assert_eq!(
            fs::read(snapshot.dir().join("tokenizer.json")).unwrap(),
            TOKENIZER
        );
        let snapshot_dir = snapshot.dir().to_path_buf();
        drop(snapshot);
        assert!(!snapshot_dir.exists(), "snapshot is removed on drop");
        assert!(workspace.leftovers().is_empty());
    }
}

#[test]
fn config_mutation_after_admission_does_not_change_the_loaded_config() {
    let workspace = Workspace::new("config");
    let dir = workspace.package("pkg");
    let original = safetensors_bytes("a", &[1.0, 2.0]);
    fs::write(dir.join("model.safetensors"), &original).unwrap();
    let config = br#"{"model_type":"llama","vocab_size":64,"hidden_size":8}"#;
    fs::write(dir.join("config.json"), config).unwrap();
    let admitted = admit_safetensors_file(&dir.join("model.safetensors"), LIMIT).unwrap();
    let config_digest = digest(config);
    // The config changes to different bytes of the same length after admission.
    let mut changed = config.to_vec();
    let target = changed.len() - 2;
    changed[target] = b'9';
    fs::write(dir.join("config.json"), &changed).unwrap();
    assert_ne!(digest(&changed), config_digest);
    let request = SnapshotRequest {
        source_dir: &dir,
        model_bytes: &admitted.bytes,
        model_digest: &admitted.digest,
        config_name: "config.json",
        config_bytes: config,
        config_digest: &config_digest,
        tokenizer_digest: None,
    };
    let snapshot = PackageSnapshot::materialize(request, &|| false).unwrap();
    assert_eq!(fs::read(snapshot.dir().join("config.json")).unwrap(), config);
}

#[test]
fn tokenizer_change_after_admission_is_refused_and_leaves_no_snapshot() {
    let workspace = Workspace::new("tokenizer");
    let dir = workspace.package("pkg");
    let original = safetensors_bytes("a", &[1.0, 2.0]);
    fs::write(dir.join("model.safetensors"), &original).unwrap();
    fs::write(dir.join("config.json"), CONFIG).unwrap();
    fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
    let admitted = admit_safetensors_file(&dir.join("model.safetensors"), LIMIT).unwrap();
    let config_digest = digest(CONFIG);
    let tokenizer_digest = digest(TOKENIZER);
    // Replace the tokenizer with one of the same length.
    let mut changed = TOKENIZER.to_vec();
    changed[2] = b'2';
    fs::write(dir.join("tokenizer.json"), &changed).unwrap();
    let request = SnapshotRequest {
        source_dir: &dir,
        model_bytes: &admitted.bytes,
        model_digest: &admitted.digest,
        config_name: "config.json",
        config_bytes: CONFIG,
        config_digest: &config_digest,
        tokenizer_digest: Some(&tokenizer_digest),
    };
    let error = PackageSnapshot::materialize(request, &|| false).unwrap_err();
    assert!(
        error.to_string().contains("tokenizer changed after validation"),
        "{error}"
    );
    assert!(workspace.leftovers().is_empty(), "failed snapshot removed");
    // Retry after the asset is restored succeeds and carries admitted bytes.
    fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
    let request = SnapshotRequest {
        source_dir: &dir,
        model_bytes: &admitted.bytes,
        model_digest: &admitted.digest,
        config_name: "config.json",
        config_bytes: CONFIG,
        config_digest: &config_digest,
        tokenizer_digest: Some(&tokenizer_digest),
    };
    let snapshot = PackageSnapshot::materialize(request, &|| false).unwrap();
    assert_eq!(
        fs::read(snapshot.dir().join("tokenizer.json")).unwrap(),
        TOKENIZER
    );
}

#[test]
fn admission_refuses_metadata_expansion_on_the_loading_path() {
    let workspace = Workspace::new("expansion");
    let dir = workspace.package("pkg");
    let model = dir.join("model.safetensors");
    // A format-valid header with 70,000 empty tensors, refused before the
    // dependency builds its index.
    let mut header = String::from("{");
    for index in 0..70_000usize {
        if index > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"t{index}\":{{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}"
        ));
    }
    header.push('}');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    fs::write(&model, &file).unwrap();
    let error = admit_safetensors_file(&model, LIMIT).unwrap_err();
    assert!(
        error.to_string().contains("admission limit reached")
            || error.to_string().contains("admission limit is"),
        "{error}"
    );
    // The streaming path refuses the same bytes too.
    assert!(inspect_safetensors_file(&model, LIMIT).is_err());
    // The maintained parser is the oracle: it accepts this format-valid file.
    assert!(SafeTensors::read_metadata(&file).is_ok());
}

#[test]
fn admission_refuses_an_oversized_header_claim_on_the_loading_path() {
    let workspace = Workspace::new("header-cap");
    let dir = workspace.package("pkg");
    let model = dir.join("model.safetensors");
    let mut file = (9u64 << 20).to_le_bytes().to_vec();
    file.extend_from_slice(b"{}");
    fs::write(&model, &file).unwrap();
    let error = admit_safetensors_file(&model, LIMIT).unwrap_err();
    assert!(error.to_string().contains("exceeds the admission limit"), "{error}");
}

#[test]
fn cancellation_during_validation_stops_before_the_result() {
    let workspace = Workspace::new("cancel-validation");
    let dir = workspace.package("pkg");
    let model = dir.join("model.safetensors");
    // 512 KiB of tensor data gives the streaming loop several chunks.
    let values: Vec<f32> = (0..131_072).map(|index| index as f32).collect();
    fs::write(&model, safetensors_bytes("a", &values)).unwrap();
    let calls = AtomicUsize::new(0);
    let cancelled = || calls.fetch_add(1, Ordering::Relaxed) >= 3;
    let error = admit_safetensors_file_cancellable(&model, LIMIT, &cancelled).unwrap_err();
    assert!(error.to_string().contains("cancelled"), "{error}");
    let calls = AtomicUsize::new(0);
    let cancelled = || calls.fetch_add(1, Ordering::Relaxed) >= 3;
    let error = inspect_safetensors_file_cancellable(&model, LIMIT, &cancelled).unwrap_err();
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert!(workspace.leftovers().is_empty());
}

#[test]
fn cancellation_during_materialization_cleans_up_at_every_step() {
    let original = safetensors_bytes("a", &[1.0, 2.0, 3.0, 4.0]);
    // A tokenizer larger than one streaming chunk so a check lands mid-copy.
    let mut tokenizer = TOKENIZER.to_vec();
    tokenizer.resize(200_000, b' ');
    for threshold in 1..=12 {
        let workspace = Workspace::new("cancel-materialize");
        let dir = workspace.package("pkg");
        fs::write(dir.join("model.safetensors"), &original).unwrap();
        fs::write(dir.join("config.json"), CONFIG).unwrap();
        fs::write(dir.join("tokenizer.json"), &tokenizer).unwrap();
        let admitted = admit_safetensors_file(&dir.join("model.safetensors"), LIMIT).unwrap();
        let config_digest = digest(CONFIG);
        let tokenizer_digest = digest(&tokenizer);
        let calls = AtomicUsize::new(0);
        let cancelled = || calls.fetch_add(1, Ordering::Relaxed) >= threshold;
        let request = SnapshotRequest {
            source_dir: &dir,
            model_bytes: &admitted.bytes,
            model_digest: &admitted.digest,
            config_name: "config.json",
            config_bytes: CONFIG,
            config_digest: &config_digest,
            tokenizer_digest: Some(&tokenizer_digest),
        };
        match PackageSnapshot::materialize(request, &cancelled) {
            Ok(snapshot) => {
                // Cancellation arrived after every bounded step completed.
                assert!(calls.load(Ordering::Relaxed) <= threshold + 1);
                drop(snapshot);
            }
            Err(error) => assert!(error.to_string().contains("cancelled"), "{error}"),
        }
        assert!(
            workspace.leftovers().is_empty(),
            "no snapshot directory remains after threshold {threshold}"
        );
    }
}

#[test]
fn failed_load_cleans_the_snapshot_and_a_retry_succeeds() {
    let workspace = Workspace::new("partial-load");
    let dir = workspace.package("pkg");
    let original = safetensors_bytes("a", &[1.0, 2.0, 3.0, 4.0]);
    fs::write(dir.join("model.safetensors"), &original).unwrap();
    fs::write(dir.join("config.json"), CONFIG).unwrap();
    let config_digest = digest(CONFIG);
    let config_name = "config.json";

    // A simulated loader that fails after partial allocation.
    let result: Result<(), String> = (|| {
        let admitted = admit_safetensors_file(&dir.join("model.safetensors"), LIMIT)
            .map_err(|e| e.to_string())?;
        let request = SnapshotRequest {
            source_dir: &dir,
            model_bytes: &admitted.bytes,
            model_digest: &admitted.digest,
            config_name,
            config_bytes: CONFIG,
            config_digest: &config_digest,
            tokenizer_digest: None,
        };
        let snapshot = PackageSnapshot::materialize(request, &|| false).map_err(|e| e.to_string())?;
        let partial: Vec<u8> = Vec::with_capacity(1 << 20);
        assert!(partial.capacity() >= 1 << 20);
        let _ = (snapshot.dir(), partial);
        Err("simulated partial Vulkan allocation".to_string())
    })();
    assert!(result.is_err());
    assert!(workspace.leftovers().is_empty(), "failed load removed its snapshot");

    // Retry with the same source succeeds and consumes the admitted bytes.
    let admitted = admit_safetensors_file(&dir.join("model.safetensors"), LIMIT).unwrap();
    let request = SnapshotRequest {
        source_dir: &dir,
        model_bytes: &admitted.bytes,
        model_digest: &admitted.digest,
        config_name,
        config_bytes: CONFIG,
        config_digest: &config_digest,
        tokenizer_digest: None,
    };
    let snapshot = PackageSnapshot::materialize(request, &|| false).unwrap();
    assert_eq!(
        fs::read(snapshot.dir().join("model.safetensors")).unwrap(),
        original
    );
    let snapshot_dir = snapshot.dir().to_path_buf();
    drop(snapshot);
    assert!(!snapshot_dir.exists());
}

#[test]
fn refused_admission_leaves_no_state_and_a_valid_retry_succeeds() {
    let workspace = Workspace::new("retry");
    let dir = workspace.package("pkg");
    let model = dir.join("model.safetensors");
    let original = safetensors_bytes("a", &[1.0, 2.0, 3.0, 4.0]);
    // A copy with a torn tail is refused by admission.
    let mut torn = original.clone();
    torn.push(0);
    fs::write(&model, &torn).unwrap();
    assert!(admit_safetensors_file(&model, LIMIT).is_err());
    assert!(workspace.leftovers().is_empty());
    // Restoring the valid file admits again.
    fs::write(&model, &original).unwrap();
    let admitted = admit_safetensors_file(&model, LIMIT).unwrap();
    assert_eq!(admitted.digest, digest(&original));
    assert_eq!(admitted.bytes, original);
}

#[cfg(unix)]
#[test]
fn snapshot_directory_and_files_are_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let workspace = Workspace::new("permissions");
    let dir = workspace.package("pkg");
    let original = safetensors_bytes("a", &[1.0, 2.0]);
    fs::write(dir.join("model.safetensors"), &original).unwrap();
    fs::write(dir.join("config.json"), CONFIG).unwrap();
    let admitted = admit_safetensors_file(&dir.join("model.safetensors"), LIMIT).unwrap();
    let config_digest = digest(CONFIG);
    let request = SnapshotRequest {
        source_dir: &dir,
        model_bytes: &admitted.bytes,
        model_digest: &admitted.digest,
        config_name: "config.json",
        config_bytes: CONFIG,
        config_digest: &config_digest,
        tokenizer_digest: None,
    };
    let snapshot = PackageSnapshot::materialize(request, &|| false).unwrap();
    let mode = fs::metadata(snapshot.dir()).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700);
    for name in ["model.safetensors", "config.json"] {
        let mode = fs::metadata(snapshot.dir().join(name))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "{name}");
    }
}
