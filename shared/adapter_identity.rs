//! Shared adapter identity for Desktop Studio and Android Studio.
//!
//! Both applications write the same portable `adapter_identity.json` next to
//! every exported LoRA adapter. It carries the full base-model identity
//! (architecture, weights, configuration, tokenizer and optional tokenizer
//! configuration digests), the adapter format version, rank, scaling, target
//! modules, tensor shapes digest and the SHA-256 of both adapter files. Android
//! Studio also writes a legacy `android.json` beside its training checkpoints;
//! the verifier still accepts that file for older checkpoints, but it must
//! prove the same mandatory base-model identity. An adapter with neither file
//! is rejected: equal tensor shapes never establish provenance.
//!
//! `adapter_identity.json` never replaces the base-model comparison. It makes
//! the comparison identical on both platforms and portable between them.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

pub const IDENTITY_FILE: &str = "adapter_identity.json";
pub const LEGACY_ANDROID_FILE: &str = "android.json";
pub const FORMAT: &str = "hierarchos-peft-lora-v1";
pub const KIND: &str = "hierarchos-adapter-identity";
pub const SCHEMA: u64 = 1;
const MAX_HEADER_BYTES: u64 = 64 << 20;

/// Base-model identity shared by both Studio platforms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseIdentity {
    pub architecture: String,
    pub weights: String,
    pub config: String,
    pub tokenizer: String,
    pub tokenizer_config: Option<String>,
}

impl BaseIdentity {
    /// Read the identity from an Android package metadata object or from the
    /// serialized identity stored in a desktop checkpoint record.
    pub fn from_package(package: &Value) -> Result<Self> {
        let text = |key: &str| -> Result<String> {
            package
                .get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .with_context(|| format!("Base identity is missing {key}"))
        };
        Ok(Self {
            architecture: text("architecture")?,
            weights: text("weights")?,
            config: text("config")?,
            tokenizer: text("tokenizer")?,
            tokenizer_config: package
                .get("tokenizerConfig")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        })
    }
    pub fn to_json(&self) -> Value {
        let mut out = json!({
            "architecture": self.architecture,
            "weights": self.weights,
            "config": self.config,
            "tokenizer": self.tokenizer,
        });
        if let Some(tc) = &self.tokenizer_config {
            out["tokenizerConfig"] = json!(tc);
        }
        out
    }
    fn from_json(value: &Value) -> Option<Self> {
        let text = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_owned);
        let identity = Self {
            architecture: text("architecture")?,
            weights: text("weights")?,
            config: text("config")?,
            tokenizer: text("tokenizer")?,
            tokenizer_config: text("tokenizerConfig"),
        };
        if identity.weights.is_empty() || identity.config.is_empty() || identity.tokenizer.is_empty() {
            return None;
        }
        Some(identity)
    }
    /// Compare with a package metadata object. The same rule applies to the
    /// portable identity file and to legacy `android.json` records.
    pub fn matches_package(&self, package: &Value) -> bool {
        let field = |key: &str| package.get(key).and_then(Value::as_str);
        field("weights") == Some(self.weights.as_str())
            && field("config") == Some(self.config.as_str())
            && field("tokenizer") == Some(self.tokenizer.as_str())
            && field("architecture").map_or(true, |a| a == self.architecture)
            && match &self.tokenizer_config {
                Some(tc) => field("tokenizerConfig") == Some(tc.as_str()),
                None => field("tokenizerConfig").map_or(true, |v| v.is_empty()),
            }
    }
}

fn hash_file(path: &Path) -> Result<(String, u64)> {
    let mut file = File::open(path).with_context(|| format!("Open {}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.checked_add(n as u64).context("Adapter size overflow")?;
        digest.update(&buf[..n]);
    }
    Ok((format!("{:x}", digest.finalize()), total))
}

/// Tensor inventory of a SafeTensors adapter: count and a canonical digest of
/// every tensor name, dtype and shape. No tensor values are loaded.
fn adapter_tensors(path: &Path) -> Result<(usize, String)> {
    let mut file = File::open(path).with_context(|| format!("Open {}", path.display()))?;
    let total = file.metadata()?.len();
    let mut len = [0u8; 8];
    file.read_exact(&mut len)
        .context("Adapter SafeTensors file is truncated")?;
    let header_bytes = u64::from_le_bytes(len);
    if header_bytes == 0 || header_bytes > MAX_HEADER_BYTES || header_bytes + 8 > total {
        bail!("Adapter SafeTensors header length is invalid");
    }
    let mut header = vec![0u8; header_bytes as usize];
    file.read_exact(&mut header)
        .context("Adapter SafeTensors header is truncated")?;
    let tensors: serde_json::Map<String, Value> =
        serde_json::from_slice(&header).context("Adapter SafeTensors header is invalid")?;
    let mut shapes = BTreeMap::new();
    for (name, entry) in &tensors {
        if name == "__metadata__" {
            continue;
        }
        let dtype = entry
            .get("dtype")
            .and_then(Value::as_str)
            .context("Adapter tensor dtype is missing")?;
        let dims = entry
            .get("shape")
            .and_then(Value::as_array)
            .context("Adapter tensor shape is missing")?
            .iter()
            .map(|v| v.as_u64().context("Adapter tensor dimension is invalid"))
            .collect::<Result<Vec<_>>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .context("Adapter tensor offsets are missing")?;
        if offsets.len() != 2
            || offsets
                .iter()
                .any(|v| v.as_u64().map_or(true, |o| o + 8 + header_bytes > total))
        {
            bail!("Adapter tensor offsets exceed the file");
        }
        shapes.insert(name.clone(), (dtype.to_owned(), dims));
    }
    if shapes.is_empty() {
        bail!("Adapter has no tensors");
    }
    let mut digest = Sha256::new();
    for (name, (dtype, dims)) in &shapes {
        digest.update(format!("{name}:{dtype}:{dims:?}\n").as_bytes());
    }
    Ok((shapes.len(), format!("{:x}", digest.finalize())))
}

/// Adapter configuration summary read from `adapter_config.json`.
struct AdapterConfig {
    rank: u64,
    alpha: u64,
    targets: Vec<String>,
}

fn adapter_config(dir: &Path) -> Result<AdapterConfig> {
    let path = dir.join("adapter_config.json");
    let bytes = fs::read(&path)
        .with_context(|| format!("decoding {}: missing or unreadable", path.display()))?;
    if bytes.len() > (4 << 20) {
        bail!("adapter_config.json is too large");
    }
    let value: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("decoding {}", path.display()))?;
    let rank = value
        .get("r")
        .and_then(Value::as_u64)
        .filter(|r| (1..=1024).contains(r))
        .with_context(|| format!("decoding {}: missing field `r`", path.display()))?;
    let alpha = value
        .get("lora_alpha")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| rank * 2);
    let targets = match value.get("target_modules") {
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| v.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .context("adapter_config.json target_modules must be strings")?,
        Some(Value::String(one)) => vec![one.clone()],
        _ => bail!("decoding {}: missing field `target_modules`", path.display()),
    };
    if targets.is_empty() {
        bail!("adapter_config.json has no target modules");
    }
    Ok(AdapterConfig {
        rank,
        alpha,
        targets,
    })
}

/// Write the portable identity file for an adapter directory. Both files and
/// the adapter configuration must already be present and valid.
pub fn write(dir: &Path, base: &BaseIdentity) -> Result<Value> {
    let config = adapter_config(dir)?;
    let config_path = dir.join("adapter_config.json");
    let weights_path = dir.join("adapter_model.safetensors");
    if !weights_path.is_file() {
        bail!("Adapter is missing adapter_model.safetensors");
    }
    let (config_sha, _) = hash_file(&config_path)?;
    let (weights_sha, weights_bytes) = hash_file(&weights_path)?;
    let (tensors, shapes) = adapter_tensors(&weights_path)?;
    let identity = json!({
        "schema": SCHEMA,
        "kind": KIND,
        "format": FORMAT,
        "base": base.to_json(),
        "adapter": {
            "configSha256": config_sha,
            "weightsSha256": weights_sha,
            "bytes": weights_bytes,
            "tensors": tensors,
            "shapesSha256": shapes,
            "rank": config.rank,
            "alpha": config.alpha,
            "targetModules": config.targets,
        }
    });
    let path = dir.join(IDENTITY_FILE);
    let stage = dir.join(format!(".{IDENTITY_FILE}.part"));
    fs::write(&stage, serde_json::to_vec_pretty(&identity)?)
        .with_context(|| format!("Write {}", stage.display()))?;
    fs::rename(&stage, &path).with_context(|| format!("Publish {}", path.display()))?;
    Ok(identity)
}

/// Verify an adapter directory against the selected base model.
///
/// `adapter_identity.json` is authoritative when present and binds both adapter
/// files and the full base identity. Legacy `android.json` checkpoints must
/// still carry the base package identity; the adapter files are still parsed
/// and validated. Missing identity is always an error.
pub fn verify(dir: &Path, base: &BaseIdentity) -> Result<Value> {
    // Use the one authoritative marker gate: marker present rejects, marker
    // definitely absent continues, and unexpected stat errors fail closed.
    // External PEFT adapters without a Studio marker continue to validate
    // through the same identity rules as before.
    hierarchos_vulkan::training_session::ensure_publication_committed(dir)?;
    let config = adapter_config(dir)?;
    let config_path = dir.join("adapter_config.json");
    let weights_path = dir.join("adapter_model.safetensors");
    if !weights_path.is_file() {
        bail!("Adapter is missing adapter_model.safetensors");
    }
    let (tensors, shapes) = adapter_tensors(&weights_path)?;
    let (config_sha, _) = hash_file(&config_path)?;
    let (weights_sha, weights_bytes) = hash_file(&weights_path)?;
    let portable = dir.join(IDENTITY_FILE);
    if portable.is_file() {
        let bytes = fs::read(&portable).with_context(|| format!("Read {}", portable.display()))?;
        if bytes.is_empty() || bytes.len() > (1 << 20) {
            bail!("Adapter identity metadata is invalid");
        }
        let identity: Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("Adapter identity metadata {} is invalid", IDENTITY_FILE))?;
        if identity.get("schema").and_then(Value::as_u64) != Some(SCHEMA)
            || identity.get("kind").and_then(Value::as_str) != Some(KIND)
            || identity.get("format").and_then(Value::as_str) != Some(FORMAT)
        {
            bail!("Adapter identity metadata has an unsupported format");
        }
        let recorded = identity
            .get("base")
            .and_then(BaseIdentity::from_json)
            .context("Adapter identity metadata is missing the base-model identity")?;
        if &recorded != base {
            bail!("Adapter was trained against a different base model.");
        }
        let adapter = identity
            .get("adapter")
            .context("Adapter identity metadata is missing adapter details")?;
        let expect = |key: &str| adapter.get(key);
        if expect("configSha256").and_then(Value::as_str) != Some(config_sha.as_str())
            || expect("weightsSha256").and_then(Value::as_str) != Some(weights_sha.as_str())
            || expect("bytes").and_then(Value::as_u64) != Some(weights_bytes)
            || expect("tensors").and_then(Value::as_u64) != Some(tensors as u64)
            || expect("shapesSha256").and_then(Value::as_str) != Some(shapes.as_str())
            || expect("rank").and_then(Value::as_u64) != Some(config.rank)
            || expect("alpha").and_then(Value::as_u64) != Some(config.alpha)
            || expect("targetModules").and_then(Value::as_array).map(|a| {
                a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(",")
            }) != Some(config.targets.join(","))
        {
            bail!("Adapter identity metadata does not match the adapter files.");
        }
        return Ok(json!({
            "identity": IDENTITY_FILE,
            "format": FORMAT,
            "legacy": false,
            "tensors": tensors,
            "rank": config.rank,
            "alpha": config.alpha,
            "targetModules": config.targets,
            "weightsSha256": weights_sha,
            "baseMatched": true,
        }));
    }
    let legacy = dir.join(LEGACY_ANDROID_FILE);
    if legacy.is_file() {
        let bytes = fs::read(&legacy).with_context(|| format!("Read {}", legacy.display()))?;
        if bytes.is_empty() || bytes.len() > (4 << 20) {
            bail!("Adapter identity metadata is invalid");
        }
        let prior: Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("Adapter identity metadata {} is invalid", LEGACY_ANDROID_FILE))?;
        let package = prior
            .get("package")
            .context("Adapter identity metadata is missing its package identity")?;
        if !base.matches_package(package) {
            bail!("Adapter was trained against a different base model.");
        }
        return Ok(json!({
            "identity": LEGACY_ANDROID_FILE,
            "format": FORMAT,
            "legacy": true,
            "tensors": tensors,
            "rank": config.rank,
            "alpha": config.alpha,
            "targetModules": config.targets,
            "weightsSha256": weights_sha,
            "baseMatched": true,
        }));
    }
    bail!(
        "Adapter identity metadata (adapter_identity.json or android.json) is missing. Import a checkpoint ZIP exported by Android Studio or Desktop Studio."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> BaseIdentity {
        BaseIdentity {
            architecture: "gpt2".into(),
            weights: "a".repeat(64),
            config: "b".repeat(64),
            tokenizer: "c".repeat(64),
            tokenizer_config: None,
        }
    }
    fn fixture(dir: &Path) -> BaseIdentity {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("adapter_config.json"),
            br#"{"r":2,"lora_alpha":4,"target_modules":["c_attn"]}"#,
        )
        .unwrap();
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 4]);
        fs::write(dir.join("adapter_model.safetensors"), bytes).unwrap();
        base()
    }
    fn dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hierarchos-adapter-identity-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn portable_identity_verifies_and_rejects_tamper_and_mismatch() {
        let d = dir("portable");
        let base = fixture(&d);
        let written = write(&d, &base).unwrap();
        assert_eq!(written["format"], FORMAT);
        assert_eq!(written["adapter"]["rank"], 2);
        assert_eq!(written["adapter"]["alpha"], 4);
        assert_eq!(written["adapter"]["tensors"], 1);
        let summary = verify(&d, &base).unwrap();
        assert_eq!(summary["identity"], IDENTITY_FILE);
        assert_eq!(summary["legacy"], false);
        assert_eq!(summary["baseMatched"], true);
        // A different base identity is rejected through the portable file.
        let mut other = base.clone();
        other.weights = "d".repeat(64);
        let err = verify(&d, &other).unwrap_err().to_string();
        assert!(err.contains("different base model"), "{err}");
        // A tampered weight byte is rejected by the recorded file digest.
        let path = d.join("adapter_model.safetensors");
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, bytes).unwrap();
        let err = verify(&d, &base).unwrap_err().to_string();
        assert!(err.contains("does not match the adapter files"), "{err}");
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn legacy_android_identity_is_checked_and_missing_identity_is_rejected() {
        let d = dir("legacy");
        let base = fixture(&d);
        // No identity file at all: rejected, never trusted by tensor shape.
        let err = verify(&d, &base).unwrap_err().to_string();
        assert!(err.contains("missing"), "{err}");
        fs::write(
            d.join(LEGACY_ANDROID_FILE),
            serde_json::to_vec(&json!({"package": base.to_json()})).unwrap(),
        )
        .unwrap();
        let summary = verify(&d, &base).unwrap();
        assert_eq!(summary["identity"], LEGACY_ANDROID_FILE);
        assert_eq!(summary["legacy"], true);
        let mut other = base.clone();
        other.tokenizer = "e".repeat(64);
        let err = verify(&d, &other).unwrap_err().to_string();
        assert!(err.contains("different base model"), "{err}");
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn portable_identity_rejects_missing_corrupt_and_mismatched_metadata() {
        let d = dir("strict-portable");
        let base = fixture(&d);
        // Missing portable identity (and no legacy file) is rejected.
        let err = verify(&d, &base).unwrap_err().to_string();
        assert!(err.contains("missing"), "{err}");
        write(&d, &base).unwrap();
        verify(&d, &base).unwrap();
        // Corrupt identity JSON is rejected.
        let portable = d.join(IDENTITY_FILE);
        let good = fs::read(&portable).unwrap();
        fs::write(&portable, b"{").unwrap();
        let err = format!("{:#}", verify(&d, &base).unwrap_err());
        assert!(err.contains("invalid"), "{err}");
        fs::write(&portable, &good).unwrap();
        // Identity that disagrees with the adapter files is rejected.
        fs::write(
            d.join("adapter_config.json"),
            br#"{"r":3,"lora_alpha":4,"target_modules":["c_attn"]}"#,
        )
        .unwrap();
        let err = verify(&d, &base).unwrap_err().to_string();
        assert!(err.contains("does not match the adapter files"), "{err}");
        fs::write(
            d.join("adapter_config.json"),
            br#"{"r":2,"lora_alpha":4,"target_modules":["c_attn"]}"#,
        )
        .unwrap();
        verify(&d, &base).unwrap();
        // Missing required adapter tensor file is rejected.
        let weights = d.join("adapter_model.safetensors");
        let saved_weights = fs::read(&weights).unwrap();
        fs::remove_file(&weights).unwrap();
        let err = verify(&d, &base).unwrap_err().to_string();
        assert!(err.contains("missing adapter_model.safetensors"), "{err}");
        // SafeTensor with no tensors is rejected (missing required tensors).
        let empty_header = br#"{}"#;
        let mut empty = (empty_header.len() as u64).to_le_bytes().to_vec();
        empty.extend_from_slice(empty_header);
        fs::write(&weights, &empty).unwrap();
        let err = verify(&d, &base).unwrap_err().to_string();
        assert!(err.contains("no tensors"), "{err}");
        fs::write(&weights, &saved_weights).unwrap();
        verify(&d, &base).unwrap();
        // Pending-publication marker rejection is covered once by the shared
        // gate test in hierarchos-vulkan::training_session; `verify` calls it
        // directly for every adapter directory.
        let _ = fs::remove_dir_all(d);
    }
}
