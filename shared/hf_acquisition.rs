//! Shared Hugging Face model acquisition contract.
//!
//! Pure host-side logic used by both Desktop Studio and Android Studio:
//! repository/revision validation, immutable revision identity, required-file
//! discovery, compatibility assessment (through the backend's own config
//! parser and training capability report) and the acquisition manifest.
//!
//! Network transport stays in each frontend (Desktop: bounded streaming HTTP
//! client on the worker thread; Android: `HttpsURLConnection` in the service
//! layer) and both feed raw API payloads into these functions. No repository
//! code is ever executed and no credentials are stored here.

use hierarchos_vulkan::{
    training_capability::package_training_capability, VulkanTransformerConfig as Config,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub const DEFAULT_REVISION: &str = "main";
pub const API_BASE: &str = "https://huggingface.co";
pub const MANIFEST_FILE: &str = "hierarchos_hf_manifest.json";
pub const MANIFEST_FORMAT: &str = "hierarchos-hf-acquisition-v1";
pub const PLAN_FORMAT: &str = "hierarchos-hf-plan-v1";
pub const MAX_CONFIG_BYTES: u64 = 2 << 20;
pub const MAX_INDEX_BYTES: u64 = 16 << 20;
pub const MAX_MANIFEST_BYTES: u64 = 8 << 20;

/// Validate a Hugging Face repository identifier (`owner/name`) and return its
/// two components. Only the canonical two-component form is accepted so a
/// repository identifier can never address another host or a local path.
pub fn validate_repo_id(repo: &str) -> Result<(String, String), String> {
    if repo.is_empty() || repo.len() > 160 {
        return Err("Enter a Hugging Face repository identifier such as owner/model.".into());
    }
    let mut parts = repo.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(format!(
            "Repository '{repo}' must have the form owner/model (exactly one slash)."
        ));
    };
    for (label, part) in [("owner", owner), ("model name", name)] {
        if part.is_empty() || part.len() > 96 {
            return Err(format!("Repository {label} must be 1 to 96 characters."));
        }
        if part == "." || part == ".." || part.starts_with('.') || part.starts_with('-') {
            return Err(format!(
                "Repository {label} '{part}' must start with a letter or digit."
            ));
        }
        if !part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err(format!(
                "Repository {label} '{part}' contains unsupported characters."
            ));
        }
    }
    Ok((owner.to_owned(), name.to_owned()))
}

/// Validate a branch, tag or commit revision name (never a URL or a path).
pub fn validate_revision(revision: &str) -> Result<(), String> {
    if revision.is_empty() || revision.len() > 128 {
        return Err("Revision must be 1 to 128 characters; use main for the default branch.".into());
    }
    if revision.starts_with('/') || revision.ends_with('/') || revision.contains("//") {
        return Err(format!("Revision '{revision}' is not a valid branch or commit."));
    }
    if !revision
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
        || revision.contains("..")
        || revision.split('/').any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err(format!(
            "Revision '{revision}' contains unsupported characters."
        ));
    }
    Ok(())
}

/// Validate a repository-relative file path. Rejects absolute paths, parent
/// traversal, hidden files, drive prefixes, backslashes and control bytes.
pub fn validate_relative_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.len() > 512 || path.starts_with('/') || path.ends_with('/') {
        return Err(format!("Unsafe repository file path '{path}'."));
    }
    if path.contains('\\') || path.contains(':') || path.contains('\0') {
        return Err(format!("Unsafe repository file path '{path}'."));
    }
    for part in path.split('/') {
        if part.is_empty() || part.len() > 200 || part == "." || part == ".." {
            return Err(format!("Unsafe repository file path '{path}'."));
        }
        if part.starts_with('.') {
            return Err(format!(
                "Unexpected hidden repository file '{path}' is not downloaded."
            ));
        }
        if !part
            .chars()
            .all(|c| !c.is_control() && !matches!(c, '<' | '>' | '"' | '|' | '?' | '*'))
        {
            return Err(format!("Unsafe repository file path '{path}'."));
        }
    }
    Ok(())
}

/// Join a validated repository-relative path onto a local directory.
pub fn safe_join(root: &Path, relative: &str) -> Result<PathBuf, String> {
    validate_relative_path(relative)?;
    let mut out = root.to_path_buf();
    for part in relative.split('/') {
        out.push(part);
    }
    Ok(out)
}

/// Percent-encode each path segment for use in a Hugging Face URL.
pub fn encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len() + 16);
    for (i, part) in path.split('/').enumerate() {
        if i > 0 {
            out.push('/');
        }
        for byte in part.bytes() {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
                out.push(byte as char);
            } else {
                out.push_str(&format!("%{byte:02X}"));
            }
        }
    }
    out
}

/// `https://huggingface.co/api/models/{repo}/revision/{revision}` metadata URL.
pub fn revision_url(repo: &str, revision: &str) -> Result<String, String> {
    validate_repo_id(repo)?;
    validate_revision(revision)?;
    Ok(format!(
        "{API_BASE}/api/models/{repo}/revision/{}",
        encode_path(revision)
    ))
}

/// Recursive tree URL for one resolved commit.
pub fn tree_url(repo: &str, resolved_revision: &str) -> Result<String, String> {
    validate_repo_id(repo)?;
    validate_resolved_revision(resolved_revision)?;
    Ok(format!(
        "{API_BASE}/api/models/{repo}/tree/{resolved_revision}?recursive=true"
    ))
}

/// Immutable file URL for one resolved commit and repository-relative path.
pub fn resolve_url(repo: &str, resolved_revision: &str, path: &str) -> Result<String, String> {
    validate_repo_id(repo)?;
    validate_resolved_revision(resolved_revision)?;
    validate_relative_path(path)?;
    Ok(format!(
        "{API_BASE}/{repo}/resolve/{resolved_revision}/{}",
        encode_path(path)
    ))
}

pub fn validate_resolved_revision(sha: &str) -> Result<(), String> {
    if sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err(format!(
            "Resolved revision '{sha}' is not an immutable 40-character commit hash."
        ))
    }
}

/// Local cache directory name for a repository (one directory per repository,
/// one immutable subdirectory per resolved commit).
pub fn repo_cache_slug(repo: &str) -> Result<String, String> {
    validate_repo_id(repo)?;
    Ok(repo.replace('/', "--"))
}

#[derive(Clone, Debug)]
pub struct ResolvedRepository {
    pub repository: String,
    pub requested_revision: String,
    pub resolved_revision: String,
    pub gated: bool,
    pub private: bool,
    pub pipeline_tag: Option<String>,
    pub library_name: Option<String>,
}

/// Parse the Hugging Face model revision metadata into an immutable commit
/// identity. The API's `sha` is mandatory and is checked against a requested
/// commit hash when the caller asked for a specific commit.
pub fn parse_revision_metadata(
    repo: &str,
    requested_revision: &str,
    metadata: &Value,
) -> Result<ResolvedRepository, String> {
    let (owner, name) = validate_repo_id(repo)?;
    validate_revision(requested_revision)?;
    let obj = metadata
        .as_object()
        .ok_or_else(|| "Hugging Face returned an unexpected repository description.".to_string())?;
    if obj.get("error").and_then(Value::as_str).is_some() {
        return Err(format!(
            "Hugging Face repository '{repo}' revision '{requested_revision}' was not found: {}",
            obj["error"].as_str().unwrap_or_default()
        ));
    }
    if let Some(id) = obj.get("id").and_then(Value::as_str) {
        if !id.eq_ignore_ascii_case(&format!("{owner}/{name}")) {
            return Err(format!(
                "Hugging Face returned repository '{id}' while '{repo}' was requested."
            ));
        }
    }
    if obj.get("disabled").and_then(Value::as_bool) == Some(true) {
        return Err(format!("Repository '{repo}' is disabled on Hugging Face."));
    }
    let sha = obj
        .get("sha")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            format!("Hugging Face did not return an immutable commit for '{repo}'.")
        })?
        .to_ascii_lowercase();
    validate_resolved_revision(&sha)?;
    if requested_revision.len() == 40
        && requested_revision.bytes().all(|b| b.is_ascii_hexdigit())
        && !requested_revision.eq_ignore_ascii_case(&sha)
    {
        return Err(format!(
            "Requested commit '{requested_revision}' resolved to different commit '{sha}'."
        ));
    }
    let gated = match obj.get("gated") {
        Some(Value::Bool(true)) => true,
        Some(Value::String(s)) if !s.is_empty() && s != "false" => true,
        _ => false,
    };
    Ok(ResolvedRepository {
        repository: format!("{owner}/{name}"),
        requested_revision: requested_revision.to_owned(),
        resolved_revision: sha,
        gated,
        private: obj.get("private").and_then(Value::as_bool).unwrap_or(false),
        pipeline_tag: obj
            .get("pipeline_tag")
            .and_then(Value::as_str)
            .map(str::to_owned),
        library_name: obj
            .get("library_name")
            .and_then(Value::as_str)
            .map(str::to_owned),
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeEntry {
    pub path: String,
    pub size: Option<u64>,
    /// SHA-256 from the LFS pointer (`lfs.oid`); absent for small git blobs.
    pub sha256: Option<String>,
}

/// Parse the recursive tree API payload. Directories and non-file entries are
/// ignored; files must have safe paths and consistent size metadata.
pub fn parse_tree(value: &Value) -> Result<Vec<TreeEntry>, String> {
    let entries = value
        .as_array()
        .ok_or_else(|| "Hugging Face returned an unexpected file listing.".to_string())?;
    if entries.len() > 100_000 {
        return Err("Repository file listing is too large.".into());
    }
    let mut out = BTreeMap::new();
    for entry in entries {
        let Some(obj) = entry.as_object() else {
            return Err("Repository file listing contains an invalid entry.".into());
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind != "file" {
            continue;
        }
        let path = obj
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| "Repository file entry is missing its path.".to_string())?;
        // Hidden and unsafe repository entries (.gitattributes, .git/, parent
        // traversal, drive prefixes) are never selected or downloaded; the
        // loader file names and shard index are checked again separately.
        if validate_relative_path(path).is_err() {
            continue;
        }
        let size = obj.get("size").and_then(Value::as_u64);
        let lfs = obj.get("lfs").and_then(Value::as_object);
        let lfs_size = lfs.and_then(|l| l.get("size")).and_then(Value::as_u64);
        if let (Some(a), Some(b)) = (size, lfs_size) {
            if a != b {
                return Err(format!(
                    "Repository metadata has conflicting sizes for '{path}'."
                ));
            }
        }
        let sha256 = match lfs.and_then(|l| l.get("oid")).and_then(Value::as_str) {
            Some(oid) => {
                let oid = oid.to_ascii_lowercase();
                if oid.len() != 64 || !oid.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!(
                        "Repository metadata has an invalid integrity hash for '{path}'."
                    ));
                }
                Some(oid)
            }
            None => None,
        };
        if out
            .insert(
                path.to_owned(),
                TreeEntry {
                    path: path.to_owned(),
                    size: size.or(lfs_size),
                    sha256,
                },
            )
            .is_some()
        {
            return Err(format!("Repository file listing repeats '{path}'."));
        }
    }
    Ok(out.into_values().collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FileRole {
    Config,
    Tokenizer,
    TokenizerMetadata,
    TokenizerAsset,
    GenerationConfig,
    WeightsIndex,
    Weights,
}

impl FileRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Config => "config",
            Self::Tokenizer => "tokenizer",
            Self::TokenizerMetadata => "tokenizer_metadata",
            Self::TokenizerAsset => "tokenizer_asset",
            Self::GenerationConfig => "generation_config",
            Self::WeightsIndex => "weights_index",
            Self::Weights => "weights",
        }
    }
    pub fn parse(label: &str) -> Option<Self> {
        Some(match label {
            "config" => Self::Config,
            "tokenizer" => Self::Tokenizer,
            "tokenizer_metadata" => Self::TokenizerMetadata,
            "tokenizer_asset" => Self::TokenizerAsset,
            "generation_config" => Self::GenerationConfig,
            "weights_index" => Self::WeightsIndex,
            "weights" => Self::Weights,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanFile {
    pub path: String,
    pub role: FileRole,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    pub required: bool,
}

#[derive(Clone, Debug)]
pub struct Discovery {
    pub files: Vec<PlanFile>,
    pub weights: String,
    pub sharded: bool,
    pub total_bytes: Option<u64>,
    pub warnings: Vec<String>,
}

/// Files the Studio model loaders can actually use. Everything else in the
/// repository (READMEs, ONNX exports, training logs, pickle checkpoints) is
/// ignored and never downloaded.
const OPTIONAL_FILES: [(&str, FileRole); 5] = [
    ("tokenizer_config.json", FileRole::TokenizerMetadata),
    ("special_tokens_map.json", FileRole::TokenizerAsset),
    ("added_tokens.json", FileRole::TokenizerAsset),
    ("generation_config.json", FileRole::GenerationConfig),
    ("chat_template.json", FileRole::TokenizerMetadata),
];

/// Validate a shard index's safe shard targets and return its shard inventory
/// in deterministic order. Structural JSON parsing (duplicate top-level
/// `weight_map` members, duplicate tensor names including JSON escapes, missing
/// or non-object `weight_map`, non-string target, malformed JSON) is the one
/// authoritative reader in `shared/shard_index.rs`, shared with Android and
/// Desktop local admission; the revision-tree policy stays here and an
/// ambiguous index is rejected before any download plan is built.
fn parse_shard_index(index_bytes: &[u8]) -> Result<Vec<String>, String> {
    if index_bytes.len() as u64 > MAX_INDEX_BYTES {
        return Err("model.safetensors.index.json exceeds its size limit.".into());
    }
    // Shared structural reader plus the shared non-empty weight_map invariant
    // (`shared/shard_index.rs::parse_weight_map_non_empty`).
    let map = crate::shard_index::parse_weight_map_non_empty(index_bytes)?;
    let mut shards = BTreeSet::new();
    for (_, target) in map {
        validate_relative_path(&target)?;
        if !target.ends_with(".safetensors") || target == "model.safetensors" {
            return Err(format!(
                "model.safetensors.index.json references unsupported shard '{target}'."
            ));
        }
        if target == "model.safetensors.index.json" {
            return Err("model.safetensors.index.json references itself.".into());
        }
        shards.insert(target);
    }
    Ok(shards.into_iter().collect())
}

/// Choose the required and applicable files from the repository tree.
///
/// `config` is the parsed `config.json` and `index` the raw
/// `model.safetensors.index.json` bytes when the tree lists that index; the
/// shared duplicate-aware reader validates those bytes before any download
/// plan is built.
pub fn discover_required_files(
    tree: &[TreeEntry],
    config: &Value,
    index: Option<&[u8]>,
) -> Result<Discovery, String> {
    let by_path: BTreeMap<&str, &TreeEntry> = tree.iter().map(|e| (e.path.as_str(), e)).collect();
    let mut files = Vec::new();
    let mut warnings = Vec::new();
    let mut add = |path: &str, role: FileRole, required: bool| -> Result<bool, String> {
        let Some(entry) = by_path.get(path) else {
            if required {
                return Err(format!(
                    "Repository is missing required file '{path}' at this revision."
                ));
            }
            return Ok(false);
        };
        files.push(PlanFile {
            path: entry.path.clone(),
            role,
            size: entry.size,
            sha256: entry.sha256.clone(),
            required,
        });
        Ok(true)
    };
    add("config.json", FileRole::Config, true)?;
    add("tokenizer.json", FileRole::Tokenizer, true)?;
    for (name, role) in OPTIONAL_FILES {
        add(name, role, false)?;
    }
    let (weights, sharded) = if by_path.contains_key("model.safetensors.index.json") {
        let index = index.ok_or_else(|| {
            "Repository uses model.safetensors.index.json but the index could not be read."
                .to_string()
        })?;
        let shards = parse_shard_index(index)?;
        add(
            "model.safetensors.index.json",
            FileRole::WeightsIndex,
            true,
        )?;
        for shard in &shards {
            if !add(shard, FileRole::Weights, false)? {
                return Err(format!(
                    "model.safetensors.index.json references missing shard '{shard}' at this revision."
                ));
            }
            let entry = by_path[shard.as_str()];
            if entry.sha256.is_none() {
                warnings.push(format!(
                    "Shard '{shard}' has no LFS SHA-256 in repository metadata; it is verified by size and HTTPS only."
                ));
            }
        }
        if by_path.contains_key("model.safetensors") {
            warnings.push(
                "Repository also contains model.safetensors; the sharded index layout is used."
                    .into(),
            );
        }
        ("model.safetensors.index.json".to_owned(), true)
    } else if add("model.safetensors", FileRole::Weights, false)? {
        ("model.safetensors".to_owned(), false)
    } else {
        return Err("Repository has no supported SafeTensors weights. Expected model.safetensors or model.safetensors.index.json with shards; other formats such as pytorch_model.bin, ONNX or GGUF are not supported.".into());
    };
    let has_auto_map = config
        .get("auto_map")
        .is_some_and(|v| !v.is_null() && v.as_object().is_some_and(|m| !m.is_empty()));
    if has_auto_map {
        warnings.push(
            "config.json declares custom auto_map code. Hierarchos never downloads or executes repository code; the built-in architecture implementation is used."
                .into(),
        );
    }
    let total_bytes = if files.iter().all(|f| f.size.is_some()) {
        let mut total = Some(0u64);
        for f in &files {
            total = total.and_then(|t| f.size.and_then(|s| t.checked_add(s)));
        }
        total
    } else {
        None
    };
    Ok(Discovery {
        files,
        weights,
        sharded,
        total_bytes,
        warnings,
    })
}

#[derive(Clone, Debug)]
pub struct Compatibility {
    pub architecture: String,
    pub model_type: String,
    pub objectives: Vec<String>,
    pub inference: bool,
    pub training: bool,
    pub full_training: bool,
    pub full_resume: bool,
    pub lora: bool,
    pub lora_targets: Vec<String>,
    pub lora_unavailable: Option<String>,
    pub training_unavailable: Option<String>,
}

impl Compatibility {
    pub fn summary(&self) -> String {
        let mut parts = vec![format!("Inference ({})", self.model_type)];
        if self.full_training {
            parts.push(if self.full_resume {
                "Full training with exact resume".into()
            } else {
                "Full training (weights-only warm start)".into()
            });
        }
        if self.lora {
            parts.push("LoRA adapters".into());
        }
        if !self.training {
            parts.push("No training for this configuration".into());
        }
        format!("{} · {}", parts.join(" · "), self.architecture)
    }
    pub fn to_json(&self) -> Value {
        json!({
            "architecture": self.architecture,
            "model_type": self.model_type,
            "objectives": self.objectives,
            "inference": self.inference,
            "training": self.training,
            "full_training": self.full_training,
            "full_resume": self.full_resume,
            "lora": self.lora,
            "lora_targets": self.lora_targets,
            "lora_rank": if self.lora { Some([1u32, 64u32]) } else { None },
            "lora_unavailable": self.lora_unavailable,
            "training_unavailable": self.training_unavailable,
            "summary": self.summary(),
        })
    }
}

/// Assess one `config.json` with the backend's own parser, dimension limits
/// and authoritative training capability report. Fails with an actionable
/// message when the architecture or configuration is unsupported.
pub fn assess_config(config_bytes: &[u8]) -> Result<Compatibility, String> {
    if config_bytes.is_empty() || config_bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err("config.json is empty or exceeds 2 MiB.".into());
    }
    let raw: Value = serde_json::from_slice(config_bytes)
        .map_err(|e| format!("config.json is not valid JSON: {e}"))?;
    if !raw.is_object() {
        return Err("config.json must contain a JSON object.".into());
    }
    let model_type = raw
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("<unspecified>");
    let config = Config::from_hf_value(&raw).map_err(|e| {
        format!("Unsupported model architecture or configuration (model_type '{model_type}'): {e:#}")
    })?;
    config
        .validate()
        .map_err(|e| format!("Unsupported model configuration: {e:#}"))?;
    let capability = package_training_capability(&config, &raw);
    if !(capability.inference || capability.full_training()) {
        return Err(format!(
            "This configuration has no supported inference or training workflow in Hierarchos Studio. {}",
            capability
                .training_unavailable
                .or(capability.lora_unavailable)
                .unwrap_or("Unsupported architecture.")
        ));
    }
    if !((1..=1_048_576).contains(&config.vocab_size)
        && config.num_layers <= 256
        && config.hidden_size <= 32768
        && config.intermediate_size <= 262144
        && config.num_heads <= 512
        && config.head_dim <= 2048
        && (2..=1_048_576).contains(&config.max_position_embeddings))
    {
        return Err("Model dimensions exceed Hierarchos Studio limits.".into());
    }
    Ok(Compatibility {
        architecture: capability.architecture.clone(),
        model_type: model_type.to_owned(),
        objectives: capability
            .objectives
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        inference: capability.inference,
        training: capability.full_training() || capability.peft_training(),
        full_training: capability.full_training(),
        full_resume: capability.full_resume,
        lora: capability.peft_training(),
        lora_targets: capability.lora_targets.clone(),
        lora_unavailable: capability.lora_unavailable.map(str::to_owned),
        training_unavailable: capability.training_unavailable.map(str::to_owned),
    })
}

fn parse_json_payload(text: &str, what: &str, limit: u64) -> Result<Value, String> {
    if text.len() as u64 > limit {
        return Err(format!("{what} exceeds its size limit."));
    }
    serde_json::from_str(text).map_err(|e| format!("{what} is not valid JSON: {e}"))
}

fn plan_inner(
    repo: &str,
    requested_revision: &str,
    metadata: &Value,
    tree: &Value,
    config_text: &str,
    index_text: Option<&str>,
) -> Result<Value, String> {
    let resolved = parse_revision_metadata(repo, requested_revision, metadata)?;
    let entries = parse_tree(tree)?;
    let config: Value = parse_json_payload(config_text, "config.json", MAX_CONFIG_BYTES)?;
    let compatibility = assess_config(config_text.as_bytes())?;
    let has_index = entries
        .iter()
        .any(|e| e.path == "model.safetensors.index.json");
    let index = match (has_index, index_text) {
        (true, Some(text)) => Some(text.as_bytes()),
        (true, None) => None,
        (false, _) => None,
    };
    let discovery = discover_required_files(&entries, &config, index)?;
    Ok(json!({
        "format": PLAN_FORMAT,
        "repository": resolved.repository,
        "repository_url": format!("{API_BASE}/{}", resolved.repository),
        "requested_revision": resolved.requested_revision,
        "resolved_revision": resolved.resolved_revision,
        "gated": resolved.gated,
        "private": resolved.private,
        "weights": discovery.weights,
        "sharded": discovery.sharded,
        "total_bytes": discovery.total_bytes,
        "file_count": discovery.files.len(),
        "files": discovery.files.iter().map(|f| json!({
            "path": f.path,
            "role": f.role.label(),
            "bytes": f.size,
            "sha256": f.sha256,
            "required": f.required,
        })).collect::<Vec<_>>(),
        "compatibility": compatibility.to_json(),
        "warnings": discovery.warnings,
    }))
}

/// Shared plan entry point (Android JNI and Desktop both call this).
///
/// Request keys: `repo`, `requested_revision`, `metadata`, `tree`, `config`
/// (string) and optional `index` (string).
pub fn plan_request(request: &Value) -> Result<Value, String> {
    let field = |name: &str| -> Result<&str, String> {
        request
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Missing required acquisition field '{name}'."))
    };
    let repo = field("repo")?;
    let requested = field("requested_revision")?;
    let metadata = request
        .get("metadata")
        .ok_or_else(|| "Missing repository metadata.".to_string())?;
    let tree = request
        .get("tree")
        .ok_or_else(|| "Missing repository file listing.".to_string())?;
    let config = field("config")?;
    let index = request.get("index").and_then(Value::as_str);
    plan_inner(repo, requested, metadata, tree, config, index)
}

fn stream_sha256(path: &Path, limit: Option<u64>) -> Result<(u64, String), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("{} is not a regular file.", path.display()));
    }
    if let Some(limit) = limit {
        if meta.len() > limit {
            return Err(format!("{} exceeds its size limit.", path.display()));
        }
    }
    let mut file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        total = total
            .checked_add(n as u64)
            .ok_or_else(|| "File size overflow.".to_string())?;
        digest.update(&buf[..n]);
    }
    Ok((total, format!("{:x}", digest.finalize())))
}

fn read_small(path: &Path, limit: u64, what: &str) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("Read {what}: {e}"))?;
    if bytes.len() as u64 > limit {
        return Err(format!("{what} exceeds its size limit."));
    }
    String::from_utf8(bytes).map_err(|_| format!("{what} is not UTF-8 text."))
}

fn list_regular_files(root: &Path, prefix: &str, out: &mut Vec<String>) -> Result<(), String> {
    let dir = if prefix.is_empty() {
        root.to_path_buf()
    } else {
        safe_join(root, prefix)?
    };
    let entries = fs::read_dir(&dir).map_err(|e| format!("List {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("List {}: {e}", dir.display()))?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| format!("Unsupported file name in {}", dir.display()))?;
        let rel = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        let meta = fs::symlink_metadata(entry.path())
            .map_err(|e| format!("Inspect {}: {e}", entry.path().display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("Model folder must not contain symbolic links: {rel}"));
        }
        if meta.is_dir() {
            if meta.len() > 0 {
                // Directory size is platform-dependent; only depth matters.
            }
            list_regular_files(root, &rel, out)?;
        } else if meta.is_file() {
            out.push(rel);
        } else {
            return Err(format!("Model folder contains a non-regular entry: {rel}"));
        }
    }
    Ok(())
}

/// Finalize a completed download directory: verify every file against the
/// repository tree metadata, reject unexpected or partial content, write the
/// manifest atomically and verify the written manifest.
///
/// Request keys: `dir`, `repo`, `requested_revision`, `resolved_revision`,
/// `tree` and optional `now_unix`.
pub fn finalize_request(request: &Value) -> Result<Value, String> {
    let field = |name: &str| -> Result<&str, String> {
        request
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Missing required finalize field '{name}'."))
    };
    let dir = PathBuf::from(field("dir")?);
    let repo = field("repo")?;
    let requested = field("requested_revision")?;
    let resolved = field("resolved_revision")?.to_ascii_lowercase();
    validate_repo_id(repo)?;
    validate_revision(requested)?;
    validate_resolved_revision(&resolved)?;
    let tree = parse_tree(
        request
            .get("tree")
            .ok_or_else(|| "Missing repository file listing.".to_string())?,
    )?;
    let now = request
        .get("now_unix")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let meta = fs::symlink_metadata(&dir).map_err(|e| format!("Open model folder: {e}"))?;
    if !meta.is_dir() {
        return Err("Download folder is missing or is not a directory.".into());
    }
    let config_text = read_small(&dir.join("config.json"), MAX_CONFIG_BYTES, "config.json")?;
    let config: Value = parse_json_payload(&config_text, "config.json", MAX_CONFIG_BYTES)?;
    let index_path = dir.join("model.safetensors.index.json");
    let has_index = fs::symlink_metadata(&index_path).is_ok();
    let index = if has_index {
        Some(read_small(
            &index_path,
            MAX_INDEX_BYTES,
            "model.safetensors.index.json",
        )?)
    } else {
        None
    };
    if tree.iter().any(|e| e.path == "model.safetensors.index.json") && index.is_none() {
        return Err("model.safetensors.index.json is missing from the download folder.".into());
    }
    let discovery =
        discover_required_files(&tree, &config, index.as_deref().map(str::as_bytes))?;
    let compatibility = assess_config(config_text.as_bytes())?;
    let tree_map: BTreeMap<&str, &TreeEntry> = tree.iter().map(|e| (e.path.as_str(), e)).collect();
    let mut planned: BTreeSet<String> = BTreeSet::new();
    let mut manifest_files = Vec::new();
    for file in &discovery.files {
        planned.insert(file.path.clone());
        let local = safe_join(&dir, &file.path)?;
        let entry = tree_map[file.path.as_str()];
        let (bytes, sha256) = stream_sha256(&local, None)
            .map_err(|e| format!("Downloaded file '{}' is invalid: {e}", file.path))?;
        if let Some(expected) = entry.size {
            if bytes != expected {
                return Err(format!(
                    "Downloaded file '{}' has {bytes} bytes; the resolved revision lists {expected} bytes.",
                    file.path
                ));
            }
        }
        if let Some(expected) = &entry.sha256 {
            if &sha256 != expected {
                return Err(format!(
                    "Downloaded file '{}' failed SHA-256 verification against the resolved revision.",
                    file.path
                ));
            }
        }
        manifest_files.push(ManifestFile {
            path: file.path.clone(),
            role: file.role.label().to_owned(),
            bytes,
            sha256,
        });
    }
    // Nothing except the planned files and (when replacing) the manifest may
    // be present: a partial, stray or unexpected file must never be presented
    // as part of an acquired model.
    let mut present = Vec::new();
    list_regular_files(&dir, "", &mut present)?;
    for name in &present {
        if name == MANIFEST_FILE {
            continue;
        }
        if !planned.contains(name) {
            return Err(format!(
                "Unexpected file in download folder: '{name}'. Remove it and verify again."
            ));
        }
    }
    let config_sha256 = manifest_files
        .iter()
        .find(|f| f.role == "config" && f.path == "config.json")
        .map(|f| f.sha256.clone())
        .ok_or_else(|| "Acquired package has no config.json.".to_string())?;
    let tokenizer_sha256 = manifest_files
        .iter()
        .find(|f| f.role == "tokenizer" && f.path == "tokenizer.json")
        .map(|f| f.sha256.clone())
        .ok_or_else(|| "Acquired package has no tokenizer.json.".to_string())?;
    let tokenizer_config_sha256 = manifest_files
        .iter()
        .find(|f| f.path == "tokenizer_config.json")
        .map(|f| f.sha256.clone());
    let total_bytes = manifest_files
        .iter()
        .try_fold(0u64, |a, f| a.checked_add(f.bytes))
        .ok_or_else(|| "Acquired package size overflow.".to_string())?;
    let manifest = Manifest {
        format: MANIFEST_FORMAT.to_owned(),
        repository: repo.to_owned(),
        repository_url: format!("{API_BASE}/{repo}"),
        requested_revision: requested.to_owned(),
        resolved_revision: resolved,
        architecture: compatibility.architecture.clone(),
        model_type: compatibility.model_type.clone(),
        objectives: compatibility.objectives.clone(),
        weights: discovery.weights.clone(),
        sharded: discovery.sharded,
        config_sha256,
        tokenizer_sha256,
        tokenizer_config_sha256,
        files: manifest_files,
        total_bytes,
        acquired_at_unix: now,
    };
    write_manifest(&dir, &manifest)?;
    verify_manifest(&dir, &manifest)?;
    Ok(json!({
        "manifest": manifest.to_json(),
        "compatibility": compatibility.to_json(),
        "weights": discovery.weights,
        "sharded": discovery.sharded,
        "total_bytes": total_bytes,
        "warnings": discovery.warnings,
    }))
}

/// Re-open and verify an acquired model directory. Used for cache reuse and
/// for showing the recorded provenance in the Studio library.
///
/// Request keys: `dir`.
pub fn verify_request(request: &Value) -> Result<Value, String> {
    let dir = PathBuf::from(
        request
            .get("dir")
            .and_then(Value::as_str)
            .ok_or_else(|| "Missing required verify field 'dir'.".to_string())?,
    );
    let manifest = read_manifest(&dir)?
        .ok_or_else(|| "No acquisition manifest found in this model folder.".to_string())?;
    verify_manifest(&dir, &manifest)?;
    Ok(json!({
        "manifest": manifest.to_json(),
        "weights": manifest.weights,
        "sharded": manifest.sharded,
        "total_bytes": manifest.total_bytes,
    }))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestFile {
    pub path: String,
    pub role: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub format: String,
    pub repository: String,
    pub repository_url: String,
    pub requested_revision: String,
    pub resolved_revision: String,
    pub architecture: String,
    pub model_type: String,
    pub objectives: Vec<String>,
    pub weights: String,
    pub sharded: bool,
    pub config_sha256: String,
    pub tokenizer_sha256: String,
    pub tokenizer_config_sha256: Option<String>,
    pub files: Vec<ManifestFile>,
    pub total_bytes: u64,
    pub acquired_at_unix: u64,
}

impl Manifest {
    pub fn to_json(&self) -> Value {
        json!({
            "format": self.format,
            "repository": self.repository,
            "repository_url": self.repository_url,
            "requested_revision": self.requested_revision,
            "resolved_revision": self.resolved_revision,
            "architecture": self.architecture,
            "model_type": self.model_type,
            "objectives": self.objectives,
            "weights": self.weights,
            "sharded": self.sharded,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokenizer_config_sha256": self.tokenizer_config_sha256,
            "files": self.files.iter().map(|f| json!({
                "path": f.path,
                "role": f.role,
                "bytes": f.bytes,
                "sha256": f.sha256,
            })).collect::<Vec<_>>(),
            "total_bytes": self.total_bytes,
            "acquired_at_unix": self.acquired_at_unix,
        })
    }
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let s = |name: &str| -> Result<String, String> {
            value
                .get(name)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("Acquisition manifest is missing '{name}'."))
        };
        if s("format")? != MANIFEST_FORMAT {
            return Err("Unsupported acquisition manifest format.".into());
        }
        let repository = s("repository")?;
        validate_repo_id(&repository)?;
        let requested_revision = s("requested_revision")?;
        validate_revision(&requested_revision)?;
        let resolved_revision = s("resolved_revision")?.to_ascii_lowercase();
        validate_resolved_revision(&resolved_revision).map_err(|e| format!("Manifest: {e}"))?;
        let files_value = value
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| "Acquisition manifest has no file list.".to_string())?;
        if files_value.is_empty() || files_value.len() > 100_000 {
            return Err("Acquisition manifest file list is invalid.".into());
        }
        let mut files = Vec::new();
        let mut seen = BTreeSet::new();
        for f in files_value {
            let path = f
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "Manifest file entry has no path.".to_string())?
                .to_owned();
            validate_relative_path(&path).map_err(|e| format!("Manifest: {e}"))?;
            if !seen.insert(path.clone()) {
                return Err(format!("Acquisition manifest repeats '{path}'."));
            }
            let role = f
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("Manifest entry '{path}' has no role."))?
                .to_owned();
            if FileRole::parse(&role).is_none() {
                return Err(format!("Manifest entry '{path}' has an unknown role."));
            }
            let bytes = f
                .get("bytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("Manifest entry '{path}' has no size."))?;
            let sha256 = f
                .get("sha256")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("Manifest entry '{path}' has an invalid SHA-256."));
            }
            files.push(ManifestFile {
                path,
                role,
                bytes,
                sha256,
            });
        }
        for role in ["config", "tokenizer", "weights"] {
            if !files.iter().any(|f| f.role == role) {
                return Err(format!("Acquisition manifest has no '{role}' file."));
            }
        }
        let weights = s("weights")?;
        validate_relative_path(&weights)?;
        let hex = |name: &str| -> Result<String, String> {
            let h = s(name)?.to_ascii_lowercase();
            if h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("Manifest '{name}' is not a SHA-256 digest."));
            }
            Ok(h)
        };
        let tokenizer_config_sha256 = match value.get("tokenizer_config_sha256") {
            None | Some(Value::Null) => None,
            Some(Value::String(h)) => {
                let h = h.to_ascii_lowercase();
                if h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err("Manifest 'tokenizer_config_sha256' is not a SHA-256 digest.".into());
                }
                Some(h)
            }
            _ => return Err("Manifest 'tokenizer_config_sha256' is invalid.".into()),
        };
        let objectives = value
            .get("objectives")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        Ok(Manifest {
            format: MANIFEST_FORMAT.to_owned(),
            repository_url: format!("{API_BASE}/{repository}"),
            repository,
            requested_revision,
            resolved_revision,
            architecture: s("architecture")?,
            model_type: s("model_type")?,
            objectives,
            weights,
            sharded: value
                .get("sharded")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            config_sha256: hex("config_sha256")?,
            tokenizer_sha256: hex("tokenizer_sha256")?,
            tokenizer_config_sha256,
            total_bytes: value
                .get("total_bytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| "Acquisition manifest has no total size.".to_string())?,
            files,
            acquired_at_unix: value
                .get("acquired_at_unix")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        })
    }
}

/// Atomically publish the manifest inside the acquired directory.
pub fn write_manifest(dir: &Path, manifest: &Manifest) -> Result<(), String> {
    let target = dir.join(MANIFEST_FILE);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let stage = dir.join(format!(
        ".{MANIFEST_FILE}.writing-{}-{nonce}",
        std::process::id()
    ));
    let bytes = serde_json::to_vec_pretty(&manifest.to_json())
        .map_err(|e| format!("Serialize acquisition manifest: {e}"))?;
    let result = (|| -> Result<(), String> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)
            .map_err(|e| format!("Create manifest staging file: {e}"))?;
        file.write_all(&bytes)
            .map_err(|e| format!("Write manifest: {e}"))?;
        file.sync_all().map_err(|e| format!("Sync manifest: {e}"))?;
        drop(file);
        fs::rename(&stage, &target).map_err(|e| format!("Publish manifest: {e}"))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&stage);
    }
    result
}

/// Read the manifest when present. A malformed manifest is an error (never
/// silently treated as a valid model).
pub fn read_manifest(dir: &Path) -> Result<Option<Manifest>, String> {
    let path = dir.join(MANIFEST_FILE);
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("Inspect acquisition manifest: {e}")),
    };
    if !meta.file_type().is_file() {
        return Err("Acquisition manifest is not a regular file.".into());
    }
    if meta.len() > MAX_MANIFEST_BYTES {
        return Err("Acquisition manifest exceeds its size limit.".into());
    }
    let bytes = fs::read(&path).map_err(|e| format!("Read acquisition manifest: {e}"))?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("Acquisition manifest is not valid JSON: {e}"))?;
    Ok(Some(Manifest::from_json(&value)?))
}

/// Verify every file recorded in the manifest by size and streamed SHA-256.
/// Extra files are not part of the verified manifest and are ignored here;
/// the acquisition finalizer rejects unexpected files before a manifest is
/// ever published.
pub fn verify_manifest(dir: &Path, manifest: &Manifest) -> Result<(), String> {
    let meta = fs::symlink_metadata(dir).map_err(|e| format!("Open model folder: {e}"))?;
    if !meta.is_dir() {
        return Err("Model folder is missing or is not a directory.".into());
    }
    for file in &manifest.files {
        let path = safe_join(dir, &file.path)?;
        let (bytes, sha256) = stream_sha256(&path, None)
            .map_err(|e| format!("Acquired file '{}' is missing or unreadable: {e}", file.path))?;
        if bytes != file.bytes {
            return Err(format!(
                "Acquired file '{}' has {bytes} bytes; the manifest records {} bytes. Download it again.",
                file.path, file.bytes
            ));
        }
        if sha256 != file.sha256 {
            return Err(format!(
                "Acquired file '{}' failed SHA-256 verification. Download it again.",
                file.path
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> Value {
        json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        })
    }

    #[test]
    fn repository_and_path_validation() {
        assert!(validate_repo_id("HuggingFaceTB/SmolLM2-135M-Instruct").is_ok());
        assert!(validate_repo_id("../evil/x").is_err());
        assert!(validate_repo_id("a/b/c").is_err());
        assert!(validate_repo_id("owner").is_err());
        assert!(validate_repo_id("https://huggingface.co/a/b").is_err());
        assert!(validate_revision("main").is_ok());
        assert!(validate_revision("refs/pr/1").is_ok());
        assert!(validate_revision("../main").is_err());
        assert!(validate_revision("main?x=1").is_err());
        assert!(validate_relative_path("model.safetensors").is_ok());
        assert!(validate_relative_path("sub/model-00001-of-00002.safetensors").is_ok());
        assert!(validate_relative_path("../escape").is_err());
        assert!(validate_relative_path("/abs").is_err());
        assert!(validate_relative_path("a\\b").is_err());
        assert!(validate_relative_path(".git/config").is_err());
        assert!(validate_relative_path("C:model").is_err());
        let root = Path::new("root");
        assert_eq!(
            safe_join(root, "sub/model.safetensors").unwrap(),
            root.join("sub").join("model.safetensors")
        );
        assert!(safe_join(root, "sub/../../escape").is_err());
        assert!(resolve_url("a/b", &"a".repeat(40), "sub/x y.json")
            .unwrap()
            .ends_with("/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/sub/x%20y.json"));
        assert!(resolve_url("a/b", "main", "config.json").is_err());
    }

    #[test]
    fn revision_metadata_requires_immutable_commit() {
        let sha = "9fb191250dd56d0ba7ec9785a025ed29c03d5998";
        let meta = json!({"id": "o/m", "sha": sha, "gated": false, "private": false});
        let r = parse_revision_metadata("o/m", "main", &meta).unwrap();
        assert_eq!(r.resolved_revision, sha);
        assert!(parse_revision_metadata("o/m", &"1".repeat(40), &meta).is_err());
        assert!(parse_revision_metadata("o/m", "main", &json!({"id": "o/m"})).is_err());
        assert!(parse_revision_metadata("o/m", "main", &json!({"error": "Repository not found"})).is_err());
        assert!(parse_revision_metadata("o/m", "main", &json!({"id": "other/repo", "sha": sha})).is_err());
        assert!(parse_revision_metadata("o/m", "main", &json!({"id": "o/m", "sha": sha, "gated": "manual"})).unwrap().gated);
    }

    #[test]
    fn discovery_selects_only_loader_files() {
        let sha = "a".repeat(64);
        let tree = parse_tree(&json!([
            {"type": "file", "path": "README.md", "size": 10},
            {"type": "file", "path": "onnx/model.onnx", "size": 99},
            {"type": "file", "path": "config.json", "size": 100},
            {"type": "file", "path": "tokenizer.json", "size": 200},
            {"type": "file", "path": "tokenizer_config.json", "size": 50},
            {"type": "file", "path": "model.safetensors", "size": 400, "lfs": {"oid": sha, "size": 400}}
        ]))
        .unwrap();
        let config = test_config();
        let d = discover_required_files(&tree, &config, None).unwrap();
        let paths: Vec<&str> = d.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, vec!["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]);
        assert_eq!(d.total_bytes, Some(750));
        assert!(!d.sharded);
        assert_eq!(d.files.iter().find(|f| f.role == FileRole::Weights).unwrap().sha256, Some(sha));

        let no_weights = parse_tree(&json!([
            {"type": "file", "path": "config.json", "size": 1},
            {"type": "file", "path": "tokenizer.json", "size": 1},
            {"type": "file", "path": "pytorch_model.bin", "size": 9}
        ]))
        .unwrap();
        let err = discover_required_files(&no_weights, &config, None).unwrap_err();
        assert!(err.contains("no supported SafeTensors weights"), "{err}");
    }

    #[test]
    fn discovery_supports_sharded_weights_and_rejects_missing_shards() {
        let tree = parse_tree(&json!([
            {"type": "file", "path": "config.json", "size": 1},
            {"type": "file", "path": "tokenizer.json", "size": 1},
            {"type": "file", "path": "model.safetensors.index.json", "size": 10},
            {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 20, "lfs": {"oid": "b".repeat(64), "size": 20}},
            {"type": "file", "path": "model-00002-of-00002.safetensors", "size": 30, "lfs": {"oid": "c".repeat(64), "size": 30}}
        ]))
        .unwrap();
        let index = br#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#.as_slice();
        let d = discover_required_files(&tree, &test_config(), Some(index)).unwrap();
        assert!(d.sharded);
        assert_eq!(d.weights, "model.safetensors.index.json");
        assert_eq!(d.total_bytes, Some(62));
        assert_eq!(d.files.len(), 5);
        let bad_index = br#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00009-of-00002.safetensors"}}"#.as_slice();
        let err = discover_required_files(&tree, &test_config(), Some(bad_index)).unwrap_err();
        assert!(err.contains("missing shard"), "{err}");
        assert!(discover_required_files(&tree, &test_config(), None).is_err());
        let traversal = br#"{"weight_map": {"a": "../model.safetensors"}}"#;
        assert!(parse_shard_index(traversal).is_err());
        // Duplicate top-level weight_map objects are rejected by the shared
        // reader before a download plan exists.
        let ambiguous = br#"{"weight_map": {"a": "model-00001-of-00002.safetensors"}, "weight_map": {"b": "model-00002-of-00002.safetensors"}}"#;
        let err = parse_shard_index(ambiguous).unwrap_err();
        assert!(err.contains("Duplicate top-level weight_map"), "{err}");
        // Empty-map rejection comes from the shared non-empty admission layer.
        let empty = br#"{"weight_map": {}}"#;
        let err = parse_shard_index(empty).unwrap_err();
        assert!(err.contains("empty weight_map"), "{err}");
        let empty_err = discover_required_files(&tree, &test_config(), Some(empty)).unwrap_err();
        assert!(empty_err.contains("empty weight_map"), "{empty_err}");
    }

    #[test]
    fn plan_and_finalize_roundtrip_with_manifest_verification() {
        let sha = "9fb191250dd56d0ba7ec9785a025ed29c03d5998";
        let dir = std::env::temp_dir().join(format!("hierarchos-hf-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let config = serde_json::to_vec_pretty(&test_config()).unwrap();
        let tokenizer = br#"{"version":"1.0","model":{"type":"BPE"}}"#.to_vec();
        let weights = b"0123456789abcdef".to_vec();
        let digest = |b: &[u8]| format!("{:x}", Sha256::digest(b));
        let metadata = json!({"id": "o/m", "sha": sha, "gated": false, "private": false});
        let tree = json!([
            {"type": "file", "path": "config.json", "size": config.len()},
            {"type": "file", "path": "tokenizer.json", "size": tokenizer.len()},
            {"type": "file", "path": "model.safetensors", "size": weights.len(), "lfs": {"oid": digest(&weights), "size": weights.len()}}
        ]);
        let plan = plan_request(&json!({
            "repo": "o/m", "requested_revision": "main", "metadata": metadata, "tree": tree,
            "config": String::from_utf8(config.clone()).unwrap()
        }))
        .unwrap();
        assert_eq!(plan["resolved_revision"], sha);
        assert_eq!(plan["file_count"], 3);
        assert_eq!(plan["compatibility"]["inference"], true);
        fs::write(dir.join("config.json"), &config).unwrap();
        fs::write(dir.join("tokenizer.json"), &tokenizer).unwrap();
        fs::write(dir.join("model.safetensors"), &weights).unwrap();
        let result = finalize_request(&json!({
            "dir": dir.to_string_lossy(), "repo": "o/m", "requested_revision": "main",
            "resolved_revision": sha, "tree": tree, "now_unix": 1234
        }))
        .unwrap();
        assert_eq!(result["manifest"]["config_sha256"], digest(&config));
        assert_eq!(result["manifest"]["tokenizer_sha256"], digest(&tokenizer));
        assert_eq!(result["manifest"]["resolved_revision"], sha);
        let verified = verify_request(&json!({"dir": dir.to_string_lossy()})).unwrap();
        assert_eq!(verified["manifest"]["repository"], "o/m");

        // Tampering with an acquired file must fail verification.
        fs::write(dir.join("model.safetensors"), b"tampered").unwrap();
        assert!(verify_request(&json!({"dir": dir.to_string_lossy()})).is_err());
        // An unexpected stray file must never pass finalization.
        fs::write(dir.join("model.safetensors"), &weights).unwrap();
        fs::write(dir.join("README.md"), b"hello").unwrap();
        let err = finalize_request(&json!({
            "dir": dir.to_string_lossy(), "repo": "o/m", "requested_revision": "main",
            "resolved_revision": sha, "tree": tree, "now_unix": 1234
        }))
        .unwrap_err();
        assert!(err.contains("Unexpected file"), "{err}");
        // A wrong digest against revision metadata must fail finalization.
        fs::remove_file(dir.join("README.md")).unwrap();
        fs::remove_file(dir.join(MANIFEST_FILE)).unwrap();
        fs::write(dir.join("model.safetensors"), b"0123456789abcdeX").unwrap();
        let err = finalize_request(&json!({
            "dir": dir.to_string_lossy(), "repo": "o/m", "requested_revision": "main",
            "resolved_revision": sha, "tree": tree, "now_unix": 1234
        }))
        .unwrap_err();
        assert!(err.contains("SHA-256"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
