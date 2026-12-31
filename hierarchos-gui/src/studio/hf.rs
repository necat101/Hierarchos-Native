//! Desktop transport for integrated Hugging Face model acquisition.
//!
//! All repository contracts (validation, discovery, compatibility, manifest)
//! live in `shared/hf_acquisition.rs`. This module adds the bounded streaming
//! HTTPS download engine used by the Desktop Studio worker thread:
//!
//! * immutable revision resolution and per-file URLs at that commit;
//! * checksum-verified cache reuse under `<studio root>/hf/<repo>/<commit>`;
//! * `.part` temporary files, Range resume validated against the resolved
//!   revision's SHA-256 and size, and restart of only the affected file when
//!   resumption is unavailable;
//! * bounded retries for recoverable network failures and HTTP 408/429/5xx;
//! * byte progress and cooperative cancellation between chunks;
//! * genuine storage admission before download (never an aggregate limit);
//! * streaming SHA-256 verification and atomic publication of each file, then
//!   the shared finalizer writes and verifies the acquisition manifest.
//!
//! Public repositories need no credentials. `HF_TOKEN` (or
//! `HUGGING_FACE_HUB_TOKEN`) is only attached to huggingface.co requests and
//! is never written to logs, manifests or error messages.

use crate::data::{disk, MIB};
use crate::hf_acquisition as contract;
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const HF_BASE: &str = "https://huggingface.co";
/// Headroom kept free on the destination volume after an acquisition.
const RESERVE: u64 = 64 * MIB;
const MAX_SMALL: u64 = 64 << 20;
const MAX_RETRIES: u32 = 3;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(80);

#[derive(Clone, Debug)]
pub enum HfEvent {
    Stage {
        stage: String,
        detail: String,
    },
    Plan {
        plan: Value,
    },
    File {
        index: usize,
        count: usize,
        path: String,
        file_done: u64,
        file_total: Option<u64>,
        done: u64,
        total: Option<u64>,
        reused: bool,
    },
    Retry {
        path: String,
        attempt: u32,
        detail: String,
    },
}

#[derive(Clone, Debug)]
pub struct Acquired {
    pub dir: PathBuf,
    pub repo: String,
    pub requested_revision: String,
    pub resolved_revision: String,
    pub architecture: String,
    pub weight_path: String,
    pub sharded: bool,
    pub total_bytes: u64,
    pub cached: bool,
    pub resumed_bytes: u64,
    pub retries: u32,
    pub elapsed_ms: f64,
    pub manifest: Value,
}

struct Client {
    base: String,
    token: Option<String>,
    http: reqwest::Client,
    rt: tokio::runtime::Runtime,
}

impl Client {
    fn new(base: &str) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(format!("hierarchos-studio/{}", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(60))
            .build()
            .context("Create HTTPS client")?;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("Start network runtime")?;
        let token = if base == HF_BASE { env_token() } else { None };
        Ok(Self {
            base: base.to_owned(),
            token,
            http,
            rt,
        })
    }
    fn get_small(&self, url: &str, limit: u64, what: &str) -> Result<Vec<u8>> {
        let mut last = String::new();
        for attempt in 1..=MAX_RETRIES {
            match self.rt.block_on(small_once(&self.http, url, self.token.as_deref(), limit, what)) {
                Ok(bytes) => return Ok(bytes),
                Err(GetError::Fatal(e)) => return Err(anyhow!(e)),
                Err(GetError::Retryable(e)) => {
                    last = e;
                    if attempt < MAX_RETRIES {
                        std::thread::sleep(Duration::from_millis(400 * attempt as u64));
                    }
                }
            }
        }
        bail!("{what} could not be read from Hugging Face: {last}")
    }
}

enum GetError {
    Fatal(String),
    Retryable(String),
}

fn env_token() -> Option<String> {
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(value) = std::env::var(name) {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_owned());
            }
        }
    }
    None
}

#[cfg(test)]
fn base_url() -> String {
    tests::base()
}

#[cfg(not(test))]
fn base_url() -> String {
    HF_BASE.to_owned()
}

fn normalize(repo: &str, revision: &str) -> Result<(String, String)> {
    let repo = repo.trim();
    let revision = match revision.trim() {
        "" => contract::DEFAULT_REVISION,
        r => r,
    };
    contract::validate_repo_id(repo).map_err(|e| anyhow!(e))?;
    contract::validate_revision(revision).map_err(|e| anyhow!(e))?;
    Ok((repo.to_owned(), revision.to_owned()))
}

/// Short transport-safe description of a reqwest error (never includes
/// request headers or credentials).
fn transport_message(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        "connection timed out".into()
    } else if e.is_connect() {
        "could not connect".into()
    } else if e.is_body() || e.is_decode() {
        "connection was interrupted".into()
    } else {
        "request failed".into()
    }
}

fn status_error(status: u16, what: &str, target: &str, repo_level: bool) -> String {
    match status {
        401 | 403 => format!(
            "Hugging Face refused access to {target} (HTTP {status}). The repository may be gated or private. Set HF_TOKEN to an authorized read token and try again, or choose a public repository."
        ),
        404 if repo_level => format!(
            "Repository or revision {target} was not found on Hugging Face (HTTP 404). Check the identifier and revision."
        ),
        404 => format!(
            "Hugging Face did not find {target} at the resolved commit (HTTP 404). The repository is incomplete at this revision."
        ),
        429 => format!("Hugging Face rate-limited {what} (HTTP 429)."),
        _ => format!("Hugging Face returned HTTP {status} for {what} ({target})."),
    }
}

fn retryable_status(status: u16) -> bool {
    status == 408 || status == 429 || status >= 500
}

async fn small_once(
    http: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    limit: u64,
    what: &str,
) -> Result<Vec<u8>, GetError> {
    let mut req = http.get(url);
    if let Some(token) = token {
        req = req.bearer_auth(token);
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| GetError::Retryable(transport_message(&e)))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        let detail = status_error(status, what, what, true);
        return Err(if retryable_status(status) {
            GetError::Retryable(detail)
        } else {
            GetError::Fatal(detail)
        });
    }
    let mut out = Vec::new();
    loop {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                if out.len() as u64 + chunk.len() as u64 > limit {
                    return Err(GetError::Fatal(format!(
                        "{what} exceeds its size limit."
                    )));
                }
                out.extend_from_slice(&chunk);
            }
            Ok(None) => return Ok(out),
            Err(e) => return Err(GetError::Retryable(transport_message(&e))),
        }
    }
}

struct PlannedFile {
    path: String,
    bytes: Option<u64>,
    sha256: Option<String>,
}

fn parse_plan_files(plan: &Value) -> Result<Vec<PlannedFile>> {
    let files = plan["files"]
        .as_array()
        .context("Acquisition plan has no file list")?;
    let mut out = Vec::new();
    for f in files {
        let path = f["path"]
            .as_str()
            .context("Acquisition plan file has no path")?
            .to_owned();
        contract::validate_relative_path(&path).map_err(|e| anyhow!(e))?;
        out.push(PlannedFile {
            path,
            bytes: f["bytes"].as_u64(),
            sha256: f["sha256"].as_str().map(str::to_owned),
        });
    }
    ensure!(!out.is_empty(), "Acquisition plan has no files");
    Ok(out)
}

fn plan_with_tree(
    client: &Client,
    repo: &str,
    revision: &str,
    sink: &dyn Fn(HfEvent),
) -> Result<(Value, Value)> {
    sink(HfEvent::Stage {
        stage: "Checking repository".into(),
        detail: format!("Resolving {repo} · {revision}"),
    });
    let meta_url = format!(
        "{}/api/models/{repo}/revision/{}",
        client.base,
        contract::encode_path(revision)
    );
    let meta_bytes = client.get_small(&meta_url, 8 << 20, "repository description")?;
    let metadata: Value = serde_json::from_slice(&meta_bytes)
        .context("Hugging Face returned an invalid repository description")?;
    let resolved =
        contract::parse_revision_metadata(repo, revision, &metadata).map_err(|e| anyhow!(e))?;
    let sha = resolved.resolved_revision.clone();
    let tree_url = format!(
        "{}/api/models/{repo}/tree/{sha}?recursive=true",
        client.base
    );
    let tree_bytes = client.get_small(&tree_url, MAX_SMALL, "repository file listing")?;
    let tree: Value = serde_json::from_slice(&tree_bytes)
        .context("Hugging Face returned an invalid file listing")?;
    let entries = contract::parse_tree(&tree).map_err(|e| anyhow!(e))?;
    for required in ["config.json", "tokenizer.json"] {
        if !entries.iter().any(|e| e.path == required) {
            bail!(
                "Repository is missing required file '{required}' at commit {}. Hierarchos Studio needs config.json, tokenizer.json and SafeTensors weights.",
                &sha[..12]
            );
        }
    }
    sink(HfEvent::Stage {
        stage: "Checking compatibility".into(),
        detail: format!("Reading configuration at commit {}", &sha[..12]),
    });
    let fetch_text = |path: &str, limit: u64, what: &str| -> Result<String> {
        let url = format!(
            "{}/{repo}/resolve/{sha}/{}",
            client.base,
            contract::encode_path(path)
        );
        let bytes = client.get_small(&url, limit, what)?;
        String::from_utf8(bytes).map_err(|_| anyhow!("{what} is not UTF-8 text"))
    };
    let config_text = fetch_text("config.json", contract::MAX_CONFIG_BYTES, "config.json")?;
    let index_text = if entries
        .iter()
        .any(|e| e.path == "model.safetensors.index.json")
    {
        Some(fetch_text(
            "model.safetensors.index.json",
            contract::MAX_INDEX_BYTES,
            "model.safetensors.index.json",
        )?)
    } else {
        None
    };
    let plan = contract::plan_request(&json!({
        "repo": repo,
        "requested_revision": revision,
        "metadata": metadata,
        "tree": tree,
        "config": config_text,
        "index": index_text,
    }))
    .map_err(|e| anyhow!(e))?;
    sink(HfEvent::Plan { plan: plan.clone() });
    Ok((plan, tree))
}

/// Resolve a repository and assess compatibility without downloading weights.
pub fn check(repo: &str, revision: &str, sink: &dyn Fn(HfEvent)) -> Result<Value> {
    let (repo, revision) = normalize(repo, revision)?;
    let client = Client::new(&base_url())?;
    let (plan, _) = plan_with_tree(&client, &repo, &revision, sink)?;
    Ok(plan)
}

fn part_relative(path: &str) -> String {
    match path.rsplit_once('/') {
        Some((dir, name)) => format!("{dir}/.{name}.part"),
        None => format!(".{path}.part"),
    }
}

fn part_path(dir: &Path, relative: &str) -> Result<PathBuf> {
    let (parent, name) = match relative.rsplit_once('/') {
        Some((p, n)) => (Some(p), n),
        None => (None, relative),
    };
    let base = match parent {
        Some(p) => contract::safe_join(dir, p).map_err(|e| anyhow!(e))?,
        None => dir.to_path_buf(),
    };
    Ok(base.join(format!(".{name}.part")))
}

fn file_len(path: &Path) -> Option<u64> {
    fs::symlink_metadata(path)
        .ok()
        .filter(|m| m.file_type().is_file())
        .map(|m| m.len())
}

/// Remove files that are neither planned outputs nor resume parts. Used only
/// inside Studio's app-managed cache directory for one immutable commit.
fn clean_cache_dir(dir: &Path, planned: &[PlannedFile]) -> Result<()> {
    let mut keep: BTreeSet<String> = BTreeSet::new();
    keep.insert(contract::MANIFEST_FILE.to_owned());
    for f in planned {
        keep.insert(f.path.clone());
        keep.insert(part_relative(&f.path));
    }
    fn walk(root: &Path, rel: &str, keep: &BTreeSet<String>, trash: &mut Vec<PathBuf>) -> Result<()> {
        let here = if rel.is_empty() {
            root.to_path_buf()
        } else {
            root.join(rel)
        };
        for entry in fs::read_dir(&here).with_context(|| format!("Read {}", here.display()))? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let child = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            let meta = fs::symlink_metadata(entry.path())?;
            if meta.is_dir() && !meta.file_type().is_symlink() {
                walk(root, &child, keep, trash)?;
            } else if !keep.contains(&child) {
                trash.push(entry.path());
            }
        }
        Ok(())
    }
    let mut trash = Vec::new();
    walk(dir, "", &keep, &mut trash)?;
    for path in trash {
        fs::remove_file(&path).with_context(|| format!("Clean stale download {}", path.display()))?;
    }
    Ok(())
}

fn sha256_file(path: &Path, cancelled: &dyn Fn() -> bool) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("Open {}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        if cancelled() {
            return Err(crate::studio_training::user_cancellation());
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn sleep_cancellable(cancelled: &dyn Fn() -> bool, total: Duration) -> Result<()> {
    let start = Instant::now();
    while start.elapsed() < total {
        if cancelled() {
            return Err(crate::studio_training::user_cancellation());
        }
        std::thread::sleep(Duration::from_millis(50).min(total));
    }
    Ok(())
}

/// Parse `Content-Range: bytes start-end/total` (total may be `*`).
fn parse_content_range(value: &str) -> Option<(u64, Option<u64>)> {
    let rest = value.trim().strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let start: u64 = start.trim().parse().ok()?;
    let end: u64 = end.trim().parse().ok()?;
    if end < start {
        return None;
    }
    let total = if total.trim() == "*" {
        None
    } else {
        Some(total.trim().parse().ok()?)
    };
    if total.is_some_and(|t| end >= t) {
        return None;
    }
    Some((start, total))
}

enum DlOutcome {
    Done { bytes: u64, resumed: u64 },
    /// The server could not resume from the requested offset; the partial
    /// file was discarded and the caller restarts this file from byte zero.
    Restart,
}

enum DlError {
    Cancelled,
    Retryable(String),
    Fatal(String),
}

async fn stream_once(
    client: &Client,
    url: &str,
    part: &Path,
    offset: u64,
    expected_size: Option<u64>,
    cancelled: &dyn Fn() -> bool,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> std::result::Result<DlOutcome, DlError> {
    let mut req = client.http.get(url);
    if let Some(token) = client.token.as_deref() {
        req = req.bearer_auth(token);
    }
    if offset > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={offset}-"));
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| DlError::Retryable(transport_message(&e)))?;
    let status = resp.status().as_u16();
    let mut start = offset;
    let mut file_total = expected_size;
    match status {
        206 => {
            let header = resp
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let Some((range_start, range_total)) = parse_content_range(header) else {
                return Ok(DlOutcome::Restart);
            };
            if range_start != offset {
                return Ok(DlOutcome::Restart);
            }
            if let (Some(expected), Some(actual)) = (expected_size, range_total) {
                if expected != actual {
                    return Ok(DlOutcome::Restart);
                }
            }
            file_total = expected_size.or(range_total);
            start = offset;
        }
        200 => {
            let length = resp.content_length();
            if let (Some(expected), Some(actual)) = (expected_size, length) {
                if expected != actual {
                    return Err(DlError::Fatal(format!(
                        "Hugging Face reported {actual} bytes but the resolved revision lists {expected} bytes. The server response did not match the resolved revision."
                    )));
                }
            }
            file_total = expected_size.or(length);
            start = 0;
        }
        416 => return Ok(DlOutcome::Restart),
        401 | 403 | 404 => {
            return Err(DlError::Fatal(status_error(status, "the file", url, false)))
        }
        s if retryable_status(s) => {
            return Err(DlError::Retryable(status_error(s, "the file", url, false)))
        }
        s => return Err(DlError::Fatal(status_error(s, "the file", url, false))),
    }
    let mut file = if start > 0 {
        OpenOptions::new()
            .append(true)
            .open(part)
            .map_err(|e| DlError::Fatal(format!("Open partial download: {e}")))?
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(part)
            .map_err(|e| DlError::Fatal(format!("Create partial download: {e}")))?
    };
    let mut written = start;
    loop {
        if cancelled() {
            let _ = file.flush();
            return Err(DlError::Cancelled);
        }
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                if let Some(total) = file_total {
                    if written + chunk.len() as u64 > total {
                        let _ = file.flush();
                        return Err(DlError::Fatal(
                            "Hugging Face sent more bytes than the resolved revision declares. The partial file was kept for inspection."
                                .into(),
                        ));
                    }
                }
                file.write_all(&chunk)
                    .map_err(|e| DlError::Fatal(format!("Write partial download: {e}")))?;
                written += chunk.len() as u64;
                on_progress(written, file_total);
            }
            Ok(None) => break,
            Err(e) => {
                let _ = file.flush();
                return Err(DlError::Retryable(transport_message(&e)));
            }
        }
    }
    file.flush()
        .map_err(|e| DlError::Fatal(format!("Flush partial download: {e}")))?;
    file.sync_all()
        .map_err(|e| DlError::Fatal(format!("Sync partial download: {e}")))?;
    drop(file);
    Ok(DlOutcome::Done {
        bytes: written,
        resumed: if start > 0 { start } else { 0 },
    })
}

fn publish(part: &Path, dest: &Path) -> Result<()> {
    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(part, dest).with_context(|| format!("Publish {}", dest.display()))
}

/// Acquire a repository into Studio's cache and verify it. On cancellation
/// or recoverable failure, completed files and `.part` partials stay in the
/// cache for verified reuse or resume; no manifest is written until every
/// file passes verification.
pub fn acquire(
    root: &Path,
    repo: &str,
    revision: &str,
    sink: &dyn Fn(HfEvent),
    cancelled: &dyn Fn() -> bool,
) -> Result<Acquired> {
    let started = Instant::now();
    let (repo, revision) = normalize(repo, revision)?;
    let client = Client::new(&base_url())?;
    let (plan, tree) = plan_with_tree(&client, &repo, &revision, sink)?;
    let resolved = plan["resolved_revision"]
        .as_str()
        .context("Acquisition plan has no resolved revision")?
        .to_owned();
    let plan_files = parse_plan_files(&plan)?;
    let total = plan["total_bytes"].as_u64();
    let cache_root = root.join("hf");
    fs::create_dir_all(&cache_root).context("Create Studio model cache")?;
    let slug = contract::repo_cache_slug(&repo).map_err(|e| anyhow!(e))?;
    let dir = cache_root.join(slug).join(&resolved);
    fs::create_dir_all(&dir).context("Create model download folder")?;

    // Cache reuse: a valid manifest for this repository and immutable commit
    // is verified file by file before anything is downloaded.
    let manifest_path = dir.join(contract::MANIFEST_FILE);
    if manifest_path.exists() {
        sink(HfEvent::Stage {
            stage: "Checking cache".into(),
            detail: "Verifying the cached copy already in Studio".into(),
        });
        let verified = contract::verify_request(&json!({"dir": dir}));
        if let Ok(v) = &verified {
            if v["manifest"]["repository"].as_str() == Some(repo.as_str())
                && v["manifest"]["resolved_revision"].as_str() == Some(resolved.as_str())
            {
                sink(HfEvent::Stage {
                    stage: "Cached".into(),
                    detail: "Cached copy verified · no download needed".into(),
                });
                let manifest = v["manifest"].clone();
                return Ok(Acquired {
                    dir,
                    repo: repo.clone(),
                    requested_revision: revision.clone(),
                    resolved_revision: resolved.clone(),
                    architecture: manifest["architecture"].as_str().unwrap_or("").to_owned(),
                    weight_path: manifest["weights"]
                        .as_str()
                        .unwrap_or("model.safetensors")
                        .to_owned(),
                    sharded: manifest["sharded"].as_bool().unwrap_or(false),
                    total_bytes: manifest["total_bytes"].as_u64().unwrap_or(0),
                    cached: true,
                    resumed_bytes: 0,
                    retries: 0,
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                    manifest,
                });
            }
        }
        // Stale, corrupt or incomplete cache: remove the manifest and any
        // unplanned files, keep renderer-managed `.part` files for resume.
        let _ = fs::remove_file(&manifest_path);
    }
    clean_cache_dir(&dir, &plan_files)?;

    // Storage admission: real free space at the destination volume, with a
    // fixed reserve for the application and the manifest. Not a model-size
    // limit: any model that genuinely fits is accepted.
    let check_space = |needed: u64, what: &str| -> Result<()> {
        if let Some(free) = disk(&cache_root) {
            let need = needed.saturating_add(RESERVE);
            ensure!(
                free >= need,
                "Insufficient storage: {what} needs about {} MiB including a {} MiB reserve in Studio's model cache ({}), but only {} MiB is free. Free space or choose a smaller model.",
                need / MIB,
                RESERVE / MIB,
                cache_root.display(),
                free / MIB
            );
        }
        Ok(())
    };
    if let Some(total) = total {
        check_space(total, &format!("downloading {repo}"))?;
    }
    sink(HfEvent::Stage {
        stage: "Downloading".into(),
        detail: format!("Downloading {} required files over HTTPS", plan_files.len()),
    });

    let mut done = 0u64;
    let mut resumed_total = 0u64;
    let mut retries = 0u32;
    'files: for (index, file) in plan_files.iter().enumerate() {
        if cancelled() {
            return Err(crate::studio_training::user_cancellation());
        }
        let count = plan_files.len();
        let dest = contract::safe_join(&dir, &file.path).map_err(|e| anyhow!(e))?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let part = part_path(&dir, &file.path)?;
        let mut file_total = file.bytes;
        if let Some(bytes) = file_total {
            check_space(bytes, &format!("downloading '{}'", file.path))?;
        }
        // Reuse an already complete file only when its integrity can be
        // checked (LFS SHA-256) or the fixed size matches.
        if dest.exists() {
            let mut reusable = false;
            if let (Some(sha), Some(size), Some(meta)) = (
                file.sha256.as_deref(),
                file.bytes,
                fs::symlink_metadata(&dest).ok(),
            ) {
                if meta.file_type().is_file() && meta.len() == size {
                    reusable = sha256_file(&dest, cancelled)? == sha;
                }
            }
            if reusable {
                let bytes = file.bytes.unwrap_or(0);
                done = done.saturating_add(bytes);
                sink(HfEvent::File {
                    index,
                    count,
                    path: file.path.clone(),
                    file_done: bytes,
                    file_total,
                    done,
                    total,
                    reused: true,
                });
                continue;
            }
            let meta = fs::symlink_metadata(&dest)?;
            ensure!(
                !meta.is_dir(),
                "Download folder has a directory where '{}' belongs. Remove it and try again.",
                file.path
            );
            fs::remove_file(&dest)
                .with_context(|| format!("Replace unverified cached file '{}'", file.path))?;
        }
        let resumable = file.sha256.is_some();
        if !resumable {
            let _ = fs::remove_file(&part);
        }
        // A complete `.part` from an interrupted run is verified in place.
        if let Some(len) = file_len(&part) {
            if resumable && file.bytes == Some(len) {
                if let Some(sha) = file.sha256.as_deref() {
                    if sha256_file(&part, cancelled)? == sha {
                        publish(&part, &dest)?;
                        done = done.saturating_add(len);
                        resumed_total = resumed_total.saturating_add(len);
                        sink(HfEvent::File {
                            index,
                            count,
                            path: file.path.clone(),
                            file_done: len,
                            file_total,
                            done,
                            total,
                            reused: true,
                        });
                        continue;
                    }
                }
                let _ = fs::remove_file(&part);
            } else if file.bytes.is_some_and(|size| len > size) {
                let _ = fs::remove_file(&part);
            }
        }
        let url = format!(
            "{}/{repo}/resolve/{resolved}/{}",
            client.base,
            contract::encode_path(&file.path)
        );
        let mut attempt = 0u32;
        let mut last_progress = Instant::now() - PROGRESS_INTERVAL;
        loop {
            if cancelled() {
                return Err(crate::studio_training::user_cancellation());
            }
            attempt += 1;
            let offset = if resumable {
                file_len(&part).unwrap_or(0)
            } else {
                let _ = fs::remove_file(&part);
                0
            };
            let outcome = {
                let mut on_progress = |written: u64, ft: Option<u64>| {
                    if ft.is_some() {
                        file_total = ft;
                    }
                    if last_progress.elapsed() >= PROGRESS_INTERVAL {
                        last_progress = Instant::now();
                        sink(HfEvent::File {
                            index,
                            count,
                            path: file.path.clone(),
                            file_done: written,
                            file_total: ft.or(file.bytes),
                            done: done.saturating_add(written),
                            total,
                            reused: false,
                        });
                    }
                };
                client.rt.block_on(stream_once(
                    &client,
                    &url,
                    &part,
                    offset,
                    file.bytes,
                    cancelled,
                    &mut on_progress,
                ))
            };
            match outcome {
                Ok(DlOutcome::Restart) => {
                    let _ = fs::remove_file(&part);
                    if attempt > MAX_RETRIES {
                        bail!(
                            "Hugging Face could not resume or serve '{}' consistently at commit {}. Try again later.",
                            file.path,
                            &resolved[..12]
                        );
                    }
                    continue;
                }
                Ok(DlOutcome::Done { bytes, resumed }) => {
                    if let Some(expected) = file.bytes {
                        if bytes != expected {
                            let _ = fs::remove_file(&part);
                            bail!(
                                "Downloaded '{}' has {bytes} bytes; the resolved revision lists {expected} bytes. The partial file was discarded.",
                                file.path
                            );
                        }
                    }
                    if let Some(expected) = file.sha256.as_deref() {
                        let actual = match sha256_file(&part, cancelled) {
                            Ok(actual) => actual,
                            Err(e) if cancelled() => {
                                return Err(crate::studio_training::user_cancellation());
                            }
                            Err(e) => return Err(e),
                        };
                        if actual != expected {
                            let _ = fs::remove_file(&part);
                            if attempt >= MAX_RETRIES {
                                bail!(
                                    "Downloaded '{}' failed SHA-256 verification against the resolved revision; the partial file was discarded. Try again.",
                                    file.path
                                );
                            }
                            sink(HfEvent::Retry {
                                path: file.path.clone(),
                                attempt,
                                detail: "Checksum mismatch · restarting this file".into(),
                            });
                            continue;
                        }
                    }
                    publish(&part, &dest)?;
                    done = done.saturating_add(bytes);
                    resumed_total = resumed_total.saturating_add(resumed);
                    sink(HfEvent::File {
                        index,
                        count,
                        path: file.path.clone(),
                        file_done: bytes,
                        file_total: Some(bytes),
                        done,
                        total,
                        reused: false,
                    });
                    continue 'files;
                }
                Err(DlError::Cancelled) => return Err(crate::studio_training::user_cancellation()),
                Err(DlError::Fatal(msg)) => bail!("{msg}"),
                Err(DlError::Retryable(msg)) => {
                    if attempt >= MAX_RETRIES {
                        bail!(
                            "Download of '{}' failed after {attempt} attempts: {msg}",
                            file.path
                        );
                    }
                    retries += 1;
                    sink(HfEvent::Retry {
                        path: file.path.clone(),
                        attempt,
                        detail: format!("{msg} · retrying"),
                    });
                    sleep_cancellable(cancelled, Duration::from_millis(500 * attempt as u64))?;
                }
            }
        }
    }

    if cancelled() {
        return Err(crate::studio_training::user_cancellation());
    }
    for file in &plan_files {
        let _ = fs::remove_file(part_path(&dir, &file.path)?);
    }
    sink(HfEvent::Stage {
        stage: "Verifying".into(),
        detail: "Verifying every file and writing the acquisition manifest".into(),
    });
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let finalized = contract::finalize_request(&json!({
        "dir": dir.to_string_lossy(),
        "repo": repo,
        "requested_revision": revision,
        "resolved_revision": resolved,
        "tree": tree,
        "now_unix": now,
    }))
    .map_err(|e| anyhow!(e))?;
    let manifest = finalized["manifest"].clone();
    let total_bytes = manifest["total_bytes"].as_u64().unwrap_or(0);
    Ok(Acquired {
        dir,
        repo: repo.clone(),
        requested_revision: revision.clone(),
        resolved_revision: resolved.clone(),
        architecture: manifest["architecture"].as_str().unwrap_or("").to_owned(),
        weight_path: manifest["weights"]
            .as_str()
            .unwrap_or("model.safetensors")
            .to_owned(),
        sharded: manifest["sharded"].as_bool().unwrap_or(false),
        total_bytes,
        cached: false,
        resumed_bytes: resumed_total,
        retries,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        manifest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::BTreeMap,
        io::{BufRead, BufReader},
        net::{SocketAddr, TcpListener, TcpStream},
        sync::Mutex,
    };

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static BASE: Mutex<Option<String>> = Mutex::new(None);

    pub(super) fn base() -> String {
        BASE.lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| HF_BASE.to_owned())
    }

    struct BaseGuard;
    impl Drop for BaseGuard {
        fn drop(&mut self) {
            *BASE.lock().unwrap() = None;
            crate::data::clear_disk_override();
        }
    }

    struct ServerState {
        metadata: Value,
        tree: Value,
        files: BTreeMap<String, Vec<u8>>,
        ranges: bool,
        /// Path and number of body bytes to send before closing the socket.
        drop_once: Option<(String, u64)>,
        /// Status override for resolve requests.
        status_override: Option<u16>,
        requests: Vec<(String, Option<String>, Option<String>)>,
    }

    struct TestServer {
        addr: SocketAddr,
        state: Arc<Mutex<ServerState>>,
    }

    impl TestServer {
        fn start(state: ServerState) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let state = Arc::new(Mutex::new(state));
            let shared = state.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let shared = shared.clone();
                    std::thread::spawn(move || {
                        let _ = serve(stream, &shared);
                    });
                }
            });
            Self { addr, state }
        }
        fn base(&self) -> String {
            format!("http://{}", self.addr)
        }
        fn requests_for(&self, path: &str) -> Vec<(Option<String>, Option<String>)> {
            self.state
                .lock()
                .unwrap()
                .requests
                .iter()
                .filter(|(p, _, _)| p == path)
                .map(|(_, r, a)| (r.clone(), a.clone()))
                .collect()
        }
    }

    fn serve(stream: TcpStream, state: &Arc<Mutex<ServerState>>) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let target = line.split_whitespace().nth(1).unwrap_or("").to_owned();
        let mut range = None;
        let mut auth = None;
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" {
                break;
            }
            let lower = line.to_ascii_lowercase();
            if let Some(v) = lower.strip_prefix("range:") {
                range = Some(v.trim().to_owned());
            }
            if let Some(v) = lower.strip_prefix("authorization:") {
                auth = Some(v.trim().to_owned());
            }
        }
        let (path, _query) = target.split_once('?').unwrap_or((&target, ""));
        let mut out = stream;
        let mut st = state.lock().unwrap();
        st.requests
            .push((path.to_owned(), range.clone(), auth.clone()));
        let metadata = st.metadata.clone();
        let tree = st.tree.clone();
        if let Some(repo_tail) = path.split("/revision/").nth(1) {
            let _ = repo_tail;
            return write_json(&mut out, 200, &metadata);
        }
        if path.contains("/tree/") {
            return write_json(&mut out, 200, &tree);
        }
        if let Some(idx) = path.find("/resolve/") {
            let rest = &path[idx + "/resolve/".len()..];
            let file_path = rest.split_once('/').map(|(_, p)| p).unwrap_or("");
            if let Some(status) = st.status_override {
                let body = br#"{"error":"denied"}"#;
                let head = format!(
                    "HTTP/1.1 {status} Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = out.write_all(head.as_bytes());
                let _ = out.write_all(body);
                return Ok(());
            }
            let Some(bytes) = st.files.get(file_path).cloned() else {
                let body = br#"{"error":"not found"}"#;
                let head = format!(
                    "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = out.write_all(head.as_bytes());
                let _ = out.write_all(body);
                return Ok(());
            };
            let len = bytes.len() as u64;
            let (status, start) = match (st.ranges, range.as_deref()) {
                (true, Some(r)) => {
                    let start: u64 = r
                        .strip_prefix("bytes=")
                        .and_then(|s| s.strip_suffix('-'))
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    if start > 0 && start < len {
                        (206, start)
                    } else {
                        (200, 0)
                    }
                }
                _ => (200, 0),
            };
            let body = &bytes[start as usize..];
            let head = if status == 206 {
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{len}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    len - 1,
                    body.len()
                )
            } else {
                format!(
                    "HTTP/1.1 200 OK\r\nAccept-Ranges: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    if st.ranges { "bytes" } else { "none" },
                    body.len()
                )
            };
            let _ = out.write_all(head.as_bytes());
            let drop_len = match &st.drop_once {
                Some((p, n)) if p == file_path => {
                    let n = *n;
                    st.drop_once = None;
                    Some(n)
                }
                _ => None,
            };
            if let Some(n) = drop_len {
                let n = n.min(body.len() as u64) as usize;
                let _ = out.write_all(&body[..n]);
                let _ = out.flush();
                drop(head);
                return Ok(());
            }
            let _ = out.write_all(body);
            let _ = out.flush();
            return Ok(());
        }
        let body = b"not found";
        head_plain(&mut out, 404, body);
        Ok(())
    }

    fn write_json(out: &mut TcpStream, status: u16, value: &Value) -> std::io::Result<()> {
        let body = serde_json::to_vec(value).unwrap();
        let head = format!(
            "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        out.write_all(head.as_bytes())?;
        out.write_all(&body)?;
        out.flush()
    }

    fn head_plain(out: &mut TcpStream, status: u16, body: &[u8]) {
        let head = format!(
            "HTTP/1.1 {status} Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = out.write_all(head.as_bytes());
        let _ = out.write_all(body);
        let _ = out.flush();
    }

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

    fn repo() -> &'static str {
        "test-owner/tiny-model"
    }

    fn sha_hex(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// Build a fake repository: 800 KiB weights (enough for resumable parts).
    fn make_server(ranges: bool) -> (TestServer, Vec<u8>) {
        let sha = "9fb191250dd56d0ba7ec9785a025ed29c03d5998";
        let config = serde_json::to_vec_pretty(&test_config()).unwrap();
        let tokenizer = br#"{"version":"1.0","model":{"type":"BPE"}}"#.to_vec();
        let weights: Vec<u8> = (0..800_000u32)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(7)) & 0xff) as u8)
            .collect();
        let metadata = json!({
            "id": repo(),
            "sha": sha,
            "gated": false,
            "private": false,
            "pipeline_tag": "text-generation"
        });
        let tree = json!([
            {"type": "file", "path": "README.md", "size": 5},
            {"type": "file", "path": "config.json", "size": config.len()},
            {"type": "file", "path": "tokenizer.json", "size": tokenizer.len()},
            {"type": "file", "path": "model.safetensors", "size": weights.len(), "lfs": {"oid": sha_hex(&weights), "size": weights.len()}}
        ]);
        let mut files = BTreeMap::new();
        files.insert("config.json".to_owned(), config);
        files.insert("tokenizer.json".to_owned(), tokenizer);
        files.insert("model.safetensors".to_owned(), weights.clone());
        (
            TestServer::start(ServerState {
                metadata,
                tree,
                files,
                ranges,
                drop_once: None,
                status_override: None,
                requests: Vec::new(),
            }),
            weights,
        )
    }

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "hierarchos-hf-{tag}-{}-{}",
            std::process::id(),
            crate::data::stamp()
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn set_base(server: &TestServer) -> BaseGuard {
        *BASE.lock().unwrap() = Some(server.base());
        BaseGuard
    }

    #[test]
    fn hf_check_reports_immutable_revision_and_compatibility() {
        let _lock = TEST_LOCK.lock().unwrap();
        let (server, _) = make_server(true);
        let _guard = set_base(&server);
        let stages = std::cell::Cell::new(0usize);
        let plan = check(repo(), "main", &|e| {
            if let HfEvent::Stage { .. } = e {
                stages.set(stages.get() + 1);
            }
        })
        .unwrap();
        assert!(stages.get() >= 2);
        assert_eq!(plan["resolved_revision"], "9fb191250dd56d0ba7ec9785a025ed29c03d5998");
        assert_eq!(plan["requested_revision"], "main");
        assert_eq!(plan["compatibility"]["inference"], true);
        assert_eq!(plan["file_count"], 3);
        let paths: Vec<&str> = plan["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["path"].as_str().unwrap())
            .collect();
        assert_eq!(paths, vec!["config.json", "tokenizer.json", "model.safetensors"]);
        // Only API calls and the two small files were requested, never README.
        assert!(server.requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/model.safetensors").is_empty());
        for (_, _, auth) in &server.state.lock().unwrap().requests {
            assert!(auth.is_none(), "no token may be sent to a non-Hugging Face test host");
        }
        assert!(check("../evil", "main", &|_| {}).is_err());
        assert!(check(repo(), "bad..revision", &|_| {}).is_err());
    }

    #[test]
    fn hf_streamed_download_cache_reuse_cancel_and_resume() {
        let _lock = TEST_LOCK.lock().unwrap();
        let (server, weights) = make_server(true);
        let _guard = set_base(&server);
        let root = temp_root("download");
        let events = std::cell::Cell::new(0usize);
        let acquired = acquire(&root, repo(), "main", &|e| {
            if matches!(e, HfEvent::File { .. }) {
                events.set(events.get() + 1);
            }
        }, &|| false)
        .unwrap();
        assert!(!acquired.cached);
        assert_eq!(acquired.total_bytes, 800_000 + 338 + 40);
        assert_eq!(acquired.manifest["repository"], repo());
        assert_eq!(acquired.manifest["resolved_revision"], "9fb191250dd56d0ba7ec9785a025ed29c03d5998");
        assert_eq!(fs::read(acquired.dir.join("model.safetensors")).unwrap(), weights);
        assert!(acquired.dir.join(contract::MANIFEST_FILE).is_file());
        assert!(!acquired.dir.join("README.md").exists());
        assert!(events.get() > 0);
        // Manifest verification roundtrip.
        let verified = contract::verify_request(&json!({"dir": acquired.dir.to_string_lossy()})).unwrap();
        assert_eq!(verified["manifest"]["config_sha256"], sha_hex(&fs::read(acquired.dir.join("config.json")).unwrap()));

        // Cache reuse: no further resolve request for the weights.
        let before = server.requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/model.safetensors").len();
        let again = acquire(&root, repo(), "main", &|_| {}, &|| false).unwrap();
        assert!(again.cached);
        let after = server.requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/model.safetensors").len();
        assert_eq!(before, after);

        // Cancellation: abort after the first streamed chunk of the weights.
        let root2 = temp_root("cancel");
        let flag = Arc::new(AtomicBool::new(false));
        let flag2 = flag.clone();
        let err = acquire(&root2, repo(), "main", &|e| {
            if let HfEvent::File { path, file_done, .. } = e {
                if path == "model.safetensors" && file_done > 0 {
                    flag2.store(true, Ordering::SeqCst);
                }
            }
        }, &|| flag.load(Ordering::SeqCst))
        .unwrap_err();
        assert!(format!("{err:#}").contains("Stopped at a safe boundary"), "{err:#}");
        let cancelled_dir = root2.join("hf").join("test-owner--tiny-model").join("9fb191250dd56d0ba7ec9785a025ed29c03d5998");
        assert!(!cancelled_dir.join(contract::MANIFEST_FILE).exists(), "no manifest after cancellation");
        assert!(!cancelled_dir.join("model.safetensors").exists());
        let part = cancelled_dir.join(".model.safetensors.part");
        let part_len = fs::metadata(&part).unwrap().len();
        assert!(part_len > 0 && part_len < 800_000, "partial file kept: {part_len}");
        assert!(cancelled_dir.join("config.json").is_file(), "completed files are kept");

        // Resume the cancelled download: Range request and verified result.
        let resumed = acquire(&root2, repo(), "main", &|_| {}, &|| false).unwrap();
        assert!(!resumed.cached);
        assert_eq!(resumed.resumed_bytes, part_len);
        let reqs = server.requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/model.safetensors");
        assert!(reqs.iter().any(|(r, _)| r.as_deref() == Some(&format!("bytes={part_len}-"))), "{reqs:?}");
        assert_eq!(fs::read(resumed.dir.join("model.safetensors")).unwrap(), weights);
        assert!(!part.exists());
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&root2);
    }

    #[test]
    fn hf_recovers_from_interrupted_transfer_and_range_less_server() {
        let _lock = TEST_LOCK.lock().unwrap();
        // Range-capable server drops the first weights response mid-body.
        let (server, weights) = make_server(true);
        {
            let mut st = server.state.lock().unwrap();
            st.drop_once = Some(("model.safetensors".to_owned(), 250_000));
        }
        let _guard = set_base(&server);
        let root = temp_root("retry");
        let retries = std::cell::Cell::new(0usize);
        let acquired = acquire(&root, repo(), "main", &|e| {
            if matches!(e, HfEvent::Retry { .. }) {
                retries.set(retries.get() + 1);
            }
        }, &|| false)
        .unwrap();
        assert_eq!(retries.get(), 1);
        assert!(acquired.retries >= 1);
        assert!(acquired.resumed_bytes >= 250_000, "resumed {}", acquired.resumed_bytes);
        assert_eq!(fs::read(acquired.dir.join("model.safetensors")).unwrap(), weights);
        let reqs = server.requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/model.safetensors");
        assert_eq!(reqs.len(), 2);
        assert!(reqs[1].0.as_deref().is_some_and(|r| r.starts_with("bytes=")));
        let _ = fs::remove_dir_all(&root);
        drop(_guard);

        // Server without Range support: the interrupted file restarts cleanly.
        let (server, weights) = make_server(false);
        {
            let mut st = server.state.lock().unwrap();
            st.drop_once = Some(("model.safetensors".to_owned(), 120_000));
        }
        let _guard = set_base(&server);
        let root = temp_root("range-less");
        let acquired = acquire(&root, repo(), "main", &|_| {}, &|| false).unwrap();
        assert_eq!(acquired.resumed_bytes, 0, "server ignored Range; file restarted from zero");
        assert_eq!(fs::read(acquired.dir.join("model.safetensors")).unwrap(), weights);
        let reqs = server.requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/model.safetensors");
        assert_eq!(reqs.len(), 2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn hf_rejects_storage_shortage_gated_access_and_bad_digest() {
        let _lock = TEST_LOCK.lock().unwrap();
        // Storage admission uses real free space (controlled here).
        let (server, _) = make_server(true);
        let _guard = set_base(&server);
        crate::data::override_disk(Some(MIB));
        let root = temp_root("space");
        let err = acquire(&root, repo(), "main", &|_| {}, &|| false).unwrap_err();
        assert!(format!("{err:#}").contains("Insufficient storage"), "{err:#}");
        assert!(!root.join("hf").join("test-owner--tiny-model").join("9fb191250dd56d0ba7ec9785a025ed29c03d5998").join(contract::MANIFEST_FILE).exists());
        crate::data::clear_disk_override();
        let _ = fs::remove_dir_all(&root);
        drop(_guard);

        // Gated/private response yields an actionable message and no retry loop.
        let (server, _) = make_server(true);
        server.state.lock().unwrap().status_override = Some(403);
        let _guard = set_base(&server);
        let root = temp_root("gated");
        let err = acquire(&root, repo(), "main", &|_| {}, &|| false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("gated or private") && msg.contains("HF_TOKEN"), "{msg}");
        let reqs = server.requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/config.json");
        assert_eq!(reqs.len(), 1, "denied access is not retried");
        assert!(server
            .requests_for("/test-owner/tiny-model/resolve/9fb191250dd56d0ba7ec9785a025ed29c03d5998/model.safetensors")
            .is_empty());
        let _ = fs::remove_dir_all(&root);
        drop(_guard);

        // Integrity mismatch against revision metadata is rejected and discarded.
        let (server, _) = make_server(true);
        {
            let mut st = server.state.lock().unwrap();
            let bad = "0".repeat(64);
            st.tree[3]["lfs"]["oid"] = json!(bad);
        }
        let _guard = set_base(&server);
        let root = temp_root("digest");
        let err = acquire(&root, repo(), "main", &|_| {}, &|| false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("SHA-256"), "{msg}");
        let dir = root.join("hf").join("test-owner--tiny-model").join("9fb191250dd56d0ba7ec9785a025ed29c03d5998");
        assert!(!dir.join(contract::MANIFEST_FILE).exists());
        assert!(!dir.join("model.safetensors").exists());
        assert!(!dir.join(".model.safetensors.part").exists());
        let _ = fs::remove_dir_all(&root);
    }
}
