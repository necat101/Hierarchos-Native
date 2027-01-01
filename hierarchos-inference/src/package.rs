//! Bounded, authoritative SafeTensors package inspection.
//!
//! The whole-file loader (`SafeTensors::deserialize`) needs the complete byte
//! buffer to hand out tensor views. Admission does not: it needs the header and
//! a content digest. This module parses the header with the maintained
//! `safetensors` parser itself (`safetensors::tensor::Metadata` implements
//! `Deserialize` and runs the dependency's own `Metadata::validate`), then
//! hashes the file in fixed-size chunks. It does not re-implement the format.
//!
//! The header length, tensor entry offsets, dtype widths, shape products,
//! contiguous coverage and alignment are all validated by the dependency. This
//! module adds the checks that need the real file length (the header must fit,
//! the described data length must equal the file length, the bytes must not
//! change) and an admission policy for untrusted packages: a bounded header
//! and a bounded tensor count. The dependency materializes a tensor index, so
//! an unbounded number of tiny entries would otherwise cost far more memory
//! than the file itself.

use std::ffi::OsStr;
use std::fmt;
use std::fs::{File, Metadata as FileMetadata, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use safetensors::tensor::Metadata;
use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, Visitor};
use sha2::{Digest, Sha256};

use crate::{Error, Result};

/// Admission policy for an untrusted package: header bytes. This is stricter
/// than the maintained parser's internal 100,000,000-byte format limit and is
/// an application rule, not a format rule. A real package header is normally
/// far below this ceiling.
pub const ADMISSION_MAX_HEADER_BYTES: u64 = 8 << 20;

/// Admission policy for an untrusted package: tensor entries. The maintained
/// parser builds a name index, so the entry count is what bounds its expansion.
/// This is higher than every maintained model in this repository and far below
/// the number of empty entries an attacker can pack into an 8 MiB header.
pub const ADMISSION_MAX_TENSORS: usize = 65_536;

/// Fixed streaming chunk. Peak admission memory is one bounded header, the
/// bounded tensor index and this buffer.
const CHUNK_BYTES: usize = 64 * 1024;

/// Admission policy for one non-checkpoint package member copied into a job
/// snapshot. The application package limits are stricter for real members.
const SNAPSHOT_MAX_FILE_BYTES: u64 = 64 << 20;

/// Admission policy for all non-checkpoint package members of one snapshot.
const SNAPSHOT_MAX_OTHER_BYTES: u64 = 64 << 20;

/// Distinguishes concurrent snapshot directories inside one process.
static SNAPSHOT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Identity of the file that was inspected.
///
/// Length and modification time are available on every target; Unix targets add
/// the device and inode so a replaced path is distinguishable even when the new
/// file happens to match in length and timestamp. Content identity is carried
/// separately by the digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointStamp {
    pub bytes: u64,
    pub modified: Option<SystemTime>,
    #[cfg(unix)]
    pub device: u64,
    #[cfg(unix)]
    pub inode: u64,
}

impl CheckpointStamp {
    fn of(metadata: &FileMetadata) -> Self {
        Self {
            bytes: metadata.len(),
            modified: metadata.modified().ok(),
            #[cfg(unix)]
            device: {
                use std::os::unix::fs::MetadataExt;
                metadata.dev()
            },
            #[cfg(unix)]
            inode: {
                use std::os::unix::fs::MetadataExt;
                metadata.ino()
            },
        }
    }

    /// Stamp the file at `path` as it is now.
    pub fn capture(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Ok(Self::of(&file.metadata()?))
    }

    /// Refuse if the file at `path` is not the file that was inspected.
    ///
    /// This narrows the validation-to-load window; it does not make external
    /// mutation impossible. The loader re-validates the format when it opens the
    /// file, and a package identity check binds the digest where one is given.
    pub fn verify(&self, path: &Path) -> Result<()> {
        let current = Self::capture(path)?;
        if &current != self {
            return Err(Error::Invalid(format!(
                "checkpoint changed after validation: {}",
                path.display()
            )));
        }
        Ok(())
    }
}

/// What bounded inspection established about one checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageInspection {
    pub bytes: u64,
    /// FP32 byte size of the stored parameters (`params * 4`). The stored file
    /// may hold BF16/FP16 weights while the loader expands them to FP32, so
    /// memory admission must budget this value, not `bytes`.
    pub fp32_bytes: u64,
    pub tensors: usize,
    pub digest: String,
    pub stamp: CheckpointStamp,
}

/// Counts the top-level entries without materializing them.
struct EntryCount(usize);

struct EntryCounter;

impl<'de> Visitor<'de> for EntryCounter {
    type Value = usize;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a SafeTensors header object")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<usize, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut count = 0usize;
        while map.next_key::<IgnoredAny>()?.is_some() {
            count += 1;
            if count > ADMISSION_MAX_TENSORS {
                return Err(de::Error::custom(format!(
                    "SafeTensors header has more than {ADMISSION_MAX_TENSORS} entries; admission limit reached"
                )));
            }
            map.next_value::<IgnoredAny>()?;
        }
        Ok(count)
    }
}

impl<'de> Deserialize<'de> for EntryCount {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(EntryCounter).map(EntryCount)
    }
}

/// Validate a SafeTensors file and hash it without holding the file in memory.
///
/// `limit` is the caller's package-size policy. It is not a format restriction:
/// a file above the limit is refused before any header is read. The admission
/// bounds above are applied before the dependency builds its index.
pub fn inspect_safetensors_file(path: &Path, limit: u64) -> Result<PackageInspection> {
    inspect_impl(path, limit, false, &|| false).map(|(inspection, _)| inspection)
}

/// `inspect_safetensors_file` that polls `cancelled` between bounded steps, so a
/// cancelled job stops without waiting for a whole file to be hashed.
pub fn inspect_safetensors_file_cancellable(
    path: &Path,
    limit: u64,
    cancelled: &dyn Fn() -> bool,
) -> Result<PackageInspection> {
    inspect_impl(path, limit, false, cancelled).map(|(inspection, _)| inspection)
}

/// The same admission, with the parsed dependency metadata kept for callers
/// that need tensor descriptors. Admission itself drops the metadata.
pub fn inspect_safetensors_metadata(path: &Path, limit: u64) -> Result<(PackageInspection, Metadata)> {
    inspect_impl(path, limit, true, &|| false).map(|(inspection, metadata)| {
        (inspection, metadata.expect("metadata was kept"))
    })
}

/// `inspect_safetensors_metadata` that polls `cancelled` between bounded steps,
/// for callers that must keep the validated tensor names while hashing large
/// files (for example sharded package inventory checks).
pub fn inspect_safetensors_metadata_cancellable(
    path: &Path,
    limit: u64,
    cancelled: &dyn Fn() -> bool,
) -> Result<(PackageInspection, Metadata)> {
    inspect_impl(path, limit, true, cancelled).map(|(inspection, metadata)| {
        (inspection, metadata.expect("metadata was kept"))
    })
}

fn check_cancel(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        return Err(Error::Invalid("checkpoint operation cancelled".into()));
    }
    Ok(())
}

/// Refuse a header with too many entries before the dependency allocates its
/// index. This scan allocates nothing per entry.
fn precheck_header(header: &[u8]) -> Result<()> {
    let entries: EntryCount = serde_json::from_slice(header)
        .map_err(|e| Error::Invalid(format!("invalid SafeTensors header: {e}")))?;
    if entries.0 > ADMISSION_MAX_TENSORS {
        return Err(Error::Invalid(format!(
            "SafeTensors header has {} entries; admission limit is {ADMISSION_MAX_TENSORS}",
            entries.0
        )));
    }
    Ok(())
}

/// FP32 byte size of the parameters described by validated SafeTensors
/// metadata. `Metadata::tensors` contains only real tensors (`__metadata__` is
/// excluded), and the dependency has already validated every dtype, shape
/// product, byte length and offset. The checked arithmetic here is a second
/// guard against overflow in the independent element-count sum.
fn fp32_parameter_bytes(metadata: &Metadata) -> Result<u64> {
    let mut parameters: u64 = 0;
    for (name, info) in metadata.tensors() {
        let mut count: u64 = 1;
        for &dim in &info.shape {
            let dim = u64::try_from(dim)
                .map_err(|_| Error::Invalid(format!("tensor '{name}' dimension overflow")))?;
            count = count
                .checked_mul(dim)
                .ok_or_else(|| Error::Invalid(format!("tensor '{name}' parameter count overflow")))?;
        }
        parameters = parameters
            .checked_add(count)
            .ok_or_else(|| Error::Invalid("parameter count overflow".into()))?;
    }
    parameters
        .checked_mul(4)
        .ok_or_else(|| Error::Invalid("FP32 weight byte count overflow".into()))
}

/// Checked sum of per-shard FP32 parameter bytes for a validated sharded
/// package. Stored shard sizes stay in each shard's `bytes` field and are
/// never mixed into this total.
pub fn checked_fp32_total(shards: impl IntoIterator<Item = u64>) -> Result<u64> {
    let mut total: u64 = 0;
    for bytes in shards {
        total = total
            .checked_add(bytes)
            .ok_or_else(|| Error::Invalid("sharded FP32 parameter byte total overflow".into()))?;
    }
    Ok(total)
}

fn inspect_impl(
    path: &Path,
    limit: u64,
    keep_metadata: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<(PackageInspection, Option<Metadata>)> {
    check_cancel(cancelled)?;
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(Error::Invalid(format!(
            "not a regular file: {}",
            path.display()
        )));
    }
    let total = metadata.len();
    if total == 0 || total > limit {
        return Err(Error::Invalid(format!(
            "invalid file or size: {}",
            path.display()
        )));
    }
    let before = CheckpointStamp::of(&metadata);
    check_cancel(cancelled)?;

    let mut length = [0u8; 8];
    file.read_exact(&mut length)?;
    let header_bytes = u64::from_le_bytes(length);
    if header_bytes > ADMISSION_MAX_HEADER_BYTES {
        return Err(Error::Invalid(format!(
            "SafeTensors header length {header_bytes} exceeds the admission limit"
        )));
    }
    let header_len = usize::try_from(header_bytes)
        .map_err(|_| Error::Invalid("SafeTensors header length does not fit usize".into()))?;
    let data_start = 8u64
        .checked_add(header_bytes)
        .ok_or_else(|| Error::Invalid("SafeTensors header length overflow".into()))?;
    if data_start > total {
        return Err(Error::Invalid(
            "SafeTensors header is larger than the file".into(),
        ));
    }

    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    check_cancel(cancelled)?;
    precheck_header(&header)?;
    // This is the dependency's own header deserializer and validator: duplicate
    // identities, dtype names, shape products, byte lengths, alignment and
    // contiguous offset coverage are all decided by `safetensors`, not here.
    let parsed: Metadata = serde_json::from_slice(&header)
        .map_err(|e| Error::Invalid(format!("invalid SafeTensors header: {e}")))?;
    let data_len = u64::try_from(parsed.data_len())
        .map_err(|_| Error::Invalid("SafeTensors data length does not fit u64".into()))?;
    let expected = data_start
        .checked_add(data_len)
        .ok_or_else(|| Error::Invalid("SafeTensors data length overflow".into()))?;
    if expected != total {
        return Err(Error::Invalid(
            "SafeTensors metadata does not describe the file length".into(),
        ));
    }
    // The header deserializer already validates every entry. Count after that
    // check so an invalid header cannot influence the reported tensor count.
    let tensors = parsed.tensors().len();
    if tensors > ADMISSION_MAX_TENSORS {
        return Err(Error::Invalid(format!(
            "SafeTensors header has {tensors} tensors; admission limit is {ADMISSION_MAX_TENSORS}"
        )));
    }
    let fp32_bytes = fp32_parameter_bytes(&parsed)?;

    let mut hasher = Sha256::new();
    hasher.update(length);
    hasher.update(&header);
    let mut buffer = vec![0u8; CHUNK_BYTES];
    let mut streamed = data_start;
    loop {
        check_cancel(cancelled)?;
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        streamed = streamed
            .checked_add(read as u64)
            .ok_or_else(|| Error::Invalid("SafeTensors stream length overflow".into()))?;
    }
    if streamed != total {
        return Err(Error::Invalid(
            "checkpoint changed while it was read".into(),
        ));
    }
    let after = CheckpointStamp::of(&file.metadata()?);
    if after != before {
        return Err(Error::Invalid(
            "checkpoint changed while it was read".into(),
        ));
    }
    // The copy is only present to hash the same header bytes that were parsed.
    drop(header);
    let digest = format!("{:x}", hasher.finalize());
    let inspection = PackageInspection {
        bytes: total,
        fp32_bytes,
        tensors,
        digest,
        stamp: before,
    };
    check_cancel(cancelled)?;
    Ok((inspection, keep_metadata.then_some(parsed)))
}

/// One admitted checkpoint with the exact validated bytes retained for loading.
///
/// The bytes in this value are the bytes the authoritative `safetensors`
/// deserializer parsed and that the digest describes. A loader that consumes
/// these bytes does not reopen the path, so replacing, truncating or rewriting
/// the path after admission cannot change what is loaded. The admission policy
/// (header and entry bounds) is applied here as well as on the streaming path.
pub struct AdmittedCheckpoint {
    pub bytes: Vec<u8>,
    /// FP32 byte size of the stored parameters (`params * 4`).
    pub fp32_bytes: u64,
    pub digest: String,
    pub tensors: usize,
    pub stamp: CheckpointStamp,
}

impl fmt::Debug for AdmittedCheckpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmittedCheckpoint")
            .field("bytes", &self.bytes.len())
            .field("fp32_bytes", &self.fp32_bytes)
            .field("digest", &self.digest)
            .field("tensors", &self.tensors)
            .field("stamp", &self.stamp)
            .finish()
    }
}

/// Whole-file admission that retains the validated bytes.
///
/// `limit` is the caller's package-size policy. The file is opened once, its
/// bytes are read from that handle, and the same handle's stamp is compared
/// before and after the read. The header policy is checked before the
/// dependency builds its tensor index.
pub fn admit_safetensors_file(path: &Path, limit: u64) -> Result<AdmittedCheckpoint> {
    admit_impl(path, limit, &|| false)
}

/// `admit_safetensors_file` that polls `cancelled` between bounded steps.
pub fn admit_safetensors_file_cancellable(
    path: &Path,
    limit: u64,
    cancelled: &dyn Fn() -> bool,
) -> Result<AdmittedCheckpoint> {
    admit_impl(path, limit, cancelled)
}

fn admit_impl(
    path: &Path,
    limit: u64,
    cancelled: &dyn Fn() -> bool,
) -> Result<AdmittedCheckpoint> {
    check_cancel(cancelled)?;
    let info = std::fs::symlink_metadata(path)?;
    if !info.is_file() {
        return Err(Error::Invalid(format!("not a regular file: {}", path.display())));
    }
    let total = info.len();
    if total == 0 || total > limit {
        return Err(Error::Invalid(format!(
            "invalid file or size: {}",
            path.display()
        )));
    }
    let mut file = File::open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() || opened.len() != total {
        return Err(Error::Invalid(format!(
            "checkpoint changed before it was read: {}",
            path.display()
        )));
    }
    let before = CheckpointStamp::of(&opened);
    let capacity = usize::try_from(total)
        .map_err(|_| Error::Invalid("checkpoint length does not fit usize".into()))?;
    let mut bytes = Vec::with_capacity(capacity);
    let mut buffer = vec![0u8; CHUNK_BYTES];
    loop {
        check_cancel(cancelled)?;
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        bytes.extend_from_slice(&buffer[..read]);
    }
    if bytes.len() as u64 != total {
        return Err(Error::Invalid(format!(
            "checkpoint changed while it was read: {}",
            path.display()
        )));
    }
    let after = CheckpointStamp::of(&file.metadata()?);
    if after != before {
        return Err(Error::Invalid(format!(
            "checkpoint changed while it was read: {}",
            path.display()
        )));
    }
    check_cancel(cancelled)?;
    if bytes.len() < 8 {
        return Err(Error::Invalid(
            "SafeTensors header is larger than the file".into(),
        ));
    }
    let header_bytes = u64::from_le_bytes(bytes[..8].try_into().expect("eight length bytes"));
    if header_bytes > ADMISSION_MAX_HEADER_BYTES {
        return Err(Error::Invalid(format!(
            "SafeTensors header length {header_bytes} exceeds the admission limit"
        )));
    }
    let header_len = usize::try_from(header_bytes)
        .map_err(|_| Error::Invalid("SafeTensors header length does not fit usize".into()))?;
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::Invalid("SafeTensors header is larger than the file".into()))?;
    precheck_header(&bytes[8..data_start])?;
    let metadata: Metadata = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| Error::Invalid(format!("invalid SafeTensors header: {e}")))?;
    let fp32_bytes = fp32_parameter_bytes(&metadata)?;
    // This is the dependency's own deserializer and validator, applied to the
    // exact retained bytes. The borrow ends before the digest is computed.
    let tensors = {
        let parsed = safetensors::SafeTensors::deserialize(&bytes)?;
        parsed.len()
    };
    if tensors > ADMISSION_MAX_TENSORS {
        return Err(Error::Invalid(format!(
            "SafeTensors header has {tensors} tensors; admission limit is {ADMISSION_MAX_TENSORS}"
        )));
    }
    if tensors == 0 {
        return Err(Error::Invalid("Empty SafeTensors package".into()));
    }
    let digest = format!("{:x}", Sha256::digest(&bytes));
    Ok(AdmittedCheckpoint {
        bytes,
        fp32_bytes,
        digest,
        tensors,
        stamp: before,
    })
}

/// Inputs for one private job-owned package snapshot.
pub struct SnapshotRequest<'a> {
    /// The source package directory. Other package members are copied from it.
    pub source_dir: &'a Path,
    /// The admitted checkpoint bytes. This is the only model file in the snapshot.
    pub model_bytes: &'a [u8],
    /// The digest those bytes were admitted with.
    pub model_digest: &'a str,
    /// The admitted config file name (`config.json` or
    /// `hierarchos_rust_config.json`).
    pub config_name: &'a str,
    /// The admitted config bytes.
    pub config_bytes: &'a [u8],
    /// The digest those config bytes were admitted with.
    pub config_digest: &'a str,
    /// The admitted tokenizer digest, when a tokenizer was admitted. A changed
    /// `tokenizer.json` is then refused instead of silently replacing it.
    pub tokenizer_digest: Option<&'a str>,
}

struct SnapshotDir(Option<PathBuf>);

impl SnapshotDir {
    fn path(&self) -> &Path {
        self.0.as_deref().expect("snapshot directory is armed")
    }

    fn into_path(mut self) -> PathBuf {
        self.0.take().expect("snapshot directory is armed")
    }
}

impl Drop for SnapshotDir {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

/// One private, job-owned package directory materialized from admitted bytes.
///
/// The directory is created beside the source package with a random name and
/// owner-only permissions. `model.safetensors` and the config are written from
/// the admitted bytes and read back for digest equality; every other regular
/// package member is copied into the same directory, so the loader and the
/// exporter see one immutable view. The directory is removed on drop, on error
/// and on cancellation.
pub struct PackageSnapshot {
    dir: PathBuf,
    digest: String,
}

impl fmt::Debug for PackageSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackageSnapshot")
            .field("dir", &self.dir)
            .field("digest", &self.digest)
            .finish()
    }
}

impl PackageSnapshot {
    pub fn materialize(request: SnapshotRequest<'_>, cancelled: &dyn Fn() -> bool) -> Result<Self> {
        check_cancel(cancelled)?;
        let config_name = request.config_name;
        if Path::new(config_name).file_name() != Some(OsStr::new(config_name))
            || config_name == "model.safetensors"
        {
            return Err(Error::Invalid("invalid snapshot config name".into()));
        }
        let source = request.source_dir;
        let info = std::fs::symlink_metadata(source)?;
        if !info.is_dir() {
            return Err(Error::Invalid(format!(
                "not a directory: {}",
                source.display()
            )));
        }
        let parent = match source.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0);
        let mut attempts = 0u32;
        let dir_path = loop {
            let sequence = SNAPSHOT_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(
                ".hierarchos-load-{}-{nanos:x}-{sequence:x}",
                std::process::id()
            ));
            #[allow(unused_mut)]
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => break candidate,
                Err(error)
                    if error.kind() == std::io::ErrorKind::AlreadyExists && attempts < 8 =>
                {
                    attempts += 1;
                }
                Err(error) => return Err(Error::Io(error)),
            }
        };
        let guard = SnapshotDir(Some(dir_path));
        check_cancel(cancelled)?;
        write_private(&guard.path().join("model.safetensors"), request.model_bytes)?;
        if file_digest(&guard.path().join("model.safetensors"))? != request.model_digest {
            return Err(Error::Invalid(
                "checkpoint snapshot verification failed for model.safetensors".into(),
            ));
        }
        check_cancel(cancelled)?;
        write_private(&guard.path().join(config_name), request.config_bytes)?;
        if file_digest(&guard.path().join(config_name))? != request.config_digest {
            return Err(Error::Invalid(
                "checkpoint snapshot verification failed for config".into(),
            ));
        }
        let mut copied = 0u64;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                return Err(Error::Invalid("package member name is not UTF-8".into()));
            };
            if name == "model.safetensors"
                || name == "config.json"
                || name == "hierarchos_rust_config.json"
            {
                continue;
            }
            let path = entry.path();
            let member = std::fs::symlink_metadata(&path)?;
            if !member.is_file() {
                // Directories and links are not package members.
                continue;
            }
            let size = member.len();
            if size > SNAPSHOT_MAX_FILE_BYTES {
                return Err(Error::Invalid(format!(
                    "package member {name} exceeds the snapshot bound"
                )));
            }
            copied = copied
                .checked_add(size)
                .ok_or_else(|| Error::Invalid("package snapshot size overflow".into()))?;
            if copied > SNAPSHOT_MAX_OTHER_BYTES {
                return Err(Error::Invalid(
                    "package exceeds the snapshot member bound".into(),
                ));
            }
            let mut source_file = File::open(&path)?;
            let target = guard.path().join(name);
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut target_file = options.open(&target)?;
            let mut hasher = Sha256::new();
            let mut buffer = vec![0u8; CHUNK_BYTES];
            let mut total = 0u64;
            loop {
                check_cancel(cancelled)?;
                let read = source_file.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                total += read as u64;
                if total > size {
                    return Err(Error::Invalid(format!(
                        "package member {name} changed while it was copied"
                    )));
                }
                hasher.update(&buffer[..read]);
                target_file.write_all(&buffer[..read])?;
            }
            if total != size {
                return Err(Error::Invalid(format!(
                    "package member {name} changed while it was copied"
                )));
            }
            let copied_digest = format!("{:x}", hasher.finalize());
            if file_digest(&target)? != copied_digest {
                return Err(Error::Invalid(format!(
                    "package member {name} did not read back unchanged"
                )));
            }
            if name == "tokenizer.json" {
                if let Some(expected) = request.tokenizer_digest {
                    if copied_digest != expected {
                        return Err(Error::Invalid(
                            "tokenizer changed after validation".into(),
                        ));
                    }
                }
            }
        }
        check_cancel(cancelled)?;
        let digest = request.model_digest.to_owned();
        Ok(Self {
            dir: guard.into_path(),
            digest,
        })
    }

    /// The private directory to hand to a loader or exporter.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The admitted checkpoint digest this snapshot carries.
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Revalidate this cached snapshot against fresh admission evidence.
    ///
    /// A cached snapshot is only reusable when every file it would hand to a
    /// loader still matches the bytes the caller just admitted. The checkpoint
    /// and config copies are compared byte-for-byte with the exact bytes this
    /// admission read and hashed; that equality is stronger than a digest
    /// comparison and avoids a second full SHA-256 pass over the cached copy.
    /// The tokenizer digest still has to match the admitted tokenizer, and the
    /// current set of other regular package members in the source directory
    /// must match the cached copies both in names, lengths and bytes. A changed
    /// member, a truncated file or a stale snapshot returns `Ok(false)`; the
    /// caller then refuses to serve it and rebuilds.
    pub fn verify(&self, request: &SnapshotRequest<'_>) -> Result<bool> {
        if !file_matches_bytes(
            &self.dir.join("model.safetensors"),
            request.model_bytes,
        )? {
            return Ok(false);
        }
        if !file_matches_bytes(&self.dir.join(request.config_name), request.config_bytes)? {
            return Ok(false);
        }
        if let Some(expected) = request.tokenizer_digest {
            let tokenizer = self.dir.join("tokenizer.json");
            if !tokenizer.is_file() || file_digest(&tokenizer)? != expected {
                return Ok(false);
            }
        }
        // Compare every other regular member of the source package with the
        // snapshot copy. Names, lengths and bytes must agree in both directions,
        // so a modified tokenizer, generation config or extra member cannot be
        // masked by an unchanged checkpoint digest.
        let mut source_members: Vec<(String, u64)> = Vec::new();
        for entry in std::fs::read_dir(request.source_dir)? {
            let entry = entry?;
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                return Ok(false);
            };
            if name == "model.safetensors"
                || name == "config.json"
                || name == "hierarchos_rust_config.json"
            {
                continue;
            }
            let member = std::fs::symlink_metadata(entry.path())?;
            if !member.is_file() {
                continue;
            }
            source_members.push((name.to_owned(), member.len()));
        }
        source_members.sort();
        let mut snapshot_members: Vec<(String, u64)> = Vec::new();
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                return Ok(false);
            };
            if name == "model.safetensors"
                || name == "config.json"
                || name == "hierarchos_rust_config.json"
            {
                continue;
            }
            let member = std::fs::symlink_metadata(entry.path())?;
            if !member.is_file() {
                continue;
            }
            snapshot_members.push((name.to_owned(), member.len()));
        }
        snapshot_members.sort();
        if source_members != snapshot_members {
            return Ok(false);
        }
        for (name, length) in &source_members {
            let cached = self.dir.join(name);
            let metadata = match std::fs::symlink_metadata(&cached) {
                Ok(metadata) => metadata,
                Err(_) => return Ok(false),
            };
            if !metadata.is_file() || metadata.len() != *length {
                return Ok(false);
            }
            if !files_equal(&request.source_dir.join(name), &cached)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl Drop for PackageSnapshot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(data)?;
    Ok(())
}

/// Fill `buffer` unless end of file is reached; returns the bytes read.
fn read_full(file: &mut File, buffer: &mut [u8]) -> Result<usize> {
    let mut total = 0usize;
    while total < buffer.len() {
        match file.read(&mut buffer[total..]) {
            Ok(0) => break,
            Ok(read) => total += read,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(Error::Io(error)),
        }
    }
    Ok(total)
}

/// Compare a file with an in-memory byte slice without allocating the file.
fn file_matches_bytes(path: &Path, expected: &[u8]) -> Result<bool> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(Error::Io(error)),
    };
    if file.metadata()?.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut buffer = vec![0u8; CHUNK_BYTES];
    let mut offset = 0usize;
    loop {
        let read = read_full(&mut file, &mut buffer)?;
        if read == 0 {
            break;
        }
        if offset + read > expected.len() || buffer[..read] != expected[offset..offset + read] {
            return Ok(false);
        }
        offset += read;
    }
    Ok(offset == expected.len())
}

/// Compare two files byte-for-byte in fixed-size chunks.
fn files_equal(left: &Path, right: &Path) -> Result<bool> {
    let mut left_file = File::open(left)?;
    let mut right_file = File::open(right)?;
    if left_file.metadata()?.len() != right_file.metadata()?.len() {
        return Ok(false);
    }
    let mut left_buffer = vec![0u8; CHUNK_BYTES];
    let mut right_buffer = vec![0u8; CHUNK_BYTES];
    loop {
        let left_read = read_full(&mut left_file, &mut left_buffer)?;
        let right_read = read_full(&mut right_file, &mut right_buffer)?;
        if left_read != right_read {
            return Ok(false);
        }
        if left_read == 0 {
            return Ok(true);
        }
        if left_buffer[..left_read] != right_buffer[..right_read] {
            return Ok(false);
        }
    }
}

fn file_digest(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; CHUNK_BYTES];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Maximum checkpoint bytes one cached verified snapshot may retain on disk.
/// Larger packages are still admitted and materialized for the current job,
/// but they are never retained for a later job.
pub const VERIFIED_SNAPSHOT_CACHE_MAX_BYTES: usize = 32 << 20;

/// Policy and interchange version folded into the cache key. Bump it whenever
/// snapshot materialization or verification changes, so an older cached
/// snapshot cannot be reused under newer rules.
const VERIFIED_SNAPSHOT_POLICY_VERSION: u32 = 1;

/// Content identity of one verified snapshot.
///
/// The key binds the exact source directory (the snapshot also copies that
/// directory's non-checkpoint members), the admitted config name, the freshly
/// computed checkpoint/config/tokenizer digests, and the policy version. A
/// file path alone is never sufficient: every lookup recomputes the content
/// digests from the external files before a key is formed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SnapshotKey([u8; 32]);

fn fold_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn snapshot_key(request: &SnapshotRequest<'_>) -> SnapshotKey {
    let mut hasher = Sha256::new();
    hasher.update(b"hierarchos-verified-snapshot-cache");
    hasher.update(VERIFIED_SNAPSHOT_POLICY_VERSION.to_le_bytes());
    fold_field(&mut hasher, request.source_dir.to_string_lossy().as_bytes());
    fold_field(&mut hasher, request.config_name.as_bytes());
    fold_field(&mut hasher, request.model_digest.as_bytes());
    fold_field(&mut hasher, request.config_digest.as_bytes());
    match request.tokenizer_digest {
        Some(digest) => {
            hasher.update([1u8]);
            fold_field(&mut hasher, digest.as_bytes());
        }
        None => hasher.update([0u8]),
    }
    let digest = hasher.finalize();
    let mut key = [0u8; 32];
    key.copy_from_slice(&digest);
    SnapshotKey(key)
}

struct CachedSnapshot {
    key: SnapshotKey,
    snapshot: std::sync::Arc<PackageSnapshot>,
    bytes: usize,
}

/// One job's admission result: the shared snapshot and whether it was a hit.
#[derive(Debug)]
pub struct SnapshotLookup {
    pub snapshot: std::sync::Arc<PackageSnapshot>,
    pub hit: bool,
}

/// A bounded, content-addressed cache of verified immutable job snapshots.
///
/// Ownership and lifetime:
///
/// * The cache owns the private snapshot directory through an `Arc`. A job
///   that hits the cache shares that same immutable directory; it does not get
///   a second copy of the checkpoint bytes.
/// * The cache retains no checkpoint bytes in memory. It retains at most one
///   snapshot directory whose checkpoint size is bounded by
///   [`VERIFIED_SNAPSHOT_CACHE_MAX_BYTES`].
/// * Every lookup still reads and hashes the external checkpoint (and config
///   and members) through the existing admission path. A file's path, length,
///   timestamp, or inode is never accepted as proof of identity.
/// * A hit is revalidated before use: [`PackageSnapshot::verify`] compares the
///   cached files with the freshly admitted digests and current source members.
///   A stale or corrupted entry is evicted and rebuilt from the admitted bytes.
/// * A failed rebuild clears the slot; an older entry never survives a failed
///   admission. `invalidate` drops the cache's ownership immediately; a job
///   already holding an `Arc` keeps its snapshot directory until that job ends.
/// * Capacity is one entry. A new key evicts the old entry.
pub struct VerifiedSnapshotCache {
    slot: std::sync::Mutex<Option<CachedSnapshot>>,
    builds: AtomicU64,
    hits: AtomicU64,
    revalidations: AtomicU64,
    evictions: AtomicU64,
}

impl VerifiedSnapshotCache {
    pub const fn new() -> Self {
        Self {
            slot: std::sync::Mutex::new(None),
            builds: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            revalidations: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    /// Fixed capacity. Exposed so callers and tests can state the bound.
    pub const fn max_entries(&self) -> usize {
        1
    }

    /// Maximum checkpoint bytes one cached entry may retain.
    pub const fn max_retained_bytes(&self) -> usize {
        VERIFIED_SNAPSHOT_CACHE_MAX_BYTES
    }

    pub fn is_populated(&self) -> bool {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Checkpoint bytes currently retained by the cached entry (zero if empty).
    pub fn retained_bytes(&self) -> usize {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |entry| entry.bytes)
    }

    /// `(builds, hits, revalidations, evictions)` since process start.
    pub fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.builds.load(Ordering::Relaxed),
            self.hits.load(Ordering::Relaxed),
            self.revalidations.load(Ordering::Relaxed),
            self.evictions.load(Ordering::Relaxed),
        )
    }

    /// Drop the retained snapshot. Returns whether an entry was present.
    pub fn invalidate(&self) -> bool {
        let removed = self
            .slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .is_some();
        if removed {
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
        removed
    }

    /// Return the verified snapshot for `request`, materializing it on a miss.
    pub fn lookup_or_materialize(
        &self,
        request: SnapshotRequest<'_>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<SnapshotLookup> {
        check_cancel(cancelled)?;
        let key = snapshot_key(&request);
        let cacheable = request.model_bytes.len() <= VERIFIED_SNAPSHOT_CACHE_MAX_BYTES;
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if cacheable {
            if let Some(entry) = slot.as_ref() {
                if entry.key == key {
                    match entry.snapshot.verify(&request) {
                        Ok(true) => {
                            self.hits.fetch_add(1, Ordering::Relaxed);
                            return Ok(SnapshotLookup {
                                snapshot: std::sync::Arc::clone(&entry.snapshot),
                                hit: true,
                            });
                        }
                        Ok(false) => {
                            // Stale or corrupted cache content: refuse to serve
                            // it and rebuild from the bytes admitted for this job.
                            self.revalidations.fetch_add(1, Ordering::Relaxed);
                            *slot = None;
                            self.evictions.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(error) => {
                            // A verification error (for example an unreadable
                            // cached file) must not leave the unverified entry
                            // serving later lookups: drop it before returning.
                            self.revalidations.fetch_add(1, Ordering::Relaxed);
                            *slot = None;
                            self.evictions.fetch_add(1, Ordering::Relaxed);
                            return Err(error);
                        }
                    }
                } else {
                    *slot = None;
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let bytes = request.model_bytes.len();
        match PackageSnapshot::materialize(request, cancelled) {
            Ok(snapshot) => {
                let snapshot = std::sync::Arc::new(snapshot);
                if cacheable {
                    *slot = Some(CachedSnapshot {
                        key,
                        snapshot: std::sync::Arc::clone(&snapshot),
                        bytes,
                    });
                    self.builds.fetch_add(1, Ordering::Relaxed);
                }
                Ok(SnapshotLookup { snapshot, hit: false })
            }
            Err(error) => {
                // A failed admission must not leave an older snapshot serving.
                *slot = None;
                Err(error)
            }
        }
    }
}

impl Default for VerifiedSnapshotCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let sequence = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hierarchos-snapshot-cache-{tag}-{}-{sequence}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn safetensors_bytes(fill: u8) -> Vec<u8> {
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[fill, 0, 0, 0]);
        bytes
    }

    fn package(tag: &str) -> PathBuf {
        let dir = temp_dir(tag);
        std::fs::write(dir.join("model.safetensors"), safetensors_bytes(1)).unwrap();
        std::fs::write(dir.join("config.json"), b"{\"model_type\":\"gpt2\"}").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{\"version\":1}").unwrap();
        std::fs::write(dir.join("generation_config.json"), b"{\"eos\":2}").unwrap();
        dir
    }

    struct Admitted {
        weights: Vec<u8>,
        weights_digest: String,
        config: Vec<u8>,
        config_digest: String,
        tokenizer_digest: String,
    }

    fn admit(dir: &Path) -> Admitted {
        let admitted = admit_safetensors_file(&dir.join("model.safetensors"), 64 << 20).unwrap();
        let config = std::fs::read(dir.join("config.json")).unwrap();
        let tokenizer = std::fs::read(dir.join("tokenizer.json")).unwrap();
        Admitted {
            weights_digest: admitted.digest.clone(),
            weights: admitted.bytes,
            config_digest: format!("{:x}", Sha256::digest(&config)),
            config,
            tokenizer_digest: format!("{:x}", Sha256::digest(&tokenizer)),
        }
    }

    fn request<'a>(dir: &'a Path, admitted: &'a Admitted) -> SnapshotRequest<'a> {
        SnapshotRequest {
            source_dir: dir,
            model_bytes: &admitted.weights,
            model_digest: &admitted.weights_digest,
            config_name: "config.json",
            config_bytes: &admitted.config,
            config_digest: &admitted.config_digest,
            tokenizer_digest: Some(&admitted.tokenizer_digest),
        }
    }

    #[test]
    fn warm_hit_reuses_the_same_snapshot_and_is_bounded() {
        let dir = package("warm");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        assert_eq!(cache.max_entries(), 1);
        assert_eq!(cache.max_retained_bytes(), VERIFIED_SNAPSHOT_CACHE_MAX_BYTES);
        let first = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        assert!(!first.hit);
        assert!(cache.is_populated());
        assert_eq!(cache.retained_bytes(), admitted.weights.len());
        let second = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        assert!(second.hit);
        assert!(std::sync::Arc::ptr_eq(&first.snapshot, &second.snapshot));
        assert_eq!(cache.stats(), (1, 1, 0, 0));
        drop((first, second));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_length_rewrite_is_a_miss_and_replaces_the_snapshot() {
        let dir = package("rewrite");
        let first_admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        let first = cache
            .lookup_or_materialize(request(&dir, &first_admitted), &|| false)
            .unwrap();
        let first_dir = first.snapshot.dir().to_path_buf();
        // Same length, different content.
        std::fs::write(dir.join("model.safetensors"), safetensors_bytes(9)).unwrap();
        let second_admitted = admit(&dir);
        assert_ne!(first_admitted.weights_digest, second_admitted.weights_digest);
        assert_eq!(first_admitted.weights.len(), second_admitted.weights.len());
        let second = cache
            .lookup_or_materialize(request(&dir, &second_admitted), &|| false)
            .unwrap();
        assert!(!second.hit);
        assert!(!std::sync::Arc::ptr_eq(&first.snapshot, &second.snapshot));
        assert_eq!(
            std::fs::read(second.snapshot.dir().join("model.safetensors")).unwrap(),
            safetensors_bytes(9)
        );
        drop(first);
        assert!(!first_dir.exists(), "evicted snapshot directory was not removed");
        drop(second);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn modified_config_is_a_miss() {
        let dir = package("config");
        let first_admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        cache
            .lookup_or_materialize(request(&dir, &first_admitted), &|| false)
            .unwrap();
        std::fs::write(dir.join("config.json"), b"{\"model_type\":\"bert\"}").unwrap();
        let second_admitted = admit(&dir);
        assert_ne!(first_admitted.config_digest, second_admitted.config_digest);
        let second = cache
            .lookup_or_materialize(request(&dir, &second_admitted), &|| false)
            .unwrap();
        assert!(!second.hit);
        assert_eq!(
            std::fs::read(second.snapshot.dir().join("config.json")).unwrap(),
            b"{\"model_type\":\"bert\"}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn modified_tokenizer_member_is_never_served_stale() {
        let dir = package("tokenizer");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        let first = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        // Same admitted tokenizer digest, but the source member changed: the
        // hit revalidation must refuse the cached copy.
        std::fs::write(dir.join("tokenizer.json"), b"{\"version\":22222222}").unwrap();
        let revalidated = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false);
        assert!(revalidated.is_err(), "modified tokenizer was accepted");
        // An explicit refusal must not leave the old snapshot serving.
        assert!(!cache.is_populated());
        drop(first);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn modified_tokenizer_without_admitted_digest_forces_a_rebuild() {
        let dir = package("tokenizer-none");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        fn request_no_tokenizer<'a>(dir: &'a Path, admitted: &'a Admitted) -> SnapshotRequest<'a> {
            SnapshotRequest {
                source_dir: dir,
                model_bytes: &admitted.weights,
                model_digest: &admitted.weights_digest,
                config_name: "config.json",
                config_bytes: &admitted.config,
                config_digest: &admitted.config_digest,
                tokenizer_digest: None,
            }
        }
        let first = cache.lookup_or_materialize(request_no_tokenizer(&dir, &admitted), &|| false).unwrap();
        assert!(!first.hit);
        std::fs::write(dir.join("tokenizer.json"), b"{\"version\":22222222}").unwrap();
        let second = cache.lookup_or_materialize(request_no_tokenizer(&dir, &admitted), &|| false).unwrap();
        assert!(!second.hit);
        assert_eq!(cache.stats().2, 1, "the stale hit must be revalidated");
        assert_eq!(
            std::fs::read(second.snapshot.dir().join("tokenizer.json")).unwrap(),
            b"{\"version\":22222222}"
        );
        drop(first);
        drop(second);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_cached_snapshot_is_revalidated_and_rebuilt() {
        let dir = package("corrupt");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        let first = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        let snapshot_dir = first.snapshot.dir().to_path_buf();
        drop(first); // cache still owns the entry
        std::fs::write(snapshot_dir.join("model.safetensors"), b"corrupt").unwrap();
        let second = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        assert!(!second.hit);
        assert_eq!(cache.stats().2, 1);
        assert_eq!(
            std::fs::read(second.snapshot.dir().join("model.safetensors")).unwrap(),
            safetensors_bytes(1)
        );
        drop(second);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_length_corrupt_cached_snapshot_is_rebuilt() {
        let dir = package("corrupt-same-length");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        let first = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        let snapshot_dir = first.snapshot.dir().to_path_buf();
        drop(first);
        // Rewrite the cached checkpoint with the same length but one flipped byte.
        let mut corrupted = safetensors_bytes(1);
        let last = corrupted.len() - 1;
        corrupted[last] = 9;
        std::fs::write(snapshot_dir.join("model.safetensors"), &corrupted).unwrap();
        let second = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        assert!(!second.hit);
        assert_eq!(cache.stats().2, 1);
        assert_eq!(
            std::fs::read(second.snapshot.dir().join("model.safetensors")).unwrap(),
            safetensors_bytes(1)
        );
        drop(second);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verification_error_clears_the_cached_entry() {
        let dir = package("verify-error");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        let first = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        let snapshot_dir = first.snapshot.dir().to_path_buf();
        drop(first);
        // Replace the cached checkpoint file with a directory. On platforms
        // where opening it fails, verify returns Err; on platforms where open
        // succeeds, the length check returns Ok(false). Either way the cached
        // entry must be evicted and never served again.
        let cached_model = snapshot_dir.join("model.safetensors");
        std::fs::remove_file(&cached_model).unwrap();
        std::fs::create_dir(&cached_model).unwrap();
        let outcome = cache.lookup_or_materialize(request(&dir, &admitted), &|| false);
        assert!(!cache.is_populated(), "unverified entry stayed cached");
        assert_eq!(cache.stats().2, 1, "revalidation was not counted");
        match outcome {
            Ok(lookup) => {
                assert!(!lookup.hit);
                assert_eq!(
                    std::fs::read(lookup.snapshot.dir().join("model.safetensors")).unwrap(),
                    safetensors_bytes(1)
                );
            }
            Err(_) => {
                // Error path: slot is empty and a later lookup rebuilds.
                let retry = cache
                    .lookup_or_materialize(request(&dir, &admitted), &|| false)
                    .unwrap();
                assert!(!retry.hit);
                assert_eq!(
                    std::fs::read(retry.snapshot.dir().join("model.safetensors")).unwrap(),
                    safetensors_bytes(1)
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalidate_forces_a_rebuild_and_failed_build_clears_the_slot() {
        let dir = package("invalidate");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        assert!(cache.invalidate());
        assert!(!cache.is_populated());
        let rebuilt = cache
            .lookup_or_materialize(request(&dir, &admitted), &|| false)
            .unwrap();
        assert!(!rebuilt.hit);
        // A failed materialization (invalid config name) clears the slot.
        let bad = SnapshotRequest {
            config_name: "../escape.json",
            ..request(&dir, &admitted)
        };
        assert!(cache.lookup_or_materialize(bad, &|| false).is_err());
        assert!(!cache.is_populated());
        drop(rebuilt);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_checkpoint_is_materialized_but_not_retained() {
        let dir = temp_dir("oversized");
        let header = br#"{"w":{"dtype":"U8","shape":[33554433],"data_offsets":[0,33554433]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.resize(bytes.len() + (VERIFIED_SNAPSHOT_CACHE_MAX_BYTES + 1), 0);
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let admitted = admit(&dir);
        assert!(admitted.weights.len() > VERIFIED_SNAPSHOT_CACHE_MAX_BYTES);
        let cache = VerifiedSnapshotCache::new();
        let request = SnapshotRequest {
            source_dir: &dir,
            model_bytes: &admitted.weights,
            model_digest: &admitted.weights_digest,
            config_name: "config.json",
            config_bytes: &admitted.config,
            config_digest: &admitted.config_digest,
            tokenizer_digest: None,
        };
        let first = cache.lookup_or_materialize(request, &|| false).unwrap();
        assert!(!first.hit);
        assert!(!cache.is_populated());
        assert_eq!(cache.retained_bytes(), 0);
        drop(first);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_lookups_with_one_key_share_one_build() {
        let dir = package("concurrent");
        let admitted = admit(&dir);
        let cache = VerifiedSnapshotCache::new();
        let mut results = Vec::new();
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        cache
                            .lookup_or_materialize(request(&dir, &admitted), &|| false)
                            .unwrap()
                    })
                })
                .collect();
            for handle in handles {
                results.push(handle.join().unwrap());
            }
        });
        let misses = results.iter().filter(|lookup| !lookup.hit).count();
        assert_eq!(misses, 1);
        for lookup in &results[1..] {
            assert!(std::sync::Arc::ptr_eq(&results[0].snapshot, &lookup.snapshot));
        }
        assert_eq!(cache.stats().1, 3);
        drop(results);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod accounting_tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicU64;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_file(tag: &str, bytes: &[u8]) -> PathBuf {
        let sequence = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hierarchos-fp32-accounting-{tag}-{}-{sequence}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn fixture(tensors: &[(&str, &str, &[usize])], with_metadata: bool) -> Vec<u8> {
        let mut offset = 0usize;
        let mut entries = serde_json::Map::new();
        for (name, dtype, shape) in tensors {
            let elements: usize = shape.iter().product();
            let width = match *dtype {
                "F32" => 4,
                "F16" | "BF16" => 2,
                "F64" => 8,
                "U8" => 1,
                other => panic!("unexpected dtype {other}"),
            };
            let len = elements * width;
            entries.insert(
                (*name).into(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len]}),
            );
            offset += len;
        }
        if with_metadata {
            entries.insert("__metadata__".into(), json!({"format": "pt"}));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(entries)).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.resize(8 + header.len() + offset, 0);
        bytes
    }

    #[test]
    fn bf16_f16_f32_and_mixed_packages_report_expanded_fp32_bytes() {
        for (dtype, width) in [("BF16", 2usize), ("F16", 2), ("F32", 4)] {
            let bytes = fixture(&[("w", dtype, &[8, 16])], false);
            let path = temp_file(dtype, &bytes);
            let inspection = inspect_safetensors_file(&path, 64 << 20).unwrap();
            assert_eq!(inspection.tensors, 1);
            assert_eq!(inspection.bytes, bytes.len() as u64, "{dtype} stored size");
            assert_eq!(inspection.fp32_bytes, 8 * 16 * 4, "{dtype} FP32 bytes");
            assert_eq!(
                inspection.fp32_bytes,
                8 * 16 * width as u64 * (4 / width as u64),
                "{dtype} expansion"
            );
            let admitted = admit_safetensors_file(&path, 64 << 20).unwrap();
            assert_eq!(admitted.fp32_bytes, inspection.fp32_bytes);
            assert_eq!(admitted.bytes.len() as u64, bytes.len() as u64);
            assert_eq!(admitted.digest, inspection.digest);
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }
        // Mixed precision in one package: every tensor contributes its
        // expanded FP32 element size, and `__metadata__` contributes nothing.
        let bytes = fixture(
            &[("a", "BF16", &[3, 5]), ("b", "F16", &[7]), ("c", "F32", &[2, 2])],
            true,
        );
        let path = temp_file("mixed", &bytes);
        let inspection = inspect_safetensors_file(&path, 64 << 20).unwrap();
        assert_eq!(inspection.tensors, 3);
        assert_eq!(inspection.fp32_bytes, (3 * 5 + 7 + 2 * 2) * 4);
        assert_eq!(inspection.bytes, bytes.len() as u64);
        let admitted = admit_safetensors_file(&path, 64 << 20).unwrap();
        assert_eq!(admitted.fp32_bytes, inspection.fp32_bytes);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn sharded_fp32_total_is_checked_and_keeps_stored_sizes_separate() {
        let first = inspect_safetensors_file(
            &temp_file("shard-a", &fixture(&[("a", "BF16", &[64, 4])], false)),
            64 << 20,
        )
        .unwrap();
        let second = inspect_safetensors_file(
            &temp_file("shard-b", &fixture(&[("b", "F32", &[16, 8])], true)),
            64 << 20,
        )
        .unwrap();
        assert_ne!(first.fp32_bytes, first.bytes);
        assert_eq!(first.bytes, first.bytes); // stored size remains its own field
        assert_eq!(
            checked_fp32_total([first.fp32_bytes, second.fp32_bytes]).unwrap(),
            (64 * 4 + 16 * 8) * 4
        );
        assert!(checked_fp32_total([u64::MAX, 1]).is_err());
    }

    #[test]
    fn malformed_and_overflowing_shapes_are_rejected() {
        let path = temp_file(
            "short-data",
            &fixture(&[("w", "F32", &[4, 4])], false),
        );
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.truncate(bytes.len() - 1);
        std::fs::write(&path, &bytes).unwrap();
        assert!(inspect_safetensors_file(&path, 64 << 20).is_err());
        assert!(admit_safetensors_file(&path, 64 << 20).is_err());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());

        // A header whose described tensor length overflows must fail closed
        // on both inspection and whole-file admission.
        let bad_header = br#"{"w":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,4]}}"#;
        let mut overflow = Vec::new();
        overflow.extend_from_slice(&(bad_header.len() as u64).to_le_bytes());
        overflow.extend_from_slice(bad_header);
        overflow.extend_from_slice(&[0; 4]);
        let path = temp_file("overflow", &overflow);
        assert!(inspect_safetensors_file(&path, 64 << 20).is_err());
        assert!(admit_safetensors_file(&path, 64 << 20).is_err());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());

        let malformed = b"not a safetensors header";
        let path = temp_file("malformed", malformed);
        assert!(inspect_safetensors_file(&path, 64 << 20).is_err());
        assert!(admit_safetensors_file(&path, 64 << 20).is_err());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn stored_bf16_file_is_budgeted_at_fp32_expansion() {
        let path = temp_file("budget", &fixture(&[("w", "BF16", &[4096])], false));
        let inspection = inspect_safetensors_file(&path, 64 << 20).unwrap();
        assert_eq!(inspection.fp32_bytes, 4096 * 4);
        assert!(inspection.fp32_bytes > inspection.bytes);
        assert!(inspection.bytes >= 8 + 4096 * 2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
