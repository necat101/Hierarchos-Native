//! Studio artifact transport. Resume still verifies the authoritative manifest
//! and device inventory before using any tensor.
use super::data::{disk, stamp, MIB};
use anyhow::{ensure, Context, Result};
use hierarchos_vulkan::{
    full_training_checkpoint_archive_members, read_full_training_manifest,
    validate_full_training_checkpoint_archive_directory,
    FULL_TRAINING_CHECKPOINT_MANIFEST_FILE as MANIFEST,
};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

/// Controlled failure injection for Desktop publication tests. Active only in
/// test builds; the release binary has no injection path.
#[cfg(test)]
pub mod fault {
    use std::cell::RefCell;
    thread_local! {
        static WRITE_FAIL_AFTER: RefCell<Option<u64>> = const { RefCell::new(None) };
        static UNPACK_CANCEL_AFTER: RefCell<Option<u64>> = const { RefCell::new(None) };
    }
    pub fn reset() {
        WRITE_FAIL_AFTER.with(|v| *v.borrow_mut() = None);
        UNPACK_CANCEL_AFTER.with(|v| *v.borrow_mut() = None);
    }
    pub fn fail_write_after(bytes: Option<u64>) {
        WRITE_FAIL_AFTER.with(|v| *v.borrow_mut() = bytes);
    }
    pub fn check_write(written: u64) -> anyhow::Result<()> {
        if let Some(limit) = WRITE_FAIL_AFTER.with(|v| *v.borrow()) {
            anyhow::ensure!(written <= limit, "Injected destination write failure after {written} bytes");
        }
        Ok(())
    }
    pub fn cancel_unpack_after(bytes: Option<u64>) {
        UNPACK_CANCEL_AFTER.with(|v| *v.borrow_mut() = bytes);
    }
    pub fn check_unpack(read: u64) -> anyhow::Result<()> {
        if let Some(limit) = UNPACK_CANCEL_AFTER.with(|v| *v.borrow()) {
            if read > limit {
                return Err(crate::studio_training::user_cancellation());
            }
        }
        Ok(())
    }
}

#[cfg(not(test))]
fn injected_write(_written: u64) -> Result<()> {
    Ok(())
}
#[cfg(test)]
fn injected_write(written: u64) -> Result<()> {
    fault::check_write(written)
}

#[derive(Debug)]
pub struct Scratch(pub PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Adapter archives keep the fixed portable adapter member set. Full-training
/// checkpoint membership is owned by the backend archive contract
/// (`full_training_checkpoint_archive_members` /
/// `validate_full_training_checkpoint_archive_directory`).
fn adapter_member(name: &str) -> bool {
    matches!(
        name,
        "adapter_config.json"
            | "adapter_model.safetensors"
            | "adapter_identity.json"
            | "android.json"
    )
}

/// Reject any archive member that is not a single flat file name. The backend
/// archive contract then decides which flat names are permitted or required.
fn safe_flat_member(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && name != "."
        && name != ".."
        && !name.starts_with('.')
        && !name.contains(['/', '\\', ':', '\0'])
        && !name.chars().any(|c| c.is_control())
}

pub fn unpack(path: &Path, adapter: bool, check: impl Fn() -> Result<()>) -> Result<Scratch> {
    // The ZIP reader collapses duplicate names while parsing the central
    // directory (last entry wins). Scan the raw directory records first so a
    // duplicate member is rejected instead of silently overwritten.
    if let Some(name) = duplicate_central_name(path)? {
        anyhow::bail!("Duplicate archive member {name}");
    }
    let mut zip = zip::ZipArchive::new(File::open(path)?)?;
    // Preflight every member name before any scratch file is created: this
    // rejects traversal, unexpected members and duplicate names up front.
    {
        let mut seen = std::collections::BTreeSet::new();
        for index in 0..zip.len() {
            let input = zip.by_index_raw(index)?;
            let entry_name = input.name().to_owned();
            if adapter {
                if !adapter_member(&entry_name) {
                    continue;
                }
            } else if !safe_flat_member(&entry_name) {
                anyhow::bail!("Unexpected checkpoint member {entry_name}");
            }
            ensure!(
                seen.insert(entry_name.clone()),
                "Duplicate archive member {entry_name}"
            );
        }
    }
    let dir = std::env::temp_dir().join(format!("studio-import-{}", stamp()));
    fs::create_dir(&dir)?;
    let scratch = Scratch(dir);
    let mut bytes = vec![0; 256 * 1024];
    for index in 0..zip.len() {
        check()?;
        let mut input = zip.by_index_raw(index)?;
        let entry_name = input.name().to_owned();
        if adapter {
            if !adapter_member(&entry_name) {
                continue;
            }
        } else if !safe_flat_member(&entry_name) {
            anyhow::bail!("Unexpected checkpoint member {entry_name}");
        }
        let dest = scratch.0.join(&entry_name);
        if dest.exists() {
            anyhow::bail!("Duplicate archive member {entry_name}");
        }
        let mut file = File::create_new(dest)?;
        ensure!(!input.encrypted(), "Encrypted archives are unsupported");
        let crc = input.crc32();
        let expected = input.size();
        let json = input.name().ends_with(".json");
        let mut checksum = crc32fast::Hasher::new();
        let mut reader: Box<dyn Read + '_> = match input.compression() {
            zip::CompressionMethod::Stored => Box::new(&mut input),
            zip::CompressionMethod::DEFLATE => {
                Box::new(flate2::read::DeflateDecoder::new(&mut input))
            }
            _ => anyhow::bail!("Choose a stored or deflated ZIP archive"),
        };
        let mut size = 0u64;
        loop {
            check()?;
            let n = reader.read(&mut bytes)?;
            checksum.update(&bytes[..n]);
            if n == 0 {
                break;
            }
            size = size
                .checked_add(n as u64)
                .context("Archive member size overflow")?;
            #[cfg(test)]
            fault::check_unpack(size)?;
            ensure!(
                size <= expected && (!json || size <= 64 * MIB),
                "Invalid archive member size"
            );
            if size == n as u64 || size % (16 * MIB) < n as u64 {
                ensure!(
                    disk(&scratch.0).is_none_or(|b| b > 32 * MIB),
                    "Insufficient storage for artifact"
                );
            }
            file.write_all(&bytes[..n])?;
        }
        ensure!(
            size == expected && checksum.finalize() == crc,
            "Truncated or corrupt archive member"
        );
    }
    if !adapter {
        // The backend owns the authoritative member set derived from the
        // validated manifest: manifest, declared shards, declared extension
        // payloads. Undeclared, duplicate, missing or non-regular members are
        // rejected here; digests are verified by the checkpoint restore pass.
        // Verify declared member digests at import time as well as at restore,
        // so a damaged payload is rejected before it can be registered.
        validate_full_training_checkpoint_archive_directory(&scratch.0, true)?;
    }
    Ok(scratch)
}

/// Raw central-directory scan for duplicate member names.
fn duplicate_central_name(path: &Path) -> Result<Option<String>> {
    let mut file = File::open(path).context("Open archive for member scan")?;
    let len = file.metadata()?.len();
    if len < 22 {
        return Ok(None);
    }
    let tail_len = len.min(22 + 65_535);
    let mut tail = vec![0u8; tail_len as usize];
    file.seek(SeekFrom::End(-(tail_len as i64)))?;
    file.read_exact(&mut tail)?;
    let tail_start = len - tail_len;
    let mut eocd = None;
    for i in (0..=tail.len().saturating_sub(22)).rev() {
        if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            let comment = u16::from_le_bytes([tail[i + 20], tail[i + 21]]) as usize;
            if i + 22 + comment == tail.len() {
                eocd = Some(i);
                break;
            }
        }
    }
    let Some(i) = eocd else { return Ok(None) };
    let u16_at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as u64;
    let u32_at = |b: &[u8], o: usize| {
        u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as u64
    };
    let mut total = u16_at(&tail, i + 10);
    let mut dir_size = u32_at(&tail, i + 12);
    let mut dir_offset = u32_at(&tail, i + 16);
    if total == 0xFFFF || dir_size == 0xFFFF_FFFF || dir_offset == 0xFFFF_FFFF {
        // ZIP64 end-of-central-directory locator precedes the EOCD record.
        let eocd_abs = tail_start + i as u64;
        if eocd_abs >= 20 {
            let mut locator = [0u8; 20];
            file.seek(SeekFrom::Start(eocd_abs - 20))?;
            file.read_exact(&mut locator)?;
            if locator[0..4] == [0x50, 0x4b, 0x06, 0x07] {
                let z64 = u64::from_le_bytes(locator[8..16].try_into().unwrap());
                let mut header = [0u8; 56];
                file.seek(SeekFrom::Start(z64))?;
                file.read_exact(&mut header)?;
                if header[0..4] == [0x50, 0x4b, 0x06, 0x06] {
                    total = u64::from_le_bytes(header[32..40].try_into().unwrap());
                    dir_size = u64::from_le_bytes(header[40..48].try_into().unwrap());
                    dir_offset = u64::from_le_bytes(header[48..56].try_into().unwrap());
                }
            }
        }
    }
    if dir_size == 0 || total == 0 || dir_offset > len || dir_size > len - dir_offset {
        return Ok(None); // malformed directory; the ZIP reader reports it
    }
    let end = dir_offset + dir_size;
    file.seek(SeekFrom::Start(dir_offset))?;
    let mut seen = std::collections::BTreeSet::new();
    let mut header = [0u8; 46];
    let mut scanned = 0u64;
    while scanned < total && dir_offset < end {
        ensure!(dir_offset + 46 <= end, "Corrupt ZIP central directory");
        file.read_exact(&mut header).context("Read ZIP central directory")?;
        ensure!(
            header[0..4] == [0x50, 0x4b, 0x01, 0x02],
            "Corrupt ZIP central directory"
        );
        let name_len = u16_at(&header, 28);
        let extra_len = u16_at(&header, 30);
        let comment_len = u16_at(&header, 32);
        let record = 46u64
            .checked_add(name_len)
            .and_then(|n| n.checked_add(extra_len))
            .and_then(|n| n.checked_add(comment_len))
            .context("ZIP central directory record overflow")?;
        ensure!(dir_offset + record <= end, "Corrupt ZIP central directory");
        let mut name = vec![0u8; name_len as usize];
        file.read_exact(&mut name)?;
        file.seek(SeekFrom::Current((extra_len + comment_len) as i64))?;
        if !seen.insert(name.clone()) {
            return Ok(Some(String::from_utf8_lossy(&name).into_owned()));
        }
        scanned += 1;
        dir_offset += record;
    }
    Ok(None)
}

pub fn export(
    source: &Path,
    folder: &Path,
    adapter: bool,
    check: impl Fn() -> Result<()>,
) -> Result<PathBuf> {
    let label = if adapter { "adapter" } else { "full" };
    export_inner(source, folder, adapter, &check)
        .with_context(|| format!("Export {label} checkpoint archive to {}", folder.display()))
}

fn export_inner(
    source: &Path,
    folder: &Path,
    adapter: bool,
    check: &dyn Fn() -> Result<()>,
) -> Result<PathBuf> {
    let names: Vec<String> = if adapter {
        vec![
            "adapter_config.json".to_string(),
            "adapter_model.safetensors".into(),
            "adapter_identity.json".into(),
        ]
    } else {
        // Authoritative member list from the validated manifest.
        let manifest = read_full_training_manifest(source)?;
        ensure!(
            manifest.base_model_identity.is_some(),
            "Missing portable base identity"
        );
        full_training_checkpoint_archive_members(&manifest)?
            .into_iter()
            .map(|member| member.name)
            .collect()
    };
    let label = if adapter { "adapter" } else { "full" };
    ensure!(
        folder.is_dir(),
        "Export folder does not exist: {}",
        folder.display()
    );
    let path = folder.join(format!("{label}-{}.zip", stamp()));
    ensure!(!path.exists(), "Export destination already exists: {}", path.display());
    // Admission before writing: every source member must be a regular file
    // and the destination needs room for the archive plus headroom. The
    // export is staged beside the destination and published with one rename.
    let mut total = 0u64;
    for name in &names {
        ensure!(
            if adapter {
                adapter_member(name)
            } else {
                safe_flat_member(name)
            },
            "Unexpected checkpoint member {name}"
        );
        let file = source.join(name);
        let metadata = file
            .symlink_metadata()
            .with_context(|| format!("Missing checkpoint member {name}"))?;
        ensure!(
            metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
            "Invalid archive member {name}"
        );
        total = total
            .checked_add(metadata.len())
            .context("Checkpoint archive size overflow")?;
    }
    if let Some(free) = disk(folder) {
        ensure!(
            free > total.saturating_add(32 * MIB),
            "Insufficient storage for the export archive: need about {} MiB, {} MiB free",
            total.saturating_add(32 * MIB) / MIB,
            free / MIB
        );
    }
    let tmp = path.with_extension("partial");
    let file = File::create_new(&tmp).with_context(|| format!("Create staged export {}", tmp.display()))?;
    let result = (|| -> Result<()> {
        {
            let mut zip = zip::ZipWriter::new(file);
            let mut written = 0u64;
            for name in &names {
                let file = source.join(name);
                let metadata = file.symlink_metadata()?;
                zip.start_file(
                    name.clone(),
                    zip::write::SimpleFileOptions::default()
                        .compression_method(zip::CompressionMethod::Stored)
                        .large_file(metadata.len() >= u32::MAX as u64),
                )?;
                let mut input = File::open(&file)?;
                let mut bytes = vec![0; 256 * 1024];
                loop {
                    check()?;
                    let n = input.read(&mut bytes)?;
                    if n == 0 {
                        break;
                    }
                    written = written
                        .checked_add(n as u64)
                        .context("Export archive size overflow")?;
                    injected_write(written)?;
                    zip.write_all(&bytes[..n])?;
                }
            }
            zip.finish()?.sync_all()?;
        }
        // Publish only after the staged archive re-opens with exactly the
        // expected member names.
        {
            let mut staged = zip::ZipArchive::new(File::open(&tmp)?)?;
            let mut actual = std::collections::BTreeSet::new();
            for index in 0..staged.len() {
                let entry = staged.by_index_raw(index)?;
                ensure!(
                    actual.insert(entry.name().to_owned()),
                    "Duplicate archive member {}",
                    entry.name()
                );
            }
            let expected = names.iter().cloned().collect::<std::collections::BTreeSet<_>>();
            ensure!(
                actual == expected,
                "Staged checkpoint archive member set does not match the manifest contract"
            );
        }
        // Atomic same-folder publication. A pre-existing destination is never
        // removed on failure; only the staged temporary file is cleaned up.
        ensure!(!path.exists(), "Export destination already exists: {}", path.display());
        fs::rename(&tmp, &path).with_context(|| format!("Publish staged export to {}", path.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::{adapter_member, safe_flat_member};

    #[test]
    fn archive_member_names_are_flat_and_adapter_set_is_exact() {
        assert!(safe_flat_member("qwen4-ple-layer-0000.bin"));
        assert!(safe_flat_member("qwen4-ple-layer-0012.bin"));
        assert!(safe_flat_member("hierarchos_full_training.json"));
        assert!(safe_flat_member("model-00001-of-00002.safetensors"));
        // Path traversal, absolute paths, drive letters and hidden names are
        // rejected before extraction; the backend contract decides the rest.
        assert!(!safe_flat_member("../qwen4-ple-layer-0000.bin"));
        assert!(!safe_flat_member("a/qwen4-ple-layer-0000.bin"));
        assert!(!safe_flat_member("a\\qwen4-ple-layer-0000.bin"));
        assert!(!safe_flat_member("/etc/passwd"));
        assert!(!safe_flat_member("C:qwen4-ple-layer-0000.bin"));
        assert!(!safe_flat_member(".."));
        assert!(!safe_flat_member(".hidden"));
        assert!(adapter_member("adapter_config.json"));
        assert!(!adapter_member("qwen4-ple-layer-0000.bin"));
    }
}
