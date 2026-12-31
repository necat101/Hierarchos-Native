//! Shared bounded-memory streaming JSONL dataset reader for Hierarchos Studio.
//!
//! The desktop Studio binary and the Android Studio native library include this
//! same source file. It reads one JSONL record at a time, validates UTF-8 and the
//! record schema, tokenizes each record with the selected model tokenizer and
//! keeps only a disk-backed index of checked 64-bit byte offsets. Dataset bytes
//! are never loaded as a whole, no aggregate record or token ceiling is applied,
//! and the complete dataset does not need to fit in memory.
//!
//! A single record still has to be decoded and tokenized as one unit, so one
//! record is bounded by `MAX_RECORD_BYTES` (a record-level working-set limit,
//! not an aggregate file-size limit). Larger records fail with an explicit
//! record-level resource error. Unknown-length content-provider streams are
//! staged to a regular private file by the caller; this reader always works on
//! a regular seekable file and uses checked 64-bit offsets.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// One record-level working-set bound. It is not an aggregate dataset limit.
pub const MAX_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// Incremental scan checkpoint interval (records / bytes).
const PROGRESS_RECORDS: u64 = 64;

#[derive(Clone, Debug)]
pub struct Options {
    /// JSON field that carries the row: a string (encoded as text) or an
    /// array of nonnegative token IDs.
    pub field: String,
    /// Sequence length used by training. A row must hold 2..=seq+1 tokens.
    pub seq: usize,
    /// Model vocabulary bound for explicit token IDs.
    pub vocab: usize,
    /// Record-level working-set bound.
    pub max_record_bytes: usize,
    pub schema: crate::studio_training::Schema,
}

impl Options {
    pub fn new(field: impl Into<String>, seq: usize, vocab: usize) -> Self {
        Self {
            field: field.into(),
            seq,
            vocab,
            max_record_bytes: MAX_RECORD_BYTES,
            schema: Default::default(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    /// Total records seen (valid + invalid).
    pub records: u64,
    /// Valid records indexed for training.
    pub valid: u64,
    /// Total tokens across valid records.
    pub tokens: u64,
    pub min: usize,
    pub max: usize,
    pub invalid: u64,
    pub issues: Vec<String>,
    pub preview: String,
    /// SHA-256 of every byte read from the dataset, in order.
    pub digest: String,
    /// Total dataset bytes read.
    pub bytes: u64,
}

impl Summary {
    pub fn ready(&self) -> bool {
        self.invalid == 0 && self.valid > 0
    }
    /// Verify the dataset before training; describe invalid lines clearly.
    pub fn ensure_ready(&self) -> Result<()> {
        if self.records == 0 {
            bail!("Dataset is empty");
        }
        if self.invalid > 0 {
            let detail = self
                .issues
                .first()
                .map(|s| format!(" First issue: {s}"))
                .unwrap_or_default();
            bail!(
                "{} of {} records are invalid. Fix the listed lines before training.{}",
                self.invalid,
                self.records,
                detail
            );
        }
        if self.valid == 0 {
            bail!("Dataset has no usable records");
        }
        Ok(())
    }
}

/// Parse and validate one JSONL record. Returns its token IDs.
pub fn parse_record(
    line: &[u8],
    line_number: u64,
    options: &Options,
    encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
) -> Result<Vec<u32>> {
    let text = std::str::from_utf8(line).map_err(|e| {
        anyhow::anyhow!(
            "Line {line_number} is not valid UTF-8 (invalid byte at offset {})",
            e.valid_up_to()
        )
    })?;
    let value: Value = serde_json::from_str(text)
        .with_context(|| format!("Line {line_number}: invalid JSON record"))?;
    let field = value
        .get(&options.field)
        .with_context(|| format!("Line {line_number}: missing field {}", options.field))?;
    let ids = if let Some(text) = field.as_str() {
        encode(text).with_context(|| format!("Line {line_number}: tokenizer failed"))?
    } else if field.is_array() {
        let row: Vec<i64> = serde_json::from_value(field.clone())
            .with_context(|| format!("Line {line_number}: expected nonnegative token IDs"))?;
        let mut ids = Vec::with_capacity(row.len());
        for (position, id) in row.iter().enumerate() {
            if *id < 0 || *id as u64 >= options.vocab as u64 {
                bail!(
                    "Line {line_number}: token ID {} at position {} is outside the model vocabulary (0..{})",
                    id,
                    position + 1,
                    options.vocab
                );
            }
            ids.push(*id as u32);
        }
        ids
    } else {
        bail!("Line {line_number}: expected text or an array of token IDs in field {}", options.field);
    };
    validate_row(&ids, line_number, options)?;
    Ok(ids)
}

/// One authoritative row-length rule shared by inline, imported and streamed
/// records: 2..=seq+1 tokens. Short rows are right-padded and masked by
/// [`fill_batch_row`]; longer rows are rejected with an actionable error.
pub fn validate_row(ids: &[u32], line_number: u64, options: &Options) -> Result<()> {
    if ids.len() < 2 {
        bail!("Line {line_number}: need at least two tokens for next-token training");
    }
    if ids.len() > options.seq + 1 {
        bail!(
            "Line {line_number}: {} tokens exceed the {} token limit. Increase sequence length or split this record.",
            ids.len(),
            options.seq + 1
        );
    }
    Ok(())
}

/// Infer the record field of an inline JSONL payload from its first record:
/// `text` when the value is a string, else `input_ids` when it is an array.
/// The streaming reader and the inline reader then validate every line with
/// the same [`parse_record`] and [`validate_row`] rules.
pub fn inline_field(jsonl: &str) -> Result<String> {
    for (index, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)
            .with_context(|| format!("Line {}: invalid JSON record", index + 1))?;
        let object = value
            .as_object()
            .with_context(|| format!("Line {}: expected a JSON object", index + 1))?;
        if object.get("text").is_some_and(Value::is_string) {
            return Ok("text".to_string());
        }
        if object.get("input_ids").is_some_and(Value::is_array) {
            return Ok("input_ids".to_string());
        }
        bail!(
            "Line {}: expected text or an array of token IDs in field text or input_ids",
            index + 1
        );
    }
    bail!("Dataset is empty")
}

/// Parse an inline JSONL payload with the same parser, field rule and
/// line-numbered errors as the streamed reader. Returns tokenized rows of
/// 2..=seq+1 tokens; short rows are right-padded by [`fill_batch_row`].
pub fn parse_inline_jsonl(
    jsonl: &str,
    options: &Options,
    encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
) -> Result<Vec<Vec<u32>>> {
    let field = inline_field(jsonl)?;
    let mut options = options.clone();
    options.field = field;
    let mut rows = Vec::new();
    for (index, line) in jsonl.lines().enumerate() {
        let ids = parse_record(line.as_bytes(), (index + 1) as u64, &options, encode)?;
        rows.push(ids);
    }
    if rows.is_empty() {
        bail!("Dataset is empty");
    }
    Ok(rows)
}

/// Fill one fixed `[batch, seq]` training slot from a tokenized row. The same
/// function serves inline samples, imported files and streamed datasets so
/// equivalent inputs produce identical x, y and supervision-mask tensors.
/// Positions past `row.len() - 1` are right-padded with zero and masked out.
pub fn fill_batch_row(
    row: &[u32],
    slot: usize,
    seq: usize,
    x: &mut [u32],
    y: &mut [u32],
    mask: &mut [f32],
) -> Result<()> {
    if row.len() < 2 || row.len() > seq + 1 {
        bail!(
            "Row has {} tokens; expected 2..={} for sequence length {seq}",
            row.len(),
            seq + 1
        );
    }
    let offset = slot.checked_mul(seq).context("Batch slot overflow")?;
    if x.len() != y.len() || x.len() != mask.len() {
        bail!("Training batch tensor geometry mismatch");
    }
    if offset.checked_add(seq).map_or(true, |end| end > x.len()) {
        bail!("Training batch slot {slot} exceeds the batch tensor");
    }
    let n = row.len() - 1;
    x[offset..offset + n].copy_from_slice(&row[..n]);
    y[offset..offset + n].copy_from_slice(&row[1..]);
    mask[offset..offset + n].fill(1.);
    Ok(())
}

/// Read one record at an explicit checked 64-bit byte offset. Used by indexed
/// datasets and by large-offset boundary tests.
pub fn read_record_at(
    file: &mut File,
    offset: u64,
    options: &Options,
    encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
) -> Result<Vec<u32>> {
    parse_record(&raw_record_at(file, offset, options)?, 0, options, encode)
}

fn raw_record_at(file: &mut File, offset: u64, options: &Options) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))
        .with_context(|| format!("Seek to dataset offset {offset}"))?;
    let mut buf = Vec::new();
    let limit = options.max_record_bytes.saturating_add(1);
    let mut reader = BufReader::new(file.take(limit as u64));
    let n = reader
        .read_until(b'\n', &mut buf)
        .with_context(|| format!("Read dataset record at offset {offset}"))?;
    if n == 0 {
        bail!("Dataset offset {offset} is at end of file");
    }
    if buf.len() > options.max_record_bytes {
        bail!(
            "Record at offset {offset} exceeds the {} MiB record working-set limit",
            options.max_record_bytes >> 20
        );
    }
    Ok(buf)
}

fn scan_impl(
    mut reader: impl Read,
    options: &Options,
    encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(u64, u64),
    mut index: Option<&mut File>,
) -> Result<Summary> {
    let mut info = Summary::default();
    let mut digest = Sha256::new();
    // A buffered reader keeps read chunks fixed; read_until assembles a record
    // across chunk boundaries, including multi-byte UTF-8 sequences, before
    // validation. Memory stays at one record, not the whole dataset.
    let mut reader = BufReader::with_capacity(256 * 1024, &mut reader);
    let mut buf = Vec::with_capacity(4096);
    let mut offset: u64 = 0;
    let mut last_report: u64 = 0;
    loop {
        check()?;
        buf.clear();
        let start = offset;
        let limit = (options.max_record_bytes + 1) as u64;
        let n = reader
            .by_ref()
            .take(limit)
            .read_until(b'\n', &mut buf)
            .context("Read dataset record")?;
        if n == 0 {
            break;
        }
        offset = offset
            .checked_add(n as u64)
            .context("Dataset byte offset overflow")?;
        info.records = info.records.checked_add(1).context("Record count overflow")?;
        digest.update(&buf);
        if buf.len() > options.max_record_bytes {
            bail!(
                "Record {} exceeds the {} MiB record working-set limit; split the record",
                info.records,
                options.max_record_bytes >> 20
            );
        }
        let length = if matches!(options.schema, crate::studio_training::Schema::Causal) {
            parse_record(&buf, info.records, options, encode).map(|v| v.len())
        } else {
            crate::studio_training::parse(&buf, options, encode)
                .map(|r| r.tokens())
                .map_err(|e| anyhow::anyhow!("Line {}: {e:#}", info.records))
        };
        match length {
            Ok(length) => {
                if info.valid == 0 {
                    info.min = length;
                    if let Ok(text) = std::str::from_utf8(&buf) {
                        if let Ok(value) = serde_json::from_str::<Value>(text) {
                            if let Some(field) = value.get(&options.field) {
                                info.preview = field.to_string().chars().take(220).collect();
                            }
                        }
                    }
                }
                info.valid += 1;
                info.tokens = info
                    .tokens
                    .checked_add(length as u64)
                    .context("Token count overflow")?;
                info.min = info.min.min(length);
                info.max = info.max.max(length);
                if let Some(index) = index.as_deref_mut() {
                    index
                        .write_all(&start.to_le_bytes())
                        .context("Write dataset index")?;
                }
            }
            Err(e) => {
                info.invalid += 1;
                if info.issues.len() < 12 {
                    info.issues.push(e.to_string());
                }
            }
        }
        if info.records % PROGRESS_RECORDS == 0 || offset - last_report >= 1 << 20 {
            last_report = offset;
            progress(offset, 0);
        }
    }
    progress(offset, 120);
    info.bytes = offset;
    info.digest = format!("{:x}", digest.finalize());
    if let Some(index) = index.as_deref_mut() {
        index.sync_all().ok();
    }
    if info.records == 0 {
        bail!("Dataset is empty");
    }
    Ok(info)
}

/// Validate a dataset from any reader without retaining records. Cancellation
/// and progress callbacks run at record/byte boundaries.
pub fn scan_reader(
    reader: impl Read,
    options: &Options,
    encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<Summary> {
    scan_impl(reader, options, encode, check, progress, None)
}

/// Authoritative persistent dataset offset-index filename. The Java datasets
/// staging classifier recognises this exact shape; the shared golden fixture
/// `dataset_index_contract.json` pins both sides to the same cases.
pub fn dataset_index_file_name(pid: u32, field_len: usize, stamp: u128) -> String {
    format!(".dataset-index-{pid}-{field_len}-{stamp}.bin")
}

/// Streaming dataset with a private disk-backed offset index. Record tokens
/// are tokenized on demand and never all held in memory.
pub struct Dataset {
    path: PathBuf,
    index_path: PathBuf,
    options: Options,
    info: Summary,
}

impl Dataset {
    /// Scan `path`, validate every record and write the offset index to
    /// `index_dir` (or beside the dataset when no directory is supplied).
    pub fn open(
        path: &Path,
        index_dir: Option<&Path>,
        options: Options,
        encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
        check: &mut dyn FnMut() -> Result<()>,
        progress: &mut dyn FnMut(u64, u64),
    ) -> Result<Self> {
        let meta = std::fs::metadata(path)
            .with_context(|| format!("Select a readable JSONL dataset at {}", path.display()))?;
        if !meta.is_file() {
            bail!("Choose a JSONL file");
        }
        let dir = index_dir.map(PathBuf::from).unwrap_or_else(|| {
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir)
        });
        if !dir.is_dir() {
            bail!("Dataset index directory {} is unavailable", dir.display());
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let index_path = dir.join(dataset_index_file_name(
            std::process::id(),
            options.field.len(),
            stamp,
        ));
        let mut index = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&index_path)
            .with_context(|| format!("Create dataset index in {}", dir.display()))?;
        let result = {
            let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("dataset.scan");
            File::open(path).map_err(anyhow::Error::from).and_then(|file|
                scan_impl(file, &options, encode, check, progress, Some(&mut index)))
        };
        let info = match result {
            Ok(info) => info,
            Err(e) => {
                drop(index);
                let _ = std::fs::remove_file(&index_path);
                return Err(e);
            }
        };
        Ok(Self {
            path: path.to_owned(),
            index_path,
            options,
            info,
        })
    }

    pub fn summary(&self) -> &Summary {
        &self.info
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn records(&self) -> u64 {
        self.info.valid
    }
    /// Fetch record `index` (0-based among valid records), tokenized on demand.
    pub fn row(
        &self,
        index: u64,
        encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    ) -> Result<Vec<u32>> {
        let offset = self.offset(index)?;
        let mut file = File::open(&self.path).context("Open dataset")?;
        read_record_at(&mut file, offset, &self.options, encode)
    }
    pub fn structured_row(&self, index: u64, encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>)
        -> Result<crate::studio_training::Row> {
        let offset = self.offset(index)?;
        let bytes = raw_record_at(&mut File::open(&self.path)?, offset, &self.options)?;
        crate::studio_training::parse(&bytes, &self.options, encode)
    }
    pub fn options(&self) -> &Options { &self.options }
    fn offset(&self, index: u64) -> Result<u64> {
        if self.info.invalid != 0 {
            self.info.ensure_ready()?;
        }
        if index >= self.info.valid {
            bail!(
                "Dataset row {index} is outside the {} indexed records",
                self.info.valid
            );
        }
        let mut index_file = File::open(&self.index_path).context("Open dataset index")?;
        index_file
            .seek(SeekFrom::Start(
                index.checked_mul(8).context("Dataset index offset overflow")?,
            ))
            .context("Seek dataset index")?;
        let mut raw = [0u8; 8];
        index_file
            .read_exact(&mut raw)
            .context("Read dataset index entry")?;
        Ok(u64::from_le_bytes(raw))
    }
}

impl Drop for Dataset {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.index_path);
    }
}

/// Tokenized row cache used by training loops. It keeps a bounded number of
/// recently used rows only; the dataset itself stays on disk.
pub struct RowCache {
    limit: usize,
    rows: std::collections::HashMap<u64, Vec<u32>>,
}

impl RowCache {
    pub fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            rows: std::collections::HashMap::new(),
        }
    }
    pub fn get(
        &mut self,
        dataset: &Dataset,
        index: u64,
        encode: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    ) -> Result<Vec<u32>> {
        if let Some(row) = self.rows.get(&index) {
            return Ok(row.clone());
        }
        let row = dataset.row(index, encode)?;
        if self.rows.len() >= self.limit {
            self.rows.clear();
        }
        self.rows.insert(index, row.clone());
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word_encode(text: &str) -> Result<Vec<u32>> {
        let ids: Vec<u32> = text
            .split_whitespace()
            .map(|w| (w.len() as u32).min(99))
            .collect();
        if ids.is_empty() {
            bail!("empty text");
        }
        Ok(ids)
    }
    fn noop() -> Result<()> {
        Ok(())
    }

    #[test]
    fn malformed_records_are_reported_incrementally() {
        let bytes = b"{\n{}\n{\"text\":\"\"}\n{\"text\":[99999999]}\n{\"text\":[1,2,3,4,5,6]}\n{\"text\":3}\n{\"text\":[1,2]}\n";
        let options = Options {
            schema: Default::default(),
            field: "text".into(),
            seq: 4,
            vocab: 320,
            max_record_bytes: 1024,
        };
        let info = scan_reader(
            &bytes[..],
            &options,
            &mut |text| {
                if text.trim().is_empty() {
                    bail!("empty text");
                }
                word_encode(text)
            },
            &mut noop,
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(info.records, 7);
        assert_eq!(info.invalid, 6);
        assert_eq!(info.valid, 1);
        assert!(info.issues.last().unwrap().contains("Line 6"));
    }

    #[test]
    fn utf8_across_chunk_boundary_and_checked_large_offsets() {
        let dir = std::env::temp_dir().join(format!(
            "hierarchos-dataset-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.jsonl");
        // Record 0 is valid JSON with a multi-byte character near a 256 KiB chunk boundary.
        let mut file = File::create(&path).unwrap();
        let padding = "a".repeat(256 * 1024 - 8);
        let line0 = format!("{{\"text\":\"{padding}é un\"}}\n");
        file.write_all(line0.as_bytes()).unwrap();
        file.flush().unwrap();
        drop(file);
        let options = Options {
            schema: Default::default(),
            field: "text".into(),
            seq: 200000,
            vocab: 320,
            max_record_bytes: 1024 * 1024,
        };
        let mut encode = |text: &str| -> Result<Vec<u32>> {
            if text.is_empty() {
                bail!("empty")
            }
            Ok(vec![1, 2])
        };
        let ds = Dataset::open(&path, Some(&dir), options.clone(), &mut encode, &mut noop, &mut |_, _| {})
            .unwrap();
        assert_eq!(ds.records(), 1);
        assert_eq!(ds.row(0, &mut encode).unwrap(), vec![1, 2]);

        // Checked 64-bit offsets: the file holds a valid line at offset 0, so a
        // reader that truncated offsets to 32 bits would wrongly return Ok here.
        let mut f = File::open(&path).unwrap();
        for offset in [1u64 << 32, 5 * (1u64 << 30) + 17, u64::MAX - 32] {
            assert!(
                read_record_at(&mut f, offset, &options, &mut encode).is_err(),
                "offset {offset} must not wrap to an earlier record"
            );
        }
        // An index entry beyond 4 GiB is read as a checked 64-bit offset.
        let index_path = dir.join("manual.index");
        let mut index = File::create(&index_path).unwrap();
        index.write_all(&0u64.to_le_bytes()).unwrap();
        index.write_all(&(1u64 << 32).to_le_bytes()).unwrap();
        drop(index);
        let indexed = Dataset {
            path: path.clone(),
            index_path,
            options: options.clone(),
            info: Summary {
                records: 2,
                valid: 2,
                ..Default::default()
            },
        };
        assert_eq!(indexed.row(0, &mut encode).unwrap(), vec![1, 2]);
        assert!(indexed.row(1, &mut encode).is_err());
        drop(indexed);
        drop(ds);

        // Record-level cap is reported as a record resource error, not an aggregate limit.
        let mut small = options.clone();
        small.max_record_bytes = 8;
        let big = dir.join("big.jsonl");
        std::fs::write(&big, "{\"text\":\"01234567890123456789\"}\n").unwrap();
        let err = Dataset::open(&big, Some(&dir), small, &mut encode, &mut noop, &mut |_, _| {})
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("record working-set limit"), "{err}");

        // Truncated final record is reported as an invalid line.
        let truncated = dir.join("truncated.jsonl");
        std::fs::write(&truncated, "{\"text\":\"ok\"}\n{\"text\":\"cut").unwrap();
        let options = Options::new("text", 8, 320);
        let info = scan_reader(
            File::open(&truncated).unwrap(),
            &options,
            &mut encode,
            &mut noop,
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(info.records, 2);
        assert_eq!(info.invalid, 1);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn inline_and_streamed_inputs_produce_identical_training_batches() {
        // Two records of different lengths in the same text-field JSONL. Both
        // readers go through parse_record/validate_row and fill_batch_row.
        let jsonl = "{\"text\":\"a bb\"}\n{\"text\":\"c d e\"}\n";
        let options = Options {
            schema: Default::default(),
            field: "text".into(),
            seq: 3,
            vocab: 320,
            max_record_bytes: 4096,
        };
        let streamed = scan_reader(
            jsonl.as_bytes(),
            &options,
            &mut word_encode,
            &mut noop,
            &mut |_, _| {},
        )
        .unwrap();
        assert!(streamed.ready());
        assert_eq!((streamed.min, streamed.max), (2, 3));
        let inline = parse_inline_jsonl(jsonl, &options, &mut word_encode).unwrap();
        // Build the same batch from both routes (batch 2, seq 3).
        let (batch, seq) = (2usize, 3usize);
        let build = |rows: &[Vec<u32>]| {
            let mut x = vec![0u32; batch * seq];
            let mut y = vec![0u32; batch * seq];
            let mut mask = vec![0f32; batch * seq];
            for (slot, row) in rows.iter().enumerate() {
                fill_batch_row(row, slot, seq, &mut x, &mut y, &mut mask).unwrap();
            }
            (x, y, mask)
        };
        let inline_batch = build(&inline);
        let dir = std::env::temp_dir().join(format!(
            "hierarchos-dataset-inline-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("equiv.jsonl");
        std::fs::write(&path, jsonl).unwrap();
        let ds = Dataset::open(&path, Some(&dir), options.clone(), &mut word_encode, &mut noop, &mut |_, _| {})
            .unwrap();
        let mut streamed_rows = Vec::new();
        for index in 0..ds.records() {
            streamed_rows.push(ds.row(index, &mut word_encode).unwrap());
        }
        assert_eq!(inline, streamed_rows);
        let streamed_batch = build(&streamed_rows);
        assert_eq!(inline_batch, streamed_batch);
        // The short row is right-padded and masked out; no loss on padding.
        assert_eq!(inline_batch.0, vec![1, 0, 0, 1, 1, 0]);
        assert_eq!(inline_batch.1, vec![2, 0, 0, 1, 1, 0]);
        assert_eq!(inline_batch.2, vec![1., 0., 0., 1., 1., 0.]);
        // Both routes report the same line-numbered error for a malformed row.
        let bad = "{\"text\":\"a bb\"}\n{\"text\":\"c d e\"}\n{\"text\":\n";
        let info = scan_reader(bad.as_bytes(), &options, &mut word_encode, &mut noop, &mut |_, _| {}).unwrap();
        assert_eq!(info.invalid, 1);
        let inline_err = parse_inline_jsonl(bad, &options, &mut word_encode).unwrap_err().to_string();
        assert!(inline_err.contains("Line 3: invalid JSON record"), "{inline_err}");
        assert!(info.issues[0].contains("Line 3: invalid JSON record"), "{:?}", info.issues);
        // A row longer than seq+1 is rejected by both routes with the same rule.
        let long = "{\"text\":\"a b c d e\"}\n";
        let info = scan_reader(long.as_bytes(), &options, &mut word_encode, &mut noop, &mut |_, _| {}).unwrap();
        assert_eq!(info.invalid, 1);
        let inline_err = parse_inline_jsonl(long, &options, &mut word_encode).unwrap_err().to_string();
        assert!(inline_err.contains("exceed the 4 token limit"), "{inline_err}");
        // input_ids rows infer the same field as the streamed reader.
        let ids_jsonl = "{\"input_ids\":[1,2]}\n{\"input_ids\":[1,2,3,4]}\n";
        let mut ids_options = options.clone();
        ids_options.field = "input_ids".into();
        let ids_stream = scan_reader(ids_jsonl.as_bytes(), &ids_options, &mut word_encode, &mut noop, &mut |_, _| {}).unwrap();
        assert!(ids_stream.ready());
        let ids_inline = parse_inline_jsonl(ids_jsonl, &options, &mut word_encode).unwrap();
        assert_eq!(ids_inline, vec![vec![1, 2], vec![1, 2, 3, 4]]);
        drop(ds);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn large_index_offsets_are_checked_without_wrapping() {
        let dir = std::env::temp_dir().join(format!(
            "hierarchos-dataset-offset-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("offset.jsonl");
        std::fs::write(&path, "{\"text\":\"first record\"}\n").unwrap();
        let index_path = dir.join("manual.index");
        let mut index = File::create(&index_path).unwrap();
        for offset in [0u64, 1u64 << 32, 5 * (1u64 << 30) + 1024] {
            index.write_all(&offset.to_le_bytes()).unwrap();
        }
        drop(index);
        let options = Options::new("text", 8, 320);
        let mut encode = |_: &str| Ok(vec![1, 2]);
        let ds = Dataset {
            path: path.clone(),
            index_path,
            options,
            info: Summary {
                records: 3,
                valid: 3,
                ..Default::default()
            },
        };
        assert_eq!(ds.row(0, &mut encode).unwrap(), vec![1, 2]);
        assert!(ds.row(1, &mut encode).is_err(), "a 4 GiB index offset must not wrap");
        assert!(ds.row(2, &mut encode).is_err(), "a 5 GiB index offset must not wrap");
        assert!(ds.row(3, &mut encode).is_err());
        drop(ds);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Classifier mirror used only by the shared golden-fixture test. The
    /// production Android classifier in `Library.java` is verified against the
    /// same fixture on device, so producer names and consumer classification
    /// cannot drift independently.
    fn classify_dataset_file_name(name: &str) -> &'static str {
        let is_index = name
            .strip_prefix(".dataset-index-")
            .and_then(|rest| rest.strip_suffix(".bin"))
            .is_some_and(|middle| {
                let parts: Vec<&str> = middle.split('-').collect();
                parts.len() == 3
                    && parts.iter().all(|part| {
                        !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit())
                    })
            });
        if is_index {
            return "index";
        }
        let is_part = name.starts_with('.')
            && (name.strip_suffix(".part").is_some_and(|rest| !rest.is_empty())
                || name.find(".part-").is_some_and(|at| at > 1));
        if is_part || name.starts_with(".import-") {
            return "staging";
        }
        if name.starts_with('.') {
            return "unexpected";
        }
        "published"
    }

    #[test]
    fn dataset_index_name_matches_shared_contract_fixture() {
        let contract: Value =
            serde_json::from_str(include_str!("dataset_index_contract.json")).unwrap();
        assert_eq!(contract["version"], 1);
        let generated = &contract["generated"];
        let produced = dataset_index_file_name(
            generated["pid"].as_u64().unwrap() as u32,
            generated["field_len"].as_u64().unwrap() as usize,
            generated["stamp"].as_str().unwrap().parse().unwrap(),
        );
        assert_eq!(produced, generated["name"].as_str().unwrap());
        let cases = contract["cases"].as_array().unwrap();
        assert!(cases.len() >= 15);
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let kind = classify_dataset_file_name(name);
            assert_eq!(
                kind,
                case["kind"].as_str().unwrap(),
                "classifier mirror disagreed on {name}"
            );
            assert_eq!(
                kind == "index",
                case["index"].as_bool().unwrap(),
                "index flag disagreed on {name}"
            );
        }
        // Every index case must be reproducible by the producer shape.
        for case in cases.iter().filter(|c| c["index"] == true) {
            let name = case["name"].as_str().unwrap();
            let middle = name
                .strip_prefix(".dataset-index-")
                .and_then(|r| r.strip_suffix(".bin"))
                .unwrap();
            let parts: Vec<&str> = middle.split('-').collect();
            let pid: u32 = parts[0].parse().unwrap();
            let field_len: usize = parts[1].parse().unwrap();
            let stamp: u128 = parts[2].parse().unwrap();
            assert_eq!(dataset_index_file_name(pid, field_len, stamp), name);
        }
    }
}
