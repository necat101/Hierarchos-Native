//! Differential controls: the bounded admission path against the maintained
//! SafeTensors parser.
//!
//! The expected verdict is always taken from `safetensors::SafeTensors::read_metadata`
//! on the whole file. It is never taken from the code under test. Valid fixtures
//! are written by this test from a small independent builder, so a defect in the
//! streaming path cannot choose its own expected result.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use hierarchos_inference::package::{
    inspect_safetensors_file, inspect_safetensors_metadata, CheckpointStamp,
};
use safetensors::tensor::Metadata;
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};

const LIMIT: u64 = 128 << 20;

struct Entry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    bytes: usize,
}

fn entry(name: &str, dtype: &str, shape: &[usize], bytes: usize) -> Entry {
    Entry {
        name: name.into(),
        dtype: dtype.into(),
        shape: shape.to_vec(),
        bytes,
    }
}

/// Independent fixture builder: 8-byte little-endian header length, JSON header,
/// then zero-filled data. Offsets are contiguous by construction.
fn valid_file(entries: &[Entry], metadata: Option<&str>) -> Vec<u8> {
    let mut header = String::from("{");
    if let Some(metadata) = metadata {
        header.push_str("\"__metadata__\":");
        header.push_str(metadata);
        header.push(',');
    }
    let mut offset = 0usize;
    for (index, item) in entries.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":{},\"data_offsets\":[{},{}]}}",
            item.name,
            item.dtype,
            serde_json::to_string(&item.shape).unwrap(),
            offset,
            offset + item.bytes
        ));
        offset += item.bytes;
    }
    header.push('}');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend(std::iter::repeat(0u8).take(offset));
    file
}

/// Raw bytes with a claimed header length that can disagree with reality.
fn raw_with_len(header_len: u64, header: &[u8], data_len: usize) -> Vec<u8> {
    let mut file = header_len.to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend(std::iter::repeat(0u8).take(data_len));
    file
}

fn raw(header: &str, data_len: usize) -> Vec<u8> {
    raw_with_len(header.len() as u64, header.as_bytes(), data_len)
}

struct Workspace {
    dir: PathBuf,
    counter: usize,
}

impl Workspace {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "hierarchos-safetensors-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self { dir, counter: 0 }
    }

    fn path(&mut self) -> PathBuf {
        self.counter += 1;
        self.dir.join(format!("fixture-{}.safetensors", self.counter))
    }

    fn write(&mut self, bytes: &[u8]) -> PathBuf {
        let path = self.path();
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn oracle(bytes: &[u8]) -> Result<(usize, u64), String> {
    match SafeTensors::read_metadata(bytes) {
        Ok((header_len, metadata)) => Ok((
            metadata.tensors().len(),
            (8 + header_len + metadata.data_len()) as u64,
        )),
        Err(error) => Err(error.to_string()),
    }
}

/// Tensor descriptor map used to compare admission metadata with the oracle.
fn descriptors(metadata: &Metadata) -> BTreeMap<String, (String, Vec<usize>, (usize, usize))> {
    metadata
        .tensors()
        .into_iter()
        .map(|(name, info)| {
            (
                name,
                (
                    format!("{:?}", info.dtype),
                    info.shape.clone(),
                    info.data_offsets,
                ),
            )
        })
        .collect()
}

/// Compare one byte image. The oracle decides whether it is valid.
fn compare(workspace: &mut Workspace, label: &str, bytes: &[u8]) {
    let expected = oracle(bytes);
    let path = workspace.write(bytes);
    let actual = inspect_safetensors_file(&path, LIMIT);
    match (&expected, &actual) {
        (Ok((tensors, total)), Ok(inspection)) => {
            assert_eq!(
                *tensors, inspection.tensors,
                "{label}: tensor count differs from the maintained parser"
            );
            assert_eq!(
                *total, inspection.bytes,
                "{label}: described file length differs"
            );
            let digest = format!("{:x}", Sha256::digest(bytes));
            assert_eq!(digest, inspection.digest, "{label}: digest is not the file digest");
            // Names, dtypes, shapes and byte ranges must be equivalent, not
            // just the count.
            let (_, admitted) = inspect_safetensors_metadata(&path, LIMIT).unwrap();
            let (_, oracle_metadata) = SafeTensors::read_metadata(bytes).unwrap();
            assert_eq!(
                descriptors(&admitted),
                descriptors(&oracle_metadata),
                "{label}: tensor metadata differs from the maintained parser"
            );
        }
        (Err(_), Err(_)) => {}
        (Ok(_), Err(error)) => panic!("{label}: streaming path rejected a valid file: {error}"),
        (Err(expected_error), Ok(_)) => {
            panic!("{label}: streaming path accepted a file the parser rejects: {expected_error}")
        }
    }
}

#[test]
fn valid_fixtures_match_the_maintained_parser() {
    let mut workspace = Workspace::new("valid");
    let fixtures: Vec<(&str, Vec<u8>)> = vec![
        (
            "f32 and f16",
            valid_file(
                &[
                    entry("a", "F32", &[2, 3], 24),
                    entry("b", "F16", &[1], 2),
                ],
                None,
            ),
        ),
        (
            "scalar",
            valid_file(&[entry("s", "F32", &[], 4)], None),
        ),
        (
            "empty extent",
            valid_file(
                &[
                    entry("a", "F32", &[0], 0),
                    entry("b", "F32", &[2, 0], 0),
                    entry("c", "F32", &[1], 4),
                ],
                None,
            ),
        ),
        (
            "metadata and bool",
            valid_file(
                &[
                    entry("flag", "BOOL", &[3], 3),
                    entry("n", "I64", &[2], 16),
                ],
                Some("{\"format\":\"pt\",\"origin\":\"differential\"}"),
            ),
        ),
        (
            "four bit aligned",
            valid_file(&[entry("nibbles", "F4", &[2], 1)], None),
        ),
        (
            "empty package",
            raw("{}", 0),
        ),
        (
            "many shapes",
            valid_file(
                &[
                    entry("a", "U8", &[1, 1, 1], 1),
                    entry("b", "BF16", &[3], 6),
                    entry("c", "F32", &[1, 2], 8),
                ],
                Some("{}"),
            ),
        ),
    ];
    for (label, bytes) in fixtures {
        compare(&mut workspace, label, &bytes);
    }
}

#[test]
fn malformed_fixtures_are_refused_consistently() {
    let mut workspace = Workspace::new("invalid");
    let base = valid_file(
        &[
            entry("a", "F32", &[2, 2], 16),
            entry("b", "F16", &[2], 4),
        ],
        None,
    );
    let header_len = u64::from_le_bytes(base[..8].try_into().unwrap());

    let refuse = |workspace: &mut Workspace, label: &str, bytes: Vec<u8>| {
        assert!(
            oracle(&bytes).is_err(),
            "{label}: fixture is not actually invalid for the oracle"
        );
        compare(workspace, label, &bytes);
    };

    // Truncated data.
    refuse(
        &mut workspace,
        "truncated data",
        base[..base.len() - 1].to_vec(),
    );
    // Header claims more bytes than the file has.
    let mut overlong = base.clone();
    overlong[..8].copy_from_slice(&(header_len + 4).to_le_bytes());
    refuse(&mut workspace, "header beyond file", overlong);
    // Zero-length header.
    refuse(
        &mut workspace,
        "zero header",
        raw_with_len(0, b"", 4),
    );
    // Hostile header lengths must be refused without reading data.
    for claimed in [u64::MAX, 100_000_001, 1 << 40] {
        let bytes = raw_with_len(claimed, b"{}", 0);
        let started = Instant::now();
        let expected = oracle(&bytes);
        assert!(expected.is_err(), "{claimed}: oracle accepted the header");
        let path = workspace.write(&bytes);
        let actual = inspect_safetensors_file(&path, LIMIT);
        assert!(actual.is_err(), "{claimed}: streaming path accepted");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{claimed}: refusal was not bounded"
        );
    }
    // Malformed JSON.
    refuse(&mut workspace, "malformed json", raw("{\"a\":", 4));
    // Invalid UTF-8.
    refuse(
        &mut workspace,
        "invalid utf8",
        raw_with_len(3, &[0xff, 0xfe, 0xfd], 0),
    );
    // Declared dtype does not match the byte length.
    refuse(
        &mut workspace,
        "dtype width",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,8]}}",
            8,
        ),
    );
    // Overlapping regions.
    refuse(
        &mut workspace,
        "overlap",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
            4,
        ),
    );
    // Uncovered gap between tensors.
    refuse(
        &mut workspace,
        "gap",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}",
            12,
        ),
    );
    // Uncovered tail after the last tensor.
    refuse(
        &mut workspace,
        "uncovered tail",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
            8,
        ),
    );
    // Offset beyond the data region.
    refuse(
        &mut workspace,
        "offset beyond data",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,16]}}",
            8,
        ),
    );
    // Non-zero first offset.
    refuse(
        &mut workspace,
        "non-zero first offset",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}",
            8,
        ),
    );
    // Unsupported dtype name.
    refuse(
        &mut workspace,
        "unknown dtype",
        raw(
            "{\"a\":{\"dtype\":\"F777\",\"shape\":[1],\"data_offsets\":[0,4]}}",
            4,
        ),
    );
    // Sub-byte dtype with an unaligned element count.
    refuse(
        &mut workspace,
        "unaligned four bit",
        raw(
            "{\"a\":{\"dtype\":\"F4\",\"shape\":[1],\"data_offsets\":[0,1]}}",
            1,
        ),
    );
    // Huge but non-overflowing data length: the described length disagrees with
    // the file, so both paths refuse.
    refuse(
        &mut workspace,
        "huge data length",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,1152921504606846976]}}",
            4,
        ),
    );
    // Shape product overflow.
    refuse(
        &mut workspace,
        "shape overflow",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[18446744073709551615,2],\"data_offsets\":[0,8]}}",
            8,
        ),
    );
    // Wrong arity for data_offsets.
    refuse(
        &mut workspace,
        "offset arity",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}",
            4,
        ),
    );
    // Non-string metadata value.
    refuse(
        &mut workspace,
        "metadata type",
        raw(
            "{\"__metadata__\":{\"x\":1},\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
            4,
        ),
    );
    // Negative offset.
    refuse(
        &mut workspace,
        "negative offset",
        raw(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-4,0]}}",
            0,
        ),
    );
    // Duplicate tensor identity with different offsets.
    let duplicate = format!(
        "{{\"a\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}},\"a\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}}}"
    );
    let duplicate_bytes = raw(&duplicate, 8);
    if oracle(&duplicate_bytes).is_err() {
        refuse(&mut workspace, "duplicate identity", duplicate_bytes);
    } else {
        // If the maintained parser accepts a particular duplicate resolution,
        // admission must make the same decision and report the same count.
        compare(&mut workspace, "duplicate identity", &duplicate_bytes);
    }
    // The unmodified base fixture still passes after every refusal.
    compare(&mut workspace, "control", &base);
}

fn next(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn deterministic_random_images_match_the_maintained_parser() {
    let mut workspace = Workspace::new("random");
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let dtypes: [(&str, usize); 5] = [
        ("F32", 4),
        ("F16", 2),
        ("BF16", 2),
        ("U8", 1),
        ("I64", 8),
    ];
    for case in 0..250 {
        let entries_count = (next(&mut state) % 4) as usize;
        let mut entries = Vec::with_capacity(entries_count);
        for index in 0..entries_count {
            let (dtype, width) = dtypes[(next(&mut state) % dtypes.len() as u64) as usize];
            let rank = (next(&mut state) % 4) as usize;
            let mut shape = Vec::with_capacity(rank);
            let mut elements = 1usize;
            for _ in 0..rank {
                let dim = (next(&mut state) % 4) as usize;
                shape.push(dim);
                elements = elements.saturating_mul(dim);
            }
            if rank == 0 {
                elements = 1;
            }
            let elements = elements.min(64);
            entries.push(Entry {
                name: format!("t{index}"),
                dtype: dtype.to_string(),
                shape,
                bytes: elements * width,
            });
        }
        let mut bytes = valid_file(&entries, None);
        compare(&mut workspace, &format!("case {case} control"), &bytes);

        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_start = 8 + header_len;
        let mutation = next(&mut state) % 7;
        match mutation {
            0 => {
                // Change one header byte. The result may still be valid JSON with
                // different metadata, so the oracle decides.
                let index = 8 + (next(&mut state) as usize % header_len.max(1));
                bytes[index] ^= 1 << (next(&mut state) % 8);
            }
            1 => {
                if bytes.len() > data_start {
                    bytes.pop();
                }
            }
            2 => bytes.push(0),
            3 => {
                let claimed = [u64::MAX, 100_000_001, header_len as u64 + 1]
                    [(next(&mut state) % 3) as usize];
                bytes[..8].copy_from_slice(&claimed.to_le_bytes());
            }
            4 => {
                // Parse the header, extend the last tensor's end by one byte,
                // and re-serialize. This stays valid JSON.
                let mut parsed: serde_json::Value =
                    serde_json::from_slice(&bytes[8..data_start]).unwrap();
                if let Some(object) = parsed.as_object_mut() {
                    if let Some((_, first)) = object.iter_mut().next() {
                        if !first.as_object().is_some_and(|o| o.is_empty()) {
                            let offsets = first
                                .get_mut("data_offsets")
                                .and_then(|v| v.as_array_mut())
                                .unwrap();
                            let end = offsets[1].as_u64().unwrap();
                            offsets[1] = serde_json::json!(end + 1);
                        }
                    }
                }
                let header = serde_json::to_vec(&parsed).unwrap();
                let mut rebuilt = (header.len() as u64).to_le_bytes().to_vec();
                rebuilt.extend_from_slice(&header);
                rebuilt.extend_from_slice(&bytes[data_start..]);
                bytes = rebuilt;
            }
            5 => {
                // Change a dtype name without changing the byte length.
                let text = String::from_utf8(bytes[8..data_start].to_vec()).unwrap();
                let changed = text.replacen("\"F32\"", "\"I64\"", 1);
                let header = changed.into_bytes();
                let mut rebuilt = (header.len() as u64).to_le_bytes().to_vec();
                rebuilt.extend_from_slice(&header);
                rebuilt.extend_from_slice(&bytes[data_start..]);
                bytes = rebuilt;
            }
            _ => {
                // Truncate the header claim by one byte.
                let claimed = header_len.saturating_sub(1) as u64;
                bytes[..8].copy_from_slice(&claimed.to_le_bytes());
            }
        }
        compare(&mut workspace, &format!("case {case} mutation {mutation}"), &bytes);
    }
}

#[test]
fn stamp_detects_truncation_and_accepts_an_unchanged_file() {
    let mut workspace = Workspace::new("stamp");
    let bytes = valid_file(&[entry("a", "F32", &[2], 8)], None);
    let path = workspace.write(&bytes);
    let inspection = inspect_safetensors_file(&path, LIMIT).unwrap();
    inspection.stamp.verify(&path).unwrap();

    fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(inspection.stamp.verify(&path).is_err());
    assert!(inspect_safetensors_file(&path, LIMIT).is_err());

    let replacement = valid_file(&[entry("a", "F32", &[1], 4)], None);
    fs::write(&path, &replacement).unwrap();
    assert!(CheckpointStamp::capture(&path).unwrap() != inspection.stamp);
}

#[test]
fn size_limit_is_the_caller_policy_not_the_file_length() {
    let mut workspace = Workspace::new("limit");
    let bytes = valid_file(&[entry("a", "F32", &[1], 4)], None);
    let path = workspace.write(&bytes);
    assert!(inspect_safetensors_file(&path, (bytes.len() as u64) - 1).is_err());
    assert!(inspect_safetensors_file(&path, bytes.len() as u64).is_ok());
}

#[test]
fn offset_sum_overflow_is_refused_without_the_oracle() {
    // The maintained parser's own whole-file length check is an unchecked add,
    // so this fixture is compared against admission only: admission must use
    // checked arithmetic and refuse, not wrap.
    let mut workspace = Workspace::new("overflow");
    let bytes = raw(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,18446744073709551615]}}",
        4,
    );
    let path = workspace.write(&bytes);
    assert!(inspect_safetensors_file(&path, LIMIT).is_err());
}

#[test]
fn metadata_expansion_is_bounded_by_admission_policy() {
    // 70,000 empty tensors in a ~4 MiB header is format-valid, and the
    // dependency would build an index far larger than the file. Admission
    // refuses it at the entry cap before that index exists.
    let entries = 70_000usize;
    let mut header = String::from("{");
    for index in 0..entries {
        if index > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"t{index}\":{{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}"
        ));
    }
    header.push('}');
    let bytes = raw(&header, 0);
    assert!(bytes.len() < 16 << 20, "fixture grew beyond the intended case");
    assert!(
        SafeTensors::read_metadata(&bytes).is_ok(),
        "the maintained parser must accept the fixture for this to be a policy refusal"
    );
    let mut workspace = Workspace::new("expansion");
    let path = workspace.write(&bytes);
    let error = inspect_safetensors_file(&path, LIMIT).unwrap_err().to_string();
    assert!(error.contains("admission limit"), "unexpected refusal: {error}");
}
