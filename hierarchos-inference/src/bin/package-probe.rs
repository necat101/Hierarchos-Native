//! Diagnostic admission probe used for the memory-scaling controls.
//!
//! It is not part of the runtime. It reports the process high-water mark before
//! and after one admission, so the streaming path and the whole-file path can be
//! compared on the same host with the same file.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use hierarchos_inference::inspect_safetensors_file;
use safetensors::SafeTensors;
use serde_json::json;
use sha2::{Digest, Sha256};

#[cfg(windows)]
fn peak_rss_kb() -> Option<u64> {
    use std::ffi::c_void;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }

    // SAFETY: the structure is plain data, its size is passed in `cb`, and the
    // pseudo-handle from GetCurrentProcess stays valid for the process lifetime.
    unsafe {
        let mut counters: ProcessMemoryCounters = std::mem::zeroed();
        counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters,
            counters.cb,
        ) == 0
        {
            return None;
        }
        Some((counters.peak_working_set_size / 1024) as u64)
    }
}

#[cfg(windows)]
fn working_set_kb() -> Option<u64> {
    use std::ffi::c_void;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }

    // SAFETY: the structure is plain data, its size is passed in `cb`, and the
    // pseudo-handle from GetCurrentProcess stays valid for the process lifetime.
    unsafe {
        let mut counters: ProcessMemoryCounters = std::mem::zeroed();
        counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) == 0 {
            return None;
        }
        Some((counters.working_set_size / 1024) as u64)
    }
}

#[cfg(not(windows))]
fn working_set_kb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    text.lines().find_map(|line| {
        let rest = line.strip_prefix("VmRSS:")?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

/// One sample of the two residency numbers that a lifetime change can move.
fn sample(stage: &str) -> serde_json::Value {
    json!({"stage": stage, "workingKb": working_set_kb(), "peakKb": peak_rss_kb()})
}

/// Admit the whole file, verify a snapshot, then materialize one tensor.
///
/// `release` reports the loading-bound policy: the admitted buffer is dropped
/// once the snapshot read-back digest matches, before any tensor is read.
/// `retain` reports the previous policy: the buffer stays alive across tensor
/// materialization. The tensor read is bounded to the largest tensor either
/// way, so the only difference the two policies can produce is residency.
fn job_mode(path: &Path, release: bool) -> serde_json::Value {
    let mut stages = vec![sample("before")];
    let started = Instant::now();
    let mut buffer = Vec::new();
    if let Err(error) = std::fs::File::open(path).and_then(|mut file| file.read_to_end(&mut buffer)) {
        return json!({"mode": "job", "error": error.to_string(),
                      "stages": stages});
    }
    stages.push(sample("after_admission"));
    let tensors = match SafeTensors::deserialize(&buffer) {
        Ok(value) => value,
        Err(error) => {
            return json!({"mode": "job", "error": error.to_string(), "stages": stages});
        }
    };
    let count = tensors.len();
    let digest = format!("{:x}", Sha256::digest(&buffer));
    let mut largest: Option<(String, usize, usize)> = None;
    for (name, tensor) in tensors.tensors() {
        let bytes = tensor.data().len();
        if largest.as_ref().is_none_or(|(_, best, _)| bytes > *best) {
            let offset = tensor.data().as_ptr() as usize - buffer.as_ptr() as usize;
            largest = Some((name, bytes, offset));
        }
    }
    drop(tensors);

    // Snapshot: write the admitted bytes once, then verify by re-reading the
    // file. This is the identity step the runtime relies on.
    let snapshot = std::env::temp_dir().join(format!(
        "package-probe-snapshot-{}-{}.safetensors",
        std::process::id(),
        if release { "release" } else { "retain" }
    ));
    if let Err(error) = std::fs::File::create(&snapshot).and_then(|mut file| file.write_all(&buffer)) {
        return json!({"mode": "job", "error": error.to_string(), "stages": stages});
    }
    let verified = match std::fs::File::open(&snapshot).and_then(|mut file| {
        let mut hasher = Sha256::new();
        std::io::copy(&mut file, &mut hasher).map(|_| format!("{:x}", hasher.finalize()))
    }) {
        Ok(value) => value,
        Err(error) => {
            let _ = std::fs::remove_file(&snapshot);
            return json!({"mode": "job", "error": error.to_string(), "stages": stages});
        }
    };
    stages.push(sample("after_snapshot_verified"));
    let identity = verified == digest;

    // Hold the admitted bytes in an Option: the retain policy keeps them
    // reachable across tensor materialization, the release policy drops them
    // before it. Nothing can merge the two policies into one allocation.
    let mut admitted = Some(buffer);
    if release {
        admitted = None;
        stages.push(sample("after_admission_released"));
    }

    // Materialize exactly the largest tensor from the snapshot, by offset, so
    // the read cannot grow with the checkpoint.
    let materialized = match &largest {
        Some((name, bytes, offset)) => {
            let read = std::fs::File::open(&snapshot).and_then(|mut file| {
                file.seek(SeekFrom::Start(*offset as u64))?;
                let mut data = vec![0u8; *bytes];
                file.read_exact(&mut data)?;
                Ok(format!("{:x}", Sha256::digest(&data)))
            });
            match read {
                Ok(sha) => json!({"name": name, "bytes": bytes, "sha256": sha}),
                Err(error) => json!({"error": error.to_string()}),
            }
        }
        None => json!({"error": "no tensors"}),
    };
    stages.push(sample("after_tensor_materialized"));
    let _ = std::fs::remove_file(&snapshot);
    stages.push(sample("after_snapshot_released"));
    std::hint::black_box(admitted.as_ref());
    json!({
        "mode": "job",
        "policy": if release { "release" } else { "retain" },
        "fileBytes": std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        "tensors": count,
        "digest": digest,
        "snapshotIdentity": identity,
        "tensor": materialized,
        "stages": stages,
        "elapsedMicros": started.elapsed().as_micros() as u64,
    })
}

#[cfg(not(windows))]
fn peak_rss_kb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    text.lines().find_map(|line| {
        let rest = line.strip_prefix("VmHWM:")?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut mode = "stream".to_string();
    let mut path: Option<PathBuf> = None;
    let mut release = true;
    for arg in args.by_ref() {
        match arg.as_str() {
            "--whole" => mode = "whole".into(),
            "--stream" => mode = "stream".into(),
            "--job" => mode = "job".into(),
            "--release" => release = true,
            "--retain" => release = false,
            other => path = Some(PathBuf::from(other)),
        }
    }
    let path = path.expect("usage: package-probe [--stream|--whole|--job [--release|--retain]] <file>");
    if mode == "job" {
        println!("{}", job_mode(&path, release));
        return;
    }
    let before = peak_rss_kb();
    let started = Instant::now();
    let bytes = std::fs::metadata(&path).expect("metadata").len();
    let outcome: Result<(usize, String), String> = if mode == "whole" {
        let mut buffer = Vec::new();
        match std::fs::File::open(&path).and_then(|mut file| file.read_to_end(&mut buffer)) {
            Ok(_) => match SafeTensors::deserialize(&buffer) {
                Ok(tensors) => {
                    let count = tensors.len();
                    drop(tensors);
                    let digest = format!("{:x}", Sha256::digest(&buffer));
                    drop(buffer);
                    Ok((count, digest))
                }
                Err(error) => Err(error.to_string()),
            },
            Err(error) => Err(error.to_string()),
        }
    } else {
        match inspect_safetensors_file(&path, u64::MAX) {
            Ok(inspection) => Ok((inspection.tensors, inspection.digest)),
            Err(error) => Err(error.to_string()),
        }
    };
    let (tensors, digest) = match outcome {
        Ok(values) => values,
        Err(error) => {
            println!(
                "{}",
                json!({
                    "mode": mode,
                    "fileBytes": bytes,
                    "error": error,
                    "peakBeforeKb": before,
                    "peakAfterKb": peak_rss_kb(),
                    "elapsedMicros": started.elapsed().as_micros() as u64,
                })
            );
            return;
        }
    };
    let micros = started.elapsed().as_micros() as u64;
    let peak = peak_rss_kb();
    println!(
        "{}",
        json!({
            "mode": mode,
            "fileBytes": bytes,
            "tensors": tensors,
            "digest": digest,
            "peakBeforeKb": before,
            "peakAfterKb": peak,
            "peakDeltaKb": match (before, peak) { (Some(a), Some(b)) => Some(b.saturating_sub(a)), _ => None },
            "elapsedMicros": micros,
        })
    );
}
