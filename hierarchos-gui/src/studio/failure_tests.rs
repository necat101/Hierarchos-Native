//! LXXIII production failure-injection and authentic-workflow tests (Desktop).
//! The pure-filesystem controls always run; the authentic workflow needs the
//! local SmolLM2 package, the compact Qwen4 fixture and physical Vulkan.
use super::tests::{candidate, chat_rendered, lxix_job, worker_generate, worker_load, worker_wait};
use super::*;
use std::fs;
use std::time::Instant;

fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let file = fs::File::create(path).unwrap();
    let mut zip = zip::ZipWriter::new(file);
    for (name, bytes) in entries {
        zip.start_file(
            *name,
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored),
        )
        .unwrap();
        std::io::Write::write_all(&mut zip, bytes).unwrap();
    }
    zip.finish().unwrap();
}

fn fake_adapter_folder(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("adapter_config.json"), b"{\"r\":2,\"lora_alpha\":4}").unwrap();
    fs::write(dir.join("adapter_model.safetensors"), vec![7u8; 128 * 1024]).unwrap();
    fs::write(dir.join("adapter_identity.json"), b"{\"format\":\"hierarchos-peft-lora-v1\"}").unwrap();
}

fn save_receipt(base: &Path, file: &str, receipt: &serde_json::Map<String, serde_json::Value>) {
    let _ = fs::write(
        base.join(file),
        serde_json::to_vec_pretty(&serde_json::Value::Object(receipt.clone())).unwrap(),
    );
}

fn rewrite_zip(source: &Path, target: &Path, drop: &[&str], tamper: Option<(&str, usize)>, replace_manifest: Option<&[u8]>) {
    let mut archive = zip::ZipArchive::new(fs::File::open(source).unwrap()).unwrap();
    let file = fs::File::create(target).unwrap();
    let mut writer = zip::ZipWriter::new(file);
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).unwrap();
        let name = entry.name().to_owned();
        if drop.contains(&name.as_str()) {
            continue;
        }
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut entry, &mut bytes).unwrap();
        if let Some(marker) = replace_manifest {
            if name == "hierarchos_full_training.json" {
                bytes = marker.to_vec();
            }
        }
        if let Some((member, offset)) = tamper {
            if name == member {
                let at = offset.min(bytes.len().saturating_sub(1));
                bytes[at] ^= 0x5a;
            }
        }
        writer
            .start_file(
                name,
                zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        std::io::Write::write_all(&mut writer, &bytes).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn desktop_failure_injection_export_publication_and_recovery() {
    let base = std::env::temp_dir().join(format!("studio-lxxiii-export-{}", stamp()));
    let source = base.join("checkpoint");
    let dest = base.join("dest");
    fs::create_dir_all(&dest).unwrap();
    fake_adapter_folder(&source);
    crate::portable::fault::reset();
    clear_disk_override();

    // 1. Invalid destination path names the failed operation.
    let missing = base.join("missing-folder");
    let error = crate::portable::export(&source, &missing, true, || Ok(())).unwrap_err();
    let text = format!("{error:#}");
    assert!(text.contains("Export folder does not exist"), "{text}");
    assert!(text.contains("Export adapter checkpoint archive"), "{text}");
    // 2. Controlled insufficient storage is rejected before staging.
    override_disk(Some(1024));
    let error = crate::portable::export(&source, &dest, true, || Ok(())).unwrap_err();
    clear_disk_override();
    let text = format!("{error:#}");
    assert!(text.contains("Insufficient storage"), "{text}");
    assert!(fs::read_dir(&dest).unwrap().next().is_none(), "insufficient storage left files behind");
    // 3. Destination write failure after partial progress: no partial archive
    //    remains and a pre-existing artifact is untouched.
    let prior = dest.join("prior-valid.zip");
    let prior_bytes = b"prior valid checkpoint archive".to_vec();
    fs::write(&prior, &prior_bytes).unwrap();
    crate::portable::fault::fail_write_after(Some(16));
    let error = crate::portable::export(&source, &dest, true, || Ok(())).unwrap_err();
    crate::portable::fault::fail_write_after(None);
    let text = format!("{error:#}");
    assert!(text.contains("Injected destination write failure"), "{text}");
    assert_eq!(fs::read(&prior).unwrap(), prior_bytes, "pre-existing artifact was modified");
    let names: Vec<String> = fs::read_dir(&dest)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(!names.iter().any(|n| n.ends_with(".zip") && n != "prior-valid.zip"), "{names:?}");
    assert!(!names.iter().any(|n| n.ends_with(".partial")), "{names:?}");
    // 4. Cancellation during export is distinguished from failure and cleans up.
    let ticks = std::cell::Cell::new(0);
    let error = crate::portable::export(&source, &dest, true, || {
        ticks.set(ticks.get() + 1);
        if ticks.get() >= 3 {
            return Err(crate::studio_training::user_cancellation());
        }
        Ok(())
    })
    .unwrap_err();
    assert!(format!("{error:#}").contains("Stopped at a safe boundary"), "{error:#}");
    assert!(!fs::read_dir(&dest).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains("partial")));
    // 5. Recovery after interrupted staging: stale leftovers do not block a
    //    new export and are not registered as artifacts.
    fs::write(dest.join("adapter-1.partial"), b"stale staging").unwrap();
    fs::create_dir_all(dest.join(".export-stale")).unwrap();
    // 6. Successful publication, import validation and repeated publication.
    let zip = crate::portable::export(&source, &dest, true, || Ok(())).unwrap();
    assert!(zip.is_file());
    crate::portable::unpack(&zip, true, || Ok(())).unwrap();
    let second = crate::portable::export(&source, &dest, true, || Ok(())).unwrap();
    assert_ne!(zip, second);
    assert!(zip.is_file(), "repeated export disturbed the earlier artifact");
    // 7. Source corruption is rejected before creating a destination archive.
    fs::remove_file(source.join("adapter_model.safetensors")).unwrap();
    let before: std::collections::BTreeSet<_> = fs::read_dir(&dest)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    let error = crate::portable::export(&source, &dest, true, || Ok(())).unwrap_err();
    let text = format!("{error:#}");
    assert!(text.contains("Missing checkpoint member adapter_model.safetensors"), "{text}");
    let after: std::collections::BTreeSet<_> = fs::read_dir(&dest)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(before, after, "failed export left files in the destination");
    crate::portable::fault::reset();
    clear_disk_override();
    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn desktop_failure_injection_archive_contract_rejections() {
    let base = std::env::temp_dir().join(format!("studio-lxxiii-archive-{}", stamp()));
    fs::create_dir_all(&base).unwrap();
    // Corrupt manifest is decoded and rejected before any member is registered.
    let corrupt = base.join("corrupt-manifest.zip");
    write_zip(&corrupt, &[("hierarchos_full_training.json", b"{")]);
    let text = format!("{:#}", crate::portable::unpack(&corrupt, false, || Ok(())).unwrap_err());
    assert!(text.contains("decoding full-training checkpoint manifest"), "{text}");
    // Manifest with the wrong kind is rejected.
    let wrong = base.join("wrong-kind.zip");
    write_zip(&wrong, &[("hierarchos_full_training.json", b"{\"kind\":\"other\"}")]);
    assert!(crate::portable::unpack(&wrong, false, || Ok(())).is_err());
    // Path traversal attempt is rejected before extraction; nothing escapes.
    let traversal = base.join("traversal.zip");
    write_zip(
        &traversal,
        &[("../escaped.bin", b"x"), ("hierarchos_full_training.json", b"{}")],
    );
    let text = format!("{:#}", crate::portable::unpack(&traversal, false, || Ok(())).unwrap_err());
    assert!(text.contains("Unexpected checkpoint member"), "{text}");
    assert!(!base.join("escaped.bin").exists());
    assert!(!base.parent().unwrap().join("escaped.bin").exists());
    // Duplicate archive member is never silently overwritten. The ZIP writer
    // refuses duplicates, so build two same-length names and patch the second
    // central/local header to collide after the archive is written.
    let duplicate = base.join("duplicate.zip");
    let staged_duplicate = base.join("duplicate-staged.zip");
    let file = fs::File::create(&staged_duplicate).unwrap();
    let mut zip = zip::ZipWriter::new(file);
    let second_name = "hierarchos_full_training.jsoX";
    assert_eq!(second_name.len(), "hierarchos_full_training.json".len());
    for (name, value) in [
        ("hierarchos_full_training.json", b"a".as_slice()),
        (second_name, b"b".as_slice()),
    ] {
        zip.start_file(
            name,
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored),
        )
        .unwrap();
        std::io::Write::write_all(&mut zip, value).unwrap();
    }
    zip.finish().unwrap();
    let raw = fs::read(&staged_duplicate).unwrap();
    let from = second_name.as_bytes();
    let to = b"hierarchos_full_training.json";
    let mut patched = Vec::with_capacity(raw.len());
    let mut hits = 0;
    let mut i = 0;
    while i < raw.len() {
        if raw[i..].starts_with(from) {
            patched.extend_from_slice(to);
            i += from.len();
            hits += 1;
        } else {
            patched.push(raw[i]);
            i += 1;
        }
    }
    assert_eq!(hits, 2, "local and central headers must both be patched");
    fs::write(&duplicate, patched).unwrap();
    let error = crate::portable::unpack(&duplicate, false, || Ok(()));
    assert!(error.is_err(), "duplicate archive member was accepted");
    let text = format!("{:#}", error.unwrap_err());
    assert!(text.contains("Duplicate archive member"), "{text}");
    // Cancellation during archive import: safe boundary, scratch cleaned up.
    let valid = base.join("valid-adapter.zip");
    write_zip(
        &valid,
        &[
            ("adapter_config.json", b"{\"r\":2}"),
            ("adapter_model.safetensors", &vec![1u8; 64 * 1024]),
            ("adapter_identity.json", b"{}"),
        ],
    );
    let ticks = std::cell::Cell::new(0);
    let error = crate::portable::unpack(&valid, true, || {
        ticks.set(ticks.get() + 1);
        if ticks.get() >= 2 {
            return Err(crate::studio_training::user_cancellation());
        }
        Ok(())
    })
    .unwrap_err();
    assert!(format!("{error:#}").contains("Stopped at a safe boundary"), "{error:#}");
    crate::portable::unpack(&valid, true, || Ok(())).unwrap();
    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn desktop_failure_injection_config_corrupt_package_and_worker_recovery() {
    let base = std::env::temp_dir().join(format!("studio-lxxiii-config-{}", stamp()));
    fs::create_dir_all(&base).unwrap();
    // Invalid training configuration is rejected before any model allocation.
    let meta = Package { context: 128, ..Default::default() };
    for recipe in [
        Recipe { lr: f32::NAN, ..Default::default() },
        Recipe { lr: 0.5, ..Default::default() },
        Recipe { seq: 1, ..Default::default() },
        Recipe { seq: 4096, ..Default::default() },
        Recipe { batch: 0, ..Default::default() },
        Recipe { batch: 9, ..Default::default() },
        Recipe { steps: 0, ..Default::default() },
        Recipe { interval: 0, ..Default::default() },
        Recipe { full: false, rank: 0, ..Default::default() },
        Recipe { full: false, alpha: 0, ..Default::default() },
        Recipe { field: "  ".into(), ..Default::default() },
    ] {
        assert!(recipe.validate(&meta).is_err(), "{recipe:?} was accepted");
    }
    // Corrupt package: bad config, garbage weights and missing files each fail clearly.
    let corrupt = base.join("corrupt-model");
    fs::create_dir_all(&corrupt).unwrap();
    fs::write(corrupt.join("config.json"), b"{").unwrap();
    fs::write(corrupt.join("tokenizer.json"), b"{}").unwrap();
    fs::write(corrupt.join("model.safetensors"), b"garbage").unwrap();
    assert!(inspect(&corrupt).is_err());
    let missing = base.join("missing-model");
    let error = match inspect(&missing) {
        Ok(_) => panic!("missing package was accepted"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("Hugging Face"), "{error:#}");
    // Malformed shard indexes are refused clearly instead of falling back to
    // another weights file.
    let sharded = base.join("sharded");
    fs::create_dir_all(&sharded).unwrap();
    fs::write(sharded.join("config.json"), b"{}").unwrap();
    fs::write(sharded.join("tokenizer.json"), b"{}").unwrap();
    fs::write(sharded.join("model.safetensors"), b"x").unwrap();
    fs::write(sharded.join("model.safetensors.index.json"), b"{}").unwrap();
    let error = match inspect(&sharded) {
        Ok(_) => panic!("malformed sharded package was accepted"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("weight_map"), "{error:#}");
    // Worker recovery: a failed import names the operation, clears busy state,
    // keeps no partial model, and the worker accepts the next job.
    let root = base.join("root");
    fs::create_dir_all(&root).unwrap();
    let worker = Worker::start(root.clone()).unwrap();
    assert!(worker.submit(Job::Import(corrupt.clone()), &Settings::default()));
    let failed = worker_wait(&worker, 20);
    assert_eq!(failed.phase, Phase::Failed);
    assert!(failed.status.contains("Model import failed"), "{}", failed.status);
    assert!(failed.model.is_none());
    assert!(!failed.phase.busy(), "worker remained busy after failure");
    assert!(worker.submit(Job::Save, &Settings::default()));
    let saved = worker_wait(&worker, 20);
    assert_eq!(saved.phase, Phase::Completed, "{}", saved.status);
    // Interrupted operation recovery: stale partial and staging folders are
    // ignored and never listed as valid checkpoints.
    let checkpoints = root.join("checkpoints");
    fs::create_dir_all(checkpoints.join(".partial-stale")).unwrap();
    fs::write(checkpoints.join(".partial-stale").join("studio.json"), b"{}").unwrap();
    fs::create_dir_all(checkpoints.join("step-stale")).unwrap();
    fs::write(checkpoints.join("step-stale").join("studio.json"), b"{").unwrap();
    let listed = library(&checkpoints).unwrap();
    assert!(listed.is_empty(), "incomplete artifacts were registered: {listed:?}");
    assert!(worker.submit(Job::Archive(corrupt.clone()), &Settings::default()));
    let rejected = worker_wait(&worker, 20);
    assert_eq!(rejected.phase, Phase::Failed);
    assert!(rejected.status.contains("managed checkpoint"), "{}", rejected.status);
    drop(worker);
    // Read-only file destination: the original file survives, no staging file remains.
    #[cfg(windows)]
    {
        let path = root.join("readonly.json");
        fs::write(&path, b"original-valid-settings").unwrap();
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&path, permissions.clone()).unwrap();
        let result = atomic_file(&path, b"replacement");
        if result.is_err() {
            assert_eq!(fs::read(&path).unwrap(), b"original-valid-settings");
        }
        assert!(
            !fs::read_dir(&root)
                .unwrap()
                .any(|e| e.unwrap().file_name().to_string_lossy().starts_with(".writing-")),
            "read-only failure left a staging file"
        );
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&path, permissions).unwrap();
    }
    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn desktop_checkpoint_discovery_and_restore_reject_pending_publication_marker() {
    let base = std::env::temp_dir().join(format!("studio-lxxviii-marker-{}", stamp()));
    let checkpoints = base.join("checkpoints");
    let step = checkpoints.join("step-000002");
    fs::create_dir_all(&step).unwrap();
    for name in [
        "adapter_model.safetensors",
        "adapter_config.json",
        "hierarchos_adapter_optimizer.safetensors",
    ] {
        fs::write(step.join(name), b"content").unwrap();
    }
    let rec = Record {
        recipe: Recipe::default(),
        model: base.join("model"),
        signature: "sig".into(),
        dataset: base.join("data.jsonl"),
        digest: "digest".into(),
        records: 1,
        step: 2,
        loss: 1.0,
        target: "adapter".into(),
        objective: "causal_lm".into(),
        identity: None,
    };
    fs::write(step.join("studio.json"), serde_json::to_vec(&rec).unwrap()).unwrap();
    let listed = library(&checkpoints).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].1.step, 2);
    // A pending publication is never discoverable or restorable.
    let marker = step.join(hierarchos_vulkan::training_session::PUBLICATION_PENDING_FILE);
    fs::write(&marker, b"pending publication\n").unwrap();
    let listed = library(&checkpoints).unwrap();
    assert!(
        listed.is_empty(),
        "pending publication was listed: {listed:?}"
    );
    let error = record(&step).expect_err("pending publication must not form a record");
    assert!(format!("{error:#}").contains("not committed"), "{error:#}");
    fs::remove_file(&marker).unwrap();
    assert_eq!(library(&checkpoints).unwrap().len(), 1);
    // A hidden quarantine directory is never discovered, and direct restore
    // rejects it by name even though its contents look like a checkpoint.
    let quarantined = checkpoints.join(".failed-publication-step-000002-123-0");
    fs::create_dir_all(&quarantined).unwrap();
    for name in [
        "adapter_model.safetensors",
        "adapter_config.json",
        "hierarchos_adapter_optimizer.safetensors",
    ] {
        fs::write(quarantined.join(name), b"content").unwrap();
    }
    let mut quarantined_rec = rec.clone();
    quarantined_rec.step = 2;
    fs::write(
        quarantined.join("studio.json"),
        serde_json::to_vec(&quarantined_rec).unwrap(),
    )
    .unwrap();
    let listed = library(&checkpoints).unwrap();
    assert_eq!(
        listed.len(),
        1,
        "quarantine directory must not be discovered"
    );
    assert_eq!(listed[0].1.step, 2);
    let error =
        record(&quarantined).expect_err("quarantine directory must reject direct restore");
    assert!(
        format!("{error:#}").contains("quarantined failed publication"),
        "{error:#}"
    );
    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn desktop_checkpoint_discovery_excludes_unverified_and_selects_previous_valid() {
    let base = std::env::temp_dir().join(format!("studio-lxxx-discovery-{}", stamp()));
    let checkpoints = base.join("checkpoints");
    fs::create_dir_all(&checkpoints).unwrap();
    let template = Record {
        recipe: Recipe::default(),
        model: base.join("model"),
        signature: "sig".into(),
        dataset: base.join("data.jsonl"),
        digest: "digest".into(),
        records: 1,
        step: 1,
        loss: 1.0,
        target: "adapter".into(),
        objective: "causal_lm".into(),
        identity: None,
    };
    let members = [
        "adapter_model.safetensors",
        "adapter_config.json",
        "hierarchos_adapter_optimizer.safetensors",
    ];
    let write_checkpoint = |name: &str, rec: &Record, omit: Option<&str>| {
        let dir = checkpoints.join(name);
        fs::create_dir_all(&dir).unwrap();
        for member in members {
            if Some(member) == omit {
                continue;
            }
            let bytes: &[u8] = if member == "adapter_model.safetensors" {
                b"adapter-weights"
            } else if member == "adapter_config.json" {
                br#"{"r":2,"lora_alpha":4,"target_modules":["q_proj"],"fan_in_fan_out":false}"#
            } else {
                b"optimizer-state"
            };
            fs::write(dir.join(member), bytes).unwrap();
        }
        fs::write(dir.join("studio.json"), serde_json::to_vec(rec).unwrap()).unwrap();
        dir
    };
    let mut rec1 = template.clone();
    rec1.step = 1;
    let previous = write_checkpoint("step-000001", &rec1, None);
    let mut rec2 = template.clone();
    rec2.step = 2;
    let latest = write_checkpoint("step-000002", &rec2, None);
    // Higher-step pending publication.
    let mut rec3 = template.clone();
    rec3.step = 3;
    let pending = write_checkpoint("step-000003", &rec3, None);
    fs::write(
        pending.join(hierarchos_vulkan::training_session::PUBLICATION_PENDING_FILE),
        b"pending publication\n",
    )
    .unwrap();
    // Corrupt manifest.
    let mut rec4 = template.clone();
    rec4.step = 4;
    let corrupt = write_checkpoint("step-000004", &rec4, None);
    fs::write(corrupt.join("studio.json"), b"{not json").unwrap();
    // Missing required checkpoint member.
    let mut rec5 = template.clone();
    rec5.step = 5;
    let missing = write_checkpoint("step-000005", &rec5, Some("hierarchos_adapter_optimizer.safetensors"));
    // Invalid checkpoint identity.
    let mut rec6 = template.clone();
    rec6.step = 6;
    rec6.identity = Some(serde_json::json!({"architecture": "llama", "weights": "not-a-digest"}));
    let invalid_identity = write_checkpoint("step-000006", &rec6, None);
    // Quarantine directory beside the valid checkpoints.
    let quarantined = checkpoints.join(".failed-publication-step-000002-1-0");
    fs::create_dir_all(&quarantined).unwrap();
    for member in members {
        fs::write(quarantined.join(member), b"content").unwrap();
    }
    let mut recq = template.clone();
    recq.step = 7;
    fs::write(
        quarantined.join("studio.json"),
        serde_json::to_vec(&recq).unwrap(),
    )
    .unwrap();

    let listed = library(&checkpoints).unwrap();
    let steps: Vec<u32> = listed.iter().map(|(_, rec, _)| rec.step).collect();
    assert_eq!(steps, vec![2, 1], "discovery advertised invalid output: {listed:?}");
    assert_eq!(listed[0].0, latest, "latest committed selection mismatch");
    assert_eq!(listed[1].0, previous, "previous valid checkpoint not selectable");
    assert!(!listed.iter().any(|(path, _, _)| path == &pending || path == &corrupt
        || path == &missing || path == &invalid_identity || path == &quarantined));
    for (dir, needle) in [
        (&pending, "not committed"),
        (&corrupt, "key must be a string"),
        (&missing, "Incomplete checkpoint"),
        (&invalid_identity, "invalid base identity"),
        (&quarantined, "quarantined failed publication"),
    ] {
        let error = record(dir).expect_err("invalid checkpoint must reject direct restore");
        assert!(
            format!("{error:#}").contains(needle),
            "{}: {error:#}",
            dir.display()
        );
    }
    fs::remove_dir_all(&base).unwrap();
}

fn lxxix_gpt2_fixture() -> (PathBuf, Model, PathBuf, Dataset) {
    let fixtures = candidate().join("fixtures");
    let model = inspect(&fixtures.join("gpt2")).unwrap();
    let dataset = fixtures.join("gpt2.jsonl");
    let recipe = Recipe {
        field: "input_ids".into(),
        seq: 4,
        source_seq: 3,
        batch: 1,
        steps: 1,
        interval: 1,
        full: false,
        lr: 0.001,
        rank: 2,
        alpha: 4,
    };
    let ds = crate::data::dataset(&dataset, &model, &recipe, || Ok(())).unwrap();
    (fixtures, model, dataset, ds)
}

fn lxxix_lora_payload(
    session: &mut crate::studio_training::ResidentTraining,
    dir: &Path,
    hyper: hierarchos_vulkan::AdamWHyperParams,
    signature: &str,
) -> (Vec<u8>, Vec<u8>) {
    let graph = session.trainer_mut().text().unwrap();
    let cache_slot = graph.lora_base_fingerprint_cache_slot(signature);
    let mut cache = cache_slot
        .as_deref()
        .and_then(crate::studio_training::cached_lora_base_fingerprint);
    graph
        .save_lora_training_checkpoint_cached(dir, hyper, Some(signature), &mut cache)
        .unwrap();
    let body = |name: &str| {
        let bytes = fs::read(dir.join(name)).unwrap();
        let header = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        bytes[8 + header..].to_vec()
    };
    (
        body("adapter_model.safetensors"),
        body("hierarchos_adapter_optimizer.safetensors"),
    )
}

#[test]
#[ignore = "Requires local LXIX GPT2 fixture and physical Vulkan. Set LXIX_ROOT."]
fn desktop_direct_lora_resume_rejects_pending_marker_and_restores_exact_continuation() {
    let fixtures = candidate().join("fixtures");
    let root = std::env::temp_dir().join(format!("studio-lxxix-direct-lora-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let output_root = root.join("worker");
    fs::create_dir_all(&output_root).unwrap();
    let w = Worker::start(output_root.clone()).unwrap();
    let mut s = Settings::default();
    let discovered = lxix_job(&w, Job::Discover, &s);
    s.device = discovered.devices[0].0;
    let imported = lxix_job(&w, Job::Import(fixtures.join("gpt2")), &s);
    assert!(imported.model.is_some());
    let m = inspect(&fixtures.join("gpt2")).unwrap();
    s.dataset = fixtures.join("gpt2.jsonl");
    s.recipe = Recipe {
        field: "input_ids".into(),
        seq: 4,
        source_seq: 3,
        batch: 1,
        steps: 1,
        interval: 1,
        full: false,
        lr: 0.001,
        rank: 2,
        alpha: 4,
    };
    lxix_job(&w, Job::Validate, &s);
    let first = lxix_job(&w, Job::Train(None), &s);
    assert_eq!(first.checkpoints.len(), 1);
    let ckpt = first.checkpoints[0].0.clone();
    assert_eq!(first.checkpoints[0].1.step, 1);
    crate::studio_training::invalidate_training_session_with_reason(
        "lxxix direct resume test takeover",
    );
    let ds = crate::data::dataset(&s.dataset, &m, &s.recipe, || Ok(())).unwrap();
    let source = ds.source.as_ref().unwrap();
    let device = hierarchos_vulkan::VulkanDevice::new_with_index(s.device).unwrap();
    let signature = m.meta.training_signature(|| Ok(())).unwrap();
    let lora = crate::studio_training::lora_config(&m.config, s.recipe.rank, s.recipe.alpha).unwrap();
    let hyper = hierarchos_vulkan::AdamWHyperParams {
        lr: s.recipe.lr,
        ..Default::default()
    };
    let keys = crate::studio_training::session_keys(
        &signature,
        &m.config,
        &device,
        "studio-fp32",
        "automatic",
        false,
        false,
        1,
        4,
        None,
        "causal_lm",
        &ds.info.digest,
        ds.records(),
        &source.options().field,
        Some(&lora),
        hyper,
        crate::studio_training::studio_session_mode(),
    )
    .unwrap();
    let make_fresh = || -> anyhow::Result<crate::studio_training::ResidentTraining> {
        let graph = crate::studio_training::Trainer::open(
            device.clone(),
            &m.meta.path,
            &m.config,
            source,
            1,
            false,
            hierarchos_vulkan::AttentionForwardPolicy::Automatic,
        )?;
        Ok(crate::studio_training::ResidentTraining::new(
            graph,
            device.clone(),
            keys.clone(),
        ))
    };

    // Control: direct resume from the valid checkpoint succeeds and restores
    // adapter and optimizer state for exact continuation.
    let mut no_fresh = |_reused: &mut bool| -> anyhow::Result<crate::studio_training::ResidentTraining> {
        anyhow::bail!("fresh graph must not be built for a fresh direct resume")
    };
    let mut control = make_fresh().unwrap();
    let mut hyper_control = hyper;
    let mut reused_control = false;
    assert!(!crate::engine::resume_lora_direct(
        &mut control,
        &ckpt,
        &signature,
        1,
        s.recipe.lr,
        &mut hyper_control,
        &mut reused_control,
        &mut no_fresh,
    )
    .unwrap());
    assert_eq!(control.step(), 1);
    assert_eq!(hyper_control.lr, s.recipe.lr);
    assert!(control.trainer().has_lora());
    let mut batches_control = crate::studio_training::Batches::default();
    let row_control = batches_control
        .next(source, 1, 1, &mut |_| anyhow::bail!("explicit ids"))
        .unwrap();
    let loss_control = control.update(&row_control, hyper_control).unwrap();
    assert_eq!(control.step(), 2);

    // Pending publication marker: direct resume with the explicit checkpoint
    // path is refused before optimizer or adapter state is touched.
    let marker = ckpt.join(hierarchos_vulkan::training_session::PUBLICATION_PENDING_FILE);
    fs::write(&marker, b"pending publication\n").unwrap();
    let mut blocked = make_fresh().unwrap();
    let mut hyper_blocked = hyper;
    let mut reused_blocked = false;
    let mut no_fresh_blocked =
        |_reused: &mut bool| -> anyhow::Result<crate::studio_training::ResidentTraining> {
            anyhow::bail!("fresh graph must not be built for a rejected direct resume")
        };
    let error = crate::engine::resume_lora_direct(
        &mut blocked,
        &ckpt,
        &signature,
        1,
        s.recipe.lr,
        &mut hyper_blocked,
        &mut reused_blocked,
        &mut no_fresh_blocked,
    )
    .expect_err("pending publication marker must reject direct LoRA resume");
    assert!(
        format!("{error:#}").contains("not committed"),
        "{error:#}"
    );
    assert_eq!(blocked.step(), 0, "optimizer executed on a rejected checkpoint");
    assert!(
        !blocked.trainer().has_lora(),
        "adapter loaded from a rejected checkpoint"
    );
    assert_eq!(
        blocked.publication_state(),
        hierarchos_vulkan::training_session::PublicationState::Committed
    );
    assert!(blocked.committed().is_none());

    // Marker removed: legitimate direct resume succeeds and produces the same
    // optimizer/adapter continuation as the control.
    fs::remove_file(&marker).unwrap();
    let mut restored = make_fresh().unwrap();
    let mut hyper_restored = hyper;
    let mut reused_restored = false;
    let mut no_fresh_restored =
        |_reused: &mut bool| -> anyhow::Result<crate::studio_training::ResidentTraining> {
            anyhow::bail!("fresh graph must not be built for a fresh direct resume")
        };
    assert!(!crate::engine::resume_lora_direct(
        &mut restored,
        &ckpt,
        &signature,
        1,
        s.recipe.lr,
        &mut hyper_restored,
        &mut reused_restored,
        &mut no_fresh_restored,
    )
    .unwrap());
    assert_eq!(restored.step(), 1);
    let mut batches_restored = crate::studio_training::Batches::default();
    let row_restored = batches_restored
        .next(source, 1, 1, &mut |_| anyhow::bail!("explicit ids"))
        .unwrap();
    let loss_restored = restored.update(&row_restored, hyper_restored).unwrap();
    assert_eq!(loss_restored.to_bits(), loss_control.to_bits());
    assert_eq!(restored.step(), control.step());
    let control_payload =
        lxxix_lora_payload(&mut control, &root.join("saved-control"), hyper_control, &signature);
    let restored_payload = lxxix_lora_payload(
        &mut restored,
        &root.join("saved-restored"),
        hyper_restored,
        &signature,
    );
    assert_eq!(
        restored_payload, control_payload,
        "restored adapter or optimizer state differs from the control"
    );
    println!(
        "LXXIX direct LoRA resume: control loss {loss_control} restored loss {loss_restored} exact bits, payload {} bytes",
        restored_payload.0.len() + restored_payload.1.len()
    );
    crate::studio_training::invalidate_training_session_with_reason(
        "lxxix direct resume test complete",
    );
    drop(w);
    let _ = fs::remove_dir_all(&root);
}

#[test]
#[ignore = "Requires local LXIX GPT2 fixture and physical Vulkan. Set LXIX_ROOT."]
fn desktop_resident_publication_marker_removal_failure_clears_committed_and_keeps_previous() {
    use hierarchos_vulkan::training_session::{ContinuationRequest, PublicationState};
    let (_fixtures, m, dataset, ds) = lxxix_gpt2_fixture();
    let root = std::env::temp_dir().join(format!("studio-lxxix-resident-publish-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let source = ds.source.as_ref().unwrap();
    let device = hierarchos_vulkan::VulkanDevice::new_with_index(0).unwrap();
    let signature = m.meta.training_signature(|| Ok(())).unwrap();
    let base_identity = m.meta.base_identity(|| Ok(())).unwrap();
    let lora = crate::studio_training::lora_config(&m.config, 2, 4).unwrap();
    let hyper = hierarchos_vulkan::AdamWHyperParams {
        lr: 0.001,
        ..Default::default()
    };
    let keys = crate::studio_training::session_keys(
        &signature,
        &m.config,
        &device,
        "studio-fp32",
        "automatic",
        false,
        false,
        1,
        4,
        None,
        "causal_lm",
        &ds.info.digest,
        ds.records(),
        &source.options().field,
        Some(&lora),
        hyper,
        crate::studio_training::studio_session_mode(),
    )
    .unwrap();
    let make_fresh = || -> anyhow::Result<crate::studio_training::ResidentTraining> {
        let graph = crate::studio_training::Trainer::open(
            device.clone(),
            &m.meta.path,
            &m.config,
            source,
            1,
            false,
            hierarchos_vulkan::AttentionForwardPolicy::Automatic,
        )?;
        Ok(crate::studio_training::ResidentTraining::new(
            graph,
            device.clone(),
            keys.clone(),
        ))
    };
    let make_lora = || -> anyhow::Result<crate::studio_training::ResidentTraining> {
        let mut session = make_fresh()?;
        session.trainer_mut().enable_lora(2, 4)?;
        Ok(session)
    };
    let publish = |session: &mut crate::studio_training::ResidentTraining,
                   stage: &Path,
                   destination: &Path|
     -> anyhow::Result<()> {
        crate::studio_training::publish_checkpoint(
            session,
            stage,
            destination,
            || false,
            |session, stage| {
                let graph = session.trainer_mut().text()?;
                let cache_slot = graph.lora_base_fingerprint_cache_slot(&signature);
                let mut cache = cache_slot
                    .as_deref()
                    .and_then(crate::studio_training::cached_lora_base_fingerprint);
                graph.save_lora_training_checkpoint_cached(
                    stage,
                    hyper,
                    Some(&signature),
                    &mut cache,
                )?;
                crate::adapter_identity::write(stage, &base_identity)?;
                Ok(())
            },
            |stage| {
                fs::write(stage.join("studio.json"), br#"{"step":1}"#)?;
                Ok(())
            },
            |stage| {
                crate::studio_training::verify_staged_checkpoint(
                    stage,
                    &[
                        "adapter_model.safetensors",
                        "adapter_config.json",
                        "adapter_identity.json",
                        "studio.json",
                    ],
                )
            },
            |published| {
                Ok((
                    crate::studio_training::training_checkpoint_identity(published)?,
                    true,
                ))
            },
        )
        .map(|_| ())
    };

    // One real optimizer step on a LoRA-attached production ResidentTraining.
    let mut session = make_lora().unwrap();
    let mut batches = crate::studio_training::Batches::default();
    let row = batches
        .next(source, 0, 1, &mut |_| anyhow::bail!("explicit ids"))
        .unwrap();
    let step_loss = session.update(&row, hyper).unwrap();
    assert_eq!(session.step(), 1);

    // First publication commits cleanly and becomes the last valid durable
    // checkpoint.
    let valid = root.join("checkpoint-valid");
    let valid_stage = root.join("checkpoint-valid.partial");
    publish(&mut session, &valid_stage, &valid).unwrap();
    assert_eq!(session.publication_state(), PublicationState::Committed);
    let valid_identity = session
        .committed()
        .expect("valid publication committed")
        .content_identity
        .clone();
    crate::studio_training::ensure_committed_checkpoint(&valid).unwrap();

    // Second publication: marker removal fails after the in-memory commit.
    // The publication returns an error, no committed state survives, the
    // failed destination is undiscoverable and the previous checkpoint stays.
    let failed = root.join("checkpoint-failed");
    let failed_stage = root.join("checkpoint-failed.partial");
    crate::studio_training::publication_faults::set(Some(
        crate::studio_training::publication_faults::PublicationFault::MarkerRemoval,
    ));
    let error = publish(&mut session, &failed_stage, &failed)
        .expect_err("marker removal failure must fail publication");
    crate::studio_training::publication_faults::set(None);
    let text = format!("{error:#}");
    assert!(text.contains("Clearing checkpoint publication marker failed"), "{text}");
    assert_eq!(session.publication_state(), PublicationState::Failed);
    assert!(
        session.committed().is_none(),
        "failed publication left committed in-memory state"
    );
    assert!(!failed.exists(), "failed destination survived rollback");
    assert!(crate::studio_training::ensure_committed_checkpoint(&failed).is_err()
        || !failed.exists());
    assert!(crate::studio_training::training_checkpoint_identity(&failed).is_err());
    assert_eq!(
        crate::studio_training::training_checkpoint_identity(&valid).unwrap(),
        valid_identity
    );
    crate::studio_training::ensure_committed_checkpoint(&valid).unwrap();
    let stale = ContinuationRequest {
        checkpoint_identity: &valid_identity,
        state_key: &keys.state,
        step: 1,
    };
    assert!(!session.exact_continuation(&stale));

    // Control: an independent valid publication from an identical fresh
    // session, then continuation from the preserved valid checkpoint on each
    // side must match exactly.
    let control_dest = root.join("checkpoint-control");
    let control_stage = root.join("checkpoint-control.partial");
    let mut control_session = make_lora().unwrap();
    let mut control_batches = crate::studio_training::Batches::default();
    let control_row = control_batches
        .next(source, 0, 1, &mut |_| anyhow::bail!("explicit ids"))
        .unwrap();
    let control_loss = control_session.update(&control_row, hyper).unwrap();
    assert_eq!(control_loss.to_bits(), step_loss.to_bits());
    publish(&mut control_session, &control_stage, &control_dest).unwrap();

    let mut restored = make_fresh().unwrap();
    let mut hyper_restored = hyper;
    let mut reused = false;
    let mut no_fresh = |_reused: &mut bool| -> anyhow::Result<crate::studio_training::ResidentTraining> {
        anyhow::bail!("fresh graph must not be built for a fresh direct resume")
    };
    assert!(!crate::engine::resume_lora_direct(
        &mut restored,
        &valid,
        &signature,
        1,
        0.001,
        &mut hyper_restored,
        &mut reused,
        &mut no_fresh,
    )
    .unwrap());
    let mut control_restored = make_fresh().unwrap();
    let mut hyper_control = hyper;
    let mut reused_control = false;
    let mut no_fresh_control =
        |_reused: &mut bool| -> anyhow::Result<crate::studio_training::ResidentTraining> {
            anyhow::bail!("fresh graph must not be built for a fresh direct resume")
        };
    assert!(!crate::engine::resume_lora_direct(
        &mut control_restored,
        &control_dest,
        &signature,
        1,
        0.001,
        &mut hyper_control,
        &mut reused_control,
        &mut no_fresh_control,
    )
    .unwrap());
    let mut batches_a = crate::studio_training::Batches::default();
    let row_a = batches_a
        .next(source, 1, 1, &mut |_| anyhow::bail!("explicit ids"))
        .unwrap();
    let loss_a = restored.update(&row_a, hyper_restored).unwrap();
    let mut batches_b = crate::studio_training::Batches::default();
    let row_b = batches_b
        .next(source, 1, 1, &mut |_| anyhow::bail!("explicit ids"))
        .unwrap();
    let loss_b = control_restored.update(&row_b, hyper_control).unwrap();
    assert_eq!(loss_a.to_bits(), loss_b.to_bits());
    assert_eq!(restored.step(), control_restored.step());
    let payload_a = lxxix_lora_payload(&mut restored, &root.join("saved-a"), hyper_restored, &signature);
    let payload_b = lxxix_lora_payload(
        &mut control_restored,
        &root.join("saved-b"),
        hyper_control,
        &signature,
    );
    assert_eq!(payload_a, payload_b);
    println!(
        "LXXIX resident publication marker-removal failure: previous identity kept, continuation {} == {}",
        loss_a, loss_b
    );
    crate::studio_training::invalidate_training_session_with_reason(
        "lxxix resident publication test complete",
    );
    let _ = fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// Authentic-model workflow and real-artifact failure recovery (physical Vulkan).
// ---------------------------------------------------------------------------

/// SmolLM2-135M-Instruct through the production Studio worker: load, streamed
/// generation with cancellation, unload/reload, LoRA training with cancellation
/// and exact resume, adapter export, base restoration, adapter reload with
/// numerical participation, and cross-platform adapter import when present.
/// Then the compact Qwen4 full-checkpoint archive matrix and admission controls.
#[test]
#[ignore = "Requires local SmolLM2, the Qwen4 fixture and physical Vulkan. Set STUDIO_PRACTICAL_MODEL and LXIX_ROOT."]
fn lxxiii_desktop_authentic_workflow_and_failure_recovery() {
    let model_dir = PathBuf::from(std::env::var_os("STUDIO_PRACTICAL_MODEL").unwrap());
    let base = candidate();
    let fixture = base.join("fixtures").join("qwen4");
    let qwen_dataset = base.join("fixtures").join("qwen4.jsonl");
    let root = base.join(format!("lxxiii-desktop-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let mut receipt = serde_json::Map::new();
    receipt.insert("root".into(), serde_json::json!(root.display().to_string()));
    let worker = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    let discovered = lxix_job(&worker, Job::Discover, &s);
    s.device = discovered.devices[0].0;
    receipt.insert("device".into(), serde_json::json!(discovered.devices[0].1.clone()));

    // --- Authentic SmolLM2: library metadata, load, generation, streaming, cancel ---
    let import_started = Instant::now();
    let imported = lxix_job(&worker, Job::Import(model_dir.clone()), &s);
    let m = imported.model.clone().unwrap();
    receipt.insert("import_ms".into(), serde_json::json!(import_started.elapsed().as_secs_f64() * 1000.0));
    assert_eq!(m.architecture, "llama");
    assert_eq!(m.context, 8192);
    assert!(m.params > 100_000_000 && m.bytes > 200_000_000);
    assert_eq!(m.objective, "causal_lm");
    assert!(m.full_checkpoint && m.peft);
    assert!(!m.target.is_empty());
    let model = inspect(&model_dir).unwrap();
    s.context = 128;
    let loaded = worker_load(&worker, &s, 128, true);
    assert!(loaded.loaded, "{}", loaded.status);
    let cold_load_ms = loaded.stats.load_ms;
    let prompt = chat_rendered(&model, &[("user".into(), "What is the capital of France?".into())], true);
    let prompt_tokens = model.encode_with(&prompt, false).unwrap().len();

    // Streaming observation during a real generation.
    let mut gs = s.clone();
    gs.sampling.tokens = 16;
    assert!(worker.submit(Job::Generate { prompt: prompt.clone(), template: true }, &gs));
    let mut partial_updates = 0usize;
    let mut saw_partial_text = false;
    let started = Instant::now();
    let generated = loop {
        let v = worker.view();
        if v.phase == Phase::Running && v.stats.count > 0 && v.stats.count < 16 {
            partial_updates += 1;
            if !v.text.is_empty() {
                saw_partial_text = true;
            }
        }
        if !v.phase.busy() {
            break v;
        }
        assert!(started.elapsed().as_secs() < 240, "generation timeout: {}", v.status);
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(generated.phase, Phase::Completed, "{}", generated.status);
    assert!(partial_updates > 0 && saw_partial_text, "no streaming progress observed");
    assert_eq!(generated.stats.prompt, prompt_tokens);
    assert!(generated.stats.count >= 8 && generated.stats.count <= 16);
    assert!(generated.stats.first_ms > 0.0 && generated.stats.generation_ms >= generated.stats.first_ms);
    let base_tokens = generated.tokens.clone();
    receipt.insert("base_tokens".into(), serde_json::json!(base_tokens));
    receipt.insert("base_text".into(), serde_json::json!(generated.text));
    receipt.insert("streaming".into(), serde_json::json!({
        "partial_updates": partial_updates, "mid_text": saw_partial_text,
        "prompt_tokens": prompt_tokens, "generated_tokens": generated.stats.count,
        "first_token_ms": generated.stats.first_ms, "generation_ms": generated.stats.generation_ms,
    }));
    receipt.insert("cold_load_ms".into(), serde_json::json!(cold_load_ms));
    receipt.insert("cold_load_peak_bytes".into(), serde_json::json!(loaded.stats.peak));
    save_receipt(&base, "lxxiii_desktop_smol.json", &receipt);

    // Cancellation of an active generation, then a subsequent generation.
    let mut long = s.clone();
    long.sampling.tokens = 40;
    assert!(worker.submit(Job::Generate { prompt: prompt.clone(), template: true }, &long));
    let started = Instant::now();
    loop {
        let v = worker.view();
        if v.phase == Phase::Running && v.stats.count >= 1 {
            worker.cancel();
            break;
        }
        assert!(started.elapsed().as_secs() < 120, "no token before cancellation");
        assert!(
            v.phase.busy() || started.elapsed().as_secs() < 2,
            "generation ended before cancel: {:?} {}",
            v.phase,
            v.status
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let cancelled = worker_wait(&worker, 120);
    assert_eq!(cancelled.phase, Phase::Cancelled, "{}", cancelled.status);
    assert!(cancelled.stats.cancel_ms.is_some());
    assert!(cancelled.stats.count < 40);
    let again = worker_generate(&worker, &s, &prompt, 8, true);
    assert_eq!(again.phase, Phase::Completed, "{}", again.status);
    assert_eq!(again.tokens, base_tokens[..8], "generation after cancel changed greedy output");
    receipt.insert("generation_cancel".into(), serde_json::json!({
        "phase": format!("{:?}", cancelled.phase), "cancel_ms": cancelled.stats.cancel_ms,
        "tokens_before_stop": cancelled.stats.count, "subsequent_tokens": again.tokens,
    }));

    // Unload, counters, repeated load/unload and reload determinism.
    for cycle in 0..2 {
        assert!(worker.submit(Job::Unload, &s));
        let v = worker_wait(&worker, 60);
        assert_eq!(v.phase, Phase::Completed, "{}", v.status);
        assert!(!v.loaded);
        let (live, pool, free) = v.stats.teardown.expect("missing teardown counters");
        assert_eq!(live, pool + free, "unbalanced GPU release in cycle {cycle}");
    }
    let reloaded = worker_load(&worker, &s, 128, true);
    assert!(reloaded.loaded, "{}", reloaded.status);
    let replay = worker_generate(&worker, &s, &prompt, 8, true);
    assert_eq!(replay.tokens, base_tokens[..8], "reload changed greedy tokens");
    receipt.insert("warm_load_ms".into(), serde_json::json!(reloaded.stats.load_ms));
    assert!(worker.submit(Job::Unload, &s));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);

    // --- Authentic LoRA training: dataset, cancel at a safe boundary, resume ---
    let pairs = [("Say hello.", "Hello!"), ("Name a color.", "Blue.")];
    let mut jsonl = String::new();
    let mut longest = 0usize;
    for (user, assistant) in pairs {
        let rendered = chat_rendered(
            &model,
            &[("user".into(), user.into()), ("assistant".into(), assistant.into())],
            false,
        );
        let ids = model.encode_with(&rendered, false).unwrap();
        longest = longest.max(ids.len());
        jsonl.push_str(&serde_json::json!({"text": rendered}).to_string());
        jsonl.push('\n');
    }
    let dataset_path = root.join("lxxiii-instructions.jsonl");
    fs::write(&dataset_path, &jsonl).unwrap();
    let seq = longest - 1;
    let mut ts = s.clone();
    ts.dataset = dataset_path.clone();
    ts.recipe = Recipe {
        field: "text".into(), seq, source_seq: seq, batch: 1, rank: 4, alpha: 8, lr: 0.001,
        full: false, steps: 6, interval: 1,
    };
    ts.streamed = true; // streamed LoRA keeps device memory low
    ts.automatic = false;
    let validated = lxix_job(&worker, Job::Validate, &ts);
    let summary = validated.summary.clone().unwrap();
    assert_eq!((summary.valid, summary.invalid), (2, 0), "{:?}", summary.issues);

    // Cancellation during dataset indexing: safe boundary, no index file left.
    let index_dir = root.join("index");
    fs::create_dir_all(&index_dir).unwrap();
    let checks = std::cell::Cell::new(0);
    let index_cancel = dataset(&dataset_path, &model, &ts.recipe, || {
        checks.set(checks.get() + 1);
        if checks.get() >= 2 {
            return Err(crate::studio_training::user_cancellation());
        }
        Ok(())
    });
    assert!(index_cancel.is_err(), "dataset indexing cancellation was not honored");
    let left: Vec<_> = fs::read_dir(&index_dir).unwrap().collect();
    assert!(left.is_empty(), "dataset index left behind after cancellation: {left:?}");

    // Cancellation during training publishes only complete checkpoints.
    assert!(worker.submit(Job::Train(None), &ts));
    let started = Instant::now();
    loop {
        let v = worker.view();
        if matches!(v.phase, Phase::Failed | Phase::Completed | Phase::Cancelled) {
            break;
        }
        if v.stats.done >= 1 && v.stats.total == 6 {
            worker.cancel();
        }
        assert!(started.elapsed().as_secs() < 600, "training cancel timeout: {}", v.status);
        std::thread::sleep(Duration::from_millis(2));
    }
    let stopped = worker_wait(&worker, 120);
    assert!(
        matches!(stopped.phase, Phase::Cancelled | Phase::Completed),
        "unexpected phase after training cancel: {:?} {}",
        stopped.phase, stopped.status
    );
    assert!(!stopped.checkpoints.is_empty(), "cancelled training published no checkpoint");
    let checkpoints = ts.checkpoints(&root);
    for entry in fs::read_dir(&checkpoints).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".partial-"), "incomplete staging left behind: {name}");
    }
    let (first_ckpt, first_record, _) = stopped
        .checkpoints
        .iter()
        .find(|(_, r, _)| r.step == 1)
        .cloned()
        .expect("step 1 checkpoint was not published");
    assert_eq!(first_record.objective, "causal_lm");
    receipt.insert("train_cancel".into(), serde_json::json!({
        "phase": format!("{:?}", stopped.phase), "step": first_record.step,
        "status": stopped.status, "tokens_per_step_ms": stopped.stats.step_ms,
        "elapsed_ms": stopped.stats.elapsed_ms,
    }));

    // Exact LoRA resume after cancellation for one more step.
    let mut resume = ts.clone();
    resume.recipe.steps = 1;
    let resumed = lxix_job(&worker, Job::Train(Some(first_ckpt.clone())), &resume);
    assert_eq!(resumed.stats.step, first_record.step + 1);
    assert!(resumed.stats.loss.back().is_some_and(|l| l.is_finite()));
    let latest = resumed
        .checkpoints
        .iter()
        .find(|(_, r, _)| r.step == resumed.stats.step)
        .map(|(p, _, _)| p.clone())
        .expect("resumed checkpoint missing");
    receipt.insert("train_resume".into(), serde_json::json!({
        "step": resumed.stats.step, "loss": resumed.stats.loss.back(),
        "step_ms": resumed.stats.step_ms, "elapsed_ms": resumed.stats.elapsed_ms,
    }));
    save_receipt(&base, "lxxiii_desktop_smol.json", &receipt);

    // Export adapter folder and portable adapter ZIP (no optimizer state).
    let exported = lxix_job(&worker, Job::Export(latest.clone(), root.clone()), &s);
    assert!(exported.status.contains("portable identity"));
    let adapter_dir = fs::read_dir(&root)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| name(p).starts_with("adapter-") && p.is_dir())
        .expect("exported adapter folder missing");
    assert!(adapter_dir.join("adapter_identity.json").is_file());
    assert!(!adapter_dir.join("hierarchos_adapter_optimizer.safetensors").exists());
    let export_dir = root.join("adapter-export");
    fs::create_dir_all(&export_dir).unwrap();
    lxix_job(&worker, Job::Portable(adapter_dir.clone(), export_dir.clone(), true), &s);
    let adapter_zip = fs::read_dir(&export_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "zip"))
        .expect("adapter ZIP missing");
    let verified = crate::portable::unpack(&adapter_zip, true, || Ok(())).unwrap();
    let identity = m.base_identity(|| Ok(())).unwrap();
    crate::adapter_identity::verify(&verified.0, &identity).unwrap();
    crate::adapter_identity::verify(&adapter_dir, &identity).unwrap();
    receipt.insert("adapter_export".into(), serde_json::json!({
        "folder": adapter_dir.display().to_string(), "zip": adapter_zip.display().to_string(),
        "zip_bytes": fs::metadata(&adapter_zip).unwrap().len(),
    }));

    // Adapter participation with real logits, unload, base restoration, reload.
    let device = hierarchos_vulkan::VulkanDevice::new_with_index(s.device).unwrap();
    let ids = [1u32, 2, 3, 4];
    let mask = [1.0f32; 4];
    let mut base_graph = hierarchos_vulkan::VulkanTransformer::from_hf_package_with_streamed_parameters(
        device.clone(), &model_dir, model.config.clone(), 1, ids.len(),
    ).unwrap();
    let base_logits = base_graph.forward_logits(&ids, &mask).unwrap();
    drop(base_graph);
    let mut adapted_graph = hierarchos_vulkan::VulkanTransformer::from_hf_package_with_streamed_parameters(
        device.clone(), &model_dir, model.config.clone(), 1, ids.len(),
    ).unwrap();
    let tensors = adapted_graph.load_lora_adapter(&adapter_dir).unwrap();
    assert!(tensors > 0, "no adapter tensors attached");
    let adapted_logits = adapted_graph.forward_logits(&ids, &mask).unwrap();
    let changed = base_logits.iter().zip(&adapted_logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(changed > 0, "adapter did not change real logits");
    adapted_graph.disable_adapter().unwrap();
    assert_eq!(adapted_graph.forward_logits(&ids, &mask).unwrap(), base_logits, "unloading did not restore base logits");
    drop(adapted_graph);
    drop(device);
    receipt.insert("adapter_logits".into(), serde_json::json!({
        "tensors": tensors, "changed_logits": changed, "restored_base_logits": true,
    }));

    // Production worker adapter attach, generation, unload and base restoration.
    let mut with_adapter = s.clone();
    with_adapter.adapter = adapter_zip.clone();
    let attached = worker_load(&worker, &with_adapter, 128, true);
    assert!(attached.loaded, "{}", attached.status);
    assert!(attached.status.contains("adapter loaded"), "{}", attached.status);
    let adapted_view = worker_generate(&worker, &with_adapter, &prompt, 8, true);
    assert_eq!(adapted_view.phase, Phase::Completed, "{}", adapted_view.status);
    assert!(worker.submit(Job::Unload, &with_adapter));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let base_after = worker_load(&worker, &s, 128, true);
    assert!(base_after.loaded && !base_after.status.contains("adapter"), "{}", base_after.status);
    let restored = worker_generate(&worker, &s, &prompt, 8, true);
    assert_eq!(restored.tokens, base_tokens[..8], "base output not restored after adapter unload");
    // A load request while a model is resident is rejected; unload first.
    assert!(worker.submit(Job::Unload, &s));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let reloaded_adapter = worker_load(&worker, &with_adapter, 128, true);
    assert!(
        reloaded_adapter.loaded && reloaded_adapter.status.contains("adapter loaded"),
        "{}",
        reloaded_adapter.status
    );
    let adapted_again = worker_generate(&worker, &with_adapter, &prompt, 8, true);
    assert_eq!(adapted_again.tokens, adapted_view.tokens, "adapter reload changed greedy output");
    receipt.insert("adapter_worker".into(), serde_json::json!({
        "base_inference_restored": true,
        "adapter_reload_tokens": adapted_again.tokens,
        "adapted_tokens": adapted_view.tokens,
    }));
    save_receipt(&base, "lxxiii_desktop_smol.json", &receipt);
    assert!(worker.submit(Job::Unload, &with_adapter));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);

    // Controlled model allocation failure: tiny budget is rejected before
    // allocation; the same worker then loads and runs normally.
    let mut tiny = s.clone();
    tiny.limit = 1;
    assert!(worker.submit(Job::Load, &tiny));
    let rejected = worker_wait(&worker, 60);
    assert_eq!(rejected.phase, Phase::Failed);
    assert!(rejected.status.contains("exceeds") && rejected.status.contains("available"), "{}", rejected.status);
    assert!(!rejected.loaded);
    let recovered = worker_load(&worker, &s, 128, true);
    assert!(recovered.loaded, "load after allocation rejection failed: {}", recovered.status);
    assert!(worker.submit(Job::Unload, &s));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);

    // Cross-platform adapter from Android: verified and attached when staged.
    let phone_zip = base.join("phone-smol.zip");
    if phone_zip.is_file() {
        let scratch = crate::portable::unpack(&phone_zip, true, || Ok(())).unwrap();
        crate::adapter_identity::verify(&scratch.0, &identity).unwrap();
        let mut cross = s.clone();
        cross.adapter = phone_zip.clone();
        let loaded = worker_load(&worker, &cross, 128, true);
        assert!(loaded.loaded && loaded.status.contains("adapter loaded"), "{}", loaded.status);
        assert!(worker.submit(Job::Unload, &cross));
        let v = worker_wait(&worker, 60);
        assert_eq!(v.phase, Phase::Completed, "{}", v.status);
        receipt.insert("phone_adapter".into(), serde_json::json!({
            "zip": phone_zip.display().to_string(), "verified_base_identity": true, "attached": true,
        }));
    }
    // Functionally complete authentic SmolLM2 receipt (debug harness timings
    // are functional evidence, not the release performance baseline).
    save_receipt(&base, "lxxiii_desktop_smol.json", &receipt);
    eprintln!("LXXIII SmolLM2 receipt {}", base.join("lxxiii_desktop_smol.json").display());
}

/// Compact Qwen4 full-checkpoint archive failure matrix and restart recovery
/// through the production Studio worker (fast; no large model needed).
#[test]
#[ignore = "Requires the compact Qwen4 fixture, the transferred SmolLM2 adapter ZIP and physical Vulkan. Set LXIX_ROOT."]
fn lxxiii_desktop_qwen4_archive_recovery() {
    let base = candidate();
    let fixture = base.join("fixtures").join("qwen4");
    let qwen_dataset = base.join("fixtures").join("qwen4.jsonl");
    let root = base.join(format!("lxxiii-desktop-qwen4-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let mut receipt = serde_json::Map::new();
    receipt.insert("root".into(), serde_json::json!(root.display().to_string()));
    let worker = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    s.device = lxix_job(&worker, Job::Discover, &s).devices[0].0;
    receipt.insert("device".into(), serde_json::json!(s.device));

    // --- Qwen4 full-checkpoint archive: real ZIP failure injections ---
    let imported = lxix_job(&worker, Job::Import(fixture.clone()), &s);
    assert_eq!(imported.model.clone().unwrap().architecture, "qwen4_exp_text");
    let mut qs = s.clone();
    qs.context = 8;
    qs.dataset = qwen_dataset.clone();
    qs.recipe = Recipe {
        seq: 4, source_seq: 3, steps: 1, interval: 1, full: true, lr: 0.001, rank: 2, alpha: 4,
        field: "input_ids".into(), ..Default::default()
    };
    lxix_job(&worker, Job::Validate, &qs);
    let train_started = Instant::now();
    let trained = lxix_job(&worker, Job::Train(None), &qs);
    let train_ms = train_started.elapsed().as_secs_f64() * 1000.0;
    let checkpoint = trained.checkpoints[0].0.clone();
    let archives = root.join("archives");
    fs::create_dir_all(&archives).unwrap();
    let good_zip = {
        let export_started = Instant::now();
        lxix_job(&worker, Job::Portable(checkpoint.clone(), archives.clone(), false), &qs);
        receipt.insert("archive_export_ms".into(), serde_json::json!(export_started.elapsed().as_secs_f64() * 1000.0));
        fs::read_dir(&archives)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "zip"))
            .unwrap()
    };
    receipt.insert("qwen4_train_step_ms".into(), serde_json::json!(train_ms));
    let manifest = hierarchos_vulkan::read_full_training_manifest(&checkpoint).unwrap();
    let members = hierarchos_vulkan::full_training_checkpoint_archive_members(&manifest).unwrap();
    let shard_name = members.iter().find(|m| m.name.starts_with("model-")).unwrap().name.clone();
    let ple_name = manifest.qwen4_sparse_ple.as_ref().map(|p| p.layers[0].file.clone()).unwrap();

    // Missing checkpoint member.
    let missing = archives.join("missing-member.zip");
    rewrite_zip(&good_zip, &missing, &[ple_name.as_str()], None, None);
    let missing_text = format!("{:#}", crate::portable::unpack(&missing, false, || Ok(())).unwrap_err());
    assert!(missing_text.contains("missing required member") || missing_text.contains("undeclared"), "{missing_text}");
    // Tampered payload digest: same size, one flipped byte.
    let tampered = archives.join("tampered-digest.zip");
    rewrite_zip(&good_zip, &tampered, &[], Some((&shard_name, 64)), None);
    let tampered_text = format!("{:#}", crate::portable::unpack(&tampered, false, || Ok(())).unwrap_err());
    assert!(tampered_text.contains("SHA-256 integrity verification") || tampered_text.contains("failed SHA-256"), "{tampered_text}");
    // Unexpected member.
    let unexpected = archives.join("unexpected-member.zip");
    {
        let mut archive = zip::ZipArchive::new(fs::File::open(&good_zip).unwrap()).unwrap();
        let file = fs::File::create(&unexpected).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index).unwrap();
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut entry, &mut bytes).unwrap();
            writer.start_file(entry.name().to_owned(), zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored)).unwrap();
            std::io::Write::write_all(&mut writer, &bytes).unwrap();
        }
        writer.start_file("extra.bin", zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored)).unwrap();
        std::io::Write::write_all(&mut writer, b"x").unwrap();
        writer.finish().unwrap();
    }
    let unexpected_text = format!("{:#}", crate::portable::unpack(&unexpected, false, || Ok(())).unwrap_err());
    assert!(unexpected_text.contains("undeclared checkpoint archive member"), "{unexpected_text}");
    let corrupt_manifest = archives.join("corrupt-manifest.zip");
    rewrite_zip(&good_zip, &corrupt_manifest, &[], None, Some(b"{"));
    let corrupt_text = format!("{:#}", crate::portable::unpack(&corrupt_manifest, false, || Ok(())).unwrap_err());
    assert!(corrupt_text.contains("decoding full-training checkpoint manifest"), "{corrupt_text}");

    // Wrong base-model identity: a genuine Android-exported SmolLM2 adapter
    // must fail verification against the Qwen4 model.
    let smol_adapter_zip = base.join("phone-smol.zip");
    assert!(smol_adapter_zip.is_file(), "phone-smol.zip adapter required for base-identity control");
    let foreign = crate::portable::unpack(&smol_adapter_zip, true, || Ok(())).unwrap();
    let qwen_model = inspect(&fixture).unwrap();
    let qwen_identity = qwen_model.meta.base_identity(|| Ok(())).unwrap();
    let wrong = crate::adapter_identity::verify(&foreign.0, &qwen_identity).unwrap_err();
    assert!(format!("{wrong:#}").contains("different base model"), "{wrong:#}");

    // Incorrect dataset identity: resume the exported full checkpoint with
    // changed data. The backend dataset/digest/cursor contract rejects it.
    let changed_dataset = root.join("changed-qwen4.jsonl");
    fs::write(&changed_dataset, "{\"input_ids\":[9,8,7,6,5]}\n").unwrap();
    let mut wrong_data = qs.clone();
    wrong_data.dataset = changed_dataset;
    wrong_data.recipe.steps = 1;
    assert!(worker.submit(Job::Train(Some(good_zip.clone())), &wrong_data));
    let mismatch = worker_wait(&worker, 120);
    assert_eq!(mismatch.phase, Phase::Failed);
    assert!(
        mismatch.status.contains("Resume requires the original model, data")
            || mismatch.status.contains("Dataset digest, field, sample order or cursor differs"),
        "{}",
        mismatch.status
    );
    let mismatch_status = mismatch.status.clone();

    // Restart after successful checkpoint publication: a fresh worker lists
    // the published checkpoint and resumes the imported ZIP to step 2.
    drop(worker);
    let restarted = Worker::start(root.clone()).unwrap();
    let mut rs = qs.clone();
    rs.device = lxix_job(&restarted, Job::Discover, &rs).devices[0].0;
    let reimported = lxix_job(&restarted, Job::Import(fixture.clone()), &rs);
    assert_eq!(reimported.model.unwrap().architecture, "qwen4_exp_text");
    let listed = lxix_job(&restarted, Job::Validate, &rs);
    assert!(listed.checkpoints.iter().any(|(p, r, _)| p == &checkpoint && r.step == 1));
    let resumed = lxix_job(&restarted, Job::Train(Some(good_zip.clone())), &rs);
    assert_eq!(resumed.stats.step, 2);
    let manifest2 = hierarchos_vulkan::read_full_training_manifest(&resumed.checkpoints[0].0).unwrap();
    assert_eq!(manifest2.optimizer_step, 2);
    receipt.insert("archive_failure_matrix".into(), serde_json::json!({
        "missing_member_rejected": true,
        "tampered_digest_rejected": true,
        "unexpected_member_rejected": true,
        "corrupt_manifest_rejected": true,
        "wrong_base_identity_rejected": true,
        "dataset_identity_mismatch_rejected": true,
        "restart_listed_checkpoint": true,
        "resumed_after_restart_step": manifest2.optimizer_step,
        "missing_member_error": missing_text,
        "tampered_digest_error": tampered_text,
        "unexpected_member_error": unexpected_text,
        "corrupt_manifest_error": corrupt_text,
        "wrong_base_identity_error": format!("{wrong:#}"),
        "dataset_identity_mismatch_error": mismatch_status,
    }));
    drop(restarted);
    save_receipt(&base, "lxxiii_desktop_qwen4_archive.json", &receipt);
    eprintln!("LXXIII Qwen4 archive receipt {}", base.join("lxxiii_desktop_qwen4_archive.json").display());
}
/// Split a single-file SafeTensors package into two shards plus an index.
/// Used to verify sharded acquisition/import/load without a large download.
fn shard_model_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ] {
        let p = src.join(name);
        if p.is_file() {
            fs::copy(&p, dst.join(name)).unwrap();
        }
    }
    let bytes = fs::read(src.join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let metadata = header.get("__metadata__").cloned();
    let data = &bytes[8 + n..];
    let mut tensors: Vec<(String, serde_json::Value)> = header
        .iter()
        .filter(|(k, _)| k.as_str() != "__metadata__")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(tensors.len() >= 4);
    let mid = tensors.len() / 2;
    let mut weight_map = serde_json::Map::new();
    for (idx, part) in [&tensors[..mid], &tensors[mid..]].iter().enumerate() {
        let name = format!("model-{:05}-of-00002.safetensors", idx + 1);
        let mut shard_header = serde_json::Map::new();
        if let Some(m) = &metadata {
            shard_header.insert("__metadata__".into(), m.clone());
        }
        let mut shard_data = Vec::new();
        for (tensor, t) in part.iter() {
            let s = t["data_offsets"][0].as_u64().unwrap() as usize;
            let e = t["data_offsets"][1].as_u64().unwrap() as usize;
            let mut nt = t.clone();
            let start = shard_data.len();
            shard_data.extend_from_slice(&data[s..e]);
            nt["data_offsets"] = serde_json::json!([start, shard_data.len()]);
            shard_header.insert(tensor.clone(), nt);
            weight_map.insert(tensor.clone(), serde_json::Value::String(name.clone()));
        }
        let mut hb = serde_json::to_vec(&serde_json::Value::Object(shard_header)).unwrap();
        while hb.len() % 8 != 0 {
            hb.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&shard_data);
        fs::write(dst.join(&name), out).unwrap();
    }
    fs::remove_file(dst.join("model.safetensors")).ok();
    fs::write(
        dst.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "metadata": {"total_size": data.len()},
            "weight_map": weight_map,
        }))
        .unwrap(),
    )
    .unwrap();
}

/// LXXIV integrated Hugging Face acquisition through the production Studio
/// worker: real remote repository check, streamed download, verification,
/// import, load, generation, cache reuse, sharded package import/load, and an
/// unsupported-repository rejection. Needs network access and physical Vulkan.
#[test]
#[ignore = "Requires network access to huggingface.co and physical Vulkan. Set LXIX_ROOT."]
fn lxxiv_desktop_hf_remote_acquire_and_generate() {
    let repo = std::env::var("STUDIO_LXXIV_HF_REPO")
        .unwrap_or_else(|_| "hf-internal-testing/tiny-random-LlamaForCausalLM".to_owned());
    let base = candidate();
    let root = base.join(format!("lxxiv-desktop-hf-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let mut receipt = serde_json::Map::new();
    receipt.insert("root".into(), serde_json::json!(root.display().to_string()));
    receipt.insert("repository".into(), serde_json::json!(repo));
    let worker = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    let discovered = lxix_job(&worker, Job::Discover, &s);
    s.device = discovered.devices[0].0;
    receipt.insert("device".into(), serde_json::json!(discovered.devices[0].1.clone()));

    // Repository check through the production job.
    let planned = lxix_job(
        &worker,
        Job::HfPlan {
            repo: repo.clone(),
            revision: "main".into(),
        },
        &s,
    );
    assert!(planned.hf.checked && planned.hf.compatible, "{}", planned.status);
    assert!(!planned.hf.failed);
    let resolved = planned.hf.resolved_revision.clone().unwrap();
    assert_eq!(resolved.len(), 40);
    assert!(resolved.bytes().all(|b| b.is_ascii_hexdigit()));
    receipt.insert(
        "check".into(),
        serde_json::json!({
            "status": planned.status, "resolved_revision": resolved,
            "architecture": planned.hf.architecture,
            "compatibility": planned.hf.compatibility,
            "objectives": planned.hf.objectives,
            "full_training": planned.hf.full_training, "lora": planned.hf.lora,
            "files_total": planned.hf.files_total,
            "total_bytes": planned.hf.total_bytes, "sharded": planned.hf.sharded,
            "warnings": planned.hf.warnings,
        }),
    );

    // Unsupported repository: real Hugging Face rejection with an actionable error.
    assert!(worker.submit(
        Job::HfPlan {
            repo: "roneneldan/TinyStories-1M".into(),
            revision: "main".into(),
        },
        &s
    ));
    let unsupported = worker_wait(&worker, 120);
    assert_eq!(unsupported.phase, Phase::Failed, "{}", unsupported.status);
    assert!(
        unsupported.status.contains("Unsupported model architecture or configuration")
            || unsupported.status.contains("no supported SafeTensors weights"),
        "{}",
        unsupported.status
    );
    receipt.insert(
        "unsupported_repo".into(),
        serde_json::json!({
            "phase": format!("{:?}", unsupported.phase), "error": unsupported.status,
        }),
    );

    // Real remote acquisition into Studio's cache, then import.
    let acquired = lxix_job(
        &worker,
        Job::HfAcquire {
            repo: repo.clone(),
            revision: "main".into(),
        },
        &s,
    );
    assert!(acquired.hf.imported && acquired.hf.compatible, "{}", acquired.status);
    assert!(!acquired.hf.cached, "first acquisition must download");
    let m = acquired.model.clone().unwrap();
    let cache_dir = acquired.hf.directory.clone().unwrap();
    assert!(cache_dir.join("hierarchos_hf_manifest.json").is_file());
    let manifest: serde_json::Value = serde_json::from_slice(
        &fs::read(cache_dir.join("hierarchos_hf_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["repository"], repo.as_str());
    assert_eq!(manifest["resolved_revision"], resolved.as_str());
    assert_eq!(m.source_repo.as_deref(), Some(repo.as_str()));
    assert_eq!(m.source_revision.as_deref(), Some(resolved.as_str()));
    assert!(
        !cache_dir.join("README.md").exists(),
        "unrelated repository files are not downloaded"
    );
    receipt.insert(
        "acquire".into(),
        serde_json::json!({
            "status": acquired.status, "elapsed_ms": acquired.hf.elapsed_ms,
            "total_bytes": acquired.hf.total_bytes, "files_total": acquired.hf.files_total,
            "cache_dir": cache_dir.display().to_string(), "manifest": manifest,
            "imported": {
                "architecture": m.architecture, "params": m.params, "bytes": m.bytes,
                "vocab": m.vocab, "context": m.context, "objective": m.objective,
                "full_checkpoint": m.full_checkpoint, "peft": m.peft,
                "signature": m.signature, "sharded": m.sharded,
            },
        }),
    );

    // Real inference through the production worker with the acquired model.
    s.context = 16.min(m.context);
    s.streamed = false;
    s.automatic = false;
    let loaded = worker_load(&worker, &s, s.context, false);
    assert!(loaded.loaded, "{}", loaded.status);
    let generated = worker_generate(&worker, &s, "Hello", 8, false);
    assert_eq!(generated.phase, Phase::Completed, "{}", generated.status);
    assert!(
        generated.stats.count >= 1 && generated.stats.count <= 8,
        "{}",
        generated.status
    );
    assert!(generated.stats.first_ms > 0.0);
    receipt.insert(
        "inference".into(),
        serde_json::json!({
            "status": loaded.status, "load_ms": loaded.stats.load_ms,
            "prompt_tokens": generated.stats.prompt,
            "generated_tokens": generated.stats.count,
            "first_token_ms": generated.stats.first_ms,
            "generation_ms": generated.stats.generation_ms,
            "text": generated.text, "tokens": generated.tokens,
        }),
    );
    let unloaded = lxix_job(&worker, Job::Unload, &s);
    assert!(!unloaded.loaded);

    // Cache reuse: second acquisition verifies the cached copy without download.
    let cached = lxix_job(
        &worker,
        Job::HfAcquire {
            repo: repo.clone(),
            revision: "main".into(),
        },
        &s,
    );
    assert!(cached.hf.cached, "{}", cached.status);
    assert_eq!(cached.hf.directory.as_deref(), Some(cache_dir.as_path()));
    receipt.insert(
        "cache_reuse".into(),
        serde_json::json!({
            "status": cached.status, "cached": cached.hf.cached,
            "elapsed_ms": cached.hf.elapsed_ms,
        }),
    );

    // Sharded SafeTensors package (split from the acquired weights): import,
    // base identity, load and generation.
    let sharded_dir = root.join("sharded-model");
    shard_model_dir(&cache_dir, &sharded_dir);
    let imported = lxix_job(&worker, Job::Import(sharded_dir.clone()), &s);
    let sm = imported.model.clone().unwrap();
    assert!(sm.sharded);
    let smodel = inspect(&sharded_dir).unwrap();
    let identity = smodel.meta.base_identity(|| Ok(())).unwrap();
    let single_model = inspect(&cache_dir).unwrap();
    let single_identity = single_model.meta.base_identity(|| Ok(())).unwrap();
    assert_ne!(
        identity.weights, single_identity.weights,
        "sharded identity must differ from single-file identity"
    );
    assert!(smodel
        .meta
        .training_signature(|| Ok(()))
        .unwrap()
        .starts_with("sha256:"));
    let sharded_loaded = worker_load(&worker, &s, s.context, false);
    assert!(
        sharded_loaded.loaded,
        "sharded load failed: {}",
        sharded_loaded.status
    );
    let sharded_generated = worker_generate(&worker, &s, "Hello", 8, false);
    assert_eq!(
        sharded_generated.phase,
        Phase::Completed,
        "{}",
        sharded_generated.status
    );
    assert!(sharded_generated.stats.count >= 1);
    receipt.insert(
        "sharded".into(),
        serde_json::json!({
            "import_status": imported.status,
            "weights_identity": identity.weights,
            "single_identity": single_identity.weights,
            "load_status": sharded_loaded.status,
            "load_ms": sharded_loaded.stats.load_ms,
            "generated_tokens": sharded_generated.stats.count,
            "first_token_ms": sharded_generated.stats.first_ms,
            "text": sharded_generated.text,
        }),
    );
    let _ = lxix_job(&worker, Job::Unload, &s);
    drop(worker);
    save_receipt(&base, "lxxiv_desktop_hf.json", &receipt);
    eprintln!(
        "LXXIV HF receipt {}",
        base.join("lxxiv_desktop_hf.json").display()
    );
}

/// LXXIV Android-to-Desktop authentic adapter portability: the ZIP exported
/// by Android Studio from on-device SmolLM2 LoRA training is verified against
/// the local SmolLM2 base identity, attached by the production worker, checked
/// for numerical participation, and unloaded with base restoration.
#[test]
#[ignore = "Requires local SmolLM2, the retained Android adapter ZIP and physical Vulkan. Set LXIX_ROOT."]
fn lxxiv_android_adapter_portability_desktop() {
    let model_dir = PathBuf::from(
        std::env::var_os("STUDIO_PRACTICAL_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("models/SmolLM2-135M-Instruct")),
    );
    let base = candidate();
    let phone_zip = base.join("lxxiv-phone-smol.zip");
    assert!(phone_zip.is_file(), "missing Android adapter ZIP {}", phone_zip.display());
    let root = base.join(format!("lxxiv-adapter-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let mut receipt = serde_json::Map::new();
    receipt.insert("zip".into(), serde_json::json!({
        "path": phone_zip.display().to_string(), "bytes": fs::metadata(&phone_zip).unwrap().len()
    }));
    let worker = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    let discovered = lxix_job(&worker, Job::Discover, &s);
    s.device = discovered.devices[0].0;
    receipt.insert("device".into(), serde_json::json!(discovered.devices[0].1.clone()));
    let imported = lxix_job(&worker, Job::Import(model_dir.clone()), &s);
    let m = imported.model.clone().unwrap();
    let model = inspect(&model_dir).unwrap();
    s.context = 128;
    let identity = m.base_identity(|| Ok(())).unwrap();

    // Portable archive metadata, base identity and serialized adapter state.
    let unpacked = crate::portable::unpack(&phone_zip, true, || Ok(())).unwrap();
    crate::adapter_identity::verify(&unpacked.0, &identity).unwrap();
    let adapter_config: serde_json::Value =
        serde_json::from_slice(&fs::read(unpacked.0.join("adapter_config.json")).unwrap()).unwrap();
    receipt.insert("adapter_metadata".into(), serde_json::json!({
        "base_identity_verified": true,
        "members": fs::read_dir(&unpacked.0).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "adapter_config": adapter_config,
    }));

    // Numerical participation with real logits and exact base restoration.
    let device = hierarchos_vulkan::VulkanDevice::new_with_index(s.device).unwrap();
    let ids = [1u32, 2, 3, 4];
    let mask = [1.0f32; 4];
    let mut base_graph = hierarchos_vulkan::VulkanTransformer::from_hf_package_with_streamed_parameters(
        device.clone(), &model_dir, model.config.clone(), 1, ids.len(),
    ).unwrap();
    let base_logits = base_graph.forward_logits(&ids, &mask).unwrap();
    drop(base_graph);
    let mut adapted_graph = hierarchos_vulkan::VulkanTransformer::from_hf_package_with_streamed_parameters(
        device.clone(), &model_dir, model.config.clone(), 1, ids.len(),
    ).unwrap();
    let tensors = adapted_graph.load_lora_adapter(&unpacked.0).unwrap();
    assert!(tensors > 0, "no adapter tensors attached");
    let adapted_logits = adapted_graph.forward_logits(&ids, &mask).unwrap();
    let changed = base_logits.iter().zip(&adapted_logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(changed > 0, "Android adapter did not change Desktop SmolLM2 logits");
    adapted_graph.disable_adapter().unwrap();
    assert_eq!(adapted_graph.forward_logits(&ids, &mask).unwrap(), base_logits, "unloading did not restore base logits");
    drop(adapted_graph);
    drop(device);
    receipt.insert("adapter_logits".into(), serde_json::json!({
        "tensors": tensors, "changed_logits": changed, "restored_base_logits": true,
    }));

    // Production worker: base generation, adapter attach, adapted generation,
    // unload and base restoration.
    let prompt = chat_rendered(&model, &[("user".into(), "What is the capital of France?".into())], true);
    let loaded = worker_load(&worker, &s, 128, true);
    assert!(loaded.loaded && !loaded.status.contains("adapter"), "{}", loaded.status);
    let base_tokens = worker_generate(&worker, &s, &prompt, 8, true).tokens;
    assert!(worker.submit(Job::Unload, &s));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let mut with_adapter = s.clone();
    with_adapter.adapter = phone_zip.clone();
    let attached = worker_load(&worker, &with_adapter, 128, true);
    assert!(attached.loaded && attached.status.contains("adapter loaded"), "{}", attached.status);
    let adapted = worker_generate(&worker, &with_adapter, &prompt, 8, true);
    assert_eq!(adapted.phase, Phase::Completed, "{}", adapted.status);
    assert!(worker.submit(Job::Unload, &with_adapter));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let base_after = worker_load(&worker, &s, 128, true);
    assert!(base_after.loaded && !base_after.status.contains("adapter"), "{}", base_after.status);
    let restored = worker_generate(&worker, &s, &prompt, 8, true);
    assert_eq!(restored.tokens, base_tokens, "base output was not restored after adapter unload");
    assert!(worker.submit(Job::Unload, &s));
    let v = worker_wait(&worker, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    receipt.insert("worker".into(), serde_json::json!({
        "base_tokens": base_tokens, "adapted_tokens": adapted.tokens,
        "adapted_text": adapted.text, "base_restored": true,
        "loaded_from": unpacked.0.display().to_string(),
    }));
    save_receipt(&base, "lxxiv_desktop_android_adapter.json", &receipt);
    eprintln!("LXXIV adapter receipt {}", base.join("lxxiv_desktop_android_adapter.json").display());
}
