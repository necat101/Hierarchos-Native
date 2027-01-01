//! Studio jobs always use the verified private package. Qualification jobs
//! keep their own capture controls and cannot open this route.
use super::*;
use crate::studio_training::{self, Batches, Contract, Trainer};

struct Inline(PathBuf);
impl Drop for Inline {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(super) fn train(
    q: &Value,
    device: &VulkanDevice,
    work: &Path,
    meta: &Value,
    tok: &Tokenizer,
    guard: Option<&PrivatePackageGuard>,
) -> Result<Value> {
    let mut phase =
        Some(hierarchos_vulkan::profile::PhaseGuard::enter("job_prepare"));
    let files = work
        .parent()
        .and_then(Path::parent)
        .context("Missing private files directory")?;
    let datasets = files.join("datasets");
    let checkpoints = files.join("checkpoints");
    let dest = fresh(q)?;
    ensure!(
        dest.parent() == Some(&checkpoints),
        "Invalid private checkpoint path"
    );
    let (config, caps) = {
        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("prepare.config");
        let config = Config::from_hf_config(work.join("config.json"))?;
        let raw: Value = serde_json::from_slice(&fs::read(work.join("config.json"))?)?;
        let caps =
            hierarchos_vulkan::training_capability::package_training_capability(&config, &raw);
        (config, caps)
    };
    let seq = bounded(q, "sequence", config.max_position_embeddings)?;
    let batch = bounded(q, "batch", 8)?;
    let source = if q["sourceSequence"].is_null() {
        seq
    } else {
        bounded(q, "sourceSequence", config.max_position_embeddings)?
    };
    let steps = bounded(q, "steps", 100000)?;
    let hyper = optimizer(q)?;
    let lora = q["op"] == "lora";
    let rank = if lora {
        ensure!(caps.peft_training(), "LoRA unavailable for this package");
        bounded(q, "rank", 64)?
    } else {
        0
    };
    let inline;
    let mut field = q["datasetField"]
        .as_str()
        .unwrap_or("text")
        .trim()
        .to_owned();
    let path = if let Some(path) = q["dataset"].as_str() {
        let path = Path::new(path);
        ensure!(
            path.is_absolute()
                && path.parent() == Some(&datasets)
                && path.symlink_metadata()?.is_file(),
            "Dataset must be a regular private staged file"
        );
        path
    } else {
        // Stage only the bounded input field. The shared reader hashes every
        // row, including rows outside the first optimizer batch.
        let raw = if let Some(raw) = q["inlineJsonl"].as_str() {
            if caps.objectives.contains(&"causal_lm") {
                field = crate::dataset_stream::inline_field(raw)?;
            }
            raw.to_string()
        } else if q["ids"].is_array() {
            let ids = q["ids"].as_array().unwrap();
            ensure!(
                batch == 1 || ids.len() == batch * (seq + 1),
                "Supply one ID row per batch slot"
            );
            field = "input_ids".to_owned();
            ids.chunks(seq + 1)
                .map(|r| json!({"input_ids":r}).to_string())
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            json!({"text":string(q,"text")?}).to_string()
        };
        ensure!(
            raw.len() <= 64 << 20,
            "Import large inputs as a dataset file"
        );
        fs::create_dir_all(&datasets)?;
        let path = datasets
            .join(dest.file_name().context("Missing output name")?)
            .with_extension("inline");
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        inline = Inline(path);
        std::io::Write::write_all(&mut file, raw.as_bytes())?;
        drop(file);
        &inline.0
    };
    ensure!(
        !field.is_empty() && field.len() <= 64,
        "Invalid dataset field"
    );
    let options = studio_training::options(work, &config, tok, &field, seq, source)?;
    if let Some(selected) = q["objective"].as_str() {
        ensure!(
            selected == options.schema.objective().as_str(),
            "Selected training objective has changed"
        );
    }
    let objective = options.schema.objective().as_str();
    let mut encode = |text: &str| -> Result<Vec<u32>> {
        let ids = tok
            .encode(text, true)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec();
        ensure!(
            !ids.is_empty() && ids.iter().all(|&id| (id as usize) < config.vocab_size),
            "Invalid tokenizer output"
        );
        Ok(ids)
    };
    let source_seq = options.schema.source_len();
    let ds = {
        let _phase =
            hierarchos_vulkan::profile::PhaseGuard::enter("prepare.dataset");
        let ds = StreamDataset::open(
            path,
            Some(&datasets),
            options,
            &mut encode,
            &mut cancelled,
            &mut |bytes, _| report(json!({"phase":"dataset","bytes":bytes})),
        )?;
        let info = ds.summary();
        info.ensure_ready()?;
        ensure!(
            info.valid >= batch as u64,
            "Dataset has fewer valid rows than the batch"
        );
        ds
    };
    let info = ds.summary();
    let mut out = json!({"package":meta,"operation":q["op"],"objective":objective,"rank":rank,"sequence":seq,"batch":batch,
        "learningRate":hyper.lr,"dataset":{"digest":info.digest,"records":info.valid,"tokens":info.tokens,
        "bytes":info.bytes,"field":field,"streaming":true,"aggregateSizeLimit":null}});
    let (bytes, signature) = {
        let _phase =
            hierarchos_vulkan::profile::PhaseGuard::enter("prepare.admission");
        let bytes = meta["bytes"].as_u64().context("Missing model size")?;
        let weight_bytes = super::model_fp32_weight_bytes(meta)?;
        let host = q["availableBytes"]
            .as_u64()
            .context("Missing memory reading")?;
        let budget = device
            .memory_budget()
            .ok()
            .filter(|b| b.budget_extension_supported)
            .map_or(host, |b| host.min(b.device_local_available_bytes));
        let reserve = crate::estimate::android_training_reserve_bytes(budget);
        let training_budget = crate::estimate::android_training_budget_bytes(budget);
        let total = seq
            .checked_add(ds.options().schema.source_len().unwrap_or(0))
            .context("Sequence overflow")?;
        let mode = if lora {
            crate::estimate::Mode::Lora { rank }
        } else {
            crate::estimate::Mode::Full
        };
        let estimate = crate::estimate::working_set_bytes(
            config.vocab_size,
            config.hidden_size,
            config.num_layers,
            config.num_heads,
            config.num_key_value_heads,
            config.head_dim,
            weight_bytes as u128,
            total,
            batch,
            false,
            mode,
        );
        let recommended = crate::estimate::recommended_training_sequence(
            config.vocab_size,
            config.hidden_size,
            config.num_layers,
            config.num_heads,
            config.num_key_value_heads,
            config.head_dim,
            weight_bytes as u128,
            total,
            batch,
            false,
            mode,
            training_budget,
        );
        out["estimatedBytes"] = json!(estimate);
        out["availableBytes"] = json!(budget);
        out["reserveBytes"] = json!(reserve);
        out["trainingBudgetBytes"] = json!(training_budget);
        out["wouldAdmit"] = json!(estimate <= training_budget);
        out["recommendedSequence"] = recommended.map_or(Value::Null, |seq| json!(seq));
        if q["validateOnly"] == true {
            return Ok(out);
        }
        report(json!({"estimatedBytes":estimate,"trainingBudgetBytes":training_budget}));
        ensure!(
            estimate <= training_budget,
            "{}",
            super::training_refusal_message(estimate, training_budget, recommended, lora)
        );
        if let Some(space) = q["storageBytes"].as_u64() {
            ensure!(
                space > bytes.saturating_mul(if lora { 1 } else { 8 }),
                "Insufficient storage for checkpoint and weights"
            );
        }
        (
            bytes,
            studio_training::signature(
                &crate::adapter_identity::BaseIdentity::from_package(meta)?,
            )?,
        )
    };
    let contract = Contract {
        dataset: &ds,
        batch,
        signature: &signature,
        hyper,
    };
    let rows = batch * seq;
    let vector = if lora {
        bytes <= 1_048_576
            && rows <= 16
            && matches!(
                meta["architecture"].as_str(),
                Some(
                    "qwen2"
                        | "llama"
                        | "mistral"
                        | "qwen3"
                        | "gemma"
                        | "smollm3"
                        | "gemma3_text"
                        | "gemma4_text"
                        | "gpt_oss"
                        | "minimax_m2"
                        | "mixtral"
                        | "phi3"
                        | "falcon_h1"
                )
            )
    } else {
        bytes <= 1_048_576
            && rows <= 16
            && (matches!(meta["architecture"].as_str(), Some("gpt2" | "qwen2"))
                || Config::android_small_training(
                    config.architecture.model_type(),
                    rows,
                    config.vocab_size,
                ))
    };
    phase = None;
    let d = if vector {
        device.clone().with_android_vector_math()?
    } else {
        device.clone()
    };
    cancelled()?;
    let lora_config = if lora {
        Some(studio_training::lora_config(&config, rank, rank * 2)?)
    } else {
        None
    };
    let mode = studio_training::studio_session_mode();
    // Resolve the typed attention-forward policy once at this job boundary and
    // bind it into the session keys so a resident graph built under one policy
    // can never be reused under another.
    let attention_policy = hierarchos_vulkan::resolved_attention_forward_policy();
    // Diagnostics builds bind the scoped projection-forward policy into the
    // same session-key field, so a resident graph built under one diagnostic
    // projection policy can never be reused under another. Production has only
    // the Automatic projection policy and keeps the original key bytes.
    #[cfg(feature = "diagnostics")]
    let attention_policy_key = format!(
        "{}|projection:{}",
        attention_policy.label(),
        hierarchos_vulkan::resolved_projection_forward_policy().label()
    );
    #[cfg(not(feature = "diagnostics"))]
    let attention_policy_key = attention_policy.label().to_string();
    let keys = studio_training::session_keys(
        &signature,
        &config,
        &d,
        "studio-fp32",
        &attention_policy_key,
        false,
        vector,
        batch,
        seq,
        source_seq,
        objective,
        &info.digest,
        info.valid,
        &field,
        lora_config.as_ref(),
        hyper,
        mode,
    )?;
    let retained = studio_training::take_resident_training_for_job(&keys, mode);
    let mut graph_reused = retained.is_some();
    let mut open_fresh = |graph_reused: &mut bool| -> Result<studio_training::ResidentTraining> {
        let graph = Trainer::open(
            d.clone(),
            work,
            &config,
            &ds,
            batch,
            false,
            attention_policy,
        )?;
        studio_training::note_training_graph_build();
        *graph_reused = false;
        // Non-text Trainers remain supported on the authoritative nonresident
        // path: the session is created for the shared training loop, never
        // exact-reused, and dropped at the retention boundary.
        Ok(studio_training::ResidentTraining::new(graph, d.clone(), keys.clone()))
    };
    let mut session = match retained {
        Some(session) => session,
        None => open_fresh(&mut graph_reused)?,
    };
    // The training graph has loaded the base weights; fail closed when the
    // admitted private package generation changed while it was loading.
    if let Some(guard) = guard {
        guard.verify()?;
    }
    let mut exact_state_hit = false;
    if let Some(prior) = q["resume"].as_str() {
        let prior = Path::new(prior);
        ensure!(
            prior.parent() == Some(&checkpoints) && prior.symlink_metadata()?.is_dir(),
            "Choose a private training checkpoint"
        );
        {
            let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("restore.committed");
            studio_training::ensure_committed_checkpoint(prior)?;
        }
        if lora {
            let previous: Value = {
                let _phase =
                    hierarchos_vulkan::profile::PhaseGuard::enter("restore.metadata");
                let previous: Value = {
                    let _phase =
                        hierarchos_vulkan::profile::PhaseGuard::enter("restore.manifest");
                    let previous: Value =
                        serde_json::from_slice(&read(&prior.join("android.json"), 64 << 20)?)?;
                    for key in [
                        "package", "objective", "dataset", "sequence", "batch", "rank", "operation",
                        "learningRate",
                    ] {
                        ensure!(
                            previous[key] == out[key],
                            "LoRA checkpoint {key} differs from this job"
                        );
                    }
                    previous
                };
                {
                    let _phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                        "restore.adapter_validation",
                    );
                    crate::adapter_identity::verify(
                        prior,
                        &crate::adapter_identity::BaseIdentity::from_package(meta)?,
                    )?;
                }
                previous
            };
            let checkpoint_identity = {
                let _phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                    "restore.checkpoint_identity",
                );
                studio_training::training_checkpoint_identity(prior)?
            };
            let checkpoint_step = previous["optimizerStep"]
                .as_u64()
                .context("LoRA checkpoint optimizer step is invalid")?;
            ensure!(
                checkpoint_step <= u32::MAX as u64,
                "LoRA checkpoint optimizer step is out of range"
            );
            let request = hierarchos_vulkan::training_session::ContinuationRequest {
                checkpoint_identity: &checkpoint_identity,
                state_key: &keys.state,
                step: checkpoint_step as u32,
            };
            if graph_reused && session.exact_continuation(&request) {
                // C3: the retained in-memory adapter and optimizer state were
                // published as this exact on-disk checkpoint, and no step has
                // run since. The content identity above validated integrity.
                exact_state_hit = true;
                studio_training::note_training_exact_state_hit();
                let graph = session.trainer().text_ref()?;
                ensure!(
                    previous["optimizerStep"] == graph.step()
                        && graph
                            .lora_config()
                            .is_some_and(|c| c.r == rank && c.lora_alpha == rank * 2),
                    "LoRA optimizer settings changed"
                );
            } else {
                if graph_reused && !session.can_restore_adapter_state() {
                    drop(session);
                    session = open_fresh(&mut graph_reused)?;
                }
                {
                    let graph = session.trainer_mut().text()?;
                    {
                        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                            "restore.adapter_load",
                        );
                        graph.load_lora_adapter_for_training(prior)?;
                    }
                    let cache_slot = graph.lora_base_fingerprint_cache_slot(&signature);
                    let mut fingerprint_cache = cache_slot
                        .as_deref()
                        .and_then(studio_training::cached_lora_base_fingerprint);
                    let restored = {
                        let _phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                            "restore.optimizer_state",
                        );
                        graph.load_lora_optimizer_state_cached(
                            prior,
                            Some(&signature),
                            &mut fingerprint_cache,
                        )?
                    };
                    if let (Some(slot), Some(entry)) =
                        (cache_slot.as_deref(), fingerprint_cache)
                    {
                        studio_training::remember_lora_base_fingerprint(slot, entry);
                    }
                    ensure!(
                        previous["optimizerStep"] == graph.step()
                            && restored.lr == hyper.lr
                            && graph.lora_config().is_some_and(|c| c.r == rank),
                        "LoRA optimizer settings changed"
                    );
                }
                studio_training::note_training_restore();
            }
        } else {
            if graph_reused && !session.can_restore_full() {
                drop(session);
                session = open_fresh(&mut graph_reused)?;
            }
            ensure!(
                caps.full_resume,
                "Only weights export is available for this package"
            );
            let restored_full_step = {
                let _phase =
                    hierarchos_vulkan::profile::PhaseGuard::enter("restore.full_state");
                session.trainer_mut().restore(prior, &contract, cancelled)?
            };
            out["restoredFullStep"] = json!(restored_full_step);
            studio_training::note_training_restore();
        }
    } else if lora {
        if graph_reused && !session.can_attach_fresh_adapter() {
            drop(session);
            session = open_fresh(&mut graph_reused)?;
        }
        session.trainer_mut().enable_lora(rank, rank * 2)?;
    } else if graph_reused && !session.can_run_fresh_full() {
        drop(session);
        session = open_fresh(&mut graph_reused)?;
    }
    // Refresh the session keys for this job after a graph-compatible
    // authoritative restore or fresh adapter attach, and clear any committed
    // checkpoint identity from an earlier job.
    session.adopt_job_state(keys.clone())?;
    let start = session.step();
    ensure!(
        start.checked_add(steps as u32).is_some(),
        "Optimizer step overflow"
    );
    let mut batches = Batches::default();
    let mut losses = Vec::new();
    report(json!({"phase":"ready"}));
    for _ in 0..steps {
        if cancelled().is_err() {
            crate::cancel_timeline::stage("optimizer.boundary");
            break;
        }
        let row = {
            let _phase =
                hierarchos_vulkan::profile::PhaseGuard::enter("step.batch_prepare");
            batches.next(&ds, session.step(), batch, &mut encode)?
        };
        if cancelled().is_err() {
            break;
        }
        let loss = session.update(&row, hyper)?;
        losses.push(loss);
        report(
            json!({"losses":&losses[losses.len().saturating_sub(160)..],"step":session.step()}),
        );
    }
    if losses.is_empty() {
        return Err(
            studio_training::user_cancellation().context("Job stopped at a safe boundary")
        );
    }
    let completed = session.step() - start;
    out["losses"] = json!(losses);
    out["optimizerStep"] = json!(session.step());
    out["vectorMath"] = json!(vector);
    out["session"] = json!({
        "hit": graph_reused,
        "graphHit": graph_reused,
        "exactStateHit": exact_state_hit,
        "graphKey": keys.graph.clone(),
        "stateKey": keys.state.clone(),
        "step": session.step(),
    });
    if cancelled().is_err() {
        crate::cancel_timeline::stage("optimizer.boundary");
    }
    let stage = dest.with_extension("partial");
    ensure!(!stage.exists(), "Checkpoint staging path exists");
    if !lora && caps.full_resume {
        out["fullCheckpointFormat"] = json!("hierarchos-full-training-v1");
    }
    let published = studio_training::publish_checkpoint(
        &mut session,
        &stage,
        &dest,
        || cancelled().is_err(),
        |session, stage| {
            if lora {
                let graph = session.trainer_mut().text()?;
                let cache_slot = graph.lora_base_fingerprint_cache_slot(&signature);
                let mut fingerprint_cache = cache_slot
                    .as_deref()
                    .and_then(studio_training::cached_lora_base_fingerprint);
                graph.save_lora_training_checkpoint_cached(
                    stage,
                    hyper,
                    Some(&signature),
                    &mut fingerprint_cache,
                )?;
                if let (Some(slot), Some(entry)) = (cache_slot.as_deref(), fingerprint_cache) {
                    studio_training::remember_lora_base_fingerprint(slot, entry);
                }
                {
                    let _phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                        "finalize.adapter_identity",
                    );
                    crate::adapter_identity::write(
                        stage,
                        &crate::adapter_identity::BaseIdentity::from_package(meta)?,
                    )?;
                }
            } else {
                if caps.full_resume {
                    session.trainer_mut().save(stage, &contract)?;
                }
                session.trainer_mut().export(work, stage)?;
            }
            Ok(())
        },
        |stage| {
            let _phase = hierarchos_vulkan::profile::PhaseGuard::enter("finalize.publish");
            fs::write(stage.join("android.json"), serde_json::to_vec(&out)?)?;
            Ok(())
        },
        |stage| {
            let required: &[&str] = if lora {
                &[
                    "adapter_config.json",
                    "adapter_model.safetensors",
                    "adapter_identity.json",
                    "android.json",
                ]
            } else {
                &["android.json"]
            };
            studio_training::verify_staged_checkpoint(stage, required)
        },
        |dest| {
            let _phase = hierarchos_vulkan::profile::PhaseGuard::enter(
                "finalize.verify_publication",
            );
            if lora {
                // Complete content identity over every published LoRA file.
                Ok((studio_training::training_checkpoint_identity(dest)?, true))
            } else if caps.full_resume {
                // Manifest-bound identity only; full resume always restores
                // authoritatively and never uses the exact in-memory fast path.
                Ok((studio_training::training_full_checkpoint_identity(dest)?, false))
            } else {
                Ok((
                    studio_training::bytes_identity(
                        "android-full-export-v1",
                        &serde_json::to_vec(&out)?,
                    ),
                    false,
                ))
            }
        },
    )?;
    let checkpoint = studio_training::StopCheckpoint {
        path: dest.display().to_string(),
        identity: published.identity,
        optimizer_committed: lora || caps.full_resume,
        complete_content: published.complete_content,
    };
    out["checkpoint"] = json!({
        "committed": true,
        "path": checkpoint.path.clone(),
        "identity": checkpoint.identity.clone(),
        "optimizer_committed": checkpoint.optimizer_committed,
        "complete_content": checkpoint.complete_content,
    });
    if completed < steps as u32 {
        // Cancellation: the checkpoint is verified and committed, but the
        // in-memory session is not retained across the cancelled boundary.
        // The typed stop carries the authoritative committed checkpoint record.
        return Err(studio_training::committed_safe_boundary_stop(
            session.step() as u64,
            completed as u64,
            checkpoint,
        )
        .context(format!(
            "Job stopped at a safe boundary · checkpoint {} · step {} · completed {}",
            dest.display(),
            session.step(),
            completed
        )));
    }
    if cancelled().is_ok() && !super::pending_release() && session.eligible_for_job_mode(mode) {
        out["session"]["residentRetained"] = json!(true);
        studio_training::retain_resident_training(session);
    } else {
        studio_training::invalidate_training_session_with_reason(
            "cancelled, pending release or ineligible training mode",
        );
        drop(session);
    }
    Ok(out)
}
