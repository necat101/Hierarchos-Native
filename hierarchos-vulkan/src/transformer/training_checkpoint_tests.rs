mod full_training_checkpoint {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_dir(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "hierarchos-full-training-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ))
    }

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn hyper_params() -> AdamWHyperParams {
        AdamWHyperParams {
            lr: 1.0e-2,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1.0e-8,
            weight_decay: 0.05,
        }
    }

    fn hyper_array(hyper: AdamWHyperParams) -> [f32; 5] {
        [
            hyper.lr,
            hyper.beta1,
            hyper.beta2,
            hyper.eps,
            hyper.weight_decay,
        ]
    }

    fn copy_checkpoint(source: &Path, destination: &Path) -> Result<()> {
        fs::create_dir_all(destination)?;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                fs::copy(entry.path(), destination.join(entry.file_name()))?;
            }
        }
        Ok(())
    }

    fn write_manifest(directory: &Path, manifest: &FullTrainingCheckpointManifest) -> Result<()> {
        fs::write(
            directory.join(FULL_TRAINING_CHECKPOINT_MANIFEST_FILE),
            serde_json::to_vec_pretty(manifest)?,
        )?;
        Ok(())
    }

    fn sha256_file(path: &Path) -> Result<String> {
        use sha2::{Digest, Sha256};
        let bytes = fs::read(path)?;
        let digest = Sha256::digest(&bytes);
        let mut out = String::with_capacity(digest.len() * 2);
        for byte in digest {
            out.push_str(&format!("{byte:02x}"));
        }
        Ok(out)
    }

    fn gpt2_batch() -> ([u32; 8], [u32; 8], [f32; 8]) {
        ([1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9], [1.0; 8])
    }

    #[test]
    fn full_checkpoint_exactly_continues_gpt2_training_across_sharded_reload() -> Result<()> {
        let device = VulkanDevice::new()?;
        let hyper = hyper_params();
        let (ids, targets, mask) = gpt2_batch();
        let mut uninterrupted = tiny_gpt2_vulkan_graph(device.clone())?;
        uninterrupted.set_dropout_seed(991);
        let mut partial = tiny_gpt2_vulkan_graph(device.clone())?;
        partial.set_dropout_seed(991);
        for _ in 0..2 {
            uninterrupted.train_step(&ids, &targets, &mask, &mask, hyper)?;
            partial.train_step(&ids, &targets, &mask, &mask, hyper)?;
        }
        assert_eq!(
            uninterrupted.parameter_values()?,
            partial.parameter_values()?
        );

        let root = Scratch(unique_dir("gpt2"));
        fs::create_dir_all(&root.0)?;
        let saved = root.0.join("step-2");
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("shard-a:1024", 64, 2, 0),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = partial.dropout_seed();
        options.rng.sample_seed = Some(77);
        options.base_model_identity = Some("tiny-gpt2-base".into());
        options.chunk_elements = 7;
        options.shard_bytes = 128;
        let mut progress_events = 0usize;
        let mut last_bytes = 0u64;
        let summary = partial.save_full_training_checkpoint(&saved, &options, |progress| {
            progress_events += 1;
            assert!(progress.bytes_done >= last_bytes);
            last_bytes = progress.bytes_done;
            assert!(progress.tensor_count > 0);
            Ok(())
        })?;
        assert_eq!(summary.manifest.format, "hierarchos-full-training-v1");
        assert_eq!(summary.manifest.optimizer_step, 2);
        assert_eq!(summary.manifest.embedding_step, 2);
        assert_eq!(summary.manifest.dataset.cursor, 2);
        assert_eq!(summary.manifest.gradient_accumulation_steps, 1);
        assert!(summary.manifest.shards.len() > 2);
        assert!(progress_events > 4);
        let manifest = read_full_training_manifest(&saved)?;
        assert_eq!(manifest, summary.manifest);
        assert!(
            partial
                .save_full_training_checkpoint(&saved, &options, |_| Ok(()))
                .is_err(),
            "existing checkpoint must not be overwritten in place"
        );

        let mut resumed = tiny_gpt2_vulkan_graph(device.clone())?;
        let expectation = FullCheckpointExpectation {
            dataset_identity: Some("shard-a:1024".into()),
            hyper: Some(hyper_array(hyper)),
            base_model_identity: Some("tiny-gpt2-base".into()),
            optimizer_step: Some(2),
        };
        let mut verify_events = 0usize;
        let mut restore_events = 0usize;
        let loaded = resumed.load_full_training_checkpoint(&saved, &expectation, |progress| {
            match progress.phase {
                "verify" => verify_events += 1,
                "restore" => restore_events += 1,
                other => bail!("unexpected load phase {other}"),
            }
            Ok(())
        })?;
        assert_eq!(loaded.manifest, summary.manifest);
        assert!(verify_events > 4 && restore_events > 4);
        assert_eq!(resumed.step(), 2);
        assert_eq!(resumed.dropout_seed(), 991);
        assert_eq!(
            resumed.forward_logits(&ids, &mask)?,
            partial.forward_logits(&ids, &mask)?
        );

        let mut direct_losses = Vec::new();
        let mut resumed_losses = Vec::new();
        for _ in 0..2 {
            direct_losses.push(
                uninterrupted
                    .train_step(&ids, &targets, &mask, &mask, hyper)?
                    .loss,
            );
            resumed_losses.push(
                resumed
                    .train_step(&ids, &targets, &mask, &mask, hyper)?
                    .loss,
            );
        }
        assert_eq!(direct_losses, resumed_losses);
        assert_eq!(uninterrupted.step(), resumed.step());
        assert_eq!(
            uninterrupted.parameter_values()?,
            resumed.parameter_values()?
        );
        assert_eq!(
            uninterrupted.forward_logits(&ids, &mask)?,
            resumed.forward_logits(&ids, &mask)?
        );

        // Compare physical weights and AdamW moments bit-for-bit by writing a
        // complete checkpoint from each graph and comparing every shard.
        let direct_dir = root.0.join("direct");
        let resumed_dir = root.0.join("resumed");
        let mut direct_options = options.clone();
        direct_options.rng.dropout_seed = uninterrupted.dropout_seed();
        direct_options.dataset.cursor = 4;
        let mut resumed_options = options;
        resumed_options.rng.dropout_seed = resumed.dropout_seed();
        resumed_options.dataset.cursor = 4;
        let direct_summary = uninterrupted.save_full_training_checkpoint(
            &direct_dir,
            &direct_options,
            |_| Ok(()),
        )?;
        let resumed_summary =
            resumed.save_full_training_checkpoint(&resumed_dir, &resumed_options, |_| Ok(()))?;
        assert_eq!(direct_summary.manifest, resumed_summary.manifest);
        let direct_shards = &direct_summary.manifest.shards;
        let resumed_shards = &resumed_summary.manifest.shards;
        assert_eq!(direct_shards.len(), resumed_shards.len());
        for (left, right) in direct_shards.iter().zip(resumed_shards.iter()) {
            assert_eq!(left.file, right.file);
            assert_eq!(left.sha256, right.sha256);
            assert_eq!(
                fs::read(direct_dir.join(&left.file))?,
                fs::read(resumed_dir.join(&right.file))?,
                "shard {} differs after exact resume",
                left.file
            );
        }
        Ok(())
    }

    #[test]
    fn full_checkpoint_rejects_identity_corruption_and_truncation() -> Result<()> {
        let device = VulkanDevice::new()?;
        let hyper = hyper_params();
        let (ids, targets, mask) = gpt2_batch();
        let mut trained = tiny_gpt2_vulkan_graph(device.clone())?;
        trained.set_dropout_seed(313);
        trained.train_step(&ids, &targets, &mask, &mask, hyper)?;
        let root = Scratch(unique_dir("reject"));
        fs::create_dir_all(&root.0)?;
        let base = root.0.join("base");
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("dataset-one", 32, 1, 0),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = 313;
        options.base_model_identity = Some("base-identity".into());
        options.chunk_elements = 5;
        options.shard_bytes = 96;
        trained.save_full_training_checkpoint(&base, &options, |_| Ok(()))?;
        let manifest = read_full_training_manifest(&base)?;
        let expectation = FullCheckpointExpectation {
            dataset_identity: Some("dataset-one".into()),
            hyper: Some(hyper_array(hyper)),
            base_model_identity: Some("base-identity".into()),
            optimizer_step: Some(1),
        };
        let expect_error = |graph: &mut VulkanTransformer,
                            directory: &Path,
                            expectation: &FullCheckpointExpectation,
                            needle: &str|
         -> Result<()> {
            let error = graph
                .load_full_training_checkpoint(directory, expectation, |_| Ok(()))
                .expect_err("checkpoint must be rejected");
            assert!(
                error.to_string().contains(needle),
                "expected error containing {needle:?}, got {error:#}"
            );
            Ok(())
        };

        // Wrong dataset identity.
        let mut wrong_dataset = expectation.clone();
        wrong_dataset.dataset_identity = Some("dataset-two".into());
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &base,
            &wrong_dataset,
            "dataset identity mismatch",
        )?;
        // Wrong optimizer configuration.
        let mut wrong_hyper = expectation.clone();
        let mut other = hyper_array(hyper);
        other[0] *= 2.0;
        wrong_hyper.hyper = Some(other);
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &base,
            &wrong_hyper,
            "optimizer configuration mismatch",
        )?;
        // Wrong expected optimizer step.
        let mut wrong_step = expectation.clone();
        wrong_step.optimizer_step = Some(2);
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &base,
            &wrong_step,
            "optimizer step mismatch",
        )?;
        // Wrong base model identity.
        let mut wrong_base = expectation.clone();
        wrong_base.base_model_identity = Some("other-base".into());
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &base,
            &wrong_base,
            "base model identity mismatch",
        )?;
        // Wrong architecture.
        expect_error(
            &mut tiny_bert_vulkan_graph(device.clone())?,
            &base,
            &expectation,
            "model identity mismatch",
        )?;
        // Wrong configuration for the same architecture family.
        let mut smaller = tiny_gpt2_config();
        smaller["n_layer"] = serde_json::json!(1);
        let mut smaller_graph = tiny_gpt2_vulkan_graph_with_config(device.clone(), smaller, None)?;
        expect_error(
            &mut smaller_graph,
            &base,
            &expectation,
            "config identity mismatch",
        )?;

        // Missing optimizer tensor.
        let missing = root.0.join("missing-moment");
        copy_checkpoint(&base, &missing)?;
        let mut tampered = manifest.clone();
        let moment_key = tampered
            .tensors
            .keys()
            .find(|key| key.starts_with("m."))
            .context("checkpoint has no optimizer tensor")?
            .clone();
        tampered.tensors.remove(&moment_key);
        tampered.tensor_count -= 1;
        write_manifest(&missing, &tampered)?;
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &missing,
            &expectation,
            "missing optimizer tensor",
        )?;

        // Unexpected extra tensor.
        let extra = root.0.join("extra-tensor");
        copy_checkpoint(&base, &extra)?;
        let mut tampered = manifest.clone();
        let first_shard = tampered.shards[0].file.clone();
        tampered.tensors.insert(
            "w.ghost".into(),
            ManifestTensor {
                shard: first_shard,
                offset: 0,
                bytes: 16,
                shape: vec![4],
            },
        );
        tampered.tensor_count += 1;
        write_manifest(&extra, &tampered)?;
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &extra,
            &expectation,
            "unexpected tensor",
        )?;

        // Wrong parameter shape.
        let shape = root.0.join("wrong-shape");
        copy_checkpoint(&base, &shape)?;
        let mut tampered = manifest.clone();
        let weight_key = tampered
            .tensors
            .keys()
            .find(|key| key.starts_with("w."))
            .context("checkpoint has no weight tensor")?
            .clone();
        tampered.tensors.get_mut(&weight_key).unwrap().shape = vec![999];
        write_manifest(&shape, &tampered)?;
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &shape,
            &expectation,
            "shape mismatch",
        )?;

        // Truncated shard.
        let truncated = root.0.join("truncated");
        copy_checkpoint(&base, &truncated)?;
        let shard = &manifest.shards[0];
        let shard_path = truncated.join(&shard.file);
        let file = OpenOptions::new().write(true).open(&shard_path)?;
        file.set_len(shard.bytes - 4)?;
        drop(file);
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &truncated,
            &expectation,
            "truncated",
        )?;

        // Corrupted optimizer payload byte.
        let corrupted = root.0.join("corrupted");
        copy_checkpoint(&base, &corrupted)?;
        let shard_path = corrupted.join(&shard.file);
        let mut bytes = fs::read(&shard_path)?;
        let index = shard.data_start as usize + 1;
        bytes[index] ^= 0x40;
        fs::write(&shard_path, bytes)?;
        expect_error(
            &mut tiny_gpt2_vulkan_graph(device.clone())?,
            &corrupted,
            &expectation,
            "integrity",
        )?;

        // Non-finite optimizer moment with a recomputed, valid shard hash.
        let nonfinite = root.0.join("nonfinite");
        copy_checkpoint(&base, &nonfinite)?;
        let mut tampered = manifest.clone();
        let (moment_key, moment_tensor) = tampered
            .tensors
            .iter()
            .find(|(key, _)| key.starts_with("m."))
            .map(|(key, tensor)| (key.clone(), tensor.clone()))
            .context("checkpoint has no optimizer tensor")?;
        let _ = moment_key;
        let shard_index = tampered
            .shards
            .iter()
            .position(|entry| entry.file == moment_tensor.shard)
            .context("moment shard missing")?;
        let shard = &tampered.shards[shard_index];
        let shard_path = nonfinite.join(&shard.file);
        let mut bytes = fs::read(&shard_path)?;
        let value_offset = shard.data_start as usize + moment_tensor.offset as usize;
        bytes[value_offset..value_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        fs::write(&shard_path, &bytes)?;
        tampered.shards[shard_index].sha256 = sha256_file(&shard_path)?;
        write_manifest(&nonfinite, &tampered)?;
        let mut untouched = tiny_gpt2_vulkan_graph(device.clone())?;
        let before = untouched.parameter_values()?;
        expect_error(&mut untouched, &nonfinite, &expectation, "invalid value")?;
        assert_eq!(untouched.step(), 0, "failed restore must not commit a step");
        assert_eq!(
            untouched.parameter_values()?,
            before,
            "failed restore must not write device parameters"
        );

        // Valid checkpoint survives a failed sibling save.
        let cancelled = root.0.join("cancelled");
        let mut events = 0usize;
        let result = trained.save_full_training_checkpoint(&cancelled, &options, |_| {
            events += 1;
            if events >= 2 {
                bail!("user cancelled checkpoint save");
            }
            Ok(())
        });
        let error = result.expect_err("cancelled save must fail");
        assert!(error.to_string().contains("user cancelled"));
        assert!(!cancelled.exists(), "cancelled save must not publish");
        let leftovers = fs::read_dir(&root.0)?
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(".cancelled.partial-")
            })
            .count();
        assert_eq!(leftovers, 0, "cancelled save must remove its staging dir");
        let mut still_valid = tiny_gpt2_vulkan_graph(device.clone())?;
        still_valid.load_full_training_checkpoint(&base, &expectation, |_| Ok(()))?;

        // Simulated leftover staging directory from a terminated process must
        // not block a later publish or be treated as resumable.
        let orphan_staging = root.0.join(".recovered.partial-999-1");
        fs::create_dir_all(&orphan_staging)?;
        fs::write(orphan_staging.join("garbage.bin"), b"partial")?;
        let orphan_destination = root.0.join("recovered");
        assert!(read_full_training_manifest(&orphan_staging).is_err());
        let recovered =
            trained.save_full_training_checkpoint(&orphan_destination, &options, |_| Ok(()))?;
        assert_eq!(recovered.manifest.optimizer_step, 1);
        let second_manifest = read_full_training_manifest(&orphan_destination)?;
        assert_eq!(second_manifest, recovered.manifest);
        Ok(())
    }

    #[test]
    fn production_objectives_dispatch_and_masked_lm_trains_bert_and_albert() -> Result<()> {
        let device = VulkanDevice::new()?;
        let hyper = hyper_params();
        let (ids, targets, mask) = gpt2_batch();
        let mut gpt = tiny_gpt2_vulkan_graph(device.clone())?;
        let report = crate::training_capability::training_capability(&gpt.config);
        assert_eq!(report.objectives, vec!["causal_lm"]);
        assert!(report.full_training());
        assert!(report.peft_training());
        assert!(report.full_resume && report.full_checkpoint.is_some());
        assert_eq!(report.input_modalities, vec!["text"]);
        let causal = gpt.train_production_step(
            ProductionTrainingObjective::CausalLm,
            &ProductionTextBatch {
                input_ids: &ids,
                token_type_ids: None,
                targets: &targets,
                attention_mask: &mask,
                loss_weights: &mask,
            },
            hyper,
        )?;
        assert_eq!(causal.step, 1);
        assert_eq!(causal.supervised_tokens, 8);
        assert!(causal.loss.is_finite() && causal.loss > 0.0);
        let rejected = gpt
            .train_production_step(
                ProductionTrainingObjective::MaskedLm,
                &ProductionTextBatch {
                    input_ids: &ids,
                    token_type_ids: None,
                    targets: &targets,
                    attention_mask: &mask,
                    loss_weights: &mask,
                },
                hyper,
            )
            .expect_err("causal graph must reject masked_lm");
        assert!(rejected.to_string().contains("masked_lm"));
        assert!(ProductionTrainingObjective::parse("seq2seq")
            .is_ok_and(|objective| objective == ProductionTrainingObjective::Seq2Seq));
        assert!(ProductionTrainingObjective::parse("bogus").is_err());

        let root = Scratch(unique_dir("bert"));
        fs::create_dir_all(&root.0)?;
        let mut bert = tiny_bert_vulkan_graph(device.clone())?;
        bert.set_dropout_seed(4242);
        let report = crate::training_capability::training_capability(&bert.config);
        assert_eq!(report.objectives, vec!["masked_lm"]);
        assert!(report.full_resume && report.full_checkpoint.is_some());
        let ids = [3u32, 14, 7, 9, 4, 15, 6, 2];
        let mut masked_targets = [u32::MAX; 8];
        let mut weights = [0.0f32; 8];
        for (position, original) in [(1usize, 12u32), (3, 18), (5, 20)] {
            masked_targets[position] = original;
            weights[position] = 1.0;
        }
        let before = bert.parameter_values()?;
        let result = bert.train_production_step(
            ProductionTrainingObjective::MaskedLm,
            &ProductionTextBatch {
                input_ids: &ids,
                token_type_ids: None,
                targets: &masked_targets,
                attention_mask: &mask,
                loss_weights: &weights,
            },
            hyper,
        )?;
        assert_eq!(result.step, 1);
        assert_eq!(result.supervised_tokens, 3);
        assert!(result.loss.is_finite() && result.loss > 0.0);
        assert_ne!(bert.parameter_values()?, before);
        // Causal objective is rejected on a bidirectional encoder graph.
        assert!(bert
            .train_production_step(
                ProductionTrainingObjective::CausalLm,
                &ProductionTextBatch {
                    input_ids: &ids,
                    token_type_ids: None,
                    targets: &masked_targets,
                    attention_mask: &mask,
                    loss_weights: &weights,
                },
                hyper,
            )
            .is_err());
        // No supervised tokens is rejected.
        let zero = [0.0f32; 8];
        assert!(bert
            .train_production_step(
                ProductionTrainingObjective::MaskedLm,
                &ProductionTextBatch {
                    input_ids: &ids,
                    token_type_ids: None,
                    targets: &masked_targets,
                    attention_mask: &mask,
                    loss_weights: &zero,
                },
                hyper,
            )
            .is_err());

        // BERT full-training checkpoint continuation.
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("bert-mlm:32", 8, 1, 0),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = 4242;
        options.chunk_elements = 9;
        options.shard_bytes = 192;
        let bert_dir = root.0.join("bert-step-1");
        let saved = bert.save_full_training_checkpoint(&bert_dir, &options, |_| Ok(()))?;
        assert_eq!(saved.manifest.optimizer_step, 1);
        let mut reloaded = tiny_bert_vulkan_graph(device.clone())?;
        let expectation = FullCheckpointExpectation {
            dataset_identity: Some("bert-mlm:32".into()),
            hyper: Some(hyper_array(hyper)),
            base_model_identity: None,
            optimizer_step: Some(1),
        };
        reloaded.load_full_training_checkpoint(&bert_dir, &expectation, |_| Ok(()))?;
        assert_eq!(reloaded.dropout_seed(), 4242);
        assert_eq!(reloaded.parameter_values()?, bert.parameter_values()?);
        assert_eq!(
            reloaded.forward_logits(&ids, &mask)?,
            bert.forward_logits(&ids, &mask)?
        );
        let batch = ProductionTextBatch {
            input_ids: &ids,
            token_type_ids: None,
            targets: &masked_targets,
            attention_mask: &mask,
            loss_weights: &weights,
        };
        let next_direct =
            bert.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        let next_resumed =
            reloaded.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        assert_eq!(next_direct.step, next_resumed.step);
        assert_eq!(
            next_direct.supervised_tokens,
            next_resumed.supervised_tokens
        );
        assert_eq!(next_direct.loss.to_bits(), next_resumed.loss.to_bits());
        assert_eq!(reloaded.parameter_values()?, bert.parameter_values()?);

        // ALBERT: shared physical blocks must appear once in the registry and
        // restore exactly, with LoRA honestly reported unavailable.
        let mut albert = tiny_bert_family_vulkan_graph(device.clone(), tiny_albert_config())?;
        albert.set_dropout_seed(88);
        let report = crate::training_capability::training_capability(&albert.config);
        assert_eq!(report.objectives, vec!["masked_lm"]);
        assert!(report.full_resume && report.full_checkpoint.is_some());
        assert!(report.lora_unavailable.is_some());
        assert!(!report.peft_training());
        let entries = albert.checkpoint_registry_identities()?;
        let mut identities = std::collections::BTreeSet::new();
        for (name, len, identity) in &entries {
            assert!(*len > 0, "empty parameter {name}");
            assert!(
                identities.insert(*identity),
                "duplicate physical parameter {name}"
            );
            assert!(
                entries.iter().filter(|(other, _, _)| other == name).count() == 1,
                "duplicate parameter name {name}"
            );
        }
        assert!(
            entries
                .iter()
                .filter(|(name, _, _)| name == "embedding.weight")
                .count()
                == 1,
            "ALBERT registry must serialize the shared embedding once"
        );
        let albert_logits_before = albert.forward_logits(&ids, &mask)?;
        let albert_result = albert.train_production_step(
            ProductionTrainingObjective::MaskedLm,
            &ProductionTextBatch {
                input_ids: &ids,
                token_type_ids: None,
                targets: &masked_targets,
                attention_mask: &mask,
                loss_weights: &weights,
            },
            hyper,
        )?;
        assert_eq!(albert_result.step, 1);
        assert!(albert_result.loss.is_finite() && albert_result.loss > 0.0);
        assert_ne!(albert.forward_logits(&ids, &mask)?, albert_logits_before);
        let mut albert_options = FullCheckpointOptions::new(
            TrainingDatasetState::new("albert-mlm:32", 8, 1, 0),
            hyper_array(hyper),
        );
        albert_options.rng.dropout_seed = 88;
        albert_options.chunk_elements = 6;
        albert_options.shard_bytes = 128;
        let albert_dir = root.0.join("albert-step-1");
        albert.save_full_training_checkpoint(&albert_dir, &albert_options, |_| Ok(()))?;
        let mut albert_reloaded =
            tiny_bert_family_vulkan_graph(device.clone(), tiny_albert_config())?;
        let albert_expectation = FullCheckpointExpectation {
            dataset_identity: Some("albert-mlm:32".into()),
            hyper: Some(hyper_array(hyper)),
            base_model_identity: None,
            optimizer_step: Some(1),
        };
        albert_reloaded
            .load_full_training_checkpoint(&albert_dir, &albert_expectation, |_| Ok(()))?;
        assert_eq!(albert_reloaded.step(), albert.step());
        assert_eq!(
            albert_reloaded.forward_logits(&ids, &mask)?,
            albert.forward_logits(&ids, &mask)?
        );
        // Continued masked-LM steps stay bit-identical after the ALBERT resume.
        let albert_batch = ProductionTextBatch {
            input_ids: &ids,
            token_type_ids: None,
            targets: &masked_targets,
            attention_mask: &mask,
            loss_weights: &weights,
        };
        let albert_direct_next = albert.train_production_step(
            ProductionTrainingObjective::MaskedLm,
            &albert_batch,
            hyper,
        )?;
        let albert_resumed_next = albert_reloaded.train_production_step(
            ProductionTrainingObjective::MaskedLm,
            &albert_batch,
            hyper,
        )?;
        assert_eq!(albert_direct_next.step, albert_resumed_next.step);
        assert_eq!(
            albert_direct_next.loss.to_bits(),
            albert_resumed_next.loss.to_bits()
        );
        assert_eq!(
            albert_reloaded.forward_logits(&ids, &mask)?,
            albert.forward_logits(&ids, &mask)?
        );
        Ok(())
    }

    #[test]
    fn bart_seq2seq_production_training_updates_shared_embedding_once() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let mut value = tiny_bart_config();
        value["encoder_layers"] = serde_json::json!(1);
        value["decoder_layers"] = serde_json::json!(1);
        value["dropout"] = serde_json::json!(0.0);
        value["attention_dropout"] = serde_json::json!(0.0);
        value["activation_dropout"] = serde_json::json!(0.0);
        value["scale_embedding"] = serde_json::json!(false);
        let package = Scratch(unique_dir("bart-package"));
        fs::create_dir_all(&package.0)?;
        write_tiny_bart_layout_checkpoint(&package.0, &value, true, false)?;
        let mut model =
            VulkanSeq2SeqTransformer::from_hf_package(device.clone(), &package.0, 3, 5)?;
        assert_eq!(model.production_objectives(), vec!["seq2seq"]);
        let report = crate::training_capability::training_capability(model.config());
        assert_eq!(report.objectives, vec!["seq2seq"]);
        assert!(report.full_training());
        assert!(report.full_checkpoint.is_some());
        assert!(report.full_resume);

        let source = [3u32, 5, 1];
        let source_mask = [1.0f32, 1.0, 0.0];
        let decoder_ids = [0u32, 7, 8, 9, 10];
        let decoder_mask = [1.0f32; 5];
        let targets = [7u32, 8, 9, 10, 2];
        let weights = [1.0f32, 1.0, 1.0, 1.0, 0.0];
        let logits_before =
            model.forward_logits(&source, Some(&source_mask), &decoder_ids, &decoder_mask)?;
        let embedding_before = model.encoder().shared_embedding.weights()?;
        let hyper = hyper_params();
        let result = model.train_seq2seq_step(
            &source,
            &source_mask,
            &decoder_ids,
            &decoder_mask,
            &targets,
            &weights,
            hyper,
        )?;
        assert_eq!(result.step, 1);
        assert_eq!(result.supervised_tokens, 4);
        assert!(result.loss.is_finite() && result.loss > 0.0);
        assert_eq!(model.encoder().step(), 1);
        assert_eq!(model.decoder().step(), 1);
        assert!(model
            .decoder()
            .shared_embedding
            .shares_identity_with(&model.encoder().shared_embedding));
        assert_eq!(model.encoder().shared_embedding.optimizer_step(), 1);
        assert_eq!(model.decoder().shared_embedding.optimizer_step(), 1);
        assert_ne!(
            model.encoder().shared_embedding.weights()?,
            embedding_before
        );
        assert_ne!(
            model.forward_logits(&source, Some(&source_mask), &decoder_ids, &decoder_mask)?,
            logits_before
        );
        let ckpt = Scratch(unique_dir("seq2seq"));
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("bart-pairs", 2, 1, 0),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = model.decoder().dropout_seed();
        let saved = model.save_full_training_checkpoint(&ckpt.0, &options, |_| Ok(()))?;
        assert!(saved.manifest.tensors.contains_key("m.embedding.weight"));
        assert!(!saved
            .manifest
            .tensors
            .contains_key("m.encoder.embedding.weight"));
        let mut restored =
            VulkanSeq2SeqTransformer::from_hf_package(device.clone(), &package.0, 3, 5)?;
        restored.load_full_training_checkpoint(
            &ckpt.0,
            &FullCheckpointExpectation::default(),
            |_| Ok(()),
        )?;
        let continued = restored.train_seq2seq_step(
            &source,
            &source_mask,
            &decoder_ids,
            &decoder_mask,
            &targets,
            &weights,
            hyper,
        )?;
        let second = model.train_seq2seq_step(
            &source,
            &source_mask,
            &decoder_ids,
            &decoder_mask,
            &targets,
            &weights,
            hyper,
        )?;
        assert_eq!(second.step, 2);
        assert_eq!(continued.loss.to_bits(), second.loss.to_bits());
        assert_eq!(
            restored.encoder().shared_embedding.weights()?,
            model.encoder().shared_embedding.weights()?
        );
        assert_eq!(model.encoder().step(), 2);
        assert_eq!(model.decoder().step(), 2);
        assert_eq!(model.encoder().shared_embedding.optimizer_step(), 2);

        // A causal decoder graph cannot be used as a seq2seq trainer.
        let mut gpt = tiny_gpt2_vulkan_graph(device)?;
        let (ids, next, mask) = gpt2_batch();
        assert!(gpt
            .train_production_step(
                ProductionTrainingObjective::Seq2Seq,
                &ProductionTextBatch {
                    input_ids: &ids,
                    token_type_ids: None,
                    targets: &next,
                    attention_mask: &mask,
                    loss_weights: &mask,
                },
                hyper,
            )
            .is_err());
        Ok(())
    }

    fn resident_roundtrip(make: fn(VulkanDevice) -> Result<VulkanTransformer>) -> Result<()> {
        let device = VulkanDevice::new()?;
        let mut graph = make(device.clone())?;
        let ids = (0..graph.rows)
            .map(|i| (i % 7 + 1) as u32)
            .collect::<Vec<_>>();
        let mask = vec![1.; ids.len()];
        let hyper = hyper_params();
        graph.train_step(&ids, &ids, &mask, &mask, hyper)?;
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("rows", 1, 0, 1),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = graph.dropout_seed();
        let folder = Scratch(unique_dir("resident"));
        graph.save_full_training_checkpoint(&folder.0, &options, |_| Ok(()))?;
        let mut restored = make(device)?;
        restored.load_full_training_checkpoint(
            &folder.0,
            &FullCheckpointExpectation::default(),
            |_| Ok(()),
        )?;
        let next = graph.train_step(&ids, &ids, &mask, &mask, hyper)?;
        let resumed = restored.train_step(&ids, &ids, &mask, &mask, hyper)?;
        assert_eq!(next.loss.to_bits(), resumed.loss.to_bits());
        for g in [&graph, &restored] {
            assert_eq!(g.step(), 2);
        }
        let a = Scratch(unique_dir("direct"));
        let b = Scratch(unique_dir("resumed"));
        assert_eq!(
            graph
                .save_full_training_checkpoint(&a.0, &options, |_| Ok(()))?
                .manifest
                .shards,
            restored
                .save_full_training_checkpoint(&b.0, &options, |_| Ok(()))?
                .manifest
                .shards
        );
        Ok(())
    }
    #[test]
    fn full_kimi() -> Result<()> {
        resident_roundtrip(tiny_kimi_linear_vulkan_graph)
    }
    #[test]
    fn full_glm5() -> Result<()> {
        resident_roundtrip(tiny_glm5_next_linear_moe_vulkan_graph)
    }
    #[test]
    fn full_minimax() -> Result<()> {
        resident_roundtrip(tiny_minimax_m3_vl_text_vulkan_graph)
    }
    #[test]
    fn full_deepseek_v4() -> Result<()> {
        resident_roundtrip(|device| {
            let mut graph = tiny_deepseek_v4_export_graph(device.clone())?;
            // The export fixture bypasses the normal constructor's two mHC gradient tapes.
            let len = graph.rows * graph.config.hidden_size * 2;
            for layer in &mut graph.layers {
                layer.deepseek_v4_grad_hyper_after_attention =
                    Some(GpuBuffer::zeros_f32(&device, len)?);
                layer.deepseek_v4_grad_hyper_input = Some(GpuBuffer::zeros_f32(&device, len)?);
            }
            Ok(graph)
        })
    }

    #[test]
    fn advertised_default_lora_reaches_physical_targets() -> Result<()> {
        let device = VulkanDevice::new()?;
        for mut graph in [
            tiny_bert_vulkan_graph(device.clone())?,
            tiny_kimi_linear_vulkan_graph(device.clone())?,
            tiny_qwen_hybrid_moe_vulkan_graph(
                device.clone(),
                VulkanTransformerArchitecture::Qwen3Next,
            )?,
            tiny_deepseek_v4_peft_graph(device.clone())?,
            tiny_minimax_m3_vl_text_vulkan_graph(device)?,
        ] {
            let caps = crate::training_capability::training_capability(graph.config());
            assert!(caps.peft_training(), "{}", caps.architecture);
            let targets = caps.lora_targets;
            let cfg = VulkanTransformerLoraConfig::causal_lm(2, 4, targets.clone(), false)?;
            let count = graph
                .enable_lora(cfg, 42)
                .with_context(|| format!("{} {targets:?}", caps.architecture))?;
            assert!(count > 0, "{}", caps.architecture);
        }
        Ok(())
    }

    #[test]
    fn masked_lm_lora_trains_adapter_roundtrips_and_resumes_optimizer() -> Result<()> {
        let device = VulkanDevice::new()?;
        let hyper = hyper_params();
        let mut bert = tiny_bert_vulkan_graph(device.clone())?;
        bert.set_dropout_seed(4242);
        let caps = crate::training_capability::training_capability(&bert.config);
        assert_eq!(caps.objectives, vec!["masked_lm"]);
        assert!(caps.peft_training());
        assert_eq!(caps.lora_targets, vec!["query"]);
        let ids = [3u32, 14, 7, 9, 4, 15, 6, 2];
        let mask = [1.0f32; 8];
        let mut targets = [u32::MAX; 8];
        let mut weights = [0.0f32; 8];
        for (position, original) in [(1usize, 12u32), (3, 18), (5, 20)] {
            targets[position] = original;
            weights[position] = 1.0;
        }
        let batch = ProductionTextBatch {
            input_ids: &ids,
            token_type_ids: None,
            targets: &targets,
            attention_mask: &mask,
            loss_weights: &weights,
        };
        let base_values = bert.parameter_values()?;
        let base_logits = bert.forward_logits(&ids, &mask)?;

        let mut lora = VulkanTransformerLoraConfig::causal_lm(2, 4, caps.lora_targets.clone(), false)?;
        lora.task_type = "FEATURE_EXTRACTION".into();
        assert!(bert.enable_lora(lora, 42)? > 0);
        let root = Scratch(unique_dir("bert-lora"));
        fs::create_dir_all(&root.0)?;
        let initial = root.0.join("initial");
        bert.export_lora_adapter(&initial)?;
        let initial_weights =
            fs::read(initial.join(VULKAN_TRANSFORMER_ADAPTER_WEIGHTS_FILENAME))?;

        let first = bert.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        assert_eq!(first.step, 1);
        assert_eq!(first.supervised_tokens, 3);
        assert!(first.loss.is_finite() && first.loss > 0.0);
        // Full-parameter tensors stay frozen; only the adapter moves.
        assert_eq!(bert.parameter_values()?, base_values);
        let trained = root.0.join("trained");
        bert.export_lora_adapter(&trained)?;
        let trained_weights =
            fs::read(trained.join(VULKAN_TRANSFORMER_ADAPTER_WEIGHTS_FILENAME))?;
        assert_ne!(trained_weights, initial_weights, "adapter did not update");
        let adapted_logits = bert.forward_logits(&ids, &mask)?;
        assert_ne!(adapted_logits, base_logits, "adapter did not affect logits");

        // LoRA optimizer checkpoint recovery across a masked-LM step.
        let checkpoint = root.0.join("checkpoint");
        bert.save_lora_training_checkpoint(&checkpoint, hyper)?;
        let mut reloaded = tiny_bert_vulkan_graph(device.clone())?;
        reloaded.set_dropout_seed(4242);
        reloaded.load_lora_adapter_for_training(&trained)?;
        let restored_hyper = reloaded.load_lora_optimizer_state(&checkpoint)?;
        assert_eq!(restored_hyper.lr.to_bits(), hyper.lr.to_bits());
        assert_eq!(reloaded.step(), 1);
        assert_eq!(reloaded.forward_logits(&ids, &mask)?, adapted_logits);

        // Unloading the adapter restores the base logits exactly.
        bert.disable_adapter()?;
        assert_eq!(bert.forward_logits(&ids, &mask)?, base_logits);
        bert.enable_adapter()?;
        assert_eq!(bert.forward_logits(&ids, &mask)?, adapted_logits);

        // A fresh graph loads the exported adapter for inference-only use.
        let mut inference = tiny_bert_vulkan_graph(device)?;
        assert!(inference.load_lora_adapter(&trained)? > 0);
        assert_eq!(inference.forward_logits(&ids, &mask)?, adapted_logits);
        inference.disable_adapter()?;
        assert_eq!(inference.forward_logits(&ids, &mask)?, base_logits);

        // Resumed masked-LM LoRA equals uninterrupted training.
        let direct = bert.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        let resumed = reloaded.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        assert_eq!(direct.step, 2);
        assert_eq!(resumed.step, 2);
        assert_eq!(resumed.supervised_tokens, direct.supervised_tokens);
        assert_eq!(resumed.loss.to_bits(), direct.loss.to_bits());
        let direct_dir = root.0.join("direct");
        let resumed_dir = root.0.join("resumed");
        bert.export_lora_adapter(&direct_dir)?;
        reloaded.export_lora_adapter(&resumed_dir)?;
        assert_eq!(
            fs::read(direct_dir.join(VULKAN_TRANSFORMER_ADAPTER_WEIGHTS_FILENAME))?,
            fs::read(resumed_dir.join(VULKAN_TRANSFORMER_ADAPTER_WEIGHTS_FILENAME))?
        );
        assert_eq!(
            bert.forward_logits(&ids, &mask)?,
            reloaded.forward_logits(&ids, &mask)?
        );
        Ok(())
    }

    #[test]
    fn resident_exact_continuation_matches_durable_restore_controls() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let hyper = hyper_params();
        let caps_bert = tiny_bert_vulkan_graph(device.clone())?;
        let caps = crate::training_capability::training_capability(&caps_bert.config);
        let ids = [3u32, 14, 7, 9, 4, 15, 6, 2];
        let mask = [1.0f32; 8];
        let mut targets = [u32::MAX; 8];
        let mut weights = [0.0f32; 8];
        for (position, original) in [(1usize, 12u32), (3, 18), (5, 20)] {
            targets[position] = original;
            weights[position] = 1.0;
        }
        let batch = ProductionTextBatch {
            input_ids: &ids,
            token_type_ids: None,
            targets: &targets,
            attention_mask: &mask,
            loss_weights: &weights,
        };
        // Candidate B: the resident graph keeps its adapter and optimizer
        // state across the checkpoint publication and continues in memory.
        let mut resident = tiny_bert_vulkan_graph(device.clone())?;
        resident.set_dropout_seed(4242);
        let mut lora =
            VulkanTransformerLoraConfig::causal_lm(2, 4, caps.lora_targets.clone(), false)?;
        lora.task_type = "FEATURE_EXTRACTION".into();
        assert!(resident.enable_lora(lora, 42)? > 0);
        for _ in 0..2 {
            resident.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        }
        let root = Scratch(unique_dir("lxxviii-ab"));
        fs::create_dir_all(&root.0)?;
        let published = root.0.join("published");
        resident.save_lora_training_checkpoint(&published, hyper)?;
        assert_eq!(resident.step(), 2);

        // Control A: an independent graph constructed from the package and
        // restored authoritatively from the published durable checkpoint.
        let mut control = tiny_bert_vulkan_graph(device.clone())?;
        control.load_lora_adapter_for_training(&published)?;
        let restored = control.load_lora_optimizer_state(&published)?;
        assert_eq!(restored.lr.to_bits(), hyper.lr.to_bits());
        assert_eq!(restored.beta1.to_bits(), hyper.beta1.to_bits());
        assert_eq!(restored.beta2.to_bits(), hyper.beta2.to_bits());
        assert_eq!(restored.eps.to_bits(), hyper.eps.to_bits());
        assert_eq!(restored.weight_decay.to_bits(), hyper.weight_decay.to_bits());
        assert_eq!(control.step(), 2);
        assert_eq!(
            control.forward_logits(&ids, &mask)?,
            resident.forward_logits(&ids, &mask)?
        );

        // Three continuation steps must match bit for bit.
        let mut resident_losses = Vec::new();
        let mut control_losses = Vec::new();
        for _ in 0..3 {
            resident_losses.push(
                resident
                    .train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?
                    .loss,
            );
            control_losses.push(
                control
                    .train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?
                    .loss,
            );
        }
        for (resident_loss, control_loss) in resident_losses.iter().zip(&control_losses) {
            assert_eq!(
                resident_loss.to_bits(),
                control_loss.to_bits(),
                "resident continuation loss differs from durable restore control"
            );
        }
        assert_eq!(resident.step(), 5);
        assert_eq!(control.step(), 5);
        assert_eq!(
            resident.forward_logits(&ids, &mask)?,
            control.forward_logits(&ids, &mask)?
        );

        // Exported adapters and optimizer state (moments and counters) must be
        // byte-identical between the resident and restored-control paths.
        let resident_final = root.0.join("resident-final");
        let control_final = root.0.join("control-final");
        resident.save_lora_training_checkpoint(&resident_final, hyper)?;
        control.save_lora_training_checkpoint(&control_final, hyper)?;
        assert_eq!(
            checkpoint_file_bytes(&resident_final)?,
            checkpoint_file_bytes(&control_final)?
        );

        // A checkpoint exported from the resident path restores exactly into a
        // fresh graph and continues bit-identically.
        let mut fresh = tiny_bert_vulkan_graph(device.clone())?;
        fresh.load_lora_adapter_for_training(&resident_final)?;
        fresh.load_lora_optimizer_state(&resident_final)?;
        assert_eq!(fresh.step(), 5);
        assert_eq!(
            fresh.forward_logits(&ids, &mask)?,
            resident.forward_logits(&ids, &mask)?
        );
        let resident_next =
            resident.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        let fresh_next =
            fresh.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        assert_eq!(resident_next.step, 6);
        assert_eq!(fresh_next.step, 6);
        assert_eq!(resident_next.loss.to_bits(), fresh_next.loss.to_bits());
        assert_eq!(
            resident.forward_logits(&ids, &mask)?,
            fresh.forward_logits(&ids, &mask)?
        );
        Ok(())
    }

    #[test]
    fn resident_continuation_refuses_replaced_corrupted_and_step_changed_checkpoints() -> Result<()>
    {
        use crate::training_session::{
            checkpoint_content_identity, durable_continuation_compatible, CommittedCheckpoint,
            ContinuationRequest,
        };
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let hyper = hyper_params();
        let caps_bert = tiny_bert_vulkan_graph(device.clone())?;
        let caps = crate::training_capability::training_capability(&caps_bert.config);
        let ids = [3u32, 14, 7, 9, 4, 15, 6, 2];
        let mask = [1.0f32; 8];
        let mut targets = [u32::MAX; 8];
        let mut weights = [0.0f32; 8];
        for (position, original) in [(1usize, 12u32), (3, 18), (5, 20)] {
            targets[position] = original;
            weights[position] = 1.0;
        }
        let batch = ProductionTextBatch {
            input_ids: &ids,
            token_type_ids: None,
            targets: &targets,
            attention_mask: &mask,
            loss_weights: &weights,
        };
        let new_graph = || -> Result<VulkanTransformer> {
            let mut graph = tiny_bert_vulkan_graph(device.clone())?;
            graph.set_dropout_seed(4242);
            let mut lora =
                VulkanTransformerLoraConfig::causal_lm(2, 4, caps.lora_targets.clone(), false)?;
            lora.task_type = "FEATURE_EXTRACTION".into();
            assert!(graph.enable_lora(lora, 42)? > 0);
            Ok(graph)
        };

        // Publish a checkpoint from a resident graph after two steps.
        let mut resident = new_graph()?;
        for _ in 0..2 {
            resident.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        }
        let root = Scratch(unique_dir("lxxviii-replacement"));
        fs::create_dir_all(&root.0)?;
        let checkpoint = root.0.join("published");
        resident.save_lora_training_checkpoint(&checkpoint, hyper)?;
        let identity = checkpoint_content_identity(&checkpoint)?;
        let state_key = "dataset-field-batch-state";
        let epoch = resident.base_mutation_epoch();
        let committed = CommittedCheckpoint {
            content_identity: identity.clone(),
            complete_content: true,
            step: 2,
            state_key: state_key.to_owned(),
            base_mutation_epoch: epoch,
        };
        let request = ContinuationRequest {
            checkpoint_identity: &identity,
            state_key,
            step: 2,
        };
        assert!(durable_continuation_compatible(
            Some(&committed),
            Some(state_key),
            2,
            epoch,
            false,
            &request
        ));

        // Replace the checkpoint at the same path with a different valid
        // checkpoint (three steps, different adapter and optimizer tensors).
        let mut replacement_source = tiny_bert_vulkan_graph(device.clone())?;
        replacement_source.set_dropout_seed(4242);
        replacement_source.load_lora_adapter_for_training(&checkpoint)?;
        replacement_source.load_lora_optimizer_state(&checkpoint)?;
        replacement_source
            .train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        assert_eq!(replacement_source.step(), 3);
        let replacement_dir = root.0.join("replacement");
        replacement_source.save_lora_training_checkpoint(&replacement_dir, hyper)?;
        fs::remove_dir_all(&checkpoint)?;
        fs::create_dir(&checkpoint)?;
        for entry in fs::read_dir(&replacement_dir)? {
            let entry = entry?;
            fs::copy(entry.path(), checkpoint.join(entry.file_name()))?;
        }
        let replaced_identity = checkpoint_content_identity(&checkpoint)?;
        assert_ne!(replaced_identity, identity);

        // The old committed identity no longer authorizes reuse of the path.
        let replaced_request = ContinuationRequest {
            checkpoint_identity: &replaced_identity,
            state_key,
            step: 2,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(state_key),
            2,
            epoch,
            false,
            &replaced_request
        ));
        // Changed optimizer step and adapter content reject exact reuse.
        let step_request = ContinuationRequest {
            checkpoint_identity: &replaced_identity,
            state_key,
            step: 3,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(state_key),
            2,
            epoch,
            false,
            &step_request
        ));
        let other_state = ContinuationRequest {
            checkpoint_identity: &replaced_identity,
            state_key: "changed-dataset-position-or-config",
            step: 3,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed),
            Some(state_key),
            2,
            epoch,
            false,
            &other_state
        ));
        // If the replacement itself was published and committed at step 3 it
        // is valid; a leftover base mutation still refuses exact continuation.
        let committed_replaced = CommittedCheckpoint {
            content_identity: replaced_identity.clone(),
            complete_content: true,
            step: 3,
            state_key: state_key.to_owned(),
            base_mutation_epoch: epoch,
        };
        assert!(durable_continuation_compatible(
            Some(&committed_replaced),
            Some(state_key),
            3,
            epoch,
            false,
            &step_request
        ));
        assert!(!durable_continuation_compatible(
            Some(&committed_replaced),
            Some(state_key),
            3,
            epoch + 1,
            false,
            &step_request
        ));

        // Authoritative restoration from the replacement matches the source.
        let mut restored = tiny_bert_vulkan_graph(device.clone())?;
        restored.set_dropout_seed(4242);
        restored.load_lora_adapter_for_training(&checkpoint)?;
        let restored_hyper = restored.load_lora_optimizer_state(&checkpoint)?;
        assert_eq!(restored.step(), 3);
        assert_eq!(restored_hyper.lr.to_bits(), hyper.lr.to_bits());
        assert_eq!(
            restored.forward_logits(&ids, &mask)?,
            replacement_source.forward_logits(&ids, &mask)?
        );
        let restored_next =
            restored.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        let source_next = replacement_source
            .train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        assert_eq!(restored_next.step, 4);
        assert_eq!(source_next.step, 4);
        assert_eq!(restored_next.loss.to_bits(), source_next.loss.to_bits());
        assert_eq!(
            restored.forward_logits(&ids, &mask)?,
            replacement_source.forward_logits(&ids, &mask)?
        );

        // Corrupted replacement: a missing adapter shard changes the identity
        // and authoritative restoration rejects the directory.
        let corrupt = root.0.join("corrupt");
        fs::create_dir_all(&corrupt)?;
        for entry in fs::read_dir(&checkpoint)? {
            let entry = entry?;
            fs::copy(entry.path(), corrupt.join(entry.file_name()))?;
        }
        fs::remove_file(corrupt.join(VULKAN_TRANSFORMER_ADAPTER_WEIGHTS_FILENAME))?;
        let corrupt_identity = checkpoint_content_identity(&corrupt)?;
        assert_ne!(corrupt_identity, replaced_identity);
        let corrupt_request = ContinuationRequest {
            checkpoint_identity: &corrupt_identity,
            state_key,
            step: 3,
        };
        assert!(!durable_continuation_compatible(
            Some(&committed_replaced),
            Some(state_key),
            3,
            epoch,
            false,
            &corrupt_request
        ));
        let mut fresh = tiny_bert_vulkan_graph(device.clone())?;
        fresh.set_dropout_seed(4242);
        assert!(fresh.load_lora_adapter_for_training(&corrupt).is_err());
        Ok(())
    }

    #[test]
    fn lora_checkpoint_rejects_changed_optimizer_membership_and_digest_binding() -> Result<()> {
        use safetensors::{serialize_to_file, tensor::TensorView, SafeTensors};
        use sha2::{Digest, Sha256};
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let hyper = hyper_params();
        let caps_bert = tiny_bert_vulkan_graph(device.clone())?;
        let caps = crate::training_capability::training_capability(&caps_bert.config);
        let ids = [3u32, 14, 7, 9, 4, 15, 6, 2];
        let mask = [1.0f32; 8];
        let mut targets = [u32::MAX; 8];
        let mut weights = [0.0f32; 8];
        for (position, original) in [(1usize, 12u32), (3, 18), (5, 20)] {
            targets[position] = original;
            weights[position] = 1.0;
        }
        let batch = ProductionTextBatch {
            input_ids: &ids,
            token_type_ids: None,
            targets: &targets,
            attention_mask: &mask,
            loss_weights: &weights,
        };
        let mut resident = tiny_bert_vulkan_graph(device.clone())?;
        resident.set_dropout_seed(4242);
        let mut lora =
            VulkanTransformerLoraConfig::causal_lm(2, 4, caps.lora_targets.clone(), false)?;
        lora.task_type = "FEATURE_EXTRACTION".into();
        assert!(resident.enable_lora(lora, 42)? > 0);
        for _ in 0..2 {
            resident.train_production_step(ProductionTrainingObjective::MaskedLm, &batch, hyper)?;
        }
        let root = Scratch(unique_dir("lora-membership"));
        fs::create_dir_all(&root.0)?;
        let base = root.0.join("base");
        resident.save_lora_training_checkpoint(&base, hyper)?;
        let optimizer = "hierarchos_adapter_optimizer.safetensors";
        assert!(base.join(optimizer).is_file());
        let mut restored = tiny_bert_vulkan_graph(device.clone())?;
        restored.set_dropout_seed(4242);
        restored.load_lora_adapter_for_training(&base)?;
        let restored_hyper = restored.load_lora_optimizer_state(&base)?;
        assert_eq!(restored.step(), 2);
        assert_eq!(restored_hyper.lr.to_bits(), hyper.lr.to_bits());
        let copy = |name: &str| -> Result<PathBuf> {
            let target = root.0.join(name);
            fs::create_dir_all(&target)?;
            for entry in fs::read_dir(&base)? {
                let entry = entry?;
                fs::copy(entry.path(), target.join(entry.file_name()))?;
            }
            Ok(target)
        };
        // Missing required adapter weights reject adapter restoration.
        let missing = copy("missing-adapter")?;
        fs::remove_file(missing.join(VULKAN_TRANSFORMER_ADAPTER_WEIGHTS_FILENAME))?;
        let mut fresh = tiny_bert_vulkan_graph(device.clone())?;
        assert!(fresh.load_lora_adapter_for_training(&missing).is_err());
        // Missing optimizer member rejects optimizer restoration.
        let no_optimizer = copy("missing-optimizer")?;
        fs::remove_file(no_optimizer.join(optimizer))?;
        let mut fresh = tiny_bert_vulkan_graph(device.clone())?;
        fresh.set_dropout_seed(4242);
        fresh.load_lora_adapter_for_training(&no_optimizer)?;
        assert!(fresh.load_lora_optimizer_state(&no_optimizer).is_err());
        // Changed optimizer tensor membership (one tensor removed) rejects.
        let changed = copy("changed-membership")?;
        let bytes = fs::read(changed.join(optimizer))?;
        let parsed = SafeTensors::deserialize(&bytes)?;
        let metadata = SafeTensors::read_metadata(&bytes)?.1.metadata().clone();
        let mut names = parsed.names();
        names.sort();
        assert!(names.len() > 1, "optimizer checkpoint has one tensor");
        names.remove(0);
        let views = names
            .iter()
            .map(|name| (*name, parsed.tensor(name).unwrap()))
            .collect::<Vec<(&str, TensorView)>>();
        serialize_to_file(views, metadata, &changed.join(optimizer))?;
        let mut fresh = tiny_bert_vulkan_graph(device.clone())?;
        fresh.set_dropout_seed(4242);
        fresh.load_lora_adapter_for_training(&changed)?;
        fresh
            .load_lora_optimizer_state(&changed)
            .expect_err("removed optimizer tensor must be rejected");
        // Changed adapter digest recorded in the optimizer metadata rejects.
        let bound = copy("changed-binding")?;
        let adapter = fs::read(base.join(VULKAN_TRANSFORMER_ADAPTER_WEIGHTS_FILENAME))?;
        let digest = Sha256::digest(&adapter);
        let adapter_hex = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let opt_path = bound.join(optimizer);
        let mut opt = fs::read(&opt_path)?;
        let needle = adapter_hex.as_bytes();
        let pos = opt
            .windows(needle.len())
            .position(|window| window == needle)
            .context("optimizer metadata does not carry the adapter SHA-256")?;
        opt[pos] = if opt[pos] == b'0' { b'1' } else { b'0' };
        fs::write(&opt_path, opt)?;
        let mut fresh = tiny_bert_vulkan_graph(device.clone())?;
        fresh.set_dropout_seed(4242);
        fresh.load_lora_adapter_for_training(&bound)?;
        let error = fresh
            .load_lora_optimizer_state(&bound)
            .expect_err("changed adapter digest binding must be rejected");
        let text = format!("{error:#}").to_lowercase();
        assert!(
            text.contains("adapter") || text.contains("mismatch"),
            "{text}"
        );
        Ok(())
    }

    fn checkpoint_file_bytes(directory: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut files = BTreeMap::new();
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                files.insert(
                    entry.file_name().to_string_lossy().into_owned(),
                    fs::read(entry.path())?,
                );
            }
        }
        Ok(files)
    }

    fn build_tiny_qwen4_checkpoint_package(
        device: VulkanDevice,
        package: &Path,
    ) -> Result<()> {
        let fixture = tiny_qwen4_peft_vulkan_graph(device)?;
        let expected = fixture.hf_parameter_tensors()?;
        let ple_name = "model.layers.0.ple.ple_embedding.ngram_embedding.weight".to_owned();
        let ple_shape = vec![11usize, 4usize];
        let ple_values = (0..44usize)
            .map(|index| 0.125_f32 + index as f32 * 0.05)
            .collect::<Vec<_>>();
        let mut owned = expected
            .iter()
            .map(|(name, (shape, values))| {
                (
                    name.clone(),
                    shape.clone(),
                    Dtype::F32,
                    f32_le_bytes(values),
                )
            })
            .collect::<Vec<_>>();
        owned.push((
            ple_name,
            ple_shape,
            Dtype::F32,
            f32_le_bytes(&ple_values),
        ));
        let views = owned
            .iter()
            .map(|(name, shape, dtype, bytes)| {
                Ok((
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes.as_slice())?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        fs::create_dir_all(package)?;
        fs::write(
            package.join("config.json"),
            serde_json::to_vec_pretty(&tiny_qwen4_exp_config())?,
        )?;
        serialize_to_file(views, None, &package.join(GPT2_SAFETENSORS_FILENAME))?;
        Ok(())
    }

    fn load_tiny_qwen4_checkpoint_graph(
        device: VulkanDevice,
        package: &Path,
    ) -> Result<VulkanTransformer> {
        VulkanTransformer::from_hf_package(device, package, 1, 4)
    }

    fn qwen4_train_step(
        graph: &mut VulkanTransformer,
        ids: &[u32; 4],
        targets: &[u32; 4],
        hyper: AdamWHyperParams,
    ) -> Result<f32> {
        let mask = [1.0f32; 4];
        let batch = ProductionTextBatch {
            input_ids: ids,
            token_type_ids: None,
            targets,
            attention_mask: &mask,
            loss_weights: &mask,
        };
        Ok(graph
            .train_production_step(ProductionTrainingObjective::CausalLm, &batch, hyper)?
            .loss)
    }

    fn qwen4_sparse_state(
        graph: &VulkanTransformer,
    ) -> Result<std::sync::MutexGuard<'_, Qwen4SparseEmbeddingState>> {
        let ple = graph
            .layers
            .first()
            .and_then(|layer| layer.qwen4_ple.as_ref())
            .context("Qwen4 test graph has no PLE layer")?;
        ple.sparse_embedding_state
            .lock()
            .map_err(|_| anyhow::anyhow!("Qwen4 sparse PLE state mutex poisoned"))
    }

    fn assert_parameter_maps_equal_bits(
        left: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        right: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        context: &str,
    ) {
        assert_eq!(
            left.keys().collect::<Vec<_>>(),
            right.keys().collect::<Vec<_>>(),
            "{context} parameter names differ"
        );
        for (name, (left_shape, x)) in left {
            let (right_shape, y) = &right[name];
            assert_eq!(left_shape, right_shape, "{context} {name} shape differs");
            assert_eq!(x.len(), y.len(), "{context} {name} length differs");
            for (index, (a, b)) in x.iter().zip(y).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{context} {name}[{index}] bits differ"
                );
            }
        }
    }

    fn assert_qwen4_sparse_state_equal(
        left: &Qwen4SparseEmbeddingState,
        right: &Qwen4SparseEmbeddingState,
    ) -> Result<()> {
        assert_eq!(left.rows.len(), right.rows.len(), "sparse row count");
        assert_eq!(
            left.rows.keys().collect::<Vec<_>>(),
            right.rows.keys().collect::<Vec<_>>(),
            "sparse row identities"
        );
        for (row_id, a) in &left.rows {
            let b = &right.rows[row_id];
            assert_eq!(a.history_index, b.history_index, "row {row_id} history index");
            for (name, x, y) in [
                ("values", &a.values, &b.values),
                ("exp_avg", &a.exp_avg, &b.exp_avg),
                ("exp_avg_sq", &a.exp_avg_sq, &b.exp_avg_sq),
            ] {
                assert_eq!(x.len(), y.len(), "row {row_id} {name} width");
                let left_bits = x.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                let right_bits = y.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                assert_eq!(left_bits, right_bits, "row {row_id} {name} bits");
            }
        }
        assert_eq!(left.history.len(), right.history.len(), "PLE history length");
        for (a, b) in left.history.iter().zip(&right.history) {
            assert_eq!(a.step, b.step, "PLE history step");
            assert_eq!(
                hyper_array(a.hyper).map(f32::to_bits),
                hyper_array(b.hyper).map(f32::to_bits),
                "PLE history hyper"
            );
        }
        assert_eq!(left.current_row_ids, right.current_row_ids);
        assert_eq!(
            left.untouched_decay.to_bits(),
            right.untouched_decay.to_bits(),
            "PLE untouched decay bits"
        );
        Ok(())
    }

    #[test]
    fn qwen4_sparse_ple_checkpoint_restores_complete_lazy_optimizer_state() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let root = Scratch(unique_dir("qwen4-checkpoint"));
        fs::create_dir_all(&root.0)?;
        let package = root.0.join("package");
        build_tiny_qwen4_checkpoint_package(device.clone(), &package)?;
        let hyper = [
            AdamWHyperParams {
                lr: 1.0e-2,
                beta1: 0.9,
                beta2: 0.99,
                eps: 1.0e-8,
                weight_decay: 0.05,
            },
            AdamWHyperParams {
                lr: 5.0e-3,
                beta1: 0.9,
                beta2: 0.99,
                eps: 1.0e-8,
                weight_decay: 0.075,
            },
            AdamWHyperParams {
                lr: 2.0e-3,
                beta1: 0.8,
                beta2: 0.98,
                eps: 1.0e-7,
                weight_decay: 0.1,
            },
            AdamWHyperParams {
                lr: 1.0e-3,
                beta1: 0.8,
                beta2: 0.98,
                eps: 1.0e-7,
                weight_decay: 0.12,
            },
        ];
        let batches = [
            ([3u32, 7, 3, 12], [7u32, 3, 12, 5]),
            ([5, 21, 5, 7], [21, 5, 7, 3]),
            ([2, 2, 30, 9], [2, 30, 9, 3]),
            ([7, 14, 21, 14], [14, 21, 14, 7]),
        ];
        let mut uninterrupted = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        uninterrupted.set_dropout_seed(0x5144);
        let mut partial = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        partial.set_dropout_seed(0x5144);

        // Steps 1 and 2 with different batches and changing LR/WD.
        for step in 0..2 {
            let direct = qwen4_train_step(
                &mut uninterrupted,
                &batches[step].0,
                &batches[step].1,
                hyper[step],
            )?;
            let other = qwen4_train_step(
                &mut partial,
                &batches[step].0,
                &batches[step].1,
                hyper[step],
            )?;
            assert_eq!(direct.to_bits(), other.to_bits(), "step {}", step + 1);
        }
        {
            let state = qwen4_sparse_state(&partial)?;
            assert!(!state.rows.is_empty(), "Qwen4 PLE materialized no rows");
            assert_eq!(state.history.len(), 2);
            assert_eq!(
                state.history.iter().map(|entry| entry.step).collect::<Vec<_>>(),
                vec![1, 2]
            );
            assert!(
                state
                    .rows
                    .values()
                    .any(|row| row.history_index < state.history.len()),
                "expected an untouched lazy row to remain behind the history head"
            );
            assert!(
                state
                    .rows
                    .values()
                    .any(|row| row.history_index == state.history.len()),
                "expected a row updated at the latest step"
            );
            assert!(state.current_row_ids.is_empty());
            let expected_decay = ((1.0f32 - hyper[0].lr * hyper[0].weight_decay)
                * (1.0f32 - hyper[1].lr * hyper[1].weight_decay))
                .to_bits();
            assert_eq!(
                state.untouched_decay.to_bits(),
                expected_decay,
                "untouched decay history mismatch"
            );
        }
        let resident_before = partial.hf_parameter_tensors()?;
        assert_parameter_maps_equal_bits(
            &uninterrupted.hf_parameter_tensors()?,
            &resident_before,
            "pre-save",
        );
        {
            let left = qwen4_sparse_state(&uninterrupted)?;
            let right = qwen4_sparse_state(&partial)?;
            assert_qwen4_sparse_state_equal(&left, &right)?;
        }

        // Save at step 2 and restore into a fresh graph.
        let saved = root.0.join("step-2");
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("qwen4-dataset", 16, 2, 0),
            hyper_array(hyper[1]),
        );
        options.rng.dropout_seed = partial.dropout_seed();
        options.base_model_identity = Some("tiny-qwen4-base".into());
        options.chunk_elements = 5;
        options.shard_bytes = 128;
        let summary = partial.save_full_training_checkpoint(&saved, &options, |_| Ok(()))?;
        assert_eq!(summary.manifest.optimizer_step, 2);
        assert_eq!(summary.manifest.schema, 1);
        assert_eq!(summary.manifest.format, "hierarchos-full-training-v1");
        assert_eq!(
            summary.manifest.extensions,
            vec![QWEN4_SPARSE_PLE_EXTENSION.to_owned()]
        );
        let ple_manifest = summary
            .manifest
            .qwen4_sparse_ple
            .as_ref()
            .context("Qwen4 manifest lost its sparse PLE extension")?;
        assert_eq!(ple_manifest.version, QWEN4_SPARSE_PLE_EXTENSION_VERSION);
        assert_eq!(ple_manifest.layers.len(), 1);
        let layer = &ple_manifest.layers[0];
        assert_eq!(layer.layer, 0);
        assert_eq!(layer.parameter, "layers.0.ple.sparse_embedding");
        assert_eq!(
            layer.embedding_name,
            "model.layers.0.ple.ple_embedding.ngram_embedding.weight"
        );
        assert_eq!(layer.row_width, 4);
        assert_eq!(layer.ngram_heads, 1);
        assert_eq!(layer.total_vocab_size, 11);
        assert_eq!(layer.row_count as usize, qwen4_sparse_state(&partial)?.rows.len());
        assert_eq!(layer.history.len(), 2);
        assert_eq!(layer.history[1].hyper, hyper_array(hyper[1]));
        assert!(saved.join(&layer.file).is_file());
        assert_eq!(sha256_file(&saved.join(&layer.file))?, layer.sha256);
        assert_eq!(fs::metadata(saved.join(&layer.file))?.len(), layer.bytes);
        let read_back = read_full_training_manifest(&saved)?;
        assert_eq!(
            read_back.base_model_identity.as_deref(),
            Some("tiny-qwen4-base")
        );
        assert_eq!(read_back.dataset.identity, "qwen4-dataset");

        let expectation = FullCheckpointExpectation {
            dataset_identity: Some("qwen4-dataset".into()),
            hyper: Some(hyper_array(hyper[1])),
            base_model_identity: Some("tiny-qwen4-base".into()),
            optimizer_step: Some(2),
        };
        let mut restored = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        let loaded = restored.load_full_training_checkpoint(&saved, &expectation, |_| Ok(()))?;
        assert_eq!(loaded.manifest.optimizer_step, 2);
        assert_eq!(restored.step(), 2);
        assert_eq!(restored.dropout_seed(), partial.dropout_seed());
        assert_parameter_maps_equal_bits(
            &restored.hf_parameter_tensors()?,
            &resident_before,
            "restored",
        );
        {
            let direct = qwen4_sparse_state(&partial)?;
            let restored_state = qwen4_sparse_state(&restored)?;
            assert_qwen4_sparse_state_equal(&restored_state, &direct)?;
        }

        // Continue with changing LR/WD: rows touched in the first two steps,
        // rows first touched after resume and untouched rows must all replay
        // identically to uninterrupted execution.
        for step in 2..4 {
            let direct = qwen4_train_step(
                &mut uninterrupted,
                &batches[step].0,
                &batches[step].1,
                hyper[step],
            )?;
            let resumed = qwen4_train_step(
                &mut restored,
                &batches[step].0,
                &batches[step].1,
                hyper[step],
            )?;
            assert_eq!(
                resumed.to_bits(),
                direct.to_bits(),
                "resumed loss bits diverged at step {}",
                step + 1
            );
        }
        assert_eq!(uninterrupted.step(), 4);
        assert_eq!(restored.step(), 4);
        let a = uninterrupted.hf_parameter_tensors()?;
        let b = restored.hf_parameter_tensors()?;
        assert_parameter_maps_equal_bits(&a, &b, "post-resume");
        {
            let left = qwen4_sparse_state(&uninterrupted)?;
            let right = qwen4_sparse_state(&restored)?;
            assert_qwen4_sparse_state_equal(&left, &right)?;
            assert_eq!(
                left.history.iter().map(|entry| entry.step).collect::<Vec<_>>(),
                vec![1, 2, 3, 4]
            );
            for (entry, expected) in left.history.iter().zip(hyper.iter()) {
                assert_eq!(
                    hyper_array(entry.hyper).map(f32::to_bits),
                    hyper_array(*expected).map(f32::to_bits)
                );
            }
            assert!(
                left.rows
                    .values()
                    .any(|row| row.history_index < left.history.len()),
                "expected rows still untouched across later steps"
            );
        }
        // Canonical re-save must be byte-identical, including the sparse PLE payload.
        let direct_dir = root.0.join("resave-direct");
        let resumed_dir = root.0.join("resave-resumed");
        let mut resave = FullCheckpointOptions::new(
            TrainingDatasetState::new("qwen4-dataset", 16, 4, 0),
            hyper_array(hyper[3]),
        );
        resave.rng.dropout_seed = uninterrupted.dropout_seed();
        resave.base_model_identity = Some("tiny-qwen4-base".into());
        resave.chunk_elements = 5;
        resave.shard_bytes = 128;
        uninterrupted.save_full_training_checkpoint(&direct_dir, &resave, |_| Ok(()))?;
        restored.save_full_training_checkpoint(&resumed_dir, &resave, |_| Ok(()))?;
        let direct_files = checkpoint_file_bytes(&direct_dir)?;
        let resumed_files = checkpoint_file_bytes(&resumed_dir)?;
        assert_eq!(
            direct_files.keys().collect::<Vec<_>>(),
            resumed_files.keys().collect::<Vec<_>>()
        );
        for (name, bytes) in &direct_files {
            assert_eq!(
                bytes, &resumed_files[name],
                "canonical re-save differs for {name}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4_sparse_ple_checkpoint_rejects_missing_and_corrupt_state() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let root = Scratch(unique_dir("qwen4-reject"));
        fs::create_dir_all(&root.0)?;
        let package = root.0.join("package");
        build_tiny_qwen4_checkpoint_package(device.clone(), &package)?;
        let hyper = hyper_params();
        let mut graph = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        graph.set_dropout_seed(77);
        qwen4_train_step(&mut graph, &[3, 7, 3, 12], &[7, 3, 12, 5], hyper)?;
        let base = root.0.join("base");
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("qwen4-reject-dataset", 8, 1, 0),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = graph.dropout_seed();
        options.base_model_identity = Some("tiny-qwen4-base".into());
        graph.save_full_training_checkpoint(&base, &options, |_| Ok(()))?;
        let manifest = read_full_training_manifest(&base)?;
        let expectation = FullCheckpointExpectation {
            dataset_identity: Some("qwen4-reject-dataset".into()),
            hyper: Some(hyper_array(hyper)),
            base_model_identity: Some("tiny-qwen4-base".into()),
            optimizer_step: Some(1),
        };
        let expect_rejected = |directory: &Path,
                                expectation: &FullCheckpointExpectation,
                                needle: &str|
         -> Result<()> {
            let mut fresh = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
            let error = fresh
                .load_full_training_checkpoint(directory, expectation, |_| Ok(()))
                .expect_err("corrupt Qwen4 sparse PLE checkpoint must be rejected");
            assert!(
                format!("{error:#}").contains(needle),
                "expected error containing {needle:?}, got {error:#}"
            );
            assert_eq!(fresh.step(), 0, "failed restore must not advance the graph");
            Ok(())
        };

        // Missing expected base identity.
        let mut no_expectation_base = expectation.clone();
        no_expectation_base.base_model_identity = None;
        expect_rejected(&base, &no_expectation_base, "requires a base model identity")?;
        // Old manifest without the extension must not silently load PLE state.
        let no_extension = root.0.join("no-extension");
        copy_checkpoint(&base, &no_extension)?;
        let mut tampered = manifest.clone();
        tampered.extensions.clear();
        tampered.qwen4_sparse_ple = None;
        write_manifest(&no_extension, &tampered)?;
        expect_rejected(
            &no_extension,
            &expectation,
            "missing Qwen4 sparse PLE optimizer state",
        )?;
        // Missing PLE payload file.
        let missing_file = root.0.join("missing-ple");
        copy_checkpoint(&base, &missing_file)?;
        let ple_file = manifest
            .qwen4_sparse_ple
            .as_ref()
            .context("manifest missing PLE")?
            .layers[0]
            .file
            .clone();
        fs::remove_file(missing_file.join(&ple_file))?;
        expect_rejected(&missing_file, &expectation, "is missing")?;
        // Corrupted payload byte without updating the manifest checksum.
        let corrupt = root.0.join("corrupt-sha");
        copy_checkpoint(&base, &corrupt)?;
        let path = corrupt.join(&ple_file);
        let mut bytes = fs::read(&path)?;
        let last = bytes.len() - 1;
        bytes[last] ^= 0x5a;
        fs::write(&path, &bytes)?;
        expect_rejected(&corrupt, &expectation, "SHA-256 integrity")?;
        // Rewrite the payload and refresh the manifest checksum so structural
        // validation must catch duplicates, range errors, negative moments and
        // truncation.
        let rewrite = |label: &str, mutate: &dyn Fn(&mut Vec<u8>) -> Result<()>| -> Result<PathBuf> {
            let dir = root.0.join(label);
            copy_checkpoint(&base, &dir)?;
            let file_path = dir.join(&ple_file);
            let mut payload = fs::read(&file_path)?;
            mutate(&mut payload)?;
            fs::write(&file_path, &payload)?;
            let mut updated = manifest.clone();
            let layer = updated
                .qwen4_sparse_ple
                .as_mut()
                .context("manifest missing PLE")?
                .layers
                .first_mut()
                .context("manifest missing PLE layer")?;
            layer.sha256 = sha256_file(&file_path)?;
            write_manifest(&dir, &updated)?;
            Ok(dir)
        };
        let duplicate = rewrite("duplicate-row", &|payload| {
            assert!(payload.len() >= 28 + 128, "expected at least two PLE rows");
            let first = payload[28..36].to_vec();
            payload[28 + 64..28 + 72].copy_from_slice(&first);
            Ok(())
        })?;
        expect_rejected(&duplicate, &expectation, "duplicate or unordered")?;
        let out_of_range = rewrite("out-of-range-row", &|payload| {
            payload[28..36].copy_from_slice(&(11u64).to_le_bytes());
            Ok(())
        })?;
        expect_rejected(&out_of_range, &expectation, "outside the 11-row layout")?;
        let negative_moment = rewrite("negative-moment", &|payload| {
            // Header 28 + row header 16 + values 16 + exp_avg 16 = 76.
            payload[76..80].copy_from_slice(&(-1.0f32).to_le_bytes());
            Ok(())
        })?;
        expect_rejected(&negative_moment, &expectation, "invalid optimizer value")?;
        let truncated = root.0.join("truncated-ple");
        copy_checkpoint(&base, &truncated)?;
        let truncated_path = truncated.join(&ple_file);
        let bytes = fs::read(&truncated_path)?;
        fs::write(&truncated_path, &bytes[..bytes.len() - 1])?;
        expect_rejected(
            &truncated,
            &expectation,
            "truncated or has the wrong size",
        )?;
        // Lazy history must stay strictly increasing and within the step.
        let bad_history = root.0.join("bad-history");
        copy_checkpoint(&base, &bad_history)?;
        let mut updated = manifest.clone();
        let layer = updated
            .qwen4_sparse_ple
            .as_mut()
            .context("manifest missing PLE")?
            .layers
            .first_mut()
            .context("manifest missing PLE layer")?;
        layer.history.push(Qwen4SparsePleStep {
            step: 0,
            hyper: hyper_array(hyper),
        });
        write_manifest(&bad_history, &updated)?;
        expect_rejected(
            &bad_history,
            &expectation,
            "requires a complete 1..=1 history",
        )?;
        // Base and dataset identities stay bound.
        let mut wrong_dataset = expectation.clone();
        wrong_dataset.dataset_identity = Some("other-dataset".into());
        expect_rejected(&base, &wrong_dataset, "dataset identity mismatch")?;
        let mut wrong_base = expectation.clone();
        wrong_base.base_model_identity = Some("other-base".into());
        expect_rejected(&base, &wrong_base, "base model identity mismatch")?;
        Ok(())
    }

    #[test]
    fn full_checkpoint_publication_rejects_step_zero_and_keeps_weights_export() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let root = Scratch(unique_dir("step-zero"));
        fs::create_dir_all(&root.0)?;
        let hyper = hyper_params();
        let (ids, targets, mask) = gpt2_batch();

        // Single graph: fresh step-zero publication fails closed with no partial.
        let mut gpt = tiny_gpt2_vulkan_graph(device.clone())?;
        assert_eq!(gpt.step(), 0);
        let destination = root.0.join("gpt-step-zero");
        let options = FullCheckpointOptions::new(
            TrainingDatasetState::new("step-zero", 8, 0, 0),
            hyper_array(hyper),
        );
        let error = gpt
            .save_full_training_checkpoint(&destination, &options, |_| Ok(()))
            .expect_err("step-zero full checkpoint must be rejected");
        assert!(
            error
                .to_string()
                .contains("requires at least one completed optimizer step"),
            "{error:#}"
        );
        assert!(
            !destination.exists(),
            "rejected save published a checkpoint directory"
        );
        assert!(
            fs::read_dir(&root.0)?.filter_map(Result::ok).all(|entry| !entry
                .file_name()
                .to_string_lossy()
                .contains(".partial-")),
            "rejected save left a staging directory"
        );
        // Weights-only export remains available at step zero and carries no
        // optimizer manifest.
        let source = root.0.join("gpt-source");
        fs::create_dir_all(&source)?;
        fs::write(
            source.join("config.json"),
            serde_json::to_vec_pretty(&tiny_gpt2_config())?,
        )?;
        let weights_only = root.0.join("gpt-weights-only");
        gpt.export_hf_package(&source, &weights_only)?;
        assert!(weights_only.join(GPT2_SAFETENSORS_FILENAME).is_file());
        assert!(
            !weights_only
                .join(FULL_TRAINING_CHECKPOINT_MANIFEST_FILE)
                .exists(),
            "weights-only export must not carry an optimizer manifest"
        );
        // One completed step makes publication valid and resumable.
        gpt.train_step(&ids, &targets, &mask, &mask, hyper)?;
        let mut options_after = FullCheckpointOptions::new(
            TrainingDatasetState::new("step-zero", 8, 1, 0),
            hyper_array(hyper),
        );
        options_after.rng.dropout_seed = gpt.dropout_seed();
        options_after.base_model_identity = Some("tiny-gpt2-base".into());
        let valid = root.0.join("gpt-step-one");
        let saved = gpt.save_full_training_checkpoint(&valid, &options_after, |_| Ok(()))?;
        assert_eq!(saved.manifest.optimizer_step, 1);
        assert!(saved.manifest.tensors.contains_key("m.embedding.weight"));

        // Joint graph: fresh step-zero publication fails closed; inconsistent
        // joint counters are rejected; post-step publication succeeds.
        let mut bart_value = tiny_bart_config();
        bart_value["encoder_layers"] = serde_json::json!(1);
        bart_value["decoder_layers"] = serde_json::json!(1);
        bart_value["dropout"] = serde_json::json!(0.0);
        bart_value["attention_dropout"] = serde_json::json!(0.0);
        bart_value["activation_dropout"] = serde_json::json!(0.0);
        bart_value["scale_embedding"] = serde_json::json!(false);
        let package = root.0.join("bart-package");
        fs::create_dir_all(&package)?;
        write_tiny_bart_layout_checkpoint(&package, &bart_value, true, false)?;
        let mut model =
            VulkanSeq2SeqTransformer::from_hf_package(device.clone(), &package, 3, 5)?;
        assert_eq!(model.encoder().step(), 0);
        assert_eq!(model.decoder().step(), 0);
        let joint_options = FullCheckpointOptions::new(
            TrainingDatasetState::new("bart-zero", 2, 0, 0),
            hyper_array(hyper),
        );
        let joint_zero = root.0.join("bart-step-zero");
        let error = model
            .save_full_training_checkpoint(&joint_zero, &joint_options, |_| Ok(()))
            .expect_err("step-zero joint full checkpoint must be rejected");
        assert!(
            error
                .to_string()
                .contains("requires at least one completed optimizer step"),
            "{error:#}"
        );
        assert!(!joint_zero.exists());
        let source_ids = [3u32, 5, 1];
        let source_mask = [1.0f32, 1.0, 0.0];
        let decoder_ids = [0u32, 7, 8, 9, 10];
        let decoder_mask = [1.0f32; 5];
        let targets = [7u32, 8, 9, 10, 2];
        let weights = [1.0f32, 1.0, 1.0, 1.0, 0.0];
        let result = model.train_seq2seq_step(
            &source_ids,
            &source_mask,
            &decoder_ids,
            &decoder_mask,
            &targets,
            &weights,
            hyper,
        )?;
        assert_eq!(result.step, 1);
        assert_eq!(model.encoder().shared_embedding.optimizer_step(), 1);
        let mut joint_after = FullCheckpointOptions::new(
            TrainingDatasetState::new("bart-zero", 2, 1, 0),
            hyper_array(hyper),
        );
        joint_after.rng.dropout_seed = model.decoder().dropout_seed();
        let joint_valid = root.0.join("bart-step-one");
        let joint_saved = model.save_full_training_checkpoint(&joint_valid, &joint_after, |_| Ok(()))?;
        assert_eq!(joint_saved.manifest.optimizer_step, 1);
        // A joint graph with inconsistent optimizer counters fails closed.
        let decoder_step = model.decoder.step;
        model.encoder.step = decoder_step.saturating_sub(1);
        let mismatch = root.0.join("bart-mismatch");
        let error = model
            .save_full_training_checkpoint(&mismatch, &joint_after, |_| Ok(()))
            .expect_err("inconsistent joint optimizer counters must be rejected");
        assert!(
            error
                .to_string()
                .contains("encoder and decoder optimizer steps disagree"),
            "{error:#}"
        );
        assert!(!mismatch.exists());
        Ok(())
    }

    #[test]
    fn qwen4_sparse_ple_semantic_controls_enforce_complete_history_and_decay() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let root = Scratch(unique_dir("qwen4-semantic"));
        fs::create_dir_all(&root.0)?;
        let package = root.0.join("package");
        build_tiny_qwen4_checkpoint_package(device.clone(), &package)?;
        let hypers = [
            AdamWHyperParams {
                lr: 1.0e-2,
                beta1: 0.9,
                beta2: 0.99,
                eps: 1.0e-8,
                weight_decay: 0.05,
            },
            AdamWHyperParams {
                lr: 5.0e-3,
                beta1: 0.9,
                beta2: 0.99,
                eps: 1.0e-8,
                weight_decay: 0.075,
            },
            AdamWHyperParams {
                lr: 2.0e-3,
                beta1: 0.8,
                beta2: 0.98,
                eps: 1.0e-7,
                weight_decay: 0.1,
            },
        ];
        let batches = [
            ([3u32, 7, 3, 12], [7u32, 3, 12, 5]),
            ([5, 21, 5, 7], [21, 5, 7, 3]),
            ([2, 30, 9, 14], [30, 9, 14, 5]),
        ];
        let mut graph = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        graph.set_dropout_seed(0x5150);
        for step in 0..3 {
            qwen4_train_step(
                &mut graph,
                &batches[step].0,
                &batches[step].1,
                hypers[step],
            )?;
        }
        let base = root.0.join("base");
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("qwen4-semantic-dataset", 16, 3, 0),
            hyper_array(hypers[2]),
        );
        options.rng.dropout_seed = graph.dropout_seed();
        options.base_model_identity = Some("tiny-qwen4-base".into());
        options.chunk_elements = 5;
        options.shard_bytes = 128;
        let summary = graph.save_full_training_checkpoint(&base, &options, |_| Ok(()))?;
        let manifest = summary.manifest.clone();
        assert_eq!(manifest.optimizer_step, 3);
        let expectation = FullCheckpointExpectation {
            dataset_identity: Some("qwen4-semantic-dataset".into()),
            hyper: Some(hyper_array(hypers[2])),
            base_model_identity: Some("tiny-qwen4-base".into()),
            optimizer_step: Some(3),
        };
        let ple_file = manifest
            .qwen4_sparse_ple
            .as_ref()
            .context("manifest missing PLE extension")?
            .layers[0]
            .file
            .clone();
        let layer_manifest = manifest
            .qwen4_sparse_ple
            .clone()
            .context("manifest missing PLE extension")?;
        assert_eq!(layer_manifest.layers[0].history.len(), 3);
        assert_eq!(
            layer_manifest.layers[0]
                .history
                .iter()
                .map(|entry| entry.step)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );

        let baseline = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        let baseline_parameters = baseline.hf_parameter_tensors()?;
        let expect_rejected = |directory: &Path,
                                expectation: &FullCheckpointExpectation,
                                needle: &str|
         -> Result<()> {
            let mut fresh = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
            let error = fresh
                .load_full_training_checkpoint(directory, expectation, |_| Ok(()))
                .expect_err("invalid Qwen4 sparse PLE checkpoint must be rejected");
            assert!(
                format!("{error:#}").contains(needle),
                "expected error containing {needle:?}, got {error:#}"
            );
            assert_eq!(fresh.step(), 0, "failed restore must not advance the graph");
            assert_parameter_maps_equal_bits(
                &fresh.hf_parameter_tensors()?,
                &baseline_parameters,
                "failed restore",
            );
            let state = qwen4_sparse_state(&fresh)?;
            assert!(
                state.rows.is_empty() && state.history.is_empty(),
                "failed restore mutated sparse PLE state"
            );
            Ok(())
        };
        let manifest_case =
            |label: &str, mutate: &dyn Fn(&mut FullTrainingCheckpointManifest)| -> Result<PathBuf> {
                let dir = root.0.join(label);
                copy_checkpoint(&base, &dir)?;
                let mut updated = manifest.clone();
                mutate(&mut updated);
                write_manifest(&dir, &updated)?;
                Ok(dir)
            };

        // Complete-history invariant: missing first, middle and final entries.
        let case = manifest_case("history-missing-first", &|updated| {
            updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history
                .remove(0);
        })?;
        expect_rejected(&case, &expectation, "requires a complete 1..=3 history")?;
        let case = manifest_case("history-missing-middle", &|updated| {
            updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history
                .remove(1);
        })?;
        expect_rejected(&case, &expectation, "requires a complete 1..=3 history")?;
        let case = manifest_case("history-missing-final", &|updated| {
            updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history
                .pop();
        })?;
        expect_rejected(&case, &expectation, "requires a complete 1..=3 history")?;
        // Duplicate step.
        let case = manifest_case("history-duplicate", &|updated| {
            let history = &mut updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history;
            history[1].step = history[0].step;
        })?;
        expect_rejected(&case, &expectation, "expected step 2")?;
        // Out-of-order steps.
        let case = manifest_case("history-reordered", &|updated| {
            let history = &mut updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history;
            history.swap(1, 2);
        })?;
        expect_rejected(&case, &expectation, "expected step 2")?;
        // Step beyond the optimizer counter.
        let case = manifest_case("history-beyond-step", &|updated| {
            let history = &mut updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history;
            history[2].step = 99;
        })?;
        expect_rejected(&case, &expectation, "expected step 3")?;
        // Zero optimizer step is rejected before any payload read.
        let case = manifest_case("optimizer-step-zero", &|updated| {
            updated.optimizer_step = 0;
        })?;
        expect_rejected(&case, &expectation, "no completed optimizer step")?;
        // Tampered untouched decay (one ULP is enough).
        let case = manifest_case("decay-ulp", &|updated| {
            let layer = &mut updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0];
            layer.untouched_decay = f32::from_bits(layer.untouched_decay.to_bits() + 1);
        })?;
        expect_rejected(&case, &expectation, "stored untouched decay")?;
        let case = manifest_case("decay-zero", &|updated| {
            updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .untouched_decay = 0.5;
        })?;
        expect_rejected(&case, &expectation, "stored untouched decay")?;
        // JSON has no NaN or Infinity encoding, so a manifest that tries to
        // store a non-finite value is rejected while decoding the manifest.
        let case = manifest_case("decay-nonfinite-json-null", &|updated| {
            updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .untouched_decay = f32::NAN;
        })?;
        expect_rejected(&case, &expectation, "expected f32")?;
        let case = manifest_case("history-nonfinite-json-null", &|updated| {
            updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history[1]
                .hyper[0] = f32::INFINITY;
        })?;
        expect_rejected(&case, &expectation, "expected f32")?;
        // A finite but extreme learning rate and weight decay make the
        // exact FP32 decay replay overflow to -inf; the stored finite decay
        // must then be rejected by the semantic decay comparison.
        let case = manifest_case("history-overflowing-hyper", &|updated| {
            let entry = &mut updated
                .qwen4_sparse_ple
                .as_mut()
                .unwrap()
                .layers[0]
                .history[1];
            entry.hyper[0] = 3.0e38;
            entry.hyper[4] = 3.0e38;
        })?;
        expect_rejected(&case, &expectation, "disagrees with the value reconstructed")?;
        // Missing extension, missing base identity and unsafe archive member names.
        let case = manifest_case("extension-removed", &|updated| {
            updated.extensions.clear();
            updated.qwen4_sparse_ple = None;
        })?;
        expect_rejected(
            &case,
            &expectation,
            "missing Qwen4 sparse PLE optimizer state",
        )?;
        let case = manifest_case("base-identity-removed", &|updated| {
            updated.base_model_identity = None;
        })?;
        expect_rejected(&case, &expectation, "base model identity mismatch")?;
        let mut no_base_expectation = expectation.clone();
        no_base_expectation.base_model_identity = None;
        expect_rejected(&case, &no_base_expectation, "has no base model identity")?;
        let case = manifest_case("shard-name-traversal", &|updated| {
            updated.shards[0].file = "../escape.safetensors".into();
        })?;
        expect_rejected(
            &case,
            &expectation,
            "not a portable SafeTensors shard name",
        )?;
        // Duplicate layer declaration.
        let case = manifest_case("layer-duplicate", &|updated| {
            let layers = &mut updated.qwen4_sparse_ple.as_mut().unwrap().layers;
            let first = layers[0].clone();
            layers.push(first);
        })?;
        expect_rejected(&case, &expectation, "strictly ordered")?;

        // Payload mutations refresh the manifest checksum and size so the
        // semantic decoder, not the checksum, must reject them.
        let payload_case =
            |label: &str, mutate: &dyn Fn(&mut Vec<u8>)| -> Result<PathBuf> {
                let dir = root.0.join(label);
                copy_checkpoint(&base, &dir)?;
                let file_path = dir.join(&ple_file);
                let mut payload = fs::read(&file_path)?;
                mutate(&mut payload);
                fs::write(&file_path, &payload)?;
                let mut updated = manifest.clone();
                let layer = updated
                    .qwen4_sparse_ple
                    .as_mut()
                    .unwrap()
                    .layers
                    .first_mut()
                    .unwrap();
                layer.bytes = payload.len() as u64;
                layer.sha256 = sha256_file(&file_path)?;
                write_manifest(&dir, &updated)?;
                Ok(dir)
            };
        // Payload row header: first row starts at 28, row header is 16 bytes
        // and each of the three 4-wide FP32 planes is 16 bytes.
        let case = payload_case("row-history-index", &|payload| {
            payload[36..44].copy_from_slice(&(4u64).to_le_bytes());
        })?;
        expect_rejected(
            &case,
            &expectation,
            "lazy history index 4 exceeds 3 steps",
        )?;
        let case = payload_case("row-nan-values", &|payload| {
            payload[44..48].copy_from_slice(&f32::NAN.to_le_bytes());
        })?;
        expect_rejected(&case, &expectation, "invalid optimizer value")?;
        let case = payload_case("row-inf-moment", &|payload| {
            payload[60..64].copy_from_slice(&f32::INFINITY.to_le_bytes());
        })?;
        expect_rejected(&case, &expectation, "invalid optimizer value")?;
        let case = payload_case("row-negative-second-moment", &|payload| {
            payload[76..80].copy_from_slice(&(-0.5f32).to_le_bytes());
        })?;
        expect_rejected(&case, &expectation, "invalid optimizer value")?;
        let case = payload_case("row-duplicate-identity", &|payload| {
            let first = payload[28..36].to_vec();
            payload[28 + 64..36 + 64].copy_from_slice(&first);
        })?;
        expect_rejected(&case, &expectation, "duplicate or unordered row")?;
        let case = payload_case("row-out-of-range", &|payload| {
            payload[28..36].copy_from_slice(&(11u64).to_le_bytes());
        })?;
        expect_rejected(&case, &expectation, "outside the 11-row layout")?;
        let case = payload_case("payload-trailing-data", &|payload| {
            payload.push(0x7f);
        })?;
        expect_rejected(&case, &expectation, "byte size is invalid")?;
        // Truncated and unexpected trailing payload without a refreshed
        // manifest.
        let truncated = root.0.join("payload-truncated");
        copy_checkpoint(&base, &truncated)?;
        let truncated_path = truncated.join(&ple_file);
        let bytes = fs::read(&truncated_path)?;
        fs::write(&truncated_path, &bytes[..bytes.len() - 1])?;
        expect_rejected(
            &truncated,
            &expectation,
            "truncated or has the wrong size",
        )?;
        let trailing = root.0.join("payload-trailing");
        copy_checkpoint(&base, &trailing)?;
        let trailing_path = trailing.join(&ple_file);
        let mut bytes = fs::read(&trailing_path)?;
        bytes.push(0x11);
        fs::write(&trailing_path, &bytes)?;
        expect_rejected(
            &trailing,
            &expectation,
            "truncated or has the wrong size",
        )?;
        // Corrupt payload byte without refreshing the manifest checksum.
        let corrupt = root.0.join("payload-checksum");
        copy_checkpoint(&base, &corrupt)?;
        let corrupt_path = corrupt.join(&ple_file);
        let mut bytes = fs::read(&corrupt_path)?;
        let last = bytes.len() - 1;
        bytes[last] ^= 0x5a;
        fs::write(&corrupt_path, &bytes)?;
        expect_rejected(&corrupt, &expectation, "SHA-256 integrity")?;
        // Missing payload member.
        let missing = root.0.join("payload-missing");
        copy_checkpoint(&base, &missing)?;
        fs::remove_file(missing.join(&ple_file))?;
        expect_rejected(&missing, &expectation, "is missing")?;
        // Base, dataset and job-identity expectations stay bound even when the
        // checkpoint itself is internally valid.
        let mut wrong_dataset = expectation.clone();
        wrong_dataset.dataset_identity = Some("other-dataset".into());
        expect_rejected(&base, &wrong_dataset, "dataset identity mismatch")?;
        let mut wrong_base = expectation.clone();
        wrong_base.base_model_identity = Some("other-base".into());
        expect_rejected(&base, &wrong_base, "base model identity mismatch")?;
        let mut wrong_step = expectation.clone();
        wrong_step.optimizer_step = Some(2);
        expect_rejected(&base, &wrong_step, "optimizer step mismatch")?;
        let mut wrong_hyper = expectation.clone();
        wrong_hyper.hyper = Some(hyper_array(hypers[0]));
        expect_rejected(&base, &wrong_hyper, "optimizer configuration mismatch")?;
        // The valid checkpoint still restores exactly after all negative cases.
        let mut good = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        let loaded = good.load_full_training_checkpoint(&base, &expectation, |_| Ok(()))?;
        assert_eq!(loaded.manifest.optimizer_step, 3);
        assert_eq!(good.step(), 3);
        Ok(())
    }

    #[test]
    fn checkpoint_archive_contract_is_authoritative_and_fail_closed() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let root = Scratch(unique_dir("archive-contract"));
        fs::create_dir_all(&root.0)?;
        let hyper = hyper_params();
        let (ids, targets, mask) = gpt2_batch();
        let mut gpt = tiny_gpt2_vulkan_graph(device.clone())?;
        gpt.train_step(&ids, &targets, &mask, &mask, hyper)?;
        let saved = root.0.join("gpt");
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("archive-dataset", 8, 1, 0),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = gpt.dropout_seed();
        options.base_model_identity = Some("tiny-gpt2-base".into());
        options.chunk_elements = 7;
        options.shard_bytes = 128;
        let summary = gpt.save_full_training_checkpoint(&saved, &options, |_| Ok(()))?;
        let manifest = summary.manifest;
        assert!(
            manifest.shards.len() > 1,
            "archive contract test needs a sharded checkpoint"
        );
        let members = full_training_checkpoint_archive_members(&manifest)?;
        let names = members
            .iter()
            .map(|member| member.name.clone())
            .collect::<Vec<_>>();
        assert_eq!(names[0], FULL_TRAINING_CHECKPOINT_MANIFEST_FILE);
        assert_eq!(
            names.len(),
            1 + manifest.shards.len() + manifest
                .qwen4_sparse_ple
                .as_ref()
                .map_or(0, |extension| extension.layers.len())
        );
        let archive = root.0.join("gpt-archive");
        fs::create_dir_all(&archive)?;
        for name in &names {
            fs::copy(saved.join(name), archive.join(name))?;
        }
        let validated = validate_full_training_checkpoint_archive_directory(&archive, true)?;
        assert_eq!(validated.shards, manifest.shards);

        // Undeclared member.
        fs::write(archive.join("unexpected.bin"), b"x")?;
        let error =
            validate_full_training_checkpoint_archive_directory(&archive, true).unwrap_err();
        assert!(
            format!("{error:#}").contains("undeclared checkpoint archive member unexpected.bin"),
            "{error:#}"
        );
        fs::remove_file(archive.join("unexpected.bin"))?;
        // Missing required member.
        let shard = manifest.shards[0].file.clone();
        fs::remove_file(archive.join(&shard))?;
        let error =
            validate_full_training_checkpoint_archive_directory(&archive, true).unwrap_err();
        assert!(
            format!("{error:#}").contains("missing required member"),
            "{error:#}"
        );
        fs::copy(saved.join(&shard), archive.join(&shard))?;
        // Same-length corruption passes membership but fails digest verification.
        let mut bytes = fs::read(archive.join(&shard))?;
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(archive.join(&shard), &bytes)?;
        validate_full_training_checkpoint_archive_directory(&archive, false)?;
        let error =
            validate_full_training_checkpoint_archive_directory(&archive, true).unwrap_err();
        assert!(
            format!("{error:#}").contains("failed SHA-256 integrity verification"),
            "{error:#}"
        );
        fs::copy(saved.join(&shard), archive.join(&shard))?;
        // Directory members must be regular files, never directories or links.
        fs::create_dir(archive.join("nested"))?;
        let error =
            validate_full_training_checkpoint_archive_directory(&archive, false).unwrap_err();
        assert!(
            format!("{error:#}").contains("is not a regular file"),
            "{error:#}"
        );
        fs::remove_dir(archive.join("nested"))?;
        // Shard names are validated before any path join.
        let unsafe_dir = root.0.join("gpt-unsafe-name");
        copy_checkpoint(&saved, &unsafe_dir)?;
        let mut tampered = manifest.clone();
        tampered.shards[0].file = "../escape.safetensors".into();
        write_manifest(&unsafe_dir, &tampered)?;
        let error = read_full_training_manifest(&unsafe_dir).unwrap_err();
        assert!(
            format!("{error:#}").contains("not a portable SafeTensors shard name"),
            "{error:#}"
        );
        // Duplicate shard declarations are rejected by the contract.
        let mut duplicate = manifest.clone();
        let clone = duplicate.shards[0].clone();
        duplicate.shards.push(clone);
        let error = full_training_checkpoint_archive_members(&duplicate).unwrap_err();
        assert!(
            format!("{error:#}").contains("more than once"),
            "{error:#}"
        );

        // Qwen4-Exp: the extension payload is part of the same contract.
        let package = root.0.join("qwen4-package");
        build_tiny_qwen4_checkpoint_package(device.clone(), &package)?;
        let mut qwen = load_tiny_qwen4_checkpoint_graph(device.clone(), &package)?;
        qwen.set_dropout_seed(91);
        qwen4_train_step(&mut qwen, &[3, 7, 3, 12], &[7, 3, 12, 5], hyper)?;
        let qdir = root.0.join("qwen4");
        let mut qoptions = FullCheckpointOptions::new(
            TrainingDatasetState::new("archive-qwen4", 8, 1, 0),
            hyper_array(hyper),
        );
        qoptions.rng.dropout_seed = qwen.dropout_seed();
        qoptions.base_model_identity = Some("tiny-qwen4-base".into());
        let qsummary = qwen.save_full_training_checkpoint(&qdir, &qoptions, |_| Ok(()))?;
        let qmanifest = qsummary.manifest;
        let qmembers = full_training_checkpoint_archive_members(&qmanifest)?;
        let qnames = qmembers
            .iter()
            .map(|member| member.name.clone())
            .collect::<Vec<_>>();
        let ple_file = qnames
            .iter()
            .find(|name| name.starts_with("qwen4-ple-layer-"))
            .cloned()
            .context("PLE payload missing from authoritative archive contract")?;
        let qarchive = root.0.join("qwen4-archive");
        fs::create_dir_all(&qarchive)?;
        for name in &qnames {
            fs::copy(qdir.join(name), qarchive.join(name))?;
        }
        validate_full_training_checkpoint_archive_directory(&qarchive, true)?;
        fs::remove_file(qarchive.join(&ple_file))?;
        let error =
            validate_full_training_checkpoint_archive_directory(&qarchive, true).unwrap_err();
        assert!(
            format!("{error:#}").contains("missing required member"),
            "{error:#}"
        );
        fs::copy(qdir.join(&ple_file), qarchive.join(&ple_file))?;
        fs::write(qarchive.join("other.bin"), b"x")?;
        let error =
            validate_full_training_checkpoint_archive_directory(&qarchive, true).unwrap_err();
        assert!(
            format!("{error:#}").contains("undeclared checkpoint archive member other.bin"),
            "{error:#}"
        );
        Ok(())
    }


    #[test]
    #[ignore = "Writes the compact Qwen4-Exp Studio production fixture. Set LXXII_QWEN4_FIXTURE."]
    fn export_tiny_qwen4_production_fixture() -> Result<()> {
        let device = VulkanDevice::new().context("Vulkan device required for fixture export")?;
        let path = PathBuf::from(
            std::env::var_os("LXXII_QWEN4_FIXTURE").context("Set LXXII_QWEN4_FIXTURE")?,
        );
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        build_tiny_qwen4_checkpoint_package(device, &path)?;
        let manifest = read_full_training_manifest(&path);
        assert!(manifest.is_err(), "a raw model package has no checkpoint manifest");
        println!("QWEN4_FIXTURE {}", path.display());
        Ok(())
    }

    #[test]
    fn full_restore_advances_base_mutation_epoch_before_apply() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let hyper = hyper_params();
        let (ids, targets, mask) = gpt2_batch();
        let mut source = tiny_gpt2_vulkan_graph(device.clone())?;
        assert_eq!(source.base_mutation_epoch(), 0);
        source.train_step(&ids, &targets, &mask, &mask, hyper)?;
        let root = Scratch(unique_dir("restore-epoch"));
        fs::create_dir_all(&root.0)?;
        let saved = root.0.join("step-1");
        let mut options = FullCheckpointOptions::new(
            TrainingDatasetState::new("shard-a:1024", 64, 1, 0),
            hyper_array(hyper),
        );
        options.rng.dropout_seed = source.dropout_seed();
        options.base_model_identity = Some("tiny-gpt2-base".into());
        options.chunk_elements = 7;
        options.shard_bytes = 128;
        source.save_full_training_checkpoint(&saved, &options, |_| Ok(()))?;

        let expectation = FullCheckpointExpectation {
            dataset_identity: Some("shard-a:1024".into()),
            hyper: Some(hyper_array(hyper)),
            base_model_identity: Some("tiny-gpt2-base".into()),
            optimizer_step: Some(1),
        };
        // A restore rejected by expectation validation still bumps the epoch
        // before any weight is applied, so a stale fingerprint cache slot can
        // never survive a failed restore.
        let mut rejected = tiny_gpt2_vulkan_graph(device.clone())?;
        let wrong = FullCheckpointExpectation {
            dataset_identity: expectation.dataset_identity.clone(),
            hyper: expectation.hyper,
            base_model_identity: expectation.base_model_identity.clone(),
            optimizer_step: Some(99),
        };
        assert!(rejected
            .load_full_training_checkpoint(&saved, &wrong, |_| Ok(()))
            .is_err());
        assert_eq!(rejected.base_mutation_epoch(), 1);

        let mut fresh = tiny_gpt2_vulkan_graph(device.clone())?;
        fresh.load_full_training_checkpoint(&saved, &expectation, |_| Ok(()))?;
        assert_eq!(fresh.base_mutation_epoch(), 1);
        assert_eq!(fresh.step(), 1);
        Ok(())
    }

    #[test]
    fn frozen_base_fingerprint_cache_reuses_only_plain_resident_bases() -> Result<()> {
        let Ok(device) = VulkanDevice::new() else {
            return Ok(());
        };
        let gpt2_cfg = || VulkanTransformerLoraConfig::gpt2(2, 4, vec!["c_attn".to_owned()]);
        // A plain frozen resident LoRA populates and reuses one opaque entry.
        let mut eligible = tiny_gpt2_vulkan_graph(device.clone())?;
        assert!(eligible.enable_lora(gpt2_cfg()?, 42)? > 0);
        let uncached = eligible.lora_base_fingerprint()?;
        let mut seeded: Option<BaseFingerprintCache> = None;
        let first = eligible.lora_base_fingerprint_cached(Some("package-a"), Some(&mut seeded))?;
        assert_eq!(first, uncached);
        let entry = seeded
            .clone()
            .context("a plain resident LoRA must populate the cache")?;
        let slot_a = eligible
            .lora_base_fingerprint_cache_slot("package-a")
            .context("a plain resident LoRA must expose a process-cache slot")?;
        let slot_b = eligible
            .lora_base_fingerprint_cache_slot("package-b")
            .context("a changed verified package identity must expose a distinct slot")?;
        assert_ne!(slot_a, slot_b);
        assert!(entry.is_valid_for(&slot_a));
        assert!(!entry.is_valid_for(&slot_b));
        let hit = eligible.lora_base_fingerprint_cached(Some("package-a"), Some(&mut seeded))?;
        assert_eq!(hit, uncached);
        assert_eq!(
            seeded.as_ref(),
            Some(&entry),
            "a hit must not rewrite the entry"
        );

        // A changed verified package identity or model configuration builds a
        // new key and never returns the previous package's digest.
        let other_package =
            eligible.lora_base_fingerprint_cached(Some("package-b"), Some(&mut seeded))?;
        assert_eq!(other_package, uncached);
        let package_entry = seeded.clone().context("new package key stored")?;
        assert_ne!(package_entry, entry);
        let mut bert = tiny_bert_vulkan_graph(device.clone())?;
        let mut bert_cfg =
            VulkanTransformerLoraConfig::causal_lm(2, 4, vec!["query".to_owned()], false)?;
        bert_cfg.task_type = "FEATURE_EXTRACTION".into();
        assert!(bert.enable_lora(bert_cfg, 42)? > 0);
        let bert_uncached = bert.lora_base_fingerprint()?;
        let bert_digest = bert.lora_base_fingerprint_cached(Some("package-b"), Some(&mut seeded))?;
        assert_eq!(bert_digest, bert_uncached);
        assert_ne!(bert_digest, other_package);
        assert_ne!(seeded.context("config key stored")?, package_entry);

        // Every configuration that can mutate the base or keep it outside a
        // resident plain LoRA is ineligible: it must not store an entry and
        // must ignore an otherwise matching seeded entry.
        let ineligible: Vec<(&str, Box<dyn FnOnce(&mut VulkanTransformerLoraConfig)>)> = vec![
            ("DoRA", Box::new(|cfg| cfg.use_dora = true)),
            ("lora_bias", Box::new(|cfg| cfg.lora_bias = true)),
            (
                "bias_all",
                Box::new(|cfg| cfg.bias = "all".to_owned()),
            ),
            (
                "modules_to_save",
                Box::new(|cfg| cfg.modules_to_save = Some(vec!["attn.c_proj".to_owned()])),
            ),
            (
                "PiSSA",
                Box::new(|cfg| {
                    cfg.init_lora_weights = VulkanTransformerLoraInit::Name("pissa".to_owned());
                }),
            ),
            (
                "OLoRA",
                Box::new(|cfg| {
                    cfg.init_lora_weights = VulkanTransformerLoraInit::Name("olora".to_owned());
                }),
            ),
        ];
        for (label, adjust) in ineligible {
            let mut graph = tiny_gpt2_vulkan_graph(device.clone())?;
            let mut config = gpt2_cfg()?;
            adjust(&mut config);
            graph
                .enable_lora(config, 42)
                .with_context(|| format!("{label}: enable_lora"))?;
            assert!(
                graph.lora_base_fingerprint_cache_slot("package-a").is_none(),
                "{label}: ineligible path must not expose a process-cache slot"
            );
            let expected = graph
                .lora_base_fingerprint()
                .with_context(|| format!("{label}: uncached fingerprint"))?;
            let mut fresh: Option<BaseFingerprintCache> = None;
            let digest = graph
                .lora_base_fingerprint_cached(Some("package-a"), Some(&mut fresh))
                .with_context(|| format!("{label}: cached fingerprint"))?;
            assert_eq!(
                digest, expected,
                "{label}: ineligible path returned a wrong digest"
            );
            assert!(
                fresh.is_none(),
                "{label}: ineligible path must not populate the cache"
            );
            // Seed the matching eligible key with a wrong but well-formed
            // digest. An ineligible path must ignore the seeded entry rather
            // than return its digest (which would otherwise equal `expected`).
            let wrong = "0".repeat(64);
            assert_ne!(wrong, expected);
            let mut attempted: Option<BaseFingerprintCache> =
                Some(entry.clone().test_with_digest(wrong));
            let digest = graph
                .lora_base_fingerprint_cached(Some("package-a"), Some(&mut attempted))
                .with_context(|| format!("{label}: seeded cache fingerprint"))?;
            assert_eq!(
                digest, expected,
                "{label}: a seeded cache entry must not bypass ineligibility"
            );
        }

        // A full-parameter training step changes base content. A cache entry
        // memoized for the same caller key must not be returned afterwards.
        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let targets = [2u32, 3, 4, 5, 6, 7, 8, 9];
        let mask = [1.0f32; 8];
        let mut trained = tiny_gpt2_vulkan_graph(device.clone())?;
        let before_step = trained.lora_base_fingerprint()?;
        trained.train_step(&ids, &targets, &mask, &mask, hyper_params())?;
        assert_eq!(trained.step(), 1);
        assert_ne!(trained.lora_base_fingerprint()?, before_step);
        assert!(trained.enable_lora(gpt2_cfg()?, 42)? > 0);
        let trained_slot = trained
            .lora_base_fingerprint_cache_slot("package-a")
            .context("mutated base remains eligible for a fresh slot")?;
        assert!(!entry.is_valid_for(&trained_slot));
        assert_ne!(trained_slot, slot_a);
        let trained_uncached = trained.lora_base_fingerprint()?;
        let mut attempted = Some(entry.clone());
        let trained_digest =
            trained.lora_base_fingerprint_cached(Some("package-a"), Some(&mut attempted))?;
        assert_eq!(trained_digest, trained_uncached);
        assert_ne!(trained_digest, first);
        assert_ne!(
            attempted.context("mutated base replaces the stale entry")?,
            entry,
            "the full-training mutation must change the cache key"
        );
        Ok(())
    }
}
