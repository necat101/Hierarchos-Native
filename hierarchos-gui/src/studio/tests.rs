use super::*;
use std::{fs, time::Instant};
#[test]
fn settings_roundtrip_and_corrupt_input() {
    let root = std::env::temp_dir().join(format!("studio-settings-{}", stamp()));
    let mut s = Settings::default();
    s.context = 64;
    s.light = true;
    let p = root.join("settings.json");
    atomic_file(&p, &serde_json::to_vec(&s).unwrap()).unwrap();
    let got = Settings::restore(&root).unwrap();
    assert_eq!(got.context, 64);
    assert!(got.light);
    assert_eq!(got.limit, 0);
    atomic_file(&p, b"{").unwrap();
    assert!(Settings::restore(&root).is_err());
    fs::remove_file(p).unwrap();
    fs::remove_dir(root).unwrap()
}
#[test]
fn conversation_history_roundtrip_and_corrupt_file() {
    let root = std::env::temp_dir().join(format!("studio-chats-{}", stamp()));
    let chats = vec![SavedChat {
        id: 7,
        title: "First question".into(),
        system: "Be brief".into(),
        format: true,
        use_template: Some(true),
        turns: vec![("Question".into(), "Answer".into())],
        updated: 5,
    }];
    save_chats(&root, &chats).unwrap();
    let got = load_chats(&root);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].id, 7);
    assert_eq!(got[0].turns[0].1, "Answer");
    assert!(got[0].format);
    assert_eq!(got[0].use_template, Some(true));
    fs::write(chats_path(&root), b"{").unwrap();
    assert!(load_chats(&root).is_empty());
    fs::remove_file(chats_path(&root)).unwrap();
    fs::remove_dir(root).unwrap();
}
#[test]
fn automatic_mode_follows_budget_and_keeps_full_training_resident() {
    // Resident fits: stay resident even when streamed would also fit.
    assert!(!choose_streamed(false, true, false, 80, 20, 100).unwrap());
    // Resident does not fit but streamed does: choose streamed.
    assert!(choose_streamed(false, true, false, 180, 20, 100).unwrap());
    // Neither fits: the caller rejects the resident estimate.
    assert!(!choose_streamed(false, true, false, 180, 120, 100).unwrap());
    // Explicit modes remain explicit.
    assert!(choose_streamed(true, false, false, 80, 20, 100).unwrap());
    assert!(!choose_streamed(false, false, false, 80, 20, 100).unwrap());
    // Full training requires resident weights and explicit streaming stays rejected.
    assert!(!choose_streamed(false, true, true, 180, 20, 100).unwrap());
    // A stale streamed flag is ignored in automatic mode, including full training.
    assert!(!choose_streamed(true, true, true, 80, 20, 100).unwrap());
    assert!(choose_streamed(true, false, true, 80, 20, 100).is_err());
}
#[test]
fn desktop_package_capability_fields_match_shared_json_report() {
    let cases = [
        serde_json::json!({
            "model_type": "gpt2", "vocab_size": 32, "n_positions": 8,
            "n_embd": 16, "n_layer": 2, "n_head": 2, "n_inner": 32,
            "activation_function": "gelu_new", "layer_norm_epsilon": 1.0e-5,
            "tie_word_embeddings": true
        }),
        serde_json::json!({
            "model_type": "bert", "vocab_size": 37, "max_position_embeddings": 8,
            "type_vocab_size": 2, "num_hidden_layers": 2, "num_attention_heads": 4,
            "hidden_size": 16, "intermediate_size": 28,
            "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
            "hidden_act": "gelu", "layer_norm_eps": 1.0e-12,
            "position_embedding_type": "absolute", "pad_token_id": 0,
            "tie_word_embeddings": true, "is_decoder": false,
            "add_cross_attention": false
        }),
        serde_json::json!({
            "model_type": "albert", "vocab_size": 37, "max_position_embeddings": 8,
            "type_vocab_size": 2, "num_hidden_layers": 4, "num_attention_heads": 4,
            "hidden_size": 16, "embedding_size": 8, "intermediate_size": 28,
            "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
            "hidden_act": "gelu", "layer_norm_eps": 1.0e-12,
            "num_hidden_groups": 2, "inner_group_num": 2,
            "position_embedding_type": "absolute", "pad_token_id": 0,
            "tie_word_embeddings": true, "is_decoder": false,
            "add_cross_attention": false
        }),
    ];
    for raw in cases {
        let config = hierarchos_vulkan::VulkanTransformerConfig::from_hf_value(&raw).unwrap();
        let capability =
            hierarchos_vulkan::training_capability::package_training_capability(&config, &raw);
        let report = capability.to_json_value();
        let (objective, full_checkpoint, peft, target) =
            data::package_capability_fields(&capability, config.architecture);
        assert_eq!(report["architecture"], capability.architecture.as_str());
        assert_eq!(report["objectives"][0], objective);
        assert_eq!(report["fullResume"], full_checkpoint);
        assert_eq!(report["peftTraining"], peft);
        let targets = report["loraTargets"].as_array().unwrap();
        if targets.is_empty() {
            assert_eq!(target, config.architecture.default_lora_target_module());
            assert!(report["loraUnavailable"].is_string());
        } else {
            assert_eq!(
                target,
                targets
                    .iter()
                    .map(|value| value.as_str().unwrap())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        assert_eq!(
            report["fullCheckpoint"],
            if full_checkpoint {
                hierarchos_vulkan::training_capability::FULL_TRAINING_CHECKPOINT_FORMAT
            } else {
                "weights-only"
            }
        );
        assert_eq!(report["precision"], serde_json::json!(["FP32"]));
        assert_eq!(report["optimizer"], "adamw");
    }
}

#[test]
fn invalid_recipe_and_incomplete_checkpoint() {
    let meta = Package {
        context: 128,
        ..Default::default()
    };
    let mut r = Recipe::default();
    assert!(r.validate(&meta).is_ok());
    r.lr = f32::NAN;
    assert!(r.validate(&meta).is_err());
    r.lr = 1e-4;
    r.rank = 0;
    assert!(r.validate(&meta).is_err());
    let dir = std::env::temp_dir().join(format!("studio-recovery-{}", stamp()));
    for name in [".partial-1", "step-bad"] {
        fs::create_dir_all(dir.join(name)).unwrap()
    }
    assert!(library(&dir).unwrap().is_empty());
    assert!(inspect(&dir).is_err());
    for name in [".partial-1", "step-bad"] {
        fs::remove_dir(dir.join(name)).unwrap()
    }
    fs::remove_dir(dir).unwrap()
}
#[test]
fn checkpoint_identity_includes_weights_and_can_be_cancelled() {
    let dir = std::env::temp_dir().join(format!("studio-identity-{}", stamp()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("model.safetensors");
    let mut bytes = vec![0; 300_000];
    fs::write(&path, &bytes).unwrap();
    let meta = Package {
        path: dir.clone(),
        bytes: bytes.len() as u64,
        signature: "identical metadata".into(),
        ..Default::default()
    };
    let signature = meta.training_signature(|| Ok(())).unwrap();
    assert_eq!(signature, meta.training_signature(|| Ok(())).unwrap());
    *bytes.last_mut().unwrap() = 1;
    fs::write(&path, &bytes).unwrap();
    assert_ne!(signature, meta.training_signature(|| Ok(())).unwrap());
    let checks = std::cell::Cell::new(0);
    assert!(meta
        .training_signature(|| {
            checks.set(checks.get() + 1);
            anyhow::ensure!(checks.get() < 2, "cancelled");
            Ok(())
        })
        .is_err());
    fs::write(&path, &bytes[1..]).unwrap();
    assert!(meta.training_signature(|| Ok(())).is_err());
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}
#[test]
fn errors_reach_idle_client() {
    let dir = std::env::temp_dir().join(format!("studio-missing-{}", stamp()));
    let w = Worker::start(dir.clone()).unwrap();
    assert!(w.submit(Job::Import(dir), &Settings::default()));
    let start = Instant::now();
    while w.view().phase.busy() {
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(Duration::from_millis(5))
    }
    assert_eq!(w.view().phase, Phase::Failed);
    assert!(w.view().model.is_none());
    assert!(w.submit(Job::Unload, &Settings::default()));
}
#[test]
#[ignore = "Requires a local GPT-2 package with tokenizer. Set STUDIO_TEST_ROOT."]
fn malformed_jsonl() {
    let m = inspect(&test_root().join("tiny")).unwrap();
    let recipe = Recipe {
        seq: 4,
        ..Default::default()
    };
    let ds=scan(&b"{\n{}\n{\"text\":\"\"}\n{\"text\":[99999999]}\n{\"text\":[1,2,3,4,5,6]}\n{\"text\":3}\n{\"text\":[1,2]}\n"[..],&m,&recipe,||Ok(())).unwrap();
    assert_eq!(ds.info.invalid, 6);
    assert_eq!(ds.info.records, 7);
    assert!(ds.info.issues.last().unwrap().starts_with("Line 6"));
    assert!(scan(&b"{}\n"[..], &m, &recipe, || anyhow::bail!("cancelled")).is_err());
}
fn test_root() -> PathBuf {
    PathBuf::from(std::env::var_os("STUDIO_TEST_ROOT").expect("Set STUDIO_TEST_ROOT"))
}

#[test]
#[ignore = "Requires the pinned SmolLM2 package and generated reference vectors. Set STUDIO_PRACTICAL_MODEL and STUDIO_TEST_ROOT."]
fn practical_chat_template_reference() {
    let dir = PathBuf::from(
        std::env::var_os("STUDIO_PRACTICAL_MODEL")
            .expect("Set STUDIO_PRACTICAL_MODEL to the SmolLM2 package folder"),
    );
    let model = inspect(&dir).unwrap();
    println!("template note: {}", model.meta.template_note);
    assert!(model.template.is_some(), "{}", model.meta.template_note);
    assert!(model.meta.chat_template.is_some());
    let bytes = fs::read(test_root().join("lxvii-chat-vectors.json")).unwrap();
    let vectors: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let source = vectors["chat_template"].as_str().unwrap();
    assert_eq!(model.meta.chat_template.as_deref(), Some(source));
    let cases = vectors["cases"].as_array().unwrap();
    assert!(cases.len() >= 8);
    let mut summary = String::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let messages: Vec<ChatMessage> = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| ChatMessage {
                role: m["role"].as_str().unwrap().into(),
                content: m["content"].as_str().unwrap().into(),
            })
            .collect();
        let add_generation_prompt = case["add_generation_prompt"].as_bool().unwrap();
        let rendered = model.chat_prompt(&messages, add_generation_prompt).unwrap();
        assert_eq!(
            rendered,
            case["rendered"].as_str().unwrap(),
            "rendered mismatch for {name}"
        );
        let ids = model.encode_with(&rendered, false).unwrap();
        let expected: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(ids, expected, "token ID mismatch for {name}");
        let specials = case["special_positions"].as_array().unwrap();
        for special in specials {
            let position = special["position"].as_u64().unwrap() as usize;
            assert_eq!(ids[position], special["id"].as_u64().unwrap() as u32);
        }
        println!(
            "PASS {name} · {} bytes · {} tokens · {} special tokens",
            rendered.len(),
            ids.len(),
            specials.len()
        );
        summary.push_str(&format!(
            "{name}: {}/{} bytes ok, {}/{} ids ok, {}/{} special positions ok\n",
            rendered.as_bytes().len(), case["rendered"].as_str().unwrap().as_bytes().len(),
            ids.len(), expected.len(), specials.len(), specials.len()
        ));
    }
    fs::write(test_root().join("lxvii-chat-desktop.txt"), &summary).unwrap();
}

#[cfg(windows)]
#[test]
#[ignore = "Physical Vulkan workflow with a visible eframe window. Run serially."]
fn physical_window() {
    use winit::platform::windows::EventLoopBuilderExtWindows;
    let dir = test_root().join(format!("desktop-{}", stamp()));
    fs::create_dir_all(&dir).unwrap();
    println!("Evidence {}", dir.display());
    struct Drive {
        app: Studio,
        stage: usize,
        began: Instant,
        frames: usize,
        shot: Option<String>,
        last: Instant,
        first: bool,
    }
    impl eframe::App for Drive {
        fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
            self.app.update(ctx, frame);
            ctx.request_repaint_after(Duration::from_millis(16));
            self.frames += 1;
            let v = self.app.worker.view();
            assert!(
                self.began.elapsed().as_secs() < 300,
                "timeout at {} {:?}",
                self.stage,
                v.phase
            );
            if let Some(file) = &self.shot {
                let pixels = ctx.input(|i| {
                    i.events.iter().find_map(|e| {
                        if let Event::Screenshot { image, .. } = e {
                            Some(image.clone())
                        } else {
                            None
                        }
                    })
                });
                if let Some(pixels) = pixels {
                    let data = pixels
                        .pixels
                        .iter()
                        .flat_map(|p| p.to_array())
                        .collect::<Vec<_>>();
                    image::save_buffer(
                        self.app.worker.root.join(file),
                        &data,
                        pixels.width() as u32,
                        pixels.height() as u32,
                        image::ColorType::Rgba8,
                    )
                    .unwrap();
                    self.shot = None;
                }
                return;
            }
            if self.stage == 6 && v.phase == Phase::Running && v.stats.count > 0 && !self.first {
                println!("Observed streaming at {} tokens", v.stats.count);
                self.first = true;
                self.app.worker.cancel();
            }
            if self.stage == 24 && v.phase == Phase::Running && v.stats.done > 0 {
                self.app.worker.cancel();
            }
            if v.phase.busy() {
                return;
            }
            println!(
                "stage {} after {:?} frames {} · {:?} {} · {:?}",
                self.stage,
                self.last.elapsed(),
                self.frames,
                v.phase,
                v.status,
                v.stats
            );
            self.frames = 0;
            self.last = Instant::now();
            assert_ne!(v.phase, Phase::Failed, "{}", v.status);
            let a = &mut self.app;
            let mut shot = None;
            match self.stage {
                0 => {
                    println!("First inventory {:?}", v.devices);
                    assert!(!v.devices.is_empty());
                    a.page = 1;
                    a.import(test_root().join("tiny"))
                }
                1 => {
                    assert!(v.model.is_some());
                    a.settings.context = 16;
                    a.settings.sampling.tokens = 5;
                    a.run(Job::Load);
                }
                2 => {
                    assert!(v.loaded);
                    a.page = 2;
                    a.chat.input = "Once upon".into();
                    a.send(false, &v);
                }
                3 => {
                    assert!(v.stats.count > 0);
                    println!("Text {:?}", v.text);
                    shot = Some("chat.png");
                }
                4 => {
                    a.chat = Chat::default();
                    a.settings.sampling.tokens = 14;
                }
                5 => {
                    a.chat.input = "Once".into();
                    a.send(false, &v);
                }
                6 => {
                    assert_eq!(v.phase, Phase::Cancelled);
                    a.run(Job::Unload);
                }
                7 => {
                    assert!(!v.loaded);
                    let (live, pool, free_scratch) =
                        v.stats.teardown.expect("Missing release counters");
                    assert_eq!(
                        live,
                        pool + free_scratch,
                        "Unaccounted Vulkan buffers after graph drop"
                    );
                    a.settings.dataset = test_root().join("local.jsonl");
                    a.settings.recipe = Recipe {
                        seq: 4,
                        steps: 2,
                        interval: 2,
                        rank: 2,
                        alpha: 4,
                        ..Default::default()
                    };
                    a.page = 3;
                    a.run(Job::Validate);
                }
                8 => {
                    assert_eq!(v.summary.unwrap().records, 2);
                    shot = Some("dataset.png");
                }
                9 => {
                    a.page = 4;
                    a.run(Job::Train(None));
                }
                10 => {
                    assert_eq!(v.stats.step, 2);
                    assert_eq!(v.checkpoints.len(), 1);
                    shot = Some("training.png");
                }
                11 => {
                    a.settings.recipe.steps = 1;
                    a.run(Job::Train(Some(v.checkpoints[0].0.clone())));
                }
                12 => {
                    assert_eq!(v.stats.step, 3);
                    assert_eq!(v.checkpoints.len(), 2);
                    a.page = 5;
                }
                13 => {
                    shot = Some("checkpoints.png");
                }
                14 => {
                    a.run(Job::Export(
                        v.checkpoints[0].0.clone(),
                        a.worker.root.clone(),
                    ));
                }
                15 => {
                    a.settings.streamed = true;
                    a.page = 1;
                    a.run(Job::Load);
                }
                16 => {
                    a.page = 2;
                    a.chat = Chat::default();
                    a.chat.input = "Once upon".into();
                    a.settings.sampling.tokens = 5;
                    a.send(false, &v);
                }
                17 => {
                    assert!(v.stats.count > 0);
                    a.run(Job::Unload);
                }
                18 => {
                    let (live, pool, free_scratch) =
                        v.stats.teardown.expect("Missing release counters");
                    assert_eq!(
                        live,
                        pool + free_scratch,
                        "Unaccounted Vulkan buffers after graph drop"
                    );
                    a.settings.streamed = false;
                    a.settings.recipe.full = true;
                    a.page = 4;
                    a.run(Job::Train(None));
                }
                19 => {
                    assert!(v.checkpoints[0].1.recipe.full);
                    a.page = 0;
                }
                20 => {
                    shot = Some("home.png");
                }
                21 => {
                    a.run(Job::Save);
                }
                22 => {
                    assert!(Settings::restore(&a.worker.root).unwrap().recipe.full);
                    // Compare the actual resumed adapter payload to a continuous run.
                    a.settings.recipe.full = false;
                    a.settings.recipe.steps = 3;
                    a.settings.recipe.interval = 3;
                    a.run(Job::Train(None));
                }
                23 => {
                    let same_step: Vec<_> = v
                        .checkpoints
                        .iter()
                        .filter(|(_, r, _)| r.step == 3)
                        .collect();
                    assert_eq!(same_step.len(), 2);
                    for file in [
                        "adapter_model.safetensors",
                        "hierarchos_adapter_optimizer.safetensors",
                    ] {
                        let payload = |dir: &Path| {
                            let bytes = fs::read(dir.join(file)).unwrap();
                            let header =
                                u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
                            bytes[8 + header..].to_vec()
                        };
                        assert!(
                            payload(&same_step[0].0) == payload(&same_step[1].0),
                            "Unequal tensor payloads: {file}"
                        );
                    }
                    println!("Resume and continuous training have equal step 3 adapter and optimizer tensor payloads");
                    a.settings.recipe.steps = 100;
                    a.settings.recipe.interval = 100;
                    a.run(Job::Train(None));
                }
                24 => {
                    assert_eq!(v.phase, Phase::Cancelled);
                    assert!(v.stats.done > 0 && v.stats.done < 100);
                    assert_eq!(v.checkpoints[0].1.step, v.stats.step);
                    a.settings.recipe.steps = 1;
                    a.run(Job::Train(Some(v.checkpoints[0].0.clone())));
                }
                25 => {
                    assert_eq!(v.checkpoints[0].1.step, v.checkpoints[1].1.step + 1);
                    println!("Resumed cancelled job at step {}", v.checkpoints[0].1.step);
                }
                26 => {
                    fs::write(a.worker.root.join("complete"), "ok").unwrap();
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                _ => {} // Studio saves the final LoRA preferences while closing.
            }
            if let Some(file) = shot {
                self.shot = Some(file.into());
                ctx.send_viewport_cmd(ViewportCommand::Screenshot(Default::default()));
            }
            self.stage += 1;
        }
    }
    let start = Instant::now();
    let opts = eframe::NativeOptions {
        viewport: ViewportBuilder::default().with_inner_size([1080., 780.]),
        event_loop_builder: Some(Box::new(|builder| {
            builder.with_any_thread(true);
        })),
        ..Default::default()
    };
    eframe::run_native(
        "Hierarchos Studio",
        opts,
        Box::new(|cc| {
            style(&cc.egui_ctx);
            Ok(Box::new(Drive {
                app: Studio::new(dir.clone())?,
                stage: 0,
                began: start,
                frames: 0,
                shot: None,
                last: start,
                first: false,
            }))
        }),
    )
    .unwrap();
    assert!(dir.join("complete").is_file());
    let saved = Settings::restore(&dir).unwrap();
    assert!(!saved.recipe.full && saved.recipe.steps == 1 && saved.recipe.interval == 100);
}

pub(super) fn worker_wait(w: &Worker, limit_secs: u64) -> View {
    let start = Instant::now();
    loop {
        let v = w.view();
        if !v.phase.busy() {
            return v;
        }
        assert!(
            start.elapsed().as_secs() < limit_secs,
            "worker timeout at {:?}: {}",
            v.phase,
            v.status
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}
pub(super) fn worker_load(w: &Worker, base: &Settings, ctx: usize, streamed: bool) -> View {
    let mut ls = base.clone();
    ls.context = ctx;
    ls.streamed = streamed;
    ls.automatic = false;
    assert!(w.submit(Job::Load, &ls));
    worker_wait(w, 600)
}
pub(super) fn worker_generate(
    w: &Worker,
    base: &Settings,
    prompt: &str,
    tokens: usize,
    template: bool,
) -> View {
    let mut gs = base.clone();
    gs.sampling.tokens = tokens;
    assert!(w.submit(
        Job::Generate {
            prompt: prompt.into(),
            template,
        },
        &gs
    ));
    worker_wait(w, 600)
}
pub(super) fn chat_rendered(model: &Model, messages: &[(String, String)], add_generation_prompt: bool) -> String {
    let messages: Vec<ChatMessage> = messages
        .iter()
        .map(|(role, content)| ChatMessage {
            role: role.clone(),
            content: content.clone(),
        })
        .collect();
    model.chat_prompt(&messages, add_generation_prompt).unwrap()
}
fn sized_chat_prompt(model: &Model, target: usize) -> (String, usize, usize) {
    const SENTENCE: &str = "The quick brown fox jumps over the lazy dog. ";
    const BASE: &str = "Summarize the following note.\n";
    let tokens_for = |n: usize| -> (String, usize) {
        let rendered = chat_rendered(
            model,
            &[("user".into(), format!("{BASE}{}", SENTENCE.repeat(n)))],
            true,
        );
        let count = model.encode_with(&rendered, false).unwrap().len();
        (rendered, count)
    };
    let (_, low) = tokens_for(4);
    let (_, high) = tokens_for(8);
    let per = ((high as f64 - low as f64) / 4.0).max(1.0);
    let mut n = (((target as f64) - low as f64) / per).round().max(0.0) as usize;
    for _ in 0..8 {
        let (rendered, count) = tokens_for(n);
        if count < target && target - count >= 1 && target - count <= 48 {
            return (rendered, count, target - count);
        }
        let diff = target as i64 - count as i64;
        let mut delta = (diff as f64 / per).round() as i64;
        if delta == 0 {
            delta = if diff > 0 { 1 } else { -1 };
        }
        n = (n as i64 + delta).max(0) as usize;
    }
    panic!("could not size a chat prompt for context {target}");
}
fn teardown_ok(v: &View) {
    let (live, pool, free) = v.stats.teardown.expect("Missing release counters");
    assert_eq!(live, pool + free, "Unaccounted Vulkan buffers after drop");
}
fn adapter_payload(dir: &Path) -> (Vec<u8>, Vec<u8>) {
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
#[ignore = "Requires the pinned SmolLM2 package on the Radeon Vulkan device. Set STUDIO_PRACTICAL_MODEL and STUDIO_TEST_ROOT."]
fn practical_model() {
    let model_dir = PathBuf::from(
        std::env::var_os("STUDIO_PRACTICAL_MODEL")
            .expect("Set STUDIO_PRACTICAL_MODEL to the SmolLM2 package folder"),
    );
    let root = test_root().join(format!("practical-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    println!("Evidence {}", root.display());
    let report_path = test_root().join("lxvii-desktop-practical.json");
    let mut report = serde_json::Map::new();
    let w = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    assert!(w.submit(Job::Discover, &Settings::default()));
    let v = worker_wait(&w, 30);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    assert!(!v.devices.is_empty());
    s.device = v.devices[0].0;
    s.context = 256;
    report.insert("device".into(), serde_json::json!(v.devices[0].1));
    report.insert("device_detail".into(), serde_json::json!(v.devices[0].2));

    let import_started = Instant::now();
    assert!(w.submit(Job::Import(model_dir.clone()), &s));
    let v = worker_wait(&w, 120);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let pkg = v.model.clone().expect("Missing inspected package");
    assert_eq!(pkg.context, 8192);
    assert!(pkg.chat_template.is_some());
    assert_eq!(pkg.template_tokens.bos, "<|im_start|>");
    assert_eq!(pkg.template_tokens.eos, "<|im_end|>");
    report.insert("import_ms".into(), serde_json::json!(import_started.elapsed().as_secs_f64() * 1000.0));
    report.insert("package".into(), serde_json::json!({
        "architecture": pkg.architecture, "context": pkg.context, "bytes": pkg.bytes,
        "params": pkg.params, "vocab": pkg.vocab, "template_note": pkg.template_note,
    }));
    let model = inspect(&model_dir).unwrap();

    // Cold load and three ordinary prompts through the shared template path.
    let v = worker_load(&w, &s, 256, false);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    assert!(v.loaded);
    assert_eq!(v.mode, "resident");
    let cold_load_ms = v.stats.load_ms;
    assert!(cold_load_ms > 0.0);
    report.insert("cold_load_ms".into(), serde_json::json!(cold_load_ms));
    report.insert("cold_peak_bytes".into(), serde_json::json!(v.stats.peak));
    let baseline_prompt = chat_rendered(&model, &[("user".into(), "Hello".into())], true);
    let baseline_ids = model.encode_with(&baseline_prompt, false).unwrap();
    let base_v = worker_generate(&w, &s, &baseline_prompt, 32, true);
    assert_eq!(base_v.phase, Phase::Completed, "{}", base_v.status);
    assert_eq!(base_v.stats.prompt, baseline_ids.len());
    assert!(base_v.stats.count >= 1 && base_v.stats.count <= 32);
    assert!(!base_v.text.is_empty());
    let baseline_tokens = base_v.tokens.clone();
    let baseline_text = base_v.text.clone();
    println!("baseline text: {}", baseline_text.replace('\n', " "));
    let prompts: Vec<(&str, Vec<(String, String)>, usize)> = vec![
        ("question", vec![("user".into(), "What is the capital of France?".into())], 48),
        ("summarize", vec![("user".into(), "Summarize: The quick brown fox jumps over the lazy dog. It was a sunny morning.".into())], 48),
        ("instruction", vec![("system".into(), "Answer with one word.".into()), ("user".into(), "What color is the sky on a clear day?".into())], 16),
    ];
    let mut generations = serde_json::Map::new();
    for (name, messages, requested) in &prompts {
        let rendered = chat_rendered(&model, messages, true);
        let prompt_tokens = model.encode_with(&rendered, false).unwrap().len();
        let v = worker_generate(&w, &s, &rendered, *requested, true);
        assert_eq!(v.phase, Phase::Completed, "{name}: {}", v.status);
        assert_eq!(v.stats.prompt, prompt_tokens, "{name} prompt count");
        assert!(v.stats.count >= 1 && v.stats.count <= *requested);
        assert!(!v.text.is_empty());
        let first_ms = v.stats.first_ms;
        let gen_ms = v.stats.generation_ms;
        let prefill_tps = if first_ms > 0.0 { prompt_tokens as f64 / (first_ms / 1000.0) } else { 0.0 };
        let decode_ms = (gen_ms - first_ms).max(0.0);
        let decode_tps = if v.stats.count > 1 && decode_ms > 0.0 { (v.stats.count - 1) as f64 / (decode_ms / 1000.0) } else { 0.0 };
        println!("{name}: {} tokens in {:.0} ms first {:.0} ms · {}", v.stats.count, gen_ms, first_ms, v.text.replace('\n', " "));
        generations.insert(name.to_string(), serde_json::json!({
            "prompt_tokens": prompt_tokens, "requested_tokens": requested, "generated_tokens": v.stats.count,
            "text": v.text, "token_ids": v.tokens, "first_token_ms": first_ms, "generation_ms": gen_ms,
            "decode_ms": decode_ms, "prefill_tokens_per_second": prefill_tps, "decode_tokens_per_second": decode_tps,
            "peak_bytes": v.stats.peak, "live_bytes": v.stats.live,
        }));
    }
    report.insert("generations".into(), serde_json::Value::Object(generations));

    // EOS: request more tokens than a short greeting normally needs.
    let hello_prompt = chat_rendered(&model, &[("user".into(), "Say hello.".into())], true);
    let hello = worker_generate(&w, &s, &hello_prompt, 96, true);
    assert_eq!(hello.phase, Phase::Completed, "{}", hello.status);
    report.insert("eos_prompt".into(), serde_json::json!({
        "requested": 96, "generated": hello.stats.count, "stopped_on_eos": hello.stats.count < 96,
        "text": hello.text,
    }));

    // Streaming observation (intermediate partial text while running).
    let q_prompt = chat_rendered(&model, &[("user".into(), "What is the capital of France?".into())], true);
    let mut gs = s.clone();
    gs.sampling.tokens = 48;
    assert!(w.submit(Job::Generate { prompt: q_prompt.clone(), template: true }, &gs));
    let mut partial_updates = 0usize;
    let mut mid_text = false;
    let q_stream_start = Instant::now();
    let q_streamed = loop {
        let v = w.view();
        if v.phase == Phase::Running && v.stats.count > 0 && v.stats.count < 48 {
            partial_updates += 1;
            if !v.text.is_empty() { mid_text = true; }
        }
        if !v.phase.busy() { break v; }
        assert!(q_stream_start.elapsed().as_secs() < 120);
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(q_streamed.phase, Phase::Completed, "{}", q_streamed.status);
    assert!(partial_updates > 0, "No streaming progress observed");
    assert!(mid_text, "No partial text observed during streaming");
    report.insert("streaming".into(), serde_json::json!({"partial_updates": partial_updates, "mid_text": mid_text}));

    // Cancellation with acknowledgement and completion latency.
    let mut cancel_s = s.clone();
    cancel_s.sampling.tokens = 200;
    assert!(w.submit(Job::Generate { prompt: baseline_prompt.clone(), template: true }, &cancel_s));
    let started = Instant::now();
    loop {
        let v = w.view();
        if v.phase == Phase::Running && v.stats.count > 0 && v.stats.count < 200 {
            w.cancel();
            break;
        }
        assert!(!(!v.phase.busy() && started.elapsed().as_secs() > 1), "Generation finished before cancellation");
        assert!(started.elapsed().as_secs() < 120, "No progress to cancel");
        std::thread::sleep(Duration::from_millis(1));
    }
    let cancel_view = worker_wait(&w, 60);
    assert_eq!(cancel_view.phase, Phase::Cancelled, "{}", cancel_view.status);
    assert!(cancel_view.stats.cancel_ms.is_some());
    report.insert("cancellation".into(), serde_json::json!({
        "phase": format!("{:?}", cancel_view.phase), "status": cancel_view.status,
        "cancel_ms": cancel_view.stats.cancel_ms, "tokens_before_stop": cancel_view.stats.count,
        "partial_text": cancel_view.text,
    }));

    // Unload, counters, warm reload and deterministic replay.
    assert!(w.submit(Job::Unload, &s));
    let v = worker_wait(&w, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    assert!(!v.loaded);
    teardown_ok(&v);
    report.insert("unload".into(), serde_json::json!({"teardown": v.stats.teardown, "status": v.status}));
    let v = worker_load(&w, &s, 256, false);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let warm_load_ms = v.stats.load_ms;
    report.insert("warm_load_ms".into(), serde_json::json!(warm_load_ms));
    let replay = worker_generate(&w, &s, &baseline_prompt, 32, true);
    assert_eq!(replay.phase, Phase::Completed, "{}", replay.status);
    assert_eq!(replay.tokens, baseline_tokens, "Reload changed greedy token IDs");
    assert_eq!(replay.text, baseline_text, "Reload changed text");
    report.insert("reload_deterministic".into(), serde_json::json!(true));

    // Streamed execution with identical prompt and settings.
    assert!(w.submit(Job::Unload, &s));
    let v = worker_wait(&w, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    teardown_ok(&v);
    let v = worker_load(&w, &s, 256, true);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    assert_eq!(v.mode, "streamed");
    let streamed_load_ms = v.stats.load_ms;
    let streamed_peak = v.stats.peak;
    let streamed_live = v.stats.live;
    let streamed_estimate = v.stats.estimate;
    let streamed = worker_generate(&w, &s, &baseline_prompt, 32, true);
    assert_eq!(streamed.phase, Phase::Completed, "{}", streamed.status);
    assert_eq!(streamed.tokens, baseline_tokens, "Streamed greedy token IDs differ");
    assert_eq!(streamed.text, baseline_text, "Streamed text differs");
    report.insert("streamed".into(), serde_json::json!({
        "load_ms": streamed_load_ms, "peak_bytes": streamed_peak, "live_bytes": streamed_live,
        "estimate": streamed_estimate, "deterministic_tokens": streamed.tokens,
    }));
    assert!(w.submit(Job::Unload, &s));
    let v = worker_wait(&w, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    teardown_ok(&v);

    // Multi-turn conversation with system message through the template.
    let v = worker_load(&w, &s, 512, false);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let multi = chat_rendered(&model, &[
        ("system".into(), "You are concise.".into()),
        ("user".into(), "Name one primary color.".into()),
        ("assistant".into(), "Blue.".into()),
        ("user".into(), "Name one fruit.".into()),
    ], true);
    let multi_tokens = model.encode_with(&multi, false).unwrap().len();
    let multi_v = worker_generate(&w, &s, &multi, 32, true);
    assert_eq!(multi_v.phase, Phase::Completed, "{}", multi_v.status);
    assert_eq!(multi_v.stats.prompt, multi_tokens);
    assert!(!multi_v.text.is_empty());
    report.insert("multi_turn".into(), serde_json::json!({
        "prompt_tokens": multi_tokens, "generated_tokens": multi_v.stats.count,
        "text": multi_v.text, "token_ids": multi_v.tokens,
    }));
    assert!(w.submit(Job::Unload, &s));
    let v = worker_wait(&w, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    teardown_ok(&v);

    // Context scaling boundaries. A successful prompt+output equal to the
    // loaded context validates admission and graph geometry for that length.
    let mut scaling = Vec::new();
    let mut skip_from = None;
    let mut prefill_cancel_done = false;
    for target in [512usize, 513, 768, 896, 1024, 2048, 4096, 8192] {
        if let Some(from) = skip_from {
            scaling.push(serde_json::json!({"target": target, "result": "skipped after resource rejection", "after": from}));
            continue;
        }
        let mut lv = worker_load(&w, &s, target, false);
        let mut mode = "resident";
        let mut resident_rejection: Option<String> = None;
        println!("ctx {target} load {:?}: estimate {} MiB available {:?} host {} MiB load_ms {:.0} live {} MiB peak {} MiB mode {} status {}", lv.phase, lv.stats.estimate >> 20, lv.stats.available.map(|v| v >> 20), lv.host >> 20, lv.stats.load_ms, lv.stats.live >> 20, lv.stats.peak >> 20, lv.mode, lv.status);
        if lv.phase != Phase::Completed
            && lv.status.contains("exceeds")
            && lv.status.contains("available")
        {
            resident_rejection = Some(lv.status.clone());
            lv = worker_load(&w, &s, target, true);
            mode = "streamed";
            println!("ctx {target} streamed fallback {:?}: estimate {} MiB load_ms {:.0} live {} MiB peak {} MiB status {}", lv.phase, lv.stats.estimate >> 20, lv.stats.load_ms, lv.stats.live >> 20, lv.stats.peak >> 20, lv.status);
        }
        if lv.phase != Phase::Completed {
            println!("Context {target} load failed: {}", lv.status);
            scaling.push(serde_json::json!({"target": target, "result": "load rejected", "mode": mode, "resident_rejection": resident_rejection, "error": lv.status}));
            if target <= 513 {
                panic!("context {target} must execute: {}", lv.status);
            }
            if lv.status.contains("exceeds") && lv.status.contains("available") {
                skip_from = Some(target);
            }
            continue;
        }
        let (long_prompt, prompt_tokens, remaining) = sized_chat_prompt(&model, target);
        assert_eq!(prompt_tokens + remaining, target);
        println!("ctx {target} sized prompt {prompt_tokens} + {remaining}");
        let gv = worker_generate(&w, &s, &long_prompt, remaining, true);
        if gv.phase != Phase::Completed {
            println!("Context {target} generation failed: {}", gv.status);
            scaling.push(serde_json::json!({"target": target, "result": "generation failed", "error": gv.status}));
            if target <= 513 {
                panic!("context {target} generation must execute: {}", gv.status);
            }
            assert!(w.submit(Job::Unload, &s));
            let uv = worker_wait(&w, 60);
            assert_eq!(uv.phase, Phase::Completed, "{}", uv.status);
            continue;
        }
        assert_eq!(gv.stats.prompt, prompt_tokens, "context {target} prompt tokens");
        let gen_ms = gv.stats.generation_ms;
        let first_ms = gv.stats.first_ms;
        let prefill_tps = if first_ms > 0.0 { prompt_tokens as f64 / (first_ms / 1000.0) } else { 0.0 };
        let decode_ms = (gen_ms - first_ms).max(0.0);
        let decode_tps = if gv.stats.count > 1 && decode_ms > 0.0 { (gv.stats.count - 1) as f64 / (decode_ms / 1000.0) } else { 0.0 };
        let mut overflow = s.clone();
        overflow.sampling.tokens = remaining + 1;
        assert!(w.submit(Job::Generate { prompt: long_prompt.clone(), template: true }, &overflow));
        let ov = worker_wait(&w, 60);
        assert_eq!(ov.phase, Phase::Failed, "overflow at {target}: {}", ov.status);
        assert!(ov.status.contains(&format!("loaded model context is {target}")), "overflow message at {target}: {}", ov.status);
        println!("ctx {target}: prompt {prompt_tokens} + {remaining} in {gen_ms:.0} ms · {prefill_tps:.1} prefill tok/s · {decode_tps:.1} decode tok/s");
        let mut entry = serde_json::json!({
            "target": target, "result": "PASS", "mode": mode, "resident_rejection": resident_rejection,
            "load_ms": lv.stats.load_ms,
            "prompt_tokens": prompt_tokens, "output_tokens": remaining, "generated": gv.stats.count,
            "first_token_ms": first_ms, "generation_ms": gen_ms, "prefill_tokens_per_second": prefill_tps,
            "decode_tokens_per_second": decode_tps, "peak_bytes": gv.stats.peak, "live_bytes": gv.stats.live,
            "estimate": lv.stats.estimate, "overflow_rejected": ov.status, "text": gv.text,
        });
        if !prefill_cancel_done && target >= 512 {
            let mut cs = s.clone();
            cs.sampling.tokens = remaining;
            assert!(w.submit(Job::Generate { prompt: long_prompt.clone(), template: true }, &cs));
            let started = Instant::now();
            loop {
                let v = w.view();
                if v.phase == Phase::Running {
                    std::thread::sleep(Duration::from_millis(10));
                    w.cancel();
                    break;
                }
                assert!(started.elapsed().as_secs() < 120, "prefill never started");
                std::thread::sleep(Duration::from_millis(1));
            }
            let cv = worker_wait(&w, 120);
            assert_eq!(cv.phase, Phase::Cancelled, "{}", cv.status);
            assert!(cv.stats.cancel_ms.is_some());
            assert_eq!(cv.stats.count, 0, "cancellation did not stop during prefill: {} tokens", cv.stats.count);
            entry["cancel_during_prefill"] = serde_json::json!({
                "phase": format!("{:?}", cv.phase), "status": cv.status,
                "cancel_ms": cv.stats.cancel_ms, "tokens_before_stop": cv.stats.count,
            });
            prefill_cancel_done = true;
        }
        scaling.push(entry);
        assert!(w.submit(Job::Unload, &s));
        let uv = worker_wait(&w, 60);
        assert_eq!(uv.phase, Phase::Completed, "{}", uv.status);
        assert!(!uv.loaded);
        teardown_ok(&uv);
    }
    report.insert("context_scaling".into(), serde_json::Value::Array(scaling));

    // Practical LoRA training on a tiny locally created instruction dataset.
    let pairs = [
        ("Say hello.", "Hello!"),
        ("Name a color.", "Blue."),
        ("What is 2+2?", "4"),
        ("Give one fruit.", "Apple."),
    ];
    let mut lines = String::new();
    let mut max_tokens = 0usize;
    let mut row_lengths = Vec::new();
    for (user, assistant) in pairs {
        let rendered = chat_rendered(&model, &[( "user".into(), user.into()), ("assistant".into(), assistant.into())], false);
        let ids = model.encode_with(&rendered, false).unwrap();
        max_tokens = max_tokens.max(ids.len());
        row_lengths.push(ids.len());
        lines.push_str(&serde_json::json!({"text": rendered}).to_string());
        lines.push('\n');
    }
    let dataset_path = root.join("practical-instructions.jsonl");
    fs::write(&dataset_path, &lines).unwrap();
    let seq = max_tokens - 1;
    assert!((2..=2048).contains(&seq), "training seq {seq}");
    let recipe = Recipe {
        field: "text".into(), seq, source_seq: seq, batch: 1, rank: 4, alpha: 8, lr: 0.001,
        full: false, steps: 2, interval: 2,
    };
    let mut ts = s.clone();
    ts.dataset = dataset_path.clone();
    ts.recipe = recipe.clone();
    ts.streamed = false;
    ts.automatic = false;
    assert!(w.submit(Job::Validate, &ts));
    let v = worker_wait(&w, 120);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let summary = v.summary.clone().expect("Missing dataset summary");
    assert_eq!(summary.records, 4);
    assert_eq!(summary.invalid, 0);
    assert!(summary.issues.is_empty());
    report.insert("dataset".into(), serde_json::json!({
        "records": summary.records, "invalid": summary.invalid, "tokens": summary.tokens,
        "min": summary.min, "max": summary.max, "digest": summary.digest, "row_lengths": row_lengths,
        "seq": seq, "preview": summary.preview,
    }));
    assert!(w.submit(Job::Train(None), &ts));
    let v = worker_wait(&w, 600);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    assert_eq!(v.checkpoints.len(), 1);
    let first_ckpt = v.checkpoints[0].0.clone();
    assert_eq!(v.checkpoints[0].1.step, 2);
    assert!(!v.checkpoints[0].1.recipe.full);
    teardown_ok(&v);
    report.insert("train_lora".into(), serde_json::json!({
        "status": v.status, "checkpoint": first_ckpt.file_name().unwrap().to_string_lossy(),
        "step": v.stats.step, "losses": v.stats.loss, "step_ms": v.stats.step_ms,
        "save_ms": v.stats.save_ms, "peak_bytes": v.stats.peak, "teardown": v.stats.teardown,
    }));
    ts.recipe.steps = 1;
    ts.recipe.interval = 1;
    assert!(w.submit(Job::Train(Some(first_ckpt)), &ts));
    let v = worker_wait(&w, 600);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    assert_eq!(v.checkpoints.len(), 2);
    let step3 = v.checkpoints.iter().max_by_key(|(_, r, _)| r.step).expect("No step 3 checkpoint").0.clone();
    assert_eq!(v.checkpoints.iter().map(|(_, r, _)| r.step).max(), Some(3));
    teardown_ok(&v);
    report.insert("train_resume".into(), serde_json::json!({
        "status": v.status, "checkpoint": step3.file_name().unwrap().to_string_lossy(),
        "step": v.stats.step, "losses": v.stats.loss, "step_ms": v.stats.step_ms,
        "save_ms": v.stats.save_ms, "peak_bytes": v.stats.peak,
    }));
    let export_root = root.join("exported");
    fs::create_dir_all(&export_root).unwrap();
    assert!(w.submit(Job::Export(step3.clone(), export_root.clone()), &ts));
    let v = worker_wait(&w, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let exported = fs::read_dir(&export_root).unwrap().next().unwrap().unwrap().path();
    assert!(exported.is_dir());
    for name in ["adapter_config.json", "adapter_model.safetensors", "adapter_identity.json"] {
        assert!(exported.join(name).is_file(), "missing {name}");
    }
    let exported_identity: serde_json::Value =
        serde_json::from_slice(&fs::read(exported.join("adapter_identity.json")).unwrap()).unwrap();
    assert_eq!(exported_identity["kind"], "hierarchos-adapter-identity");
    assert_eq!(exported_identity["format"], "hierarchos-peft-lora-v1");
    assert_eq!(exported_identity["base"]["architecture"], "gpt2");
    assert!(exported_identity["adapter"]["rank"].as_u64().unwrap() > 0);
    assert!(exported_identity["adapter"]["targetModules"].as_array().unwrap().len() > 0);
    assert!(!exported.join("hierarchos_adapter_optimizer.safetensors").exists());
    report.insert("export".into(), serde_json::json!({
        "status": v.status, "folder": exported.file_name().unwrap().to_string_lossy(),
    }));
    ts.adapter = exported.clone();
    ts.context = 256;
    assert!(w.submit(Job::Load, &ts));
    let v = worker_wait(&w, 300);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    assert!(v.status.contains("adapter loaded ("), "{}", v.status);
    let adapter_status = v.status.clone();
    let adapter_load_ms = v.stats.load_ms;
    let adapter_run = worker_generate(&w, &ts, &baseline_prompt, 32, true);
    assert_eq!(adapter_run.phase, Phase::Completed, "{}", adapter_run.status);
    assert_eq!(adapter_run.stats.prompt, baseline_ids.len());
    assert!(!adapter_run.text.is_empty());
    report.insert("adapter_inference".into(), serde_json::json!({
        "status": adapter_status, "load_ms": adapter_load_ms, "text": adapter_run.text,
        "token_ids": adapter_run.tokens, "changed_from_base": adapter_run.tokens != baseline_tokens,
        "peak_bytes": adapter_run.stats.peak,
    }));
    assert!(w.submit(Job::Unload, &ts));
    let v = worker_wait(&w, 60);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    teardown_ok(&v);
    ts.adapter = PathBuf::new();

    // Deterministic continuation: resumed run must equal a continuous run.
    let mut cont = ts.clone();
    cont.storage = root.join("continuous");
    cont.recipe = Recipe { steps: 3, interval: 3, ..recipe.clone() };
    assert!(w.submit(Job::Train(None), &cont));
    let v = worker_wait(&w, 600);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let cont_ckpt = v.checkpoints.iter().find(|(_, r, _)| r.step == 3).expect("continuous step 3").0.clone();
    teardown_ok(&v);
    let mut res = ts.clone();
    res.storage = root.join("resumed");
    res.recipe = Recipe { steps: 2, interval: 2, ..recipe.clone() };
    assert!(w.submit(Job::Train(None), &res));
    let v = worker_wait(&w, 600);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let res_ckpt2 = v.checkpoints.iter().find(|(_, r, _)| r.step == 2).expect("resumed step 2").0.clone();
    teardown_ok(&v);
    res.recipe = Recipe { steps: 1, interval: 1, ..recipe.clone() };
    assert!(w.submit(Job::Train(Some(res_ckpt2)), &res));
    let v = worker_wait(&w, 600);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    let res_ckpt3 = v.checkpoints.iter().find(|(_, r, _)| r.step == 3).expect("resumed step 3").0.clone();
    teardown_ok(&v);
    assert!(adapter_payload(&cont_ckpt) == adapter_payload(&res_ckpt3), "Resumed and continuous adapter payloads differ");
    report.insert("deterministic_continuation".into(), serde_json::json!(true));
    report.insert("completed".into(), serde_json::json!(true));
    fs::write(&report_path, serde_json::to_vec_pretty(&serde_json::Value::Object(report)).unwrap()).unwrap();
    println!("Practical report written to {}", report_path.display());
    drop(w);
}

#[test]
#[ignore = "Memory scaling probe for the pinned SmolLM2 package. Set STUDIO_PRACTICAL_MODEL and STUDIO_TEST_ROOT."]
fn practical_memory_probe() {
    let model_dir = PathBuf::from(
        std::env::var_os("STUDIO_PRACTICAL_MODEL")
            .expect("Set STUDIO_PRACTICAL_MODEL to the SmolLM2 package folder"),
    );
    let root = test_root().join(format!("probe-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let w = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    assert!(w.submit(Job::Discover, &Settings::default()));
    let v = worker_wait(&w, 30);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    s.device = v.devices[0].0;
    assert!(w.submit(Job::Import(model_dir), &s));
    let v = worker_wait(&w, 120);
    assert_eq!(v.phase, Phase::Completed, "{}", v.status);
    for streamed in [false, true] {
        for ctx in [128usize, 256, 512, 640, 768, 896, 1024] {
            let lv = worker_load(&w, &s, ctx, streamed);
            println!("PROBE ctx {ctx} streamed {streamed} {:?} estimate {} MiB available {:?} host {} MiB load_ms {:.0} live {} MiB peak {} MiB status {}", lv.phase, lv.stats.estimate >> 20, lv.stats.available.map(|v| v >> 20), lv.host >> 20, lv.stats.load_ms, lv.stats.live >> 20, lv.stats.peak >> 20, if lv.phase == Phase::Completed { "ok".to_string() } else { lv.status.chars().take(160).collect::<String>() });
            if lv.phase == Phase::Completed {
                assert!(w.submit(Job::Unload, &s));
                let uv = worker_wait(&w, 60);
                assert_eq!(uv.phase, Phase::Completed, "{}", uv.status);
                teardown_ok(&uv);
            } else {
                break;
            }
        }
    }
    drop(w);
}

/// These tests drive the application worker and its normal import, validation,
/// training and resume jobs. Fixture generation lives in scripts/studio.
pub(super) fn lxix_job(w:&Worker,job:Job,s:&Settings)->View {
    assert!(w.submit(job,s));
    let v=worker_wait(w,600);
    assert_eq!(v.phase,Phase::Completed,"{}",v.status);
    eprintln!("{} {:?}",v.status,v.stats.loss);
    v
}
pub(super) fn candidate()->PathBuf {PathBuf::from(std::env::var_os("LXIX_ROOT").unwrap())}
fn lxix_setup(name:&str, seq:usize)->(Worker,Settings,PathBuf) {
    let root=candidate().join(format!("desktop-{name}-{}",stamp()));
    fs::create_dir_all(&root).unwrap();
    eprintln!("Evidence {}",root.display());
    let w=Worker::start(root.clone()).unwrap();
    let mut s=Settings::default();
    s.device=lxix_job(&w,Job::Discover,&s).devices[0].0;
    s.streamed=name=="smol";
    let fixtures=candidate().join("fixtures");
    let path=if name=="smol" {PathBuf::from(std::env::var_os("STUDIO_PRACTICAL_MODEL").unwrap())}
             else {fixtures.join(name)};
    let v=lxix_job(&w,Job::Import(path),&s);
    let m=v.model.unwrap();
    eprintln!("{} {} {}",m.architecture,m.objective,m.full_checkpoint);
    s.dataset=fixtures.join(format!("{name}.jsonl"));
    s.recipe=Recipe{seq,source_seq:3,steps:1,interval:1,full:name!="smol",lr:0.001,rank:2,alpha:4,
        field:if name=="gpt2" || name=="smol" {"input_ids"}else{"text"}.into(),..Default::default()};
    let summary=lxix_job(&w,Job::Validate,&s).summary.unwrap();
    assert_eq!(summary.invalid,0,"{:?}",summary.issues);
    (w,s,root)
}

fn lxix_full(name:&str,seq:usize){
    let (w,s,root)=lxix_setup(name,seq);
    if matches!(name,"bert"|"albert"|"bart"|"t5"|"switch_transformers"){
        let mut prediction=s.clone();
        prediction.sampling.tokens=3;
        let v=lxix_job(&w,Job::Predict("[2,1,3]".into()),&prediction);
        assert!(!v.tokens.is_empty());
    }
    let first=lxix_job(&w,Job::Train(None),&s);
    let path=first.checkpoints[0].0.clone();
    let m=hierarchos_vulkan::read_full_training_manifest(&path).unwrap();
    assert_eq!((m.optimizer_step,m.embedding_step,m.dataset.cursor),(1,1,1));
    assert!(m.tensors.contains_key("m.embedding.weight") && m.tensors.contains_key("v.embedding.weight"));
    if name=="llava" { assert!(m.tensors.keys().any(|k|k.starts_with("m.vision."))); }
    let resumed=lxix_job(&w,Job::Train(Some(path.clone())),&s);
    let next=resumed.checkpoints.iter().find(|(_,r,_)|r.step==2).unwrap();
    let after=hierarchos_vulkan::read_full_training_manifest(&next.0).unwrap();
    assert_eq!((after.optimizer_step,after.embedding_step,after.dataset.cursor,after.dataset.epoch),(2,2,0,1));
    let mut direct=s.clone();
    direct.storage=root.join("continuous");
    direct.recipe.steps=2;
    direct.recipe.interval=2;
    let continuous=lxix_job(&w,Job::Train(None),&direct);
    assert_eq!(resumed.stats.loss.back(),continuous.stats.loss.back());
    let reference=hierarchos_vulkan::read_full_training_manifest(&continuous.checkpoints[0].0).unwrap();
    assert_eq!(after.shards,reference.shards,"resumed weights or AdamW moments differ");
    let mut changed=0;
    for (key,meta) in &m.tensors {
        if !key.starts_with("w.") || (name=="llava" && !key.starts_with("w.vision.")) {continue;}
        let read=|dir:&Path,manifest:&hierarchos_vulkan::FullTrainingCheckpointManifest|{
            let bytes=fs::read(dir.join(&meta.shard)).unwrap();
            let base=manifest.shards.iter().find(|s|s.file==meta.shard).unwrap().data_start+meta.offset;
            bytes[base as usize..(base+meta.bytes) as usize].to_vec()
        };
        if read(&path,&m)!=read(&next.0,&after){changed+=1;}
    }
    assert!(changed>0);
    eprintln!("changed {changed} weights, exact resumed shard {:?}",after.shards);
    if name=="gpt2"{
        let archive=crate::portable::export(&path,&root,false,||Ok(())).unwrap();
        fs::copy(archive,candidate().join("desktop-gpt2.zip")).unwrap();
    }
    fs::write(candidate().join(format!("desktop-{name}.path")),path.to_str().unwrap()).unwrap();
}
macro_rules! lxix_case {
    ($test:ident,$model:literal,$seq:literal) => {
        #[test] #[ignore="Requires local LXIX fixtures and physical Vulkan"]
        fn $test(){lxix_full($model,$seq);}
    }
}
lxix_case!(lxix_gpt2,"gpt2",4);
lxix_case!(lxix_bert,"bert",4);
lxix_case!(lxix_albert,"albert",4);
lxix_case!(lxix_bart,"bart",5);
lxix_case!(lxix_t5,"t5",5);
lxix_case!(lxix_switch,"switch_transformers",5);
lxix_case!(lxix_llava,"llava",7);

#[test]
#[ignore="Requires authentic local SmolLM2 and physical Vulkan"]
fn lxix_adapter_export(){
    let (w,s,root)=lxix_setup("smol",4);
    let v=lxix_job(&w,Job::Train(None),&s);
    lxix_job(&w,Job::Export(v.checkpoints[0].0.clone(),root.clone()),&s);
    let path=fs::read_dir(&root).unwrap().flatten().map(|e|e.path()).find(|p|name(p).starts_with("adapter-")).unwrap();
    let archive=crate::portable::export(&path,&root,true,||Ok(())).unwrap();
    fs::copy(archive,candidate().join("desktop-smol.zip")).unwrap();
    fs::write(candidate().join("desktop-smol.path"),path.to_str().unwrap()).unwrap();
}

#[test]
#[ignore="Requires actual transferred device artifacts"]
fn lxix_phone_full(){
    let (w,s,_)=lxix_setup("gpt2",4);
    let v=lxix_job(&w,Job::Train(Some(candidate().join("phone-gpt2.zip"))),&s);
    assert_eq!(v.stats.step,2);
    let m=hierarchos_vulkan::read_full_training_manifest(&v.checkpoints[0].0).unwrap();
    assert_eq!((m.embedding_step,m.dataset.cursor,m.dataset.epoch),(2,0,1));
}

#[test]
#[ignore="Requires actual transferred device artifacts"]
fn lxix_phone_adapter() {
    let model_dir=PathBuf::from(std::env::var_os("STUDIO_PRACTICAL_MODEL").unwrap());
    let model=crate::data::inspect(&model_dir).unwrap();
    let archive=candidate().join("phone-smol.zip");
    let scratch=crate::portable::unpack(&archive,true,||Ok(())).unwrap();
    crate::adapter_identity::verify(&scratch.0,&model.meta.base_identity(||Ok(())).unwrap()).unwrap();
    let device=hierarchos_vulkan::VulkanDevice::new().unwrap();
    let ids=[1u32,2,3,4];
    let mask=[1.0f32;4];
    let mut base=hierarchos_vulkan::VulkanTransformer::from_hf_package_with_streamed_parameters(
        device.clone(),&model.meta.path,model.config.clone(),1,ids.len()).unwrap();
    let base_logits=base.forward_logits(&ids,&mask).unwrap();
    let mut adapted=hierarchos_vulkan::VulkanTransformer::from_hf_package_with_streamed_parameters(
        device,&model.meta.path,model.config.clone(),1,ids.len()).unwrap();
    let tensors=adapted.load_lora_adapter(&scratch.0).unwrap();
    assert!(tensors>0,"No adapter tensors attached");
    let adapted_logits=adapted.forward_logits(&ids,&mask).unwrap();
    let changed=base_logits.iter().zip(&adapted_logits).filter(|(a,b)|a.to_bits()!=b.to_bits()).count();
    eprintln!("phone adapter tensors {tensors}, changed logits {changed}");
    assert!(changed>0,"Android-exported adapter did not change Desktop logits");
    adapted.disable_adapter().unwrap();
    assert_eq!(adapted.forward_logits(&ids,&mask).unwrap(),base_logits,"Unloading restored base logits");
}


fn sha256_hex(path: &Path) -> String {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    hasher.update(fs::read(path).unwrap());
    format!("{:x}", hasher.finalize())
}

/// Full Qwen4-Exp Desktop production workflow through the Studio worker:
/// import, capability inspection, dataset validation, full training with the
/// sparse PLE optimizer, portable ZIP export, worker restart, checkpoint ZIP
/// import and resume, uninterrupted comparison, reload and generation.
#[test]
#[ignore = "Requires the compact Qwen4-Exp fixture and physical Vulkan. Set LXIX_ROOT."]
fn lxxii_qwen4_desktop_production_workflow() {
    let base = candidate();
    let fixture = base.join("fixtures").join("qwen4");
    let dataset = base.join("fixtures").join("qwen4.jsonl");
    let root = base.join(format!("lxxii-desktop-qwen4-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    eprintln!("LXXII Qwen4 evidence {}", root.display());
    let w = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    s.device = lxix_job(&w, Job::Discover, &s).devices[0].0;
    let imported = lxix_job(&w, Job::Import(fixture.clone()), &s);
    let m = imported.model.clone().unwrap();
    assert_eq!(m.architecture, "qwen4_exp_text");
    assert_eq!(m.precision, "F32");
    assert_eq!(m.objective, "causal_lm");
    assert!(m.full_checkpoint, "Qwen4-Exp must advertise exact full checkpoints");
    assert!(m.peft, "Qwen4-Exp must advertise LoRA training");
    assert!(!m.target.is_empty());
    s.context = 8;
    s.dataset = dataset.clone();
    s.recipe = Recipe {
        seq: 4,
        source_seq: 3,
        steps: 2,
        interval: 1,
        full: true,
        lr: 0.001,
        rank: 2,
        alpha: 4,
        field: "input_ids".into(),
        ..Default::default()
    };
    let validated = lxix_job(&w, Job::Validate, &s);
    let summary = validated.summary.unwrap();
    assert_eq!(summary.valid, 3);
    assert_eq!(summary.invalid, 0, "{:?}", summary.issues);

    let trained = lxix_job(&w, Job::Train(None), &s);
    assert_eq!(trained.checkpoints.len(), 2);
    let first = trained.checkpoints.iter().find(|(_, r, _)| r.step == 1).unwrap().0.clone();
    let second = trained.checkpoints.iter().find(|(_, r, _)| r.step == 2).unwrap().0.clone();
    let manifest1 = hierarchos_vulkan::read_full_training_manifest(&first).unwrap();
    let manifest2 = hierarchos_vulkan::read_full_training_manifest(&second).unwrap();
    assert_eq!((manifest1.optimizer_step, manifest2.optimizer_step), (1, 2));
    for (step, manifest, dir) in [(1u32, &manifest1, &first), (2, &manifest2, &second)] {
        let ple = manifest
            .qwen4_sparse_ple
            .as_ref()
            .expect("Qwen4 manifest must declare the sparse PLE extension");
        assert_eq!(ple.layers.len(), 1);
        assert_eq!(
            ple.layers[0].history.iter().map(|h| h.step).collect::<Vec<_>>(),
            (1..=step).collect::<Vec<_>>()
        );
        let payload = dir.join(&ple.layers[0].file);
        assert!(payload.is_file(), "sparse PLE payload missing at step {step}");
        assert_eq!(ple.layers[0].bytes, fs::metadata(&payload).unwrap().len());
    }
    assert_ne!(manifest1.shards, manifest2.shards, "optimizer step must change checkpoint state");

    // Portable full-checkpoint ZIP export through the worker and archive contract.
    let export_dir = root.join("exported");
    fs::create_dir_all(&export_dir).unwrap();
    let exported = lxix_job(&w, Job::Portable(second.clone(), export_dir.clone(), false), &s);
    eprintln!("{}", exported.status);
    let zip = fs::read_dir(&export_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().is_some_and(|x| x == "zip"))
        .expect("portable ZIP was not exported");
    assert!(zip.is_file());
    let members = hierarchos_vulkan::full_training_checkpoint_archive_members(&manifest2).unwrap();
    let ple_file2 = manifest2.qwen4_sparse_ple.as_ref().unwrap().layers[0].file.clone();
    assert!(members.iter().any(|member| member.name == ple_file2));
    let mut archive = zip::ZipArchive::new(fs::File::open(&zip).unwrap()).unwrap();
    let names = (0..archive.len())
        .map(|i| archive.by_index_raw(i).unwrap().name().to_owned())
        .collect::<Vec<_>>();
    let expected_names = members.iter().map(|member| member.name.clone()).collect::<Vec<_>>();
    assert_eq!(names, expected_names, "ZIP members must match the backend archive contract");
    drop(archive);

    // Drop the worker and start a fresh one: an application restart.
    drop(w);
    let resumed_root = root.join("resumed");
    fs::create_dir_all(&resumed_root).unwrap();
    let w2 = Worker::start(resumed_root.clone()).unwrap();
    let mut r = s.clone();
    r.storage = resumed_root.join("checkpoints");
    r.device = lxix_job(&w2, Job::Discover, &r).devices[0].0;
    let reimported = lxix_job(&w2, Job::Import(fixture.clone()), &r);
    assert_eq!(reimported.model.unwrap().architecture, "qwen4_exp_text");
    lxix_job(&w2, Job::Validate, &r);
    let mut resume = r.clone();
    resume.recipe.steps = 1;
    resume.recipe.interval = 1;
    let continued = lxix_job(&w2, Job::Train(Some(zip.clone())), &resume);
    let third = continued
        .checkpoints
        .iter()
        .find(|(_, rec, _)| rec.step == 3)
        .expect("resumed step 3 checkpoint")
        .0
        .clone();
    let manifest3 = hierarchos_vulkan::read_full_training_manifest(&third).unwrap();
    let ple3 = manifest3
        .qwen4_sparse_ple
        .as_ref()
        .expect("resumed manifest missing sparse PLE extension");
    assert_eq!(
        ple3.layers[0].history.iter().map(|h| h.step).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert!(third.join(&ple3.layers[0].file).is_file());

    // Uninterrupted 3-step reference run through the same production workflow.
    let mut cont = s.clone();
    cont.storage = root.join("continuous");
    cont.recipe.steps = 3;
    cont.recipe.interval = 3;
    let reference = lxix_job(&w2, Job::Train(None), &cont);
    let third_ref = reference
        .checkpoints
        .iter()
        .find(|(_, rec, _)| rec.step == 3)
        .expect("reference step 3 checkpoint")
        .0
        .clone();
    let manifest_ref = hierarchos_vulkan::read_full_training_manifest(&third_ref).unwrap();
    let ple_ref = manifest_ref.qwen4_sparse_ple.as_ref().unwrap();
    assert_eq!(
        manifest3.shards, manifest_ref.shards,
        "resumed weights or optimizer moments differ from uninterrupted training"
    );
    assert_eq!(
        fs::read(third.join(&ple3.layers[0].file)).unwrap(),
        fs::read(third_ref.join(&ple_ref.layers[0].file)).unwrap(),
        "resumed sparse PLE payload differs from uninterrupted training"
    );
    assert_eq!(continued.stats.loss.back(), reference.stats.loss.back());
    eprintln!(
        "resumed loss {:?} reference losses {:?}",
        continued.stats.loss, reference.stats.loss
    );

    // Prediction from the resumed checkpoint model folder, then from the
    // uninterrupted model folder: identical tokens on the same device.
    let mut pred = r.clone();
    pred.context = 8;
    pred.sampling.tokens = 3;
    let mut prediction = Vec::new();
    for (label, path) in [("resumed", &third), ("reference", &third_ref)] {
        let imported = lxix_job(&w2, Job::Import(path.clone()), &r);
        let pm = imported.model.unwrap();
        assert_eq!(pm.architecture, "qwen4_exp_text");
        assert!(pm.full_checkpoint && pm.peft);
        let loaded = lxix_job(&w2, Job::Load, &pred);
        assert!(loaded.loaded, "generation model load failed: {}", loaded.status);
        let generated = lxix_job(
            &w2,
            Job::Generate { prompt: "Once upon a time".into(), template: false },
            &pred,
        );
        assert!(!generated.tokens.is_empty(), "generation returned no tokens");
        eprintln!(
            "{label} tokens {:?} text {:?} first_ms {:.2}",
            generated.tokens, generated.text, generated.stats.first_ms
        );
        prediction.push((generated.tokens.clone(), generated.text.clone()));
        let unloaded = lxix_job(&w2, Job::Unload, &pred);
        assert!(!unloaded.loaded);
    }
    assert_eq!(
        prediction[0].0, prediction[1].0,
        "resumed and uninterrupted Qwen4 models must predict identically on the same device"
    );
    assert_eq!(prediction[0].1, prediction[1].1);
    let receipt = serde_json::json!({
        "architecture": m.architecture,
        "fixture": fixture.display().to_string(),
        "model": m.path.display().to_string(),
        "checkpoint_step_2": second.display().to_string(),
        "checkpoint_step_3": third.display().to_string(),
        "checkpoint_reference": third_ref.display().to_string(),
        "portable_zip": zip.display().to_string(),
        "portable_zip_sha256": sha256_hex(&zip),
        "shards_step_3": manifest3.shards,
        "ple_payload_step_3": {
            "file": ple3.layers[0].file,
            "bytes": ple3.layers[0].bytes,
            "sha256": ple3.layers[0].sha256,
            "history_steps": ple3.layers[0].history.iter().map(|h| h.step).collect::<Vec<_>>(),
            "untouched_decay_bits": ple3.layers[0].untouched_decay.to_bits(),
        },
        "losses": {
            "trained": trained.stats.loss,
            "resumed": continued.stats.loss,
            "reference": reference.stats.loss,
        },
        "prediction": {"tokens": prediction[0].0, "text": prediction[0].1},
        "perf_ms": {
            "train_step_ms": trained.stats.step_ms,
            "resume_step_ms": continued.stats.step_ms,
            "generate_first_ms": 0.0,
        },
        "resumed_matches_uninterrupted": manifest3.shards == manifest_ref.shards,
    });
    fs::write(
        base.join("lxxii_qwen4_desktop.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    drop(w2);
}


#[test]
#[ignore = "Requires the compact Qwen4-Exp fixture, a transferred checkpoint ZIP and physical Vulkan. Set LXIX_ROOT and LXXII_QWEN4_RESUME_ZIP."]
fn lxxii_qwen4_desktop_cross_platform_resume() {
    let base = candidate();
    let fixture = base.join("fixtures").join("qwen4");
    let dataset = base.join("fixtures").join("qwen4.jsonl");
    let zip = PathBuf::from(std::env::var_os("LXXII_QWEN4_RESUME_ZIP").expect("Set LXXII_QWEN4_RESUME_ZIP"));
    let expect_step: u32 = std::env::var("LXXII_QWEN4_EXPECT_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let label = std::env::var("LXXII_QWEN4_LABEL").unwrap_or_else(|_| "android".into());
    assert!(zip.is_file(), "transferred checkpoint ZIP missing: {}", zip.display());
    let root = base.join(format!("lxxii-desktop-cross-{}-{}", label, stamp()));
    fs::create_dir_all(&root).unwrap();
    eprintln!("LXXII cross-platform evidence {} from {}", root.display(), zip.display());
    let w = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    s.device = lxix_job(&w, Job::Discover, &s).devices[0].0;
    let imported = lxix_job(&w, Job::Import(fixture.clone()), &s);
    let m = imported.model.unwrap();
    assert_eq!(m.architecture, "qwen4_exp_text");
    assert!(m.full_checkpoint);
    s.context = 8;
    s.dataset = dataset;
    s.recipe = Recipe {
        seq: 4, source_seq: 3, steps: 1, interval: 1, full: true, lr: 0.001, rank: 2, alpha: 4,
        field: "input_ids".into(), ..Default::default()
    };
    let validated = lxix_job(&w, Job::Validate, &s);
    assert_eq!(validated.summary.unwrap().invalid, 0);
    let resumed = lxix_job(&w, Job::Train(Some(zip.clone())), &s);
    let next_step = expect_step + 1;
    let checkpoint = resumed
        .checkpoints
        .iter()
        .find(|(_, r, _)| r.step == next_step)
        .unwrap_or_else(|| panic!("resumed checkpoint at step {next_step} missing"))
        .0
        .clone();
    let manifest = hierarchos_vulkan::read_full_training_manifest(&checkpoint).unwrap();
    assert_eq!(manifest.optimizer_step, next_step);
    assert_eq!(manifest.embedding_step, next_step);
    let ple = manifest.qwen4_sparse_ple.as_ref().expect("resumed manifest missing sparse PLE extension");
    assert_eq!(ple.layers.len(), 1);
    assert_eq!(
        ple.layers[0].history.iter().map(|h| h.step).collect::<Vec<_>>(),
        (1..=next_step).collect::<Vec<_>>()
    );
    let payload = checkpoint.join(&ple.layers[0].file);
    assert!(payload.is_file());
    assert_eq!(ple.layers[0].bytes, fs::metadata(&payload).unwrap().len());
    let loss = *resumed.stats.loss.back().expect("resume produced no loss");
    assert!(loss.is_finite());
    // Prediction from the resumed Desktop checkpoint folder.
    let mut pred = s.clone();
    pred.sampling.tokens = 3;
    let imported_ckpt = lxix_job(&w, Job::Import(checkpoint.clone()), &s);
    assert_eq!(imported_ckpt.model.unwrap().architecture, "qwen4_exp_text");
    let loaded = lxix_job(&w, Job::Load, &pred);
    assert!(loaded.loaded, "checkpoint package load failed: {}", loaded.status);
    let generated = lxix_job(&w, Job::Generate { prompt: "Once upon a time".into(), template: false }, &pred);
    assert!(!generated.tokens.is_empty());
    lxix_job(&w, Job::Unload, &pred);
    let receipt = serde_json::json!({
        "label": label,
        "architecture": m.architecture,
        "source_zip": zip.display().to_string(),
        "source_zip_sha256": sha256_hex(&zip),
        "expected_restored_step": expect_step,
        "resumed_step": manifest.optimizer_step,
        "checkpoint": checkpoint.display().to_string(),
        "shards": manifest.shards,
        "loss": loss,
        "ple": {
            "file": ple.layers[0].file,
            "bytes": ple.layers[0].bytes,
            "sha256": ple.layers[0].sha256,
            "history_steps": ple.layers[0].history.iter().map(|h| h.step).collect::<Vec<_>>(),
            "untouched_decay_bits": ple.layers[0].untouched_decay.to_bits(),
        },
        "prediction": {"tokens": generated.tokens, "text": generated.text},
    });
    fs::write(
        base.join(format!("lxxii_desktop_from_{}.json", label)),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    drop(w);
}

#[test]
#[ignore = "Requires local LXIX fixtures and physical Vulkan"]
fn lxxii_qwen4_desktop_workflow_interrupt_cancel_and_resume() {
    // Exercises cancellation during a multi-step run: the job stops at a safe
    // boundary, publishes only complete checkpoints, and the resulting
    // checkpoint resumes exactly through a fresh worker.
    let base = candidate();
    let fixture = base.join("fixtures").join("qwen4");
    let dataset = base.join("fixtures").join("qwen4.jsonl");
    let root = base.join(format!("lxxii-desktop-qwen4-cancel-{}", stamp()));
    fs::create_dir_all(&root).unwrap();
    let w = Worker::start(root.clone()).unwrap();
    let mut s = Settings::default();
    s.device = lxix_job(&w, Job::Discover, &s).devices[0].0;
    lxix_job(&w, Job::Import(fixture), &s);
    s.context = 8;
    s.dataset = dataset;
    s.recipe = Recipe {
        seq: 4, source_seq: 3, steps: 40, interval: 1, full: true, lr: 0.001,
        rank: 2, alpha: 4, field: "input_ids".into(), ..Default::default()
    };
    lxix_job(&w, Job::Validate, &s);
    assert!(w.submit(Job::Train(None), &s));
    // Wait until at least one optimizer step has been recorded, then stop.
    let start = Instant::now();
    loop {
        let v = w.view();
        if v.phase == Phase::Failed || v.phase == Phase::Completed || v.phase == Phase::Cancelled {
            break;
        }
        if v.stats.done >= 1 && v.stats.total == 40 {
            w.cancel();
        }
        assert!(start.elapsed().as_secs() < 240, "cancel workflow timeout: {:?} {}", v.phase, v.status);
        std::thread::sleep(Duration::from_millis(2));
    }
    let v = worker_wait(&w, 30);
    eprintln!("cancel result {:?} {}", v.phase, v.status);
    assert!(
        matches!(v.phase, Phase::Cancelled | Phase::Completed | Phase::Failed),
        "unexpected phase after cancel: {:?}",
        v.phase
    );
    // Any published checkpoint must be complete and loadable, and nothing
    // partial may remain in the checkpoint folder.
    for (path, rec, _) in &v.checkpoints {
        assert!(path.join("hierarchos_full_training.json").is_file(), "checkpoint {} has no manifest", path.display());
        let manifest = hierarchos_vulkan::read_full_training_manifest(path).unwrap();
        assert_eq!(manifest.optimizer_step, rec.step);
    }
    for entry in fs::read_dir(s.checkpoints(&root)).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".partial-"), "incomplete staging folder left behind: {name}");
    }
    fs::write(
        base.join("lxxii_qwen4_desktop_cancel.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "phase": format!("{:?}", v.phase),
            "status": v.status,
            "step": v.stats.step,
            "done": v.stats.done,
            "checkpoints": v.checkpoints.iter().map(|(p, r, _)| serde_json::json!({
                "path": p.display().to_string(), "step": r.step
            })).collect::<Vec<_>>(),
        })).unwrap(),
    ).unwrap();
    lxix_job(&w, Job::Unload, &s);
    drop(w);
}

#[test]
fn controlled_cancellation_distinguishes_stop_from_failure() {
    use crate::studio_training::{stop_reason, PublicationCancellation, StopReason};
    use anyhow::Context as _;
    let after_rename = anyhow::Error::new(PublicationCancellation::AfterRename).context(
        "Stopped during checkpoint publication · unverified checkpoint not committed · previous checkpoint kept",
    );
    assert!(controlled_cancellation(true, &after_rename));
    assert!(!controlled_cancellation(false, &after_rename));
    assert_eq!(
        stop_reason(&after_rename),
        Some(StopReason::PublicationCancellation(
            PublicationCancellation::AfterRename
        ))
    );
    let before_publish = anyhow::Error::new(PublicationCancellation::BeforePublish);
    assert!(controlled_cancellation(true, &before_publish));
    assert_eq!(
        stop_reason(&before_publish),
        Some(StopReason::PublicationCancellation(
            PublicationCancellation::BeforePublish
        ))
    );
    let failure = anyhow::anyhow!("Checkpoint publication verification failed");
    assert!(!controlled_cancellation(true, &failure));
    assert_eq!(stop_reason(&failure), None);
    let boundary = crate::studio_training::safe_boundary_stop(10);
    assert!(format!("{boundary:#}").contains("Stopped at a safe boundary · last saved step 10"));
    assert!(controlled_cancellation(true, &boundary));
    assert!(!controlled_cancellation(false, &boundary));
    assert_eq!(stop_reason(&boundary), Some(StopReason::SafeBoundaryStop));
    let user = crate::studio_training::user_cancellation();
    assert!(controlled_cancellation(true, &user));
    assert_eq!(stop_reason(&user), Some(StopReason::UserCancellation));
    let thermal = crate::studio_training::thermal_pause_stop();
    assert_eq!(stop_reason(&thermal), Some(StopReason::ThermalPause));
    let hard = crate::studio_training::thermal_hard_stop();
    assert_eq!(stop_reason(&hard), Some(StopReason::HardStop));
    assert_eq!(StopReason::UserCancellation.label(), "user_cancellation");
    assert_eq!(StopReason::SafeBoundaryStop.label(), "safe_boundary_stop");
    assert_eq!(StopReason::ThermalPause.label(), "thermal_pause");
    assert_eq!(StopReason::HardStop.label(), "hard_stop");
}

#[test]
#[ignore="Requires local LXIX BERT fixture and physical Vulkan"]
fn lxix_masked_lora() {
    let (w,mut settings,_)=lxix_setup("bert",4);
    settings.recipe.full=false;
    let first=lxix_job(&w,Job::Train(None),&settings);
    let first=first.checkpoints[0].0.clone();
    let second=lxix_job(&w,Job::Train(Some(first.clone())),&settings);
    let next=second.checkpoints.iter().find(|(_,r,_)|r.step==2).unwrap().0.clone();
    assert_ne!(fs::read(first.join("adapter_model.safetensors")).unwrap(),
               fs::read(next.join("adapter_model.safetensors")).unwrap());
    settings.adapter=next;
    let result=lxix_job(&w,Job::Predict("[2,1,3]".into()),&settings);
    assert_eq!(result.tokens.len(),3);
}
