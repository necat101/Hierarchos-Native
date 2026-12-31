# Hierarchos Studio v0.3.0-rc.5 — local release candidate

Status: **local release candidate — not publicly signed, published or
distributed.** `studioRelease` is unsigned and requires owner signing; the
project-wide license decision is open. No GitHub push, tag, merge or
publication was performed.

## What is new in rc.5

rc.5 is an Android reliability update and a small Desktop UI guidance and
layout fix. All
Android changes are Java-only: the production native library
(`a682ba12…`, 40,325,416 bytes) is **unchanged** from rc.3/rc.4 and keeps its
exact qualification identity. The Desktop Studio executable was rebuilt
(`6892ffc2…`, 37,139,968 bytes).

### Android Studio (versionCode 30005, versionName 0.3.0-rc.5)

- **Consecutive resident generations** no longer fail with a false memory
  refusal. The native admission step runs before the app reuses its retained
  resident graph, so the app's own resident buffers were counted as
  unavailable memory ("Estimated 3489 MiB exceeds 3095 MiB available"). For
  plain resident-eligible `generate`/`forward` requests the app now adds the
  resident session's live buffer bytes (reported by the engine) back to the
  available memory, capped at total memory. Streaming, adapter, logits/router
  capture, operands, cache continuation and `residentSession:false` requests
  are not changed.
  Measured on the final APK (SmolLM2-135M-Instruct, "Hello", 15-token limit):
  20 of 20 warm generations completed with 0 MiB peak memory and 0 ms load
  (median 383.5 ms total, 363–391 ms; median decode 21.6 tok/s).
- **Long-conversation graphics reset is handled safely.** The resident graph
  tape grows with prompt and output length. On the 5th turn of a repeated
  chat (about 190 prompt tokens) the Adreno driver reports a device loss. rc.5
  classifies the failure, releases the native session, marks the model
  unloaded, clears cached capabilities and shows a plain hint: "The model was
  unloaded after the graphics reset. If the conversation is long, tap Clear
  conversation to shorten it; otherwise try again, or turn on 'Stream weights
  from storage' above." It never retries automatically. Clear conversation
  followed by a normal generation succeeded (10 tokens, 3,385 MiB peak,
  3,042 ms, load 1,439 ms).
- **Memory failures explain what to do.** A request above the memory budget
  reports the required and available memory and advice (stream weights,
  shorten prompt or reply, unload the model, close other apps). When a model
  is loaded the hint carries an **Unload model (free memory)** button; it
  unloaded in 220 ms and the retry completed (3,255 ms, load 1,523 ms).
- **Quieter status and cleaner code.** Capability refreshes no longer
  overwrite a failure receipt, failure hints stay on the page that owns the
  job, and the model library import path drops a duplicated helper.

### Desktop Studio (Windows)

- **Sidebar layout at the minimum window size (800×640).** The "Settings"
  entry was partly hidden by the sidebar footer. The footer reserve (70 px, or
  90 px with an adapter), logo spacing and group-label spacing were reduced so
  all nine navigation entries and the footer are visible at 800×640.
- **UI guidance in `hierarchos-gui/src/studio/main.rs`** (55 added, 10 removed
  lines since the rc.4 executable `bb29134d…`): Training shows a "Select a
  model to train" card with a "Go to Models" action when no model is
  selected, the objective reads "not selected" when empty, a hint explains
  why Start training is disabled, and notes give the next step, dataset path,
  checkpoint folder and post-training steps; Checkpoints has an empty-state
  card with an "Open Training" action; Devices keeps the technical details
  line in a collapsing "Technical details" section; the footer wording is
  "Loaded · streamed weights" / "Loaded · resident weights" /
  "Selected · not loaded" / "Local · Vulkan" with an "Adapter · <name>"
  line when an adapter is selected. No Vulkan compute code changed.
- The final executable `6892ffc2…` adds only the sidebar footer reserve and
  spacing constants on top of the build `e393770e…` used for the interactive
  acceptance.
- The portable Windows bundle now also carries `hierarchos-native-cli.exe`
  (`3ebabd8a…`, 46,763,520 bytes).

### Artifacts built from the integrated source

- `studioRc` (non-debuggable, local debug-key signed, test only):
  `36591a342b4cc006ce92ee3ba455921eae6f1655cd38285c207b8724e14ce11a`
  (40,578,788 bytes);
- `studioRelease` (non-debuggable, **unsigned**):
  `0cb953a55ee65645076695da9e9f12c5a2651b7840a3fe53bafd709deafda6da`
  (40,574,692 bytes);
- checks APK (validation only, built with `-PstudioChecks`):
  `fad1dd890eb6c9a4…` (42,070,214 bytes);
- all three APKs are versionCode 30005, versionName 0.3.0-rc.5 and embed
  `lib/arm64-v8a/libhierarchos_android.so` = `a682ba12…`;
- release lint `:app:lintStudioRc`: 0 errors, 53 warnings.

## Device verification performed for rc.5

Physical Galaxy S25+ (Android 17, Adreno 830, 1440×3120 at 600 dpi
physical / 720 dpi override). The rc.5 test APK was installed in place over
rc.4 without uninstalling or clearing data (versionCode 30004 → 30005).
Evidence: `EVIDENCE/res_campaign.json`, `EVIDENCE/res_campaign_*.json`,
`EVIDENCE/android_walk.json`, `EVIDENCE/android_export_evidence.json`.

### Resident reliability campaign (final APK, production UI)

- **Warm:** 20/20 warm hits (0 MiB peak, 0 ms load); median 383.5 ms.
- **Release/reload:** 5/5 unloads (238–270 ms) followed by 5/5 reload
  generations (3,385 MiB peak, load 1,683–2,022 ms, completed).
- **Cold restart:** 5/5 force-stop and restart generations completed
  (3,385 MiB peak, load 1,646–1,833 ms).
- **Long conversation / device loss:** turns 1–4 completed (41, 78, 115, 152
  prompt tokens; peak 3,385 / 3,806 / 4,227 / 0 MiB). Turn 5 hit the real
  device loss; the hint above appeared, the model was marked unloaded and the
  app stayed responsive. Clear conversation + generation recovered.
- **Memory:** refusal for a 4000-token reply (needs about 29,087 MiB, about
  6,000 MiB available) with plain advice; with the model loaded the
  "Unload model (free memory)" button unloaded in 220 ms and the retry
  completed.

### Training and export on the final APK

- Generation before training: completed, 10 tokens, 3,385 MiB peak, 3,431 ms
  (load 1,797 ms). **Train LoRA with the resident graph held**: completed in
  15,792 ms, checkpoint `20d8acd8-1b2f-4dfa-8e6c-257a012494ca`, 3,490 MiB peak,
  28 records streamed, loss `3.7752833366394043`. Generation after training:
  completed (2,813 ms, 3,385 MiB peak).
- Unload (237 ms), then **full training**: completed in 19,665 ms, checkpoint
  `05782259-04b1-4298-be44-f236c13d163c`, 3,490 MiB peak, 28 records
  streamed.
- **Export latest checkpoint to folder** (logged SAF folder
  `Download/Hierarchos RC Test`): `Hierarchos-05782259-20261229-033856` with
  `model.safetensors` (538,090,456 B, sha256 `5aa1921c…`), `config.json`,
  `tokenizer.json`, `tokenizer_config.json`, `hierarchos-checkpoint.zip`
  (1,402,781,041 B), `manifest.json` (`portableModel.format = safetensors`).
- **Export latest LoRA adapter to folder**: "Export adapter completed ·
  299 ms · Exported Hierarchos-20d8acd8-20261229-034057 · 6 files · read-back
  SHA-256 verified · staged then renamed": `adapter_model.safetensors`
  (560,760 B, sha256 `77af7f13…`), `adapter_config.json`,
  `adapter_identity.json`, `android.json`, `hierarchos_adapter_optimizer.safetensors`,
  `manifest.json`.

### Additional campaign sections (final APK, production UI)

- **Model switch:** 5 cycles SmolLM2-135M-Instruct to GPT-2 fixture and
  back: gpt2 generation 5/5 (368–476 ms, 6 MiB peak, 4 tokens), SmolLM2
  generation 5/5 (3,609–3,690 ms, 3,385 MiB peak, load 1,720–1,802 ms, 2 tokens).
- **Background/foreground:** HOME, 4 s in background, relaunch, generation:
  3/3 completed (3,732–3,868 ms, 3,385 MiB peak, load 1,654–1,708 ms).
- **Adapter apply/unload (partial):** cycle 1 completed: apply latest adapter
  (20d8acd8…), adapted generation 2,714 ms (3,385 MiB, 2 tokens), unload
  adapter, base generation 2,368 ms. Cycles 2–3: the adapted generation was
  refused with "Not enough free memory for this run: it needs about 3489 MiB
  and 2922–2960 MiB is available" because the device was under real memory
  pressure after about 30 resident 3.4 GB loads/unloads in one session
  (`dumpsys meminfo`: Lost RAM 3,890,869K of 11,379,860K; MemAvailable about
  3.3 GB). The resident base generation after adapter unload stayed a
  resident hit (0 MiB peak, 383–387 ms). The campaign was stopped after the
  second refusal. Adapter requests do not receive the resident-buffer
  add-back, so a resident-to-adapter switch needs the strict memory budget:
  unload the model or enable "Stream weights from storage" first under
  memory pressure.
- **Cancel during generation:** not captured on rc.5 (see below).
- **Accessibility subset:** font scale 1.3 (Chat, Models, Training, Device,
  Settings) and landscape (Chat, Models, Training) captured; the inspected
  screenshots show wrapped status text and readable controls; settings were
  restored (font 1.0, auto-rotation). The keyboard-in-landscape step and the
  full matrix were not completed; the harness clipping check was not
  conclusive in portrait.

## Desktop verification performed for rc.5

- Interactive 25-step acceptance was executed on build `e393770e…` (the rc.5
  source before the sidebar footer fix) with a clean test profile: model
  import/load/chat, dataset validation, LoRA training/cancel/resume, adapter
  export/load/unload, context-limit error, full-parameter training, portable
  ZIP export and reimport, and generation. See
  `EVIDENCE/rc5_desktop_acceptance.md`.
- The final build `6892ffc2…` was checked with an isolated profile at
  1100×790 and at the minimum 800×640: all nine navigation entries (including
  Settings) and the footer are fully visible. The owner profile was restored
  byte-identically after the acceptance session
  (`EVIDENCE/rc5_owner_restore_verify.json`).

## Audit

One independent audit was run on this candidate after packaging; its report
and the remediation record are in `EVIDENCE/rc5_audit.md` and
`EVIDENCE/rc5_audit_remediation.md`.

## Not re-run in rc.5 (honest scope)

- **Frozen numerical campaign:** unchanged native `a682ba12…` carries the
  rc.3 campaign and the rc.4 repeat build by exact hash identity (strict 77
  PASS + 6 frozen UNSUPPORTED, 7,091/7,091 comparisons; key 811/811;
  acceptance 1,298/1,298; full-extra 176/176; joint-image 328/328; probe
  406/406; extended 2,361/2,361; fresh inference 238/238; joint-extra 8/8;
  switch 87/87 exact; continuity bits and values equal).
- **Matched performance campaigns:** no predeclared paired rc.4/v0.2.8
  campaign was run on Android or Desktop in this window; the rc.5 receipts
  above are single-arm measurements.
- **Rust regression suites:** not re-run in this window (disk free was about
  1.5 GiB, too small for a Rust test build); the native library is unchanged
  by exact hash, the Android changes are Java-only, and the CLI build was
  checked with `--help` and `architectures --json`.
- **Cross-platform reimport on Desktop of the Android-exported rc.5 model:**
  not run in this window (the Android exporter is unchanged Java and its
  output structure and hashes are recorded above; rc.3 established the
  independent Transformers load and Desktop reimport on the same exporter).
- **Android cancel during a running generation:** not captured on rc.5. A
  60-token and a 150-token attempt completed in 3.4–7.9 s before the Stop
  control could be located, and uiautomator dumps stall while a job animates;
  the Stop control was never tapped by the harness. The cancel machinery is
  unchanged from rc.2/rc.3 where cancellation was verified.
- **Android and Desktop accessibility:** a subset was exercised (see
  `EVIDENCE/rc5_desktop_a11y.json`, `EVIDENCE/rc5_android_a11y.json`); the
  full stress matrix and Desktop zoom were not completed.
- **Android adapter campaigns under memory pressure:** 1 of 5 adapted
  apply/unload cycles completed before the memory preflight refused further
  adapted runs (see above).

## Known limitations

- `studioRelease` is unsigned; owner must sign with a release key outside the
  repository.
- No top-level project license has been chosen.
- The test APK `studioRc` is debug-key signed and must not be distributed.
- Resident chat memory grows with prompt and output length; long
  conversations can exhaust the Adreno driver's memory and end in a graphics
  reset (handled as described above). Use Clear conversation, a shorter
  reply, or "Stream weights from storage" for long chats.
- Android is FP32-only; quantized weights are unsupported; FP16/BF16 conversion
  depends on loader support.
- Training runs in the foreground; backgrounding stops the job safely at the
  next boundary and keeps the latest committed checkpoint.
