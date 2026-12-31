# Changelog

## 0.3.0-rc.10 (local release candidate, not publicly released)

Tenth local release candidate. Path-remapped production rebuild from the
sanitized source tree; no computation, shader, public API or numerical-contract
change relative to v0.3.0-rc.9. Android `versionCode` 30010, `versionName`
`0.3.0-rc.10`. The authoritative build configuration is
`scripts/build-production.ps1`. Adds the focused signing-migration workspace
backup/restore workflow (`WorkspaceBackup.java`, Settings → Local data) with a
versioned integrity manifest, safe extraction and empty-workspace restore guard.
See `RELEASE_NOTES_v0.3.0-rc.10.md`.

## 0.3.0-rc.6 (local release candidate, not publicly released)

Sixth local release candidate. Android resident-inference reliability and
session accounting; the shared Vulkan transformer inference path now takes a
phase checkpoint after each decoder layer, and the Desktop executable is
rebuilt from the same source. No numerical contract change. See
`RELEASE_NOTES_v0.3.0-rc.6.md`.

### Inference reliability (shared `hierarchos-vulkan/src/transformer.rs`; Android native + Desktop executable)

- The inference forward calls `commands.optional_phase_checkpoint()?` after
  each decoder layer (+6 lines), bounding deferred submission slices on the
  Android deferred-wait policy. The rc.5 long-conversation graphics reset
  (`ERROR_DEVICE_LOST` at about 190 prompt tokens) no longer occurred: 30/30
  resident multi-turn generations completed up to 489-token sequence
  capacity in the rc.6 campaign.
- Production native `a7c8c987…` (40,330,880 bytes) built twice
  byte-identically; frozen campaign `c65-lxxxiv12-rc` passed (strict 77 PASS
  + 6 frozen UNSUPPORTED, 7,091/7,091; key 811/811; acceptance 1,298/1,298;
  full-extra 176/176; joint-image 328/328; probe 406/406; extended
  2,361/2,361; fresh inference 238/238; joint-extra 8/8; switch 87/87 exact;
  continuity equal; negative controls 22/22 with 847 identical shader
  artifacts).

### Android Studio (versionCode 30006, versionName 0.3.0-rc.6)

- Session accounting in `hierarchos-android/native` (`jobs.rs`, `lib.rs`) and
  the chat receipt: each completed generation prints a `Session · …` line
  with graph state, context/required capacity, requested tokens, estimate,
  GPU live/peak/reserved MiB, allocations, submissions, dispatches and
  Vulkan result. Timings expose `graphState`, `requiredSequenceCapacity`,
  resident/adapter graph flags, memory bytes and counters.
- `RuntimeState.java`: `residentReclaim` credits the retained resident
  session buffers for adapted `generate`/`forward` requests too, and resident
  hits report `peakGpuBytes`.
- Release lint: 0 errors, 53 warnings.

### Verification (honest scope)

- Android reliability on the final `studioRc` APK (production UI): resident
  multi-turn 30/30 completed (3 conversations, graph rebuilt 19 / reused 11
  times, 2 recoverable memory refusals after 474- and 473-prompt-token turns,
  0 device loss); boundary ladder 8192 context limit, 4000 memory refusal,
  failure-button unload (14 ms) and recovery, capacity 330 at context 361
  completed with replies 480/700/950 refused; five adapter attach/unload
  cycles with the saved 30-tensor adapter and base text restored 5/5;
  streamed-weights generation and return to the resident graph; unload/reload
  switch; two background/foreground returns in the same process with the
  graph rebuilt; 7 generation-cancellation attempts cancelled at a safe
  boundary (counting, Cobalt and story prompts, reply 150 and 330, and with
  the adapter attached) each followed by a completed recovery, plus 3 late
  stop taps kept as completed runs. The cancellation section was interrupted
  once by removing and force-stopping the app from Settings on the test
  device (not an app crash) and resumed after ADB reconnected.
- Desktop final exe `94631e40…`: 12 interactive steps on a clean profile
  (import, chat, dataset, LoRA, adapter export/load/unload, full training,
  portable ZIP export, folder import, model switch, exit) plus 1100×790 and
  800×640 smoke exit 0; owner profile restored byte-identically. Full 25-step
  matrix not re-run. The full-checkpoint portable ZIP is resume-class and not
  importable as a model (Models import asks for a local Hugging Face model
  folder; documented gap).
- Rust: GUI suites 94 passed / 0 failed / 30 ignored; Vulkan lib tests 1,319
  passed / 29 failed / 41 ignored in the debug test profile (not triaged);
  CLI tests not run. Predicate false.
- CLI: `--help` and `architectures --json` exited 0 (`EVIDENCE/rc6_cli_smoke.json`).
- Not run: interchange on rc.6, accessibility matrices, RDNA3 and Android
  matched performance.

## 0.3.0-rc.5 (local release candidate, not publicly released)

Fifth local release candidate. Android resident-inference reliability fixes
(Java only) and Desktop UI guidance/layout fixes. The native library
(`a682ba12…`) is unchanged from rc.3/rc.4. See `RELEASE_NOTES_v0.3.0-rc.5.md`.

### Android reliability (Java only, versionCode 30005)

- Consecutive resident generations no longer fail with a false memory
  refusal: for plain resident-eligible `generate`/`forward` requests the app
  adds the resident session's live buffer bytes back to the memory available
  to the native admission check (capped at total memory). Measured 20/20 warm
  hits on the final APK (0 MiB peak, median 383.5 ms).
- A graphics reset (device loss) during a long resident conversation is now
  classified: the native session is released, the model is marked unloaded,
  cached capabilities are cleared and a plain hint explains what to do (Clear
  conversation, or turn on "Stream weights from storage"). No automatic
  retry. Clear conversation followed by a generation recovers on the same
  app session.
- Memory refusals show the requirement and availability with advice. While a
  model is loaded the hint offers **Unload model (free memory)**; the unload
  takes about 220 ms and the retry succeeds.
- Failure hints stay on the page that owns the job, capability refreshes no
  longer overwrite a failure receipt, and the model library import path drops
  a duplicated helper.

### Desktop (Windows, `hierarchos-gui/src/studio/main.rs` only; no Vulkan compute change)

- Sidebar at the minimum 800×640 window: adapter-aware footer reserve (70/90
  px) and logo/label spacing reduced so the "Settings" entry and the footer
  are fully visible.
- Training guidance: "Select a model to train" card with "Go to Models" when
  no model is selected, "not selected" objective label, disabled-start hint,
  next-step/dataset/checkpoint/post-training notes. Checkpoints empty-state
  card with "Open Training". Devices technical line moved into a collapsing
  "Technical details" section. Footer wording "Loaded · streamed weights" /
  "Loaded · resident weights" / "Selected · not loaded" / "Local · Vulkan"
  and an "Adapter · <name>" line.
- Rebuilt `hierarchos-studio.exe` (`6892ffc2…`; the interactive acceptance
  build `e393770e…` plus the sidebar footer constants). The portable bundle
  includes `hierarchos-native-cli.exe` (`3ebabd8a…`).

### Release engineering

- Version 0.3.0-rc.5 / versionCode 30005 across Android artifacts; rc.5
  package `studio-lxxxiv11-rc` with Android APKs (test, unsigned release,
  checks), Windows Desktop bundle (Studio + CLI), sources, docs, provenance
  records and SHA-256 verification.
- Release lint: 0 errors, 53 warnings. One independent audit recorded in the
  package evidence.

## 0.3.0-rc.4 (local release candidate, not publicly released)

Fourth local release candidate. Android application UI/UX polish and release
hygiene only; the production native library and the Desktop executable are
unchanged from rc.3 and keep their exact qualification identities.

### Android product polish (Java/UI only)

- Navigation is now **Home, Models, Chat, Training, Device, Settings**. The
  internal job counter and Vulkan-inventory wording no longer appear in the
  status line; user-facing states read "working…", "completed", "failed" or
  "cancelled" with plain descriptions.
- Models show a human-readable name (Hugging Face repository id or the model's
  configured name) with architecture, FP32 precision, tensor count, weight size
  and load estimate. Selecting another model explains memory release; the
  active model panel shows loaded/not-loaded state.
- Training page reorganized: short LoRA vs full-training explanation, training
  method buttons (`LoRA (adapter)` / `Full training (all weights)`), presets,
  common fields (**Learning rate**, **Steps**, **Sequence length**, **Batch
  size**, **LoRA rank** with automatic alpha = 2× rank), validation state,
  preflight line, actions, checkpoint status, output-folder export panel and a
  separate **Advanced** panel (objective/optimizer details, JSONL field, sample
  text override, backend limits, persisted configuration summary, reset).
- Chat page: **Message** and **Reply length (tokens)** fields, clearer chat
  template vs raw completion explanation, greedy-decoding note and explicit
  empty states when no model is selected.
- First-run welcome guide rewritten with direct actions (import a local model,
  download a model, open the model library, start a conversation, fine-tune a
  model, skip guide). Settings gains an **About** panel with the app version
  and the Hierarchos-Native engine attribution; Device page keeps technical
  details (API level, Vulkan version, driver, policy) in a diagnostics line.
- Feedback wording improved across training progress, dataset import, memory
  check, unload/release messages and checkpoint summaries. All previous
  training configuration persistence, validation and checkpoint logic is
  unchanged.

### Release engineering

- Version `0.3.0-rc.4`, versionCode `30004`. `studioRc` (non-debuggable,
  local test key) and unsigned `studioRelease` rebuilt from the integrated
  source; checks APK built for validation only; `:app:lintStudioRc` passes with
  0 errors.
- Controlled repeat build of the rc.3/rc.4 production native reproduced
  `a682ba12...` byte-identically on the same host (`prior_match=True`,
  cargo exit 0, 659.8 s), so `production_native_reproducibility_verified` is
  true for the unchanged native identity.
- Public release tree hygiene: historical internal working notes and evidence
  packs are kept out of the proposed public release tree; retained validation
  harnesses use environment-variable paths instead of personal paths. The
  clean local integration branch is rooted on the v0.2.8 public baseline.


## 0.3.0-rc.3 (local release candidate, not publicly released)

Third local release candidate. Not publicly signed, published or distributed;
the owner license decision and owner release signing remain open.

### Full-model SafeTensors export and interoperability

- **Fixed full-model export mapping**: exporting a full-training checkpoint now
  writes the Hugging Face SafeTensors sidecar written at training publication
  as `model.safetensors` (standard tensor names/shapes, FP32, weights only,
  tied embeddings preserved) together with `config.json`, `tokenizer.json`,
  `tokenizer_config.json`, the verified `manifest.json` (entry roles and
  `portableModel` declaration) and `hierarchos-checkpoint.zip` (native
  weight + AdamW moment shards for exact resume, never presented as model
  weights). The first rc.3 export attempt exposed a Java exporter bug that
  emitted only native shards; the fix is Java-only, so the qualified native
  bytes did not change again.
- **Independent verification**: the actual Android-exported model loads in
  Transformers 4.57.3 with the trusted built-in `LlamaForCausalLM` definition
  (no missing/unexpected/mismatched keys, tied storage shared, 272/272 tensors
  changed from base, finite logits, greedy chat generation "The Cobalt Kestrel
  is a solar-powered mobile library."). Android and Desktop reimports of the
  exported folder were verified, including Desktop streamed load and chat.
- **Reusable verifier**: full export and LoRA adapter export positive cases and
  missing config/tokenizer/weights, corrupt offsets, wrong dtype, wrong base
  identity, wrong rank, missing adapter tensor, unsupported architecture and
  valid-retry regression cases (13/13 as expected).

### Android native

- **Adreno full-training fix**: the tied shared LM head (`SharedLmHeadParameter`)
  AdamW gradient accumulation is dispatched in bounded 1D ranges on Android
  using the new `gradient_accumulate_range.spv` shader (manifest entry added),
  keeping the graph within the Adreno dispatch range limit. Production native:
  `a682ba12833b2b1da1cc266a5a447cbde634a045157f63adf35fef0e5f8ee81e` (40,325,416 bytes), replacing rc.2
  `2ba5d0fd...`. The complete frozen campaign was re-run on these exact bytes.

### Release engineering

- Version `0.3.0-rc.3`, versionCode `30003`; `studioRc` non-debuggable
  debug-key test build, `studioRelease` non-debuggable unsigned owner-signing
  artifact. Installed in place over rc.2 with data preserved and verified
  hash-matching.
- Target-filtered dependency notice completion: 170 of 173 unresolved metadata
  entries are not shipped; 3 are workspace-local MIT crates; Android-only
  `cesu8 1.1.0` and `jni 0.21.1` notices/licenses added.
- Release-tree review, fingerprint attribution and projection geometry
  analysis completed; Blocked32x32 remains deferred to v0.3.1.

## 0.3.0-rc.2 (local release candidate, not publicly released)

Second local release candidate. Not publicly signed, published or distributed;
the owner license decision and owner release signing remain open.

### Android Studio

- **Training form persistence**: one authoritative `trainingConfig` object
  (schema `hierarchos-training-config-v1`) stores supported training settings
  across tab changes, activity recreation, rotation, background/foreground,
  process restart and app restart. Fields are validated and rebound/cleared when
  the model, dataset, URI permission or schema is invalid. Training is never
  auto-resumed; reset-to-defaults is available in the Training page.
- **Adapter import hardening**: archive allowlist, duplicate/traversal rejection,
  SafeTensors shape inspection and semantic validation against the selected base
  model (rank, alpha, target modules, tensor pairs, shapes). The PEFT key prefix
  resolver maps `base_model.model.model.layers.N...` to base keys
  `model.layers.N...`.
- **Release lint** enabled (`checkReleaseBuilds = true`, `abortOnError = true`)
  for the rc.2 variants: 0 errors / 54 warnings, no blanket suppressions.
- **Production native rebuilt from current source**:
  `2ba5d0fd8456fc8c2312855dac766c2f752bbef09b287a6cd2517fe6ac298d99`
  (40,328,856 bytes), replacing the rc.1 native `af0f99a7...`; includes the
  central LoRA target ownership fix. All rc.2 APKs embed `2ba5d0fd...`.
- Version `0.3.0-rc.2`, versionCode `30002`; `studioRc` non-debuggable
  debug-key test build, `studioRelease` non-debuggable unsigned owner-signing
  artifact. Installed in place over the prior debug-key build with no
  uninstall/data clear; verified non-debuggable, matching APK/native hashes and
  preserved workspace/model selection.

### Adapter interoperability

- Desktop → Android: a Desktop-trained standard PEFT LoRA adapter (rank 8,
  alpha 16, `q_proj`, 30 target modules / 60 tensors) was imported through the
  production picker. Adapted greedy generation on the 41-token clean prompt
  `"Who was the Cobalt Kestrel built by?"` matched the host reference
  `"It was built by the Cobalt Kestrel."`, while base/restored generation stayed
  `"The Cobalt Kestrel was built by..."`. Reload, unload/base restoration, 14
  rejection controls and compatible further training were exercised.
- Android → Desktop independent PEFT load is protected Phase 7 evidence
  (PEFT 0.18.0).

### Projection screening (diagnostics-only, not promoted)

- **Adreno 830**: 58/58 exact matrix cases, 40/40 blocked32 exact (209,337
  elements, 0 mismatches), dispatch audit matched, 33 eligible shapes.
  Profile-off 10-step mean 8486.0 ms (A) vs 8256.25 ms (B), mean ratio 0.97372
  (−2.63%), 3/4 pairs favorable; forward projection GPU 1074.3 → 902.1 ms
  (−16.03%), total GPU 3770.4 → 3545.2 ms. **No promotion** (below 5% target).
- **RDNA3 host**: 2110/2110 projection dispatches switched to
  `linear_forward_blocked32x32` in arm B; all 4 profile-off pairs bitwise-equal
  losses and identical adapter files; mean wall 14.749 s (A) vs 14.808 s (B),
  +0.40%, 0/4 pairs favorable. **No promotion**.
- Production projection remains the automatic route; blocked32 is compiled
  only under the diagnostics feature.

### Verification and packaging

- Frozen numerical campaign on `2ba5d0fd...`: strict 77 PASS + 6 frozen
  UNSUPPORTED, 83/83 profiles, 7091/7091 passing comparisons, 0 failing/missing;
  key 811/811; acceptance/extra/switch/continuity/fresh-inference surfaces and
  joint_extra 8/8 PASS.
- Thermal/power policy matrix, fresh-process persistence verify and background
  lifecycle checks passed with receipts bound to their APKs/natives.
- Windows portable zip refreshed with unchanged accepted Desktop executable
  `bb29134d...`, updated rc.2 documentation, rc.2 release notes, Cargo
  dependency notices and license texts.
- Known open gates: native repeat-build reproducibility unverified; full-model
  export/independent Transformers load not exercised this window; 173
  platform-specific Cargo locked packages lack local license metadata; owner
  license decision and owner release signing open.

## 0.3.0-rc.1 (historical release candidate, superseded)

First generational release candidate after v0.2.8. Distribution requires owner
signing and authorization; nothing in this candidate is publicly signed. The
rc.1 candidate used `versionCode 30001`, `versionName 0.3.0-rc.1`, and frozen
native `af0f99a7...`; rc.2 supersedes it.

### Android Studio (production application)

- Release build configuration: `versionCode 30001`, `versionName 0.3.0-rc.1`,
  `minSdk 30`, `targetSdk 35`, `arm64-v8a`, label "Hierarchos Studio", launcher
  icon, only the `INTERNET` permission.
- New build types: `studioRc` (non-debuggable, no diagnostics, no test sources;
  local debug-key signing for side-by-side device testing only) and
  `studioRelease` (non-debuggable, unsigned; the owner-signed distribution
  configuration). The existing `studio` (debuggable development) and checks
  builds are unchanged.
- First-run welcome guide on Home: import or download a model, validate a
  dataset, fine-tune, choose an output folder, generate. The guide shows
  detected Vulkan/FP32 readiness, available memory, free app storage and device
  limitations; it can be skipped and reopened from Settings.
- Models: per-model format, weight precision (FP32), disk size, approximate
  load memory, context, training eligibility and active adapter notes; Unload
  and Release controls; switching the base model releases the previous session.
- Training: presets (Recommended rank 16, Balanced rank 8, Low memory rank 2),
  preflight summary, explicit list of backend limits with no hidden
  substitution, and the existing dataset validation.
- Training dashboard: loss history tail, elapsed time, steps/s, thermal state,
  battery, active policy, checkpoint status and output folder.
- Output folder (SAF): choose and persist a folder with the Android folder
  picker (`ACTION_OPEN_DOCUMENT_TREE`), export the latest checkpoint into a new
  `Hierarchos-<id>-<timestamp>` subfolder with standard filenames
  (`adapter_model.safetensors`, `adapter_config.json`, model metadata, portable
  `hierarchos-checkpoint.zip`, `manifest.json`), read-back SHA-256 verification
  and temp-name-then-rename publication where the provider supports it. Existing
  user models are never overwritten. The existing document/ZIP export is kept.
- Performance policy: Conservative, Balanced (default), Performance and
  Advanced modes; pause-at-MODERATE override for Performance/Advanced; prefer
  charging; cooldown 5–120 s (default 15 s); battery reserve 20–60% (default
  30%). SEVERE-or-hotter thermal states and low battery always stop the job.
  Android thermal protection is never disabled.
- Settings: active policy label, policy controls, background behavior (in
  process JNI worker threads, no child processes; safe-boundary stop and
  checkpoint resume when leaving Studio; no background service), dismissible
  Advanced Setup guidance, "Show welcome guide again".
- `android:icon`/`roundIcon` adaptive launcher icon.

### Android/Desktop interoperability

- Exported folder artifacts use the standard SafeTensors file names. Checkpoint
  integrity is checked before export; exported files are read back and
  SHA-256-verified.
- Adapter-to-base binding, base-model switch release and adapter unload semantics
  are documented in `STUDIO.md`, `ANDROID.md` and `TRAINING.md`.

### Vulkan projection optimization (experimental, not promoted)

- Resolved the 60 unshaped forward dispatches: 30 LoRA-B (`linear_forward`,
  K = LoRA rank 4) and 30 `lora_scaled_add` (elementwise). Neither is eligible
  for the forward projection variants. Measured attribution is kept in
  owner-side phase evidence (not part of the public source tree).
- Added the isolated standalone projection benchmark (not distributed)
  (Vulkan timestamp queries, stable buffers/pipelines, alternating order,
  measured ms and ms/FLOPs, readback exactness against production and CPU).
- New experimental shader `hierarchos-vulkan/shaders/linear_forward_rows12x64.comp`
  (12-row × 64-col tile) — measured slower than production on both Adreno 830
  (1.86×) and host RDNA3 (1.36×), so **rejected**. It is not wired into
  `transformer.rs` and production shaders are unchanged.
- `blocked32x32` is bitwise equal to production on all 27 benchmark shapes and
  faster in isolation (Adreno 0.828×, host 0.791× of production GPU time), but
  no production selector wiring and no 20–24 paired profile-off confirmatory
  campaign were run; production stays unchanged.

### Release engineering

- Release documentation set: `RELEASE_NOTES_v0.3.0.md`, `ANDROID.md`,
  `WINDOWS.md`, `TRAINING.md`, `SUPPORTED_MODELS.md`, `TROUBLESHOOTING.md`,
  `BUILDING.md`, `LXXXIV_OWNER_LICENSE_DECISION.md`.
- Windows portable RC staging with the unchanged Desktop executable
  `hierarchos-studio.exe` (`bb29134d…`).
- Native production bytes unchanged (`libhierarchos_android.so` `af0f99a7…`);
  existing frozen numerical qualification remains bound by exact hash identity.

## 0.2.8 (2026-11-28)

Previous public release, source commit `4e191763ddf97a4b6532686bf170e4dc334cd631`.
See `README.md` and the release notes in that tag.
