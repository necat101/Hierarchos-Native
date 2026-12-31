# Hierarchos Studio v0.3.0-rc.6 — local release candidate

Status: **local release candidate — not publicly signed, published or
distributed.** `studioRelease` is unsigned and requires owner signing; the
project-wide license decision is open. No GitHub push, tag, merge or
publication was performed. Local `main` was not advanced.

## What is new in rc.6

rc.6 is an Android resident-inference reliability update with matching
session accounting. The shared Vulkan inference path
(`hierarchos-vulkan/src/transformer.rs`) now asks the deferred-wait policy for
a phase checkpoint after each decoder layer, so a long prefill/forward can be
sliced into shorter GPU submissions. The Android app adds session accounting
to the generation receipt and lets adapted requests use the same
resident-buffer memory credit as plain resident requests. No numerical
contract changed.

### Inference slicing (shared crate; Android native and Desktop executable)

- `hierarchos-vulkan/src/transformer.rs`: the inference forward calls
  `commands.optional_phase_checkpoint()?` after each decoder layer (+6
  lines). On Android this bounds each deferred submission slice, so a long
  resident conversation no longer ends in a graphics driver reset
  (`ERROR_DEVICE_LOST`) at the turn length that failed in rc.5 (turn 5, about
  190 prompt tokens). The same code is linked into the rebuilt Desktop
  executable.
- No shader, kernel or numerical-operator change; the frozen numerical
  campaign on the new production native is byte-checked against the same
  references.

### Android Studio (versionCode 30006, versionName 0.3.0-rc.6)

- **Session reset line on the chat receipt** (`hierarchos-android/native`
  `jobs.rs`, `lib.rs`): each completion receipt now carries a
  `Session · …` line with graph state (`graph reused`, `graph rebuilt`,
  `adapter graph`, …), allocated context and required sequence capacity,
  requested tokens, memory estimate, GPU live/peak/reserved MiB, allocation
  count, submission count, dispatch count and Vulkan result. The timing
  payload exposes `graphState`, `requiredSequenceCapacity`,
  `residentGraphReused`, `residentGraphRebuilt`, `adapterScopedGraph`,
  `liveGpuBytes`, `peakGpuBytes`, `reservedGpuBytes`, `allocationCount`,
  `submissionCount`, `vulkanResult` and `dispatchCount`.
- **Adapted requests use the resident memory credit**
  (`RuntimeState.java`): `residentReclaim` now credits the retained resident
  session buffers for adapted `generate`/`forward` requests as well as plain
  resident requests, capped at total memory. A resident-to-adapter switch no
  longer counts the app's own retained base buffers as unavailable memory.
  Resident hits also report `peakGpuBytes`.

### Artifacts built from the integrated source

- production native `libhierarchos_android.so` (also embedded in all three
  APKs): `a7c8c987ba20c128c32156149a09933b3e8edeb73b31183a47d5cdd41e334d8c`
  (40,330,880 bytes); a repeat build reproduced the same bytes
  (`EVIDENCE/rc6_native_build.json`, `EVIDENCE/rc6_native_repeat.log`);
- `studioRc` (non-debuggable, local debug-key signed, test only):
  `35b4d658306545dc57434e2e25aeee8046413b8d9d63730aea8e3b98610dbc66`
  (40,584,252 bytes);
- `studioRelease` (non-debuggable, **unsigned**):
  `97b574100d46a580079e67744ce68134f46d413334730a86d0f3605cd3035d1d`
  (40,580,156 bytes);
- checks APK (validation only, built with `-PstudioChecks`):
  `eb6f0fc1db62c9b3c54ced77692e233f629442836bd5c1c8256db1c25f3080fe`
  (41,226,210 bytes);
- all three APKs are versionCode 30006, versionName 0.3.0-rc.6 and embed
  `lib/arm64-v8a/libhierarchos_android.so` = `a7c8c987…`;
- release lint `:app:lintStudioRc`: 0 errors, 53 warnings;
- Desktop `hierarchos-studio.exe`:
  `94631e40e7d4c0bbc6708c647e1f758d73cab52e830fd74da2acbde5e0783f34`
  (37,139,968 bytes); CLI `hierarchos-native-cli.exe`:
  `003c6f0bb459815e945c54c6867a97b2d99bba592974241327b43fcb9437a163`
  (46,763,520 bytes).

## Verification performed for rc.6

### Frozen numerical campaign (production native `a7c8c987…`)

Tag `c65-lxxxiv12-rc`, all gates pass; summary
`EVIDENCE/rc6_campaign_summary.json`:

- strict: 83 profiles executed (77 PASS + 6 frozen UNSUPPORTED), 7,091/7,091
  comparisons;
- key 811/811; acceptance 1,298/1,298 (19 PASS + 1 preserved deferred
  classification); full-extra 176/176; joint-image 328/328; probe 406/406;
  extended 2,361/2,361; fresh inference 238/238 (exit 0); joint-extra 8/8;
  switch 87/87 exact, max abs 0.0; continuity bits and values equal;
- negative controls: 11 strict-policy, 7 cached-decode and 4 provenance
  controls pass; 847 identical shader artifacts; device cleanup true
  (`EVIDENCE/rc6_negative_controls.json`; the first invocation exited 1 on a
  missing static provenance path and the rerun passed);
- static provenance gates pass (`desktop-c65-lxxxiv12-rc-static/`).

### Android install and first launch

Physical Galaxy S25+ (Android 17, Adreno 830, 1440×3120). The
rc.6 `studioRc` APK was installed in place over rc.5 (versionCode 30005 →
30006) without uninstalling or clearing data; `firstInstallTime` stayed
`2026-12-20 02:53:09`; the first launch succeeded on the existing profile
(`EVIDENCE/rc6_inplace_install.json`, `EVIDENCE/rc6_first_launch.json`).

### Android reliability campaign on the final `studioRc` APK (production UI)

Evidence: `EVIDENCE/android_reliability.json`.

- **Resident multi-turn: PASS.** 30 of 30 turns completed in 30 attempts
  across 3 conversations (14, 13 and 3 turns; the last two conversations
  started after the memory boundary). Prompt lengths grew from 46 to 474
  tokens with required/allocated sequence capacities 64, 128, 192, 256, 320,
  384, 448, 452, 453, 488 and 489; the resident graph was rebuilt 19 times
  and reused 11 times. Every completed turn carries the full `Session ·`
  receipt. No device loss and no graphics reset occurred at the turn length
  that failed in rc.5.
- **Memory boundary refusals are recoverable (2).** In the first
  conversation the request after a completed 474-prompt-token turn
  (489 sequence capacity) was refused with "Not enough free memory for this
  run: it needs about 6,756 MiB and 6,615 MiB is available"; after Clear
  conversation (history reset) a new conversation continued normally. In
  the second conversation the request after a 473-prompt-token turn (488
  capacity) was refused (6,749 MiB needed, 6,595 MiB available) and was
  recovered the same way.
- **Boundary ladder and unload recovery: PASS.** With the model resident, a
  reply length of 8192 was rejected by the context limit ("Generate failed ·
  Prompt and output exceed 8192 tokens (model context: 31 input tokens + 8192
  requested output)") and a reply length of 4000 was refused by the memory
  admission check ("Generate failed · Not enough free memory for this run: it
  needs about 30672 MiB and 5465 MiB is available"). The refusal screen
  offered the "Unload model (free memory)" button; it reported "Unload
  completed · 14 ms" and the next generation recovered (2 output tokens,
  4136 ms, context 64 rebuilt, load 2355 ms). Capacity ladder: reply length
  330 completed with allocated sequence capacity 361 (estimate 5,638 MiB,
  peak 5,338 MiB, 5,794 ms total); reply lengths 480, 700 and 950 were
  refused (needed about 6,661 / 8,161 / 9,867 MiB vs 6,269 / 6,258 / 6,226
  MiB available).
- **Adapter attach/unload cycles: PASS.** Five consecutive cycles attached
  the saved adapter `10b79719-3e33-4e05-9655-d56b92a2cc06` (30 tensors): each
  adapted generation completed (2,687-2,821 ms, load 1,645-1,786 ms, GPU
  live 1,672 MiB) with the receipt line `Adapter 10b79719-… · 30 tensors`
  and `Session · adapter graph · context 64`, and each base generation after
  unload completed (2,249-2,621 ms) with the baseline reply text restored
  (5 of 5).
- **Streamed weights: PASS.** With "Stream weights from storage" on, the
  streamed generation completed (2 output tokens, 3,588 ms total, load
  1,029 ms, first token 1,743 ms, estimate 440 MiB, GPU live 448 MiB, peak
  460 MiB, `streamed` graph); after the toggle was turned off, the next
  resident generation reused the resident graph (394 ms, load 0 ms, 20.6
  tok/s, estimate 3,612 MiB).
- **Unload/reload switch: PASS.** Conversation cleared, model unloaded
  ("Unload completed · 247 ms"), then a new generation loaded the model
  again and completed (3,756 ms, load 1,845 ms, 19.5 tok/s, context 64
  rebuilt).
- **Background/foreground: PASS.** After a resident generation (397 ms,
  graph reused), the app went to the background and returned twice: both
  follow-up generations completed (3,446 ms and 3,591 ms, load 1,675 ms and
  1,650 ms, graph rebuilt each time) in the same app process (pid 15122
  before and after); available memory while in the background was 6,391,764
  and 6,459,804 KiB, consistent with the graph being released in the
  background and rebuilt on return.
- **Generation cancellation: PASS.** Seven stop requests that landed while a
  generation was in progress all ended at a safe boundary with `Generate
  cancelled · N ms · stop M ms` and the message "Job stopped at a safe
  boundary: Stopped at a safe boundary", and each was followed by a completed
  recovery generation: counting prompt, reply length 150, stop tap at 3.83 s
  ("Generate cancelled · 4239 ms · stop 418 ms") and at 4.60 s ("Generate
  cancelled · 5059 ms · stop 460 ms"); "Who was the Cobalt Kestrel built
  by?", reply length 150, stop tap at 3.57 s ("Generate cancelled · 4217 ms
  · stop 646 ms"); "Tell a long story about a dragon and a knight.", reply
  length 330 (graph about context 384 in the probes), stop taps at 3.61 s,
  4.89 s and 5.61 s
  ("Generate cancelled · 4112 ms · stop 509 ms", "Generate cancelled ·
  5388 ms · stop 492 ms", "Generate cancelled · 6156 ms · stop 551 ms");
  and the same story request with the saved adapter attached, stop tap at
  3.71 s ("Generate cancelled · 5068 ms · stop 1327 ms", with the recovery
  receipt showing the adapter graph). Three further attempts recorded a
  completed generation because the stop tap landed after the reply had
  finished (counting prompt reply completed in 5,139 ms, stop tap at 5.15 s;
  Cobalt prompt completed in 4,865 ms and 4,498 ms, stop taps at 5.19 s and
  6.03 s); these are kept as late stop taps, not cancellation failures. The
  section was interrupted once when the test device's app task was removed
  and force-stopped from Settings at 16:24 (not an app crash) and resumed
  after the device reconnected.

### Desktop verification on the final executable

Clean test profile; the owner profile was backed up and restored
byte-identically (`EVIDENCE/rc6_owner_restore_verify.json`). Evidence:
`EVIDENCE/rc6_desktop_interactive.json`, `EVIDENCE/rc6_desktop_acceptance.md`.

- 12 interactive steps on `94631e40…`: clean start; import `gpt2` fixture
  (142,080 params, 0.54 MiB), load and chat generation; dataset validation;
  LoRA training 10 steps (loss 5.86891, same as rc.5); adapter export, load
  and generation; adapter unload, clear and base reload with generation
  restored; full-parameter training 2 steps (loss 5.87886); portable ZIP
  export; full-export folder import (llama 134.52 M params), load and
  generation; explicit switch back to `gpt2` with generation; normal exit.
- Non-activating layout smoke at 1100×790 and 800×640 exited with code 0
  (`EVIDENCE/rc6_desktop_final_smoke.json`).
- Findings and gaps: the full-checkpoint portable ZIP is a resume-class
  archive (`hierarchos_full_training.json` plus the weight shard) and Models
  import rejects it with the status "Model import failed ... Choose a local
  Hugging Face model folder" (the archive has no `config.json` or
  `tokenizer.json`); the exported checkpoint folder imports and generates.
  Desktop full-model ZIP reimport was not verified. Adapted generation on the toy `gpt2` fixture produced the
  same text as base, so it does not demonstrate a numerical adapter effect.
  Not re-run on rc.6: the full 25-step matrix (training cancellation and
  resume, chat export/delete, context-limit dialog) and the accessibility
  matrix.

### Rust regression suites

Evidence: `EVIDENCE/rc6_rust_regression.json`.

- `hierarchos-gui` workspace suites: 94 passed (17 `hierarchos_native` + 77
  `hierarchos_studio`), 0 failed, 30 ignored.
- `hierarchos-vulkan` lib tests (debug `test` profile, offline locked): 1,319
  passed, 29 failed, 41 ignored. The first run crashed with a stack overflow
  in a parameter-streaming test; the rerun with `RUST_MIN_STACK=134217728`
  finished with the counts above. The 29 failures (21 `deepseek_v41`
  research-model tests, 7 `transformer`, 1 `vulkan`) were not triaged in this
  window.
- CLI tests were not built or run. Because the Vulkan suite does not pass in
  full, `rust_regression_suites_completed` is recorded as false.

## Not run in rc.6 (honest scope)

- Android↔Desktop interchange: the rc.6 Android adapter was not exported to
  Desktop and no Android↔Desktop interchange round trip was run on the
  rc.6 binaries.
- Android and Desktop accessibility matrices.
- RDNA3 performance comparison of rc.6 against v0.2.8 and the matched Android
  performance campaign against rc.5. No speedup or non-regression claim is
  made.
- CLI functional checks beyond the `--help` and `architectures --json` smoke
  (both exit 0; `EVIDENCE/rc6_cli_smoke.json`).

## Known limitations

- `studioRelease` is unsigned; the owner must sign with a release key outside
  the repository.
- No top-level project license has been chosen.
- The test APK `studioRc` is debug-key signed and must not be distributed.
- Resident chat memory grows with prompt and output length. On the test
  device, requests above roughly 500 prompt tokens were refused by the memory
  admission check even with the resident buffer credit; use Clear
  conversation, a shorter reply, or "Stream weights from storage" for long
  chats.
- Android is FP32-only; quantized weights are unsupported.

## Audit

One independent audit was run on this candidate after packaging; its report
and the remediation record are in `EVIDENCE/rc6_audit.md` and
`EVIDENCE/rc6_audit_remediation.md`.
