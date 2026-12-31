# Hierarchos Studio v0.3.0-rc.4 — local release candidate

Status: **local release candidate — not publicly signed, published or
distributed.** `studioRelease` is unsigned and requires owner signing; the
project-wide license decision is open. No GitHub push, tag, merge or
publication was performed.

## What is new in rc.4

rc.4 is a product-polish and release-engineering update. The Android production
native library (`a682ba12…`, 40,325,416 bytes) and the Windows Desktop
executable (`bb29134d…`, 34,713,600 bytes) are **unchanged** from rc.3 and keep
their exact qualification identities.

### Android Studio (versionCode 30004, versionName 0.3.0-rc.4)

- **Clearer navigation**: Home, Models, Chat, Training, Device, Settings.
- **Plain-language status**: the status line no longer shows internal job
  numbers or Vulkan-inventory wording; it reports "working…", "completed",
  "failed" or "cancelled" in plain terms with elapsed time.
- **First-run welcome guide** rewritten with direct actions: import a local
  model, download a Hugging Face model, open the model library, start a
  conversation, fine-tune a model, or skip. It can be reopened from
  **Settings → Show welcome guide again**.
- **Model library**: models show a human-readable name (Hugging Face repository
  id, configured model name, or "Llama model" when no name is known) plus
  architecture, FP32 precision, tensor count, size, memory estimate and
  training capability. Selecting a model explains the previous model's release.
- **Training screen reorganised**:
  - short explanation of LoRA vs full training and the resulting files;
  - **Training method** buttons (`LoRA (adapter)` / `Full training (all
    weights)`) with the active method marked;
  - common fields (**Learning rate**, **Steps**, **Sequence length**, **Batch
    size**, **LoRA rank**, with alpha set automatically to 2× rank);
  - validity line, preflight result, actions, checkpoint status and output
    folder export panel;
  - **Advanced** panel with objective/optimizer details, JSONL field, optional
    sample text, backend limits, persisted-configuration summary and reset.
- **Chat**: fields labelled **Message** and **Reply length (tokens)**; clearer
  chat-template and greedy-decoding text; empty states when no model is loaded.
- **Device & Settings**: Device keeps hardware facts with a compact technical
  details line; Settings adds an **About** panel showing the app version and
  the Hierarchos-Native engine attribution, plus plain wording for local data
  and resource limits.

### Release engineering

- **Production native repeat build verified**: a controlled rebuild of the
  rc.3/rc.4 native source on this machine (touched `lib.rs` files, pinned
  toolchain, NDK 26.1.10909125, `--locked --offline -j2`, features `studio`)
  reproduced `a682ba12…` byte-for-byte (`prior_match=True`, cargo exit 0,
  659.8 s). Scope: two builds on the same host; not cross-machine
  reproducibility.
- **Integrated source**: clean local branch `release/v0.3.0-integration`
  rooted on the v0.2.8 baseline (`main` `4e191763…`) contains the complete
  project; internal development journals are excluded from the proposed public
  tree and validation harnesses use environment variables instead of machine
  paths/device addresses.
- **Artifacts rebuilt from the integrated source** (final audit-remediated build):
  - `studioRc` (non-debuggable, local debug-key signed, test only):
    `85ddc2a8b3eadbe240c8b8789a2e9bcdeb34b104842018efe09a947b6cfb476f`
    (40,562,404 bytes);
  - `studioRelease` (non-debuggable, **unsigned**):
    `e49b2e43485d650cf8ca7473adacb8e63d53c9289859b50e46ef3ae7d829e731`
    (40,558,308 bytes);
  - checks APK (validation only): `79c453c822bf17a2f45519adbcf6cdff6f192fb05ec7308eaa413b88c3ad3e88`
    (42,062,102 bytes);
  - release lint `:app:lintStudioRc`: 0 errors, 53 warnings.
- **Audit remediation**: after the single independent audit, follow-up fixes
  removed the remaining "Vulkan buffers" wording from chat replies (now "peak
  memory"), replaced the rounded "0 MiB" dataset label with byte/KiB/MiB
  labels (the final device shows "7 KiB staged privately"), rewrote the stale
  `STUDIO.md` development header, fixed README quick-start navigation, made
  the root package manifest and SHA256SUMS cover the nested
  `WINDOWS/SHA256SUMS` with a matching file count, recorded the actual local
  commit chain in the ancestry evidence, separated the benign test environment
  variable from the hygiene scan's sensitive hits, and added the audit and
  remediation reports to `EVIDENCE/`. The APKs were rebuilt, reinstalled in
  place and device-verified again; see `EVIDENCE/rc4_audit.md` and
  `EVIDENCE/rc4_audit_remediation.md`.

## Device verification performed for rc.4

Physical Galaxy S25+ (Android 17 / API 37, Adreno 830). Every rc.4
test APK was installed in place over rc.3 without uninstalling or clearing
data (`versionCode 30003 → 30004`; `firstInstallTime` stayed `2026-12-20
02:53:09`).

- **Earlier rc.4 walk build** (`studioRc` `cc81d250…`, pre-audit-remediation):
  welcome guide displayed and reopened via Settings; all six tabs inspected;
  chat resident generation returned "The Cobalt Kestrel is a solar-powered
  mobile library." On the walk build: 15 output tokens, 3,806 MiB peak,
  5,793 ms total, 76 prompt tokens, load 2,361 ms, first token 1,019 ms,
  prefill 74.6 tok/s, decode 11.4 tok/s; a later rebuild measured 4,227 MiB
  peak and 7,326 ms total. Dataset validation reported 28 records,
  `causal_lm`; one-step LoRA completed in 15,342 ms (checkpoint
  `c4d0559c-1110-44fe-8e7d-2614dc6783fa`, 3,490 MiB peak, 28 records
  streamed, loss `0.13098569214344025`). Evidence:
  `EVIDENCE/rc4_device_walk.json`.
- **Final audit-remediated APK** (`studioRc` `85ddc2a8…`, 40,562,404 bytes;
  installed in place at 22:58; the installed `base.apk` SHA-256 equals the
  tested APK): package identity `versionCode 30004`, `versionName
  0.3.0-rc.4`, data preserved; Home and Settings ("App version · 0.3.0-rc.4")
  verified; the Training page shows `cobalt_kestrel_train.jsonl · 7 KiB
  staged privately`.
- **Chat on the final APK**: resident-mode generation failed right after the
  in-place upgrade with `submitting Vulkan compute batch: ERROR_DEVICE_LOST`
  on two fresh-process attempts (a transient device/runtime fault; the log is
  preserved as `EVIDENCE/rc4_device_gpu_device_lost_attempt.log`). Later, with
  device memory under background load, the app's memory admission correctly
  refused resident generation: estimated 4,567 MiB vs 2,956 MiB available.
  With the Chat option **Stream weights from storage** (parameter streaming,
  the app's recommended fallback) enabled, generation succeeded: "The Cobalt
  Kestrel is a solar-powered mobile library.", 15 output tokens, 1,770 MiB
  peak memory, 22,106 ms total, 184 prompt tokens, load 1,241 ms, first token
  3,918 ms, prefill 47.0 tok/s, decode 0.8 tok/s
  (`EVIDENCE/rc4_final_chat_streamed.json`,
  `SCREENSHOTS/r4_final_chat_result.png`). The stream option was returned to
  off afterward.
- **One-step LoRA training on the final APK** completed through the production
  UI in 16,333 ms (checkpoint
  `10b79719-3e33-4e05-9655-d56b92a2cc06`, 3,490 MiB peak, 28 records streamed,
  epoch 0, 4.9 tokens/s, loss `0.13098569214344025`) after Unload completed
  (`EVIDENCE/rc4_final_training_retry.json`,
  `SCREENSHOTS/r4_final_training_retry_done.png`).
- No app crash; device thermal status 0; data preserved. (AndroidRuntime
  `UiAutomationService already registered` lines in logcat came from the
  uiautomator test tool, not from Hierarchos Studio.)

## Not re-run in rc.4 (honest scope)

- Desktop Studio was not rebuilt and its interactive 25-step workflow was not
  re-executed in this window; the executable is byte-identical to the rc.3
  accepted build `bb29134d…` and rc.3 Desktop reimport/load/chat evidence is
  mapped by exact hash.
- Android full-parameter training, full-model SafeTensors export, independent
  Transformers load, LoRA export/adapter interchange and thermal/background
  fault scenarios were established in rc.2/rc.3 on the same native bytes and
  unchanged Java paths; they were not all repeated in rc.4. Fresh rc.4 device
  evidence covers UI, chat, dataset validation and LoRA training.
- No matched before/after performance benchmark campaign was run in rc.4; the
  GPU compute artifact is unchanged by exact hash. UI-only changes were not
  benchmarked.
- Accessibility stress matrix (large font/display scale, landscape, long
  names/paths) was not executed on device in rc.4.
- Frozen numerical campaign: unchanged native `a682ba12…` carries the rc.3
  campaign by exact hash identity (strict 77 PASS + 6 frozen UNSUPPORTED,
  7,091/7,091 comparisons; key 811/811; acceptance 1,298/1,298; full-extra
  176/176; joint-image 328/328; probe 406/406; extended 2,361/2,361; fresh
  inference 238/238; joint-extra 8/8; switch 87/87 exact; continuity bits and
  values equal).

## Known limitations

- `studioRelease` is unsigned; owner must sign with a release key outside the
  repository.
- No top-level project license has been chosen.
- The test APK `studioRc` is debug-key signed and must not be distributed.
- Android Studio supports causal-LM single-file or sharded `model.safetensors`
  packages; wider-architecture sharded `model.safetensors.index.json` packages
  are a Desktop/CLI workflow.
- Android is FP32-only; quantized weights are unsupported; FP16/BF16 conversion
  depends on loader support.
- Training runs in the foreground; backgrounding stops the job safely at the
  next boundary and keeps the latest committed checkpoint.
- Peak memory limits full-parameter training on smaller devices; LoRA is the
  recommended starting point.
