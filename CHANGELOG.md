# Changelog

## 0.3.0 (2027-01-01)

First stable launch line after v0.2.8. Public README, screenshot gallery,
benchmark document and release notes are in `README.md`, `BENCHMARKS.md`,
`RELEASE_NOTES_v0.3.0.md` and `docs/images/`. Android `versionCode` 30013,
`versionName` `0.3.0`.

- **Hierarchos Studio** for Windows Desktop and Android: native graphical
  application on the shared engine with model management (local import and
  verified Hugging Face downloads), dataset management, interactive chat,
  training configuration, live training dashboard, checkpoint management,
  adapter management and verified SafeTensors/PEFT export.
- **Android on-device training**: Vulkan-accelerated LoRA fine-tuning and
  supported full-parameter training, local datasets, user-chosen export
  folders, memory-aware admission, thermal/battery-aware operation, safe
  cancellation and checkpoint continuation. rc.12 live qualification on a
  Galaxy S25+ (Adreno 830) completed a Full sequence-128 step in 20,830 ms at
  3,806 MiB peak and exported a 272-tensor FP32 SafeTensors model verified in
  Hugging Face Transformers.
- **Engine**: forward-only inference graphs, resident inference and model
  reuse, streamed inference in Android Studio, reduced inference memory,
  improved FP32 memory accounting and training admission, sharded SafeTensors
  support, atomic checkpoints and read-back-verified export, and GPU-specific
  execution paths. The transformer registry remains at 146 canonical
  architectures plus 83 package aliases (unchanged from v0.2.8).
- **Performance (measured, scoped):** complete Desktop LoRA training jobs about
  17.7% shorter and full-parameter training jobs about 6.0% shorter than
  v0.2.8 on AMD RDNA3, mainly from faster checkpoint publication while
  per-epoch step time was essentially unchanged or slightly slower; Android
  short-context inference peak memory about 58% lower than RC.6; Android
  row-packed attention about 8.99% shorter on the tested training workload.
  Disclosed residual: epoch-2 step time about 0.8–1.3% slower on RDNA3; see
  `BENCHMARKS.md`.
- **Validation**: rc.12 Android production native re-qualified with the frozen
  campaign; public suite accounting 1,611 passed, 0 failed, 79 ignored
  (including 8 external-fixture tests); inherited Desktop GPT-2 drift
  `2.086162567138672e-7` against strict `< 2e-7` remains disclosed and not
  relaxed.
- **Release state:** stable public release on GitHub (tag `v0.3.0`). The
  Android APK is signed with the owner-controlled release key; the Windows
  portable ZIP, source archive and `SHA256SUMS` are published with the release.
  No project-wide license has been selected; all rights are reserved by default.

## 0.3.0-rc.12 (local release candidate, not publicly released)

Memory-safety correction for Android training admission and FP32 weight
accounting. Android `versionCode` 30012, `versionName` `0.3.0-rc.12`.

- SafeTensors accounting now validates shapes and dtypes with checked
  arithmetic and budgets expanded FP32 weight bytes (`params * 4`) instead of
  stored file bytes. Supports BF16/FP16/FP32/mixed precision and sharded
  packages, counts tied weights once, preserves stored file size separately,
  does not count header/metadata bytes, rejects malformed or overflowed shapes,
  and rejects old cached metadata that lacks validated shapes/num_heads.
- Two-pass attention scratch is budgeted only for eligible training geometries
  and sequence lengths; it is zero for routes that never allocate it, including
  inference, and for SmolLM2 at sequence lengths 37 and above.
- Android training admission subtracts a device-scaled reserve
  `max(1 GiB, available/8)` from the platform-thresholded training budget. The
  reserve is not a model, sequence or device constant, has no override, and
  does not restrict LoRA eligibility or inference; larger-memory devices scale.
- Memory refusals now show estimated required memory, available training
  budget, a recommended smaller sequence length and other changes, and state
  that the refusal is before GPU allocation and not a graphics device loss.
  Raw diagnostics stay internal (`HIDIAG` category/op/result code) and
  distinguish allocation, device loss, submission, fence/wait and memory
  preflight. The stale "Loaded in memory" label after restart is fixed.
- Added focused regression tests for FP32 accounting, BF16/FP16/mixed and
  sharded packages, overflow/malformed shapes, cache invalidation, scratch
  accounting, reserve boundaries, LoRA vs full training and resident memory.
- Android production native rebuilt and re-qualified with the frozen campaign
  (all counts exact, negative controls pass). Windows Desktop and CLI rebuilt
  for the shared estimator. See `RELEASE_NOTES_v0.3.0-rc.12.md`.

## 0.3.0-rc.11 (local release candidate, not publicly released)

Android product polish, public documentation, public regression-test experience
and local release qualification. Android `versionCode` 30011, `versionName`
`0.3.0-rc.11`.

- Android Studio: onboarding actions open the relevant Models section; Chat
  shows loaded state and adds Change model, Copy reply and confirmed New
  conversation; model selection runs off the UI thread and preserves scroll
  position; adapter rejection messages are plain language; export progress is
  reported; Back returns to Home.
- Android adapter import runs validation inside the import staging
  transaction, before a checkpoint folder is published: archive safety,
  adapter rank/shape inventory, sharded and single-file base package shapes,
  and the recorded base-model identity are checked; production also runs the
  shared native `adapter_check` before the atomic move. Rejected imports leave
  no partial folder and keep the base model and current adapter unchanged.
  The internal studioChecks chat-clear flow tracks the confirmed New
  conversation dialog, and adapter import no longer shows a raw checkpoint
  UUID.
- Public documentation rewritten and checked for current commands, links and
  version references; added `MIGRATION_GUIDE.md` and `VALIDATION.md`.
- Eight regression tests that require excluded external model-weight fixtures
  are marked ignored with explicit prerequisites instead of failing. All
  assertions and numerical thresholds are unchanged. The public suite reports
  1,611 passed, 0 failed, 79 ignored; see `VALIDATION.md` for the
  external-fixture command.
- Windows CLI: removed the build-staging helper-path fallback. Helpers are
  found through `HIERARCHOS_VULKAN_BIN_DIR` and the executable directory.
- Android production native and Windows Desktop executable are unchanged from
  rc.10; the CLI, APK, documentation and source archive are rebuilt.
  See `RELEASE_NOTES_v0.3.0-rc.11.md`.

## 0.3.0-rc.10 (local release candidate)

Path-remapped production rebuild from the sanitized source tree. No
computation, shader, public API or numerical-contract change. Android
`versionCode` 30010, `versionName` `0.3.0-rc.10`. Adds the workspace
backup/restore workflow (Settings → Local data) with a versioned integrity
manifest, safe extraction and empty-workspace restore guard.

## Earlier candidates

The v0.3.0 release candidate line began with 0.3.0-rc.1 and progressed through
0.3.0-rc.10 (Android versionCodes 30001–30010). Earlier candidates covered
Android on-device training, SafeTensors and PEFT interoperability, adapter
validation, resident/streamed inference reliability, workspace backup/restore
and the shared Vulkan engine. Their binaries are superseded by v0.3.0. Earlier
release-note files are historical and are not part of the Windows bundle.

## 0.2.8 (2026-11-28)

Previous public release, source commit
`4e191763ddf97a4b6532686bf170e4dc334cd631`. See `README.md` and the release
notes in that tag.
