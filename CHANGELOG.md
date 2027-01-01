# Changelog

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
and the shared Vulkan engine. Their binaries are superseded by rc.11. Earlier
release-note files are historical and are not part of the current source tree.

## 0.2.8 (2026-11-28)

Previous public release, source commit
`4e191763ddf97a4b6532686bf170e4dc334cd631`. See `README.md` and the release
notes in that tag.
