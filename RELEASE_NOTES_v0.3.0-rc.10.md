# Hierarchos Studio v0.3.0-rc.10

Local release candidate, not publicly signed, published or distributed.
Android `versionCode` **30010**, `versionName` **0.3.0-rc.10**.

## Portable production build

- Rebuilt the Android production native, Android test and unsigned release
  APKs, validation APK, Windows Desktop Studio executable and Windows native
  CLI from the sanitized source tree with one authoritative build
  configuration (`scripts/build-production.ps1`).
- Rust source locations use `--remap-path-prefix`; NDK clang C/C++ locations
  use `-ffile-prefix-map`; MSVC C/C++ locations use
  `/experimental:deterministic /pathmap`. Production binaries no longer embed
  an owner-specific absolute build path.
- No change to optimization levels, floating-point arithmetic, shader modules
  or bytes, public APIs, model support or numerical tolerances relative to
  v0.3.0-rc.9. The strict numerical contract remains `max_abs < 2e-7` with
  `rtol = 0`.
- Qualification evidence for the rebuilt binaries is recorded in the release package that accompanies this candidate.

## Signing-migration workspace backup

- Android Studio Settings / Local data includes user-initiated workspace backup
  and restore. The versioned archive (`hierarchos-workspace-backup-v1`) stores
  models (optionally excluded when they can be re-imported or downloaded),
  datasets, checkpoints, the Hugging Face index, settings and conversation
  history with relative paths and per-file SHA-256. Credentials, transient job
  state, caches and SAF folder permissions are excluded.
- Restore verifies schema, sizes and every digest into private staging before
  activation and requires an empty file workspace, so existing files are never
  silently overwritten. Absolute app-private paths use a portable `@FILES@`
  token and are remapped to the restored installation.
