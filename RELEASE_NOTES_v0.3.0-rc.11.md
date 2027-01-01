# Hierarchos Studio v0.3.0-rc.11

Local release candidate, not publicly signed, published or distributed.
Android `versionCode` **30011**, `versionName` **0.3.0-rc.11**.

## Consumer product polish

- **Android Studio**: first-launch actions now open the relevant Models section
  (local import or Hugging Face download) instead of only opening the page.
  Removed a duplicate onboarding action.
- **Chat**: shows the selected model's loaded state, adds **Change model**,
  **Copy reply** and a confirmed **New conversation** action (clears saved
  history for that model). Context-window refusals and memory refusals explain
  what to do next.
- **Models**: selecting a model runs off the UI thread, keeps the Models page
  and preserves scroll position; the library lists capabilities after
  selection. Long/misleading selection jumps are removed.
- **Adapter errors**: incompatible, malformed or incomplete adapter imports are
  explained in plain language and leave the base model and current adapter
  unchanged. Validation now covers single-file and sharded base models and
  checks the recorded base-model identity inside staging before publication;
  adapter import no longer displays a raw checkpoint folder ID.
- **Export feedback**: exports show file-check, copy and verification progress
  in the status/result area instead of a generic starting message. Progress is
  reported for large SafeTensors and checkpoint exports.
- **Navigation**: Android Back returns to Home before closing the app.
- **Settings**: unchanged thermal policy, background behavior and optional
  developer-option note (in-process JNI threads; no child processes; no
  performance claim).

## Public developer experience

- Rewrote `README.md`, `BUILDING.md`, `ANDROID.md`, `WINDOWS.md`,
  `TROUBLESHOOTING.md`, `STUDIO.md`, `TRAINING.md` and `SUPPORTED_MODELS.md`
  to remove obsolete pre-release version references, broken document
  references, contradictory sharded-model claims and superseded hashes.
  Corrected the CLI build example to use `--manifest-path`.
- Added `MIGRATION_GUIDE.md` (user backup/restore and development-to-production
  signing migration), `VALIDATION.md` (public regression commands, test
  accounting and fixture prerequisites) and
  `hierarchos-vulkan/validation/external_fixture_tests.json`.
- The eight tests that need excluded large model-weight fixtures are marked
  ignored with explicit prerequisites instead of failing with missing-file
  errors. Assertions and strict thresholds are unchanged; the public suite now
  reports 1,611 passed, 0 failed, 79 ignored. The external-fixture command is
  documented in `VALIDATION.md`.

## Engineering

- **Windows CLI**: removed the `CARGO_MANIFEST_DIR` staging-path fallback in
  legacy helper lookup. Helper binaries are still found through
  `HIERARCHOS_VULKAN_BIN_DIR` and the executable's directory. The rebuilt CLI
  no longer embeds a build-machine staging path.
- **Android native**: unchanged from rc.10
  (`6da111d426d5e831359ef47bae65df53c977621e6daa67400454abeb9968c002`,
  40,346,624 bytes). The frozen Android numerical campaign remains bound by
  exact hash identity: strict 7,091/7,091; key 811/811; acceptance
  1,298/1,298; full-extra 176/176; joint-image 328/328; probe 406/406;
  extended 2,361/2,361; fresh inference 238/238; joint-extra 8/8; switch 87/87
  exact; continuity equal; shader provenance 847 identical; negative controls
  pass.
- **Windows Desktop executable**: unchanged from rc.10; desktop Rust source
  did not change in rc.11.
- No change to optimization levels, floating-point arithmetic, shaders, public
  APIs, model support or numerical tolerances. The inherited Desktop GPT-2
  wide padded drift `2.086162567138672e-7` against strict `< 2e-7` remains
  disclosed and not relaxed; Desktop strict numerical acceptance stays false.
- See the release package manifest for the exact final APK, CLI, ZIP and source
  archive SHA-256 identities.
