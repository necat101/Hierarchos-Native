# Hierarchos Studio on Windows

## Portable layout (v0.3.0-rc.11 local candidate)

The Windows candidate is a portable folder/ZIP and requires Windows x64 and a
Vulkan 1.x compute driver with OpenGL support for the window. It does not need
Rust, Cargo, Python, an installed SDK, a local server, ADB or the Device Bridge.

```
Hierarchos Studio/
  hierarchos-studio.exe        Desktop Studio (embedded compiled shaders)
  hierarchos-native-cli.exe    native command-line tool
  STUDIO.md                    Desktop and Android Studio guide
  RELEASE_NOTES_v0.3.0-rc.11.md
  WINDOWS.md
  BUILDING.md
  ANDROID.md
  MIGRATION_GUIDE.md
  TRAINING.md
  VALIDATION.md
  SUPPORTED_MODELS.md
  TROUBLESHOOTING.md
  CHANGELOG.md
  THIRD_PARTY_NOTICES.md
  licenses/Microsoft-STL.txt
```

The Windows ZIP also contains the bundled Cargo dependency notices and
third-party license texts from the local registry. They are not duplicated in
the source tree. Historical release notes from earlier candidates are not part
of the current bundle.

The rc.11 Windows Desktop executable is unchanged from rc.10 (desktop Rust
source is unchanged; rc.11 changes are Android Java UI/error handling, CLI
helper-path lookup, tests and documentation). The rc.11 CLI is rebuilt to
remove an embedded build-staging helper path; exact hashes are in
`RELEASE_NOTES_v0.3.0-rc.11.md`. Both binaries are built from the public source
with `scripts/build-production.ps1`.

## Install and launch

1. Extract the ZIP to any folder (paths with spaces and non-ASCII characters are
   supported).
2. Run `hierarchos-studio.exe`. No installer is required and no registry
   entries are written for portable use.
3. Studio stores preferences, conversations and default checkpoints under
   `%LOCALAPPDATA%\Hierarchos\Studio`.

## First inference

1. Open **Overview** or **Models** and add a model: **Download from Hugging
   Face** (public `owner/model` and optional revision; resolves the immutable
   commit and lists files and size first) or **Import model folder** (local
   `config.json`, `tokenizer.json`, `model.safetensors` or a sharded index,
   plus optional `tokenizer_config.json`). A folder exported by Android
   Studio's full-model SafeTensors export can be imported directly.
2. Select a device and context, check the resident/streamed load estimate, and
   **Load model**. **Unload** drops the graph before loading another model or
   changing device.
3. Open **Chat**, type a prompt and press Ctrl+Enter; Escape requests a stop.
   Conversations are saved locally in `chats.json`. For models with a chat
   template in `tokenizer_config.json`, enable **Use model chat template from
   tokenizer_config.json**; otherwise chat runs in raw completion mode.
4. Unload inference before training. Use **Datasets** to validate a JSONL file
   and **Training** to fine-tune (see `TRAINING.md`).

Sharded SafeTensors (`model.safetensors.index.json` plus shards) and the wider
set of desktop architectures are supported on Desktop Studio as described in
`STUDIO.md` and `SUPPORTED_MODELS.md`. Desktop functionality is not downgraded
for Android parity.

## Verification

- Launch from a clean extracted directory (paths with spaces and non-ASCII
  characters are supported).
- No developer path, Cargo target, Python environment or repository checkout is
  required at runtime.
- Model import, chat, LoRA/full training, adapter import/attachment/removal,
  checkpoint resume and export are the Desktop Studio workflows in
  `STUDIO.md`.
- The Desktop application keeps its profile under
  `%LOCALAPPDATA%\Hierarchos\Studio`; for isolated testing, point
  `LOCALAPPDATA` at a temporary directory so the owner profile is not touched.
- See `TROUBLESHOOTING.md` for driver, memory and model errors.
