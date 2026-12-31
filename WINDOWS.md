# Hierarchos Studio on Windows

## Portable layout (v0.3.0-rc.5 staging)

The Windows release candidate is staged as a portable folder/ZIP and requires
Windows x64 and a Vulkan 1.x compute driver with OpenGL support for the window.
It does not need Rust, Cargo, Python, an installed SDK, a local server, ADB or
the Device Bridge.

```
Hierarchos Studio/
  hierarchos-studio.exe        Desktop Studio (embedded compiled shaders)
  hierarchos-native-cli.exe    native command-line tool (v0.3.0)
  STUDIO.md                    Desktop and Android Studio guide
  RELEASE_NOTES_v0.3.0-rc.5.md
  RELEASE_NOTES_v0.3.0-rc.4.md  earlier rc.4 release notes (historical)
  RELEASE_NOTES_v0.3.0-rc.3.md  earlier rc.3 release notes (historical)
  RELEASE_NOTES_v0.3.0-rc.2.md  earlier rc.2 release notes (historical)
  RELEASE_NOTES_v0.3.0.md      earlier rc.1 release notes (historical)
  WINDOWS.md
  BUILDING.md
  ANDROID.md
  TRAINING.md
  SUPPORTED_MODELS.md
  TROUBLESHOOTING.md
  CHANGELOG.md
  THIRD_PARTY_NOTICES.md
  CARGO_DEPENDENCY_NOTICES.md
  CARGO_DEPENDENCY_SUPPLEMENT.md
  CARGO_LICENSES/              third-party license texts from the local registry
  LXXXIV_OWNER_LICENSE_DECISION.md
  licenses/Microsoft-STL.txt
```

Docs were updated to rc.5 in this staging pass. The staged Desktop executable
`6892ffc2...` was rebuilt from the rc.5 source. Relative to the rc.4
executable `bb29134d...` the changes are all in `hierarchos-gui/src/studio/main.rs`:
sidebar footer reserve and spacing so all navigation entries stay visible at
the minimum window size (800x640); a "Select a model to train" card with
"Go to Models" and training hints/notes on Training; an empty-state card with
"Open Training" on Checkpoints; the Devices technical line in a collapsing
"Technical details" section; footer wording "Loaded · streamed weights" /
"Loaded · resident weights" / "Selected · not loaded" / "Local · Vulkan"
and an "Adapter · <name>" line. No Desktop Vulkan compute code changed.
`hierarchos-native-cli.exe` (`3ebabd8a...`) is the v0.3.0 CLI. Interactive
25-step Desktop acceptance was executed on build `e393770e...` (the rc.5
source without the sidebar footer constants); the final build `6892ffc2...`
was checked for the layout fix at 800x640 and 1100x790. The staged Windows
package is a release candidate, not a public signed distribution.

## Install and launch

1. Extract the ZIP to any folder (paths with spaces and non-ASCII characters are
   supported).
2. Run `hierarchos-studio.exe`. No installer is required and no registry
   entries are written for portable use.
3. Studio stores preferences, conversations and default checkpoints under
   `%LOCALAPPDATA%\Hierarchos\Studio`.

## First inference

1. Open **Models** and add a model: **Download from Hugging Face** (public
   `owner/model` and optional revision; resolves the immutable commit and lists
   files and size first) or **Import model folder** (local `config.json`,
   `tokenizer.json`, `model.safetensors` or a sharded index, plus optional
   `tokenizer_config.json`). A folder exported by Android Studio's full-model
   SafeTensors export can be imported directly.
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
`STUDIO.md`. Desktop functionality has not been downgraded for Android parity.

## Verification

- Launch from a clean extracted directory (tested with spaces and non-ASCII
  characters in the path).
- No developer path, Cargo target, Python environment or repository checkout is
  required at runtime.
- Model import, training and export are the existing accepted Desktop Studio
  workflows; the executable bytes are unchanged from the accepted build.
- See `TROUBLESHOOTING.md` for driver, memory and model errors.
