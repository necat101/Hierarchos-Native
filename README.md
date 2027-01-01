# Hierarchos-Native

Hierarchos-Native is a local AI engine and application suite built in Rust and
Vulkan. It runs supported Hugging Face transformer models on your own device
without Python, PyTorch, CUDA or ROCm.

**Hierarchos Studio** is the consumer application: a Windows desktop app and an
Android app with one shared native engine. Studio handles model import and
download, local chat, LoRA and full-model fine-tuning, resumable checkpoints
and SafeTensors export. The same engine also powers the `hierarchos-native-cli`
command-line tool.

The Vulkan backend matters because one portable compute path runs on both
Windows desktop GPUs and arm64 Android GPUs. There is no Python runtime, no
server process and no separate mobile port of the trainer. Models and LoRA
adapters use standard SafeTensors and PEFT layouts, so you can move a trained
adapter or exported model between Android Studio, Desktop Studio and other
SafeTensors/PEFT tools.

**Status: local v0.3.0-rc.12 release candidate.** It is not publicly signed,
published or distributed. No project-wide license has been selected yet; treat
the source and binaries as all rights reserved until the owner adds a license.
Third-party notices are in `THIRD_PARTY_NOTICES.md` and `licenses/`.

## What you can do

- **Chat locally** with a supported model. Import local files or download a
  public Hugging Face repository; prompts, conversations and models stay on
  your device.
- **Fine-tune** with LoRA adapters or full-parameter training on a JSONL
  dataset. Studio shows progress and loss, stops safely, and saves resumable
  checkpoints.
- **Train on Android** on supported arm64 devices with the same native trainer.
- **Export** portable artifacts: LoRA adapters (`adapter_model.safetensors` and
  `adapter_config.json`) or full SafeTensors model packages
  (`model.safetensors`, `config.json`, tokenizer files) that load in
  Transformers/PEFT or can be re-imported on Android or Desktop.
- Use the **native CLI** for diagnostics, downloading, generation and training.

## Platforms

| Platform | Application | Notes |
|---|---|---|
| Windows x64 | `hierarchos-studio.exe` and `hierarchos-native-cli.exe` | Portable folder/ZIP. Vulkan 1.x compute with OpenGL window support. AMD RDNA3 desktop configurations were qualified. The CLI provides inference, training, Hugging Face acquisition and diagnostics. |
| Android 11+ (arm64) | `Hierarchos-Studio-*.apk` | Vulkan 1.1+ compute, FP32. Tested on Adreno 830 (Galaxy S25+, Android 17). |

Only the tested hardware above is claimed. Other Vulkan devices are not
guaranteed. Android Studio supports single-file and sharded SafeTensors
packages; FP16/BF16 weights are converted on load where supported; quantized
weights are not supported on Android.

## Getting started on Windows

1. Extract the Windows ZIP and run `hierarchos-studio.exe`. No installer,
   Python, Rust or ADB is needed.
2. Open **Models** and import a local model folder or **Download from Hugging
   Face** with a public `owner/model` id.
3. Select the model, choose a device and context, then **Load model**.
4. Open **Chat**, type a message and press Ctrl+Enter (Escape requests a stop).
5. Use **Datasets** and **Training** to fine-tune, and **Checkpoints** to
   resume or export. See `WINDOWS.md` and `STUDIO.md`.

## Getting started on Android

1. Install an owner-signed release APK (the APK in the local package is
   unsigned until the owner signs it). Keep your existing app data: see
   `MIGRATION_GUIDE.md` before changing signing identity.
2. Open **Hierarchos Studio** and follow the Home welcome guide: add a model,
   chat, fine-tune and export.
3. **Models** imports local files or downloads a public Hugging Face model.
4. **Chat** selects a model and generates replies. **Training** imports a JSONL
   dataset, runs LoRA or full training, and exports SafeTensors models or LoRA
   adapters to an output folder you choose. See `ANDROID.md`.

## Running the CLI

The CLI is included in the Windows bundle. From a source checkout:

```powershell
cargo run --locked --offline --manifest-path hierarchos-native-cli/Cargo.toml -- --help
cargo run --locked --offline --manifest-path hierarchos-native-cli/Cargo.toml -- doctor
cargo run --locked --offline --manifest-path hierarchos-native-cli/Cargo.toml -- devices
cargo run --locked --offline --manifest-path hierarchos-native-cli/Cargo.toml -- architectures
```

Common commands include `pull --repo OWNER/REPO --out-dir MODEL`,
`transformer-generate --model-path MODEL --prompt TEXT` and
`transformer-train --model-path MODEL --train DATA.jsonl --out-dir OUT`. Run
`--help` for all options.

## Importing a model

- **Desktop Studio**: Models → **Import model folder** (in place) or **Download
  from Hugging Face**. A model folder needs `config.json`, `tokenizer.json`,
  `model.safetensors` (or `model.safetensors.index.json` plus shards) and
  optional `tokenizer_config.json`.
- **Android Studio**: Models → **Import model files** (system picker) or
  **Download from Hugging Face**. Files are copied to private storage and
  verified. Sharded packages are selected together with their index and shards.
- **CLI**: `pull --repo OWNER/REPO --out-dir MODEL` downloads a public Hugging
  Face package; local packages can be passed to the transformer commands.

A LoRA adapter is not a standalone model. It attaches to its own base model;
incompatible adapters are rejected and leave the base model unchanged.

## Fine-tuning a model

Training reads UTF-8 JSONL with one object per line, for example
`{"text":"A short example sentence."}`. The backend reports the supported
objective and whether LoRA, full training or both are available. Studio exposes
only controls the trainer implements: learning rate, steps, batch size,
sequence length, LoRA rank (alpha is fixed at 2× rank) and resume selection.
AdamW runs in FP32. Short rows are padded and masked; malformed rows block the
run with line numbers. See `TRAINING.md`.

Android checkpoints and Desktop checkpoints stay on their own platform. The
internal checkpoint is the resumable state; the exported model or adapter is
the portable artifact.

## Exporting a trained model

- **LoRA checkpoint**: export `adapter_config.json`, `adapter_model.safetensors`
  and identity metadata. Use it with the same base model for chat or continue
  LoRA training.
- **Full checkpoint**: export a standard Hugging Face package with
  `model.safetensors` (weights only, standard tensor names, FP32),
  `config.json`, tokenizer files, plus `hierarchos-checkpoint.zip` for native
  continuation and `manifest.json` with sizes and SHA-256 digests.
- **Portable checkpoint ZIP**: importable for exact resume when the base
  weights, tokenizer, dataset and training settings match.

Studio writes into a new folder and verifies every exported file by read-back
digest. Existing models are never overwritten.

## Building from source

Use the authoritative path-remapped production build from the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-production.ps1 `
  -OutputDir C:\out -GradleUserHome C:\gradle-cache
```

The script can build `android-native`, `android-apks`, `desktop` and `cli`
targets. Toolchain prerequisites, offline Cargo/Gradle requirements, native
provenance and signing notes are in `BUILDING.md`. Public regression test
commands and fixture prerequisites are in `VALIDATION.md`.

## Hardware and memory requirements

- Windows x64 with a Vulkan 1.x compute driver and OpenGL window support;
  tested on AMD RDNA3 desktop configurations.
- Android 11 or newer, arm64, Vulkan 1.1+ with passing FP32 compute; tested on
  Adreno 830 (Galaxy S25+, Android 17).
- Memory admission uses available host and Vulkan memory. Load memory is shown
  per model. A 7B-parameter model in FP32 needs roughly 28 GB for weights alone
  plus working memory and is not an Android target. Streaming weights reduces
  memory for some chat workloads, but can be slower and is not available for
  training or adapter inference on Android.

## Verified limitations

- **Desktop GPT-2 strict numerical limit**: the frozen GPT-2 wide parity case
  shows padded drift `2.086162567138672e-7` against the strict threshold
  `< 2e-7` (`rtol = 0`). The threshold and driver were not changed; Desktop
  strict numerical acceptance stays false and the limitation is carried
  forward from earlier candidates. Android's frozen numerical campaign was
  re-run and passed on the exact rc.12 production native `e9c3e437…`.
- **Reproducibility**: the Android production native reproduces byte-for-byte
  from the public source at the canonical build path; cross-directory raw-byte
  equality for Android, Desktop, CLI and APKs is not guaranteed (Cargo path
  seeding and MSVC timestamps/PDB GUIDs differ). See `BUILDING.md`.
- **Android**: no background training service, no quantized weights, no merged
  base-plus-adapter export. Leaving Studio stops a job at the next safe
  boundary and keeps the latest committed checkpoint.
- **Public test fixtures**: eight large-weight tests require external
  validation fixtures that are not in the public source and are reported as
  ignored, not passed. See `VALIDATION.md`.

## Troubleshooting

See `TROUBLESHOOTING.md` for driver, memory, model import, adapter rejection,
training pause/resume, export and backup/restore recovery. Keep tokens,
personal paths and private data out of screenshots, logs and bug reports.

## Documentation

| Document | Contents |
|---|---|
| `ANDROID.md` | Android install, models, chat, datasets, training, export, thermal policy, backup |
| `WINDOWS.md` | Windows portable package, first inference, verification |
| `MIGRATION_GUIDE.md` | Backing up and restoring Studio data, and moving to a new signing key |
| `STUDIO.md` | Desktop and Android Studio workflows |
| `TRAINING.md` | Training settings, datasets, checkpoints, export, interoperability |
| `VALIDATION.md` | Public regression commands, test categories, fixture requirements |
| `SUPPORTED_MODELS.md` | Supported formats, model families and tested hardware |
| `TROUBLESHOOTING.md` | Common errors and recovery steps |
| `BUILDING.md` | Offline reproducible builds, native provenance, signing |
| `CHANGELOG.md` | Version history |
| `RELEASE_NOTES_v0.3.0-rc.12.md` | Current candidate notes and artifact identities |
| `THIRD_PARTY_NOTICES.md`, `licenses/` | Third-party notices and license texts |
