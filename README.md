# Hierarchos Native — v0.3.0 release candidate

Hierarchos Native runs supported Hugging Face transformer models locally with a
Rust + Vulkan backend and no Python, PyTorch, CUDA or ROCm runtime. This release
candidate adds **Hierarchos Studio** for Android and updates the Windows Studio
application and CLI.

**Status: local release candidate (v0.3.0-rc.5). Not publicly signed, published
or distributed.** The project-wide license decision and owner release signing
are open; see "License and distribution" below.

## What you can do

- **Chat locally** with supported models: import a model folder, or download a
  public Hugging Face repository. Conversations are stored on your device.
- **Fine-tune** with LoRA adapters or full-parameter training on a JSONL dataset,
  with live progress, safe cancellation and resumable checkpoints.
- **Export** LoRA adapters (`adapter_model.safetensors` + `adapter_config.json`)
  or full models as standard SafeTensors packages (`model.safetensors`,
  `config.json`, tokenizer files) that load in Transformers/PEFT and can be
  reimported on Android or Desktop.
- Use the existing **native CLI** and library APIs from v0.2.8 without changes.

## Platform support

| Platform | Application | Notes |
|---|---|---|
| Windows x64 | `hierarchos-studio.exe` (portable folder/ZIP) | Vulkan 1.x compute with OpenGL window support; RDNA3 acceleration preserved. |
| Android 11+ (arm64) | `Hierarchos-Studio-*.apk` | Vulkan 1.1+ compute; tested on Adreno 830 (Galaxy S25+, Android 17). FP32 compute only. |
| Windows CLI | `hierarchos-native-cli` | Existing v0.2.8 commands and APIs are preserved. |

Only the tested hardware above is claimed. Other Vulkan devices are not
guaranteed. Android Studio supports causal-LM single-file or sharded
`model.safetensors` packages; sharded `model.safetensors.index.json` packages
are a Desktop/CLI workflow for wider architectures. FP16/BF16 weights are
converted on load where the loader supports them; quantized weights are not
supported on Android.

## Quick start (Android)

1. Install the candidate APK (the `studioRc` test APK upgrades a debug-signed
   install in place; do not uninstall or clear data).
2. Open **Hierarchos Studio**. The Home guide points to: **Models** (import
   local files or download a public Hugging Face model), **Chat** (select the
   model and start a conversation), and **Training** (import a JSONL dataset,
   pick LoRA or full training, start and monitor, then use the Output folder
   panel on the Training page to export SafeTensors models or LoRA adapters).
3. Keep the app in the foreground while training; leaving it stops the job at
   the next safe boundary and keeps the latest committed checkpoint.

## Quick start (Windows)

1. Extract the Windows ZIP and run `hierarchos-studio.exe` (no installer, no
   Rust/Python/ADB needed).
2. **Models** → download or import a model → select it and **Load model**.
3. **Chat** → type a message and press Ctrl+Enter (Escape requests a stop).
4. **Datasets** → validate a JSONL file; **Training** → configure and start
   LoRA or full training and export the adapter or full model; **Checkpoints**
   → resume, import and manage checkpoints.

## Documentation

| Document | Contents |
|---|---|
| `ANDROID.md` | Android install, models, datasets, training, export, thermal policy, limitations |
| `WINDOWS.md` | Windows portable package, first inference, verification |
| `STUDIO.md` | Desktop and Android Studio guide |
| `TRAINING.md` | Training settings, LoRA vs full training, datasets, resume, export |
| `SUPPORTED_MODELS.md` | Supported model families and hardware notes |
| `TROUBLESHOOTING.md` | Common errors and recovery steps |
| `BUILDING.md` | Offline reproducible builds, native provenance, signing |
| `CHANGELOG.md` | Version history |
| `THIRD_PARTY_NOTICES.md`, `CARGO_DEPENDENCY_NOTICES.md`, `licenses/` | Third-party notices and license texts |
| `LXXXIV_OWNER_LICENSE_DECISION.md` | Open owner decisions for license, signing and publication |

## Dataset format

Training uses UTF-8 JSONL with one object per line. The default causal-LM mode
uses a text field (default `text`) holding either a string or token IDs, for
example:

```json
{"text": "The Cobalt Kestrel is a solar-powered mobile library."}
{"text": "It was designed to serve readers in remote regions."}
```

Malformed UTF-8, JSON errors, missing fields and invalid token IDs are reported
with line numbers; invalid rows block training. Large datasets stream from
private storage and are never truncated. See `TRAINING.md` for objectives,
aligned targets and masks.

## Numerics and performance

The production Android native library is
`a682ba12833b2b1da1cc266a5a447cbde634a045157f63adf35fef0e5f8ee81e`
(40,325,416 bytes), unchanged from rc.3 through rc.5 and reproduced
byte-identically by a controlled rebuild from the same source on the same host
(`max_abs_exclusive=2e-7`, `rtol=0`). The frozen numerical campaign stays
bound to these exact bytes: strict 77 PASS + 6 frozen UNSUPPORTED
(7,091/7,091 comparisons), key 811/811, acceptance 1,298/1,298, full-extra
176/176, joint-image 328/328, probe 406/406, extended 2,361/2,361, fresh
inference 238/238, joint-extra 8/8, switch 87/87 exact, continuity equal.
Experimental projection kernels stay diagnostics-only and are not promoted.

## License and distribution

No top-level project license has been chosen; the repository is
all-rights-reserved by default until the owner decides. Third-party notices
must accompany binary distributions. The unsigned `studioRelease` APK requires
owner signing with a release key (not the debug certificate). Do not distribute
the `studioRc` test APK. See `LXXXIV_OWNER_LICENSE_DECISION.md`.
