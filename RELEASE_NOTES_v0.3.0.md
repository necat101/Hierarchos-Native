# Hierarchos-Native v0.3.0 — Release Notes

**Train, fine-tune and run AI models locally on your PC or Android phone.**

> **Stable release v0.3.0.** These notes describe the v0.3.0 release for Windows x64 and Android arm64, published at [github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0). The Android APK is signed with the owner-controlled release key and the Windows bundle is portable. No project-wide license has been selected; all rights are reserved by default. See [Project status and license](README.md#project-status-and-license).

## Release highlights

- **Hierarchos Studio for Windows and Android** — one shared native engine with two graphical applications.
- **Native Vulkan-accelerated training** — inference, backward pass, AdamW, LoRA and full-parameter training on the local GPU.
- **On-device LoRA and full-parameter training** — train directly on an Android phone GPU with memory-aware admission and thermal/battery safety.
- **SafeTensors and PEFT interoperability** — standard model packages and PEFT LoRA adapters move between Studio, the CLI and Transformers/PEFT tools.
- **Cross-platform checkpoint and model workflows** — resumable checkpoints, portable checkpoint ZIPs, workspace backup/restore, full-model export and adapters that move between Android and Desktop.
- **Verified memory and performance improvements** — measured on the tested RDNA3 desktop and Adreno 830 phone hardware, with scope and unfavorable results disclosed in [`BENCHMARKS.md`](BENCHMARKS.md).

## Announcement

Hierarchos-Native v0.3.0 is the release that turns a native Rust + Vulkan machine-learning engine into a complete local AI suite for Windows and Android. Since v0.2.8, the project gained **Hierarchos Studio**: native graphical applications for model management, local chat, dataset validation, LoRA and full-parameter training, resumable checkpoints, adapter management and verified export.

The headline result is on-device training. On a Samsung Galaxy S25+ with an Adreno 830 GPU, the production native (qualified as rc.12; exact bytes unchanged in v0.3.0) trained SmolLM2-135M-Instruct (134,515,008 parameters) directly on the phone: a full-parameter step at sequence length 128 completed in about 20.83 seconds at a 3,806 MiB peak. The checkpoint was exported to standard SafeTensors (272 FP32 tensors, 538,060,032 bytes) with read-back verification, and the exported package loaded in Hugging Face Transformers. LoRA training, adapter export, on-device adapter import and adapted generation also completed on the same device.

There is still no Python runtime, no PyTorch and no CUDA dependency. Models, adapters and conversations stay on your device unless you choose to download a model from Hugging Face.

## Major features since v0.2.8

**New**

- **Hierarchos Studio Desktop (Windows)** and **Hierarchos Studio Android**: model management (local import and verified Hugging Face downloads), dataset management, interactive chat, training configuration, live training dashboard, checkpoint management, adapter management and export.
- **Android on-device training**: Vulkan-accelerated LoRA fine-tuning and supported full-parameter training, local dataset selection, user-controlled export folders, memory-aware admission, thermal and battery-aware operation, safe cancellation and checkpoint continuation.
- **Android memory-aware training admission**: validated FP32 weight accounting, eligible attention-scratch budgeting and a device-scaled training reserve. Oversized jobs are refused before GPU allocation instead of losing the device.
- **Forward-only inference graphs** that omit gradient, optimizer and layer-tape buffers and refuse training explicitly.
- **Resident inference and model reuse**, decoder-layer phase checkpoints and streamed inference in Android Studio.
- **Verified interchange**: standard SafeTensors model packages and PEFT-format LoRA adapters that move between Android Studio, Desktop Studio and Transformers/PEFT tooling, with SHA-256 read-back verification and atomic checkpoint publication.
- **GPU execution work**: an automatic row-packed attention route for the tested Adreno 830 training geometry, a Desktop RDNA3 staging-arena retention fix for inference memory, and the existing opt-in RDNA3 WMMA path.
- **Numerical regression protection**: frozen Android campaign re-run against the exact production native bytes, shader provenance checks and negative controls.

**Improved**

- **Inference memory**: Android short-context resident inference peak memory is about 58% lower than RC.6; Desktop RDNA3 inference no longer retains 4 MiB staging arenas.
- **Memory accounting**: validated SafeTensors shape/dtype accounting, expanded FP32 bytes, tied weights counted once, sharded and mixed precision support, header bytes excluded, stored size reported separately.
- **Checkpoint and export integrity**: atomic folders, manifests with SHA-256 digests, read-back verification and atomic adapter import transactions.
- **Model compatibility**: Studio imports single-file and sharded SafeTensors packages and converts FP16/BF16 weights on load where supported. The registry is unchanged from v0.2.8: 146 canonical architectures plus 83 package aliases (229 `model_type` spellings). Falcon H1 forward-only inference and the Desktop RDNA3 memory-retention issue were corrected during the cycle.
- **Reliability and validation**: Android long-context stability, workspace backup/restore, a public test accounting of 1,611 passed, 0 failed and 79 ignored (including 8 external-fixture tests), and fresh-device qualification.

## Android on-device training

Verified on a physical Samsung Galaxy S25+ (Android 17) with the production native (qualified as rc.12; exact bytes unchanged in v0.3.0):

| Property | Verified result |
|---|---|
| Device | Samsung Galaxy S25+ |
| GPU | Adreno 830 |
| Model | SmolLM2-135M-Instruct |
| Parameters | 134,515,008 |
| Training | Full-parameter and LoRA |
| Full-training sequence length | 128 |
| Full-training step | Approximately 20.83 seconds (20,830 ms) |
| Peak full-training memory | 3,806 MiB |
| Export | Standard SafeTensors |
| Exported tensors | 272 FP32 tensors |
| Model payload | 538,060,032 bytes |
| Independent interoperability | Hugging Face Transformers |

- Full checkpoint export completed in 69,480 ms with read-back SHA-256 verification; the exported `model.safetensors` had 272 `F32` tensors with no LoRA tensors.
- LoRA (rank 8, sequence length 128) completed one step in 16,238 ms at 3,806 MiB peak. Its adapter exported, was re-packed as a ZIP, imported on the device and generated with the adapter (30 adapter tensors, 2,484 MiB peak).
- Training admission admitted sequence length 128 (4,577 MiB estimate) and refused 256, 384, 512 and 1024 before GPU allocation.
- Earlier in the v0.3.0 line (rc.4–rc.7), the **Cobalt Kestrel** demonstration trained a one-record adapter on-device and answered *"Who was the Cobalt Kestrel built by?"* with *"The Cobalt Kestrel is a solar-powered mobile library."* That is a historical proof, not an rc.12 measurement.

**Honest caveat:** a single training step proves that the complete on-device training, checkpoint and export path works. It does not show convergence, general model quality or a benchmark result. Evaluate adapters on your own data.

## Screenshots

Actual captures from the Desktop and Android Studio workflows; full inventory in [`docs/images/README.md`](docs/images/README.md).

| Desktop Studio | Android Studio |
|---|---|
| <img src="docs/images/desktop-overview.png" width="400" alt="Desktop Studio Overview page"> | <img src="docs/images/android-overview.png" width="220" alt="Android Studio Home page with Adreno 830 status"> |
| <img src="docs/images/desktop-training-dashboard.png" width="400" alt="Desktop Studio active training dashboard"> | <img src="docs/images/android-training-result.png" width="220" alt="Android Studio completed full training result"> |
| <img src="docs/images/desktop-checkpoints.png" width="400" alt="Desktop Studio checkpoint list"> | <img src="docs/images/android-export.png" width="220" alt="Android Studio export verified result"> |

## Performance

| Improvement | Measured result | Hardware and scope |
|---|---|---|
| Desktop complete LoRA training job vs v0.2.8 | ~17.7% shorter (9.573 s vs 11.626 s median) | AMD Ryzen Z1 Extreme / RDNA3, Windows x64; SmolLM2-135M-Instruct, 8-record synthetic fixture, two epochs (LoRA rank 4), 3 runs per arm |
| Desktop complete full-parameter training job vs v0.2.8 | ~6.0% shorter (11.318 s vs 12.046 s median) | Same host, fixture and protocol; full-parameter, two epochs, 3 runs per arm |
| Android short-context inference peak memory vs RC.6 | ~58% lower (1,421.6 MiB vs 3,385.5 MiB median) | Galaxy S25+ / Adreno 830, 10 matched pairs |
| Android row-packed attention training workload | ~8.99% shorter (geometric mean ratio 0.9101, 95% CI 0.8904–0.9295) | Galaxy S25+ / Adreno 830, SmolLM2 ten-step LoRA workload, 24 balanced pairs |

The training gains are complete-job results, not optimizer-step speedups: most of the gain comes from faster checkpoint publication, while per-epoch step time was essentially unchanged or slightly higher. A separate predeclared 10-pair campaign measured complete-job reductions of 17.1% (LoRA) and 7.9% (full) in the same direction. Desktop inference is baseline-equivalent to v0.2.8 within uncertainty (wall ratios 0.996–0.999, confidence intervals include 1; memory residual at or below 0.14%; the predeclared strict criterion is recorded as not strictly met). One unfavorable result is retained: epoch-2-only training step time is about 0.8–1.3% slower for LoRA and about 0.8% slower for full training on RDNA3; complete-job time is still shorter, and `HIERARCHOS_LINEAR_INPUT_GRAD_OUTPUT_TILE=0` restores near-baseline epoch-2 timing with bit-identical artifacts. These results are not universal speedups and make no comparison with other frameworks. See [`BENCHMARKS.md`](BENCHMARKS.md).

## Download and distribution artifacts (v0.3.0)

| Artifact | File name | Bytes | SHA-256 |
|---|---|---|---|
| Android production native | `libhierarchos_android.so` | 40,402,072 | `e9c3e437f8c641346ae565edab281c8c751dff5d67222693d3db3dd34e11c123` |
| Android release APK (owner-signed) | `Hierarchos-Studio-v0.3.0-Android-arm64.apk` | 40,715,027 | `bacf99de19c6eb05d0bb944524bc7bab6637d295a1698f75180091190f710050` |
| Windows Desktop Studio | `hierarchos-studio.exe` | 37,571,072 | `a01ea008e1d5b0172bc57de01b0c5fc4dae9dec59be6f4044fb9293ff5a34c82` |
| Windows CLI | `hierarchos-native-cli.exe` | 46,735,360 | `2d4b62bfb13cb834220cbf7c4fd7cbd7dea1740c1cef108b1b713c79ce33a78b` |
| Windows portable bundle | `Hierarchos-Studio-v0.3.0-Windows-x64.zip` | see `SHA256SUMS` | see `SHA256SUMS` |
| Public source archive | `Hierarchos-Native-v0.3.0-Source.zip` | see `SHA256SUMS` | see `SHA256SUMS` |

The Android release APK is signed with the owner-controlled release key
(certificate SHA-256 `f0351f1805b7b906f531625a5812ff58ba0eea5f3b7d59f7a265b94cb125ba72`), is not debuggable, is not a debug
or instrumentation build, and embeds the exact production native bytes listed
above. The Windows ZIP contains the GUI executable, CLI, documentation,
screenshot gallery and third-party notices. Verify every download against the
release `SHA256SUMS` asset.

## Installation

- **Windows:** download `Hierarchos-Studio-v0.3.0-Windows-x64.zip`, verify it against `SHA256SUMS`, extract it and run `hierarchos-studio.exe`. No installer, Python, Rust or local server is required. See [`WINDOWS.md`](WINDOWS.md) and the [README Quick start](README.md#quick-start).
- **Android:** download `Hierarchos-Studio-v0.3.0-Android-arm64.apk`, verify it against `SHA256SUMS`, and install it on Android 11+ with Vulkan 1.1+ FP32 compute (tested: Galaxy S25+ / Adreno 830). See [`ANDROID.md`](ANDROID.md).
- **CLI:** `hierarchos-native-cli.exe` is included in the Windows bundle. See the [README CLI section](README.md#cli) and [`TRAINING.md`](TRAINING.md).
- **From source:** download `Hierarchos-Native-v0.3.0-Source.zip` or clone tag `v0.3.0`; [`BUILDING.md`](BUILDING.md) documents offline builds, toolchains, native provenance and signing.

## Compatibility notes

- **Platforms:** Windows x64 (Vulkan 1.x compute, OpenGL for the Studio window) and Android 11+ arm64-v8a (Vulkan 1.1+). Tested hardware: AMD RDNA3 desktop and Adreno 830 (Galaxy S25+). Other GPUs are not claimed as tested.
- **Models:** 146 canonical architectures and 83 package aliases, the same registry as v0.2.8. Studio Desktop accepts causal decoder-only packages; the CLI supports additional seq2seq, masked-LM and multimodal workflows where documented. Android Studio is limited to the causal-LM subset that builds its Vulkan graph.
- **Precision:** FP32 compute; FP16/BF16 converted on load where supported; no quantized weights (GGUF, GPTQ, AWQ and similar). The RDNA3 WMMA Mixed/Full-FP16 path remains opt-in and qualified only on PCI ID `1002:15bf`.
- **Interchange:** SafeTensors model packages and standard PEFT adapters. Adapters are tied to their base model; incompatible adapters are rejected and leave the base unchanged. Merged base-plus-adapter export is not implemented on Android; export the adapter and apply it, or merge with the CLI `merge-lora` command for unsharded bases.
- **Model fit:** supported architectures do not guarantee that a model fits available hardware. FP32 weights need about 4 bytes per parameter; a 7B model needs about 28 GB for weights alone and is not an Android training target.

## Upgrade and migration

- **From v0.2.8:** v0.3.0 introduces the Studio applications and workspace format. Continue to use v0.2.8 binaries with your existing v0.2.8 files; models are standard SafeTensors packages and can be imported into Studio. No in-place upgrade path for binary installs is needed.
- **Android signing key:** Android blocks in-place updates when the signing key changes. Development test APKs are signed with a local debug key and use `studioRc`; the public v0.3.0 release is signed with the owner-controlled release key and cannot update them in place. Back up the Studio workspace (Settings → Local data), install the new build on a fresh workspace and restore. Live restore UI on device was not exercised in qualification; host backup/restore checks passed (81/81). See [`MIGRATION_GUIDE.md`](MIGRATION_GUIDE.md).
- **rc.11 → rc.12 test upgrade (historical):** in-place debug-key upgrade from rc.11 (30011) to rc.12 (30012) preserved app data and settings on the physical test phone.
- **Checkpoints:** use the in-app checkpoint resume or export/import portable checkpoint ZIPs. Exact full-training resume requires the same base weights, tokenizer, dataset bytes, field, batch, sequence lengths and learning rate. See [`TRAINING.md`](TRAINING.md).

## Known limitations

- **Inherited Desktop GPT-2 numerical limitation:** wide padded comparison drift `2.086162567138672e-7` against strict `< 2e-7` (`rtol = 0`). The threshold was not relaxed; Desktop strict numerical acceptance for that case stays false. The drift reproduces on v0.2.8 and is associated with a newer graphics driver (2.0.416 vs pinned 2.0.388).
- **External fixtures:** eight large-weight regression tests require validation fixtures that are not in the public source and are reported as ignored, not passed. All assertions and thresholds are unchanged.
- **Android limits:** no background training service (jobs stop safely when leaving the app), no quantization, no merged base-plus-adapter export, causal-LM packages only in Studio, one saved conversation per model, and live on-device UI for backup/restore was not exercised.
- **Accessibility:** ordinary consumer usability was reviewed; specialized assistive-technology checks (TalkBack spoken output, Switch Access, Accessibility Scanner) were not executed and are optional future work.
- **Reproducibility:** cross-directory raw-byte reproducibility of binaries is not guaranteed (Cargo path seeding, MSVC timestamps/PDB GUIDs). The production Android native was built once for rc.12 and its bytes are unchanged in v0.3.0; same-path byte reproducibility was verified on earlier candidates.
- **Sustained training residual:** the small epoch-2 step-time regression on RDNA3 described in [`BENCHMARKS.md`](BENCHMARKS.md) remains in the default path.
- **License:** no project-wide license has been selected; all rights reserved until the owner adds one. The v0.3.0 binaries are published on GitHub and the Android APK is signed with the owner-controlled release key.

## Acknowledgments

Thanks to the Rust and Vulkan communities and to the projects whose work is acknowledged in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/), including DeepSeek reference configurations and fixtures (MIT), Microsoft STL selection staging (Apache-2.0 WITH LLVM-exception), SLEEF FP32 math helpers (BSL-1.0) and the Rust crates linked into the binaries. Model names and weights belong to their respective owners. No pretrained model weights are bundled.

## Short announcement (social media or community post)

A ready-to-post short announcement is kept in one place: [`docs/ANNOUNCEMENT_v0.3.0.md`](docs/ANNOUNCEMENT_v0.3.0.md).
