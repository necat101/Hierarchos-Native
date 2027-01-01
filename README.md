<div align="center">

# Hierarchos-Native

**Train, fine-tune and run AI models locally on your PC or Android phone.**

Hierarchos-Native is a high-performance machine-learning framework written in Rust and powered by Vulkan. It brings GPU-accelerated inference, LoRA fine-tuning and full-parameter training to consumer hardware through one unified native backend — with a Windows desktop application, an Android application and a command-line tool built on the same engine.

<img alt="Rust" src="https://img.shields.io/badge/language-Rust-orange?style=flat-square">
<img alt="Vulkan" src="https://img.shields.io/badge/compute-Vulkan-red?style=flat-square">
<img alt="Platforms" src="https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Android%20arm64-blue?style=flat-square">
<img alt="Interchange" src="https://img.shields.io/badge/formats-SafeTensors%20%7C%20PEFT-informational?style=flat-square">
<img alt="Version" src="https://img.shields.io/badge/version-v0.3.0-blueviolet?style=flat-square">


<a href="https://buymeacoffee.com/netcat420"><img alt="Buy Me a Coffee" src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-FFDD00?style=flat-square&amp;logo=buymeacoffee&amp;logoColor=black"></a>
<a href="https://www.patreon.com/cw/MakhiBurroughs"><img alt="Support on Patreon" src="https://img.shields.io/badge/Support%20on%20Patreon-FF424D?style=flat-square&amp;logo=patreon&amp;logoColor=white"></a>
</div>

Hierarchos-Native runs supported Hugging Face transformer models without Python, PyTorch, CUDA or ROCm. The same Vulkan compute path drives a Windows desktop GPU and an arm64 Android GPU. There is no server process, no separate mobile port and no mandatory cloud service: models, adapters and conversations stay on your device unless you start a Hugging Face download.

**Hierarchos Studio** is the application suite for this engine: a native Windows desktop app and a native Android app with model management, local chat, dataset validation, LoRA and full-parameter training, resumable checkpoints, adapter management and verified SafeTensors/PEFT export. The `hierarchos-native-cli` tool exposes the same engine for scripting and diagnostics.

> **Release status:** v0.3.0 stable release for Windows x64 and Android arm64. Download it from the [GitHub release page](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0). No project-wide license has been selected; all rights are reserved by default. See [Project status and license](#project-status-and-license).

## Highlights

| | |
|---|---|
| **Native Rust and Vulkan** | One portable Rust/Vulkan compute backend for inference, backward pass, AdamW and optimizers. Compiled GPU shaders are embedded in the applications. |
| **Local inference** | Chat with supported models on Desktop or Android. Resident and streamed weights, cached decoding, warm graph reuse and per-model memory estimates. |
| **LoRA fine-tuning** | Train standard PEFT-format LoRA adapters on a JSONL dataset, resume from checkpoints and export portable adapters. |
| **Full-parameter training** | Update every weight in FP32 on Windows and, on supported configurations, directly on Android. |
| **Standard interchange** | Load and export SafeTensors model packages and PEFT adapters; move work between Android Studio, Desktop Studio and Transformers/PEFT tools. |
| **PC and phone** | Windows x64 (Vulkan 1.x) and Android 11+ arm64 (Vulkan 1.1+), tested on AMD RDNA3 and Adreno 830 hardware. |

## Hierarchos Studio

*Screenshots are actual captures from validated Desktop and Android workflows (see [Screenshot provenance](#screenshot-provenance)).*

| Desktop Studio | Android Studio |
|---|---|
| <img src="docs/images/desktop-overview.png" width="430" alt="Hierarchos Studio desktop Overview page with local device info and quick actions"> | <img src="docs/images/android-overview.png" width="240" alt="Hierarchos Studio Android Home page showing Adreno 830 compute status and the active model"> |
| **Application overview** — local compute, storage and quick actions | **Mobile overview** — device compute status and active model |
| <img src="docs/images/desktop-models.png" width="430" alt="Hierarchos Studio desktop Models page with Hugging Face download and local model import panels"> | <img src="docs/images/android-models.png" width="240" alt="Hierarchos Studio Android Models page showing a selected model card with size, precision and context window"> |
| **Model library** — import a folder or download a public Hugging Face model | **Model selection** — model card with format, precision, size and context |
| <img src="docs/images/desktop-chat.png" width="430" alt="Hierarchos Studio desktop Chat page showing a generated reply and token timing"> | <img src="docs/images/android-chat.png" width="240" alt="Hierarchos Studio Android Chat page showing a generated reply and memory receipt"> |
| **Interactive chat** — local generation with token guidance and timing | **Mobile chat** — local generation with a memory receipt |
| <img src="docs/images/desktop-training-config.png" width="430" alt="Hierarchos Studio desktop Training page with LoRA settings, resource check and dataset controls"> | <img src="docs/images/android-training-config.png" width="240" alt="Hierarchos Studio Android Training page showing persisted LoRA training configuration"> |
| **Training configuration** — mode, rank, sequence, batch and learning rate | **Mobile training configuration** — presets, advanced fields and persisted settings |
| <img src="docs/images/desktop-training-dashboard.png" width="430" alt="Hierarchos Studio desktop active LoRA training dashboard with progress bar and stop and save control"> | <img src="docs/images/android-training-result.png" width="240" alt="Hierarchos Studio Android on-device full training result showing duration, checkpoint, peak memory and loss"> |
| **Active training dashboard** — progress, checkpointing and safe stop | **On-device training dashboard** — completed full-parameter training on a phone GPU |
| <img src="docs/images/desktop-checkpoints.png" width="430" alt="Hierarchos Studio desktop Checkpoints page listing resumable checkpoints with export and resume actions"> | <img src="docs/images/android-export.png" width="240" alt="Hierarchos Studio Android export result showing read-back verification and saved export folder"> |
| **Checkpoint management** — resume, export and portable ZIPs | **Adapter and export workflow** — verified checkpoint export to a user-chosen folder |

### Screenshot provenance

The gallery contains genuine screenshots of the Studio applications. Desktop captures show the rc.11-validated UI (the rc.12 desktop executable was rebuilt only for the shared memory estimator). Android captures are from validated live-device workflows on the physical Galaxy S25+: the chat, training-result and export views are from rc.12; the Home, Models and Training-configuration views are from rc.11, which has the same layout. Screenshots were cropped to remove device status and navigation bars. Private filesystem paths and the device model code were covered; no mockups or UI content were added. A full inventory is in [`docs/images/README.md`](docs/images/README.md).

## What's new in v0.3.0

v0.3.0 turns the v0.2.8 engine into a complete local AI application suite. The largest change is **Hierarchos Studio**: native graphical applications on Windows and Android, including on-device training on a phone. The shared engine also gained new inference paths and a memory-safety correction. New capabilities and existing capabilities improved in this cycle are listed separately.

### New in v0.3.0

| Area | What was added |
|---|---|
| **Hierarchos Studio** | A native graphical application for Windows Desktop and Android on one shared engine. In v0.2.8 the desktop GUI was a command launcher; v0.3.0 adds the full consumer application. |
| **Model management** | Local folder/file import and public Hugging Face download with immutable commit resolution, file sizing, SHA-256 verification, resumable transfers, cancellation, storage checks and a library with per-model memory estimates and capabilities. |
| **Dataset management** | JSONL import and streaming validation with line-numbered errors, record statistics and a 64 MiB per-record bound. |
| **Interactive chat** | Local chat with model selection, context checks, safe stop, copy reply and saved conversations. Desktop adds multiple named conversations, regenerate and text export. |
| **Training configuration and live dashboard** | LoRA and full-parameter modes only when the backend reports them, presets, loss/step progress, thermal and battery status, and safe stop at optimizer boundaries. |
| **Checkpoint and adapter management** | Resumable internal checkpoints, portable checkpoint ZIP import/export, LoRA adapter export/import/attach/unload, and Android workspace backup/restore. |
| **Verified export and interchange** | Standard Hugging Face SafeTensors packages (`model.safetensors`, `config.json`, tokenizer files, manifest with SHA-256 digests) and PEFT-format LoRA adapters that move between Android, Desktop and Transformers/PEFT tooling. |
| **Android on-device training** | The same native trainer runs directly on arm64 mobile GPUs: LoRA fine-tuning and, on supported configurations, full-parameter training with local datasets, user-chosen export destinations, checkpoint continuation and safe cancellation. |
| **Android memory-aware training admission** | Validated FP32 weight accounting, eligible attention-scratch budgeting and a device-scaled training reserve. Oversized jobs are refused before GPU allocation with a plain explanation and a recommended sequence length. |
| **Forward-only inference graphs** | Inference graphs omit parameter-gradient, AdamW and layer-tape buffers and refuse training explicitly. |
| **Resident inference and model reuse** | Compatible requests reuse the loaded graph; decoder-layer phase checkpoints bound deferred work on Android. |
| **Streamed inference in Studio** | Android Chat can stream weights from storage to trade speed for memory on some chat workloads. |
| **GPU-specific execution paths** | Narrow automatic row-packed attention for the tested Adreno 830 geometry on Android; a Desktop RDNA3 staging-arena retention fix for inference memory, and the existing opt-in RDNA3 WMMA path. |
| **Numerical regression protection** | A frozen Android numerical campaign re-run against the exact production native bytes, shader provenance checks, negative controls and a public regression suite. |

### Improved in v0.3.0

| Area | What improved |
|---|---|
| **Inference memory** | Android short-context resident inference peak memory is about 58% lower than RC.6. Desktop RDNA3 inference no longer keeps 4 MiB host-visible staging arenas resident. |
| **Memory accounting** | The shared estimator now reads and validates SafeTensors shapes and dtypes, budgets expanded FP32 weight bytes, counts tied weights once, supports BF16/FP16/FP32/mixed and sharded packages, and separates stored file size from FP32 working set. |
| **Checkpoint integrity and publication** | Checkpoints are written atomically (`.partial-*` folders are ignored until complete); exported files are verified by read-back SHA-256; portable checkpoint ZIPs verify manifest, member names, digests and base identity before restore. |
| **Model compatibility** | Studio loads single-file and sharded SafeTensors packages and converts FP16/BF16 weights on load where the loader supports them. The architecture registry is the same broad registry as v0.2.8 (146 canonical architectures + 83 package aliases). Falcon H1 forward-only inference and Desktop RDNA3 memory retention were corrected during the cycle. |
| **Training efficiency** | Complete-job training wall time is shorter than v0.2.8 on the tested Desktop hardware, mainly because checkpoint publication is faster; per-epoch step time is essentially unchanged or slightly slower. The Android row-packed attention route shortens the tested training workload. Both results are scoped in [Performance](#performance). |
| **Reliability and validation** | Android long-context inference stability, adapter rejection transactions, workspace migration checks, public test accounting (1,611 passed, 0 failed, 79 ignored, including 8 external-fixture tests) and fresh-device qualification closed gaps found during the cycle. |

## On-device training on Android

Hierarchos Studio trains on the phone GPU with the same native trainer used on Desktop. A model trained directly on Android can be exported to standard SafeTensors and loaded by independent machine-learning tooling.

**Verified on the physical Galaxy S25+ (Android 17, Adreno 830) with the production native (qualified as v0.3.0-rc.12; exact bytes unchanged in v0.3.0):**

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

What happened in the qualified production-native run:

- **Full-parameter training** at sequence length 128 completed one optimizer step in 20,830 ms with a peak memory of 3,806 MiB and loss `3.7752833366394043`, and saved a resumable checkpoint.
- **Export** wrote the latest checkpoint to a user-chosen folder in 69,480 ms with read-back SHA-256 verification. The exported `model.safetensors` contained 272 `F32` tensors (134,515,008 elements) with standard tensor names and no LoRA tensors, and was verified by an independent SafeTensors/Transformers reader.
- **LoRA training** (rank 8, sequence length 128) completed in 16,238 ms at 3,806 MiB peak. The adapter was exported with read-back verification, re-packed as a four-file ZIP, imported on the device and used for adapted generation (30 adapter tensors, 2,484 MiB peak).
- **Memory admission** admitted sequence length 128 (4,577 MiB estimate against a 4,949 MiB training budget) and refused sequence lengths 256, 384, 512 and 1024 before any GPU allocation, with a recommended sequence length and a plain explanation instead of a device loss.
- **Chat** completed base generation in 9,527 ms (2,271 MiB peak) and adapted generation in 11,300 ms (2,484 MiB peak).

### Earlier proof: the Cobalt Kestrel example

An earlier candidate in the v0.3.0 line demonstrated the complete round trip with a tiny original dataset, `cobalt_kestrel_train.jsonl`:

```json
{"text": "The Cobalt Kestrel is a solar-powered mobile library."}
```

After one on-device LoRA step, the model answered *"Who was the Cobalt Kestrel built by?"* with *"The Cobalt Kestrel is a solar-powered mobile library."* Base generation without the adapter did not. The 30-tensor adapter was exported from Android, loaded by Desktop Studio and independently loaded with PEFT 0.18.0 (30 LoRA modules, 60 tensors, base output restored bitwise after unload). This is a historical demonstration from the rc.4–rc.7 workflow, not an rc.12 measurement.

### What these results mean — and do not mean

- The 20.83 s step and single-step loss are an **execution and integrity proof**: the complete training path (data, graph, backward, AdamW, checkpoint, export) ran on the phone GPU and produced a valid portable model. They are **not** a claim of model convergence, fine-tuning quality or a general benchmark.
- All numbers come from **one phone, one small model and controlled single-device runs**. A single training step does not make a model generally smarter. Always evaluate an adapter on your own task and data.
- Supported Android training is bounded by **available memory and thermal headroom**. On the tested 12 GB-class phone, full training of SmolLM2-135M is admitted up to sequence length 128; longer sequences are refused safely. LoRA uses less memory and remains available.
- Larger architectures and larger models are supported by the engine on suitable hardware, but **support does not mean the model fits on a phone**.

## Supported architectures and capabilities

The native transformer registry contains **146 canonical architectures and 83 Hugging Face package aliases** (229 `model_type` spellings), the same registry as v0.2.8. It is shared by Desktop Studio, Android Studio and the CLI.

| Family | Registry examples (`model_type`) | Native support (Desktop / CLI) | Android Studio |
|---|---|---|---|
| **Llama / Mistral family** | `llama`, `llama4_text`, `mistral`, `mistral4`, `mixtral`, `ministral`, `ministral3`, `code_llama`, `smollm3` | Loading, generation, LoRA and full training where the model's capabilities report them | Causal-LM subset: chat, LoRA and full training when memory admits |
| **Qwen** | `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `qwen3_next`, `qwen3_5_text`, `qwen3_5_moe_text`, `qwen4_exp_text` | As above | As above |
| **Gemma** | `gemma`, `gemma2`, `gemma3_text`, `gemma4_text` | As above | As above |
| **GPT family** | `gpt2`, `gpt_oss`, `gpt_neo`, `gpt_neox`, `gptj`, `gpt_bigcode`, `openai-gpt` | As above | As above where a graph builds and memory admits |
| **DeepSeek** | `deepseek_v2`, `deepseek_v3`, `deepseek_v4` (alias `deepseek_v32`) | Loading, generation, LoRA and full training where reported; DeepSeek V4 has its dedicated graph with additive unmerged LoRA | Causal-LM subset where qualified |
| **Kimi / MiniMax** | `kimi_linear` (aliases `kimi_k2`, `kimi_k3`, `kimi_k25`); `minimax_m2`, `minimax_m3_vl_text` | Text-backbone loading, inference and training where reported | Where a graph builds and memory admits |
| **Falcon** | `falcon`, `falcon_h1` (Mamba2 + attention hybrid, including H1R) | Native loading, generation and training where reported | Where a graph builds and memory admits |
| **Other dense and MoE decoders** | `phi`, `phi3`, `phimoe`, `glm`, `glm4`, `glm4_moe`, `glm5_next_text`, `olmo`, `olmo2`, `olmo3`, `olmoe`, `cohere`, `cohere2`, `cohere2_moe`, `bloom`, `mpt`, `stablelm`, `starcoder2`, `dbrx`, `granite`, `nemotron`, `opt`, `exaone4` and more | Per reported capability | Causal-LM subset where a graph builds |
| **Encoder-decoder / seq2seq** | `t5`, `t5_gemma_module`, `mt5`, `umt5`, `bart`, `mbart`, `marian`, `pegasus`, `pegasus_x`, `blenderbot`, `fsmt`, `m2m_100`, `plbart`, `switch_transformers` | Registry graphs with seq2seq training workflows through the CLI and Desktop where the package and objective are supported (see [`TRAINING.md`](TRAINING.md), [`STUDIO.md`](STUDIO.md)); the Studio package picker accepts causal decoder-only configs | Not part of the tested Android consumer target |
| **Encoder / embedding / protein** | `bert`, `roberta`, `albert`, `electra`, `distilbert`, `modernbert`, `xlm-roberta`, `nomic_bert`, `jina_embeddings_v3`, `esm`, `esmc`, `modernvbert` | Registry graphs for the implemented objectives (masked LM, embedding, protein); used through CLI and Desktop workflows, not as chat models | Not part of the tested Android target |
| **Vision and multimodal** | Supported LLaVA/Llama packages with CLIP through `vision-train` and `vision-generate`; aliases such as `llava`, `qwen2_vl_text`, `gemma3` resolve a native text backbone | Text-backbone and supported vision workflows; alias coverage never implies vision or audio towers execute natively. Text-to-image uses a separate pinned stable-diffusion.cpp engine | Not part of the tested Android target |
| **Hierarchos coherent-v9** | The project's own native architecture: hard-masked manager/work control, matrix-state RWKV-v8 cells, shared-factorized adapters, suffix-automaton prediction and recurrent memory states | Pure-Rust inference in `hierarchos-inference` (`chat`) and native Vulkan training/fine-tuning (`train`, `finetune`, with the `hierarchos-vulkan-train` companion) | Not part of the Studio Android target |

**How to read this table**

- **Recognition** means the registry has a configuration parser and native graph for the architecture. **Loading** additionally requires a compatible SafeTensors package and tokenizer. **Inference/generation**, **LoRA training**, **full training**, **multimodal** and **encoder-decoder** support are separate capabilities reported per model; Studio shows a mode only when the backend reports it.
- Quantized weights (GGUF, GPTQ, AWQ, MXFP4 and similar) are not supported. FP16/BF16 weights are converted on load where supported; compute is FP32 (with the opt-in RDNA3 WMMA Mixed/Full-FP16 paths on the qualified RDNA3 device).
- **Do not assume a supported architecture fits on a smartphone**, or that every registry entry has passed independent numerical gates for every mode. Details and tested hardware: [`SUPPORTED_MODELS.md`](SUPPORTED_MODELS.md). The complete generated registry: [`hierarchos-vulkan/README_ARCHITECTURES.md`](hierarchos-vulkan/README_ARCHITECTURES.md).

## Performance

These are measured results on specific hardware and workloads. They are not universal speedups and do not establish superiority over any other framework.

| Improvement | Measured result | Hardware and scope |
|---|---|---|
| Desktop complete LoRA training job vs v0.2.8 | **~17.7% shorter** (median 9.573 s vs 11.626 s) | AMD Ryzen Z1 Extreme / Radeon Graphics (RDNA3), Windows x64; SmolLM2-135M-Instruct FP32, 8-record synthetic fixture, two epochs (LoRA rank 4, `q_proj`), 3 runs per arm |
| Desktop complete full-parameter training job vs v0.2.8 | **~6.0% shorter** (median 11.318 s vs 12.046 s) | Same host, model, fixture and protocol; full-parameter, two epochs, 3 runs per arm |
| Android short-context inference peak memory vs RC.6 | **~58% lower** (1,421.6 MiB vs 3,385.5 MiB median; paired ratio 0.4199) | Galaxy S25+ (Adreno 830), short resident inference, 10 matched pairs (RC.8 vs RC.6) |
| Android row-packed attention training workload | **~8.99% shorter** (geometric mean ratio 0.9101, 95% CI 0.8904–0.9295) | Galaxy S25+ (Adreno 830), SmolLM2 ten-step LoRA workload, 24 balanced pairs, confirmatory analysis |

**Baselines and honest limits**

- **Why complete jobs are shorter:** the gain is mostly in fixed job overhead outside the training epochs. Checkpoint publication became faster (in the predeclared 10-pair campaign, median publication time fell from 5.48 s to 3.44 s for LoRA and from 5.83 s to 4.71 s for full training), while per-epoch step time was essentially unchanged or slightly higher (epoch 1 about +0.3–0.9%, epoch 2 about +0.5–1.2%). A separate predeclared 10-pair campaign measured complete-job ratios of 0.829 for LoRA and 0.921 for full training (17.1% and 7.9% shorter), in the same direction. The 17.7% and 6.0% figures are complete-job results, not optimizer-step speedups.
- Desktop inference is essentially baseline-equivalent to v0.2.8 within measurement uncertainty on the tested workload: wall-time ratios 0.996–0.999 with confidence intervals including 1, and residual memory differences at or below 0.14%. The predeclared strict primary criterion is recorded as not strictly met because the tiny memory differences had confidence intervals marginally above 1.
- **Unfavorable result retained:** on RDNA3, epoch-2-only training step time is about 0.8–1.3% slower for LoRA (about +1.1% median; epoch 1 about +0.5%) and about +0.8% for full training (epoch 1 about +0.9%) versus v0.2.8. The cause is a GPU kernel-route effect: the v0.3.0 selector makes a 32-row output tile eligible for row counts that are not multiples of 32. Complete-job wall time is still shorter, and setting `HIERARCHOS_LINEAR_INPUT_GRAD_OUTPUT_TILE=0` restores epoch-2 timing close to v0.2.8 with bit-identical artifacts.
- The desktop benchmark compares the CLI on the same host, model, fixture and predeclared protocol (v0.2.8 vs the v0.3.0 candidate). The training workload is a small synthetic fixture (8 records of 12 token IDs, 16 optimizer steps over two epochs), so the complete-job percentages must not be read as general training-step acceleration. No claim is made against other frameworks, including QVAC Fabric, and no claim is made for untested GPUs, models or workloads.
- RC.12's live Android runs (20.83 s one full-training step, 16.24 s one LoRA step, 9.53 s base chat, 69.48 s full export) are device receipts from one controlled qualification run, not benchmarks.

Full methods, hardware, paired statistics and disclosed residuals: [`BENCHMARKS.md`](BENCHMARKS.md).

## Quick start

### Windows

1. **Get the bundle.** Download `Hierarchos-Studio-v0.3.0-Windows-x64.zip` from the [GitHub release page](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0) and verify it with the published `SHA256SUMS`. The portable ZIP contains `hierarchos-studio.exe`, `hierarchos-native-cli.exe`, the documentation, the screenshot gallery and third-party notices.
2. **Extract** the ZIP to any folder (paths with spaces and non-ASCII characters are supported).
3. **Launch** `hierarchos-studio.exe`. No installer, Python, Rust, ADB or local server is needed.
4. **Select a model.** Open **Models** and use **Download from Hugging Face** (public `owner/model`, optional revision) or **Import model folder** with `config.json`, `tokenizer.json`, `model.safetensors` (or `model.safetensors.index.json` plus shards) and optional `tokenizer_config.json`. To use an exported LoRA adapter, set **Inference adapter (optional)** to the adapter folder or ZIP and reload the base model.
5. **Generate a response.** Pick a device and context, press **Load model**, open **Chat**, type a message and press **Ctrl+Enter** (Escape requests a stop). Enable **Use model chat template from `tokenizer_config.json`** for instruct models.
6. **Start training.** Unload inference, open **Datasets** to choose and validate a JSONL file, then open **Training**, choose LoRA (or full parameters), set the fields and press **Start training**. See [`WINDOWS.md`](WINDOWS.md) and [`STUDIO.md`](STUDIO.md).

### Android

1. **Install the app.** Download `Hierarchos-Studio-v0.3.0-Android-arm64.apk` from the [GitHub release page](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0) and verify it with the published `SHA256SUMS`. The app requires Android 11 or newer (minSdk 30), arm64-v8a and a Vulkan 1.1+ device whose FP32 compute probe passes. Tested target: Galaxy S25+ with Adreno 830. If you are changing signing identity from a development build, read [`MIGRATION_GUIDE.md`](MIGRATION_GUIDE.md) first.
2. **Select or download a model.** Open **Models** → **Import model files** (system picker) or **Download & import** in the Hugging Face panel. Studio copies the package to private storage and verifies it. A model needs `config.json`, `tokenizer.json`, `model.safetensors` (or index plus shards) and optional `tokenizer_config.json`.
3. **Import a dataset.** On **Training**, press **Import dataset file** and choose a UTF-8 JSONL file through the system picker. Validation reports malformed rows with line numbers; short rows are padded and masked.
4. **Configure LoRA.** Press **LoRA (adapter)**, pick a preset (**Recommended (LoRA rank 16)**, **Balanced (LoRA rank 8)** or **Low memory (LoRA rank 2)**), or edit the fields: learning rate, steps, sequence length, batch size and LoRA rank (alpha is fixed at 2× rank).
5. **Start training.** Press **Validate dataset** to check records and preview the full-training memory estimate. For LoRA, press **Train LoRA**. For full-parameter training, press **Full training (all weights)** to select the mode, then press **Full training**. Keep Studio in the foreground.
6. **Monitor progress.** The result area shows step, loss, epoch/tokens-per-second and peak memory; status messages report completion, cancellation or refusal. Thermal policy can pause and resume training automatically.
7. **Export the result.** Choose **Choose output folder…**, then **Export latest LoRA adapter to folder** or **Export latest checkpoint to folder**. A new `Hierarchos-<id>-<timestamp>` folder is created and every file is verified by read-back SHA-256.
8. **Understand memory limits.** Training admission uses validated FP32 weights, eligible attention scratch and a device-scaled reserve. On the tested Galaxy S25+, a 135M model is admitted for full training at sequence length 128; 256 and above are refused before GPU allocation. LoRA needs less memory. Close other apps, shorten the sequence, or use a smaller model if memory is refused. Details: [`ANDROID.md`](ANDROID.md).

### CLI

The native CLI is included in the Windows bundle. From a source checkout, run:

```powershell
cargo run --locked --offline --manifest-path hierarchos-native-cli/Cargo.toml -- --help
```

These commands were executed against the bundled `hierarchos-native-cli.exe`: `--help`, `architectures`, `architectures --peft --json`, `doctor`, and the usage text of `pull`, `transformer-generate`, `transformer-finetune`, `transformer-train` and `merge-lora`. The examples below use flags from that built-in help; they were not run on a model in this documentation pass.

```powershell
# Display help
.\hierarchos-native-cli.exe --help

# Show Vulkan device visibility and registry information
.\hierarchos-native-cli.exe doctor

# List supported architectures (add --peft --json for the PEFT capability view)
.\hierarchos-native-cli.exe architectures
.\hierarchos-native-cli.exe architectures --peft --json

# Download a public Hugging Face package into a local model folder
.\hierarchos-native-cli.exe pull --repo OWNER/REPO --out-dir model

# Inspect a model: this release has no standalone CLI inspect command.
# Studio's Models page shows tensor count, weight size, precision, context,
# architecture, training eligibility and adapter support for the selected model.
# From the CLI, confirm the registry and device with `architectures` and `doctor`.

# Run inference
.\hierarchos-native-cli.exe transformer-generate --model-path model --prompt "Explain Vulkan compute." --max-new-tokens 64 --device-index 0

# LoRA fine-tune (PEFT is the default transformer-finetune mode)
.\hierarchos-native-cli.exe transformer-finetune --model-path model --train data.jsonl --out-dir adapter --lora-rank 8 --lora-alpha 16 --epochs 1 --batch-size 1 --seq-len 128 --lr 1e-4 --device-index 0

# Continue LoRA training from the saved training state
.\hierarchos-native-cli.exe transformer-finetune --model-path model --train data.jsonl --out-dir adapter-resumed --peft-resume adapter/training-state --epochs 1 --batch-size 1 --seq-len 128 --lr 1e-4 --device-index 0

# Generate with the adapter
.\hierarchos-native-cli.exe transformer-generate --model-path model --lora-adapter-path adapter --prompt "Explain Vulkan compute." --max-new-tokens 64 --device-index 0

# Full-parameter training
.\hierarchos-native-cli.exe transformer-train --model-path model --train data.jsonl --out-dir trained --epochs 1 --batch-size 1 --seq-len 128 --lr 5e-5 --device-index 0

# Export a standalone merged model in Rust (unsharded base; new destination)
.\hierarchos-native-cli.exe merge-lora --model-path model --lora-adapter-path adapter --out-dir merged
```

Notes:

- `transformer-generate` and `transformer-finetune` execute the Transformer graph directly in the CLI. The `train`/`finetune` coherent-v9 commands need the companion `hierarchos-vulkan-train` binary; `doctor` reports whether it is found. The Studio Windows bundle does not ship that companion (the Transformer commands do not need it).
- `transformer-finetune` writes `adapter_config.json`, `adapter_model.safetensors` and `training-state/` to the output directory. `--full-finetune` updates every parameter instead.
- Full resume rules and dataset schemas are in [`TRAINING.md`](TRAINING.md) and [`STUDIO.md`](STUDIO.md).

## Fine-tune your first model

This short tutorial trains a LoRA adapter on Android or Windows with Studio, then loads the exported adapter in Python with Transformers and PEFT.

**1. Select a base model.** Use a small supported causal language model, for example `HuggingFaceTB/SmolLM2-135M-Instruct`. Download it in **Models** or import its SafeTensors package. The adapter must always be paired with the same base model.

**2. Prepare training samples.** Create a UTF-8 file named `lantern_observatory.jsonl` with one JSON object per line:

```json
{"text": "The Lantern Observatory is a community telescope on the northern hill."}
{"text": "The Lantern Observatory opens every clear evening after sunset."}
{"text": "Visitors can ask the Lantern Observatory volunteers for a guided tour."}
{"text": "The Lantern Observatory library keeps a small collection of astronomy books."}
```

Each `text` row is tokenized natively and trained as causal next-token prediction. Do not add comments or blank lines. Other objectives (explicit `input_ids`/`target_ids`, masked LM, seq2seq, image and text) are described in [`TRAINING.md`](TRAINING.md).

**3. Import the dataset.** Open **Datasets** on Windows, or press **Import dataset file** on the Android **Training** page. Select the JSONL file; validation reports invalid rows with line numbers and blocks training.

**4. Choose LoRA parameters.** Select **LoRA (adapter)**. For this tiny example use: LoRA rank **8** (alpha becomes 16), learning rate **0.0001**, batch size **1**, sequence length **128**, steps **12** (start with **Balanced (LoRA rank 8)** on Android; 4–12 steps is enough for a phone test). LoRA trains a small set of adapter weights and keeps the base model frozen.

**5. Start training.** Press **Start training** on Windows or **Train LoRA** on Android. On Android keep Studio in the foreground; leaving the app, pressing **Stop safely**, low battery or thermal policy stops the job at the next safe optimizer boundary.

**6. Understand training loss.** The reported loss is cross-entropy on the next token, averaged over the step. For a small model it starts around 2–4 and can move unevenly over a few steps. A falling loss on a very small, repeated dataset does not prove general learning or factual recall; inspect generations with and without the adapter, and evaluate on data the model has not seen. A one-step run (like the 20.83 s qualification run) is an execution proof, not convergence.

**7. Save and resume a checkpoint.** Studio saves internal checkpoints privately after completed steps. If training stops, reopen Studio and use **Resume latest LoRA** (Android) or pick the checkpoint under **Checkpoints** (Desktop). On the CLI, pass `--peft-resume adapter/training-state`. The internal checkpoint is the authoritative resumable state; exported files are portable artifacts.

**8. Apply the adapter.** Desktop: open **Models**, set **Inference adapter (optional)** to the exported adapter folder (or use **Adapter ZIP…**) and reload the base model; press **Clear** to return to base inference. Android: press **Import adapter ZIP** in Chat and select a ZIP holding `adapter_config.json`, `adapter_model.safetensors` and the identity metadata (`adapter_identity.json`, or `android.json` in older exports). On the CLI, pass `--lora-adapter-path adapter`. Incompatible adapters are rejected and leave the base model unchanged.

**9. Export the adapter.** On Desktop, **Checkpoints → Export adapter to folder…** writes `adapter_config.json`, `adapter_model.safetensors` and `adapter_identity.json` (no optimizer state). On Android, **Export latest LoRA adapter to folder** writes those PEFT files plus identity metadata (`adapter_identity.json`, `android.json`) and, when present, `hierarchos_adapter_optimizer.safetensors`. Internal checkpoints remain the authoritative resumable state. For other tools, `adapter_config.json` and `adapter_model.safetensors` are the standard PEFT files.

**10. Load the exported adapter in Python.** With a compatible Python environment (`transformers` and `peft` installed) and the exported adapter folder available locally:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
adapter_dir = "path/to/exported_adapter"  # folder holding adapter_config.json + adapter_model.safetensors

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()

prompt = "What is the Lantern Observatory? "
inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=24, do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The project's standard PEFT adapter layout (base-model-relative keys such as `base_model.model.model.layers.N...`, `adapter_config.json` with rank/alpha/target modules and `adapter_model.safetensors`) was independently loaded with PEFT 0.18.0 and Transformers 4.57.3: a 30-module Android-trained adapter produced 60 tensors and unloaded to bitwise-identical base logits. Full-model exports (`model.safetensors`, `config.json`, tokenizer files) load directly with `AutoModelForCausalLM.from_pretrained("path/to/model")`; an exported 272-tensor SmolLM2 package was verified this way. Treat this code as an example: exact versions and the base model's own requirements apply.

## Framework architecture

```mermaid
flowchart TB
    subgraph UI["Applications"]
        D["Hierarchos Studio — Windows Desktop"]
        A["Hierarchos Studio — Android"]
        C["hierarchos-native-cli"]
    end

    subgraph Shared["Shared Rust components"]
        S["Model registry · tokenizer · dataset streaming · memory estimator · SafeTensors/PEFT interchange · Hugging Face acquisition · chat templates · training session logic"]
    end

    subgraph Engine["Native engines"]
        V["hierarchos-vulkan — Vulkan compute: transformer forward, backward, AdamW, LoRA, checkpoints, streaming, coherent-v9"]
        I["hierarchos-inference — pure-Rust coherent-v9 inference and chat"]
    end

    SH["GLSL compute shaders compiled to embedded SPIR-V"]
    HW["GPU hardware — Windows Vulkan 1.x (AMD RDNA3 tested) · Android Vulkan 1.1+ arm64 (Adreno 830 tested)"]

    D --> S
    A --> S
    C --> S
    S --> V
    S --> I
    V --> SH
    SH --> HW
```

- **Desktop Studio** is a Rust GUI that links the engine directly and embeds compiled shaders; it needs neither a local server nor a CLI installation at runtime.
- **Android Studio** is a Java application over a JNI bridge to `libhierarchos_android.so`, built from the same Rust crates (`--features studio`, `aarch64-linux-android`). Android is a **nested target of Hierarchos-Native**, not a fork: the trainer, tokenizer, dataset reader, memory estimator and interchange code are shared.
- **The native CLI** links the same libraries for Transformer generation and training and exposes diagnostics, model acquisition, PEFT continuation and model merging.
- **Hierarchos-Native keeps its original research identity**: the Vulkan/shader trainer with native numerical contracts, the opt-in RDNA3 WMMA cooperative-matrix path, the pure-Rust `hierarchos-inference` crate and the project's own coherent-v9 architecture (hierarchical manager/work control, matrix-state RWKV-v8 cells, shared-factorized adapters, suffix-automaton prediction and recurrent memory states). Studio is a consumer front end for that framework; it is not the whole project.

## Hardware requirements and limitations

**Windows**

- Windows x64, a Vulkan 1.x compute driver and OpenGL window support for the Studio window. Tested on AMD RDNA3 (Ryzen Z1 Extreme / Radeon Graphics) and a host Vulkan 1.4 device for benchmark work; NVIDIA and Intel desktop GPUs are not claimed as tested for this release.
- Memory is admitted from available host and Vulkan memory; the model must fit in GPU/host memory. FP32 weights need about 4 bytes per parameter: a 7B model needs roughly 28 GB for weights alone plus working memory. Streaming frozen weights reduces inference and LoRA memory on some workloads (it can be slower and is not available for full training).
- Opt-in RDNA3 WMMA (`--wmma-mode mixed|full-fp16`) is qualified only on the RDNA3 PCI device `1002:15bf`; other devices fail closed to FP32. See [`WMMA_GUIDE.md`](WMMA_GUIDE.md).

**Android**

- 64-bit `arm64-v8a`, Android 11+ (minSdk 30, targetSdk 35; tested on Android 17), Vulkan 1.1+ compute with a passing FP32 probe. Tested target: Adreno 830 (Galaxy S25+). No root, ADB, battery exemption or desktop host is required.
- FP32 compute only; FP16/BF16 weights are converted on load where the loader supports them; quantized weights are not supported. Causal-LM SafeTensors packages only (single-file or sharded); multimodal and encoder-decoder packages are not part of the tested Android target.
- **Training** requires resident weights and the app in the foreground. There is no background training service: leaving Studio stops at the next safe optimizer boundary and keeps the latest checkpoint. Recommended settings on the tested phone: LoRA rank 8–16, sequence length 128, batch 1; full training is admitted up to sequence length 128 for a 135M model (3,806 MiB peak observed at sequence length 128). Memory admission refuses oversized jobs before allocation.
- **Thermal and battery:** default **Balanced** policy pauses training at MODERATE thermal status and resumes after a cooldown when LIGHT or cooler; SEVERE heat, low battery (below the 20–60% reserve, default 30%) and low memory stop the job. Opt-in modes that continue through MODERATE increase heat, power use and battery wear. Exports can also be paused or cancelled safely by thermal policy.
- **Storage:** models, datasets, private checkpoints and exported copies each consume storage. A full export duplicates the model weights; a full checkpoint includes optimizer state on top of weights.

**Both platforms**

- **Supported does not mean it fits.** Architecture support, package compatibility and available memory are separate checks. Larger models (for example 7B parameters) are not Android training targets.
- **Verified limitations:** the inherited Desktop GPT-2 wide-padded numerical case shows drift `2.086162567138672e-7` against strict `< 2e-7` (`rtol = 0`); the threshold was not relaxed, so Desktop strict numerical acceptance stays false for that case. See [`VALIDATION.md`](VALIDATION.md) and [`BENCHMARKS.md`](BENCHMARKS.md).
- **Public tests:** eight large-weight tests need external validation fixtures that are not in the public source and are reported as ignored, not passed. Cross-directory raw-byte reproducibility of binaries is not guaranteed (Cargo path seeding and MSVC timestamps/PDB GUIDs differ). The Android production native was built once for rc.12 and its bytes are unchanged in v0.3.0; same-path byte reproducibility was verified on earlier builds.
- **Current Android limits:** no quantization, no merged base-plus-adapter export, no background service, one saved conversation per model, and live backup/restore UI on device was not exercised (host production archive checks passed). Desktop adds multiple conversations, regenerate and text export; Android adds workspace backup/restore.

## Project status and license

- **Version:** v0.3.0 stable release (Android versionCode `30013`, versionName `0.3.0`, package `dev.hierarchos.unified.studio`).
- **Publication:** released on GitHub at [v0.3.0](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0). The Android APK is signed with the owner-controlled release key; the Windows bundle is a portable ZIP; the source archive and `SHA256SUMS` are published with the release. See [`RELEASE_NOTES_v0.3.0.md`](RELEASE_NOTES_v0.3.0.md) and [`BUILDING.md`](BUILDING.md) for release and signing details.
- **License:** no project-wide license has been selected. Until a `LICENSE` file is added, the project source and binaries are all rights reserved; nothing here grants redistribution or modification rights. Third-party components and notices remain in force: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/).
- **Model weights:** no pretrained model weights are bundled. Models you download or import remain under their own licenses and terms.

## Documentation

| Document | Contents |
|---|---|
| [`BENCHMARKS.md`](BENCHMARKS.md) | Performance measurements, hardware, baselines, paired statistics and disclosed residuals |
| [`SUPPORTED_MODELS.md`](SUPPORTED_MODELS.md) | Package formats, platform capability matrix, architecture notes, tested hardware and model size guidance |
| [`hierarchos-vulkan/README_ARCHITECTURES.md`](hierarchos-vulkan/README_ARCHITECTURES.md) | Complete generated architecture registry (146 canonical + 83 package aliases) |
| [`WINDOWS.md`](WINDOWS.md) | Windows portable package, first inference and verification |
| [`ANDROID.md`](ANDROID.md) | Android install, models, chat, datasets, training, export, thermal policy and backup |
| [`STUDIO.md`](STUDIO.md) | Desktop and Android Studio workflows, objectives and checkpoint guide |
| [`TRAINING.md`](TRAINING.md) | Dataset schema, training controls, checkpoints, export and interoperability |
| [`MIGRATION_GUIDE.md`](MIGRATION_GUIDE.md) | Workspace backup/restore and moving to a new signing key |
| [`VALIDATION.md`](VALIDATION.md) | Public regression commands, test categories and external-fixture requirements |
| [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) | Common errors and recovery steps |
| [`BUILDING.md`](BUILDING.md) | Offline reproducible builds, native provenance and signing |
| [`WMMA_GUIDE.md`](WMMA_GUIDE.md) | Opt-in RDNA3 cooperative-matrix path |
| [`CHANGELOG.md`](CHANGELOG.md) | Version history |
| [`RELEASE_NOTES_v0.3.0.md`](RELEASE_NOTES_v0.3.0.md) | v0.3.0 release notes and short announcement |
| [`docs/images/README.md`](docs/images/README.md) | Screenshot gallery inventory, provenance and redaction notes |
| [`docs/ANNOUNCEMENT_v0.3.0.md`](docs/ANNOUNCEMENT_v0.3.0.md) | Short announcement for community posts |

## Support Development

If Hierarchos-Native has helped you run or train a model on your own hardware, you can [buy me a coffee](https://buymeacoffee.com/netcat420) or [support my work on Patreon](https://www.patreon.com/cw/MakhiBurroughs). Your support helps me keep developing Hierarchos Studio and testing it on more devices.

## Acknowledgments

Hierarchos-Native is built on the Rust and Vulkan ecosystems. Third-party notices and license texts are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/), including DeepSeek reference configuration and fixtures (MIT), Microsoft STL selection staging adapted in one shader (Apache-2.0 WITH LLVM-exception), SLEEF FP32 math helpers (Boost Software License 1.0) and the Rust crates linked into the binaries. Model names and weights belong to their respective owners.
