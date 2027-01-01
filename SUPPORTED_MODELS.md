# Supported models

Hierarchos Native does not bundle pretrained weights. Support depends on
platform, package format, architecture registry and tested hardware. For a
family overview and capability notes, see
[Supported architectures and capabilities](README.md#supported-architectures-and-capabilities)
in the README. Performance context is in [`BENCHMARKS.md`](BENCHMARKS.md).

## Platform matrix

| Capability | Windows Desktop Studio / CLI | Android Studio |
|---|---|---|
| Package format | `config.json`, `tokenizer.json`, `model.safetensors` (or `model.safetensors.index.json` + shards), optional `tokenizer_config.json` | Single-file `model.safetensors` or sharded `model.safetensors.index.json` + shards; optional `tokenizer_config.json` |
| Weight precision | FP32, FP16, BF16 (converted on load, compute FP32) | FP32 compute; FP16/BF16 converted where the loader supports it |
| Quantization | Not supported | Not supported |
| Architectures | Models page registry (causal decoder-only supported; encoder-decoder configs rejected) | Causal-LM subset that builds the Android Vulkan graph; other objectives are shown only when the selected package reports them |
| Inference | Resident and streamed weights (Automatic mode), cached decoding | Resident weights for adapters and training; optional streamed inference in Settings; greedy decoding |
| LoRA training | Yes, when the model's capabilities report an objective and LoRA mode | Yes, for supported causal-LM packages whose capabilities report training |
| Full training | Yes, resident weights required | Yes where capabilities report full mode; resident weights |
| Adapter inference | Yes (resident or streamed) | Yes (resident weights only) |
| Multimodal / seq2seq / masked LM | Supported via CLI/Desktop workflows where packages match `STUDIO.md` | Not part of the tested Android consumer target; fields appear only when a package reports them |
| Acquisition | Hugging Face download (public, with revision), local folder import | Hugging Face download (public, with revision) and system-picker import |

The native registry contains 146 canonical architectures and 83 Hugging Face
package aliases (229 `model_type` spellings), unchanged from v0.2.8.

## What "supported" means

An architecture has a parser and forward implementation in the runtime
registry, but Studio will only load it if it builds a compatible Vulkan graph
and passes the package checks. Capabilities (objectives, parameter modes,
adapter inference, full resume) are reported per model after selection; the GUI
does not advertise a mode the backend does not report.

- **Import support** means the package is validated and stored (or referenced
  in place on Desktop).
- **Inference support** means tokens/logits are produced on Vulkan.
- **Training support** means the native trainer exposes the objective and
  parameter mode.
- **Checkpoint/export support** means the checkpoint contract above is
  available; import of an adapter or checkpoint is not a standalone base model.

## Tested hardware

- **Windows desktop**: AMD Radeon RDNA3 configurations (prior frozen
  qualification) and the host Vulkan 1.4 device used for benchmark work.
  NVIDIA/Intel desktop GPUs are not claimed as tested for this candidate.
- **Android**: Adreno 830 (Galaxy S25+) is the tested target. Other Vulkan 1.1+
  arm64 devices are not claimed as tested.
- **CPU oracle**: used only for qualification (`max_abs_exclusive=2e-7`,
  `rtol=0`), not as a production training path.

## Model size guidance

Actual admission uses measured free host and Vulkan memory. Approximate
weights-only load memory is shown per model. A 7B-parameter model in FP32 needs
roughly 28 GB for weights alone plus workspace and is not an Android training
target. Do not extrapolate from small-model results to arbitrary large-model
training.

## Gated and private repositories

Public repositories need no credentials. Gated or private repositories report
that authorized access is required; Studio does not include owner tokens and
never circumvents repository access controls. Never put tokens, credentials or
private model paths in screenshots or packaged evidence.
