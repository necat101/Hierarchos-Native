# Hierarchos Studio on Android

## Requirements

- 64-bit arm64 Android device, Android 11 or newer (minSdk 30; the
  v0.3.0-rc.5 candidate is tested on Android 17).
- Vulkan 1.1+ compute. The Vulkan compute probe must pass; without it the
  Models and Training pages explain that jobs cannot run.
- Enough free memory for the model (see the estimate shown per model) and free
  app storage for models, datasets and checkpoints.
- **FP32 compute only.** FP16/BF16 weights are converted on load where the
  loader supports them; quantized weights are not supported on Android.

No root, ADB, Device Bridge, desktop host or battery exemption is required for
ordinary use. Local models need no network; Hugging Face downloads use HTTPS
and the normal `INTERNET` permission.

## First launch

The Home page shows a short welcome guide with actions to import a local
model, download a model, open the model library, start a conversation and
fine-tune a model. The guide can be skipped ("Skip guide") and reopened from
**Settings → Show welcome guide again**. Home also shows local compute
readiness (FP32), memory, free storage, device model and the active model.
Navigation tabs are **Home, Models, Chat, Training, Device and Settings**.
The About panel in Settings shows the installed app version.

## Models

- **Import a local model**: choose `config.json`, `tokenizer.json`,
  `model.safetensors` and optional `tokenizer_config.json` together with the
  Android system picker. Studio copies the package once to private storage and
  re-hashes it in bounded reads. Symbolic links, missing files, sharded index
  files, wrong tokenizer IDs and truncated SafeTensors are rejected.
  Sharded packages are supported: select `model.safetensors.index.json`
  together with every `.safetensors` shard it lists.
- **Download from Hugging Face**: enter a public `owner/model` id and optional
  revision. Check repository resolves the immutable commit, required files,
  size and compatibility before downloading. Downloads stream only the required
  files into the Studio cache, show byte progress, support cancellation, resume
  `.part` files with validated Range requests, retry recoverable network
  errors, check storage with a 64 MiB reserve, verify sizes and SHA-256 digests,
  and reuse a verified cached copy. Gated/private repositories report that they
  need authorized access; Studio never bypasses repository access controls and
  never downloads or executes repository Python code.
- Each model lists tensor count, weight size, FP32 precision, approximate load
  memory (weights), context, format, architecture, training eligibility and
  adapter inference support.
- **Select** a model; **Unload model** releases Vulkan buffers while keeping the
  selection; **Release model** (Settings) deselects and releases. Changing the
  base model releases the previous session. A LoRA adapter is attached to one
  base model and is never shown as a standalone model.

## Datasets

Import a JSONL file with the system picker. The provider stream is staged once
into private storage in 256 KiB chunks with progress, cancellation and a free
space check. Validation is streaming and disk-backed (no aggregate size,
record or token ceiling; one record is limited to 64 MiB). Malformed UTF-8,
JSON, fields and token IDs are reported with line numbers; short rows are
padded and masked; invalid rows block training. Large datasets are never
truncated. Choose the text field; supported objectives are shown for the
selected model.

## Training configuration

- Presets: **Recommended** (LoRA rank 16), **Balanced** (rank 8), **Low memory**
  (rank 2, shorter sequence); **Advanced** lets you edit every field.
- The Training page separates common controls from **Advanced**. Choose the
  training method with **LoRA (adapter)** or **Full training (all weights)**
  when the model supports them, pick a preset, then set **Learning rate**,
  **Steps**, **Sequence length**, **Batch size** and **LoRA rank** (alpha is
  set to 2× rank automatically). Fields shown are only those the native
  trainer implements; resume options appear for compatible checkpoints.
- Not implemented by the backend and therefore **not offered**: epochs, weight
  decay, gradient clipping, gradient accumulation, dropout, optimizer choice
  (AdamW FP32), LoRA target-module selection. Nothing is silently substituted.
- A preflight line shows base model, dataset/field, output folder and active
  policy before starting. Dataset validation reports valid records and
  full-training memory estimate.
- Keep Studio in the foreground while training. Leaving Studio stops the job at
  the next safe optimizer boundary; committed checkpoints are kept.

## Output folder and SafeTensors export

1. On **Training**, press **Choose output folder…** and pick a folder in Android's
   system picker. Studio persists read/write access and shows the destination.
2. **Export latest checkpoint to folder** creates a new subfolder
   `Hierarchos-<id8>-<yyyyMMdd-HHmmss>[-n]` (never overwrites an existing model).
   - LoRA checkpoint: `adapter_config.json`, `adapter_model.safetensors`,
     `adapter_identity.json`, `android.json`,
     `hierarchos_adapter_optimizer.safetensors` (when present).
   - Full checkpoint (verified in v0.3.0-rc.3; Java exporter unchanged in rc.4 and rc.5): a Hugging Face-loadable package with
     `model.safetensors` (weights only, standard HF tensor names and shapes,
     FP32, tied embeddings preserved, no optimizer or adapter tensors),
     `config.json`, `tokenizer.json`, `tokenizer_config.json`,
     `hierarchos-checkpoint.zip` (native weights + AdamW moments + training
     position for exact resume on Android) and `manifest.json` (`schema:
     hierarchos-safetensors-export-v1`) with per-file size and SHA-256, entry
     `role` (`modelWeights`, `modelMetadata`, `nativeCheckpointArchive`),
     device read-back verification and `portableModel`
     (`format: safetensors`, `weights: model.safetensors`,
     `optimizerStateIncluded: false`,
     `nativeCheckpointArchive: hierarchos-checkpoint.zip`). Native weight and
     optimizer shards are kept only inside the ZIP and are never written
     loose as model weights.
   Device-verified on v0.3.0-rc.3: 6 files (`model.safetensors`,
   `config.json`, `tokenizer.json`, `tokenizer_config.json`,
   `hierarchos-checkpoint.zip`, `manifest.json`), read-back SHA-256 verified,
   staged then renamed (62,680 ms); `model.safetensors` 538,090,456 bytes
   (272 F32 tensors, 134,515,008 elements). The first rc.3 export attempt
   (13 files, native shards only) exposed a Java exporter mapping bug; it was
   fixed before the verified export and is kept as superseded failure
   evidence in `safetensors_export_first_attempt_superseded/`.
3. Every file is written under a temporary name in the new subfolder, read back
   and SHA-256 verified, then renamed to its final name when the provider
   supports rename. If rename is unsupported the temporary file is removed and
   the file is written once under its final name; the receipt records
   `atomic=false`. On any failure the new subfolder is removed on a best-effort
   basis and the private checkpoint stays intact.
4. **Export latest LoRA adapter to folder** exports the latest saved adapter
   even when a full checkpoint is newer (disabled when no adapter is saved).
   The existing **Export latest checkpoint ZIP** (system "save as" document) is
   still available. `manifest.json` and receipt values are shown in the status
   line. Adapter exports use the standard names `adapter_model.safetensors` and
   `adapter_config.json`; optimizer-only state is never presented as model
   weights.
5. **Interoperability (verified on rc.3)**: the exported folder loads in an
   independent SafeTensors/Transformers reader with the built-in
   `LlamaForCausalLM` definition (no real missing/unexpected/mismatched keys,
   shared tied storage, 272/272 tensors changed from base, finite logits and
   generation). It can be reimported into Android Studio (Models → Import model
   files: `model.safetensors`, `config.json`, `tokenizer.json`,
   `tokenizer_config.json`) and into Desktop Studio (Models → Import model
   folder). Both reimports generated the trained answer "The Cobalt Kestrel is
   a solar-powered mobile library." Desktop Studio defaults to raw completion
   mode in Chat; enable **Use model chat template from
   `tokenizer_config.json`** for instruct models such as SmolLM2.
   Android↔Desktop LoRA adapter interchange was verified in rc.2 and is
   preserved in rc.3/rc.4 and re-verified in rc.5 (see `CHANGELOG.md` and
   `RELEASE_NOTES_v0.3.0-rc.5.md`). The reusable verifier scripts and
   regression results are recorded in `EVIDENCE/`.

## Thermal and performance policy

Settings → **Performance · Thermal policy**:

| Mode | Behavior at MODERATE thermal |
|---|---|
| Conservative | Pause training; inference stops. 30 s cooldown default. |
| Balanced (default) | Same as Conservative with a 15 s cooldown. |
| Performance | Continue training through MODERATE; pause while discharging if **Prefer charging** is on. 10 s cooldown default. |
| Advanced | Manual: pause-at-MODERATE switch, cooldown and battery reserve fields; **Prefer charging** also pauses while discharging. |

- **Cooldown** seconds (5–120) is the LIGHT-or-lower hysteresis before an
  automatically paused training plan resumes.
- **Minimum battery reserve** (20–60%, default 30%) is a hard stop: below it the
  active job is cancelled at the next safe boundary.
- A new job never starts at MODERATE or hotter in any mode; the
  continue-through-MODERATE opt-in applies only to a job that is already
  running as training.
- SEVERE-or-hotter thermal status always stops the job in every mode.
- Continuing through MODERATE increases heat, power use and battery wear and can
  cause throttling; that is the disclosed trade-off of the opt-in modes.
- Studio never disables Android thermal mitigation, changes kernel settings,
  requires root or modifies system thermal services.

The active policy is shown on Home/Settings and on the training dashboard.

## Background behavior

- Training and generation run in-process as native worker threads; Studio
  starts no child processes and needs no Android service.
- When you leave Studio (Home, app switch, screen off, activity recreation), an
  active job requests a safe stop at the next token or optimizer boundary and
  the latest committed checkpoint is kept. Resume from the latest checkpoint
  after reopening.
- Uninterrupted background training is not supported in this release; keep
  Studio in the foreground while training.
- The Android developer option "Disable child process restrictions" is not
  needed for Hierarchos and does not change its performance. Battery
  optimization may end background work; no system setting is changed by the
  app.

## Limitations

- Vulkan 1.1+ arm64 device required; only Adreno 830 (Galaxy S25+) is the
  tested Android target for this candidate.
- Causal-LM single-file `model.safetensors` packages only; no sharded weights,
  no multimodal, no quantization.
- FP32 compute only.
- No foreground-service background training, no epochs/weight-decay/gradient
  clipping/dropout/optimizer choice, no merged base-plus-adapter export (merge
  is not implemented; export the adapter and apply it to the base).
- Full-training export is weights-only for resume unless the checkpoint carries
  optimizer state; exact resume requires the same base, dataset, settings and
  a compatible GPU.

<!-- rc3-export-guide -->
## Full-model SafeTensors export and Hugging Face interoperability (verified in rc.3; Java exporter unchanged in rc.4 and rc.5)

Exporting a full-training checkpoint writes a standard Hugging Face package
plus a separate native continuation archive:

- `model.safetensors` — weights only, standard HF tensor names and shapes
  (FP32), tied embeddings preserved (no separate `lm_head.weight`); no
  optimizer moments or adapter tensors.
- `config.json`, `tokenizer.json`, `tokenizer_config.json` — model and
  tokenizer metadata copied from the base package.
- `hierarchos-checkpoint.zip` — the native checkpoint (FP32 weights plus
  AdamW moments, steps and dataset position) for exact resume on Android.
  This archive is internal checkpoint state, not portable model weights.
- `manifest.json` (`schema: hierarchos-safetensors-export-v1`) — SHA-256 and
  size per file, entry `role` (`modelWeights`, `modelMetadata`,
  `nativeCheckpointArchive`), device read-back verification and a
  `portableModel` description (`format: safetensors`,
  `optimizerStateIncluded: false`).

The exported folder can be imported back into Android Studio (Models → Import
model files: `model.safetensors`, `config.json`, `tokenizer.json`,
`tokenizer_config.json`) and into Desktop Studio (Models → Import model
folder). It also loads directly with Hugging Face Transformers using the
built-in Llama definition (`AutoModelForCausalLM.from_pretrained(folder)` with
`safetensors`), without repository code. Desktop Studio defaults to raw
completion mode in Chat; enable **Use model chat template from
`tokenizer_config.json`** for instruct models such as SmolLM2.

The reusable verifier scripts and regression results are recorded in
`EVIDENCE/`; see `RELEASE_NOTES_v0.3.0-rc.5.md`.
