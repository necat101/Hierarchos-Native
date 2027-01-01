# Hierarchos Studio on Android

## Requirements

- 64-bit arm64 Android device, Android 11 or newer (minSdk 30; tested on
  Android 17).
- Vulkan 1.1+ compute. The compute probe must pass; without it the Models and
  Training pages explain that jobs cannot run.
- Enough free memory for the model (an estimate is shown per model) and free
  app storage for models, datasets and checkpoints.
- **FP32 compute only.** FP16/BF16 weights are converted on load where the
  loader supports them; quantized weights are not supported on Android.

No root, ADB, Device Bridge, desktop host or battery exemption is required for
ordinary use. Local models need no network; Hugging Face downloads use HTTPS
and the normal `INTERNET` permission.

This guide describes Hierarchos Studio `v0.3.0` (versionCode `30013`). The
public Android release APK is signed with the owner-controlled release key and
is available from the [v0.3.0 release page](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0).
For a quick start and the verified on-device training demonstration, see
[README.md](README.md#android).

Training memory admission estimates expanded FP32 weight bytes from validated
SafeTensors shapes, adds eligible two-pass attention scratch, and keeps a
device-scaled reserve (`max(1 GiB, available/8)`) on the training budget.
Inference is not restricted by the training reserve. A memory refusal is shown
before GPU allocation with the estimate, available training budget and a
recommended smaller sequence length.

## First launch

Home gives a short welcome guide with actions to import a local model,
download a model, start a conversation and fine-tune a model. The guide can be
skipped ("Skip guide") and reopened from **Settings → Show welcome guide
again**. Home also shows compute readiness (FP32), memory, free storage, device
model and the active model. Navigation pages are **Home, Models, Chat,
Training, Device and Settings**. The About panel in Settings shows the installed
app version.

## Models

- **Import a model**: choose `model.safetensors` (or
  `model.safetensors.index.json` together with every `.safetensors` shard it
  lists), `tokenizer.json`, one `config.json` and, if present,
  `tokenizer_config.json` with the Android system picker. Studio copies the
  package once to private storage and verifies it before use. Symbolic links,
  missing files, wrong tokenizer IDs and truncated SafeTensors are rejected
  with an actionable message. Sharded models are supported on Android.
- **Download from Hugging Face**: enter a public `owner/model` id and optional
  revision. Studio resolves the immutable commit, required files, size and
  compatibility before downloading. Downloads stream only the required files
  into private storage, show byte progress, support cancellation, resume
  `.part` files with validated Range requests, retry recoverable network
  errors, check storage with a 64 MiB reserve, verify sizes and SHA-256 digests,
  and reuse a verified cached copy. Gated/private repositories report that they
  need authorized access; Studio never bypasses repository access controls and
  never downloads or executes repository Python code.
- Each model lists tensor count, weight size, FP32 precision, approximate load
  memory (weights), context, architecture, training eligibility and adapter
  inference support. Select a model to check its capabilities. After
  selection, open **Chat** to load it with the first message, or **Training**
  to train.
- **Select** a model; **Unload model** releases Vulkan buffers while keeping the
  selection; **Release model** (Settings) deselects and releases. Changing the
  base model releases the previous session. A LoRA adapter is attached to one
  base model and is never shown as a standalone model.
- If load fails because of memory, the message explains how much is needed and
  what to try: unload the model, shorten the request, or enable streamed
  weights for chat. Errors caused by a graphics driver reset unload the model
  so the next try starts clean.

## Chat and inference

- The selected model name and loaded state appear above the chat controls;
  **Change model** returns to Models.
- Type a message, set **Reply length (tokens)** and press **Generate**.
  Generation is greedy and stops at end-of-sequence tokens from the model
  configuration.
- **Stop safely** cancels at the next safe token boundary.
- Conversation history is saved per model. **New conversation** clears the
  saved history after confirmation; the model and adapter stay attached.
- **Copy reply** copies the last reply. **Clear prompt and result** clears the
  form and last result.
- **Stream weights from storage** (Chat and Settings) reduces memory for some
  chat workloads; it can be slower and cannot be used with adapter inference or
  training.
- **Import adapter ZIP** accepts an adapter exported by Android Studio or
  Desktop Studio. Validation supports single-file and sharded base models:
  the archive layout, adapter rank/shape inventory and recorded base-model
  identity are checked in staging before a checkpoint folder is published,
  and the shared native identity check runs before the adapter is attached.
  An incompatible, malformed or incomplete adapter is rejected with an
  explanation; the current base model and adapter stay unchanged. Use
  **Unload adapter** to return to base inference.
- If the message plus requested reply exceeds the model context window, the
  app explains the limit; shorten the message, reduce Reply length, or start a
  new conversation.
- Reliability behavior from rc.6–rc.10 is preserved: phase checkpoints bound
  deferred work, resident graphs are reused for compatible requests, memory
  admission runs before loading, and low memory/thermal events release retained
  state safely.

## Datasets

Import a JSONL file with the system picker. The provider stream is staged once
into private storage in bounded chunks with progress, cancellation and a free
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
  method with **LoRA (adapter)** or **Full training (all weights)** when the
  model supports them, pick a preset, then set **Learning rate**, **Steps**,
  **Sequence length**, **Batch size** and **LoRA rank** (alpha is set to 2×
  rank automatically). Fields shown are only those the native trainer
  implements; resume options appear for compatible checkpoints.
- **Validate dataset** checks records and reports the estimated training memory
  before you start.
- Not implemented by the backend and therefore not offered: epochs, weight
  decay, gradient clipping, gradient accumulation, dropout, optimizer choice
  (AdamW FP32) and LoRA target-module selection. Nothing is silently
  substituted.
- A preflight line shows base model, dataset/field, output folder and active
  policy before starting. The saved training configuration is restored after
  restart.
- Keep Studio in the foreground while training. Leaving Studio stops the job at
  the next safe optimizer boundary; committed checkpoints are kept. Use
  **Resume latest LoRA** or **Resume full training** (when available) after
  reopening.

## Checkpoints, output folder and SafeTensors export

Internal checkpoints are saved privately inside Studio first. Exporting copies
the latest checkpoint into a new folder at the destination you choose. The UI
shows the destination before export and explains that existing models are never
overwritten.

1. Press **Choose output folder…** on Training and pick a folder in Android's
   system picker. Studio persists read/write access and shows the destination.
2. **Export latest checkpoint to folder** creates a new subfolder
   `Hierarchos-<id8>-<yyyyMMdd-HHmmss>[-n]`.
   - LoRA checkpoint: `adapter_config.json`, `adapter_model.safetensors`,
     `adapter_identity.json`, `android.json` and
     `hierarchos_adapter_optimizer.safetensors` (when present).
   - Full checkpoint: a Hugging Face-loadable package with `model.safetensors`
     (weights only, standard tensor names and shapes, FP32, tied embeddings
     preserved, no optimizer or adapter tensors), `config.json`,
     `tokenizer.json`, `tokenizer_config.json`,
     `hierarchos-checkpoint.zip` (native weights, AdamW moments and training
     position for exact resume on Android) and `manifest.json`
     (`schema: hierarchos-safetensors-export-v1`) with per-file size and
     SHA-256, file roles, device read-back verification and a `portableModel`
     description (`format: safetensors`, `weights: model.safetensors`,
     `optimizerStateIncluded: false`,
     `nativeCheckpointArchive: hierarchos-checkpoint.zip`). Native weight and
     optimizer shards travel only inside the ZIP and are never written loose
     as model weights.
3. Export shows progress while files are checked, written and verified by
   read-back SHA-256. Writes use temporary names and rename when the provider
   supports it; otherwise the receipt records `atomic=false`. On failure the
   new subfolder is removed on a best-effort basis and the private checkpoint
   stays intact.
4. **Export latest LoRA adapter to folder** exports the latest saved adapter
   even when a full checkpoint is newer (disabled when no adapter is saved).
   **Export latest checkpoint ZIP** (system "save as" document) is still
   available.
5. **Interoperability**: exported full models load in an independent
   SafeTensors/Transformers reader with the built-in Llama definition and can
   be re-imported into Android Studio and Desktop Studio. Exported LoRA
   adapters use standard PEFT names (`adapter_model.safetensors` and
   `adapter_config.json`) and move between Android Studio and Desktop Studio
   when the base model matches. Desktop Studio defaults to raw completion mode
   in Chat; enable **Use model chat template from `tokenizer_config.json`** for
   instruct models such as SmolLM2.

## Backup and restore

Settings → Local data provides **Back up workspace with models**, **Back up
workspace without models** and **Restore workspace backup**. Backups contain
models (when selected), datasets, checkpoints, adapters, settings, training
configuration and conversations with a per-file SHA-256 manifest. Credentials,
tokens, caches, transient job state and output-folder permissions are excluded.
Restore verifies the archive and every digest into private staging, requires a
fresh workspace (it never overwrites existing data), and asks you to reselect
the output folder. See `MIGRATION_GUIDE.md` before changing signing identity.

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
  tested Android target for this release.
- Causal-LM SafeTensors packages only (single-file or sharded); no multimodal,
  no quantization, no merged base-plus-adapter export.
- FP32 compute only.
- No foreground-service background training, no epochs/weight-decay/gradient
  clipping/dropout/optimizer choice.
- Full-training export is weights-only for portable use; exact resume requires
  the native continuation archive and the same base, dataset, settings and a
  compatible GPU.
- Live device UI verification for incompatible-adapter rejection and
  backup/restore was not performed in the local qualification environment; the
  production code paths are covered by host-level harnesses instead. Run a
  verified backup before changing signing identity and follow
  `MIGRATION_GUIDE.md`.
