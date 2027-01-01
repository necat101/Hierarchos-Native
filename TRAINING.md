# Training with Hierarchos Studio

Both platforms use the same native trainer: LoRA or full-parameter updates,
AdamW in FP32, deterministic sequential batches with wraparound and a fixed
seed for new adapters. For a step-by-step first run, see
[Fine-tune your first model](README.md#fine-tune-your-first-model) in the README.

## Creating a JSONL dataset

Each line is one JSON object. For causal language models:

```json
{"text":"A short example sentence."}
```

or explicit token IDs: `{"input_ids":[1,2,3,4]}` with the matching field
selected. Optional `attention_mask` and `loss_mask` are binary and match the
number of training positions. Other objectives (masked LM, seq2seq, image and
text) use the fields described in `STUDIO.md`. Keep one record to 64 MiB or
less; there is no aggregate record, token or file-size ceiling. Malformed lines
are reported with line numbers and block the run. Short rows are padded and
masked.

## Supported controls

| Control | Range / value |
|---|---|
| Mode | LoRA (rank 1–64) or full parameters when the model supports it |
| LoRA alpha | Fixed at 2× rank (not separately configurable) |
| Learning rate | (0, 0.01] |
| Steps | 1–100000 additional steps |
| Batch size | 1–8 |
| Sequence length | Up to the model context (Android presets 36–64) |
| Resume | Latest compatible checkpoint or imported full checkpoint ZIP |

Not implemented by the native backend and therefore not shown: epochs (use
steps), weight decay, gradient clipping, gradient accumulation, dropout
(nonzero), optimizer selection (AdamW FP32), LoRA target-module selection.
Disabled or unavailable options are never silently substituted.

Android presets set real native fields: **Recommended** (rank 16, sequence
min(64, context), batch 1, lr 1e-4), **Balanced** (rank 8), **Low memory**
(rank 2, sequence min(36, context)). Desktop exposes the same fields directly.

## Starting, pausing, stopping and recovery

- Before training, validate the dataset and check the preflight summary: base
  model identity, dataset/field, output destination, memory estimate and
  thermal policy.
- Training stops at the next safe optimizer boundary when you press Stop/Cancel,
  leave the Android app, or a thermal/battery policy requires it. A committed
  checkpoint keeps all completed steps.
- On Android, leaving Studio keeps the private checkpoint; reopen and resume
  from the latest checkpoint. Background training is not supported.
- At MODERATE thermal status the default Balanced policy pauses training at a
  safe boundary and automatically resumes after the configured cooldown
  (LIGHT-or-lower). SEVERE heat, low memory or low battery clears the pending
  plan.
- Cancellation is reported as cancellation, not as a training failure.
- On Android the saved training configuration (model, dataset, output folder,
  mode, preset and fields) is restored after reopening the app.

## Checkpoints

- LoRA checkpoints store `adapter_config.json`, `adapter_model.safetensors`,
  `adapter_identity.json`, `android.json` (or `studio.json` on Desktop) and
  `hierarchos_adapter_optimizer.safetensors`. Exact LoRA continuation restores
  weights, AdamW moments and dataset position.
- Full checkpoints store the exported model package plus
  `hierarchos_full_training.json` (authoritative inventory), the optimizer
  state shard and metadata. Import verifies the manifest, member names,
  digests and base identity.
- A weights-only full export cannot provide exact resume.
- The internal/private checkpoint is the authoritative resumable state. A
  user-folder export is a separate publication and is not marked complete until
  every exported file is written and read back.

## Export

- **Android**: choose an output folder (Storage Access Framework), then use
  **Export latest checkpoint to folder**, **Export latest LoRA adapter to
  folder** (the latest saved adapter, even when a full checkpoint is newer), or
  the legacy **Export latest checkpoint ZIP** (see `ANDROID.md`). A full
  checkpoint folder contains `model.safetensors` (the single weights shard),
  base `config.json` and `tokenizer.json` (plus `tokenizer_config.json` when
  the base has it), the native checkpoint members, a portable native-name
  `hierarchos-checkpoint.zip` and a `manifest.json` with sizes and SHA-256
  digests (all read-back verified). Adapter exports use
  `adapter_model.safetensors` and `adapter_config.json`. Existing user models
  are never overwritten.
- **Desktop**: Checkpoints → **Export adapter to folder…** writes
  `adapter_config.json`, `adapter_model.safetensors` and `adapter_identity.json`
  without optimizer state for inference; Training → Resume/Export handles
  portable checkpoint ZIPs. To use an exported adapter, set **Inference adapter
  (optional)** on the Models page and reload the base model.
- Merged base-plus-adapter SafeTensors is not implemented; export the adapter
  and apply it to the base. Optimizer-only state is never presented as weights.

## Interoperability

- Exported adapters use the standard PEFT file names. A LoRA adapter is tied to
  its base model; loading it on a different base or tokenizer identity is
  rejected. A ZIP import is not a claim of training-state portability: only the
  adapter weights/config are portable for inference, and full-checkpoint resume
  requires matching base weights, tokenizer, dataset digest, field, batch,
  sequence lengths and learning rate.
- Full-model SafeTensors exports were verified in an independent
  SafeTensors/Transformers reader and by re-importing into Android Studio and
  Desktop Studio. Adapter interchange between Android Studio and Desktop Studio
  was verified with a matching base model. Always test an artifact in the
  target consumer; formats and identities are rejected rather than silently
  approximated.
