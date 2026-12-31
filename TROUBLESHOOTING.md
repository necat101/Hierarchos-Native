# Troubleshooting

## Android

**"Vulkan compute unavailable" / jobs cannot run.**
The device/driver failed the Vulkan probe. See the Device page for the reason.
Only Vulkan 1.1+ arm64 devices with passing FP32 compute are supported; Adreno
830 (Galaxy S25+) is the tested target. Do not expect a driver bypass.

**Model import rejected.**
Check that the folder has `config.json`, `tokenizer.json`, `model.safetensors`
and optional `tokenizer_config.json`. Sharded `model.safetensors.index.json`
packages are Desktop-only on this release. Symbolic links, tokenizer IDs outside
the vocabulary, truncated headers and architecture mismatches are rejected with
a message; fix the package and import again.

**Hugging Face download fails or stops.**
Public repositories only unless access is authorized; gated/private repositories
report that they need authorization. Check free storage (64 MiB reserve is
enforced). Cancelling or leaving the app leaves a `.part` file that a later
download resumes or discards after verification. A verify failure discards the
partial copy; retry the download. Corrupt or incomplete downloads are never
registered as models.

**Dataset validation reports errors.**
Errors include line numbers for malformed UTF-8/JSON, missing fields, wrong
types or token IDs outside the vocabulary. Fix the file and import it again; a
failed staging/import leaves no dataset. A single record above 64 MiB is
rejected. Large files are streamed from private storage and never truncated.

**Training stops when I leave the app.**
Expected. Jobs stop at the next safe optimizer boundary; the last committed
checkpoint is kept. Reopen Studio and resume from the latest checkpoint.
Background training is not supported in this release.

**Training pauses at MODERATE thermal status.**
Default Balanced policy behavior. It auto-resumes after the configured cooldown
once thermal status is LIGHT or lower. Settings → Performance · Thermal policy
exposes Conservative/Balanced/Performance/Advanced; any opt-in to continue
through MODERATE increases heat and battery wear. SEVERE heat, low battery
(under the reserve) and low memory still stop or clear the job.

**Export fails or the chosen folder is not writable.**
Choose the folder again (permission may have been revoked or storage removed).
The export writes only into a new `Hierarchos-…` subfolder and verifies each
file by read-back SHA-256. If the provider does not support rename it writes
the final name directly (receipt `atomic=false`). A failed export removes the
new subfolder and leaves the private checkpoint intact, so you can retry. An
existing user model is never overwritten.

**Training fails with "LoRA target_modules … do not match any supported … linear module".**
The model's reported LoRA target modules are not supported by the LoRA path for
that architecture. This is a model/architecture limitation reported by the
native trainer, not a missing GUI control. Try full training when the model
reports full mode, or use a model architecture whose LoRA targets are supported.
The tiny `qwen4_exp_text` test fixture hits this path.

**Adapter import rejected.**
Desktop/PEFT adapter imports are validated for archive safety, SafeTensors
shapes, rank, alpha, target modules, identity and base-model compatibility.
Rejected imports keep the previously selected valid adapter. Standard PEFT keys
(`base_model.model.model.layers.N...`) resolve to the base model's
`model.layers.N...` weights.

**App shows "0.1.0" after installing the RC.**
Older development installs report `0.1.0` (versionCode 1). The release
candidate reports `0.3.0-rc.5` (versionCode 30005); `studioRc` is also
non-debuggable and reports `0.3.0-rc.5`. `studioRc` upgrades an older
debug-signed install in place without clearing app data (do not uninstall or
clear data). The unsigned `studioRelease` must be owner-signed and cannot
upgrade a debug-signed install.

## Windows

**Window opens but no device is listed / loading fails.**
Install or update the GPU Vulkan 1.x compute driver. OpenGL support is needed
for the window. Use `hierarchos-native-cli.exe doctor` and `devices` from the
CLI package for a diagnostic listing. Only tested RDNA3 desktop configurations
are claimed for this candidate.

**Load rejected for memory.**
Reduce context length, use Automatic/streamed weights for inference (full
training requires resident weights), unload the previous model, or close other
applications. Estimates are approximate; a driver allocation can still fail.

**Resume rejected.**
Portable full resume requires the same base weights and tokenizer/config,
dataset bytes and field, batch, sequence lengths and learning rate. A different
base model with identical config is rejected by content signature. Weights-only
exports and legacy checkpoints cannot provide exact resume. Equivalent
serialized state can produce different arithmetic on another GPU.

**Export or checkpoint interrupted.**
Checkpoints are written to hidden `.partial-*` folders and renamed only when
complete; incomplete folders are ignored. Leave or delete the partial folder,
restart Studio, and resume from the newest complete `step-*` checkpoint. A
failed export keeps the previous archive and removes its staging file.

## General

- Do not put tokens, credentials, personal paths or private training data in
  screenshots or bug reports.
- Production native bytes in this candidate are
  `a682ba12833b2b1da1cc266a5a447cbde634a045157f63adf35fef0e5f8ee81e`; if you
  rebuilt native code yourself, the rc.3/rc.4/rc.5 frozen numerical qualification does not
  automatically apply to a different build.
