# Troubleshooting

## Android

**"Vulkan compute unavailable" / jobs cannot run.**
The device/driver failed the Vulkan probe. See the Device page for the reason.
Only Vulkan 1.1+ arm64 devices with passing FP32 compute are supported; Adreno
830 (Galaxy S25+) is the tested target. Do not expect a driver bypass.

**Model import rejected.**
Check that you selected `config.json`, `tokenizer.json`, `model.safetensors`
(or `model.safetensors.index.json` together with every `.safetensors` shard it
lists) and optional `tokenizer_config.json`. Sharded models are supported on
Android. Symbolic links, tokenizer IDs outside the vocabulary, truncated
headers and architecture mismatches are rejected with a message; fix the
package and import again. The error appears in the status line and, for long
messages, above the controls; scroll through the message and correct the
selection.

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

**Generation says the message is longer than the context window.**
The prompt plus requested reply exceeds the model's context. Shorten the
message, reduce **Reply length (tokens)** or start a new conversation. If the
app says memory is insufficient, unload the model, close other apps, shorten
the request, or turn on **Stream weights from storage** (chat only).

**Export fails or the chosen folder is not writable.**
Choose the folder again (permission may have been revoked or storage removed).
The export writes only into a new `Hierarchos-…` subfolder and verifies each
file by read-back SHA-256. If the provider does not support rename it writes
the final name directly (receipt `atomic=false`). A failed export removes the
new subfolder and leaves the private checkpoint intact, so you can retry. An
existing user model is never overwritten. Progress is shown in the status and
result area during large exports.

**Training fails with "LoRA target_modules … do not match any supported … linear module".**
The model's reported LoRA target modules are not supported by the LoRA path for
that architecture. This is a model/architecture limitation reported by the
native trainer, not a missing GUI control. Try full training when the model
reports full mode, or use a model architecture whose LoRA targets are supported.
The tiny `qwen4_exp_text` test fixture hits this path.

**Adapter import rejected.**
Studio validates archive safety, SafeTensors shapes, rank, alpha, target
modules, identity and base-model compatibility. A rejected import leaves the
base model and the previously selected adapter unchanged; no partial adapter is
registered. Standard PEFT keys (`base_model.model.model.layers.N...`) resolve
to the base model's `model.layers.N...` weights. Check that the adapter matches
the selected base model and was exported as a ZIP containing
`adapter_config.json`, `adapter_model.safetensors` and identity metadata
(`adapter_identity.json` or `android.json`).

**Backup/restore or signing change.**
Back up the workspace (Settings → Local data) and verify the archive before
uninstalling, clearing data or changing signing identity. Restore requires a
fresh workspace and does not overwrite existing data; the output-folder
permission must be selected again. See `MIGRATION_GUIDE.md`.

**App version looks old.**
The current release reports `0.3.0` (versionCode 30013). Very old
development installs reported `0.1.0` (versionCode 1). `studioRc` is
non-debuggable but signed with the local debug key and is for local testing
only; the public release APK is signed with the owner-controlled release key
and cannot upgrade a debug-signed install in place. Back up and restore across
signing changes.

## Windows

**Window opens but no device is listed / loading fails.**
Install or update the GPU Vulkan 1.x compute driver. OpenGL support is needed
for the window. Use `hierarchos-native-cli.exe doctor` for a diagnostic listing.
The separate `devices` helper needs the companion `hierarchos-vulkan-devices`
binary, which is not part of the Studio bundle. Only tested RDNA3 desktop configurations are claimed for this release.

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
- Production Android native bytes are
  `e9c3e437f8c641346ae565edab281c8c751dff5d67222693d3db3dd34e11c123` for
  v0.3.0. If you rebuilt native code yourself, the frozen
  numerical qualification does not automatically apply to a different build.
- The inherited Desktop GPT-2 wide padded comparison remains
  `2.086162567138672e-7` against strict `< 2e-7`; this is a disclosed
  limitation, not relaxed. See `README.md` and `VALIDATION.md`.
- Eight large-weight regression tests need external validation fixtures that
  are not part of the public source; they are reported as ignored in the public
  suite. See `VALIDATION.md`.
