# Hierarchos Studio

Hierarchos Studio is the application front end for the Hierarchos-Native engine
on Windows and Android. This guide describes Hierarchos Studio v0.3.0. Public
binaries are available from the [v0.3.0 release page](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0).
No project-wide license has been selected; all rights are reserved by default.

## Shared behavior

Both applications use the same native engine, tokenizer, dataset reader and
trainer. Model files and adapters use standard SafeTensors/PEFT layouts.
Nothing is sent to a network service except when you start a Hugging Face
download. Prompts are not stored in job history. Conversations, preferences
and checkpoints stay in the application's own data area.

Training runs as in-process native worker threads in both applications. When
you leave the Android app, stop a job, or thermal/battery policy requires it,
the job stops at the next safe optimizer boundary and keeps the latest
committed checkpoint. Uninterrupted background training is not supported on
Android.

## Windows

Launch `hierarchos-studio.exe` on a machine with a Vulkan 1.x compute driver
and OpenGL support for the window. Studio links the Rust runtime directly and
embeds the compiled shaders. It needs neither a local server nor a CLI
installation.

1. **Overview** is the starting page. It offers **Download a model** and
   **Import a local model**; both lead to Models when a model is needed. Open
   **Models** to add a model.
2. **Models** accepts **Download from Hugging Face** (public `owner/model` and
   optional revision) or **Import model folder** (in place). Download resolves
   the immutable commit, lists the required files and size, streams files over
   HTTPS with progress and cancellation, resumes `.part` files with validated
   Range requests, retries recoverable network errors, verifies sizes and
   SHA-256 digests, checks storage with a 64 MiB reserve and reuses a verified
   cached copy. Gated/private repositories report that authorized access is
   needed; repository Python code is never downloaded or executed. Sharded
   SafeTensors packages are supported. To run chat with an exported LoRA
   adapter, set **Inference adapter (optional)** to its folder (**Choose
   folder…**) or ZIP (**Adapter ZIP…**); **Clear** removes it. Reload the base
   model to apply or clear an adapter.
3. Select a device and context that fits the prompt plus output. Models shows
   resident and streamed load estimates. **Load model** loads the selection;
   **Unload** releases it before loading another model or changing device.
4. **Chat** uses Ctrl+Enter to generate and Escape to request a stop. Use the
   conversation controls to switch or start a new conversation, and delete a
   conversation with confirmation. **Use model chat template from
   `tokenizer_config.json`** applies the package chat template; otherwise chat
   runs in raw completion mode. Conversations are saved in `chats.json` under
   the Studio data folder. Turns are bounded when saved; older turns are
   trimmed.
5. Unload inference before training. In **Datasets**, choose a JSONL file, set
   the fields and validate it. Invalid rows block the run and are reported with
   line numbers.
6. In **Training**, choose full parameters or LoRA when the model reports the
   mode, set the fields, and start. The preflight line shows the model, dataset,
   output destination and policy. Stop waits for the next safe boundary and
   saves completed steps.
7. In **Checkpoints**, prepare a resume from a local checkpoint, import a
   portable checkpoint ZIP, or continue training. Portable checkpoint import
   verifies the manifest, member names, payload digests and base identity
   before restoring anything. Checkpoint folders are written atomically;
   incomplete `.partial-*` folders are ignored. Moving a checkpoint to Trash is
   reversible by returning it to the checkpoint directory.
8. **Export**: Checkpoints → **Export adapter to folder…** writes
   `adapter_config.json`, `adapter_model.safetensors` and
   `adapter_identity.json` without optimizer state for inference. Full
   training can export a portable checkpoint ZIP; folder and ZIP writes verify
   their contents. A failed export keeps the previous archive and removes its
   staging file.

Preferences, recent paths, saved conversations and default checkpoints live
under `%LOCALAPPDATA%\Hierarchos\Studio`. For isolated testing, point
`LOCALAPPDATA` at a temporary directory so the normal profile is untouched.
Zero resource budget means automatic admission from current system and Vulkan
information. Estimates are approximate, particularly with streamed weights; a
driver allocation can still fail. Errors and recovery guidance appear in the
window; copy them before closing if you need support.

## Android

Install the arm64 Studio APK. The current release is
`dev.hierarchos.unified.studio`, versionCode 30013, versionName `0.3.0`,
minSdk 30, targetSdk 35. No root, ADB or battery exemption is needed. Local
model use needs no network; Hugging Face downloads use HTTPS and the normal
`INTERNET` permission only. The admission policy targets Adreno 830 (tested on
Galaxy S25+, Android 17) and is FP32-only. The public `studioRelease` APK is
signed with the owner-controlled release key. The `studioRc` test APK is
non-debuggable but signed with the local debug key and must not be distributed.
See `MIGRATION_GUIDE.md` before changing signing identity.

Navigation pages are **Home, Models, Chat, Training, Device and Settings**.
Home shows the welcome guide on first launch and local compute, memory,
storage, active model and recent activity. Back returns to Home before closing
the app. The status line reports working/completed/failed/cancelled states in
plain language, and long results appear in a selectable area above the
controls.

- **Models**: import local files (single-file or sharded SafeTensors), download
  from Hugging Face, select a model, and read its capabilities. **Unload model**
  releases memory and keeps the selection; **Release model** in Settings
  deselects it. Selecting another model releases the current one. A LoRA
  adapter is attached only to its own base model.
- **Chat**: the selected model and loaded state appear above the controls.
  **Change model** returns to Models. Generation uses the model context;
  oversize requests are refused with a plain explanation. **New conversation**
  clears the saved history after confirmation. **Import adapter ZIP** verifies
  identity and tensor inventory before activation; **Unload adapter** returns
  to base inference. **Stream weights from storage** trades speed for memory
  and is unavailable with adapters or training.
- **Training**: import a JSONL dataset, validate it, choose LoRA or full
  training when supported, pick a preset or edit fields under **Advanced**,
  then start. The configuration is saved and restored after restart. The
  **Output folder · SafeTensors** panel explains that internal checkpoints stay
  private and exports copy the latest checkpoint into a new folder at the
  chosen destination. Progress is shown in the result area.
- **Device**: compute status, memory, storage, thermal state, battery and
  technical details with **Refresh device**.
- **Settings**: resource limits, streaming, performance/thermal policy,
  background behavior, local data, backup/restore, release model, welcome guide
  and app version. The optional developer-option note states that "Disable
  child process restrictions" is not needed because training uses in-process
  JNI worker threads, not child processes; it does not claim a performance
  gain.

Android details, export formats and limitations are in `ANDROID.md`.

## Objective and checkpoint guide

- **Causal LM** accepts `{"text":"A short example."}` or
  `{"input_ids":[1,2,3,4]}` with the matching field selected. For explicit
  targets supply equal-length `input_ids` and `target_ids`. Optional binary
  `attention_mask` and `loss_mask` match the number of training positions.
- **Masked LM** accepts `{"input_ids":[2,1,3],"labels":[-100,4,-100],"attention_mask":[1,1,1]}`.
  Replace these example IDs with tokens from the package. Text masking and mask
  prediction use the declared mask token in `tokenizer_config.json`.
- **Seq2seq** accepts `{"source":"Question","target":"Answer"}` or `source_ids`
  and `target_ids`. Source and target lengths are independent. Optional binary
  masks use `source_attention_mask`, `decoder_attention_mask` and `loss_mask`.
- **Image and text** accepts a supported zero-dropout LLaVA/Llama package with
  CLIP. Each row supplies one normalized image as a flat CHW `pixel_values`
  array and text or `input_ids`. Set the sequence length to fit all patches and
  text.

Both platforms stream JSONL with a disk-backed index, a bounded token cache and
a 64 MiB per-record bound. Keep the model and data unchanged until the job
exits. For portable full resume use the same base weights, tokenizer files,
config, dataset bytes, field, batch, sequence lengths and learning rate. The
authoritative file is `hierarchos_full_training.json`. Equivalent serialized
state can produce different subsequent arithmetic on another GPU. A
weights-only export or a legacy checkpoint without base identity cannot provide
exact resume. LoRA optimizer resume stays local. Exchange inference adapters as
ZIP files.

## Developer builds

Authoritative production builds, toolchains, offline requirements and signing
are described in `BUILDING.md`. Public regression commands and fixture
requirements are in `VALIDATION.md`.
