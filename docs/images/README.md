# Screenshot gallery inventory

These PNG files are the public screenshot assets used by the project README and release notes. They are genuine captures from validated Hierarchos Studio workflows, not renderings or mockups.

## Editing applied

- **Desktop** captures (`1100 × 790`, `1100 × 744` for checkpoints): private filesystem paths in the model folder field, model tile, training configuration footer and checkpoint rows were covered with the surrounding UI background colour. The checkpoint capture is cropped at the bottom to remove the status bar. No UI content was added.
- **Android** captures (`720 × 1415`): status and navigation bars were cropped, then images were resized from `1440` to `720` pixels wide. On the Home capture, the device model code was covered with the card background. No UI content was added.

## Inventory

| File | Size | Source workflow | Shows |
|---|---|---|---|
| `desktop-overview.png` | 1100 × 790 | Desktop Studio, rc.11-validated UI (rc.12 executable rebuilt for the shared estimator only) | Overview page with local compute status, active model and quick actions |
| `desktop-models.png` | 1100 × 790 | Desktop Studio workflow | Models page: Hugging Face download and local package import, imported `gpt2` tile |
| `desktop-chat.png` | 1100 × 790 | Desktop Studio workflow | Chat page with a generated reply and token/timing guidance |
| `desktop-training-config.png` | 1100 × 790 | Desktop Studio workflow | Training page: LoRA settings, resource estimate and dataset controls |
| `desktop-training-dashboard.png` | 1100 × 790 | Desktop Studio workflow | Active LoRA training with progress, checkpointing and Stop and save |
| `desktop-checkpoints.png` | 1100 × 744 | Desktop Studio workflow | Checkpoints page with three resumable checkpoints and export/resume actions |
| `android-overview.png` | 720 × 1415 | Android Studio rc.11 live device | Home page: Adreno 830 compute status, memory/storage and active model |
| `android-models.png` | 720 × 1415 | Android Studio rc.11 live device | Models page with a selected model card (FP32, 272 tensors, 513.2 MiB, context 8192) |
| `android-chat.png` | 720 × 1415 | Android Studio rc.12 live device | Chat page: base generation completed in 9,527 ms with a 2,271 MiB peak memory receipt |
| `android-training-config.png` | 720 × 1415 | Android Studio rc.11 live device | Training page: dataset validation result, persisted LoRA configuration and native limits |
| `android-training-result.png` | 720 × 1415 | Android Studio rc.12 live device | Full-parameter training result: 20,830 ms, checkpoint, 3,806 MiB peak and loss |
| `android-export.png` | 720 × 1415 | Android Studio rc.12 live device | Export result: 6 files, read-back SHA-256 verified, saved to a user folder |

## Notes

- The Android Home, Models and Training-configuration captures show the rc.11 debug-key test build. The rc.12 UI layout is unchanged; rc.12 changed the shared memory estimator and rebuilt the native library.
- The Desktop captures show the rc.11-validated UI from isolated-profile workflows. rc.12 rebuilt the desktop executable for the shared memory estimator only; layout and UI source were unchanged.
- No pretrained model weights are included in this folder. The screenshots show small validation models only.
- These are the public screenshots used by the v0.3.0 release notes and README. The v0.3.0 applications use the same UI and production native as the captures above.
