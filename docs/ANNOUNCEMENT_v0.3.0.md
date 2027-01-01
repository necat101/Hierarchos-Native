# Hierarchos-Native v0.3.0 — short announcement

Hierarchos-Native v0.3.0 is here: a native Rust + Vulkan machine-learning framework with a full local AI application suite for Windows and Android.

What is new since v0.2.8:

- **Hierarchos Studio** on Windows Desktop and Android: model and dataset management, local chat, LoRA and full training, live dashboard, checkpoints, adapters and verified export.
- **Training on your phone.** On a Galaxy S25+ (Adreno 830), SmolLM2-135M-Instruct completed a full-parameter training step at sequence length 128 in 20.83 s with a 3,806 MiB peak. The exported SafeTensors model (272 FP32 tensors) loaded in Hugging Face Transformers.
- **Faster training on tested desktop hardware.** Complete LoRA training jobs ran about 17.7% shorter and full training about 6% shorter than v0.2.8 on AMD RDNA3. Android short-context inference used about 58% less peak memory than RC.6.
- **One backend for PC and phone.** Forward-only inference graphs, memory-aware training admission, streamed and resident inference, PEFT adapters and SafeTensors interchange that move between Android, Desktop and Python.

No Python runtime, no PyTorch and no CUDA needed. Models, adapters and conversations stay on your device.

Details, screenshots, benchmarks and honest limits: see the README, `BENCHMARKS.md` and `RELEASE_NOTES_v0.3.0.md`.

*Hierarchos-Native v0.3.0 is available from the [GitHub release page](https://github.com/necat101/Hierarchos-Native/releases/tag/v0.3.0). No project-wide license has been selected; all rights are reserved by default.*
