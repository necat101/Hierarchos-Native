# Hierarchos Native v0.3.0-rc.1 — Release Notes

**Status: local release candidate.** Not pushed, tagged, publicly signed,
published or distributed. Public distribution of the Android application
requires an owner-signed artifact built from the `studioRelease` configuration.

## What this is

Hierarchos Native runs supported Hugging Face transformer models locally with a
Rust + Vulkan backend and no Python, PyTorch, CUDA or ROCm runtime. This
release candidate is the first major update since v0.2.8 and adds a usable
production Android Studio application alongside the existing Windows Studio
application and CLI.

## Highlights

- **Android Studio for ordinary users**: welcome guide on first launch, model
  library with size/format/memory/training details, public Hugging Face
  downloads and local import, JSONL dataset import and validation, preset and
  custom LoRA training, live dashboard, thermal/performance modes, and an
  explicit Storage Access Framework output folder. Full-checkpoint folder
  export writes a standard model layout (`model.safetensors`, base
  `config.json` and `tokenizer.json`) plus training state, a portable
  checkpoint ZIP and a read-back verified manifest; a separate button exports
  the latest LoRA adapter.
- **Release-grade Android configuration**: `versionCode 30001`,
  `versionName 0.3.0-rc.1`, non-debuggable `studioRc` (local test key) and
  unsigned `studioRelease` (owner signing) build types, no diagnostics or test
  harness in either, launcher icon and label "Hierarchos Studio".
- **Thermal policy you control**: Conservative, Balanced (default), Performance
  and Advanced; pause through MODERATE is an explicit, disclosed opt-in, while
  SEVERE heat, low battery and Android's own protections remain authoritative.
- **Projection research**: missing forward-dispatch attribution resolved, an
  isolated Vulkan projection benchmark built and measured on Adreno 830 and
  RDNA3, and a new 12-row tile shader implemented and measured. The new shader
  was slower and rejected; the production kernel is unchanged.

## Verified in this candidate

- Android `studio`, `studioRc` and `studioRelease` compile; `studioRc` and
  `studioRelease` are non-debuggable and embed the unchanged production native
  library `af0f99a7…`.
- Projection benchmark exactness: all variants bitwise equal to production on 27
  shapes on both devices; per-shape GPU milliseconds measured with timestamp
  queries (owner-side benchmark evidence; not part of the public source tree).
- Projection attribution: 300 recorded `forward.projection` dispatches = 210
  dense + 30 LoRA-A + 30 LoRA-B + 30 `lora_scaled_add`; 211 dispatch-eligible
  forward projections (210 dense + LM head).

## Not yet verified / known limits

- No real end-user SmolLM2 training demonstration or 20–24-pair end-to-end
  projection confirmatory run was executed in this window.
- Android Studio supports causal-LM single-file `model.safetensors` packages
  (see `STUDIO.md` / `SUPPORTED_MODELS.md`); sharded weights and other
  architectures are Desktop/CLI workflows.
- Full-parameter training is weights-only for portable resume; exact resume is
  available for LoRA optimizer state locally and for full checkpoints via the
  portable checkpoint ZIP with matching base, dataset and settings.
- Only tested hardware is claimed: Adreno 830 (Galaxy S25+), AMD RDNA3 desktop
  used in prior qualifications, and the existing frozen CPU/Vulkan numerical
  campaigns. Other Vulkan 1.1+ devices are not claimed as tested.

## Numerical qualification

Production native bytes are unchanged from the qualified baseline
(`af0f99a7…`). The frozen campaign (`max_abs_exclusive=2e-7`, `rtol=0`, strict
77 PASS + 6 UNSUPPORTED, 7091 comparisons, key 811, acceptance 1298,
full-extra 176, joint-image 328, probe 406, extended 2361, fresh 238,
joint-extra 8/8, switch 87/87, continuity equal) remains valid through exact
hash identity. No tolerance was relaxed and no production kernel was promoted.

## Upgrade and signing

- Older debug-signed development installs (`dev.hierarchos.unified.studio`,
  0.1.0) upgrade in place with `studioRc` (same application id, same debug
  key, higher version code); the `studio` development variant of this window
  already reports `0.3.0-rc.1`. No uninstall or data clear is needed.
- `studioRelease` is unsigned and must be signed by the owner with a release
  keystore that is **not** the debug certificate. Because its signature differs
  from the development key, Android will not upgrade an existing debug-signed
  install with it; users of the public build install it fresh. See
  `LXXXIV_OWNER_LICENSE_DECISION.md` and the owner signing checklist.
