# Hierarchos Studio v0.3.0-rc.12

Local release candidate, not publicly signed, published or distributed.
Android `versionCode` **30012**, `versionName` **0.3.0-rc.12**.

## Memory-safety correction

- **FP32 weight accounting**: training memory admission now validates
  SafeTensors shapes and dtypes with checked arithmetic and budgets expanded
  FP32 weight bytes (`params * 4`). It supports BF16, FP16, FP32, mixed
  precision and sharded packages, counts tied weights once, preserves stored
  file size separately, does not count header/metadata bytes, rejects malformed
  or overflowing shapes, and rejects old cached metadata without validated
  shapes/num_heads. The SmolLM2-135M-Instruct total is reconciled to
  134,515,008 elements (538,060,032 weight bytes) instead of the header-derived
  134,522,614.
- **Attention scratch**: two-pass attention scratch is budgeted only for
  eligible training geometries and sequence lengths; it is zero for inference
  and for SmolLM2 at sequence lengths 37 and above (only sequence 36 qualifies,
  2.67 MiB).
- **Android training reserve**: training admission subtracts
  `max(1 GiB, available/8)` from the platform-thresholded training budget.
  This is device-scaled, has no model/sequence/device constant and no override,
  does not restrict inference or make LoRA ineligible, and is not applied on
  Desktop. On the tested Galaxy S25+ Full 128 is admitted while 256, 384, 512
  and 1024 are refused before GPU allocation.
- **Refusal UX**: training memory refusals show estimated required memory,
  available training budget, a recommended sequence length and suggested
  changes, and state that the refusal happens before GPU allocation and is not
  a device loss. Raw diagnostics stay internal (`HIDIAG` category/op/result
  code), distinguishing memory preflight, allocation, device loss, submission
  and fence/deferred wait. The stale "Loaded in memory" label after process
  restart is fixed.
- **Regression coverage**: focused host tests cover FP32 accounting,
  BF16/FP16/mixed and sharded packages, overflow/malformed shapes, cache
  invalidation, scratch accounting, reserve boundaries, LoRA vs full training
  and resident memory (GUI estimate 5/5, inference accounting 4/4, cache
  17/17).

## Engineering

- **Android production native** rebuilt:
  `e9c3e437f8c641346ae565edab281c8c751dff5d67222693d3db3dd34e11c123`
  (40,402,072 bytes). The frozen Android numerical campaign was re-run against
  these exact bytes: strict 7,091/7,091; key 811/811; acceptance 1,298/1,298;
  full-extra 176/176; joint-image 328/328; probe 406/406; extended
  2,361/2,361; fresh inference 238/238; joint-extra 8/8; switch 87/87 exact;
  continuity equal; shader provenance 847 identical; negative controls pass.
- **Android APK**: rebuilt unsigned release APK at versionCode 30012;
  embedded native equals the production native; lint 0 errors; INTERNET-only
  permission; arm64-v8a.
- **Windows Desktop and CLI**: rebuilt because the shared memory estimator and
  Desktop data shaping changed. Exact hashes are in the release package
  manifest. No change to optimization levels, floating-point arithmetic,
  shaders or numerical tolerances.
- **Live device qualification**: in-place rc.11 debug-key test APK upgrade
  preserved owner data; validation-only preflight and actual Full-training
  refusals at 256/384/512/1024 captured; Full 128 one-step training, checkpoint
  export and host SafeTensors verification passed; LoRA training, adapter export
  and adapter ZIP import/generation round-trip passed; Chat inference memory
  receipt captured; owner training settings restored.
- The inherited Desktop GPT-2 wide padded drift `2.086162567138672e-7` against
  strict `< 2e-7` remains disclosed and not relaxed; Desktop strict numerical
  acceptance stays false.
- See the release package `RELEASE_FACTS.json`, the memory safety correction
  evidence document and manifest for exact artifact hashes, evidence paths and
  owner checklist.
