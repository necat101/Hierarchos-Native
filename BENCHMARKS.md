# Benchmarks and performance evidence

This document records the performance measurements referenced by the public README for the v0.3.0 line. It gives the hardware, comparison baselines, workload scope, paired statistics and the unfavorable results that remain. Nothing here is a claim of universal speedup, universal GPU compatibility or superiority over another framework.

Measurements were collected during the v0.3.0 release-candidate cycle from the same source tree that became `v0.3.0-rc.12`. They were not re-run for the final v0.3.0 release, which changes only the Android version metadata, signing and public documentation; the final release keeps the same compute kernels, shaders and numerical tolerances. Where a measurement was made on an earlier candidate of the same cycle, the candidate is named.

## Hardware and software

| Role | System |
|---|---|
| Desktop benchmark host | AMD Ryzen Z1 Extreme with Radeon Graphics (RDNA3, PCI ID `1002:15bf`), Windows 11 x64, AMD graphics driver 32.0.32015.14001, Turbo power scheme |
| Android benchmark device | Samsung Galaxy S25+, Qualcomm Adreno 830, Android 17 (API 37) |
| Desktop model and data | SmolLM2-135M-Instruct FP32 package; synthetic fixture `smol_train.jsonl` (8 records of 12 token IDs each); prompt `"The quick brown fox"` |
| Android model | SmolLM2-135M-Instruct (134,515,008 parameters, 538,060,032 weight bytes in FP32) |

## Desktop training: v0.2.8 compared with the v0.3.0 candidate

**Workload and protocol.** SmolLM2-135M-Instruct (134,515,008 parameters) in FP32 on the synthetic fixture `smol_train.jsonl` (8 records of 12 token IDs each): batch 1, sequence length 12, 2 epochs (16 optimizer steps), learning rate 0.0001, seed 42; LoRA rank 4 with alpha 8 on `q_proj` (138,240 trainable parameters). The same host, model, dataset, CLI flags and output settings were used for both binaries. The candidate was `v0.3.0-rc.9`; rc.10–rc.12 keep the same compute, kernel and numerical paths.

**Result (training-profile comparison, 3 runs per arm, medians).**

| Complete job | v0.2.8 median | v0.3.0 candidate median | Change |
|---|---|---|---|
| Complete LoRA training job | 11.626 s | 9.573 s | **17.7% shorter** |
| Complete full-parameter training job | 12.046 s | 11.318 s | **6.0% shorter** |

A separate predeclared 10-pair campaign (same host and workload, arms v0.2.8 and rc.9) measured the same direction: complete-job ratios 0.828948 for LoRA and 0.920530 for full training, i.e. **17.1% and 7.9% shorter**.

**Where the time went.** These are complete-job results, not optimizer-step speedups. Per-epoch medians were essentially unchanged or slightly higher:

| Workload | Epoch 1, v0.2.8 → v0.3.0 | Epoch 2, v0.2.8 → v0.3.0 |
|---|---|---|
| LoRA | 3.413 s → 3.431 s (+0.5%) | 2.289 s → 2.315 s (+1.2%) |
| Full-parameter | 3.789 s → 3.823 s (+0.9%) | 2.663 s → 2.684 s (+0.8%) |

The gain comes from fixed job overhead outside the epochs, chiefly checkpoint publication. In the predeclared 10-pair campaign, median `publication_s` fell from 5.48 s to 3.44 s for LoRA and from 5.83 s to 4.71 s for full training. In the training profile, wall time minus epoch 1 and epoch 2 fell from 5.92 s to 3.83 s (LoRA) and from 5.59 s to 4.81 s (full). Adapter, optimizer, model and report artifacts were identical across arms in paired runs. Because the fixture has only 8 records and 12 tokens per row, the percentages do not predict larger datasets, longer sequences, other models or other GPUs.

### Disclosed unfavorable result: epoch-2 training-step residual

On the same host the epoch-2-only per-step time is slightly slower than v0.2.8:

| Workload | Step-time residual vs v0.2.8 | Notes |
|---|---|---|
| LoRA | about **+1.1%** on epoch 2 (epoch 1 about +0.5%; reported range 0.8–1.3% for the residual) | Complete job is still 17.7% shorter because checkpoint publication is faster |
| Full-parameter | about **+0.8%** on epoch 2 (epoch 1 about +0.9%) | Complete job is still 6.0% shorter for the same reason |

**Cause and mitigation.** The v0.3.0 kernel selector makes a 32-row output tile eligible for row counts that are not multiples of 32, which changes the training-step schedule on this geometry. Setting `HIERARCHOS_LINEAR_INPUT_GRAD_OUTPUT_TILE=0` opts out and restores epoch-2 timing close to v0.2.8:

- LoRA epoch-2 ratio with opt-out: `0.999468`
- Full-training epoch-2 ratio with opt-out: `0.997868`

Artifacts produced with the opt-out are bit-identical to the default path. The opt-out is available for users who prefer the older schedule; the default stays as tested. This residual is retained in public documentation because complete-job time alone hides it.

## Desktop inference: baseline equivalence

Inference was measured against v0.2.8 on the same host and workload:

- Wall-clock ratios: **0.996–0.999**, with confidence intervals that include 1.0. This is baseline-equivalent within measurement uncertainty, not a speedup claim.
- Residual memory differences: fresh-8 peak commit ratio 1.00138 and working set ratio 1.00012 (at most **+0.14%**). The predeclared strict primary criterion is recorded as not strictly met because the wall and memory confidence intervals were not fully on the favorable side of 1; the residual is disclosed as a measured performance residual, not hidden or rounded away.

The main v0.3.0 desktop memory fix was removing 4 MiB host-visible staging arenas that the RDNA3 path had kept resident after inference. That fix affects sustained memory residency, not peak benchmark throughput.

## Android inference memory: RC.6 compared with RC.8

**Protocol.** Paired runs on the Galaxy S25+ (Adreno 830), 10 matched pairs per workload, RC.6 compared with RC.8. The table reports median peak Vulkan memory.

| Workload | Peak ratio (RC.8 / RC.6) | Change |
|---|---|---|
| Short-context resident inference | 0.4199 (3,385.5 MiB → 1,421.6 MiB median) | **~58% lower** |
| Medium-context resident inference | 0.4293 | ~57% lower |
| Short-context streamed inference | 0.5465 | ~45% lower |

Generated tokens were identical in paired runs. The RC.8 source carried forward into rc.12 (the rc.12 memory estimator governs training admission; it does not restrict inference). Improvements came from forward-only inference graphs, resident graph/phase checkpoints and the streamed fallback.

## Android training workload: row-packed attention

**Protocol.** A confirmatory paired experiment compared the production attention path before and after row-packed attention for a narrow training geometry.

- 24 balanced pairs, SmolLM2 LoRA ten-step workload on the Galaxy S25+ (Adreno 830).
- Geometric mean ratio: **0.9100804952** (about **8.99% shorter**).
- 95% confidence interval: **0.8904–0.9295**; two-sided p-value `1.3113e-06`.
- Direction: 22 of 24 pairs favored row-packed attention.
- Isolated 10-pair check: ratio 0.8938 (9 of 10 pairs favored row-packed attention).
- Loss values and output fingerprints were identical to the non-packed path in paired runs.

**Scope.** The automatic route applies only to the tested small-model, short-sequence geometry on Adreno. Other shapes and devices keep the existing attention path. This is a training-workload result; it is not a chat throughput claim.

## RC.12 live Android device receipts (not benchmarks)

These numbers come from one controlled qualification run on the physical Galaxy S25+ with the rc.12 production native (`libhierarchos_android.so`, SHA-256 `e9c3e437f8c641346ae565edab281c8c751dff5d67222693d3db3dd34e11c123`; exact bytes unchanged in v0.3.0). They are single-run receipts that prove the workflow executed and are **not** statistical benchmarks.

| Action | Result |
|---|---|
| Full-parameter training, sequence 128, 1 step | 20,830 ms, peak 3,806 MiB, loss `3.7752833366394043`, checkpoint `5a7c0df4-22d1-458b-b7f8-82d0934cdbb5` |
| Full checkpoint export | 69,480 ms; 6 files; read-back SHA-256 verified; `model.safetensors` = 272 `F32` tensors, 134,515,008 elements, 538,060,032 data bytes |
| LoRA training, sequence 128, 1 step | 16,238 ms, peak 3,806 MiB |
| LoRA adapter export | 543 ms; read-back verified |
| Adapter ZIP import on device | 76 ms |
| Base chat generation | 9,527 ms, peak 2,271 MiB |
| Adapted chat generation | 11,300 ms, peak 2,484 MiB |
| Training preflight, sequence 128 | Admitted: estimate 4,577 MiB, available 5,973 MiB, training budget 4,949 MiB, reserve 1,024 MiB |
| Training preflight, sequences 256 / 384 / 512 / 1024 | Refused before GPU allocation (estimates 5,451 / 6,324 / 7,197 / 10,690 MiB against budgets 4,935 / 4,891 / 4,771 / 4,877 MiB) |

For comparison, the historical Cobalt Kestrel demonstration came from the rc.4–rc.7 workflow and is not an rc.12 measurement.

## Numerical and validation scope

Selected for context; full details are in [`VALIDATION.md`](VALIDATION.md) and [`SUPPORTED_MODELS.md`](SUPPORTED_MODELS.md).

- **Android frozen campaign on the exact rc.12 native:** strict 7,091/7,091; key 811/811; acceptance 1,298/1,298; full-extra 176/176; joint-image 328/328; probe 406/406; extended 2,361/2,361; fresh 238/238; joint-extra 8/8; switch 87/87 exact; continuity equal; shader provenance 847 identical; negative controls pass.
- **Public regression suite accounting:** 1,611 passed, 0 failed, 79 ignored. Of the ignored tests, 8 need external validation fixtures that are not in the public source.
- **Inherited Desktop GPT-2 limitation:** drift `2.086162567138672e-7` against the strict exclusive threshold `< 2e-7` (`rtol = 0`). The threshold was not relaxed; Desktop strict numerical acceptance for that case stays false. The same drift reproduces on v0.2.8 and is associated with a newer graphics driver in that test environment (2.0.416 vs the pinned 2.0.388); it is separate from the benchmark host driver 32.0.32015.14001.
- **Focused rc.12 host tests:** GUI memory estimate 5/5, inference accounting 4/4, inference cache 17/17.

## Limits of these results

- Single desktop GPU, single Android phone, one 135M-parameter model. Different hardware, models and sequence lengths will give different results.
- No benchmark compares Hierarchos-Native with other frameworks, including QVAC Fabric. No industry-leading or superiority claim is made.
- Android training measurements are single-run device receipts. Sustained thermal behavior depends on the device, ambient temperature and thermal policy; default Balanced policy pauses at MODERATE thermal status.
- Quantized weights are not supported; all measurements use FP32 compute (or the qualified opt-in RDNA3 WMMA paths where stated).
- The total public test count includes tests exercised across the v0.3.0 cycle; rc.12 itself re-ran the focused memory tests and the frozen Android campaign.

## Reproducing public checks

Public regression commands and external-fixture prerequisites are listed in [`VALIDATION.md`](VALIDATION.md). The architecture inventory can be checked with:

```powershell
hierarchos-native-cli.exe architectures
hierarchos-native-cli.exe architectures --json
```
