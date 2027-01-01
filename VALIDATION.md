# Public validation and regression tests

This page describes the regression suites that can be run from the public
source checkout and the tests that require external fixtures or specific
hardware. Every test keeps its original assertions and numerical thresholds.
Unavailable prerequisites are reported explicitly; a fixture-dependent test is
never reported as passed when its fixture is absent. Performance measurements
and their baselines are documented in [`BENCHMARKS.md`](BENCHMARKS.md).

## Toolchain and settings

Use the Rust toolchain recorded in the release notes (rustc/cargo 1.93.0 on the
qualification host), the locked dependency versions (`Cargo.lock` in each crate) and
offline mode. Run tests serially with a raised stack:

PowerShell:

```powershell
$env:RUST_MIN_STACK='67108864'
$env:CARGO_NET_OFFLINE='true'
```

Command Prompt:

```bat
set RUST_MIN_STACK=67108864
set CARGO_NET_OFFLINE=true
```

All commands below run from the repository root. `-j 2` keeps build parallelism
bounded; use `-j 1` if the machine must stay responsive.

## Test categories

### 1. Public self-contained regression suite

These tests need no private fixtures and no network. They synthesize their own
small inputs or use the small JSON/contract fixtures shipped in the source.

```powershell
# Core engine library (serial; several minutes)
cargo test --locked --offline -j 2 --manifest-path hierarchos-vulkan/Cargo.toml --lib -- --test-threads=1

# Engine binaries with unit tests
cargo test --locked --offline -j 2 --manifest-path hierarchos-vulkan/Cargo.toml `
  --bin hierarchos-vulkan-train --bin hierarchos-vulkan-transformer-train `
  --bin hierarchos-vulkan-labeled-sequence-parity --bin hierarchos-vulkan-rwkv-tbptt-packed-chains-bench `
  -- --test-threads=1

# Inference crate (unit + checkpoint snapshot + SafeTensors differential)
cargo test --locked --offline -j 2 --manifest-path hierarchos-inference/Cargo.toml -- --test-threads=1

# Desktop GUI binary tests
cargo test --locked --offline -j 2 --manifest-path hierarchos-gui/Cargo.toml `
  --bin hierarchos-studio --bin hierarchos-native -- --test-threads=1

# Native CLI tests
cargo test --locked --offline -j 2 --manifest-path hierarchos-native-cli/Cargo.toml -- --test-threads=1
```

Full-suite accounting baseline inherited from v0.3.0-rc.11 on the qualification
host (the full suite was not rerun for rc.12 or for the final v0.3.0 release,
which changes only Android version metadata, signing and documentation):

| Crate / target | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `hierarchos-vulkan` library | 1,351 | 0 | 49 |
| `hierarchos-vulkan` binaries | 53 | 0 | 0 |
| `hierarchos-inference` | 63 | 0 | 0 |
| `hierarchos-gui` (`hierarchos-studio`, `hierarchos-native`) | 94 | 0 | 30 |
| `hierarchos-native-cli` | 50 | 0 | 0 |
| **Total** | **1,611** | **0** | **79** |

The `hierarchos-gui` table counts are carried from the verified rc.10 run (GUI
source changed only in rc.12 shared estimator/data shaping). rc.12 ran focused
regression tests instead of the full suite: `hierarchos-gui` estimate tests
5/5 passed; `hierarchos-inference` accounting tests 4/4 passed and cache tests
17/17 passed. The final v0.3.0 release changes no Rust source or shaders.

Of the 79 ignored tests, 8 are the external-fixture tests listed below and the
remaining 71 are existing hardware-, environment- or network-gated tests
(physical Vulkan/GPU workflows, local model packages, window capture and
similar). They were already ignored before v0.3.0-rc.11. Ignored tests do not
count as passed.

### 2. External-fixture qualification suite

Eight tests in `hierarchos-vulkan` require large model-weight fixtures that are
not redistributed in the public source:

- 7 DeepSeek V4.1 structure/wide strict-logit tests requiring the weight shards
  under `hierarchos-vulkan/validation/fixtures/deepseek_v41_structure_4141101`,
  `deepseek_v41_structure_4141102` and
  `deepseek_v41_wide_4141071/4141072/4141073`.
- 1 GPT-2 wide parity test requiring
  `hierarchos-vulkan/validation/fixtures/gpt2_rdna3_parity/model.safetensors`
  (the public source ships `fixture.json`, `config.json` and the index only).

They are marked `#[ignore = "requires external validation fixture: …"]` so the
public suite reports them as ignored rather than failing with a missing-file
error. Their assertions and `max_abs < 2e-7`, `rtol = 0` comparisons are
unchanged. With the external fixtures present, run them explicitly:

```powershell
$env:RUST_MIN_STACK='67108864'
cargo test --locked --offline -j 2 --manifest-path hierarchos-vulkan/Cargo.toml --lib -- --ignored --test-threads=1
```

`--ignored` also selects the other hardware/environment-gated tests; those
report their own prerequisite messages when their environment is absent. A
machine-readable list of the external-fixture tests and required files is in
`hierarchos-vulkan/validation/external_fixture_tests.json`.

### 3. Hardware-dependent qualification

Tests gated by `RUST_MIN_STACK`, physical Vulkan devices, local model packages
or environment variables (`STUDIO_TEST_ROOT`, `LXIX_ROOT`, `STUDIO_PRACTICAL_MODEL`,
`HIERARCHOS_MIXED_GUI_FIXTURE`, `V41_TOKENIZER` and similar) require the named
hardware or files. They remain ignored unless explicitly requested with
`--ignored`. Check the ignore reason printed by `cargo test -- --list` or the
test source before running them.

### 4. Frozen numerical acceptance

The Android production native `e9c3e437…` (rebuilt for rc.12 and unchanged in
v0.3.0) is bound to the frozen numerical campaign re-run for rc.12: strict
7,091/7,091; key 811/811;
acceptance 1,298/1,298; full-extra 176/176; joint-image 328/328; probe
406/406; extended 2,361/2,361; fresh inference 238/238; joint-extra 8/8;
switch 87/87 exact; continuity equal; shader provenance 847 identical;
negative controls pass.
Those counts are recorded in the release package evidence; they are not
reproducible from the public source without the private qualification fixtures
and Android target device.

Desktop strict numerical acceptance remains false for the inherited GPT-2 wide
padded comparison: observed drift `2.086162567138672e-7` against exclusive
`< 2e-7` (`rtol = 0`). The threshold and driver were not changed. The GPU test
requires the external GPT-2 parity fixture listed above; without it the test
reports its missing fixture prerequisite rather than a comparison result.

## Machine-readable accounting

The v0.3.0 qualification records contain per-target executed, passed, failed
and ignored counts, the names of the external-fixture tests and the ignore
reasons. The counts in the table above match those records.
