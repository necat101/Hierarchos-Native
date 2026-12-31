# Building Hierarchos Native and Studio

## Tooling

- Rust toolchain with the targets you need (Windows x86_64; Android
  `aarch64-linux-android`), Cargo offline registry with the locked dependencies.
- Windows: Vulkan SDK (for `glslc` when shaders change) and a Vulkan 1.x driver.
- Android: Android SDK (compileSdk 35), NDK `26.1.10909125`, JDK 17 (Android
  Studio JBR works), Gradle wrapper with warm cache.
- Python is only used by helper scripts and packaging; the runtime does not use
  Python.

## Desktop

Existing Desktop Studio build (from `STUDIO.md`, Windows, cached deps):

```powershell
$env:CARGO_PROFILE_RELEASE_LTO='off'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS='16'
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL='2'
cargo build --locked --offline --release -j1 --manifest-path hierarchos-gui/Cargo.toml --bin hierarchos-studio --config profile.release.package.hierarchos-vulkan.opt-level=1 --config profile.release.package.hierarchos-vulkan.codegen-units=128
```

Output: `hierarchos-gui/target/release/hierarchos-studio.exe` (embedded compiled
shaders). Keep `-j1` on machines that must stay responsive; the project uses
bounded parallelism.

The v0.3.0-rc.5 staging carries Desktop executable `6892ffc2...`
(37,139,968 bytes), rebuilt from the rc.5 source with the command above.
Relative to the rc.4 executable `bb29134d...` the changes are all in
`hierarchos-gui/src/studio/main.rs`: sidebar footer reserve/spacing for the
minimum window size 800x640, training/checkpoints/device guidance cards and
notes, footer wording; no Vulkan compute code changed.
`hierarchos-native-cli.exe` (`3ebabd8a...`, 46,763,520 bytes) is the
v0.3.0 CLI built with `cargo build --locked --offline --release -j1 --bin
hierarchos-native-cli`.

## Android

From `hierarchos-android/` on Windows with the pinned NDK, JDK and Gradle cache:

```powershell
# Regular development Studio APK (debuggable, feature `studio`)
.\build-studio.ps1

# Development checks APK (debuggable, features `studio,diagnostics`, test harness)
.\build-studio.ps1 -Checks
```

`build-studio.ps1` builds the native library with Cargo (offline, `-j2`,
`CARGO_TARGET_DIR=hierarchos-android/build/rust`, shared `RUSTC_WRAPPER`), copies
`libhierarchos_android.so` to `hierarchos-android/build/studio/jni/arm64-v8a/`,
and runs `gradlew.bat --offline --no-daemon --max-workers=1 :app:assembleStudio`.

Release-candidate and owner-signing build types use the same prebuilt native
copy:

```powershell
$env:JAVA_HOME="C:\Program Files\Android\Android Studio\jbr"
$env:GRADLE_USER_HOME="$PWD\build\gradle-home"
.\gradlew.bat --offline --no-daemon --max-workers=1 :app:assembleStudioRc :app:assembleStudioRelease
```

Outputs:

| Build type | Debuggable | Diagnostics / checks | Signing | Output APK |
|---|---|---|---|---|
| `studio` | yes | no (`studio` feature) | debug key | `app/build/outputs/apk/studio/app-studio.apk` |
| `studio` + `-PstudioChecks` | yes | yes | debug key | checks APK (development only) |
| `studioRc` | **no** | no | debug key (local testing only) | `app/build/outputs/apk/studioRc/app-studioRc.apk` |
| `studioRelease` | **no** | no | **unsigned** (owner signs) | `app/build/outputs/apk/studioRelease/app-studioRelease-unsigned.apk` |
| `release` | no | no | unsigned lab build | not a Studio release |

All Studio build types use application id `dev.hierarchos.unified.studio`,
versionCode 30005, versionName 0.3.0-rc.5, manifest `src/studio/AndroidManifest.xml`
(label "Hierarchos Studio") and the `build/studio/jni` native directory.
`studioRc`/`studioRelease` exclude `src/studioCheck` and the diagnostics feature.
Release lint is enabled (`checkReleaseBuilds = true`, `abortOnError = true`) for
the rc.5 variants. Verify an APK with `aapt dump badging`,
`apksigner verify --print-certs`, and by comparing the embedded
`lib/arm64-v8a/libhierarchos_android.so` SHA-256 with the production native hash
(`a682ba12833b2b1da1cc266a5a447cbde634a045157f63adf35fef0e5f8ee81e` for this
candidate).

### Production native for this candidate

The production native for rc.3 through rc.5 is
`a682ba12833b2b1da1cc266a5a447cbde634a045157f63adf35fef0e5f8ee81e`
(40,325,416 bytes), built from committed rc.3 source (commit
`4c34cafe`; native source is unchanged in rc.4 and rc.5): the tied shared LM head AdamW gradient accumulation is
dispatched in bounded 1D ranges on Android with the new
`gradient_accumulate_range.spv` shader (`558395eb...`, in
`validation/training_shader_manifest.json`). All rc.3 APKs embed this exact
native; diagnostic/check code is excluded from production builds. The complete
frozen numerical campaign was re-run on these exact bytes (strict 77 PASS + 6
frozen UNSUPPORTED, 83/83 profiles, 7091/7091 comparisons; key 811/811;
acceptance 1298/1298; full-extra 176/176; joint-image 328/328; probe 406/406;
extended 2361/2361; fresh inference 238/238; joint-extra 8/8; switch 87/87
exact; continuity bits and values equal).

A controlled repeat build of the rc.3/rc.4 source (HEAD `4c34cafe...`) on
2026-12-29 touched `hierarchos-vulkan/src/lib.rs` and
`hierarchos-android/native/src/lib.rs` to force recompilation, then rebuilt
with the pinned toolchain, NDK `26.1.10909125`, `Cargo.lock`, features `studio`
and target `aarch64-linux-android` (`cargo build --locked --offline -j2`). The
output was byte-identical: `a682ba12...`, 40,325,416 bytes, cargo exit 0,
659.8 s on this host (`prior_match=True`). Scope: two builds on the same
machine; not cross-machine reproducibility. A prior rc.2 native (`2ba5d0fd...`)
was likewise reproduced byte-for-byte. If you build native bytes that differ
from `a682ba12...`, run the full frozen numerical campaign
(`max_abs_exclusive=2e-7`, `rtol=0`) before use.

### Sanitized public source note

The development helper `scripts/android/build.py` is not used by the
production build path. It references optional validation material that is not
included in the sanitized public source tree. Use `scripts/build-production.ps1`
for all production Android, Desktop and CLI builds.

### Authoritative path-remapped production build

Use `scripts/build-production.ps1` for production artifacts. It builds the
Android native library, APKs, Desktop Studio executable and native CLI with
one path-remapping configuration and writes a sanitized `build-summary.json`
with artifact SHA-256 values.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-production.ps1 `
  -OutputDir C:\out -AndroidHome $env:ANDROID_HOME `
  -JavaHome $env:JAVA_HOME -GradleUserHome C:\gradle-cache
```

Optional `-Targets` values are `all` (default), `android-native`,
`android-apks`, `desktop` and `cli`. The script requires an offline Cargo
registry, the pinned NDK/JDK, a warm Gradle cache and a JDK 17 or Android
Studio JBR. The extracted source path must not contain spaces. It applies
Rust `--remap-path-prefix`, NDK clang `-ffile-prefix-map` and MSVC
`/experimental:deterministic /pathmap` so production binaries contain
portable source locations instead of absolute build-machine paths. The
Desktop and CLI release profile environment (`LTO=off`, `codegen-units=16`,
`opt-level=2`, with `hierarchos-vulkan` at `opt-level=1` and
`codegen-units=128`) and the Android `studio` feature debug-profile
configuration are unchanged from v0.3.0-rc.9.

### Signing

Do not commit keystores or passwords. The owner creates a release keystore
outside the repository and outside packaged evidence, configures a signing
config locally (or signs the unsigned APK with `apksigner` outside the repo),
and verifies the certificate is not the debug certificate. Do not label a
debug-signed `studio`/`studioRc` APK as public-distribution ready.

## Projection screening (diagnostics only)

`blocked32x32` projection selection and forward probe are compiled only under
the `diagnostics` feature (`transformer.rs`, `projection_forward_probe.rs`,
`transformer_train.rs`). Production builds keep the automatic projection route.
Dual-platform screening results (Adreno 830 and host RDNA3) were not
promoted; neither platform is claimed. The older standalone projection
benchmark remains outside the production crates and is not distributed.

## Numerical qualification

If production native bytes change, the complete frozen numerical campaign must
be re-run (`max_abs_exclusive=2e-7`, `rtol=0`, no tolerance relaxation). If the
production native hash is exactly `a682ba12...`, the rc.3 campaign evidence
remains valid by exact hash identity for rc.4 and rc.5 (unchanged native). See
`RELEASE_NOTES_v0.3.0-rc.5.md` and `CHANGELOG.md`.
