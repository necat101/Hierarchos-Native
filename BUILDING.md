# Building Hierarchos Native and Studio

## Tooling

- Rust toolchain with the targets you need (Windows `x86_64-pc-windows-msvc`;
  Android `aarch64-linux-android`), Cargo offline registry with the locked
  dependencies.
- Windows: MSVC toolchain/linker, Vulkan SDK (`glslc` only when shaders change)
  and a Vulkan 1.x driver for runtime testing.
- Android: Android SDK (compileSdk 35), NDK `26.1.10909125`, JDK 17 (Android
  Studio JBR works) and a Gradle wrapper with a warm offline cache.
- Python is only used by helper scripts and packaging; the runtime does not use
  Python.

The extracted source path must not contain spaces because Cargo passes
target-specific flags as a whitespace-separated string.

## Authoritative production build

Use `scripts/build-production.ps1` for production artifacts. It builds the
Android native library, Android Studio APKs, Windows Desktop Studio executable
and Windows native CLI with one path-remapping configuration and writes a
sanitized `build-summary.json` with artifact SHA-256 values.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-production.ps1 `
  -OutputDir C:\out -AndroidHome $env:ANDROID_HOME `
  -JavaHome $env:JAVA_HOME -GradleUserHome C:\gradle-cache
```

Optional `-Targets` values are `all` (default), `android-native`,
`android-apks`, `desktop` and `cli`. `-Jobs` defaults to 1. The script requires
an offline Cargo registry, the pinned NDK/JDK, a warm Gradle cache and a JDK 17
or Android Studio JBR.

The script applies Rust `--remap-path-prefix`, NDK clang
`-ffile-prefix-map` and MSVC `/experimental:deterministic /pathmap` so
production binaries contain portable source locations instead of absolute
build-machine paths. Optimization and floating-point semantics match the
established production configuration:

- Rust release profile for Desktop/CLI: `LTO=off`, `codegen-units=16`,
  `opt-level=2`, with `hierarchos-vulkan` at `opt-level=1` and
  `codegen-units=128`.
- Android native: `--target aarch64-linux-android --features studio` with the
  established Studio debug-profile configuration (`opt-level=3`, debug
  assertions enabled).

Outputs under `-OutputDir`: `android/` (native library, test APK, unsigned
release APK, checks-only APK, lint reports) and `windows/` (Desktop executable
and CLI).

## Desktop and CLI (manual commands)

From the repository root, with the release profile environment set:

```powershell
$env:CARGO_PROFILE_RELEASE_LTO='off'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS='16'
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL='2'
cargo build --locked --offline --release -j1 --manifest-path hierarchos-gui/Cargo.toml `
  --bin hierarchos-studio `
  --config profile.release.package.hierarchos-vulkan.opt-level=1 `
  --config profile.release.package.hierarchos-vulkan.codegen-units=128
cargo build --locked --offline --release -j1 --manifest-path hierarchos-native-cli/Cargo.toml `
  --bin hierarchos-native-cli `
  --config profile.release.package.hierarchos-vulkan.opt-level=1 `
  --config profile.release.package.hierarchos-vulkan.codegen-units=128
```

Outputs are `hierarchos-gui/target/release/hierarchos-studio.exe` and
`hierarchos-native-cli/target/release/hierarchos-native-cli.exe`. Keep `-j1`
on machines that must stay responsive.

## Android

The authoritative script builds the native library and APKs. For manual
development builds from `hierarchos-android/`:

```powershell
.\build-studio.ps1              # debug Studio APK
.\build-studio.ps1 -Checks      # checks/diagnostics APK (development only)
```

`build-studio.ps1` builds the native library with Cargo (offline, bounded
jobs, shared target) and runs `gradlew.bat --offline --no-daemon
--max-workers=1 :app:assembleStudio`. The release and release-candidate build
types use the same prebuilt native copy:

```powershell
$env:JAVA_HOME="C:\Program Files\Android\Android Studio\jbr"
$env:GRADLE_USER_HOME="$PWD\build\gradle-home"
.\gradlew.bat --offline --no-daemon --max-workers=1 :app:assembleStudioRc :app:assembleStudioRelease
```

| Build type | Debuggable | Checks | Signing | Output APK |
|---|---|---|---|---|
| `studio` | yes | no (`studio` feature) | debug key | `app/build/outputs/apk/studio/app-studio.apk` |
| `studio` + `-PstudioChecks` | yes | yes | debug key | checks APK (development only) |
| `studioRc` | no | no | debug key (local testing only) | `app/build/outputs/apk/studioRc/app-studioRc.apk` |
| `studioRelease` | no | no | unsigned (owner signs) | `app/build/outputs/apk/studioRelease/app-studioRelease-unsigned.apk` |

Studio build types use application id `dev.hierarchos.unified.studio`,
manifest `src/studio/AndroidManifest.xml` (label "Hierarchos Studio") and the
`build/studio/jni` native directory. `studioRc`/`studioRelease` exclude
`src/studioCheck` and the diagnostics feature. Release lint is enabled
(`checkReleaseBuilds = true`, `abortOnError = true`). The v0.3.0 release uses
`versionName` `0.3.0` and `versionCode` `30013` (read from
`app/build.gradle.kts`). Verify the public APK with `aapt dump badging`,
`apksigner verify --print-certs`, and by
comparing the embedded `lib/arm64-v8a/libhierarchos_android.so` SHA-256 with the
production native hash. Confirm that the signer is the owner release
certificate, not the debug certificate (`316501e3...`).

## Native provenance and numerical contract

The v0.3.0 production Android native is the rc.12 rebuild that corrected FP32
training memory accounting and includes the reserve and refusal diagnostics
changes; its exact bytes are unchanged in v0.3.0: SHA-256
`e9c3e437f8c641346ae565edab281c8c751dff5d67222693d3db3dd34e11c123`,
40,402,072 bytes. The frozen Android numerical campaign was re-run against
these exact bytes by hash identity: strict 7,091/7,091; key 811/811; acceptance
1,298/1,298; full-extra 176/176; joint-image 328/328; probe 406/406; extended
2,361/2,361; fresh inference 238/238; joint-extra 8/8; switch 87/87 exact;
continuity equal; shader provenance 847 identical; negative controls pass.
The v0.3.0 release APK (versionCode 30013) embeds these exact bytes and is
signed with the owner-controlled release key.

If you build production native bytes that differ from `e9c3e437…`, run the
full frozen numerical campaign before use. The strict contract is
`max_abs < 2e-7`, `rtol = 0`; never relax it.

The Windows Desktop executable and Windows CLI were rebuilt in rc.12 because
the shared memory estimator and Desktop data shaping changed; their exact bytes
are unchanged in v0.3.0. The release notes record the hashes.

## Reproducibility

- **Source provenance**: binaries are built from the public source archive at
  the recorded commit and tree; source manifests and hashes are recorded in the
  release package.
- **Same-path reproducibility**: same-path byte reproducibility was verified on
  earlier candidates. The v0.3.0 production native was built once for rc.12 and
  its bytes are unchanged. The build procedure is path-remapped
  (`scripts/build-production.ps1`).
- **Cross-directory raw-byte equality**: not guaranteed and not required. Cargo
  path-seeds `-C metadata` for path-dependent non-workspace packages, which
  changes symbol-hash suffixes and layout; MSVC PE files also embed a link
  timestamp and PDB GUID. Generated code and numerical behavior are validated
  separately.

Do not build from a directory whose path contains spaces. Do not treat a
locally rebuilt binary with a different hash as the qualified production
native without repeating numerical qualification.

## Signing

Do not commit keystores or passwords. The v0.3.0 public Android APK is signed
with an owner-controlled release key stored outside the repository and outside
packaged evidence. To sign a new build, sign the unsigned `studioRelease` APK
(for example with `apksigner`) and verify that the certificate is the owner
release certificate, not the debug certificate. Do not label a debug-signed
`studio`/`studioRc` APK as public-distribution ready. Before changing signing
identity on a device with existing data, read `MIGRATION_GUIDE.md`.
