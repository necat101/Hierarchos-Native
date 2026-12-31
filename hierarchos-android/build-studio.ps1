param([switch]$Checks)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
if (!$env:ANDROID_HOME) { $env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk" }
if (!$env:JAVA_HOME) { $env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr" }
$llvm = "$env:ANDROID_HOME\ndk\26.1.10909125\toolchains\llvm\prebuilt\windows-x86_64\bin"
$env:CC_aarch64_linux_android = "$llvm\aarch64-linux-android30-clang.cmd"
$env:CXX_aarch64_linux_android = "$llvm\aarch64-linux-android30-clang++.cmd"
$env:AR_aarch64_linux_android = "$llvm\llvm-ar.exe"
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $env:CC_aarch64_linux_android
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-Clink-arg=-Wl,-z,max-page-size=16384"
$env:CARGO_TARGET_DIR = "$PSScriptRoot\build\rust"
$env:GRADLE_USER_HOME = "$PSScriptRoot\build\gradle-home"
$env:RUSTC_WRAPPER = "$env:CARGO_TARGET_DIR\arm64.exe"
Push-Location $root
try {
    if (!(Test-Path $env:RUSTC_WRAPPER)) {
        New-Item -ItemType Directory -Force $env:CARGO_TARGET_DIR | Out-Null
        rustc --edition 2021 scripts/android/arm64.rs -o $env:RUSTC_WRAPPER
        if ($LASTEXITCODE) {throw "ARM64 wrapper build failed"}
    }
    $nativeFeatures = if ($Checks) { "studio,diagnostics" } else { "studio" }
    cargo build --locked --offline -j2 --target aarch64-linux-android --manifest-path hierarchos-android/native/Cargo.toml --features $nativeFeatures
    if ($LASTEXITCODE) {throw "Native build failed"}
    $dest = "$PSScriptRoot\build\studio\jni\arm64-v8a"
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    Copy-Item "$env:CARGO_TARGET_DIR\aarch64-linux-android\debug\libhierarchos_android.so" $dest
    Set-Location $PSScriptRoot
    $options = @("--offline", "--no-daemon", "--max-workers=1", ":app:assembleStudio")
    if ($Checks) { $options += "-PstudioChecks" }
    # Repack from a fresh generated output to avoid holes left by replacing
    # the large uncompressed native library in an incremental APK.
    $output = Join-Path $PSScriptRoot 'app\build\outputs\apk\studio\app-studio.apk'
    if (Test-Path -LiteralPath $output -PathType Leaf) { Remove-Item -LiteralPath $output }
    & .\gradlew.bat @options
    if ($LASTEXITCODE) {throw "APK packaging failed"}
    Get-FileHash "$dest\libhierarchos_android.so","app\build\outputs\apk\studio\app-studio.apk"
} finally {Pop-Location}

