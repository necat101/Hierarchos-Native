#requires -Version 5.1
<#
.SYNOPSIS
Authoritative production build configuration for Hierarchos Studio v0.3.0.

.DESCRIPTION
Builds the Android production native library, Android Studio APKs, Windows
Desktop Studio executable and Windows native CLI from one source tree with
portable source locations. The script remaps Rust source locations with
--remap-path-prefix, NDK clang C/C++ locations with -ffile-prefix-map, and
MSVC C/C++ locations with /experimental:deterministic /pathmap.

The build path must not contain spaces because Cargo passes target-specific
RUSTFLAGS as a whitespace-separated string.

All outputs are written under -OutputDir. A sanitized build-summary.json is
written with artifact hashes. Optimization levels and floating-point semantics
match the established production configuration.

.PARAMETER Targets
One or more of: all, android-native, android-apks, desktop, cli.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-production.ps1 `
  -OutputDir C:\out -GradleUserHome C:\gradle-cache
#>
[CmdletBinding()]
param(
    [string]$SourceRoot = "",
    [Parameter(Mandatory = $true)][string]$OutputDir,
    [ValidateSet("all", "android-native", "android-apks", "desktop", "cli")]
    [string[]]$Targets = @("all"),
    [string]$AndroidHome = "",
    [string]$JavaHome = "",
    [string]$GradleUserHome = "",
    [string]$CargoHome = "",
    [string]$RustupHome = "",
    [int]$Jobs = 1,
    [switch]$SkipLint
)

$ErrorActionPreference = "Stop"

function Resolve-FullPath([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { throw "Path is required" }
    return [System.IO.Path]::GetFullPath($Path).TrimEnd('\', '/')
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Invoke-Tool([string]$Exe, [string[]]$ToolArgs, [string]$WorkingDirectory) {
    Push-Location -LiteralPath $WorkingDirectory
    try {
        & $Exe @ToolArgs
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($code -ne 0) {
        throw "$Exe failed with exit code $code"
    }
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrWhiteSpace($SourceRoot)) {
    $SourceRoot = Split-Path -Parent $scriptDir
}
$SourceRoot = Resolve-FullPath $SourceRoot
if (!(Test-Path -LiteralPath (Join-Path $SourceRoot "hierarchos-android"))) {
    throw "SourceRoot does not contain hierarchos-android: $SourceRoot"
}
$OutputDir = Resolve-FullPath $OutputDir
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
if ($Jobs -lt 1) { throw "Jobs must be at least 1" }

$userHome = $env:USERPROFILE
if ([string]::IsNullOrWhiteSpace($AndroidHome)) {
    if (![string]::IsNullOrWhiteSpace($env:ANDROID_HOME)) { $AndroidHome = $env:ANDROID_HOME }
    elseif (![string]::IsNullOrWhiteSpace($env:ANDROID_SDK_ROOT)) { $AndroidHome = $env:ANDROID_SDK_ROOT }
    else { $AndroidHome = Join-Path $env:LOCALAPPDATA "Android\Sdk" }
}
if ([string]::IsNullOrWhiteSpace($JavaHome)) {
    if (![string]::IsNullOrWhiteSpace($env:JAVA_HOME)) { $JavaHome = $env:JAVA_HOME }
    elseif (Test-Path -LiteralPath "C:\Program Files\Android\Android Studio\jbr") {
        $JavaHome = "C:\Program Files\Android\Android Studio\jbr"
    } else { throw "Set -JavaHome or JAVA_HOME (JDK 17 or Android Studio JBR)" }
}
if ([string]::IsNullOrWhiteSpace($CargoHome)) {
    if (![string]::IsNullOrWhiteSpace($env:CARGO_HOME)) { $CargoHome = $env:CARGO_HOME }
    else { $CargoHome = Join-Path $userHome ".cargo" }
}
if ([string]::IsNullOrWhiteSpace($RustupHome)) {
    if (![string]::IsNullOrWhiteSpace($env:RUSTUP_HOME)) { $RustupHome = $env:RUSTUP_HOME }
    else { $RustupHome = Join-Path $userHome ".rustup" }
}
if ([string]::IsNullOrWhiteSpace($GradleUserHome)) {
    if (![string]::IsNullOrWhiteSpace($env:GRADLE_USER_HOME)) { $GradleUserHome = $env:GRADLE_USER_HOME }
    elseif (Test-Path -LiteralPath (Join-Path $SourceRoot "hierarchos-android\build\gradle-home")) {
        $GradleUserHome = Join-Path $SourceRoot "hierarchos-android\build\gradle-home"
    } else { $GradleUserHome = Join-Path $userHome ".gradle" }
}
$AndroidHome = Resolve-FullPath $AndroidHome
$JavaHome = Resolve-FullPath $JavaHome
$GradleUserHome = Resolve-FullPath $GradleUserHome
$CargoHome = Resolve-FullPath $CargoHome
$RustupHome = Resolve-FullPath $RustupHome

$androidDir = Join-Path $SourceRoot "hierarchos-android"
$gradleText = Get-Content -Raw -LiteralPath (Join-Path $androidDir "app\build.gradle.kts")
if ($gradleText -notmatch 'versionCode\s*=\s*(\d+)') { throw "Cannot read versionCode" }
$versionCode = $Matches[1]
if ($gradleText -notmatch 'versionName\s*=\s*"([^"]+)"') { throw "Cannot read versionName" }
$versionName = $Matches[1]

# General-to-specific order. Rustc applies the last matching remap prefix.
$remaps = New-Object System.Collections.Generic.List[object]
function Add-Remap([string]$Path, [string]$Replacement) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    $full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\', '/')
    foreach ($variant in @($full, $full.Replace('\', '/'))) {
        if ($variant -and -not ($remaps | Where-Object { $_.From -ceq $variant })) {
            $remaps.Add([pscustomobject]@{ From = $variant; To = $Replacement; Length = $variant.Length })
        }
    }
}

Add-Remap $userHome "home"
Add-Remap $CargoHome "cargo"
Add-Remap (Join-Path $CargoHome "registry") "cargo\registry"
Add-Remap (Join-Path $CargoHome "git") "cargo\git"
Add-Remap $RustupHome "rust"
if (![string]::IsNullOrWhiteSpace($env:TEMP)) { Add-Remap $env:TEMP "tmp" }
if (![string]::IsNullOrWhiteSpace($env:TMP)) { Add-Remap $env:TMP "tmp" }
if (![string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
    Add-Remap (Join-Path $env:LOCALAPPDATA "Temp") "tmp"
}
Add-Remap $AndroidHome "android-sdk"
Add-Remap $SourceRoot "hierarchos-native"

$sortedRemaps = @($remaps | Sort-Object -Property Length)
foreach ($m in $sortedRemaps) {
    if ($m.From -match '\s') {
        throw "Build or dependency path contains whitespace, which Cargo cannot parse in RUSTFLAGS: $($m.From)"
    }
}

$rustRemapArgs = @($sortedRemaps | ForEach-Object { "--remap-path-prefix=$($_.From)=$($_.To)" })
$androidCflags = @($sortedRemaps | ForEach-Object { "-ffile-prefix-map=$($_.From)=$($_.To)" })
$msvcFlags = @("/experimental:deterministic")
foreach ($m in $sortedRemaps) {
    $msvcFlags += "/pathmap:$($m.From)=$($m.To)"
}

Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
Remove-Item Env:RUSTC_WRAPPER -ErrorAction SilentlyContinue
$rustFlagsString = ($rustRemapArgs -join ' ')
$env:CARGO_NET_OFFLINE = "true"
# Cargo ignores target-specific RUSTFLAGS when the global RUSTFLAGS variable
# is set. Keep the global variable unset during cross-compilation and use
# CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS for the Android target; the
# Desktop/CLI phase below sets the global variable for host builds.
Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
$env:CFLAGS_aarch64_linux_android = ($androidCflags -join ' ')
$env:CXXFLAGS_aarch64_linux_android = ($androidCflags -join ' ')
$env:CFLAGS_x86_64_pc_windows_msvc = ($msvcFlags -join ' ')
$env:CXXFLAGS_x86_64_pc_windows_msvc = ($msvcFlags -join ' ')
$env:ANDROID_HOME = $AndroidHome
$env:JAVA_HOME = $JavaHome
$env:GRADLE_USER_HOME = $GradleUserHome

$wantAll = $Targets -contains "all"
$doApks = $wantAll -or ($Targets -contains "android-apks")
$doNative = $wantAll -or $doApks -or ($Targets -contains "android-native")
$doDesktop = $wantAll -or ($Targets -contains "desktop")
$doCli = $wantAll -or ($Targets -contains "cli")

$artifacts = [ordered]@{}
$commands = New-Object System.Collections.Generic.List[string]

function Register-Artifact([string]$Name, [string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) { throw "Missing expected artifact: $Path" }
    $artifacts[$Name] = [ordered]@{ sha256 = Get-Sha256 $Path; bytes = (Get-Item -LiteralPath $Path).Length }
}

if ($doNative) {
    $ndk = Join-Path $AndroidHome "ndk\26.1.10909125"
    $hostTag = if ($env:OS -eq "Windows_NT") { "windows-x86_64" } else { "linux-x86_64" }
    $llvmBin = Join-Path $ndk "toolchains\llvm\prebuilt\$hostTag\bin"
    $cmdExt = if ($env:OS -eq "Windows_NT") { ".cmd" } else { "" }
    $exeExt = if ($env:OS -eq "Windows_NT") { ".exe" } else { "" }
    $cc = Join-Path $llvmBin ("aarch64-linux-android30-clang" + $cmdExt)
    $cxx = Join-Path $llvmBin ("aarch64-linux-android30-clang++" + $cmdExt)
    if (!(Test-Path -LiteralPath $cc)) { throw "Pinned NDK clang not found: $cc" }

    $androidTargetDir = Join-Path $androidDir "build\rust"
    New-Item -ItemType Directory -Force -Path $androidTargetDir | Out-Null
    $wrapper = Join-Path $androidTargetDir ("arm64" + $exeExt)
    Invoke-Tool "rustc" @("--edition", "2021", (Join-Path $SourceRoot "scripts\android\arm64.rs"), "-o", $wrapper) $SourceRoot

    $env:CC_aarch64_linux_android = $cc
    $env:CXX_aarch64_linux_android = $cxx
    $env:AR_aarch64_linux_android = Join-Path $llvmBin ("llvm-ar" + $exeExt)
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $cc
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-Clink-arg=-Wl,-z,max-page-size=16384 " + $rustFlagsString
    $env:CARGO_TARGET_DIR = $androidTargetDir
    $env:RUSTC_WRAPPER = $wrapper
    $env:RUST_MIN_STACK = "134217728"

    $nativeArgs = @(
        "build", "--locked", "--offline", "-j", "$Jobs",
        "--target", "aarch64-linux-android",
        "--manifest-path", (Join-Path $androidDir "native\Cargo.toml"),
        "--features", "studio"
    )
    Invoke-Tool "cargo" $nativeArgs $SourceRoot
    $commands.Add("cargo build --locked --offline -j $Jobs --target aarch64-linux-android --manifest-path hierarchos-android/native/Cargo.toml --features studio")

    $so = Join-Path $androidTargetDir "aarch64-linux-android\debug\libhierarchos_android.so"
    Register-Artifact "android/libhierarchos_android.so" $so

    $readelf = Join-Path $llvmBin ("llvm-readelf" + $exeExt)
    $elfHeader = & $readelf -h -d -l --wide $so 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -or $elfHeader -notmatch "AArch64" -or $elfHeader -notmatch "ELF64") {
        throw "Production native is not an AArch64 ELF64 library"
    }
    foreach ($line in ($elfHeader -split "`r?`n")) {
        if ($line.Trim().StartsWith("LOAD ")) {
            $parts = ($line.Trim() -split '\s+')
            if ([Convert]::ToInt64($parts[-1], 16) -lt 16384) {
                throw "Production native has an ELF LOAD segment below 16 KiB alignment"
            }
        }
    }
    $nm = Join-Path $llvmBin ("llvm-nm" + $exeExt)
    $exports = & $nm -D --defined-only $so 2>&1 | Out-String
    foreach ($method in @("run", "cancel", "progress")) {
        if ($exports -notmatch ("Java_dev_hierarchos_unified_Native_" + $method + "\b")) {
            throw "Missing JNI export Native.$method"
        }
    }
    # The established production Android profile keeps debug assertions enabled
    # ([profile.dev] opt-level=3, debug=0, incremental=false; debug-assertions
    # remains true). The frozen Android qualification runner links to this
    # export, as it did for RC.9 and earlier candidates. The test-only
    # diagnostics feature remains disabled.
    if ($exports -notmatch "hierarchos_qualify") {
        throw "Production native is missing the frozen qualification launcher export"
    }

    $androidOut = Join-Path $OutputDir "android"
    New-Item -ItemType Directory -Force -Path $androidOut | Out-Null
    $outSo = Join-Path $androidOut "libhierarchos_android.so"
    Copy-Item -LiteralPath $so -Destination $outSo -Force
    $jniDir = Join-Path $androidDir "build\studio\jni\arm64-v8a"
    New-Item -ItemType Directory -Force -Path $jniDir | Out-Null
    Copy-Item -LiteralPath $so -Destination (Join-Path $jniDir "libhierarchos_android.so") -Force
    Register-Artifact "android/libhierarchos_android.so" $outSo
}

if ($doApks) {
    $gradlew = Join-Path $androidDir $(if ($env:OS -eq "Windows_NT") { "gradlew.bat" } else { "gradlew" })
    if (!(Test-Path -LiteralPath $gradlew)) { throw "Missing Gradle wrapper: $gradlew" }
    $rcApk = Join-Path $androidDir "app\build\outputs\apk\studioRc\app-studioRc.apk"
    $relApk = Join-Path $androidDir "app\build\outputs\apk\studioRelease\app-studioRelease-unsigned.apk"
    $checksApk = Join-Path $androidDir "app\build\outputs\apk\studio\app-studio.apk"
    foreach ($p in @($rcApk, $relApk, $checksApk)) {
        if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force }
    }
    $gradleBase = @("--offline", "--no-daemon", "--max-workers=1")
    Invoke-Tool $gradlew ($gradleBase + @(":app:assembleStudioRc", ":app:assembleStudioRelease")) $androidDir
    $commands.Add("gradlew --offline --no-daemon --max-workers=1 :app:assembleStudioRc :app:assembleStudioRelease")
    Invoke-Tool $gradlew ($gradleBase + @("-PstudioChecks", ":app:assembleStudio")) $androidDir
    $commands.Add("gradlew --offline --no-daemon --max-workers=1 -PstudioChecks :app:assembleStudio")
    if (!$SkipLint) {
        Invoke-Tool $gradlew ($gradleBase + @(":app:lintStudioRc")) $androidDir
        $commands.Add("gradlew --offline --no-daemon --max-workers=1 :app:lintStudioRc")
    }
    $androidOut = Join-Path $OutputDir "android"
    New-Item -ItemType Directory -Force -Path $androidOut | Out-Null
    $rcOut = Join-Path $androidOut "Hierarchos-Studio-$versionName-test-debugkey.apk"
    $relOut = Join-Path $androidOut "Hierarchos-Studio-$versionName-release-unsigned.apk"
    $checksOut = Join-Path $androidOut "Hierarchos-Studio-$versionName-checks-validation-only.apk"
    Copy-Item -LiteralPath $rcApk -Destination $rcOut -Force
    Copy-Item -LiteralPath $relApk -Destination $relOut -Force
    Copy-Item -LiteralPath $checksApk -Destination $checksOut -Force
    Register-Artifact "android/Hierarchos-Studio-$versionName-test-debugkey.apk" $rcOut
    Register-Artifact "android/Hierarchos-Studio-$versionName-release-unsigned.apk" $relOut
    Register-Artifact "android/Hierarchos-Studio-$versionName-checks-validation-only.apk" $checksOut
    foreach ($lint in @("lint-results-studioRc.txt", "lint-results-studioRc.xml")) {
        $lintSrc = Join-Path $androidDir "app\build\reports\$lint"
        if (Test-Path -LiteralPath $lintSrc) {
            $lintOut = Join-Path $androidOut $lint
            Copy-Item -LiteralPath $lintSrc -Destination $lintOut -Force
            Register-Artifact "android/$lint" $lintOut
        }
    }
}

if ($doDesktop -or $doCli) {
    $env:CARGO_PROFILE_RELEASE_LTO = "off"
    $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
    $env:CARGO_PROFILE_RELEASE_OPT_LEVEL = "2"
    Remove-Item Env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS -ErrorAction SilentlyContinue
    Remove-Item Env:RUSTC_WRAPPER -ErrorAction SilentlyContinue
    $env:RUSTFLAGS = $rustFlagsString
    $windowsOut = Join-Path $OutputDir "windows"
    New-Item -ItemType Directory -Force -Path $windowsOut | Out-Null
    if ($doDesktop) {
        $guiDir = Join-Path $SourceRoot "hierarchos-gui"
        $env:CARGO_TARGET_DIR = Join-Path $guiDir "target"
        $guiArgs = @(
            "build", "--locked", "--offline", "--release", "-j", "$Jobs",
            "--manifest-path", (Join-Path $guiDir "Cargo.toml"),
            "--bin", "hierarchos-studio",
            "--config", "profile.release.package.hierarchos-vulkan.opt-level=1",
            "--config", "profile.release.package.hierarchos-vulkan.codegen-units=128"
        )
        Invoke-Tool "cargo" $guiArgs $SourceRoot
        $commands.Add("cargo build --locked --offline --release -j $Jobs --manifest-path hierarchos-gui/Cargo.toml --bin hierarchos-studio --config profile.release.package.hierarchos-vulkan.opt-level=1 --config profile.release.package.hierarchos-vulkan.codegen-units=128")
        $exe = Join-Path $guiDir "target\release\hierarchos-studio.exe"
        $outExe = Join-Path $windowsOut "hierarchos-studio.exe"
        Copy-Item -LiteralPath $exe -Destination $outExe -Force
        Register-Artifact "windows/hierarchos-studio.exe" $outExe
    }
    if ($doCli) {
        $cliDir = Join-Path $SourceRoot "hierarchos-native-cli"
        $env:CARGO_TARGET_DIR = Join-Path $cliDir "target"
        $cliArgs = @(
            "build", "--locked", "--offline", "--release", "-j", "$Jobs",
            "--manifest-path", (Join-Path $cliDir "Cargo.toml"),
            "--bin", "hierarchos-native-cli",
            "--config", "profile.release.package.hierarchos-vulkan.opt-level=1",
            "--config", "profile.release.package.hierarchos-vulkan.codegen-units=128"
        )
        Invoke-Tool "cargo" $cliArgs $SourceRoot
        $commands.Add("cargo build --locked --offline --release -j $Jobs --manifest-path hierarchos-native-cli/Cargo.toml --bin hierarchos-native-cli --config profile.release.package.hierarchos-vulkan.opt-level=1 --config profile.release.package.hierarchos-vulkan.codegen-units=128")
        $exe = Join-Path $cliDir "target\release\hierarchos-native-cli.exe"
        $outExe = Join-Path $windowsOut "hierarchos-native-cli.exe"
        Copy-Item -LiteralPath $exe -Destination $outExe -Force
        Register-Artifact "windows/hierarchos-native-cli.exe" $outExe
    }
}

$summary = [ordered]@{
    schema = "hierarchos-production-build-summary-v1"
    atUtc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    versionCode = $versionCode
    versionName = $versionName
    jobs = $Jobs
    rustc = (& rustc --version)
    cargo = (& cargo --version)
    canonicalPrefixes = @($sortedRemaps | ForEach-Object { $_.To } | Select-Object -Unique)
    remapPrefixCount = $sortedRemaps.Count
    commands = @($commands)
    artifacts = $artifacts
}
$summaryPath = Join-Path $OutputDir "build-summary.json"
$json = $summary | ConvertTo-Json -Depth 8
[System.IO.File]::WriteAllText($summaryPath, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))
Write-Output "build-summary=$summaryPath"
foreach ($name in $artifacts.Keys) {
    Write-Output ("artifact=" + $name + " sha256=" + $artifacts[$name].sha256 + " bytes=" + $artifacts[$name].bytes)
}
