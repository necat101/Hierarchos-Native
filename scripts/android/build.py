"""One-worker arm64 build. No ADB or installation operations."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/android"))
import package_evidence

APP = ROOT / "hierarchos-android"
BUILD = APP / "build"
WINDOWS = os.name == "nt"
TARGET = "aarch64-linux-android"
ABI = "arm64-v8a"
SO = "libhierarchos_android.so"
SOURCE = "6c8bda393b0919facd607c35e0eaa78fde267624551d1de4df470874e85eafb1"
MODULE = "17f94cba499de76bc16e84f09752aafc879549cbaeb1c653ad7558b044ba6ec9"
FLAGS = ["-fshader-stage=compute", "--target-env=vulkan1.1", "-O"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def output(*args):
    return sp.check_output(args, cwd=ROOT, text=True).strip()


def dump(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf8", newline="\n"
    )


def sdk():
    home = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    check(home, "Set ANDROID_HOME")
    return Path(home)


def diagnostic_build():
    flag = os.environ.get("HIERARCHOS_DIAGNOSTIC", "0")
    check(flag in ("0", "1"), "Expected HIERARCHOS_DIAGNOSTIC=0 or 1")
    return flag == "1"


def verify_evidence(mode, data, library, matrix):
    runner = BUILD / "staged" / mode / "qualify"
    package_evidence.verify(
        mode, diagnostic_build(), data, sha(library),
        sha(runner.read_bytes()) if mode == "debug" else None,
        matrix, output("git", "rev-parse", "HEAD"),
    )


def native(mode):
    matrix = package_evidence.expected_asset(mode, diagnostic_build())
    ndk = sdk() / "ndk/26.1.10909125"
    host = "windows-x86_64" if WINDOWS else "linux-x86_64"
    llvm = ndk / "toolchains/llvm/prebuilt" / host / "bin"
    exe = ".exe" if WINDOWS else ""
    cc = llvm / (TARGET + "30-clang" + (".cmd" if WINDOWS else ""))
    cxx = llvm / (TARGET + "30-clang++" + (".cmd" if WINDOWS else ""))
    check(cc.is_file(), f"Install the pinned NDK at {ndk}")
    target = BUILD / "rust"
    target.mkdir(parents=True, exist_ok=True)
    wrapper = target / ("arm64" + exe)
    sp.run(
        ["rustc", "--edition", "2021", "scripts/android/arm64.rs", "-o", wrapper],
        check=True,
    )
    env = dict(
        os.environ,
        RUSTC_WRAPPER=str(wrapper),
        CARGO_TARGET_DIR=str(target),
        CC_aarch64_linux_android=str(cc),
        CXX_aarch64_linux_android=str(cxx),
        AR_aarch64_linux_android=str(llvm / ("llvm-ar" + exe)),
        CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=str(cc),
        CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-Clink-arg=-Wl,-z,max-page-size=16384",
    )
    src = APP / "native/shaders/silu_mul.comp"
    spv = src.with_suffix(".spv")
    check(
        sha(src.read_bytes()) == SOURCE and sha(spv.read_bytes()) == MODULE,
        "SiLU probe changed",
    )
    sp.run(
        [
            ndk / "shader-tools" / host / ("spirv-val" + exe),
            "--target-env",
            "vulkan1.1",
            spv,
        ],
        check=True,
    )
    compiler = os.environ.get("HIERARCHOS_GLSLC")
    probe = dict(source=SOURCE, module=MODULE, flags=FLAGS, rebuild="NOT RUN")
    if compiler:
        rebuilt = target / "silu_mul.spv"
        sp.run([compiler, *FLAGS, src, "-o", rebuilt], check=True)
        check(
            rebuilt.read_bytes() == spv.read_bytes(),
            "Compiler did not reproduce the sealed module",
        )
        probe.update(
            rebuild="BIT-EXACT",
            compiler=output(compiler, "--version"),
            compiler_sha256=sha(Path(compiler).read_bytes()),
        )
    cmd = [
        "cargo",
        "build",
        "-j1",
        "--locked",
        "--target",
        TARGET,
        "--manifest-path",
        APP / "native/Cargo.toml",
    ]
    sp.run(cmd + (["--release"] if mode == "release" else []), env=env, check=True)
    lib = target / TARGET / mode / SO
    h = output(llvm / ("llvm-readelf" + exe), "-h", "-d", "-l", "--wide", lib)
    check(
        "AArch64" in h and "ELF64" in h and "DYN" in h and "libc.so" in h,
        "Not Android arm64 ELF",
    )
    check(
        all(
            int(row.split()[-1], 16) >= 16384
            for row in h.splitlines()
            if row.strip().startswith("LOAD ")
        ),
        "ELF alignment less than 16 KiB",
    )
    exports = output(llvm / ("llvm-nm" + exe), "-D", "--defined-only", lib)
    for method in ("run", "cancel", "progress"):
        check(
            "Java_dev_hierarchos_unified_Native_" + method in exports,
            "Missing JNI export " + method,
        )
    out = BUILD / "staged" / mode
    dest = out / "jni" / ABI / SO
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(lib, dest)
    check(
        ("hierarchos_qualify" in exports) == (mode == "debug"),
        "Wrong launcher exposure",
    )
    if mode == "debug":
        sp.run(
            [
                "rustc",
                "--edition",
                "2021",
                "--target",
                TARGET,
                "-C",
                f"linker={cc}",
                "-C",
                "link-arg=-Wl,-z,max-page-size=16384",
                "-L",
                f"native={dest.parent}",
                "scripts/android/qualify.rs",
                "-o",
                out / "qualify",
            ],
            check=True,
        )
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "matrix.json").write_bytes(matrix)
    # Pinned existing desktop oracle for the debug-only, user-started replay.
    if mode == "debug":
        pins = json.loads((ROOT / "validation/android/fixtures.json").read_bytes())
        name = "gpt2_rdna3_parity"
        (assets / name).mkdir(exist_ok=True)
        for key, expected in pins[name].items():
            data = (
                ROOT / "hierarchos-vulkan/validation/fixtures" / name / key
            ).read_bytes()
            check(sha(data) == expected, f"Unexpected fixture {key}")
            (assets / name / key).write_bytes(data)
    inventory = {
        p.relative_to(ROOT).as_posix(): sha(p.read_bytes())
        for p in sorted((ROOT / "hierarchos-vulkan/shaders").rglob("*"))
        if p.suffix in (".spv", ".comp", ".glsl")
    }
    dump(
        assets / "build.json",
        dict(
            revision=output("git", "rev-parse", "HEAD"),
            dirty=bool(output("git", "status", "--porcelain")),
            rustc=output("rustc", "-Vv"),
            native=sha(lib.read_bytes()),
            runner=sha((out / "qualify").read_bytes()) if mode == "debug" else None,
            cargo_lock=sha((APP / "native/Cargo.lock").read_bytes()),
            api=30,
            variant=mode,
            diagnostic=diagnostic_build(),
            abi=ABI,
            probe=probe,
            shaders=inventory,
            matrix=sha((assets / "matrix.json").read_bytes()),
            ndk=ndk.name,
        ),
    )
    verify_evidence(mode, json.loads((assets / "build.json").read_bytes()),
                    dest.read_bytes(), (assets / "matrix.json").read_bytes())


def assemble(mode):
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        GRADLE_USER_HOME=str(BUILD / "gradle-home"),
        ANDROID_HOME=str(sdk()),
    )
    launcher = APP / ("gradlew.bat" if WINDOWS else "gradlew")
    sp.run(
        [
            str(launcher),
            "--max-workers=1",
            "--no-daemon",
            ":app:assemble" + mode.title(),
        ],
        check=True,
        cwd=APP,
        env=env,
    )
    apk = (
        APP
        / "app/build/outputs/apk"
        / mode
        / ("app-debug.apk" if mode == "debug" else "app-release-unsigned.apk")
    )
    with zipfile.ZipFile(apk) as z:
        check(z.testzip() is None, "APK ZIP corruption")
        lib = "lib/" + ABI + "/" + SO
        check(
            [p for p in z.namelist() if p.endswith(".so")] == [lib],
            "Unexpected native inventory",
        )
        data = json.loads(z.read("assets/build.json"))
        verify_evidence(mode, data, z.read(lib), z.read("assets/matrix.json"))
        if mode == "debug":
            check(
                MODULE == data["probe"]["module"]
                and (APP / "native/shaders/silu_mul.spv").read_bytes() in z.read(lib),
                "Probe SPIR-V absent",
            )
            for name, expected in json.loads(
                (ROOT / "validation/android/fixtures.json").read_bytes()
            )["gpt2_rdna3_parity"].items():
                check(
                    sha(z.read("assets/gpt2_rdna3_parity/" + name)) == expected,
                    "Packaged GPT2 fixture drift",
                )
        else:
            check(
                not any(
                    p.startswith("assets/gpt2_rdna3_parity/") for p in z.namelist()
                ),
                "Debug fixture in release",
            )
    tools = sdk() / "build-tools/35.0.0"
    if mode == "debug":
        sp.run(
            [
                tools / ("apksigner.bat" if WINDOWS else "apksigner"),
                "verify",
                "--print-certs",
                apk,
            ],
            check=True,
        )
    sp.run(
        [
            tools / ("zipalign.exe" if WINDOWS else "zipalign"),
            "-c",
            "-P",
            "16",
            "4",
            apk,
        ],
        check=True,
    )
    result = dict(
        revision=data["revision"],
        dirty=data["dirty"],
        apk=sha(apk.read_bytes()),
        native=data["native"],
        abi=ABI,
        variant=mode,
        package_checks="PASS",
        diagnostic=data["diagnostic"],
        signing="debug" if mode == "debug" else "unsigned",
        physical="NOT RUN",
    )
    dump(BUILD / (mode + "-receipt.json"), result)
    print(apk, result)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("debug", "release"), default="debug", nargs="?"
    )
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    (native if args.native else assemble)(args.mode)
