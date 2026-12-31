//! Cargo wrapper for Candle's transitive ARM half-precision microkernels.
//! Never set target-feature globally or on Hierarchos / desktop crates.
use std::process::Command;
fn main() {
    let mut args = std::env::args_os().skip(1);
    let mut rustc = Command::new(args.next().unwrap());
    let args: Vec<_> = args.collect();
    rustc.args(&args);
    let option = |key: &str, value: &str| args.windows(2).any(|a| a[0] == key && a[1] == value);
    if option("--target", "aarch64-linux-android") && option("--crate-name", "gemm_f16") {
        rustc.arg("-Ctarget-feature=+fp16");
    }
    std::process::exit(rustc.status().expect("rustc").code().unwrap_or(1))
}
