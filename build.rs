// Compiles the GPU kernels (kernels/*.cpp) to one gfx1100 code object each and hands them to the crate, which embeds
// them with include_bytes!. Only clang from the ROCm folder is needed: the kernels use no HIP or C++ headers.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=PYROCLAST_ROCM");
    println!("cargo:rerun-if-changed=kernels");
    let rocm = std::env::var("PYROCLAST_ROCM").map(PathBuf::from).unwrap_or_else(|_| root.join("..").join("rocm-10.2"));
    let clang = rocm.join("lib").join("llvm").join("bin").join("clang++.exe");
    if !clang.exists() {
        panic!("clang++ not found at {} (set PYROCLAST_ROCM to the ROCm folder)", clang.display());
    }
    for name in ["probe", "engine"] {
        let src = root.join("kernels").join(format!("{name}.cpp"));
        let dst = out.join(format!("{name}.co"));
        if !src.exists() {
            std::fs::write(&dst, b"").unwrap();
            continue;
        }
        let st = Command::new(&clang)
            .args(["-x", "hip", "--offload-arch=gfx1100", "--offload-device-only", "--no-gpu-bundle-output"])
            .args(["-nogpuinc", "-nostdinc", "-O3", "-std=c++20", "-ffp-contract=fast", "-fno-math-errno"])
            .args(["-mno-wavefrontsize64", "-Wall", "-Wno-unused-function"])
            .arg(format!("--rocm-path={}", rocm.display()))
            .arg(format!("--rocm-device-lib-path={}", rocm.join("lib").join("llvm").join("amdgcn").join("bitcode").display()))
            .arg("-o").arg(&dst).arg(&src)
            .status()
            .expect("could not start clang++");
        if !st.success() {
            panic!("kernel compile failed: {}", src.display());
        }
    }
}
