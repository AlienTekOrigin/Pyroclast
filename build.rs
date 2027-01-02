// Compiles the GPU kernels (kernels/*.cpp) once per chip and hands them to the crate, which embeds them all and picks the
// right ones at run time. Only clang from the ROCm folder is needed: the kernels use no HIP or C++ headers.
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
// The codebooks of the i-quants: the kernels get them as a header.
#[allow(dead_code)]
#[path = "src/qwen4/grids.rs"]
mod grids;

/// Every RDNA 3 (gfx110x), RDNA 3.5 (gfx115x) and RDNA 4 (gfx120x) chip this compiler knows as a product, and the RDNA 2 cards with
/// 8 GB or more (gfx1030 to 1032). RDNA 2 inside processors is far too slow.
const CHIPS: [&str; 13] = ["gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201"];

/// Every kernel variant, the long ones first, so that the short ones fill the gaps. PYROCLAST_KERNELS builds only the named
/// ones (for example PYROCLAST_KERNELS=muse); the others are embedded empty and refuse to load at run time.
const KERNELS: [&str; 23] = ["nemochonk", "nemochonka", "nemochonki", "nemochonkm", "qwen4", "qwen4k", "qwen4k3", "qwen4km", "qwen4n", "qwen4i", "qwen4f", "qwen4a", "qwen4g", "qwen4h", "deepseek", "deepseekm", "muse", "gemma", "gemmax", "gemmad", "gemmadx", "hy4", "probe"];

/// The third is where AMD's installer for Windows puts it, with the bitcode in amdgcn/bitcode.
const CLANG: [&str; 5] = ["lib/llvm/bin/clang++.exe", "lib/llvm/bin/clang++", "bin/clang++.exe", "llvm/bin/clang++", "bin/clang++"];

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for v in ["PYROCLAST_ROCM", "PYROCLAST_CHIPS", "PYROCLAST_KERNELS", "PYROCLAST_CODE", "PYROCLAST_CCACHE", "ROCM_PATH", "HIP_PATH", "HIPCXX", "HIP_DEVICE_LIB_PATH", "GPU_TARGETS", "AMDGPU_TARGETS"] { println!("cargo:rerun-if-env-changed={v}"); }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=src/qwen4/grids.rs");
    std::fs::write(out.join("grids.h"), grids::header()).unwrap();
    std::fs::write(out.join("grids16.h"), grids::header16()).unwrap();
    println!("cargo:rustc-env=PYROCLAST_ALL_CHIPS={}", CHIPS.join(","));
    let every = || CHIPS.iter().map(|c| c.to_string()).collect::<Vec<_>>();
    let named = |c: String| c.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect::<Vec<_>>();
    // PYROCLAST_CODE: a folder with the GPU code of all kernels, NAME-CHIP.co, that another build of the same source has made. Then no ROCm is needed.
    if let Some(from) = set("PYROCLAST_CODE").map(PathBuf::from) {
        println!("cargo:rerun-if-changed={}", from.display());
        let chips = match std::env::var("PYROCLAST_CHIPS") { Ok(c) if !c.trim().eq_ignore_ascii_case("all") => named(c), _ => every() };
        for name in KERNELS { for chip in &chips {
            let f = from.join(format!("{name}-{chip}.co"));
            if std::fs::copy(&f, out.join(format!("{name}-{chip}.co"))).unwrap_or_else(|e| panic!("PYROCLAST_CODE: {}: {e}", f.display())) == 0 { panic!("PYROCLAST_CODE: {} is empty", f.display()); }
        } }
        return embed(&out, &chips);
    }
    // PYROCLAST_ROCM, else a ROCm folder beside the repository (rocm-10.2 on Windows, rocm on Linux), else what ROCm's own ROCM_PATH or HIP_PATH
    // name, if there is a compiler (HIPCXX may name one elsewhere), else /opt/rocm. On Windows those two often name an older ROCm.
    let compiler = set("HIPCXX").map(PathBuf::from);
    let rocm = set("PYROCLAST_ROCM").map(PathBuf::from).unwrap_or_else(|| {
        let beside = root.join("..").join(if cfg!(windows) { "rocm-10.2" } else { "rocm" });
        if beside.exists() { return beside; }
        let own = ["ROCM_PATH", "HIP_PATH"].iter().filter_map(|v| Some((v, PathBuf::from(set(v)?)))).find(|(_, p)| compiler.is_some() || CLANG.iter().any(|c| p.join(c).exists()));
        if let Some((v, p)) = own { println!("cargo:warning=building with the ROCm that {v} names: {} (tested with 10.2)", p.display()); return p; }
        if cfg!(windows) { beside } else { "/opt/rocm".into() }
    });
    // Windows' ROCm puts clang++ in lib\llvm\bin\clang++.exe; the Linux SDKs use llvm/bin/clang++ (or lib/llvm/bin/clang++).
    let clang = match compiler {
        Some(c) => { if !runs(&c) { panic!("HIPCXX={}: this compiler could not be started", c.display()); } c }
        None => CLANG.iter().map(|p| rocm.join(p)).find(|p| p.exists()).unwrap_or_else(|| panic!("clang++ not found under {} (set PYROCLAST_ROCM to the ROCm folder, or HIPCXX to the compiler)", rocm.display())),
    };
    // Device bitcode: Windows' lib\llvm\amdgcn\bitcode or the Linux SDK's llvm/lib/amdgcn/bitcode. A distribution may keep it with its clang, which then finds it itself.
    let bitcode = set("HIP_DEVICE_LIB_PATH").map(PathBuf::from).or_else(|| ["lib/llvm/amdgcn/bitcode", "lib/llvm/lib/amdgcn/bitcode", "llvm/lib/amdgcn/bitcode", "amdgcn/bitcode"].iter().map(|p| rocm.join(p)).find(|p| p.is_dir()));
    // The test build runs the RDNA 4 code on an RDNA 3 card, see kernels/prelude.h.
    let as_rdna4 = std::env::var_os("CARGO_FEATURE_AS_RDNA4").is_some();
    let as_rdna2 = std::env::var_os("CARGO_FEATURE_AS_RDNA2").is_some(); // the same for RDNA 2
    if as_rdna2 && as_rdna4 { panic!("as-rdna2 and as-rdna4 exclude each other"); }
    // PYROCLAST_CCACHE: path (or "1" for one on PATH, "0" to turn it off); unset uses one on PATH if it starts.
    let ccache = match std::env::var("PYROCLAST_CCACHE") {
        Ok(v) if matches!(v.to_ascii_lowercase().as_str(), "" | "0" | "off" | "false") => None,
        Ok(v) => {
            let p = if v == "1" { PathBuf::from(if cfg!(windows) { "ccache.exe" } else { "ccache" }) } else { PathBuf::from(&v) };
            if !runs(&p) { panic!("PYROCLAST_CCACHE={v}: ccache could not be started"); }
            Some(p)
        }
        Err(_) => {
            let p = PathBuf::from(if cfg!(windows) { "ccache.exe" } else { "ccache" });
            runs(&p).then_some(p)
        }
    };
    let chips: Vec<String> = match std::env::var("PYROCLAST_CHIPS") {
        Ok(c) if c.trim().eq_ignore_ascii_case("all") => every(),
        Ok(c) => named(c),
        Err(_) if as_rdna4 || as_rdna2 => CHIPS.iter().filter(|c| c.starts_with("gfx110")).map(|c| c.to_string()).collect(),
        // For the cards in this PC only: all 13 chips take many times as long. Without one, or for another system, for all.
        Err(_) => targets().unwrap_or_else(|| {
            let here = if std::env::var("HOST") == std::env::var("TARGET") { cards(clang.parent().unwrap()) } else { vec![] };
            if here.is_empty() { println!("cargo:warning=no supported card found in this PC: building for all {} chips, which takes long. PYROCLAST_CHIPS=gfx1100 (for example) builds for one", CHIPS.len()); every() }
            else { println!("cargo:warning=building for the card in this PC only: {}. PYROCLAST_CHIPS=all builds for every card", here.join(", ")); here }
        }),
    };
    if let Some(c) = chips.iter().find(|c| !CHIPS.contains(&c.as_str())) { panic!("PYROCLAST_CHIPS: {c} is not one of {}", CHIPS.join(", ")); }
    let kernels: Vec<String> = match std::env::var("PYROCLAST_KERNELS") {
        Ok(k) => k.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        Err(_) => KERNELS.iter().map(|k| k.to_string()).collect(),
    };
    if kernels.is_empty() { panic!("PYROCLAST_KERNELS: name at least one of {}", KERNELS.join(", ")); }
    if let Some(k) = kernels.iter().find(|k| !KERNELS.contains(&k.as_str())) { panic!("PYROCLAST_KERNELS: {k} is not one of {}", KERNELS.join(", ")); }
    // The kernels that are not built are embedded empty, so that codes.rs keeps its shape; loading one is refused at run time.
    for name in KERNELS.iter().filter(|n| !kernels.iter().any(|k| k == *n)) {
        for chip in &chips { std::fs::write(out.join(format!("{name}-{chip}.co")), []).unwrap(); }
    }
    let jobs: Vec<(&str, &String)> = KERNELS.iter().filter(|n| kernels.iter().any(|k| k == *n)).flat_map(|n| chips.iter().map(move |c| (*n, c))).collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len());
    std::thread::scope(|s| for _ in 0..threads {
        s.spawn(|| while let Some((name, chip)) = jobs.get(next.fetch_add(1, Relaxed)) {
            // qwen4k, qwen4k3, qwen4km, qwen4n, qwen4i: the kernels of Qwen4 once more, for 4-bit files, 3-bit files, files with mixed experts, files with NVFP4 experts and files with experts in i-quants; qwen4f: for Qwen3.8-Flash-Next; qwen4a and qwen4g: for files of the two in any other of the common formats; qwen4h: qwen4a for Agnes 3.1 Flash, whatever its formats; nemochonka: NemoChonk's for such files; nemochonki: NemoChonk's for files with experts in i-quants; nemochonkm: the same for files that have some in other formats beside them; deepseekm: DeepSeek's for files in any other of the common formats; gemmax: Gemma's for 26B-A4B; gemmad, gemmadx: those of their draft models; hy4: Hy4.1-flash
            let src = root.join("kernels").join(format!("{}.cpp", if name.starts_with("qwen4") { "qwen4" } else if name.starts_with("nemochonk") { "nemochonk" } else if name.starts_with("deepseek") { "deepseek" } else if name.starts_with("gemmad") { "gemmad" } else if name.starts_with("gemma") { "gemma" } else { name }));
            let mut cmd = match &ccache {
                Some(c) => { let mut cmd = Command::new(c); cmd.arg(&clang); cmd }
                None => Command::new(&clang),
            };
            let st = cmd
                .args(["-c", "-x", "hip", "--offload-device-only", "--no-gpu-bundle-output"])
                .arg(format!("--offload-arch={chip}"))
                .args(["-nogpuinc", "-nostdinc", "-O3", "-std=c++20", "-ffp-contract=fast", "-fno-math-errno"])
                .args(["-mno-wavefrontsize64", "-Wall", "-Wno-unused-function"])
                .args(as_rdna4.then_some("-DAS_RDNA4"))
                .args(as_rdna2.then_some("-DAS_RDNA2"))
                .args((name.starts_with("qwen4k") || matches!(*name, "qwen4f" | "qwen4a" | "qwen4g" | "qwen4h")).then_some("-DK4"))
                .args(matches!(*name, "qwen4f" | "qwen4g").then_some("-DNEXT"))
                .args((*name == "qwen4h").then_some("-DDEEP"))
                .args(matches!(*name, "qwen4a" | "qwen4g" | "qwen4h" | "nemochonka" | "deepseekm").then_some("-DANY"))
                .args(matches!(*name, "qwen4a" | "qwen4g" | "qwen4h" | "deepseekm" | "nemochonkm" | "hy4").then_some("-DMORE"))
                .args(matches!(*name, "qwen4a" | "qwen4h" | "hy4").then_some("-DTIGHT_ALL"))
                .args((*name == "qwen4k3").then_some("-DK3"))
                .args((*name == "qwen4km").then_some("-DKM"))
                .args((*name == "qwen4n").then_some("-DNV4"))
                .args(["-DMOE", "-DANY", "-DMORE"].iter().filter(|_| *name == "gemmax"))
                .args((*name == "gemmadx").then_some("-DMOE"))
                .args(matches!(*name, "qwen4a" | "qwen4g" | "qwen4h" | "hy4" | "deepseek" | "deepseekm" | "muse" | "gemma" | "gemmax" | "gemmad" | "gemmadx").then(|| format!("-I{}", out.display())))
                .args(matches!(*name, "qwen4i" | "nemochonki" | "nemochonkm").then(|| ["-DIQ".to_string(), format!("-I{}", out.display())]).into_iter().flatten())
                .arg(format!("--rocm-path={}", rocm.display()))
                .args(bitcode.as_ref().map(|b| format!("--rocm-device-lib-path={}", b.display())))
                .arg("-o").arg(out.join(format!("{name}-{chip}.co"))).arg(&src)
                .status()
                .expect("could not start clang++");
            if !st.success() { panic!("kernel compile failed: {} for {chip}", src.display()); }
        });
    });
    embed(&out, &chips);
}

/// Writes the list of the GPU code in `out`, which hip.rs includes.
fn embed(out: &std::path::Path, chips: &[String]) {
    let list: String = chips.iter().map(|c| format!("    (\"{c}\", include_bytes!(\"nemochonk-{c}.co\"), include_bytes!(\"qwen4-{c}.co\"), include_bytes!(\"probe-{c}.co\"), include_bytes!(\"qwen4k-{c}.co\"), include_bytes!(\"muse-{c}.co\"), include_bytes!(\"qwen4n-{c}.co\"), include_bytes!(\"qwen4k3-{c}.co\"), include_bytes!(\"qwen4i-{c}.co\"), include_bytes!(\"qwen4km-{c}.co\"), include_bytes!(\"deepseek-{c}.co\"), include_bytes!(\"qwen4f-{c}.co\"), include_bytes!(\"qwen4a-{c}.co\"), include_bytes!(\"nemochonka-{c}.co\"), include_bytes!(\"nemochonki-{c}.co\"), include_bytes!(\"qwen4g-{c}.co\"), include_bytes!(\"deepseekm-{c}.co\"), include_bytes!(\"nemochonkm-{c}.co\"), include_bytes!(\"gemma-{c}.co\"), include_bytes!(\"gemmax-{c}.co\"), include_bytes!(\"gemmad-{c}.co\"), include_bytes!(\"gemmadx-{c}.co\"), include_bytes!(\"hy4-{c}.co\"), include_bytes!(\"qwen4h-{c}.co\")),\n")).collect();
    std::fs::write(out.join("codes.rs"), format!("&[\n{list}]\n")).unwrap();
}

/// A variable that is set and not empty.
fn set(name: &str) -> Option<std::ffi::OsString> { std::env::var_os(name).filter(|v| !v.is_empty()) }

/// The chips that GPU_TARGETS or AMDGPU_TARGETS name, which other HIP projects are built with too. They are often the list of a whole
/// distribution, so what Pyroclast has no kernels for is left out. None: neither is set, or nothing on the list can be built.
fn targets() -> Option<Vec<String>> {
    let (from, list) = ["GPU_TARGETS", "AMDGPU_TARGETS"].iter().find_map(|v| Some((v, set(v)?.to_string_lossy().into_owned())))?;
    let named: Vec<&str> = list.split([',', ';', ' ']).filter_map(|c| c.trim().split(':').next()).collect(); // a chip may carry features: gfx1100:xnack-
    let ours: Vec<String> = CHIPS.iter().filter(|c| named.contains(*c)).map(|c| c.to_string()).collect();
    println!("cargo:warning={from}: {}", if ours.is_empty() { format!("none of {} is on this list", CHIPS.join(", ")) } else { format!("building for {}", ours.join(", ")) });
    Some(ours).filter(|o| !o.is_empty())
}

/// The supported chips in this PC, as the tool beside clang names them. Empty if there is none or the tool does not work.
fn cards(bin: &std::path::Path) -> Vec<String> {
    let exe = if cfg!(windows) { ".exe" } else { "" };
    for tool in ["amdgpu-arch", "offload-arch"] {
        let Ok(o) = Command::new(bin.join(format!("{tool}{exe}"))).stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null()).output() else { continue };
        let text = String::from_utf8_lossy(&o.stdout).into_owned();
        // a line may carry features: gfx1100:xnack-
        let found: Vec<String> = CHIPS.iter().filter(|c| text.lines().any(|l| l.trim().split(':').next() == Some(**c))).map(|c| c.to_string()).collect();
        if !found.is_empty() { return found; }
    }
    vec![]
}

/// Whether a program starts and exits successfully (probing for ccache).
fn runs(program: &std::path::Path) -> bool {
    Command::new(program).arg("--version")
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())
        .status().is_ok_and(|s| s.success())
}
