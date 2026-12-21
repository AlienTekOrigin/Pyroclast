// AVX-512 kernels for experts that are not in VRAM (Zen 4/5 and later), or the AVX2 versions for CPUs without AVX-512
// (Zen 3 and older). Both decode the same tiles and give the same results.
#[cfg(target_feature = "avx512f")]
include!("experts_512.rs");
#[cfg(not(target_feature = "avx512f"))]
include!("experts_256.rs");
