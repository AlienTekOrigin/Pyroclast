// The sizes of Gemma 4 26B-A4B, see src/qwen4/sizes.rs.
pub const NEXT: bool = false;
/// Formats that its experts are held in as tight as in the file, see IQ2_T in kq.rs.
pub const TIGHT: &[u32] = &[];
/// Its experts do not clamp their gate and up, as Hy4's do.
pub const CLAMP: bool = false;
/// Its experts have gelu where the others have silu.
pub const GELU: bool = true;
pub const H: usize = 2816;
pub const M: usize = 704;
pub const FIRST: usize = 11; // pieces of an expert's first half on the processor, whole blocks of 32 rows each
pub const PIECES: usize = 11; // and of its second
/// Microseconds for an expert in 8 bits: with 1 token, and with 32; found by `time_cpu` on a Ryzen 7 5800X3D (AVX2, DDR4-3000), not on the
/// PC of the other models. `KQ_COST`, an expert and a token of it, is what reads prompts fastest there: two and a half times as much.
pub const KQ_TIMED: (f64, f64) = (191.0, 890.0);
pub const KQ_COST: (f64, f64) = (480.0, 70.0);
/// Those in 4 bits.
pub const TIMED4: (f64, f64) = (119.0, 776.0);
pub const COST4: (f64, f64) = (300.0, 60.0);
