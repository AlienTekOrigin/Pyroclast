// The sizes Hy4.1 flash's routed-expert math uses: the Qwen4 expert files are compiled once more with these numbers.
pub const NEXT: bool = false;
/// Formats that its experts are held in as tight as in the file, see IQ2_T in kq.rs.
pub const TIGHT: &[u32] = &[crate::gguf::IQ2_XXS, crate::gguf::IQ2_XS, crate::gguf::IQ2_S, crate::gguf::IQ3_XXS, crate::gguf::IQ3_S];
pub const NAME: &str = "Hy4.1 flash";
/// Routed experts run in the 1536-wide latent space.
pub const H: usize = 1536;
/// Their SwiGLU middle width.
pub const M: usize = 1536;
/// Its experts have silu where Gemma's have gelu.
pub const GELU: bool = false;
/// Pieces of an expert's second half on the processor, as in Qwen4.
pub const PIECES: usize = 48;
/// Pieces of an expert's first half on the processor, as in Qwen4.
pub const FIRST: usize = 48;
/// Routed SwiGLU clamps gate from above at 10 and up to [-10, 10].
pub const CLAMP: bool = true;
/// Measured on a PC with a Ryzen 9 9950X3D and DDR5-6000 with `PYROCLAST_PACE=1`: an expert from RAM with one token takes 36.5 us, with 32 tokens 188.5.
pub const KQ_TIMED: (f64, f64) = (36.5, 188.5);
/// An expert, and a token of it, as reads prompts fastest there.
pub const KQ_COST: (f64, f64) = (45.0, 10.0);
