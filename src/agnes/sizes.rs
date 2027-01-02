// The sizes of Agnes 3.1 Flash, see src/qwen4/sizes.rs: only the number of blocks differs.
pub use crate::qwen4::sizes::{AH, EXPERTS, H, HG, HV, JOIN, KX, LOW, M, NEXT, PLE_FROM, PLE_KERNEL_ROWS, PLE_SIZE, PLE_W};
pub const DEEP: bool = true;
pub const NAME: &str = "Agnes 3.1 Flash";
pub const BLOCKS: usize = 48;
pub static USAGE: Option<&[u8; BLOCKS * EXPERTS]> = None;
pub const ATTN: usize = 12; // kernels/qwen4.cpp knows this number too
