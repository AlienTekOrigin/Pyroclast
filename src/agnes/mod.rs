// Agnes 3.1 Flash and its finetunes. It is Qwen4 35B-A3B with 48 blocks in place of 40 (16 to 27 have the same dense weights three times over) and another
// system message: the loader and the engine of src/qwen4, compiled once more with the sizes in sizes.rs. Everything that does not depend on
// the number of blocks (the experts' maths, the formats, the picture reader, the chat layout) is Qwen4's own. Its kernels are `qwen4h`.
#![allow(dead_code)]
#[path = "../qwen4/model.rs"] pub mod model;
pub mod sizes;
use crate::qwen4::{any, experts, eyes, iq, kq, kvq, maths, nv};
pub mod engine {
    include!("../engine.rs");
    include!("../qwen4/graph.rs");
}
