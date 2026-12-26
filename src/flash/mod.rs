// Qwen3.8-Flash-Next (UD-Q4_K_XL, and Atomic Chat's AD-4.27bpw-Q4_K_M). It is built like Qwen4 35B-A3B, only wider, with more experts: the files of src/qwen4, compiled once
// more with the sizes in sizes.rs. `NEXT` marks the few places where more than a size differs.
#![allow(dead_code)]
pub mod chat;
#[path = "../qwen4/any.rs"] pub mod any;
#[path = "../qwen4/avx2.rs"] mod avx2;
#[path = "../qwen4/avx512.rs"] mod avx512;
#[path = "../qwen4/experts.rs"] pub mod experts;
#[path = "../qwen4/eyes.rs"] pub mod eyes;
#[path = "../qwen4/grids.rs"] mod grids;
#[path = "../qwen4/iq.rs"] pub mod iq;
#[path = "../qwen4/kq.rs"] pub mod kq;
#[path = "../qwen4/maths.rs"] pub mod maths;
#[path = "../qwen4/model.rs"] pub mod model;
pub mod sizes;
#[path = "../qwen4/sketch.rs"] pub mod sketch;
// formats that this model has no file in yet
use crate::qwen4::{kvq, nv};
pub mod engine {
    include!("../engine.rs");
    include!("../qwen4/graph.rs");
}
