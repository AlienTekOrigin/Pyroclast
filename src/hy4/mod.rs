// Hy4.1 flash (hy_v4_flash): its chat layout and, in time, its weights, graph and picture reader.
#![allow(dead_code, unused_imports)]
pub mod chat;
pub mod draft;
pub mod eyes;
pub mod model;
pub mod plain;
pub mod sizes;
pub mod table;
pub mod test;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
    include!("front.rs");
}
// Qwen4's expert math compiles once more for Hy4's sizes (H=M=1536, clamped routed GLU).
#[path = "../qwen4/any.rs"] pub mod any;
#[path = "../qwen4/avx2.rs"] mod avx2;
#[path = "../qwen4/avx512.rs"] mod avx512;
#[path = "../qwen4/experts.rs"] pub mod experts;
#[path = "../qwen4/grids.rs"] mod grids;
#[path = "../qwen4/iq.rs"] pub mod iq;
#[path = "../qwen4/kq.rs"] pub mod kq;
#[path = "../qwen4/maths.rs"] pub mod maths;
#[path = "../qwen4/nv.rs"] pub mod nv;
