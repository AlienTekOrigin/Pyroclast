// The "K" formats of 4-bit files (Q4_K, Q5_K, Q6_K) as the kernels want them, and the AVX-512 kernels for experts in them.
//
// The file has blocks of 256 weights. A weight is scale * q - low (Q4_K, Q5_K: one scale and one low per 32 weights) or
// scale * (q - 32) (Q6_K: one scale per 16), where scale and low are small whole numbers times one f16 each per 256 weights.
// Here the same numbers lie sorted by kind, nothing is rounded. A matrix of n weights, in blocks of 32:
//   low 4 bits of q, 16 bytes per block: byte j holds weight j and, in its upper half, weight j + 16
//   2 bytes per block: scale and low, or the two scales
//   4 bytes per 256 weights of a row, row by row: the two f16
//   the upper bits of q, 4 bytes per block and bit: weight i has bit 8 * (i % 4) + i % 16 / 4 + i / 16 * 4
use super::experts::{pair_row, place, H, M, PIECES, TILE};
#[cfg(target_feature = "avx512f")]
use super::experts::silu16;
#[cfg(not(target_feature = "avx512f"))]
use super::experts::silu8;
use crate::gguf::{f16_to_f32, Q4_K, Q5_K, Q6_K};
use std::arch::x86_64::*;

/// Where the parts of a matrix of `n` weights begin (after the low bits, at 0), and its size.
pub const fn sc_at(n: usize) -> usize { n / 2 }
pub const fn sup_at(n: usize) -> usize { n / 2 + n / 16 }
pub const fn ext_at(n: usize) -> usize { n / 2 + n / 16 + n / 64 }
pub const fn size(ty: u32, n: usize) -> usize { ext_at(n) + match ty { Q5_K => n / 8, Q6_K => n / 4, _ => 0 } }

/// The kinds of experts in UD-Q4_K_XL: gate and up 4 bits or (kind & 1) 5, down 5 bits or (kind & 2) 6. Down comes first in a slot.
pub const KINDS: [(u32, u32); 4] = [(Q4_K, Q5_K), (Q5_K, Q5_K), (Q4_K, Q6_K), (Q5_K, Q6_K)];
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (45.0, 2.8);
pub const N1: usize = 2 * M * H;
pub const N2: usize = H * M;
/// Where gate and up begin.
pub const fn up_at(kind: usize) -> usize { size(KINDS[kind].1, N2) }
/// Bytes of an expert; a slot has room for the largest kind.
pub const fn used(kind: usize) -> usize { up_at(kind) + size(KINDS[kind].0, N1) }
pub const SLOT: usize = used(3);

/// 256 weights as the file has them: q, {scale, low} of every 32 (or the 16 scales), the two f16.
pub struct Block { pub q: [u8; 256], pub sc: [[u8; 2]; 8], pub sup: [u8; 4] }
pub fn bytes(ty: u32) -> usize { match ty { Q4_K => 144, Q5_K => 176, Q6_K => 210, _ => unreachable!() } }
pub fn read(ty: u32, b: &[u8]) -> Block {
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4] };
    if ty == Q6_K {
        for i in 0..256 {
            let (part, l) = (i / 128, i % 128);
            let low = b[part * 64 + l % 64] >> (l / 64 * 4) & 15;
            r.q[i] = low | (b[128 + part * 32 + l % 32] >> (l / 32 * 2) & 3) << 4;
        }
        for i in 0..16 { r.sc[i / 2][i % 2] = b[192 + i]; }
        r.sup[..2].copy_from_slice(&b[208..210]);
        return r;
    }
    // the two f16, then 12 bytes with 8 scales and 8 lows of 6 bits
    r.sup.copy_from_slice(&b[..4]);
    let s = &b[4..16];
    for j in 0..4 {
        r.sc[j] = [s[j] & 63, s[j + 4] & 63];
        r.sc[j + 4] = [s[j + 8] & 15 | s[j] >> 6 << 4, s[j + 8] >> 4 | s[j + 4] >> 6 << 4];
    }
    let low = if ty == Q5_K { 48 } else { 16 };
    for i in 0..256 {
        let (part, l) = (i / 64, i % 64);
        r.q[i] = b[low + part * 32 + l % 32] >> (l / 32 * 4) & 15;
        if ty == Q5_K { r.q[i] |= (b[16 + l % 32] >> (part * 2 + l / 32) & 1) << 4; }
    }
    r
}
/// The weights of a block of the file.
pub fn values(ty: u32, b: &[u8]) -> Vec<f32> {
    let k = read(ty, b);
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([k.sup[i], k.sup[i + 1]]));
    let (d, l) = (half(0), if ty == Q6_K { 0.0 } else { half(2) });
    (0..256).map(|i| if ty == Q6_K { d * k.sc[i / 32][i / 16 % 2] as i8 as f32 * (k.q[i] as f32 - 32.0) } else { d * k.sc[i / 32][0] as f32 * k.q[i] as f32 - l * k.sc[i / 32][1] as f32 }).collect()
}
/// Puts block `c` / 8 of matrix row `q` in its place. `at(c)`: the number of the row's block of 32 weights `c`.
/// Low bits, scales, f16 pairs and upper bits may lie in different memory: `to` has the four beginnings.
pub unsafe fn store(ty: u32, b: &Block, to: [*mut u8; 4], sup: usize, at: impl Fn(usize) -> usize) {
    std::ptr::copy_nonoverlapping(b.sup.as_ptr(), to[2].add(sup * 4), 4);
    for c in 0..8 {
        let (w, k) = (&b.q[c * 32..c * 32 + 32], at(c));
        for j in 0..16 { *to[0].add(k * 16 + j) = w[j] & 15 | w[j + 16] << 4; }
        std::ptr::copy_nonoverlapping(b.sc[c].as_ptr(), to[1].add(k * 2), 2);
        let upper = |bit: u32| (0..32).fold(0u32, |a, i| a | (w[i] as u32 >> bit & 1) << (8 * (i % 4) + i % 16 / 4 + i / 16 * 4)).to_le_bytes();
        match ty {
            Q5_K => std::ptr::copy_nonoverlapping(upper(4).as_ptr(), to[3].add(k * 4), 4),
            Q6_K => { std::ptr::copy_nonoverlapping(upper(4).as_ptr(), to[3].add(k * 8), 4); std::ptr::copy_nonoverlapping(upper(5).as_ptr(), to[3].add(k * 8 + 4), 4); }
            _ => {}
        }
    }
}
pub fn parts(m: *mut u8, n: usize) -> [*mut u8; 4] { unsafe { [m, m.add(sc_at(n)), m.add(sup_at(n)), m.add(ext_at(n))] } }

#[cfg(target_feature = "avx512f")]
include!("kq_512_kernels.rs");
#[cfg(not(target_feature = "avx512f"))]
include!("kq_256_kernels.rs");

#[cfg(test)]
pub mod tests {
    use super::*;
    /// The weights of a block of the file, straight from the description of the format.
    pub fn plain(ty: u32, b: &[u8]) -> Vec<f64> {
        let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]])) as f64;
        (0..256).map(|i| {
            let (g64, g128) = (i / 64, i / 128);
            if ty == Q6_K {
                let (ql, qh) = (&b[g128 * 64..], &b[128 + g128 * 32..]);
                let l = i % 32;
                let q = match i % 128 / 32 { 0 => ql[l] & 15 | (qh[l] & 3) << 4, 1 => ql[l + 32] & 15 | (qh[l] >> 2 & 3) << 4, 2 => ql[l] >> 4 | (qh[l] >> 4 & 3) << 4, _ => ql[l + 32] >> 4 | (qh[l] >> 6) << 4 };
                return half(208) * b[192 + i / 16] as i8 as f64 * (q as f64 - 32.0);
            }
            // the 12 bytes hold 8 scales and 8 lows of 6 bits: as three little-endian words, unpacked as ggml does
            let mut u = [0u32; 4];
            for k in 0..3 { u[k] = u32::from_le_bytes(b[4 + k * 4..k * 4 + 8].try_into().unwrap()); }
            u[3] = (u[2] >> 4 & 0x0f0f0f0f) | (u[1] >> 6 & 0x03030303) << 4;
            let aux = u[1] & 0x3f3f3f3f;
            u[1] = (u[2] & 0x0f0f0f0f) | (u[0] >> 6 & 0x03030303) << 4;
            u[2] = aux;
            u[0] &= 0x3f3f3f3f;
            let six = |k: usize| (u[k / 4] >> (k % 4 * 8) & 255) as f64;
            let q0 = if ty == Q5_K { 48 } else { 16 };
            let (byte, l) = (b[q0 + g64 * 32 + i % 32], i % 32);
            let mut q = if i % 64 < 32 { byte & 15 } else { byte >> 4 };
            if ty == Q5_K && b[16 + l] & (if i % 64 < 32 { 1 } else { 2 }) << (2 * g64) != 0 { q += 16; }
            half(0) * six(i / 32) * q as f64 - half(2) * six(8 + i / 32)
        }).collect()
    }
    /// The formats as they really are: the same weights in the 4-bit and in the 8-bit file, side by side in the folder that
    /// PYROCLAST_QWEN4 names. `cargo test real_files -- --ignored`
    #[test] #[ignore] fn real_files() {
        use crate::gguf::{Aligned, Gguf, Q8_0};
        let dir = std::path::PathBuf::from(std::env::var("PYROCLAST_QWEN4").expect("PYROCLAST_QWEN4 is not set"));
        let (four, eight) = (Gguf::open(&dir.join("UD-Q4_K_XL")).unwrap(), Gguf::open(&dir.join("UD-Q8_K_XL")).unwrap());
        for (name, first) in [("blk.0.ffn_gate_exps", 0), ("blk.0.ffn_down_exps", 77), ("blk.20.ffn_up_exps", 131), ("blk.20.ffn_down_exps", 5), ("blk.39.ffn_gate_exps", 255), ("blk.39.ffn_down_exps", 9), ("output", 40)] {
            let (n, name) = (1 << 20, format!("{name}.weight"));
            let (a, b) = (four.tensor(&name).unwrap(), eight.tensor(&name).unwrap());
            assert_eq!(b.ty, Q8_0);
            let (mut ba, mut bb) = (Aligned::new(), Aligned::new());
            let x: Vec<f32> = four.read(a, first * n, n, &mut ba).unwrap().chunks_exact(bytes(a.ty)).flat_map(|b| values(a.ty, b)).collect();
            let y: Vec<f32> = eight.read(b, first * n, n, &mut bb).unwrap().chunks_exact(34).flat_map(|c| { let s = f16_to_f32(u16::from_le_bytes([c[0], c[1]])); c[2..].iter().map(move |&q| q as i8 as f32 * s) }).collect();
            let (mut e, mut all) = (0f64, 0f64);
            for (x, y) in x.iter().zip(&y) { e += (*x as f64 - *y as f64).powi(2); all += (*y as f64).powi(2); }
            let off = (e / all).sqrt();
            println!("{name:28} type {:2}: {:.2}% off the 8-bit file", a.ty, off * 100.0);
            assert!(off < match a.ty { Q4_K => 0.12, Q5_K => 0.06, _ => 0.03 }, "{name}: {off}");
        }
    }
    #[test] fn experts_of_all_kinds() {
        let mut seed = 7u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for kind in 0..4 {
            let mut e = vec![0u8; SLOT];
            let mut want: Vec<Vec<f64>> = vec![]; // gate, up, down as plain matrices
            for which in 0..3 {
                let (ty, k, rows) = if which < 2 { (KINDS[kind].0, H, M) } else { (KINDS[kind].1, M, H) };
                let (m, n) = if which < 2 { (up_at(kind), N1) } else { (0, N2) };
                let mut w = vec![];
                for r in 0..rows {
                    for s in 0..k / 256 {
                        let mut b: Vec<u8> = (0..bytes(ty)).map(|_| next() as u8).collect();
                        for at in if ty == Q6_K { vec![208] } else { vec![0, 2] } { b[at..at + 2].copy_from_slice(&crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
                        w.extend(plain(ty, &b));
                        let q = if which < 2 { pair_row(which, r) } else { r };
                        unsafe { store(ty, &read(ty, &b), parts(e.as_mut_ptr().add(m), n), q * (k / 256) + s, |c| place(q, s * 8 + c, k / 32)) };
                    }
                }
                want.push(w);
            }
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            let mut many = vec![vec![0f32; H]; 5];
            unsafe { expert(e.as_ptr(), kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for (x, y) in xs.iter().zip(&many) {
                let row = |w: &[f64], r: usize| (0..H).map(|i| w[r * H + i] * x[i] as f64).sum::<f64>();
                let mid: Vec<f64> = (0..M).map(|r| { let g = row(&want[0], r); g / (1.0 + (-g).exp()) * row(&want[1], r) }).collect();
                let out: Vec<f64> = (0..H).map(|r| (0..M).map(|i| want[2][r * M + i] * mid[i]).sum()).collect();
                let top = out.iter().fold(0f64, |a, b| a.max(b.abs()));
                let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
                unsafe { for q in 0..16 { layer1(e.as_ptr(), kind, x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), kind, m.as_ptr(), q, one.as_mut_ptr()); } }
                for r in 0..H { assert!((out[r] - y[r] as f64).abs() < top * 4e-6 && (out[r] - one[r] as f64).abs() < top * 4e-6, "kind {kind}, {r}: {} {} {}", out[r], y[r], one[r]); }
            }
        }
    }
}
