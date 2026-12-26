// The experts that are not in VRAM: how they lie in memory, and which kernels compute them, those of avx512.rs or of avx2.rs.
use super::{avx2, avx512, iq};
use crate::cpu::wide;
use crate::gguf::{IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, MXFP4};
use crate::muse::mixed;
use std::arch::x86_64::*;

pub const L: usize = 768;
pub const I: usize = 4096;
pub const W_NIB: usize = I * L / 2;
pub const W_SCL: usize = I * L / 32;
/// One expert: [W1 nibbles][W1 scales][W2 nibbles][W2 scales], the same bytes in RAM and in VRAM.
///
/// The activation between W1 and W2 is a squared ReLU: about 84% of its results are exactly zero, and then that column of W2 does
/// not matter. So W2 lies column by column, and only the columns that count are ever read. In pieces of 128 rows: a column is 64
/// bytes, byte i = row i (low nibble) and row i + 64 (high). A block of 32 columns shares 128 scales, four at a time for the rows
/// 2i, 2i + 1, 2i + 64, 2i + 65.
pub const SLOT: usize = 2 * (W_NIB + W_SCL);

pub(super) static LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// Weights per matrix.
pub const N: usize = I * L;
/// The formats of a layer's experts, as the file has them. MXFP4 lies as SLOT says. Experts in i-quants (GSQ-RCO files have another format in
/// every layer) are W1, then W2, each row after row in the order of muse/mixed.rs, wherever they lie: at most 4% more than in the file, and
/// nothing is rounded. No column of W2 can be skipped there, as an index stands for 4 or 8 of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Kind { pub up: u32, pub down: u32 }
impl Kind {
    pub const MX: Kind = Kind { up: MXFP4, down: MXFP4 };
    pub const FORMS: [u32; 7] = [IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S];
    pub fn of(up: u32, down: u32) -> Option<Kind> { let k = Kind { up, down }; (k == Kind::MX || Kind::FORMS.contains(&up) && Kind::FORMS.contains(&down)).then_some(k) }
    pub fn mx(self) -> bool { self == Kind::MX }
    /// Where W2 begins, and the size of an expert.
    pub fn down_at(self) -> usize { if self.mx() { W_NIB + W_SCL } else { mixed::size(self.up, N) } }
    pub fn size(self) -> usize { if self.mx() { SLOT } else { self.down_at() + mixed::size(self.down, N) } }
    /// What the kernels call it: the format of W1, and 256 times that of W2.
    pub fn number(self) -> i32 { (mixed::kernel_format(self.up) | mixed::kernel_format(self.down) << 8) as i32 }
}
/// An expert in RAM.
#[derive(Clone, Copy)]
pub struct E { pub p: *const u8, pub kind: Kind }
impl E {
    unsafe fn w1(self) -> (u32, iq::Matrix) { let t = mixed::kernel_format(self.kind.up); (t, iq::Matrix::new(t, self.p, N)) }
    unsafe fn w2(self) -> (u32, iq::Matrix) { let t = mixed::kernel_format(self.kind.down); (t, iq::Matrix::new(t, self.p.add(self.kind.down_at()), N)) }
}
unsafe impl Send for E {}
unsafe impl Sync for E {}
unsafe fn activate(y: *mut f32, n: usize) { if wide() { avx512::act(y, n) } else { avx2::act(y, n) } }

/// The same for the tokens that share an expert while writing: with MXFP4 one after the other.
pub unsafe fn first(e: E, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) {
    if e.kind.mx() { for (x, m) in x.iter().zip(mid) { layer1(e.p, *x, r0, r1, *m); } return; }
    let to: Vec<*mut f32> = mid.iter().map(|m| m.add(r0)).collect();
    let (ty, m) = e.w1();
    iq::few(ty, m, L, r0, r1, x, &to);
    for m in to { activate(m, r1 - r0); }
}
pub unsafe fn second(e: E, mid: &[*const f32], q: usize, out: &[*mut f32]) {
    if e.kind.mx() { for (m, o) in mid.iter().zip(out) { layer2(e.p, *m, q, *o); } return; }
    let to: Vec<*mut f32> = out.iter().map(|o| o.add(q * ROWS)).collect();
    let (ty, m) = e.w2();
    iq::few(ty, m, I, q * ROWS, (q + 1) * ROWS, mid, &to);
}

/// Part of a matrix in i-quants as the file has it, from its block `first` of 256 weights on, to its place in the matrix at `to`.
pub unsafe fn put(ty: u32, file: &[u8], to: *mut u8, first: usize) {
    let at = mixed::places(ty, N);
    let to = std::array::from_fn(|i| to.add(at[i]));
    for (i, b) in file.chunks_exact(mixed::bytes(ty)).enumerate() { let i = first + i; mixed::store(ty, &mixed::read(ty, b), to, i, |c| i * 8 + c); }
}
/// Rows r0..r1 of the first layer of one MXFP4 expert, activation included.
unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    let s = e.add(W_NIB);
    if wide() { avx512::gemv::<24>(e, s, lat, r0, r1, inter); avx512::act(inter.add(r0), r1 - r0); }
    else { avx2::gemv::<24>(e, s, lat, r0, r1, inter); avx2::act(inter.add(r0), r1 - r0); }
}
pub const ROWS: usize = 128; // rows of W2 in one piece
pub const PIECES: usize = L / ROWS;
/// The same for the first layer.
pub const PARTS: usize = 16;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (35.0, 1.6);
/// What `time_cpu` finds on the same PC: microseconds per expert with 1 token and with 32. PYROCLAST_PACE=1 prints them.
pub const TIMED: (f64, f64) = (38.2, 133.0);
/// The same for i-quants, on a Ryzen 7 5800X3D (8 cores, AVX2).
pub const IQ_COST: (f64, f64) = (120.0, 19.0);
pub const IQ_TIMED: (f64, f64) = (140.0, 740.0);
/// Piece `q` of the second layer: rows q * 128 .. + 128. Reads only the columns whose input is not zero.
unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) { if wide() { avx512::layer2(e, inter, q, out) } else { avx2::layer2(e, inter, q, out) } }
/// Brings W2 from the order of the file (rows of blocks: one scale, then 16 bytes for 32 columns) into the one above.
/// Only the pieces `qs`; `src` begins with the first of them, `dst` is all of W2.
pub unsafe fn pack2(src: *const u8, dst: *mut u8, qs: std::ops::Range<usize>) {
    let low = _mm_set1_epi8(15);
    for q in qs.clone() {
        for b in 0..I / 32 {
            let from = |r: usize| src.add((((q - qs.start) * ROWS + r) * (I / 32) + b) * 17);
            let to = dst.add(q * I * 64 + b * 32 * 64);
            for g in 0..4 {
                let (mut x, mut y) = ([_mm_setzero_si128(); 16], [_mm_setzero_si128(); 16]);
                for i in 0..16 {
                    let (u, v) = (_mm_loadu_si128(from(g * 16 + i).add(1) as _), _mm_loadu_si128(from(g * 16 + i + 64).add(1) as _));
                    x[i] = _mm_or_si128(_mm_and_si128(u, low), _mm_slli_epi16::<4>(_mm_and_si128(v, low)));
                    y[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(u), low), _mm_andnot_si128(low, v));
                }
                for (m, first) in [(&mut x, 0), (&mut y, 16)] {
                    for _ in 0..4 { // four perfect shuffles turn rows into columns
                        let o = *m;
                        for i in 0..8 { m[2 * i] = _mm_unpacklo_epi8(o[i], o[i + 8]); m[2 * i + 1] = _mm_unpackhi_epi8(o[i], o[i + 8]); }
                    }
                    for i in 0..16 { _mm_storeu_si128(to.add((first + i) * 64 + g * 16) as _, m[i]); }
                }
            }
            let sc = dst.add(W_NIB + q * I / 32 * ROWS + b * ROWS);
            for i in 0..32 { for (k, r) in [2 * i, 2 * i + 1, 2 * i + 64, 2 * i + 65].into_iter().enumerate() { *sc.add(i * 4 + k) = *from(r); } }
        }
    }
}

/// One whole expert for many tokens. `lat[t]` and `out[t]` are 768 floats each.
pub unsafe fn expert(e: E, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    if !e.kind.mx() {
        let ((t1, w1), (t2, w2)) = (e.w1(), e.w2());
        iq::many(t1, w1, L, 0, I, lat, &mid);
        for m in &mid { activate(*m, I); }
        let from: Vec<*const f32> = mid.iter().map(|&m| m as _).collect();
        iq::many(t2, w2, I, 0, L, &from, out);
        return;
    }
    let e = e.p;
    if wide() { avx512::gemm::<24>(e, e.add(W_NIB), lat, I, &mid); for m in &mid { avx512::act(*m, I); } }
    else { avx2::gemm::<24>(e, e.add(W_NIB), lat, I, &mid); for m in &mid { avx2::act(*m, I); } }
    for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); } }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::deepseek::raw::tests::dice;
    /// An expert of random weights in i-quants, and its two matrices, row after row.
    pub fn made_up_expert(k: Kind, next: &mut impl FnMut() -> u32) -> (Vec<u8>, [Vec<f64>; 2]) {
        let (mut e, mut w) = (vec![0u8; k.size() + 4096], [vec![], vec![]]);
        for (i, (ty, at)) in [(k.up, 0), (k.down, k.down_at())].into_iter().enumerate() {
            let file: Vec<u8> = (0..N / 256).flat_map(|_| mixed::made_up(ty, next)).collect();
            w[i] = file.chunks_exact(mixed::bytes(ty)).flat_map(|b| mixed::weights(ty, b)).collect();
            unsafe { put(ty, &file, e.as_mut_ptr().add(at), 0) };
        }
        (e, w)
    }
    #[test] fn i_quants_against_the_formula() {
        let mut next = dice(4);
        for (up, down) in [(IQ3_S, IQ3_XXS), (IQ3_XXS, IQ2_S), (IQ2_XXS, IQ3_S), (IQ2_S, IQ2_XS), (IQ2_XS, IQ1_M), (IQ1_M, IQ2_XXS), (IQ1_S, IQ3_S)] {
            let k = Kind::of(up, down).unwrap();
            let (b, [w1, w2]) = made_up_expert(k, &mut next);
            let e = E { p: b.as_ptr(), kind: k };
            let xs: Vec<Vec<f32>> = (0..9).map(|_| (0..L).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * 20.0).collect()).collect();
            let from: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut out = vec![vec![0f32; L]; 9];
            unsafe { expert(e, &from, &out.iter_mut().map(|o| o.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for t in [0, 8] {
                let mid: Vec<f64> = (0..I).map(|r| { let v: f64 = w1[r * L..(r + 1) * L].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum(); if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 } }).collect();
                let want: Vec<f64> = (0..L).map(|r| w2[r * I..(r + 1) * I].iter().zip(&mid).map(|(w, m)| w * m).sum()).collect();
                let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
                for r in 0..L { assert!(top > 1e-3 && (want[r] - out[t][r] as f64).abs() < top * 4e-6, "{k:?}, {r}: {} instead of {}", out[t][r], want[r]); }
            }
            // in pieces, as while writing: alone or with others the bits are the same
            let run = |ts: std::ops::Range<usize>| unsafe {
                let (mut m, mut o) = (vec![vec![0f32; I]; ts.len()], vec![vec![0f32; L]; ts.len()]);
                let (mp, op): (Vec<_>, Vec<_>) = (m.iter_mut().map(|m| m.as_mut_ptr()).collect(), o.iter_mut().map(|o| o.as_mut_ptr()).collect());
                for q in 0..PARTS { first(e, &from[ts.clone()], q * I / PARTS, (q + 1) * I / PARTS, &mp); }
                let mp: Vec<_> = mp.iter().map(|&m| m as *const f32).collect();
                for q in 0..PIECES { second(e, &mp, q, &op); }
                o
            };
            let (all, one) = (run(0..8), run(2..3));
            assert!(all[2].iter().zip(&one[0]).all(|(a, b)| a.to_bits() == b.to_bits()), "{k:?}: a token alone comes out differently");
            let top = out[2].iter().fold(0f32, |a, b| a.max(b.abs()));
            assert!(one[0].iter().zip(&out[2]).all(|(a, b)| (a - b).abs() < top * 4e-6));
        }
    }
    /// Microseconds per expert from RAM on this PC, i-quants beside MXFP4: `cargo test --release nemochonk::experts::tests::speed -- --ignored --nocapture`.
    #[test] #[ignore] fn speed() {
        use crate::cpu::{cores, pin, Pool};
        let threads = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(cores().len().clamp(1, 16));
        pin(0);
        let pool = Pool::new(threads);
        pool.hot(true);
        const ROOM: usize = 4 << 30;
        let l = std::alloc::Layout::from_size_align(ROOM, 4096).unwrap();
        let mem = unsafe { std::alloc::alloc(l) } as usize;
        // scales as small numbers, so that nothing overflows: MXFP4's exponents would be anything
        pool.run(256, &|j| unsafe { let (n, mut x) = (ROOM / 8 / 256, j as u64 * 0x9E37_79B9_7F4A_7C15 + 1); for i in j * n..(j + 1) * n { x ^= x << 13; x ^= x >> 7; x ^= x << 17; *(mem as *mut u64).add(i) = x & 0x3F3F_3F3F_3F3F_3F3F; } });
        let x: Vec<Vec<f32>> = (0..32).map(|t| (0..L).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        // one input in six is not zero, as in the model
        let mids: Vec<Vec<f32>> = (0..32).map(|t| (0..I).map(|i| if (i * 7919 + t * 104729) % 6 == 0 { 0.5 } else { 0.0 }).collect()).collect();
        for k in [Kind::MX, Kind { up: IQ3_S, down: IQ3_XXS }, Kind { up: IQ3_S, down: IQ3_S }, Kind { up: IQ3_XXS, down: IQ2_S }, Kind { up: IQ2_XXS, down: IQ2_S }] {
            let all = ROOM / SLOT - 1;
            let e = |i: usize| E { p: (mem + i * 97 % all * SLOT) as *const u8, kind: k };
            let median = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
            let mut at = 0;
            let mut few = |tokens: usize| {
                let (mut a, mut b) = (vec![], vec![]);
                for _ in 0..60 {
                    at += 3;
                    let (mut m, mut o) = (vec![0f32; 3 * tokens * I], vec![0f32; 3 * tokens * L]);
                    let (mp, op) = (m.as_mut_ptr() as usize, o.as_mut_ptr() as usize);
                    let (xs, ms): (Vec<usize>, Vec<usize>) = (0..tokens).map(|t| (x[t].as_ptr() as usize, mids[t].as_ptr() as usize)).unzip();
                    let t = std::time::Instant::now();
                    pool.run(3 * PARTS, &|j| unsafe { let (i, p) = (j / PARTS, j % PARTS); first(e(at + i), &xs.iter().map(|&x| x as *const f32).collect::<Vec<_>>(), p * I / PARTS, (p + 1) * I / PARTS, &(0..tokens).map(|t| (mp as *mut f32).add((i * tokens + t) * I)).collect::<Vec<_>>()) });
                    a.push(t.elapsed().as_secs_f64() * 1e6 / 3.0);
                    let t = std::time::Instant::now();
                    pool.run(3 * PIECES, &|j| unsafe { let (i, p) = (j / PIECES, j % PIECES); second(e(at + i), &ms.iter().map(|&x| x as *const f32).collect::<Vec<_>>(), p, &(0..tokens).map(|t| (op as *mut f32).add((i * tokens + t) * L)).collect::<Vec<_>>()) });
                    b.push(t.elapsed().as_secs_f64() * 1e6 / 3.0);
                }
                (median(a), median(b))
            };
            let (one, two, four) = (few(1), few(2), few(4));
            let mut next = 0;
            let many = median((0..6).map(|_| {
                next += 64;
                let t = std::time::Instant::now();
                pool.run(64, &|j| unsafe { let mut out = vec![0f32; 32 * L]; let (xs, ys): (Vec<_>, Vec<_>) = (0..32).map(|t| (x[t].as_ptr(), out.as_mut_ptr().add(t * L))).unzip(); expert(e(next + j), &xs, &ys, &mut vec![]); });
                t.elapsed().as_secs_f64() * 1e6 / 64.0
            }).collect());
            println!("{} {:3}/{:3} {:.2} MiB: 1 token {:5.1} + {:5.1} us, 2 tokens {:5.1} + {:5.1}, 4 tokens {:5.1} + {:5.1}, 32 tokens {many:.0}", crate::cpu::kind(), k.up, k.down, k.size() as f64 / 1048576.0, one.0, one.1, two.0, two.1, four.0, four.1);
        }
        pool.hot(false);
        unsafe { std::alloc::dealloc(mem as *mut u8, l) };
    }
    #[test] fn second_layer_by_columns() {
        let mut x = 12345u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let src: Vec<u8> = (0..W_SCL * 17).map(|i| if i % 17 == 0 { 110 + (rnd() % 12) as u8 } else { rnd() as u8 }).collect();
        #[repr(align(64))] #[derive(Clone)] struct A([u8; 64]);
        let mut e = vec![A([0; 64]); SLOT / 64];
        let p = e.as_mut_ptr() as *mut u8;
        unsafe { pack2(src.as_ptr(), p.add(W_NIB + W_SCL), 0..PIECES) };
        let inter: Vec<f32> = (0..I).map(|_| if rnd() % 6 == 0 { (rnd() % 1000) as f32 / 100.0 } else { 0.0 }).collect();
        let mut out = vec![0f32; L];
        for q in 0..PIECES { unsafe { layer2(p, inter.as_ptr(), q, out.as_mut_ptr()) }; }
        for r in 0..L {
            let want: f64 = (0..I).map(|c| { let b = &src[(r * 128 + c / 32) * 17..]; let v = b[1 + c % 16] >> (c % 32 / 16 * 4) & 15; LUT[v as usize] as f64 * f32::from_bits((b[0] as u32) << 23) as f64 * inter[c] as f64 }).sum();
            assert!((out[r] as f64 - want).abs() < 1e-4 * want.abs().max(0.1), "row {r}: {} instead of {want}", out[r]);
        }
    }
    #[test] fn both_kinds_of_kernels_agree() {
        use crate::cpu::tests::{odd_numbers, same};
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") { return; }
        let mut x = 99u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        #[repr(align(64))] #[derive(Clone)] struct A([u8; 64]);
        let mut e = vec![A([0; 64]); SLOT / 64];
        let p = e.as_mut_ptr() as *mut u8;
        for i in 0..SLOT { let q = i % (W_NIB + W_SCL); unsafe { *p.add(i) = if q < W_NIB { rnd() as u8 } else if rnd() % 50 == 0 { (rnd() % 3) as u8 } else { 100 + (rnd() % 30) as u8 }; } }
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..L).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
        let s = unsafe { p.add(W_NIB) };
        let run = |wide: bool| unsafe {
            let (mut one, mut many, mut out) = (vec![0f32; I], vec![vec![0f32; I]; 5], vec![0f32; L]);
            let mut v = odd_numbers();
            let (lat, to): (Vec<_>, Vec<_>) = (xs.iter().map(|x| x.as_ptr()).collect(), many.iter_mut().map(|y| y.as_mut_ptr()).collect());
            let n = v.len();
            if wide { avx512::gemv::<24>(p, s, xs[0].as_ptr(), 0, I, one.as_mut_ptr()); avx512::act(v.as_mut_ptr(), n); avx512::gemm::<24>(p, s, &lat, I, &to); }
            else { avx2::gemv::<24>(p, s, xs[0].as_ptr(), 0, I, one.as_mut_ptr()); avx2::act(v.as_mut_ptr(), n); avx2::gemm::<24>(p, s, &lat, I, &to); }
            let mut mid = one.clone();
            for (i, m) in mid.iter_mut().enumerate() { *m = if i % 6 == 0 || i / 32 == 9 { m.abs() } else { 0.0 }; }
            for q in 0..PIECES { if wide { avx512::layer2(p, mid.as_ptr(), q, out.as_mut_ptr()) } else { avx2::layer2(p, mid.as_ptr(), q, out.as_mut_ptr()) } }
            (one, many.concat(), v, out)
        };
        let (a, b) = (run(true), run(false));
        assert!(a.0.iter().chain(&a.1).chain(&a.3).all(|x| x.is_finite()) && a.3.iter().any(|&x| x != 0.0));
        same(&a.0, &b.0, "gemv"); same(&a.1, &b.1, "gemm"); same(&a.2, &b.2, "act"); same(&a.3, &b.3, "layer2");
    }
}
