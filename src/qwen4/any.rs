// Experts of the files that fit none of the other kernel sets, which know a few formats each: finetunes and dynamic files in the common
// formats. Here every one of an expert's three matrices has a format of its own, any of LIST, and may have another in every block.
//
// Down comes first in a slot, then gate, then up, each a whole matrix of N weights as in kq.rs: low bits, scales, the f16 of every 256
// weights, upper bits. The kernels look up the formats when they run (kernels/any.h). Nothing is rounded.
// Gemma's may have 16 bits per number too (BF16): then the blocks of 32 lie in the same order, as they are.
use super::experts::{glu, place_in, H, M, PIECES};
use super::kq::{self, ext_of, gemm, rows32, sums, Matrix, IQ2_T, IQ3_T, IQ3_U};
use crate::gguf::{BF16, F16, IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q1_0, Q2_0, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0};

/// The formats that NemoChonk's kernels of this kind know too (src/nemochonk/any.rs).
pub const LIST: [u32; 10] = [Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS, IQ3_S, Q3_K, Q2_K, Q5_0];
/// All that the Qwen models' know.
pub const ALL: [u32; 15] = [Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS, IQ3_S, Q3_K, Q2_K, Q5_0, Q4_1, Q5_1, IQ4_NL, IQ3_XXS, IQ2_S];
pub const N: usize = M * H;
/// Formats with nothing per 256 weights: rows may have any number of blocks of 32. Flash-Next's down, 640 columns, can have no other.
pub const fn short(ty: u32) -> bool { matches!(ty, Q8_0 | Q4_0 | Q5_0 | Q4_1 | Q5_1 | IQ4_NL) }
const WHOLE: bool = M % 256 == 0;
/// What a draft head's matrices become if their format is none of ALL: its guesses are all checked.
pub const ROUGH: u32 = if WHOLE { Q5_K } else { Q5_1 };

/// The format of LIST that a matrix is held in: its own, or one that has the same numbers.
pub const fn held(ty: u32) -> u32 { if matches!(ty, Q2_0 | Q1_0) { Q4_0 } else { ty } }
/// Whether a matrix can be held as it is.
pub fn fits(ty: u32) -> bool { LIST.contains(&held(ty)) }
/// The same for ALL.
pub const fn own(ty: u32) -> u32 { match ty { IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS => IQ2_S, _ => held(ty) } }
/// What an expert's matrix is held in: Flash-Next's with 2 bits and Hy4's with 2 or 3 about as tight as in the file, or they would
/// take up to 2.2 times the RAM, VRAM and PCIe.
pub fn expert_own(ty: u32) -> u32 { if !super::sizes::TIGHT.contains(&ty) { own(ty) } else { kq::made_tight(ty) } }
/// Whether this model's experts may be held in this tight format.
fn tight_here(ty: u32) -> bool { super::sizes::TIGHT.contains(&kq::in_file(ty)) }
pub fn takes(ty: u32) -> bool { ALL.contains(&own(ty)) }
/// Bytes of a matrix of n weights. Shared experts may have 16 bits per number too: then it lies as in the file.
pub const fn size(ty: u32, n: usize) -> usize { if matches!(ty, F16 | BF16) { n * 2 } else { kq::size(ty, n) } }

/// The number of an expert whose gate, up and down have these formats: their numbers in GGUF files, 5 bits each.
pub fn kind(t: [u32; 3]) -> Option<usize> { (t.iter().all(|t| ALL.contains(t) && !kq::is_tight(*t) || kq::is_tight(*t) && tight_here(*t)) && (WHOLE || short(t[2]))).then(|| (t[0] | t[1] << 5 | t[2] << 10) as usize) }
/// Its formats: gate, up, down.
pub const fn types(kind: usize) -> [u32; 3] { [kind as u32 & 31, kind as u32 >> 5 & 31, kind as u32 >> 10] }
/// Where one of its matrices begins: 0 gate, 1 up, 2 down.
pub const fn at(kind: usize, which: usize) -> usize { let t = types(kind); match which { 2 => 0, 0 => size(t[2], N), _ => size(t[2], N) + size(t[0], N) } }
/// Bytes of an expert.
pub const fn used(kind: usize) -> usize { at(kind, 1) + size(types(kind)[1], N) }
pub fn parts_of(e: *mut u8, kind: usize, which: usize) -> [*mut u8; 4] { kq::parts_in(types(kind)[which], unsafe { e.add(at(kind, which)) }, N) }
/// Where the 32 weights from weight `i` of a matrix on go.
#[inline] pub fn seat(which: usize, i: usize) -> usize { let (k, rows) = if which < 2 { (H, M) } else { (M, H) }; place_in(rows, i / k, i % k / 32, k / 32) }

/// The same for the 256 weights from there on, which may end in the next row.
#[inline] pub fn seats(which: usize, i: usize) -> [usize; 8] {
    let (k, rows) = if which < 2 { (H, M) } else { (M, H) };
    let (r, c, kb) = (i / k, i % k / 32, k / 32);
    std::array::from_fn(|j| if c + j < kb { place_in(rows, r, c + j, kb) } else { place_in(rows, r + 1, c + j - kb, kb) })
}

/// Which bytes of an expert `rows` rows from row `from` on need, both multiples of 32: `f` gets where each piece begins and its size.
pub fn ranges(kind: usize, which: usize, from: usize, rows: usize, f: impl Fn(usize, usize)) {
    let (ty, base) = (types(kind)[which], at(kind, which));
    let (kb, all) = if which < 2 { (H / 32, M) } else { (M / 32, H) };
    let (bits, first) = (kq::upper(ty, N) * 32 / N, kq::first_of(ty));
    // where the two bytes per block and the f16 of every 256 weights are, and how many bytes of these
    let (second, third, each) = if kq::is_tight(ty) { (kq::tight2_at(N), kq::tight3_at(ty, N), 2) } else { (kq::sc_at(N), kq::sup_at(N), 4) };
    for q in (from..from + rows).step_by(32) {
        for c in (0..kb).step_by(2) {
            let at = place_in(all, q, c, kb);
            f(base + at * first, 64 * first);
            if !kq::squeezed(ty) { f(base + second + at * 2, 64 * 2); }
            if kq::adds(ty) { f(base + third + at * 2, 64 * 2); }
            if bits > 0 { f(base + ext_of(ty, N) + at * bits, 64 * bits); }
        }
        if !short(ty) { f(base + third + q * (kb / 8) * each, 32 * (kb / 8) * each); }
    }
}

unsafe fn matrix<const TY: u32>(p: *const u8) -> Matrix<TY> { Matrix { m: p, n: N, ext: p.add(ext_of(TY, N)) as _ } }
/// 32 rows from row `q` on of a BF16 matrix with `rows` rows, times x. With AVX2 on every processor: few experts are like this.
#[target_feature(enable = "avx2,fma")]
unsafe fn sixteen<const KB: usize>(w: *const u8, rows: usize, q: usize, x: *const f32, out: &mut [f32; 32]) {
    use std::arch::x86_64::*;
    for (r, o) in out.iter_mut().enumerate() {
        let mut a = [_mm256_setzero_ps(); 4];
        for c in 0..KB {
            let p = w.add(place_in(rows, q + r, c, KB) * 64);
            for (i, a) in a.iter_mut().enumerate() {
                let v = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(i * 16) as _))));
                *a = _mm256_fmadd_ps(v, _mm256_loadu_ps(x.add(c * 32 + i * 8)), *a);
            }
        }
        *o = crate::cpu::sum16([_mm256_add_ps(a[0], a[2]), _mm256_add_ps(a[1], a[3])]);
    }
}
/// `$f` with the matrix at `$p`, whose format is `$ty` and which has `$kb` blocks of 32 columns.
macro_rules! with { ($f:ident, $ty:expr, $kb:expr, $p:expr, $($a:expr),*) => { match $ty {
    Q4_K => $f::<Q4_K, { $kb }>(matrix($p), $($a),*), Q5_K => $f::<Q5_K, { $kb }>(matrix($p), $($a),*), Q6_K => $f::<Q6_K, { $kb }>(matrix($p), $($a),*),
    Q8_0 => $f::<Q8_0, { $kb }>(matrix($p), $($a),*), Q4_0 => $f::<Q4_0, { $kb }>(matrix($p), $($a),*), IQ4_XS => $f::<IQ4_XS, { $kb }>(matrix($p), $($a),*),
    IQ3_S => $f::<IQ3_S, { $kb }>(matrix($p), $($a),*), Q3_K => $f::<Q3_K, { $kb }>(matrix($p), $($a),*), Q2_K => $f::<Q2_K, { $kb }>(matrix($p), $($a),*),
    Q4_1 => $f::<Q4_1, { $kb }>(matrix($p), $($a),*), Q5_1 => $f::<Q5_1, { $kb }>(matrix($p), $($a),*), IQ4_NL => $f::<IQ4_NL, { $kb }>(matrix($p), $($a),*),
    IQ3_XXS => $f::<IQ3_XXS, { $kb }>(matrix($p), $($a),*), IQ2_S => $f::<IQ2_S, { $kb }>(matrix($p), $($a),*), IQ2_T => $f::<IQ2_T, { $kb }>(matrix($p), $($a),*),
    IQ2_XXS => $f::<IQ2_XXS, { $kb }>(matrix($p), $($a),*), IQ2_XS => $f::<IQ2_XS, { $kb }>(matrix($p), $($a),*),
    IQ3_T => $f::<IQ3_T, { $kb }>(matrix($p), $($a),*), IQ3_U => $f::<IQ3_U, { $kb }>(matrix($p), $($a),*),
    _ => $f::<Q5_0, { $kb }>(matrix($p), $($a),*),
} } }
pub unsafe fn layer1(e: *const u8, kind: usize, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let (s, t) = (sums::<{ H / 16 }>(x), types(kind));
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        for (which, out) in [(0, &mut g), (1, &mut u)] { if t[which] == BF16 { sixteen::<{ H / 32 }>(e.add(at(kind, which)), M, b, x, out); continue; } with!(rows32, t[which], H / 32, e.add(at(kind, which)), b, x, &s, out); }
        glu(g.as_ptr(), u.as_ptr(), mid.add(b), 32);
    }
}
pub unsafe fn layer2(e: *const u8, kind: usize, mid: *const f32, q: usize, out: *mut f32) {
    let s = sums::<{ M / 16 }>(mid);
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) {
        let o = &mut *(out.add(b) as *mut [f32; 32]);
        if types(kind)[2] == BF16 { sixteen::<{ M / 32 }>(e, H, b, mid, o); continue; }
        with!(rows32, types(kind)[2], M / 32, e, b, mid, &s, o);
    }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are H floats each.
pub unsafe fn expert(e: *const u8, kind: usize, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let (base, t) = (tmp.as_mut_ptr(), types(kind));
    let at_ = |i: usize| (0..x.len()).map(|t| base.add((t * 3 + i) * M)).collect::<Vec<*mut f32>>(); // of a token: gate, up, their product
    for which in 0..2 { if t[which] == BF16 { for (x, y) in x.iter().zip(at_(which)) { for b in (0..M).step_by(32) { sixteen::<{ H / 32 }>(e.add(at(kind, which)), M, b, *x, &mut *(y.add(b) as *mut [f32; 32])); } } continue; } with!(gemm, t[which], H / 32, e.add(at(kind, which)), x, M, &at_(which)); }
    let mid: Vec<*const f32> = at_(0).into_iter().map(|b| { glu(b, b.add(M), b.add(2 * M), M); b.add(2 * M) as *const f32 }).collect();
    if t[2] == BF16 { for (m, y) in mid.iter().zip(out) { for b in (0..H).step_by(32) { sixteen::<{ M / 32 }>(e, H, b, *m, &mut *(y.add(b) as *mut [f32; 32])); } } return; }
    with!(gemm, t[2], M / 32, e, &mid, H, out);
}

/// Kinds for tests: every format once as gate, as up and as down; every format as both gate and up; and the pairs that have a loop of
/// their own (ANY_PAIRS in kernels/any.h). The first ones have none and go through the two matrices one after the other.
pub fn some() -> Vec<usize> {
    let (n, last) = (ALL.len(), ALL.into_iter().filter(|&t| WHOLE || short(t)).collect::<Vec<_>>());
    let pairs = [(Q6_K, Q8_0), (Q4_K, Q6_K), (Q5_K, Q8_0), (Q4_K, Q5_K), (IQ4_XS, Q5_K)];
    (0..n).map(|i| [ALL[i], ALL[(i + 3) % n], last[(i + 7) % last.len()]]).chain(ALL.map(|t| [t, t, if WHOLE { Q6_K } else { Q5_1 }])).chain(pairs.map(|(g, u)| [g, u, Q8_0]))
        .chain([[IQ2_T, IQ2_T, IQ4_NL], [IQ2_T, Q4_K, Q8_0], [Q6_K, IQ2_T, IQ4_NL]].into_iter().filter(|_| super::sizes::NEXT))
        .chain([[IQ2_XXS, IQ2_XXS, IQ2_T], [IQ2_T, IQ2_T, IQ3_U], [IQ2_XS, IQ2_XS, IQ2_XXS], [IQ2_XXS, IQ2_T, IQ2_XS], [IQ2_XXS, IQ2_XXS, IQ3_T], [IQ3_T, IQ3_T, IQ3_U], [IQ3_U, IQ3_U, IQ2_T]].into_iter().filter(|_| tight_here(IQ2_XXS))).map(|t| kind(t).unwrap()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn kinds() {
        for a in ALL { for b in ALL { for c in ALL {
            let Some(k) = kind([a, b, c]) else { assert!(!WHOLE && !short(c)); continue };
            assert!(types(k) == [a, b, c] && k < 1 << 16 && k >= kq::KINDS.len());
        } } }
        assert_eq!(kind([Q4_K, Q4_K, IQ2_XS]).is_some(), tight_here(IQ2_XS));
    }
    /// Never a byte outside of the matrix, and all of its bytes but those that a format leaves empty.
    #[test] fn ranges_stay_inside() {
        for kind in some() { for which in 0..3 {
            let (ty, from) = (types(kind)[which], at(kind, which));
            let seen = std::cell::RefCell::new(vec![false; used(kind)]);
            let rows = if which < 2 { M } else { H };
            for r in (0..rows).step_by(32) { ranges(kind, which, r, 32, |a, n| {
                assert!(a >= from && a + n <= from + size(ty, N), "kind {:?}, matrix {which}, row {r}: {a} + {n}", types(kind));
                seen.borrow_mut()[a..a + n].fill(true);
            }); }
            let missing = seen.borrow()[from..from + size(ty, N)].iter().filter(|x| !**x).count();
            assert_eq!(missing, if short(ty) && !kq::adds(ty) { N / 64 } else { 0 }, "kind {:?}, matrix {which}", types(kind));
        } }
    }
    #[test] fn seats_of_a_block() {
        for which in 0..3 { for i in (0..N).step_by(256) { assert_eq!(seats(which, i), std::array::from_fn(|j| seat(which, i + j * 32)), "{which}, {i}"); } }
    }
    #[test] fn two_bits_fit_in_four() {
        let b: Vec<u8> = (0..4).flat_map(|b| crate::gguf::f32_to_f16(0.5 + b as f32).to_le_bytes().into_iter().chain((0..16).map(move |i| (i * 37 + b * 11) as u8))).collect();
        let mut m = vec![0u8; kq::size(Q4_0, 256)];
        unsafe { kq::store(Q4_0, &kq::read(Q2_0, &b), kq::parts(m.as_mut_ptr(), 256), 0, |c| c) };
        for (i, v) in kq::values(Q2_0, &b).into_iter().enumerate() {
            let want = ((b[i / 64 * 18 + 2 + i % 64 / 4] >> (i % 4 * 2) & 3) as f32 - 1.0) * (0.5 + (i / 64) as f32);
            let q = m[i / 32 * 16 + i % 16] >> (i % 32 / 16 * 4) & 15; // as the kernels read it
            assert!(v == want && (q as f32 - 8.0) * (0.5 + (i / 64) as f32) == want, "{i}: {v} {q} {want}");
        }
    }
    #[test] fn one_bit_fits_in_four() {
        let b: Vec<u8> = (0..2).flat_map(|b| crate::gguf::f32_to_f16(0.5 + b as f32).to_le_bytes().into_iter().chain((0..16).map(move |i| (i * 37 + b * 11) as u8))).collect();
        let want: Vec<f32> = (0..256).map(|i| (0.5 + (i / 128) as f32) * if b[i / 128 * 18 + 2 + i % 128 / 8] >> (i % 8) & 1 != 0 { 1.0 } else { -1.0 }).collect();
        assert_eq!(kq::values(Q1_0, &b), want);
        let mut m = vec![0u8; kq::size(Q4_0, 256)];
        unsafe { kq::store(held(Q1_0), &kq::read(Q1_0, &b), kq::parts(m.as_mut_ptr(), 256), 0, |c| c) };
        for (i, want) in want.into_iter().enumerate() { assert_eq!(((m[i / 32 * 16 + i % 16] >> (i % 32 / 16 * 4) & 15) as f32 - 8.0) * (0.5 + (i / 128) as f32), want, "{i}"); }
    }
    #[test] fn experts_with_sixteen_bits() {
        let kind = (BF16 | BF16 << 5 | BF16 << 10) as usize;
        let mut seed = 9u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let w: Vec<Vec<u16>> = (0..3).map(|_| (0..N).map(|_| (((next() % 2001) as f32 / 1000.0 - 1.0) * 0.02).to_bits() as u64 as u32).map(|b| (b >> 16) as u16).collect()).collect();
        let mut e = vec![0u8; used(kind)];
        for which in 0..3 { for (i, b) in w[which].chunks_exact(32).enumerate() { for (j, v) in b.iter().enumerate() { let p = at(kind, which) + seat(which, i * 32) * 64 + j * 2; e[p..p + 2].copy_from_slice(&v.to_le_bytes()); } } }
        let val = |which: usize, i: usize| f32::from_bits((w[which][i] as u32) << 16) as f64;
        let xs: Vec<Vec<f32>> = (0..3).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let mut many = vec![vec![0f32; H]; 3];
        unsafe { expert(e.as_ptr(), kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
        for (x, y) in xs.iter().zip(&many) {
            let row = |which: usize, r: usize| (0..H).map(|i| val(which, r * H + i) * x[i] as f64).sum::<f64>();
            let mid: Vec<f64> = (0..M).map(|r| super::super::experts::act(row(0, r)) * row(1, r)).collect();
            let out: Vec<f64> = (0..H).map(|r| (0..M).map(|i| val(2, r * M + i) * mid[i]).sum()).collect();
            let top = out.iter().fold(0f64, |a, b| a.max(b.abs()));
            let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
            unsafe { for q in 0..M / 32 { layer1(e.as_ptr(), kind, x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), kind, m.as_ptr(), q, one.as_mut_ptr()); } }
            for r in 0..H { assert!((out[r] - y[r] as f64).abs() < top * 4e-6 && one[r] == y[r], "{r}: {} {} {}", out[r], y[r], one[r]); }
        }
    }
    /// Microseconds per expert out of RAM with all cores, for some formats: plain reading of its bytes, one token (`expert`, then in pieces), 32 tokens.
    #[test] #[ignore] fn speed() {
        const MANY: usize = 96; // more than the caches hold
        let pool = crate::cpu::Pool::new(std::thread::available_parallelism().unwrap().get() / 2);
        let x: Vec<Vec<f32>> = (0..32).map(|t| (0..H).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        for t in [[IQ2_T, IQ2_T, IQ4_NL], [IQ2_S, IQ2_S, IQ4_NL], [Q8_0; 3], [Q4_K, Q4_K, Q5_1], [Q4_K, Q4_K, Q8_0], [Q4_K; 3], [Q6_K, Q6_K, Q8_0], [BF16; 3]] {
            let Some(kind) = kind(t) else { continue };
            let size = used(kind).next_multiple_of(4096);
            let all = vec![1u8; size * MANY + 64];
            let base = unsafe { all.as_ptr().add(all.as_ptr().align_offset(64)) } as usize;
            let time = |f: &(dyn Fn(*const u8) + Sync)| { let mut best = f64::MAX; for _ in 0..4 { let t = std::time::Instant::now(); pool.run(MANY, &|j| f((base + j * 37 % MANY * size) as *const u8)); best = best.min(t.elapsed().as_secs_f64() * 1e6 / MANY as f64); } best };
            pool.hot(true);
            let plain = time(&|e| { let s = unsafe { std::slice::from_raw_parts(e as *const u64, used(kind) / 8) }; std::hint::black_box(s.iter().fold(0u64, |a, b| a.wrapping_add(*b))); });
            let many = |n: usize| time(&|e| unsafe {
                let mut out = vec![0f32; n * H];
                let to: Vec<*mut f32> = (0..n).map(|t| out.as_mut_ptr().add(t * H)).collect();
                expert(e, kind, &x[..n].iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &to, &mut vec![]);
            });
            let (one, all_) = (many(1), many(32));
            let pieces = time(&|e| unsafe { let (mut m, mut o) = (vec![0f32; M], vec![0f32; H]); layer1(e, kind, x[0].as_ptr(), 0, M, m.as_mut_ptr()); for q in 0..PIECES { layer2(e, kind, m.as_ptr(), q, o.as_mut_ptr()); } });
            pool.hot(false);
            println!("{t:?} {:.2} MB: read {plain:.0}, one token {one:.0}, in pieces {pieces:.0}, 32 tokens {all_:.0}", used(kind) as f64 / 1e6);
        }
    }
    /// As the engine does it: a few experts at a time, in pieces, by all threads. From RAM, and from the caches.
    #[test] #[ignore] fn speed_in_pieces() {
        const MANY: usize = 160;
        let pool = crate::cpu::Pool::new(std::thread::available_parallelism().unwrap().get() / 2);
        let x: Vec<f32> = (0..H).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
        for t in [[IQ2_T, IQ2_T, IQ2_T], [IQ2_XXS, IQ2_XXS, IQ2_T], [IQ2_T, IQ2_T, IQ3_T], [IQ2_T, IQ2_T, IQ3_U]] {
            let Some(kind) = kind(t) else { continue };
            let size = used(kind).next_multiple_of(4096);
            let all = vec![1u8; size * MANY + 4096];
            let base = unsafe { all.as_ptr().add(all.as_ptr().align_offset(4096)) } as usize;
            pool.hot(true);
            let per = super::super::maths::PARTS;
            let run = |first: usize, n: usize| {
                let (mut mid, mut out) = (vec![0f32; n * M], vec![0f32; n * H]);
                let did: Vec<std::sync::atomic::AtomicU32> = (0..n).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
                let (mp, op) = (mid.as_mut_ptr() as usize, out.as_mut_ptr() as usize);
                let t0 = std::time::Instant::now();
                pool.run(n * (per + PIECES), &|j| unsafe {
                    let (first_, j) = (j < n * per, if j < n * per { j } else { j - n * per });
                    let parts = if first_ { per } else { PIECES };
                    let (u, q) = (j / 2 % n, j / 2 / n * 2 + j % 2);
                    let e = (base + (first + u) * 37 % MANY * size) as *const u8;
                    if first_ { layer1(e, kind, x.as_ptr(), q * M / parts, (q + 1) * M / parts, (mp as *mut f32).add(u * M)); did[u].fetch_add(1, std::sync::atomic::Ordering::Release); }
                    else { while did[u].load(std::sync::atomic::Ordering::Acquire) < per as u32 { std::hint::spin_loop(); } layer2(e, kind, (mp as *const f32).add(u * M), q, (op as *mut f32).add(u * H)); }
                });
                t0.elapsed().as_secs_f64() * 1e6 / n as f64
            };
            let mut cold: Vec<f64> = (0..120).map(|i| run(i * 5, 5)).collect();
            let mut warm: Vec<f64> = (0..120).map(|_| run(0, 5)).collect();
            cold.sort_by(f64::total_cmp); warm.sort_by(f64::total_cmp);
            println!("{t:?} {:.2} MB, us per expert from RAM {:.1}, from the caches {:.1}", used(kind) as f64 / 1e6, cold[60], warm[60]);
            pool.hot(false);
        }
    }
    #[test] fn experts_of_any_kind() {
        const LIMIT: f64 = 4e-6 * if H > 2560 { 1.5 } else { 1.0 }; // longer sums
        let mut seed = 7u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for kind in some() {
            let mut e = vec![0u8; used(kind)];
            let mut want: Vec<Vec<f64>> = vec![]; // gate, up, down as plain matrices
            for which in 0..3 {
                let (ty, mut w) = (types(kind)[which], vec![]);
                for i in 0..N / 256 {
                    let mut b: Vec<u8> = (0..kq::bytes(ty)).map(|_| next() as u8).collect();
                    for at in kq::halves_at(ty) { b[at..at + 2].copy_from_slice(&crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
                    w.extend(kq::tests::plain(ty, &b));
                    unsafe { kq::put(ty, ty, &b, parts_of(e.as_mut_ptr(), kind, which), i, |c| seat(which, i * 256 + c * 32)) };
                }
                want.push(w);
            }
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            let mut many = vec![vec![0f32; H]; 5];
            unsafe { expert(e.as_ptr(), kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for (x, y) in xs.iter().zip(&many) {
                let row = |w: &[f64], r: usize| (0..H).map(|i| w[r * H + i] * x[i] as f64).sum::<f64>();
                let mid: Vec<f64> = (0..M).map(|r| {
                    let (mut g, mut u) = (row(&want[0], r), row(&want[1], r));
                    if super::super::sizes::CLAMP { g = g.min(10.0); u = u.clamp(-10.0, 10.0); }
                    super::super::experts::act(g) * u
                }).collect();
                let out: Vec<f64> = (0..H).map(|r| (0..M).map(|i| want[2][r * M + i] * mid[i]).sum()).collect();
                let top = out.iter().fold(0f64, |a, b| a.max(b.abs()));
                let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
                unsafe { for q in 0..M / 32 { layer1(e.as_ptr(), kind, x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), kind, m.as_ptr(), q, one.as_mut_ptr()); } }
                for r in 0..H { assert!((out[r] - y[r] as f64).abs() < top * LIMIT && (out[r] - one[r] as f64).abs() < top * LIMIT, "{:?}, {r}: {} {} {}", types(kind), out[r], y[r], one[r]); }
            }
        }
    }
}
