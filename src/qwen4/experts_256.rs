// AVX2 kernels for experts that are not in VRAM (CPUs without AVX-512: Zen 3 and older). Same tiles, same results as the
// AVX-512 versions: down(silu(gate x) * (up x)), all three matrices Q8_0, FP32 sums.
use std::arch::x86_64::*;

pub const H: usize = 2048;
pub const M: usize = 512;
/// One expert, the same bytes in RAM and in VRAM: gate and up in one matrix of 1024 rows (32 of gate, 32 of up, and so on), its
/// scales (one f16 per 32 weights), down, its scales.
pub const W1: usize = 2 * M * H;
pub const S1: usize = W1 / 16;
pub const W2: usize = H * M;
pub const S2: usize = W2 / 16;
pub const SLOT: usize = W1 + S1 + W2 + S2;
/// Both matrices lie in tiles of 256 rows x 64 columns, the pieces the GPU's matrix units take at a time: the number of the block
/// of 32 weights (and of its scale) for matrix row `q`, block `c` of the `kb` blocks of a row.
pub const TILE: usize = 256;
pub fn place(q: usize, c: usize, kb: usize) -> usize { q / TILE * TILE * kb + c / 2 * TILE * 2 + q % TILE * 2 + c % 2 }
pub fn pair_row(up: usize, r: usize) -> usize { (r >> 5) * 64 + up * 32 + (r & 31) }

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// x / (1 + e^-x), 8 lanes.
#[inline(always)]
pub(super) unsafe fn silu8(x: __m256) -> __m256 {
    let s = _mm256_set1_ps;
    let t = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), s(88.0)), s(-100.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, s(-2.121_944_4e-4), _mm256_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] { p = _mm256_fmadd_ps(p, r, s(c)); }
    // scalef(p, n) = p * 2^n, by putting n into the exponent (clamped as scalef does)
    let e = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let e = _mm256_min_epi32(_mm256_max_epi32(e, _mm256_setzero_si256()), _mm256_set1_epi32(255));
    let k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e));
    _mm256_div_ps(x, _mm256_add_ps(_mm256_mul_ps(p, k), s(1.0)))
}
/// 32 bytes of weights (8 at a time), sign-extended to f32.
#[inline(always)]
unsafe fn block8(p: *const i8) -> [__m256; 4] {
    let w = |p: *const i8| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as _)));
    [w(p), w(p.add(8)), w(p.add(16)), w(p.add(24))]
}
#[inline(always)]
unsafe fn scales(s: *const u16, n: usize, out: *mut f32) {
    let mut i = 0;
    while i < n { _mm256_storeu_ps(out.add(i), _mm256_cvtph_ps(_mm_loadu_si128(s.add(i) as _))); i += 8; }
}

/// 32 rows from row `q` on, times x. Step by step through the tiles, so that memory is read in pieces of 2 KiB.
#[inline(always)]
unsafe fn rows32<const KB: usize>(w: *const u8, s: *const u8, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let mut a = [[_mm256_setzero_ps(); 2]; 32];
    let mut sc = [0f32; 64];
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        let p = w.add(at * 32) as *const i8;
        if c + 2 < KB { for l in 0..32 { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
        scales((s as *const u16).add(at), 64, sc.as_mut_ptr());
        let xp = x.add(c * 32);
        let v = [_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24)),
                 _mm256_loadu_ps(xp.add(32)), _mm256_loadu_ps(xp.add(40)), _mm256_loadu_ps(xp.add(48)), _mm256_loadu_ps(xp.add(56))];
        for r in 0..32 {
            let (b0, b1) = (block8(p.add(r * 64)), block8(p.add(r * 64 + 32)));
            // each 16 weight half is summed in 8 lanes: columns j and j + 16
            let d = _mm256_fmadd_ps(b0[2], v[2], _mm256_mul_ps(b0[0], v[0]));
            let d2 = _mm256_fmadd_ps(b0[3], v[3], _mm256_mul_ps(b0[1], v[1]));
            let e = _mm256_fmadd_ps(b1[2], v[6], _mm256_mul_ps(b1[0], v[4]));
            let e2 = _mm256_fmadd_ps(b1[3], v[7], _mm256_mul_ps(b1[1], v[5]));
            let (s0, s1) = (_mm256_set1_ps(*sc.get_unchecked(r * 2)), _mm256_set1_ps(*sc.get_unchecked(r * 2 + 1)));
            a[r][0] = _mm256_fmadd_ps(d, s0, _mm256_fmadd_ps(d2, s0, a[r][0]));
            a[r][1] = _mm256_fmadd_ps(e, s1, _mm256_fmadd_ps(e2, s1, a[r][1]));
        }
    }
    for r in 0..32 { out[r] = hsum(_mm256_add_ps(a[r][0], a[r][1])); }
}
/// Values r0..r1 of silu(gate x) * (up x); both bounds are multiples of 32.
pub unsafe fn layer1(e: *const u8, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let s = e.add(W1);
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        rows32::<64>(e, s, pair_row(0, b), x, &mut g);
        rows32::<64>(e, s, pair_row(1, b), x, &mut u);
        for i in (0..32).step_by(8) { _mm256_storeu_ps(mid.add(b + i), _mm256_mul_ps(silu8(_mm256_loadu_ps(g.as_ptr().add(i))), _mm256_loadu_ps(u.as_ptr().add(i)))); }
    }
}
pub const PIECES: usize = 16;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (55.0, 2.6);
/// Piece `q` of the second layer.
pub unsafe fn layer2(e: *const u8, mid: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W1 + S1);
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) { rows32::<16>(w, w.add(W2), b, mid, &mut *(out.add(b) as *mut [f32; 32])); }
}

/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of 16 rows x 64 columns is decoded once into L1 and meets all of them.
#[inline(always)]
unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    #[repr(align(64))]
    struct Piece([f32; 16 * 64]);
    let mut piece = Piece([0.0; 16 * 64]);
    let pp = piece.0.as_mut_ptr();
    let mut sc = [0f32; 32];
    for q in (0..rows).step_by(16) {
        let mut a = [[_mm256_setzero_ps(); 16]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            let p = w.add(at * 32) as *const i8;
            if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
            scales((s as *const u16).add(at), 32, sc.as_mut_ptr());
            for b in 0..32 {
                let f = _mm256_set1_ps(*sc.get_unchecked(b));
                let v = block8(p.add(b * 32));
                _mm256_store_ps(pp.add(b * 32), _mm256_mul_ps(v[0], f));
                _mm256_store_ps(pp.add(b * 32 + 8), _mm256_mul_ps(v[1], f));
                _mm256_store_ps(pp.add(b * 32 + 16), _mm256_mul_ps(v[2], f));
                _mm256_store_ps(pp.add(b * 32 + 24), _mm256_mul_ps(v[3], f));
            }
            for (t, xt) in x.iter().enumerate() {
                let xp = xt.add(c * 32);
                let v = [_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24)),
                         _mm256_loadu_ps(xp.add(32)), _mm256_loadu_ps(xp.add(40)), _mm256_loadu_ps(xp.add(48)), _mm256_loadu_ps(xp.add(56))];
                let at = a.get_unchecked_mut(t);
                for r in 0..16 {
                    let rp = pp.add(r * 64);
                    let mut d = _mm256_setzero_ps();
                    for k in 0..8 { d = _mm256_fmadd_ps(_mm256_load_ps(rp.add(k * 8)), v[k], d); }
                    at[r] = _mm256_add_ps(at[r], d);
                }
            }
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..16 { *yt.add(q + r) = hsum(a[t][r]); } }
    }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are 2048 floats each.
pub unsafe fn expert(e: *const u8, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let base = tmp.as_mut_ptr();
    let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
    gemm::<64>(e, e.add(W1), x, 2 * M, &both);
    let mid: Vec<*const f32> = both.iter().map(|&b| {
        for r in (0..M).step_by(8) { _mm256_storeu_ps(b.add(2 * M + r), _mm256_mul_ps(silu8(_mm256_loadu_ps(b.add(pair_row(0, r)))), _mm256_loadu_ps(b.add(pair_row(1, r))))); }
        b.add(2 * M) as *const f32
    }).collect();
    let w = e.add(W1 + S1);
    gemm::<16>(w, w.add(W2), &mid, H, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn one_token_or_many() {
        let mut seed = 1u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let mut e = vec![0u8; SLOT];
        for (at, n) in [(0, W1), (W1 + S1, W2)] { for b in &mut e[at..at + n] { *b = (next() % 255) as i8 as u8; } }
        for (at, n) in [(W1, S1), (W1 + S1 + W2, S2)] { for i in 0..n / 2 { let h = crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-5); e[at + i * 2..at + i * 2 + 2].copy_from_slice(&h.to_le_bytes()); } }
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let w = |at: usize, r: usize, k: usize, i: usize, s: usize| { let b = place(r, i / 32, k / 32); e[at + b * 32 + i % 32] as i8 as f64 * crate::gguf::f16_to_f32(u16::from_le_bytes([e[s + b * 2], e[s + b * 2 + 1]])) as f64 };
        let mut many = vec![vec![0f32; H]; 5];
        unsafe { expert(e.as_ptr(), &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
        for (x, y) in xs.iter().zip(&many) {
            let row = |up, r| (0..H).map(|i| w(0, pair_row(up, r), H, i, W1) * x[i] as f64).sum::<f64>();
            let mid: Vec<f64> = (0..M).map(|r| { let g = row(0, r); g / (1.0 + (-g).exp()) * row(1, r) }).collect();
            let want: Vec<f64> = (0..H).map(|r| (0..M).map(|i| w(W1 + S1, r, M, i, W1 + S1 + W2) * mid[i]).sum()).collect();
            let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
            let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
            unsafe { for q in 0..16 { layer1(e.as_ptr(), x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), m.as_ptr(), q, one.as_mut_ptr()); } }
            for r in 0..H { assert!((want[r] - y[r] as f64).abs() < top * 2e-6 && (want[r] - one[r] as f64).abs() < top * 2e-6, "{r}: {} {} {}", want[r], y[r], one[r]); }
        }
    }
}
