// AVX2 kernels for experts that are not in VRAM (CPUs without AVX-512: Zen 3 and older). Same layouts and results as the
// AVX-512 versions; W2 lies column by column there too, because most of its inputs are exactly zero.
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

static LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// (16 tanh(x / 16))^2 for x > 0, else 0. 8 lanes at a time.
#[inline(always)]
unsafe fn act8(x: __m256) -> __m256 {
    let s = _mm256_set1_ps;
    let t = _mm256_mul_ps(x, s(-0.125)); // -2 (x / 16)
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, s(-2.121_944_4e-4), _mm256_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] { p = _mm256_fmadd_ps(p, r, s(c)); }
    p = _mm256_mul_ps(p, r); // e^r - 1
    // scalef(1.0, n) = 2^n, by putting n into the exponent (clamped so an out-of-range n gives 0, as scalef does)
    let e = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let e = _mm256_min_epi32(_mm256_max_epi32(e, _mm256_setzero_si256()), _mm256_set1_epi32(255));
    let k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e));
    let em1 = _mm256_fmadd_ps(p, k, _mm256_sub_ps(k, s(1.0))); // e^t - 1
    let th = _mm256_div_ps(em1, _mm256_add_ps(em1, s(2.0))); // -tanh(x / 16)
    let y = _mm256_mul_ps(th, s(16.0));
    _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps()), _mm256_mul_ps(y, y))
}
pub unsafe fn act(y: *mut f32, n: usize) {
    let mut i = 0;
    while i + 8 <= n { _mm256_storeu_ps(y.add(i), act8(_mm256_loadu_ps(y.add(i)))); i += 8; }
    while i < n { let x = *y.add(i); *y.add(i) = if x > 0.0 { let th = (x / 16.0).tanh() * 16.0; th * th } else { 0.0 }; i += 1; }
}

#[inline(always)]
unsafe fn scales(s: *const u8, n: usize, out: *mut f32) {
    for b in (0..n).step_by(8) {
        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.add(b) as _));
        _mm256_storeu_ps(out.add(b), _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)));
    }
}

/// The 16-entry nibble table as two 8-lane AVX2 vectors.
#[derive(Clone, Copy)]
struct Table { lo: __m256, hi: __m256 }
#[inline(always)]
unsafe fn table() -> Table { Table { lo: _mm256_loadu_ps(LUT.as_ptr()), hi: _mm256_loadu_ps(LUT.as_ptr().add(8)) } }
/// 8 nibbles (0..15) -> the 8 LUT values. AVX2 has no 16-entry permute: two 8-entry ones and a blend on bit 3.
#[inline(always)]
unsafe fn look(t: Table, q: __m256i) -> __m256 {
    let lo = _mm256_permutevar8x32_ps(t.lo, q);
    let hi = _mm256_permutevar8x32_ps(t.hi, q);
    let pick = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(q)); // bit 3 -> sign bit -> choose the upper half
    _mm256_blendv_ps(lo, hi, pick)
}
/// One 32-column block of a row: lo nibbles -> columns 0..15, hi nibbles -> 16..31.
#[inline(always)]
unsafe fn block_weights(t: Table, p: *const u8) -> [__m256; 4] {
    let q0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as _));        // bytes 0..7
    let q1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(8) as _)); // bytes 8..15
    [look(t, q0), look(t, q1), look(t, _mm256_srli_epi32::<4>(q0)), look(t, _mm256_srli_epi32::<4>(q1))]
}

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline(always)]
unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
    let t = table();
    let mut sc = [0f32; 128];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [_mm256_setzero_ps(); 4];
        let mut b = 0usize;
        while b + 1 < KB {
            for j in 0..2 {
                let bj = b + j;
                let v = block_weights(t, p.add(bj * 16));
                let xp = x.add(bj * 32);
                let d0 = _mm256_fmadd_ps(v[2], _mm256_loadu_ps(xp.add(16)), _mm256_mul_ps(v[0], _mm256_loadu_ps(xp)));
                let d1 = _mm256_fmadd_ps(v[3], _mm256_loadu_ps(xp.add(24)), _mm256_mul_ps(v[1], _mm256_loadu_ps(xp.add(8))));
                let sv = _mm256_set1_ps(sc[bj]);
                a[2 * j] = _mm256_fmadd_ps(d0, sv, a[2 * j]);
                a[2 * j + 1] = _mm256_fmadd_ps(d1, sv, a[2 * j + 1]);
            }
            b += 2;
        }
        if b < KB {
            let v = block_weights(t, p.add(b * 16));
            let xp = x.add(b * 32);
            let d0 = _mm256_fmadd_ps(v[2], _mm256_loadu_ps(xp.add(16)), _mm256_mul_ps(v[0], _mm256_loadu_ps(xp)));
            let d1 = _mm256_fmadd_ps(v[3], _mm256_loadu_ps(xp.add(24)), _mm256_mul_ps(v[1], _mm256_loadu_ps(xp.add(8))));
            let sv = _mm256_set1_ps(sc[b]);
            a[0] = _mm256_fmadd_ps(d0, sv, a[0]);
            a[1] = _mm256_fmadd_ps(d1, sv, a[1]);
        }
        *y.add(r) = hsum(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    }
}
/// Rows r0..r1 of the first layer of one expert, activation included.
pub unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    gemv::<24>(e, e.add(W_NIB), lat, r0, r1, inter);
    act(inter.add(r0), r1 - r0);
}
pub const ROWS: usize = 128; // rows of W2 in one piece
pub const PIECES: usize = L / ROWS;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (35.0, 1.6);
/// One 8-byte group of scale bytes -> 8 f32 scales (2^(byte - 127)).
#[inline(always)]
unsafe fn widen8(bytes: i64) -> __m256 {
    let e = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes));
    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e))
}
/// Piece `q` of the second layer: rows q * 128 .. + 128. Reads only the columns whose input is not zero.
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL + q * I * 64);
    let s = e.add(2 * W_NIB + W_SCL + q * I / 32 * ROWS);
    let mut list = [0i32; I];
    let mut n = 0;
    for c in 0..I { if *inter.add(c) != 0.0 { list[n] = c as i32; n += 1; } }
    const AHEAD: usize = 40; // columns
    for &c in &list[..n.min(AHEAD)] { _mm_prefetch::<_MM_HINT_T0>(w.add(c as usize * 64) as _); }
    let t = table();
    let mut acc = [[_mm256_setzero_ps(); 16]; 4];
    // scales: for each block of 32 columns, two 64-byte halves; shuffle each 128-bit lane so rows 2i,2i+1 come first
    // and rows 64+2i,64+2i+1 second, eight rows to a 64-bit group.
    let mask = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
                                0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    let mut i = 0;
    while i < n {
        let b = list[i] as usize / 32;
        let mut a = [_mm256_setzero_ps(); 16];
        while i < n && list[i] as usize / 32 == b {
            let c = list[i] as usize;
            if i + AHEAD < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[i + AHEAD] as usize * 64) as _); }
            let p = w.add(c * 64);
            let x = _mm256_set1_ps(*inter.add(c));
            for j in 0..8 {
                let q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(j * 8) as _));
                let lo = look(t, q8);
                let hi = look(t, _mm256_srli_epi32::<4>(q8));
                a[j] = _mm256_fmadd_ps(lo, x, a[j]);
                a[8 + j] = _mm256_fmadd_ps(hi, x, a[8 + j]);
            }
            i += 1;
        }
        let sb = s.add(b * ROWS);
        let to = &mut acc[b & 3];
        for h in 0..2 {
            let v = [_mm256_loadu_si256(sb.add(h * 64) as _), _mm256_loadu_si256(sb.add(h * 64 + 32) as _)];
            for (vi, vo) in v.into_iter().enumerate() {
                let sh = _mm256_shuffle_epi8(vo, mask);
                for (pi, lane) in [_mm256_castsi256_si128(sh), _mm256_extracti128_si256::<1>(sh)].into_iter().enumerate() {
                    let ja = h * 4 + vi * 2 + pi; // 8-row group of rows 0..63
                    let sc_a = widen8(_mm_cvtsi128_si64(lane));
                    let sc_b = widen8(_mm_cvtsi128_si64(_mm_srli_si128::<8>(lane)));
                    to[ja] = _mm256_fmadd_ps(a[ja], sc_a, to[ja]);
                    to[8 + ja] = _mm256_fmadd_ps(a[8 + ja], sc_b, to[8 + ja]);
                }
            }
        }
    }
    for j in 0..16 {
        let v = _mm256_add_ps(_mm256_add_ps(acc[0][j], acc[1][j]), _mm256_add_ps(acc[2][j], acc[3][j]));
        _mm256_storeu_ps(out.add(q * ROWS + j * 8), v);
    }
}
/// Brings W2 from the order of the file (rows of blocks: one scale, then 16 bytes for 32 columns) into the one above.
pub unsafe fn pack2(src: *const u8, dst: *mut u8) {
    let low = _mm_set1_epi8(15);
    for q in 0..PIECES {
        for b in 0..I / 32 {
            let from = |r: usize| src.add(((q * ROWS + r) * (I / 32) + b) * 17);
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

/// Y[t][r] = W[r] . X[t] for several tokens: each weight row is decoded once into L1.
#[inline(always)]
unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let t = table();
    #[repr(align(64))]
    struct Row([f32; 4096]);
    let mut row = Row([0.0; 4096]);
    let rp = row.0.as_mut_ptr();
    let mut sc = [0f32; 128];
    let k = KB * 32;
    for r in 0..rows {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        for b in 0..KB {
            let v = block_weights(t, p.add(b * 16));
            let sv = _mm256_set1_ps(sc[b]);
            _mm256_store_ps(rp.add(b * 32), _mm256_mul_ps(v[0], sv));
            _mm256_store_ps(rp.add(b * 32 + 8), _mm256_mul_ps(v[1], sv));
            _mm256_store_ps(rp.add(b * 32 + 16), _mm256_mul_ps(v[2], sv));
            _mm256_store_ps(rp.add(b * 32 + 24), _mm256_mul_ps(v[3], sv));
        }
        let mut tt = 0;
        while tt < x.len() {
            let m = (x.len() - tt).min(4);
            let mut a = [[_mm256_setzero_ps(); 2]; 4];
            let mut c = 0;
            while c < k {
                let v0 = _mm256_load_ps(rp.add(c));
                let v1 = _mm256_load_ps(rp.add(c + 8));
                let v2 = _mm256_load_ps(rp.add(c + 16));
                let v3 = _mm256_load_ps(rp.add(c + 24));
                for j in 0..m {
                    let xp = (*x.get_unchecked(tt + j)).add(c);
                    a[j][0] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xp), a[j][0]);
                    a[j][1] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), a[j][1]);
                    a[j][0] = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xp.add(16)), a[j][0]);
                    a[j][1] = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xp.add(24)), a[j][1]);
                }
                c += 32;
            }
            for j in 0..m { *(*y.get_unchecked(tt + j)).add(r) = hsum(_mm256_add_ps(a[j][0], a[j][1])); }
            tt += m;
        }
    }
}
/// One whole expert for many tokens. `lat[t]` and `out[t]` are 768 floats each.
pub unsafe fn expert(e: *const u8, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    gemm::<24>(e, e.add(W_NIB), lat, I, &mid);
    for m in &mid { act(*m, I); }
    for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn second_layer_by_columns() {
        let mut x = 12345u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let src: Vec<u8> = (0..W_SCL * 17).map(|i| if i % 17 == 0 { 110 + (rnd() % 12) as u8 } else { rnd() as u8 }).collect();
        #[repr(align(64))] #[derive(Clone)] struct A([u8; 64]);
        let mut e = vec![A([0; 64]); SLOT / 64];
        let p = e.as_mut_ptr() as *mut u8;
        unsafe { pack2(src.as_ptr(), p.add(W_NIB + W_SCL)) };
        let inter: Vec<f32> = (0..I).map(|_| if rnd() % 6 == 0 { (rnd() % 1000) as f32 / 100.0 } else { 0.0 }).collect();
        let mut out = vec![0f32; L];
        for q in 0..PIECES { unsafe { layer2(p, inter.as_ptr(), q, out.as_mut_ptr()) }; }
        for r in 0..L {
            let want: f64 = (0..I).map(|c| { let b = &src[(r * 128 + c / 32) * 17..]; let v = b[1 + c % 16] >> (c % 32 / 16 * 4) & 15; LUT[v as usize] as f64 * f32::from_bits((b[0] as u32) << 23) as f64 * inter[c] as f64 }).sum();
            assert!((out[r] as f64 - want).abs() < 1e-4 * want.abs().max(0.1), "row {r}: {} instead of {want}", out[r]);
        }
    }
}
