// AVX2 versions of the kernels above for CPUs without AVX-512 (Zen 3 and older). Same numbers, same sums.
/// One expert's memory and which of KINDS it is.
#[derive(Clone, Copy)]
pub struct Matrix<const TY: u32> { m: *const u8, n: usize }

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// q of 32 weights as four vectors of f32 (8 lanes each): the first 16 weights, then the next 16.
#[inline(always)]
unsafe fn block<const TY: u32>(low: *const u8, ext: *const u32, k: usize) -> [__m256; 4] {
    let v = _mm_loadu_si128(low.add(k * 16) as _);
    let f = _mm_set1_epi8(15);
    let mut q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(v), f), _mm_and_si128(v, f));
    let upper = |p: *const u32| _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(p.read_unaligned() as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), _mm256_set1_epi8(1));
    if TY == Q5_K { q = _mm256_or_si256(q, _mm256_slli_epi16::<4>(upper(ext.add(k)))); }
    if TY == Q6_K { q = _mm256_or_si256(q, _mm256_or_si256(_mm256_slli_epi16::<4>(upper(ext.add(k * 2))), _mm256_slli_epi16::<5>(upper(ext.add(k * 2 + 1))))); }
    let lo = _mm256_castsi256_si128(q);
    let hi = _mm256_extracti128_si256::<1>(q);
    [
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo))),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi))),
    ]
}
/// Per 32 weights: what the first and the second 16 are multiplied by, and what is taken off after that.
struct Scales { a: [f32; 64], b: [f32; 64], la: [f32; 64], lb: [f32; 64] }
impl Scales { fn new() -> Scales { Scales { a: [0.0; 64], b: [0.0; 64], la: [0.0; 64], lb: [0.0; 64] } } }
impl<const TY: u32> Matrix<TY> {
    /// For `rows` rows from `q` on, two blocks each from block `at` on, which begin at block `c` of their rows.
    #[inline(always)]
    unsafe fn scales(&self, q: usize, c: usize, kb: usize, at: usize, rows: usize, s: &mut Scales) {
        let sc = self.m.add(sc_at(self.n) + at * 2);
        let sup = self.m.add(sup_at(self.n));
        for r in 0..rows {
            let p = sup.add(((q + r) * (kb / 8) + c / 8) * 4) as *const u16;
            let (d, l) = (f16_to_f32(p.read_unaligned()), f16_to_f32(p.add(1).read_unaligned()));
            for i in [r * 2, r * 2 + 1] {
                let (x, y) = (*sc.add(i * 2), *sc.add(i * 2 + 1));
                if TY == Q6_K { (s.a[i], s.b[i]) = (d * x as i8 as f32, d * y as i8 as f32); (s.la[i], s.lb[i]) = (s.a[i] * 32.0, s.b[i] * 32.0); }
                else { s.a[i] = d * x as f32; s.b[i] = s.a[i]; s.la[i] = l * y as f32; s.lb[i] = s.la[i]; }
            }
        }
    }
    /// 32 rows from row `q` on, times x. `sums`: the sums of x over every 16 columns.
    #[inline(always)]
    unsafe fn rows32<const KB: usize>(&self, q: usize, x: *const f32, sums: &[f32], out: &mut [f32; 32]) {
        let mut a = [[_mm256_setzero_ps(); 2]; 32];
        let mut off = [0f32; 32];
        let mut s = Scales::new();
        let ext = self.m.add(ext_at(self.n)) as *const u32;
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(self.m.add((at + TILE * 2) * 16 + l * 64) as _); } }
            self.scales(q, c, KB, at, 32, &mut s);
            let xp = x.add(c * 32);
            let v = [_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24)),
                     _mm256_loadu_ps(xp.add(32)), _mm256_loadu_ps(xp.add(40)), _mm256_loadu_ps(xp.add(48)), _mm256_loadu_ps(xp.add(56))];
            let t = &sums[c * 2..c * 2 + 4];
            for r in 0..32 {
                let (i, j) = (r * 2, r * 2 + 1);
                let b0 = block::<TY>(self.m, ext, at + i);
                let b1 = block::<TY>(self.m, ext, at + j);
                // first 16 weights of each block take s.a, the next 16 s.b (for Q4_K/Q5_K the two are equal)
                let g0 = _mm256_fmadd_ps(b0[1], v[1], _mm256_mul_ps(b0[0], v[0]));
                let g1 = _mm256_fmadd_ps(b0[3], v[3], _mm256_mul_ps(b0[2], v[2]));
                let g2 = _mm256_fmadd_ps(b1[1], v[5], _mm256_mul_ps(b1[0], v[4]));
                let g3 = _mm256_fmadd_ps(b1[3], v[7], _mm256_mul_ps(b1[2], v[6]));
                a[r][0] = _mm256_fmadd_ps(g0, _mm256_set1_ps(s.a[i]), a[r][0]);
                a[r][0] = _mm256_fmadd_ps(g2, _mm256_set1_ps(s.a[j]), a[r][0]);
                a[r][1] = _mm256_fmadd_ps(g1, _mm256_set1_ps(s.b[i]), a[r][1]);
                a[r][1] = _mm256_fmadd_ps(g3, _mm256_set1_ps(s.b[j]), a[r][1]);
                if TY == Q6_K { off[r] += s.la[i] * t[0] + s.lb[i] * t[1] + s.la[j] * t[2] + s.lb[j] * t[3]; }
                else { off[r] += s.la[i] * (t[0] + t[1]) + s.la[j] * (t[2] + t[3]); }
            }
        }
        for r in 0..32 { out[r] = hsum(_mm256_add_ps(a[r][0], a[r][1])) - off[r]; }
    }
    /// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of 16 rows x 64 columns is decoded once into L1 and meets all of them.
    #[inline(always)]
    unsafe fn gemm<const KB: usize>(&self, x: &[*const f32], rows: usize, y: &[*mut f32]) {
        #[repr(align(64))]
        struct Piece([f32; 16 * 64]);
        let mut piece = Piece([0.0; 16 * 64]);
        let pp = piece.0.as_mut_ptr();
        let mut s = Scales::new();
        let ext = self.m.add(ext_at(self.n)) as *const u32;
        for q in (0..rows).step_by(16) {
            let mut a = [[_mm256_setzero_ps(); 16]; 32];
            for c in (0..KB).step_by(2) {
                let at = place(q, c, KB);
                if c + 2 < KB { for l in 0..8 { _mm_prefetch::<_MM_HINT_T0>(self.m.add((at + TILE * 2) * 16 + l * 64) as _); } }
                self.scales(q, c, KB, at, 16, &mut s);
                for b in 0..32 {
                    let v = block::<TY>(self.m, ext, at + b);
                    let sa = _mm256_set1_ps(s.a[b]); let la = _mm256_set1_ps(s.la[b]);
                    let sb = _mm256_set1_ps(s.b[b]); let lb = _mm256_set1_ps(s.lb[b]);
                    _mm256_store_ps(pp.add(b * 32), _mm256_fmsub_ps(v[0], sa, la));
                    _mm256_store_ps(pp.add(b * 32 + 8), _mm256_fmsub_ps(v[1], sa, la));
                    _mm256_store_ps(pp.add(b * 32 + 16), _mm256_fmsub_ps(v[2], sb, lb));
                    _mm256_store_ps(pp.add(b * 32 + 24), _mm256_fmsub_ps(v[3], sb, lb));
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
}
unsafe fn sums<const N: usize>(x: *const f32) -> [f32; N] { std::array::from_fn(|i| hsum(_mm256_add_ps(_mm256_loadu_ps(x.add(i * 16)), _mm256_loadu_ps(x.add(i * 16 + 8))))) }
unsafe fn up<const TY: u32>(e: *const u8, kind: usize) -> Matrix<TY> { Matrix { m: e.add(up_at(kind)), n: N1 } }

pub unsafe fn layer1(e: *const u8, kind: usize, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let t = sums::<{ H / 16 }>(x);
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        for (up_, out) in [(0, &mut g), (1, &mut u)] {
            if kind & 1 == 0 { up::<Q4_K>(e, kind).rows32::<64>(pair_row(up_, b), x, &t, out) } else { up::<Q5_K>(e, kind).rows32::<64>(pair_row(up_, b), x, &t, out) }
        }
        for i in (0..32).step_by(8) { _mm256_storeu_ps(mid.add(b + i), _mm256_mul_ps(silu8(_mm256_loadu_ps(g.as_ptr().add(i))), _mm256_loadu_ps(u.as_ptr().add(i)))); }
    }
}
pub unsafe fn layer2(e: *const u8, kind: usize, mid: *const f32, q: usize, out: *mut f32) {
    let t = sums::<{ M / 16 }>(mid);
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) {
        let o = &mut *(out.add(b) as *mut [f32; 32]);
        if kind & 2 != 0 { Matrix::<Q6_K> { m: e, n: N2 }.rows32::<16>(b, mid, &t, o) } else { Matrix::<Q5_K> { m: e, n: N2 }.rows32::<16>(b, mid, &t, o) }
    }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are 2048 floats each.
pub unsafe fn expert(e: *const u8, kind: usize, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let base = tmp.as_mut_ptr();
    let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
    if kind & 1 == 0 { up::<Q4_K>(e, kind).gemm::<64>(x, 2 * M, &both) } else { up::<Q5_K>(e, kind).gemm::<64>(x, 2 * M, &both) }
    let mid: Vec<*const f32> = both.iter().map(|&b| {
        for r in (0..M).step_by(8) { _mm256_storeu_ps(b.add(2 * M + r), _mm256_mul_ps(silu8(_mm256_loadu_ps(b.add(pair_row(0, r)))), _mm256_loadu_ps(b.add(pair_row(1, r))))); }
        b.add(2 * M) as *const f32
    }).collect();
    if kind & 2 != 0 { Matrix::<Q6_K> { m: e, n: N2 }.gemm::<16>(&mid, H, out) } else { Matrix::<Q5_K> { m: e, n: N2 }.gemm::<16>(&mid, H, out) }
}
