// Rows of weights in IQ1_M, IQ2_XXS and IQ2_XS times a vector, straight from the bytes of the model file, FP32 sums.
//
// Qwen4's experts are sorted into another layout (qwen4/iq.rs), which takes 3.6 bits per weight. Here that would be nearly twice the
// file's 1.75 to 2.3 bits, and memory is what DeepSeek is short of. So an expert stays as it is, wherever it lies: on the SSD, in RAM, in VRAM.
//
// A block has 256 weights of a row. It is opened first: which entry of a codebook each group of 8 weights is, which weights are negative,
// and what each 16 of them are multiplied by. Entry times scale is exact in f32. Every row has four sums of 16 lanes, weights 0-15, 16-31,
// 32-47 and 48-63 of every 64; the AVX2 code does the same in the same order, and so does the code for many tokens: the bits are equal.
use crate::cpu::wide;
use crate::gguf::{f16_to_f32, IQ1_M, IQ2_XS, IQ2_XXS};
use crate::qwen4::iq;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Bytes of 256 weights.
pub const fn block(ty: u32) -> usize { match ty { IQ1_M => 56, IQ2_XXS => 66, IQ2_XS => 74, _ => 0 } }
/// Bytes of `n` weights.
pub const fn bytes(ty: u32, n: usize) -> usize { n / 256 * block(ty) }
pub fn known(ty: u32) -> bool { block(ty) != 0 }

/// `two`: the sizes of IQ2_XXS's 256 entries, then of IQ2_XS's 512, as f32. `one`: IQ1_M's 4096 as signed bytes; as f32 they would not
/// fit into the first-level cache.
#[repr(C, align(64))]
struct Tables { two: [[f32; 8]; 768], one: [u64; 4096] }
const ONE_AT: usize = 1792; // where IQ1_M's entries begin in iq::Grids
fn tables() -> &'static Tables {
    static T: OnceLock<Box<Tables>> = OnceLock::new();
    T.get_or_init(|| {
        let g = &iq::tables().eight;
        Box::new(Tables { two: std::array::from_fn(|e| std::array::from_fn(|i| (g[e] >> (8 * i)) as u8 as f32)), one: std::array::from_fn(|e| g[ONE_AT + e]) })
    })
}

/// An opened block: entries, signs (bit i of word c: weight 32c + i), and the scale of every 16 weights.
#[repr(C, align(64))]
struct Open { idx: [u16; 32], sgn: [u32; 8], sc: [f32; 16] }
const EMPTY: Open = Open { idx: [0; 32], sgn: [0; 8], sc: [0.0; 16] };

/// IQ1_M hides the f16 of a block in the upper bits of its four words with scales.
#[inline(always)]
unsafe fn unit<const TY: u32>(b: *const u8) -> u16 {
    if TY != IQ1_M { return (b as *const u16).read_unaligned(); }
    let v = (b.add(48) as *const u64).read_unaligned();
    ((v >> 12 & 0xF) | (v >> 24 & 0xF0) | (v >> 36 & 0xF00) | (v >> 48 & 0xF000)) as u16
}

mod w512 {
    use super::*;
    /// Four times 7 bits of signs per word, a byte each: adds the eighth, which makes the number of negative weights even.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    unsafe fn eighth(s: __m256i) -> __m256i {
        let a = _mm256_xor_si256(s, _mm256_srli_epi32::<4>(s));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<2>(a));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<1>(a));
        _mm256_or_si256(s, _mm256_slli_epi32::<7>(_mm256_and_si256(a, _mm256_set1_epi32(0x01010101))))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    unsafe fn open<const TY: u32>(b: *const u8, o: &mut Open) {
        let d = _mm512_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128(unit::<TY>(b) as i32)), _mm_set_ss(0.125)));
        let scales = |s: __m512i| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_or_si512(_mm512_slli_epi32::<1>(s), _mm512_set1_epi32(1))), d);
        let (idx, sc);
        match TY {
            // 8 times: four indices, then four times 7 bits of signs and the scale
            IQ2_XXS => {
                let z = _mm512_loadu_si512(b.add(2) as _);
                idx = _mm512_cvtepu8_epi16(_mm512_cvtepi64_epi32(z));
                let a = _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(z));
                let part = |v: __m256i, m: i32| _mm256_and_si256(v, _mm256_set1_epi32(m));
                let s = _mm256_or_si256(_mm256_or_si256(part(a, 0x7F), part(_mm256_slli_epi32::<1>(a), 0x7F00)), _mm256_or_si256(part(_mm256_slli_epi32::<2>(a), 0x7F0000), part(_mm256_slli_epi32::<3>(a), 0x7F000000)));
                _mm256_store_si256(o.sgn.as_mut_ptr() as _, eighth(s));
                sc = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7), _mm512_castsi256_si512(_mm256_srli_epi32::<28>(a)));
            }
            // 32 times 9 bits of index and 7 of signs, then the scales, 4 bits each
            IQ2_XS => {
                let z = _mm512_loadu_si512(b.add(2) as _);
                idx = _mm512_add_epi16(_mm512_and_si512(z, _mm512_set1_epi16(511)), _mm512_set1_epi16(256));
                _mm256_store_si256(o.sgn.as_mut_ptr() as _, eighth(_mm512_cvtepi16_epi8(_mm512_srli_epi16::<9>(z))));
                let v = _mm_loadl_epi64(b.add(66) as _);
                let low = _mm_set1_epi8(15);
                sc = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low)));
            }
            // the low bytes of 32 indices, four more bits for each, four words with four scales of 3 bits
            _ => {
                let (v, low) = (_mm_loadu_si128(b.add(32) as _), _mm_set1_epi8(15));
                let (l, h) = (_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
                let more = _mm512_cvtepu8_epi16(_mm256_set_m128i(_mm_unpackhi_epi8(l, h), _mm_unpacklo_epi8(l, h)));
                idx = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256(b as _)), _mm512_slli_epi16::<8>(more));
                let w = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), _mm512_castsi128_si512(_mm_cvtepu16_epi32(_mm_loadl_epi64(b.add(48) as _))));
                sc = _mm512_and_si512(_mm512_srlv_epi32(w, _mm512_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9)), _mm512_set1_epi32(7));
            }
        }
        _mm512_store_si512(o.idx.as_mut_ptr() as _, idx);
        _mm512_store_ps(o.sc.as_mut_ptr(), scales(sc));
    }
    /// Weights 32c .. 32c + 31 of an opened block.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    unsafe fn weights<const TY: u32>(o: &Open, t: &Tables, c: usize) -> [__m512; 2] {
        let e = |l: usize| *o.idx.get_unchecked(c * 4 + l) as usize;
        let sc = |i: usize| _mm512_set1_ps(*o.sc.get_unchecked(c * 2 + i));
        if TY == IQ1_M {
            let g = |l: usize| t.one.as_ptr().add(e(l)) as *const i8;
            let two = |a: *const i8, b: *const i8| _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(a as _)), b as _));
            let w = |a: usize, i: usize| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(two(g(a), g(a + 1)))), sc(i));
            return [w(0, 0), w(2, 1)];
        }
        let s = *o.sgn.get_unchecked(c);
        let w = |a: usize, i: usize, k: u32| {
            let g = |l: usize| _mm256_load_ps(t.two.get_unchecked(e(l)).as_ptr());
            let v = _mm512_mul_ps(_mm512_insertf32x8::<1>(_mm512_castps256_ps512(g(a)), g(a + 1)), sc(i));
            _mm512_mask_xor_ps(v, k as u16, v, _mm512_set1_ps(-0.0))
        };
        [w(0, 0, s), w(2, 1, s >> 16)]
    }
    /// Rows `r0..r1` of a matrix of `kb` blocks per row, times x.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub unsafe fn rows<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: *const f32, out: *mut f32) {
        let (t, mut o) = (tables(), EMPTY);
        let mut p = m.add(r0 * kb * block(TY));
        for r in r0..r1 {
            let mut a = [_mm512_setzero_ps(); 4];
            for b in 0..kb {
                _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD) as _);
                _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD + 64) as _);
                open::<TY>(p, &mut o);
                p = p.add(block(TY));
                for c in 0..8 {
                    let w = weights::<TY>(&o, t, c);
                    let xp = x.add(b * 256 + c * 32);
                    let k = c % 2 * 2;
                    a[k] = _mm512_fmadd_ps(w[0], _mm512_loadu_ps(xp), a[k]);
                    a[k + 1] = _mm512_fmadd_ps(w[1], _mm512_loadu_ps(xp.add(16)), a[k + 1]);
                }
            }
            *out.add(r - r0) = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
        }
    }
    /// The same for many vectors: 16 rows x 256 columns are opened once, into the first-level cache, and meet all of them.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub unsafe fn gemm<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32], sums: &mut Vec<__m512>) {
        #[repr(align(64))]
        struct Piece([f32; 16 * 256]);
        let (t, mut o, mut piece) = (tables(), EMPTY, Piece([0.0; 16 * 256]));
        let pp = piece.0.as_mut_ptr();
        for q in (r0..r1).step_by(16) {
            let n = 16.min(r1 - q);
            sums.clear();
            sums.resize(x.len() * 64, _mm512_setzero_ps());
            for b in 0..kb {
                for r in 0..n {
                    let p = m.add(((q + r) * kb + b) * block(TY));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY)) as _);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY) + 64) as _);
                    open::<TY>(p, &mut o);
                    for c in 0..8 { let w = weights::<TY>(&o, t, c); _mm512_store_ps(pp.add(r * 256 + c * 32), w[0]); _mm512_store_ps(pp.add(r * 256 + c * 32 + 16), w[1]); }
                }
                for (i, xt) in x.iter().enumerate() {
                    let xp = xt.add(b * 256);
                    for r in (0..n).step_by(4) { // four rows share a load of x; rows past the last are whatever was there and go nowhere
                        let s = sums.as_mut_ptr().add(i * 64 + r * 4);
                        let mut a: [__m512; 16] = std::array::from_fn(|j| _mm512_load_ps(s.add(j) as _));
                        for c in (0..16).step_by(4) {
                            for k in 0..4 {
                                let v = _mm512_loadu_ps(xp.add((c + k) * 16));
                                for j in 0..4 { a[j * 4 + k] = _mm512_fmadd_ps(_mm512_load_ps(pp.add((r + j) * 256 + (c + k) * 16)), v, a[j * 4 + k]); }
                            }
                        }
                        for (j, v) in a.iter().enumerate() { _mm512_store_ps(s.add(j) as _, *v); }
                    }
                }
            }
            for (i, yt) in y.iter().enumerate() {
                for r in 0..n { let a = &sums[i * 64 + r * 4..][..4]; *yt.add(q - r0 + r) = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3]))); }
            }
        }
    }
}
/// How far ahead of the row memory is asked for: the processor's own look-ahead stops at every page of 4 KiB.
const AHEAD: usize = 1024;

mod w256 {
    use super::*;
    use crate::cpu::{add2, sum16};
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn eighth(s: __m256i) -> __m256i {
        let a = _mm256_xor_si256(s, _mm256_srli_epi32::<4>(s));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<2>(a));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<1>(a));
        _mm256_or_si256(s, _mm256_slli_epi32::<7>(_mm256_and_si256(a, _mm256_set1_epi32(0x01010101))))
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn open<const TY: u32>(b: *const u8, o: &mut Open) {
        let d = _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128(unit::<TY>(b) as i32)), _mm_set_ss(0.125)));
        let scales = |s: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(s), _mm256_set1_epi32(1))), d);
        let low = _mm_set1_epi8(15);
        let ip = o.idx.as_mut_ptr();
        let sp = o.sc.as_mut_ptr();
        match TY {
            IQ2_XXS => {
                let (u, v) = (_mm256_loadu_ps(b.add(2) as _), _mm256_loadu_ps(b.add(34) as _));
                let sort = |x: __m256| _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(x));
                let (i, a) = (sort(_mm256_shuffle_ps::<0b10001000>(u, v)), sort(_mm256_shuffle_ps::<0b11011101>(u, v)));
                _mm256_store_si256(ip as _, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(i)));
                _mm256_store_si256(ip.add(16) as _, _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(i)));
                let part = |v: __m256i, m: i32| _mm256_and_si256(v, _mm256_set1_epi32(m));
                let s = _mm256_or_si256(_mm256_or_si256(part(a, 0x7F), part(_mm256_slli_epi32::<1>(a), 0x7F00)), _mm256_or_si256(part(_mm256_slli_epi32::<2>(a), 0x7F0000), part(_mm256_slli_epi32::<3>(a), 0x7F000000)));
                _mm256_store_si256(o.sgn.as_mut_ptr() as _, eighth(s));
                let sc = _mm256_srli_epi32::<28>(a);
                _mm256_store_ps(sp, scales(_mm256_permutevar8x32_epi32(sc, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3))));
                _mm256_store_ps(sp.add(8), scales(_mm256_permutevar8x32_epi32(sc, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7))));
            }
            IQ2_XS => {
                let (u, v) = (_mm256_loadu_si256(b.add(2) as _), _mm256_loadu_si256(b.add(34) as _));
                let entry = |x: __m256i| _mm256_add_epi16(_mm256_and_si256(x, _mm256_set1_epi16(511)), _mm256_set1_epi16(256));
                _mm256_store_si256(ip as _, entry(u));
                _mm256_store_si256(ip.add(16) as _, entry(v));
                let s = _mm256_permute4x64_epi64::<0b11011000>(_mm256_packus_epi16(_mm256_srli_epi16::<9>(u), _mm256_srli_epi16::<9>(v)));
                _mm256_store_si256(o.sgn.as_mut_ptr() as _, eighth(s));
                let v = _mm_loadl_epi64(b.add(66) as _);
                let n = _mm_unpacklo_epi8(_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
                _mm256_store_ps(sp, scales(_mm256_cvtepu8_epi32(n)));
                _mm256_store_ps(sp.add(8), scales(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(n))));
            }
            _ => {
                let v = _mm_loadu_si128(b.add(32) as _);
                let (l, h) = (_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
                let entry = |at: usize, more: __m128i| _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(b.add(at) as _)), _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(more)));
                _mm256_store_si256(ip as _, entry(0, _mm_unpacklo_epi8(l, h)));
                _mm256_store_si256(ip.add(16) as _, entry(16, _mm_unpackhi_epi8(l, h)));
                let w = _mm256_castsi128_si256(_mm_cvtepu16_epi32(_mm_loadl_epi64(b.add(48) as _)));
                let sc = |at: __m256i| scales(_mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(w, at), _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9)), _mm256_set1_epi32(7)));
                _mm256_store_ps(sp, sc(_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1)));
                _mm256_store_ps(sp.add(8), sc(_mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3)));
            }
        }
    }
    /// Weights 32c .. 32c + 31 of an opened block, by eights.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn weights<const TY: u32>(o: &Open, t: &Tables, c: usize) -> [__m256; 4] {
        let e = |l: usize| *o.idx.get_unchecked(c * 4 + l) as usize;
        let sc = |l: usize| _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + l / 2));
        if TY == IQ1_M {
            let w = |l: usize| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(t.one.as_ptr().add(e(l)) as _))), sc(l));
            return [w(0), w(1), w(2), w(3)];
        }
        let s = _mm256_set1_epi32(*o.sgn.get_unchecked(c) as i32);
        let w = |l: usize, up: __m256i| {
            let minus = _mm256_and_ps(_mm256_castsi256_ps(_mm256_sllv_epi32(s, up)), _mm256_set1_ps(-0.0));
            _mm256_xor_ps(_mm256_mul_ps(_mm256_load_ps(t.two.get_unchecked(e(l)).as_ptr()), sc(l)), minus)
        };
        [w(0, _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24)), w(1, _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16)),
         w(2, _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8)), w(3, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))]
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: *const f32, out: *mut f32) {
        let (t, mut o) = (tables(), EMPTY);
        let mut p = m.add(r0 * kb * block(TY));
        for r in r0..r1 {
            let mut a = [_mm256_setzero_ps(); 8];
            for b in 0..kb {
                _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD) as _);
                _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD + 64) as _);
                open::<TY>(p, &mut o);
                p = p.add(block(TY));
                for c in (0..8).step_by(2) {
                    let xp = x.add(b * 256 + c * 32);
                    let w = weights::<TY>(&o, t, c);
                    for l in 0..4 { a[l] = _mm256_fmadd_ps(w[l], _mm256_loadu_ps(xp.add(l * 8)), a[l]); }
                    let w = weights::<TY>(&o, t, c + 1);
                    for l in 0..4 { a[4 + l] = _mm256_fmadd_ps(w[l], _mm256_loadu_ps(xp.add(32 + l * 8)), a[4 + l]); }
                }
            }
            *out.add(r - r0) = sum16(add2(add2([a[0], a[1]], [a[2], a[3]]), add2([a[4], a[5]], [a[6], a[7]])));
        }
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn gemm<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32], sums: &mut Vec<__m256>) {
        #[repr(align(32))]
        struct Piece([f32; 8 * 256]);
        let (t, mut o, mut piece) = (tables(), EMPTY, Piece([0.0; 8 * 256]));
        let pp = piece.0.as_mut_ptr();
        for q in (r0..r1).step_by(8) {
            let n = 8.min(r1 - q);
            sums.clear();
            sums.resize(x.len() * 64, _mm256_setzero_ps());
            for b in 0..kb {
                for r in 0..n {
                    let p = m.add(((q + r) * kb + b) * block(TY));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY)) as _);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY) + 64) as _);
                    open::<TY>(p, &mut o);
                    for c in 0..8 { for (l, w) in weights::<TY>(&o, t, c).into_iter().enumerate() { _mm256_store_ps(pp.add(r * 256 + c * 32 + l * 8), w); } }
                }
                for (i, xt) in x.iter().enumerate() {
                    let xp = xt.add(b * 256);
                    for r in 0..n {
                        let s = sums.as_mut_ptr().add(i * 64 + r * 8);
                        let mut a: [__m256; 8] = std::array::from_fn(|j| _mm256_load_ps(s.add(j) as _));
                        for c in 0..4 { for (j, a) in a.iter_mut().enumerate() { *a = _mm256_fmadd_ps(_mm256_load_ps(pp.add(r * 256 + c * 64 + j * 8)), _mm256_loadu_ps(xp.add(c * 64 + j * 8)), *a); } }
                        for (j, v) in a.iter().enumerate() { _mm256_store_ps(s.add(j) as _, *v); }
                    }
                }
            }
            for (i, yt) in y.iter().enumerate() {
                for r in 0..n { let a = &sums[i * 64 + r * 8..][..8]; *yt.add(q - r0 + r) = sum16(add2(add2([a[0], a[1]], [a[2], a[3]]), add2([a[4], a[5]], [a[6], a[7]]))); }
            }
        }
    }
}

macro_rules! by_type { ($ty:expr, $m:ident :: $f:ident ( $($a:expr),* )) => { match $ty { IQ1_M => $m::$f::<IQ1_M>($($a),*), IQ2_XXS => $m::$f::<IQ2_XXS>($($a),*), IQ2_XS => $m::$f::<IQ2_XS>($($a),*), _ => unreachable!("type {} is not read here", $ty) } } }
/// Rows `r0..r1` of a matrix of type `ty` with `k` columns, times x. out[0] is row r0.
pub unsafe fn rows(ty: u32, m: *const u8, k: usize, r0: usize, r1: usize, x: *const f32, out: *mut f32) {
    if wide() { by_type!(ty, w512::rows(m, k / 256, r0, r1, x, out)) } else { by_type!(ty, w256::rows(m, k / 256, r0, r1, x, out)) }
}
/// The same for many vectors, to the same bits.
pub unsafe fn gemm(ty: u32, m: *const u8, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    thread_local! { static A: std::cell::RefCell<(Vec<__m512>, Vec<__m256>)> = const { std::cell::RefCell::new((vec![], vec![])) }; }
    A.with(|a| { let (a, b) = &mut *a.borrow_mut(); if wide() { by_type!(ty, w512::gemm(m, k / 256, r0, r1, x, y, a)) } else { by_type!(ty, w256::gemm(m, k / 256, r0, r1, x, y, b)) } })
}
/// The f32 every weight of a block is multiplied by, besides its scale: for checks.
#[allow(dead_code)]
pub fn unit_of(ty: u32, b: &[u8]) -> f32 { f16_to_f32(unsafe { match ty { IQ1_M => unit::<IQ1_M>(b.as_ptr()), _ => unit::<IQ2_XS>(b.as_ptr()) } }) * 0.125 }

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::cpu::tests::same;
    use crate::qwen4::iq::tests::plain;
    pub const ALL: [u32; 3] = [IQ1_M, IQ2_XXS, IQ2_XS];
    pub fn dice(mut seed: u32) -> impl FnMut() -> u32 { move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 } }
    /// A made-up matrix with rows of `kb` blocks, and room behind it, as every matrix but the last has.
    pub fn made_up(ty: u32, rows: usize, kb: usize, next: &mut impl FnMut() -> u32) -> Vec<u8> {
        let mut m: Vec<u8> = (0..rows * kb).flat_map(|_| iq::made_up(ty, next)).collect();
        m.resize(m.len() + 4096, 0);
        m
    }
    #[test] fn rows_as_the_file_describes_them() {
        let mut next = dice(3);
        for ty in ALL { for kb in [9, 20] {
            let (n, k) = (37, kb * 256);
            let m = made_up(ty, n, kb, &mut next);
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..k).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let mut got = vec![0f32; n - 2];
            unsafe { rows(ty, m.as_ptr(), k, 2, n, xs[0].as_ptr(), got.as_mut_ptr()) };
            for r in 2..n {
                let w: Vec<f64> = m[r * kb * block(ty)..(r + 1) * kb * block(ty)].chunks_exact(block(ty)).flat_map(|b| plain(ty, b)).collect();
                let (sum, size) = w.iter().zip(&xs[0]).fold((0f64, 0f64), |a, (w, x)| (a.0 + w * *x as f64, a.1 + (w * *x as f64).abs()));
                assert!(size > 0.0 && (sum - got[r - 2] as f64).abs() < size * 2e-7, "type {ty}, row {r}: {} instead of {sum}", got[r - 2]);
            }
            // many at once, to the bit
            let mut many = vec![vec![0f32; n - 2]; 5];
            unsafe { gemm(ty, m.as_ptr(), k, 2, n, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>()) };
            for (x, y) in xs.iter().zip(&many) {
                unsafe { rows(ty, m.as_ptr(), k, 2, n, x.as_ptr(), got.as_mut_ptr()) };
                assert!(got.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()), "type {ty}: one vector and many differ");
            }
        } }
    }
    #[test] fn both_kinds_of_code_agree() {
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") { return; }
        let mut next = dice(8);
        for ty in ALL {
            let m = made_up(ty, 33, 9, &mut next);
            let x: Vec<Vec<f32>> = (0..3).map(|_| (0..2304).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let xp: Vec<_> = x.iter().map(|x| x.as_ptr()).collect();
            let (mut a, mut b) = (vec![vec![0f32; 33]; 4], vec![vec![0f32; 33]; 4]);
            let ap: Vec<_> = a.iter_mut().map(|y| y.as_mut_ptr()).collect();
            let bp: Vec<_> = b.iter_mut().map(|y| y.as_mut_ptr()).collect();
            unsafe {
                by_type!(ty, w512::rows(m.as_ptr(), 9, 0, 33, xp[0], ap[3])); by_type!(ty, w256::rows(m.as_ptr(), 9, 0, 33, xp[0], bp[3]));
                by_type!(ty, w512::gemm(m.as_ptr(), 9, 0, 33, &xp, &ap[..3], &mut vec![])); by_type!(ty, w256::gemm(m.as_ptr(), 9, 0, 33, &xp, &bp[..3], &mut vec![]));
            }
            assert!(a.concat().iter().all(|v| v.is_finite() && *v != 0.0));
            same(&a.concat(), &b.concat(), &format!("type {ty}"));
        }
    }
}
