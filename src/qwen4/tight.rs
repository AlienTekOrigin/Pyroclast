// The kernels of avx512.rs for the tight formats of kq.rs (i-quants of 2 and 3 bits), for processors with AVX-512 VBMI (Zen 4, Ice Lake and later).
//
// The codebooks know only three to eight sizes. So an entry is kept as 2 or 3 bits per weight, and 64 entries are looked up at once. What comes out
// are 4 bits per weight, the size's number and the sign, and one more look-up makes 16 numbers of them. The sums are those of avx512.rs, in the same
// order: the same results to the last bit.
use super::super::experts::{place_in, tile};
use super::super::iq;
use super::super::kq::{ask, book_at, by16, ext_of, fours, scales_of, squeezed, tight2_at, Matrix, Scales, AHEAD};
use crate::gguf::{IQ2_XS, IQ2_XXS};
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Whether this processor can.
#[inline]
pub fn here() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| is_x86_feature_detected!("avx512vbmi"))
}

/// A codebook. `planes`: for entry e the numbers of its sizes, those of weights 0 to 3 and 4 to 7 with 2 bits each, or with `fours` those of
/// weights 0, 1 and 2, 3 with 4 bits each. `number`: what 4 bits mean, the uppermost is the sign.
#[repr(align(64))] struct Book { planes: [[u8; 1024]; 2], number: [f32; 16] }
const fn entries(ty: u32) -> usize { if fours(ty) { if squeezed(ty) { 256 } else { 512 } } else { match ty { IQ2_XXS => 256, IQ2_XS => 512, _ => 1024 } } }
fn book<const TY: u32>() -> &'static Book {
    static BOOKS: [OnceLock<Box<Book>>; 5] = [const { OnceLock::new() }; 5];
    let which = if fours(TY) { 3 + squeezed(TY) as usize } else { match TY { IQ2_XXS => 0, IQ2_XS => 1, _ => 2 } };
    BOOKS[which].get_or_init(|| {
        let (g, wide) = (iq::tables(), if fours(TY) { 4 } else { 8 });
        let size = |e: usize, j: usize| (if fours(TY) { g.four[book_at(TY) + e] as u64 } else { g.eight[book_at(TY) + e] } >> (8 * j)) as u8;
        let mut sizes: Vec<u8> = (0..entries(TY)).flat_map(|e| (0..wide).map(move |j| size(e, j))).collect();
        sizes.sort();
        sizes.dedup();
        let (most, each, bits) = if fours(TY) { (8, 2, 4) } else { (4, 4, 2) }; // sizes, and how many weights with how many bits make a byte
        assert!(sizes.len() <= most, "more sizes than fit");
        let number = |i: usize| { let v = sizes.get(i % most).copied().unwrap_or(0) as f32; if i & 8 != 0 { -v } else { v } };
        let mut b = Box::new(Book { planes: [[0; 1024]; 2], number: std::array::from_fn(number) });
        for e in 0..entries(TY) { for j in 0..wide { b.planes[j / each][e] |= (sizes.iter().position(|&s| s == size(e, j)).unwrap() as u8) << (bits * (j % each)); } }
        b
    })
}

const fn bytes(f: [u8; 64]) -> __m512i { unsafe { std::mem::transmute(f) } }
const fn words(f: [u32; 16]) -> __m512i { unsafe { std::mem::transmute(f) } }
/// The registers are put together within quarters, so the blocks are dealt out to these first: place D of 16 gets four weights' entries of a block
/// (EIGHT: block), or with `fours` the four entries of half a block (FOUR: half).
const EIGHT: [u32; 16] = { let mut a = [0; 16]; let mut d = 0; while d < 16 { a[d] = (d as u32 % 4) * 4 + d as u32 / 4; d += 1; } a };
const FOUR: [u32; 16] = { let mut a = [0; 16]; let mut d = 0; while d < 16 { a[d] = (d as u32 % 4 / 2) * 8 + d as u32 / 4 * 2 + d as u32 % 2; d += 1; } a };
const fn scaled(of: [u32; 16], by: u32, and: u32) -> __m512i { let mut a = of; let mut i = 0; while i < 16 { a[i] = a[i] * by + and; i += 1; } words(a) }
/// Every byte gets the bits from `each` * (its number in its four) on of the four it lies in.
const fn fields(each: u8) -> __m512i { let mut a = [0u8; 64]; let mut i = 0; while i < 64 { a[i] = (i as u8 % 8 / 4) * 32 + (i as u8 % 4) * each; i += 1; } bytes(a) }
/// The same with `fours`, where the second half of a block begins at bit `half`.
const fn halves(each: u8, half: u8) -> __m512i { let mut a = [0u8; 64]; let mut i = 0; while i < 64 { a[i] = (i as u8 % 8 / 4) * 32 + (FOUR[i / 4] as u8 % 2) * half + (i as u8 % 4) * each; i += 1; } bytes(a) }
const fn small(f: [u8; 16]) -> __m512i { let mut a = [0u8; 64]; let mut i = 0; while i < 64 { a[i] = f[i % 16]; i += 1; } bytes(a) }
/// Two numbers of 2 bits, apart.
const APART: __m512i = small([0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33]);
/// The signs of weights 0 and 1 of four, and of 2 and 3.
const SIGN01: __m512i = small([0, 0x08, 0x80, 0x88, 0, 0x08, 0x80, 0x88, 0, 0x08, 0x80, 0x88, 0, 0x08, 0x80, 0x88]);
const SIGN23: __m512i = small([0, 0, 0, 0, 0x08, 0x08, 0x08, 0x08, 0x80, 0x80, 0x80, 0x80, 0x88, 0x88, 0x88, 0x88]);
const ODD: __m512i = small([0, 0x80, 0x80, 0, 0x80, 0, 0, 0x80, 0x80, 0, 0, 0x80, 0, 0x80, 0x80, 0]);
/// Weight i of 16 in the lowest 4 bits of number i.
const EACH: __m512i = { let mut a = [0u8; 64]; let mut i = 0; while i < 64 { a[i] = (i / 4 * 4) as u8; i += 1; } bytes(a) };

/// The eighth sign of every 8 makes the number of negative weights even.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn even(s: __m512i) -> __m512i {
    let (low, s) = (_mm512_set1_epi8(15), _mm512_and_si512(s, _mm512_set1_epi8(127)));
    _mm512_ternarylogic_epi64::<0xF6>(s, _mm512_shuffle_epi8(ODD, _mm512_and_si512(s, low)), _mm512_shuffle_epi8(ODD, _mm512_and_si512(_mm512_srli_epi16::<4>(s), low)))
}
/// 64 entries of a plane. `eighth`, `ninth`, `tenth`: those bits of the entries' numbers.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn look<const N: usize>(plane: &[u8; 1024], at: __m512i, eighth: u64, ninth: u64, tenth: u64) -> __m512i {
    let p = plane.as_ptr() as *const __m512i;
    let q = |i: usize| _mm512_mask_blend_epi8(eighth, _mm512_permutex2var_epi8(_mm512_load_si512(p.add(i * 4)), at, _mm512_load_si512(p.add(i * 4 + 1))), _mm512_permutex2var_epi8(_mm512_load_si512(p.add(i * 4 + 2)), at, _mm512_load_si512(p.add(i * 4 + 3))));
    if N == 256 { return q(0); }
    let h = |i: usize| _mm512_mask_blend_epi8(ninth, q(i * 2), q(i * 2 + 1));
    if N == 512 { h(0) } else { _mm512_mask_blend_epi8(tenth, h(0), h(1)) }
}
#[repr(align(64))] struct Piece([u64; 128]);
/// 4 bits for every weight of `blocks` blocks (a multiple of 16) from block `k` on: two numbers per block, of 16 weights each.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
unsafe fn unpack<const TY: u32>(b: &Book, m: &Matrix<TY>, k: usize, blocks: usize, out: &mut Piece) {
    let (first, second, last) = (m.m.add(k * 8), m.m.add(tight2_at(m.n) + k * 2), m.m.add(ext_of(TY, m.n) + k * 4));
    let out = out.0.as_mut_ptr() as *mut __m512i;
    let low = _mm512_set1_epi8(15);
    let upper = |v: __m512i| _mm512_and_si512(_mm512_srli_epi16::<4>(v), low);
    let pick = |t: __m512i, i: __m512i| _mm512_shuffle_epi8(t, i);
    macro_rules! find { ($plane:expr, $at:expr, $m:expr) => { if entries(TY) == 256 { look::<256>(&b.planes[$plane], $at, $m.0, 0, 0) } else if entries(TY) == 512 { look::<512>(&b.planes[$plane], $at, $m.0, $m.1, 0) } else { look::<1024>(&b.planes[$plane], $at, $m.0, $m.1, $m.2) } } }
    if fours(TY) {
        for i in 0..blocks / 8 {
            let at = _mm512_permutexvar_epi32(const { scaled(FOUR, 1, 0) }, _mm512_loadu_si512(first.add(i * 64) as _));
            let block = const { let mut a = FOUR; let mut i = 0; while i < 16 { a[i] = a[i] / 2 * 2; i += 1; } words(a) }; // where its block is, in steps of half a number of 64 bits
            let ninth = if squeezed(TY) { 0 } else {
                let h = _mm512_permutexvar_epi32(block, _mm512_cvtepu16_epi64(_mm_loadu_si128(second.add(i * 16) as _)));
                _mm512_test_epi8_mask(_mm512_multishift_epi64_epi8(const { halves(1, 4) }, h), _mm512_set1_epi8(1))
            };
            let mut s = _mm512_cvtepu32_epi64(_mm256_loadu_si256(last.add(i * 32) as _));
            if squeezed(TY) { s = even(_mm512_multishift_epi64_epi8(const { fields(7) }, s)); }
            let s = _mm512_and_si512(_mm512_multishift_epi64_epi8(const { halves(4, 16) }, _mm512_permutexvar_epi32(block, s)), low);
            let bits = (_mm512_movepi8_mask(at), ninth, 0);
            let (p, q) = (_mm512_or_si512(find!(0, at, bits), pick(SIGN01, s)), _mm512_or_si512(find!(1, at, bits), pick(SIGN23, s)));
            _mm512_store_si512(out.add(i * 2), _mm512_unpacklo_epi8(p, q));
            _mm512_store_si512(out.add(i * 2 + 1), _mm512_unpackhi_epi8(p, q));
        }
        return;
    }
    for i in 0..blocks / 16 {
        let (f, g) = (_mm512_loadu_si512(first.add(i * 128) as _), _mm512_loadu_si512(first.add(i * 128 + 64) as _));
        let at = _mm512_permutex2var_epi32(f, const { scaled(EIGHT, 2, 0) }, g);
        let mut s = _mm512_permutex2var_epi32(f, const { scaled(EIGHT, 2, 1) }, g);
        let (mut ninth, mut tenth) = (0, 0);
        if squeezed(TY) { s = even(_mm512_multishift_epi64_epi8(const { fields(7) }, s)); } else {
            let h = _mm512_permutexvar_epi32(const { scaled(EIGHT, 1, 0) }, _mm512_cvtepu16_epi32(_mm256_loadu_si256(second.add(i * 32) as _)));
            let h = _mm512_multishift_epi64_epi8(const { fields(2) }, h);
            (ninth, tenth) = (_mm512_test_epi8_mask(h, _mm512_set1_epi8(1)), _mm512_test_epi8_mask(h, _mm512_set1_epi8(2)));
        }
        let bits = (_mm512_movepi8_mask(at), ninth, tenth);
        let (p, q, s, t) = (find!(0, at, bits), find!(1, at, bits), _mm512_and_si512(s, low), upper(s));
        let or = |a, b| _mm512_or_si512(a, b);
        let (w0, w1) = (or(pick(APART, _mm512_and_si512(p, low)), pick(SIGN01, s)), or(pick(APART, upper(p)), pick(SIGN23, s)));
        let (w2, w3) = (or(pick(APART, _mm512_and_si512(q, low)), pick(SIGN01, t)), or(pick(APART, upper(q)), pick(SIGN23, t)));
        let (a, c) = (_mm512_unpacklo_epi8(w0, w1), _mm512_unpacklo_epi8(w2, w3));
        let (b, d) = (_mm512_unpackhi_epi8(w0, w1), _mm512_unpackhi_epi8(w2, w3));
        for (j, v) in [_mm512_unpacklo_epi16(a, c), _mm512_unpackhi_epi16(a, c), _mm512_unpacklo_epi16(b, d), _mm512_unpackhi_epi16(b, d)].into_iter().enumerate() { _mm512_store_si512(out.add(i * 4 + j), v); }
    }
}
#[inline]
#[target_feature(enable = "avx512f,avx512vbmi")]
unsafe fn sixteen(number: __m512, bits: u64) -> __m512 { _mm512_permutexvar_ps(_mm512_multishift_epi64_epi8(EACH, _mm512_set1_epi64(bits as i64)), number) }

/// `k_rows32` of avx512.rs.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
pub unsafe fn rows32<const TY: u32, const KB: usize>(m: Matrix<TY>, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let (mut a, mut s, mut piece, b) = ([_mm512_setzero_ps(); 32], Scales::new(), Piece([0; 128]), book::<TY>());
    let number = _mm512_load_ps(b.number.as_ptr());
    let (all, far) = (m.n / (KB * 32), AHEAD * 2);
    for c in (0..far.min(KB)).step_by(2) { ask(&m, place_in(all, q, c, KB)); }
    for c in (0..KB).step_by(2) {
        let at = place_in(all, q, c, KB);
        if c + far < KB { ask(&m, place_in(all, q, c + far, KB)); }
        scales_of(&m, q, c, KB, at, 32, &mut s);
        unpack(b, &m, at, 64, &mut piece);
        let xp = x.add(c * 32);
        let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
        for r in 0..32 {
            let (i, j) = (r * 2, r * 2 + 1);
            let w = |i: usize| sixteen(number, *piece.0.get_unchecked(r * 4 + i));
            if by16(TY) {
                let sum = _mm512_fmadd_ps(_mm512_mul_ps(w(0), v[0]), _mm512_set1_ps(s.a[i]), a[r]);
                let sum = _mm512_fmadd_ps(_mm512_mul_ps(w(1), v[1]), _mm512_set1_ps(s.b[i]), sum);
                let sum = _mm512_fmadd_ps(_mm512_mul_ps(w(2), v[2]), _mm512_set1_ps(s.a[j]), sum);
                a[r] = _mm512_fmadd_ps(_mm512_mul_ps(w(3), v[3]), _mm512_set1_ps(s.b[j]), sum);
            } else {
                let d = _mm512_fmadd_ps(w(1), v[1], _mm512_mul_ps(w(0), v[0]));
                let e = _mm512_fmadd_ps(w(3), v[3], _mm512_mul_ps(w(2), v[2]));
                a[r] = _mm512_fmadd_ps(e, _mm512_set1_ps(s.a[j]), _mm512_fmadd_ps(d, _mm512_set1_ps(s.a[i]), a[r]));
            }
        }
    }
    for r in 0..32 { out[r] = _mm512_reduce_add_ps(a[r]); }
}
/// `blocks` blocks from block `k` on as numbers, for `k_gemm` of avx512.rs and for tests.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
pub unsafe fn numbers<const TY: u32>(m: &Matrix<TY>, k: usize, blocks: usize, to: *mut f32) {
    let (mut piece, b) = (Piece([0; 128]), book::<TY>());
    unpack(b, m, k, blocks, &mut piece);
    let number = _mm512_load_ps(b.number.as_ptr());
    for i in 0..blocks * 2 { _mm512_storeu_ps(to.add(i * 16), sixteen(number, piece.0[i])); }
}
#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::kq::{size, tight3_at, IQ2_T, IQ3_T, IQ3_U};
    #[test] fn same_bits_as_one_by_one() {
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") || !here() { return; }
        fn one<const TY: u32>() {
            const KB: usize = 48;
            let (rows, mut s) = (256, 88172645463325252u64);
            let mut next = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s >> 16 };
            let n = KB * 32 * rows;
            let mut w: Vec<u8> = (0..size(TY, n) + 64).map(|_| next() as u8).collect();
            for at in (0..n / 128).step_by(2) { w[tight3_at(TY, n) + at + 1] &= 0xBB; } // f16 without infinities
            if TY == IQ2_XS { for i in 0..n / 32 { w[tight2_at(n) + i * 2] &= 0x55; } } // its book has 512 entries: one upper bit each
            let m = || Matrix::<TY> { m: w.as_ptr(), n, ext: w[ext_of(TY, n)..].as_ptr() as _ };
            let x: Vec<f32> = (0..KB * 32).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect();
            let sums = [0f32; KB * 2];
            for q in (0..rows).step_by(32) {
                let (mut a, mut b) = ([0f32; 32], [0f32; 32]);
                unsafe { super::super::k_rows32::<TY, KB>(m(), q, x.as_ptr(), &sums, &mut a); rows32::<TY, KB>(m(), q, x.as_ptr(), &mut b); }
                assert!(a.iter().all(|v| v.is_finite() && *v != 0.0));
                crate::cpu::tests::same(&a, &b, &format!("type {TY}, row {q}"));
            }
            for k in (0..n / 32).step_by(32) {
                let mut b = [0f32; 1024];
                unsafe { numbers(&m(), k, 32, b.as_mut_ptr()); }
                for i in 0..32 { crate::cpu::tests::same(&unsafe { super::super::k_values(&m(), k + i) }, &b[i * 32..i * 32 + 32], &format!("type {TY}, block {}", k + i)); }
            }
        }
        one::<IQ2_T>(); one::<IQ2_XS>(); one::<IQ2_XXS>(); one::<IQ3_T>(); one::<IQ3_U>();
    }
}