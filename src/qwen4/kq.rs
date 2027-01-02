// The "K" formats of 4-bit files (Q4_K, Q5_K, Q6_K) as the kernels want them, and the experts in them that are not in VRAM.
//
// The file has blocks of 256 weights. A weight is scale * q - low (Q4_K, Q5_K: one scale and one low per 32 weights) or
// scale * (q - 32) (Q6_K: one scale per 16), where scale and low are small whole numbers times one f16 each per 256 weights.
// Here the same numbers lie sorted by kind, nothing is rounded. A matrix of n weights, in blocks of 32:
//   low 4 bits of q, 16 bytes per block: byte j holds weight j and, in its upper half, weight j + 16
//   2 bytes per block: scale and low, or the two scales
//   4 bytes per 256 weights of a row, row by row: the two f16
//   the upper bits of q, 4 bytes per block and bit: weight i has bit 8 * (i % 4) + i % 16 / 4 + i / 16 * 4
// 3-bit files have two more formats. They lie the same way, with one scale per 32 weights and one f16 d per 256, again unrounded:
//   IQ3_S: a weight is d * scale * v, v one of -15, -13 .. 15. The file has groups of four v as 9 bits and four signs; here q = (v + 15) / 2.
//   IQ4_XS: a weight is d * scale * STEPS[q], the scale a number from -32 to 31.
// Files with mixed experts have two formats with one f16 per 32 weights. It takes the place of scale and low, the two f16 per 256 stay 0:
//   Q8_0: a weight is f16 * q, q a signed byte. Its upper 4 bits lie like the lower ones, 16 bytes per block.
//   Q4_0: a weight is f16 * (q - 8).
// Files of any common formats (any.rs) have three more:
//   Q3_K: a weight is scale * (q - 4), one scale per 16 as in Q6_K.
//   Q2_K: a weight is scale * q - low, a scale and a low per 16: 4 bits each, the lows in the upper halves of the two bytes per block.
//   Q5_0: a weight is f16 * (q - 16), its fifth bit as in Q5_K.
// Their words may be IQ4_NL: a weight is f16 * STEPS[q].
// The Qwen models take five more, see `ALL` in any.rs:
//   Q4_1: a weight is scale * q + low, two f16 as in Q5_1 below, with the 4 bits of Q4_0.
//   IQ4_NL, as for the words.
//   IQ3_XXS and IQ2_S: the codebooks of these i-quants have few sizes, so that size and sign of a weight are one of 16 numbers, which 4
//   bits pick (LOOK). A weight is d * scale * a fourth or an eighth of that number; IQ3_XXS has a scale per 32 weights, IQ2_S one per 16.
//   IQ1_S, IQ1_M, IQ2_XXS and IQ2_XS are held as IQ2_S. That is more room than they take in the file; nothing is rounded.
//   IQ2_T is IQ2_S once more, for Flash-Next's experts: in the 2.56 bits per weight of the file instead of 4.6. Per block 8 bytes, the low
//   bytes of four indices and 32 signs; then 2 bytes per block, the upper bits of the indices and two scales of 4 bits; then an f16 per 256.
//   Hy4's experts in all i-quants of 2 and 3 bits lie like this, each with its own codebook. In IQ2_XXS and IQ3_XXS the number of negative
//   weights in every 8 is even: as in the file 28 bits say it all, and the scale has the other 4 of the 32, so there is no second part.
//   IQ3_T (IQ3_S) and IQ3_U (IQ3_XXS) have eight indices per block, of 4 weights each; their signs are a fourth part, 4 bytes per block.
//   Bits per weight: IQ2_XXS 2.06, IQ2_XS and IQ2_T 2.56, IQ3_U 3.06, IQ3_T 3.56; in the file 2.06, 2.31, 2.56, 3.06, 3.44.
// Qwen3.8-Flash-Next has down in one of two formats with f16 per 32 weights, without anything per 256: its rows are no multiple of that.
//   Q5_1: a weight is scale * q + low, two f16. The lows of all blocks follow their scales, then the upper bits as in Q5_K.
//   Q8_0: as above, its upper bits right behind the scales.
// In such files the layers differ much (4 to 8 bits). So that one slot fits all, a slot has only the low bits and the scales. The upper bits
// lie apart, for each expert gate and up's, then down's, and all of them stay in VRAM for good; the processor has a copy.
use super::experts::{glu, pair_row, H, M, PIECES};
use super::{avx2, avx512, iq};
use crate::cpu::wide;
use crate::gguf::{f16_to_f32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q1_0, Q2_0, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0};
use std::arch::x86_64::*;

/// IQ2_S, IQ3_S and IQ3_XXS about as tight as in the file. No GGUF file has these numbers for a matrix (they mean whole numbers there).
pub const IQ2_T: u32 = 24;
pub const IQ3_T: u32 = 26;
pub const IQ3_U: u32 = 27;
/// Formats that lie like this. Only experts do; everywhere else IQ2_XXS and IQ2_XS mean what the file has.
pub const fn is_tight(ty: u32) -> bool { matches!(ty, IQ2_T | IQ2_XXS | IQ2_XS) || fours(ty) }
/// Those with an index per 4 weights instead of 8.
pub const fn fours(ty: u32) -> bool { matches!(ty, IQ3_T | IQ3_U) }
/// Those whose signs and scale share 32 bits.
pub const fn squeezed(ty: u32) -> bool { matches!(ty, IQ2_XXS | IQ3_U) }
/// What a tight format is called in the file, and the other way round.
pub const fn in_file(ty: u32) -> u32 { match ty { IQ2_T => IQ2_S, IQ3_T => IQ3_S, IQ3_U => IQ3_XXS, _ => ty } }
pub const fn made_tight(ty: u32) -> u32 { match ty { IQ2_S => IQ2_T, IQ3_S => IQ3_T, IQ3_XXS => IQ3_U, _ => ty } }
/// Where its second and its third part begin.
pub const fn tight2_at(n: usize) -> usize { n / 4 }
pub const fn tight3_at(ty: u32, n: usize) -> usize { n / 4 + if squeezed(ty) { 0 } else { n / 16 } }
/// Bytes of a block of 32 weights in the first part of a matrix.
pub const fn first_of(ty: u32) -> usize { if is_tight(ty) { 8 } else { 16 } }
/// Where the parts of a matrix of `n` weights begin (after the low bits, at 0), and its size.
pub const fn sc_at(n: usize) -> usize { n / 2 }
pub const fn sup_at(n: usize) -> usize { n / 2 + n / 16 }
pub const fn ext_at(n: usize) -> usize { n / 2 + n / 16 + n / 64 }
/// Bytes of the upper bits, or of the signs of IQ3_T and IQ3_U.
pub const fn upper(ty: u32, n: usize) -> usize { match ty { Q5_K | Q5_1 | Q5_0 | IQ3_T | IQ3_U => n / 8, Q6_K => n / 4, Q8_0 => n / 2, _ => 0 } }
/// Formats with an f16 per 32 weights that is added. These lie where others have the two f16 per 256, one for every block.
pub const fn adds(ty: u32) -> bool { matches!(ty, Q4_1 | Q5_1) }
/// Where the upper bits of a matrix in this format begin.
pub const fn ext_of(ty: u32, n: usize) -> usize { if is_tight(ty) { tight3_at(ty, n) + n / 128 } else if adds(ty) { n / 2 + n / 8 } else { ext_at(n) } }
pub const fn size(ty: u32, n: usize) -> usize { ext_of(ty, n) + upper(ty, n) }
/// The same for Flash-Next's down: where the upper bits begin, and the size.
pub const fn tight_at(ty: u32, n: usize) -> usize { if ty == Q5_1 { n / 2 + n / 8 } else { n / 2 + n / 16 } }
pub const fn tight(ty: u32, n: usize) -> usize { tight_at(ty, n) + upper(ty, n) }

/// The kinds of experts: gate and up, down. The first four are those of UD-Q4_K_XL: gate and up 4 bits or (kind & 1) 5, down 5 bits or
/// (kind & 2) 6. The next three are those of UD-Q3_K_XL, then come those of files with mixed experts, and the last four are those of Flash-Next. Down comes first in a slot.
pub const KINDS: [(u32, u32); 19] = [(Q4_K, Q5_K), (Q5_K, Q5_K), (Q4_K, Q6_K), (Q5_K, Q6_K), (IQ3_S, Q4_K), (IQ4_XS, Q4_K), (Q4_K, Q4_K),
    (Q4_K, Q4_K), (Q4_K, Q6_K), (Q6_K, Q4_K), (Q6_K, Q6_K), (Q8_0, Q8_0), (Q4_0, Q4_0),
    (Q4_K, Q5_1), (Q5_K, Q5_1), (Q4_K, Q8_0), (Q5_K, Q8_0), (IQ4_XS, IQ4_XS), (IQ4_XS, Q5_K)];
const MIXED: usize = 7; // the first of them
pub const NEXT: usize = 13; // the first of Flash-Next's
pub const NEXT_END: usize = 17; // the first of Hy4's own kinds
const fn mixed(kind: usize) -> bool { kind >= MIXED && kind < NEXT }
/// The sorts of files, each with kernels of its own: 4 bits, 3 bits, mixed experts (the upper bits lie apart), Flash-Next, or anything
/// else in the common formats: see any.rs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sort { Four, Three, Mixed, Next, Any }
impl Sort {
    /// All but `Any`, whose experts are in any.rs.
    pub const ALL: &'static [Sort] = if super::sizes::NEXT { &[Sort::Next] } else { &[Sort::Four, Sort::Three, Sort::Mixed] };
    /// The kinds of experts such a file can have.
    pub const fn kinds(self) -> std::ops::Range<usize> { match self { Sort::Four => 0..4, Sort::Three => 4..MIXED, Sort::Mixed => MIXED..NEXT, Sort::Next => NEXT..NEXT_END, Sort::Any => 0..0 } }
    pub const fn slot(self) -> usize { match self { Sort::Four => SLOT, Sort::Three => SLOT3, Sort::Mixed => used(MIXED), Sort::Next => used(NEXT_END - 1), Sort::Any => 0 } }
    pub fn code(self) -> &'static [u8] { let g = crate::hip::gpu(); match self { Sort::Four => g.qwen4k(), Sort::Three => g.qwen4k3(), Sort::Mixed => g.qwen4km(), Sort::Next => g.qwen4f(), Sort::Any => if super::sizes::NEXT { g.qwen4g() } else { g.qwen4a() } } }
    pub fn find(self, up: u32, down: u32) -> Option<usize> { self.kinds().find(|&k| KINDS[k] == (up, down)) }
    /// What the kernels call a kind.
    pub const fn number(self, kind: usize) -> i32 { (if let Sort::Next = self { kind - NEXT } else { kind }) as i32 }
}
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = super::sizes::KQ_COST;
/// What `time_cpu` finds on the same PC: microseconds per expert with 1 token and with 32. PYROCLAST_PACE=1 prints them.
pub const TIMED: (f64, f64) = super::sizes::KQ_TIMED;
pub const N1: usize = 2 * M * H;
pub const N2: usize = H * M;
/// Where gate and up begin.
pub const fn up_at(kind: usize) -> usize { if kind >= NEXT && kind < NEXT_END { tight(KINDS[kind].1, N2) } else if mixed(kind) { ext_at(N2) } else { size(KINDS[kind].1, N2) } }
/// Bytes of an expert; a slot has room for the largest kind in its file.
pub const fn used(kind: usize) -> usize { up_at(kind) + if mixed(kind) { ext_at(N1) } else { size(KINDS[kind].0, N1) } }
/// Bytes of an expert that lie apart: gate and up's upper bits, then down's.
pub const fn apart(kind: usize) -> usize { if mixed(kind) { upper(KINDS[kind].0, N1) + upper(KINDS[kind].1, N2) } else { 0 } }
pub const SLOT: usize = used(3);
pub const SLOT3: usize = used(4);

/// The numbers of IQ4_XS and of IQ4_NL.
pub const STEPS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// Four times the numbers of IQ3_XXS, eight times those of IQ2_S (and IQ2_XXS, IQ2_XS), then of IQ1_M: sizes of grids.rs, with their signs.
const STEPS_X3: [i8; 16] = [4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62];
const STEPS_X2: [i8; 16] = [8, 25, 43, 60, -8, -25, -43, -60, -9, -7, -1, 1, 7, 9, 0, 0];
/// Which of LOOK the 4 bits of a format pick from; 0: they are the number itself.
pub const fn look(ty: u32) -> usize { match ty { IQ4_XS | IQ4_NL => 1, IQ3_XXS => 2, IQ2_S => 3, _ => 0 } }
/// The numbers 0 to 15, and what `look` says, + 128: as the kernels look them up. FOUR: as floats, 4 bits are looked up at once.
pub static LOOK: [[u8; 16]; 4] = { let (mut t, mut i) = ([[0; 16]; 4], 0); while i < 16 { t[0][i] = i as u8; t[1][i] = (STEPS[i] as i32 + 128) as u8; t[2][i] = (STEPS_X3[i] as i32 + 128) as u8; t[3][i] = (STEPS_X2[i] as i32 + 128) as u8; i += 1; } t };
pub static FOUR: [[f32; 16]; 4] = { let (mut t, mut i) = ([[0.0; 16]; 4], 0); while i < 64 { t[i / 16][i % 16] = LOOK[i / 16][i % 16] as f32; i += 1; } t };
/// What a look-up number is multiplied by besides scale and f16.
const fn part(ty: u32) -> f32 { match ty { IQ3_XXS | IQ3_U => 0.25, IQ2_S | IQ2_T | IQ2_XXS | IQ2_XS => 0.125, _ => 1.0 } }
/// The groups of four that IQ3_S can have, (|v| - 1) / 2 in 3 bits each. From ggml (iq3s_grid), MIT License, Copyright (c) 2023-2026 The ggml authors.
#[rustfmt::skip]
const FOURS: [u16; 512] = [
    0, 1, 2, 5, 7, 8, 9, 10, 12, 14, 16, 17, 21, 27, 32, 34, 37, 39, 41, 43, 48, 50, 57, 60, 63, 64, 65, 66, 68, 72, 73, 77,
    80, 83, 87, 89, 93, 100, 113, 117, 122, 128, 129, 133, 135, 136, 139, 142, 145, 149, 152, 156, 162, 165, 167, 169, 171, 184, 187, 195, 201, 205, 208, 210,
    217, 219, 222, 228, 232, 234, 247, 249, 253, 256, 267, 271, 273, 276, 282, 288, 291, 297, 312, 322, 324, 336, 338, 342, 347, 353, 357, 359, 374, 379, 390, 393,
    395, 409, 426, 441, 448, 450, 452, 464, 466, 470, 475, 488, 492, 512, 513, 514, 516, 520, 521, 523, 525, 527, 528, 530, 537, 540, 542, 556, 558, 561, 570, 576,
    577, 579, 582, 584, 588, 593, 600, 603, 609, 616, 618, 632, 638, 640, 650, 653, 655, 656, 660, 666, 672, 675, 685, 688, 698, 705, 708, 711, 712, 715, 721, 727,
    728, 732, 737, 754, 760, 771, 773, 778, 780, 793, 795, 802, 806, 808, 812, 833, 840, 843, 849, 856, 858, 873, 912, 916, 919, 932, 934, 961, 963, 968, 970, 977,
    989, 993, 1010, 1016, 1024, 1025, 1027, 1029, 1031, 1032, 1034, 1036, 1038, 1041, 1043, 1047, 1048, 1050, 1057, 1059, 1061, 1064, 1066, 1079, 1080, 1083, 1085, 1088, 1090, 1096, 1099, 1103,
    1106, 1109, 1113, 1116, 1122, 1129, 1153, 1156, 1159, 1169, 1171, 1176, 1183, 1185, 1195, 1199, 1209, 1212, 1216, 1218, 1221, 1225, 1234, 1236, 1241, 1243, 1250, 1256, 1270, 1281, 1287, 1296,
    1299, 1306, 1309, 1313, 1338, 1341, 1348, 1353, 1362, 1375, 1376, 1387, 1400, 1408, 1410, 1415, 1425, 1453, 1457, 1477, 1481, 1494, 1496, 1507, 1512, 1538, 1545, 1547, 1549, 1551, 1554, 1561,
    1563, 1565, 1570, 1572, 1575, 1577, 1587, 1593, 1601, 1603, 1605, 1612, 1617, 1619, 1632, 1648, 1658, 1662, 1664, 1674, 1680, 1690, 1692, 1704, 1729, 1736, 1740, 1745, 1747, 1751, 1752, 1761,
    1763, 1767, 1773, 1787, 1795, 1801, 1806, 1810, 1817, 1834, 1840, 1844, 1857, 1864, 1866, 1877, 1882, 1892, 1902, 1915, 1934, 1953, 1985, 1987, 2000, 2002, 2013, 2048, 2052, 2058, 2064, 2068,
    2071, 2074, 2081, 2088, 2104, 2114, 2119, 2121, 2123, 2130, 2136, 2141, 2147, 2153, 2157, 2177, 2179, 2184, 2189, 2193, 2203, 2208, 2223, 2226, 2232, 2244, 2249, 2251, 2256, 2258, 2265, 2269,
    2304, 2306, 2324, 2335, 2336, 2361, 2373, 2375, 2385, 2418, 2443, 2460, 2480, 2504, 2509, 2520, 2531, 2537, 2562, 2568, 2572, 2578, 2592, 2596, 2599, 2602, 2614, 2620, 2625, 2627, 2629, 2634,
    2641, 2650, 2682, 2688, 2697, 2707, 2712, 2718, 2731, 2754, 2759, 2760, 2775, 2788, 2793, 2805, 2811, 2817, 2820, 2832, 2842, 2854, 2890, 2902, 2921, 2923, 2978, 3010, 3012, 3026, 3081, 3083,
    3085, 3097, 3099, 3120, 3136, 3152, 3159, 3188, 3210, 3228, 3234, 3245, 3250, 3256, 3264, 3276, 3281, 3296, 3349, 3363, 3378, 3392, 3395, 3420, 3440, 3461, 3488, 3529, 3531, 3584, 3588, 3591,
    3600, 3602, 3614, 3616, 3628, 3634, 3650, 3657, 3668, 3683, 3685, 3713, 3716, 3720, 3726, 3729, 3736, 3753, 3778, 3802, 3805, 3819, 3841, 3845, 3851, 3856, 3880, 3922, 3938, 3970, 3993, 4032,
];

/// 256 weights as the file has them: q, {scale, low} of every 32 (or the 16 scales), the two f16; Q5_1: what is added, an f16 per 32.
pub struct Block { pub q: [u8; 256], pub sc: [[u8; 2]; 8], pub sup: [u8; 4], pub low: [[u8; 2]; 8] }
pub fn bytes(ty: u32) -> usize { match in_file(ty) { Q1_0 => 36, Q2_0 => 72, Q2_K => 84, Q3_K => 110, Q5_0 => 176, Q8_0 => 272, Q4_0 | IQ4_NL => 144, Q5_1 => 192, Q4_1 => 160, IQ1_S => 50, IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS => iq::bytes(in_file(ty)), IQ3_S => 110, IQ4_XS => 136, Q4_K => 144, Q5_K => 176, Q6_K => 210, _ => unreachable!() } }
/// IQ1_S has the codebook and the numbers of IQ1_M. After the f16 come the low bytes of all indices; then per 32 weights three more bits
/// for each of the four, 3 bits of scale, and whether an eighth is taken off or added.
fn one_s(b: &[u8]) -> iq::Block {
    let mut r = iq::Block { idx: [[0; 8]; 8], sgn: [0; 8], meta: [0; 8], unit: 0.0 };
    for c in 0..8 {
        let h = u16::from_le_bytes([b[34 + c * 2], b[35 + c * 2]]) as usize;
        for l in 0..4 { r.idx[c][l * 2..l * 2 + 2].copy_from_slice(&((crate::qwen4::grids::M_AT + (h >> 15) * 2048 + ((h >> (3 * l) & 7) << 8 | b[2 + c * 4 + l] as usize)) as u16).to_le_bytes()); }
        r.meta[c] = ((h >> 12 & 7) * 17) as u16;
    }
    r
}
/// A block of an i-quant whose weights are one of 16 numbers each.
fn looked(ty: u32, b: &[u8]) -> Block {
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    let (k, g) = (if ty == IQ1_S { one_s(b) } else { iq::read(ty, b) }, iq::tables());
    let two = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let half = if ty == IQ1_M { two(48) >> 12 | two(50) >> 8 & 0xF0 | two(52) >> 4 & 0xF00 | two(54) & 0xF000 } else { two(0) }; // see iq::read
    r.sup[..2].copy_from_slice(&half.to_le_bytes());
    for c in 0..8 {
        r.sc[c] = [(k.meta[c] & 15) as u8 * 2 + 1, (k.meta[c] >> 4 & 15) as u8 * 2 + 1];
        for i in 0..32 {
            let minus = (k.sgn[c] >> i & 1) as u8;
            r.q[c * 32 + i] = if ty == IQ3_XXS {
                let size = (g.four[crate::qwen4::grids::X3_AT + k.idx[c][i / 4] as usize] >> (i % 4 * 8)) as u8; // 4, 12 .. 52, 62
                (size - 4) / 8 | minus << 3
            } else {
                let size = (g.eight[u16::from_le_bytes([k.idx[c][i / 8 * 2], k.idx[c][i / 8 * 2 + 1]]) as usize] >> (i % 8 * 8)) as u8;
                if matches!(ty, IQ1_M | IQ1_S) { match size as i8 { -9 => 8, -7 => 9, -1 => 10, 1 => 11, 7 => 12, _ => 13 } } else { (size - 8) / 17 | minus << 2 } // 8, 25, 43, 60
            };
        }
    }
    r
}
pub fn read(ty: u32, b: &[u8]) -> Block {
    if matches!(ty, Q1_0 | Q2_0) { return read_slowly(ty, b); }
    assert!(b.len() >= bytes(ty));
    if matches!(ty, IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS) { return unsafe { looked_fast(ty, b) }; }
    unsafe { read_fast(ty, b) }
}
/// The codebooks with the numbers that `looked` finds, a byte per weight, still without their signs: IQ3_XXS's entries, then those of `iq::tables().eight`.
fn picks() -> &'static (Vec<u32>, Vec<u64>) {
    use crate::qwen4::grids::{M_AT, X3_AT};
    static P: std::sync::OnceLock<(Vec<u32>, Vec<u64>)> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let g = iq::tables();
        let of = |i: usize, size: u8| if i >= M_AT { match size as i8 { -9 => 8, -7 => 9, -1 => 10, 1 => 11, 7 => 12, _ => 13 } } else { size.saturating_sub(8) / 17 };
        (g.four[X3_AT..X3_AT + 256].iter().map(|x| u32::from_le_bytes(x.to_le_bytes().map(|s| (s - 4) / 8))).collect(),
            g.eight.iter().enumerate().map(|(i, x)| u64::from_le_bytes(x.to_le_bytes().map(|s| of(i, s)))).collect())
    })
}
/// The same as `looked`, whole groups at a time.
#[target_feature(enable = "avx2")]
unsafe fn looked_fast(ty: u32, b: &[u8]) -> Block {
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    let (four, eight) = picks();
    let two = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let half = if ty == IQ1_M { two(48) >> 12 | two(50) >> 8 & 0xF0 | two(52) >> 4 & 0xF00 | two(54) & 0xF000 } else { two(0) }; // see iq::read
    r.sup[..2].copy_from_slice(&half.to_le_bytes());
    if matches!(ty, IQ2_S | IQ3_XXS) { // the two that whole layers of many files have, straight from their bytes: see iq::read
        let word = |i: usize| (b.as_ptr().add(i) as *const u32).read_unaligned();
        for c in 0..8 {
            let q = if ty == IQ2_S {
                let e = |l: usize| eight[crate::qwen4::grids::S_AT + (b[2 + c * 4 + l] as usize | (b[66 + c] as usize) << (8 - 2 * l) & 0x300)] as i64;
                r.sc[c] = [(b[74 + c] & 15) * 2 + 1, (b[74 + c] >> 4) * 2 + 1];
                _mm256_or_si256(_mm256_set_epi64x(e(3), e(2), e(1), e(0)), _mm256_and_si256(spread(word(34 + c * 4)), _mm256_set1_epi8(4)))
            } else {
                let e = |l: usize| four[b[2 + c * 8 + l] as usize] as i32;
                let aux = word(66 + c * 4);
                // four times seven signs; the eighth makes their number even
                let s = aux & 0x7F | (aux & 0x3F80) << 1 | (aux & 0x1F_C000) << 2 | (aux & 0xFE0_0000) << 3;
                let odd = s ^ s >> 4 & 0x0F0F0F0F;
                let odd = odd ^ odd >> 2 & 0x33333333;
                let odd = (odd ^ odd >> 1) & 0x01010101;
                r.sc[c] = [(aux >> 28) as u8 * 2 + 1; 2];
                _mm256_or_si256(_mm256_set_epi32(e(7), e(6), e(5), e(4), e(3), e(2), e(1), e(0)), _mm256_and_si256(spread(s | odd << 7), _mm256_set1_epi8(8)))
            };
            _mm256_storeu_si256(r.q.as_mut_ptr().add(c * 32) as _, q);
        }
        return r;
    }
    let k = if ty == IQ1_S { one_s(b) } else { iq::read(ty, b) };
    let minus = _mm256_set1_epi8(4); // IQ1's numbers have their signs, and `sgn` is 0
    for c in 0..8 {
        r.sc[c] = [(k.meta[c] & 15) as u8 * 2 + 1, (k.meta[c] >> 4 & 15) as u8 * 2 + 1];
        let i = &k.idx[c];
        let e = |l: usize| eight[u16::from_le_bytes([i[l * 2], i[l * 2 + 1]]) as usize] as i64;
        _mm256_storeu_si256(r.q.as_mut_ptr().add(c * 32) as _, _mm256_or_si256(_mm256_set_epi64x(e(3), e(2), e(1), e(0)), _mm256_and_si256(spread(k.sgn[c]), minus)));
    }
    r
}
/// 0xFF for every bit that is set.
#[inline] #[target_feature(enable = "avx2")]
unsafe fn spread(m: u32) -> __m256i {
    let x = _mm256_shuffle_epi8(_mm256_set1_epi32(m as i32), _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    let one = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    _mm256_cmpeq_epi8(_mm256_and_si256(x, one), one)
}
/// The same as `read_slowly`, 32 weights at a time. An expert from the SSD waits for this.
#[target_feature(enable = "avx2")]
unsafe fn read_fast(ty: u32, b: &[u8]) -> Block {
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    let p = b.as_ptr();
    let all = |x: u8| _mm256_set1_epi8(x as i8);
    let load = |at: usize| _mm256_loadu_si256(p.add(at) as _);
    // 16 bytes with weight j and j + 16
    let nibbles = |at: usize| { let x = _mm_loadu_si128(p.add(at) as _); _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(x), x), all(15)) };
    // bits `n` and up of every byte, those of `mask`
    let bits = |x: __m256i, n: usize, mask: u8| _mm256_and_si256(_mm256_srl_epi16(x, _mm_cvtsi32_si128(n as i32)), all(mask));
    let word = |at: usize| (p.add(at) as *const u32).read_unaligned();
    let two = |at: usize| [b[at], b[at + 1]];
    match ty {
        Q4_K | Q5_K => {
            r.sup.copy_from_slice(&b[..4]);
            let s = &b[4..16];
            for j in 0..4 {
                r.sc[j] = [s[j] & 63, s[j + 4] & 63];
                r.sc[j + 4] = [s[j + 8] & 15 | s[j] >> 6 << 4, s[j + 8] >> 4 | s[j + 4] >> 6 << 4];
            }
        }
        IQ4_XS => {
            r.sup[..2].copy_from_slice(&b[..2]);
            let high = u16::from_le_bytes(two(2));
            for c in 0..8 { r.sc[c] = [((b[4 + c / 2] >> (c % 2 * 4) & 15) as i8 + (high >> (2 * c) & 3) as i8 * 16 - 32) as u8, 0]; }
        }
        IQ3_S => {
            r.sup[..2].copy_from_slice(&b[..2]);
            for c in 0..8 { r.sc[c] = [(b[106 + c / 2] >> (c % 2 * 4) & 15) * 2 + 1, 0]; }
        }
        Q3_K => {
            r.sup[..2].copy_from_slice(&b[108..110]);
            for j in 0..16 { r.sc[j / 2][j % 2] = ((b[96 + j % 8] >> (j / 8 * 4) & 15 | (b[104 + j % 4] >> (j / 4 * 2) & 3) << 4) as i8 - 32) as u8; }
        }
        Q2_K => { r.sup.copy_from_slice(&b[80..84]); for c in 0..8 { r.sc[c] = two(c * 2); } }
        Q6_K => { r.sup[..2].copy_from_slice(&b[208..210]); for c in 0..8 { r.sc[c] = two(192 + c * 2); } }
        _ => { let n = bytes(ty) / 8; for c in 0..8 { r.sc[c] = two(c * n); if adds(ty) { r.low[c] = two(c * n + 2); } } }
    }
    for c in 0..8 {
        let (half, l) = (c / 4, c % 4); // Q2_K, Q3_K and Q6_K have two halves of 128
        let q = match ty {
            Q4_K => bits(load(16 + c / 2 * 32), c % 2 * 4, 15),
            Q5_K => _mm256_or_si256(bits(load(48 + c / 2 * 32), c % 2 * 4, 15), _mm256_slli_epi16::<4>(bits(load(16), c, 1))),
            Q6_K => _mm256_or_si256(bits(load(half * 64 + l % 2 * 32), l / 2 * 4, 15), _mm256_slli_epi16::<4>(bits(load(128 + half * 32), l * 2, 3))),
            Q3_K => _mm256_or_si256(bits(load(32 + half * 32), l * 2, 3), _mm256_slli_epi16::<2>(bits(load(0), c, 1))),
            Q2_K => bits(load(16 + half * 32), l * 2, 3),
            IQ4_XS => nibbles(8 + c * 16),
            IQ3_S => {
                let nine = b[66 + c] as usize;
                let e = |i: usize| FOURS_APART[b[2 + c * 8 + i] as usize | (nine >> i & 1) << 8] as i32;
                // 8 + v, or 7 - v for a negative one
                _mm256_xor_si256(_mm256_xor_si256(_mm256_set_epi32(e(7), e(6), e(5), e(4), e(3), e(2), e(1), e(0)), all(8)), _mm256_and_si256(spread(word(74 + c * 4)), all(15)))
            }
            Q8_0 => load(c * 34 + 2),
            Q4_1 => nibbles(c * 20 + 4),
            Q5_0 => _mm256_or_si256(nibbles(c * 22 + 6), _mm256_and_si256(spread(word(c * 22 + 2)), all(16))),
            Q5_1 => _mm256_or_si256(nibbles(c * 24 + 8), _mm256_and_si256(spread(word(c * 24 + 4)), all(16))),
            _ => nibbles(c * 18 + 2), // Q4_0, IQ4_NL
        };
        _mm256_storeu_si256(r.q.as_mut_ptr().add(c * 32) as _, q);
    }
    r
}
/// FOURS with a byte per number.
static FOURS_APART: [u32; 512] = { let (mut t, mut i) = ([0; 512], 0); while i < 512 { let x = FOURS[i] as u32; t[i] = x & 7 | (x >> 3 & 7) << 8 | (x >> 6 & 7) << 16 | (x >> 9 & 7) << 24; i += 1; } t };
/// The formats by their definition, one weight at a time.
pub fn read_slowly(ty: u32, b: &[u8]) -> Block {
    if matches!(ty, IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS) { return looked(ty, b); }
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    if ty == Q1_0 { // plus or minus the f16: as in Q4_0, 9 or 7 with 8 taken off
        for c in 0..8 { let x = &b[c / 4 * 18..]; r.sc[c] = [x[0], x[1]]; for i in 0..32 { r.q[c * 32 + i] = 7 + 2 * (x[2 + c % 4 * 4 + i / 8] >> (i % 8) & 1); } }
        return r;
    }
    if ty == Q4_1 {
        for (c, x) in b.chunks_exact(20).enumerate() {
            (r.sc[c], r.low[c]) = ([x[0], x[1]], [x[2], x[3]]);
            for i in 0..32 { r.q[c * 32 + i] = x[4 + i % 16] >> (i / 16 * 4) & 15; }
        }
        return r;
    }
    if ty == Q5_1 {
        for (c, x) in b.chunks_exact(24).enumerate() {
            (r.sc[c], r.low[c]) = ([x[0], x[1]], [x[2], x[3]]);
            let high = u32::from_le_bytes([x[4], x[5], x[6], x[7]]);
            for i in 0..32 { r.q[c * 32 + i] = x[8 + i % 16] >> (i / 16 * 4) & 15 | ((high >> i & 1) as u8) << 4; }
        }
        return r;
    }
    if ty == Q5_0 {
        for (c, x) in b.chunks_exact(22).enumerate() {
            r.sc[c] = [x[0], x[1]];
            let high = u32::from_le_bytes([x[2], x[3], x[4], x[5]]);
            for i in 0..32 { r.q[c * 32 + i] = x[6 + i % 16] >> (i / 16 * 4) & 15 | ((high >> i & 1) as u8) << 4; }
        }
        return r;
    }
    if ty == Q2_0 { // 64 weights: an f16, then 2 bits each, 0 to 3 for -1 to 2. As Q4_0, whose 4 bits less 8 are the same numbers
        for (c, x) in b.chunks_exact(18).enumerate() {
            for h in 0..2 { r.sc[c * 2 + h] = [x[0], x[1]]; }
            for i in 0..64 { r.q[c * 64 + i] = (x[2 + i / 4] >> (i % 4 * 2) & 3) + 7; }
        }
        return r;
    }
    if ty == Q2_K || ty == Q3_K { // 64 bytes with 2 bits of each weight; Q3_K has 32 with the third before them
        let low = if ty == Q3_K { 32 } else { 16 };
        for i in 0..256 {
            let l = i % 128;
            r.q[i] = b[low + i / 128 * 32 + l % 32] >> (l / 32 * 2) & 3;
            if ty == Q3_K { r.q[i] |= (b[i % 32] >> (i / 32) & 1) << 2; }
        }
        for j in 0..16 { // Q3_K: scales of 6 bits, less 32: their lower 4, then the upper 2
            r.sc[j / 2][j % 2] = if ty == Q2_K { b[j] } else { ((b[96 + j % 8] >> (j / 8 * 4) & 15 | (b[104 + j % 4] >> (j / 4 * 2) & 3) << 4) as i8 - 32) as u8 };
        }
        if ty == Q2_K { r.sup.copy_from_slice(&b[80..84]); } else { r.sup[..2].copy_from_slice(&b[108..110]); }
        return r;
    }
    if ty == Q8_0 || ty == Q4_0 || ty == IQ4_NL { // per 32 weights: an f16, then a byte each, or 16 bytes with weight j and j + 16
        for (c, x) in b.chunks_exact(bytes(ty) / 8).enumerate() {
            r.sc[c] = [x[0], x[1]];
            for i in 0..32 { r.q[c * 32 + i] = if ty == Q8_0 { x[2 + i] } else { x[2 + i % 16] >> (i / 16 * 4) & 15 }; }
        }
        return r;
    }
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
    if ty == IQ3_S { // d, 64 bytes of numbers of groups, 8 with their ninth bits, 32 of signs, 4 of scales
        r.sup[..2].copy_from_slice(&b[..2]);
        for c in 0..8 { r.sc[c] = [(b[106 + c / 2] >> (c % 2 * 4) & 15) * 2 + 1, 0]; }
        for i in 0..256 {
            let four = FOURS[b[2 + i / 4] as usize | (b[66 + i / 32] as usize >> (i % 32 / 4) & 1) << 8];
            let v = (four >> (i % 4 * 3) & 7) as u8;
            r.q[i] = if b[74 + i / 8] >> (i % 8) & 1 != 0 { 7 - v } else { 8 + v };
        }
        return r;
    }
    if ty == IQ4_XS { // d, the upper 2 bits of 8 scales, their lower 4, then 4 bits per weight
        r.sup[..2].copy_from_slice(&b[..2]);
        let high = u16::from_le_bytes([b[2], b[3]]);
        for c in 0..8 { r.sc[c] = [((b[4 + c / 2] >> (c % 2 * 4) & 15) as i8 + (high >> (2 * c) & 3) as i8 * 16 - 32) as u8, 0]; }
        for i in 0..256 { r.q[i] = b[8 + i / 32 * 16 + i % 16] >> (i % 32 / 16 * 4) & 15; }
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
    let ty = in_file(ty);
    let k = read(ty, b);
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([k.sup[i], k.sup[i + 1]]));
    let (d, l) = (half(0), if matches!(ty, Q4_K | Q5_K | Q2_K) { half(2) } else { 0.0 });
    if adds(ty) { return (0..256).map(|i| f16_to_f32(u16::from_le_bytes(k.sc[i / 32])) * k.q[i] as f32 + f16_to_f32(u16::from_le_bytes(k.low[i / 32]))).collect(); }
    if matches!(ty, Q8_0 | Q4_0 | Q2_0 | Q1_0) { return (0..256).map(|i| f16_to_f32(u16::from_le_bytes(k.sc[i / 32])) * if ty == Q8_0 { k.q[i] as i8 as f32 } else { k.q[i] as f32 - 8.0 }).collect(); }
    if ty == Q5_0 || ty == IQ4_NL { return (0..256).map(|i| f16_to_f32(u16::from_le_bytes(k.sc[i / 32])) * if ty == Q5_0 { k.q[i] as f32 - 16.0 } else { STEPS[k.q[i] as usize] as f32 }).collect(); }
    if matches!(ty, IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS) {
        let ty = if ty == IQ3_XXS { ty } else { IQ2_S };
        return (0..256).map(|i| d * part(ty) * k.sc[i / 32][i / 16 % 2] as f32 * (LOOK[look(ty)][k.q[i] as usize] as f32 - 128.0)).collect();
    }
    if ty == Q3_K { return (0..256).map(|i| d * k.sc[i / 32][i / 16 % 2] as i8 as f32 * (k.q[i] as f32 - 4.0)).collect(); }
    if ty == Q2_K { return (0..256).map(|i| { let s = k.sc[i / 32][i / 16 % 2]; d * (s & 15) as f32 * k.q[i] as f32 - l * (s >> 4) as f32 }).collect(); }
    if ty == IQ3_S { return (0..256).map(|i| d * k.sc[i / 32][0] as f32 * (k.q[i] as f32 * 2.0 - 15.0)).collect(); }
    if ty == IQ4_XS { return (0..256).map(|i| d * k.sc[i / 32][0] as i8 as f32 * STEPS[k.q[i] as usize] as f32).collect(); }
    (0..256).map(|i| if ty == Q6_K { d * k.sc[i / 32][i / 16 % 2] as i8 as f32 * (k.q[i] as f32 - 32.0) } else { d * k.sc[i / 32][0] as f32 * k.q[i] as f32 - l * k.sc[i / 32][1] as f32 }).collect()
}
/// 256 weights rounded to Q4_K, Q5_K or Q5_1. Only for the draft head, whose guesses are all checked.
pub fn round(ty: u32, w: &[f32; 256]) -> Block {
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    let top = if ty == Q4_K { 15.0f32 } else { 31.0 };
    // scale and what is added of every 32: from the smallest and the largest, then twice the best for the numbers they give
    let mut fit = [(0f32, 0f32); 8];
    for (f, x) in fit.iter_mut().zip(w.chunks_exact(32)) {
        let (lo, hi) = x.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let lo = if ty == Q5_1 { lo } else { lo.min(0.0) };
        if hi <= lo { *f = (0.0, lo); continue; }
        let off = |s: f32, l: f32| { let up = 1.0 / s; x.iter().map(|&v| { let q = ((v - l) * up).round_ties_even().clamp(0.0, top); let d = q * s + l - v; d * d }).sum::<f32>() };
        let mut best = ((hi - lo) / top, lo);
        let mut e = off(best.0, best.1);
        for _ in 0..2 {
            let up = 1.0 / best.0;
            let (mut a, mut b, mut c, mut d) = (0f32, 0f32, 0f32, 0f32); // sums of q, q q, v, q v
            for &v in x { let q = ((v - best.1) * up).round_ties_even().clamp(0.0, top); a += q; b += q * q; c += v; d += q * v; }
            let det = 32.0 * b - a * a;
            if det <= 0.0 { break; }
            let s = (32.0 * d - a * c) / det;
            let mut t = ((c - s * a) / 32.0, s);
            if ty != Q5_1 && t.0 > 0.0 { t = (0.0, d / b); }
            if t.1 <= 0.0 { break; }
            let e2 = off(t.1, t.0);
            if e2 >= e { break; }
            (best, e) = ((t.1, t.0), e2);
        }
        *f = best;
    }
    let mut have = fit;
    if ty == Q5_1 {
        for (c, f) in fit.iter().enumerate() {
            let (s, l) = (crate::gguf::f32_to_f16(f.0), crate::gguf::f32_to_f16(f.1));
            (r.sc[c], r.low[c]) = (s.to_le_bytes(), l.to_le_bytes());
            have[c] = (f16_to_f32(s), f16_to_f32(l));
        }
    } else {
        let (ds, dl) = fit.iter().fold((0f32, 0f32), |(a, b), f| (a.max(f.0), b.max(0.0 - f.1)));
        let (hs, hl) = (crate::gguf::f32_to_f16(ds / 63.0), crate::gguf::f32_to_f16(dl / 63.0));
        r.sup[..2].copy_from_slice(&hs.to_le_bytes());
        r.sup[2..].copy_from_slice(&hl.to_le_bytes());
        let (ds, dl) = (f16_to_f32(hs), f16_to_f32(hl));
        let six = |x: f32, d: f32| if d > 0.0 { (x / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
        for (c, f) in fit.iter().enumerate() { r.sc[c] = [six(f.0, ds), six(-f.1, dl)]; have[c] = (ds * r.sc[c][0] as f32, -dl * r.sc[c][1] as f32); }
    }
    for (c, (s, l)) in have.into_iter().enumerate() {
        let up = if s > 0.0 { 1.0 / s } else { 0.0 };
        for i in c * 32..c * 32 + 32 { r.q[i] = ((w[i] - l) * up).round_ties_even().clamp(0.0, top) as u8; }
    }
    r
}
/// Puts block `c` / 8 of matrix row `q` in its place. `at(c)`: the number of the row's block of 32 weights `c`.
/// Low bits, scales, f16 pairs and upper bits may lie in different memory: `to` has the four beginnings.
pub unsafe fn store(ty: u32, b: &Block, to: [*mut u8; 4], sup: usize, at: impl Fn(usize) -> usize) { store_fast(ty, b, to, sup, &std::array::from_fn(at)) }
/// The same as `store_slowly`, 32 weights at a time.
#[target_feature(enable = "avx2")]
unsafe fn store_fast(ty: u32, b: &Block, to: [*mut u8; 4], sup: usize, at: &[usize; 8]) {
    if !adds(ty) && !to[2].is_null() { (to[2].add(sup * 4) as *mut [u8; 4]).write_unaligned(b.sup); }
    let low = _mm_set1_epi8(15);
    for (c, &k) in at.iter().enumerate() {
        let w = _mm256_loadu_si256(b.q.as_ptr().add(c * 32) as _);
        let (x, y) = (_mm256_castsi256_si128(w), _mm256_extracti128_si256::<1>(w));
        _mm_storeu_si128(to[0].add(k * 16) as _, _mm_or_si128(_mm_and_si128(x, low), _mm_slli_epi16::<4>(_mm_and_si128(y, low))));
        (to[1].add(k * 2) as *mut [u8; 2]).write_unaligned(b.sc[c]);
        if adds(ty) { (to[2].add(k * 2) as *mut [u8; 2]).write_unaligned(b.low[c]); }
        match ty {
            Q8_0 => _mm_storeu_si128(to[3].add(k * 16) as _, _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(x), low), _mm_andnot_si128(low, y))),
            Q5_K | Q5_1 | Q5_0 | Q6_K => {
                // weight i goes to bit 8 (i % 4) + i % 16 / 4 + i / 16 * 4
                let rows = _mm256_shuffle_epi8(w, _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)));
                let o = _mm256_permutevar8x32_epi32(rows, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                let four = _mm256_movemask_epi8(_mm256_slli_epi16::<3>(o)) as u32;
                if ty == Q6_K { (to[3].add(k * 8) as *mut [u32; 2]).write_unaligned([four, _mm256_movemask_epi8(_mm256_slli_epi16::<2>(o)) as u32]); }
                else { (to[3].add(k * 4) as *mut u32).write_unaligned(four); }
            }
            _ => {}
        }
    }
}
/// Reads 256 weights that the file has in format `from` and stores them in `ty`, which has the same numbers.
pub unsafe fn put(from: u32, ty: u32, b: &[u8], to: [*mut u8; 4], sup: usize, at: impl Fn(usize) -> usize) {
    if !is_tight(ty) { return store(ty, &read(from, b), to, sup, at); }
    let from = in_file(from);
    assert!(from == in_file(ty) && b.len() >= iq::bytes(from));
    (to[2].add(sup * 2) as *mut [u8; 2]).write_unaligned([b[0], b[1]]); // all of them begin with their f16
    let (x, book) = (iq::read(from, b), book_at(ty));
    for c in 0..8 {
        let (k, s) = (at(c), x.sgn[c]);
        // four times 7 bits of signs, then the scale
        let both = s & 0x7F | s >> 1 & 0x3F80 | s >> 2 & 0x1F_C000 | s >> 3 & 0xFE0_0000 | (x.meta[c] as u32 & 15) << 28;
        let signs = if squeezed(ty) { both } else { s };
        if fours(ty) {
            (to[0].add(k * 8) as *mut [u8; 8]).write_unaligned(x.idx[c]);
            (to[3].add(k * 4) as *mut u32).write_unaligned(signs);
            if !squeezed(ty) { (to[1].add(k * 2) as *mut [u8; 2]).write_unaligned([(x.meta[c] >> 8) as u8, x.meta[c] as u8]); }
            continue;
        }
        let e: [usize; 4] = std::array::from_fn(|l| u16::from_le_bytes([x.idx[c][l * 2], x.idx[c][l * 2 + 1]]) as usize - book);
        let low = e.iter().enumerate().fold(0u32, |a, (l, e)| a | (*e as u32 & 255) << (8 * l));
        (to[0].add(k * 8) as *mut [u32; 2]).write_unaligned([low, signs]);
        let high = e.iter().enumerate().fold(0u8, |a, (l, e)| a | ((*e >> 8) as u8) << (2 * l));
        if !squeezed(ty) { (to[1].add(k * 2) as *mut [u8; 2]).write_unaligned([high, x.meta[c] as u8]); }
    }
}
/// Where the codebook of a tight format begins in grids::eight(), or in grids::four().
pub const fn book_at(ty: u32) -> usize { use crate::qwen4::grids::*; match ty { IQ2_XXS | IQ3_T => 0, IQ2_XS => XS_AT, IQ3_U => X3_AT, _ => S_AT } }
/// For the tight formats: their codebook as floats, without scale, sign and `part`, and which entries the blocks of a piece want. All of these
/// are worked out at once: one by one they took half of the time.
#[repr(align(64))] pub struct Picks { /// how many bytes from the beginning of the book each entry is
    at: [u16; 512], /// the signs of `squeezed` formats, a bit per weight
    signs: [u32; 64], book: *const u8 }
impl Picks {
    pub fn new(ty: u32) -> Picks { Picks { at: [0; 512], signs: [0; 64], book: if is_tight(ty) { floats_of(ty).0.as_ptr() as _ } else { std::ptr::null() } } }
    /// For `blocks` blocks (a multiple of 4, at most 64) from block `k` on of the matrix of `n` weights at `m`.
    #[inline] #[target_feature(enable = "avx2")]
    pub unsafe fn find<const TY: u32>(&mut self, m: *const u8, n: usize, k: usize, blocks: usize) {
        let (first, second, last) = (m.add(k * 8), m.add(tight2_at(n) + k * 2), m.add(ext_of(TY, n) + k * 4));
        if squeezed(TY) {
            for b in (0..blocks).step_by(4) {
                let p = if fours(TY) { _mm_loadu_si128(last.add(b * 4) as _) } else { _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(_mm256_loadu_si256(first.add(b * 8) as _), _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7))) };
                let (and, or, xor) = (|a, m: i32| _mm_and_si128(a, _mm_set1_epi32(m)), |a, b| _mm_or_si128(a, b), |a, b| _mm_xor_si128(a, b));
                let s = or(or(and(p, 0x7F), and(_mm_slli_epi32::<1>(p), 0x7F00)), or(and(_mm_slli_epi32::<2>(p), 0x7F_0000), and(_mm_slli_epi32::<3>(p), 0x7F00_0000)));
                // the eighth of every 8 makes the number of negative weights even
                let y = xor(s, _mm_srli_epi32::<4>(s));
                let y = xor(y, _mm_srli_epi32::<2>(y));
                let y = and(xor(y, _mm_srli_epi32::<1>(y)), 0x0101_0101);
                _mm_storeu_si128(self.signs.as_mut_ptr().add(b) as _, or(s, _mm_slli_epi32::<7>(y)));
            }
        }
        if fours(TY) {
            let bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
            let each = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3);
            for b in (0..blocks).step_by(2) {
                let mut at = _mm256_slli_epi16::<4>(_mm256_cvtepu8_epi16(_mm_loadu_si128(first.add(b * 8) as _)));
                if TY == IQ3_T { // the ninth bits
                    let h = _mm256_shuffle_epi8(_mm256_set1_epi32((second.add(b * 2) as *const i32).read_unaligned()), each);
                    at = _mm256_or_si256(at, _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(h, bit), bit), _mm256_set1_epi16(0x1000)));
                }
                _mm256_store_si256(self.at.as_mut_ptr().add(b * 8) as _, at);
            }
            return;
        }
        let low = _mm256_setr_epi8(0, -1, 1, -1, 2, -1, 3, -1, 8, -1, 9, -1, 10, -1, 11, -1, 0, -1, 1, -1, 2, -1, 3, -1, 8, -1, 9, -1, 10, -1, 11, -1);
        let high = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 2, -1, 2, -1, 2, -1, 2, -1, 4, -1, 4, -1, 4, -1, 4, -1, 6, -1, 6, -1, 6, -1, 6, -1);
        for b in (0..blocks).step_by(4) {
            let mut at = _mm256_shuffle_epi8(_mm256_loadu_si256(first.add(b * 8) as _), low);
            if !squeezed(TY) {
                let h = _mm256_shuffle_epi8(_mm256_set1_epi64x((second.add(b * 2) as *const i64).read_unaligned()), high);
                at = _mm256_or_si256(at, _mm256_and_si256(_mm256_mullo_epi16(h, _mm256_set1_epi64x(0x0004_0010_0040_0100)), _mm256_set1_epi16(0x300)));
            }
            _mm256_store_si256(self.at.as_mut_ptr().add(b * 4) as _, _mm256_slli_epi16::<5>(at));
        }
    }
    /// The four entries `i` to `i` + 3 of the piece: those that block `i` / 4 wants, or with `fours` half a block.
    #[inline(always)] pub unsafe fn entries(&self, i: usize) -> [*const f32; 4] { let at = *(self.at.as_ptr() as *const u64).add(i / 4); [0, 16, 32, 48].map(|s| self.book.add((at >> s) as u16 as usize) as _) }
    /// Which weights of block `b` of the piece, block `k` of the matrix, are negative. `ext`: where its fourth part is.
    #[inline(always)] pub unsafe fn minus<const TY: u32>(&self, b: usize, first: *const u8, ext: *const u32, k: usize) -> u32 { if squeezed(TY) { *self.signs.get_unchecked(b) } else if fours(TY) { ext.add(k).read_unaligned() } else { (first.add(k * 8 + 4) as *const u32).read_unaligned() } }
}
#[repr(align(64))] struct Floats([f32; 8192]);
fn floats_of(ty: u32) -> &'static Floats {
    static T: [std::sync::OnceLock<Box<Floats>>; 5] = [const { std::sync::OnceLock::new() }; 5];
    let g = iq::tables();
    let number = |i: usize| if fours(ty) { (g.four.get(book_at(ty) + i / 4).copied().unwrap_or(0) >> (i % 4 * 8)) as u8 } else { (g.eight[book_at(ty) + i / 8] >> (i % 8 * 8)) as u8 };
    T[match ty { IQ2_XXS => 0, IQ2_XS => 1, IQ3_T => 3, IQ3_U => 4, _ => 2 }].get_or_init(|| Box::new(Floats(std::array::from_fn(|i| number(i) as f32))))
}
/// `store` by its definition, one weight at a time.
#[cfg(test)]
pub unsafe fn store_slowly(ty: u32, b: &Block, to: [*mut u8; 4], sup: usize, at: impl Fn(usize) -> usize) {
    if !adds(ty) && !to[2].is_null() { std::ptr::copy_nonoverlapping(b.sup.as_ptr(), to[2].add(sup * 4), 4); }
    for c in 0..8 {
        let (w, k) = (&b.q[c * 32..c * 32 + 32], at(c));
        for j in 0..16 { *to[0].add(k * 16 + j) = w[j] & 15 | w[j + 16] << 4; }
        std::ptr::copy_nonoverlapping(b.sc[c].as_ptr(), to[1].add(k * 2), 2);
        if adds(ty) { std::ptr::copy_nonoverlapping(b.low[c].as_ptr(), to[2].add(k * 2), 2); }
        let upper = |bit: u32| (0..32).fold(0u32, |a, i| a | (w[i] as u32 >> bit & 1) << (8 * (i % 4) + i % 16 / 4 + i / 16 * 4)).to_le_bytes();
        match ty {
            Q8_0 => for j in 0..16 { *to[3].add(k * 16 + j) = w[j] >> 4 | w[j + 16] & 0xF0; },
            Q5_K | Q5_1 | Q5_0 => std::ptr::copy_nonoverlapping(upper(4).as_ptr(), to[3].add(k * 4), 4),
            Q6_K => { std::ptr::copy_nonoverlapping(upper(4).as_ptr(), to[3].add(k * 8), 4); std::ptr::copy_nonoverlapping(upper(5).as_ptr(), to[3].add(k * 8 + 4), 4); }
            _ => {}
        }
    }
}
pub fn parts(m: *mut u8, n: usize) -> [*mut u8; 4] { unsafe { [m, m.add(sc_at(n)), m.add(sup_at(n)), m.add(ext_at(n))] } }
/// The same for a matrix in a format that may have its upper bits elsewhere, see `adds`.
pub fn parts_in(ty: u32, m: *mut u8, n: usize) -> [*mut u8; 4] { if is_tight(ty) { return [0, tight2_at(n), tight3_at(ty, n), ext_of(ty, n)].map(|at| m.wrapping_add(at)); } unsafe { [m, m.add(sc_at(n)), m.add(sup_at(n)), m.add(ext_of(ty, n))] } }
/// The same for an expert of `kind` at `e`: of gate and up, or of down. `more`: what lies apart of it, if anything does.
pub fn parts_of(e: *mut u8, more: *mut u8, kind: usize, down: bool) -> [*mut u8; 4] {
    let (m, n) = if down { (e, N2) } else { (unsafe { e.add(up_at(kind)) }, N1) };
    let mut to = parts(m, n);
    if mixed(kind) { to[3] = more.wrapping_add(if down { upper(KINDS[kind].0, N1) } else { 0 }); }
    if kind >= NEXT && kind < NEXT_END && down { to[3] = unsafe { m.add(tight_at(KINDS[kind].1, n)) }; if KINDS[kind].1 == Q8_0 { to[2] = std::ptr::null_mut(); } }
    to
}
/// Where the 32 weights from weight `i` of an expert's matrix on go: which = 0 gate, 1 up, 2 down.
#[inline] pub fn seat(which: usize, i: usize) -> usize {
    let k = if which < 2 { H } else { M };
    super::experts::place(if which < 2 { pair_row(which, i / k) } else { i / k }, i % k / 32, k / 32)
}
/// The number of the two f16 per 256 weights that weight `i` belongs to. Formats that have none may have rows of any length.
#[inline] pub fn pair(which: usize, i: usize) -> usize {
    let k = if which < 2 { H } else { M };
    if k % 256 == 0 { (if which < 2 { pair_row(which, i / k) } else { i / k }) * (k / 256) + i % k / 256 } else { 0 }
}

// ---------------------------------------------------------------- experts that are not in VRAM, FP32 sums
/// One expert's memory and which of KINDS it is.
#[derive(Clone, Copy)]
pub struct Matrix<const TY: u32> { pub m: *const u8, pub n: usize, /// the upper bits
    pub ext: *const u32 }

/// Whether the first and the second 16 weights of a block have scales of their own.
pub const fn by16(ty: u32) -> bool { matches!(ty, Q6_K | Q3_K | Q2_K | IQ2_S | IQ2_T | IQ2_XS) }
/// Per 32 weights: what the first and the second 16 are multiplied by, and what is taken off after that.
pub struct Scales { pub a: [f32; 64], pub b: [f32; 64], pub la: [f32; 64], pub lb: [f32; 64] }
impl Scales { pub fn new() -> Scales { Scales { a: [0.0; 64], b: [0.0; 64], la: [0.0; 64], lb: [0.0; 64] } } }
impl<const TY: u32> Matrix<TY> {
    /// Where a `squeezed` format has the signs and the scale of block `k`.
    #[inline(always)] unsafe fn both_at(&self, k: usize) -> *const u32 { self.m.add(if fours(TY) { ext_of(TY, self.n) + k * 4 } else { k * 8 + 4 }) as _ }
    /// For `rows` rows from `q` on, two blocks each from block `at` on, which begin at block `c` of their rows.
    #[inline(always)]
    pub unsafe fn scales(&self, q: usize, c: usize, kb: usize, at: usize, rows: usize, s: &mut Scales) {
        if is_tight(TY) {
            for r in 0..rows {
                let d = f16_to_f32((self.m.add(tight3_at(TY, self.n) + ((q + r) * (kb / 8) + c / 8) * 2) as *const u16).read_unaligned()) * part(TY);
                for i in [r * 2, r * 2 + 1] { let x = if squeezed(TY) { (self.both_at(at + i).read_unaligned() >> 28) as u8 * 17 } else { *self.m.add(tight2_at(self.n) + (at + i) * 2 + 1) }; (s.a[i], s.b[i], s.la[i], s.lb[i]) = (d * ((x & 15) * 2 + 1) as f32, d * ((x >> 4) * 2 + 1) as f32, 0.0, 0.0); }
            }
            return;
        }
        let sc = self.m.add(sc_at(self.n) + at * 2);
        let sup = self.m.add(sup_at(self.n));
        if adds(TY) { // the f16 that is added lies like the scale
            for i in 0..rows * 2 {
                s.a[i] = f16_to_f32((sc as *const u16).add(i).read_unaligned());
                s.la[i] = -f16_to_f32((sup as *const u16).add(at + i).read_unaligned());
                (s.b[i], s.lb[i]) = (s.a[i], s.la[i]);
            }
            return;
        }
        for r in 0..rows {
            let p = sup.add(((q + r) * (kb / 8) + c / 8) * 4) as *const u16;
            let (d, l) = (f16_to_f32(p.read_unaligned()), f16_to_f32(p.add(1).read_unaligned()));
            for i in [r * 2, r * 2 + 1] {
                let (x, y) = (*sc.add(i * 2), *sc.add(i * 2 + 1));
                if TY == Q8_0 || TY == Q4_0 || TY == Q5_0 || TY == IQ4_NL { s.a[i] = f16_to_f32(u16::from_le_bytes([x, y])); s.b[i] = s.a[i]; s.la[i] = if TY == Q4_0 { s.a[i] * 8.0 } else if TY == Q5_0 { s.a[i] * 16.0 } else if TY == IQ4_NL { s.a[i] * 128.0 } else { 0.0 }; s.lb[i] = s.la[i]; }
                else if TY == IQ3_XXS { s.a[i] = d * part(TY) * x as f32; s.b[i] = s.a[i]; s.la[i] = s.a[i] * 128.0; s.lb[i] = s.la[i]; }
                else if TY == IQ2_S { (s.a[i], s.b[i]) = (d * part(TY) * x as f32, d * part(TY) * y as f32); (s.la[i], s.lb[i]) = (s.a[i] * 128.0, s.b[i] * 128.0); }
                else if TY == Q3_K { (s.a[i], s.b[i]) = (d * x as i8 as f32, d * y as i8 as f32); (s.la[i], s.lb[i]) = (s.a[i] * 4.0, s.b[i] * 4.0); }
                else if TY == Q2_K { (s.a[i], s.b[i]) = (d * (x & 15) as f32, d * (y & 15) as f32); (s.la[i], s.lb[i]) = (l * (x >> 4) as f32, l * (y >> 4) as f32); }
                else if TY == Q6_K { (s.a[i], s.b[i]) = (d * x as i8 as f32, d * y as i8 as f32); (s.la[i], s.lb[i]) = (s.a[i] * 32.0, s.b[i] * 32.0); }
                // a weight is a * q - la; IQ4_XS: with q = STEPS + 128, see k_block
                else { (s.a[i], s.la[i]) = match TY { IQ3_S => (d * (2 * x as i32) as f32, d * (15 * x as i32) as f32), IQ4_XS => (d * x as i8 as f32, d * (128 * x as i8 as i32) as f32), _ => (d * x as f32, l * y as f32) }; s.b[i] = s.a[i]; s.lb[i] = s.la[i]; }
            }
        }
    }
}
/// `Matrix::scales`, the same numbers eight at a time: they took 40% of the time of `rows32`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn scales_of<const TY: u32>(m: &Matrix<TY>, q: usize, c: usize, kb: usize, at: usize, rows: usize, s: &mut Scales) {
    if adds(TY) { return m.scales(q, c, kb, at, rows, s); }
    if is_tight(TY) { // nothing is taken off: la and lb stay 0, as `Scales::new` has them
        for r in (0..rows).step_by(4) {
            let two = |i: usize| (m.m.add(tight3_at(TY, m.n) + ((q + r + i) * (kb / 8) + c / 8) * 2) as *const u16).read_unaligned() as i32 * 0x10001;
            let d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_setr_epi32(two(0), two(1), two(2), two(3))), _mm256_set1_ps(part(TY)));
            // the scales in the upper byte, or in the upper 4 bits
            let w = if TY == IQ2_XXS {
                let (x, y) = (_mm256_loadu_ps(m.m.add((at + r * 2) * 8) as _), _mm256_loadu_ps(m.m.add((at + r * 2 + 4) * 8) as _));
                _mm256_srli_epi32::<20>(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(x, y))))
            } else if squeezed(TY) { _mm256_srli_epi32::<20>(_mm256_loadu_si256(m.both_at(at + r * 2) as _)) } else { _mm256_cvtepu16_epi32(_mm_loadu_si128(m.m.add(tight2_at(m.n) + (at + r * 2) * 2) as _)) };
            let odd = |v: __m256i| _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(v, _mm256_set1_epi32(30)), _mm256_set1_epi32(1)));
            _mm256_storeu_ps(s.a.as_mut_ptr().add(r * 2), _mm256_mul_ps(d, odd(_mm256_srli_epi32::<7>(w))));
            _mm256_storeu_ps(s.b.as_mut_ptr().add(r * 2), _mm256_mul_ps(d, odd(if squeezed(TY) { _mm256_srli_epi32::<7>(w) } else { _mm256_srli_epi32::<11>(w) })));
        }
        return;
    }
    let sc = m.m.add(sc_at(m.n) + at * 2);
    let sup = m.m.add(sup_at(m.n));
    let one = |v: f32| _mm256_set1_ps(v);
    let whole = |v: __m256i| _mm256_cvtepi32_ps(v);
    for r in (0..rows).step_by(4) {
        let v = _mm_loadu_si128(sc.add(r * 4) as _);
        let (a, b, la, lb);
        if TY == Q8_0 || TY == Q4_0 || TY == Q5_0 || TY == IQ4_NL {
            a = _mm256_cvtph_ps(v);
            la = match TY { IQ4_NL => _mm256_mul_ps(a, one(128.0)), Q4_0 => _mm256_mul_ps(a, one(8.0)), Q5_0 => _mm256_mul_ps(a, one(16.0)), _ => _mm256_setzero_ps() };
            (b, lb) = (a, la);
        } else {
            let two = |i: usize| (sup.add(((q + r + i) * (kb / 8) + c / 8) * 4) as *const i32).read_unaligned();
            let p = _mm_setr_epi32(two(0), two(1), two(2), two(3)); // d, l of four rows
            let p = _mm_shuffle_epi8(p, _mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13));
            let d = _mm256_cvtph_ps(p);
            let l = || { let p = _mm_setr_epi32(two(0), two(1), two(2), two(3)); _mm256_cvtph_ps(_mm_shuffle_epi8(p, _mm_setr_epi8(2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15))) };
            let w = _mm256_cvtepu16_epi32(v); // x | y << 8
            let (x, y) = (_mm256_and_si256(w, _mm256_set1_epi32(255)), _mm256_srli_epi32::<8>(w));
            let signed = |v: __m256i| _mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(v));
            match TY {
                Q3_K | Q6_K => {
                    (a, b) = (_mm256_mul_ps(d, whole(signed(x))), _mm256_mul_ps(d, whole(signed(y))));
                    let less = one(if TY == Q3_K { 4.0 } else { 32.0 });
                    (la, lb) = (_mm256_mul_ps(a, less), _mm256_mul_ps(b, less));
                }
                Q2_K => {
                    let (l, f) = (l(), _mm256_set1_epi32(15));
                    (a, b) = (_mm256_mul_ps(d, whole(_mm256_and_si256(x, f))), _mm256_mul_ps(d, whole(_mm256_and_si256(y, f))));
                    (la, lb) = (_mm256_mul_ps(l, whole(_mm256_srli_epi32::<4>(x))), _mm256_mul_ps(l, whole(_mm256_srli_epi32::<4>(y))));
                }
                IQ3_XXS | IQ2_S => {
                    let d = _mm256_mul_ps(d, one(part(TY)));
                    a = _mm256_mul_ps(d, whole(x));
                    b = if TY == IQ2_S { _mm256_mul_ps(d, whole(y)) } else { a };
                    (la, lb) = (_mm256_mul_ps(a, one(128.0)), _mm256_mul_ps(b, one(128.0)));
                }
                IQ3_S => { a = _mm256_mul_ps(d, whole(_mm256_slli_epi32::<1>(x))); la = _mm256_mul_ps(d, whole(_mm256_mullo_epi32(x, _mm256_set1_epi32(15)))); (b, lb) = (a, la); }
                IQ4_XS => { let x = signed(x); a = _mm256_mul_ps(d, whole(x)); la = _mm256_mul_ps(d, whole(_mm256_slli_epi32::<7>(x))); (b, lb) = (a, la); }
                _ => { a = _mm256_mul_ps(d, whole(x)); la = _mm256_mul_ps(l(), whole(y)); (b, lb) = (a, la); }
            }
        }
        for (to, v) in [(&mut s.a, a), (&mut s.b, b), (&mut s.la, la), (&mut s.lb, lb)] { _mm256_storeu_ps(to.as_mut_ptr().add(r * 2), v); }
    }
}
/// What is taken off 32 rows for two blocks, `t` the sums of their inputs over every 16 columns.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn less<const TY: u32>(s: &Scales, t: &[f32], off: &mut [f32; 32]) {
    if is_tight(TY) { return; }
    let one = |v: f32| _mm256_set1_ps(v);
    let mul = |a: __m256, b: __m256| _mm256_mul_ps(a, b);
    let add = |a: __m256, b: __m256| _mm256_add_ps(a, b);
    for r in (0..32).step_by(8) {
        // the first and the second blocks of eight rows; their order in both is 0 1 4 5 2 3 6 7
        let two = |v: &[f32; 64]| { let (a, b) = (_mm256_loadu_ps(v.as_ptr().add(r * 2)), _mm256_loadu_ps(v.as_ptr().add(r * 2 + 8))); (_mm256_shuffle_ps::<0x88>(a, b), _mm256_shuffle_ps::<0xDD>(a, b)) };
        let (i, j) = two(&s.la);
        let v = if by16(TY) { let (k, l) = two(&s.lb); add(add(add(mul(i, one(t[0])), mul(k, one(t[1]))), mul(j, one(t[2]))), mul(l, one(t[3]))) } else { add(mul(i, one(t[0] + t[1])), mul(j, one(t[2] + t[3]))) };
        let v = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(v)));
        _mm256_storeu_ps(off.as_mut_ptr().add(r), add(_mm256_loadu_ps(off.as_ptr().add(r)), v));
    }
}
/// How many steps of 64 columns ahead `k_rows32` asks for a tight matrix. With all 16 threads of a Ryzen 9 9950X3D reading, 2 steps give what two
/// channels of DDR5-6000 can deliver (76 GB/s), 1 step 70, 6 steps 64.
pub const AHEAD: usize = 2;
/// Asks for the 64 columns of 32 rows that begin at block `at`, all parts of a tight format.
#[inline(always)] pub unsafe fn ask<const TY: u32>(m: &Matrix<TY>, at: usize) {
    for l in 0..8 { _mm_prefetch::<_MM_HINT_T0>(m.m.add(at * 8 + l * 64) as _); }
    if !squeezed(TY) { for l in 0..2 { _mm_prefetch::<_MM_HINT_T0>(m.m.add(tight2_at(m.n) + at * 2 + l * 64) as _); } }
    if fours(TY) { for l in 0..4 { _mm_prefetch::<_MM_HINT_T0>(m.m.add(ext_of(TY, m.n) + at * 4 + l * 64) as _); } }
}
/// 32 rows from row `q` on, times x. `sums`: the sums of x over every 16 columns.
pub unsafe fn rows32<const TY: u32, const KB: usize>(m: Matrix<TY>, q: usize, x: *const f32, sums: &[f32], out: &mut [f32; 32]) { if wide() { if is_tight(TY) && avx512::tight::here() { avx512::tight::rows32::<TY, KB>(m, q, x, out) } else { avx512::k_rows32::<TY, KB>(m, q, x, sums, out) } } else { avx2::k_rows32::<TY, KB>(m, q, x, sums, out) } }
/// Y[t][r] = W[r] . X[t] for up to 32 tokens.
pub unsafe fn gemm<const TY: u32, const KB: usize>(m: Matrix<TY>, x: &[*const f32], rows: usize, y: &[*mut f32]) { if wide() { avx512::k_gemm::<TY, KB>(m, x, rows, y) } else { avx2::k_gemm::<TY, KB>(m, x, rows, y) } }
/// The sums of x over every 16 columns.
pub unsafe fn sums<const N: usize>(x: *const f32) -> [f32; N] { let mut s = [0.0; N]; if wide() { avx512::sums(x, &mut s) } else { avx2::sums(x, &mut s) }; s }
/// `more`: what lies apart, if anything does.
unsafe fn up<const TY: u32>(e: *const u8, more: *const u8, kind: usize) -> Matrix<TY> { let m = e.add(up_at(kind)); Matrix { m, n: N1, ext: if mixed(kind) { more } else { m.add(ext_at(N1)) } as _ } }
unsafe fn down<const TY: u32>(e: *const u8, more: *const u8, kind: usize) -> Matrix<TY> { Matrix { m: e, n: N2, ext: if mixed(kind) { more.wrapping_add(upper(KINDS[kind].0, N1)) } else if kind >= NEXT && kind < NEXT_END { e.add(tight_at(TY, N2)) } else { e.add(ext_at(N2)) } as _ } }
/// `$f` with a matrix of the first kind of `kind` (gate and up), or of the second (down).
macro_rules! first { ($f:ident, $e:expr, $m:expr, $kind:expr, $($a:expr),*) => { match KINDS[$kind].0 {
    Q4_K => $f::<Q4_K, { H / 32 }>(up($e, $m, $kind), $($a),*), Q5_K => $f::<Q5_K, { H / 32 }>(up($e, $m, $kind), $($a),*), IQ3_S => $f::<IQ3_S, { H / 32 }>(up($e, $m, $kind), $($a),*), IQ4_XS => $f::<IQ4_XS, { H / 32 }>(up($e, $m, $kind), $($a),*),
    Q6_K => $f::<Q6_K, { H / 32 }>(up($e, $m, $kind), $($a),*), Q8_0 => $f::<Q8_0, { H / 32 }>(up($e, $m, $kind), $($a),*), _ => $f::<Q4_0, { H / 32 }>(up($e, $m, $kind), $($a),*),
} } }
macro_rules! second { ($f:ident, $e:expr, $m:expr, $kind:expr, $($a:expr),*) => { match KINDS[$kind].1 {
    Q4_K => $f::<Q4_K, { M / 32 }>(down($e, $m, $kind), $($a),*), Q5_K => $f::<Q5_K, { M / 32 }>(down($e, $m, $kind), $($a),*), Q6_K => $f::<Q6_K, { M / 32 }>(down($e, $m, $kind), $($a),*),
    IQ4_XS => $f::<IQ4_XS, { M / 32 }>(down($e, $m, $kind), $($a),*), Q5_1 => $f::<Q5_1, { M / 32 }>(down($e, $m, $kind), $($a),*), Q8_0 => $f::<Q8_0, { M / 32 }>(down($e, $m, $kind), $($a),*), _ => $f::<Q4_0, { M / 32 }>(down($e, $m, $kind), $($a),*),
} } }

/// Which bytes of an expert `rows` rows from row `from` on of gate and up need, or of down (`second`), both multiples of 32: `f` gets where
/// each piece begins and its size. What lies apart is left out.
pub fn ranges(kind: usize, second: bool, from: usize, rows: usize, f: impl Fn(usize, usize)) {
    let (ty, n, base) = if second { (KINDS[kind].1, N2, 0) } else { (KINDS[kind].0, N1, up_at(kind)) };
    let (kb, from, rows) = if second { (M / 32, from, rows) } else { (H / 32, 2 * from, 2 * rows) };
    let bits = if mixed(kind) { 0 } else { upper(ty, n) * 32 / n }; // upper bits of 32 weights
    let ext = if second && kind >= NEXT && kind < NEXT_END { tight_at(ty, n) } else { ext_at(n) };
    for q in (from..from + rows).step_by(32) {
        for c in (0..kb).step_by(2) {
            let at = super::experts::place(q, c, kb);
            f(base + at * 16, 64 * 16);
            f(base + sc_at(n) + at * 2, 64 * 2);
            if adds(ty) { f(base + sup_at(n) + at * 2, 64 * 2); }
            if bits > 0 { f(base + ext + at * bits, 64 * bits); }
        }
        if !second { f(base + sup_at(n) + q * (kb / 8) * 4, 32 * (kb / 8) * 4); }
    }
}

/// `more`: the bits of the expert that lie apart (`apart(kind)` bytes), if there are any.
pub unsafe fn layer1(e: *const u8, more: *const u8, kind: usize, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let t = sums::<{ H / 16 }>(x);
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        for (up_, out) in [(0, &mut g), (1, &mut u)] {
            first!(rows32, e, more, kind, pair_row(up_, b), x, &t, out);
        }
        glu(g.as_ptr(), u.as_ptr(), mid.add(b), 32);
    }
}
pub unsafe fn layer2(e: *const u8, more: *const u8, kind: usize, mid: *const f32, q: usize, out: *mut f32) {
    let t = sums::<{ M / 16 }>(mid);
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) {
        let o = &mut *(out.add(b) as *mut [f32; 32]);
        second!(rows32, e, more, kind, b, mid, &t, o);
    }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are H floats each.
pub unsafe fn expert(e: *const u8, more: *const u8, kind: usize, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let base = tmp.as_mut_ptr();
    let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
    first!(gemm, e, more, kind, x, 2 * M, &both);
    let mid: Vec<*const f32> = both.iter().map(|&b| {
        for r in (0..M).step_by(32) { glu(b.add(pair_row(0, r)), b.add(pair_row(1, r)), b.add(2 * M + r), 32); }
        b.add(2 * M) as *const f32
    }).collect();
    second!(gemm, e, more, kind, &mid, H, out);
}

/// Where a block of the file has its f16, for tests that make up weights.
pub fn halves_at(ty: u32) -> Vec<usize> { match ty { Q6_K => vec![208], Q4_K | Q5_K => vec![0, 2], Q3_K => vec![108], Q2_K => vec![80, 82], Q8_0 | Q4_0 | Q5_0 | IQ4_NL => (0..8).map(|c| c * bytes(ty) / 8).collect(), Q5_1 | Q4_1 => (0..16).map(|c| c / 2 * bytes(ty) / 8 + c % 2 * 2).collect(), _ => vec![0] } }

#[cfg(test)]
pub mod tests {
    use super::*;
    /// The weights of a block of the file, straight from the description of the format.
    pub fn plain(ty: u32, b: &[u8]) -> Vec<f64> {
        let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]])) as f64;
        if in_file(ty) != ty { return plain(in_file(ty), b); }
        if matches!(ty, IQ3_XXS | IQ2_S | IQ2_XXS | IQ2_XS) { return iq::values(ty, b).into_iter().map(|v| v as f64).collect(); } // iq.rs has the test of these
        if ty == Q4_1 { return (0..256).map(|i| { let x = b[i / 32 * 20 + 4 + i % 16]; half(i / 32 * 20) * if i % 32 < 16 { x & 15 } else { x >> 4 } as f64 + half(i / 32 * 20 + 2) }).collect(); }
        if ty == Q8_0 { return (0..256).map(|i| half(i / 32 * 34) * b[i / 32 * 34 + 2 + i % 32] as i8 as f64).collect(); }
        if ty == Q5_1 { return (0..256).map(|i| { let (b, j) = (&b[i / 32 * 24..], i % 32); half(i / 32 * 24) * ((if j < 16 { b[8 + j] & 15 } else { b[8 + j - 16] >> 4 }) as u32 + 16 * (b[4 + j / 8] >> (j % 8) & 1) as u32) as f64 + half(i / 32 * 24 + 2) }).collect(); }
        if ty == Q5_0 { return (0..256).map(|i| { let (b, j) = (&b[i / 32 * 22..], i % 32); half(i / 32 * 22) * (((if j < 16 { b[6 + j] & 15 } else { b[6 + j - 16] >> 4 }) as u32 + 16 * (b[2 + j / 8] >> (j % 8) & 1) as u32) as f64 - 16.0) }).collect(); }
        if ty == IQ4_NL { return (0..256).map(|i| { let x = b[i / 32 * 18 + 2 + i % 16]; half(i / 32 * 18) * STEPS[if i % 32 < 16 { x & 15 } else { x >> 4 } as usize] as f64 }).collect(); }
        if ty == Q2_K || ty == Q3_K { // four weights per byte, 32 bytes after the first of them the next 128
            let two = |i: usize| { let x = b[if ty == Q2_K { 16 } else { 32 } + i / 128 * 32 + i % 32]; [x & 3, x >> 2 & 3, x >> 4 & 3, x >> 6][i % 128 / 32] as f64 };
            if ty == Q2_K { return (0..256).map(|i| half(80) * (b[i / 16] % 16) as f64 * two(i) - half(82) * (b[i / 16] / 16) as f64).collect(); }
            return (0..256).map(|i| {
                let (j, high) = (i / 16, b[i % 32] & 1 << (i / 32) != 0);
                let low = if j < 8 { b[96 + j] & 15 } else { b[96 + j - 8] >> 4 } as i32;
                let scale = (low | ((b[104 + j % 4] as i32 >> (2 * (j / 4))) & 3) << 4) - 32;
                half(108) * scale as f64 * (two(i) - if high { 0.0 } else { 4.0 })
            }).collect();
        }
        if ty == Q4_0 { return (0..256).map(|i| { let x = b[i / 32 * 18 + 2 + i % 16]; half(i / 32 * 18) * (if i % 32 < 16 { x & 15 } else { x >> 4 } as f64 - 8.0) }).collect(); }
        if ty == IQ3_S {
            let mut y = vec![];
            for ib in 0..8 { for l in 0..4 { for (n, shift) in [(0, 8 - 2 * l), (1, 7 - 2 * l)] {
                let g = FOURS[b[2 + ib * 8 + 2 * l + n] as usize | (b[66 + ib] as usize) << shift & 256];
                for j in 0..4 {
                    let v = (2 * (g >> (3 * j) & 7) + 1) as f64 * if b[74 + ib * 4 + l] & 1 << (j + 4 * n) != 0 { -1.0 } else { 1.0 };
                    y.push(half(0) * (1 + 2 * (b[106 + ib / 2] >> (4 * (ib % 2)) & 15)) as f64 * v);
                }
            } } }
            return y;
        }
        if ty == IQ4_XS {
            let mut y = vec![];
            for ib in 0..8 {
                let ls = (b[4 + ib / 2] >> (4 * (ib % 2)) & 15) as i32 | (u16::from_le_bytes([b[2], b[3]]) as i32 >> (2 * ib) & 3) << 4;
                for up in [0, 4] { for j in 0..16 { y.push(half(0) * (ls - 32) as f64 * STEPS[(b[8 + ib * 16 + j] >> up & 15) as usize] as f64); } }
            }
            return y;
        }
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
    /// The formats as they really are: the same weights in the 4-bit or 3-bit and in the 8-bit file, side by side in the folder that
    /// PYROCLAST_QWEN4 names. `cargo test real_files -- --ignored`
    /// Eight at a time or one by one: the same bits.
    #[test] fn scales_of_all_formats() {
        fn one<const TY: u32>(next: &mut impl FnMut() -> u64) {
            const KB: usize = 24;
            let n = 256 * KB * 32;
            let mut m: Vec<u8> = (0..size(TY, n)).map(|_| next() as u8).collect();
            // f16 without infinities
            for at in (0..n / 16).step_by(2) { if matches!(TY, Q8_0 | Q4_0 | Q5_0 | IQ4_NL) { m[sc_at(n) + at + 1] &= 0xBB; } }
            if is_tight(TY) { for at in (0..n / 128).step_by(2) { m[tight3_at(TY, n) + at + 1] &= 0xBB; } } else { for at in (0..n / 64).step_by(2) { m[sup_at(n) + at + 1] &= 0xBB; } }
            let m = Matrix::<TY> { m: m.as_ptr(), n, ext: std::ptr::null() };
            for (q, c, rows) in [(0, 0, 32), (32, 6, 32), (224, 22, 32), (8, 8, 8), (16, 10, 16)] {
                let at = crate::qwen4::experts::place(q, c, KB);
                let (mut a, mut b) = (Scales::new(), Scales::new());
                unsafe { m.scales(q, c, KB, at, rows, &mut a); scales_of(&m, q, c, KB, at, rows, &mut b); }
                for (x, y) in [(&a.a, &b.a), (&a.b, &b.b), (&a.la, &b.la), (&a.lb, &b.lb)] { crate::cpu::tests::same(x, y, "scales"); }
                if rows == 32 {
                    let t = [0.3f32, -1.7, 0.9, 2.1];
                    let (mut u, mut v) = ([0.5f32; 32], [0.5f32; 32]);
                    for r in 0..32 { let (i, j) = (r * 2, r * 2 + 1); u[r] += if by16(TY) { a.la[i] * t[0] + a.lb[i] * t[1] + a.la[j] * t[2] + a.lb[j] * t[3] } else { a.la[i] * (t[0] + t[1]) + a.la[j] * (t[2] + t[3]) }; }
                    unsafe { less::<TY>(&b, &t, &mut v) };
                    crate::cpu::tests::same(&u, &v, "less");
                }
            }
        }
        let mut x = 88172645463325252u64;
        let mut next = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x >> 16 };
        one::<Q4_K>(&mut next); one::<Q5_K>(&mut next); one::<Q6_K>(&mut next); one::<Q8_0>(&mut next); one::<Q4_0>(&mut next);
        one::<IQ4_XS>(&mut next); one::<IQ3_S>(&mut next); one::<Q3_K>(&mut next); one::<Q2_K>(&mut next); one::<Q5_0>(&mut next); one::<Q5_1>(&mut next);
        one::<IQ4_NL>(&mut next); one::<IQ3_XXS>(&mut next); one::<IQ2_S>(&mut next); one::<IQ2_T>(&mut next); one::<IQ2_XXS>(&mut next); one::<IQ2_XS>(&mut next); one::<IQ3_T>(&mut next); one::<IQ3_U>(&mut next);
    }
    /// The tight formats: every weight is the one of iq.rs to the last bit, wherever its blocks go, and nothing is written elsewhere.
    #[test] fn tight_as_in_the_file() {
        if !is_x86_feature_detected!("avx2") { return; }
        let mut seed = 5u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        const N: usize = 1024;
        fn one<const TY: u32>(more: usize, next: &mut impl FnMut() -> u32) {
            let file = in_file(TY);
            assert_eq!(size(TY, N), N / 256 * (bytes(file) + more));
            let files: Vec<Vec<u8>> = (0..N / 256).map(|_| iq::made_up(file, &mut *next)).collect();
            let mut m = vec![0xA5u8; size(TY, N) + 64];
            let at = |i: usize, c: usize| (i * 8 + c) * 5 % 32;
            for (i, b) in files.iter().enumerate() { unsafe { put(file, TY, b, parts_in(TY, m.as_mut_ptr(), N), i, |c| at(i, c)) }; }
            assert!(m[size(TY, N)..].iter().all(|&x| x == 0xA5));
            let matrix = Matrix::<TY> { m: m.as_ptr(), n: N, ext: m[ext_of(TY, N)..].as_ptr() as _ };
            for (i, b) in files.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([m[tight3_at(TY, N) + i * 2], m[tight3_at(TY, N) + i * 2 + 1]]));
                for (w, want) in iq::values(file, b).into_iter().enumerate() {
                    let k = at(i, w / 32);
                    let size = unsafe { avx2::k_values(&matrix, k) };
                    if wide() { assert_eq!(size, unsafe { avx512::k_values(&matrix, k) }); }
                    let s = if squeezed(TY) { unsafe { matrix.both_at(k).read_unaligned() >> 28 } } else { m[tight2_at(N) + k * 2 + 1] as u32 >> (w % 32 / 16 * 4) & 15 };
                    assert_eq!(d * part(TY) * (s * 2 + 1) as f32 * size[w % 32], want, "type {TY}, block {i}, weight {w}");
                }
            }
        }
        one::<IQ2_T>(0, &mut next); one::<IQ2_XS>(8, &mut next); one::<IQ2_XXS>(0, &mut next); one::<IQ3_U>(0, &mut next); one::<IQ3_T>(4, &mut next);
    }
    /// The i-quants that are looked up: the numbers of iq.rs, to the last bit.
    #[test] fn sixteen_numbers() {
        let mut seed = 5u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for ty in [IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS] { for _ in 0..200 {
            let b = iq::made_up(ty, &mut next);
            for (i, (x, y)) in values(ty, &b).into_iter().zip(iq::values(ty, &b)).enumerate() { assert!(x == y, "type {ty}, weight {i}: {x} {y}"); }
        } }
        for _ in 0..200 { // IQ1_S by its definition: scale * (one of -1, 0, 1, and an eighth more or less)
            let mut b: Vec<u8> = (0..50).map(|_| next() as u8).collect();
            b[..2].copy_from_slice(&crate::gguf::f32_to_f16(1e-3 + (next() % 100) as f32 * 1e-4).to_le_bytes());
            for (i, x) in values(IQ1_S, &b).into_iter().enumerate() {
                let (c, l) = (i / 32, i % 32 / 8);
                let h = b[34 + c * 2] as usize | (b[35 + c * 2] as usize) << 8;
                let g = crate::qwen4::grids::IQ1S[b[2 + c * 4 + l] as usize | (h >> (3 * l) & 7) << 8];
                let want = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * (2 * (h >> 12 & 7) + 1) as f32 * ((g >> (i % 8 * 2) & 3) as f32 - 1.0 + if h >> 15 == 1 { -0.125 } else { 0.125 });
                assert!(x == want, "IQ1_S, weight {i}: {x} {want}");
            }
        }
    }
    #[test] #[ignore] fn real_files() {
        use crate::gguf::{Aligned, Gguf, Q8_0};
        let dir = std::path::PathBuf::from(std::env::var("PYROCLAST_QWEN4").expect("PYROCLAST_QWEN4 is not set"));
        let eight = Gguf::open(&dir.join("UD-Q8_K_XL")).unwrap();
        for few in ["UD-Q4_K_XL", "UD-Q3_K_XL"] { let Ok(four) = Gguf::open(&dir.join(few)) else { println!("{few} is not there"); continue }; println!("{few}"); for (name, first) in [("blk.0.ffn_gate_exps", 0), ("blk.0.ffn_down_exps", 77), ("blk.20.ffn_up_exps", 131), ("blk.20.ffn_down_exps", 5), ("blk.39.ffn_gate_exps", 255), ("blk.39.ffn_down_exps", 9), ("output", 40)] {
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
            assert!(off < match a.ty { IQ3_S => 0.24, IQ4_XS | Q4_K => 0.12, Q5_K => 0.06, _ => 0.03 }, "{name}: {off}");
        } }
    }
    /// The draft head's weights, rounded: as near as the formats allow.
    #[test] fn rounding() {
        let mut seed = 11u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 8388608.0 - 1.0 };
        for (ty, limit) in [(Q4_K, 0.095), (Q5_K, 0.05), (Q5_1, 0.045)] {
            let (mut e, mut all) = (0f64, 0f64);
            for _ in 0..50 {
                let w: [f32; 256] = std::array::from_fn(|_| (next() + next() + next()) * 0.01);
                let b = round(ty, &w);
                let half = |x: [u8; 2]| f16_to_f32(u16::from_le_bytes(x));
                for i in 0..256 {
                    let (s, l) = if ty == Q5_1 { (half(b.sc[i / 32]), half(b.low[i / 32])) } else { (half([b.sup[0], b.sup[1]]) * b.sc[i / 32][0] as f32, -half([b.sup[2], b.sup[3]]) * b.sc[i / 32][1] as f32) };
                    e += ((s * b.q[i] as f32 + l - w[i]) as f64).powi(2);
                    all += (w[i] as f64).powi(2);
                }
            }
            let off = (e / all).sqrt();
            println!("type {ty}: {:.2}% off", off * 100.0);
            assert!(off < limit, "type {ty}: {off}");
        }
        let b = round(Q4_K, &[0.0; 256]);
        assert!(b.q.iter().all(|&q| q == 0) && b.sup == [0; 4]);
    }
    /// The fast ways to read and to store a block: the same bytes as the slow ones, and nothing else is written.
    #[test] fn fast_and_slow_are_the_same() {
        let mut x = 88172645463325252u64;
        let mut next = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 24) as u8 };
        const N: usize = 1024;
        for ty in [Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS, IQ3_S, Q3_K, Q2_K, Q5_0, Q4_1, Q5_1, IQ4_NL, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, Q2_0] {
            for round in 0..500 {
                let b: Vec<u8> = (0..bytes(ty)).map(|_| next()).collect();
                let ty = if matches!(ty, IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS) { // held as IQ2_S
                    let (fast, slow) = (read(ty, &b), read_slowly(ty, &b));
                    assert!(fast.q == slow.q && fast.sc == slow.sc && fast.sup == slow.sup, "type {ty}");
                    continue;
                } else { ty };
                let (fast, slow) = (read(ty, &b), read_slowly(ty, &b));
                assert!(fast.q == slow.q && fast.sc == slow.sc && fast.sup == slow.sup && fast.low == slow.low, "type {ty}");
                let was: Vec<u8> = (0..size(Q8_0, N).max(size(Q5_1, N))).map(|_| next()).collect();
                let (mut one, mut other) = (was.clone(), was);
                let at = |c: usize| (c * 5 + round) % 32;
                unsafe { store(ty, &fast, parts_in(ty, one.as_mut_ptr(), N), round % 4, at); store_slowly(ty, &slow, parts_in(ty, other.as_mut_ptr(), N), round % 4, at); }
                assert!(one == other, "type {ty}, stored");
            }
        }
    }
    /// Nanoseconds per 32 weights of one thread, from the nearest caches and from RAM: `cargo test --release hy4::kq::tests::pace_of_rows -- --ignored --nocapture`
    #[test] #[ignore] fn pace_of_rows() {
        fn one<const TY: u32>(name: &str) {
            const ROWS: usize = 1536;
            const KB: usize = 48;
            let n = ROWS * KB * 32;
            let each = size(TY, n).next_multiple_of(4096);
            let many = 64usize;
            let mut b = vec![0u8; each * many + 64];
            let mut seed = 5u32;
            for x in b.iter_mut() { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); *x = (seed >> 24) as u8; }
            let at = b.as_ptr().align_offset(64);
            let x: Vec<f32> = (0..KB * 32).map(|i| (i * 7919 % 2001) as f32 / 1000.0 - 1.0).collect();
            let t = unsafe { super::sums::<96>(x.as_ptr()) };
            let mut out = [0f32; 32];
            let matrix = |i: usize| { let m = b.as_ptr().wrapping_add(at + i % many * each); Matrix::<TY> { m, n, ext: m.wrapping_add(ext_of(TY, n)) as _ } };
            let mut run = |near: bool| (0..5).map(|k| {
                let t0 = std::time::Instant::now();
                let times = if near { 40 } else { 48 };
                for i in 0..times { for q in (0..if near { 64 } else { ROWS }).step_by(32) { unsafe { rows32::<TY, KB>(matrix(if near { 0 } else { k * 13 + i }), q, x.as_ptr(), &t, &mut out) }; } }
                t0.elapsed().as_secs_f64() * 1e9 / (times * if near { 64 } else { ROWS } * KB) as f64
            }).fold(f64::MAX, f64::min);
            println!("{name:8} near {:.2} ns, far {:.2} ns  ({:.2} bits)", run(true), run(false), size(TY, n) as f64 * 8.0 / n as f64);
            std::hint::black_box(out);
        }
        one::<IQ2_T>("IQ2_S"); one::<IQ2_XXS>("IQ2_XXS"); one::<IQ3_XXS>("IQ3_XXS"); one::<IQ3_U>("tight"); one::<IQ3_S>("IQ3_S"); one::<IQ3_T>("tight"); one::<Q4_K>("Q4_K");
    }
    /// `cargo test pace_of_the_formats -- --ignored --nocapture`
    #[test] #[ignore] fn pace_of_the_formats() {
        for ty in [Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS, IQ3_S, Q3_K, Q2_K, Q5_0, Q4_1, Q5_1, IQ4_NL, IQ3_XXS, IQ2_S] {
            let n = 1 << 20;
            let (b, mut m) = ((0..bytes(ty) * n / 256).map(|i| (i * i * 31 >> 7) as u8).collect::<Vec<u8>>(), vec![1u8; size(Q8_0, n).max(size(Q5_1, n))]);
            let to = parts_in(ty, m.as_mut_ptr(), n);
            let pace = |fast: bool| (0..5).map(|_| { let t = std::time::Instant::now(); for (i, b) in b.chunks_exact(bytes(ty)).enumerate() { unsafe { if fast { store(ty, &read(ty, b), to, i, |c| i * 8 + c) } else { store_slowly(ty, &read_slowly(ty, b), to, i, |c| i * 8 + c) } } } t.elapsed().as_secs_f64() * 1e9 / (n / 256) as f64 }).fold(f64::MAX, f64::min);
            println!("type {ty:2}: {:.0} ns per 256 weights, slowly {:.0}", pace(true), pace(false));
        }
    }
    #[test] fn experts_of_all_kinds() {
        if super::super::sizes::GELU { return; } // no file of Gemma has its experts like this
        let mut seed = 7u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for kind in Sort::ALL.iter().flat_map(|s| s.kinds()) {
            let mut e = vec![0u8; used(kind)];
            let mut more = vec![0u8; apart(kind)];
            let mut want: Vec<Vec<f64>> = vec![]; // gate, up, down as plain matrices
            for which in 0..3 {
                let (ty, k, rows) = if which < 2 { (KINDS[kind].0, H, M) } else { (KINDS[kind].1, M, H) };
                let mut w = vec![];
                {
                    for i in 0..rows * k / 256 {
                        let mut b: Vec<u8> = (0..bytes(ty)).map(|_| next() as u8).collect();
                        for at in halves_at(ty) { b[at..at + 2].copy_from_slice(&crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
                        w.extend(plain(ty, &b));
                        unsafe { store(ty, &read(ty, &b), parts_of(e.as_mut_ptr(), more.as_mut_ptr(), kind, which == 2), pair(which, i * 256), |c| seat(which, i * 256 + c * 32)) };
                    }
                }
                want.push(w);
            }
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            let mut many = vec![vec![0f32; H]; 5];
            unsafe { expert(e.as_ptr(), more.as_ptr(), kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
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
                unsafe { for q in 0..M / 32 { layer1(e.as_ptr(), more.as_ptr(), kind, x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), more.as_ptr(), kind, m.as_ptr(), q, one.as_mut_ptr()); } }
                for r in 0..H { assert!((out[r] - y[r] as f64).abs() < top * 4e-6 && (out[r] - one[r] as f64).abs() < top * 4e-6, "kind {kind}, {r}: {} {} {}", out[r], y[r], one[r]); }
            }
        }
    }
    #[test] fn routed_glu_follows_sizes() {
        if super::super::sizes::NEXT { return; } // Flash-Next's down rows are not multiples of 256
        if super::super::sizes::GELU { return; } // no file of Gemma has its experts like this
        let kind = 6; // gate, up and down in Q4_K
        let n = H * M;
        let block = round(Q4_K, &[0.1f32; 256]);
        let mut e = vec![0u8; used(kind)];
        let more = std::ptr::null_mut::<u8>();
        for which in 0..3 {
            for i in 0..n / 256 {
                unsafe { store(Q4_K, &block, parts_of(e.as_mut_ptr(), more, kind, which == 2), pair(which, i * 256), |c| seat(which, i * 256 + c * 32)) };
            }
        }
        let x = vec![1f32; H];
        let mut y = vec![0f32; H];
        let (xp, yp) = ([x.as_ptr()], [y.as_mut_ptr()]);
        unsafe { expert(e.as_ptr(), more, kind, &xp, &yp, &mut vec![]) };
        let (g, u) = (H as f64 * 0.1, H as f64 * 0.1);
        let (gc, uc) = if super::super::sizes::CLAMP { (g.min(10.0), u.clamp(-10.0, 10.0)) } else { (g, u) };
        let mid = gc / (1.0 + (-gc).exp()) * uc;
        let want = 0.1 * M as f64 * mid;
        for &v in &y { assert!((v as f64 - want).abs() <= want.abs().max(1.0) * 2e-3, "{v} vs {want}"); }
        // Clamped Hy4 output is orders of magnitude smaller than the unclamped Qwen4/Flash value.
        if super::super::sizes::CLAMP { assert!(want < 1e6); } else { assert!(want > 1e5); }
    }
}
