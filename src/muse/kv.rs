//! The int8 layout of keys and values, one scale per (position, head): 128 codes biased by 128, then the f16 scale.
//! Mirrors src/qwen4/kvq.rs rounding: scale is the f16 nearest to max/127, codes the nearest integers, ties to even.

use crate::gguf::{f16_to_f32, f32_to_f16};
use super::model::{HD, KEYH, KEYS};

pub const HEAD_BYTES: usize = HD + 2;

pub fn slot_bytes(int8: bool) -> usize {
    if int8 { KEYH * HEAD_BYTES } else { KEYS * 2 }
}

/// Quantizes one head of `HD` values the way `a_prep8` does: what the f16 store would hold, then scale and codes.
pub fn round_head(values: &[f32; HD]) -> (u16, [u8; HD]) {
    let mut top = 0.0f32;
    for &v in values { top = top.max(f16_to_f32(f32_to_f16(v)).abs()); }
    let scale = f32_to_f16(top / 127.0);
    let mut codes = [128u8; HD];
    if f16_to_f32(scale) > 0.0 {
        for (i, &v) in values.iter().enumerate() {
            let q = (f16_to_f32(f32_to_f16(v)) / f16_to_f32(scale)).round_ties_even().clamp(-127.0, 127.0);
            codes[i] = (q as i32 + 128) as u8;
        }
    }
    (scale, codes)
}

/// The value a stored code stands for.
pub fn value(scale: u16, code: u8) -> f32 {
    f16_to_f32(scale) * (code as i32 - 128) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(v: impl Fn(usize) -> f32) -> [f32; HD] { std::array::from_fn(|i| v(i)) }

    #[test]
    fn scale_is_the_f16_nearest_to_max_over_127() {
        let (scale, _) = round_head(&values(|i| if i == 0 { 12.7 } else { 0.0 }));
        assert_eq!(scale, f32_to_f16(f16_to_f32(f32_to_f16(12.7)) / 127.0));
        let (scale, codes) = round_head(&values(|i| if i == 0 { 127.0 } else { 0.0 }));
        assert_eq!(f16_to_f32(scale), 1.0);
        assert_eq!(codes[0], 255);
    }

    #[test]
    fn codes_are_nearest_ties_to_even() {
        let (scale, codes) = round_head(&values(|i| if i == 0 { 2.5 } else if i == 1 { 3.5 } else if i == 2 { -2.5 } else { 0.0 }));
        let s = f16_to_f32(scale);
        assert_eq!(codes[1], 255);
        assert_eq!(codes[0], ((2.5f32 / s).round_ties_even() as i32 + 128) as u8);
        assert_eq!(codes[2], ((-2.5f32 / s).round_ties_even() as i32 + 128) as u8);
    }

    #[test]
    fn zero_head_has_zero_scale_and_codes() {
        let (scale, codes) = round_head(&[0.0; HD]);
        assert_eq!(scale, 0);
        assert!(codes.iter().all(|&c| c == 128));
    }

    #[test]
    fn values_stay_within_half_a_scale() {
        for seed in 1..8 {
            let vs = values(|i| ((i * 37 + seed * 101) % 997) as f32 / 997.0 * 3.0 - 1.5);
            let (scale, codes) = round_head(&vs);
            for (i, &v) in vs.iter().enumerate() {
                assert!((value(scale, codes[i]) - f16_to_f32(f32_to_f16(v))).abs() <= f16_to_f32(scale) * 0.5 + 1e-6, "head {seed} at {i}");
            }
        }
    }
}
