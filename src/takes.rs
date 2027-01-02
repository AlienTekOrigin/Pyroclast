// How many bytes of arguments each kernel takes, from the compiled code itself: an ELF file with a descriptor NAME.kd for every kernel, which has that
// number 8 bytes in. hip.rs compares it with what is passed at every launch. In 0.7.7 the kernels that draw the next word took more than two of
// the engines passed, and the card read on behind the end: a memory fault, or a card that stayed busy for ever.
use std::collections::HashMap;

pub fn of(code: &[u8]) -> HashMap<String, usize> { read(code).unwrap_or_default() }

fn number(b: &[u8], at: usize, bytes: usize) -> Option<usize> { Some(b.get(at..at.checked_add(bytes)?)?.iter().rev().fold(0, |n, &x| n << 8 | x as usize)) }
/// None if this is not such a file. Then nothing is compared.
fn read(b: &[u8]) -> Option<HashMap<String, usize>> {
    const SYMBOLS: usize = 11; // SHT_DYNSYM
    if b.get(..5)? != b"\x7fELF\x02" { return None; }
    let (table, each, count) = (number(b, 40, 8)?, number(b, 58, 2)?, number(b, 60, 2)?);
    let section = |i: usize| { let at = table + i * each; Some((number(b, at + 4, 4)?, number(b, at + 16, 8)?, number(b, at + 24, 8)?, number(b, at + 32, 8)?, number(b, at + 40, 4)?)) }; // kind, address, place, length, link
    let mut all = HashMap::new();
    for (kind, _, place, length, names) in (0..count).filter_map(section) {
        if kind != SYMBOLS { continue; }
        let names = section(names)?.2;
        for s in (place..place + length).step_by(24) {
            let name = b.get(names + number(b, s, 4)?..)?;
            let Some(name) = std::str::from_utf8(&name[..name.iter().position(|&c| c == 0)?]).ok().and_then(|n| n.strip_suffix(".kd")) else { continue };
            let (_, address, place, ..) = section(number(b, s + 6, 2)?)?;
            all.insert(name.into(), number(b, (number(b, s + 8, 8)? + place).checked_sub(address)? + 8, 4)?);
        }
    }
    Some(all)
}

#[cfg(test)]
mod tests {
    #[test] fn of_our_own_kernels() {
        // `probe` is in every build; its kernels are launched with structs of these sizes
        for code in crate::hip::probes().filter(|c| !c.is_empty()) {
            let all = super::of(code);
            assert!(all.len() > 3 && all.values().all(|&n| n > 0 && n < 4096 && n % 4 == 0), "{all:?}");
        }
        for bad in [&b""[..], b"\x7fELF\x02", b"not a program", &[0x7F, b'E', b'L', b'F', 2, 255, 255, 255, 255]] { assert!(super::of(bad).is_empty()); }
        let mut cut = vec![0xFFu8; 64]; // points far behind its end
        cut[..5].copy_from_slice(b"\x7fELF\x02");
        assert!(super::of(&cut).is_empty());
    }
}