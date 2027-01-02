// Models to download: what can be downloaded from Hugging Face and what belongs to it. The models in OFFERS have fixed lists of files.
// Of any other one the first megabytes are read before the download, which is where a file says what is in it: the same check as for the
// files on this PC then says whether it can run.
//
// The page names a model of our list, which is what a first start suggests, or a project and one of the models in the list of its files. Every address and every file name on this
// PC is made here.
use super::fetch::{self, Item};
use super::models::{self, Kind, Verdict};
use crate::gguf::{self, Gguf};
use crate::json::{q, J};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

const USUAL: &str = "https://huggingface.co";
/// The mirror that models come from instead, if the user has named one.
static MIRROR: RwLock<String> = RwLock::new(String::new());
pub fn site() -> String { let m = MIRROR.read().unwrap(); if m.is_empty() { USUAL.into() } else { m.clone() } }
/// Only its name, for messages.
pub fn host() -> String { let s = site(); s.split_once("://").map_or(s.clone(), |x| x.1.into()) }
pub fn mirrored() -> bool { !MIRROR.read().unwrap().is_empty() }
/// `at`: from `mirror`.
pub fn use_mirror(at: String) { *MIRROR.write().unwrap() = at; }
/// The address of a mirror as it was typed, or nothing for Hugging Face itself. What comes from a mirror is checked against the list that the
/// same mirror sends, so nobody on the way may change it: HTTPS, or a program on this PC.
pub fn mirror(typed: &str) -> Result<String, String> {
    let s = typed.trim().trim_end_matches('/');
    if s.is_empty() { return Ok(String::new()); }
    let (kind, rest) = s.split_once("://").unwrap_or(("https", s));
    let (place, path) = rest.split_once('/').unwrap_or((rest, ""));
    let (name, port) = place.split_once(':').map_or((place, None), |(n, p)| (n, Some(p)));
    let plain = |s: &str, more: &str| !s.is_empty() && !s.contains("..") && s.chars().all(|c| c.is_ascii_alphanumeric() || more.contains(c));
    if !plain(name, "-.") || port.is_some_and(|p| !p.parse::<u16>().is_ok_and(|p| p > 0)) || !path.is_empty() && !plain(path, "-._~/") { return Err("This is not the address of a mirror. It looks like https://mirror.example".into()); }
    let (kind, name) = (kind.to_ascii_lowercase(), name.to_ascii_lowercase());
    if kind != "https" && !(kind == "http" && matches!(name.as_str(), "127.0.0.1" | "localhost")) { return Err("The address of a mirror has to begin with https://, or anybody on the way could change the files.".into()); }
    let s = format!("{kind}://{name}{}{}{path}", port.map_or(String::new(), |p| format!(":{p}")), if path.is_empty() { "" } else { "/" });
    Ok(if s == USUAL { String::new() } else { s })
}

const GIB: f64 = (1u64 << 30) as f64;
/// Files of a project: all whose path fits `what`, in which one * may stand for anything. `to`: their folder in the folder of the models.
struct Take { repo: &'static str, what: &'static str, to: &'static str, role: Role }
#[derive(Clone, Copy, PartialEq, Debug)]
enum Role { Model, Table, Draft, Eyes }
impl Role { fn name(self) -> &'static str { match self { Role::Model => "the model", Role::Table => "word table for the layers", Role::Draft => "draft model, for speed", Role::Eyes => "picture reader" } } }
/// A model that was tested here. `id`: its name after --model. `file`: the name of its file without the number of the part, by which it is
/// recognised in any folder. The folders are those where `model_dir` in main.rs looks for that name.
struct Offer { id: &'static str, file: &'static str, kind: Kind, title: &'static str, quant: &'static str, bits: u32, about: &'static str, take: &'static [Take] }

const fn t(repo: &'static str, what: &'static str, to: &'static str, role: Role) -> Take { Take { repo, what, to, role } }
const QWEN: &str = "unsloth/Qwen4-35B-A3B-GGUF";
const QWEN_EYES: Take = t(QWEN, "mmproj-BF16.gguf", "Qwen4-35B-A3B-GGUF", Role::Eyes);
const AGNES: &str = "Preyazz/Agnes-3.1-Flash-GGUF";
const META: &str = "meta-models/Muse-Glimmer-1.5-30B-GGUF";
const NEXT: &str = "unsloth/Qwen3.8-Flash-Next-GGUF";
const HY4: &str = "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF";
const G31: &str = "unsloth/gemma-4-31B-it-GGUF";
const G31Q: &str = "unsloth/gemma-4-31B-it-qat-GGUF";
const G26: &str = "unsloth/gemma-4-26B-A4B-it-GGUF";
const G26Q: &str = "unsloth/gemma-4-26B-A4B-it-qat-GGUF";
const OFFERS: [Offer; 16] = [
    Offer { id: "qwen4-4bit", file: "Qwen4-35B-A3B-UD-Q4_K_XL", kind: Kind::Qwen4, title: "Qwen4 35B-A3B", quant: "UD-Q4_K_XL", bits: 4, about: "Fast, and a good all-rounder for chat and code.",
        take: &[t(QWEN, "UD-Q4_K_XL/*.gguf", "Qwen4-35B-A3B-GGUF/UD-Q4_K_XL", Role::Model), QWEN_EYES] },
    Offer { id: "qwen4-3bit", file: "Qwen4-35B-A3B-UD-Q3_K_XL", kind: Kind::Qwen4, title: "Qwen4 35B-A3B", quant: "UD-Q3_K_XL", bits: 3, about: "For cards with 12 or 16 GB: faster there than the 4-bit file, but less exact.",
        take: &[t(QWEN, "UD-Q3_K_XL/*.gguf", "Qwen4-35B-A3B-GGUF/UD-Q3_K_XL", Role::Model), QWEN_EYES] },
    Offer { id: "qwen4", file: "Qwen4-35B-A3B-UD-Q8_K_XL", kind: Kind::Qwen4, title: "Qwen4 35B-A3B", quant: "UD-Q8_K_XL", bits: 8, about: "Closest to the original model, but slower than the 4-bit file.",
        take: &[t(QWEN, "UD-Q8_K_XL/*.gguf", "Qwen4-35B-A3B-GGUF/UD-Q8_K_XL", Role::Model), t(QWEN, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "Qwen4-35B-A3B-GGUF/UD-Q8_K_XL", Role::Draft), QWEN_EYES] },
    Offer { id: "qwen4-unbound", file: "Qwen4-35B-A3B-Unbound-Q4_K_M-Paired", kind: Kind::Qwen4, title: "Qwen4 35B-A3B Unbound", quant: "Q4_K_M-Paired", bits: 4, about: "Its refusals were removed: its makers warn that it also follows harmful instructions.",
        take: &[t("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "Q4_K_M-Paired/*-00001-of-00002.gguf", "Qwen4-35B-A3B-Unbound-GGUF/Q4_K_M-Paired", Role::Model),
            t("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "engram/*-engram-IQ4_NL.gguf_file", "Qwen4-35B-A3B-Unbound-GGUF/engram", Role::Table), t("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "mmproj-BF16.gguf", "Qwen4-35B-A3B-Unbound-GGUF", Role::Eyes)] },
    Offer { id: "nemochonk", file: "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", kind: Kind::NemoChonk, title: "NemoChonk Nano 95B Uncensored", quant: "MXFP4_MOE", bits: 4, about: "The larger mixture of experts, for chats of up to a million tokens. Its makers removed much of the original's refusals.",
        take: &[t("AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF", "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*.gguf", "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", Role::Model), NEMO_DRAFT, NEMO_EYES] },
    Offer { id: "muse-3bit", file: "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS", kind: Kind::Muse, title: "Muse Glimmer 1.5 30B", quant: "GSQ-RCO-IQ3_XXS", bits: 3, about: "Lies on the graphics card as a whole and needs little RAM. The fastest Muse, for cards with 16 GB or more.",
        take: &[t("ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", Role::Model),
            t(META, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", Role::Draft), t(META, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", Role::Eyes)] },
    Offer { id: "muse-int4", file: "Muse-Glimmer-1.5-30B-INT4-Q4_K", kind: Kind::Muse, title: "Muse Glimmer 1.5 30B", quant: "INT4-Q4_K", bits: 4, about: "The official 4-bit file from Meta, for cards with 20 GB or more.",
        take: &[t(META, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Glimmer-1.5-30B-INT4", Role::Model), t(META, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Glimmer-1.5-30B-INT4", Role::Draft),
            t(META, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "Muse-Glimmer-1.5-30B-INT4", Role::Eyes)] },
    Offer { id: "muse", file: "Muse-Glimmer-1.5-30B-Unbound-Q4_K_M", kind: Kind::Muse, title: "Muse Glimmer 1.5 30B Unbound", quant: "Q4_K_M", bits: 4, about: "Larger than the INT4 file, for cards with 24 GB. Its refusals were removed: its makers warn that it also follows harmful instructions.",
        take: &[t("nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF", "Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf", "Muse-Glimmer-1.5-30B-Unbound-GGUF", Role::Model),
            t("nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF", "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "Muse-Glimmer-1.5-30B-Unbound-GGUF", Role::Draft), t("nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf", "Muse-Glimmer-1.5-30B-Unbound-GGUF", Role::Eyes)] },
    Offer { id: "gemma-26b-qat", file: "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL", kind: Kind::Gemma26, title: "Gemma 4 26B-A4B", quant: "QAT-UD-Q4_K_XL", bits: 4, about: "Google's mixture of experts, trained by Google to lose little in 4 bits. The fastest Gemma, for cards with 24 GB.",
        take: &[t(G26Q, "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gemma-4-26B-A4B-it-qat-GGUF", Role::Model), t(G26Q, "mtp-gemma-4-26B-A4B-it.gguf", "gemma-4-26B-A4B-it-qat-GGUF", Role::Draft), t(G26Q, "mmproj-BF16.gguf", "gemma-4-26B-A4B-it-qat-GGUF", Role::Eyes)] },
    Offer { id: "gemma-26b", file: "gemma-4-26B-A4B-it-UD-Q4_K_M", kind: Kind::Gemma26, title: "Gemma 4 26B-A4B", quant: "UD-Q4_K_M", bits: 4, about: "The ordinary 4-bit file, made from the original model without further training. Fits as a whole on a card with 24 GB.",
        take: &[t(G26, "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "gemma-4-26B-A4B-it-GGUF", Role::Model), t(G26, "mtp-gemma-4-26B-A4B-it.gguf", "gemma-4-26B-A4B-it-GGUF", Role::Draft), t(G26, "mmproj-BF16.gguf", "gemma-4-26B-A4B-it-GGUF", Role::Eyes)] },
    Offer { id: "gemma-26b-8bit", file: "gemma-4-26B-A4B-it-UD-Q8_K_XL", kind: Kind::Gemma26, title: "Gemma 4 26B-A4B", quant: "UD-Q8_K_XL", bits: 8, about: "Closest to the original model. With 24 GB on the card about a third of it stays in RAM.",
        take: &[t(G26, "gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf", "gemma-4-26B-A4B-it-GGUF", Role::Model), t(G26, "mtp-gemma-4-26B-A4B-it.gguf", "gemma-4-26B-A4B-it-GGUF", Role::Draft), t(G26, "mmproj-BF16.gguf", "gemma-4-26B-A4B-it-GGUF", Role::Eyes)] },
    Offer { id: "gemma-31b-qat", file: "gemma-4-31B-it-qat-UD-Q4_K_XL", kind: Kind::Gemma31, title: "Gemma 4 31B", quant: "QAT-UD-Q4_K_XL", bits: 4, about: "Google's larger model, trained by Google to lose little in 4 bits. Lies on a 24 GB card as a whole, with chats of about 35K tokens.",
        take: &[t(G31Q, "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "gemma-4-31B-it-qat-GGUF", Role::Model), t(G31Q, "mtp-gemma-4-31B-it.gguf", "gemma-4-31B-it-qat-GGUF", Role::Draft), t(G31Q, "mmproj-BF16.gguf", "gemma-4-31B-it-qat-GGUF", Role::Eyes)] },
    Offer { id: "gemma-31b", file: "gemma-4-31B-it-Q4_K_S", kind: Kind::Gemma31, title: "Gemma 4 31B", quant: "Q4_K_S", bits: 4, about: "Google's larger model lies on the graphics card as a whole, for cards with 24 GB. Chats of about 35K tokens, longer ones with chat memory in fewer bits.",
        take: &[t(G31, "gemma-4-31B-it-Q4_K_S.gguf", "gemma-4-31B-it-GGUF", Role::Model), t(G31, "mtp-gemma-4-31B-it.gguf", "gemma-4-31B-it-GGUF", Role::Draft), t(G31, "mmproj-BF16.gguf", "gemma-4-31B-it-GGUF", Role::Eyes)] },
    Offer { id: "flash-next", file: "Qwen3.8-Flash-Next-UD-Q4_K_XL", kind: Kind::FlashNext, title: "Qwen3.8-Flash-Next", quant: "UD-Q4_K_XL", bits: 4, about: "Much larger than Qwen4 35B. Made and tested with 96 GB of RAM.",
        take: &[t("unsloth/Qwen3.8-Flash-Next-GGUF", "UD-Q4_K_XL/*.gguf", "Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", Role::Model), t("unsloth/Qwen3.8-Flash-Next-GGUF", "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", Role::Draft),
            t("unsloth/Qwen3.8-Flash-Next-GGUF", "mmproj-BF16.gguf", "Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", Role::Eyes)] },
    Offer { id: "hy4", file: "Hy4.1-flash-IQ2_M", kind: Kind::Hy4, title: "Hy4.1 Flash", quant: "IQ2_M", bits: 2, about: "Tencent's mixture of experts, four times as large as Qwen4 35B. Made and tested with 96 GB of RAM or more. New, and not tuned as far as the others yet.",
        take: &[t("Xylolabs/Hy4.1-flash-GGUF", "Hy4.1-flash-IQ2_M-*.gguf", "Hy4.1-flash-GGUF", Role::Model), t(HY4, "dfly-Hy4.1-flash-Q8_0.gguf", "Hy4.1-flash-GGUF", Role::Draft), t(HY4, "mmproj-Hy4.1-flash-Q8_0.gguf", "Hy4.1-flash-GGUF", Role::Eyes)] },
    Offer { id: "deepseek", file: "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS", kind: Kind::DeepSeek, title: "DeepSeek V4.1 Flash", quant: "GSQ-RCO-IQ2_XXS", bits: 2, about: "The largest one by far, and slower than the others. Made and tested with 96 GB of RAM and a fast SSD.",
        take: &[t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Model), t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "*-Engram-IQ4_NL.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Table),
            t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "dspark-*-MXFP4.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Draft), t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "mmproj-*-BF16.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Eyes)] },
];
const NEMO_DRAFT: Take = t("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "NemoChonk-MTP", Role::Draft);
const NEMO_EYES: Take = t("AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF", "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "NemoChonk-llama", Role::Eyes);
/// ISTA-DASLab's own table has 118 GiB; this one is the same in 4 bits.
const HY4_TABLE: Take = t("Xylolabs/Hy4.1-flash-GGUF", "engram/Hy4.1-flash-engram-IQ4_NL.gguf_file", "", Role::Table);
/// What a finetune takes from the model it was made from, if it came without: (draft model, picture reader, word table).
fn family(k: Kind) -> [Option<Take>; 3] {
    match k {
        Kind::NemoChonk => [Some(NEMO_DRAFT), Some(NEMO_EYES), None],
        Kind::Qwen4 => [Some(t(QWEN, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "", Role::Draft)), Some(QWEN_EYES), Some(t(QWEN, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", "", Role::Table))],
        Kind::Agnes => [None, Some(t(AGNES, "mmproj-Agnes-3.1-Flash-F16.gguf", "", Role::Eyes)), None],
        Kind::Muse => [Some(t(META, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "", Role::Draft)), Some(t(META, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "", Role::Eyes)), None],
        Kind::FlashNext => [Some(t(NEXT, "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "", Role::Draft)), Some(t(NEXT, "mmproj-BF16.gguf", "", Role::Eyes)), None],
        Kind::Gemma26 => [Some(t(G26, "mtp-gemma-4-26B-A4B-it.gguf", "", Role::Draft)), Some(t(G26, "mmproj-BF16.gguf", "", Role::Eyes)), None],
        Kind::Gemma31 => [Some(t(G31, "mtp-gemma-4-31B-it.gguf", "", Role::Draft)), Some(t(G31, "mmproj-BF16.gguf", "", Role::Eyes)), None],
        Kind::Hy4 => [Some(t(HY4, "dfly-Hy4.1-flash-Q8_0.gguf", "", Role::Draft)), Some(t(HY4, "mmproj-Hy4.1-flash-Q8_0.gguf", "", Role::Eyes)), Some(HY4_TABLE)],
        _ => [None, None, None],
    }
}
/// What to search for: the names under which the families are found. The number: how many numbers such a model has, in billions.
const FAMILIES: [(&str, &str, Kind, f64); 9] = [("qwen4", "Qwen4-35B-A3B", Kind::Qwen4, 56.4), ("agnes", "Agnes-3.1-Flash", Kind::Agnes, 63.2), ("nemochonk", "NemoChonk-Nano-95B", Kind::NemoChonk, 95.0), ("muse", "Muse-Glimmer-1.5-30B", Kind::Muse, 27.9),
    ("gemma-26b", "gemma-4-26B-A4B", Kind::Gemma26, 25.2), ("gemma-31b", "gemma-4-31B", Kind::Gemma31, 30.7), ("flash-next", "Qwen3.8-Flash-Next", Kind::FlashNext, 179.6), ("hy4", "Hy4.1-flash", Kind::Hy4, 219.0), ("deepseek", "DeepSeek-V4.1-Flash", Kind::DeepSeek, 500.0)];
/// The orders the page offers, as the site calls them.
const ORDERS: [&str; 4] = ["downloads", "likes", "lastModified", "createdAt"];
/// A project in the list of a search. `bits`: of the models in it, by the names of its files, each with how it would fit this PC.
#[derive(Debug, PartialEq)]
struct Project { id: String, of: &'static str, downloads: f64, likes: f64, changed: String, made: String, bits: Vec<(u32, Level)>, models: usize }

/// Whether a project found by other words is of a family, by what the site read from one of its files: the architecture and how many numbers
/// it has. Qwen4 35B-A3B and Flash-Next have the same architecture: what is as large as the whole other model, or as its word table, is not
/// of this one. The files themselves are looked at before a download.
fn belongs(of: &str, arch: &str, total: f64) -> bool {
    match of {
        "qwen4" => arch == "qwen4exp" && total < 60e9 && total != 51_200_245_760.0,
        "agnes" => arch == "qwen4exp" && (60e9..66e9).contains(&total),
        "flash-next" => arch == "qwen4exp" && !(33e9..40e9).contains(&total) && !(52e9..66e9).contains(&total) && total != 20_480_458_752.0,
        "nemochonk" => matches!(arch, "nemochonk" | "mistral5"),
        "muse" => arch == "muse-glimmer",
        "deepseek" => arch == "deepseek41",
        "hy4" => arch == "hy_v4_flash",
        "gemma-26b" => arch == "gemma4" && (24e9..27e9).contains(&total),
        "gemma-31b" => arch == "gemma4" && (29e9..33e9).contains(&total),
        _ => false,
    }
}

/// The model of our list that this is, if any: then all that belongs to it is known.
fn listed(repo: &str, key: &str) -> Option<&'static Offer> { OFFERS.iter().find(|o| o.take[0].repo == repo && key.rsplit('/').next() == Some(o.file)) }

/// Whether a path fits a pattern with at most one *.
fn fits(what: &str, path: &str) -> bool { match what.split_once('*') { None => what == path, Some((a, b)) => path.len() >= a.len() + b.len() && path.starts_with(a) && path.ends_with(b) && !path[a.len()..path.len() - b.len()].contains('/') } }

/// How well a model fits this PC. `card` and `ram` in GiB, 0 if not known.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Level { Good, Slow, No, Unknown }
/// By what was measured (docs/MODELS.md, docs/HARDWARE.md): `main` is the size of the model's own files with its word table, `draft` that of
/// its draft model, in bytes.
pub fn fit(kind: Kind, main: u64, draft: u64, card: f64, ram: f64) -> (Level, String) {
    use Level::*;
    let (main, draft) = (main as f64 / GIB, draft as f64 / GIB);
    if card <= 0.0 { return (Unknown, "No AMD graphics card was found in this PC.".into()); }
    match kind {
        Kind::Muse => {
            // the model lies on the card as a whole, except for its words. The 3-bit file ran with 16 GB, and without its draft model with 12
            let (with, without) = (main + draft + 2.4, main + 0.2);
            if with <= card { (Good, "Fits on your graphics card.".into()) }
            else if without <= card { (Slow, format!("Tight on your card with {card:.0} GB: switch its draft model off in the settings. It then writes much more slowly.")) }
            else { (No, format!("Too large for your card with {card:.0} GB: it needs about {:.0} GB.", without.ceil())) }
        }
        Kind::Gemma31 => {
            // on the card as a whole. Q4_K_S with its draft model and a chat of 22,528 tokens took 21 GiB; it was run with 24 GB only
            let (with, without) = (main + draft + 4.0, main + 3.0);
            if with <= card { (Good, "Fits on your graphics card.".into()) }
            else if without <= card { (Slow, format!("Tight on your card with {card:.0} GB: switch its draft model off in the settings. It then writes much more slowly. It was only tested with 24 GB.")) }
            else { (No, format!("Too large for your card with {card:.0} GB: it needs about {:.0} GB.", without.ceil())) }
        }
        _ if card < 7.5 => (No, format!("Your card has {card:.0} GB. Nobody has run it with less than 8 GB.")),
        Kind::NemoChonk | Kind::Qwen4 | Kind::Agnes | Kind::Gemma26 => {
            // with 32 GB of RAM the first two were run with a part on the SSD; Gemma with less RAM only as `--ram` imitates it
            if ram >= main + 5.0 { (Good, "Fits into the memory of your PC.".into()) }
            else if ram >= 29.0 { (Slow, format!("Larger than your RAM ({ram:.0} GB): a part of it stays on the drive, which has to be an SSD. It runs, but slower.")) }
            else { (No, format!("Your PC has {ram:.0} GB of RAM. It was never run with less than 32 GB.")) }
        }
        Kind::FlashNext | Kind::Hy4 | Kind::DeepSeek => {
            // Flash-Next was run with 104 GiB of files and 96 GB of RAM: its word table stays on the SSD, a part of the experts lies on the card.
            // With less RAM for it, the rarest experts stayed on the SSD too
            if ram >= 88.0 && card > 19.0 && kind != Kind::DeepSeek && main > ram + 12.0 { (Slow, format!("Larger than what fits into your RAM ({ram:.0} GB): a part of it stays on the drive, which has to be an SSD. It runs, but slower.")) }
            // DeepSeek's smallest file, 241 GiB, 103 of them its word table, holds two thirds of its experts in memory. Of a larger one most stay on the SSD
            else if ram >= 88.0 && card > 19.0 && kind == Kind::DeepSeek && main > 255.0 { (Slow, format!("Much larger than your RAM ({ram:.0} GB) and card together: a large part of it is read from the SSD for every word. It runs, but slowly.")) }
            else if ram >= 88.0 && card > 19.0 { (Good, "Your PC has the memory it was tested with.".into()) }
            else { (No, format!("It was only tested with 96 GB of RAM and a card with 24 GB. Your PC has {ram:.0} and {card:.0} GB.")) }
        }
        Kind::Other => (Unknown, String::new()),
    }
}

/// A file as the site lists it.
#[derive(Clone, Debug, PartialEq)]
struct Remote { path: String, bytes: u64, sha: String }
/// What is about to be downloaded, after the check. Kept until the page says yes.
#[derive(Clone)]
pub struct Plan { pub title: String, pub kind: Kind, pub items: Vec<Item>, roles: Vec<Role>, repo: String, pub first: PathBuf, verdict: Verdict, fit: (Level, String), folder: PathBuf }
#[derive(Default)]
pub struct Hub { lists: Mutex<HashMap<String, (Instant, Vec<Remote>)>>, judged: Mutex<HashMap<String, (Verdict, bool)>>, plans: Mutex<Vec<(u64, Plan)>>, count: Mutex<u64> }

/// "owner/name", from that or from an address that was pasted.
fn repo_name(s: &str) -> Option<String> {
    let s = s.trim();
    let s = ["https://huggingface.co/", "https://hf.co/", "huggingface.co/", "hf.co/"].iter().find_map(|h| s.strip_prefix(h)).unwrap_or(s);
    let mut p = s.split(['/', '?', '#']);
    let ok = |x: &str| !x.is_empty() && x.len() <= 96 && !x.starts_with(['.', '-']) && !x.contains("..") && x.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    let (a, b) = (p.next()?, p.next()?);
    (ok(a) && ok(b)).then(|| format!("{a}/{b}"))
}
/// Whether a path from the site may become a path here: plain names, no way out of the folder, nothing Windows reads as something else.
fn safe(path: &str) -> bool {
    !path.is_empty() && path.len() < 400 && path.split('/').all(|p| {
        let stem = p.split('.').next().unwrap_or("").to_ascii_uppercase();
        let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") || stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT"));
        !p.is_empty() && !p.starts_with(['.', ' ', '-']) && !p.ends_with(['.', ' ']) && !device && !p.chars().any(|c| c.is_control() || matches!(c, '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
    })
}
/// A folder in a folder, with the separators of this system.
fn under(folder: &Path, to: &str) -> PathBuf { let mut p = folder.to_path_buf(); p.extend(to.split('/').filter(|x| !x.is_empty())); p }
fn escaped(s: &str) -> String { s.bytes().map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/') { (b as char).to_string() } else { format!("%{b:02X}") }).collect() }
fn address(repo: &str, path: &str) -> String { format!("{}/{repo}/resolve/main/{}", site(), escaped(path)) }
/// The same file on the site that models come from now: downloads.json may be from before a mirror was named. None: not an address that we made.
pub fn again(url: &str) -> Option<String> {
    let (front, path) = url.split_once("/resolve/main/")?;
    let mut back = front.rsplitn(3, '/');
    let (name, owner, from) = (back.next()?, back.next()?, back.next()?);
    let repo = repo_name(&format!("{owner}/{name}"))?;
    let good = from.contains("://") && mirror(from).is_ok() && !path.is_empty() && !path.contains("..") && path.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_./%".contains(&b));
    good.then(|| format!("{}/{repo}/resolve/main/{path}", site()))
}

fn listing(text: &str) -> Result<Vec<Remote>, String> {
    let j = J::parse(text)?;
    Ok(j.arr().iter().filter(|f| f.get("type").and_then(J::str) == Some("file")).filter_map(|f| {
        let (path, big) = (f.get("path")?.str()?.to_string(), f.get("lfs"));
        let sha = big.and_then(|l| l.get("oid")).and_then(J::str).unwrap_or("").to_ascii_lowercase();
        let sha = if sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) { sha } else { String::new() };
        safe(&path).then_some(Remote { bytes: big.and_then(|l| l.get("size")).or(f.get("size"))?.num()? as u64, path, sha })
    }).collect())
}

impl Hub {
    /// Forgets what another site has said.
    pub fn forget(&self) { self.lists.lock().unwrap().clear(); self.judged.lock().unwrap().clear(); self.plans.lock().unwrap().clear(); }
    fn list(&self, repo: &str) -> Result<Vec<Remote>, String> {
        if let Some((t, l)) = self.lists.lock().unwrap().get(repo) { if t.elapsed() < Duration::from_secs(600) { return Ok(l.clone()); } }
        let l = listing(&fetch::text(&format!("{}/api/models/{repo}/tree/main?recursive=true", site()))?)?;
        self.lists.lock().unwrap().insert(repo.into(), (Instant::now(), l.clone()));
        Ok(l)
    }
    /// The files that a Take means, each with its place in the folder `to`.
    fn take(&self, k: &Take, to: &Path) -> Result<Vec<(Item, Role)>, String> {
        let mut v: Vec<(Item, Role)> = self.list(k.repo)?.into_iter().filter(|r| fits(k.what, &r.path)).map(|r| (Item { url: address(k.repo, &r.path), to: to.join(r.path.rsplit('/').next().unwrap()), bytes: r.bytes, sha: r.sha }, k.role)).collect();
        v.sort_by(|a, b| a.0.to.cmp(&b.0.to));
        if v.is_empty() { Err(format!("{} is no longer in {} on Hugging Face.", k.what, k.repo)) } else { Ok(v) }
    }

    /// Projects with files of a family, most downloaded first: those with its name, then finetunes with a name of their own.
    pub fn search(&self, b: &J, card: f64, ram: f64) -> Result<String, String> {
        let of = b.get("family").and_then(J::str).unwrap_or("");
        let order = b.get("order").and_then(J::str).and_then(|o| ORDERS.iter().find(|x| **x == o)).unwrap_or(&ORDERS[0]);
        let words: String = b.get("text").and_then(J::str).unwrap_or("").chars().filter(|c| !c.is_control()).take(100).collect();
        let words = words.trim();
        if let Some(r) = repo_name(words).filter(|_| words.contains('/')) { return Ok(format!("{{\"projects\":[{{\"id\":{},\"downloads\":null}}]}}", q(&r))); }
        let wanted: Vec<_> = FAMILIES.iter().filter(|f| of.is_empty() || f.0 == of).collect();
        if wanted.is_empty() { return Err("There is no such family.".into()); }
        let ask = |what: &str, more: &str| J::parse(&fetch::text(&format!("{}/api/models?filter=gguf&sort={order}&direction=-1&limit=100&search={}&expand%5B%5D=downloads&expand%5B%5D=likes&expand%5B%5D=lastModified&expand%5B%5D=createdAt&expand%5B%5D=siblings{more}", site(), escaped(what.trim())))?);
        let (named, others) = std::thread::scope(|s| {
            let others = (!words.is_empty()).then(|| s.spawn(|| ask(words, "&expand%5B%5D=gguf")));
            let named: Vec<_> = wanted.iter().map(|f| (f.0, s.spawn(|| ask(&format!("{} {words}", f.1), "")))).collect();
            (named.into_iter().map(|(of, t)| Ok((of, t.join().unwrap_or(Err("the search broke off".into()))?))).collect::<Result<Vec<_>, String>>(), others.and_then(|o| o.join().ok()).and_then(Result::ok))
        });
        let mut list: Vec<Project> = vec![];
        for (of, j) in named?.iter() { for m in j.arr() { add(&mut list, of, m, card, ram); } }
        for m in others.iter().flat_map(|j| j.arr()) {
            let g = m.get("gguf");
            let (arch, total) = (g.and_then(|g| g.get("architecture")).and_then(J::str).unwrap_or(""), g.and_then(|g| g.get("total")).and_then(J::num).unwrap_or(0.0));
            if let Some(f) = wanted.iter().find(|f| belongs(f.0, arch, total)) { add(&mut list, f.0, m, card, ram); }
        }
        match *order {
            "likes" => list.sort_by(|a, b| b.likes.total_cmp(&a.likes)),
            "lastModified" => list.sort_by(|a, b| b.changed.cmp(&a.changed)),
            "createdAt" => list.sort_by(|a, b| b.made.cmp(&a.made)),
            _ => list.sort_by(|a, b| b.downloads.total_cmp(&a.downloads)),
        }
        Ok(format!("{{\"projects\":[{}]}}", list.iter().map(Project::json).collect::<Vec<_>>().join(",")))
    }
    /// The models in a project: every quantization with its size.
    pub fn project(&self, b: &J, card: f64, ram: f64) -> Result<String, String> {
        let repo = repo_name(b.get("project").and_then(J::str).unwrap_or("")).ok_or("This is not the name of a project.")?;
        // the family that the search found it for, or else the one its name speaks of; a word table in another file is not counted here
        let of = b.get("family").and_then(J::str).unwrap_or("");
        let kind = FAMILIES.iter().find(|f| f.0 == of).or(FAMILIES.iter().find(|f| repo.to_lowercase().contains(&f.1.to_lowercase()))).map_or(Kind::Other, |f| f.2);
        let list: Vec<String> = groups(&self.list(&repo)?).into_iter().map(|(key, files)| {
            let name = key.rsplit('/').next().unwrap();
            let ((_, quant, bits), bytes) = (models::quant(name), files.iter().map(|f| f.bytes).sum::<u64>());
            let (level, say) = fit(kind, bytes, 0, card, ram);
            format!("{{\"key\":{},\"name\":{},\"quant\":{},\"bits\":{},\"bytes\":{bytes},\"fit\":\"{}\",\"say\":{}}}", q(&key), q(name), q(&quant), bits.map_or("null".into(), |b| b.to_string()), word(level), q(&say))
        }).collect();
        Ok(format!("{{\"project\":{},\"models\":[{}]}}", q(&repo), list.join(",")))
    }

    /// The models of our list. Nothing is asked for on the internet, so the sizes are those of the files on the day they were tested.
    pub fn offers(card: f64, ram: f64) -> String {
        const SIZES: [(&str, u64, u64, u64); 16] = [("qwen4-4bit", 36_239_364_384, 0, 37_142_186_528), ("qwen4-3bit", 30_881_001_760, 0, 31_783_823_904), ("qwen4", 62_290_657_568, 2_006_805_984, 65_200_285_696), ("qwen4-unbound", 35_505_197_504, 0, 36_408_019_424),
            ("nemochonk", 53_382_543_904, 3_530_492_736, 60_288_515_360), ("muse-3bit", 12_627_774_976, 1_883_980_192, 16_176_048_928), ("muse-int4", 15_686_273_440, 1_883_980_192, 19_234_547_392), ("muse", 20_137_128_224, 1_573_620_736, 25_563_535_680),
            ("flash-next", 111_334_654_778, 2_786_568_256, 115_028_765_978), ("deepseek", 249_400_979_751, 8_506_280_032, 258_879_467_879), ("hy4", 91_901_371_424, 910_535_456, 93_596_430_720),
            ("gemma-26b-qat", 14_249_047_104, 251_939_328, 15_695_814_688), ("gemma-26b", 16_947_541_728, 461_766_816, 18_604_136_800), ("gemma-26b-8bit", 27_636_232_928, 461_766_816, 29_292_828_000), ("gemma-31b-qat", 17_287_670_048, 279_955_968, 18_768_352_512), ("gemma-31b", 17_399_835_584, 514_687_104, 19_115_249_184)];
        let list: Vec<String> = OFFERS.iter().map(|o| {
            let (_, main, draft, all) = SIZES.iter().find(|s| s.0 == o.id).unwrap();
            let (level, say) = fit(o.kind, *main, *draft, card, ram);
            format!("{{\"id\":{},\"file\":{},\"title\":{},\"quant\":{},\"bits\":{},\"bytes\":{all},\"about\":{},\"fit\":\"{}\",\"say\":{},\"project\":{}}}", q(o.id), q(o.file), q(o.title), q(o.quant), o.bits, q(o.about), word(level), q(&say), q(o.take[0].repo))
        }).collect();
        format!("[{}]", list.join(","))
    }

    /// Finds out what belongs to a model, and whether it can run here. Answers with the plan for the page.
    pub fn plan(&self, b: &J, folder: &Path, card: f64, ram: f64) -> Result<String, String> {
        let p = match b.get("offer").and_then(J::str) {
            Some(id) => self.plan_offer(OFFERS.iter().find(|o| o.id == id).ok_or("There is no such model in the list.")?, folder, card, ram)?,
            None => {
                let repo = repo_name(b.get("project").and_then(J::str).unwrap_or("")).ok_or("This is not the name of a project.")?;
                let key = b.get("key").and_then(J::str).unwrap_or("");
                match listed(&repo, key) { Some(o) => self.plan_offer(o, folder, card, ram)?, None => self.plan_other(&repo, key, folder, card, ram)? }
            }
        };
        let n = { let mut c = self.count.lock().unwrap(); *c += 1; *c };
        let text = p.json(n);
        let mut all = self.plans.lock().unwrap();
        if all.len() > 20 { all.remove(0); }
        all.push((n, p));
        Ok(text)
    }
    pub fn planned(&self, b: &J) -> Result<Plan, String> {
        let n = b.get("plan").and_then(J::num).unwrap_or(0.0) as u64;
        self.plans.lock().unwrap().iter().find(|p| p.0 == n).map(|p| p.1.clone()).ok_or_else(|| "This list of files is too old. Choose the model again.".into())
    }

    fn plan_offer(&self, o: &Offer, folder: &Path, card: f64, ram: f64) -> Result<Plan, String> {
        let mut all = vec![];
        for k in o.take {
            let to = under(folder, k.to);
            let new = self.take(k, &to)?;
            // a helper that is here already, under another name, need not come again
            if matches!(k.role, Role::Draft | Role::Eyes) && !new.iter().any(|f| to.join(f.0.to.file_name().unwrap()).exists()) && here(&under(folder, o.take[0].to), o.kind, k.role) { continue; }
            all.extend(new);
        }
        let sum = |r: &[Role]| all.iter().filter(|x| r.contains(&x.1)).map(|x| x.0.bytes).sum::<u64>();
        let fit = fit(o.kind, sum(&[Role::Model, Role::Table]), sum(&[Role::Draft]), card, ram);
        let first = all[0].0.to.clone();
        let (items, roles) = all.into_iter().unzip();
        Ok(Plan { title: format!("{}, {}", o.title, o.quant), kind: o.kind, items, roles, repo: o.take[0].repo.into(), first, verdict: Verdict { kind: o.kind, ok: true, why: String::new(), detail: String::new() }, fit, folder: folder.into() })
    }

    /// Any other file of a project: its header says what it is.
    fn plan_other(&self, repo: &str, key: &str, folder: &Path, card: f64, ram: f64) -> Result<Plan, String> {
        let list = self.list(repo)?;
        let (_, files) = groups(&list).into_iter().find(|g| g.0 == key).ok_or("This model is no longer in the project.")?;
        let (_, _, of) = models::part(files[0].path.rsplit('/').next().unwrap());
        let name = repo.split('/').nth(1).unwrap();
        let inner = files[0].path.rsplit_once('/').map_or("", |p| p.0);
        let dir = under(&folder.join(name), inner);
        let item = |r: &Remote, to: &Path| Item { url: address(repo, &r.path), to: to.join(r.path.rsplit('/').next().unwrap()), bytes: r.bytes, sha: r.sha.clone() };
        let mut all: Vec<(Item, Role)> = files.iter().map(|r| (item(r, &dir), Role::Model)).collect();
        let first = all[0].0.to.clone();
        let own = |f: &dyn Fn(&str) -> bool| list.iter().filter(|r| f(r.path.rsplit('/').next().unwrap())).collect::<Vec<_>>();

        // its header, and with it a word table if one has to come from another file
        let mut heads: Vec<Item> = all.iter().map(|x| x.0.clone()).collect();
        let (mut verdict, mut draft_inside) = self.judge(&heads)?;
        if !verdict.ok && verdict.detail == "per_layer_token_embd.weight" {
            let mut of_it = own(&|n| { let l = n.to_lowercase(); gguf::is_table_name(n) && (l.contains("iq4_nl") || l.contains("q8_0")) && (l.ends_with(".gguf") || l.ends_with(".gguf_file")) });
            of_it.sort_by_key(|r| !r.path.to_lowercase().contains("iq4_nl")); // half the size
            let table = match (of_it.first(), &family(verdict.kind)[2]) { (Some(r), _) => Some((item(r, &dir), Role::Table)), (None, Some(k)) => self.take(k, &dir)?.pop(), _ => None };
            if let Some(t) = table {
                heads.push(t.0.clone());
                (verdict, draft_inside) = self.judge(&heads)?;
                if verdict.ok { all.push(t); }
            }
        }
        // some projects have the word table once for all their files, so that every one of them is "part 1 of 2" and still whole
        if !verdict.ok && files.len() < of && (verdict.why.contains("missing") || verdict.why.contains("only a part")) {
            verdict.detail = format!("{} {}", verdict.why, verdict.detail).trim().into();
            verdict.why = format!("This project has only {} of the {of} parts of this model, and it cannot run without the others.", files.len());
        }
        let main: u64 = all.iter().map(|x| x.0.bytes).sum();
        let (mut draft, mut eyes) = (None, None);
        if verdict.ok {
            let [d, e, _] = family(verdict.kind);
            if !draft_inside && !here(&dir, verdict.kind, Role::Draft) { if let Some(k) = d { draft = self.take(&k, &if k.to.is_empty() { dir.clone() } else { under(folder, k.to) })?.pop(); } }
            if !here(&dir, verdict.kind, Role::Eyes) {
                // the project's own, in 16 bits if there is one
                let mut o = own(&|n| n.contains("mmproj") && n.ends_with(".gguf"));
                o.sort_by_key(|r| { let n = r.path.to_uppercase(); if n.contains("BF16") { 0 } else if n.contains("F16") { 1 } else if n.contains("F32") { 3 } else { 2 } });
                eyes = match (o.first(), e) {
                    // the loader looks for names that begin or end like this
                    (Some(r), _) if verdict.kind != Kind::NemoChonk && { let n = r.path.rsplit('/').next().unwrap(); n.starts_with("mmproj-") || n.ends_with("-mmproj.gguf") } => Some((item(r, &folder.join(name)), Role::Eyes)),
                    (_, Some(k)) => self.take(&k, &if k.to.is_empty() { dir.clone() } else { under(folder, k.to) })?.pop(),
                    _ => None,
                };
            }
        }
        let fit = fit(verdict.kind, main, draft.as_ref().map_or(0, |d: &(Item, Role)| d.0.bytes), card, ram);
        all.extend(draft.into_iter().chain(eyes));
        let (items, roles) = all.into_iter().unzip();
        let (title, quant, _) = models::quant(models::part(first.file_name().unwrap().to_string_lossy().as_ref()).0);
        Ok(Plan { title: if quant.is_empty() { title } else { format!("{title}, {quant}") }, kind: verdict.kind, items, roles, repo: repo.into(), first, verdict, fit, folder: folder.into() })
    }

    /// Reads the beginnings of these files, as much as their headers take, and has the models' loaders look at them. The bool: whether the
    /// draft model is part of the file.
    fn judge(&self, files: &[Item]) -> Result<(Verdict, bool), String> {
        let key: String = files.iter().map(|f| format!("{} {}\n", f.url, f.sha)).collect();
        if let Some(v) = self.judged.lock().unwrap().get(&key) { return Ok(v.clone()); }
        let dir = std::env::temp_dir().join(format!("pyroclast-look-{}-{}", std::process::id(), { let mut c = self.count.lock().unwrap(); *c += 1; *c })).join("models").join("one");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let r = (|| -> Result<(Verdict, bool), String> {
            let here: Vec<(PathBuf, u64)> = files.iter().map(|f| (dir.join(f.to.file_name().unwrap()), f.bytes)).collect();
            let got: Vec<Result<(), String>> = std::thread::scope(|s| {
                let all: Vec<_> = files.iter().zip(&here).enumerate().map(|(i, (f, (p, _)))| s.spawn(move || {
                    // the words of the tokenizer are in the first file and take most of the space
                    let mut n = if i == 0 { 16u64 << 20 } else { 1 << 20 };
                    loop {
                        std::fs::write(p, fetch::beginning(&f.url, n)?).map_err(|e| format!("{}: {e}", p.display()))?;
                        match Gguf::beginnings(vec![(p.clone(), f.bytes)]) {
                            Err(e) if e.contains("the file ends in it") && n < 256 << 20 && n < f.bytes => n *= 4,
                            _ => return Ok(()), // whatever else is wrong, the check below says it
                        }
                    }
                })).collect();
                all.into_iter().map(|t| t.join().unwrap_or(Err("the check of the file broke off".into()))).collect()
            });
            got.into_iter().collect::<Result<Vec<_>, _>>()?;
            // a word table of its own takes the place of the model's, as `load` in main.rs does it
            let (tables, parts): (Vec<_>, Vec<_>) = here.into_iter().partition(|p| gguf::is_table_name(&p.0.file_name().unwrap().to_string_lossy()));
            let g = Gguf::beginnings([parts, tables].concat()).map_err(|e| format!("The file cannot be read as a GGUF model: {}", e.replace(&*dir.to_string_lossy(), "").trim_start_matches(['\\', '/'])))?;
            let inside = [crate::nemochonk::model::BLOCKS, crate::qwen4::model::BLOCKS, crate::flash::model::BLOCKS].iter().any(|b| g.tensors.contains_key(&format!("blk.{b}.nextn.eh_proj.weight")));
            Ok((models::judge(g), inside))
        })();
        let _ = std::fs::remove_dir_all(dir.ancestors().nth(2).unwrap());
        let r = r?;
        self.judged.lock().unwrap().insert(key, r.clone());
        Ok(r)
    }
}
/// Puts a project from an answer of the site into the list, unless it is there or has no model in it.
fn add(list: &mut Vec<Project>, of: &str, m: &J, card: f64, ram: f64) {
    let Some(id) = m.get("id").and_then(J::str).and_then(repo_name) else { return };
    let Some(f) = FAMILIES.iter().find(|f| f.0 == of) else { return };
    if list.iter().any(|p| p.id == id) { return; }
    let (num, day) = (|k: &str| m.get(k).and_then(J::num).unwrap_or(0.0), |k: &str| m.get(k).and_then(J::str).unwrap_or("").chars().filter(|c| c.is_ascii_graphic()).take(24).collect::<String>());
    let files: Option<Vec<Remote>> = m.get("siblings").map(|s| s.arr().iter().filter_map(|x| x.get("rfilename")?.str()).map(|p| Remote { path: p.into(), bytes: 0, sha: String::new() }).collect());
    let inside = files.as_ref().map(|f| groups(f));
    if inside.as_ref().is_some_and(|g| g.is_empty()) { return; }
    let mut bits: Vec<u32> = inside.iter().flatten().filter_map(|g| models::quant(g.0.rsplit('/').next().unwrap()).2).collect();
    bits.sort();
    bits.dedup();
    // the sizes are not in the answer. This is less than what the files have, so that only what is much too large counts as too large
    let bits = bits.into_iter().map(|b| (b, fit(f.2, (f.3 * 1e9 * b as f64 / 8.0) as u64, 0, card, ram).0)).collect();
    list.push(Project { id, of: f.0, downloads: num("downloads"), likes: num("likes"), changed: day("lastModified"), made: day("createdAt"), bits, models: inside.map_or(0, |g| g.len()) });
}
impl Project {
    fn json(&self) -> String {
        let bits: Vec<String> = self.bits.iter().map(|(b, l)| format!("[{b},\"{}\"]", word(*l))).collect();
        format!("{{\"id\":{},\"family\":\"{}\",\"downloads\":{:.0},\"likes\":{:.0},\"changed\":{},\"made\":{},\"bits\":[{}],\"models\":{}}}", q(&self.id), self.of, self.downloads, self.likes, q(&self.changed), q(&self.made), bits.join(","), self.models)
    }
}
pub fn word(l: Level) -> &'static str { match l { Level::Good => "good", Level::Slow => "slow", Level::No => "no", Level::Unknown => "" } }
/// Whether a helper for the model in `dir` is on this PC already, where the loader finds it by itself: beside it or beside another model.
fn here(dir: &Path, kind: Kind, role: Role) -> bool {
    let wide = match kind { Kind::NemoChonk => crate::nemochonk::model::H, Kind::Qwen4 | Kind::Agnes => crate::qwen4::model::H, Kind::Muse => crate::muse::model::H, Kind::FlashNext => crate::flash::model::H, Kind::Hy4 => crate::hy4::model::H, Kind::Gemma26 => crate::gemma::moe::model::H, Kind::Gemma31 => crate::gemma::dense::model::H, _ => return false } as i64;
    let up = dir.parent().unwrap_or(dir);
    let is = |n: &str| if role == Role::Eyes { (n.starts_with("mmproj-") || n.ends_with("-mmproj.gguf")) && n.ends_with(".gguf") } else { gguf::is_draft(n) };
    let good = |g: &Gguf| if role == Role::Eyes { crate::picture::Kind::of(g) == Some(reader(kind)) && g.int("clip.vision.projection_dim").is_none_or(|n| n == wide) } else { draft_of(kind, g) };
    [dir, up].iter().any(|d| std::fs::read_dir(d).into_iter().flatten().flatten().any(|e| is(&e.file_name().to_string_lossy()) && Gguf::open(&e.path()).is_ok_and(|g| good(&g)))) || gguf::draft_near(dir, |n| is(n), |g, _| good(g)).is_some()
}
fn reader(k: Kind) -> crate::picture::Kind { match k { Kind::NemoChonk => crate::picture::Kind::Nemo, Kind::Muse => crate::picture::Kind::Muse, Kind::DeepSeek => crate::picture::Kind::Deep, Kind::Hy4 => crate::picture::Kind::Hy, Kind::Gemma26 | Kind::Gemma31 => crate::picture::Kind::Gemma, _ => crate::picture::Kind::Qwen } }
/// Whether a file is a draft model for this family.
fn draft_of(k: Kind, g: &Gguf) -> bool {
    let head = |b: usize, h: usize| g.tensors.get(&format!("blk.{b}.nextn.eh_proj.weight")).is_some_and(|t| t.dims == [2 * h, h]);
    match k {
        Kind::NemoChonk => head(crate::nemochonk::model::BLOCKS, crate::nemochonk::model::H),
        Kind::Qwen4 => head(crate::qwen4::model::BLOCKS, crate::qwen4::model::H),
        Kind::Agnes => head(crate::agnes::model::BLOCKS, crate::agnes::model::H),
        Kind::FlashNext => head(crate::flash::model::BLOCKS, crate::flash::model::H),
        Kind::Muse => crate::muse::draft::Draft::fits(g),
        Kind::Hy4 => crate::hy4::draft::Dfly::fits(g),
        Kind::Gemma26 => crate::gemma::draft::Draft::fits(g, crate::gemma::moe::model::H),
        Kind::Gemma31 => crate::gemma::draft::Draft::fits(g, crate::gemma::dense::model::H),
        _ => false,
    }
}

/// The models among the files of a project: the parts of each together, without its helpers. The key is the path without the number of the part.
fn groups(list: &[Remote]) -> Vec<(String, Vec<Remote>)> {
    let mut all: std::collections::BTreeMap<String, Vec<Remote>> = Default::default();
    for r in list {
        let (dir, n) = r.path.rsplit_once('/').unwrap_or(("", &r.path));
        if !n.to_lowercase().ends_with(".gguf") || gguf::is_companion(n) || gguf::is_table_name(n) || n.to_lowercase().contains("imatrix") { continue; }
        let name = models::part(n).0;
        all.entry(if dir.is_empty() { name.into() } else { format!("{dir}/{name}") }).or_default().push(r.clone());
    }
    let mut v: Vec<_> = all.into_iter().collect();
    for g in &mut v { g.1.sort_by(|a, b| a.path.cmp(&b.path)); }
    v.sort_by_key(|g| g.1.iter().map(|f| f.bytes).sum::<u64>());
    v
}

impl Plan {
    pub fn repo(&self) -> &str { &self.repo }
    /// Bytes that still have to come.
    pub fn missing(&self) -> u64 { self.items.iter().map(|i| i.bytes - fetch::done(i).min(i.bytes)).sum() }
    fn json(&self, n: u64) -> String {
        let files: Vec<String> = self.items.iter().zip(&self.roles).map(|(i, r)| format!("{{\"name\":{},\"what\":{},\"bytes\":{},\"there\":{}}}", q(&i.to.file_name().unwrap().to_string_lossy()), q(r.name()), i.bytes, fetch::complete(i))).collect();
        format!("{{\"plan\":{n},\"title\":{},\"family\":{},\"project\":{},\"ok\":{},\"why\":{},\"detail\":{},\"fit\":\"{}\",\"say\":{},\"files\":[{}],\"bytes\":{},\"missing\":{},\"room\":{},\"folder\":{}}}",
            q(&self.title), q(self.kind.name()), q(&self.repo), self.verdict.ok, q(&self.verdict.why), q(&self.verdict.detail), word(self.fit.0), q(&self.fit.1), files.join(","), self.items.iter().map(|i| i.bytes).sum::<u64>(), self.missing(),
            room(&self.folder).map_or("null".into(), |r| r.to_string()), q(&self.folder.to_string_lossy()))
    }
    pub fn may(&self) -> Result<(), String> {
        if !self.verdict.ok { return Err(self.verdict.why.clone()); }
        match room(&self.folder) { Some(r) if r < self.missing() + (2 << 30) => Err(format!("There is not enough room on the drive: it takes {:.1} GiB, and {:.1} GiB are free.", self.missing() as f64 / GIB, r as f64 / GIB)), _ => Ok(()) }
    }
}
/// Bytes free where this folder is or will be.
pub fn room(d: &Path) -> Option<u64> { d.ancestors().find(|d| d.is_dir()).and_then(super::pc::room).map(|r| r.0) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn a_mirror_is_named_by_its_address() {
        for (typed, at) in [("", ""), ("  ", ""), ("https://huggingface.co/", ""), ("huggingface.co", ""), ("hf-mirror.com", "https://hf-mirror.com"), (" https://HF-Mirror.com/ ", "https://hf-mirror.com"),
            ("https://files.example:8443/hf/", "https://files.example:8443/hf"), ("http://127.0.0.1:9000", "http://127.0.0.1:9000"), ("http://localhost:9000/", "http://localhost:9000")] { assert_eq!(mirror(typed).as_deref(), Ok(at), "{typed}"); }
        for typed in ["http://mirror.example", "http://127.0.0.1.evil.example", "ftp://mirror.example", "https://", "https://user:pass@mirror.example", "https://a@b", "https://x.example/?a=b", "https://x.example/../y", "https://x.example:0", "https://x.example:port", "https://x y"] { assert!(mirror(typed).is_err(), "{typed}"); }
    }
    /// Which files of a family on the site would run, and why the others do not, from their first 16 MB. One file of every format that a project
    /// has and no project before it had, and at least two of each; with PYROCLAST_NAMES=A,B only those with A or B in their names:
    /// PYROCLAST_FAMILY=hy4 cargo test --release which_files_run -- --ignored --nocapture
    #[test] #[ignore] fn which_files_run() {
        let Ok(of) = std::env::var("PYROCLAST_FAMILY") else { println!("PYROCLAST_FAMILY is not set: nothing checked"); return };
        let hub = Hub::default();
        let found = J::parse(&hub.search(&J::parse(&format!("{{\"family\":{}}}", q(&of))).unwrap(), 24.0, 96.0).unwrap()).unwrap();
        let only: Vec<String> = std::env::var("PYROCLAST_NAMES").map_or(vec![], |v| v.split(',').map(str::to_string).collect());
        let (mut seen, mut jobs) = (std::collections::HashSet::new(), vec![]);
        for m in found.get("projects").unwrap().arr() {
            let repo = m.get("id").and_then(J::str).unwrap().to_string();
            let Ok(list) = hub.list(&repo) else { println!("  {repo}: no list of its files"); continue };
            let mut n = 0;
            for (key, _) in groups(&list) { if !only.is_empty() && !only.iter().any(|x| repo.contains(x) || key.contains(x)) { continue; } let new = seen.insert(models::quant(key.rsplit('/').next().unwrap()).1); if new || n < 2 { n += 1; jobs.push((repo.clone(), key)); } }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| for _ in 0..8 { s.spawn(|| while let Some((repo, key)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            match hub.plan_other(repo, key, Path::new("nowhere"), 24.0, 96.0) {
                Ok(p) => println!("{} {repo} {key}: {} {} {:?}", if p.verdict.ok { "RUNS" } else { "NO  " }, p.verdict.why, p.verdict.detail, p.roles.iter().filter(|r| !matches!(r, Role::Model)).collect::<Vec<_>>()),
                Err(e) => println!("FAIL {repo} {key}: {e}"),
            }
        }); });
    }
    #[test] fn names_of_projects() {
        for s in ["unsloth/Qwen4-35B-A3B-GGUF", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF", " hf.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main?x=1#y "] { assert_eq!(repo_name(s).as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"), "{s}"); }
        for s in ["", "a", "a/", "/b", "../b", "a/..", "a b/c", "-x/y", "a/b\"c", "https://evil.example/a/b/c d", "a/b%2e"] { assert_eq!(repo_name(s), None, "{s}"); }
        assert_eq!(address("a/b", "x y/ä#.gguf"), format!("{}/a/b/resolve/main/x%20y/%C3%A4%23.gguf", site()));
        // what was begun on one site goes on from the one that counts now, and from no other
        let c = address("a/b", "x y/c.gguf");
        for from in [USUAL, "https://mirror.example", "https://mirror.example/hf", "http://127.0.0.1:9000"] { assert_eq!(again(&c.replace(&site(), from)).as_ref(), Some(&c), "{from}"); }
        for bad in ["https://evil.example/a/resolve/main/c", "http://evil.example/a/b/resolve/main/c", "https://x.example/a/b/resolve/main/../c", "https://x.example/a/b/resolve/main/{c,d}", "https://x.example/a/b/blob/main/c", "file:///a/b/resolve/main/c"] { assert_eq!(again(bad), None, "{bad}"); }
    }
    #[test] fn families_of_projects() {
        // as the site describes Agent-Venus-35BA3B, -125BA6B, the latter without and with nothing but its word table
        for (total, small, large) in [(56_376_690_560.0, true, false), (179_551_050_368.0, false, true), (125_743_653_760.0, false, true), (51_200_245_760.0, false, true)] {
            assert_eq!((belongs("qwen4", "qwen4exp", total), belongs("flash-next", "qwen4exp", total)), (small, large), "{total}");
        }
        // Agnes 3.1 Flash has the same architecture too
        for (of, want) in [("agnes", true), ("qwen4", false), ("flash-next", false)] { assert_eq!(belongs(of, "qwen4exp", 63_175_741_952.0), want, "{of}"); }
        assert!(belongs("muse", "muse-glimmer", 27_854_794_240.0) && belongs("nemochonk", "mistral5", 0.0) && belongs("deepseek", "deepseek41", 0.0));
        // Gemma 4 comes in more sizes than the two
        for (total, small, large) in [(25_233_142_046.0, true, false), (30_697_345_596.0, false, true), (7_518_069_290.0, false, false)] { assert_eq!((belongs("gemma-26b", "gemma4", total), belongs("gemma-31b", "gemma4", total)), (small, large), "{total}"); }
        assert!(!belongs("qwen4", "qwen35moe", 35e9) && !belongs("muse", "", 0.0) && !belongs("", "qwen4exp", 0.0));
    }
    #[test] fn only_plain_paths() {
        for p in ["a.gguf", "UD-Q4_K_XL/a-00001-of-00002.gguf", "engram/x.gguf_file"] { assert!(safe(p), "{p}"); }
        for p in ["", "/a", "../a", "a/../b", "a//b", "C:/a", "a\\b", ".ssh/a", "a/.b", "-rf", "nul.gguf", "a/COM1.gguf", "a./b", "a /b", "a\nb", "a:b", "a*b"] { assert!(!safe(p), "{p}"); }
    }
    #[test] fn patterns() {
        assert!(fits("a/*.gguf", "a/b.gguf") && fits("x-*-y", "x-1-y") && fits("a", "a"));
        assert!(!fits("a/*.gguf", "a/b/c.gguf") && !fits("a/*.gguf", "b/b.gguf") && !fits("ab*ba", "aba") && !fits("a", "ab"));
    }
    #[test] fn reads_lists() {
        let sha = "a".repeat(64);
        let l = listing(&format!(r#"[{{"type":"directory","path":"d","size":0}},{{"type":"file","path":"d/M-Q4_K-00002-of-00002.gguf","size":5,"lfs":{{"oid":"{sha}","size":7}}}},{{"type":"file","path":"d/M-Q4_K-00001-of-00002.gguf","size":9}},
            {{"type":"file","path":"../x.gguf","size":1}},{{"type":"file","path":"mmproj-M.gguf","size":1}},{{"type":"file","path":"M-Q2_K.gguf","size":3,"lfs":{{"oid":"--config x","size":3}}}}]"#)).unwrap();
        assert_eq!(l.len(), 4);
        assert_eq!((l[0].bytes, l[0].sha.as_str(), l[3].sha.as_str()), (7, sha.as_str(), ""));
        let g = groups(&l);
        assert_eq!(g.iter().map(|g| (g.0.as_str(), g.1.len())).collect::<Vec<_>>(), [("M-Q2_K", 1), ("d/M-Q4_K", 2)]);
        assert!(g[1].1[0].path.contains("00001"));
    }
    #[test] fn projects_of_a_search() {
        let j = J::parse(r#"[{"id":"a/M-GGUF","downloads":7,"likes":2,"lastModified":"2026-12-20T10:00:00.000Z","createdAt":"2026-12-01T10:00:00.000Z","siblings":[{"rfilename":"README.md"},{"rfilename":"M-Q4_K_M.gguf"},{"rfilename":"M-Q8_0.gguf"},{"rfilename":"M-Q4_0.gguf"},{"rfilename":"mmproj-M.gguf"}]},
            {"id":"a/M-GGUF"},{"id":"../evil","siblings":[]},{"id":"b/only-eyes","siblings":[{"rfilename":"mmproj-M.gguf"}]},{"id":"c/unknown"}]"#).unwrap();
        let mut l = vec![];
        for m in j.arr() { add(&mut l, "muse", m, 16.0, 32.0); }
        assert_eq!(l.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), ["a/M-GGUF", "c/unknown"]);
        // 8 bits are too much for a card with 16 GB
        assert_eq!((l[0].bits.as_slice(), l[0].models, l[0].downloads), (&[(4, Level::Good), (8, Level::No)][..], 3, 7.0));
        assert!(l[1].bits.is_empty() && J::parse(&l[0].json()).is_ok());
    }
    #[test] fn word_tables_are_no_models() {
        let l: Vec<Remote> = ["M-IQ3_S-00001-of-00002.gguf", "ngram/M-ngram-Q8_0.gguf", "engram/M-engram-IQ4_NL.gguf", "hotswap/M-ngram-Q8_0-00002-of-00002.gguf"].iter().map(|p| Remote { path: p.to_string(), bytes: 1, sha: String::new() }).collect();
        assert_eq!(groups(&l).iter().map(|g| g.0.as_str()).collect::<Vec<_>>(), ["M-IQ3_S"]);
    }
    #[test] fn offers_are_the_known_models() {
        for o in &OFFERS {
            assert_eq!(o.take[0].role, Role::Model);
            for k in o.take { assert!(repo_name(k.repo).is_some() && safe(&k.what.replace('*', "x")) && safe(k.to) && k.what.matches('*').count() < 2, "{}", o.id); }
        }
        assert_eq!(listed(QWEN, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL").map(|o| o.id), Some("qwen4-4bit"));
        assert!(listed(QWEN, "Qwen4-35B-A3B-Q4_K_M").is_none() && listed("a/b", "Qwen4-35B-A3B-UD-Q4_K_XL").is_none());
        let j = J::parse(&Hub::offers(24.0, 96.0)).unwrap();
        assert!(j.arr().len() == OFFERS.len() && j.arr().iter().all(|o| o.get("fit").unwrap().str() == Some("good")));
    }
    #[test] fn fits_the_pc() {
        let g = |x: f64| (x * GIB) as u64;
        assert_eq!(fit(Kind::Muse, g(11.76), g(1.75), 16.0, 32.0).0, Level::Good);
        assert_eq!(fit(Kind::Muse, g(11.76), g(1.75), 12.0, 32.0).0, Level::Slow);
        assert_eq!(fit(Kind::Muse, g(14.6), g(1.8), 20.0, 32.0).0, Level::Good);
        assert_eq!(fit(Kind::Muse, g(18.8), g(1.5), 24.0, 32.0).0, Level::Good);
        assert_eq!(fit(Kind::Muse, g(18.8), g(1.5), 16.0, 96.0).0, Level::No);
        assert_eq!(fit(Kind::Gemma31, g(16.5), g(0.5), 24.0, 32.0).0, Level::Good);
        assert_eq!(fit(Kind::Gemma31, g(16.5), g(0.5), 20.0, 32.0).0, Level::Slow);
        assert_eq!(fit(Kind::Gemma31, g(30.4), g(0.5), 24.0, 96.0).0, Level::No);
        assert_eq!(fit(Kind::Gemma26, g(25.7), g(0.4), 24.0, 64.0).0, Level::Good);
        assert_eq!(fit(Kind::Qwen4, g(33.7), 0, 24.0, 64.0).0, Level::Good);
        assert_eq!(fit(Kind::Qwen4, g(33.7), 0, 12.0, 32.0).0, Level::Slow);
        assert_eq!(fit(Kind::NemoChonk, g(49.7), g(3.3), 16.0, 16.0).0, Level::No);
        assert_eq!(fit(Kind::DeepSeek, g(232.0), g(7.9), 24.0, 64.0).0, Level::No);
        assert_eq!(fit(Kind::DeepSeek, g(232.0), g(7.9), 24.0, 94.0).0, Level::Good);
        assert_eq!(fit(Kind::DeepSeek, g(311.8), g(7.9), 24.0, 94.0).0, Level::Slow);
        assert_eq!(fit(Kind::FlashNext, g(103.7), g(2.6), 24.0, 94.0).0, Level::Good);
        assert_eq!(fit(Kind::FlashNext, g(178.4), g(2.6), 24.0, 94.0).0, Level::Slow);
        assert_eq!(fit(Kind::Qwen4, g(33.7), 0, 0.0, 64.0).0, Level::Unknown);
    }
}
