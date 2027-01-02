// OpenAI chat messages -> NemoChonk's prompt, and either model's answer -> text, reasoning and tool calls. Qwen4's prompt is in
// qwen4/chat.rs. The layout follows Mistral's full chat template for this model (the one inside the GGUF file has no tools).
use crate::json::J;
use crate::picture::Picture;
use crate::tok::{self, Tokenizer};
use std::sync::Arc;

/// What the answer starts with.
#[derive(Clone, PartialEq, Debug)]
pub enum Start { Text, ToolName, ToolArgs(String) }
pub struct Prompt { pub ids: Vec<u32>, pub start: Start, pub tools: Vec<String>, /// tokens before the first user message
    pub base: usize, /// where each picture starts
    pub pictures: Vec<(usize, Arc<Picture>)>, /// what of the answer stands at the end of the prompt already and belongs to it when it is sent back
    pub begun: Vec<u32>, /// Qwen4: what the tools take, by name
    pub schemas: Vec<(String, J)> }
/// Opens the picture behind a data: URL.
pub type Look<'a> = &'a dyn Fn(&str) -> Result<Arc<Picture>, String>;

/// The model's own answers, by what they say. Clients send an answer back with small changes that mean nothing, such as other
/// spaces in the arguments of a tool call; written out again it would be other tokens, and everything from there on would have
/// to be read anew. So an answer that says the same returns as exactly the tokens the model wrote.
#[derive(Default)]
pub struct Memory { known: std::collections::HashMap<String, Vec<u32>>, order: std::collections::VecDeque<String> }
impl Memory {
    pub fn get(&self, key: &str) -> Option<&Vec<u32>> { self.known.get(key) }
    pub fn add(&mut self, key: String, ids: Vec<u32>) {
        if self.known.insert(key.clone(), ids).is_none() { self.order.push_back(key); }
        while self.order.len() > 1000 { let k = self.order.pop_front().unwrap(); self.known.remove(&k); }
    }
}
/// What an answer says, whatever its layout.
pub fn meaning<'a>(think: &str, text: &str, calls: impl Iterator<Item = (&'a str, String)>) -> String {
    let mut k = format!("{}\u{1}{}", think.trim(), text.trim());
    for (name, args) in calls { k += &format!("\u{1}{name}\u{2}{}", J::parse(&args).map_or(args, |j| j.sorted().python())); }
    k
}
pub fn meaning_of(m: &J) -> Option<String> {
    let text = match m.get("content") { None => String::new(), Some(J::Str(s)) => s.clone(), Some(J::Arr(p)) if p.len() == 1 && p[0].get("type").and_then(|t| t.str()) == Some("text") => p[0].get("text")?.str()?.into(), _ => return None };
    let calls: Vec<(&str, String)> = m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().map(|c| {
        let f = c.get("function").unwrap_or(c);
        Some((f.get("name")?.str()?, match f.get("arguments") { Some(J::Str(s)) if !s.trim().is_empty() => s.clone(), Some(J::Str(_)) | None => "{}".into(), Some(a) => a.python() }))
    }).collect::<Option<_>>()?;
    Some(meaning(m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).unwrap_or(""), &text, calls.into_iter()))
}


pub struct Out<'a> { pub tk: &'a Tokenizer, pub ids: Vec<u32>, pub buf: String, pub look: Option<Look<'a>>, pub pictures: Vec<(usize, Arc<Picture>)> }
impl Out<'_> {
    pub fn text(&mut self, s: &str) { self.buf.push_str(s); }
    /// Control tokens only come from here: the same letters inside a message stay ordinary text.
    pub fn special(&mut self, id: u32) { self.flush(); self.ids.push(id); }
    pub fn flush(&mut self) { if !self.buf.is_empty() { self.ids.extend(self.tk.encode(&self.buf)); self.buf.clear(); } }
}

pub const PICTURE: &str = "[A picture was attached here, but the picture reader is not installed.]";
/// The data of a picture part in the spellings clients use: image_url as a text or with a url inside, image, source.data.
pub fn url(p: &J) -> Option<&str> {
    let u = |k: &str| p.get(k).and_then(|x| x.str().or_else(|| x.get("url")?.str()));
    u("image_url").or(u("image")).or(u("url")).or(p.get("source").and_then(|s| s.get("data")?.str()))
}

/// Appends a message's text. `text`: whether text of the same block stands before it.
fn content(m: &J, text: &mut bool, o: &mut Out) -> Result<(), String> {
    let mut sep = if *text { "\n\n" } else { "" };
    match m.get("content") {
        None => {}
        Some(J::Str(s)) => if !s.is_empty() { o.text(sep); o.text(s); *text = true; },
        Some(J::Arr(parts)) => for p in parts {
            let kind = p.get("type").and_then(|t| t.str()).unwrap_or("text");
            let s = match kind {
                _ if p.str().is_some() => p.str().unwrap(),
                "text" | "input_text" | "output_text" => p.get("text").and_then(|t| t.str()).unwrap_or(""),
                "image" | "image_url" | "input_image" => match o.look {
                    None => PICTURE,
                    Some(look) => {
                        if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
                        let pic = look(url(p).ok_or("a picture part has no picture")?)?;
                        o.flush();
                        let at = o.ids.len();
                        o.ids.extend(pic.ids());
                        o.ids.push(tok::IMG_END);
                        o.pictures.push((at, pic));
                        (sep, *text) = ("", false);
                        ""
                    }
                },
                "thinking" | "reasoning" => {
                    o.special(tok::THINK);
                    o.text(p.get("thinking").or(p.get("text")).and_then(|t| t.str()).unwrap_or(""));
                    o.special(tok::THINK_END);
                    (sep, *text) = ("", false);
                    ""
                }
                _ => return Err(format!("content of type '{kind}' is not supported")),
            };
            if !s.is_empty() { o.text(sep); o.text(s); (sep, *text) = ("", true); }
        },
        Some(_) => return Err("a message's content must be text or a list of parts".into()),
    }
    Ok(())
}

pub fn role(m: &J) -> &str {
    match m.get("role").and_then(|r| r.str()).unwrap_or("user") { "developer" => "system", "function" => "tool", r => r }
}

/// How the makers of the model want words to be drawn: temperature, top_p, min_p, top_k. From their model cards, and the same as in
/// `general.sampling` of the files that have it, except for NemoChonk. `thinks`: Qwen's models want other values if they answer at once.
pub fn advised(family: tok::Family, thinks: bool) -> (f64, f64, f64, f64) {
    match family {
        tok::Family::Tekken => (0.7, 0.95, 0.005, 0.0), // Mistral says 1.0 and 1.0, but then fewer guesses are right, and it writes 8% slower (#154)
        tok::Family::Qwen if thinks => (1.0, 0.95, 0.0, 20.0),
        tok::Family::Qwen => (0.7, 0.8, 0.0, 20.0),
        tok::Family::Muse | tok::Family::Gemma => (1.0, 0.95, 0.0, 64.0),
        tok::Family::DeepSeek => (1.0, 1.0, 0.0, 0.0),
        tok::Family::Hy4 => (0.9, 1.0, 0.0, 0.0),
    }
}
/// Whether the model is to think at all.
pub fn thinks(body: &J, tk: &Tokenizer) -> bool {
    if ["reasoning_budget_tokens", "thinking_budget_tokens"].iter().find_map(|k| body.get(k)).and_then(|n| n.num()) == Some(0.0) { return false; }
    match tk.family { tok::Family::Qwen if tk.next => !matches!(crate::flash::chat::effort(body), Ok(None)), tok::Family::Qwen => crate::qwen4::chat::effort(body) != Ok("off"), _ => true } // the others want the same either way
}
/// Whether the request leaves it open how long the model may think: no effort, no limit, no word against thinking.
pub fn thoughts_open(body: &J) -> bool {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k)).or(body.get(k));
    let told = body.get("messages").and_then(|m| m.arr().first()).filter(|m| role(m) == "system").is_some_and(|m| {
        let said = |t: &str| { let t = t.to_lowercase(); t.contains("reasoning strength:") || t.contains("reasoning effort:") }; // Muse reads it there
        match m.get("content") { Some(J::Str(s)) => said(s), Some(J::Arr(a)) => a.iter().any(|p| p.str().or_else(|| p.get("text")?.str()).is_some_and(said)), _ => false }
    });
    !told && kw("reasoning_effort").is_none() && body.get("reasoning").and_then(|r| r.get("effort")).is_none() && body.get("reasoning_budget_tokens").is_none() && body.get("thinking_budget_tokens").is_none()
        && !["enable_thinking", "thinking"].iter().any(|k| kw(k) == Some(&J::Bool(false)))
}
/// After how many of `max` tokens the thoughts then end if there is no answer yet: a quarter stays for the answer, 64 to 1,024 tokens.
pub fn thoughts_until(max: usize) -> usize { max.saturating_sub((max / 4).clamp(64, 1024)) }

pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    match tk.family { tok::Family::Qwen if tk.next => return crate::flash::chat::build(body, tk, memory, look), tok::Family::Qwen => return crate::qwen4::chat::build(body, tk, memory, look), tok::Family::Muse => return crate::muse::chat::build(body, tk, memory, &crate::muse::chat::today(), look), tok::Family::DeepSeek => return crate::deepseek::chat::build(body, tk, memory, look), tok::Family::Gemma => return crate::gemma::chat::build(body, tk, memory, look), tok::Family::Hy4 => return crate::hy4::chat::build(body, tk, memory, look), tok::Family::Tekken => {} }
    let mut base = 0;
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    // none | low | high | max are the model's own levels; the others are OpenAI's names
    let effort = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).and_then(|e| e.str()).unwrap_or("low");
    let effort = match effort { "none" | "off" => "none", "minimal" | "low" => "low", "medium" | "high" => "high", "xhigh" | "max" => "max", e => return Err(format!("reasoning_effort '{e}' is unknown: use none, low, high or max")) };
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools: Vec<J> = body.get("tools").filter(|_| !no_tools).map_or(&[][..], |t| t.arr()).iter().filter_map(|t| {
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name")?.clone();
        Some(J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), J::Obj(vec![("name".into(), name),
            ("description".into(), f.get("description").cloned().unwrap_or(J::Str(String::new()))), ("parameters".into(), f.get("parameters").cloned().unwrap_or(J::Obj(vec![])))]))]))
    }).collect();

    o.special(tok::BOS);
    let (mut settings, mut text) = (false, false);
    let mut calls: Vec<&J> = vec![];
    let mut results: Vec<&J> = vec![];
    for (i, m) in msgs.iter().enumerate() {
        let r = role(m);
        let first = i == 0 || role(&msgs[i - 1]) != r;
        let last = i + 1 == msgs.len() || role(&msgs[i + 1]) != r;
        if first || r == "system" { text = false; }
        match r {
            "system" => { o.special(tok::SYS); content(m, &mut text, &mut o)?; o.special(tok::SYS_END); }
            "user" => {
                if !settings {
                    settings = true;
                    if !tools.is_empty() { o.special(tok::TOOLS); o.text(&J::Arr(tools.clone()).python()); o.special(tok::TOOLS_END); }
                    if effort != "none" { o.special(tok::SETTINGS); o.text(&format!("{{\"reasoning_effort\": \"{effort}\"}}")); o.special(tok::SETTINGS_END); }
                }
                if base == 0 { o.flush(); base = o.ids.len(); }
                if first { o.special(tok::INST); }
                content(m, &mut text, &mut o)?;
                if last { o.special(tok::INST_END); }
            }
            "assistant" => {
                let prefix = m.get("prefix").is_some_and(|p| p.is_true());
                if let Some(ids) = Some(m).filter(|_| first && last && !prefix).and_then(meaning_of).and_then(|k| memory.known.get(&k)) {
                    o.flush();
                    o.ids.extend(ids);
                    o.special(tok::EOS);
                    calls = m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().collect();
                    continue;
                }
                if let Some(t) = m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).filter(|t| !t.is_empty()) {
                    o.special(tok::THINK); o.text(t); o.special(tok::THINK_END);
                    text = false;
                }
                content(m, &mut text, &mut o)?;
                if first { calls.clear(); }
                calls.extend(m.get("tool_calls").map_or(&[][..], |c| c.arr()));
                if last {
                    for c in &calls {
                        let f = c.get("function").unwrap_or(c);
                        o.special(tok::CALLS);
                        o.text(f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?);
                        o.special(tok::ARGS);
                        match f.get("arguments") { Some(J::Str(s)) if !s.is_empty() => o.text(s), Some(J::Str(_)) | None => o.text("{}"), Some(a) => o.text(&a.python()) }
                    }
                    if !prefix { o.special(tok::EOS); }
                }
            }
            "tool" => {
                results.push(m);
                if last {
                    // in the order of the calls, whatever order the results came in
                    let id = |m: &J| m.get("tool_call_id").and_then(|i| i.str()).unwrap_or("").to_string();
                    let order: Vec<String> = calls.iter().filter_map(|c| c.get("id").and_then(|i| i.str()).map(|s| s.to_string())).filter(|s| !s.is_empty()).collect();
                    let known = |m: &J| order.contains(&id(m));
                    let sorted: Vec<&J> = order.iter().flat_map(|c| results.iter().copied().filter(|m| id(m) == *c).collect::<Vec<_>>()).chain(results.iter().copied().filter(|m| !known(m))).collect();
                    for m in sorted { o.special(tok::RESULTS); content(m, &mut false, &mut o)?; o.special(tok::RESULTS_END); }
                    results.clear();
                    calls.clear();
                }
            }
            r => return Err(format!("role '{r}' is unknown")),
        }
    }
    // A forced tool call: the answer is started for the model.
    let mut start = Start::Text;
    let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
    if let Some(n) = named {
        if !tools.iter().any(|t| t.get("function").and_then(|f| f.get("name")).and_then(|x| x.str()) == Some(n)) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
        o.special(tok::CALLS); o.text(n); o.special(tok::ARGS);
        start = Start::ToolArgs(n.into());
    } else if choice.and_then(|c| c.str()) == Some("required") {
        if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
        o.special(tok::CALLS);
        start = Start::ToolName;
    } else if effort == "none" && role(msgs.last().unwrap()) != "assistant" { o.special(tok::THINK); o.special(tok::THINK_END); }
    o.flush();
    let tools = tools.iter().filter_map(|t| t.get("function")?.get("name")?.str().map(|s| s.to_string())).collect();
    Ok(Prompt { ids: o.ids, start, tools, base, pictures: o.pictures, begun: vec![], schemas: vec![] })
}

/// One question to Qwen4, up to where its thoughts begin.
/// `picture` stands before the text; also returns where.
pub fn qwen_chat(tk: &Tokenizer, system: Option<&str>, effort: &str, text: &str, picture: Option<&Picture>) -> Result<(Vec<u32>, usize), String> {
    use tok::qwen::*;
    if !matches!(effort, "xhigh" | "high" | "low" | "off") { return Err(format!("--effort {effort} is unknown: use xhigh, high, low or off")); }
    let mut ids = vec![];
    let turn = |ids: &mut Vec<u32>, s: &str| { ids.push(START); ids.extend(tk.encode(s)); ids.push(END); ids.extend(tk.encode("\n")); };
    turn(&mut ids, &format!("system\nReasoning effort is set to {effort}."));
    if let Some(s) = system { turn(&mut ids, &format!("system\n{s}")); }
    let mut at = 0;
    match picture {
        None => turn(&mut ids, &format!("user\n{text}")),
        Some(p) => {
            ids.push(START);
            ids.extend(tk.encode("user\n"));
            ids.push(SEE);
            at = ids.len();
            ids.extend(p.ids());
            ids.push(SEE_END);
            ids.extend(tk.encode(text));
            ids.push(END);
            ids.extend(tk.encode("\n"));
        }
    }
    ids.push(START);
    ids.extend(tk.encode("assistant\n"));
    ids.push(THINK);
    if effort == "off" { ids.push(THINK_END); }
    Ok((ids, at))
}

// ---------------------------------------------------------------- answers
#[derive(Debug, PartialEq, Clone)]
pub enum Piece { Think(String), Text(String), Call { name: String, args: String }, /// A tool call being written, in JSON fragments: the first carries the name and
    /// opens the arguments. For a complete call with unique parameter names,
    /// joined fragments are exactly the `args` of the `Call` they replace.
    /// Duplicate names stay in occurrence order; a cut-off call can have
    /// fragments without an `end` fragment.
    CallDelta { name: Option<String>, args: String, end: bool } }

#[derive(Clone, Copy, PartialEq)]
enum MuseStage { BeforeInvoke, InvokeName, AfterInvoke, ParamName, Value, AfterParam }

/// The Muse call being written, as JSON fragments. The whole call stays in
/// `Answer::args` too, but only for the record; what goes out is made here.
struct MuseCall {
    to: String, // recipient, for an invoke without a name
    stage: MuseStage,
    buf: String, // raw text not yet decided
    value: String, // value text not yet handed out
    name: Option<String>, // the invoke being written
    need_open: Option<String>, // a name whose "{" fragment waits for the next feed
    started: bool, // "{" handed out for this call
    first_param: bool,
    kinds: Vec<&'static str>, // the kinds of the parameter being written
    streaming: bool, // its value is always a string, so it can go out as it comes
}

impl MuseCall {
    fn new(to: String) -> MuseCall { MuseCall { to, stage: MuseStage::BeforeInvoke, buf: String::new(), value: String::new(), name: None, need_open: None, started: false, first_param: true, kinds: vec![], streaming: false } }
    fn reset(&mut self) { *self = MuseCall::new(std::mem::take(&mut self.to)); }
}

/// A Tekken call whose JSON arguments are being written directly.
struct TekkenCall {
    name: String,
    thought: Option<String>, // text before the name, held until the first fragment
    pending: String, // raw arguments not handed out yet
    started: bool, // the first fragment has gone out
}

#[derive(Clone, Copy, PartialEq)]
enum QwenStage { BeforeFunction, FunctionName, AfterFunction, ParamName, Value, AfterParam, Junk }

/// A Qwen4 call being written as JSON fragments. String-only values can go
/// out as they arrive; other values stay buffered for schema coercion.
struct QwenCall {
    stage: QwenStage,
    buf: String, // raw text not yet decided
    value: String, // the complete value text, including text already sent
    sent: usize, // raw bytes of `value` already handed out
    name: Option<String>,
    need_open: Option<String>, // a name whose "{" fragment waits for the next feed
    started: bool,
    first_param: bool,
    kinds: Vec<&'static str>,
    streaming: bool,
    done: bool, // closed, or found invalid and not worth a whole-call fallback
}

impl QwenCall {
    fn new() -> QwenCall { QwenCall { stage: QwenStage::BeforeFunction, buf: String::new(), value: String::new(), sent: 0, name: None, need_open: None, started: false, first_param: true, kinds: vec![], streaming: false, done: false } }
    fn forced(name: String) -> QwenCall { QwenCall { stage: QwenStage::AfterFunction, name: Some(name.clone()), need_open: Some(name), ..QwenCall::new() } }
    fn reset(&mut self) { *self = QwenCall::new(); }
}

#[derive(Clone, Copy, PartialEq)]
enum GemmaStage { Header, Object, Value, String, Nested, PlainString, Scalar, AfterValue, AfterObject }

/// A Gemma call being written as JSON fragments. MARK-delimited strings stream
/// directly; nested and plain values use the whole reader at their boundary.
struct GemmaCall {
    stage: GemmaStage,
    buf: String,
    value: String,
    sent: usize,
    name: Option<String>,
    need_open: Option<String>,
    started: bool,
    first_param: bool,
    key: String,
    forced: bool,
    done: bool,
}

impl GemmaCall {
    fn new(buf: String) -> GemmaCall { GemmaCall { stage: GemmaStage::Header, buf, value: String::new(), sent: 0, name: None, need_open: None, started: false, first_param: true, key: String::new(), forced: false, done: false } }
    fn forced(buf: String) -> GemmaCall { GemmaCall { forced: true, ..GemmaCall::new(buf) } }
    fn reset(&mut self) { *self = GemmaCall::new(String::new()); }
}

#[derive(Clone, Copy, PartialEq)]
enum DeepStage { BeforeInvoke, InvokeName, AfterInvoke, ParamName, Value, Junk }

const DEEP_OPEN: &str = "<｜DSML｜ invoke name=\"";
const DEEP_PARAMETER: &str = "<｜DSML｜ parameter name=\"";
const DEEP_CLOSE: &str = "</｜DSML｜ parameter>";
const DEEP_END: &str = "</｜DSML｜ invoke>";
const DEEP_CALLS_END: &str = "</｜DSML｜ calls>";

/// A DeepSeek DSML call being written as JSON fragments. The `string`
/// attribute, rather than the schema alone, decides whether a value can go out
/// before its closing tag is known.
struct DeepCall {
    stage: DeepStage,
    buf: String, // raw text not yet decided
    value: String, // the complete value text, including text already sent
    sent: usize, // raw bytes of `value` already handed out
    name: Option<String>,
    need_open: Option<String>, // a name whose "{" fragment waits for the next feed
    started: bool,
    first_param: bool,
    kinds: Vec<&'static str>,
    string: Option<bool>,
    streaming: bool,
    done: bool,
}

impl DeepCall {
    fn new() -> DeepCall { DeepCall { stage: DeepStage::BeforeInvoke, buf: String::new(), value: String::new(), sent: 0, name: None, need_open: None, started: false, first_param: true, kinds: vec![], string: None, streaming: false, done: false } }
    fn forced(name: String) -> DeepCall { DeepCall { stage: DeepStage::AfterInvoke, name: Some(name.clone()), need_open: Some(name), ..DeepCall::new() } }
    fn reset(&mut self) { *self = DeepCall::new(); }
}

#[derive(PartialEq, Clone, Copy, Debug)]
enum Mode { Text, Think, Name, Id, Args, /// a tool call of Qwen4, from tag to tag
    Tags, /// Hy4's tool call block, waiting for a call
    HyCalls, /// Hy4's argument key
    HyKey, /// Hy4's argument value
    HyValue, /// Hy4's call after a value, waiting for the next key or the end
    HyCallArgs }

/// Takes the model's tokens one by one and cuts them into pieces.
pub struct Answer { mode: Mode, bytes: Vec<u8>, held: String, name: String, args: String, stops: Vec<String>, one_call: bool, tools: Vec<String>, pub calls: usize, /// for Qwen4's and Muse's answers: what the tools take
    qwen: Option<Vec<(String, J)>>, /// for Qwen4's and Muse's answers: what the tools take
    muse: Option<(bool, bool)>, /// Muse: whether thoughts and text have been handed out
    muse_call: Option<MuseCall>, /// the Muse call being written, if any
    tekken_call: Option<TekkenCall>, /// the Tekken call being written, if any
    qwen_call: Option<QwenCall>, /// the Qwen4 call being written, if any
    deep_call: Option<DeepCall>, /// the DeepSeek DSML call being written, if any
    deep_streamed: bool, /// a DeepSeek fragment has gone out, so no whole-call fallback
    deep: bool, /// an answer of DeepSeek
    hy: bool, hy_key: String, hy_value: String, hy_args: Vec<(String, J)>, /// an answer of Hy4.1, and the call in it
    gemma: bool, /// an answer of Gemma
    gemma_call: Option<GemmaCall>, /// the Gemma call being written, if any
    fresh: bool, /// nothing but white space since the thoughts or the last call
    /// the model ended the answer itself
    pub ended: bool }

impl Answer {
    pub fn new(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>) -> Answer {
        let (mode, name) = match start { Start::Text => (Mode::Text, String::new()), Start::ToolName => (Mode::Name, String::new()), Start::ToolArgs(n) => (Mode::Args, n.clone()) };
        Answer { mode, bytes: vec![], held: String::new(), name, args: String::new(), stops, one_call, tools, calls: 0, qwen: None, muse: None, muse_call: None, tekken_call: None, qwen_call: None, deep_call: None, deep_streamed: false, deep: false, hy: false, hy_key: String::new(), hy_value: String::new(), hy_args: vec![], gemma: false, gemma_call: None, fresh: false, ended: false }
    }
    /// An answer of Qwen4. `think`: it begins in the middle of a thought.
    pub fn qwen(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, think: bool) -> Answer {
        let mode = if think { Mode::Think } else if *start == Start::Text { Mode::Text } else { Mode::Tags };
        let qwen_call = match start { Start::ToolArgs(n) => QwenCall::forced(n.clone()), _ => QwenCall::new() };
        Answer { mode, args: crate::qwen4::chat::begin(start), name: String::new(), qwen: Some(schemas), qwen_call: Some(qwen_call), fresh: true, ..Answer::new(&Start::Text, stops, one_call, tools) }
    }
    /// An answer of Muse Glimmer. `within`: it begins within a message, not with who it is for.
    pub fn muse(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, within: bool) -> Answer {
        let (mode, name, args) = match start { Start::ToolArgs(n) => (Mode::Tags, n.clone(), crate::muse::chat::begin(n)), _ if within => (Mode::Text, String::new(), String::new()), _ => (Mode::Name, "assistant".into(), String::new()) };
        let mut a = Answer { mode, name: name.clone(), args, qwen: Some(schemas), muse: Some((false, false)), muse_call: Some(MuseCall::new(name)), ..Answer::new(&Start::Text, stops, one_call, tools) };
        // a forced call has begun in `args` already: the invoke is open
        if let Start::ToolArgs(n) = start { if let Some(c) = &mut a.muse_call { c.stage = MuseStage::AfterInvoke; c.name = Some(n.clone()); c.need_open = Some(n.clone()); } }
        a
    }
    /// An answer of DeepSeek. `think`: it begins in the middle of a thought.
    pub fn deepseek(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, think: bool) -> Answer {
        let call = match start { Start::ToolArgs(n) => DeepCall::forced(n.clone()), _ => DeepCall::new() };
        Answer { args: crate::deepseek::chat::begin(start), deep: true, qwen_call: None, deep_call: Some(call), ..Answer::qwen(start, stops, one_call, tools, schemas, think) }
    }
    /// An answer of Hy4. `think`: it begins in the middle of a thought.
    pub fn hy4(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, think: bool) -> Answer {
        let (mode, name) = match start {
            Start::ToolArgs(n) => (Mode::Name, n.clone()),
            Start::ToolName => (Mode::HyCalls, String::new()),
            Start::Text if think => (Mode::Think, String::new()),
            Start::Text => (Mode::Text, String::new()),
        };
        Answer { mode, name, qwen: Some(schemas), hy: true, fresh: true, ..Answer::new(&Start::Text, stops, one_call, tools) }
    }
    /// An answer of Gemma. `think`: it begins in the middle of a thought.
    pub fn gemma(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, think: bool) -> Answer {
        let args = crate::gemma::chat::begin(start);
        let call = match start { Start::ToolArgs(_) => GemmaCall::forced(args.clone()), _ => GemmaCall::new(args.clone()) };
        Answer { args, gemma: true, gemma_call: Some(call), qwen_call: None, ..Answer::qwen(start, stops, one_call, tools, schemas, think) }
    }
    /// A control token of Gemma. A thought is a channel, whose name stands in its first line.
    fn gemma_token(&mut self, id: u32, out: &mut Vec<Piece>) -> bool {
        use tok::gemma::*;
        if !self.rest(out) { return false; }
        match id {
            QUOTE => return if self.mode == Mode::Tags { self.add(&crate::gemma::chat::MARK.to_string(), out) } else { self.add("<|\"|>", out) },
            CHANNEL => { self.end_call(out, true); self.name.clear(); self.mode = Mode::Name; }
            CHANNEL_END => { self.end_call(out, true); (self.mode, self.fresh) = (Mode::Text, true); }
            CALL => {
                self.end_call(out, true);
                if self.one_call && self.calls > 0 { return false; }
                self.mode = Mode::Tags;
                self.args.clear();
                self.gemma_call = Some(GemmaCall::new(String::new()));
            }
            CALL_END => { self.end_call(out, true); self.fresh = true; }
            // where the results of its calls belong, it waits for them
            TURN_END | EOS | RESULT | TURN | BEGIN => { self.end_call(out, true); self.ended = matches!(id, TURN_END | RESULT); return false; }
            _ => {}
        }
        true
    }
    /// A control token of DeepSeek. The tags of its calls are text with a token of their own in it: "<", the token, " calls>".
    fn deep_token(&mut self, id: u32, out: &mut Vec<Piece>) -> bool {
        use tok::deepseek::*;
        if id == DSML {
            if self.mode == Mode::Text && self.held.ends_with('<') {
                self.held.pop();
                self.held.truncate(self.held.trim_end().len());
                self.let_go(out);
                if self.one_call && self.calls > 0 { return false; }
                self.mode = Mode::Tags;
                self.args.push('<');
                self.deep_feed("<", out, false);
            }
            return self.add(crate::deepseek::chat::MARK, out);
        }
        if !self.rest(out) { return false; }
        match id {
            THINK => self.mode = Mode::Think,
            THINK_END => { self.end_call(out, true); (self.mode, self.fresh) = (Mode::Text, true) }
            BEGIN | END | SYSTEM | USER | ASSISTANT => { self.end_call(out, true); self.ended = id == END; return false; }
            _ => {}
        }
        true
    }
    /// A control token of Hy4.
    fn hy_token(&mut self, id: u32, out: &mut Vec<Piece>) -> bool {
        use tok::hy4::*;
        if !self.rest(out) { return false; }
        match id {
            THINK => self.mode = Mode::Think,
            THINK_END => { self.mode = Mode::Text; self.fresh = true; }
            TOOL_CALLS => { self.hy_finish(out, true); self.mode = Mode::HyCalls; }
            TOOL_CALL => {
                if self.one_call && self.calls > 0 { return false; }
                self.hy_finish(out, true);
                self.hy_clear();
                self.mode = Mode::Name;
            }
            ARG_KEY => {
                if matches!(self.mode, Mode::Name | Mode::HyCallArgs) { self.hy_key.clear(); self.mode = Mode::HyKey; }
            }
            ARG_KEY_END => { if self.mode == Mode::HyKey { self.mode = Mode::HyCallArgs; } }
            ARG_VALUE => {
                if self.mode == Mode::HyCallArgs { self.hy_value.clear(); self.mode = Mode::HyValue; }
            }
            ARG_VALUE_END => {
                if self.mode == Mode::HyValue { self.hy_push_arg(); self.mode = Mode::HyCallArgs; }
            }
            TOOL_CALL_END => {
                self.hy_finish(out, true);
                self.mode = Mode::HyCalls;
                if self.one_call && self.calls > 0 { return false; }
            }
            TOOL_CALLS_END => {
                self.hy_finish(out, true);
                self.mode = Mode::Text;
                self.fresh = true;
                if self.one_call && self.calls > 0 { return false; }
            }
            END | START | MIDDLE => {
                self.hy_finish(out, true);
                self.ended = id == END;
                return false;
            }
            _ => {}
        }
        true
    }
    fn hy_clear(&mut self) { self.name.clear(); self.hy_args.clear(); self.hy_key.clear(); self.hy_value.clear(); }
    fn hy_push_arg(&mut self) {
        let key = std::mem::take(&mut self.hy_key);
        let raw = std::mem::take(&mut self.hy_value);
        let name = self.name.trim();
        let schema = self.qwen.as_ref().and_then(|s| s.iter().find(|t| t.0 == name)).map(|t| &t.1);
        let kinds = schema.map_or(vec![], |s| s.get("properties").and_then(|p| p.get(key.trim())).map_or(vec![], |p| crate::qwen4::chat::kinds(p, s, 0)));
        let v = crate::qwen4::chat::value(&raw, &kinds);
        self.hy_args.retain(|a| a.0 != key);
        self.hy_args.push((key, v));
    }
    /// Hands out the call being written. `whole`: the model ended it itself.
    fn hy_finish(&mut self, out: &mut Vec<Piece>, whole: bool) -> bool {
        let pending = matches!(self.mode, Mode::Name | Mode::HyCallArgs | Mode::HyKey | Mode::HyValue);
        if !pending { self.hy_clear(); return false; }
        if !whole { self.hy_clear(); return false; }
        if self.mode == Mode::HyValue { self.hy_push_arg(); }
        else if self.mode == Mode::HyKey { self.hy_clear(); return false; }
        let name = self.name.trim().to_string();
        if name.is_empty() { self.hy_clear(); return false; }
        let args = J::Obj(std::mem::take(&mut self.hy_args)).python();
        self.calls += 1;
        out.push(Piece::Call { name, args });
        self.hy_clear();
        true
    }
    /// A control token of Muse.
    fn turn(&mut self, id: u32, out: &mut Vec<Piece>) -> bool {
        use tok::muse::*;
        match id {
            END_OF_TURN | END_OF_TEXT | BEGIN => { self.end_call(out, true); self.ended = id == END_OF_TURN; return false; }
            END_OF_MESSAGE => { self.end_call(out, true); self.mode = Mode::Id; }
            START => { self.end_call(out, true); self.name.clear(); self.mode = Mode::Name; }
            MESSAGE if self.mode == Mode::Name => {
                let head = std::mem::take(&mut self.name);
                let told = self.muse.unwrap_or_default();
                // several thoughts, or several messages to the user, become one
                self.mode = match crate::muse::chat::recipient(&head) {
                    None => return false,
                    Some("self") => { if told.0 { out.push(Piece::Think("\n\n".into())); } Mode::Think }
                    Some("user" | "commentary") => { if told.1 { out.push(Piece::Text("\n\n".into())); } Mode::Text }
                    Some(tool) => {
                        if self.one_call && self.calls > 0 { return false; }
                        self.name = tool.into();
                        if let Some(c) = &mut self.muse_call { c.to = tool.into(); }
                        Mode::Tags
                    }
                };
            }
            _ => {}
        }
        true
    }
    /// Returns false when the answer is over.
    pub fn token(&mut self, id: u32, raw: &[u8], special: bool, out: &mut Vec<Piece>) -> bool {
        if !special {
            self.bytes.extend_from_slice(raw);
            // hold back an unfinished character at the end
            let keep = match std::str::from_utf8(&self.bytes) { Err(e) if e.error_len().is_none() => e.valid_up_to(), _ => self.bytes.len() };
            let s = String::from_utf8_lossy(&self.bytes[..keep]).into_owned();
            self.bytes.drain(..keep);
            return self.add(&s, out);
        }
        if self.hy { return self.hy_token(id, out); }
        if self.deep { return self.deep_token(id, out); }
        if self.gemma { return self.gemma_token(id, out); }
        if !self.rest(out) { return false; }
        if self.muse.is_some() { return self.turn(id, out); }
        if self.qwen.is_some() {
            use tok::qwen::*;
            match id {
                END | END_OF_TEXT | START => { self.end_call(out, true); self.ended = id == END; return false; }
                THINK => self.mode = Mode::Think,
                THINK_END => (self.mode, self.fresh) = (Mode::Text, true),
                CALL => {
                    self.end_call(out, true);
                    if self.one_call && self.calls > 0 { return false; }
                    self.mode = Mode::Tags;
                    if self.qwen_answer() { self.qwen_call = Some(QwenCall::new()); }
                }
                CALL_END => { self.end_call(out, true); self.fresh = true; }
                _ => {}
            }
            return true;
        }
        match id {
            tok::EOS | tok::BOS | tok::INST => { self.end_call(out, true); self.ended = id == tok::EOS; return false; }
            tok::THINK => self.mode = Mode::Think,
            tok::THINK_END => self.mode = Mode::Text,
            tok::CALLS => {
                self.end_call(out, true);
                if self.one_call && self.calls > 0 { return false; }
                self.mode = Mode::Name;
            }
            tok::CALL_ID if self.mode == Mode::Name => self.mode = Mode::Id,
            tok::ARGS if matches!(self.mode, Mode::Name | Mode::Id) => { self.mode = Mode::Args; self.open_tekken(); }
            _ => {}
        }
        true
    }
    fn add(&mut self, s: &str, out: &mut Vec<Piece>) -> bool {
        if s.is_empty() { return true; }
        if let Some(m) = &mut self.muse { match self.mode { Mode::Think => m.0 = true, Mode::Text => m.1 = true, _ => {} } }
        match self.mode {
            Mode::Think => out.push(Piece::Think(s.into())),
            Mode::Name if self.gemma => {
                self.name.push_str(s);
                let Some(at) = self.name.find('\n') else { return true };
                let rest = self.name.split_off(at + 1);
                self.mode = if self.name.trim() == "thought" { Mode::Think } else { Mode::Text };
                return self.add(&rest, out);
            }
            Mode::Name => self.name.push_str(s),
            Mode::Args | Mode::Tags => {
                self.args.push_str(s);
                if self.tekken_answer() && self.mode == Mode::Args {
                    self.open_tekken();
                    if self.tekken_call.is_some() { self.tekken_feed(s, out); }
                }
                if self.deep {
                    self.deep_feed(s, out, false);
                    if self.one_call && self.calls > 0 { self.end_call(out, true); return false; }
                    if s.contains('>') && crate::deepseek::chat::over(&self.args, self.one_call) { self.end_call(out, true); self.fresh = true; return !self.one_call; }
                } else if self.gemma && self.mode == Mode::Tags { self.gemma_feed(s, out, false); }
                else if self.qwen_answer() && self.mode == Mode::Tags { self.qwen_feed(s, out, false); }
                else if self.muse.is_some() && self.mode == Mode::Tags { self.muse_feed(s, out, false); }
            }
            Mode::HyKey => self.hy_key.push_str(s),
            Mode::HyValue => self.hy_value.push_str(s),
            Mode::HyCalls | Mode::HyCallArgs => {}
            Mode::Id => {}
            Mode::Text => {
                let s = if self.fresh { s.trim_start() } else { s };
                if s.is_empty() { return true; }
                self.fresh = false;
                self.held.push_str(s);
                if let Some(at) = self.stops.iter().filter_map(|x| self.held.find(x.as_str())).min() {
                    self.held.truncate(at);
                    self.let_go(out);
                    return false;
                }
                // what could still become a stop string waits
                let n = (0..self.held.len()).find(|&i| self.held.is_char_boundary(i) && self.stops.iter().any(|x| x.starts_with(&self.held[i..]))).unwrap_or(self.held.len());
                // and what could still turn out to stand before a call
                let n = if self.deep { n.min(self.held.strip_suffix('<').unwrap_or(&self.held).trim_end().len()) } else { n };
                if n > 0 { out.push(Piece::Text(self.held.drain(..n).collect())); }
            }
        }
        true
    }
    /// What `json::quote` puts between the quotes.
    fn escaped(s: &str) -> String {
        let mut o = String::with_capacity(s.len());
        for c in s.chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                '\u{8}' => o.push_str("\\b"),
                '\u{c}' => o.push_str("\\f"),
                c if (c as u32) < 32 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o
    }
    /// The longest suffix of `s` that is a prefix of `pat`, held for the next feed.
    fn held_prefix(s: &str, pat: &str) -> usize {
        (0..=s.len().min(pat.len())).rev().find(|&k| k < pat.len() && s.is_char_boundary(s.len() - k) && pat.is_char_boundary(k) && s[s.len() - k..] == pat[..k]).unwrap_or(0)
    }
    fn muse_open(&mut self, out: &mut Vec<Piece>) {
        if let Some(name) = self.muse_call.as_mut().and_then(|c| c.need_open.take()) {
            if let Some(c) = &mut self.muse_call { c.started = true; }
            out.push(Piece::CallDelta { name: Some(name), args: "{".into(), end: false });
        }
    }
    fn muse_close(&mut self, out: &mut Vec<Piece>) {
        if let Some(c) = &mut self.muse_call { c.started = false; }
        self.calls += 1;
        out.push(Piece::CallDelta { name: None, args: "}".into(), end: true });
    }
    /// One more piece of the call being written, as fragments. Finalizing uses
    /// the whole parser's recovery rules for a message that ended itself.
    fn muse_feed(&mut self, s: &str, out: &mut Vec<Piece>, finalizing: bool) {
        const OPEN: &str = "<atem:invoke name=\"";
        const PARAMETER: &str = "<atem:parameter name=\"";
        const CLOSE: &str = "</atem:parameter>";
        const END: &str = "</atem:invoke>";
        if let Some(c) = &mut self.muse_call { c.buf.push_str(s); }
        loop {
            self.muse_open(out);
            let mut close_it = false;
            let Some(c) = &mut self.muse_call else { return };
            match c.stage {
                MuseStage::BeforeInvoke => {
                    if finalizing && c.started {
                        c.name = None;
                        c.value.clear();
                        close_it = true;
                    } else {
                        match c.buf.find(OPEN) {
                            Some(at) => { c.buf.drain(..at + OPEN.len()); c.stage = MuseStage::InvokeName; }
                            None => { let drop = c.buf.len() - Self::held_prefix(&c.buf, OPEN); c.buf.drain(..drop); return; }
                        }
                    }
                }
                MuseStage::InvokeName => {
                    if let Some(at) = c.buf.find("\">") {
                        let raw = c.buf[..at].to_string();
                        let raw_name = if raw.is_empty() { c.to.clone() } else { crate::muse::chat::plain(&raw) };
                        let name = crate::muse::chat::declared(&raw_name, self.qwen.as_deref().unwrap_or(&[]));
                        c.buf.drain(..at + 2);
                        c.name = Some(name.clone());
                        c.need_open = Some(name);
                        c.first_param = true;
                        c.stage = MuseStage::AfterInvoke;
                    } else if finalizing && c.started {
                        c.stage = MuseStage::BeforeInvoke;
                        c.name = None;
                        c.value.clear();
                        close_it = true;
                    } else { return; }
                }
                MuseStage::AfterInvoke | MuseStage::AfterParam => {
                    let ws = c.buf.len() - c.buf.trim_start().len();
                    if ws > 0 { c.buf.drain(..ws); continue; }
                    if c.buf.starts_with(PARAMETER) { c.buf.drain(..PARAMETER.len()); c.stage = MuseStage::ParamName; }
                    else if c.buf.starts_with(END) { c.buf.drain(..END.len()); c.stage = MuseStage::BeforeInvoke; c.name = None; c.value.clear(); close_it = true; }
                    else if finalizing {
                        // The whole parser accepts the call before junk and then
                        // looks for another invoke in the remaining text.
                        c.stage = MuseStage::BeforeInvoke;
                        c.name = None;
                        c.value.clear();
                        close_it = true;
                    }
                    else if c.buf.len() < PARAMETER.len() && PARAMETER.starts_with(&c.buf) || c.buf.len() < END.len() && END.starts_with(&c.buf) { return; }
                    else {
                        // Do not close a possibly cut-off call on junk. Keep the
                        // text here until the answer's finalization decides.
                        return;
                    }
                }
                MuseStage::ParamName => {
                    if let Some(at) = c.buf.find("\">") {
                        let key = crate::muse::chat::plain(&c.buf[..at]);
                        c.buf.drain(..at + 2);
                        let schema = c.name.as_deref().and_then(|n| self.qwen.as_deref().and_then(|q| q.iter().find(|t| t.0 == n).map(|t| &t.1)));
                        c.kinds = schema.map_or(vec![], |s| s.get("properties").and_then(|p| p.get(&key)).map_or(vec![], |p| crate::qwen4::chat::kinds(p, s, 0)));
                        let head = format!("{}{}: ", if c.first_param { "" } else { ", " }, crate::json::q(&key));
                        c.first_param = false;
                        c.streaming = c.kinds.len() == 1 && c.kinds[0] == "string";
                        c.value.clear();
                        out.push(Piece::CallDelta { name: None, args: if c.streaming { head + "\"" } else { head }, end: false });
                        c.stage = MuseStage::Value;
                    } else if finalizing {
                        c.stage = MuseStage::BeforeInvoke;
                        c.name = None;
                        c.value.clear();
                        close_it = true;
                    } else { return; }
                }
                MuseStage::Value => {
                    let (streaming, kinds) = (c.streaming, c.kinds.clone());
                    let mut work = std::mem::take(&mut c.value);
                    work.push_str(&std::mem::take(&mut c.buf));
                    let mut search = 0;
                    let done = loop {
                        let Some(rel) = work[search..].find(CLOSE) else {
                            if finalizing {
                                // With no real close, `calls` recovers at the
                                // last invoke end and ignores the rest.
                                let (end, after) = match work.rfind(END) { Some(at) => (at, at), None => (work.len(), work.len()) };
                                if streaming {
                                    if end > 0 { out.push(Piece::CallDelta { name: None, args: Self::escaped(&work[..end]), end: false }); }
                                    out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                                } else {
                                    out.push(Piece::CallDelta { name: None, args: crate::qwen4::chat::value(&work[..end], &kinds).python(), end: false });
                                }
                                break Some(work[after..].to_string());
                            }
                            if streaming {
                                // Keep the last possible invoke end back: a
                                // later end may make this one ordinary value
                                // text, while finalization may recover here.
                                let first_end = work.find(END);
                                let keep = Self::held_prefix(&work, CLOSE).max(Self::held_prefix(&work, END));
                                let at = first_end.unwrap_or(work.len() - keep);
                                if at > 0 { out.push(Piece::CallDelta { name: None, args: Self::escaped(&work[..at]), end: false }); }
                                work = work[at..].into();
                            }
                            break None;
                        };
                        let at = search + rel;
                        let after = work[at + CLOSE.len()..].to_string();
                        let (real, wait) = {
                            let trimmed = after.trim_start();
                            let real = trimmed.starts_with(PARAMETER) || trimmed.starts_with(END) || (finalizing && trimmed.is_empty());
                            let partial_parameter = trimmed.len() < PARAMETER.len() && PARAMETER.starts_with(trimmed);
                            let partial_end = trimmed.len() < END.len() && END.starts_with(trimmed);
                            let wait = !finalizing && !real && (trimmed.is_empty() || partial_parameter || partial_end);
                            (real, wait)
                        };
                        if wait { break None; }
                        let first_end = work.find(END);
                        if streaming && !real && first_end.is_some_and(|end| end < at) {
                            // The whole parser may recover at this earlier
                            // invoke end, so do not emit a non-real close after
                            // it. Keep scanning for a later real close.
                            search = at + CLOSE.len();
                            continue;
                        }
                        if real {
                            if streaming {
                                if at > 0 { out.push(Piece::CallDelta { name: None, args: Self::escaped(&work[..at]), end: false }); }
                                out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                            } else {
                                out.push(Piece::CallDelta { name: None, args: crate::qwen4::chat::value(&work[..at], &kinds).python(), end: false });
                            }
                            break Some(after);
                        }
                        // This closing tag is value text. Buffered values keep
                        // it and resume after it; streamed values have already
                        // emitted it, so only the un-emitted suffix remains.
                        if streaming {
                            out.push(Piece::CallDelta { name: None, args: Self::escaped(&work[..at + CLOSE.len()]), end: false });
                            work = after;
                            search = 0;
                        } else {
                            search = at + CLOSE.len();
                        }
                    };
                    match done {
                        Some(rest) => { c.buf = rest; c.value.clear(); c.stage = MuseStage::AfterParam; }
                        None => { c.value = work; return; }
                    }
                }
            }
            if close_it { self.muse_close(out); }
        }
    }
    /// What is held back when the call is over, handed out as the last fragments.
    /// `whole`: the model ended it itself. A cut-off call is left open: its
    /// already-sent fragments are not a completed call.
    fn muse_flush(&mut self, out: &mut Vec<Piece>, whole: bool) {
        let Some(c) = &mut self.muse_call else { return };
        let (stage, started, pending) = (c.stage, c.started, c.need_open.is_some());
        if !whole && (stage != MuseStage::BeforeInvoke || started || pending) { c.reset(); return; }
        if !started && !pending { c.reset(); return; }
        if whole { self.muse_feed("", out, true); }
        if let Some(c) = &mut self.muse_call { c.reset(); }
    }
    fn deep_open(&mut self, out: &mut Vec<Piece>) {
        let name = self.deep_call.as_mut().and_then(|c| c.need_open.take());
        if let Some(name) = name {
            if let Some(c) = &mut self.deep_call { c.started = true; }
            self.deep_streamed = true;
            out.push(Piece::CallDelta { name: Some(name), args: "{".into(), end: false });
        }
    }
    fn deep_close(&mut self, out: &mut Vec<Piece>) {
        let Some(c) = &mut self.deep_call else { return };
        // Keep text after the invoke end for the next call in the same token.
        let buf = std::mem::take(&mut c.buf);
        c.reset();
        c.buf = buf;
        self.calls += 1;
        out.push(Piece::CallDelta { name: None, args: "}".into(), end: true });
    }
    fn deep_emit(c: &mut DeepCall, end: usize, out: &mut Vec<Piece>) {
        if end > c.sent {
            out.push(Piece::CallDelta { name: None, args: Self::escaped(&c.value[c.sent..end]), end: false });
            c.sent = end;
        }
    }
    fn deep_coerce(c: &DeepCall, raw: &str) -> String {
        match (c.string, J::parse(raw)) {
            (Some(true), _) => J::Str(raw.into()).python(),
            (Some(false), Ok(j)) => j.python(),
            _ => crate::qwen4::chat::value(raw, &c.kinds).python(),
        }
    }
    /// The first tag-like suffix that may still decide how a value ends.
    /// Ordinary '<' characters are safe to emit; a possible DSML tag is held.
    fn deep_potential(s: &str, from: usize, to: usize) -> Option<usize> {
        s[from..to].match_indices('<').map(|(i, _)| from + i).find(|&at| {
            let tail = &s[at..to];
            [DEEP_OPEN, DEEP_PARAMETER, DEEP_CLOSE, DEEP_END, DEEP_CALLS_END].iter().any(|tag| tag.starts_with(tail) || tail.starts_with(tag))
        })
    }
    /// Feed DeepSeek DSML tags. `finalizing` is the whole parser's `whole=true`
    /// case: an unfinished value is decided from the available text now.
    fn deep_feed(&mut self, s: &str, out: &mut Vec<Piece>, finalizing: bool) {
        if let Some(c) = &mut self.deep_call {
            if c.done { return; }
            if c.stage == DeepStage::Value { c.value.push_str(s); } else { c.buf.push_str(s); }
        }
        'outer: loop {
            self.deep_open(out);
            let Some(c) = &mut self.deep_call else { return };
            if c.done { return; }
            match c.stage {
                DeepStage::BeforeInvoke => {
                    if let Some(at) = c.buf.find(DEEP_OPEN) {
                        c.buf.drain(..at + DEEP_OPEN.len());
                        c.stage = DeepStage::InvokeName;
                        continue 'outer;
                    }
                    let drop = c.buf.len() - Self::held_prefix(&c.buf, DEEP_OPEN);
                    c.buf.drain(..drop);
                    return;
                }
                DeepStage::InvokeName => {
                    let Some(at) = c.buf.find("\">") else {
                        if finalizing { c.done = true; }
                        return;
                    };
                    let name = c.buf[..at].to_string();
                    c.buf.drain(..at + 2);
                    c.name = Some(name.clone());
                    c.need_open = Some(name);
                    c.first_param = true;
                    c.stage = DeepStage::AfterInvoke;
                    continue 'outer;
                }
                DeepStage::AfterInvoke => {
                    let ws = c.buf.len() - c.buf.trim_start().len();
                    if ws > 0 { c.buf.drain(..ws); continue 'outer; }
                    if c.buf.starts_with(DEEP_PARAMETER) {
                        c.buf.drain(..DEEP_PARAMETER.len());
                        c.stage = DeepStage::ParamName;
                        continue 'outer;
                    }
                    if c.buf.starts_with(DEEP_END) {
                        c.buf.drain(..DEEP_END.len());
                        self.deep_close(out);
                        if self.one_call { return; }
                        continue 'outer;
                    }
                    if finalizing {
                        self.deep_close(out);
                        if self.one_call { return; }
                        continue 'outer;
                    }
                    if (c.buf.len() < DEEP_PARAMETER.len() && DEEP_PARAMETER.starts_with(&c.buf))
                        || (c.buf.len() < DEEP_END.len() && DEEP_END.starts_with(&c.buf))
                        || (c.buf.len() < DEEP_CALLS_END.len() && DEEP_CALLS_END.starts_with(&c.buf)) {
                        return;
                    }
                    c.stage = DeepStage::Junk;
                    return;
                }
                DeepStage::ParamName => {
                    let Some(at) = c.buf.find("\">") else {
                        if finalizing {
                            self.deep_close(out);
                            if self.one_call { return; }
                            continue 'outer;
                        }
                        return;
                    };
                    let head = c.buf[..at].to_string();
                    c.buf.drain(..at + 2);
                    let (key, text) = match head.split_once("\" string=\"") { Some((k, t)) => (k, Some(t == "true")), None => (head.as_str(), None) };
                    let schema = c.name.as_deref().and_then(|n| self.qwen.as_deref().and_then(|q| q.iter().find(|t| t.0 == n).map(|t| &t.1)));
                    let kinds = schema.map_or(vec![], |s| s.get("properties").and_then(|p| p.get(key)).map_or(vec![], |p| crate::qwen4::chat::kinds(p, s, 0)));
                    let streaming = text == Some(true) || (text.is_none() && kinds.len() == 1 && kinds[0] == "string");
                    let head = format!("{}{}: ", if c.first_param { "" } else { ", " }, crate::json::q(key));
                    c.first_param = false;
                    c.string = text;
                    c.kinds = kinds;
                    c.streaming = streaming;
                    c.value = std::mem::take(&mut c.buf);
                    c.sent = 0;
                    out.push(Piece::CallDelta { name: None, args: if streaming { head + "\"" } else { head }, end: false });
                    c.stage = DeepStage::Value;
                    continue 'outer;
                }
                DeepStage::Value => {
                    if finalizing {
                        // This is the whole parser's choice of the real closing
                        // tag, including its last-invoke-end recovery.
                        let end = c.value.match_indices(DEEP_CLOSE).map(|x| x.0).find(|&at| {
                            let t = c.value[at + DEEP_CLOSE.len()..].trim_start();
                            t.is_empty() || t.starts_with(DEEP_PARAMETER) || t.starts_with(DEEP_END)
                        });
                        let (end, after) = match end {
                            Some(at) => (at, at + DEEP_CLOSE.len()),
                            None => match c.value.rfind(DEEP_END) {
                                Some(at) => (at, at),
                                None => (c.value.len(), c.value.len()),
                            },
                        };
                        if c.streaming {
                            Self::deep_emit(c, end, out);
                            out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                        } else {
                            out.push(Piece::CallDelta { name: None, args: Self::deep_coerce(c, &c.value[..end]), end: false });
                        }
                        c.buf = c.value[after..].to_string();
                        c.value.clear();
                        c.sent = 0;
                        c.stage = DeepStage::AfterInvoke;
                        continue 'outer;
                    }
                    let mut search = c.sent;
                    loop {
                        let Some(rel) = c.value[search..].find(DEEP_CLOSE) else {
                            if c.streaming {
                                let end = Self::deep_potential(&c.value, c.sent, c.value.len()).unwrap_or(c.value.len());
                                Self::deep_emit(c, end, out);
                            }
                            return;
                        };
                        let at = search + rel;
                        let after = &c.value[at + DEEP_CLOSE.len()..];
                        let trimmed = after.trim_start();
                        let real = trimmed.starts_with(DEEP_PARAMETER) || trimmed.starts_with(DEEP_END);
                        let partial = |tag: &str| trimmed.len() < tag.len() && tag.starts_with(trimmed);
                        let wait = !real && (trimmed.is_empty() || partial(DEEP_PARAMETER) || partial(DEEP_END));
                        if real {
                            if c.streaming {
                                Self::deep_emit(c, at, out);
                                out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                            } else {
                                out.push(Piece::CallDelta { name: None, args: Self::deep_coerce(c, &c.value[..at]), end: false });
                            }
                            let rest = c.value[at + DEEP_CLOSE.len()..].to_string();
                            c.buf = rest;
                            c.value.clear();
                            c.sent = 0;
                            c.stage = DeepStage::AfterInvoke;
                            continue 'outer;
                        }
                        let before = Self::deep_potential(&c.value, c.sent, c.value.len().min(at));
                        if wait {
                            let end = before.unwrap_or(at);
                            if c.streaming { Self::deep_emit(c, end, out); }
                            return;
                        }
                        if let Some(at) = before {
                            // An earlier possible tag may still be the one the
                            // whole parser uses to recover an unfinished value.
                            if c.streaming { Self::deep_emit(c, at, out); }
                            return;
                        }
                        // This closing tag is value text, not the real close.
                        let end = at + DEEP_CLOSE.len();
                        if c.streaming { Self::deep_emit(c, end, out); }
                        search = end;
                    }
                }
                DeepStage::Junk => {
                    if finalizing {
                        self.deep_close(out);
                        if self.one_call { return; }
                        continue 'outer;
                    }
                    return;
                }
            }
        }
    }
    /// Finish a DeepSeek call. With no fragment sent, retain the old whole-call
    /// fallback; a cut-off streamed call stays open.
    fn deep_flush(&mut self, out: &mut Vec<Piece>, whole: bool, raw: &str) {
        let (active, done) = match self.deep_call.as_ref() {
            Some(c) => (c.started || c.need_open.is_some() || !matches!(c.stage, DeepStage::BeforeInvoke), c.done),
            None => return,
        };
        if done { if let Some(c) = &mut self.deep_call { c.reset(); } return; }
        if !active {
            if self.calls == 0 && !self.deep_streamed {
                let one = if self.one_call { 1 } else { usize::MAX };
                for (name, args) in crate::deepseek::chat::calls(raw, self.qwen.as_deref().unwrap_or(&[]), whole).into_iter().take(one) {
                    self.calls += 1;
                    out.push(Piece::Call { name, args });
                }
            }
            if let Some(c) = &mut self.deep_call { c.reset(); }
            return;
        }
        if !whole { if let Some(c) = &mut self.deep_call { c.reset(); } return; }
        self.deep_feed("", out, true);
        if let Some(c) = &mut self.deep_call { c.reset(); }
    }

    fn gemma_open(c: &mut GemmaCall, out: &mut Vec<Piece>) {
        if let Some(name) = c.need_open.take() {
            c.started = true;
            out.push(Piece::CallDelta { name: Some(name), args: "{".into(), end: false });
        }
    }
    /// Read a key without deciding an incomplete key is invalid. The returned
    /// byte count includes its colon; quoted keys have the whole reader's rules.
    fn gemma_key(s: &str) -> Result<Option<(String, usize)>, ()> {
        let mark = crate::gemma::chat::MARK;
        if s.is_empty() { return Ok(None); }
        if s.starts_with(mark) {
            let rest = &s[mark.len_utf8()..];
            let Some(at) = rest.find(mark) else { return Ok(None) };
            let key = rest[..at].to_string();
            let after = &rest[at + mark.len_utf8()..];
            let ws = after.len() - after.trim_start().len();
            let after = &after[ws..];
            if after.is_empty() { return Ok(None); }
            if !after.starts_with(':') { return Err(()); }
            return Ok(Some((key, mark.len_utf8() + at + mark.len_utf8() + ws + 1)));
        }
        let q = s.chars().next().unwrap();
        if q == '"' || q == '\'' {
            let rest = &s[q.len_utf8()..];
            let Some(at) = rest.find(q) else { return Ok(None) };
            let key = rest[..at].to_string();
            let after = &rest[at + q.len_utf8()..];
            let ws = after.len() - after.trim_start().len();
            let after = &after[ws..];
            if after.is_empty() { return Ok(None); }
            if !after.starts_with(':') { return Err(()); }
            return Ok(Some((key, q.len_utf8() + at + q.len_utf8() + ws + 1)));
        }
        for (i, c) in s.char_indices() {
            if c == ':' { return Ok(Some((s[..i].trim().to_string(), i + 1))); }
            if c == '}' || c == mark { return Err(()); }
        }
        Ok(None)
    }
    /// Feed Gemma's call syntax. `finalizing` is the whole parser's recovery
    /// case; a cut-off call is left open by `gemma_flush` instead.
    fn gemma_feed(&mut self, s: &str, out: &mut Vec<Piece>, finalizing: bool) {
        if let Some(c) = &mut self.gemma_call {
            if c.done { return; }
            if matches!(c.stage, GemmaStage::Nested | GemmaStage::PlainString) { c.value.push_str(s); } else { c.buf.push_str(s); }
        }
        loop {
            let Some(c) = &mut self.gemma_call else { return };
            if c.done { return; }
            match c.stage {
                GemmaStage::Header => {
                    let Some(at) = c.buf.find('{') else { return };
                    let raw_name = c.buf[..at].trim();
                    let name = raw_name.strip_prefix("call:").unwrap_or(raw_name).trim().to_string();
                    if name.is_empty() { c.done = true; return; }
                    c.buf.drain(..at + 1);
                    c.name = Some(name.clone());
                    c.need_open = Some(name);
                    c.first_param = true;
                    c.stage = GemmaStage::Object;
                }
                GemmaStage::Object => {
                    let ws = c.buf.len() - c.buf.trim_start().len();
                    if ws > 0 { c.buf.drain(..ws); }
                    if c.buf.is_empty() { return; }
                    if c.buf.starts_with('}') {
                        Self::gemma_open(c, out);
                        c.buf.drain(..1);
                        c.stage = GemmaStage::AfterObject;
                        continue;
                    }
                    match Self::gemma_key(&c.buf) {
                        Ok(Some((key, used))) => {
                            c.buf.drain(..used);
                            Self::gemma_open(c, out);
                            let head = format!("{}{}: ", if c.first_param { "" } else { ", " }, crate::json::q(&key));
                            c.first_param = false;
                            c.key = key;
                            out.push(Piece::CallDelta { name: None, args: head, end: false });
                            c.stage = GemmaStage::Value;
                        }
                        Ok(None) => return,
                        Err(()) => { c.done = true; return; }
                    }
                }
                GemmaStage::Value => {
                    let ws = c.buf.len() - c.buf.trim_start().len();
                    if ws > 0 { c.buf.drain(..ws); }
                    if c.buf.is_empty() { return; }
                    if c.buf.starts_with(crate::gemma::chat::MARK) {
                        c.buf.drain(..crate::gemma::chat::MARK.len_utf8());
                        out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                        c.stage = GemmaStage::String;
                    } else if c.buf.starts_with('{') || c.buf.starts_with('[') {
                        c.value = std::mem::take(&mut c.buf);
                        c.stage = GemmaStage::Nested;
                    } else {
                        let schema = c.name.as_deref().and_then(|n| self.qwen.as_deref().and_then(|q| q.iter().find(|t| t.0 == n).map(|t| &t.1)));
                        let root = schema.unwrap_or(&J::Null);
                        let property = schema.and_then(|s| s.get("properties")).and_then(|p| p.get(&c.key));
                        let kinds = property.map_or(vec![], |p| crate::qwen4::chat::kinds(p, root, 0));
                        if kinds.len() == 1 && kinds[0] == "string" {
                            c.value = std::mem::take(&mut c.buf);
                            c.sent = 0;
                            out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                            c.stage = GemmaStage::PlainString;
                        } else {
                            c.stage = GemmaStage::Scalar;
                        }
                    }
                }
                GemmaStage::String => {
                    let mark = crate::gemma::chat::MARK;
                    if let Some(at) = c.buf.find(mark) {
                        let content = c.buf[..at].to_string();
                        c.buf.drain(..at + mark.len_utf8());
                        if !content.is_empty() { out.push(Piece::CallDelta { name: None, args: Self::escaped(&content), end: false }); }
                        out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                        c.stage = GemmaStage::AfterValue;
                    } else {
                        let content = std::mem::take(&mut c.buf);
                        if !content.is_empty() { out.push(Piece::CallDelta { name: None, args: Self::escaped(&content), end: false }); }
                        return;
                    }
                }
                GemmaStage::Nested => {
                    let ready = finalizing || s.contains(['}', ']']) || c.value.chars().last().is_some_and(|c| matches!(c, '}' | ']'));
                    if !ready { return; }
                    let raw = std::mem::take(&mut c.value);
                    let schema = c.name.as_deref().and_then(|n| self.qwen.as_deref().and_then(|q| q.iter().find(|t| t.0 == n).map(|t| &t.1)));
                    let root = schema.unwrap_or(&J::Null);
                    let property = schema.and_then(|s| s.get("properties")).and_then(|p| p.get(&c.key));
                    if let Some((v, used)) = crate::gemma::chat::parse_value_prefix(&raw, property, root) {
                        c.buf = raw[used..].to_string();
                        out.push(Piece::CallDelta { name: None, args: v.python(), end: false });
                        c.stage = GemmaStage::AfterValue;
                    } else {
                        c.value = raw;
                        return;
                    }
                }
                GemmaStage::PlainString => {
                    let (at, start, trimmed_end, empty) = {
                        let at = c.value.find([',', '}', ']']);
                        let raw = &c.value[..at.unwrap_or(c.value.len())];
                        (at, c.value.len() - c.value.trim_start().len(), raw.trim_end().len(), at.is_some() && raw.trim().is_empty())
                    };
                    if empty { c.done = true; return; }
                    if c.sent < start { c.sent = start; }
                    if trimmed_end > c.sent {
                        let content = c.value[c.sent..trimmed_end].to_string();
                        out.push(Piece::CallDelta { name: None, args: Self::escaped(&content), end: false });
                        c.sent = trimmed_end;
                    }
                    if let Some(at) = at {
                        c.buf = c.value[at..].to_string();
                        c.value.clear();
                        c.sent = 0;
                        out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                        c.stage = GemmaStage::AfterValue;
                    } else {
                        return;
                    }
                }
                GemmaStage::Scalar => {
                    if !c.buf.contains([',', '}', ']']) { return; }
                    let raw = std::mem::take(&mut c.buf);
                    let schema = c.name.as_deref().and_then(|n| self.qwen.as_deref().and_then(|q| q.iter().find(|t| t.0 == n).map(|t| &t.1)));
                    let root = schema.unwrap_or(&J::Null);
                    let property = schema.and_then(|s| s.get("properties")).and_then(|p| p.get(&c.key));
                    if let Some((v, used)) = crate::gemma::chat::parse_value_prefix(&raw, property, root) {
                        c.buf = raw[used..].to_string();
                        out.push(Piece::CallDelta { name: None, args: v.python(), end: false });
                        c.stage = GemmaStage::AfterValue;
                    } else {
                        c.buf = raw;
                        c.done = true;
                        return;
                    }
                }
                GemmaStage::AfterValue => {
                    let ws = c.buf.len() - c.buf.trim_start().len();
                    if ws > 0 { c.buf.drain(..ws); }
                    if c.buf.is_empty() { return; }
                    if c.buf.starts_with(',') {
                        c.buf.drain(..1);
                        c.stage = GemmaStage::Object;
                    } else if c.buf.starts_with('}') {
                        c.buf.drain(..1);
                        c.stage = GemmaStage::AfterObject;
                    } else {
                        c.done = true;
                        return;
                    }
                }
                GemmaStage::AfterObject => { c.buf.clear(); return; }
            }
        }
    }
    fn gemma_close(&mut self, out: &mut Vec<Piece>) {
        let Some(c) = &mut self.gemma_call else { return };
        if c.done || c.stage != GemmaStage::AfterObject || !c.started { return; }
        c.done = true;
        self.calls += 1;
        out.push(Piece::CallDelta { name: None, args: "}".into(), end: true });
    }
    /// Finish a Gemma call. With no fragment sent, retain the whole-call
    /// fallback; a cut-off streamed call stays open.
    fn gemma_flush(&mut self, out: &mut Vec<Piece>, whole: bool, raw: &str) {
        if self.gemma_call.as_ref().is_some_and(|c| c.done && c.stage == GemmaStage::AfterObject && c.started) {
            if let Some(c) = &mut self.gemma_call { c.reset(); }
            return;
        }
        if whole {
            self.gemma_feed("", out, true);
            let empty = self.gemma_call.as_ref().is_some_and(|c| c.forced && !c.started && c.stage == GemmaStage::Object && c.first_param && c.buf.trim().is_empty());
            if empty {
                let c = self.gemma_call.as_mut().unwrap();
                Self::gemma_open(c, out);
                c.buf.clear();
                c.stage = GemmaStage::AfterObject;
            }
        } else {
            self.gemma_feed("", out, false);
        }
        // A complete root object is valid even without CALL_END; an unfinished
        // object remains open when the answer was cut off.
        if self.gemma_call.as_ref().is_some_and(|c| c.stage == GemmaStage::AfterObject && c.started && !c.done) { self.gemma_close(out); }
        if self.gemma_call.as_ref().is_some_and(|c| !c.started) {
            if let Some((name, args)) = crate::gemma::chat::call(raw, self.qwen.as_deref().unwrap_or(&[]), whole) {
                self.calls += 1;
                out.push(Piece::Call { name, args });
            }
        }
        if let Some(c) = &mut self.gemma_call { c.reset(); }
    }

    fn qwen_answer(&self) -> bool { self.qwen.is_some() && self.muse.is_none() && !self.deep && !self.gemma && !self.hy }
    fn qwen_open(&mut self, out: &mut Vec<Piece>) {
        if let Some(name) = self.qwen_call.as_mut().and_then(|c| c.need_open.take()) {
            if let Some(c) = &mut self.qwen_call { c.started = true; }
            out.push(Piece::CallDelta { name: Some(name), args: "{".into(), end: false });
        }
    }
    fn qwen_close(&mut self, out: &mut Vec<Piece>) {
        let Some(c) = &mut self.qwen_call else { return };
        c.started = false;
        c.stage = QwenStage::BeforeFunction;
        c.name = None;
        c.need_open = None;
        c.buf.clear();
        c.value.clear();
        c.sent = 0;
        c.first_param = true;
        c.kinds.clear();
        c.streaming = false;
        c.done = true;
        self.calls += 1;
        out.push(Piece::CallDelta { name: None, args: "}".into(), end: true });
    }
    /// The whole parser removes one line break at each edge of a value.
    fn qwen_value_text(v: &str) -> &str {
        let v = v.strip_prefix('\n').unwrap_or(v);
        v.strip_suffix('\n').unwrap_or(v)
    }
    /// The raw-byte end of that value, including a suppressed leading `\n`.
    fn qwen_value_end(v: &str) -> usize {
        (if v.starts_with('\n') { 1 } else { 0 }) + Self::qwen_value_text(v).len()
    }
    /// Send a raw value prefix, suppressing its one optional leading line break.
    fn qwen_emit(c: &mut QwenCall, end: usize, out: &mut Vec<Piece>) {
        if c.sent == 0 && c.value.starts_with('\n') { c.sent = 1; }
        if end > c.sent {
            out.push(Piece::CallDelta { name: None, args: Self::escaped(&c.value[c.sent..end]), end: false });
            c.sent = end;
        }
    }
    /// Feed Qwen4 tags. `finalizing` is the whole parser's `whole=true` case:
    /// an empty suffix after a closing tag, or an unfinished value, is decided now.
    fn qwen_feed(&mut self, s: &str, out: &mut Vec<Piece>, finalizing: bool) {
        const OPEN: &str = "<function=";
        const PARAMETER: &str = "<parameter=";
        const CLOSE: &str = "</parameter>";
        const END: &str = "</function>";
        if let Some(c) = &mut self.qwen_call {
            if c.done { return; }
            if c.stage == QwenStage::Value { c.value.push_str(s); } else { c.buf.push_str(s); }
        }
        'outer: loop {
            self.qwen_open(out);
            let Some(c) = &mut self.qwen_call else { return };
            if c.done { return; }
            match c.stage {
                QwenStage::BeforeFunction => {
                    if let Some(at) = c.buf.find(OPEN) {
                        c.buf.drain(..at + OPEN.len());
                        c.stage = QwenStage::FunctionName;
                        continue 'outer;
                    }
                    let drop = c.buf.len() - Self::held_prefix(&c.buf, OPEN);
                    c.buf.drain(..drop);
                    return;
                }
                QwenStage::FunctionName => {
                    let Some(at) = c.buf.find('>') else {
                        if finalizing { c.done = true; }
                        return;
                    };
                    let name = c.buf[..at].trim().to_string();
                    c.buf.drain(..at + 1);
                    if name.is_empty() { c.done = true; return; }
                    c.name = Some(name.clone());
                    c.need_open = Some(name);
                    c.first_param = true;
                    c.stage = QwenStage::AfterFunction;
                    continue 'outer;
                }
                QwenStage::AfterFunction | QwenStage::AfterParam => {
                    let ws = c.buf.len() - c.buf.trim_start().len();
                    if ws > 0 { c.buf.drain(..ws); continue 'outer; }
                    if c.buf.starts_with(PARAMETER) {
                        c.buf.drain(..PARAMETER.len());
                        c.stage = QwenStage::ParamName;
                        continue 'outer;
                    }
                    if c.buf.starts_with(END) {
                        self.qwen_close(out);
                        return;
                    }
                    if finalizing {
                        self.qwen_close(out);
                        return;
                    }
                    if (c.buf.len() < PARAMETER.len() && PARAMETER.starts_with(&c.buf))
                        || (c.buf.len() < END.len() && END.starts_with(&c.buf)) {
                        return;
                    }
                    c.stage = QwenStage::Junk;
                    return;
                }
                QwenStage::ParamName => {
                    let Some(at) = c.buf.find('>') else {
                        if finalizing { self.qwen_close(out); }
                        return;
                    };
                    let key = c.buf[..at].trim().to_string();
                    c.buf.drain(..at + 1);
                    let schema = c.name.as_deref().and_then(|n| self.qwen.as_deref().and_then(|q| q.iter().find(|t| t.0 == n).map(|t| &t.1)));
                    c.kinds = schema.map_or(vec![], |s| s.get("properties").and_then(|p| p.get(&key)).map_or(vec![], |p| crate::qwen4::chat::kinds(p, s, 0)));
                    let head = format!("{}{}: ", if c.first_param { "" } else { ", " }, crate::json::q(&key));
                    c.first_param = false;
                    c.streaming = c.kinds.len() == 1 && c.kinds[0] == "string";
                    out.push(Piece::CallDelta { name: None, args: if c.streaming { head + "\"" } else { head }, end: false });
                    c.value = std::mem::take(&mut c.buf);
                    c.sent = 0;
                    c.stage = QwenStage::Value;
                    continue 'outer;
                }
                QwenStage::Value => {
                    let mut search = c.sent;
                    loop {
                        let Some(rel) = c.value[search..].find(CLOSE) else {
                            if finalizing {
                                let end = {
                                    let trimmed = c.value.trim_end();
                                    let raw = trimmed.strip_suffix(END).unwrap_or(&c.value);
                                    Self::qwen_value_end(raw)
                                };
                                if c.streaming {
                                    Self::qwen_emit(c, end, out);
                                    out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                                } else {
                                    let trimmed = c.value.trim_end();
                                    let raw = trimmed.strip_suffix(END).unwrap_or(&c.value);
                                    let v = Self::qwen_value_text(raw);
                                    out.push(Piece::CallDelta { name: None, args: crate::qwen4::chat::value(v, &c.kinds).python(), end: false });
                                }
                                self.qwen_close(out);
                                return;
                            }
                            if c.streaming {
                                // A '<' may still become either tag. Holding all
                                // trailing whitespace also protects the one `\n`
                                // that the whole parser removes at the value's end.
                                let at = c.value.rfind('<').filter(|&at| at >= c.sent).unwrap_or(c.value.len());
                                let end = c.value[..at].trim_end().len();
                                Self::qwen_emit(c, end, out);
                            }
                            return;
                        };
                        let at = search + rel;
                        let after = &c.value[at + CLOSE.len()..];
                        let trimmed = after.trim_start();
                        let real = trimmed.starts_with(PARAMETER) || trimmed.starts_with(END) || (finalizing && trimmed.is_empty());
                        let wait = !finalizing && !real && (trimmed.is_empty() || (trimmed.len() < PARAMETER.len() && PARAMETER.starts_with(trimmed)) || (trimmed.len() < END.len() && END.starts_with(trimmed)));
                        if wait {
                            if c.streaming {
                                let end = c.value[..at].trim_end().len();
                                Self::qwen_emit(c, end, out);
                            }
                            return;
                        }
                        if real {
                            let end = Self::qwen_value_end(&c.value[..at]);
                            if c.streaming {
                                Self::qwen_emit(c, end, out);
                                out.push(Piece::CallDelta { name: None, args: "\"".into(), end: false });
                            } else {
                                let v = Self::qwen_value_text(&c.value[..at]);
                                out.push(Piece::CallDelta { name: None, args: crate::qwen4::chat::value(v, &c.kinds).python(), end: false });
                            }
                            c.value.drain(..at + CLOSE.len());
                            c.buf = std::mem::take(&mut c.value);
                            c.sent = 0;
                            c.stage = QwenStage::AfterParam;
                            continue 'outer;
                        }
                        // This closing tag is value text, not the real close.
                        let end = at + CLOSE.len();
                        if c.streaming { Self::qwen_emit(c, end, out); }
                        search = end;
                    }
                }
                QwenStage::Junk => {
                    if finalizing || c.buf.find(END).is_some() {
                        self.qwen_close(out);
                    }
                    return;
                }
            }
        }
    }
    /// Finish the held-back part of a Qwen4 call. With no fragment sent, keep
    /// the old whole-call fallback; a cut-off streamed call stays open.
    fn qwen_flush(&mut self, out: &mut Vec<Piece>, whole: bool, raw: &str) {
        let Some(c) = &mut self.qwen_call else { return };
        if c.done {
            c.reset();
            return;
        }
        if !c.started && c.need_open.is_none() {
            if let Some((name, args)) = crate::qwen4::chat::call(raw, self.qwen.as_deref().unwrap_or(&[]), whole) {
                self.calls += 1;
                out.push(Piece::Call { name, args });
            }
            c.reset();
            return;
        }
        if !whole {
            c.reset();
            return;
        }
        self.qwen_feed("", out, true);
        let close = self.qwen_call.as_ref().is_some_and(|c| !c.done && c.name.is_some() && !matches!(c.stage, QwenStage::FunctionName | QwenStage::BeforeFunction));
        if close {
            self.qwen_open(out);
            self.qwen_close(out);
        }
        if let Some(c) = &mut self.qwen_call { c.reset(); }
    }

    /// Whether this is the plain Tekken answer parser, rather than another family's tagged parser.
    fn tekken_answer(&self) -> bool { self.qwen.is_none() && self.muse.is_none() && !self.deep && !self.gemma && !self.hy }
    /// The name is complete at ARGS. Keep any thought before it until a fragment is actually sent.
    fn open_tekken(&mut self) {
        if !self.tekken_answer() || self.mode != Mode::Args || self.tekken_call.is_some() { return; }
        let raw = std::mem::take(&mut self.name);
        let name = raw.trim();
        if name.is_empty() { return; }
        let (thought, name) = self.tool_name(name);
        self.tekken_call = Some(TekkenCall { name: name.into(), thought, pending: String::new(), started: false });
    }
    /// Hand out everything except the last non-whitespace character. That character may be the
    /// outer closing brace; holding it lets the last fragment close the call without duplicating it.
    fn tekken_feed(&mut self, s: &str, out: &mut Vec<Piece>) {
        let Some(c) = &mut self.tekken_call else { return };
        c.pending.push_str(s);
        let leading = if c.started { 0 } else { c.pending.len() - c.pending.trim_start().len() };
        let content = &c.pending[leading..];
        // Non-object arguments keep the old whole-call fallback.
        if !c.started && !content.starts_with('{') { return; }
        let core = content.trim_end();
        if core.is_empty() { return; }
        let last = core.len() - core.chars().last().unwrap().len_utf8();
        if last == 0 { return; }
        let args = content[..last].to_string();
        let rest = content[last..].to_string();
        let name = if c.started { None } else { Some(c.name.clone()) };
        if !c.started { if let Some(thought) = c.thought.take() { out.push(Piece::Think(thought)); } }
        out.push(Piece::CallDelta { name, args, end: false });
        c.started = true;
        c.pending = rest;
    }
    /// Finish a call whose first fragment may already have been sent. An invalid
    /// cut-off call is left open; a valid one is closed here.
    fn end_tekken(&mut self, out: &mut Vec<Piece>, whole: bool) {
        let raw_valid = J::parse(&self.args).is_ok();
        let trimmed_valid = J::parse(self.args.trim()).is_ok();
        let valid = raw_valid || trimmed_valid;
        if !whole && !valid {
            // Do not send a successful end fragment for a cut-off call. Any
            // deltas already sent remain open in the consumer, whose terminal
            // status marks the call incomplete.
            self.tekken_call = None;
            self.mode = Mode::Text;
            self.args.clear();
            self.name.clear();
            return;
        }
        self.tekken_feed("", out);
        let Some(c) = self.tekken_call.take() else { return };
        self.mode = Mode::Text;
        let raw = std::mem::take(&mut self.args);
        if c.started {
            let tail = c.pending.trim_end().to_string();
            // The raw text is valid, or the model ended itself; the held tail
            // is the final fragment. A cut-off invalid call returned above.
            let args = tail;
            self.calls += 1;
            out.push(Piece::CallDelta { name: None, args, end: true });
        } else if let Some(thought) = c.thought { out.push(Piece::Think(thought)); }
        if !c.started && raw.trim().is_empty() {
            self.calls += 1;
            out.push(Piece::CallDelta { name: Some(c.name), args: "{".into(), end: false });
            out.push(Piece::CallDelta { name: None, args: "}".into(), end: true });
        } else if !c.started {
            self.push_call(&c.name, &raw, out);
        }
    }
    fn let_go(&mut self, out: &mut Vec<Piece>) { if !self.held.is_empty() { out.push(Piece::Text(std::mem::take(&mut self.held))); } }
    /// Ends a run of ordinary text before a control token.
    fn rest(&mut self, out: &mut Vec<Piece>) -> bool {
        if !self.bytes.is_empty() { let s = String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).into_owned(); if !self.add(&s, out) { return false; } }
        self.let_go(out);
        true
    }
    /// Hands out the tool call being written. `whole`: the model ended it itself.
    fn end_call(&mut self, out: &mut Vec<Piece>, whole: bool) {
        if self.tekken_answer() && self.mode == Mode::Args {
            self.open_tekken();
            if self.tekken_call.is_some() { self.end_tekken(out, whole); return; }
        }
        if self.mode == Mode::Tags {
            self.mode = Mode::Text;
            if self.muse.is_some() {
                // the call went out as fragments while it was written; only
                // what was held back is left. A call ended by the model is
                // completed from there; a cut-off call is left open.
                self.args.clear();
                self.muse_flush(out, whole);
                return;
            }
            let raw = std::mem::take(&mut self.args);
            if self.gemma { self.gemma_flush(out, whole, &raw); return; }
            if self.qwen_answer() {
                self.qwen_flush(out, whole, &raw);
                return;
            }
            if self.deep {
                self.deep_flush(out, whole, &raw);
                return;
            }
            if let Some((name, args)) = crate::qwen4::chat::call(&raw, self.qwen.as_deref().unwrap_or(&[]), whole) { self.calls += 1; out.push(Piece::Call { name, args }); }
            return;
        }
        if self.muse.is_some() || self.gemma || !matches!(self.mode, Mode::Name | Mode::Id | Mode::Args) { return; }
        let (name, args) = (std::mem::take(&mut self.name), std::mem::take(&mut self.args));
        let had_args = self.mode == Mode::Args;
        self.mode = Mode::Text;
        if !whole && J::parse(&args).is_err() { return; } // cut off in the middle
        let name = name.trim();
        if !had_args && name.starts_with(['[', '{']) {
            // older form: a JSON list of {"name", "arguments"}
            if let Ok(v) = J::parse(name) {
                let one = [v.clone()];
                for c in if let J::Arr(a) = &v { &a[..] } else { &one } {
                    let Some(n) = c.get("name").and_then(|n| n.str()) else { continue };
                    let a = match c.get("arguments") { Some(J::Str(s)) => s.clone(), Some(a) => a.python(), None => "{}".into() };
                    self.call(n, &a, out);
                }
            }
            return;
        }
        match name.find('{') { Some(i) if !had_args => self.call(name[..i].trim(), &name[i..], out), _ => self.call(name, &args, out) }
    }
    /// Split thought text before a tool name, as `call` did before fragments were introduced.
    fn tool_name<'a>(&self, name: &'a str) -> (Option<String>, &'a str) {
        if self.tools.iter().any(|t| t == name) { return (None, name); }
        // Made to call a tool at once, the model may think aloud first, right where the name belongs: "I'll look it up.get_weather"
        let word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
        let found = self.tools.iter().filter(|t| name.strip_suffix(t.as_str()).is_some_and(|b| !b.ends_with(word))).max_by_key(|t| t.len());
        if let Some(t) = found {
            let (thought, n) = name.split_at(name.len() - t.len());
            return (if thought.trim().is_empty() { None } else { Some(thought.trim().into()) }, n);
        }
        (None, name)
    }
    fn push_call(&mut self, name: &str, args: &str, out: &mut Vec<Piece>) {
        let args = args.trim();
        self.calls += 1;
        out.push(Piece::Call { name: name.into(), args: if args.is_empty() { "{}".into() } else { args.into() } });
    }
    fn call(&mut self, name: &str, args: &str, out: &mut Vec<Piece>) {
        if name.is_empty() { return; }
        let (thought, name) = self.tool_name(name);
        if let Some(thought) = thought { out.push(Piece::Think(thought)); }
        self.push_call(name, args, out);
    }
    /// The answer stopped without an end token (length limit or cancelled).
    pub fn finish(&mut self, out: &mut Vec<Piece>) { self.rest(out); if self.hy { self.hy_finish(out, false); self.mode = Mode::Text; } else { self.end_call(out, false); } }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(a: &mut Answer, toks: &[(u32, &[u8])]) -> (Vec<Piece>, bool) {
        let mut out = vec![];
        for &(id, b) in toks { if !a.token(id, b, id < 1000, &mut out) { return (out, false); } }
        (out, true)
    }
    const T: u32 = 5000;
    /// Feed DeepSeek text with its DSML control tokens, in small byte chunks.
    fn deep_feed(a: &mut Answer, raw: &str, p: &mut Vec<Piece>, chunk: usize) -> bool {
        let mut rest = raw;
        while let Some(at) = rest.find(crate::deepseek::chat::MARK) {
            for b in rest[..at].as_bytes().chunks(chunk) {
                if !a.token(T, b, false, p) { return false; }
            }
            if !a.token(tok::deepseek::DSML, b"", true, p) { return false; }
            rest = &rest[at + crate::deepseek::chat::MARK.len()..];
        }
        for b in rest.as_bytes().chunks(chunk) {
            if !a.token(T, b, false, p) { return false; }
        }
        true
    }
    /// Feed Gemma text with `~` standing for its QUOTE/MARK token.
    fn gemma_feed(a: &mut Answer, raw: &str, p: &mut Vec<Piece>, chunk: usize) -> bool {
        let mut rest = raw;
        while let Some(at) = rest.find('~') {
            for b in rest[..at].as_bytes().chunks(chunk) {
                if !a.token(T, b, false, p) { return false; }
            }
            if !a.token(tok::gemma::QUOTE, b"", true, p) { return false; }
            rest = &rest[at + 1..];
        }
        for b in rest.as_bytes().chunks(chunk) {
            if !a.token(T, b, false, p) { return false; }
        }
        true
    }

    /// Join fragments for assertions about the old whole-call result.
    fn joined(p: Vec<Piece>) -> Vec<Piece> {
        let mut out = vec![];
        let mut pending: Option<(String, String)> = None;
        for piece in p {
            match piece {
                Piece::CallDelta { name, args, end } => {
                    if let Some(name) = name {
                        if let Some((n, a)) = pending.take() { out.push(Piece::Call { name: n, args: a }); }
                        pending = Some((name, args));
                    } else if let Some((_, a)) = &mut pending { a.push_str(&args); }
                    if end { if let Some((n, a)) = pending.take() { out.push(Piece::Call { name: n, args: a }); } }
                }
                p => {
                    if let Some((n, a)) = pending.take() { out.push(Piece::Call { name: n, args: a }); }
                    out.push(p);
                }
            }
        }
        if let Some((n, a)) = pending { out.push(Piece::Call { name: n, args: a }); }
        out
    }
    #[test] fn answers_of_gemma() {
        use tok::gemma::*;
        let of = |think| Answer::gemma(&Start::Text, vec!["STOP".into()], false, vec![], vec![], think);
        let go = |a: &mut Answer, toks: &[(u32, &str)]| { let mut out = vec![]; let mut on = true; for &(id, b) in toks { if !a.token(id, b.as_bytes(), id < 107, &mut out) { on = false; break; } } (out, on) };
        let (th, tx) = (|s: &str| Piece::Think(s.into()), |s: &str| Piece::Text(s.into()));
        // the channel's name is no part of the thought, also when it comes in pieces
        let mut a = of(false);
        let (p, on) = go(&mut a, &[(CHANNEL, ""), (T, "thou"), (T, "ght\nhm"), (T, "m"), (CHANNEL_END, ""), (T, "\n Ok"), (T, "."), (TURN_END, "")]);
        assert_eq!((p, on, a.ended), (vec![th("hm"), th("m"), tx("Ok"), tx(".")], false, true));
        // an empty thought, then a call, after which it waits for the result
        let mut a = of(false);
        let (p, on) = go(&mut a, &[(CHANNEL, ""), (T, "thought\n"), (CHANNEL_END, ""), (T, "Look."), (CALL, ""), (T, "call:f{a:"), (QUOTE, ""), (T, "x, }"), (QUOTE, ""), (T, ",n:2}"), (CALL_END, ""), (RESULT, "")]);
        assert_eq!((joined(p), on, a.ended, a.calls), (vec![tx("Look."), Piece::Call { name: "f".into(), args: r#"{"a": "x, }", "n": 2}"#.into() }], false, true, 1));
        // the prompt may have begun the thought already; one that is cut off is still a thought, a call that is cut off is none
        let mut a = of(true);
        assert_eq!(go(&mut a, &[(T, "on it"), (CHANNEL_END, ""), (T, "a STOP b")]), (vec![th("on it"), tx("a ")], false));
        let mut a = of(true);
        let (mut p, _) = go(&mut a, &[(T, "x"), (CHANNEL_END, ""), (CALL, ""), (T, "call:f{a:"), (QUOTE, ""), (T, "un")]);
        a.finish(&mut p);
        assert!(p.contains(&th("x")));
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert_eq!(a.calls, 0);
    }
    #[test] fn gemma_streams_calls() {
        use tok::gemma::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"},"on":{"type":"boolean"},"tags":{"type":"array"},"who":{"type":"object","properties":{"k":{"type":"string"}}}}}"#).unwrap())];
        let raw = "call:f{path:~a·b~,n:12,on:true,tags:[1,~a~],who:{k:~v~}}";
        let whole = raw.replace('~', &crate::gemma::chat::MARK.to_string());
        let (name, args) = crate::gemma::chat::call(&whole, &schemas, true).unwrap();
        let mut a = Answer::gemma(&Start::Text, vec![], false, vec!["f".into()], schemas, false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        let split = raw.find("a·b").unwrap() + "a·b".len();
        assert!(gemma_feed(&mut a, &raw[..split], &mut p, 1));
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert!(gemma_feed(&mut a, &raw[split..], &mut p, 1));
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name, args }]);
        assert_eq!(a.calls, 1);
    }
    #[test] fn gemma_streaming_matches_whole_parser() {
        use tok::gemma::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"},"on":{"type":"boolean"},"off":{"type":"boolean"},"no":{"type":"null"},"x":{"type":"number"},"list":{"type":"array"},"deep":{"type":"object","properties":{"s":{"type":"string"}}}}}"#).unwrap())];
        let check = |raw: &str| {
            let whole = raw.replace('~', &crate::gemma::chat::MARK.to_string());
            let (name, args) = crate::gemma::chat::call(&whole, &schemas, true).unwrap();
            for chunk in [1, 3, 7] {
                let mut a = Answer::gemma(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
                let mut p = vec![];
                assert!(a.token(CALL, b"", true, &mut p));
                assert!(gemma_feed(&mut a, raw, &mut p, chunk), "{raw:?} in {chunk}-byte chunks");
                assert!(a.token(CALL_END, b"", true, &mut p));
                assert_eq!(joined(p), vec![Piece::Call { name: name.clone(), args: args.clone() }], "{raw:?} in {chunk}-byte chunks");
            }
        };
        for raw in [
            "call:f{}",
            "call:f{path:~a, {b}: \"c\"~,n:12}",
            "call:f{on:true,off:false,no:null,x:-1.5e3}",
            "call:f{list:[1,~a~,[],{k:~v~}],deep:{s:12}}",
            "call:f{ ~a b~: ~x~, \"c\":1, 'd':2 }",
            "call:f{path:plain/text.rs}",
            "call:f{path:  plain · text  }",
            "call:f{path:~~}",
            "call:f{,a:1}",
            "call:f{a:1,,b:2}",
        ] { check(raw); }
    }
    #[test] fn gemma_duplicate_forced_and_one_call() {
        use tok::gemma::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"}}}"#).unwrap())];
        let raw = "call:f{n:1,n:2}";
        let mut a = Answer::gemma(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        assert!(gemma_feed(&mut a, raw, &mut p, 2));
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{\"n\": 1, \"n\": 2}".into() }]);
        let whole = raw.replace('~', &crate::gemma::chat::MARK.to_string());
        assert_eq!(crate::gemma::chat::call(&whole, &schemas, true).unwrap().1, "{\"n\": 2}");
        // A forced call with no argument tokens still produces an empty object.
        let mut a = Answer::gemma(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 1);
        // A cut-off forced call that has sent fragments stays open.
        let mut a = Answer::gemma(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(gemma_feed(&mut a, "path:~unfin", &mut p, 2));
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        a.finish(&mut p);
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert_eq!(a.calls, 0);
        // one_call stops at the first Gemma call.
        let mut a = Answer::gemma(&Start::Text, vec![], true, vec!["f".into()], schemas, false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        assert!(gemma_feed(&mut a, "call:f{}", &mut p, 2));
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert!(!a.token(CALL, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 1);
    }

    #[test] fn gemma_finish_forced_name_and_multiple_calls() {
        use tok::gemma::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"n":{"type":"integer"}}}"#).unwrap())];
        // A complete root object is valid on finish even without CALL_END.
        let mut a = Answer::gemma(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        assert!(gemma_feed(&mut a, "call:f{n:3}", &mut p, 2));
        a.finish(&mut p);
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{\"n\": 3}".into() }]);
        assert_eq!(a.calls, 1);
        // ToolName starts with call: already in the raw record.
        let mut a = Answer::gemma(&Start::ToolName, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(gemma_feed(&mut a, "f{n:4}", &mut p, 2));
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{\"n\": 4}".into() }]);
        // Unknown names remain valid and use the whole reader without a schema.
        let mut a = Answer::gemma(&Start::Text, vec![], false, vec![], vec![], false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        assert!(gemma_feed(&mut a, "call:unknown{x:~a~}", &mut p, 1));
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "unknown".into(), args: "{\"x\": \"a\"}".into() }]);
        // Separate CALL tokens allow multiple calls when one_call is false.
        let mut a = Answer::gemma(&Start::Text, vec![], false, vec!["f".into()], schemas, false);
        let mut p = vec![];
        for raw in ["call:f{}", "call:f{n:2}"] {
            assert!(a.token(CALL, b"", true, &mut p));
            assert!(gemma_feed(&mut a, raw, &mut p, 2));
            assert!(a.token(CALL_END, b"", true, &mut p));
        }
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }, Piece::Call { name: "f".into(), args: "{\"n\": 2}".into() }]);
        assert_eq!(a.calls, 2);
    }
    #[test] fn gemma_plain_string_streams_before_its_close() {
        use tok::gemma::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"}}}"#).unwrap())];
        let mut a = Answer::gemma(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(gemma_feed(&mut a, "path:plain·text", &mut p, 1));
        let streamed: String = p.iter().filter_map(|x| if let Piece::CallDelta { args, .. } = x { Some(args.as_str()) } else { None }).collect();
        assert!(streamed.contains("plain·text"));
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert!(gemma_feed(&mut a, "}", &mut p, 1));
        assert!(a.token(CALL_END, b"", true, &mut p));
        let whole = "call:f{path:plain·text}";
        let (_, args) = crate::gemma::chat::call(whole, &schemas, true).unwrap();
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args }]);
    }

    #[test] fn gemma_malformed_recovery_does_not_duplicate_fallback() {
        use tok::gemma::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"}}}"#).unwrap())];
        // Before any fragment, retain the whole parser's raw recovery.
        let mut a = Answer::gemma(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        assert!(gemma_feed(&mut a, "call:f{pa", &mut p, 2));
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{pa".into() }]);
        assert_eq!(a.calls, 1);
        // After fragments, never append a second whole call or close a partial one.
        let mut a = Answer::gemma(&Start::Text, vec![], false, vec!["f".into()], schemas, false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        assert!(gemma_feed(&mut a, "call:f{path:~unfin", &mut p, 2));
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert!(!p.iter().any(|x| matches!(x, Piece::Call { .. })));
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert_eq!(a.calls, 0);
    }

    #[test] fn calls_and_thoughts() {
        let mut a = Answer::new(&Start::Text, vec![], false, vec![]);
        let (p, go) = run(&mut a, &[(tok::THINK, b""), (T, b"hm"), (tok::THINK_END, b""), (T, b"Ok."), (tok::CALLS, b""), (T, b"re"), (T, b"ad"), (tok::ARGS, b""), (T, b"{\"a\":"), (T, b" 1}"),
            (tok::CALLS, b""), (T, b"ls"), (tok::ARGS, b""), (tok::EOS, b"")]);
        assert!(!go);
        assert_eq!(joined(p), vec![Piece::Think("hm".into()), Piece::Text("Ok.".into()), Piece::Call { name: "read".into(), args: "{\"a\": 1}".into() }, Piece::Call { name: "ls".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 2);
    }
    #[test] fn qwen_answers() {
        use tok::qwen::*;
        let schemas = vec![("ls".to_string(), J::parse(r#"{"properties": {"n": {"type": "integer"}}}"#).unwrap())];
        let mut a = Answer::qwen(&Start::Text, vec![], false, vec!["ls".into()], schemas.clone(), true);
        let mut p = vec![];
        for (id, b) in [(T, &b"hm"[..]), (THINK_END, b""), (T, b"\n\n"), (T, b" Ok."), (CALL, b""), (T, b"\n<function=l"), (T, b"s>\n<parameter=n>\n3\n</parameter>\n</function>\n"), (CALL_END, b""), (T, b"\n"), (CALL, b""), (T, b"\n<function=ls>\n</function>\n"), (CALL_END, b"")] { assert!(a.token(id, b, id >= END_OF_TEXT, &mut p)); }
        assert!(!a.token(END, b"", true, &mut p) && a.ended);
        assert_eq!(joined(p), vec![Piece::Think("hm".into()), Piece::Text("Ok.".into()), Piece::Call { name: "ls".into(), args: "{\"n\": 3}".into() }, Piece::Call { name: "ls".into(), args: "{}".into() }]);
        let mut a = Answer::qwen(&Start::ToolName, vec![], false, vec!["ls".into()], schemas, false);
        let mut p = vec![];
        a.token(T, b"\n<function=ls>\n</function>\n", false, &mut p); a.token(CALL_END, b"", true, &mut p);
        assert_eq!(joined(p), vec![Piece::Call { name: "ls".into(), args: "{}".into() }]);
    }
    #[test] fn qwen_streams_tagged_calls() {
        use tok::qwen::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"},"on":{"type":"boolean"},"tags":{"type":"array"},"who":{"type":"object"}}}"#).unwrap())];
        let raw = "\n<function=f>\n<parameter=path>\n\n  a·b</parameter> b\n\n</parameter>\n<parameter=n>\n12\n</parameter>\n<parameter=on>\nTrue\n</parameter>\n<parameter=tags>[1, \"a\"]</parameter>\n<parameter=who>{\"a\": 1}</parameter>\n</function>\n";
        let mut a = Answer::qwen(&Start::ToolName, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        // Stop after the UTF-8 value: its fragments must precede the close tag.
        let split = raw.find("a·b").unwrap() + "a·b".len();
        for chunk in raw.as_bytes()[..split].chunks(3) { assert!(a.token(T, chunk, false, &mut p)); }
        let streamed: String = p.iter().filter_map(|x| if let Piece::CallDelta { args, .. } = x { Some(args.as_str()) } else { None }).collect();
        assert!(streamed.contains("a·b") && !p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        for chunk in raw.as_bytes()[split..].chunks(3) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(a.token(CALL_END, b"", true, &mut p));
        let want = crate::qwen4::chat::call(raw, &schemas, true).unwrap().1;
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: want }]);
        assert_eq!(a.calls, 1);
    }
    #[test] fn qwen_streaming_matches_the_whole_parser() {
        use tok::qwen::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"},"on":{"type":"boolean"},"tags":{"type":"array"},"who":{"type":"object"},"or":{"anyOf":[{"type":"string"},{"type":"null"}]}},"$defs":{"who":{"type":"object"}}}"#).unwrap())];
        let check = |raw: &str| {
            let mut a = Answer::qwen(&Start::ToolName, vec![], false, vec!["f".into()], schemas.clone(), false);
            let mut p = vec![];
            for b in raw.as_bytes() { assert!(a.token(T, std::slice::from_ref(b), false, &mut p), "byte {b:?} in {raw:?}"); }
            assert!(a.token(CALL_END, b"", true, &mut p));
            let (name, args) = crate::qwen4::chat::call(raw, &schemas, true).unwrap();
            assert_eq!(joined(p), vec![Piece::Call { name, args }], "{raw:?}");
        };
        check("\n<function=f>\n<parameter=path>\n12\n</parameter>\n<parameter=n>\n12\n</parameter>\n<parameter=on>\nTrue\n</parameter>\n</function>\n");
        check("<function=f><parameter=tags>[1, \"a\"]</parameter><parameter=who>{\"a\": 1}</parameter><parameter=or>null</parameter></function>");
        check("\n<function=f>\n<parameter=path>\n\n  a</parameter> b\n\n</parameter>\n</function>\n");
        check("\n<function=f>\n<parameter=other>\n{\"k\": 2}\n</parameter>\n<parameter=more>\nplain\n</parameter>\n</function>");
        check("<function=f><parameter=path>abc");
        check("<function=f><parameter=path>abc\n</function>\n");
        check("<function=f></function>");
        for value in ["", "\n", "\n\n", "abc\n", "abc\n\n", "\nabc", "\nabc\n", "\r\nabc\r\n", "a < b", "q\\\"\t\u{1}·😀"] {
            check(&format!("<function=f><parameter=path>{value}</parameter></function>"));
        }
        // A partial next tag is value text when the whole parser finalizes.
        check("<function=f><parameter=path>a</parameter><param");
    }

    #[test] fn qwen_forced_and_cut_off_streams() {
        use tok::qwen::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"}}}"#).unwrap())];
        let mut a = Answer::qwen(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        for chunk in b"<parameter=path>\nunfin".chunks(3) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        a.finish(&mut p);
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert_eq!(a.calls, 0);
        // A forced call with no argument tokens still produces an empty object.
        let mut a = Answer::qwen(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(!a.token(END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 1);
        // With no fragment sent, a length-limited forced call is dropped.
        let mut a = Answer::qwen(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas, false);
        let mut p = vec![];
        a.finish(&mut p);
        assert!(p.is_empty() && a.calls == 0);
    }
    #[test] fn qwen_duplicate_parameters_keep_stream_order() {
        use tok::qwen::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"n":{"type":"integer"}}}"#).unwrap())];
        let raw = "<function=f><parameter=n>1</parameter><parameter=n>2</parameter></function>";
        let mut a = Answer::qwen(&Start::ToolName, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        for chunk in raw.as_bytes().chunks(2) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{\"n\": 1, \"n\": 2}".into() }]);
        assert_eq!(crate::qwen4::chat::call(raw, &schemas, true).unwrap().1, "{\"n\": 2}");
        assert_eq!(a.calls, 1);
    }
    #[test] fn qwen_one_call_and_no_call_fallback() {
        use tok::qwen::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{}}"#).unwrap())];
        let mut a = Answer::qwen(&Start::Text, vec![], true, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(a.token(CALL, b"", true, &mut p));
        for chunk in b"<function=f></function>".chunks(2) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert!(!a.token(CALL, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 1);
        let mut a = Answer::qwen(&Start::ToolName, vec![], false, vec!["f".into()], schemas, false);
        let mut p = vec![];
        for chunk in b"no call".chunks(2) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(a.token(CALL_END, b"", true, &mut p));
        assert!(p.is_empty() && a.calls == 0);
    }

    #[test] fn deepseek_answers() {
        use tok::deepseek::*;
        let schemas = vec![("ls".to_string(), J::parse(r#"{"properties": {"n": {"type": "integer"}}}"#).unwrap())];
        let say = |a: &mut Answer, t: &[(u32, &str)]| { let mut p = vec![]; let mut go = true; for &(id, b) in t { go = a.token(id, b.as_bytes(), !(3..USUAL_END).contains(&id), &mut p); if !go { break; } } (p, go) };
        const M: (u32, &str) = (DSML, "");
        let call = [(T, "<"), M, (T, " invoke name=\"ls"), (T, "\">\n<"), M, (T, " parameter name=\"n\" string=\"false\">3</"), M, (T, " parameter"), (T, ">\n</"), M, (T, " invoke"), (T, ">\n")];
        let mut all = vec![(T, "hm"), (THINK_END, ""), (T, "a <"), (T, " b"), (T, ".\n\n"), (T, "<"), M, (T, " calls>\n")];
        all.extend(call); all.extend(call); all.extend([(T, "</"), M, (T, " calls"), (T, ">"), (END, "")]);
        let ls = Piece::Call { name: "ls".into(), args: "{\"n\": 3}".into() };
        let mut a = Answer::deepseek(&Start::Text, vec![], false, vec!["ls".into()], schemas.clone(), true);
        let (p, go) = say(&mut a, &all);
        assert!(!go);
        assert_eq!(joined(p), vec![Piece::Think("hm".into()), Piece::Text("a".into()), Piece::Text(" < b".into()), Piece::Text(".".into()), ls.clone(), ls.clone()]);
        assert!(a.ended && a.calls == 2);
        // one call is enough; a forced one has begun already
        let mut a = Answer::deepseek(&Start::Text, vec![], true, vec!["ls".into()], schemas.clone(), true);
        let (p, _) = say(&mut a, &all);
        assert_eq!(joined(p), vec![Piece::Think("hm".into()), Piece::Text("a".into()), Piece::Text(" < b".into()), Piece::Text(".".into()), ls.clone()]);
        let mut a = Answer::deepseek(&Start::ToolName, vec![], true, vec!["ls".into()], schemas.clone(), false);
        assert_eq!(joined(say(&mut a, &call).0), vec![ls]);
        let mut a = Answer::deepseek(&Start::Text, vec![], false, vec![], vec![], false);
        assert_eq!(say(&mut a, &[(T, "1 <"), (END, "")]), (vec![Piece::Text("1".into()), Piece::Text(" <".into())], false));
    }
    #[test] fn who_decides_about_thoughts() {
        for (b, want) in [(r#"{"messages":[{"role":"user","content":"Reasoning effort: low"}],"max_tokens":9}"#, true), (r#"{"reasoning_effort":"low"}"#, false), (r#"{"reasoning":{"effort":"low"}}"#, false), (r#"{"reasoning":{"summary":"auto"}}"#, true),
            (r#"{"chat_template_kwargs":{"reasoning_effort":"xhigh"}}"#, false), (r#"{"chat_template_kwargs":{"enable_thinking":false}}"#, false), (r#"{"enable_thinking":true}"#, true), (r#"{"thinking_budget_tokens":-1}"#, false),
            (r#"{"reasoning_budget_tokens":100}"#, false), (r#"{"messages":[{"role":"system","content":"Reasoning Effort: 32"}]}"#, false)] { assert_eq!(thoughts_open(&J::parse(b).unwrap()), want, "{b}"); }
        assert_eq!([1, 64, 100, 1024, 1280, 4096, 32768].map(thoughts_until), [0, 0, 36, 768, 960, 3072, 31744]);
    }
    #[test] fn deepseek_streams_tagged_calls() {
        use tok::deepseek::*;
        use crate::deepseek::chat::MARK;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"},"on":{"type":"boolean"},"tags":{"type":"array"},"who":{"type":"object"},"other":{"type":"string"}}}"#).unwrap())];
        let raw = format!("<{MARK} calls>\n<{MARK} invoke name=\"f\">\n<{MARK} parameter name=\"path\" string=\"true\">  a·b</{MARK} parameter> b</{MARK} parameter>\n<{MARK} parameter name=\"n\" string=\"false\">12</{MARK} parameter>\n<{MARK} parameter name=\"on\" string=\"false\">True</{MARK} parameter>\n<{MARK} parameter name=\"tags\" string=\"false\">[1, \"a\"]</{MARK} parameter>\n<{MARK} parameter name=\"who\" string=\"false\">{{\"a\": 1}}</{MARK} parameter>\n<{MARK} parameter name=\"other\">7</{MARK} parameter>\n</{MARK} invoke>\n</{MARK} calls>");
        let want = crate::deepseek::chat::calls(&raw, &schemas, true);
        assert_eq!(want.len(), 1);
        let mut a = Answer::deepseek(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        let split = raw.find("a·b").unwrap() + "a·b".len();
        assert!(deep_feed(&mut a, &raw[..split], &mut p, 1));
        let streamed: String = p.iter().filter_map(|x| if let Piece::CallDelta { args, .. } = x { Some(args.as_str()) } else { None }).collect();
        assert!(streamed.contains("a·b") && !p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert!(deep_feed(&mut a, &raw[split..], &mut p, 1));
        assert!(!a.token(END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: want[0].1.clone() }]);
        assert_eq!(a.calls, 1);
    }

    #[test] fn deepseek_streaming_matches_whole_parser() {
        use tok::deepseek::*;
        use crate::deepseek::chat::MARK;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"},"maybe":{"anyOf":[{"type":"string"},{"type":"null"}]}}}"#).unwrap())];
        let block = |body: &str| format!("<{MARK} calls>\n<{MARK} invoke name=\"f\">\n{}\n</{MARK} invoke>\n</{MARK} calls>", body.replace('~', MARK));
        let check = |raw: String| {
            let want = crate::deepseek::chat::calls(&raw, &schemas, true);
            let mut a = Answer::deepseek(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
            let mut p = vec![];
            assert!(deep_feed(&mut a, &raw, &mut p, 1), "{raw}");
            assert!(!a.token(END, b"", true, &mut p), "{raw}");
            let expected = want.into_iter().map(|(name, args)| Piece::Call { name, args }).collect::<Vec<_>>();
            assert_eq!(joined(p), expected, "{raw}");
        };
        check(block("<~ parameter name=\"path\" string=\"true\">a < b · 😀\n</~ parameter>"));
        check(block("<~ parameter name=\"path\" string=\"true\">a</~ invoke> b</~ parameter>"));
        check(block("<~ parameter name=\"path\" string=\"true\">a</~ parameter> b</~ parameter>"));
        check(block("<~ parameter name=\"path\" string=\"true\">abc</~ parameter><~ param"));
        check(block("<~ parameter name=\"n\" string=\"false\">{\"a\": 1}</~ parameter>"));
        check(block("<~ parameter name=\"maybe\">null</~ parameter>"));
        // With no parameter close, the whole parser recovers at the last invoke end.
        check(format!("<{MARK} calls>\n<{MARK} invoke name=\"f\">\n<{MARK} parameter name=\"path\" string=\"true\">abc</{MARK} invoke>\n</{MARK} calls>"));
        check(format!("<{MARK} calls>\n<{MARK} invoke name=\"f\">\n<{MARK} parameter name=\"path\" string=\"true\">abc</{MARK} invoke> def</{MARK} parameter> x\n</{MARK} calls>"));
    }

    #[test] fn deepseek_forced_duplicate_and_one_call_streams() {
        use tok::deepseek::*;
        use crate::deepseek::chat::MARK;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"},"n":{"type":"integer"}}}"#).unwrap())];
        // A forced call with no argument tokens still produces an empty object.
        let mut a = Answer::deepseek(&Start::ToolArgs("f".into()), vec![], true, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(!deep_feed(&mut a, &format!("</{MARK} invoke>"), &mut p, 2));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 1);
        // A cut-off forced call that has sent fragments stays open.
        let mut a = Answer::deepseek(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(deep_feed(&mut a, &format!("<{MARK} parameter name=\"path\" string=\"true\">unfin"), &mut p, 2));
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        a.finish(&mut p);
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert_eq!(a.calls, 0);
        // Duplicate names stay in occurrence order, unlike the whole parser.
        let raw = format!("<{MARK} calls>\n<{MARK} invoke name=\"f\">\n<{MARK} parameter name=\"n\" string=\"false\">1</{MARK} parameter>\n<{MARK} parameter name=\"n\" string=\"false\">2</{MARK} parameter>\n</{MARK} invoke>\n</{MARK} calls>");
        let mut a = Answer::deepseek(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(deep_feed(&mut a, &raw, &mut p, 2));
        assert!(!a.token(END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{\"n\": 1, \"n\": 2}".into() }]);
        assert_eq!(crate::deepseek::chat::calls(&raw, &schemas, true)[0].1, "{\"n\": 2}");
        // one_call stops at the first invoke even when both arrive in one token.
        let raw = format!("<{MARK} invoke name=\"f\">\n</{MARK} invoke>\n<{MARK} invoke name=\"f\">\n</{MARK} invoke>\n</{MARK} calls>");
        let mut a = Answer::deepseek(&Start::ToolName, vec![], true, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(!a.token(T, raw.as_bytes(), false, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 1);
        // Without one_call, both invokes in the same input chunk are emitted.
        let mut a = Answer::deepseek(&Start::ToolName, vec![], false, vec!["f".into()], schemas, false);
        let mut p = vec![];
        assert!(a.token(T, raw.as_bytes(), false, &mut p));
        assert!(!a.token(END, b"", true, &mut p));
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }, Piece::Call { name: "f".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 2);
    }

    #[test] fn muse_answers() {
        use tok::muse::*;
        let schemas = vec![("ls".to_string(), J::parse(r#"{"properties": {"n": {"type": "integer"}}}"#).unwrap())];
        let say = |a: &mut Answer, t: &[(u32, &[u8])]| { let mut p = vec![]; let mut go = true; for &(id, b) in t { go = a.token(id, b, id >= BEGIN, &mut p); if !go { break; } } (p, go) };
        let mut a = Answer::muse(&Start::Text, vec![], false, vec!["ls".into()], schemas.clone(), false);
        let call = &b"<atem:function_calls>\n<atem:invoke name=\"ls\">\n<atem:parameter name=\"n\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"[..];
        let (p, go) = say(&mut a, &[(T, b" to"), (T, b"=self"), (MESSAGE, b""), (T, b"hm"), (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=commentary"), (MESSAGE, b""), (T, b"Ok."), (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=ls"), (MESSAGE, b""), (T, call),
            (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=user"), (MESSAGE, b""), (T, b"Done"), (END_OF_TURN, b"")]);
        assert!(!go && a.ended);
        // the call went out as fragments while it was written
        let deltas: Vec<&Piece> = p.iter().filter(|x| matches!(x, Piece::CallDelta { .. })).collect();
        let (mut name, mut args) = (String::new(), String::new());
        for d in &deltas { if let Piece::CallDelta { name: n, args: a, .. } = d { if let Some(n) = n { name = n.clone(); } args += a; } }
        assert_eq!((name, args), ("ls".into(), "{\"n\": 3}".into()));
        assert_eq!(p.iter().filter(|x| !matches!(x, Piece::CallDelta { .. })).collect::<Vec<_>>(), vec![&Piece::Think("hm".into()), &Piece::Text("Ok.".into()), &Piece::Text("\n\n".into()), &Piece::Text("Done".into())]);
        let mut a = Answer::muse(&Start::ToolArgs("ls".into()), vec![], true, vec!["ls".into()], schemas.clone(), true);
        let (p, go) = say(&mut a, &[(T, b"</atem:invoke>\n</atem:function_calls>"), (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=ls"), (MESSAGE, b""), (T, call)]);
        assert!(!go);
        let deltas: Vec<&Piece> = p.iter().filter(|x| matches!(x, Piece::CallDelta { .. })).collect();
        let (mut name, mut args) = (String::new(), String::new());
        for d in &deltas { if let Piece::CallDelta { name: n, args: a, .. } = d { if let Some(n) = n { name = n.clone(); } args += a; } }
        assert_eq!((name, args), ("ls".into(), "{}".into()));
        let mut a = Answer::muse(&Start::Text, vec![], false, vec![], vec![], true);
        assert_eq!(say(&mut a, &[(T, b"Hi"), (END_OF_MESSAGE, b""), (START, b""), (T, b"user"), (MESSAGE, b"")]), (vec![Piece::Text("Hi".into())], false));
    }
    #[test] fn muse_streaming_write() {
        use tok::muse::*;
        let schemas = vec![("write".to_string(), J::parse(r#"{"properties": {"path": {"type": "string"}, "content": {"type": "string"}, "n": {"type": "integer"}}}"#).unwrap())];
        let mut a = Answer::muse(&Start::Text, vec![], false, vec!["write".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(a.token(T, b" to=write", false, &mut p));
        assert!(a.token(MESSAGE, b"", true, &mut p));
        let raw = "<atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a·b.rs</atem:parameter>\n<atem:parameter name=\"content\">fn x() {\n    // </atem:parameter> inside\n    let s = \"q\\\\\";\n}</atem:parameter>\n<atem:parameter name=\"n\">42</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        // feed a few bytes at a time, as tokens arrive
        for chunk in raw.as_bytes().chunks(7) { assert!(a.token(T, chunk, false, &mut p), "chunk {chunk:?}"); }
        // fragments went out while the call was still being written
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        assert!(a.token(END_OF_MESSAGE, b"", true, &mut p));
        let (mut name, mut args) = (String::new(), String::new());
        for d in &p { if let Piece::CallDelta { name: n, args: a, end } = d { if let Some(n) = n { name = n.clone(); } args += a; assert_eq!(*end, a.as_str() == "}"); } }
        assert_eq!((&name, &args), (&"write".to_string(), &crate::muse::chat::calls(raw, "write", &schemas, true)[0].1));
        assert_eq!(a.calls, 1);
        // split in the middle of a tag, and an integer value
        let mut a = Answer::muse(&Start::ToolArgs("write".into()), vec![], false, vec!["write".into()], schemas, true);
        let mut p = vec![];
        for chunk in b"<atem:parameter name=\"n\">7</atem:parameter>\n</atem:invoke>"[..].chunks(3) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(a.token(END_OF_MESSAGE, b"", true, &mut p));
        let (mut name, mut args) = (String::new(), String::new());
        for d in &p { if let Piece::CallDelta { name: n, args: a, .. } = d { if let Some(n) = n { name = n.clone(); } args += a; } }
        assert_eq!((name, args), ("write".into(), "{\"n\": 7}".into()));
    }
    #[test] fn cut_off_muse_stream_stays_open() {
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"}}}"#).unwrap())];
        let mut a = Answer::muse(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()], schemas, true);
        let mut p = vec![];
        for chunk in b"<atem:parameter name=\"path\">unfin".chunks(3) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        a.finish(&mut p);
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert_eq!(a.calls, 0);
    }
    #[test] fn muse_duplicate_parameters_keep_stream_order() {
        use tok::muse::*;
        let schemas = vec![("f".to_string(), J::parse(r#"{"properties":{"n":{"type":"integer"}}}"#).unwrap())];
        let raw = "<atem:invoke name=\"f\">\n<atem:parameter name=\"n\">1</atem:parameter>\n<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>";
        let mut a = Answer::muse(&Start::Text, vec![], false, vec!["f".into()], schemas.clone(), false);
        let mut p = vec![];
        assert!(a.token(T, b" to=f", false, &mut p));
        assert!(a.token(MESSAGE, b"", true, &mut p));
        for chunk in raw.as_bytes().chunks(4) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(a.token(END_OF_MESSAGE, b"", true, &mut p));
        let (mut name, mut args) = (String::new(), String::new());
        for d in &p { if let Piece::CallDelta { name: n, args: a, .. } = d { if let Some(n) = n { name = n.clone(); } args += a; } }
        assert_eq!((name, args), ("f".into(), "{\"n\": 1, \"n\": 2}".into()));
        assert_eq!(crate::muse::chat::calls(raw, "f", &schemas, true)[0].1, "{\"n\": 2}");
        assert_eq!(a.calls, 1);
    }
    #[test] fn muse_streaming_recovery_and_names_match_whole_parser() {
        use tok::muse::*;
        let run = |raw: &str, to: &str, schemas: &[(String, J)], chunk: usize| {
            let mut a = Answer::muse(&Start::Text, vec![], false, schemas.iter().map(|t| t.0.clone()).collect(), schemas.to_vec(), false);
            let mut p = vec![];
            let head = format!(" to={to}");
            assert!(a.token(T, head.as_bytes(), false, &mut p));
            assert!(a.token(MESSAGE, b"", true, &mut p));
            for bytes in raw.as_bytes().chunks(chunk) { assert!(a.token(T, bytes, false, &mut p), "{raw:?}"); }
            assert!(a.token(END_OF_MESSAGE, b"", true, &mut p));
            let calls = a.calls;
            (joined(p), calls)
        };
        let check = |raw: &str, to: &str, schemas: &[(String, J)]| {
            let want = crate::muse::chat::calls(raw, to, schemas, true);
            let want_len = want.len();
            let want = want.into_iter().map(|(name, args)| Piece::Call { name, args }).collect::<Vec<_>>();
            for chunk in [1, 3, 7] {
                let (got, calls) = run(raw, to, schemas, chunk);
                assert_eq!(got, want, "{raw:?} in {chunk}-byte chunks");
                assert_eq!(calls, want_len, "{raw:?} in {chunk}-byte chunks");
            }
        };
        let strings = vec![("f".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"}}}"#).unwrap())];
        let integers = vec![("f".to_string(), J::parse(r#"{"properties":{"n":{"type":"integer"}}}"#).unwrap())];
        check("<atem:invoke name=\"f\"><atem:parameter name=\"n\">1</atem:parameter>x</atem:parameter></atem:invoke>", "f", &integers);
        check("<atem:invoke name=\"f\"><atem:parameter name=\"path\">abc</atem:invoke>", "f", &strings);
        check("<atem:invoke name=\"f\"><atem:parameter name=\"path\">abc</atem:parameter>", "f", &strings);
        check("<atem:invoke name=\"f\"><atem:parameter name=\"path\">abc</atem:parameter>\n", "f", &strings);
        check("<atem:invoke name=\"f\"><atem:parameter name=\"path\">abc</atem:invoke>def</atem:parameter>junk</atem:parameter></atem:invoke>", "f", &strings);
        check("<atem:invoke name=\"f\"><atem:parameter name=\"path\">abc</atem:invoke>def</atem:parameter>junk</atem:invoke>", "f", &strings);
        check("<atem:invoke name=\"f\"><atem:parameter name=\"path\">abc</atem:invoke>def</atem:invoke>ghi", "f", &strings);
        let ls = vec![("ls".to_string(), J::parse(r#"{"properties":{}}"#).unwrap())];
        check("<atem:invoke name=\"\"></atem:invoke>", "ls", &ls);
        let exec = vec![("exec".to_string(), J::parse(r#"{"properties":{"path":{"type":"string"}}}"#).unwrap())];
        check("<atem:invoke name=\"exec.exec\"><atem:parameter name=\"path\">12</atem:parameter></atem:invoke>", "exec.exec", &exec);
        let both = vec![("f".to_string(), J::parse("{}").unwrap()), ("g".to_string(), J::parse("{}").unwrap())];
        check("<atem:invoke name=\"f\">junk<atem:invoke name=\"g\"></atem:invoke>", "f", &both);
    }

    #[test] fn split_characters() {
        let mut a = Answer::new(&Start::Text, vec![], false, vec![]);
        let e = "é€😀".as_bytes();
        let (p, _) = run(&mut a, &e.iter().map(std::slice::from_ref).map(|b| (T, b)).collect::<Vec<_>>());
        assert_eq!(p, vec![Piece::Text("é".into()), Piece::Text("€".into()), Piece::Text("😀".into())]);
    }
    #[test] fn stop_strings() {
        let mut a = Answer::new(&Start::Text, vec!["END".into(), "\n\n".into()], false, vec![]);
        let (p, go) = run(&mut a, &[(T, b"one E"), (T, b"Nd two EN"), (T, b"D three")]);
        assert!(!go);
        let s: String = p.iter().map(|x| if let Piece::Text(t) = x { t.as_str() } else { "" }).collect();
        assert_eq!(s, "one ENd two ");
    }
    #[test] fn tekken_streams_json_arguments() {
        let mut a = Answer::new(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()]);
        let raw = r#"  {"text": "a·b }", "n": [1, 2]}  "#;
        let mut p = vec![];
        for chunk in raw.as_bytes().chunks(3) { assert!(a.token(T, chunk, false, &mut p)); }
        assert!(!a.token(tok::EOS, b"", true, &mut p));
        assert!(p.len() > 2);
        match p.first() {
            Some(Piece::CallDelta { name: Some(n), args, .. }) => assert!(n == "f" && args.starts_with('{')),
            p => panic!("first piece is not a named call fragment: {p:?}"),
        }
        match p.last() {
            Some(Piece::CallDelta { name: None, args, end: true }) => assert_eq!(args, "}"),
            p => panic!("last piece does not close the call: {p:?}"),
        }
        let (mut name, mut args) = (String::new(), String::new());
        for piece in &p {
            if let Piece::CallDelta { name: n, args: a, .. } = piece {
                if let Some(n) = n { name = n.clone(); }
                args += a;
            }
        }
        assert_eq!((name, args), ("f".into(), raw.trim().into()));
        assert_eq!(a.calls, 1);
        // A forced call with no argument tokens still produces an empty object.
        let mut a = Answer::new(&Start::ToolArgs("f".into()), vec![], false, vec!["f".into()]);
        let (p, go) = run(&mut a, &[(tok::EOS, b"")]);
        assert!(!go);
        assert_eq!(joined(p), vec![Piece::Call { name: "f".into(), args: "{}".into() }]);
    }
    #[test] fn cut_off_call_without_fragments_is_dropped() {
        let mut a = Answer::new(&Start::ToolArgs("w".into()), vec![], false, vec![]);
        let (mut p, _) = run(&mut a, &[(T, b"{")]);
        a.finish(&mut p);
        assert!(p.is_empty() && a.calls == 0);
    }
    #[test] fn cut_off_streamed_call_stays_open() {
        let mut a = Answer::new(&Start::ToolArgs("w".into()), vec![], false, vec![]);
        let (mut p, _) = run(&mut a, &[(T, b"{\"x\": \"unfin")]);
        assert!(p.iter().any(|x| matches!(x, Piece::CallDelta { .. })));
        a.finish(&mut p);
        assert!(!p.iter().any(|x| matches!(x, Piece::CallDelta { end: true, .. })));
        assert_eq!(a.calls, 0);
    }
    #[test] fn older_call_form() {
        let mut a = Answer::new(&Start::ToolName, vec![], false, vec![]);
        let (p, _) = run(&mut a, &[(T, b"[{\"name\": \"f\", \"arguments\": {\"k\": [1, 2.50]}}]"), (tok::EOS, b"")]);
        assert_eq!(p, vec![Piece::Call { name: "f".into(), args: "{\"k\": [1, 2.50]}".into() }]);
    }
    #[test] fn thoughts_before_the_name() {
        let mut a = Answer::new(&Start::ToolName, vec![], false, vec!["weather".into(), "get_weather".into()]);
        let (p, _) = run(&mut a, &[(T, b"I'll call.get_weather"), (tok::ARGS, b""), (T, b"{}"), (tok::CALLS, b""), (T, b"my_weather"), (tok::ARGS, b""), (tok::EOS, b"")]);
        let call = |n: &str| Piece::Call { name: n.into(), args: "{}".into() };
        assert_eq!(joined(p), vec![Piece::Think("I'll call.".into()), call("get_weather"), call("my_weather")]);
    }
    #[test] fn same_meaning() {
        let m = |s: &str| meaning_of(&J::parse(s).unwrap()).unwrap();
        let a = meaning("think\n", "", [("edit", "{\"b\": 1.0, \"a\": [\"x y\"]}".to_string())].into_iter());
        assert_eq!(a, m(r#"{"reasoning_content":"think","content":null,"tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x y\"],\"b\":1}"}}]}"#));
        assert_ne!(a, m(r#"{"reasoning_content":"think","content":"","tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x  y\"],\"b\":1}"}}]}"#));
        assert_ne!(a, m(r#"{"content":"","tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x y\"],\"b\":1}"}}]}"#));
    }
    #[test] fn json_round_trip() {
        let s = "{\"a\": [1, -2.50, 1e-7, true, null], \"b\": {\"ü\\n\\\"\\\\\": \"\\u0001😀\"}}";
        assert_eq!(J::parse(s).unwrap().python(), s);
        assert_eq!(J::parse("\"\\ud83d\\ude00\\ud800x\"").unwrap(), J::Str("😀\u{FFFD}x".into()));
        for bad in ["", "{", "[1,]", "{\"a\"}", "\"\\u12\"", "01x", "nul", "[1] 2"] { assert!(J::parse(bad).is_err(), "{bad}"); }
        assert!(J::parse(&"[".repeat(100000)).is_err());
    }
    #[test] fn hy4_answers() {
        use tok::hy4::*;
        let schemas = vec![("get_weather".to_string(), J::parse(r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}"#).unwrap())];
        let say = |a: &mut Answer, t: &[(u32, &str)]| { let mut p = vec![]; let mut go = true; for &(id, b) in t { go = a.token(id, b.as_bytes(), id >= START, &mut p); if !go { break; } } (p, go) };
        let call = |name: &str, args: &str| Piece::Call { name: name.into(), args: args.into() };
        let mut a = Answer::hy4(&Start::Text, vec![], false, vec!["get_weather".into()], schemas.clone(), true);
        let (p, go) = say(&mut a, &[(THINK, ""), (5000, "hm"), (THINK_END, ""), (5000, "Ok."), (TOOL_CALLS, ""), (TOOL_CALL, ""), (5000, "get_weather"),
            (ARG_KEY, ""), (5000, "city"), (ARG_KEY_END, ""), (ARG_VALUE, ""), (5000, "Paris"), (ARG_VALUE_END, ""),
            (ARG_KEY, ""), (5000, "days"), (ARG_KEY_END, ""), (ARG_VALUE, ""), (5000, "3"), (ARG_VALUE_END, ""),
            (TOOL_CALL_END, ""), (TOOL_CALLS_END, ""), (END, "")]);
        assert!(!go && a.ended && a.calls == 1);
        assert_eq!(p, vec![Piece::Think("hm".into()), Piece::Text("Ok.".into()), call("get_weather", r#"{"city": "Paris", "days": 3}"#)]);
        let two = [(TOOL_CALLS, ""), (TOOL_CALL, ""), (5000, "get_weather"), (ARG_KEY, ""), (5000, "city"), (ARG_KEY_END, ""), (ARG_VALUE, ""), (5000, "Paris"), (ARG_VALUE_END, ""), (TOOL_CALL_END, ""),
            (TOOL_CALL, ""), (5000, "get_weather"), (ARG_KEY, ""), (5000, "days"), (ARG_KEY_END, ""), (ARG_VALUE, ""), (5000, "3"), (ARG_VALUE_END, ""), (TOOL_CALL_END, ""), (TOOL_CALLS_END, ""), (END, "")];
        let mut a = Answer::hy4(&Start::Text, vec![], false, vec!["get_weather".into()], schemas.clone(), false);
        let (p, go) = say(&mut a, &two);
        assert!(!go && a.calls == 2);
        assert_eq!(p, vec![call("get_weather", r#"{"city": "Paris"}"#), call("get_weather", r#"{"days": 3}"#)]);
        let mut a = Answer::hy4(&Start::Text, vec![], true, vec!["get_weather".into()], schemas.clone(), false);
        let (p, go) = say(&mut a, &two);
        assert!(!go && a.calls == 1);
        assert_eq!(p, vec![call("get_weather", r#"{"city": "Paris"}"#)]);
        let mut a = Answer::hy4(&Start::ToolArgs("get_weather".into()), vec![], false, vec!["get_weather".into()], schemas.clone(), false);
        let (p, go) = say(&mut a, &[(ARG_KEY, ""), (5000, "city"), (ARG_KEY_END, ""), (ARG_VALUE, ""), (5000, "Paris"), (ARG_VALUE_END, ""), (TOOL_CALL_END, ""), (TOOL_CALLS_END, ""), (END, "")]);
        assert!(!go);
        assert_eq!(p, vec![call("get_weather", r#"{"city": "Paris"}"#)]);
        let mut a = Answer::hy4(&Start::ToolName, vec![], false, vec!["get_weather".into()], schemas.clone(), false);
        let (p, go) = say(&mut a, &[(TOOL_CALL, ""), (5000, "get_weather"), (TOOL_CALL_END, ""), (TOOL_CALLS_END, ""), (END, "")]);
        assert!(!go);
        assert_eq!(p, vec![call("get_weather", "{}")]);
        let mut a = Answer::hy4(&Start::Text, vec![], false, vec!["get_weather".into()], schemas.clone(), false);
        let (mut p, _) = say(&mut a, &[(TOOL_CALLS, ""), (TOOL_CALL, ""), (5000, "get_weather"), (ARG_KEY, ""), (5000, "city"), (ARG_KEY_END, ""), (ARG_VALUE, ""), (5000, "Par")]);
        a.finish(&mut p);
        assert!(p.is_empty() && a.calls == 0);
        let mut a = Answer::hy4(&Start::Text, vec![], false, vec!["get_weather".into()], schemas, false);
        let (mut p, _) = say(&mut a, &[(TOOL_CALLS, ""), (TOOL_CALL, ""), (5000, "get_weather"), (TOOL_CALL_END, ""), (TOOL_CALL, ""), (5000, "get_weather"), (ARG_KEY, ""), (5000, "city")]);
        a.finish(&mut p);
        assert_eq!(p, vec![call("get_weather", "{}")]);
        assert_eq!(a.calls, 1);
    }
}
