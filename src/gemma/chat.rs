// OpenAI chat messages -> Gemma 4's prompt, and its tool calls -> JSON. The layout is that of Google's chat template of 2026-07-09. In one
// point it differs: text that an answer has beside its tool calls stands before them, where the model wrote it. The template puts it behind
// the tools' results, and then the prompt ends without the beginning of an answer.
use crate::json::J;
use crate::prompt::{meaning_of, role, url, Look, Memory, Out, Prompt, Start, PICTURE};
use crate::qwen4::chat::{kinds, value};
use crate::tok::{gemma::*, Tokenizer};

/// Stands for the token around texts in the text of a tool call that `call` gets.
pub const MARK: char = '\u{10FFFD}';

fn thinks(body: &J) -> Result<bool, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k));
    if kw("enable_thinking").or(body.get("enable_thinking")) == Some(&J::Bool(false)) { return Ok(false); }
    if body.get("reasoning_budget_tokens").or(body.get("thinking_budget_tokens")).and_then(|n| n.num()) == Some(0.0) { return Ok(false); }
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    match set.unwrap_or("high") { "none" | "off" => Ok(false), "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => Ok(true), e => Err(format!("reasoning_effort '{e}' is unknown: this model thinks (low to xhigh, all the same) or does not (off)")) }
}
/// The entries of an object in the order of the template, which does not tell large letters from small ones.
fn sorted(o: &[(String, J)]) -> Vec<&(String, J)> { let mut v: Vec<_> = o.iter().collect(); v.sort_by_key(|e| e.0.to_lowercase()); v }
/// Whether Python would take it for true.
fn some(v: Option<&J>) -> bool { match v { None | Some(J::Null | J::Bool(false)) => false, Some(J::Str(s)) => !s.is_empty(), Some(J::Arr(a)) => !a.is_empty(), Some(J::Obj(o)) => !o.is_empty(), Some(J::Num(n)) => n.parse() != Ok(0.0), Some(J::Bool(true)) => true } }
/// A type in capitals; several of them as Python writes a list.
fn upper(v: Option<&J>) -> String { match v { Some(J::Str(s)) => s.to_uppercase(), Some(J::Arr(a)) => format!("[{}]", a.iter().map(|x| x.str().map_or_else(|| x.python(), |s| format!("'{s}'"))).collect::<Vec<_>>().join(", ")).to_uppercase(), _ => String::new() } }
/// Without the thoughts that a client has left in a text.
fn plain(s: &str) -> String { s.split("<channel|>").map(|p| p.split("<|channel>").next().unwrap()).collect::<String>().trim().into() }

impl Out<'_> {
    fn quoted(&mut self, s: &str) { self.special(QUOTE); self.text(s); self.special(QUOTE); }
    /// `keys`: whether those of objects stand in quotes.
    fn argument(&mut self, v: &J, keys: bool) {
        match v {
            J::Str(s) => self.quoted(s),
            J::Obj(o) => {
                self.text("{");
                for (i, (k, v)) in sorted(o).into_iter().enumerate() {
                    if i > 0 { self.text(","); }
                    if keys { self.quoted(k); } else { self.text(k); }
                    self.text(":");
                    self.argument(v, keys);
                }
                self.text("}");
            }
            J::Arr(a) => { self.text("["); for (i, v) in a.iter().enumerate() { if i > 0 { self.text(","); } self.argument(v, keys); } self.text("]"); }
            v => { let s = v.python(); self.text(match v { J::Null => "null", J::Bool(true) => "true", J::Bool(false) => "false", _ => &s }); }
        }
    }
    fn names(&mut self, list: &J) { self.text("required:["); for (i, r) in list.arr().iter().enumerate() { if i > 0 { self.text(","); } self.quoted(r.str().unwrap_or("")); } self.text("]"); }
    fn parameters(&mut self, of: &J, less: bool) {
        let J::Obj(of) = of else { return };
        let mut first = true;
        for (key, v) in sorted(of) {
            if less && ["description", "type", "properties", "required", "nullable"].contains(&key.as_str()) { continue; }
            if !std::mem::take(&mut first) { self.text(","); }
            self.text(key);
            self.text(":{");
            let mut more = false;
            macro_rules! comma { () => { if std::mem::replace(&mut more, true) { self.text(","); } } }
            if some(v.get("description")) { comma!(); self.text("description:"); let d = v.get("description").unwrap(); self.quoted(d.str().unwrap_or("")); }
            let ty = upper(v.get("type"));
            if ty == "STRING" && some(v.get("enum")) { comma!(); self.text("enum:"); self.argument(v.get("enum").unwrap(), true); }
            if let (true, Some(items @ J::Obj(o))) = (ty == "ARRAY" && some(v.get("items")), v.get("items")) {
                comma!();
                self.text("items:{");
                for (i, (k, x)) in sorted(o).into_iter().filter(|e| e.1 != J::Null).enumerate() {
                    if i > 0 { self.text(","); }
                    match (k.as_str(), x) {
                        ("properties", x) => { self.text("properties:{"); self.parameters(x, false); self.text("}"); }
                        ("required", x) => self.names(x),
                        ("type", J::Str(s)) => { self.text("type:"); self.quoted(&s.to_uppercase()); }
                        ("type", x) => { self.text("type:"); let all = J::Arr(x.arr().iter().map(|t| J::Str(t.str().unwrap_or("").to_uppercase())).collect()); self.argument(&all, true); }
                        (k, x) => { self.text(k); self.text(":"); self.argument(x, true); }
                    }
                }
                let _ = items;
                self.text("}");
            }
            if some(v.get("nullable")) { comma!(); self.text("nullable:true"); }
            if ty == "OBJECT" {
                comma!();
                self.text("properties:{");
                match v.get("properties") { Some(p @ J::Obj(_)) => self.parameters(p, false), _ => self.parameters(v, true) }
                self.text("}");
                if some(v.get("required")) { comma!(); self.names(v.get("required").unwrap()); }
            }
            comma!();
            self.text("type:");
            self.quoted(&ty);
            self.text("}");
        }
    }
    fn declare(&mut self, f: &J) {
        self.special(TOOL);
        self.text(&format!("declaration:{}{{description:", f.get("name").and_then(|n| n.str()).unwrap_or("")));
        self.quoted(f.get("description").and_then(|d| d.str()).unwrap_or(""));
        if let Some(p) = f.get("parameters").filter(|p| some(Some(p))) {
            self.text(",parameters:{");
            if some(p.get("properties")) { self.text("properties:{"); self.parameters(p.get("properties").unwrap(), false); self.text("},"); }
            if some(p.get("required")) { self.names(p.get("required").unwrap()); self.text(","); }
            if some(p.get("type")) { self.text("type:"); self.quoted(&upper(p.get("type"))); self.text("}"); }
        }
        if let Some(r) = f.get("response") {
            self.text(",response:{");
            if some(r.get("description")) { self.text("description:"); self.quoted(r.get("description").and_then(|d| d.str()).unwrap_or("")); self.text(","); }
            if upper(r.get("type")) == "OBJECT" { self.text("type:"); self.quoted("OBJECT"); self.text("}"); }
        }
        self.text("}");
        self.special(TOOL_END);
    }
    /// The parts of a message, each through `f`, with its pictures in their places. Whether there was anything.
    fn message_of(&mut self, m: &J, f: impl Fn(&str) -> String) -> Result<bool, String> {
        let (mut any, mut pictures) = (false, false);
        let mut say = |o: &mut Self, s: &str| { let s = f(s); o.text(&s); any |= !s.is_empty(); };
        match m.get("content") {
            None => {}
            Some(J::Str(s)) => say(self, s),
            Some(J::Arr(parts)) => for p in parts {
                if let Some(s) = p.str() { say(self, s); continue; }
                match p.get("type").and_then(|t| t.str()).unwrap_or("text") {
                    "text" | "input_text" | "output_text" => say(self, p.get("text").and_then(|t| t.str()).unwrap_or("")),
                    "image" | "image_url" | "input_image" => {
                        let Some(look) = self.look else { say(self, PICTURE); continue };
                        if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
                        self.picture(look(url(p).ok_or("a picture part has no picture")?)?);
                        pictures = true;
                    }
                    "thinking" | "reasoning" => {}
                    kind => return Err(format!("content of type '{kind}' is not supported")),
                }
            },
            Some(_) => return Err("a message's content must be text or a list of parts".into()),
        }
        Ok(any || pictures)
    }
    fn picture(&mut self, p: std::sync::Arc<crate::picture::Picture>) {
        self.special(IMG_START);
        let at = self.ids.len();
        self.ids.extend(p.ids());
        self.ids.push(IMG_END);
        self.pictures.push((at, p));
    }
    fn tool_call(&mut self, f: &J) -> Result<(), String> {
        self.special(CALL);
        self.text(&format!("call:{}{{", f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?));
        let args = match f.get("arguments") { Some(J::Str(s)) if s.trim().is_empty() => None, Some(J::Str(s)) => Some(J::parse(s).unwrap_or(J::Str(s.clone()))), a => a.cloned() };
        match args {
            Some(J::Obj(o)) => for (i, (k, v)) in sorted(&o).into_iter().enumerate() { self.text(if i > 0 { "," } else { "" }); self.text(k); self.text(":"); self.argument(v, false); },
            Some(J::Str(s)) => self.text(&s), // a call that was cut off
            Some(J::Null) | None => {}
            Some(_) => return Err("the arguments of a tool call must be an object".into()),
        }
        self.text("}");
        self.special(CALL_END);
        Ok(())
    }
    fn result(&mut self, name: &str, m: &J) -> Result<(), String> {
        self.special(RESULT);
        self.text(&format!("response:{name}{{"));
        let mut seen = vec![];
        match m.get("content") {
            Some(J::Obj(o)) => for (i, (k, v)) in sorted(o).into_iter().enumerate() { self.text(if i > 0 { "," } else { "" }); self.text(k); self.text(":"); self.argument(v, false); },
            c => {
                let mut all = String::new();
                match c {
                    Some(J::Arr(parts)) => for p in parts {
                        match p.get("type").and_then(|t| t.str()).unwrap_or("text") {
                            _ if p.str().is_some() => all += p.str().unwrap(),
                            "text" | "input_text" | "output_text" => all += p.get("text").and_then(|t| t.str()).unwrap_or(""),
                            "image" | "image_url" | "input_image" => match self.look { None => all += PICTURE, Some(look) => seen.push(look(url(p).ok_or("a picture part has no picture")?)?) },
                            kind => return Err(format!("content of type '{kind}' is not supported")),
                        }
                    },
                    Some(J::Str(s)) => all = s.clone(),
                    _ => {}
                }
                self.text("value:");
                if matches!(c, None | Some(J::Num(_) | J::Bool(_) | J::Null)) { self.argument(c.unwrap_or(&J::Null), false); } else { self.quoted(&all); }
            }
        }
        self.text("}");
        self.special(RESULT_END);
        for p in seen { self.picture(p); }
        Ok(())
    }
}

pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    let all = body.get("messages").ok_or("'messages' is missing")?.arr();
    if all.is_empty() { return Err("'messages' is empty".into()); }
    if let Some(r) = all.iter().map(role).find(|r| !matches!(*r, "system" | "user" | "assistant" | "tool")) { return Err(format!("role '{r}' is unknown")); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    let think = thinks(body)?;
    let keep = body.get("chat_template_kwargs").and_then(|k| k.get("preserve_thinking")).or(body.get("preserve_thinking")) == Some(&J::Bool(true));
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools: Vec<(String, &J)> = body.get("tools").filter(|_| !no_tools).map_or(&[][..], |t| t.arr()).iter().filter_map(|t| { let f = t.get("function").unwrap_or(t); Some((f.get("name")?.str()?.to_string(), f)) }).collect();

    o.special(BEGIN);
    let own = role(&all[0]) == "system";
    if think || own || !tools.is_empty() {
        o.special(TURN);
        o.text("system\n");
        if think { o.special(THINK_ON); o.text("\n"); }
        if own { let list = matches!(all[0].get("content"), Some(J::Arr(_))); o.message_of(&all[0], |s| s.trim().to_string() + if list { " " } else { "" })?; }
        for (_, f) in &tools { o.declare(f); }
        o.special(TURN_END);
        o.text("\n");
    }
    let msgs = &all[own as usize..];
    let asked = msgs.iter().rposition(|m| role(m) == "user"); // thoughts from before the latest question are left out
    let (mut base, mut open) = (0, false);
    let mut before = ""; // the role of the last message that is no tool's result
    let mut last = ""; // what the last message ended with: "call", "result" or something else
    for (i, m) in msgs.iter().enumerate() {
        let r = role(m);
        if r == "tool" { continue; } // with the calls they answer
        let model = r == "assistant";
        if r == "user" && base == 0 { o.flush(); base = o.ids.len(); }
        if !(model && before == "assistant") { o.special(TURN); o.text(if model { "model" } else { m.get("role").and_then(|r| r.str()).unwrap_or("user") }); o.text("\n"); }
        (last, before) = ("", r);
        let next = msgs[i + 1..].iter().map(role).find(|r| *r != "tool");
        if !model { o.message_of(m, |s| s.trim().into())?; o.special(TURN_END); o.text("\n"); continue; }

        let calls = m.get("tool_calls").map_or(&[][..], |c| c.arr());
        open = i + 1 == msgs.len() && m.get("prefix").is_some_and(|p| p.is_true());
        let thoughts = asked.is_none_or(|a| i > a) || keep && !calls.is_empty();
        let mut content = false;
        match meaning_of(m).filter(|_| !open).and_then(|k| memory.get(&k)) {
            Some(ids) => { // its own words
                o.flush();
                let mut within = false;
                for &t in ids {
                    if !thoughts { if t == CHANNEL { within = true; } if within { within = t != CHANNEL_END; continue; } }
                    if !matches!(t, RESULT | TURN_END | EOS) { o.ids.push(t); }
                }
                content = calls.is_empty();
            }
            None => {
                let t = m.get("reasoning").or(m.get("reasoning_content")).and_then(|t| t.str()).unwrap_or("");
                if !t.is_empty() && thoughts { o.special(CHANNEL); o.text(&format!("thought\n{t}\n")); o.special(CHANNEL_END); }
                let any = o.message_of(m, plain)?;
                for c in calls { o.tool_call(c.get("function").unwrap_or(c))?; }
                content |= any && calls.is_empty();
            }
        }
        if !calls.is_empty() {
            last = "call";
            for t in msgs[i + 1..].iter().take_while(|m| role(m) == "tool") {
                let id = t.get("tool_call_id").and_then(|x| x.str());
                let of = calls.iter().rfind(|c| c.get("id").and_then(|x| x.str()) == id).and_then(|c| c.get("function").unwrap_or(c).get("name")?.str());
                o.result(of.or(t.get("name").and_then(|n| n.str()).filter(|n| !n.is_empty())).unwrap_or("unknown"), t)?;
                last = "result";
            }
        }
        if last == "call" { o.special(RESULT); }
        else if open || next == Some("assistant") || last == "result" && !content && next.is_none() {}
        else { o.special(TURN_END); o.text("\n"); }
    }
    // How the answer begins; a forced tool call is started for the model.
    let (mut start, mut begun) = (Start::Text, vec![]);
    if !open && last != "call" {
        if last != "result" { o.special(TURN); o.text("model\n"); }
        let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
        if let Some(n) = named {
            if !tools.iter().any(|t| t.0 == n) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
            start = Start::ToolArgs(n.into());
        } else if choice.and_then(|c| c.str()) == Some("required") {
            if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
            start = Start::ToolName;
        }
        let head = |o: &mut Out| { o.special(CHANNEL); o.text("thought\n"); };
        if start != Start::Text {
            if last != "result" { head(&mut o); o.special(CHANNEL_END); }
            o.special(CALL);
            o.text(&begin(&start));
        } else if last != "result" { if !think { head(&mut o); o.special(CHANNEL_END); } }
        else if think { o.flush(); let at = o.ids.len(); head(&mut o); o.flush(); begun = o.ids[at..].to_vec(); }
    }
    o.flush();
    let schemas = tools.iter().map(|t| (t.0.clone(), t.1.get("parameters").cloned().unwrap_or(J::Null))).collect();
    Ok(Prompt { ids: o.ids, start, tools: tools.into_iter().map(|t| t.0).collect(), base, pictures: o.pictures, begun, schemas })
}
/// How a forced call begins.
pub fn begin(s: &Start) -> String { match s { Start::Text => String::new(), Start::ToolName => "call:".into(), Start::ToolArgs(n) => format!("call:{n}{{") } }

/// Reads what the model writes for an object: names without quotes, texts between two MARKs.
struct Reader<'a> { s: &'a str, root: &'a J }
impl Reader<'_> {
    fn eat(&mut self, c: char) -> bool { self.s = self.s.trim_start(); match self.s.strip_prefix(c) { Some(r) => { self.s = r; true } None => false } }
    fn until(&mut self, stop: &[char]) -> &str { let n = self.s.find(stop).unwrap_or(self.s.len()); let (a, b) = self.s.split_at(n); self.s = b; a }
    fn text(&mut self) -> Option<String> { let t = self.until(&[MARK]).to_string(); self.eat(MARK).then_some(t) }
    fn key(&mut self) -> Option<String> {
        if self.eat(MARK) { let k = self.text()?; return self.eat(':').then_some(k); }
        for q in ['"', '\''] { if self.eat(q) { let k = self.until(&[q]).to_string(); return (self.eat(q) && self.eat(':')).then_some(k); } }
        let k = self.until(&[':', '}', MARK]).trim().to_string();
        self.eat(':').then_some(k)
    }
    /// The rest of an object whose brace is read.
    fn object(&mut self, schema: Option<&J>, deep: usize) -> Option<J> {
        let mut o: Vec<(String, J)> = vec![];
        loop {
            if self.eat('}') { return Some(J::Obj(o)); }
            if !o.is_empty() && !self.eat(',') { return None; }
            if self.eat('}') { return Some(J::Obj(o)); }
            let k = self.key()?;
            let v = self.value(schema.and_then(|s| s.get("properties")).and_then(|p| p.get(&k)), deep + 1)?;
            o.retain(|e| e.0 != k);
            o.push((k, v));
        }
    }
    fn value(&mut self, schema: Option<&J>, deep: usize) -> Option<J> {
        if deep > 64 { return None; }
        if self.eat(MARK) { return self.text().map(J::Str); }
        if self.eat('{') { return self.object(schema, deep); }
        if self.eat('[') {
            let mut a = vec![];
            loop {
                if self.eat(']') { return Some(J::Arr(a)); }
                if !a.is_empty() && !self.eat(',') { return None; }
                if self.eat(']') { return Some(J::Arr(a)); }
                a.push(self.value(schema.and_then(|s| s.get("items")), deep + 1)?);
            }
        }
        // a number, true, false or null; a text without its quotes if the tool takes one
        let kinds = schema.map_or(vec![], |s| kinds(s, self.root, 0));
        let t = self.until(&[',', '}', ']']).trim().to_string();
        if t.is_empty() { None } else { Some(value(&t, &kinds)) }
    }
}
/// Parse one value and report the bytes it consumed, leaving following object
/// punctuation for the incremental reader in `prompt.rs`.
pub(crate) fn parse_value_prefix(raw: &str, schema: Option<&J>, root: &J) -> Option<(J, usize)> {
    let mut r = Reader { s: raw, root };
    let v = r.value(schema, 1)?;
    Some((v, raw.len() - r.s.len()))
}

/// The text between <|tool_call> and <tool_call|> as name and JSON arguments. `whole`: the model ended the call itself.
pub fn call(raw: &str, schemas: &[(String, J)], whole: bool) -> Option<(String, String)> {
    let raw = raw.trim();
    let (name, rest) = raw.strip_prefix("call:").unwrap_or(raw).split_once('{')?;
    let name = name.trim();
    if name.is_empty() { return None; }
    let schema = schemas.iter().find(|t| t.0 == name).map(|t| &t.1);
    let mut r = Reader { s: rest, root: schema.unwrap_or(&J::Null) };
    match r.object(schema, 0) {
        Some(o) => Some((name.into(), o.python())),
        // what cannot be read goes to the client as it is, for the model to be told
        None if whole => Some((name.into(), format!("{{{}", rest.replace(MARK, "\"")))),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn calls_become_json() {
        let s = J::parse(r#"{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"},"deep":{"type":"object","properties":{"s":{"type":"string"}}}}}"#).unwrap();
        let t = vec![("f".to_string(), s)];
        let c = |x: &str, whole| call(&x.replace('~', &MARK.to_string()), &t, whole).map(|x| x.1);
        let yes = |x: &str, want: &str| assert_eq!(c(x, false).as_deref(), Some(want), "{x}");
        yes("call:f{}", "{}");
        yes("call:f{path:~a, {b}: \"c\"~,n:12}", r#"{"path": "a, {b}: \"c\"", "n": 12}"#);
        yes("call:f{on:true,off:false,no:null,x:-1.5e3}", r#"{"on": true, "off": false, "no": null, "x": -1.5e3}"#);
        yes("call:f{list:[1,~a~,[],{k:~v~}],deep:{s:12}}", r#"{"list": [1, "a", [], {"k": "v"}], "deep": {"s": "12"}}"#);
        yes("call:f{ ~a b~: ~x~, \"c\":1, 'd':2 }", r#"{"a b": "x", "c": 1, "d": 2}"#);
        yes("call:f{path:plain/text.rs}", r#"{"path": "plain/text.rs"}"#);
        yes("call:f{path:~~}", r#"{"path": ""}"#);
        for x in ["call:f{path:~unfin", "call:f{path:~a~", "call:f{pa", "call:f", "call:{}", ""] { assert_eq!(c(x, false), None, "{x}"); }
        assert_eq!(c("call:f{path:~a~", true).as_deref(), Some("{path:\"a\""));
        assert_eq!(call("call:g.h{}", &t, true), Some(("g.h".into(), "{}".into())));
    }
    #[test] fn who_thinks() {
        for (b, want) in [("{}", true), (r#"{"reasoning_effort":"off"}"#, false), (r#"{"reasoning":{"effort":"none"}}"#, false), (r#"{"reasoning_effort":"low"}"#, true), (r#"{"chat_template_kwargs":{"enable_thinking":false}}"#, false), (r#"{"thinking_budget_tokens":0}"#, false), (r#"{"thinking_budget_tokens":-1}"#, true)] { assert_eq!(thinks(&J::parse(b).unwrap()), Ok(want), "{b}"); }
        assert!(thinks(&J::parse(r#"{"reasoning_effort":"much"}"#).unwrap()).is_err());
        assert_eq!(plain(" <|channel>thought\nx<channel|> a "), "a");
    }
}
