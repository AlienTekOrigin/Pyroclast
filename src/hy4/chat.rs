// OpenAI chat messages -> Hy4.1 flash's prompt, and its tool calls -> JSON. The layout follows the chat template in the GGUF file;
// the text of a message never becomes a control token.
use crate::json::J;
use crate::prompt::{meaning_of, role, url, Look, Memory, Out, Prompt, Start};
use crate::tok::{hy4::*, Tokenizer};

/// How much the model shall think: no_think, low, high or max.
fn effort(body: &J) -> Result<&'static str, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k));
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    Ok(match set.unwrap_or("high") {
        "none" | "off" | "no_think" => "no_think",
        "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "max",
        e => return Err(format!("reasoning_effort '{e}' is unknown: use no_think, low, high or max")),
    })
}

fn preserved(body: &J, tools: bool) -> bool {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k));
    match body.get("preserved_thinking").or_else(|| kw("preserved_thinking")) {
        Some(J::Bool(b)) => *b,
        _ => tools,
    }
}

fn has(j: &J, key: &str) -> bool { matches!(j, J::Obj(o) if o.iter().any(|(k, _)| k == key)) }
fn get_raw<'a>(j: &'a J, key: &str) -> Option<&'a J> { match j { J::Obj(o) => o.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v), _ => None } }
fn truthy(j: &J) -> bool {
    match j {
        J::Null => false,
        J::Bool(b) => *b,
        J::Num(n) => n.parse::<f64>().is_ok_and(|x| x != 0.0),
        J::Str(s) => !s.is_empty(),
        J::Arr(a) => !a.is_empty(),
        J::Obj(o) => !o.is_empty(),
    }
}

/// Python's str() as Jinja's `| string` uses it.
fn py_str(j: &J) -> String {
    match j {
        J::Null => "None".into(),
        J::Bool(b) => if *b { "True".into() } else { "False".into() },
        J::Num(n) => n.clone(),
        J::Str(s) => s.clone(),
        J::Arr(_) | J::Obj(_) => py_repr(j),
    }
}
fn py_repr(j: &J) -> String {
    match j {
        J::Str(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        J::Arr(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        J::Obj(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", py_repr(&J::Str(k.clone())), py_repr(v))).collect::<Vec<_>>().join(", ")),
        _ => py_str(j),
    }
}

/// The tool object as the template's tool_to_json writes it: key order kept, defer_loading and strict left out.
fn tool_json(f: &J) -> String {
    match f {
        J::Obj(o) => J::Obj(o.iter().filter(|(k, _)| k != "defer_loading" && k != "strict").cloned().collect()).python(),
        _ => f.python(),
    }
}

fn render_tools_prompt(o: &mut Out, tools: &[(String, &J)]) {
    o.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    let mut first = true;
    for (_, f) in tools {
        if f.get("defer_loading").is_some_and(truthy) { continue; }
        if !first { o.text("\n"); }
        first = false;
        o.text(&tool_json(f));
    }
    o.text("\n</tools>\n\nFor function call returns, you should first print ");
    o.special(TOOL_CALLS);
    o.text("\nFor each function call, you should return object like:\n");
    o.special(TOOL_CALL);
    o.text("{function-name}");
    o.special(ARG_KEY);
    o.text("{arg-key-1}");
    o.special(ARG_KEY_END);
    o.special(ARG_VALUE);
    o.text("{arg-value-1}");
    o.special(ARG_VALUE_END);
    o.special(ARG_KEY);
    o.text("{arg-key-2}");
    o.special(ARG_KEY_END);
    o.special(ARG_VALUE);
    o.text("{arg-value-2}");
    o.special(ARG_VALUE_END);
    o.text("...");
    o.special(TOOL_CALL_END);
    o.text("\nAt the end of function call returns, you should print ");
    o.special(TOOL_CALLS_END);
}

fn render_image(o: &mut Out, item: &J) -> Result<(), String> {
    if let Some(look) = o.look {
        let pic = look(url(item).ok_or("a picture part has no picture")?)?;
        o.special(IMAGE_START);
        let at = o.ids.len();
        o.ids.extend(pic.ids());
        o.special(IMAGE_END);
        o.pictures.push((at, pic));
    } else {
        o.special(IMAGE_START);
        o.special(IMAGE_PAD);
        o.special(IMAGE_END);
    }
    Ok(())
}

fn render_item(o: &mut Out, item: &J) -> Result<(), String> {
    if matches!(item, J::Obj(_)) {
        if item.get("type").and_then(|t| t.str()) == Some("text") {
            o.text(item.get("text").and_then(|t| t.str()).unwrap_or(""));
            return Ok(());
        }
        if has(item, "image") || has(item, "image_url") || matches!(item.get("type").and_then(|t| t.str()), Some("image" | "image_url")) {
            return render_image(o, item);
        }
        if has(item, "video") || has(item, "video_url") || matches!(item.get("type").and_then(|t| t.str()), Some("video" | "video_url")) {
            o.special(VIDEO_START);
            o.special(VIDEO_PAD);
            o.special(VIDEO_END);
            return Ok(());
        }
    }
    if let J::Str(s) = item { o.text(s); return Ok(()); }
    o.text(&py_str(item));
    Ok(())
}

fn render_content(o: &mut Out, content: Option<&J>) -> Result<(), String> {
    match content {
        None | Some(J::Null) => {}
        Some(J::Str(s)) => o.text(s),
        Some(J::Arr(items)) => for item in items { render_item(o, item)?; },
        Some(other) => o.text(&py_str(other)),
    }
    Ok(())
}

fn content_empty(content: Option<&J>) -> bool {
    match content {
        None | Some(J::Null) => true,
        Some(J::Str(s)) => s.is_empty(),
        Some(J::Arr(items)) => items.iter().all(item_empty),
        Some(_) => false,
    }
}
fn item_empty(item: &J) -> bool {
    if matches!(item, J::Obj(_)) {
        if item.get("type").and_then(|t| t.str()) == Some("text") {
            return item.get("text").and_then(|t| t.str()).unwrap_or("").is_empty();
        }
        if has(item, "image") || has(item, "image_url") || matches!(item.get("type").and_then(|t| t.str()), Some("image" | "image_url")) { return false; }
        if has(item, "video") || has(item, "video_url") || matches!(item.get("type").and_then(|t| t.str()), Some("video" | "video_url")) { return false; }
    }
    if let J::Str(s) = item { return s.is_empty(); }
    false
}

fn render_tool_response(o: &mut Out, m: &J) -> Result<(), String> {
    o.special(TOOL_RESPONSE);
    match m.get("content") {
        Some(J::Str(s)) => o.text(s),
        Some(J::Arr(items)) => {
            let mut open = false;
            for item in items {
                let is_search = item.get("type").and_then(|t| t.str()) == Some("tool_search_output");
                if is_search && !open { o.text("<tools>\n"); open = true; }
                else if !is_search && open { o.text("</tools>"); open = false; }
                if is_search {
                    if let Some(J::Arr(tools)) = item.get("tools") {
                        for tool in tools {
                            let t = tool.get("function").unwrap_or(tool);
                            o.text(&tool_json(t));
                            o.text("\n");
                        }
                    }
                } else if has(item, "output") {
                    render_content(o, get_raw(item, "output"))?;
                } else {
                    render_item(o, item)?;
                }
            }
            if open { o.text("</tools>"); }
        }
        Some(J::Null) | None => {}
        Some(other) => render_content(o, Some(other))?,
    }
    o.special(TOOL_RESPONSE_END);
    Ok(())
}

fn render_tool_responses(o: &mut Out, cluster: &[&J], ids: &[String]) -> Result<(), String> {
    let mut ordered: Vec<&J> = vec![];
    let mut matched = !ids.is_empty() && ids.len() == cluster.len();
    if matched {
        for id in ids {
            let mut hit: Option<&J> = None;
            let mut count = 0;
            for m in cluster {
                let mid = if has(m, "tool_call_id") { get_raw(m, "tool_call_id") } else { get_raw(m, "id") };
                if mid.and_then(|v| v.str()) == Some(id.as_str()) { count += 1; hit = Some(m); }
            }
            if count == 1 { ordered.push(hit.unwrap()); } else { matched = false; break; }
        }
    }
    if matched { for m in ordered { render_tool_response(o, m)?; } }
    else { for m in cluster { render_tool_response(o, m)?; } }
    Ok(())
}

fn tool_call_ids(calls: &[J]) -> Vec<String> {
    let mut ids = vec![];
    let mut complete = true;
    for c in calls {
        let id = match get_raw(c, "id") { Some(v) if truthy(v) => Some(v), _ => get_raw(c, "tool_call_id") };
        match id.filter(|v| truthy(v)).and_then(|v| v.str()) {
            Some(s) => ids.push(s.to_string()),
            None => { complete = false; break; }
        }
    }
    if complete { ids } else { vec![] }
}

fn render_tool_calls(o: &mut Out, calls: &[J]) -> Result<(), String> {
    if calls.is_empty() { return Ok(()); }
    o.special(TOOL_CALLS);
    for c in calls {
        let f = c.get("function").unwrap_or(c);
        let name = f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?;
        o.special(TOOL_CALL);
        o.text(name);
        let args = match f.get("arguments") {
            None | Some(J::Null) => J::Obj(vec![]),
            Some(J::Obj(o)) => J::Obj(o.clone()),
            Some(J::Str(s)) if s.trim().is_empty() => J::Obj(vec![]),
            Some(J::Str(s)) => J::parse(s).map_err(|e| format!("tool call '{name}' has arguments that are not JSON: {e}"))?,
            Some(_) => return Err(format!("tool call '{name}' has arguments that are not an object")),
        };
        let J::Obj(args) = args else { return Err(format!("tool call '{name}' has arguments that are not an object")); };
        for (k, v) in args {
            o.special(ARG_KEY);
            o.text(&k);
            o.special(ARG_KEY_END);
            o.special(ARG_VALUE);
            match v {
                J::Str(s) => o.text(&s),
                other => o.text(&other.python()),
            }
            o.special(ARG_VALUE_END);
        }
        o.special(TOOL_CALL_END);
    }
    o.special(TOOL_CALLS_END);
    Ok(())
}

pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    let effort = effort(body)?;
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools: Vec<(String, &J)> = body.get("tools").filter(|_| !no_tools).map_or(&[][..], |t| t.arr()).iter().filter_map(|t| {
        let f = t.get("function").unwrap_or(t);
        Some((f.get("name")?.str()?.to_string(), f))
    }).collect();
    let preserved = preserved(body, !tools.is_empty());

    enum Norm<'a> { Msg(&'a J), Tools(Vec<&'a J>) }
    let mut norm: Vec<Norm> = vec![];
    for m in msgs {
        if !matches!(role(m), "system" | "user" | "assistant" | "tool") { return Err(format!("role '{}' is unknown", role(m))); }
        if role(m) == "tool" {
            if let Some(Norm::Tools(v)) = norm.last_mut() { v.push(m); } else { norm.push(Norm::Tools(vec![m])); }
        } else { norm.push(Norm::Msg(m)); }
    }
    let has_leading_system = matches!(norm.first(), Some(Norm::Msg(m)) if role(m) == "system");
    let mut last_user_index: isize = -1;
    for (i, n) in norm.iter().enumerate() {
        if let Norm::Msg(m) = n { if role(m) == "user" { last_user_index = i as isize; } }
    }
    if !has_leading_system {
        o.special(START);
        o.text("system");
        o.special(MIDDLE);
        if !tools.is_empty() { render_tools_prompt(&mut o, &tools); }
        o.special(REASONING_MODE);
        o.text(&format!("reasoning_effort:{effort}"));
        o.special(END);
    }
    let mut base = 0;
    let mut prev_ids: Vec<String> = vec![];
    let mut last_is_assistant = false;
    for (i, n) in norm.iter().enumerate() {
        let last = i + 1 == norm.len();
        match n {
            Norm::Msg(m) => {
                let r = role(m);
                match r {
                    "system" => {
                        o.special(START);
                        o.text("system");
                        o.special(MIDDLE);
                        if i == 0 {
                            if !tools.is_empty() { render_tools_prompt(&mut o, &tools); }
                            let content = m.get("content");
                            if !tools.is_empty() && !content_empty(content) { o.text("\n\n"); }
                            render_content(&mut o, content)?;
                            o.special(REASONING_MODE);
                            o.text(&format!("reasoning_effort:{effort}"));
                        } else {
                            render_content(&mut o, m.get("content"))?;
                        }
                        o.special(END);
                    }
                    "user" => {
                        if base == 0 { o.flush(); base = o.ids.len(); }
                        o.special(START);
                        o.text("user");
                        o.special(MIDDLE);
                        render_content(&mut o, m.get("content"))?;
                        o.special(END);
                    }
                    "assistant" => {
                        let calls = m.get("tool_calls").map_or(&[][..], |c| c.arr());
                        let raw_last = last && m.get("prefix").is_some_and(|p| p.is_true());
                        let reasoning = m.get("reasoning").and_then(|t| t.str()).filter(|s| !s.is_empty())
                            .or_else(|| m.get("reasoning_content").and_then(|t| t.str()).filter(|s| !s.is_empty()))
                            .unwrap_or("");
                        let keep_reasoning = effort != "no_think" && (preserved || (i as isize) > last_user_index) && !reasoning.is_empty();
                        o.special(START);
                        o.text("assistant");
                        o.special(MIDDLE);
                        if let Some(ids) = meaning_of(m).filter(|_| !raw_last).and_then(|k| memory.get(&k)) {
                            o.flush();
                            if keep_reasoning {
                                o.ids.extend(ids);
                            } else {
                                o.ids.push(THINK);
                                o.ids.push(THINK_END);
                                if let Some(pos) = ids.iter().position(|&t| t == THINK_END) { o.ids.extend(&ids[pos + 1..]); }
                                else { o.ids.extend(ids); }
                            }
                        } else if !calls.is_empty() {
                            o.special(THINK);
                            if keep_reasoning { o.text(reasoning); }
                            o.special(THINK_END);
                            render_content(&mut o, m.get("content"))?;
                            render_tool_calls(&mut o, calls)?;
                        } else if raw_last {
                            render_content(&mut o, m.get("content"))?;
                        } else {
                            o.special(THINK);
                            if keep_reasoning { o.text(reasoning); }
                            o.special(THINK_END);
                            render_content(&mut o, m.get("content"))?;
                        }
                        if !raw_last { o.special(END); }
                        prev_ids = tool_call_ids(calls);
                        if last { last_is_assistant = true; }
                    }
                    other => {
                        o.special(START);
                        o.text(other);
                        o.special(MIDDLE);
                        render_content(&mut o, m.get("content"))?;
                        o.special(END);
                    }
                }
                if r != "assistant" || m.get("tool_calls").map_or(&[][..], |c| c.arr()).is_empty() { prev_ids.clear(); }
            }
            Norm::Tools(cluster) => {
                o.special(START);
                o.text("tool");
                o.special(MIDDLE);
                render_tool_responses(&mut o, cluster, &prev_ids)?;
                o.special(END);
                prev_ids.clear();
            }
        }
    }
    let mut start = Start::Text;
    let mut begun = vec![];
    if !last_is_assistant {
        o.special(START);
        o.text("assistant");
        o.special(MIDDLE);
        let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
        let required = choice.and_then(|c| c.str()) == Some("required");
        if let Some(n) = named {
            if !tools.iter().any(|t| t.0 == n) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
            start = Start::ToolArgs(n.into());
        } else if required {
            if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
            start = Start::ToolName;
        }
        if effort == "no_think" {
            o.special(THINK);
            o.special(THINK_END);
            begun = vec![THINK, THINK_END];
        } else {
            o.special(THINK);
            begun = vec![THINK];
        }
        if start != Start::Text {
            if effort != "no_think" { o.special(THINK_END); begun.push(THINK_END); }
            o.special(TOOL_CALLS);
            if let Start::ToolArgs(n) = &start { o.special(TOOL_CALL); o.text(n); }
        }
    }
    o.flush();
    let schemas = tools.iter().map(|t| (t.0.clone(), t.1.get("parameters").cloned().unwrap_or(J::Null))).collect();
    Ok(Prompt { ids: o.ids, start, tools: tools.into_iter().map(|t| t.0).collect(), base, pictures: o.pictures, begun, schemas })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::Memory;
    use crate::tok::hy4_test_gguf;
    use std::sync::OnceLock;

    const S: &str = ":6124c78e";
    fn tk() -> &'static Tokenizer {
        static TK: OnceLock<Tokenizer> = OnceLock::new();
        TK.get_or_init(|| Tokenizer::load(&hy4_test_gguf(S)).unwrap())
    }
    fn bar(name: &str) -> String { format!("<｜{name}{S}｜>") }
    fn ctrl(name: &str) -> String { format!("<{name}{S}>") }
    fn hy_start() -> String { bar("hy_start") }
    fn hy_middle() -> String { bar("hy_middle") }
    fn hy_end() -> String { bar("hy_end") }
    fn think() -> String { ctrl("think") }
    fn think_end() -> String { ctrl("/think") }
    fn tool_calls() -> String { ctrl("tool_calls") }
    fn tool_calls_end() -> String { ctrl("/tool_calls") }
    fn tool_call() -> String { ctrl("tool_call") }
    fn tool_call_end() -> String { ctrl("/tool_call") }
    fn arg_key() -> String { ctrl("arg_key") }
    fn arg_key_end() -> String { ctrl("/arg_key") }
    fn arg_value() -> String { ctrl("arg_value") }
    fn arg_value_end() -> String { ctrl("/arg_value") }
    fn tool_response() -> String { ctrl("tool_response") }
    fn tool_response_end() -> String { ctrl("/tool_response") }
    fn reasoning_mode() -> String { bar("reasoning_mode") }
    fn turn(role: &str, content: &str) -> String { format!("{}{}{}{}{}", hy_start(), role, hy_middle(), content, hy_end()) }
    fn decode(tk: &Tokenizer, ids: &[u32]) -> String {
        let mut out = Vec::new();
        for &id in ids { out.extend_from_slice(tk.bytes(id)); }
        String::from_utf8(out).unwrap()
    }
    fn controls(ids: &[u32]) -> Vec<u32> { ids.iter().copied().filter(|&i| i >= 120000).collect() }
    fn prompt(body: &str) -> Prompt { build(&J::parse(body).unwrap(), tk(), &Memory::default(), None).unwrap() }
    fn tools_prompt(tools: &[&str]) -> String {
        let mut s = String::from("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        s.push_str(&tools.join("\n"));
        s.push_str("\n</tools>\n\nFor function call returns, you should first print ");
        s.push_str(&tool_calls());
        s.push_str("\nFor each function call, you should return object like:\n");
        s.push_str(&tool_call());
        s.push_str("{function-name}");
        s.push_str(&arg_key());
        s.push_str("{arg-key-1}");
        s.push_str(&arg_key_end());
        s.push_str(&arg_value());
        s.push_str("{arg-value-1}");
        s.push_str(&arg_value_end());
        s.push_str(&arg_key());
        s.push_str("{arg-key-2}");
        s.push_str(&arg_key_end());
        s.push_str(&arg_value());
        s.push_str("{arg-value-2}");
        s.push_str(&arg_value_end());
        s.push_str("...");
        s.push_str(&tool_call_end());
        s.push_str("\nAt the end of function call returns, you should print ");
        s.push_str(&tool_calls_end());
        s
    }

    #[test] fn system_synthesis_and_generation_prompt() {
        let p = prompt(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        let mut want = String::new();
        want.push_str(&turn("system", &format!("{}{}", reasoning_mode(), "reasoning_effort:high")));
        want.push_str(&turn("user", "Hi"));
        want.push_str(&hy_start()); want.push_str("assistant"); want.push_str(&hy_middle()); want.push_str(&think());
        assert_eq!(decode(tk(), &p.ids), want);
        assert_eq!(controls(&p.ids), vec![START, MIDDLE, REASONING_MODE, END, START, MIDDLE, END, START, MIDDLE, THINK]);
        assert_eq!(p.begun, vec![THINK]);
        assert_eq!(p.start, Start::Text);
        let sys_ids = [vec![START], tk().encode("system"), vec![MIDDLE], vec![REASONING_MODE], tk().encode("reasoning_effort:high"), vec![END]].concat();
        assert_eq!(p.base, sys_ids.len());
    }

    #[test] fn effort_mapping_and_no_think() {
        for (input, want) in [("none", "no_think"), ("off", "no_think"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max"), ("no_think", "no_think")] {
            let p = prompt(&format!(r#"{{"reasoning_effort":"{input}","messages":[{{"role":"user","content":"Hi"}}]}}"#));
            let text = decode(tk(), &p.ids);
            assert!(text.contains(&format!("reasoning_effort:{want}")), "{input}: {text}");
            if want == "no_think" {
                assert!(text.ends_with(&format!("{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), think_end())), "{input}: {text}");
                assert_eq!(p.begun, vec![THINK, THINK_END]);
            } else {
                assert!(text.ends_with(&format!("{}{}{}{}", hy_start(), "assistant", hy_middle(), think())), "{input}: {text}");
                assert_eq!(p.begun, vec![THINK]);
            }
        }
        for bad in [r#"{"reasoning_effort":"bogus","messages":[{"role":"user","content":"Hi"}]}"#, r#"{"messages":[{"role":"alien","content":"Hi"}]}"#] { assert!(build(&J::parse(bad).unwrap(), tk(), &Memory::default(), None).is_err(), "{bad}"); }
    }

    #[test] fn leading_system_with_tools() {
        let tool = r#"{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#;
        let body = format!(r#"{{"messages":[{{"role":"system","content":"Be brief."}},{{"role":"user","content":"Hi"}}],"tools":[{tool}]}}"#);
        let p = prompt(&body);
        let tool_json = r#"{"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}"#;
        let mut want = String::new();
        want.push_str(&hy_start()); want.push_str("system"); want.push_str(&hy_middle());
        want.push_str(&tools_prompt(&[tool_json]));
        want.push_str("\n\nBe brief.");
        want.push_str(&reasoning_mode()); want.push_str("reasoning_effort:high"); want.push_str(&hy_end());
        want.push_str(&turn("user", "Hi"));
        want.push_str(&hy_start()); want.push_str("assistant"); want.push_str(&hy_middle()); want.push_str(&think());
        assert_eq!(decode(tk(), &p.ids), want);
        assert_eq!(p.tools, vec!["get_weather".to_string()]);
        assert_eq!(p.schemas.len(), 1);
        assert_eq!(p.schemas[0].0, "get_weather");
    }

    #[test] fn synthesized_system_with_tools() {
        let tool = r#"{"type":"function","function":{"name":"f","description":"","parameters":{"type":"object","properties":{}}}}"#;
        let body = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":[{tool}]}}"#);
        let p = prompt(&body);
        let tool_json = r#"{"name": "f", "description": "", "parameters": {"type": "object", "properties": {}}}"#;
        let mut want = String::new();
        want.push_str(&hy_start()); want.push_str("system"); want.push_str(&hy_middle());
        want.push_str(&tools_prompt(&[tool_json]));
        want.push_str(&reasoning_mode()); want.push_str("reasoning_effort:high"); want.push_str(&hy_end());
        want.push_str(&turn("user", "Hi"));
        want.push_str(&hy_start()); want.push_str("assistant"); want.push_str(&hy_middle()); want.push_str(&think());
        assert_eq!(decode(tk(), &p.ids), want);
    }

    #[test] fn preserved_thinking_and_reasoning_precedence() {
        let body = r#"{"messages":[{"role":"user","content":"One"},{"role":"assistant","reasoning":"R1","reasoning_content":"C1","content":"A1"},{"role":"user","content":"Two"},{"role":"assistant","reasoning":"R2","reasoning_content":"C2","content":"A2"}]}"#;
        let text = decode(tk(), &prompt(body).ids);
        assert!(text.contains(&format!("{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), think_end(), "A1")), "{text}");
        assert!(!text.contains("R1") && !text.contains("C1"), "{text}");
        assert!(text.contains(&format!("{}{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), "R2", think_end(), "A2")), "{text}");
        let tool = r#"{"type":"function","function":{"name":"f","description":"","parameters":{"type":"object","properties":{}}}}"#;
        let body = format!(r#"{{"messages":[{{"role":"user","content":"One"}},{{"role":"assistant","reasoning":"R1","content":"A1"}},{{"role":"user","content":"Two"}}],"tools":[{tool}]}}"#);
        let text = decode(tk(), &prompt(&body).ids);
        assert!(text.contains(&format!("{}{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), "R1", think_end(), "A1")), "{text}");
        let body = format!(r#"{{"preserved_thinking":false,"messages":[{{"role":"user","content":"One"}},{{"role":"assistant","reasoning":"R1","content":"A1"}},{{"role":"user","content":"Two"}}],"tools":[{tool}]}}"#);
        let text = decode(tk(), &prompt(&body).ids);
        assert!(!text.contains("R1"), "{text}");
        assert!(text.contains(&format!("{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), think_end(), "A1")), "{text}");
        let body = r#"{"reasoning_effort":"none","messages":[{"role":"user","content":"One"},{"role":"assistant","reasoning":"R1","content":"A1"}]}"#;
        let text = decode(tk(), &prompt(body).ids);
        assert!(!text.contains("R1"), "{text}");
        assert!(text.contains(&format!("{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), think_end(), "A1")), "{text}");
        let body = r#"{"messages":[{"role":"user","content":"One"},{"role":"assistant","reasoning":"R","reasoning_content":"C","content":"A"}]}"#;
        let text = decode(tk(), &prompt(body).ids);
        assert!(text.contains(&format!("{}{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), "R", think_end(), "A")), "{text}");
        let body = r#"{"messages":[{"role":"user","content":"One"},{"role":"assistant","reasoning":"","reasoning_content":"C","content":"A"}]}"#;
        let text = decode(tk(), &prompt(body).ids);
        assert!(text.contains(&format!("{}{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), "C", think_end(), "A")), "{text}");
    }

    #[test] fn tool_calls_and_tool_responses() {
        let body = r#"{"messages":[
            {"role":"user","content":"Hi"},
            {"role":"assistant","reasoning":"think","content":"Let me check.","tool_calls":[
                {"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris","days":3}}},
                {"id":"c2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}
            ]},
            {"role":"tool","tool_call_id":"c2","content":"rain"},
            {"role":"tool","tool_call_id":"c1","content":"sunny"}
        ]}"#;
        let p = prompt(body);
        let call = |name: &str, args: &[(&str, &str)]| {
            let mut s = format!("{}{}", tool_call(), name);
            for (k, v) in args { s.push_str(&format!("{}{}{}{}{}{}", arg_key(), k, arg_key_end(), arg_value(), v, arg_value_end())); }
            s.push_str(&tool_call_end());
            s
        };
        let mut want = String::new();
        want.push_str(&turn("system", &format!("{}{}", reasoning_mode(), "reasoning_effort:high")));
        want.push_str(&turn("user", "Hi"));
        want.push_str(&hy_start()); want.push_str("assistant"); want.push_str(&hy_middle());
        want.push_str(&think()); want.push_str("think"); want.push_str(&think_end()); want.push_str("Let me check.");
        want.push_str(&tool_calls());
        want.push_str(&call("get_weather", &[("city", "Paris"), ("days", "3")]));
        want.push_str(&call("get_weather", &[("city", "Rome")]));
        want.push_str(&tool_calls_end());
        want.push_str(&hy_end());
        want.push_str(&hy_start()); want.push_str("tool"); want.push_str(&hy_middle());
        want.push_str(&tool_response()); want.push_str("sunny"); want.push_str(&tool_response_end());
        want.push_str(&tool_response()); want.push_str("rain"); want.push_str(&tool_response_end());
        want.push_str(&hy_end());
        want.push_str(&hy_start()); want.push_str("assistant"); want.push_str(&hy_middle()); want.push_str(&think());
        assert_eq!(decode(tk(), &p.ids), want);
        // Missing ids fall back to the original order of the tool messages.
        let body = r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","tool_calls":[{"id":"c1","function":{"name":"f","arguments":{}}},{"id":"c2","function":{"name":"f","arguments":{}}}]},{"role":"tool","content":"first"},{"role":"tool","content":"second"}]}"#;
        let text = decode(tk(), &prompt(body).ids);
        assert!(text.find("first").unwrap() < text.find("second").unwrap(), "{text}");
    }

    #[test] fn memory_reuse() {
        let tk = tk();
        let mut memory = Memory::default();
        let msg = J::parse(r#"{"role":"assistant","reasoning":"think","content":"Hello"}"#).unwrap();
        let key = meaning_of(&msg).unwrap();
        let stored = [vec![THINK], tk.encode("think"), vec![THINK_END], tk.encode("Hello")].concat();
        memory.add(key, stored);
        let body = J::parse(r#"{"messages":[{"role":"user","content":"One"},{"role":"assistant","reasoning":"think","content":"Hello"},{"role":"user","content":"Two"}]}"#).unwrap();
        let p = build(&body, tk, &memory, None).unwrap();
        let text = decode(tk, &p.ids);
        assert!(text.contains(&format!("{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), think_end(), "Hello")), "{text}");
        assert!(!text.contains(&format!("{}{}{}", think(), "think", think_end())), "{text}");
        let body = J::parse(r#"{"messages":[{"role":"user","content":"One"},{"role":"assistant","reasoning":"think","content":"Hello"}]}"#).unwrap();
        let p = build(&body, tk, &memory, None).unwrap();
        let text = decode(tk, &p.ids);
        assert!(text.contains(&format!("{}{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), "think", think_end(), "Hello")), "{text}");
        let body = J::parse(r#"{"messages":[{"role":"user","content":"One"},{"role":"assistant","reasoning":"other","content":"Hello"}]}"#).unwrap();
        let p = build(&body, tk, &memory, None).unwrap();
        let text = decode(tk, &p.ids);
        assert!(text.contains(&format!("{}{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), "other", think_end(), "Hello")), "{text}");
    }

    #[test] fn open_and_last_assistant() {
        let p = prompt(r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}"#);
        let mut want = String::new();
        want.push_str(&turn("system", &format!("{}{}", reasoning_mode(), "reasoning_effort:high")));
        want.push_str(&turn("user", "Hi"));
        want.push_str(&hy_start()); want.push_str("assistant"); want.push_str(&hy_middle());
        want.push_str(&think()); want.push_str(&think_end()); want.push_str("Hello"); want.push_str(&hy_end());
        assert_eq!(decode(tk(), &p.ids), want);
        assert!(p.begun.is_empty());
        assert_eq!(p.start, Start::Text);
        let p = prompt(r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello","prefix":true}]}"#);
        let mut want = String::new();
        want.push_str(&turn("system", &format!("{}{}", reasoning_mode(), "reasoning_effort:high")));
        want.push_str(&turn("user", "Hi"));
        want.push_str(&hy_start()); want.push_str("assistant"); want.push_str(&hy_middle()); want.push_str("Hello");
        assert_eq!(decode(tk(), &p.ids), want);
        assert!(p.begun.is_empty());
        assert_eq!(p.start, Start::Text);
    }

    #[test] fn base_and_tool_choice() {
        let p = prompt(r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]}"#);
        let sys_ids = [vec![START], tk().encode("system"), vec![MIDDLE], tk().encode("Be brief."), vec![REASONING_MODE], tk().encode("reasoning_effort:high"), vec![END]].concat();
        assert_eq!(p.base, sys_ids.len());
        let tool = r#"{"type":"function","function":{"name":"f","description":"","parameters":{"type":"object","properties":{}}}}"#;
        let body = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":[{tool}],"tool_choice":{{"type":"function","function":{{"name":"f"}}}}}}"#);
        let p = prompt(&body);
        assert_eq!(p.start, Start::ToolArgs("f".into()));
        assert_eq!(p.begun, vec![THINK, THINK_END]);
        let text = decode(tk(), &p.ids);
        assert!(text.ends_with(&format!("{}{}{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), think_end(), tool_calls(), tool_call(), "f")), "{text}");
        let body = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":[{tool}],"tool_choice":"required"}}"#);
        let p = prompt(&body);
        assert_eq!(p.start, Start::ToolName);
        assert!(decode(tk(), &p.ids).ends_with(&format!("{}{}{}{}{}{}", hy_start(), "assistant", hy_middle(), think(), think_end(), tool_calls())), "{text}");
        let body = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":[{tool}],"tool_choice":{{"type":"function","function":{{"name":"nope"}}}}}}"#);
        assert!(build(&J::parse(&body).unwrap(), tk(), &Memory::default(), None).is_err());
        let body = r#"{"messages":[{"role":"user","content":"Hi"}],"tool_choice":"required"}"#;
        assert!(build(&J::parse(body).unwrap(), tk(), &Memory::default(), None).is_err());
    }

    #[test] fn picture_layout_places_media_between_markers() {
        use crate::picture::{Kind, Picture, Rgb};
        use std::sync::Arc;
        let img = |w, h, v| Rgb { w, h, px: vec![v; w * h * 3] };
        let p1 = Arc::new(Picture::new(Kind::Hy, 1, &img(64, 64, 40)).unwrap());
        let p2 = Arc::new(Picture::new(Kind::Hy, 2, &img(100, 80, 80)).unwrap());
        assert_eq!((p1.tokens(), p2.tokens()), (6, 8));
        let look = |u: &str| -> Result<Arc<Picture>, String> {
            match u { "img:one" => Ok(p1.clone()), "img:two" => Ok(p2.clone()), _ => Err(format!("unknown picture {u}")) }
        };
        let body = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Compare "},{"type":"image_url","image_url":{"url":"img:one"}},{"type":"text","text":" with "},{"type":"image","image":"img:two"},{"type":"text","text":" now"}]}]}"#;
        let p = build(&J::parse(body).unwrap(), tk(), &Memory::default(), Some(&look)).unwrap();
        assert_eq!(p.pictures.len(), 2);
        assert_eq!(p.pictures[0].0, p.ids.iter().position(|&x| x == IMAGE_START).unwrap() + 1);
        assert_eq!(p.pictures[1].0, p.ids.iter().rposition(|&x| x == IMAGE_START).unwrap() + 1);
        for ((at, pic), want) in p.pictures.iter().zip([&p1, &p2]) {
            assert_eq!(p.ids[at - 1], IMAGE_START);
            assert_eq!(&p.ids[*at..*at + want.tokens()], want.ids().collect::<Vec<_>>());
            assert_eq!(p.ids[at + want.tokens()], IMAGE_END);
        }
        assert_eq!(p.ids.iter().filter(|&&x| x == IMAGE_START).count(), 2);
        assert_eq!(p.ids.iter().filter(|&&x| x == IMAGE_END).count(), 2);
        assert!(!p.ids.contains(&IMAGE_PAD));
    }

    #[test] fn tool_json_filters_keys() {
        let tool = r#"{"type":"function","function":{"name":"f","description":"d","strict":true,"defer_loading":false,"parameters":{"type":"object","properties":{}}}}"#;
        let body = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":[{tool}]}}"#);
        let text = decode(tk(), &prompt(&body).ids);
        assert!(text.contains(r#"{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}"#), "{text}");
        assert!(!text.contains("strict") && !text.contains("defer_loading"), "{text}");
    }
}
