"""Tests a running Pyroclast server from outside, the way opencode uses it. Prints one line per check."""
import http.client, json, socket, sys, threading, time, urllib.error, urllib.request

B = "http://127.0.0.1:8083"
bad = 0
def check(name, ok, info=""):
    global bad
    bad += not ok
    print(("ok      " if ok else "FAILED  ") + name + (f"  | {info}" if info else ""), flush=True)
def get(p, port=8083): return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}{p}", timeout=10))
def post(body, headers={}, timeout=300):
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try: return 200, json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def stream(body):
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(), {"Content-Type": "application/json"})
    out = {"text": "", "think": "", "calls": [], "finish": None, "usage": None, "timings": None, "done": False}
    for l in urllib.request.urlopen(r, timeout=300):
        l = l.decode("utf8").strip()
        if not l: continue
        assert l.startswith("data: "), l
        if l == "data: [DONE]": out["done"] = True; continue
        c = json.loads(l[6:])
        out["usage"] = c.get("usage") or out["usage"]; out["timings"] = c.get("timings") or out["timings"]
        for x in c["choices"]:
            d = x["delta"]
            out["text"] += d.get("content") or ""; out["think"] += d.get("reasoning_content") or ""; out["calls"] += d.get("tool_calls") or []
            out["finish"] = x["finish_reason"] or out["finish"]
    return out
u = lambda t: {"role": "user", "content": t}
T = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
     {"type": "function", "function": {"name": "write_file", "description": "Writes a text file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]

# what the plugin and the launchers look at
h, h2 = get("/health"), get("/health", 8082)
check("health on both ports", h["status"] == "ok" and h2["arch"] == "nemochonk" and h["shim"] == "nemochonk-tools", f"context {h['max_ctx']}, {h['vram_experts']} experts in VRAM")
check("models", get("/v1/models")["data"][0]["id"].startswith("NemoChonk"))

# answers
c, r = post({"messages": [u("What is 17 * 23? Answer with the number only.")], "temperature": 0, "reasoning_effort": "none"})
check("short answer without reasoning", c == 200 and "391" in r["choices"][0]["message"]["content"] and "reasoning_content" not in r["choices"][0]["message"], r["choices"][0]["message"]["content"][:60])
s = stream({"messages": [{"role": "system", "content": "Answer briefly."}, u("Why is the sky blue? Use one emoji and the word café.")], "reasoning_effort": "low", "seed": 3})
check("streamed answer with reasoning", s["done"] and s["finish"] == "stop" and s["think"] and s["text"] and s["usage"]["completion_tokens"] > 10 and "\ufffd" not in s["text"], s["text"][:110].replace("\n", " "))
st = get("/stats")
check("stats", st["active"] == 0 and st["decoding"] == 0 and st["tokens_total"] > 10 and st["last"]["predicted_n"] > 0)

# tools: a whole round trip
m = [u("What is the weather in Oslo and in Lima? Use the tool for both.")]
s = stream({"messages": m, "tools": T, "temperature": 0})
args = [json.loads(x["function"]["arguments"]) for x in s["calls"]]
check("tool calls", s["finish"] == "tool_calls" and [a.get("city") for a in args] == ["Oslo", "Lima"] and [x["index"] for x in s["calls"]] == [0, 1] and len({x["id"] for x in s["calls"]}) == 2, str(args))
m += [{"role": "assistant", "content": s["text"], "reasoning_content": s["think"], "tool_calls": s["calls"]}] + [{"role": "tool", "tool_call_id": x["id"], "content": t} for x, t in zip(s["calls"], ["-3 C, snow", "24 C, sunny"])]
s = stream({"messages": m, "tools": T, "temperature": 0})
check("answer from the tool results", s["finish"] == "stop" and "3" in s["text"] and "24" in s["text"], s["text"][:110].replace("\n", " "))
unread = lambda s: s["usage"]["prompt_tokens"] - s["usage"]["prompt_tokens_details"]["cached_tokens"]
check("earlier part of the chat reused", unread(s) < 40, f"read {unread(s)} of {s['usage']['prompt_tokens']} tokens")
# opencode sends tool arguments back without the spaces the model wrote
w = stream({"messages": [u("Write a file poem.txt with a poem of 20 lines about rain.")], "tools": T, "temperature": 0})
back = [{**c, "function": {**c["function"], "arguments": json.dumps(json.loads(c["function"]["arguments"]), separators=(",", ":"), ensure_ascii=False)}} for c in w["calls"]]
changed = [c["function"]["arguments"] for c in back] != [c["function"]["arguments"] for c in w["calls"]]
s = stream({"messages": [u("Write a file poem.txt with a poem of 20 lines about rain."), {"role": "assistant", "content": w["text"], "reasoning_content": w["think"], "tool_calls": back}, {"role": "tool", "tool_call_id": w["calls"][0]["id"], "content": "Created."}], "tools": T, "temperature": 0})
check("an answer sent back with other spaces is not read again", changed and w["usage"]["completion_tokens"] > 100 and unread(s) < 15, f"wrote {w['usage']['completion_tokens']}, then read {unread(s)} tokens")
rules = {"role": "system", "content": "You are a test. Rules:\n" + "".join(f"Rule {i}: never say {i * 31 % 997}.\n" for i in range(300))}
n1 = stream({"messages": [rules, u("Say hi.")], "max_tokens": 30}); stream({"messages": [u("Something else entirely?")], "max_tokens": 10}); n2 = stream({"messages": [rules, u("Name a colour.")], "max_tokens": 30})
check("a new chat does not read the same instructions again", unread(n1) > 2000 and unread(n2) < 40, f"read {unread(n1)}, then {unread(n2)} tokens")
s = stream({"messages": [u("Write a Python file fizz.py with a fizzbuzz function, 3 unit tests, and a docstring containing \"quotes\" and a backslash \\.")], "tools": T, "temperature": 0.7, "seed": 1})
a = json.loads(s["calls"][0]["function"]["arguments"]) if s["calls"] else {}
try: compile(a.get("content", "("), "fizz", "exec"); good = True
except SyntaxError as e: good = False
check("a whole file as tool argument is valid Python", good, f"{len(a.get('content', ''))} characters")
c, r = post({"messages": [u("Hello there!")], "tools": T, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 60, "temperature": 0})
check("forced tool", c == 200 and r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather" and r["choices"][0]["finish_reason"] == "tool_calls")
c, r = post({"messages": [u("Weather in Rome?")], "tools": T, "tool_choice": "required", "temperature": 0})
check("required tool", c == 200 and r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather")

# limits and errors
c, r = post({"messages": [u("Count from 1 to 50, separated by spaces.")], "stop": ["12"], "temperature": 0, "reasoning_effort": "none"})
check("stop string", r["choices"][0]["message"]["content"].rstrip().endswith("11") and r["choices"][0]["finish_reason"] == "stop", r["choices"][0]["message"]["content"][-12:])
c, r = post({"messages": [u("Tell me a story.")], "max_tokens": 20})
check("length limit", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 20)
check("wrong requests get error 400", [post(x)[0] for x in ({}, {"messages": []}, {"messages": [u("x")], "temperature": "hot"}, {"messages": [{"role": "alien", "content": "x"}]}, {"messages": [u("x")], "n": 2}, {"messages": [u("x")], "response_format": {"type": "json_object"}})] == [400] * 6)
check("web pages from elsewhere are refused", post({"messages": [u("x")]}, {"Origin": "https://example.com"})[0] == 403 and post({"messages": [u("x")]}, {"Host": "evil.example"})[0] == 403)
c, r = post({"messages": [u("word " * 600000)]})
check("too long a prompt", c == 400 and "exceeds the available context size" in r["error"]["message"], r["error"]["message"][:80])
c, r = post({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is in the picture?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}], "temperature": 0})
check("a picture gives an honest answer, not an error", c == 200, r["choices"][0]["message"]["content"][:110].replace("\n", " "))

# a client that leaves: while writing, and while a long prompt is read
def leave(body, wait):
    k = http.client.HTTPConnection("127.0.0.1", 8083); k.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}), {"Content-Type": "application/json"}); time.sleep(wait)
    k.sock.shutdown(socket.SHUT_RDWR) if k.sock else None; k.close()
    t = time.time()
    while get("/stats")["active"] and time.time() - t < 60: time.sleep(0.1)
    return time.time() - t
t = leave({"messages": [u("Write a very long novel.")]}, 2)
check("client leaves while the answer is written", t < 3, f"free after {t:.1f} s")
t = leave({"messages": [u("".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range(5000)))]}, 1.5)
check("client leaves while a long prompt is read", t < 12, f"free after {t:.1f} s")
s = stream({"messages": [u("".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range(5000)) + "\nWhat is the value in line 4321? And in line 77?")], "temperature": 0})
check("the cancelled prompt sent again is read correctly", all(str(i * 7919 % 10007) in s["text"] for i in (4321, 77)), f"{s['usage']['prompt_tokens_details']['cached_tokens']} of {s['usage']['prompt_tokens']} tokens reused; " + s["text"][:90].replace("\n", " "))
s = stream({"messages": [u("".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range(430)) + "\nIgnore the lines. Count from 1 to 250, separated by single spaces, nothing else.")], "temperature": 0, "reasoning_effort": "none"})
n0, n1 = s["usage"]["prompt_tokens"], s["usage"]["total_tokens"]
check("context grows while writing", s["text"].split() == [str(i) for i in range(1, 251)] and n0 < 4096 < n1, f"{n0} to {n1} tokens")

# two conversations in turns: each must continue from its own state with exactly the text it would have had alone
doc = lambda k: f"Notes of group {k}.\n" + "".join(f"Item {i}: code {k}{i * 7919 % 10007}, owner {['Ana', 'Bo', 'Cy', 'Di'][i * k % 4]}.\n" for i in range(700))
ask = lambda k, q: {"messages": [u(doc(k) + q)], "temperature": 0, "max_tokens": 300}
def turn(k, before): return {**ask(k, "Who owns item 5?"), "messages": [u(doc(k) + "Who owns item 5?"), {"role": "assistant", "content": before["text"], "reasoning_content": before["think"]}, u("And what is the code of item 650? Then list the codes and owners of items 640 to 649.")]}
a1 = stream(ask(1, "Who owns item 5?")); alone = stream(turn(1, a1)) # this one never left the engine
b1 = stream(ask(2, "Who owns item 5?")); a2 = stream(turn(1, a1)); b2 = stream(turn(2, b1))
ca, cb = (x["usage"]["prompt_tokens_details"]["cached_tokens"] for x in (a2, b2))
check("switching between two long chats keeps both", min(ca, cb) > 0.98 * a2['usage']['prompt_tokens'], f"reused {ca} and {cb} of {a2['usage']['prompt_tokens']} tokens, ready in {a2['timings']['prompt_ms']:.0f} ms")
check("same text after a switch as without one", (a2["text"], a2["think"]) == (alone["text"], alone["think"]), f"{a2['usage']['completion_tokens']} tokens: " + a2["text"][:90].replace("\n", " "))
want = f"1{650 * 7919 % 10007}"
check("the restored chat knows its own document", want in a2["text"] + a2["think"], f"code {want}")

# several at once: they wait for each other
res = {}
ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, post({"messages": [u(f"Repeat exactly: token-{i}-{i * 37}")], "temperature": 0, "reasoning_effort": "none"})[1]["choices"][0]["message"]["content"])) for i in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
check("four requests at once, answers not mixed up", all(f"token-{i}-{i * 37}" in res[i] for i in range(4)))
check("idle again", get("/stats")["active"] == 0 and get("/stats")["decoding"] == 0)
print(f"{'ALL CHECKS PASSED' if not bad else f'{bad} CHECKS FAILED'}")
sys.exit(bad > 0)
