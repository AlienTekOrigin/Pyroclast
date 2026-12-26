"""Two-rank A/B of the PR #73 port. Each configuration is a fresh server on port 7890, started and stopped by the checkout's own
server-control.sh. Order: A B C D, then D C B A, so that drift does not favour one. Greedy, fixed seed.
usage: ab73.py OUT.json [rounds]"""
import hashlib, json, os, statistics, subprocess, sys, time, urllib.request

LLM = os.path.expanduser("~/LLM/")
OLD, NEW = LLM + "Pyroclast_TP", LLM + "Pyroclast_TP_trial"
CONFIGS = {
    "before": (OLD, {}),
    "attention": (NEW, {"PYROCLAST_READ_AHEAD": "0", "PYROCLAST_RARE": "0"}),
    "attention+ahead": (NEW, {"PYROCLAST_READ_AHEAD": "3", "PYROCLAST_RARE": "0"}),
    "all": (NEW, {}),
}
PORT = "7890"
URL = "http://127.0.0.1:" + PORT


def fetch(path, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode()
    with urllib.request.urlopen(urllib.request.Request(URL + path, data, {"Content-Type": "application/json"}), timeout=timeout) as r:
        return json.load(r)


def control(root, env, what):
    e = dict(os.environ, PYROCLAST_PORT=PORT, PYROCLAST_BIND="127.0.0.1", PYROCLAST_MONITOR="0", PYROCLAST_TP="1", PYROCLAST_DENSE_TP="1",
             PYROCLAST_LEAN="250", PYROCLAST_LOG="/tmp/opencode/ab73-server.log", PYROCLAST_REPO=root, **env)
    subprocess.run([root + "/server-control.sh", what], env=e, check=True, stdout=subprocess.DEVNULL)


NOTES = "Here are notes for an unrelated project. Ignore them.\n" + "".join(f"Item {i}: warehouse {i%23} contains {i*19%977} green boxes.\n" for i in range(360))
CODE = open(OLD + "/src/dist.rs").read()[:14000]
PROMPTS = {
    "tutorial": "Write a detailed tutorial on implementing a binary search tree in Python, with tests, examples and explanations of deletion and traversal.",
    "tutorial, long chat": NOTES + "Write a detailed tutorial on implementing a binary search tree in Python, with tests, examples and explanations of deletion and traversal.",
    "code review": "Explain what this file does, function by function, and name possible faults:\n\n" + CODE,
    "rare names": "Tell a long story about Quetzalcoatlus researcher Przybyszewska, her rival Wojciechowski and the Zygmuntowicz observatory in Szczebrzeszyn. Use their full names often.",
}


def main():
    out, rounds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    runs = []
    for r in range(rounds):
        for name in list(CONFIGS)[:: 1 if r % 2 == 0 else -1]:
            root, env = CONFIGS[name]
            control(root, env, "start")
            try:
                for _ in range(300):
                    time.sleep(2)
                    try:
                        if fetch("/health", timeout=5)["status"] == "ok": break
                    except OSError: pass
                else: raise RuntimeError(name + ": server did not start")
                vram = fetch("/health")["vram_experts"]
                for tag, prompt in PROMPTS.items():
                    for i in range(4):
                        a = fetch("/stats")
                        x = fetch("/v1/chat/completions", dict(messages=[dict(role="user", content=prompt)], temperature=0, seed=42, max_tokens=700, reasoning_effort="none"))
                        b = fetch("/stats")
                        t = x["timings"]
                        runs.append(dict(round=r, config=name, prompt=tag, i=i, vram=vram, text=hashlib.sha256(x["choices"][0]["message"]["content"].encode()).hexdigest()[:12],
                                         stats={k: b[k] - a[k] for k in b if isinstance(b[k], (int, float)) and isinstance(a.get(k), (int, float))}, **t))
                        json.dump(runs, open(out, "w"), indent=1)
            finally:
                control(root, env, "stop")
                time.sleep(10)
    print("median of the replies after the first one, per launch pooled")
    for tag in PROMPTS:
        for name in CONFIGS:
            v = [x for x in runs if x["config"] == name and x["prompt"] == tag and x["i"]]
            med = lambda f: statistics.median(map(f, v))
            print(f"{tag:20} {name:16} {med(lambda x: x['predicted_per_second']):7.1f} tok/s  {med(lambda x: x['predicted_ms'] / max(1, x['predicted_n'] - x['draft_n_accepted'])):6.3f} ms/pass  {med(lambda x: x['predicted_n'] / max(1, x['predicted_n'] - x['draft_n_accepted'])):5.3f} tok/pass  accepted {med(lambda x: x['draft_n_accepted']):5.0f} of {med(lambda x: x['draft_n']):5.0f}  n {med(lambda x: x['predicted_n']):4.0f}  range {min(x['predicted_per_second'] for x in v):.1f}-{max(x['predicted_per_second'] for x in v):.1f}  texts {sorted({x['text'] for x in v})}  vram {sorted({x['vram'] for x in v})}")


main()
