"""Measure fresh prompt processing, excluding cached prefixes and decode."""
import json
import os
import statistics
import urllib.request

url = "http://127.0.0.1:" + os.getenv("PYROCLAST_PORT", "7878").split(",")[0]


def run():
    if json.load(urllib.request.urlopen(url + "/stats", timeout=5))["active"]:
        raise RuntimeError("Server is busy")
    sizes = (320, 360, 460, 600) if os.getenv("PYROCLAST_BENCH_MEDIUM") == "1" else (80, 360, 1150, 2500)
    rates = {n: [] for n in sizes}
    for i in range(4):
        for n in sizes:
            # Change the first word so the cache cannot reuse the document.
            prefix = "Amber Birch Copper Delta Elm Fox Gold Harbor Ivy June Kite Lemon Maple North Ocean Pine".split()[4*i+sizes.index(n)]
            doc = "".join(f"Item {j}: warehouse {j%23} contains {j*19%977} green boxes.\n" for j in range(n))
            prompt = prefix + "\n" + doc + "Reply with just the number of boxes for item 17."
            data = dict(messages=[dict(role="user", content=prompt)], max_tokens=12,
                        temperature=0, seed=42, reasoning_effort="none")
            req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(data).encode(),
                                         {"Content-Type": "application/json"})
            reply = json.load(urllib.request.urlopen(req, timeout=120))
            t = reply["timings"]
            if t["cache_n"] > 10:
                raise RuntimeError(f"Unexpected cached prefix: {t}")
            answer = reply["choices"][0]["message"]["content"]
            print(i, n, t["prompt_n"], t["cache_n"], t["prompt_ms"], t["prompt_per_second"], repr(answer), flush=True)
            if i:
                rates[n].append(t["prompt_per_second"])
    for n in sizes:
        print("median", n, statistics.median(rates[n]), flush=True)


if __name__ == "__main__":
    run()
