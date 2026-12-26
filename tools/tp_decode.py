"""Time the running two-rank server and sample AMDGPU memory activity."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import threading
import time
import urllib.request

URL = "http://127.0.0.1:" + os.environ.get("PYROCLAST_PORT", "7878").split(",")[0]
SENSORS = [Path("/sys/class/drm") / card / "device/mem_busy_percent" for card in ("card1", "card2")]


def fetch(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def sample(stop, values):
    while not stop.wait(.1):
        try:
            stats = fetch("/stats")
            if stats["decoding"]:
                values.append([int(p.read_text()) for p in SENSORS])
        except OSError:
            return


def run():
    info = fetch("/health")
    if info["status"] != "ok" or fetch("/stats")["active"]:
        raise RuntimeError("Expected a ready, idle server")
    print(info, flush=True)
    q = "Write a detailed tutorial on implementing a binary search tree in Python, with tests, examples and explanations of deletion and traversal."
    notes = "Here are notes for an unrelated project. Ignore the notes when writing your tutorial.\n" + "".join(
        f"Item {i}: warehouse {i%23} contains {i*19%977} green boxes.\n" for i in range(360))
    for tag, prompt in (("short", q), ("long", notes + q)):
        rates, samples = [], []
        for i in range(5):
            stop = threading.Event()
            worker = threading.Thread(target=sample, args=(stop, samples if i else []))
            worker.start()
            try:
                response = fetch("/v1/chat/completions", dict(messages=[dict(role="user", content=prompt)],
                                 temperature=0, seed=42, max_tokens=512, reasoning_effort="none"))
            finally:
                stop.set()
                worker.join()
            t = response["timings"]
            digest = hashlib.sha256(response["choices"][0]["message"]["content"].encode()).hexdigest()[:12]
            print(tag, i, digest, t, flush=True)
            if i:
                rates.append(t["predicted_per_second"])
        print(tag, "median tok/s", statistics.median(rates), "mean decode mem_busy_percent",
              [round(statistics.mean(x), 2) for x in zip(*samples)], "samples", len(samples), flush=True)


if __name__ == "__main__":
    run()
