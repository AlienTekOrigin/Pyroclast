# Benchmarks

Measured numbers only, each with the machine and settings it was measured with. A number without
a run behind it does not go in this file or in the README.

## Latest run: 2026-12-20

[Full run](bench-results/2026-12-20-pyroclast-xtx-010720/README.md) ·
[results.json](bench-results/2026-12-20-pyroclast-xtx-010720/results.json) ·
[outputs.jsonl](bench-results/2026-12-20-pyroclast-xtx-010720/outputs.jsonl)

- Machine: AMD Radeon RX 7900 XTX (24 GB), AMD Ryzen 9 9950X3D, 96 GB RAM, Windows 11
- Model: NemoChonk Nano 95B A7B (MXFP4_MOE), context 524,288, 4,735 of 14,336 experts in VRAM at start
- Server already running (warm expert cache), loopback, one request at a time (the server is serial)
- Performance: greedy (temperature 0), `reasoning_effort: low`, seeds 1-3, 512-token output cap, 3 rounds per case

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 43 | 233.4 (230.1-278.1) | 154.0 (141.2-162.1) | 0.20 | 2/3 | 3 |
| prompt-4k | 4,095 | 3,466.2 (3,464.5-3,473.0) | 143.8 (141.1-155.4) | 1.22 | 1/3 | 3 |
| prompt-16k | 16,359 | 3,688.5 (3,683.3-3,701.2) | 138.7 (135.2-139.6) | 4.47 | 2/3 | 3 |

Sanity checks: **12/12** (instruction 4/4, retrieval 4/4 at 4K and 16K, tool calls 4/4).

## BetterBench --quick (same benchmark as the Avalon-TP card)

[Run](bench-results/2026-12-20-betterbench-quick/README.md) with [GGZ14/BetterBench](https://github.com/GGZ14/BetterBench)
v26.12.2.2, `--quick`, corpus v1.0, T=0.7, cold prefix cache, decode + prefill phases - the settings
behind chaples55's Avalon-TP card. Weighted decode **169.5 tok/s** (his 1x RX 7900 XT MXFP4_MOE panel:
95.5; his 2x tensor-parallel MXFP4_MOE: 152.0), weighted TTFT p50 232 ms, and end-to-end prefill
2,654 / 3,588 / 3,779 / 3,712 tok/s at 2k/8k/16k/32k (his: 829 / 1,172 / 1,336 / 1,327).
Different machines (7900 XTX + 9950X3D here, 7900 XT + Threadripper 2920X there), 5 passes per
category (BetterBench calls `--quick` too thin to publish), and no concurrency sweep - the full
comparison table and caveats are in the run folder.

## How to read these numbers

- **Read tok/s** is the server's own `prompt_n / prompt_ms`: freshly read prompt tokens only. Tokens
  reused from an earlier conversation never enter the numerator, and every request record carries its
  `cached_tokens` count. For the `short` case the prompt is 43 tokens, so the rate mostly measures
  fixed per-request cost, not reading speed.
- **Decode tok/s** is `(predicted_n - 1) / predicted_ms`, the same figure the server reports as
  `predicted_per_second`. It includes reasoning and answer tokens verified by the model, including
  accepted drafts.
- **Capped** counts requests that reached the 512-token cap still writing. Capped requests stay in
  the speed summaries (the cap is the workload) but would fail a sanity answer.
- Decode falls as context grows (154 to 139 tok/s between a 43-token and a 16,359-token prompt):
  more experts leave VRAM and the KV cache grows. Prompt reading gets faster per token on longer
  prompts because the fixed cost is spread out.
- In ordinary chats the draft head and repeated-text guessing accept more tokens per pass, so decode
  is often higher than in this greedy run; how much depends on how predictable the text is (code
  rewrites guess best). `pyroclast tune` and `pyroclast same` measure that separately.

## Protocol `pyroclast-bench-v1`

`tools/bench.py` sends the workload through the OpenAI-compatible API, streaming, concurrency 1:

1. One warm-up request (excluded from all summaries).
2. Performance: `short`, `prompt-4k`, `prompt-16k`, three rounds each, output cap 512.
   The long prompts are synthetic numbered records (289 records ≈ 4,095 tokens, 1,165 records ≈
   16,359 tokens with this tokenizer; actual counts are recorded per request).
3. Twelve sanity checks: 4 instruction (exact text / JSON answers), 4 retrieval (a value hidden in
   4K or 16K of records at a known position), 4 tool calls (one named function, exact arguments).

Every prompt starts with a per-run marker (`[case <nonce> ...]`). Without it, a repeated prompt
would be served from the conversation cache and the read rate would measure the cache, not the
engine. The warm expert cache is never reset: it is part of how the engine runs, it evolves during
the run, and the VRAM expert count is recorded at the start.

Each run writes `docs/bench-results/<date>-pyroclast-<gpu>-<time>/` with `results.json`
(one record per request, plus summaries and the sanity score), `outputs.jsonl` (the answers) and a
`README.md` with the table above.

## Run it yourself

Only one engine fits on the GPU, so stop Strata/Avalon first, then:

```powershell
..\start-pyroclast.bat                       # or: pyroclast serve
python tools\bench.py --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 9 9950X3D (16-core)" --ram-gib 96
python tools\bench.py --skip-sanity          # quick speed check only
```

Options: `--base` (default `http://127.0.0.1:8083`), `--rounds`, `--out`. The runner refuses to
measure a server that is not a ready Pyroclast (`/health`).

For engine-internal checks without HTTP there is also `pyroclast bench [--pp N] [--tg N]
[--rounds N]`, which reads Pyroclast's own source as the prompt text, and `pyroclast profile`
(per-kernel decode times).

## Limits

- One machine, one GPU, one model, one build. Numbers from another computer are another run, not a
  correction to this table.
- Greedy sampling at temperature 0: real chats at temperature 0.7 write different text and guess at
  different rates.
- The server answers one request at a time, so there is no concurrency throughput to report;
  additional clients queue.
- Model files are not hashed by the runner (the server does not report their paths); record the
  model folder and file sizes by hand when publishing a run from another machine.
