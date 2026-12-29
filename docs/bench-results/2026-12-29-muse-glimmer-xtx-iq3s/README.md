# Muse Glimmer 1.5 30B GSQ-RCO IQ3_S on an RX 7900 XTX, Linux — tuned and measured

RX 7900 XTX 24 GB (gfx1100, RDNA 3), Ryzen 7 9800X3D (8 cores, AVX-512), 64 GB RAM (no swap,
no zram), Arch Linux, ROCm 10.2, Pyroclast 0.6.8. Model
`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (13.4 GB) with its `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`
drafter (1.88 GB), auto-loaded from the model's folder. Everything on the card: 12.3 GiB of
weights and working memory, 8.7 GiB left for the chat's KV at the default `--reserve 3`, giving
698,368 tokens of context.

## The tuned config and why

`--guess 5`, everything else default. The drafter itself emits only ~3.17 tokens per pass on
hard texts whatever the guess cap is (sweep of 3→8: mean 120.9 → 122.6 tok/s at 5, flat after),
so the community's "draft tokens 10–15" advice — a llama.cpp number — does not transfer here;
Pyroclast's DFlash block saturates near 3. Guess 5 still wins on hard/low-acceptance texts and
at depth (+5–8% decode), and is neutral on easy prompts where acceptance is already high.

Prefill is capped: Muse refuses chunks above 1536 whatever `--chunk` says ("room for 0 tokens"
at 4096+ under the default reserve), and reading sits at the engine's published ceiling
(~1,500 tok/s; the 3-bit page publishes 1,494–1,576). KV formats save memory, not time, on this
arm too: at a 16,902-token prompt, f16 reads 1,508–1,512 tok/s, int8 1,493–1,495 (it needs
`--reserve 2` to fit, and then gives the full 1,048,576), k6v4 1,471–1,478, q4_0 1,487–1,490
with half the context. The drafter stays on: without it, decode at depth falls to 65.8–81.1
tok/s against ~230 with it.

## Commands and output

`pyroclast bench --model ~/projects/models/Muse-Glimmer-1.5-30B-GSQ-RCO --pp 8000 --tg 256
--rounds 3 --guess 5` (the tuned config; the same protocol with the default guess is within
noise of it):

~~~
round 1: read 8000 tokens in 5.198 s = 1539 tok/s
         wrote 256 tokens: 277.1 tok/s, 26.29 ms per pass, 7.29 tokens per pass (221 of 458 guesses right)
round 2: read 8000 tokens in 5.181 s = 1544 tok/s
         wrote 256 tokens: 217.1 tok/s, 26.10 ms per pass, 5.67 tokens per pass (211 of 551 guesses right)
round 3: read 8000 tokens in 5.184 s = 1543 tok/s
         wrote 256 tokens: 204.0 tok/s, 26.04 ms per pass, 5.31 tokens per pass (208 of 590 guesses right)
~~~

Writes: median 217.1 tok/s, 204.0 to 277.1 (the middle one of three rounds). Reads: median
1,543 tok/s at an 8,000-token prompt, the middle of its three rounds (1,539 / 1,544 / 1,543).
The spread follows speculative acceptance: round 1 ran 7.29 tokens per pass with
48% of guesses landing, round 3 ran 5.31 with 35%.

The same protocol at 16,902 prompt tokens (`--pp 16902 --tg 128`, draft on): 230.4 and 219.9
tok/s writing, 5.77–6.05 tokens per pass — the drafter holds up at twice the depth. Without the
drafter at the same prompt: 65.8 / 69.5 / 81.1 tok/s, 1.22–1.53 tokens per pass.

A short prompt (`--pp 64 --tg 256 --guess 5`): 128.3 / 245.3 / 311.1 tok/s writing, rising to
7.08 tokens per pass as the rounds go — the built-in prompt is predictable text, and acceptance
climbs with repetition.

## The client-side benchmark (benchmark.py, thinking off, 256 max tokens)

Speed, three repeats of prose / code / json: prose 141.6 / 143.5 / 145.9 tok/s, code 198.3 /
195.1 / 198.6, json 374.9 / 371.3 / 363.8; median generation 198.3 tok/s, TTFT median 0.131 s.

Context ladder, cold then warm (`--ladder 1253,4366,16902`):

~~~
context   1253 rep0: prompt 1492 tok, cold ttft 0.8917 s (~1506.1 tok/s), gen 92.22 tok/s, warm ttft 0.1267 s
context   4366 rep0: prompt 4796 tok, cold ttft 3.0007 s (~1548.3 tok/s), gen 124.43 tok/s, warm ttft 0.1306 s
context  16902 rep0: prompt 17805 tok, cold ttft 11.8195 s (~1506.4 tok/s), gen 122.02 tok/s, warm ttft 0.1409 s
~~~

Decode at depth is 5–8% above the same ladder before the guess change (93.1 / 118.2 / 112.5);
prefill and warm TTFT are unchanged.

## Against the best recorded result online (#81, an RX 9070 XT)

Issue 81 measures the same protocol on a 16 GB RDNA 4 card with the IQ3_XXS file: prefill mean
1,484.3 tok/s, decode mean 184.9 tok/s (rounds 210.5 / 169.9 / 174.4), 5.10–6.38 tokens per
pass, acceptance 30–40%. This card at the same protocol:

| | RX 9070 XT (#81) | this XTX |
|---|---:|---:|
| Prefill at 8K | 1,484 tok/s | 1,540–1,546 (+3.8%) |
| Decode mean at 8K / tg 256 | 184.9 tok/s | ~233 (median 217.1; +26% on the median) |
| Tokens per pass | 5.10–6.38 | 5.31–7.29 |
| Draft acceptance | 30–40% | 32–48% |
| Context selected | 120,832 (16 GB card) | 698,368 (24 GB card) |

The decode gap is bandwidth: the 9070 XT's probe measured ~601 GB/s of GEMV against the XTX's
~960 GB/s. Preffill parity despite the heavier IQ3_S file because at 8K both are compute-bound.
Guess 5 against the default guess at this prompt is identical (232.7 vs 233.3 mean): acceptance
is already high on the bench text, so the cap never binds; the win only shows on hard texts and
at depth. This card also holds ~230 tok/s of decode at a 16,902-token prompt, where #81 measured
at 8,000.

## Caveats

The GPU junction reached 79 °C on the context run (edge-junction delta 33 °C, over the 30 °C
watch limit) — thermal, watch during long runs. No swap and no zram on this box: keep peaks
under ~35 GiB of available RAM. The bench and tune commands need the whole card to themselves:
stop any running server first (`./pyroclast.sh stop`), then restart it after.