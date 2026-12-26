# NemoChonk on two GPUs — TP/EP status report

## Pictures

Two-rank mode reads pictures. `nemo-tp.sh` passes the mmproj file by default; `PYROCLAST_EYES=` starts without it.
Rank 0 has the only reader and reads for both. Rank 1 makes the same room in VRAM, waits, and takes the values from the shared
`Picture`, so both ranks see identical input. Which pictures have to be read is decided once, on the server thread
(`SetPictures`), and is not affected by cancelling: a rank that looked for itself could take different steps from its peer.
The reader's 3.1 GiB come into RAM with the first picture and stay there. `store::KEEP_FREE` keeps that room free from the
start: some more experts then live in VRAM only, as in low RAM mode. `PYROCLAST_INBOX_CHECK=1` prints a hash of each reading.

## Low RAM mode

For PCs close to running out of RAM: 500, 1,000, 2,000 or 3,000 of the busiest experts live in VRAM only, without a copy in RAM.
3,000 free about 9.7 GiB and 2,000 about 6.5 (measured); 500 and 1,000 in proportion. The switch at the top right of the dashboard
turns it on and off, Change beside it opens the list of amounts; in the terminal view these are L and O.
Every change restarts the server after a confirmation. The number is kept in `.low-ram-mode`; without that file the mode is off.
`nemo-tp.sh` turns it into `PYROCLAST_LEAN`, which counts per GPU. If the server does not start, the display goes back to the old mode.
At 3,000, prefill and decode were about as fast as without it, and the 35 server checks passed. Smaller amounts were not timed.

## Linear attention split by heads in decode

Each card runs 12 of the 24 linear-attention heads in decode and exchanges the outputs through the VRAM inboxes. It needs
those inboxes: with `PYROCLAST_TP_INBOX=host` decode replicates linear attention as before. `PYROCLAST_TP_INBOX=7` keeps the
inboxes but turns only this split off. `whole_state()` merges the recurrent state at the end of `generate` and `feed`; any new
caller of `pass` has to do the same. See [results](bench-results/2026-12-25-decode-heads/README.md).

## VRAM inboxes for decode exchanges

Routed-expert, dense and vocabulary exchanges in decode write straight into uncached VRAM on the peer card, with
four rotating slots; each rank polls and reads local memory. `PYROCLAST_TP_INBOX=host` restores the host mailboxes,
which are also used if peer access is unavailable at start. `PYROCLAST_INBOX_CHECK=1` verifies each exchange (diagnostic).
Prefill exchanges still go through host memory. See [results](bench-results/2026-12-25-vram-inbox/README.md).

## LDS layout for the gfx1100 WMMA up projection

The wide MXFP4 TP up projection now permutes the token index within
each 16-row LDS block. `PYROCLAST_LDS_UP=0` restores the preceding
WMMA layout. `PYROCLAST_CHECK_LDS_UP=1` compares both layouts on
every affected batch with CPU readback; use it only for diagnostics.
The down projection, decode and single-card paths are unchanged.
See [paired and end-to-end measurements](bench-results/2026-12-25-lds/README.md).

## RDNA 3 WMMA expert up projection

On gfx1100, the two-rank prefill path uses 128 output rows per workgroup
for wide routed expert up projections. This keeps the original FP32
accumulation order. The down projection, short groups, single-GPU path
and decode are unchanged. Set `PYROCLAST_WMMA_UP=0` before launch to
restore the original 256-row kernel. `PYROCLAST_CHECK_EXPERT_TP=1` also
checks the new tile against the original and is slow.

See [paired kernel and server results](bench-results/2026-12-25-wmma/README.md).

## Grouped MXFP4 prefill

For TP chunks of 4096–6143 tokens, the launcher enables
`PYROCLAST_EXPERT_TAILS=1`. Within each expert batch, groups with up to
64 tokens use the existing 64-token kernels. Larger groups use 128-token
kernels. Only descriptors move; task indices and activation offsets stay
fixed. Set the variable to `0` to disable. The 32-token tile and alternative
weight unpacking experiments did not improve sustained throughput.

`PYROCLAST_BENCH_MEDIUM=1 python3 tools/tp_prefill.py` measures the range
around the cutoff. Two runs per mode, median uncached prefill tokens/s:

| Tokens | Original | Mixed 64/128 |
| ---: | ---: | ---: |
| 4180 | 5914 / 5883 | 5959 / 5963 |
| 4700 | 6026 / 6002 | 6066 / 6072 |
| 6000 | 6163 / 6126 | 6173 / 6171 |
| 7820 | 6245 / 6218 | 6229 / 6206 |

The last row motivated the upper cutoff. On a 5999-token prompt,
`PYROCLAST_CHECK_EXPERT_TP=1` re-ran affected batches with the original
kernel sizes and compared intermediate activations and expert results
byte-for-byte. They matched. This slow diagnostic copies scratch buffers
to the CPU. Both modes sometimes returned 459 instead of 323 on that
retrieval prompt.

## Linear attention across two GPUs

`nemo-tp.sh` enables `PYROCLAST_GDP_TP=1`. Set it to `0` to replicate
linear attention. In the default tiled prefill path, chunks of at least
1024 tokens split the 24 heads evenly. Each rank projects its own Q,
three K and V groups, and gates, plus all 96 decay and update rows.
The ranks exchange normalized FP16 outputs before the full output
projection. Only the last mixer pass in each layer needs to exchange
FP32 convolution history and recurrent state for the next chunk or decode.
Decode, single-GPU, FP32 and exact prompt paths remain replicated.

Matched `tools/tp_prefill.py` medians in tokens/s:

| Prompt tokens | Replicated | Split |
| ---: | ---: | ---: |
| 1060 | 3587.6 | 3814.4 |
| 4700 | 5508.6 | 6167.6 |
| 15120 | 5719.6 | 6387.1 |
| 34020 | 5428.7 | 6046.3 |

`PYROCLAST_CHECK_GDP_TP=1` forces the split on tiled TP prompts, exchanges
state on every pass, then reruns the full layer's projection through norm
and checks outputs and both states byte-for-byte. Leave `PYROCLAST_CHECK_GDP_PACK`
unset for this test. Checks passed for 23, 15117 and 34017 tokens.
The paired benchmark replies differed on two of 16 requests, with the
correct number in 12 replies per configuration. A separate 34017-token
retrieval replay failed on both (114 and 17 instead of 323). Layer checks
do not establish end-to-end determinism or long-context retrieval accuracy.

## Uncached prefill on two RX 7900 XTX cards

Dense and expert reductions keep the local FP32 partial in the consumed
mixer input buffer. Only the peer reads the published copy over PCIe.
For TP chunks of at least 8192 tokens, each linear-attention projection
packs Q8 blocks and scales into 128×32 tiles once per layer, reusing the
expert scratch buffer across the 2048-token mixer passes. Decode retains
the original layout. `PYROCLAST_CHECK_GDP_PACK=1` forces packing and
compares each projection with the original on both ranks. This slow
diagnostic passed on 15117 uncached tokens.

`python3 tools/tp_prefill.py` sends 16 requests to the idle server and
changes the conversation cache. Rates are median prompt tokens/s after
one warmup and three uncached samples per size, with MTP and dense and
vocabulary TP enabled. The final columns are separate engine launches.

| Approx. tokens | Before | After | After, repeat |
| ---: | ---: | ---: | ---: |
| 1060 | 3438 | 3154 | 3529 |
| 4700 | 5186 | 5509 | 5512 |
| 15120 | 5340 | 5492 | 5711 |
| 34020 | 5135 | 5458 | 5473 |

Short-prompt timing varied. Both builds sometimes answered `17` instead
of `323` on the long retrieval task. Treat this as a speed benchmark.
The two-rank smoke test reproduced the earlier single-card near tie.

## Output projection TP and memory activity

`./nemo-tp.sh` enables dense FFN TP and output TP. Set `PYROCLAST_HEAD_TP=0`
to replicate the vocabulary projection. Direct binary invocations must set
`PYROCLAST_HEAD_TP=1 PYROCLAST_DENSE_TP=1` to exercise both paths.
Rank 0 projects tokens 0–131071, rank 1 projects 131072–262143. Rank 1 also
loads the first 32768 rows for local MTP drafting. Each rank computes four
tiles, publishing the previous tile to coherent host memory while computing
the next. Both samplers receive complete FP32 rows in vocabulary order.
Direct peer reads failed real-model validation despite a passing synthetic
HIP check and were removed.

On this workstation, run `python3 tools/tp_decode.py` against an idle
server (it sends requests and changes the conversation cache). It samples
`card1` and `card2` in sysfs. Each cell below is the median decode tok/s
of four warm 512-token replies, after one warmup per prompt. Both versions
use dense TP and MTP. Generated text and draft acceptance varied.

| Head | 29 tokens | 4725 tokens | Target experts in VRAM |
| --- | ---: | ---: | ---: |
| Replicated, first run | 206.45 | 221.55 | 10046 |
| Split, sequential copy | 207.25 | 231.50 | 10270 |
| Split, overlapping copy | 207.90 | 232.85 | 10270 |
| Replicated, repeat | 202.05 | 229.95 | 10046 |

For the overlapping version, mean decode memory activity was 53.2%/53.0%
on the short prompt and 50.2%/50.2% on the longer prompt. The replicated
repeat measured 55.7%/55.6% and 52.5%/52.4%. These counters measure
controller activity, not GB/s. Timing differences were small.

`ep-smoke` matched each rank's one-token logits across all verification
widths and both ranks agreed bitwise. Against the single-card reference,
decode matched all 23 top tokens; prefill had one near tie (row 16,
KL 0.0081, reference gap 0.0059), within the existing tolerance.

## 2026-12-25 — separate CPU cores for each rank

Both ranks previously pinned their cold-expert services to core 0 and their
spinning workers to the same remaining physical cores. Distributed serving
now defaults to half the physical cores per rank (eight here), starting the
second pool halfway through the core list. `--threads` is per rank; leave it
unset to use the split. This requires rebuilding the engine.

Decode tok/s, median of three warm replies after one warmup, 512 generated
tokens per reply, temperature 0, seed 42, reasoning off, MTP enabled,
131072 context, 2 GiB reserve. The same Python tree tutorial request was
used alone and after warehouse notes. Output text varied between setups.

| Configuration | 29 prompt tokens | 4725 prompt tokens |
| --- | ---: | ---: |
| Prior TP server, shared CPU cores | 104.4 | 110.1 |
| Single GPU 1, v0.5.10 | 178.7 | 197.4 |
| Single GPU 1, TP tree | 177.8 | 196.2 |
| TP, separate CPU cores | 194.6 | 224.8 |

## 2026-12-25 update — first request fixed, MTP enabled

Run `./nemo-tp.sh` for both GPUs with the NemoChonk-MTP head, or set
`PYROCLAST_DRAFT=off` to disable the head. Use `PYROCLAST_TP=0 ./nemo-tp.sh`
for the single-card fallback. (Two-rank mode was text-only at that time; it reads pictures now.)

The earlier investigation below assumed that the global cache plan affected
only the printed counts. It also populated the live VRAM slot table. Filtering
only the loader's copy of the plan left slots for experts it never loaded.
The planner and loader now use the same ownership rule: 7,168 target experts
per rank, plus all 512 MTP experts in reserved VRAM slots on each rank.
Both workers use the same initial RAM budget, coordinate cancellation between
prompt chunks, and keep draft scheduling independent of local clock timings.
The swap path checks ownership and RAM residency; invalid RAM places fail
before pointer arithmetic even in release builds.

On two RX 7900 XTX cards, the 131,072-token configuration served the first
request and passed all 35 checks in `tools/server_test.py`. `ep-smoke` with
`ep-ids.txt` and drafting disabled gave identical ranks for all 23 rows in
each pass, with no top-token differences against the single-GPU reference.
`same --at 5000` on one GPU matched 200/200 tokens with guessing enabled
at temperatures 0, 0.7 and 1. Release unit tests: 102 passed, 5 ignored.

## Historical report (before the fix)

Date: 2026-12-24
Repo: `Pyroclast_TP` (a second instance of Pyroclast; base commit `2d70b11`, v0.5.5). All distributed
work is uncommitted and unpushed. Upstream `Pyroclast` main is `60a32c6` (v0.5.7).
Detailed milestone records: `docs/NEMOCHONK_TP_PLAN.md`. This document is the shareable status.

## TL;DR

- Mode 1 of the two-GPU plan is built: NemoChonk runs with real tensor/expert parallelism — routed
  experts split across both GPUs by contiguous per-block ranges, rank-local engines as threads,
  distributed MoE boundary with a host-staged weighted-partial-sum exchange.
- **M1c (real-model numerical gate): functionally PASSED.** Both ranks produce bitwise-identical
  logits (decode and prefill); distributed prefill vs the single-GPU reference is within the agreed
  KL tolerance; one argmax flip was waived under the pre-agreed near-tie calibration (model-uncertain
  row, §4).
- **M1d (server): built, loads correctly on two RX 7900 XTX, but segfaults on the first request.**
  The fault is pinned to the expert swap-in path; the mechanism is identified down to a RAM copy
  being lost between batch planning and the copy that fetches it. Triage state, ruled-out paths, and
  the two invariant questions we would value your eyes on: §6.
- Context is clamped to 65536 despite `--ctx 131072`; the binding term is the per-rank arena `fit`.
  Per-rank clamp diagnostics are in place; target is ≥182k (§7).
- Mode 2 (layer split for Flash-Next) is deliberately deferred until Mode 1 serves a conversation.

## 1. Goal

One engine, two distribution modes, single-GPU default with distributed opt-in:

- **Mode 1 — TP/EP (this report):** fast NemoChonk. Weights and experts split across both GPUs;
  both cards work on every token.
- **Mode 2 — layer split (later):** capacity mode for Flash-Next (2×VRAM + RAM overflow), the way
  Valinor already does it.

Agreed gate before calling Mode 1 a "TP inference" server: *M1c passes the real-model comparison,
AND M1d serves a conversation.* M1c has passed; M1d loads but does not yet serve.

## 2. Design decisions (frozen)

- **Ownership:** whole routed experts, contiguous 256-expert ranges per 512-block, global IDs
  preserved everywhere (cache tables, mail, stats):
  `expert_owner(id) = (id % 512) / 256`, `local_expert(id) = id % 256`. Shared expert is separate.
- **Exchange:** per-rank weighted partial sums (t×L f32) in double-buffered coherent host memory,
  host-staged mailbox, in-process (rank engines are threads, not processes). Not bit-exact vs
  single-GPU → distributed mode is labelled experimental; M1c compares with a KL tolerance.
- **Shared expert** is added *outside* the merge on both paths; EP kernels cover routed experts only.
- **`d_route`** gains `rank, np`; sentinel `NOT_OWNED = -(1<<24)`; prefill planner `on[i]`:
  1 = owned-hot, 0 = owned-cold, 2 = skip; `p_ep_sum` hot sum uses exact `on == 1`.
- **`reset()`** zeroes EP flags + seq via `Ep::restart()`; must be symmetric across ranks, never
  mid-pass. The server never calls `reset()`, so EP seqs stay monotonic and self-synchronize through
  the exchange.
- **Mailbox discovery:** process-global registry in `dist.rs` (`EP_MAILBOX`, `OnceLock`);
  `ep_register` asserts a single post; `ep_peer` resolves lazily with a 60 s bounded spin, then panics.
- **M1c gate calibration:** an argmax flip is waived only when the row KL is inside tolerance AND the
  reference top-2 margin < `NEAR_TIE = 0.05` AND the distributed pick is in the reference's top-2.
  The rank gate (tolerance 0) is never waived. Confident flips, KL past tolerance, or rank mismatch
  are hard failures.

## 3. Milestone status

| Milestone | What | State |
|---|---|---|
| M1a | Rank-bound engine (device-aware HIP runtime, rank-local `Store`/loaders, `Model::load_rank` / `load_experts_rank`) | Code complete; **live-verified** — both ranks load and bind their devices |
| M1b | Distributed MoE boundary in the graph (EP branches, `dist.rs`, mailbox exchange) | Code complete; verified by M1c — ranks bitwise-identical |
| M1c | `ep-smoke` real-model comparison | **Functionally PASSED** (fourth run, 2026-12-24; §4) |
| M1d | Server integration (`RankedEngine` wrapper, token handshake, guards) | Built; 99 passed / 5 ignored; **first contact: loads ✓, first request ✗ (segfault, §6)** |
| Follow-ups | Rank-aware hot-expert selection; rank-local `vram_experts` bookkeeping; ≥182k context | Deferred / pending (§7, §8) |

## 4. M1c verdict (summary)

Fourth run: functionally PASSED. Both ranks produced bitwise-identical logits on decode and prefill.
The one argmax disagreement (row 16) is model-uncertain, not an implementation error: the reference
decode picks expert 1376 (top-2 margin 0.1585), the reference *prefill* picks 1398 (margin 0.0088),
and the distributed prefill picked 1376 — the reference's own decode answer — with row KL 0.0009 and
ranks bitwise-identical. Waived under the calibration above. Full record and numbers:
`docs/NEMOCHONK_TP_PLAN.md` § "M1c verdict".

## 5. M1d: what was built

- `src/tp.rs` — `RankedEngine`: a persistent worker thread per rank (with HIP device affinity) and
  command channels. Reply-based (wait both ranks): `prepare`, `switch_to`, `open_eyes`, `stats`,
  `generate`, `reset`, `prefill`. Fire-and-forget: `split_at`, `passing`, `set_usual`, `set_memory`,
  `set_pictures`, `sources`, `set_cancel`.
- **Token handshake:** both ranks run the *same* `generate` (same `Sampling` seed; deterministic
  `uniform(seed, pos)`). The wrapper collects both token streams, verifies they are equal, forwards
  rank 0's stream to the server callback once, and sends the keep-token back. A mismatch panics →
  abort (fail-loud, never silent divergence). `f` is called on every drawn token including the last.
- Full audit of `tp.rs`: every trait method routes through the channels; an out-of-step rank ends in
  a loud panic, not corruption.
- `Options` is `Clone`; rank 0's worker sends its built `Options` back; grammar `Rules`/`Machine`
  are `Clone` and given as identical clones to both workers; rank 0's final `Rules` returns via
  `Event::Done`. `times()` → zeroed, `tokens()` → empty on the facade.
- Per-rank RAM budget is computed asymmetrically (each rank halves `win::free_ram()` or `--ram`/2
  less the host share). Ownership is disjoint, so this is accepted.
- **Guards (verified live):** serve-only (`--tp 2` / `--ep 2` error out elsewhere); Tekken family
  only; text-only (`--eyes off`, picture reader refused) and `--draft off`; `stats()` is rank 0
  only; `switch_to`/`prepare` take rank 0's result.

## 6. First live run and the crash (active investigation)

### 6.1 The load succeeds

Verbatim from `launch.log` (gdb batch run, `./launch.sh tp-gdb`):

```
  RAM is short: 4671 experts stay in VRAM only, 7232 others take 22.9 GiB of RAM   (rank 0)
  RAM is short: 4671 experts stay in VRAM only, 7168 others take 22.7 GiB of RAM   (rank 1)
  2497 of this rank's experts stay on the SSD, probing the drive
  2.69 ms to fetch one of them
  rank 0 on device 0: arena 17.33 GiB, 4991 expert slots held aside (3.2 MiB each),
    41943040 B per KV block, KV window 0, fit 65536, cap none, model ctx 1048576,
    --ctx 131072, context up to 65536
  ready after 31.9 s: two ranks on devices 0 and 1, 5530 of 14336 experts in VRAM
    (rank 0's share of the global plan), context up to 65536, prompts in chunks of 16384
listening on http://127.0.0.1:7878/v1
```

Each rank page-locks 22.3 GiB of RAM for its expert store. So for this run: **`on_ssd = true`** and
the `lone` set (VRAM-only experts, no RAM copy) is non-empty on both ranks. (The "4671 / 7232"
counts come from the global plan bookkeeping, not rank-local — a known cosmetic follow-up.)

### 6.2 The crash

The first request (`POST /v1/chat/completions`, "Hello", max_tokens 16) segfaults (exit 139) before
any request-log line. `panic = "abort"` + an unstripped binary confirm a genuine memory error, not a
Rust panic. gdb backtrace (rank-0 worker):

```
Thread 7 "rank-0" received signal SIGSEGV, Segmentation fault.
#0  __memcpy_avx512_unaligned_erms ()
#1  core::ptr::copy_nonoverlapping<u8> ()
#2  pyroclast::hip::Ferry::copy_h2d ()          at src/hip.rs:290
#3  pyroclast::nemochonk::engine::Engine::bring ()   at src/engine.rs:782
#4  pyroclast::nemochonk::engine::Engine::swap_in () at src/engine.rs:896
#5  pyroclast::nemochonk::engine::Engine::generate () at src/engine.rs:1270
#6  pyroclast::tp::worker ()                    at src/tp.rs:187
```

### 6.3 Mechanism (confirmed up to this point)

- `swap_in`'s `Retired` branch (`engine.rs:896`) fetches each batch's moving experts:
  `bring(e, slot(s))`.
- `bring` (`:782`) copies from `Model::expert(e)` = `Store::at(e)` = `base + place[e] * slot`.
- For an expert whose `place == NONE` (`u32::MAX`), that is `base + NONE * slot` — a wild host
  pointer — and the ferry memcpy faults. The `Ferry` branch of `bring` is consistent with this:
  `is_locked(NONE)` is false, so a `NONE` expert always takes the ferry path seen in the backtrace.
- **Why a SIGSEGV and not the assertion firing:** `Store::addr` has
  `debug_assert!((place as usize) < self.places)`, but the release profile sets `debug = 1` —
  line-tables debug info only (which is why the backtrace has line numbers) — and `debug-assertions`
  defaults to *false* in release. The assertion is compiled out, so a `NONE` place silently becomes
  a wild pointer instead of aborting with a message.

### 6.4 Audit: paths ruled out

Every other route by which an expert can reach `bring` was checked and is guarded:

| Path | Guard | Verdict |
|---|---|---|
| `fill()` (`:696`) | `has(e) && owns(e)` | safe |
| `rebalance()` / its caller | goes through guarded pickers | safe |
| `fetch_ahead` / streaming / chunk paths | check `has` / `owns` | safe |
| Service thread heat (`:1449-1451`) | skips `NOT_OWNED` before `used.push`; `debug_assert` that cold experts are owned | heat accumulates on **owned** experts only |
| `Cache::score` (`:77`) | `heat[e] + PRIOR * prior[e]`; `prior` is all-zero without a profile | a non-owned expert's score stays 0.0 → can never pass the `> 0.02` want filter |
| `push_table` / `outside` (`:775`, `:619`) | mark non-owned `NOT_OWNED` in the GPU table | safe |
| `read_in` → `coldest` (`:2153-2164`) | skips `pinned`, `!has`, and `busy` | cannot evict a pinned moving expert |
| Prefill-start spare release (`:1768`) | runs under the cache lock, after `finish_swap` (belt empty, pins cleared); `coldest` skips pinned | safe |
| `room()` shrink (`:808-823`) | calls `finish_swap()` first, which drains `leaving` (`left(u64::MAX)`) before the shrink | no stale `leaving` entries from this path |
| Bounce buffers / `lanes` sizing | `SAVES * slot` per lane, indexed by `saving.len()` | correctly sized |

**Conclusion so far:** the `want` filter (`:917`) requires `has(e)` when `on_ssd` (true for this
run), so at planning time the faulting expert *did* have a RAM copy. Its copy was released or
evicted between planning and the `Retired`-branch `bring` — the batch's moving list went stale.
(The missing `owns` check at `:917` is a latent hardening item — it only matters for `on_ssd = false`
runs or a future profile/prior path — not the active bug, since heat is owned-only.)

### 6.5 Remaining candidates — and the questions for you

Two release sites could free a copy that an in-flight batch still plans to fetch:

1. **`left()` (`:970`)** releases `leaving` experts unconditionally — no pin check, no table check:
   `store.release(e); store.pin(e, false)`. If a `leaving` entry ever goes stale (an expert leaves
   VRAM through a path that does not clean `leaving`), the release can land on an expert that is
   *right now* a moving expert of a belt batch (pinned at `:938`, `table == -1`). The next
   `swap_in` then brings a `NONE` place → exactly the observed crash. The `room()`-shrink entry
   route appears clean (§6.4), but we have not exhaustively proven that *every* VRAM-exit path
   cleans `leaving`.
2. **`FromSsd::leave` (`:2210`)** releases `old` — the last entry of a *cached* coldest list built
   while excluding pinned experts (`:2203`), but the list is not re-checked against pins at release
   time. If `old` gets pinned by a swap batch between build and release, same failure. Whether
   `FromSsd` is reachable in the window before the decode-side `swap_in` that crashed is an open
   question (the crash frame is decode-side).

**Invariant question:** in single-GPU operation, can an expert ever be simultaneously (a) in
`leaving`, or in `FromSsd`'s cached coldest list, and (b) a moving expert of an in-flight belt
batch? We suspect the invariant holds upstream, and that the rank-local store changes the economics
enough to break it — `on_ssd = true`, non-empty `lone`, per-rank places, and the `NOT_OWNED`
handling are all new combinations. If you know the maintenance rule that is supposed to hold
(a)-vs-(b), it would immediately tell us which release site to fix.

### 6.6 Planned hardening (before the next GPU run)

1. **Explicit runtime check** in `bring` / the `Store::at` path: `place >= COMING` → panic with the
   expert ID and its table/slot/pin state. Replaces the wild pointer with a diagnosis, in release.
2. **Defense-in-depth at `:917`:** add `store.owns(e)` (and `has`) to the `want` filter.
3. **Fix the staleness:** re-check pin/table at release time in `left()` and `FromSsd::leave`, or
   clean `leaving` on every VRAM-exit path.
4. **`debug-assertions = true`** in a test profile so `addr`'s assertion actually guards tests.

Then: re-run `./launch.sh tp-gdb`, send one request. Expected outcome: either a clean conversation
or a loud, self-identifying diagnostic.

## 7. Context limit: 65536 reported, 131072 requested, ≥182k targeted

The per-rank clamp diagnostic (added at the end of `new_ranked`, quoted in §6.1) shows both ranks
identical: `fit 65536, cap none, model ctx 1048576, --ctx 131072`. Since
`max_ctx = fit.min(cap).min(opt.ctx).min(m.ctx)`, the **binding term is the arena-derived `fit`**:
17.33 GiB arena per rank with 4991 expert slots (3.2 MiB each) held aside, 40 MiB KV blocks,
KV window 0. The single-GPU fallback reports 131072 on the same model, so the difference is the
per-rank arena math in TP mode (each rank holds its own expert slots plus KV in a smaller arena).

Target: ≥186368 (182k) so session restores handle first prompts. At ~10 KiB/token (f16 KV for
NemoChonk) that needs ~1.8–3.5 GiB more KV per rank on top of the expert footprint. Levers under
consideration: rank-aware hot-expert selection (which is also the deferred follow-up that fixes the
rank-1 zero-VRAM-experts asymmetry), the KV window/spill trade-off, and per-rank slot budgets.
Decision pending the next run's numbers.

## 8. Scope and known limitations (M1d as built)

- Serve-only; Tekken family; text-only (`--eyes off`); `--draft off`.
- `stats()` is rank 0 only; `switch_to`/`prepare` take rank 0's result.
- `vram_experts` bookkeeping counts the global plan, not rank-local (cosmetic).
- Rank-aware expert selection deferred: the degenerate prior leaves rank 1 with zero VRAM-resident
  experts — a performance asymmetry, not a correctness issue.
- Distributed mode is experimental and not bit-exact vs single-GPU (by design; §2).

## 9. Build and test state

- `PYROCLAST_CHIPS=gfx1100 cargo build --release` — green (~32 s incremental); `cargo check` green.
- `cargo test --release` — **99 passed / 5 ignored**, re-verified twice after instrumentation.
- CLI guards verified live; `nemo-tp.sh` `DRY_RUN` verified.

## 10. Repository state

- `Pyroclast_TP`: base `2d70b11` (v0.5.5). **All TP / M1a–M1d work is uncommitted and unpushed.**
  Modified: `kernels/nemochonk.cpp`, `src/{engine,fetch,grammar,hip,main,mem,run,store}.rs`,
  `src/nemochonk/{graph,model}.rs`, `tools/monitor.py`.
  Untracked: `src/{dist,tp}.rs`, `docs/NEMOCHONK_TP_PLAN.md`, `launch.sh`, `nemo-tp.sh`,
  `tools/tp_budget.py`, `ep-ids.txt`.
- Upstream `Pyroclast`: main == origin/main `60a32c6` (v0.5.7); only `tools/monitor.py` modified
  (PORT env change, preserved uncommitted). Note the version gap: the TP work sits on a 0.5.5 base;
  rebasing onto 0.5.7 is a later step.
- Per agreement, the model download script and its log are untouched.

## 11. Reproduction and harness

- `./launch.sh ep-smoke` — M1c numerical comparison.
- `./launch.sh tp-gdb` — Strata trap + gdb batch run of the TP server, tee'd to `launch.log`;
  `PYROCLAST_MODEL` overridable. The harness stops and restarts the user's Strata server
  automatically.
- First request used for the crash repro:

  ```
  curl -s http://127.0.0.1:7878/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"nemo","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
  ```

- `PYROCLAST_TP=1 ./nemo-tp.sh` — the normal TP serve path (the M1d gate run, pending §6).
- GPU windows: the two RX 7900 XTX (gfx1100) are normally reserved for the user's Strata inference
  server; every GPU run happens in a user-approved window via the harness scripts above.

## 12. Open questions for the Pyroclast authors

1. The `leaving` / `FromSsd`-coldest vs in-flight-batch invariant (§6.5): is there a known
   maintenance rule we may have broken with the rank-local store?
2. Was the combination `on_ssd = true` + non-empty `lone` + a rank-local store ever exercised
   upstream, or is the TP path the first time these co-occur?
3. Guidance on the ≥182k context budget (§7): is shrinking the per-rank expert slot count the
   intended lever, or the KV window/spill?
4. Endorsement of the hardening items (§6.6) — especially the explicit place check in `bring`
   (turning the wild pointer into a diagnosis) and `debug-assertions` in the test profile.

## Appendix A — key file map

| File | Role in the TP work |
|---|---|
| `src/tp.rs` | `RankedEngine` wrapper: worker threads, command channels, token handshake |
| `src/dist.rs` | EP mailbox registry, `expert_owner`, exchange primitives |
| `src/store.rs` | Rank-local `Store`: ownership, places, pins, `on_ssd` semantics |
| `src/nemochonk/model.rs` | `load_rank` / `load_experts_rank`, per-rank expert loading |
| `src/nemochonk/graph.rs` | Distributed MoE boundary, EP kernel branches |
| `src/engine.rs` | Swap-in lifecycle (`swap_in`/`retire`/`arrived`/`left`/`finish_swap`), `bring`, clamp diagnostic |
| `kernels/nemochonk.cpp` | Distributed expert kernels |
| `docs/NEMOCHONK_TP_PLAN.md` | Full milestone record, M1c verdict numbers, M1d record, triage notes |
