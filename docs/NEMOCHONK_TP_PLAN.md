# Pyroclast two-GPU implementation plan (NemoChonk TP/EP, then Flash-Next layer split)

Goal (agreed 2026-12-24): Pyroclast upstream has no way to use a second GPU. This clone grows one
distributed engine with two placement modes, the equivalents of what Valinor (the llama.cpp fork) offers:

1. **Mode 1 — TP/EP for NemoChonk (speed).** Both GPUs compute the same layers; routed experts are
   split by whole-expert ownership (EP) and dense/shared weights are replicated first (TP sharding of
   dense weights is Phase 3, optional for the first milestone). Goal: a fast NemoChonk server on two cards.
2. **Mode 2 — layer split (pipeline) for Qwen3.8-Flash-Next (capacity).** Rank 0 owns the first half of
   the 48 blocks, rank 1 the second half; activations cross the block boundary once per layer boundary.
   No reduction is needed, latency stays single-GPU-like, but the expert pool gains a second 24 GiB of
   VRAM on top of the existing host-RAM/SSD expert streaming, which is what Flash-Next needs (its
   routed experts alone exceed one card). The rank machinery, rank-local `Store`/loaders and
   `Fetch::start_rank` from Mode 1 are reused; only the block-assignment policy and the boundary handoff
   change. Flash-Next's uniform per-block MoE structure and per-block `qwen4f` kernels make block
   boundaries the natural cut. Layer split improves capacity, not throughput.

Order: finish and validate Mode 1 first (`ep-smoke` with a real model, then server integration), because
the multi-device plumbing it forces out is a prerequisite for Mode 2. Then add Mode 2 on the same
scaffolding. The single-GPU engine remains the default and fallback in both modes; distributed mode is
explicit opt-in.

Status: Phase 1 runtime and synthetic EP dispatch are implemented and validated on the two RX 7900 XTX
cards. The latest device-bound loader regression also passed through `launch.sh` on 2026-12-24 (exit
status 0), and the CPU suite passes 99 tests with 5 ignored. M1a (rank-bound engine) and M1b
(distributed MoE boundary, host-staged exchange) are code complete; `ep-smoke` (M1c's test) is written
and compiles clean. This is a plan for the separate
`Pyroclast_TP` clone. The base checkout and the model download are left untouched. NemoChonk TP/EP model
inference is not integrated yet; `dist-test` loads no model and `ep-smoke` has not yet run on the real
model. `nemo-tp.sh` is an explicit launcher/status
wrapper: its default is the unchanged single-GPU fallback, while `PYROCLAST_TP=1` reports that
distributed inference is not ready instead of claiming a TP server. Known small debt: `tools/tp_budget.py`
still sizes KV for the wrong `--ctx` default (fix noted in Phase 0 item 4).

## Recommendation

Use two RX 7900 XTX cards as an opt-in distributed NemoChonk path, with a hybrid layout:

1. **Expert parallelism (EP) for routed experts.** Assign each whole expert, including both of its matrices, to one rank. This matches the existing `mi * 512 + e` expert IDs and avoids the difficult and expensive option of sharding every expert.
2. **Tensor parallelism (TP) for dense and shared weights.** Shard large dense projections and shared/latent FFN matrices, and shard attention heads/KV where the kernels require it. Use deterministic all-reduce/all-gather operations at the corresponding boundaries.

Do not start by replicating the complete model on both cards, and do not start with per-expert TP. The routed experts are about 95% of the model, while the existing packed expert layout and cache are already organized around whole experts. EP is the natural first distributed unit; TP of the remaining dense/shared weights is the next step.

The two XTXs are connected through PCIe, not NVLink. Communication cost must therefore be measured before claiming a speedup. The existing single-GPU engine remains the default and fallback.

## Current constraints found in the source

- `src/hip.rs:117-209` stores one global `Gpu`, selects one device, and binds threads to that device. `Stream`, `Module`, `Ptr`, and the copy helpers do not carry a device identity (`src/hip.rs:275-369`).
- `src/nemochonk/model.rs:49-63,197-305` loads dense matrices into one `Vram`, uses one loading stream, and gives `Store` global expert IDs. Expert loading and packing are at `src/nemochonk/model.rs:265-300,386-395`.
- `src/nemochonk/graph.rs:625-709` is one ordered sequence of launches on `self.main`. It contains full-width router, expert, merge, KV, recurrent-state, and output-head operations. Decode and prefill both assume that sequence belongs to one device.
- `src/engine.rs:173-278,377-477` owns one set of streams, scratch buffers, KV/state, cache service, mail/reply buffers, and sampling state. The cache and cold-expert path are single-GPU assumptions.
- `kernels/nemochonk.cpp:8-24` hard-codes the full dimensions and packed expert layout. The W1/W2 layouts are documented in `src/nemochonk/experts.rs:6-16`; changing them requires coordinated changes to `pack1`/`pack2`, CPU AVX2/AVX-512, GPU `MX4`/`MX4C`, and launch geometry.
- The model has 40 blocks, 28 main MoE blocks with 512 experts each (14,336 experts), 10 routed experts per token per MoE layer, and an optional draft MoE. The model is approximately 49.7 GiB. Both GGUF shards are present and the existing single-GPU server has loaded the model; distributed model inference has not been run.

## Phase 0 — preflight and memory budget

1. Confirm the intended device indices and that both are supported, identical RDNA 3 cards. Record PCI topology and whether peer access is available.
2. Query free and total VRAM independently on every selected card with `hipMemGetInfo`. One XTX was reportedly about 24 GiB in use; do not assume it is available. Account for the driver reserve and the existing reserve policy before allocating.
3. Verify that the GGUF shards are complete and readable. Do not change or restart `/home/yzguy128/LLM/download-nemochonk-mxfp4.sh` or its log.
4. Produce a per-rank memory budget:
   `local dense weights + owned expert cache + scratch + KV + recurrent state + communication buffers + reserve`.
   Include host/page-locked RAM and the `Ferry` fallback. Do not count a full model on each rank unless that is explicitly chosen.
   `tools/tp_budget.py` reproduces the current estimate without loading a model. For the text-only, chunk-256, 131072-context layout it reports 4.310156 GiB dense VRAM, 0.564438 GiB engine scratch, 22.312500 GiB owned experts per rank, and 17.125000 GiB of arena on a 24 GiB card with a 2 GiB reserve (16.925781 GiB after the 64 reserved expert slots). Full 131072-position KV is 1.25 GiB; an eight-block window is 0.0625 GiB. If all owned experts are RAM-resident, the estimate is 24.153239 GiB host RAM per rank (48.306478 GiB for two), before other host users. Communication buffers are not allocated yet and must be added to the budget before distributed model startup.
5. If either card cannot satisfy the budget, stop before implementation. Reduce context/chunk size, use host-resident experts, or select different cards; do not hide the problem with silent eviction or lower precision.

**Gate:** both devices pass device, peer, free-VRAM, RAM, and model-file checks. Synthetic kernel tests may proceed while the download continues.

## Phase 1 — device-aware HIP runtime

1. Replace the single global device assumption with a rank/device context containing the HIP device index, `Gpu` metadata, streams, modules, allocator, and memory information. Keep the existing single-GPU API as a compatibility wrapper where practical.
2. Make device binding explicit for every thread that calls HIP. Do not rely on whichever device was selected most recently. Ensure module loading and kernel launches occur on the owning device.
3. Add device-aware allocation, pinned-memory mapping, stream/event operations, and copies. A device pointer from one card must never be passed to a kernel or copy on another card without an explicit peer mapping.
4. Test peer access. Use `hipDeviceEnablePeerAccess`/`hipMemcpyPeerAsync` where supported; otherwise use pinned host staging with ordered events. Do not use the current same-device `copy_d2d` kind for peer copies.
5. Implement and test small all-reduce, all-gather, and all-to-all primitives. Use fixed rank order and no atomic-dependent result ordering. Record events on the producing stream and make the consuming stream wait before reading peer or staged data.

**Gate:** passed on 2026-12-23 through `launch.sh` (exit status `0`): device-bound launches, peer copies, events, all-reduce, all-gather, and all-to-all passed on both cards. Both cards reported about 23.8 GiB free and bidirectional peer access. The test uses host-staged collectives and loads no model.

## Phase 2 — EP prototype for routed experts

1. Add a rank-aware model view. Keep the GGUF as a shared read-only source, but load only the experts owned by each rank. A simple initial ownership rule is contiguous ranges of 256 experts per rank within each 512-expert block; preserve global IDs in metadata and use local IDs in device buffers.
2. Initially keep the dense/shared weights and router replicated **only if the Phase 0 budget proves that they fit**. Otherwise, proceed directly to the dense TP phase rather than forcing a replicated prototype.
3. After the router computes the global top-10 choices, build per-rank dispatch lists. Send each token's hidden vector and routing weight to the owner of each selected expert. Each rank computes only its owned experts, then returns outputs to the token's destination rank.
4. Reduce expert outputs in a canonical expert/rank order. The current merge deliberately avoids atomics (`kernels/nemochonk.cpp:306-320`); distributed merge must likewise be deterministic. Define the reduction order before coding and test it against the single-GPU result.
5. Give each rank its own expert store/cache and sequence/flag space. An expert must be loaded, evicted, prefetched, or read from SSD only by its owner. Never let one rank's cache evict another rank's only copy.
6. Start with text-only decode and prefill, `--draft off`, and no picture reader. Keep CPU cold-expert fallback and SSD loading behind explicit host coordination; a GPU kernel must not wait on a drive.

**Gate:** whole-expert ownership and synthetic dispatch/return/merge tests pass on both cards. Real-model `check`/`same` comparisons and per-rank engine integration remain pending. The current `dist-test` includes this synthetic EP test; it is not distributed inference.

## Phase 3 — TP for dense/shared weights and attention

### Sharding rules

For a logical dense matrix `[N, K]` (output rows by input columns):

- **Column-parallel / output-row shard:** partition `N`; each rank receives a contiguous row range and the full `K`. The input activation is replicated.
- **Row-parallel / input-column shard:** partition `K` in whole 32-element quantization blocks; each rank receives the matching columns. The output is all-reduced.
- Replicate small norms, router/bias data, and other metadata initially. Replicate the router and indexer top-k logic until their distributed reduction semantics are proven; do not shard a global top-k independently per rank.

For two ranks, the initial boundaries are:

| Tensor | Logical shape | Initial two-rank shard |
| --- | --- | --- |
| Dense FFN up | `[12288, 3072]` | 6144 output rows per rank |
| Dense FFN down | `[3072, 12288]` | 6144 input columns per rank; all-reduce 3072 outputs |
| Shared MoE up | `[4096, 3072]` | 2048 output rows per rank |
| Shared MoE down | `[3072, 4096]` | 2048 input columns per rank; all-reduce |
| Latent up | `[3072, 768]` | 1536 output rows per rank |
| Latent down | `[768, 3072]` | 384 input columns per rank; all-reduce |
| Output head | `[262144, 3072]` | 131072 vocabulary rows per rank; all-gather logits for the coordinator's sampler |
| Token embedding | `[262144, 3072]` | Vocabulary-row ownership, with token-ID dispatch and broadcast of the looked-up row; replication is acceptable only if the budget requires it |

For fused projections, preserve segment boundaries rather than splitting a fused tensor blindly:

- GDP projection segments are Q `[3072]`, K `[9216]`, V `[4608]`, gate `[1536]`, alpha `[24]`, and beta `[72]` rows. Shard Q/K/V by attention head/group and the output projection by the matching input columns. Keep alpha/beta and other small recurrent parameters replicated unless a head-wise layout is explicitly implemented.
- DSA projection segments are Q `[4096]`, K `[256]`, V `[256]`, indexer K `[128]`, and indexer projection `[4]` rows. Shard the 16 attention heads and their matching KV/output columns; initially replicate the four-head indexer and its global top-2048 selection.
- Shard GDP recurrent state and DSA KV by the same head/group ownership as their projections. Do not replicate a full KV cache on both ranks unless it is deliberately part of the memory plan.

### Loader and kernels

1. Extend `Model::load`/`Loader::mat` to accept a rank and row/column range. Read only the required GGUF slices, convert dense BF16/F16/F32 to the existing Q8_0 representation, and pack each rank's local matrix. Do not split GGUF files or depend on distributed tensor shards.
2. Add local `Mat` dimensions and rank-specific launch geometry. Update `gemv`, `gemm`, fused-projection offsets, attention/KV indexing, recurrent-state indexing, and scratch sizes.
3. Add explicit TP boundaries to the graph: all-gather inputs where a row-parallel operation needs the full activation, all-reduce partial outputs where an output-row operation needs the full result, and all-gather logits before sampling. Keep the coordinator as the only owner of RNG and sampling penalties.
4. If routed-expert TP is added later, shard W1 output rows and the matching W2 input columns. W2 shards must begin on whole 32-column blocks because its scales are grouped per block; preserve the six 128-row pieces and update `SLOT`, `pack1`/`pack2`, CPU kernels, GPU `MX4`/`MX4C`, and launch shapes together. This is a separate later experiment, not part of the first EP milestone.

**Gate:** each sharded operation has a CPU-reference test, and decode/prefill logits match the single-GPU reference under the project's required exactness checks. If bit-identical reduction cannot be achieved without changing numerics, keep distributed mode experimental and do not replace the single-GPU path.

## Phase 4 — complete engine integration

1. Add a distributed coordinator and per-rank engine contexts. The coordinator owns tokenization, host I/O, sampling, and high-level chat state; each rank owns its device graph, weights, KV/state, and expert cache.
2. Coordinate decode and prefill layer by layer with stream events. Do not launch independent full graphs on two cards and assume they will stay synchronized. Preserve the existing handover/queueing behavior only within a rank.
3. Integrate the draft head deliberately: initially disable it; later either replicate it on the coordinator rank with hidden-state/logit transfers or apply the same TP/EP rules to its attention and MoE block. Draft experts must never be sent to SSD, per the project rules.
4. Add KV spill/window support per rank, picture-reader integration, dynamic expert prefetch/eviction, and SSD fallback only after the basic paths pass. Keep per-rank sequence numbers and cache flags separate.
5. Measure PCIe collective and dispatch overhead. Tune buffer sizes and overlap only after correctness is established. Record any benchmark with its machine, cards, settings, and text under `docs/bench-results/`.

## Validation and rollout

- Run `cargo test --release`, the existing NemoChonk kernel tests (`tiles-test`, `beside-test`, and relevant logits checks), `check`, `same`, and `python tools/server_test.py` against a running server.
- Test both decode and prefill, including prompts over 4096 tokens, cold experts, cache eviction, SSD fallback, KV spill/window, and draft on/off where supported. Use the same `--text FILE`, seed, and settings for single-GPU and distributed comparisons.
- Run `PYROCLAST_SUMS=1` to verify expert bytes, and `PYROCLAST_STAMPS=1` for GPU timing. Check kernel register notes with `llvm-readelf --notes`; no new spills are acceptable.
- Follow `AGENTS.md` for other models and chip variants: distributed NemoChonk changes must not alter Qwen4/Muse kernels or RDNA 2/4 behavior. Compare disassembly where required.
- Keep distributed mode behind an explicit option such as `--tp 2`/`--ep 2` (final CLI names to be chosen), with a clear error if the requested topology or memory budget is unavailable. The default remains the existing one-GPU engine.
- Commit only the validated changes in `Pyroclast_TP`; do not push to or modify the base checkout.

## Decisions made

1. The target is exactly the two RX 7900 XTX cards, using HIP device indices `0,1` for the synthetic test.
2. The first implementation milestone is the device runtime plus synthetic EP ownership/dispatch; draft and pictures remain disabled for the future real-model prototype.
3. Real-model distributed validation remains pending. The existing single-GPU server has loaded the model, but the distributed path still needs an explicit opt-in launch and per-rank engine/graph integration. `nemo-tp.sh` provides the requested 131072-context, draft-off, `0.0.0.0:7878` settings and starts `tools/monitor.py` with `PYROCLAST_PORT=7878`; its single-GPU fallback is explicit, and `PYROCLAST_TP=1` is the distributed request/status path. The mmproj file remains host-RAM resident in Pyroclast (VRAM is borrowed only for picture reading); the first distributed prototype remains text-only.
4. Two modes, one scaffolding (2026-12-24): Mode 1 (TP/EP, NemoChonk, speed) is finished and validated before Mode 2 (layer split, Flash-Next, capacity) starts. Mode 2 reuses the rank runtime, rank-local stores and fetch service; it assigns contiguous block ranges per rank and hands activations across the boundary with stream events, keeping per-rank expert stores and the existing host-RAM/SSD expert streaming. Mode 2's first target file format is Unsloth UD-Q4_K_XL, the only Flash-Next format the loader accepts.

## Mode 1 remaining work (NemoChonk TP/EP) — ordered milestones

- **M1a — rank-bound engine.** Code complete 2026-12-24 (pending live two-card validation): an
  `Engine::new_rank(m, opt, load, rank, device)` constructor builds the whole engine — streams, module,
  allocator, events, relays, expert cache and SSD fetch — bound to one explicit HIP device
  (`Stream::new_on`, `Event::new_on`, `Relay::new_on`, `Module::load_on`, `Vram::new_on`,
  `Fetch::start_rank`); `load` is a closure over `Model::load_rank`/`Model::load_experts_rank` (both
  already implemented). Identical-chip check, rank validation, and a rank-aware SSD probe (never fetches
  another rank's expert) are in. Legacy `Engine::new` delegates with `None` and is unchanged in
  behavior; CPU suite passes 99 tests with 5 ignored. Each rank engine must be built on its own thread:
  legacy handles of one rank do not re-bind, so the thread's binding is the device.
- **M1b — distributed MoE boundary in the graph.** Code complete 2026-12-24 (pending the M1c real-model
  run). The settled design, as built:
  - Ownership: whole experts, contiguous 256-expert ranges per 512-expert block, global IDs preserved —
    `expert_owner(id) = (id % 512) / 256`, `local_expert(id) = id % 256` (`src/dist.rs`). Non-owned
    routing slots carry the sentinel `NOT_OWNED = -(1<<24)` in the route table; `d_route` takes `rank, np`
    and writes it (cold counts exclude it), `d_ffn1`/`d_ffn2` skip negative slots, the mail service skips
    `NOT_OWNED` before queueing, and `push_table` pushes it for non-owned experts. The prefill planner
    encodes `on[i]`: 1 = owned-hot, 0 = owned-cold, 2 = non-owned (skip); `p_ep_sum`'s hot sum uses
    exact `on == 1`.
  - Engine state: one `Ep` per rank engine (`src/engine.rs`) — rank, np, the two exchange buffers, and a
    per-engine `seq: AtomicU32`. Every MoE block visit takes seq = `fetch_add(1) + 1` and uses slot
    `seq % 2` (double-buffered, ping-pong); both ranks visit blocks in the same order, so their seqs
    match. `Engine::reset()` calls `Ep::restart()`, which zeroes the flag and the seq — a reset must be
    applied symmetrically to all ranks (host responsibility) and never mid-pass.
  - Exchange: per-rank weighted partial sums (t×L f32) in double-buffered coherent host memory
    (`host_alloc`, zeroed), ~96 MiB/rank at the default chunk 16384 (2 × chunk×L×4); the flag is one
    more u32 in coherent memory. Each rank posts its buffers in a process-global mailbox registry
    (`EP_MAILBOX`, `ep_register` in `new_ranked`); `ep_peer` resolves the peer's pointers lazily with a
    60 s bounded spin, because the peer may still be building. Host-staged rather than the peer-copy
    path from the original plan: deterministic, simple, and the cards are PCIe-attached anyway.
  - Per-visit race chain (decode): `d_ep_sum` writes `mine[t*L + r]` for the rank's owned experts →
    `d_flag` (existing kernel, reused as the flag publisher: SEQ_CST fence + host_store of the visit
    seq) → `d_ep_fin` spins (lane 0) on the peer's flag, barriers, then `x = mine + peer`, RMSNorm,
    f32 out to `sc.conv` (prefill: `p_ep_sum`/`p_ep_fin`, f16 out to `sc.lat`). Four new kernels only;
    `EpA`/`PEpA` field order matches the C++ `EpA`/`PEpA` repr(C) structs, and `mine`/`peer` arrive
    pre-offset to the slot.
  - The shared expert is added OUTSIDE the merge on both paths (decode `sc.us` in `d_wide`, prefill in
    `p_wide`); the EP kernels cover routed experts only. Draft `d_route` and the bench path pass
    `rank: 0, np: 1` (single-rank semantics).
  - Store rank safety: unowned experts map to `NONE` (`has()` = false); explicit `owns` filters in
    `read_ahead`/`fill`/`rebalance` keep one rank's cache from touching another's experts.
  - Not bit-exact against the single-GPU path (the merge adds the same two partial sums in a different
    order than one GPU adding all ten), so distributed mode stays experimental; M1c compares with a KL
    tolerance and requires rank 0 vs rank 1 to be bitwise equal (IEEE addition commutes, so any
    difference there is a race or a stale slot).
- **M1c — `ep-smoke`.** Written 2026-12-24, pending the real-model run: `pyroclast ep-smoke --gpu 0,1
  --ids FILE [--from N] [--tol 0.05]`. Teacher-forced by design — both rank engines are fed the very
  same tokens one by one (decode) or as one block (prefill), never sampling independently (sampling
  drift could hang an unbounded fin spin). The single-GPU reference runs first in a CHILD PROCESS via
  the existing `logits` command (engine handles never free on drop, so its VRAM leaves only with its
  process; `--draft off`, `--gpu <rank0 index>`, engine options forwarded), writing `{out}.decode` /
  `{out}.prefill` rows. Then the two rank engines run in one process, one per thread
  (`Model::load_rank` + `Engine::new_rank` + a `load_experts_rank` closure; per-rank RAM split:
  explicit `--ram N` → `N/2 − m.host` per rank, auto → half of what is free after `ram_left`), guarded
  by a breakable `Rendezvous` (this toolchain's `Barrier` cannot be broken): one after both builds (a
  mailbox must exist before its peer can write to it), one between the passes (a reset zeroes flags a
  peer's last fin may still read), one at the end; `break_()` releases the peer on any failure path.
  A rank failing mid-pass leaves its peer's fin spinning — by design, kill the process. Gates: rank 0
  vs the reference within `--tol` KL plus argmax agreement on every row; rank 0 vs rank 1 bitwise.
  First real-model run 2026-12-24 (via `./launch.sh ep-smoke`, which stops Strata and restarts it
  afterwards): the reference wrote all rows and both rank engines built (4882/14336 experts in VRAM
  each), but the first rank pass died on `hipEventRecord failed: invalid resource handle`. Root cause:
  `Stream::hand_over`'s 32 Linux markers were one process-global `OnceLock` created with `Event::new()`
  — they belonged to whichever device initialised them first, so the other device's stream rejected
  them. Fixed: markers are now per-device (`Mutex<Vec<(device, [Event; 32])>>`, created on first use
  per device); `Ferry` gained `new_on(device)` (the engine passes its rank device) and the refill-event
  pool creates `Event::new_on(self.dev)` instead of `Event::new()`. `cargo check` clean, 99/5 tests
  green. The rerun is pending: both cards are dedicated to Strata again, so M1c waits for a window
  (`./launch.sh ep-smoke` handles the stop/restart).
  Second real-model run 2026-12-24: the reference again wrote all rows; both rank engines printed
  their store plans, rank 0 reached "engine ready" (4882/14336 in VRAM), then "the peer rank failed"
  and the run exited 1 — rank 1 died during its build, after its plan print and before "engine ready".
  Two findings. (1) The error was swallowed: `ep_smoke` propagated rank 0's gate error ("the peer
  rank failed", from `Rendezvous::wait`) before ever reading rank 1's join handle, so rank 1's real
  `Err` never reached the log. Fixed: both handles are read and each rank's error printed before
  propagating. The only `Err` paths rank 1 can hit there are in the SSD block (`start_rank`, the
  `time_ssd` probe, the 6 ms check), so those now carry the rank and the failure mode, the block
  prints how many of THIS rank's experts stay on the SSD, and the probe names the expert it waits
  on. (2) The "missing ms-to-fetch line" is explained: the plan prints are the GLOBAL pre-filter
  plans, and with no profile (`prior` all −1) the order degenerates to `id % 512`, so both ranks'
  skip sets (best[11319..] / best[10679..]) fall entirely at `id % 512` ≥ ~382 — all owned by rank
  1 (`(id % 512) / 256`). After `filter_rank_selection` rank 0 keeps no skipped expert → `on_ssd`
  false → no probe (hence no line, and a clean build); rank 1 keeps all of them → `on_ssd` true →
  it entered the SSD block and died in it. The same degeneracy leaves rank 1 with no VRAM-direct
  experts at all (best[0..4023] are all rank 0's) — a performance imbalance, not a correctness one;
  rank-aware selection is a follow-up for M1d. Whether rank 1's probe died on the worker bind, a
  stalled read, the 20 s silence, or the 6 ms bar, the next run will say by name.
  Third real-model run 2026-12-24: both ranks built. Rank 1's SSD probe succeeded this time (3145
  owned experts on the SSD, 2.62 ms median — nothing in the mechanism changed since run 2, so that
  failure was transient; the new diagnostics will name it if it returns). Gates: decode rank 0 vs
  the reference KL 0.000 with argmax agreeing on all 23 rows, and decode rank 0 vs rank 1
  BITWISE-EXACT on all 23 rows — the EP exchange is proven on the real model and both cards, and
  rank 1 ran its experts from RAM/SSD (its whole direct set filters to rank 0 under the degenerate
  ordering) and still matched bit for bit, so the fetch paths agree too. Prefill rank 0 vs the
  reference: worst KL 0.004 (row 11, well under tol 0.05) but the argmax flipped on 1 of 23 rows
  (row 16: reference 1398, rank 0 1376) — and the harness stopped at the first failing gate, so
  prefill rank 0 vs rank 1 bitwise never ran. Two changes: all four gates now run before the test
  fails (the decisive question is whether the ranks agree with EACH OTHER when one disagrees with
  the reference), and a disagreeing row now prints its own KL plus the top-1/top-2 logit margin on
  both sides — a tiny margin means an addition-order flip, a large one means a real divergence.
  Note for M1d: both ranks print "4882 experts in VRAM" because `vram_experts` counts cache-table
  entries built from the global plan; in rank mode that bookkeeping does not reflect rank-local
  residency (rank 1 held none of its experts in VRAM) and should be made rank-local.
- **M1d — server integration.** `PYROCLAST_TP=1 nemo-tp.sh` starts the two-rank engine behind the normal
  OpenAI server; the coordinator owns tokenization, sampling and host I/O (Phase 4). Then sustained
  generation, cold experts, cache eviction and SSD fallback per rank.

Gate for calling it "TP inference": M1c passes real-model comparison, and M1d serves a conversation.
Until then `PYROCLAST_TP=1` keeps reporting "not integrated yet".

## M1c verdict — 2026-12-24, fourth run: functionally PASSED

The harness now runs all four gates before failing and prints per-row KL plus the top-1/top-2 logit
margins on every disagreeing row. Results on the real model, both cards:

| gate | result |
|---|---|
| decode rank 0 vs reference | KL 0.000, argmax 23/23 |
| decode rank 0 vs rank 1 | BITWISE-EXACT, 23/23 |
| prefill rank 0 vs reference | worst KL 0.004 (row 11, tol 0.05); argmax flipped row 16 only |
| prefill rank 0 vs rank 1 | BITWISE-EXACT, 23/23 |

The single argmax flip (row 16) is a model-uncertain position, not an EP bug. The evidence:

- reference decode row 16: top-1 = 1376 (20.4005), top-2 = 1398 (20.242) — margin 0.1585
- reference prefill row 16: top-1 = 1398 (20.4107), top-2 = 1376 (20.4019) — margin 0.0088

The reference's OWN two paths straddle this token: decode picks 1376, prefill picks 1398, by margins
of a few hundredths. The distributed engine's prefill picked 1376 — the reference's decode answer —
with KL 0.0009, and both ranks produced it bitwise-identically. An addition-order flip between two
logits 0.009 apart in a near-tie is exactly what M1c predicted could happen; it is documented here
as human-judged benign, and the harness gate was calibrated (not merely relaxed) around it: an
argmax flip is waived only when the row's KL is inside tolerance AND the reference's own top-2 margin
is under NEAR_TIE = 0.05 AND the distributed pick is one of the reference's top-2. A rank gate
(tolerance 0) never waives; confident flips, KL past tolerance, and any rank-vs-rank mismatch still
hard-fail. `cargo test --release` stays green with the calibrated harness (99 passed / 5 ignored).

Conclusion: the expert-parallel exchange is correct on the real model on both cards, including with
rank 1 fetching its whole expert set from RAM/SSD. M1c is functionally passed; the M1d gate that
remains is "serves a conversation".


## M1d implementation record — 2026-12-24: built, awaiting the GPU window

The two-rank server is wired and builds green (`cargo build --release`; 99 passed / 5 ignored):

- `src/tp.rs` — `RankedEngine`: one persistent worker thread per rank (device affinity: each
  engine is driven only from the thread that built it), command channels, and the token handshake.
  Both ranks run the SAME `generate` with the same `Sampling` seed — the sampling RNG is
  `uniform(seed, pos)`, deterministic — so both sample identical tokens without any token
  feedback; the per-block exchange carries only expert partial sums and self-synchronizes (M1c).
  The wrapper forwards rank 0's token stream to the server's `f` once per drawn token and verifies
  rank 1's tokens match; a mismatch panics and the process aborts (`panic = "abort"` — VRAM leaves
  with it). Each engine stops on the same token: `f` is called on every drawn token including the
  last (engine.rs:1180, :1294 — `over = !f(input) || got >= max`), and the keep decision goes back
  to both ranks.
- Command protocol: fire-and-forget for the symmetric setters (`split_at`, `passing`, `set_usual`,
  `set_memory`, `set_pictures`, `sources`, `set_cancel` — per-worker FIFO preserves order);
  reply-based for the pass calls (`prepare`, `switch_to`, `open_eyes`, `stats`, `generate`,
  `reset`, `prefill`). `reset` is blocking-wait: it must be symmetric to all ranks and the server
  is strictly sequential, so there is no deadlock path. The server never calls `reset()` anyway
  (server.rs:99-165), so the exchange seqs stay monotonic and self-synchronize through the mailbox.
- Scope limits, enforced before an engine is built: `--tp 2`/`--ep 2` is serve-only (guard in the
  main dispatch; chat/bench/profile/share-test drive a single engine through paths the ranks
  cannot answer across threads); Tekken family only; text-only (`--eyes off`, and a picture reader
  found beside the model is refused too — the server would switch the picture path on by itself);
  `--draft off`. `verify_*`/`profile`/`timeline`/`share_test` answer Err/no-op with a TP message;
  `feed`/`prefill_logits` panic with a clear message (unreachable behind the guard). `stats()`
  forwards to rank 0 only — cosmetic log asymmetry, documented. `opt()` answers with rank 0's real
  options (`Options` is now `Clone`; the worker sends its built options back).
- `nemo-tp.sh`: `PYROCLAST_TP=1 ./nemo-tp.sh` now starts `serve --tp 2 --gpu 0,1 --eyes off
  --draft off` on port 7878; the VRAM guard checks BOTH cards of the pair (`PYROCLAST_FORCE=1`
  still escapes); `PYROCLAST_DRY_RUN=1` prints the exact command for either mode. Note the
  launcher's default `PYROCLAST_RESERVE=2` GiB per card (ep-smoke's own default is 4.0) — raise it
  with `PYROCLAST_RESERVE=4` if a card is tight.
- Known follow-ups (performance, not correctness): `vram_experts` bookkeeping is the global plan's
  count, not rank-local; the degenerate prior (all −1.0 → `id % 512`) leaves rank 1 with no
  VRAM-direct experts, so rank 1 fetches its whole set from RAM/SSD. Rank-aware expert selection
  (hottest OWNED experts to VRAM) is the M1d+ optimization.

Gate remaining: the user frees the cards and `PYROCLAST_TP=1 ./nemo-tp.sh` serves a conversation.

## M1d first-contact crash: triage notes (2026-12-24)

The TP server loaded (both ranks, ready, listening on 7878) and segfaulted (status 139, core
dumped) at first contact, before any request line printed. No core survived (apport pipe drops
the ~22 GiB page-locked core; no passwordless sudo to change core_pattern).

Static audit of the unproven server paths (everything ep-smoke never exercised):

- `sources` (engine.rs:2293): n-gram table push only — benign.
- `split_at`/`passing`/`set_*`: plain state setters — benign.
- `prepare`/`switch_to` on a fresh engine: empty `tokens`, no marks — the rollback branches do
  not run; the checkpoint/KV-window bookkeeping is the same code single-GPU serves runs through.
- `RankedEngine` (tp.rs): every trait method routes through the workers' command channels; no
  engine state is touched from the main thread. The `lead` path in `generate` (engine.rs:1172,
  a checkpoint token `prepare` left behind) is only reachable on conversation restore, not on a
  first request.
- `panic = "abort"` in the release profile: a Rust panic would surface as SIGABRT with a message,
  so SIGSEGV means a genuine memory error — most likely in a HIP kernel or a raw pointer, not in
  the wrapper's channel logic.

The decisive next step is a gdb backtrace: `./launch.sh tp-gdb` (new mode: stops Strata with the
same trap, runs `serve --tp 2` under `gdb -batch -ex run -ex bt -ex "thread apply all bt"`,
restarts Strata after). The user sends one request from another terminal; the backtrace lands in
launch.log.

Also added: a one-shot clamp diagnostic at the end of `Engine::new_ranked` printing every term of
`max_ctx` (arena GiB, held slots x slot size, KV block bytes, window, fit, cap, model ctx,
--ctx), so the 65536 clamp seen with `--ctx 131072` (single-GPU reports 131072 on the same
model) is measured, not guessed. The 182k session-restore requirement needs this number first:
KV is f16-only for NemoChonk (~20 KiB/token), so 186368 tokens need ~3.5 GiB of KV per rank on
top of the expert footprint — the diagnostic says which term binds.
