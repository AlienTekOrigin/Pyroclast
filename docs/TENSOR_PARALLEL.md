# Tensor Parallel in Pyroclast

- **Status:** experimental, opt-in two-rank serving
- **Implementation branch:** `tp`; engine code as of `873b85095c0ee4db07056ae1a99798209e2fd1f7` (2026-12-26)
- **Single-GPU code-comparison tree:** local `main` at `6cdb2fd11bd5433e73f5cae16a9513ef268d0563` (v0.6.1)
- **Validated hardware:** Ryzen 9 9950X and two AMD Radeon RX 7900 XTX cards (gfx1100)

## Summary

Pyroclast now has an optional two-GPU inference path for **NemoChonk** and **Qwen3.8-Flash-Next**. The normal single-GPU engine remains available and is the fallback; `nemo-tp.sh` opts into two-GPU mode by default.

The NemoChonk implementation is a hybrid **tensor-parallel / expert-parallel (TP/EP)** design:

- Routed experts are distributed between the two ranks.
- Dense FFNs, the output projection, linear attention, and shared experts have optional TP paths.
- The MTP draft head is replicated on both ranks.
- Two rank engines run in persistent worker threads behind the existing server-facing `Engine` interface.
- Both ranks execute the same generation sequence. The wrapper compares their sampled tokens before forwarding one stream to the server.

This is a two-device, in-process implementation, not a general multi-node or multi-process TP runtime.

## Measured NemoChonk gains

The recorded 2026-12-25 comparison used NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE with MTP, 131,072 context, and a 2 GiB VRAM reserve. Values are decode tokens/s, median of three warm 512-token replies after one warmup, at temperature 0, seed 42, with reasoning off.

| Prompt | Single GPU, same TP tree | Two GPUs, separate CPU cores per rank | Gain |
| --- | ---: | ---: | ---: |
| 29 tokens | 177.8 tok/s | 194.6 tok/s | **+16.8 tok/s (+9.4%)** |
| 4,725 tokens | 196.2 tok/s | 224.8 tok/s | **+28.6 tok/s (+14.6%)** |

The same notes also list single-GPU v0.5.10 at 178.7 and 197.4 tok/s. Against that reference, the two-GPU results are **+8.9%** and **+13.9%**, respectively.

These are end-to-end measurements, not a perfectly isolated TP-only benchmark. Generated text and draft acceptance varied between setups, and the TP configuration also changed CPU-core placement. The earlier shared-core TP configuration measured only 104.4 and 110.1 tok/s, so CPU affinity is an important part of the result.

### Pre-fill speed improvements

#### Reading ahead, and experts beside attention

The matrix kernels load their next step while they multiply (`PYROCLAST_AHEAD=0`: not), and the routed experts also run beside attention (`PYROCLAST_BESIDE_ATTENTION=0`: not). With the change below, two GPUs went from about 9,053 to 9,993 tok/s at 15K tokens in neighbouring launches. See the [results and checks](bench-results/2026-12-27-fetch-ahead/README.md).

#### Experts beside linear attention

On two GPUs a prompt's routed experts run on a second queue beside the layer's linear attention: 9,119 to 9,362 tok/s at 15K tokens, 2.6% to 4.9% from 34K down to 1K. `PYROCLAST_BESIDE=0` turns it off. A 256-row expert layout was tried as well and gave nothing. See the [results and checks](bench-results/2026-12-27-beside-mixer/README.md).

#### Decode changes from PR #73

The three NemoChonk decode changes of [PR #73](https://github.com/AlienTekOrigin/Pyroclast/pull/73) by CodeXTF2 are ported to the two-GPU path. Two RX 7900 XTX, 20 different short-chat prompts, four server starts per build:

| Build | Decode | Time per token |
| --- | ---: | ---: |
| before (`8b1b79d`) | 220.7 tok/s | |
| attention grouping and read-ahead | 225.8 tok/s | -2.2% ± 0.3 |
| and rare-word guessing | 236.5 tok/s | -6.6% ± 0.7 |

This compares two-GPU builds with each other, not with one GPU, and its prompts differ from those in the table above. Long chats were not measured. See the [results and caveats](bench-results/2026-12-26-pr73-two-cards/README.md).

#### Reconciling the reported ~7,000 tok/s

The recorded evidence does support prompt-processing rates close to 7,000 tok/s, but it does **not** provide a matched single-GPU-versus-two-GPU comparison at that rate.

A 2026-12-25 BetterBench run used the historical **Pyroclast 0.5.5 two-rank TP** configuration on two RX 7900 XTX cards, with NemoChonk MTP and 131,072 context. Each row below summarizes eight uncached samples after two warmups; the actual prompt lengths vary within each target depth.

| BetterBench target depth | Actual prompt tokens | Median prompt tok/s | Sample range, tok/s |
| ---: | ---: | ---: | ---: |
| 2,000 | 1,508–1,580 | 5,169.0 | 5,099.5–5,333.4 |
| 8,000 | 5,940–6,032 | 4,340.7 | 3,333.4–6,264.3 |
| 16,000 | 11,891–12,008 | 5,071.0 | 3,936.5–6,591.2 |
| 32,000 | 23,765–23,899 | **6,390.6** | 6,372.6–6,403.0 |

Separately, the server log records one 16,359-token request processed in 2.37 s, or approximately **6,902.5 prompt tok/s**. That is a request-level observation with elapsed time rounded to 0.01 s, not a benchmark median. The BetterBench samples also vary substantially at some depths, so “upwards of 7,000 tok/s” should be read as an observed peak rather than a universal sustained rate. These are **two-GPU-only measurements**; without a matched single-GPU run they do not quantify the TP gain. See the [raw BetterBench results](bench-results/2026-12-25-current-tp/results.json) and the [status report](NEMOCHONK_TP_STATUS.md).

#### Controlled before/after launches

**End-to-end uncached pre-fill on two GPUs (median prompt tok/s):**

| Approx. prompt tokens | Before | After | After, repeat |
| ---: | ---: | ---: | ---: |
| 1,060 | 3,438 tok/s | 3,154 tok/s | 3,529 tok/s |
| 4,700 | 5,186 tok/s | 5,509 tok/s | 5,512 tok/s |
| 15,120 | 5,340 tok/s | 5,492 tok/s | 5,711 tok/s |
| 34,020 | 5,135 tok/s | 5,458 tok/s | 5,473 tok/s |

Before and After are separate engine launches in the recorded **two-GPU** benchmark; neither column is a single-GPU baseline. Short-prompt timing varied, so these are speed measurements rather than a correctness claim.

**Linear-attention TP component (median prompt tok/s):**

| Prompt tokens | Before: replicated | After: split by heads | Gain |
| ---: | ---: | ---: | ---: |
| 1,060 | 3,587.6 tok/s | 3,814.4 tok/s | **+226.8 tok/s (+6.3%)** |
| 4,700 | 5,508.6 tok/s | 6,167.6 tok/s | **+659.0 tok/s (+12.0%)** |
| 15,120 | 5,719.6 tok/s | 6,387.1 tok/s | **+667.5 tok/s (+11.7%)** |
| 34,020 | 5,428.7 tok/s | 6,046.3 tok/s | **+617.6 tok/s (+11.4%)** |

These are **two-GPU comparisons** (`PYROCLAST_GDP_TP=0` versus `=1`), not single-GPU-versus-two-GPU measurements. The branch does not contain a matched single-GPU pre-fill baseline for these tables. See the [pre-fill results](NEMOCHONK_TP_STATUS.md#uncached-prefill-on-two-rx-7900-xtx-cards) and [linear-attention notes](NEMOCHONK_TP_STATUS.md#linear-attention-across-two-gpus), including their retrieval and validation caveats.

### Other component-level measurements

The following gains are within two-GPU configurations; they are not single-GPU comparisons:

| TP component | Recorded result |
| --- | --- |
| Decode linear attention split by heads | About **12.5% less time per pass** and **14% more tokens/s** when each rank handles 12 of 24 heads instead of replicating the operation. |
| Output projection TP | Differences were small and not consistent enough to claim a reliable standalone speedup. |

See the [decode-heads results](bench-results/2026-12-25-decode-heads/README.md) and [output-projection notes](NEMOCHONK_TP_STATUS.md#output-projection-tp-and-memory-activity).

## Implementation map

| File | Role |
| --- | --- |
| `src/tp.rs` | `RankedEngine`: one persistent worker thread per rank, device affinity, command channels, and the two-rank generation/token handshake. |
| `src/dist.rs` | Two-GPU index parsing, routed-expert ownership, mailbox discovery, cancellation synchronization, and small host-staged collectives. |
| `src/hip.rs` | Explicit HIP device binding, peer access, VRAM inboxes for decode exchanges, and host-memory fallback. |
| `src/nemochonk/model.rs` | Rank-local model loading and optional dense-FFN/output-head sharding. |
| `src/nemochonk/graph.rs` | Distributed MoE boundary and TP paths for linear attention, shared experts, and expert kernels. |
| `kernels/nemochonk.cpp` | Distributed expert and TP kernel implementations. |
| `src/main.rs` | CLI dispatch, supported-family checks, and serve-only/two-rank argument guards. |
| `nemo-tp.sh` | NemoChonk launcher with distributed and single-GPU modes. |

### Execution and communication

For each 512-expert routed block, the two ranks own contiguous 256-expert ranges. Global expert IDs are preserved; the ownership rule is equivalent to:

```text
owner(id) = (id % 512) / 256
```

The MTP expert block is replicated rather than partitioned. Rank-local stores and loaders keep the ownership and cache bookkeeping separate for each device.

Decode exchanges can write directly into uncached peer VRAM through rotating inbox slots. If peer access is unavailable, the implementation falls back to host mailboxes. NemoChonk prefill exchanges use host-staged partial sums. The recurrent state is merged back into a whole state after generation/feed.

Both ranks run `generate` with the same sampling seed and token sequence. The server callback is invoked once per agreed token, and the keep/drop decision is sent to both ranks. A token or termination mismatch is a loud failure rather than silent divergence.

## Build and run

From the TP repository:

```sh
cd /home/yzguy128/LLM/Pyroclast_TP
PYROCLAST_CHIPS=gfx1100 cargo build --release
PYROCLAST_CHIPS=gfx1100 cargo test --release
```

Start the normal two-GPU NemoChonk server:

```sh
./nemo-tp.sh
```

Inspect the launch without starting anything:

```sh
PYROCLAST_DRY_RUN=1 ./nemo-tp.sh
```

The launcher defaults to:

- GPUs `0,1` (`PYROCLAST_TP_GPUS`)
- `PYROCLAST_TP=1` for distributed mode
- context `131072`, VRAM reserve `2` GiB
- listener `0.0.0.0:7878`
- dense, output-head, linear-attention, and shared-expert TP enabled
- NemoChonk MTP enabled by default

Use the single-GPU fallback with:

```sh
PYROCLAST_TP=0 ./nemo-tp.sh
```

The fallback launcher uses `--draft off`; for an apples-to-apples draft-enabled comparison, invoke the engine with explicit, matching draft settings.

A direct two-rank invocation is also possible. The environment variables are needed here because direct binary invocation does not inherit the launcher's TP defaults:

```sh
PYROCLAST_DENSE_TP=1 PYROCLAST_HEAD_TP=1 \
PYROCLAST_GDP_TP=1 PYROCLAST_SHARED_TP=1 \
./target/release/pyroclast serve --tp 2 --gpu 0,1 \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE \
  --draft /path/to/NemoChonk-MTP \
  --ctx 131072 --reserve 2 --port 7878
```

`--ep 2` is an alias for `--tp 2`. Exactly two distinct GPU indices are required, and distributed mode is serve-only.

### Useful controls

| Variable | Effect |
| --- | --- |
| `PYROCLAST_TP=0` | Select the launcher's single-GPU fallback. |
| `PYROCLAST_TP_GPUS=0,1` | Choose the two device indices. |
| `PYROCLAST_DRAFT=off` | Disable the MTP draft head in distributed mode. |
| `PYROCLAST_DENSE_TP=0` | Replicate dense FFNs instead of splitting them. |
| `PYROCLAST_HEAD_TP=0` | Replicate the output projection. |
| `PYROCLAST_GDP_TP=0` | Replicate linear attention during prefill. |
| `PYROCLAST_SHARED_TP=0` | Replicate shared experts during prefill. |
| `PYROCLAST_TP_INBOX=host` | Use host mailboxes instead of peer VRAM inboxes. |
| `PYROCLAST_READ_AHEAD=0` | Do not read the next weights ahead while a pass waits (1: only for the CPU, 2: only for the other GPU, 3: both, the default). |
| `PYROCLAST_RARE=0` | The draft head does not guess rare words. |
| `PYROCLAST_MONITOR=0` | Skip the live display. |
| `PYROCLAST_DRY_RUN=1` | Print the launcher command and exit. |

## Validation

The repository provides a real-model numerical smoke test:

```sh
./run-dense-smoke.sh
```

It stops the running engine, runs `ep-smoke` with `ep-ids.txt`, checks decode and prefill against the single-GPU reference, and restores the server on exit. The equivalent direct command, with no engine running, is:

```sh
PYROCLAST_DENSE_TP=1 PYROCLAST_TP=1 PYROCLAST_ROCM=/opt/rocm \
  ./target/release/pyroclast ep-smoke --gpu 0,1 --ids ep-ids.txt
```

Recorded evidence in the branch includes:

- **2026-12-25:** the two-rank server served its first request on two RX 7900 XTX cards with 131,072 context and passed all 35 checks in `tools/server_test.py`. The smoke test reported identical ranks for all 23 rows in each pass and no top-token differences against the single-GPU reference.
- **Decode-head validation:** decode logits and recurrent-state fingerprints matched at pass widths 1–8 on both ranks; the notes also record 35 server checks.
- **2026-12-26 rebase check:** with all splits enabled, the 0.5.5 and 0.6.1 two-GPU engines produced identical decode logits and recurrent state at widths 1–8 in the recorded 500-token smoke test.
- **2026-12-26 decode changes:** `ep-smoke` passed with identical ranks, and all 49 checks in `tools/server_test.py` passed twice on two GPUs.

These are records of the runs named, each for the build of its date. See the [status report](NEMOCHONK_TP_STATUS.md) and [rebase results](bench-results/2026-12-26-rebase-061/README.md).

## Limitations and cautions

- Distributed mode is experimental and currently supports exactly two ranks and the NemoChonk / Qwen3.8-Flash-Next families. Other models and commands do not silently become distributed.
- Distributed output is not generally bit-identical to single-GPU output. The smoke test uses the project's numerical tolerance, while the two ranks are checked against each other and sampled tokens are compared explicitly.
- `stats()` reports rank 0 only. Profile/timeline and several self-test paths remain single-engine operations.
- The cards communicate over PCIe, not NVLink. Communication cost, CPU affinity, MTP acceptance, and expert-cache state all affect throughput.
- Some prefill and shared-expert checks validate individual layers rather than end-to-end retrieval. The recorded notes include retrieval errors in both modes, so layer checks should not be treated as a complete long-context correctness guarantee.

## Further reading

- [NemoChonk TP/EP status report](NEMOCHONK_TP_STATUS.md)
- [Historical implementation plan](NEMOCHONK_TP_PLAN.md)
- [Decode-head benchmark](bench-results/2026-12-25-decode-heads/README.md)
- [Shared-expert prefill benchmark](bench-results/2026-12-25-shared-tp/README.md)
- [VRAM inbox benchmark](bench-results/2026-12-25-vram-inbox/README.md)
- [0.6.1 rebase validation](bench-results/2026-12-26-rebase-061/README.md)
