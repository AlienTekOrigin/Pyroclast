# Pyroclast and Avalon-TP side by side on the same PC, 2026-12-20

BetterBench v26.12.2.2 `--quick` (commit `a8269df`, corpus v1.0, hash `e332dceff176d033`): 1 warm-up and 5 measured passes per task,
temperature 0.7, top_p 0.95, top_k 20, a unique start for every prompt so that nothing comes from a cache. All requests succeeded.

## Results

Writing, tokens per second (median of 5 passes):

| Task | Pyroclast | Avalon-TP<br>DFlash2 drafts | Avalon-TP<br>MTP drafts | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| File edit | 187.2 | 125.1 | 113.3 | 1.50x |
| JSON | 183.6 | 118.1 | 111.3 | 1.55x |
| Math | 182.8 | 126.7 | 115.7 | 1.44x |
| Code | 171.9 | 111.9 | 108.1 | 1.54x |
| Summary | 169.4 | 116.6 | 112.4 | 1.45x |
| Reasoning | 154.2 | 94.6 | 104.5 | 1.47x |
| Prose | 146.2 | 104.2 | 98.9 | 1.40x |
| Chat | 137.1 | 82.8 | 85.3 | 1.61x |
| **Weighted average** | **167.5** | **110.0** | **107.4** | **1.52x** |

Weights: code 30%, reasoning 20%, prose 15%, JSON 15%, file edit 10%, summary 10%; math and chat do not count.

Range of the 5 passes:

| Task | Pyroclast | Avalon-TP, DFlash2 | Avalon-TP, MTP |
| --- | ---: | ---: | ---: |
| File edit | 185 to 207 | 102 to 143 | 111 to 115 |
| JSON | 161 to 197 | 103 to 150 | 110 to 118 |
| Math | 173 to 207 | 108 to 165 | 109 to 117 |
| Code | 152 to 178 | 90 to 122 | 104 to 112 |
| Summary | 149 to 183 | 95 to 147 | 103 to 117 |
| Reasoning | 138 to 164 | 86 to 125 | 94 to 110 |
| Prose | 138 to 192 | 88 to 123 | 95 to 109 |
| Chat | 134 to 142 | 82 to 91 | 84 to 95 |

Reading, prompt tokens per second (`prompt_tokens / time to first token`, median of 8; real prompt lengths about 1.5K, 6K, 12K and 24K):

| Prompt | Pyroclast | Avalon-TP<br>blocks of 16,384 | Avalon-TP<br>blocks of 4,096 | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 2,745 | 721 | 818 | 3.36x |
| 8K tokens | 3,593 | 1,477 | 1,176 | 2.43x |
| 16K tokens | 3,768 | 1,814 | 1,330 | 2.08x |
| 32K tokens | 3,689 | 1,783 | 1,311 | 2.07x |

More about the writing runs:

| Run | Weighted tok/s | Weighted time to first token | Tokens per update | Share of thinking | Stopped at the length limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pyroclast, low effort | 167.5 | 235 ms | 2.13 | 80% | 18 of 40 |
| Avalon-TP DFlash2, low effort | 110.0 | 876 ms | 2.42 | 85% | 22 of 40 |
| Avalon-TP MTP, low effort | 107.4 | 867 ms | 1.73 | 81% | 19 of 40 |
| Avalon-TP DFlash2, high effort (its default) | 115.7 | 869 ms | 2.40 | 92% | 32 of 40 |
| Avalon-TP MTP, high effort (its default) | 110.8 | 874 ms | 2.01 | 92% | 34 of 40 |

**Why two efforts?** BetterBench does not set one. Pyroclast's default is low, the model's chat template used by Avalon-TP defaults to
high. To compare like with like, Avalon-TP's writing runs were repeated at low effort, and only those are in the tables above. It made
little difference: at high effort it was slightly faster (115.7 against 110.0 tok/s with DFlash2), which is within what varies from
run to run. Against that better run Pyroclast is 1.45 times as fast. The high-effort runs are kept here (`*-high-effort.json`).

## Setup

- PC: Radeon RX 7900 XTX 24 GB, Ryzen 9 9950X3D, 96 GB DDR5, Windows 11 (build 26300), ROCm 10.2. Only one engine at a time.
- Model for both: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (GGUF, 2 files), context 262,144.
- **Pyroclast** `7409abb`: `pyroclast.exe serve --ctx 262144`, otherwise defaults (no experts skipped; MTP head plus
  copy guessing).
- **Avalon-TP** `1271d87` with the two fixes below, built for `gfx1100` with ROCm 10.2:

```text
HIP_VISIBLE_DEVICES=0 GGML_CUDA_MOE_TAIL_SKIP=7 GGML_CUDA_MOE_CACHE_RESERVE_MB=3072 GGML_CUDA_RDNA_HEAD=1
llama-server -m <model> -ngl 99 -cmoe -c 262144 -b 4096 -ub 4096 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 --min-p 0.005
  --chat-template-kwargs '{"reasoning_effort": "low"}' --spec-draft-vocab nemochonk-65k.bin

DFlash2:  LLAMA_DFLASH_HEAD_Q4=1 LLAMA_DFLASH_CONF=0.20 LLAMA_DFLASH_FULL_WINDOW=4096
  -md dflash2-nemochonk-q4.gguf --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0.0
MTP:      LLAMA_MTP_WINDOW=4096
  -md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2 -ubd 256
Reading with blocks of 16,384: the DFlash2 setup with -b 16384 -ub 16384
```

- Benchmark: `betterbench run --quick --decode` and `--quick --prefill`, depths from [config.json](config.json).
- Order: Avalon-TP DFlash2 (writing at high effort, reading), Pyroclast, Avalon-TP MTP (the same), Avalon-TP with large blocks (reading),
  then both Avalon-TP writing runs again at low effort.

## What to keep in mind

- **Five passes per task are few.** BetterBench itself calls `--quick` a check of the setup, not a result to publish.
- **This is Pyroclast's home PC.** It was written for exactly this hardware. Avalon-TP is developed on RX 7900 XT cards and other
  models too; its author may get more out of it here. Of the settings in its README for this model, `GPU_FAST`, the arena margin,
  `EXPERT_SPLIT=0` and `SHEXP_STREAM=0` were tried first and were no faster here. No expert ranking file was preloaded, because
  none for this model was at hand.
- **The DFlash2 draft files were made here,** since Avalon-TP ships none for this model: the draft model from
  [TensorFold](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), converted with Avalon-TP's own script and stored as Q4_0 with Q8_0
  selector, and a draft vocabulary of the first 65,536 token ids.
- **The engines do not calculate exactly the same.** Avalon-TP may leave out missing experts that matter little
  (`GGML_CUDA_MOE_TAIL_SKIP=7`, its default), and its chat memory was stored in 8 and 4 bits as its README recommends. Pyroclast skips nothing and stores it in 16 bits.
- **Avalon-TP crashed twice before the fix**, with `operation not permitted when stream is capturing`: a prompt of more than 64 tokens with a
  length seen before was recorded as a GPU graph, which its NemoChonk prompt path does not allow. The fix excludes such prompts from
  recording. The other fix replaces a clock function that Windows lacks. Neither changes a calculation:
  [avalon-tp-local-fixes.patch](avalon-tp-local-fixes.patch).
