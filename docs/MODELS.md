# The models

[← Start page](../README.md)

[Which one?](#which-one) · [Folders](#folders) · [NemoChonk](#nemochonk-nano-95b) ([finetunes](#nemochonk-finetunes-and-other-files)) · [Qwen4](#qwen4-35b-a3b) ([finetunes](#qwen4-finetunes-and-other-files)) · [Muse Glimmer](#muse-glimmer-15-30b) · [Qwen3.8-Flash-Next](#qwen38-flash-next) ([finetunes](#qwen38-flash-next-finetunes-and-other-files)) · [DeepSeek](#deepseek-v41-flash) · [Hy4.1 Flash](#hy41-flash) · [Agnes](#agnes-31-flash) · [Gemma 4](#gemma-4) · [Pictures](#pictures)

One model runs at a time. Every model needs its own GPU code, so other models do not work. Finetunes do, if they are of [NemoChonk Nano 95B](#nemochonk-finetunes-and-other-files), [Qwen4 35B-A3B](#qwen4-finetunes-and-other-files), [Muse Glimmer 1.5 30B](#muse-finetunes-and-other-files), [Qwen3.8-Flash-Next](#qwen38-flash-next-finetunes-and-other-files), [DeepSeek V4.1 Flash](#deepseek-finetunes-and-other-files), [Hy4.1 Flash](#hy41-flash), [Agnes 3.1 Flash](#agnes-31-flash) or [Gemma 4](#gemma-4) 26B-A4B and 31B.

## Which one?

| | Longest chat | Tested with | Memory it needs | Option |
| --- | --- | ---: | --- | --- |
| **NemoChonk Nano 95B** | 1,048,576 tokens | 622,035 | 47 GiB of RAM, or [32 GB and an SSD](HARDWARE.md#nemochonk-and-8-bit-qwen4-with-32-gb-of-ram) | `--model nemochonk` |
| **Qwen4 35B-A3B, 3-bit** | 675,840 tokens | 32,000 | 29 GiB of RAM | `--model qwen4-3bit` |
| **Qwen4 35B-A3B, 4-bit** | 671,744 tokens | 603,340 | 34 GiB of RAM | `--model qwen4-4bit` |
| **Qwen4 35B-A3B, 8-bit** | 602,112 tokens | 32,000 | 53 GiB of RAM, or [32 GB and an SSD](HARDWARE.md#nemochonk-and-8-bit-qwen4-with-32-gb-of-ram) | `--model qwen4` |
| **Qwen4 35B-A3B Unbound** | 577,536 tokens | 32,000 | 31 GiB of RAM | `--model qwen4-unbound` |
| **Muse Glimmer 1.5 30B** | 80,000 to 100,000 tokens on a 24 GB card | 32,000 | a 24 GB graphics card | `--model muse` |
| **Muse Glimmer 1.5 30B, INT4** | 369,664 tokens on a 24 GB card, about 57,000 with 20 GB | 59,000 | a 20 GB graphics card | `--model muse-int4` |
| **Muse Glimmer 1.5 30B, 3-bit** | 761,856 tokens on a 24 GB card, about 127,000 with 16 GB and the usual reserve; [one owner](https://github.com/AlienTekOrigin/Pyroclast/issues/232) runs 256,000 there | 59,000 | a 16 GB graphics card | `--model muse-3bit` |
| **Muse Glimmer 1.5 30B, Ora 3.1 bpw** | at least 262,144 tokens | 262,144 | a 24 GB graphics card | `--model muse-ora` |
| **Qwen3.8-Flash-Next** | 262,144 tokens | 151,045 | 96 GB of RAM, or [64 GB with a smaller file](HARDWARE.md#qwen38-flash-next-and-deepseek-v41-flash), a 24 GB graphics card and an SSD | `--model flash-next` |
| **DeepSeek V4.1 Flash, 2-bit** | 1,048,576 tokens | 553,455 | 96 GB of RAM, a 24 GB graphics card and a fast SSD with 242 GiB of room | `--model deepseek` |
| **Hy4.1 Flash, 2-bit** | 139,264 tokens on a 24 GB card | 32,000 | 96 GB of RAM, a 24 GB graphics card and an SSD with 87 GiB of room | `--model hy4` |
| **Agnes 3.1 Flash, 2-bit** | 544,768 tokens on a 24 GB card | 41,000 | 22 GiB of RAM, best with a 24 GB graphics card | `--model FILE` |
| **Gemma 4 26B-A4B, 4-bit** | 262,144 tokens | 32,000 | a 24 GB graphics card | `--model gemma-26b-qat` |
| **Gemma 4 31B, 4-bit** | 35,840 tokens on a 24 GB card | 32,000 | a 24 GB graphics card | `--model gemma-31b-qat` |

How fast each one is: [benchmarks](BENCHMARKS.md). Quantization (4-bit, 8-bit) stores a model's numbers in fewer bits so that it fits into memory.
**Which Qwen4?** The 4-bit file is faster and needs less RAM, the 8-bit file is closer to the original model. The 3-bit file is for cards with 12 or 16 GB:
it is [clearly faster there](bench-results/2026-12-22-qwen4-3bit/README.md), but less exact, and on a 24 GB card it gains almost nothing.

## Folders

Pyroclast looks for the models and ROCm next to its own folder. You need only the model you want to use:

```text
AI\
├─ Pyroclast\                 this repository
├─ rocm-10.2\                 ROCm 10.2 for Windows
└─ models\
   ├─ NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE\     NemoChonk, 49.7 GiB
   ├─ NemoChonk-MTP\          its draft head, 3.3 GiB (optional, for speed)
   ├─ NemoChonk-llama\        its picture reader, 3.1 GiB (optional, for pictures)
   ├─ Muse-Glimmer-1.5-30B-Unbound-GGUF\     Muse, 18.8 GiB, with its draft model, 1.5 GiB
   │                          (optional, for speed), and its picture reader, 3.6 GiB (optional, for pictures)
   ├─ Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF\     Flash-Next, 107 GiB with its draft head and picture reader
   ├─ DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF\     DeepSeek, 241 GiB with its word table, draft model and picture reader
   ├─ gemma-4-26B-A4B-it-qat-GGUF\     Gemma 4 26B-A4B, 14.6 GiB with its draft model and picture reader
   ├─ gemma-4-31B-it-qat-GGUF\ Gemma 4 31B, 17.5 GiB with its draft model and picture reader
   ├─ Qwen4-35B-A3B-Unbound-GGUF\     Qwen4 Unbound, 33.9 GiB with its word table and picture reader
   └─ Qwen4-35B-A3B-GGUF\     its picture reader, 0.8 GiB (optional, for pictures), and one or both of:
      ├─ UD-Q4_K_XL\          Qwen4 in 4 bits, 33.7 GiB (its draft head is inside)
      └─ UD-Q8_K_XL\          Qwen4 in 8 bits, 58.0 GiB, and its draft head, 1.9 GiB (optional, for speed)
```

**The easiest way** is the page: [Get models](USAGE.md#get-models) downloads them with everything that belongs to them. To do it by hand, use the commands below. They need the [Hugging Face command line tool](https://huggingface.co/docs/huggingface_hub/guides/cli). Run them in the `AI` folder.

## NemoChonk Nano 95B

Made by [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); this is the "Uncensored" version from [AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF).

```powershell
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" --local-dir models
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir models\NemoChonk-MTP
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --local-dir models\NemoChonk-llama
```

> [!IMPORTANT]
> "Uncensored" means that its makers removed much of the original model's refusal behavior. Judge its answers accordingly.

| | |
| --- | --- |
| **Name** | NemoChonk Nano 95B A7B Preview, Uncensored, MXFP4_MOE |
| **On disk** | 49.7 GiB (53 GB), GGUF in two files |
| **Type** | Mixture of experts: 40 layers, 28 of them with 512 experts each, 14,336 in total. Each token uses 10 per layer, about 7 billion parameters. |
| **Context** | 1,048,576 tokens, all of which fit on a 24 GB card |
| **License** | Mistral 5 Ecosystem Open-Weight License (comes with the model) |

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | MXFP4 (4-bit floating point with a shared scale per 32 numbers) | about 95% |
| Attention and all other large layers | Q8_0 (8-bit) | about 5% |
| Routing and normalization | 32- and 16-bit | under 0.1% |
| Draft head (guesses ahead), separate file | Q8_0 and MXFP4 | 3.3 GiB |
| Picture reader, separate file | BF16 (16-bit) | 3.1 GiB |
| The same in 8 bits, if RAM is short | Q8_0 | 1.7 GiB |

It also runs from Unsloth's UD-Q4_K_XL file (`--model` with its folder; tested by [noctrex](https://github.com/noctrex)) and from the official MXFP4 file of ggml-org
(by [kpolo528491](https://github.com/kpolo528491)).

### NemoChonk finetunes and other files

Any finetune of NemoChonk Nano 95B (Mistral 5 Nano 95B) can run, and any other file of it, if its formats are among these. Every layer may have another mix, and the two
matrices of an expert may differ too:

| Part | Formats |
| --- | --- |
| Experts | MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; in files without IQ1, IQ2 and IQ3_XXS also Q4_0 and Q5_0 |
| Other matrices, words and output layer | the same, F16 and BF16; in files with IQ1, IQ2 or IQ3_XXS also IQ4_NL, Q4_1 and Q5_1 |

In files with IQ1, IQ2 or IQ3_XXS the words and some matrices that are not experts are turned into 8 bits, which is finer than what they had.

Name the file, `--model path/to/model.gguf`. A file that does not fit says which tensor is the reason. A file without a draft head uses the one in `models\NemoChonk-MTP`.

- **Should work:** 71 of 75 files on Hugging Face by their headers.
- **Really run,** on an RX 7900 XTX: [Heretic IQ3_XXS](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF) (36.1 GiB, writes 190 tok/s) and
  [Uncensored IQ1_S](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) (21.9 GiB, 205 tok/s; one bit is too little for it: it often thinks in circles, in llama.cpp too).
  The listed file writes 214 tok/s there. The other formats were tested one by one.
- **Files with MXFP4 experts and 8- or 16-bit matrices** use the same GPU code as before.

[Numbers and checks](bench-results/2026-12-26-nemochonk-any-format/README.md) · [files that were run](bench-results/2026-12-27-other-files/README.md)

### NemoChonk in 2 and 3 bits (GSQ-RCO)

[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) made files in which every matrix has the format that hurts it least, from 1.75 to 4.5 bits.

```powershell
$to = "models\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --local-dir $to
hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --local-dir $to
hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --local-dir $to
pyroclast serve --model $to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
```

The draft head and the picture reader are found in the model's folder.

| File | Works |
| --- | --- |
| IQ3_S (37.2 GiB) | yes, on several PCs |
| IQ2_XXS (26.2 GiB) | yes |
| IQ3_XXS, IQ2_S | yes, in reports: [IQ3_XXS](https://github.com/AlienTekOrigin/Pyroclast/issues/155), [IQ2_S](https://github.com/AlienTekOrigin/Pyroclast/issues/122) |
| IQ2_XS | should, all its formats are supported, but nobody has tried it |

IQ3_S beside Unsloth's 4-bit file on a PC with an RX 7900 XTX, a Ryzen 7 5800X3D and 64 GB of RAM:

- **8 GiB less RAM for the experts,** and with 24 GB of graphics memory about 6,100 experts on the card instead of 4,200.
- **As fast at writing** (about 130 tokens per second), 4 to 6% slower at reading. Since then it writes [7 to 27% faster](bench-results/2026-12-29-nemochonk-iq-faster/README.md).
- **As exact:** the distance from a full-precision calculation of the file (mean KL divergence) is 0.001 for code and 0.0025 for prose.
- At temperature 0 it can get stuck in a loop while thinking. The file does that in full precision too; with 0.7 it did not.

IQ2_XXS beside the 4-bit file on a PC with an RX 7900 XTX, a Ryzen 9 9950X3D and 96 GB of RAM: 27 instead of 46 GiB of RAM for the experts, 8,474 instead of about 4,000 experts on the card at the start,
183 instead of 168 tokens per second in ordinary chats, 8% slower at reading. How much worse its answers are than those of the bigger files was not measured.

[Numbers and checks](bench-results/2026-12-26-nemochonk-iquants/README.md)

## Qwen4 35B-A3B

Made by [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B); the files are from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

Qwen4 in 4 bits, with its picture reader:

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models\Qwen4-35B-A3B-GGUF
```

For Qwen4 in 3 bits, take the same two commands with `UD-Q3_K_XL` in place of `UD-Q4_K_XL`.

Qwen4 in 8 bits, with its picture reader (the draft head has to lie next to the model, hence the last line):

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q8_K_XL/*" --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models\Qwen4-35B-A3B-GGUF
move models\Qwen4-35B-A3B-GGUF\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf models\Qwen4-35B-A3B-GGUF\UD-Q8_K_XL
```

| | |
| --- | --- |
| **Name** | Qwen4 35B-A3B, UD-Q3_K_XL, UD-Q4_K_XL or UD-Q8_K_XL |
| **On disk** | 3-bit: 28.8 GiB (31 GB); 4-bit: 33.7 GiB (36 GB); 8-bit: 58.0 GiB (62 GB); GGUF in two files each |
| **Type** | Mixture of experts: 40 layers with 256 experts each, 10,240 in total. Each token uses 8 per layer and a shared one, about 3 billion parameters. 30 layers use linear attention; the other 10 look back at the most relevant parts of the chat. |
| **Context** | 1,048,576 tokens by design, or what fits on the card: with 24 GB 671,744 for the 4-bit file, 675,840 for 3 bits and 602,112 for 8 bits |
| **License** | Apache 2.0 |

The 8-bit file:

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | mostly Q8_0 (8-bit), some BF16 (16-bit) | about 58% |
| Word table for the layers | Q8_0 | about 35% |
| Attention and everything else | BF16 and Q8_0, a little in 32-bit | about 7% |
| Draft head (guesses ahead), separate file | Q8_0 | 1.9 GiB |
| Picture reader, separate file, for both | BF16 (16-bit) | 0.8 GiB |

In the 4-bit file the experts have 4 to 6 bits, the word table for the layers 4 and the output layer 6; its draft head is inside. On 1,000 positions
of ordinary text the two files agree on the most likely next token 956 times.

### Qwen4 35B-A3B Unbound

A version of Qwen4 with other training on top, by [nokeep labs](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) (version 2.0). It is nearly as big as the 4-bit file.
Take these three files, 33.9 GiB together:

```powershell
hf download nokeepai/Qwen4-35B-A3B-Unbound-GGUF Q4_K_M-Paired/Qwen4-35B-A3B-Unbound-Q4_K_M-Paired-00001-of-00002.gguf engram/Qwen4-35B-A3B-Unbound-engram-IQ4_NL.gguf_file mmproj-BF16.gguf --local-dir models\Qwen4-35B-A3B-Unbound-GGUF
```

> [!WARNING]
> "Unbound" means that the original model's refusals were removed. Its makers warn that it also follows harmful instructions.

| File | Size | Content |
| --- | ---: | --- |
| `Q4_K_M-Paired\…-00001-of-00002.gguf` | 22.3 GiB | the language model with its draft head: experts in 4, 6 and 8 bits, a different mix in every layer; everything else in 8 bits |
| `engram\…-engram-IQ4_NL.gguf_file` | 10.7 GiB | the word table for the layers, 4 bits. It can stay on the SSD (`--table disk`) |
| `mmproj-BF16.gguf` | 0.8 GiB | the picture reader (optional, for pictures) |

Start it with `--model qwen4-unbound`, or name the first file. The table and the picture reader are found in the folders above.

- **Take the "Paired" file.** It is the one that was tested. The plain Q4_K_M file should load too, see [below](#qwen4-finetunes-and-other-files).
- The second part of the model on that page (`00002-of-00002`) is not needed. It has the word table in a format that Pyroclast does not know.
- With 24 GB, 8,573 of its 10,240 experts are on the card. The upper bits of its larger experts always are, about 2 GiB, so that every expert takes the same small space.

[Numbers and checks](bench-results/2026-12-23-qwen4-unbound/README.md)

### Qwen4 finetunes and other files

A finetune is a finished model with more training on top: the same size, other numbers. Any finetune of Qwen4 35B-A3B can run, and any other file of it, if its formats
are among these. Every layer may have another mix, and the three matrices of an expert may differ too:

| Part | Formats |
| --- | --- |
| Experts | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| Other matrices | the same; also F16 and BF16, except for a few small ones that must be Q8_0, F16 or BF16 or are turned into 16 bits |
| Word table for the layers | IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, BF16; if the file has none, see [below](#a-word-table-from-another-file) |

Name the file, `--model path/to/model.gguf`. A file that does not fit says which tensor is the reason.

| | |
| --- | --- |
| **Tested** | one finetune, [OpenUncensored Q4_K_M](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF) (34.7 GiB, five kinds of experts), on an RX 7900 XTX: it reads and writes as fast as UD-Q4_K_XL, and the text is the same with and without guesses. Also Unsloth's UD-IQ2_M (301 tok/s) and [Agent-Venus-35BA3B Q5_K_M](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF) (224 tok/s: its guesses are right less often) |
| **Should work** | 101 of 104 files on Hugging Face by their headers, 13 of them with a word table from another file. The formats are tested one by one |
| **Does not work** | experts in 16 bits |

- **As fast as the listed files.** Files that had GPU code of their own before still use it. With `PYROCLAST_ANY=1` they take the general one instead: 4-bit Qwen4 then reads as fast,
  and a step of writing takes about 1.5% longer; 8-bit Qwen4 writes within 1%.
- **Nothing is rounded, with one exception.** In a few files the small matrices that mix a layer's streams have 4 to 6 bits. They are turned into 16 bits, which rounds as the
  reading of prompts does anyway. A draft head may be rounded too: the model checks its guesses.
- **Quality and memory** are the file's own: more bits are more exact, and leave room for fewer experts on the card. Matrices in IQ1 and IQ2 are the exception: outside of
  [files with i-quants](#qwen4-files-with-experts-in-i-quants-gsq-rco) they are kept with 4 bits per number, so they take more memory than on the disk. Their numbers stay the same.

[Numbers and checks](bench-results/2026-12-26-qwen4-any-format/README.md) · [files that were run](bench-results/2026-12-27-other-files/README.md)

### A word table from another file

Qwen4 has a large word table for its layers (`per_layer_token_embd.weight`). Some model files come without it. `--ple` names the file that has it, and also replaces
the table of a complete model:

```powershell
target\release\pyroclast.exe serve --model qwen4-4bit --ple path\to\table.gguf
```

Without `--ple`, a model that has no such table takes it from a file with "engram" or "ngram" in its name, in its own folder, the one above, or a folder `engram` or `ngram` in either.
Some projects have the table once for all their files. Each of those is then called "part 1 of 2" and is complete with the table.

| Format of the table | Size | Works with |
| --- | ---: | --- |
| IQ4_NL | 10.7 GiB | 3- and 4-bit files, files with i-quants, finetunes |
| FP8 | 19.1 GiB | NVFP4 files |
| Q8_0 | 20.3 GiB | all |
| BF16 | 38.1 GiB | all |

The second half of the 8-bit download is such a file. The table needs that much RAM, or none with `--table disk`: then it stays on the SSD. Any file name works.
In a model folder, a file with nothing but the table is passed over, unless it is a numbered part of the model.

### Qwen4 files with NVFP4 experts

Files packed for the Ember engine also load: the experts in NVFP4 (4.5 bits), the word table for the layers in FP8, everything else in Q8_0.
Added and tested by [D4rkTT](https://github.com/D4rkTT) with one finetune (39.1 GiB in one file) on Linux with an RX 7900 XTX and 32 GB of RAM. Not tried on Windows.

```
pyroclast serve --model path/to/model.gguf
```

A draft head (`mtp-*.gguf`) and a picture reader (`mmproj-*.gguf`) beside the file are found by themselves. Without them, those of another Qwen4 in the folder `models` are used.

- **32 GB of RAM are enough.** RAM holds the word table (19.6 GiB) and about 3 GiB of experts; the other 8,300 to 8,800 experts live in graphics memory alone.
- **Longer chats with `--chunk`.** With so little RAM, smaller pieces of a prompt leave more graphics memory for the chat. `--chunk 8192` makes room for about
  164,000 tokens instead of 123,000 and reads a prompt of 65,536 tokens 2% slower, `--chunk 4096` for about 188,000 and reads it 7% slower.
- **Longer chats with `--kv`, which is not exact.** About 205,000 tokens fit with `int8` and 315,000 with `nvfp4` or `q4_0`. On 100 positions after 6,000
  tokens the most likely next token was the same as with 16 bits 97 to 99 times with `int8` and 94 to 98 times in 4 bits. Leave it off if the chat fits without it.

[Numbers and checks](bench-results/2026-12-22-nvfp4-kv-on-main/README.md) · [what 8 and 4 bits cost](bench-results/2026-12-21-nvfp4-kv4/README.md#what-8-and-4-bits-cost)

### Qwen4 files with experts in i-quants (GSQ-RCO)

Files whose experts are i-quants of 2 to 3 bits (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, another in every block), with the large projections
in Q4_K, Q5_K, Q6_K or IQ4_XS, the words in 16 bits and the draft head inside. Added and tested by [D4rkTT](https://github.com/D4rkTT) with two files
of 14.5 GiB (without the word table for the layers) on Linux with an RX 7900 XTX and 32 GB of RAM. One of them, IQ3_XXS, was also
[tried on Windows](bench-results/2026-12-22-iquants-windows/README.md).

| File from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | Works |
| --- | --- |
| IQ3_XXS | yes, tested |
| IQ3_S | yes, [in a report](https://github.com/AlienTekOrigin/Pyroclast/issues/130) |
| IQ2_S, Q2_K_XL, Q3_K_XXS, Q3_K, Q3_K_XL, Q4_K_S | should, as [any other file](#qwen4-finetunes-and-other-files), but nobody has tried it |

The word table is a file of its own there. Put it beside the model under the model's name with `00002-of-00002`, or name it with `--ple`.
On a card with 24 GB, `UD-Q3_K_XL` is as fast and closer to the 8-bit file.

```
pyroclast serve --model path/to/model-00001-of-00002.gguf
```

A picture reader (`mmproj-*.gguf`) beside the file is found by itself. Without one, that of another model of the same family in the folder `models` is used.

- **All experts fit into graphics memory,** and with the word table on the SSD the start named 524,288 tokens as the longest chat (with version 0.4.1, which allowed no more).
- **Nothing is rounded** except the experts of the draft head, which have 4 bits in the file and get about 3.6 here. Its guesses are all checked, so this
  can cost speed and never changes the text: on the text of `bench` 71 to 86% of the guesses were right.
- **The word table for the layers** has 4 bits in one of the files (10.7 GiB) and 16 bits in the other (38.1 GiB, more than the PC's RAM). It stays on
  the SSD when RAM is short, like any other (`--table`), and the answers are the same to the last bit.
- **Speed** with the table on an NVMe SSD: a prompt of 40,000 tokens is read at 6,400 to 6,500 tokens per second (6,600 with the table in RAM), one of
  4,096 tokens at 5,800 to 6,000 (6,300 to 6,400). Writing: 133 tokens per second without guesses (135 to 136 with the table in RAM), 190 to 290 with
  them, depending on the text.

[Numbers and checks](bench-results/2026-12-22-iquants-on-main/README.md)

## Agnes 3.1 Flash

Made by [Agnes AI](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash). It is built like Qwen4 35B-A3B, with 48 blocks in place of 40, and brings its draft head and its word table in the same file.

```powershell
hf download Preyazz/Agnes-3.1-Flash-GGUF Agnes-3.1-Flash-Q4_K_M.gguf mmproj-Agnes-3.1-Flash-F16.gguf --local-dir models\Agnes-3.1-Flash-GGUF
target\release\pyroclast.exe serve --model models\Agnes-3.1-Flash-GGUF\Agnes-3.1-Flash-Q4_K_M.gguf
```

Smaller, and all of its experts fit on a card with 24 GB: `Agnes-3.1-Flash-IQ2_XXS.gguf` from the same place, 24 GiB. It writes 264 tokens per second on an RX 7900 XTX and reads up to 6,873 ([results](bench-results/v0.8.0/README.md)).
With so few bits it makes mistakes a larger file does not: asked for a list but held to JSON by `response_format`, it lost its way in 2 of 60 answers. Name JSON in the question too, and set `max_tokens`.

Tools, several agents at once (`--slots`) and pictures work. Pictures need the file `mmproj-...gguf` beside the model.

Also tested, on another PC with an RX 7900 XTX and 64 GB of RAM ([results](bench-results/2027-01-01-agnes-flash/README.md)):

- `Agnes-3.1-Flash-Q4_K_M` from [Preyazz](https://huggingface.co/Preyazz/Agnes-3.1-Flash-GGUF), 36 GiB.
- `Agnes-3.1-Flash-Plato-v1-Heretic-Q4_K_M` from [smoothovalrock](https://huggingface.co/smoothovalrock/Agnes-3.1-Flash-42B-A4B-Plato-v1-Heretic-Uncensored-GGUF), 36 GiB. Its refusals were removed, and it has a licence of its own.

Other files in the common formats should load, but nobody has tried. `--kv-spill` does not work with Agnes, and Agnes 3.1 Pro is another model that does not run.

## A chat in fewer bits

`--kv int8`, `--kv k6v4` and `--kv q4_0` round the keys and values that NemoChonk and Muse Glimmer keep of a chat ([Qwen4 has its own](#qwen4-files-with-nvfp4-experts)). **This is not exact**, so it is off unless you set it. If your chats fit without it, leave it off. If they do not, `int8` is the one to try first: it stays closest to `f16`.

| `--kv` | Keys, values | NemoChonk: 128K tokens take | Mean KL against `f16` | Same most likely token | Muse: 128K tokens take | Mean KL against `f16` | Same most likely token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f16` (default) | 16, 16 bits | 1.25 GiB | 0 | 100% | 1.63 GiB | 0 | 100% |
| `int8` | 8, 8 bits | 0.78 GiB | 0.0010 | 98.8% | 0.86 GiB | 0.00018 | 99.2% |
| `k6v4` | 6, 4 bits | 0.59 GiB | 0.0019 | 98.4% | 0.56 GiB | 0.0015 | 99.6% |
| `q4_0` | 4, 4 bits | 0.53 GiB | 0.0046 | 98.0% | 0.46 GiB | 0.0031 | 98.8% |

- **NemoChonk** puts more experts into the memory that gets free. After 262,144 tokens it wrote 4% (`int8`) and 5% (`k6v4`) faster on an RX 7900 XTX, and read as fast. The keys that choose where to look stay `f16`.
- **Muse Glimmer** lies in VRAM as a whole, so it saves memory but no time. Only the 13 blocks that see the whole chat are rounded; the other 39 keep a window of 2,048 tokens. On a 24 GB card `f16` already holds a full 262K chat.

Before they are rounded, the numbers of a key or value are turned by a Hadamard matrix, which spreads large ones over all. Measurements: [NemoChonk](bench-results/2026-12-26-nemochonk-kv-bits/README.md), [Muse](bench-results/2026-12-26-muse-kv-bits/README.md)

## Streamed KV for contexts larger than VRAM

`--kv-spill GIB` moves old KV blocks out of VRAM into page-locked RAM and `--kv-window N` sets how many 4,096-position blocks stay resident. Both default off. All three stream every `--kv` format they have. For Muse Glimmer only the 13 blocks that look at the whole chat are streamed; the other 39 keep their 2,048-token sliding window in VRAM.

| Model and KV | Full block | Finished indexer stack, stays in VRAM | K/V block, window or spill |
| --- | ---: | ---: | ---: |
| NemoChonk f16 | 40 MiB | 8 MiB | 32 MiB |
| NemoChonk int8, k6v4, q4_0 | 25, 19, 17 MiB | 8 MiB | 17, 11, 9 MiB |
| Muse Glimmer f16 | 52 MiB | 0 | 52 MiB |
| Muse Glimmer int8, k6v4, q4_0 | 27.6, 17.9, 14.6 MiB | 0 | the same |
| Qwen4 f16 | 92.5 MiB | 2.5 MiB | 90 MiB |
| Qwen4 int8 | 53.75 MiB | 2.5 MiB | 51.25 MiB |
| Qwen4 nvfp4 or q4_0 | 35 MiB | 2.5 MiB | 32.5 MiB |

Spilled K/V bytes stay bit-for-bit the same as resident KV bytes; only `--kv` changes precision, as documented above. During prompt reading, the spilled K/V rows of each attention layer are copied into two VRAM staging buffers ahead of time, double-buffered layer by layer, so attention over spilled history reads at close to resident speed; Muse Glimmer also stages each spilled layer during writing. NemoChonk and Qwen4 writing reads spilled blocks directly over PCIe. On Muse Glimmer INT4 at 262K tokens, writing is 128.2 tok/s with an 8-block window and 199.9 tok/s with the automatic 64-block window, against 197.5 without spill, while reading stays close to resident speed ([measurements](bench-results/2026-12-23-muse-kv-spill/README.md)). The streamed layout has its own kernels; existing kernels still serve non-streamed runs unchanged.

## Muse Glimmer 1.5 30B

Made by Meta; this is the "Unbound" version from [nokeep labs](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF). With its draft model and picture reader:

```powershell
hf download nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf --local-dir models\Muse-Glimmer-1.5-30B-Unbound-GGUF
```

> [!WARNING]
> "Unbound" means that the original model's refusals were removed. Its makers warn that it follows harmful instructions and should not be offered to other
> people without moderation of your own.

| | |
| --- | --- |
| **Name** | Muse Glimmer 1.5 30B Unbound, Q4_K_M |
| **On disk** | 18.8 GiB (20.1 GB), GGUF in one file |
| **Type** | Dense: 52 blocks, every token uses all 30 billion parameters. Three of every four blocks look at the last 2,048 tokens, the fourth at the whole chat. |
| **Context** | what fits on the card, 80,000 to 100,000 tokens with 24 GB |
| **License** | Apache 2.0 |

| Part | Format |
| --- | --- |
| Feed-forward layers, most of the model | Q4_K and Q6_K (4 and 6 bits) |
| Attention, word table and output layer | Q8_0 (8-bit) |
| Draft model (guesses ahead), separate file | Q4_0, 1.5 GiB |
| Picture reader, separate file | BF16 (16-bit), 3.6 GiB; files in Q8_0 (1.9 GiB) work too |

The other sizes on that page do not work.

### The INT4 files

The model's makers also offer an [INT4 (Q4_K) version](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). It needs three files in one folder:

```powershell
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --local-dir models\Muse-Glimmer-1.5-30B-INT4
```

| File | Size | Content |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 14.6 GiB | the language model, all matrices in Q4_K |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.7 GiB | the draft model, Q4_K with BF16 parts |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.5 GiB | the picture reader, Q8_0 and Q4_1 weights |

Start it with `pyroclast serve --model muse-int4`, or name the folder or the first file. The draft model and the picture reader in the same folder are found by their names (`dflash-*.gguf` or `*-dflash.gguf`, `mmproj-*.gguf` or `*-mmproj.gguf`); `--draft FILE` and `--eyes FILE` point at them by hand.
With the draft model it takes about 15.9 GiB of graphics memory, so a 20 GB card has room for a chat of about 56,000 tokens with `--reserve 3`. [An RX 7900 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/51) got the same.

Compared with the Unbound file it reads about 5% faster and writes 23% faster on average (one of three texts was slower), and leaves room for much longer chats.
With a long prompt it can miss the task: asked to ignore a list of 300 lines and count, it repeats the list, and full precision prefers that too.
[Numbers and checks](bench-results/2026-12-22-muse-int4/README.md). Support by [noctrex](https://github.com/noctrex).

### LoRA adapters

A LoRA adapter is a small file that changes how a model behaves without replacing it. Muse Glimmer takes them in GGUF, asked for by [264-bit](https://github.com/AlienTekOrigin/Pyroclast/issues/216): put the file into your model folder, choose it on the Settings page under **LoRA adapter**, and save. Or `pyroclast serve --model muse-int4 --lora FILE`.

- **Which:** any rank up to 256, for `attn_q`, `attn_gate`, `attn_k`, `attn_v`, `attn_output` and `ffn_down`. One with other matrices is refused and the message names them.
- **What it costs:** with a rank-32 adapter for four matrices in all 52 layers a writing step took about a fifth longer on an RX 7900 XTX; reading stayed as fast. Without an adapter nothing changes.
- **Strength:** `--lora-scale`, 1 is as it was made, 0 turns it off.
- **Checked** with the rank-32 adapter of that request: the same text with and without guesses. `pyroclast mix-test` compares each of the six matrices alone with the same calculation on the processor.

The `rank16` adapter for Unbound (59.3 MiB, SHA-256 `475e811c5076979bf9c5e79f9d0d43a6966be814afce5609e9a5e027b18ca706`) comes from [jpashazade/Muse-Glimmer-1.5-30B-Unbound-LoRA-GGUF](https://huggingface.co/jpashazade/Muse-Glimmer-1.5-30B-Unbound-LoRA-GGUF), a third-party repository, not from nokeepai. Its author describes it as an SVD extraction of the difference between `nokeepai/Muse-Glimmer-1.5-30B-Unbound` and `meta-models/Muse-Glimmer-1.5-30B`; spot checks of sampled tensors agree (cosine similarity 0.99 on three attention matrices and 0.97 to 0.99 on sampled feed-forward rows; one checked unchanged matrix matched exactly). It carries the upstream Apache-2.0 NOTICE. Like the Unbound model, it removes refusals and needs moderation.

### Draft models in other formats

Draft models for Muse Glimmer (`dflash-*.gguf`) work in Q4_0, in Q4_K and, since [#230](https://github.com/AlienTekOrigin/Pyroclast/issues/230), in Q8_0, each with or without BF16 parts.
[Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) offers two of them. With its UD-Q4_K_XL file (14.6 GiB) on an RX 7900 XTX with a Ryzen 7 5800X3D:

| Draft model | Size | Writes English prose | Writes text like source code | Longest chat |
| --- | ---: | ---: | ---: | ---: |
| none | | 48 tok/s | | 514,048 tokens |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1.8 GiB | 94 tok/s | 324 tok/s | 369,664 tokens |
| `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 2.8 GiB | 94 tok/s | 314 tok/s | 296,960 tokens |

So take the smaller one: the 8-bit one guesses hardly better. Other languages can be slower, Polish prose came at 65 tok/s. [Numbers and checks](bench-results/2027-01-01-muse-draft-q8/README.md).

The draft models in BF16 and NVFP4 on that page do not work, and neither do those with tables in Q4_K. One that lies beside the model is left out, with a line that says why; another one in the folder or in that of another model takes its place, or none.

### The 3-bit file

For cards with 16 GB, and the fastest of the three. [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) made it with GSQ-RCO, which gives every matrix the format that hurts it least,
from 2 to 8 bits. By its makers' tests it keeps 99.7% of the original model's score. The draft model and the picture reader are those of the INT4 files:

```powershell
$to = "models\Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf --local-dir $to
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --local-dir $to
```

| Graphics card | Draft model | Longest chat |
| --- | --- | ---: |
| 24 GB | yes | 761,856 tokens |
| 16 GB | yes | 126,976 tokens |
| 12 GB, with `--reserve 2` | no: `--draft off` | 25,600 tokens |

16 and 12 GB were tried by limiting a 24 GB card. Two owners of real 16 GB cards got 120,832 ([RX 9070 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/81)) and 125,952 tokens ([RX 6800 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/70)). Without the draft model it writes much more slowly.
Given a long list and a question about it, it sometimes repeats the list in its thoughts first, as the INT4 file does.
The larger IQ3_S [passed `check` on an RX 9060 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/76), with room for 57,344 tokens. Other files of that page may work too, because all formats from 1 to 8 bits are supported. [Numbers and checks](bench-results/v0.5.11/README.md).

### The Ora 3.1 bpw file

[Ora Computing](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) made this 3.1 bits-per-weight file from the original model. The language model is 10.0 GiB (10.7 GB). It uses the mixed formats that the other Muse files use. The draft model is Meta's DFlash-2 file, the same as for the INT4 and 3-bit files. The Ora repository has no picture reader.

```powershell
$to = "models\Muse-Glimmer-1.5-30B-Ora-3.1bpw"
hf download oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf --local-dir $to
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --local-dir $to
```

| File | Size | Content |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` | 10.0 GiB | the language model, 3.1 bits per weight |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.8 GiB | the draft model, Q4_K with BF16 parts |

Start it with `pyroclast serve --model muse-ora`, or name the folder or the first file. The draft model in the same folder is found by its name.

The check ran on an RX 7900 XTX (24 GB) with the draft model: `check --ctx 16384 --reserve 3 --at 1 --n 1` passed. The weights loaded in 23.7 s and the engine was ready in 24.7 s, with 12.04 GiB of VRAM in all (11.34 GiB of weights). Position 1 had mean KL 0.000001, same best token 1/1, and tokens per pass 2 to 16 identical to the last bit. [Numbers and check](bench-results/2026-12-29-ora-065/README.md).

### Muse finetunes and other files

Any finetune of Muse Glimmer 1.5 30B can run, in all formats from 1 to 8 bits: name its file. Its matrices may have different formats, and its words may too. A finetune
without a draft model uses the one of another Muse folder beside it. Tested with
[AtomicChat's Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) in Q3_K_M and IQ2_M (235 tok/s), [mradermacher's i1-IQ4_XS](https://huggingface.co/mradermacher/Muse-Glimmer-1.5-30B-Uncensored-i1-GGUF) (206)
and [bartowski's Q5_K_M](https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF) (173). [All numbers](bench-results/2026-12-27-other-files/README.md)

## Qwen3.8-Flash-Next

Made by [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); the files are from [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF).
It is built like Qwen4 35B-A3B, only much larger. All files have to lie in one folder, hence the last two lines:

```powershell
$to = "models\Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF"
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "UD-Q4_K_XL/*" --local-dir $to
hf download unsloth/Qwen3.8-Flash-Next-GGUF MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf mmproj-BF16.gguf --local-dir $to
move $to\UD-Q4_K_XL\*.gguf $to
move $to\MTP\*.gguf $to
```

| | |
| --- | --- |
| **Name** | Qwen3.8-Flash-Next, UD-Q4_K_XL |
| **On disk** | 103.7 GiB (111 GB), GGUF in four files; draft head 2.6 GiB, picture reader 0.8 GiB |
| **Type** | Mixture of experts: 48 layers with 512 experts each, 24,576 in total. Each token uses 10 per layer and a shared one. 36 layers use linear attention; the other 12 look back at the most relevant parts of the chat. |
| **Context** | 262,144 tokens, all of which fit on a 24 GB card |
| **License** | Qwen Community License 1.0 (comes with the model) |

- **Memory:** its experts take 73 GiB of RAM; it was made and tested with 96 GB. The word table for the layers (26.8 GiB) stays on the SSD there. With `--ram 50`, about what a PC with 64 GB has free, a 4-bit file wrote [98 tokens per second](bench-results/v0.6.4/README.md#experts-on-the-ssd) with 0.6.4. With 0.5.8 and `--ram 40` on this PC, the rarest 9,766 experts stay on the SSD as well
  and it writes [41 to 51 tokens per second](bench-results/v0.5.8/README.md#what-changed).
- **With 24 GB** of graphics memory, 4,336 of its experts are on the card.
- **Exactness:** in a text of 4,000 tokens the distance from a full-precision calculation (mean KL divergence, last 500 positions) is 0.003. For Qwen4 35B-A3B it is
  [0.005 to 0.007](QUALITY.md), on other texts.
- **Other sizes** from that page: see [below](#qwen38-flash-next-finetunes-and-other-files).

Numbers and checks: [0.5.8](bench-results/v0.5.8/README.md) · [0.5.7](bench-results/v0.5.7/README.md)

### Qwen3.8-Flash-Next finetunes and other files

Any finetune of Qwen3.8-Flash-Next can run, such as [Agent-Venus-125BA6B](https://huggingface.co/bartowski/Agent-Venus-125BA6B-GGUF), and any other file of it, in the formats that
[Qwen4 35B-A3B](#qwen4-finetunes-and-other-files) can have. The second matrix of an expert (`ffn_down`) has rows of 640 numbers, which only Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0 and IQ4_NL
can hold; the makers of such files choose one of them by themselves. Name the file, `--model path/to/model.gguf`.

| | |
| --- | --- |
| **Tested** | [Agent-Venus-125BA6B IQ2_XS](https://huggingface.co/bartowski/Agent-Venus-125BA6B-GGUF) (75.0 GiB, with pictures): writes 96 tok/s, reads up to 3,271. Unsloth's UD-IQ3_XXS (77.9 GiB): 101 tok/s, but it can think without an end. UD-Q4_K_XL wrote 89 in the same night. [All numbers](bench-results/2026-12-27-other-files/README.md) |
| **Should work** | by their headers, all Agent-Venus files from bartowski and all files from Unsloth but the 16-bit ones. Every format was tested one by one. Did you try another? [Tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues) |
| **Does not work** | experts in 16 bits |

- **Memory:** files up to about 105 GiB should fit like UD-Q4_K_XL on a PC with 96 GB of RAM. Of larger ones, the rarest experts stay on the SSD, which is slower.
- **Small files:** experts in IQ2_S, as in Unsloth's UD-IQ3_XXS, take as much memory as in the file: [2.0 instead of 2.8 MB each](bench-results/2026-12-30-flash-next-iq2s/README.md). Matrices in IQ1, IQ2_XXS and IQ2_XS are still kept with 4 bits per number and save little RAM.
- **Draft head and picture reader:** those of the original fit. The page downloads them too if the file has none.

## DeepSeek V4.1 Flash

Made by [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214); the 2-bit files are from
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF). It is the largest model here by far: 241 GiB.

```powershell
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "*IQ2_XXS-0*.gguf" "*Engram-IQ4_NL.gguf" "dspark-*MXFP4.gguf" "mmproj-*BF16.gguf" --local-dir models\DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
```

| Part | Size | Where it lives |
| --- | ---: | --- |
| Model, IQ2_XXS (about 2 bits per number), five files | 129.3 GiB | graphics memory and RAM, the rarest third of the experts on the SSD |
| Word table for the layers, IQ4_NL | 103.0 GiB | SSD; only the rows that are needed get read |
| Draft model (guesses ahead), MXFP4 | 7.9 GiB | graphics memory and RAM |
| Picture reader, BF16 | 0.9 GiB | RAM |

| | |
| --- | --- |
| **Type** | Mixture of experts: 40 layers with 384 experts each, 15,360 in total. Each token uses 6 per layer. |
| **Context** | 1,048,576 tokens. Its context is so small that a million tokens fit on a 24 GB card and take the place of only about 80 experts |
| **License** | MIT |

- **Tried on one PC:** RX 7900 XTX, 96 GB of RAM and a WD_BLACK SN850X. About 10,200 of the 15,360 experts are in memory there. With less RAM or a slower drive it is slower, or does not start. A second PC, with slower RAM, ran the [IQ1_S file](#deepseek-finetunes-and-other-files).
- **Exactness:** over 300 tokens the distance from a double-precision calculation of the same file (mean KL divergence) is 0.0073 when writing and 0.0087 when reading.
- **It is slower than the other models,** because the processor calculates many of its experts and some have to come from the SSD first.
- Nothing is ever written to the drive.
- Two bits per number is little. GSQ-RCO spreads them so that it hurts least, but the original model is better.

### DeepSeek finetunes and other files

The five **ISTA-DASLab GSQ-RCO IQ1_S** shards take 96.71 GiB. They use Q1_0 in the routed experts of 24 layers.
They share the 103 GiB Engram table with IQ2_XXS. Fetch it once and point `--model` at the first IQ1_S shard.
If the table is in another directory, give its path with `--ple`. The `deepseek` alias still selects IQ2_XXS.

```powershell
$dir = "models\DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "*IQ1_S-0*.gguf" "*Engram-IQ4_NL.gguf" --local-dir $dir
pyroclast serve --model "$dir\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
```

Any finetune of DeepSeek V4.1 Flash can run, and any other file of it, such as [those from Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) from UD-IQ1_S to UD-Q8_K_XL.

| Part of the model | Formats it can have |
| --- | --- |
| Experts, another one in every block if need be | Q1_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K, MXFP4 |
| All other matrices, the output and the words | those except Q1_0, plus IQ4_XS, IQ4_NL, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, BF16 and F16 |
| Word table for the layers | IQ4_NL, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, F8 (MXFP8), BF16, F16 |

- **Within a block,** the first two matrices of its experts have to have the same format.
- **The original's experts are in MXFP4,** so Q8_0 and UD-Q8_K_XL have them exactly as DeepSeek made them. Files with experts in 8 or 16 bits cannot run: the page says so before a download.
- **The word table is needed too.** It is the last part of the model, or a file with "engram" in its name that belongs beside it. That of another file of the same model fits as well, in any of these formats.
- **Really run:** UD-IQ1_S from Unsloth (114 GiB and the word table), on an RX 7900 XTX with 96 GB of RAM: it writes 52 tok/s, the listed file 46 in the same night. [All numbers](bench-results/2026-12-27-other-files/README.md)
- **Larger files keep more experts on the SSD,** and that costs a lot: every expert that is not in memory takes 2 ms or more to fetch.

Numbers and checks: [0.5.9](bench-results/v0.5.9/README.md) · [0.5.7](bench-results/v0.5.7/README.md)

## Hy4.1 Flash

Made by Tencent. The 2-bit file is from [Xylolabs](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF), the draft model and the picture reader are from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF).
On the page: **Get models**, then Hy4.1 Flash. Or:

```powershell
hf download Xylolabs/Hy4.1-flash-GGUF --include "Hy4.1-flash-IQ2_M-*.gguf" --local-dir models\Hy4.1-flash-GGUF
hf download ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF --include "dfly-Hy4.1-flash-Q8_0.gguf" "mmproj-Hy4.1-flash-Q8_0.gguf" --local-dir models\Hy4.1-flash-GGUF
```

| Part | Size | Where it lives |
| --- | ---: | --- |
| Model, IQ2_M (about 2 bits per number), two files | 85.6 GiB | graphics memory and RAM (45 GiB of experts); its word table stays on the SSD, only the rows that are needed get read |
| Draft model (guesses ahead), Q8_0 | 0.9 GiB | graphics memory |
| Picture reader, Q8_0 | 0.7 GiB | RAM |

| | |
| --- | --- |
| **Type** | Mixture of experts: 42 layers, 41 of them with 512 experts each. Each token uses 16 per layer, more than in any other model here |
| **Context** | made for 1,048,576 tokens; 139,264 is what fits on a 24 GB card beside the experts |
| **License** | Tencent Hy License 1.0, with conditions of its own: read it before you use the model for more than trying it |

- **Tried on an RX 7900 XTX** with 96 GB of RAM: it writes 65 tok/s in BetterBench and reads up to 2,218. [All numbers](benchmarks/hy4.md) With [an RX 6800 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/270) and as much RAM it wrote 18 and read 346 with 0.7.7, in chats of up to 53,248 tokens.
- **New, and not tuned as far as the others yet.** Most of a step is spent on experts that are in RAM and not on the card.
- **Other files and finetunes** can run with experts in the formats from 1 to 8 bits. The page reads the beginning of a file and says so before the download. Only the IQ2_M file was really run here.
- **Not with it:** the chat in fewer bits (`--kv`) and old parts of a chat in RAM (`--kv-spill`).
- **Several agents** work, up to four: they share each pass, so each one alone is slower.

## Gemma 4

Made by [Google](https://huggingface.co/google); the files are from Unsloth. Two of its sizes run: the 26B-A4B, a mixture of experts, and the larger 31B, a dense model. Other sizes do not.
The 26B-A4B is by far the faster one, and has room for much longer chats.

**26B-A4B** in 4 bits. "QAT" means that Google trained this version to lose little in 4 bits:

```powershell
$to = "models\gemma-4-26B-A4B-it-qat-GGUF"
hf download unsloth/gemma-4-26B-A4B-it-qat-GGUF gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf mtp-gemma-4-26B-A4B-it.gguf mmproj-BF16.gguf --local-dir $to
```

**31B** in 4 bits (QAT, `Q4_0`):

```powershell
$to = "models\gemma-4-31B-it-qat-GGUF"
hf download unsloth/gemma-4-31B-it-qat-GGUF gemma-4-31B-it-qat-UD-Q4_K_XL.gguf mtp-gemma-4-31B-it.gguf mmproj-BF16.gguf --local-dir $to
```

| | 26B-A4B | 31B |
| --- | --- | --- |
| **Name** | `--model gemma-26b-qat` | `--model gemma-31b-qat` |
| **On disk** | 13.3 GiB, draft model 0.2 GiB, picture reader 1.1 GiB | 16.1 GiB, draft model 0.3 GiB, picture reader 1.1 GiB |
| **Type** | Mixture of experts: 30 layers with 128 experts each, 3,840 in total. Each token uses 8 per layer | Dense: 60 layers, every token uses all 31 billion parameters |
| **Looks back** | 25 layers at the last 1,024 tokens, 5 at the whole chat | 50 layers at the last 1,024 tokens, 10 at the whole chat |
| **Longest chat with 24 GB** | 262,144 tokens | 35,840 tokens, more with `--kv int8` |
| **License** | Apache 2.0 | Apache 2.0 |

- **On a card with 24 GB** all experts of the 26B-A4B and everything else lie in graphics memory. [An RX 6800 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/271) with 16 GB holds nine in ten of them, writes 149 tok/s and reads 2,175. The 31B was not tried on smaller cards.
- **[Several agents at once](USAGE.md#several-agents-at-once)** work with both. With the 31B every agent takes 0.8 GiB of graphics memory besides its tokens, so 24 GB have room for two, or four with `--kv int8 --reserve 2`.
- **Exactness of the 31B:** over 900 positions of three texts the distance from a 32-bit calculation of the same file (mean KL divergence) is 0.0005 when writing and 0.014 when reading, and the most likely next token is the same 99.8% and 99.2% of the time. At a few spots in one
  of the texts the model stands between two answers, and the last digits of the calculation decide which one it takes.
- **Pictures:** Gemma looks at a picture with 280 tokens. For small print, set **Closeness of pictures** in the settings, or `--picture-tokens`, to 560 or 1120.
- **`--kv`:** `int8` stays close to the default (mean KL divergence 0.0003 to 0.007 with the 26B-A4B). `q4_0` noticeably changes its answers (up to 0.13).
- **Finetunes** in the common GGUF formats are recognised by the page. ppkrol ran two, one of each size; here only the files above were run.
- **Also offered on the page:** the ordinary 4-bit files (`gemma-26b`, `gemma-31b`) and an 8-bit 26B-A4B (`gemma-26b-8bit`).

Support for Gemma 4 was begun by [ppkrol](https://github.com/ppkrol) (#150). [Benchmarks](benchmarks/gemma.md)

## Pictures

| | One token for every | Largest picture | Reading 640 x 480 | Reading 1400 x 1000 | Reading the largest |
| --- | --- | --- | ---: | ---: | ---: |
| **NemoChonk** | 28 x 28 pixels | the longer side 1,540 pixels, about 3,100 tokens | 0.35 s | 2.8 s | |
| **Qwen4** | 32 x 32 pixels | 4,096 tokens, about 4 megapixels | | | about 9 s |
| **Muse Glimmer** | 28 x 28 pixels | 4,096 tokens, about 3 megapixels | 0.4 s | 2.3 s | about 8 s |
| **Qwen3.8-Flash-Next** | 32 x 32 pixels | 4,096 tokens, about 4 megapixels | | | |
| **DeepSeek V4.1 Flash** | 42 x 42 pixels | 1,024 tokens, about 1.7 megapixels | | | |
| **Gemma 4** | 48 x 48 pixels | 280 tokens, about 0.6 megapixels; up to 1,120 tokens with `--picture-tokens` | | | |

Larger pictures are reduced first. NemoChonk was measured with an early version. Qwen4 took 0.1 s for 500 x 380 pixels and 1.1 s for 1500 x 900.
For these two, the picture reader alone needs 0.06 and 0.7 s with Qwen3.8-Flash-Next, and 0.11 and 1.1 s with DeepSeek. The first picture
after a start takes a second or two longer. Muse Glimmer reads a picture where some of its weights lie and puts these back afterwards, so pictures need no room beside the chat; the copy takes 1.2 GiB of RAM.

The NemoChonk and Qwen4 picture readers (Qwen3.8-Flash-Next uses the same Qwen4 reader) stay in RAM by default (page-locked when possible). If RAM is short, or with `--eyes-memory file`, their weights stay in the GGUF file and stream from it while a picture is read; the page cache holds what fits. For NemoChonk this includes BF16, F16 and Q8_0 reader files. Muse Glimmer, DeepSeek and Gemma 4 load their reader into RAM. With `pyroclast see` on `docs/img/page-chat.png` on 0.7.1, the default RAM reader peaks at 3.57 GiB for BF16 NemoChonk, 2.09 GiB for Q8_0 NemoChonk and 1.26 GiB for Qwen4; the file fallback uses 0.58, 0.54 and 0.48 GiB. Picture outputs are byte-identical between the modes and match 0.6.8. [0.7.1 measurements](bench-results/2026-12-30-eyes-071/README.md) and [0.6.8 measurements](bench-results/2026-12-29-eyes-068/README.md).
