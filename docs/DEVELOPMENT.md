# For developers

[← Start page](../README.md)

| Where | What |
| --- | --- |
| `src/engine.rs` | the engine of all models with experts: reading, writing, expert cache, guessing. It is compiled once for each of them |
| `src/nemochonk/`, `src/qwen4/`, `src/flash/` (Qwen3.8-Flash-Next), `src/agnes/` (Agnes 3.1 Flash; both are the files of `src/qwen4/` with other sizes), `src/deepseek/`, `src/hy4/`, `src/gemma/moe/` | each of these models: its weights, its layers and its experts on the processor (`avx512.rs`, `avx2.rs`) |
| `src/source.rs` | files from the chat the way the model would write them, for guesses |
| `src/muse/`, `src/gemma/dense/` | Muse Glimmer and Gemma 4 31B, which have no experts: engines of their own |
| `kernels/` | the GPU code (C++/HIP), compiled by `build.rs` |
| `src/picture.rs`, `src/qwen4/eyes.rs` | opening pictures; the picture readers |
| `src/grammar.rs` | JSON schemas as rules for the next token |
| `src/server.rs`, `src/prompt.rs` | the server, chat layout and tool calls |
| `src/ui/` | the [page in the browser](USAGE.md#page-in-the-browser): a small server that starts the engine, watches it, reads the sensors and downloads models. `src/ui/page/` is the page itself: HTML, CSS and JavaScript without libraries, built into the program |
| `tools/` | tests, benchmark and the charts |

```powershell
cargo test --release                      # unit tests
python tools\server_test.py               # a running server, from outside
python tools\bench.py                     # the standard benchmark, with a running server
python tools\bench.py --pause-seconds 5   # optional cooling time between requests, excluded from timings
tools\run.ps1 "same --at 5000" 150        # guessing on and off give the same text
tools\run.ps1 "same --json any" 150       # the same for JSON answers
tools\run.ps1 "check --at 9000" 150       # writing one by one and reading in blocks agree
target\release\pyroclast.exe attn-test    # Qwen4's attention for prompts alone, against 64-bit arithmetic, without the model
cargo build --release --features as-rdna4 --target-dir target\as-rdna4   # RDNA 4 code on an RDNA 3 card, slow, for tests
python tools\version_bench.py --models ..\models   # BetterBench of this version with every model, for the charts
python tools\readme_art.py                # redraws the charts from the saved results and prints the tables
```

The build contains GPU code for the cards in your PC only. `PYROCLAST_CHIPS=all` builds for all 13 chips (use it for a program that others are to run; it takes many times as long), `PYROCLAST_CHIPS=gfx1201` (a list with commas) for certain ones. `PYROCLAST_KERNELS=muse` (also a list; the names are in `build.rs`) builds the kernels of one model only; such a program refuses the other models, and its `probe` command needs `nemochonk,probe` too.

`PYROCLAST_CODE=DIR` takes finished GPU code from a folder, `NAME-CHIP.co` for every kernel and chip, and needs no ROCm. It has to come from a build of the very same source. That is how [releases](../.github/workflows/release.yml) are made: one job compiles for each chip, then Windows, Linux and Docker share the result.

**A release** is made by GitHub when a tag `vX.Y.Z` is pushed: `Cargo.toml` and an entry `## X.Y.Z` in `CHANGELOG.md` have to be there. Started by hand under Actions, the same workflow builds everything and publishes nothing.
The kernel compiles go through `ccache` when it is on PATH; `PYROCLAST_CCACHE=0` turns that off and `PYROCLAST_CCACHE=<path>` names one.

For packages, and wherever ROCm is not in one folder, the build also takes the variables that other HIP projects use:

| Variable | |
| --- | --- |
| `ROCM_PATH`, `HIP_PATH` | ROCm's folder, if neither `PYROCLAST_ROCM` nor a ROCm folder beside the repository says where it is. They count more than `/opt/rocm` |
| `HIPCXX` | the compiler: AMD's `clang++` or `amdclang++`, not `hipcc` |
| `HIP_DEVICE_LIB_PATH` | the folder with the device libraries (`ocml.bc` and others). Without it they are looked for below ROCm's folder, and then by the compiler itself |
| `GPU_TARGETS`, `AMDGPU_TARGETS` | the chips, with commas, semicolons or spaces between them, if `PYROCLAST_CHIPS` is not set. Chips that Pyroclast has no kernels for are left out |

The program is not linked against ROCm: it loads `libamdhip64.so.7` when it starts, from ROCm's folder or else from the system's own libraries. `ldd` does not show that, so a package has to name it as a dependency.

Stop the server before `same` and `check`: only one engine fits on the graphics card. Both use the engine's own source as
text unless you pass `--text FILE`; compare two versions with the same file. The rules for changes are in [AGENTS.md](../AGENTS.md).

`pyroclast.ps1` starts and stops the server on the author's PC, together with other engines that are not part of this repository.
On Linux `pyroclast.sh`, `run.sh` and `tools/run.sh` take the place of the PowerShell scripts.
