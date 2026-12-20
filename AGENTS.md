# AGENTS.md

Pyroclast: a from-scratch inference engine in Rust (no crates) with HIP C++ kernels, written for one
model on one PC: NemoChonk Nano 95B A7B (MXFP4_MOE) on a Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM.
See [README.md](README.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Layout:

- `src/main.rs` commands: `serve`, `chat`, `bench`, `logits`, `check`, `same`, `tune`, `profile`,
  `tokens`, `see`, `probe`, `prompt`
- `src/engine.rs` the engine (prefill/decode, expert cache, draft guessing); `src/model.rs` shapes and weight loading
- `src/server.rs` OpenAI-compatible HTTP server (`/v1/chat/completions`, `/health`, `/stats`, `/props`);
  `src/prompt.rs` chat layout and tool calls; `src/tok.rs` tokenizer; `src/json.rs` JSON
- `src/grammar.rs` answers that must be JSON (schema to byte rules); `src/picture.rs` pictures: opening, cutting up, the picture reader
- `kernels/engine.cpp`, `kernels/probe.cpp` HIP kernels for gfx1100, compiled by `build.rs` with the
  ROCm 10.2 in `..\rocm-10.2` (override with `PYROCLAST_ROCM`)
- `tools/server_test.py` checks a running server from outside; `tools/bench.py` the standard benchmark

Rules of the road:

- Only one engine fits in VRAM/RAM. Never start a second Pyroclast (its `bench`/`check`/`same`/`profile`
  load the model too) while the server is up, and stop the server before running them.
- Every measured number needs its machine and settings. Run `python tools/bench.py` and keep the run
  under `docs/bench-results/`; never paste a number you did not measure.
- Speed must never come from lower precision, skipped experts or approximations: `check` (both paths
  agree) and `same` (guessing changes speed, not text) must keep passing after engine changes.
- Before calling a change done: `cargo test --release`, `python tools/server_test.py` against a
  running server, and `tools\run.ps1 "same --at 5000" 150` with the server stopped.
