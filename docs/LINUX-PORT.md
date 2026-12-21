# Linux port

Pyroclast also builds and runs on Linux x86_64. The Windows build is unchanged; both share the same Rust code, HIP
kernels and model files, with the platform differences below selected at compile time.

Tested on one Linux PC (2026-12-21):

- AMD Ryzen 9 5950X (Zen 3: AVX2, no AVX-512)
- Radeon RX 7900 XTX 24 GB (`gfx1100`)
- 128 GB RAM, Linux 7.3 (Aurora/Fedora)
- ROCm 7.10 SDK (`llvm/bin/clang++`, `lib/libamdhip64.so`, device bitcode)

No other Linux distribution, card or ROCm version has been tested. Windows remains the primary target.

## What differs

| file | Windows | Linux |
| --- | --- | --- |
| `build.rs` | `lib\llvm\bin\clang++.exe` under `..\rocm-10.2` | `llvm/bin/clang++` or `lib/llvm/bin/clang++` under `PYROCLAST_ROCM`, `../rocm`, or `/opt/rocm`; bitcode found in the SDK layout |
| `src/hip.rs` | `LoadLibraryExW("amdhip64_7.dll")` | `dlopen("libamdhip64.so")` from `PYROCLAST_ROCM`, `../rocm`, or `/opt/rocm`; `PYROCLAST_HIP` points at the library file |
| `src/cpu.rs` | AVX-512 helpers, `SetThreadAffinityMask` / `SetThreadPriority` | AVX2 helpers when built without AVX-512, `sched_setaffinity` (sysfs sibling cores) and `setpriority` |
| `src/nemochonk/experts_256.rs`, `src/qwen4/experts_256.rs`, `src/qwen4/kq_256.rs` | — | AVX2 expert kernels alongside the AVX-512 ones (same layouts, same results) |
| `src/gguf.rs` | `seek_read`, `FILE_FLAG_NO_BUFFERING` | `FileExt::read_at`, `O_DIRECT` (falls back to buffered open where the filesystem refuses it) |
| `src/mem.rs` | `VirtualAlloc` / `VirtualFree` | `mmap(MAP_PRIVATE\|MAP_ANONYMOUS)` / `munmap` |
| `src/win.rs` | PDH GPU Adapter Memory counter | `/sys/class/drm/card*/device/mem_info_vram_used` (the busiest card) |
| `src/picture.rs` | Windows Imaging Component (WIC) | Python 3 + Pillow subprocess (EXIF orientation applied, alpha blended over white) |
| `run.sh`, `tools/run.sh` | `pyroclast.ps1`, `tools/run.ps1` | the POSIX equivalents |

The AVX-512 and AVX2 expert modules are chosen by `cfg(target_feature = "avx512f")`; the default
`.cargo/config.toml` uses `target-cpu=native`, so a build on Zen 4/5 keeps the AVX-512 kernels and a build on Zen 3 or
older uses the AVX2 ones. Layouts and packing (`pack2`, the K-format tiles, the Q8 tiles) are identical; the AVX2
kernels were checked against scalar references in the unit tests.

On Linux the picture decoder runs `python3 -c ...`; it needs the Pillow package (`pip install Pillow` or the system
package) and inherits `PYTHONPATH` from the server's environment. HEIC needs `pillow-heif`, which Windows gets from the
installed WIC codec.

## Building and running

```sh
export PYROCLAST_ROCM=/path/to/rocm        # a ROCm SDK: llvm/bin/clang++ to build, lib/libamdhip64.so* to run
cargo build --release                      # or: PYROCLAST_CHIPS=gfx1100 cargo build --release
./run.sh probe                             # card recognized, kernels behave as expected
./run.sh serve                             # or: ./run.sh chat "..."
```

`PYROCLAST_ROCM` may be omitted when a `rocm` folder sits beside the repository or the SDK is in `/opt/rocm`. Models are
found in `../models/` as on Windows (see the README), and the same command-line options apply.

## Checks run on the test machine

- `cargo test --release` — 36 passed, 0 failed, 2 ignored (the ignored tests read real model files).
- `python3 tools/server_test.py` against `./run.sh serve` — **ALL CHECKS PASSED** (both ports, streaming, tools,
  pictures, JSON schemas, long-context 600k rejection, chat switching, four concurrent requests).
- `tools/run.sh "same --at 5000" 400` — 200/200 identical tokens at temperatures 0, 0.7 and 1.
- `python3 tools/bench.py --rounds 2 --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 9 5950X" --ram-gib 125` — sanity 12/12,
  saved in `docs/bench-results/2026-12-21-pyroclast-xtx-085843/`:

| Case | Read tok/s (median) | Decode tok/s (median) | TTFT s |
| --- | ---: | ---: | ---: |
| short | 202.0 | 120.6 | 0.25 |
| prompt-4k | 2,200.6 | 111.4 | 1.88 |
| prompt-16k | 3,112.5 | 108.7 | 5.28 |

## Notes

- On this host the GPU is power-capped at its stock 303 W; prefill and decode rates vary with card clock state.
- `PYROCLAST_HIP` overrides only the runtime library path (for example a different ROCm install than the one used to
  build); the build always uses `PYROCLAST_ROCM`.
- `pyroclast.ps1` and the Windows helper scripts are kept as shipped; they are not used on Linux.
