# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

C++20 low-latency trading engine: market-data ingestion (WebSocket/JSON, UDP multicast/SBE, TCP), a GPU (CUDA) Bellman-Ford arbitrage detector over a CSR graph, a small DSL (lexer → parser → compiler → VM), a write-ahead log, and order execution. The README documents the TCP-loopback latency benchmark (io_uring SQPOLL, ~2.3 µs T2T). The target environment is Linux (io_uring, thread pinning, RDTSC); development may also happen on macOS (arm64), where `liburing` and CUDA are unavailable, so `benchmark_tcp_loopback` and the CUDA targets cannot build there.

## Build & test

```bash
mkdir -p build && cd build
cmake ..            # fetches GoogleTest 1.14 and simdjson 3.10.1 via FetchContent; needs Boost headers, optionally OpenSSL
make -j$(nproc)
./unit_tests                              # all tests
./unit_tests --gtest_filter='Suite.Case'  # single test
./hft_engine --help                       # main binary modes (see below)
```

Targets: `core_lib` (static), `hft_engine`, `unit_tests`, `benchmark_parsers`, `benchmark_tcp_loopback` (links `uring`). There is no lint target; formatting is `.clang-format` (Google-based, 4-space, 120 cols).

- Linux flags are `-Wall -Wextra -Wpedantic -Werror -O3 -march=native -ffast-math -fno-rtti`: warnings break the build and RTTI (`dynamic_cast`, `typeid`) is unavailable.
- CUDA is auto-detected in CMakeLists.txt. If present, `HAS_CUDA` is defined and the `.cu` sources and CUDA tests (`*_test.cu`, `vram_updater_test.cpp`, `live_arbitrage_test.cpp`) are added; otherwise they are skipped. Headers that touch CUDA must stay compilable without `HAS_CUDA` (see the `cudaError_t` typedef fallback in `include/live_arbitrage.hpp`).
- The README mentions `sudo ./run_final.sh` for the benchmark, but that script is not in the repo. The benchmark needs root for SQPOLL and IRQ affinity, and assumes fixed core pinning (engine on core 4, mock exchange on core 2, SQ threads on 3 and 5).
- `hft_engine` modes (dispatched on `argv[1]` in `src/main.cpp`): none/`<budget>` (demo), `e2e`, `phase7-ws [symbol]`, `phase7-udp-sbe [ip] [port]`, `phase7-live [duration_s] [bf_interval_ms] [symbols]` with `--persistent` / `--v2-opt`. The VRAM budget uses suffixes such as `12G` or `4096M`.

## Architecture

Almost everything is header-only in `include/`, under namespace `phase7` (WAL in `phase7::wal`). `src/` holds the `.cpp`/`.cu` translation units plus the large `main.cpp` (about 1,200 lines: boot checks, mode dispatch, e2e pipeline). The "Phase N" labels in comments and docs mark development stages, so use them to find related code.

Data flow:
1. **Transports** (`include/transports/`: websocket, udp_multicast, tcp) are templated on a **parser** (`include/parsers.hpp`: `BinanceJsonParser` via simdjson, `SbeParser` zero-copy). Each parser produces a `MarketTick` (32 B, 16-byte aligned, `market_tick.hpp`). New feeds are a transport/parser pairing, as in the `WsClient` and `UdpClient` aliases in `main.cpp`.
2. Ticks cross threads through the lock-free **`SPSCRingbuffer`** (`spsc_ringbuffer.hpp`; Vyukov-style, with the memory-ordering rationale documented in the header). Preserve the acquire/release pairing when editing.
3. **`vram_updater`** batches ticks to the GPU. `live_arbitrage.cu` runs `launch_tick_to_edge_update()`, which writes `-log(bid)` into the CSR `edge_weights` in place. Edge index equals `node_id` (Schema A).
4. **Bellman-Ford** (`bellman_ford.cu`, `arbitrage_optimized.cu` for the V2 kernel and persistent variant) detects negative cycles on that graph. `csr_graph`, `device_graph` and `graph_generator` build and hold the graph, and VRAM use is bounded by the budget argument.
5. **`ExecutionEngine`** (`execution_engine.hpp/.cpp`, Boost.Beast over TLS) routes orders. **WAL** (`wal/`) records events: producers push `WalEvent`s into a 1M-slot SPSC ring that a background `WalWriter` thread drains to disk.
6. **DSL** (`dsl-lexer/parser/ast`, `dsl_compiler`, `dsl_vm`) is a standalone strategy language with its own tests, independent of the GPU path.

Supporting pieces: `thread_pinning`, `rdtsc_timer` (cycle-accurate timing, with a non-x86 fallback), `arena` (zero-allocation hot path), `windows_lean.hpp` (the code also builds under MSVC, hence the `/W4 /WX` branch in CMake).

Other directories:
- `interview_prep/task_1_order_book/` is a standalone O(1) limit order book (`order_book.hpp`), not wired into the CMake build.
- `logs/` holds committed benchmark and live-run outputs (`live_*.txt`), which are data, not code.
- `dsl_engine` at the repo root is a prebuilt arm64 Mach-O binary. Do not treat it as source.

## Conventions

- Hot paths are zero-allocation and branch-light, with data-oriented layout (`types_dod.hpp`, `arena.hpp`). Avoid heap allocation, virtual dispatch and exceptions on the tick-to-trade path.
- The commit history uses Conventional Commits (`feat:`, `chore:`). A prior commit removed the word "ultra" from the codebase to follow HFT naming conventions, so don't reintroduce it.
