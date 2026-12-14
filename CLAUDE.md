# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

C++20 low-latency components with a strict split:

- **Core** (default build): `include/spsc_ringbuffer.hpp`, `include/order_book.hpp` (flat, allocation-free book), `include/sbe_parser.hpp`, `include/hft_timing.hpp` (serialised TSC timing, calibration, percentiles), `src/bench_core.cpp`, `src/benchmark_parsers.cpp`, and the Linux-only `src/benchmark_tcp_loopback.cpp` (io_uring SQPOLL). No GPU, Boost (except the loopback benchmark's socket setup) or simdjson on this path.
- **Experimental** (`-DHFT_BUILD_EXPERIMENTAL=ON`): CUDA Bellman-Ford arbitrage, DSL, WebSocket/UDP feeds, WAL, TLS execution engine, `src/main.cpp` (`hft_engine`). Needs Boost, OpenSSL, optionally CUDA.

The target environment is x86-64 Linux (io_uring, pinning, invariant TSC). On macOS arm64 everything in core builds and runs, but timing is coarse (functional checks only) and `benchmark_tcp_loopback` and CUDA are unavailable.

## Build & test

```bash
cmake -S . -B build                        # Release by default; -DHFT_MARCH_NATIVE=OFF for portable binaries
cmake --build build -j
ctest --test-dir build                     # or: ./build/core_tests --gtest_filter='OrderBook.*'
./build/bench_core --mode all --core 2 --prod-core 3   # see scripts/run_benchmarks.sh and docs/linux-setup.md for real runs
```

- Sanitizers: `-DHFT_SANITIZER=thread` or `-DHFT_SANITIZER=address,undefined` (used in CI for `core_tests`).
- Flags are applied per target (`hft_target_defaults` / `hft_target_production` in CMakeLists.txt), not globally: `-Wall -Wextra -Wpedantic -Werror`, `-fno-rtti` on production targets only (GoogleTest needs RTTI). `-ffast-math` is intentionally not used.
- Experimental build: `-DHFT_BUILD_EXPERIMENTAL=ON` adds `hft_experimental`, `hft_engine`, `experimental_tests`. CUDA is auto-detected (`HAS_CUDA`); headers touching CUDA must stay compilable without it (see the fallback stubs in `include/vram_updater.hpp` and `include/live_arbitrage.hpp`). `experimental_tests` currently fails to link on macOS (main_test.cpp, ADRP error). On Linux without CUDA it builds and its CPU tests (DSL, SPFA, stream parser, WAL) pass; the CUDA sources and tests are only built when `nvcc` is found, and CI builds the experimental part without running it.
- `hft_engine` modes (`argv[1]` in `src/main.cpp`): none/`<budget>` (demo), `e2e`, `phase7-ws [symbol]`, `phase7-udp-sbe [ip] [port]`, `phase7-live [duration_s] [min_bf_spacing_ms] [symbols]` with `--persistent` / `--v2-opt`.
- CI: `.github/workflows/ci.yml` (gcc and clang Release + tests, TSan and ASan/UBSan on `core_tests`, experimental build-only).

## Architecture of the experimental pipeline

Almost everything is header-only in `include/`, under namespace `phase7` (WAL in `phase7::wal`). `src/` holds the `.cpp`/`.cu` translation units plus the large `main.cpp` (about 1,200 lines: boot checks, mode dispatch, e2e pipeline). The "Phase N" labels in comments and docs mark development stages, so use them to find related code.

Data flow:
1. **Transports** (`include/transports/`: websocket, udp_multicast, tcp) are templated on a **parser** (`include/parsers.hpp`: `BinanceJsonParser` via simdjson, `SbeParser` zero-copy). Each parser produces a `MarketTick` (32 B, 16-byte aligned, `market_tick.hpp`). New feeds are a transport/parser pairing, as in the `WsClient` and `UdpClient` aliases in `main.cpp`.
2. Ticks cross threads through the lock-free **`SPSCRingbuffer`** (`spsc_ringbuffer.hpp`; Vyukov-style, with the memory-ordering rationale documented in the header). Preserve the acquire/release pairing when editing.
3. **`vram_updater`** batches ticks to the GPU. `live_arbitrage.cu` runs `launch_tick_to_edge_update()`, which writes `-log(bid)` into the CSR `edge_weights` in place. Edge index equals `node_id` (Schema A).
4. **Bellman-Ford** (`bellman_ford.cu`, `arbitrage_optimized.cu` for the V2 kernel and persistent variant) detects negative cycles on that graph. `csr_graph`, `device_graph` and `graph_generator` build and hold the graph, and VRAM use is bounded by the budget argument.
5. **`ExecutionEngine`** (`execution_engine.hpp/.cpp`, Boost.Beast over TLS) routes orders. **WAL** (`wal/`) records events: producers push `WalEvent`s into a 1M-slot SPSC ring that a background `WalWriter` thread drains into an mmap'd file (preallocated in chunks, truncated to the written length by `stop()`). Its "critical" flush uses `msync(MS_ASYNC)`, which is not a durability guarantee.
6. **DSL** (`dsl-lexer/parser/ast`, `dsl_compiler`, `dsl_vm`) is a standalone strategy language with its own tests, independent of the GPU path.

Supporting pieces: `thread_pinning`, `arena` (zero-allocation hot path), `windows_lean.hpp` (the code also builds under MSVC, hence the `/W4 /WX` branch in CMake).

Core pieces worth knowing:
- `SPSCRingbuffer` keeps producer/consumer state on separate 128-byte blocks with cached peer indices; consumers that drain many items should use `consumer_available()` / `peek_at()` / `pop_consumer_acked_n()` (one release store per batch). Slot storage is 128-byte aligned so no slot straddles a cache line.
- `hft::OrderBook` is sized once in its constructor (price levels indexed directly by integer ticks `< kLevels`, fixed order pool, open-addressing id table); `add_order`/`cancel_order` never allocate. `tests/order_book_test.cpp` checks it against a naive std::map reference on random streams, which is how a use-after-free in the original book's `cancel_order` was found.
- `hft_timing.hpp`: always bracket timed regions with `TscClock::begin()` / `end()`, convert with `ticks_per_ns()`, and report the measured overhead; never assume a GHz constant.

## Conventions

- Hot paths are zero-allocation and branch-light, with data-oriented layout (`types_dod.hpp`, `arena.hpp`). Avoid heap allocation, virtual dispatch and exceptions on the tick-to-trade path.
- The commit history uses Conventional Commits (`feat:`, `chore:`). A prior commit removed the word "ultra" from the codebase to follow HFT naming conventions, so don't reintroduce it.
