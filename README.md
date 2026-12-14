# HFT Engine: low-latency hot-path components in C++20

A small, benchmarked set of the building blocks on the in-process path of a trading engine:
a lock-free SPSC queue, a zero-copy SBE-style decoder, an allocation-free limit order book and
an `io_uring` TCP loopback harness, plus the measurement code to evaluate them honestly.

It is a learning and portfolio project. There is no exchange connectivity, no NIC, no kernel
bypass and no strategy. The benchmarks measure software cost on one machine, nothing more.

## Layout

| Path | What | Status |
|---|---|---|
| `include/spsc_ringbuffer.hpp` | Vyukov-style SPSC ring: cached peer indices, 128-byte separated indices, batch consumer API | core, tested (incl. TSan) |
| `include/order_book.hpp` | Flat limit order book: price-indexed levels, pooled orders, open-addressing id table | core, differential-tested |
| `include/sbe_parser.hpp` | Zero-copy decode of a mock SBE tick | core |
| `include/hft_timing.hpp` | Serialised TSC timestamps, calibration, overhead, percentile statistics | core |
| `src/bench_core.cpp` | Decode -> book -> order and ring benchmarks | core |
| `src/benchmark_parsers.cpp` | Direct vs. virtual call of the SBE decoder (10M calls each, serialised timestamps) | core |
| `src/benchmark_tcp_loopback.cpp` | `AF_INET` loopback ping-pong over `io_uring` SQPOLL | core, Linux only |
| everything else (`src/*.cu`, `include/dsl*`, WebSocket/UDP transports, WAL, TLS execution engine, `src/main.cpp`) | GPU Bellman-Ford arbitrage demo, DSL, live feed experiments | experimental, `-DHFT_BUILD_EXPERIMENTAL=ON` |

## Build and test

```bash
cmake -S . -B build            # Release by default
cmake --build build -j
ctest --test-dir build         # ring buffer, order book (vs. a naive reference), timing
```

The experimental build (`-DHFT_BUILD_EXPERIMENTAL=ON`, needs Boost, OpenSSL and simdjson; CUDA is
optional) also builds `experimental_tests` (DSL, SPFA, stream parser, WAL). Without a CUDA compiler
the GPU sources and their tests are skipped, so they are not exercised by CI or by a plain build.

Options: `-DHFT_MARCH_NATIVE=OFF` (portable binary), `-DHFT_SANITIZER=thread|address,undefined`,
`-DHFT_BUILD_EXPERIMENTAL=ON` (needs Boost, OpenSSL, optionally CUDA).

## Benchmarks

Real numbers need x86-64 Linux, isolated cores and a fixed frequency; see
[docs/linux-setup.md](docs/linux-setup.md). Then:

```bash
scripts/sysinfo.sh                                   # read-only: lists what is misconfigured
scripts/run_benchmarks.sh --cores 2,3 --loopback-cores 4,2,5,3   # all cores must exist on the machine
```

Each run writes `results/<time>-<host>/` with the system description, git revision, raw
per-message latencies and JSON summaries.

### What is measured

- **`bench_core --mode logic`**: per-message latency of decode -> order book -> IOC order for a
  deterministic mix of passive adds (50 %), marketable adds (15 %) and cancels (35 %), reported
  per message type with p50/p90/p99/p99.9/p99.99/max. A second pass without per-message fences
  cross-checks the instrument.
- **`bench_core --mode ring`**: paced one-way latency between two pinned threads, and flat-out
  throughput for single-item vs. batch consumption.
- **`benchmark_parsers`**: per-call cost of `SbeParser::parse` called directly vs. through a base
  pointer on a random mix of two parser types (a branch-predictor stress, not a statement about
  virtual calls in general).
- **`benchmark_tcp_loopback`**: decode + book + order, and the time to hand a small order to the
  kernel (submit -> send CQE) over loopback.

### Methodology

- Timestamps are `lfence; rdtsc; lfence` ... `rdtscp; lfence`, converted with a tick rate
  calibrated against `steady_clock` at start-up (never an assumed GHz). The empty-bracket
  overhead is measured and printed; "net" columns subtract its median.
- Warm-up is replayed unmeasured, input is deterministic (seeded), and results are checked for
  agreement between the per-message and batch runs.
- On non-x86 hosts the code runs and is useful as a functional check only (coarse timer).

### Results

No Linux/x86-64 results are published yet. Fill the table from `results/*/` after a run and keep
the system description with it.

| Benchmark | p50 | p99 | p99.9 | p99.99 | max | Notes |
|---|---|---|---|---|---|---|
| decode -> book -> order, all messages (net) | | | | | | |
| passive add / aggressive add / cancel (net) | | | | | | |
| ring, paced one-way (raw) | | | | | | gap = 2 us |
| ring throughput, single vs. batch | | | | | | ns/item |
| loopback: decode+book+order | | | | | | |
| loopback: send submit -> CQE | | | | | | no RX path |

Machine: _CPU model, kernel, governor, isolcpus/nohz_full, git revision._

### Limitations

- Loopback is not a network. The kernel does the TCP transmit and the peer's receive softirq
  inline, and the receive path of the engine is outside the measured window, so the loopback
  figures are **not tick-to-trade** latencies.
- The mock feed is synthetic: prices random-walk around a mid and the book sees a stylised
  message mix. Real feeds have different queue depths, burstiness and cache behaviour.
- The benchmarks are closed-loop and single-instrument; they say nothing about throughput under
  bursts or about many books competing for cache.
- The order book is bounded by design: prices are integer ticks below `kLevels` (65,536 by
  default) and the order pool has a fixed size.

## History note

Earlier versions of this README quoted a "12 ns core logic" and a "2.33 us software T2T" figure.
Those came from a harness whose timestamps were not serialised, whose timed region contained no
order book, whose tick-to-microsecond conversion assumed 3 GHz, and whose "T2T" stopped at the
send completion. The figures were withdrawn; the harness above replaces it.
