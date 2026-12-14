# Preparing a Linux machine for the benchmarks

The numbers this repository can produce are only meaningful on a quiet, fixed-frequency
x86-64 Linux machine. Everything below changes system settings; read each line before
running it, prefer a dedicated box, and do not do this on a shared or production host.
`scripts/sysinfo.sh` is read-only and tells you which of these are still missing.

## 1. Hardware / firmware

- x86-64 CPU with **invariant TSC** (`constant_tsc nonstop_tsc` in `/proc/cpuinfo`).
- Disable SMT in firmware (or keep every sibling of a benchmark core idle).
- Disable deep C-states and set a fixed frequency if the firmware allows it.
- Bare metal is preferred. In a VM the TSC and scheduling are not under your control.

## 2. Kernel command line (needs a reboot)

Example for an 8-thread machine, benchmark cores 2-5, housekeeping on 0-1. Adjust the ranges:

```
isolcpus=domain,managed_irq,2-5 nohz_full=2-5 rcu_nocbs=2-5 irqaffinity=0-1 tsc=reliable
```

- `isolcpus` keeps the scheduler from placing other tasks on those cores.
- `nohz_full` stops the periodic timer tick on them while a single task runs.
- `rcu_nocbs` moves RCU callbacks elsewhere.
- `irqaffinity` keeps device interrupts off the benchmark cores.

Verify after boot: `cat /sys/devices/system/cpu/isolated /sys/devices/system/cpu/nohz_full`.

## 3. Runtime settings (reset on reboot)

```bash
sudo cpupower frequency-set -g performance                       # fixed governor
echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo   # Intel: no turbo (AMD: cpufreq/boost = 0)
sudo systemctl stop irqbalance                                    # stop IRQs migrating onto your cores
echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
```

Move existing IRQs to the housekeeping cores (best effort, some IRQs refuse):

```bash
for f in /proc/irq/*/smp_affinity_list; do echo 0-1 | sudo tee "$f" >/dev/null 2>&1 || true; done
```

For the loopback benchmark the network soft-IRQ (`ksoftirqd`) for `lo` also runs on a CPU
of its own; give it a core that is not used by the engine, the exchange or the SQ threads.

## 4. io_uring SQPOLL

The TCP loopback benchmark uses `IORING_SETUP_SQPOLL`. That needs root, or Linux >= 5.11
for unprivileged SQPOLL, and a sufficient `ulimit -l` (memlock). If `io_uring_queue_init_params`
fails with EPERM/ENOMEM, run with `sudo` or raise the limit. EINVAL usually means one of the
`--engine-sq-core` / `--exchange-sq-core` CPUs does not exist on this machine (the default cores 4,2,5,3
assume at least 6 CPUs; pass `--loopback-cores` for a smaller box).

## 5. Run

```bash
sudo apt install build-essential cmake libboost-dev liburing-dev   # Debian/Ubuntu
scripts/sysinfo.sh                                                 # review every WARN line
scripts/run_benchmarks.sh --cores 2,3 --loopback-cores 4,2,5,3
```

Output goes to `results/<utc-time>-<host>/`: `sysinfo.txt`, `run.txt` (git revision, cores),
`bench_core_N.{txt,json}`, per-message latency CSVs, and `loopback.txt` / `loopback.csv`.

## 6. Interpreting the output

- **Timer overhead** is the cost of the serialised timestamp pair itself (typically 15-30 ns on
  x86). The "net" columns subtract its median. Messages that cost less than ~2x the overhead
  are not resolved by per-message timing; use the batch cross-check line instead.
- **Cross-check line** (no per-message fences) should be in the same ballpark as the per-message
  mean. Per-message timing serialises the pipeline, so it reads somewhat higher by design.
- **Tail percentiles** (p99.9, p99.99, max) are the interesting part. Isolated cores and no
  background work should make max within a few tens of microseconds; if not, look at
  `sysinfo.txt` warnings and at `perf stat -e context-switches,cpu-migrations` for the run.
- Compare runs only with identical configuration. Quote the CPU model, kernel, governor,
  isolation settings and git revision next to any number.
