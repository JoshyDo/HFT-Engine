#!/usr/bin/env bash
# Builds the benchmarks and runs them with a recorded environment, writing everything
# to results/<timestamp>-<host>/ so a run can be reviewed and reproduced.
#
#   scripts/run_benchmarks.sh --cores 4,2          # consumer/main core 4, producer core 2
#   scripts/run_benchmarks.sh --reps 5 --skip-loopback
#
# Options:
#   --cores C,P         core for the logic/consumer thread and for the ring producer
#                       (default: first two isolated CPUs if any, else 4,2 with a warning)
#   --loopback-cores E,X,ES,XS   engine, exchange, engine-SQ and exchange-SQ cores for the
#                       TCP loopback benchmark (default: 4,2,5,3)
#   --reps N            repetitions of the in-process benchmarks (default 5)
#   --msgs N            measured messages for the logic benchmark (default 1000000)
#   --skip-loopback     do not run the io_uring TCP benchmark (needs Linux, liburing, root/>=5.11)
#   --no-build          reuse build-bench/
#   --out DIR           output root (default results)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CORES=""; LB_CORES="4,2,5,3"; REPS=5; MSGS=1000000; SKIP_LB=0; BUILD=1; OUT="$ROOT/results"

while [ $# -gt 0 ]; do
    case "$1" in
        --cores) CORES="$2"; shift 2 ;;
        --loopback-cores) LB_CORES="$2"; shift 2 ;;
        --reps) REPS="$2"; shift 2 ;;
        --msgs) MSGS="$2"; shift 2 ;;
        --skip-loopback) SKIP_LB=1; shift ;;
        --no-build) BUILD=0; shift ;;
        --out) OUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

# --- cores -------------------------------------------------------------------
expand_list() {  # "2-4,8" -> "2 3 4 8"
    local out=() part
    IFS=',' read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        if [[ "$part" == *-* ]]; then out+=($(seq "${part%-*}" "${part#*-}")); else out+=("$part"); fi
    done
    echo "${out[@]}"
}
if [ -z "$CORES" ]; then
    iso="$(cat /sys/devices/system/cpu/isolated 2>/dev/null || true)"
    if [ -n "$iso" ]; then
        read -ra ic <<< "$(expand_list "$iso")"
        CORES="${ic[0]},${ic[1]:-${ic[0]}}"
        echo "using isolated cores $CORES"
    else
        CORES="4,2"
        echo "WARNING: no isolated CPUs found, defaulting to cores $CORES (expect noise)" >&2
    fi
fi
CONSUMER="${CORES%,*}"; PRODUCER="${CORES#*,}"

# --- build ---------------------------------------------------------------------
if [ "$BUILD" -eq 1 ]; then
    cmake -S "$ROOT" -B "$ROOT/build-bench" -DCMAKE_BUILD_TYPE=Release -DHFT_MARCH_NATIVE=ON -DHFT_BUILD_TESTS=OFF >/dev/null
    # "all" builds bench_core and, where supported (Linux + liburing + Boost), benchmark_tcp_loopback.
    cmake --build "$ROOT/build-bench" -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)" | tail -3
fi
BIN="$ROOT/build-bench"

# --- output dir ----------------------------------------------------------------
RUN="$OUT/$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s)"
mkdir -p "$RUN"
echo "results -> $RUN"
{
    echo "git: $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo n/a)$(git -C "$ROOT" diff --quiet 2>/dev/null || echo ' (dirty)')"
    echo "cores: consumer=$CONSUMER producer=$PRODUCER loopback=$LB_CORES"
    echo "reps: $REPS msgs: $MSGS"
} > "$RUN/run.txt"
"$ROOT/scripts/sysinfo.sh" | tee "$RUN/sysinfo.txt" | grep -E "^WARN|== summary|warning" || true

# --- in-process benchmarks -------------------------------------------------------
for i in $(seq 1 "$REPS"); do
    echo "--- bench_core rep $i/$REPS ---"
    "$BIN/bench_core" --mode all --core "$CONSUMER" --prod-core "$PRODUCER" --msgs "$MSGS" \
        --seed "$i" --json "$RUN/bench_core_$i.json" --csv "$RUN/logic_latency_$i.csv" | tee "$RUN/bench_core_$i.txt" | grep -E "all messages  |cross-check|push -> pop|single-item|batch pop"
done

# --- TCP loopback ----------------------------------------------------------------
if [ "$SKIP_LB" -eq 0 ]; then
    if [ -x "$BIN/benchmark_tcp_loopback" ]; then
        IFS=',' read -r E X ES XS <<< "$LB_CORES"
        echo "--- benchmark_tcp_loopback (SQPOLL: needs root or kernel >= 5.11) ---"
        "$BIN/benchmark_tcp_loopback" --engine-core "$E" --exchange-core "$X" --engine-sq-core "$ES" --exchange-sq-core "$XS" \
            --csv "$RUN/loopback.csv" | tee "$RUN/loopback.txt" | tail -8
    else
        echo "benchmark_tcp_loopback not built (needs Linux, liburing-dev, Boost headers); skipped" | tee "$RUN/loopback.txt"
    fi
fi

echo
echo "done. Review $RUN/sysinfo.txt warnings before quoting any number."
