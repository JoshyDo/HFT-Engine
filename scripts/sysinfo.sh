#!/usr/bin/env bash
# Read-only inspection of the machine state that determines benchmark quality.
# Prints facts and WARN lines; changes nothing. Usage: scripts/sysinfo.sh
set -u

warns=0
warn() { echo "WARN: $*"; warns=$((warns + 1)); }
read_file() { [ -r "$1" ] && cat "$1" 2>/dev/null || echo "n/a"; }

echo "== host =="
echo "date (UTC)    : $(date -u +%FT%TZ)"
echo "kernel        : $(uname -srvm)"
if [ -r /etc/os-release ]; then echo "distro        : $(. /etc/os-release && echo "$PRETTY_NAME")"; fi
if [ "$(uname -s)" != "Linux" ]; then
    warn "not Linux: results from this machine are not representative (no isolcpus/SQPOLL/invariant-TSC checks possible)"
    exit 0
fi

echo
echo "== cpu =="
if command -v lscpu >/dev/null; then
    lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|L1d|L2|L3|MHz" | sed 's/^/  /'
fi
smt=$(read_file /sys/devices/system/cpu/smt/active)
echo "SMT active    : $smt"
[ "$smt" = "1" ] && warn "SMT is on: a busy sibling thread on the same core adds jitter. Disable SMT or keep siblings idle."

flags=$(grep -m1 '^flags' /proc/cpuinfo || true)
for f in constant_tsc nonstop_tsc tsc_reliable; do
    if echo "$flags" | grep -qw "$f"; then echo "cpu flag      : $f"; else echo "cpu flag      : (missing) $f"; fi
done
echo "$flags" | grep -qw constant_tsc || warn "no constant_tsc: TSC-based timing is unreliable on this CPU"
echo "$flags" | grep -qw nonstop_tsc  || warn "no nonstop_tsc: TSC may stop in deep C-states"

echo
echo "== frequency =="
govs=$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')
echo "governors     : ${govs:-n/a}"
echo "$govs" | grep -q "performance" || warn "governor is not 'performance' (cpupower frequency-set -g performance)"
echo "intel no_turbo: $(read_file /sys/devices/system/cpu/intel_pstate/no_turbo)   (1 = turbo off)"
echo "cpufreq boost : $(read_file /sys/devices/system/cpu/cpufreq/boost)   (0 = boost off)"
[ "$(read_file /sys/devices/system/cpu/intel_pstate/no_turbo)" = "0" ] && warn "turbo is on: frequency varies with load and temperature"

echo
echo "== isolation =="
echo "cmdline       : $(cat /proc/cmdline)"
iso=$(read_file /sys/devices/system/cpu/isolated)
echo "isolated cpus : ${iso:-none}"
echo "nohz_full     : $(read_file /sys/devices/system/cpu/nohz_full)"
[ -z "$iso" ] || [ "$iso" = "n/a" ] && warn "no isolated CPUs (isolcpus=...): pinned threads still share cores with kernel and other tasks"
grep -q rcu_nocbs /proc/cmdline || warn "rcu_nocbs not set: RCU callbacks can run on benchmark cores"
echo "irqbalance    : $(systemctl is-active irqbalance 2>/dev/null || echo n/a)"
[ "$(systemctl is-active irqbalance 2>/dev/null)" = "active" ] && warn "irqbalance is running: it moves IRQs onto benchmark cores"

echo
echo "== time & memory =="
echo "clocksource   : $(read_file /sys/devices/system/clocksource/clocksource0/current_clocksource)"
[ "$(read_file /sys/devices/system/clocksource/clocksource0/current_clocksource)" != "tsc" ] && warn "clocksource is not tsc"
echo "THP           : $(read_file /sys/kernel/mm/transparent_hugepage/enabled)"
echo "memlock ulimit: $(ulimit -l)"
echo "perf paranoid : $(read_file /proc/sys/kernel/perf_event_paranoid)"
echo "rt throttling : $(read_file /proc/sys/kernel/sched_rt_runtime_us) us"

echo
echo "== toolchain =="
for c in g++ clang++ cmake; do
    command -v "$c" >/dev/null && echo "$c: $("$c" --version | head -1)"
done
pkg-config --modversion liburing 2>/dev/null | sed 's/^/liburing: /' || true

echo
echo "== summary =="
if [ "$warns" -eq 0 ]; then echo "no warnings"; else echo "$warns warning(s): results are only comparable with other runs on the same configuration"; fi
