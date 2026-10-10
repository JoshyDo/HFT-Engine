// =============================================================================
// hft_timing.hpp - Serialized cycle timestamps, calibration and latency statistics
// =============================================================================
//
// Why this exists: a timestamp pair around a few nanoseconds of work measures
// mostly the timestamp instructions themselves unless three things are handled:
//
//   1. SERIALIZATION. RDTSC is not ordered with respect to surrounding
//      instructions; the CPU may start the timed work before the first RDTSC
//      retires or finish the RDTSC pair before the work is done. We use the
//      Intel-recommended bracket:  start: LFENCE; RDTSC; LFENCE
//                                    stop:  RDTSCP;       LFENCE
//   2. CALIBRATION. TSC ticks are not "CPU cycles" (they run at a fixed
//      reference rate), so converting with a guessed GHz constant is wrong. The
//      tick rate is measured against steady_clock at startup.
//   3. OVERHEAD. The bracket itself costs ~15-30 ns. It is measured (empty
//      bracket) and reported next to every result so a reader can judge how much
//      of a number is the instrument.
//
// On AArch64 the generic counter (CNTVCT_EL0) is used. Its frequency is fixed
// and read from CNTFRQ_EL0 (24 MHz on Apple Silicon = 41.7 ns resolution), so
// sub-100 ns results on such machines are quantised; treat them as functional
// checks only. Real numbers must come from x86-64 Linux with an invariant TSC.
// =============================================================================
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <x86intrin.h>
#endif

namespace hft {

struct TscClock {
#if defined(__x86_64__) || defined(_M_X64)
    static constexpr const char* kSource = "x86 TSC (lfence;rdtsc;lfence ... rdtscp;lfence)";

    static inline std::uint64_t begin() noexcept {
        _mm_lfence();
        const std::uint64_t t = __rdtsc();
        _mm_lfence();
        return t;
    }
    static inline std::uint64_t end() noexcept {
        unsigned int aux;
        const std::uint64_t t = __rdtscp(&aux);
        _mm_lfence();
        return t;
    }
    // Invariant TSC (CPUID.80000007H:EDX[8]): ticks at a constant rate across
    // P/C-states and is synchronised across cores. Without it numbers are unreliable.
    static bool invariant() noexcept {
        unsigned int eax, ebx, ecx, edx;
        if (!__get_cpuid(0x80000007, &eax, &ebx, &ecx, &edx)) return false;
        return (edx & (1u << 8)) != 0;
    }
    static double ticks_per_ns() { return calibrate_(); }

#elif defined(__aarch64__) || defined(_M_ARM64)
    static constexpr const char* kSource = "AArch64 CNTVCT_EL0 (isb; mrs)";

    static inline std::uint64_t read_() noexcept {
        std::uint64_t v;
        __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v)::"memory");
        return v;
    }
    static inline std::uint64_t begin() noexcept { return read_(); }
    static inline std::uint64_t end() noexcept { return read_(); }
    static bool                 invariant() noexcept { return true; }  // architecturally fixed-rate
    static double               ticks_per_ns() {
        std::uint64_t f;
        __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
        return static_cast<double>(f) / 1e9;
    }

#else
    static constexpr const char* kSource = "steady_clock fallback (ns)";
    static inline std::uint64_t begin() noexcept {
        return static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }
    static inline std::uint64_t end() noexcept { return begin(); }
    static bool                 invariant() noexcept { return true; }
    static double               ticks_per_ns() { return 1.0; }
#endif

private:
#if defined(__x86_64__) || defined(_M_X64)
    // Measures TSC ticks per nanosecond against steady_clock. Takes the median
    // of several ~50 ms windows; the spread is printed by the benchmark so an
    // unstable clock shows up instead of silently skewing every number.
    static double calibrate_() {
        constexpr int kRounds = 5;
        double        r[kRounds];
        for (int i = 0; i < kRounds; ++i) {
            const auto          c0 = std::chrono::steady_clock::now();
            const std::uint64_t t0 = begin();
            while (std::chrono::steady_clock::now() - c0 < std::chrono::milliseconds(50)) {
            }
            const std::uint64_t t1 = end();
            const auto          c1 = std::chrono::steady_clock::now();
            r[i] = static_cast<double>(t1 - t0) /
                   static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(c1 - c0).count());
        }
        std::sort(r, r + kRounds);
        return r[kRounds / 2];
    }
#endif
};

// ---------------------------------------------------------------------------
// Effective timer granularity in ns. The counter frequency alone can lie: on
// Apple Silicon CNTFRQ_EL0 reports 1 GHz while the counter only advances every
// ~41.7 ns (24 MHz). On x86 the TSC steps every tick, so the nominal value is used.
// ---------------------------------------------------------------------------
inline double measure_granularity_ns(double ticks_per_ns) {
#if defined(__x86_64__) || defined(_M_X64)
    return 1.0 / ticks_per_ns;
#else
    std::uint64_t smallest = ~0ull;
    std::uint64_t prev     = TscClock::begin();
    for (int i = 0; i < 2'000'000; ++i) {
        const std::uint64_t cur = TscClock::begin();
        if (cur > prev && cur - prev < smallest) smallest = cur - prev;
        prev = cur;
    }
    return smallest == ~0ull ? 0.0 : static_cast<double>(smallest) / ticks_per_ns;
#endif
}

// ---------------------------------------------------------------------------
// Instrument overhead: cost of an EMPTY begin()/end() bracket, in ticks.
// ---------------------------------------------------------------------------
struct Overhead {
    std::uint64_t min_ticks    = 0;
    std::uint64_t median_ticks = 0;
};

inline Overhead measure_overhead(std::size_t samples = 100000) {
    std::vector<std::uint64_t> v(samples);
    for (std::size_t i = 0; i < 1000; ++i) {  // warm up the instruction stream
        const std::uint64_t a = TscClock::begin();
        const std::uint64_t b = TscClock::end();
        asm volatile("" ::"r"(a), "r"(b));
    }
    for (std::size_t i = 0; i < samples; ++i) {
        const std::uint64_t a = TscClock::begin();
        const std::uint64_t b = TscClock::end();
        v[i]                  = b - a;
    }
    std::sort(v.begin(), v.end());
    return {v.front(), v[v.size() / 2]};
}

// ---------------------------------------------------------------------------
// Percentile summary. Input is raw ticks; output is nanoseconds.
// "net" columns subtract the median empty-bracket overhead (clamped at 0).
// ---------------------------------------------------------------------------
struct Summary {
    std::size_t n = 0;
    double      min = 0, mean = 0, p50 = 0, p90 = 0, p99 = 0, p999 = 0, p9999 = 0, max = 0;
};

// Nearest-rank percentile on a SORTED vector.
inline std::uint64_t percentile_sorted(const std::vector<std::uint64_t>& v, double p) {
    if (v.empty()) return 0;
    std::size_t rank = static_cast<std::size_t>(p / 100.0 * static_cast<double>(v.size()));
    if (rank >= v.size()) rank = v.size() - 1;
    return v[rank];
}

// Sorts `ticks` in place.
inline Summary summarize(std::vector<std::uint64_t>& ticks, double ticks_per_ns, std::uint64_t subtract_ticks = 0) {
    Summary s;
    s.n = ticks.size();
    if (ticks.empty()) return s;
    for (auto& t : ticks) t = (t > subtract_ticks) ? t - subtract_ticks : 0;
    std::sort(ticks.begin(), ticks.end());
    long double sum = 0;
    for (auto t : ticks) sum += static_cast<long double>(t);
    const double k = 1.0 / ticks_per_ns;
    s.min          = static_cast<double>(ticks.front()) * k;
    s.mean         = static_cast<double>(sum / static_cast<long double>(ticks.size())) * k;
    s.p50          = static_cast<double>(percentile_sorted(ticks, 50.0)) * k;
    s.p90          = static_cast<double>(percentile_sorted(ticks, 90.0)) * k;
    s.p99          = static_cast<double>(percentile_sorted(ticks, 99.0)) * k;
    s.p999         = static_cast<double>(percentile_sorted(ticks, 99.9)) * k;
    s.p9999        = static_cast<double>(percentile_sorted(ticks, 99.99)) * k;
    s.max          = static_cast<double>(ticks.back()) * k;
    return s;
}

inline void print_summary_header() {
    std::printf("%-34s %9s %8s %8s %8s %8s %9s %10s %10s\n",
                "(ns)", "n", "min", "p50", "p90", "p99", "p99.9", "p99.99", "max");
}

inline void print_summary(const char* label, const Summary& s) {
    std::printf("%-34s %9zu %8.1f %8.1f %8.1f %8.1f %9.1f %10.1f %10.1f\n",
                label, s.n, s.min, s.p50, s.p90, s.p99, s.p999, s.p9999, s.max);
}

// Log2 histogram of nanosecond values (bucket i = [2^i, 2^(i+1)) ns, bucket 0 = <2 ns).
inline void print_histogram(const std::vector<std::uint64_t>& sorted_ticks, double ticks_per_ns) {
    constexpr int            kBuckets = 24;
    std::vector<std::size_t> h(kBuckets, 0);
    for (auto t : sorted_ticks) {
        double ns = static_cast<double>(t) / ticks_per_ns;
        int    b  = 0;
        while (ns >= 2.0 && b + 1 < kBuckets) {
            ns /= 2.0;
            ++b;
        }
        ++h[b];
    }
    const std::size_t peak = *std::max_element(h.begin(), h.end());
    for (int b = 0; b < kBuckets; ++b) {
        if (h[b] == 0) continue;
        const int bar = peak ? static_cast<int>(50.0 * static_cast<double>(h[b]) / static_cast<double>(peak)) : 0;
        std::printf("  [%7llu, %7llu) ns %10zu %s\n",
                    static_cast<unsigned long long>(b == 0 ? 0 : (1ull << b)),
                    static_cast<unsigned long long>(1ull << (b + 1)),
                    h[b],
                    std::string(static_cast<std::size_t>(bar), '#').c_str());
    }
}

}  // namespace hft
