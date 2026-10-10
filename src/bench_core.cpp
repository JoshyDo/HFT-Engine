// =============================================================================
// bench_core.cpp - Reproducible micro-benchmarks of the core hot path
// =============================================================================
//
//   --mode logic : decode (mock SBE frame) -> limit order book -> build IOC order,
//                  one message at a time, per-message latency with percentiles up
//                  to p99.99, split by message type, plus an untimed-per-message
//                  batch run as a cross-check of the instrument.
//   --mode ring  : SPSC ring buffer between two pinned threads: paced one-way
//                  latency, and flat-out throughput (single-item vs batch API).
//   --mode all   : both (default).
//
// What this does NOT measure: network, kernel, NIC, TLS, GPU. It is the in-process
// cost of parse -> book -> order and of the queue between threads, nothing more.
// Real numbers require x86-64 Linux with an invariant TSC, isolated cores and a
// fixed CPU frequency (see docs/linux-setup.md and scripts/run_benchmarks.sh).
// =============================================================================
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "hft_timing.hpp"
#include "order_book.hpp"
#include "sbe_parser.hpp"
#include "spsc_ringbuffer.hpp"
#include "thread_pinning.hpp"

namespace {

// ----------------------------------------------------------------------------
// Options
// ----------------------------------------------------------------------------
struct Options {
    std::string   mode      = "all";
    std::size_t   msgs      = 1'000'000;  // measured messages
    std::size_t   warmup    = 200'000;    // unmeasured messages replayed first
    std::size_t   ring_msgs = 2'000'000;  // paced ring latency samples
    std::uint64_t gap_ns    = 2000;       // pacing between pushes in the ring latency test
    std::size_t   tput_msgs = 50'000'000;
    std::uint64_t seed      = 12345;
    int           core      = -1;  // main/consumer thread
    int           prod_core = -1;  // ring producer
    std::string   csv, json;
};

[[noreturn]] void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s [--mode logic|ring|all] [--msgs N] [--warmup N] [--seed N]\n"
                 "          [--core N] [--prod-core N] [--gap-ns N] [--ring-msgs N] [--tput-msgs N]\n"
                 "          [--csv FILE] [--json FILE]\n",
                 argv0);
    std::exit(2);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) usage(argv[0]);
            return argv[++i];
        };
        if (a == "--mode") o.mode = next();
        else if (a == "--msgs") o.msgs = std::strtoull(next(), nullptr, 10);
        else if (a == "--warmup") o.warmup = std::strtoull(next(), nullptr, 10);
        else if (a == "--ring-msgs") o.ring_msgs = std::strtoull(next(), nullptr, 10);
        else if (a == "--tput-msgs") o.tput_msgs = std::strtoull(next(), nullptr, 10);
        else if (a == "--gap-ns") o.gap_ns = std::strtoull(next(), nullptr, 10);
        else if (a == "--seed") o.seed = std::strtoull(next(), nullptr, 10);
        else if (a == "--core") o.core = std::atoi(next());
        else if (a == "--prod-core") o.prod_core = std::atoi(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--json") o.json = next();
        else usage(argv[0]);
    }
    if (o.mode != "all" && o.mode != "logic" && o.mode != "ring") usage(argv[0]);
    return o;
}

// ----------------------------------------------------------------------------
// Mock SBE order-event frame (32 bytes): 8 B SBE header + 24 B body.
// ----------------------------------------------------------------------------
#pragma pack(push, 1)
struct Frame {
    phase7::SbeMessageHeader hdr;  // blockLength, templateId, schemaId, version
    std::uint64_t            order_id;
    std::uint32_t            price;
    std::uint32_t            qty;
    std::uint8_t             side;  // 0 = buy, 1 = sell
    std::uint8_t             pad[7];
};
#pragma pack(pop)
static_assert(sizeof(Frame) == 32, "Frame must be 32 bytes");

constexpr std::uint16_t kTemplateAdd    = 1;
constexpr std::uint16_t kTemplateCancel = 2;
constexpr std::uint16_t kSchema         = 1;

enum Kind : std::uint8_t { kPassiveAdd = 0, kAggressiveAdd = 1, kCancel = 2, kKinds = 3 };
const char* kKindName[kKinds] = {"passive add (rests)", "aggressive add (crosses)", "cancel"};

// Deterministic workload. Prices random-walk around a mid; ~50% passive adds near
// the touch, ~15% marketable adds, ~35% cancels of recently added ids (some of which
// have already been filled, i.e. late cancels, as on a real feed).
struct Workload {
    std::vector<Frame>        frames;
    std::vector<std::uint8_t> kinds;  // generator label, NOT read by the pipeline under test
};

Workload generate(std::size_t n, std::uint64_t seed) {
    Workload w;
    w.frames.resize(n);
    w.kinds.resize(n);
    std::uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    auto rnd = [&s]() {  // xorshift64*
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    };
    std::uint32_t              mid     = 30000;
    std::uint64_t              next_id = 1;
    constexpr std::size_t      kWindow = 8192;
    std::vector<std::uint64_t> recent(kWindow, 0);
    std::size_t                recent_n = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t r = rnd();
        if ((r & 7) == 0 && mid < 60000) ++mid;
        else if ((r & 7) == 1 && mid > 1000) --mid;
        const unsigned roll = static_cast<unsigned>((r >> 8) % 100);
        const bool     buy  = (r >> 20) & 1;
        const std::uint32_t off = 1 + static_cast<std::uint32_t>((r >> 24) % 32);
        Frame f{};
        f.hdr = {sizeof(Frame) - sizeof(phase7::SbeMessageHeader), kTemplateAdd, kSchema, 1};
        f.side = buy ? 0 : 1;
        f.qty  = 1 + static_cast<std::uint32_t>((r >> 40) % 100);
        if (roll < 50) {
            f.order_id = next_id++;
            f.price    = buy ? mid - off : mid + off;
            w.kinds[i] = kPassiveAdd;
            recent[recent_n++ % kWindow] = f.order_id;
        } else if (roll < 65) {
            f.order_id = next_id++;
            f.price    = buy ? mid + 8 : mid - 8;  // well through the touch
            w.kinds[i] = kAggressiveAdd;
            recent[recent_n++ % kWindow] = f.order_id;
        } else {
            f.hdr.templateId = kTemplateCancel;
            const std::size_t have = recent_n < kWindow ? recent_n : kWindow;
            f.order_id = have ? recent[(r >> 16) % have] : 1;
            f.price    = 0;
            w.kinds[i] = kCancel;
        }
        w.frames[i] = f;
    }
    return w;
}

// ----------------------------------------------------------------------------
// Pipeline under test: decode -> book -> order
// ----------------------------------------------------------------------------
struct CountingListener {
    std::uint64_t trades = 0, volume = 0;
    void on_trade(const hft::Execution& e) noexcept { ++trades; volume += e.qty; }
};
using Book = hft::OrderBook<CountingListener, (1u << 16)>;

struct OutOrder {  // IOC order handed to the (not modelled) gateway
    char          symbol[8];
    std::uint32_t price;
    std::uint32_t qty;
    std::uint8_t  side;
    std::uint8_t  tif;
};

inline void escape(const void* p) { asm volatile("" : : "g"(p) : "memory"); }  // keep the result alive

struct Counters {
    std::uint64_t orders_out = 0, bad_frames = 0, rejected = 0;
};

inline void process(const Frame* wire, Book& book, OutOrder& out, Counters& c) {
    Frame f;
    std::memcpy(&f, wire, sizeof(Frame));  // zero-copy view would be the same load; memcpy avoids aliasing UB
    if (f.hdr.schemaId != kSchema) [[unlikely]] { ++c.bad_frames; return; }

    if (f.hdr.templateId == kTemplateAdd) {
        const hft::Side side = f.side ? hft::Side::SELL : hft::Side::BUY;
        const auto      res  = book.add_order(f.order_id, side, f.price, f.qty);
        if (res == hft::AddResult::Rejected) [[unlikely]] { ++c.rejected; return; }
        // Stand-in for a strategy: an IOC order at the opposite touch, same size.
        std::memcpy(out.symbol, "SYM0001", 8);
        out.side  = f.side ? 0 : 1;
        out.price = f.side ? book.get_best_bid() : book.get_best_ask();
        out.qty   = f.qty;
        out.tif   = 3;  // IOC
        ++c.orders_out;
        escape(&out);
    } else if (f.hdr.templateId == kTemplateCancel) {
        if (!book.cancel_order(f.order_id)) ++c.rejected;  // late cancel of an already-filled order
    } else {
        ++c.bad_frames;
    }
}

struct LogicResult {
    std::vector<std::uint64_t> ticks;  // per measured message
    std::uint64_t              batch_ticks = 0;
    std::size_t                batch_msgs  = 0;
    Counters                   counters;
    std::uint64_t              trades = 0, volume = 0;
    std::size_t                live_end = 0;
};

// per_message = true : bracket every message with serialized timestamps.
// per_message = false: bracket the whole measured region once (no per-message fences).
LogicResult run_logic(const Workload& w, std::size_t warmup, bool per_message, std::size_t pool) {
    LogicResult r;
    Book        book(static_cast<std::uint32_t>(pool));
    OutOrder    out{};
    Counters    c;
    const std::size_t n = w.frames.size();

    for (std::size_t i = 0; i < warmup && i < n; ++i) process(&w.frames[i], book, out, c);

    if (per_message) {
        r.ticks.resize(n - warmup);
        for (std::size_t i = warmup; i < n; ++i) {
            const std::uint64_t t0 = hft::TscClock::begin();
            process(&w.frames[i], book, out, c);
            const std::uint64_t t1 = hft::TscClock::end();
            r.ticks[i - warmup]    = t1 - t0;
        }
    } else {
        const std::uint64_t t0 = hft::TscClock::begin();
        for (std::size_t i = warmup; i < n; ++i) process(&w.frames[i], book, out, c);
        const std::uint64_t t1 = hft::TscClock::end();
        r.batch_ticks = t1 - t0;
        r.batch_msgs  = n - warmup;
    }
    r.counters = c;
    r.trades   = book.listener().trades;
    r.volume   = book.listener().volume;
    r.live_end = book.order_count();
    return r;
}

// ----------------------------------------------------------------------------
// Ring benchmarks
// ----------------------------------------------------------------------------
struct Stamp {
    std::uint64_t tsc;
    std::uint64_t seq;
};
using Ring = SPSCRingbuffer<Stamp, (1u << 16)>;

inline void cpu_relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

std::vector<std::uint64_t> ring_latency(const Options& o, double tpn) {
    Ring*                      ring = new Ring();
    std::vector<std::uint64_t> lat(o.ring_msgs);
    const std::uint64_t        gap = static_cast<std::uint64_t>(static_cast<double>(o.gap_ns) * tpn);
    std::atomic<bool>          go{false};

    std::thread producer([&] {
        if (o.prod_core >= 0) phase7::pin_current_thread_to_core(o.prod_core);
        while (!go.load(std::memory_order_acquire)) cpu_relax();
        std::uint64_t next = hft::TscClock::begin();
        for (std::uint64_t i = 0; i < o.ring_msgs; ++i) {
            next += gap;
            while (hft::TscClock::begin() < next) cpu_relax();  // pace on the TSC itself
            const Stamp s{hft::TscClock::begin(), i};
            while (!ring->try_push(s)) cpu_relax();
        }
    });

    if (o.core >= 0) phase7::pin_current_thread_to_core(o.core);
    go.store(true, std::memory_order_release);
    Stamp s;
    for (std::size_t got = 0; got < o.ring_msgs;) {
        if (ring->try_pop(s)) {
            const std::uint64_t t = hft::TscClock::end();
            lat[got++]            = (t > s.tsc) ? t - s.tsc : 0;  // cross-core TSC skew can only make this look smaller
        } else {
            cpu_relax();
        }
    }
    producer.join();
    delete ring;
    return lat;
}

// Returns ns per item. batch = use consumer_available()/peek_at()/pop_consumer_acked_n().
double ring_throughput(const Options& o, bool batch) {
    Ring* ring = new Ring();
    std::atomic<bool> go{false};
    std::thread producer([&] {
        if (o.prod_core >= 0) phase7::pin_current_thread_to_core(o.prod_core);
        while (!go.load(std::memory_order_acquire)) cpu_relax();
        for (std::uint64_t i = 0; i < o.tput_msgs; ++i) {
            const Stamp s{0, i};
            while (!ring->try_push(s)) cpu_relax();
        }
    });
    if (o.core >= 0) phase7::pin_current_thread_to_core(o.core);

    std::uint64_t sum = 0, got = 0;
    const auto    t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    while (got < o.tput_msgs) {
        if (batch) {
            const std::size_t n = ring->consumer_available();
            if (n == 0) { cpu_relax(); continue; }
            for (std::size_t i = 0; i < n; ++i) sum += ring->peek_at(i)->seq;
            ring->pop_consumer_acked_n(n);
            got += n;
        } else {
            Stamp s;
            if (ring->try_pop(s)) { sum += s.seq; ++got; } else { cpu_relax(); }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    producer.join();
    delete ring;
    // Checksum doubles as an ordering/loss check: sum of 0..N-1.
    const std::uint64_t expect = o.tput_msgs * (o.tput_msgs - 1) / 2;
    if (sum != expect) std::fprintf(stderr, "ERROR: ring checksum mismatch (lost/duplicated items)\n");
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) /
           static_cast<double>(o.tput_msgs);
}

// ----------------------------------------------------------------------------
// JSON helper (flat, hand-written to stay dependency-free)
// ----------------------------------------------------------------------------
void json_summary(std::FILE* f, const char* key, const hft::Summary& s, bool last = false) {
    std::fprintf(f,
                 "    \"%s\": {\"n\": %zu, \"min\": %.2f, \"mean\": %.2f, \"p50\": %.2f, \"p90\": %.2f, \"p99\": %.2f, "
                 "\"p99_9\": %.2f, \"p99_99\": %.2f, \"max\": %.2f}%s\n",
                 key, s.n, s.min, s.mean, s.p50, s.p90, s.p99, s.p999, s.p9999, s.max, last ? "" : ",");
}

}  // namespace

int main(int argc, char** argv) {
    const Options o = parse_args(argc, argv);

    const double tpn = hft::TscClock::ticks_per_ns();
    const auto   ovh = hft::measure_overhead();

    std::printf("=== bench_core ===\n");
    std::printf("clock source     : %s\n", hft::TscClock::kSource);
    std::printf("tick rate        : %.6f ticks/ns (%.3f MHz)%s\n", tpn, tpn * 1000.0,
                hft::TscClock::invariant() ? "" : "   WARNING: TSC is NOT invariant, results unreliable");
    const double gran_ns = hft::measure_granularity_ns(tpn);
    std::printf("granularity      : %.2f ns (smallest observed counter step)%s\n", gran_ns,
                gran_ns > 10.0 ? "   WARNING: coarse timer, per-message results are quantised" : "");
    std::printf("timer overhead   : min %.1f ns, median %.1f ns (empty begin/end bracket; 'net' columns subtract the median)\n",
                static_cast<double>(ovh.min_ticks) / tpn, static_cast<double>(ovh.median_ticks) / tpn);
    std::printf("pinning          : consumer/main core %d, producer core %d (-1 = unpinned%s)\n", o.core, o.prod_core,
                (o.core < 0) ? ", expect scheduler noise" : "");
#if defined(__x86_64__)
    if (hft::TscClock::ticks_per_ns() < 0.5) std::printf("note             : unusually low TSC rate\n");
#else
    std::printf("NOTE             : non-x86 host. Timer is coarse; use only as a functional check, not for results.\n");
#endif

    std::FILE* jf = o.json.empty() ? nullptr : std::fopen(o.json.c_str(), "w");
    if (jf) {
        std::fprintf(jf, "{\n  \"clock\": \"%s\",\n  \"ticks_per_ns\": %.6f,\n  \"timer_overhead_ns_median\": %.2f,\n",
                     hft::TscClock::kSource, tpn, static_cast<double>(ovh.median_ticks) / tpn);
    }
    bool jf_has_prev = false;

    if (o.mode == "logic" || o.mode == "all") {
        if (o.core >= 0) phase7::pin_current_thread_to_core(o.core);
        const std::size_t total = o.warmup + o.msgs;
        const std::size_t pool  = total / 2 + 4096;
        std::printf("\n--- logic: decode -> order book -> IOC order ---\n");
        std::printf("messages         : %zu measured after %zu warmup, seed %llu, pool %zu orders\n", o.msgs, o.warmup,
                    static_cast<unsigned long long>(o.seed), pool);
        const Workload w = generate(total, o.seed);

        LogicResult pm    = run_logic(w, o.warmup, true, pool);   // per-message timing
        LogicResult batch = run_logic(w, o.warmup, false, pool);  // one bracket around everything

        // Same deterministic input must give identical results in both runs.
        const bool same = pm.trades == batch.trades && pm.volume == batch.volume && pm.live_end == batch.live_end;
        std::printf("result check     : trades=%llu volume=%llu live_orders_end=%zu orders_out=%llu late/rejected=%llu bad=%llu  [%s]\n",
                    static_cast<unsigned long long>(pm.trades), static_cast<unsigned long long>(pm.volume), pm.live_end,
                    static_cast<unsigned long long>(pm.counters.orders_out),
                    static_cast<unsigned long long>(pm.counters.rejected),
                    static_cast<unsigned long long>(pm.counters.bad_frames), same ? "runs agree" : "RUNS DIFFER");

        if (!o.csv.empty()) {
            if (std::FILE* cf = std::fopen(o.csv.c_str(), "w")) {
                std::fprintf(cf, "kind,ticks\n");
                for (std::size_t i = 0; i < pm.ticks.size(); ++i)
                    std::fprintf(cf, "%u,%llu\n", w.kinds[o.warmup + i], static_cast<unsigned long long>(pm.ticks[i]));
                std::fclose(cf);
            }
        }

        // Per-kind and overall summaries (raw and net of timer overhead).
        std::vector<std::uint64_t> by_kind[kKinds];
        for (std::size_t i = 0; i < pm.ticks.size(); ++i) by_kind[w.kinds[o.warmup + i]].push_back(pm.ticks[i]);
        std::vector<std::uint64_t> all = pm.ticks;
        std::vector<std::uint64_t> all_raw_sorted = pm.ticks;
        std::sort(all_raw_sorted.begin(), all_raw_sorted.end());

        std::printf("\nper-message latency, net of timer overhead:\n");
        hft::print_summary_header();
        const hft::Summary s_all = hft::summarize(all, tpn, ovh.median_ticks);
        hft::print_summary("all messages", s_all);
        hft::Summary s_kind[kKinds];
        for (int k = 0; k < kKinds; ++k) {
            s_kind[k] = hft::summarize(by_kind[k], tpn, ovh.median_ticks);
            hft::print_summary(kKindName[k], s_kind[k]);
        }
        std::vector<std::uint64_t> raw = pm.ticks;
        const hft::Summary s_raw = hft::summarize(raw, tpn, 0);
        std::printf("\nsame samples, RAW (not net):\n");
        hft::print_summary_header();
        hft::print_summary("all messages (raw)", s_raw);

        const double batch_ns = static_cast<double>(batch.batch_ticks) / tpn / static_cast<double>(batch.batch_msgs);
        std::printf("\ncross-check, no per-message fences: %.1f ns/message mean over %zu messages (%.2f Mmsg/s)\n", batch_ns,
                    batch.batch_msgs, 1000.0 / batch_ns);
        std::printf("per-message mean (net): %.1f ns. Serialised per-message timing drains the pipeline, so it is expected to\n"
                    "sit somewhat above the batch mean; a gap of several x means the instrument (or timer granularity) dominates.\n",
                    s_all.mean);

        std::printf("\nhistogram of per-message latency (raw), log2 buckets:\n");
        hft::print_histogram(all_raw_sorted, tpn);

        if (jf) {
            std::fprintf(jf, "  \"logic\": {\n");
            json_summary(jf, "all_net_ns", s_all);
            for (int k = 0; k < kKinds; ++k) {
                const char* key = k == 0 ? "passive_add_net_ns" : k == 1 ? "aggressive_add_net_ns" : "cancel_net_ns";
                json_summary(jf, key, s_kind[k]);
            }
            json_summary(jf, "all_raw_ns", s_raw);
            std::fprintf(jf, "    \"batch_mean_ns_per_msg\": %.2f,\n    \"runs_agree\": %s\n  }", batch_ns, same ? "true" : "false");
            jf_has_prev = true;
        }
    }

    if (o.mode == "ring" || o.mode == "all") {
        std::printf("\n--- ring: SPSC queue between two threads ---\n");
        if (o.core < 0 || o.prod_core < 0)
            std::printf("WARNING: threads not pinned (--core / --prod-core); cross-core numbers are not meaningful unpinned.\n");

        std::vector<std::uint64_t> lat = ring_latency(o, tpn);
        const std::size_t          skip = lat.size() / 10;  // drop the first 10% (cold start)
        std::vector<std::uint64_t> steady(lat.begin() + static_cast<std::ptrdiff_t>(skip), lat.end());
        const hft::Summary s_lat = hft::summarize(steady, tpn, 0);
        std::printf("paced one-way latency (producer stamp -> consumer pop), gap %llu ns, %zu samples:\n",
                    static_cast<unsigned long long>(o.gap_ns), s_lat.n);
        hft::print_summary_header();
        hft::print_summary("push -> pop (raw)", s_lat);

        const double single = ring_throughput(o, false);
        const double batchd = ring_throughput(o, true);
        std::printf("\nthroughput, producer flat-out, %zu items:\n", o.tput_msgs);
        std::printf("  single-item pop : %7.2f ns/item  (%6.1f Mitems/s)\n", single, 1000.0 / single);
        std::printf("  batch pop       : %7.2f ns/item  (%6.1f Mitems/s)\n", batchd, 1000.0 / batchd);

        if (jf) {
            std::fprintf(jf, "%s  \"ring\": {\n", jf_has_prev ? ",\n" : "");
            json_summary(jf, "latency_raw_ns", s_lat);
            std::fprintf(jf, "    \"gap_ns\": %llu,\n    \"throughput_single_ns_per_item\": %.3f,\n    \"throughput_batch_ns_per_item\": %.3f\n  }",
                         static_cast<unsigned long long>(o.gap_ns), single, batchd);
            jf_has_prev = true;
        }
    }

    if (jf) {
        std::fprintf(jf, "\n}\n");
        std::fclose(jf);
    }
    return 0;
}
