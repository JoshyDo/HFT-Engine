#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

#include "market_tick.hpp"
#include "sbe_parser.hpp"
#include "hft_timing.hpp"

// 1. The Compiler-Defeater
template <class T>
__attribute__((always_inline)) inline void DO_NOT_OPTIMIZE(T& value) {
    __asm__ volatile("" : "+r,m"(value) : : "memory");
}

// 2. The Virtual-Class Competition (The Anti-Pattern)
class IVirtualParser {
public:
    virtual ~IVirtualParser()                                                              = default;
    virtual int parse(std::string_view raw, MarketTick& out, std::string_view& symbol_out) = 0;
};

class VirtualSBEParser : public IVirtualParser {
public:
    int parse(std::string_view raw, MarketTick& out, std::string_view& symbol_out) override {
        return impl_.parse(raw, out, symbol_out);
    }

private:
    phase7::SbeParser impl_;
};

class VirtualPoisonParser : public IVirtualParser {
public:
    int parse(std::string_view raw, MarketTick& out, [[maybe_unused]] std::string_view& symbol_out) override {
        if (raw.size() < sizeof(uint32_t)) return 1;
        std::uint32_t word;
        std::memcpy(&word, raw.data(), sizeof(word));
        out.bid = word ^ 0xDEADBEEFu;
        return 0;
    }
};

int main() {
    constexpr int         ITERATIONS = 10'000'000;
    std::vector<std::uint64_t> direct_ticks(ITERATIONS);
    std::vector<std::uint64_t> virtual_ticks(ITERATIONS);

    // Prepare Mock Payload
    alignas(64) char buffer[sizeof(phase7::SbeMessageHeader) + sizeof(phase7::SbeTickPayload)] = {0};

    auto* header        = reinterpret_cast<phase7::SbeMessageHeader*>(buffer);
    header->blockLength = sizeof(phase7::SbeTickPayload);
    header->templateId  = 42;
    header->schemaId    = 1;
    header->version     = 1;

    auto*       payload = reinterpret_cast<phase7::SbeTickPayload*>(buffer + sizeof(phase7::SbeMessageHeader));
    const char* sym     = "BTCUSDT";
    for (int i = 0; i < 7; ++i) payload->symbol[i] = sym[i];
    payload->symbol[7] = '\0';
    payload->bid       = 42000.0;
    payload->ask       = 42001.0;

    std::string_view raw_view(buffer, sizeof(buffer));

    // --- Branch Predictor Poisoning Setup ---
    std::vector<IVirtualParser*> mixed_parsers(ITERATIONS);
    VirtualSBEParser             sbe_inst;
    VirtualPoisonParser          poison_inst;

    std::mt19937                       rng(42);  // Fixed seed for reproducible benchmarks
    std::uniform_int_distribution<int> dist(0, 1);

    for (int i = 0; i < ITERATIONS; ++i) {
        mixed_parsers[i] =
            dist(rng) ? static_cast<IVirtualParser*>(&sbe_inst) : static_cast<IVirtualParser*>(&poison_inst);
    }

    phase7::SbeParser direct_parser;

    MarketTick       out_tick{};
    std::string_view out_sym;

    const double tpn = hft::TscClock::ticks_per_ns();
    const auto   ovh = hft::measure_overhead();
    std::printf("[%s] tick rate %.4f ticks/ns, empty-bracket overhead median %.1f ns (subtracted below)\n",
                hft::TscClock::kSource, tpn, static_cast<double>(ovh.median_ticks) / tpn);
    std::printf("%d calls each, virtual run mixes two parser types at random (poisoned branch predictor).\n", ITERATIONS);

    // --- TEST A: direct call, statically known type (inlinable) ---
    for (int i = 0; i < ITERATIONS; ++i) {
        const std::uint64_t t0  = hft::TscClock::begin();
        int                 res = direct_parser.parse(raw_view, out_tick, out_sym);
        const std::uint64_t t1  = hft::TscClock::end();

        DO_NOT_OPTIMIZE(res);
        DO_NOT_OPTIMIZE(out_tick.bid);
        direct_ticks[i] = t1 - t0;
    }

    // --- TEST B: virtual call through a base pointer (vtable load + indirect branch) ---
    for (int i = 0; i < ITERATIONS; ++i) {
        const std::uint64_t t0  = hft::TscClock::begin();
        int                 res = mixed_parsers[i]->parse(raw_view, out_tick, out_sym);
        const std::uint64_t t1  = hft::TscClock::end();

        DO_NOT_OPTIMIZE(res);
        DO_NOT_OPTIMIZE(out_tick.bid);
        virtual_ticks[i] = t1 - t0;
    }

    hft::print_summary_header();
    const hft::Summary sd = hft::summarize(direct_ticks, tpn, ovh.median_ticks);
    const hft::Summary sv = hft::summarize(virtual_ticks, tpn, ovh.median_ticks);
    hft::print_summary("direct SbeParser (net)", sd);
    hft::print_summary("virtual, mixed parsers (net)", sv);
    return 0;
}
