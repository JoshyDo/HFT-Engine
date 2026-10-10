// =============================================================================
// parsers.hpp - Zero-Allocation Deserialization Policies
// =============================================================================
#pragma once

#include <simdjson.h>
#include <string_view>
#include "market_tick.hpp"
#include "sbe_parser.hpp"    // SbeParser (re-exported for existing includers)
#include "stream_parser.hpp" // For phase7::parse_binance_ticker

namespace phase7 {

// Policy for JSON (Binance format) using simdjson ondemand.
struct BinanceJsonParser {
    simdjson::ondemand::parser parser;

    // Returns an integer status (0 for success).
    int parse(std::string_view raw, MarketTick& out, std::string_view& symbol_out) {
        auto err = phase7::parse_binance_ticker(raw, out, parser, symbol_out);
        return (err == simdjson::SUCCESS) ? 0 : 1;
    }
};

// Stub for Protocol Buffers parser
struct ProtobufParserStub {
    int parse([[maybe_unused]] std::string_view raw, [[maybe_unused]] MarketTick& out, [[maybe_unused]] std::string_view& symbol_out) {
        // Implement Protobuf decoding here (e.g., using nanopb for zero-alloc)
        return -1; // Not implemented
    }
};

} // namespace phase7
