// =============================================================================
// execution_engine.cpp - Zero-Allocation Order Execution & Routing (Phase 9.1)
// =============================================================================

#include "execution_engine.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <iostream>

namespace phase7 {

ExecutionEngine::ExecutionEngine(const CSRGraph& g, const std::string& host, const std::string& port) : graph(g) {
    build_edge_orders();

    try {
        connect(host, port);
    } catch (const std::exception& e) {
        std::cerr << "[ExecutionEngine] Connection failed: " << e.what() << "\n";
    }
}

ExecutionEngine::~ExecutionEngine() {
    if (connected && stream) {
        boost::system::error_code ec;
        stream->shutdown(ec);
    }
}

void ExecutionEngine::connect(const std::string& host, const std::string& port) {
    // Basic DNS resolution and TLS connect setup
    boost::asio::ip::tcp::resolver resolver(ioc);
    auto const                     results = resolver.resolve(host, port);

    stream = std::make_unique<boost::beast::ssl_stream<boost::beast::tcp_stream>>(ioc, ctx);

    // Set SNI Hostname (many hosts need this to handshake successfully)
    if (!SSL_set_tlsext_host_name(stream->native_handle(), host.c_str())) {
        boost::system::error_code ec{static_cast<int>(::ERR_get_error()), boost::asio::error::get_ssl_category()};
        throw boost::system::system_error{ec};
    }

    boost::beast::get_lowest_layer(*stream).connect(results);
    // Orders are tiny and sent back-to-back: without NODELAY Nagle holds leg N+1
    // until leg N is ACKed (up to ~40 ms with delayed ACKs).
    boost::beast::get_lowest_layer(*stream).socket().set_option(boost::asio::ip::tcp::no_delay(true));
    stream->handshake(boost::asio::ssl::stream_base::client);
    connected = true;
    std::cout << "[ExecutionEngine] Connected to " << host << ":" << port << "\n";
}

void ExecutionEngine::execute_cycles(const ArbitrageOpportunity* opp) {
    if (opp->path_length > 0) {
        cycle_length = std::min(opp->path_length, 10);
        for (int i = 0; i < cycle_length; ++i) {
            cycle_buffer[i] = opp->edge_indices[i];
        }
        format_and_dispatch();
    }
}

namespace {
// Helper to statically map node IDs to 11-byte space-padded Binance symbols
// 0: USDT, 1: BTC, 2: ETH, 3: SOL, 4: XRP, 5: DOGE
const char* get_symbol(int u, int v) {
    int min_val = std::min(u, v);
    int max_val = std::max(u, v);

    if (min_val == 0) {
        if (max_val == 1) return "BTCUSDT    ";
        if (max_val == 2) return "ETHUSDT    ";
        if (max_val == 3) return "SOLUSDT    ";
        if (max_val == 4) return "XRPUSDT    ";
        if (max_val == 5) return "DOGEUSDT   ";
    } else if (min_val == 1) {
        if (max_val == 2) return "ETHBTC     ";
        if (max_val == 3) return "SOLBTC     ";
        if (max_val == 4) return "XRPBTC     ";
        if (max_val == 5) return "DOGEBTC    ";
    }
    return "UNKNOWN    ";
}
}  // namespace

// Builds the order buffer of every edge once, so the per-opportunity path does no
// binary search over row_offsets, no symbol lookup chain, no strlen and no memcpy
// formatting (previously ~30-100 ns per leg, redone on every dispatch).
void ExecutionEngine::build_edge_orders() {
    const char* tmpl =
        "{\"symbol\":\"           \",\"side\":\"    \",\"type\":\"MARKET\",\"quantity\":\"          \"}\n";
    const std::size_t tmpl_len = std::strlen(tmpl);

    const std::size_t num_edges = graph.col_indices.size();
    edge_orders.assign(num_edges, EdgeOrder{});

    for (std::size_t e = 0; e < num_edges; ++e) {
        // Source node of edge e = the row whose [row_offsets[u], row_offsets[u+1]) contains e.
        auto it = std::upper_bound(graph.row_offsets.begin(), graph.row_offsets.end(), static_cast<int64_t>(e));
        const int u = static_cast<int>(std::distance(graph.row_offsets.begin(), it) - 1);
        const int v = graph.col_indices[e];

        EdgeOrder& o = edge_orders[e];
        std::memcpy(o.payload, tmpl, tmpl_len + 1);
        std::memcpy(o.payload + 11, get_symbol(u, v), 11);
        std::memcpy(o.payload + 32, (u < v) ? "BUY " : "SELL", 4);
        std::memcpy(o.payload + 66, "0.0010    ", 10);
        o.len = tmpl_len;
    }
}

void ExecutionEngine::format_and_dispatch() {
    // A standard crypto triangular arbitrage cycle has 3 legs.
    const int num_to_dispatch = std::min(cycle_length, 3);

    // Phase 1: put every leg on the wire first (the latency-critical part).
    int sent_edges[3];
    int num_sent = 0;
    for (int i = 0; i < num_to_dispatch; ++i) {
        // Legs go out in execution order (the cycle buffer is stored reversed).
        const int64_t e = cycle_buffer[cycle_length - 1 - i];
        if (e < 0 || static_cast<std::size_t>(e) >= edge_orders.size()) continue;  // unresolvable edge id
        const EdgeOrder& o = edge_orders[static_cast<std::size_t>(e)];
        if (o.len == 0) continue;

        if (connected) {
            boost::system::error_code ec;
            boost::asio::write(*stream, boost::asio::buffer(o.payload, o.len), ec);
            if (ec) {
                // Do not let a broken socket throw into the tick loop; mark it
                // dead and keep logging so the opportunity is still visible.
                connected = false;
                std::cerr << "[ExecutionEngine] write failed: " << ec.message() << "\n";
            }
        }
        sent_edges[num_sent++] = static_cast<int>(e);
    }

    // Phase 2: logging AFTER the orders are out. iostream takes the stdio lock
    // and may issue a syscall on a TTY; it must never sit in front of a send.
    for (int i = 0; i < num_sent; ++i) {
        std::cout << "[Order leg " << i << "] Dispatching Order: " << edge_orders[sent_edges[i]].payload;
    }
}

}  // namespace phase7
