// =============================================================================
// execution_engine.hpp - Zero-Allocation Order Execution & Routing (Phase 9.1)
// =============================================================================
#pragma once

#include <array>
#include <atomic>
#include <boost/asio.hpp>
#include <boost/asio/ssl.hpp>
#include <boost/beast.hpp>
#include <boost/beast/ssl.hpp>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "csr_graph.hpp"
#include "device_graph.hpp"

namespace phase7 {

// -----------------------------------------------------------------------------
// Live-path redesign (perf):
//   Before: mutex + condition_variable + 3 UNPINNED worker threads + a caller
//   busy-wait to "dispatch in parallel" ~80 ns of memcpy work. Only worker 0
//   ever wrote to the (single) TLS stream, and a re-execution race in the
//   predicate (`pending_tasks > worker_id`) could dispatch legs repeatedly or
//   skip them. Each call cost ~5 us p50 with a 50-400 us tail (futex wake-ups,
//   scheduler placement) before any byte was sent, plus an iostream write
//   (stdio lock) ahead of the TLS write.
//
//   Now: everything runs synchronously on the caller (already the pinned,
//   spinning main thread). The per-edge payload (symbol + side + qty) is
//   precomputed ONCE in the constructor, so a leg is: pick pre-built buffer ->
//   one TLS write. Legs go out back-to-back on the one stream in cycle order
//   (a single stream cannot be written concurrently without corrupting TLS
//   record framing anyway, so the threads bought nothing). Logging happens
//   AFTER all legs are on the wire. TCP_NODELAY is enabled so leg 2/3 are not
//   held back by Nagle waiting for the ACK of leg 1.
// -----------------------------------------------------------------------------
class ExecutionEngine {
private:
    boost::asio::io_context                                             ioc;
    boost::asio::ssl::context                                           ctx{boost::asio::ssl::context::tlsv12_client};
    std::unique_ptr<boost::beast::ssl_stream<boost::beast::tcp_stream>> stream;
    bool                                                                connected = false;

    // Zero-allocation buffer for tracing the cycle (e.g. max 32 edges in a crypto cycle)
    std::array<int64_t, 32> cycle_buffer;
    int                     cycle_length = 0;

    // Pre-formatted order per CSR edge, indexed by edge id.
    // Format: {"symbol":"           ","side":"    ","type":"MARKET","quantity":"          "}\n
    struct alignas(64) EdgeOrder {
        char        payload[128];
        std::size_t len = 0;  // 0 = edge id not resolvable (skipped at dispatch)
    };
    std::vector<EdgeOrder> edge_orders;

    // Reference to graph topology (only used at construction to build edge_orders)
    const CSRGraph& graph;

    void connect(const std::string& host, const std::string& port);
    void build_edge_orders();
    void format_and_dispatch();

public:
    ExecutionEngine(const CSRGraph& g, const std::string& host, const std::string& port);
    ~ExecutionEngine();

    // Runs extraction and triggers execution if a cycle is found
    void execute_cycles(const ArbitrageOpportunity* opp);
};

}  // namespace phase7
