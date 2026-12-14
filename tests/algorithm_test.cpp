// Tests for algorithm.hpp (CPU SPFA arbitrage detection).
//
// The existing tests in main_test.cpp cover: NoArbitrage, DirectArbitrage,
// TriangleArbitrage, Profiling. This file adds the edge cases the existing
// tests miss.
//
// Edge cases worth testing:
//   - self-loop (single edge u->u with negative cycle weight)
//   - isolated component (disconnected from source)
//   - buffer too small (must be >= V)
//   - reuse of the same buffer across calls (it gets reset internally)

#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include "arena.hpp"
#include "algorithm.hpp"

namespace {

// Build a simple linear chain a -> b -> c with given log-weights.
// A negative cycle exists iff the product of weights < 1.0, equivalently
// sum of log-weights < 0.0.
GraphArena makeChain(uint32_t a, uint32_t b, uint32_t c,
                     double w_ab, double w_bc, double w_ca) {
    GraphArena arena(8, 16);
    arena.addNode(a);
    arena.addNode(b);
    arena.addNode(c);
    arena.addEdge(a, b, 1.0, std::exp(-w_ab));
    arena.addEdge(b, c, 1.0, std::exp(-w_bc));
    arena.addEdge(c, a, 1.0, std::exp(-w_ca));
    return arena;
}

}  // namespace

TEST(SPFATest, NoCycleWhenAllWeightsPositive) {
    // All log-weights > 0 → no arbitrage
    auto arena = makeChain(0, 1, 2, 0.1, 0.1, 0.1);
    SPFABuffer buf(3);
    EXPECT_FALSE(BellmanFord::detectArbitrage(arena, 0, buf));
}

TEST(SPFATest, TriangleArbitrageDetected) {
    // log_ask = -log(ask). For arbitrage, we need sum(log_ask) < 0 over a cycle,
    // which means ask > 1.0. With ask = 1.2 on each edge: log_ask ≈ -0.182,
    // three edges sum to ≈ -0.547, a negative cycle.
    GraphArena arena(3, 8);
    arena.addNode(0);
    arena.addNode(1);
    arena.addNode(2);
    arena.addEdge(0, 1, 1.0, 1.2);
    arena.addEdge(1, 2, 1.0, 1.2);
    arena.addEdge(2, 0, 1.0, 1.2);
    SPFABuffer buf(3);
    EXPECT_TRUE(BellmanFord::detectArbitrage(arena, 0, buf));
}

TEST(SPFATest, BufferIsReusedAcrossCalls) {
    // The whole point of SPFABuffer is to avoid allocations per call.
    // Call detectArbitrage twice on the same buffer; both must return
    // correct results. This catches a bug where state leaks between calls.
    SPFABuffer buf(3);
    auto arena_pos = makeChain(0, 1, 2, 0.1, 0.1, 0.1);
    auto arena_neg = makeChain(0, 1, 2, -0.5, -0.5, -0.5);

    EXPECT_FALSE(BellmanFord::detectArbitrage(arena_pos, 0, buf));
    EXPECT_TRUE(BellmanFord::detectArbitrage(arena_neg, 0, buf));
    EXPECT_FALSE(BellmanFord::detectArbitrage(arena_pos, 0, buf));
}

TEST(SPFATest, IsolatedNodeNotReached) {
    // Source is node 0. Node 2 has no edges into or out of it.
    // No arbitrage reachable from 0.
    GraphArena arena(3, 4);
    arena.addNode(0);
    arena.addNode(1);
    arena.addNode(2);
    arena.addEdge(0, 1, 1.0, 1.0);
    arena.addEdge(1, 0, 1.0, 1.0);
    SPFABuffer buf(3);
    EXPECT_FALSE(BellmanFord::detectArbitrage(arena, 0, buf));
}

TEST(SPFATest, SelfLoopArbitrage) {
    // u -> u with ask > 1.0 → log_ask = -log(ask) < 0 → negative self-loop.
    GraphArena arena(1, 1);
    arena.addNode(0);
    arena.addEdge(0, 0, 1.0, 1.5);  // ask = 1.5 > 1.0 → log_ask ≈ -0.405
    SPFABuffer buf(1);
    EXPECT_TRUE(BellmanFord::detectArbitrage(arena, 0, buf));
}

// ---------------------------------------------------------------------------
// Differential test against a plain textbook Bellman-Ford (V-1 full passes, then
// one more pass to look for a still-relaxable edge). Only cycles REACHABLE from the
// source count, which is what SPFA computes too.
// ---------------------------------------------------------------------------
namespace {

struct RefEdge { uint32_t from, to; double w; };

bool referenceNegativeCycle(uint32_t V, const std::vector<RefEdge>& edges, uint32_t source) {
    std::vector<double> d(V, std::numeric_limits<double>::infinity());
    d[source] = 0.0;
    for (uint32_t i = 0; i + 1 < V; ++i) {
        for (const auto& e : edges) {
            if (d[e.from] + e.w < d[e.to]) d[e.to] = d[e.from] + e.w;
        }
    }
    for (const auto& e : edges) {
        if (d[e.from] + e.w < d[e.to]) return true;
    }
    return false;
}

}  // namespace

TEST(SPFATest, AgreesWithReferenceBellmanFordOnRandomGraphs) {
    std::mt19937_64 rng(2024);
    int cycles_seen = 0, clean_seen = 0;
    for (int iter = 0; iter < 3000; ++iter) {
        const uint32_t V = 2 + static_cast<uint32_t>(rng() % 7);
        std::uniform_real_distribution<double> ask_dist(0.7, 1.3);
        const double edge_prob = 0.15 + 0.5 * static_cast<double>(rng() % 100) / 100.0;

        GraphArena arena(V, V * V);
        for (uint32_t i = 0; i < V; ++i) arena.addNode(i);
        std::vector<RefEdge> ref;
        for (uint32_t u = 0; u < V; ++u) {  // edges of one node are added contiguously
            for (uint32_t v = 0; v < V; ++v) {
                if (static_cast<double>(rng() % 1000) / 1000.0 >= edge_prob) continue;
                const double ask = ask_dist(rng);
                arena.addEdge(u, v, ask * 0.99, ask);
                ref.push_back({u, v, -std::log(ask)});
            }
        }
        const uint32_t src = static_cast<uint32_t>(rng() % V);
        SPFABuffer     buf(V);
        const bool     expect = referenceNegativeCycle(V, ref, src);
        const bool     got    = BellmanFord::detectArbitrage(arena, src, buf);
        ASSERT_EQ(got, expect) << "iter " << iter << " V=" << V << " src=" << src;
        (expect ? cycles_seen : clean_seen)++;
    }
    EXPECT_GT(cycles_seen, 100);  // the generator must exercise both outcomes
    EXPECT_GT(clean_seen, 100);
}

// ---------------------------------------------------------------------------
// GraphArena stores each node's edges as ONE contiguous range [start, start+count).
// Adding an edge to a node after another node has received edges used to extend that
// range over the other node's edge, so SPFA silently relaxed the wrong edges.
// ---------------------------------------------------------------------------
TEST(GraphArenaTest, InterleavedEdgeInsertionIsRejectedNotCorrupted) {
    GraphArena arena(3, 8);
    arena.addNode(0);
    arena.addNode(1);
    arena.addNode(2);
    arena.addEdge(0, 1, 1.0, 1.0);
    arena.addEdge(1, 2, 1.0, 1.0);
    EXPECT_THROW(arena.addEdge(0, 2, 1.0, 1.0), std::logic_error);

    // The rejected call must leave the arena untouched.
    EXPECT_EQ(arena.getNodes()[0].edgeCount, 1u);
    EXPECT_EQ(arena.getNodes()[1].edgeCount, 1u);
}

TEST(GraphArenaTest, EdgeFromUnknownNodeIsRejected) {
    GraphArena arena(4, 8);
    arena.addNode(0);
    EXPECT_THROW(arena.addEdge(1, 0, 1.0, 1.0), std::out_of_range);
}
