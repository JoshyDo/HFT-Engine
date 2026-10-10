#include "hft_timing.hpp"

#include <gtest/gtest.h>

TEST(Timing, PercentilesUseNearestRank) {
    std::vector<std::uint64_t> v(10000);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = i + 1;  // 1..10000 ticks
    const auto s = hft::summarize(v, /*ticks_per_ns=*/1.0);
    EXPECT_EQ(s.n, 10000u);
    EXPECT_DOUBLE_EQ(s.min, 1.0);
    EXPECT_DOUBLE_EQ(s.max, 10000.0);
    EXPECT_DOUBLE_EQ(s.p50, 5001.0);
    EXPECT_DOUBLE_EQ(s.p99, 9901.0);
    EXPECT_DOUBLE_EQ(s.p999, 9991.0);
    EXPECT_NEAR(s.mean, 5000.5, 1e-9);
}

TEST(Timing, ConvertsTicksToNsAndSubtractsOverhead) {
    std::vector<std::uint64_t> v{100, 100, 100, 100};
    const auto s = hft::summarize(v, /*ticks_per_ns=*/2.0, /*subtract_ticks=*/20);
    EXPECT_DOUBLE_EQ(s.p50, 40.0);  // (100-20)/2
    std::vector<std::uint64_t> small{5};
    EXPECT_DOUBLE_EQ(hft::summarize(small, 1.0, 20).max, 0.0);  // clamped, never negative
}

TEST(Timing, ClockIsMonotonicAndCalibrated) {
    const std::uint64_t a = hft::TscClock::begin();
    const std::uint64_t b = hft::TscClock::end();
    EXPECT_GE(b, a);
    EXPECT_GT(hft::TscClock::ticks_per_ns(), 0.0);
    const auto o = hft::measure_overhead(1000);
    EXPECT_LE(o.min_ticks, o.median_ticks);
}
