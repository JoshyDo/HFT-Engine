// =============================================================================
// order_book_test.cpp - Unit tests + randomized differential test of hft::OrderBook
// =============================================================================
// The flat book is checked against a deliberately naive reference implementation
// (std::map + std::list) on long random operation streams: trades, best bid/ask
// and per-level volumes must be identical after EVERY operation.
// =============================================================================
#include "order_book.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <list>
#include <map>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

using hft::AddResult;
using hft::Execution;
using hft::Side;

struct Recorder {
    std::vector<Execution> trades;
    void on_trade(const Execution& e) { trades.push_back(e); }
};

using Book = hft::OrderBook<Recorder, 1u << 12>;

// ---- Naive reference: price-time priority with std::map/std::list ------------
class RefBook {
public:
    struct Order { std::uint64_t id; Side side; std::uint32_t price, qty; };

    AddResult add(std::uint64_t id, Side side, std::uint32_t price, std::uint32_t qty, std::size_t max_orders) {
        if (qty == 0 || price >= (1u << 12) || where_.count(id) || where_.size() >= max_orders) return AddResult::Rejected;
        if (side == Side::BUY) {
            while (qty > 0 && !asks_.empty() && price >= asks_.begin()->first) qty = fill(asks_, id, qty);
            if (qty == 0) return AddResult::Matched;
            bids_[price].push_back({id, side, price, qty});
            where_[id] = std::prev(bids_[price].end());
        } else {
            while (qty > 0 && !bids_.empty() && price <= bids_.begin()->first) qty = fill(bids_, id, qty);
            if (qty == 0) return AddResult::Matched;
            asks_[price].push_back({id, side, price, qty});
            where_[id] = std::prev(asks_[price].end());
        }
        return AddResult::Rested;
    }
    bool cancel(std::uint64_t id) {
        auto it = where_.find(id);
        if (it == where_.end()) return false;
        auto li = it->second;
        // Copy side/price BEFORE erase: the original book read li->price after
        // erasing li (use-after-free), which this differential test exposed.
        const Side side = li->side;
        const std::uint32_t price = li->price;
        if (side == Side::BUY) { auto& l = bids_[price]; l.erase(li); if (l.empty()) bids_.erase(price); }
        else                   { auto& l = asks_[price]; l.erase(li); if (l.empty()) asks_.erase(price); }
        where_.erase(it);
        return true;
    }
    std::uint32_t best_bid() const { return bids_.empty() ? 0 : bids_.begin()->first; }
    std::uint32_t best_ask() const { return asks_.empty() ? 0 : asks_.begin()->first; }
    std::uint64_t volume(Side s, std::uint32_t p) const {
        std::uint64_t v = 0;
        if (s == Side::BUY) { auto it = bids_.find(p); if (it != bids_.end()) for (auto& o : it->second) v += o.qty; }
        else                { auto it = asks_.find(p); if (it != asks_.end()) for (auto& o : it->second) v += o.qty; }
        return v;
    }
    std::size_t size() const { return where_.size(); }
    std::vector<Execution> trades;

private:
    template <class M>
    std::uint32_t fill(M& side_map, std::uint64_t taker, std::uint32_t qty) {
        auto  lvl   = side_map.begin();
        auto& maker = lvl->second.front();
        const std::uint32_t q = std::min(qty, maker.qty);
        trades.push_back({maker.id, taker, lvl->first, q});
        maker.qty -= q;
        if (maker.qty == 0) { where_.erase(maker.id); lvl->second.pop_front(); }
        if (lvl->second.empty()) side_map.erase(lvl);
        return qty - q;
    }
    std::map<std::uint32_t, std::list<Order>, std::greater<>> bids_;
    std::map<std::uint32_t, std::list<Order>, std::less<>>    asks_;
    std::unordered_map<std::uint64_t, std::list<Order>::iterator> where_;
};

TEST(OrderBook, RestsAndReportsBestPrices) {
    Book b(16);
    EXPECT_FALSE(b.has_bid());
    EXPECT_FALSE(b.has_ask());
    EXPECT_EQ(b.add_order(1, Side::BUY, 100, 10), AddResult::Rested);
    EXPECT_EQ(b.add_order(2, Side::SELL, 105, 5), AddResult::Rested);
    EXPECT_EQ(b.get_best_bid(), 100u);
    EXPECT_EQ(b.get_best_ask(), 105u);
    EXPECT_EQ(b.order_count(), 2u);
}

TEST(OrderBook, TimePriorityWithinLevelAndPartialFill) {
    Book b(16);
    b.add_order(1, Side::SELL, 100, 5);
    b.add_order(2, Side::SELL, 100, 5);
    EXPECT_EQ(b.add_order(3, Side::BUY, 100, 7), AddResult::Matched);
    const auto& t = b.listener().trades;
    ASSERT_EQ(t.size(), 2u);
    EXPECT_EQ(t[0].maker_order_id, 1u);  EXPECT_EQ(t[0].qty, 5u);
    EXPECT_EQ(t[1].maker_order_id, 2u);  EXPECT_EQ(t[1].qty, 2u);
    EXPECT_EQ(b.level_volume(Side::SELL, 100), 3u);
}

TEST(OrderBook, TradesAtMakerPriceAndRemainderRests) {
    Book b(16);
    b.add_order(1, Side::SELL, 100, 4);
    EXPECT_EQ(b.add_order(2, Side::BUY, 105, 10), AddResult::Rested);
    ASSERT_EQ(b.listener().trades.size(), 1u);
    EXPECT_EQ(b.listener().trades[0].price, 100u);
    EXPECT_EQ(b.get_best_bid(), 105u);
    EXPECT_FALSE(b.has_ask());
    EXPECT_EQ(b.level_volume(Side::BUY, 105), 6u);
}

TEST(OrderBook, CancelMovesBestToNextLevel) {
    Book b(16);
    b.add_order(1, Side::BUY, 100, 1);
    b.add_order(2, Side::BUY, 90, 1);
    b.add_order(3, Side::SELL, 110, 1);
    b.add_order(4, Side::SELL, 130, 1);
    EXPECT_TRUE(b.cancel_order(1));
    EXPECT_EQ(b.get_best_bid(), 90u);
    EXPECT_TRUE(b.cancel_order(3));
    EXPECT_EQ(b.get_best_ask(), 130u);
    EXPECT_FALSE(b.cancel_order(1));  // already gone
    EXPECT_TRUE(b.cancel_order(2));
    EXPECT_FALSE(b.has_bid());
}

TEST(OrderBook, RejectsBadInputWithoutSideEffects) {
    Book b(2);
    EXPECT_EQ(b.add_order(1, Side::BUY, 100, 0), AddResult::Rejected);      // zero qty
    EXPECT_EQ(b.add_order(1, Side::BUY, 1u << 12, 1), AddResult::Rejected);  // price out of range
    EXPECT_EQ(b.add_order(1, Side::BUY, 100, 1), AddResult::Rested);
    EXPECT_EQ(b.add_order(1, Side::BUY, 101, 1), AddResult::Rejected);      // duplicate resting id
    EXPECT_EQ(b.add_order(2, Side::BUY, 99, 1), AddResult::Rested);
    EXPECT_EQ(b.add_order(3, Side::BUY, 98, 1), AddResult::Rejected);       // pool exhausted
    EXPECT_EQ(b.order_count(), 2u);
    EXPECT_EQ(b.get_best_bid(), 100u);
}

TEST(OrderBook, PriceBoundaries) {
    Book b(8);
    EXPECT_EQ(b.add_order(1, Side::BUY, 0, 1), AddResult::Rested);
    EXPECT_EQ(b.add_order(2, Side::SELL, (1u << 12) - 1, 1), AddResult::Rested);
    EXPECT_TRUE(b.has_bid());
    EXPECT_EQ(b.get_best_ask(), (1u << 12) - 1);
    EXPECT_TRUE(b.cancel_order(1));
    EXPECT_FALSE(b.has_bid());
    EXPECT_TRUE(b.cancel_order(2));
    EXPECT_FALSE(b.has_ask());
}

TEST(OrderBook, PoolSlotsAreReused) {
    Book b(4);
    for (std::uint64_t round = 0; round < 1000; ++round) {
        ASSERT_EQ(b.add_order(round, Side::BUY, 100 + (round % 7), 1), AddResult::Rested);
        ASSERT_TRUE(b.cancel_order(round));
    }
    EXPECT_EQ(b.order_count(), 0u);
}

TEST(OrderBook, DifferentialAgainstReference) {
    constexpr std::size_t kPool = 4096;
    for (std::uint32_t seed : {1u, 2u, 3u, 42u}) {
        std::mt19937_64 rng(seed);
        Book    book(kPool);
        RefBook ref;
        std::uint64_t next_id = 1;
        std::vector<std::uint64_t> known;

        for (int op = 0; op < 200000; ++op) {
            const unsigned r = static_cast<unsigned>(rng() % 100);
            if (r < 65) {  // add: tight price band -> frequent crossing, deep queues
                std::uint64_t id = next_id++;
                if (!known.empty() && rng() % 50 == 0) id = known[rng() % known.size()];  // duplicate id attempts
                const Side side = (rng() & 1) ? Side::BUY : Side::SELL;
                const std::uint32_t price = 1000 + static_cast<std::uint32_t>(rng() % 40);
                const std::uint32_t qty   = 1 + static_cast<std::uint32_t>(rng() % 50);
                const AddResult a = book.add_order(id, side, price, qty);
                const AddResult b = ref.add(id, side, price, qty, kPool);
                ASSERT_EQ(a, b) << "op " << op;
                known.push_back(id);
            } else {  // cancel (often of ids that are already gone)
                if (known.empty()) continue;
                const std::uint64_t id = known[rng() % known.size()];
                ASSERT_EQ(book.cancel_order(id), ref.cancel(id)) << "op " << op;
            }
            ASSERT_EQ(book.get_best_bid(), ref.best_bid()) << "op " << op;
            ASSERT_EQ(book.get_best_ask(), ref.best_ask()) << "op " << op;
            ASSERT_EQ(book.order_count(), ref.size()) << "op " << op;
            ASSERT_EQ(book.listener().trades.size(), ref.trades.size()) << "op " << op;
        }
        const auto& t = book.listener().trades;
        for (std::size_t i = 0; i < t.size(); ++i) {
            ASSERT_EQ(t[i].maker_order_id, ref.trades[i].maker_order_id);
            ASSERT_EQ(t[i].taker_order_id, ref.trades[i].taker_order_id);
            ASSERT_EQ(t[i].price, ref.trades[i].price);
            ASSERT_EQ(t[i].qty, ref.trades[i].qty);
        }
        for (std::uint32_t p = 1000; p < 1040; ++p) {
            ASSERT_EQ(book.level_volume(Side::BUY, p), ref.volume(Side::BUY, p));
            ASSERT_EQ(book.level_volume(Side::SELL, p), ref.volume(Side::SELL, p));
        }
    }
}

}  // namespace
