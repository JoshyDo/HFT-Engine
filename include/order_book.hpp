// =============================================================================
// order_book.hpp - Flat, allocation-free limit order book (price-time priority)
// =============================================================================
//
// Design (everything is sized once in the constructor; no allocation, no virtual
// call and no exception on the add/cancel path):
//
//   price levels : two arrays indexed DIRECTLY by price (in ticks), one per side.
//                  A level is {head, tail} of an intrusive FIFO list of orders.
//   orders       : fixed pool of nodes linked by 32-bit indices (free list).
//                  FIFO per level = time priority; best level first = price priority.
//   id -> order  : open-addressing hash table (linear probing, backward-shift
//                  deletion, Fibonacci hashing), preallocated at 2x pool size.
//   best bid/ask : tracked incrementally. A bitmap of non-empty levels per side
//                  finds the next best level when the best one empties.
//   trades       : reported through a Listener template parameter (inlined).
//
// Complexity:
//   add (no match)         O(1)
//   match                  O(1) per fill
//   cancel                 O(1) + bitmap scan when the BEST level empties
//   next-best search       O(kLevels/64) worst case (words scanned), typically 1 word
//   (Not a hard O(1) in the worst case because of that scan; a two-level bitmap would
//    make it O(1) for kLevels <= 262144. Left out for simplicity.)
//
// Limits (all enforced, rejected operations never modify the book):
//   price < kLevels            (prices are integer ticks; map/offset them outside)
//   live orders <= max_orders  (pool size)
//   order ids are unique among RESTING orders (duplicates rejected)
//
// Single-threaded by design: one book per instrument per thread.
// =============================================================================
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace hft {

enum class Side : std::uint8_t { BUY, SELL };

struct Execution {
    std::uint64_t maker_order_id;
    std::uint64_t taker_order_id;
    std::uint32_t price;  // resting (maker) price
    std::uint32_t qty;
};

struct NullListener {
    void on_trade(const Execution&) noexcept {}
};

enum class AddResult : std::uint8_t {
    Rejected,  // bad price/qty, duplicate resting id, or pool exhausted; book unchanged
    Matched,   // fully filled on arrival, nothing rests
    Rested     // (remaining) quantity rests in the book
};

template <class Listener = NullListener, std::uint32_t kLevels = (1u << 16)>
class OrderBook {
    static_assert(std::has_single_bit(kLevels) && kLevels >= 64, "kLevels must be a power of two >= 64");

    static constexpr std::uint32_t kNil  = 0xFFFFFFFFu;  // null node index / empty hash slot
    static constexpr std::uint32_t kNone = 0xFFFFFFFFu;  // "no best price"
    static constexpr std::size_t   kWords = kLevels / 64;

    struct Node {
        std::uint64_t id;
        std::uint32_t qty;
        std::uint32_t price;
        std::uint32_t prev;
        std::uint32_t next;  // also the free-list link while unused
        Side          side;
    };
    struct Level {
        std::uint32_t head = kNil;
        std::uint32_t tail = kNil;
    };
    struct Slot {
        std::uint64_t key = 0;
        std::uint32_t idx = kNil;  // kNil = empty
    };

public:
    explicit OrderBook(std::uint32_t max_orders, Listener listener = Listener{})
        : listener_(std::move(listener)),
          nodes_(max_orders),
          bid_levels_(kLevels),
          ask_levels_(kLevels),
          bid_bits_(kWords, 0),
          ask_bits_(kWords, 0) {
        // Chain the free list.
        for (std::uint32_t i = 0; i < max_orders; ++i) nodes_[i].next = (i + 1 < max_orders) ? i + 1 : kNil;
        free_head_ = max_orders ? 0 : kNil;

        std::size_t cap = std::bit_ceil(static_cast<std::size_t>(max_orders) * 2 + 16);
        table_.assign(cap, Slot{});
        mask_  = cap - 1;
        shift_ = 64 - static_cast<unsigned>(std::countr_zero(cap));
    }

    // ---- Operations ---------------------------------------------------------

    AddResult add_order(std::uint64_t id, Side side, std::uint32_t price, std::uint32_t qty) noexcept {
        if (qty == 0 || price >= kLevels || free_head_ == kNil || find_slot_(id) != kNpos) {
            return AddResult::Rejected;
        }

        if (side == Side::BUY) {
            while (qty > 0 && best_ask_ != kNone && price >= best_ask_) {
                qty = fill_head_(ask_levels_, best_ask_, id, qty);
            }
        } else {
            while (qty > 0 && best_bid_ != kNone && price <= best_bid_) {
                qty = fill_head_(bid_levels_, best_bid_, id, qty);
            }
        }
        if (qty == 0) return AddResult::Matched;

        // Rest the remainder at the back of its level (time priority).
        const std::uint32_t n = free_head_;
        free_head_            = nodes_[n].next;
        nodes_[n]             = Node{id, qty, price, kNil, kNil, side};

        auto& levels = (side == Side::BUY) ? bid_levels_ : ask_levels_;
        auto& bits   = (side == Side::BUY) ? bid_bits_ : ask_bits_;
        Level& lv    = levels[price];
        if (lv.tail == kNil) {
            lv.head = lv.tail = n;
            bits[price >> 6] |= (1ull << (price & 63));
        } else {
            nodes_[n].prev        = lv.tail;
            nodes_[lv.tail].next  = n;
            lv.tail               = n;
        }
        if (side == Side::BUY) {
            if (best_bid_ == kNone || price > best_bid_) best_bid_ = price;
        } else {
            if (best_ask_ == kNone || price < best_ask_) best_ask_ = price;
        }
        insert_slot_(id, n);
        ++live_;
        return AddResult::Rested;
    }

    // Returns true if the order was resting and has been removed.
    bool cancel_order(std::uint64_t id) noexcept {
        const std::size_t slot = find_slot_(id);
        if (slot == kNpos) return false;
        const std::uint32_t n = table_[slot].idx;
        erase_slot_(slot);
        unlink_and_free_(n);
        return true;
    }

    // ---- Queries -------------------------------------------------------------

    bool          has_bid() const noexcept { return best_bid_ != kNone; }
    bool          has_ask() const noexcept { return best_ask_ != kNone; }
    std::uint32_t get_best_bid() const noexcept { return best_bid_ == kNone ? 0 : best_bid_; }  // 0 = none
    std::uint32_t get_best_ask() const noexcept { return best_ask_ == kNone ? 0 : best_ask_; }  // 0 = none
    std::size_t   order_count() const noexcept { return live_; }
    Listener&     listener() noexcept { return listener_; }
    const Listener& listener() const noexcept { return listener_; }

    // Diagnostic (O(orders at that price)): total resting quantity at a level.
    std::uint64_t level_volume(Side side, std::uint32_t price) const noexcept {
        if (price >= kLevels) return 0;
        const auto& levels = (side == Side::BUY) ? bid_levels_ : ask_levels_;
        std::uint64_t v    = 0;
        for (std::uint32_t n = levels[price].head; n != kNil; n = nodes_[n].next) v += nodes_[n].qty;
        return v;
    }

private:
    static constexpr std::size_t kNpos = static_cast<std::size_t>(-1);

    // Fills `qty` against the head (oldest) order at `price` on the opposite side.
    // Returns the taker's remaining quantity. May empty the level and move the best price.
    std::uint32_t fill_head_(std::vector<Level>& levels,
                             std::uint32_t       price,
                             std::uint64_t       taker_id,
                             std::uint32_t       qty) noexcept {
        const std::uint32_t n     = levels[price].head;
        Node&               maker = nodes_[n];
        const std::uint32_t q     = std::min(qty, maker.qty);

        listener_.on_trade(Execution{maker.id, taker_id, price, q});

        maker.qty -= q;
        if (maker.qty == 0) {
            erase_slot_(find_slot_(maker.id));  // a resting maker is always in the table
            unlink_and_free_(n);
        }
        return qty - q;
    }

    // Unlinks node n from its level, maintains bitmap/best, returns it to the pool.
    void unlink_and_free_(std::uint32_t n) noexcept {
        Node&               nd     = nodes_[n];
        const bool          is_bid = (nd.side == Side::BUY);
        auto&               levels = is_bid ? bid_levels_ : ask_levels_;
        auto&               bits   = is_bid ? bid_bits_ : ask_bits_;
        Level&              lv     = levels[nd.price];

        if (nd.prev != kNil) nodes_[nd.prev].next = nd.next; else lv.head = nd.next;
        if (nd.next != kNil) nodes_[nd.next].prev = nd.prev; else lv.tail = nd.prev;

        if (lv.head == kNil) {  // level became empty
            bits[nd.price >> 6] &= ~(1ull << (nd.price & 63));
            if (is_bid && best_bid_ == nd.price) best_bid_ = next_lower_(bits, nd.price);
            if (!is_bid && best_ask_ == nd.price) best_ask_ = next_higher_(bits, nd.price);
        }
        nd.next    = free_head_;
        free_head_ = n;
        --live_;
    }

    // Highest set bit strictly below p, or kNone.
    static std::uint32_t next_lower_(const std::vector<std::uint64_t>& bits, std::uint32_t p) noexcept {
        if (p == 0) return kNone;
        std::size_t   w = (p - 1) >> 6;
        const unsigned b = (p - 1) & 63;
        std::uint64_t m = bits[w] & (~0ull >> (63 - b));
        for (;;) {
            if (m) return static_cast<std::uint32_t>(w * 64 + 63 - std::countl_zero(m));
            if (w == 0) return kNone;
            m = bits[--w];
        }
    }

    // Lowest set bit strictly above p, or kNone.
    static std::uint32_t next_higher_(const std::vector<std::uint64_t>& bits, std::uint32_t p) noexcept {
        if (p + 1 >= kLevels) return kNone;
        std::size_t   w = (p + 1) >> 6;
        const unsigned b = (p + 1) & 63;
        std::uint64_t m = bits[w] & (~0ull << b);
        for (;;) {
            if (m) return static_cast<std::uint32_t>(w * 64 + std::countr_zero(m));
            if (++w >= kWords) return kNone;
            m = bits[w];
        }
    }

    // ---- id -> node hash table (open addressing, backward-shift delete) ------
    std::size_t home_(std::uint64_t key) const noexcept {
        return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ull) >> shift_);
    }
    std::size_t find_slot_(std::uint64_t key) const noexcept {
        for (std::size_t i = home_(key);; i = (i + 1) & mask_) {
            if (table_[i].idx == kNil) return kNpos;
            if (table_[i].key == key) return i;
        }
    }
    void insert_slot_(std::uint64_t key, std::uint32_t idx) noexcept {
        std::size_t i = home_(key);
        while (table_[i].idx != kNil) i = (i + 1) & mask_;
        table_[i] = Slot{key, idx};
    }
    void erase_slot_(std::size_t i) noexcept {
        std::size_t j = i;
        for (;;) {
            j = (j + 1) & mask_;
            if (table_[j].idx == kNil) break;
            const std::size_t k = home_(table_[j].key);
            // Entry j may stay iff its home k lies cyclically in (i, j].
            const bool stays = (i <= j) ? (i < k && k <= j) : (i < k || k <= j);
            if (stays) continue;
            table_[i] = table_[j];
            i         = j;
        }
        table_[i] = Slot{};
    }

    Listener                    listener_;
    std::vector<Node>           nodes_;
    std::vector<Level>          bid_levels_, ask_levels_;
    std::vector<std::uint64_t>  bid_bits_, ask_bits_;
    std::vector<Slot>           table_;
    std::size_t                 mask_       = 0;
    unsigned                    shift_      = 0;
    std::uint32_t               free_head_  = kNil;
    std::uint32_t               best_bid_   = kNone;
    std::uint32_t               best_ask_   = kNone;
    std::size_t                 live_       = 0;
};

}  // namespace hft
