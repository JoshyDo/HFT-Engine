// Tests for the write-ahead log writer (include/wal, src/wal_writer.cpp). Linux/macOS only (mmap).
//
// A small preallocation chunk keeps the tests fast; the files live in the system temp
// directory and are removed afterwards.

#include <gtest/gtest.h>

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

#include "wal/wal_types.hpp"
#include "wal/wal_writer.hpp"

namespace {

using phase7::wal::EventType;
using phase7::wal::WalEvent;
using phase7::wal::WalWriter;

std::string temp_wal_path(const char* name) {
    return (std::filesystem::temp_directory_path() / (std::string("hft_wal_test_") + name + ".bin")).string();
}

WalEvent make_event(std::uint64_t seq, EventType type) {
    WalEvent e{};
    e.timestamp_ns         = seq;
    e.node_id              = static_cast<std::uint32_t>(seq);
    e.type                 = type;
    e.payload.trade.order_id = seq;
    return e;
}

std::uintmax_t file_size(const std::string& p) {
    std::error_code ec;
    const auto      s = std::filesystem::file_size(p, ec);
    return ec ? 0 : s;
}

constexpr std::size_t kChunk = 1u << 20;  // 1 MiB; the default is 1 GiB

}  // namespace

// Everything pushed before stop() must reach the file. The writer thread used to exit as soon
// as running_ went false, leaving whatever was still queued in the ring (silently lost).
TEST(Wal, StopDrainsEventsStillInTheRing) {
    const std::string path = temp_wal_path("drain");
    std::filesystem::remove(path);
    constexpr std::uint64_t kEvents = 200'000;
    {
        auto ring = std::make_shared<WalWriter::RingBuffer>();
        WalWriter w(path, ring, kChunk);
        w.start();
        for (std::uint64_t i = 0; i < kEvents; ++i) {
            const WalEvent e = make_event(i, EventType::MARKET_TICK_BID);
            while (!ring->try_push(e)) {
            }
        }
        w.stop();  // no waiting for the thread to catch up first
        EXPECT_EQ(w.events_written(), kEvents);
    }
    std::filesystem::remove(path);
}

// The file is preallocated in large chunks. After a clean shutdown it must end exactly after
// the last event, otherwise a reader cannot tell data from zero padding and a reopened writer
// appends after the padding instead of after the data.
TEST(Wal, FileIsTruncatedToTheWrittenLengthOnShutdown) {
    const std::string path = temp_wal_path("truncate");
    std::filesystem::remove(path);
    constexpr std::uint64_t kEvents = 1000;
    {
        auto ring = std::make_shared<WalWriter::RingBuffer>();
        WalWriter w(path, ring, kChunk);
        w.start();
        for (std::uint64_t i = 0; i < kEvents; ++i) {
            ASSERT_TRUE(ring->try_push(make_event(i, EventType::SYSTEM_STATE)));
        }
        w.stop();
    }
    EXPECT_EQ(file_size(path), kEvents * sizeof(WalEvent));

    // Reopen and append: the new events must follow the old ones directly.
    {
        auto ring = std::make_shared<WalWriter::RingBuffer>();
        WalWriter w(path, ring, kChunk);
        w.start();
        for (std::uint64_t i = 0; i < 10; ++i) {
            ASSERT_TRUE(ring->try_push(make_event(kEvents + i, EventType::ORDER_SUBMIT)));
        }
        w.stop();
    }
    EXPECT_EQ(file_size(path), (kEvents + 10) * sizeof(WalEvent));

    std::FILE* f = std::fopen(path.c_str(), "rb");
    ASSERT_NE(f, nullptr);
    std::fseek(f, static_cast<long>(kEvents * sizeof(WalEvent)), SEEK_SET);
    WalEvent first_appended{};
    ASSERT_EQ(std::fread(&first_appended, sizeof(first_appended), 1, f), 1u);
    std::fclose(f);
    EXPECT_EQ(first_appended.timestamp_ns, kEvents);
    std::filesystem::remove(path);
}
