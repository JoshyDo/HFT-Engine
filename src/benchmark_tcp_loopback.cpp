// =============================================================================
// benchmark_tcp_loopback.cpp - AF_INET TCP loopback ping-pong with io_uring SQPOLL
// =============================================================================
//
// Two pinned threads in one process: a mock exchange and the "engine". The exchange
// sends a 32-byte mock SBE tick, the engine receives it, runs decode -> order book ->
// order, sends a 16-byte order back, and the exchange receives it. Strict
// request/response (closed loop, one message in flight).
//
// WHAT IS MEASURED (all with serialised TSC reads, converted with a calibrated rate):
//   t_logic : engine-side decode + order-book quote refresh + order build (in-process only)
//   t_send  : from just before the send SQE is submitted until its CQE is reaped.
//             On loopback the kernel runs the TCP transmit AND the receiver's
//             softirq path inline, so this includes in-kernel delivery to the peer's
//             socket. It does NOT include the engine's receive path.
//   t_total : t_logic + t_send, from "tick is in user memory" to "order accepted by the kernel".
//
// WHAT IS NOT MEASURED: the receive path (NIC/IRQ/softirq -> user memory), a real
// network, serialisation on a wire, or the exchange's reaction. This is therefore NOT
// a tick-to-trade latency. It is the software cost of reacting to a tick that has
// already arrived, plus the cost of handing a small order to the kernel.
//
// Requirements: Linux, liburing, kernel >= 5.11 for unprivileged SQPOLL (else run as root).
// Pin to isolated cores (see docs/linux-setup.md); the defaults are only a convention.
// =============================================================================
#include <boost/asio.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <liburing.h>
#include <netinet/in.h>
#include <netinet/ip.h>
#include <netinet/tcp.h>

#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif

#include "hft_timing.hpp"
#include "order_book.hpp"
#include "sbe_parser.hpp"
#include "thread_pinning.hpp"

namespace net = boost::asio;

namespace {

struct alignas(16) DummyOrder {
    char   symbol[8];
    double price;
};

struct Options {
    int         iterations    = 100'000;
    int         warmup        = 5'000;
    int         exchange_core = 2;
    int         engine_core   = 4;
    int         exchange_sq   = 3;  // io_uring SQPOLL kernel thread of the exchange ring
    int         engine_sq     = 5;  // io_uring SQPOLL kernel thread of the engine ring
    int         port          = 12347;
    std::string csv;
} g_opt;

std::vector<std::uint64_t> g_logic, g_send, g_total;

inline void relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

void setup_io_uring(struct io_uring* ring, int sq_core) {
    struct io_uring_params params;
    std::memset(&params, 0, sizeof(params));
    params.flags          = IORING_SETUP_SQPOLL | IORING_SETUP_SQ_AFF | IORING_SETUP_SINGLE_ISSUER;
    params.sq_thread_idle = 2000;  // ms before the kernel thread sleeps
    params.sq_thread_cpu  = static_cast<unsigned>(sq_core);

    const int ret = io_uring_queue_init_params(128, ring, &params);
    if (ret < 0) {
        std::cerr << "io_uring_queue_init_params failed: " << std::strerror(-ret)
                  << (ret == -EINVAL ? " (is SQ core " + std::to_string(sq_core) + " an existing CPU? --engine-sq-core / --exchange-sq-core)"
                                     : " (SQPOLL needs root or kernel >= 5.11, and enough memlock)")
                  << "\n";
        std::exit(1);
    }
}

void tune_socket(net::ip::tcp::socket& socket) {
    const int fd = socket.native_handle();
    socket.set_option(net::ip::tcp::no_delay(true));
    // The options below are best effort; report (not ignore) failures. IP_TOS and
    // SO_BUSY_POLL are expected to have no effect on loopback, they are set only so the
    // configuration matches what would be used on a real NIC.
    int tos = IPTOS_LOWDELAY;
    if (setsockopt(fd, IPPROTO_IP, IP_TOS, &tos, sizeof(tos)) != 0) std::perror("setsockopt(IP_TOS)");
    int quickack = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &quickack, sizeof(quickack)) != 0) std::perror("setsockopt(TCP_QUICKACK)");
    int usecs = 50;
    if (setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &usecs, sizeof(usecs)) != 0) std::perror("setsockopt(SO_BUSY_POLL)");
}

// Spin until a CQE is available and return it (caller must io_uring_cqe_seen it).
inline struct io_uring_cqe* wait_cqe(struct io_uring* ring) {
    struct io_uring_cqe* cqe;
    while (io_uring_peek_cqe(ring, &cqe) == -EAGAIN) relax();
    return cqe;
}

void MockExchange() {
    if (!phase7::pin_current_thread_to_core(g_opt.exchange_core))
        std::cerr << "WARNING: could not pin exchange thread to core " << g_opt.exchange_core << "\n";

    net::io_context        ioc;
    net::ip::tcp::endpoint endpoint(net::ip::tcp::v4(), static_cast<unsigned short>(g_opt.port));
    net::ip::tcp::acceptor acceptor(ioc);
    acceptor.open(endpoint.protocol());
    acceptor.set_option(net::socket_base::reuse_address(true));
    acceptor.bind(endpoint);
    acceptor.listen();

    net::ip::tcp::socket socket(ioc);
    acceptor.accept(socket);
    tune_socket(socket);
    const int fd = socket.native_handle();

    struct io_uring ring;
    setup_io_uring(&ring, g_opt.exchange_sq);

    phase7::SbeMessageHeader header{sizeof(phase7::SbeTickPayload), 42, 1, 1};
    phase7::SbeTickPayload   payload{"BTCUSDT", 50000.0, 50001.0};

    char send_buf[sizeof(header) + sizeof(payload)];
    std::memcpy(send_buf, &header, sizeof(header));
    std::memcpy(send_buf + sizeof(header), &payload, sizeof(payload));

    DummyOrder response;
    for (int i = 0; i < g_opt.iterations; ++i) {
        struct io_uring_sqe* sqe_send = io_uring_get_sqe(&ring);
        io_uring_prep_send(sqe_send, fd, send_buf, sizeof(send_buf), MSG_NOSIGNAL);
        io_uring_submit(&ring);
        struct io_uring_cqe* cqe = wait_cqe(&ring);
        if (cqe->res < 0) { std::cerr << "Exchange send error: " << std::strerror(-cqe->res) << "\n"; std::exit(1); }
        io_uring_cqe_seen(&ring, cqe);

        struct io_uring_sqe* sqe_recv = io_uring_get_sqe(&ring);
        io_uring_prep_recv(sqe_recv, fd, &response, sizeof(response), 0);
        io_uring_submit(&ring);
        cqe = wait_cqe(&ring);
        if (cqe->res <= 0) { std::cerr << "Exchange recv error/closed: " << cqe->res << "\n"; std::exit(1); }
        io_uring_cqe_seen(&ring, cqe);

        // The kernel clears TCP_QUICKACK after each use, so it is re-armed every round.
        // This syscall is outside the engine's timed window but shapes the cadence.
        int qa = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &qa, sizeof(qa));
    }
}

void loopback_engine(net::io_context& ioc) {
    if (!phase7::pin_current_thread_to_core(g_opt.engine_core))
        std::cerr << "WARNING: could not pin engine thread to core " << g_opt.engine_core << "\n";

    net::ip::tcp::socket socket(ioc);
    socket.connect(net::ip::tcp::endpoint(net::ip::make_address("127.0.0.1"), static_cast<unsigned short>(g_opt.port)));
    tune_socket(socket);
    const int fd = socket.native_handle();

    struct io_uring ring;
    setup_io_uring(&ring, g_opt.engine_sq);

    phase7::SbeParser parser;

    // Order book in the timed path: the tick becomes a quote refresh (cancel the previous
    // bid/ask, rest the new ones). Prices are mapped to integer ticks of 0.01 relative to
    // a base so they fit the book's price range.
    using Book = hft::OrderBook<hft::NullListener, (1u << 16)>;
    Book          book(64);
    std::uint64_t next_id = 1, bid_id = 0, ask_id = 0;
    double        base_price = -1.0;

    char          read_buf[64];
    DummyOrder    outbound_order;
    const std::size_t expected_read_size = sizeof(phase7::SbeMessageHeader) + sizeof(phase7::SbeTickPayload);

    g_logic.reserve(static_cast<std::size_t>(g_opt.iterations));
    g_send.reserve(static_cast<std::size_t>(g_opt.iterations));
    g_total.reserve(static_cast<std::size_t>(g_opt.iterations));

    for (int i = 0; i < g_opt.iterations; ++i) {
        struct io_uring_sqe* sqe_recv = io_uring_get_sqe(&ring);
        io_uring_prep_recv(sqe_recv, fd, read_buf, expected_read_size, 0);
        io_uring_submit(&ring);
        struct io_uring_cqe* cqe = wait_cqe(&ring);
        if (cqe->res <= 0) { std::cerr << "Engine recv error/closed: " << cqe->res << "\n"; std::exit(1); }
        io_uring_cqe_seen(&ring, cqe);

        // ---- timed: decode -> book -> order ----------------------------------
        const std::uint64_t t0 = hft::TscClock::begin();

        MarketTick       tick;
        std::string_view sym;
        parser.parse(std::string_view(read_buf, sizeof(read_buf)), tick, sym);

        if (base_price < 0) base_price = tick.bid - 100.0;  // first tick defines the price origin
        const auto bid_px = static_cast<std::uint32_t>((tick.bid - base_price) * 100.0 + 0.5);
        const auto ask_px = static_cast<std::uint32_t>((tick.ask - base_price) * 100.0 + 0.5);
        if (bid_id) book.cancel_order(bid_id);
        if (ask_id) book.cancel_order(ask_id);
        bid_id = next_id++;
        ask_id = next_id++;
        book.add_order(bid_id, hft::Side::BUY, bid_px, 100);
        book.add_order(ask_id, hft::Side::SELL, ask_px, 100);

        std::memcpy(outbound_order.symbol, sym.data(), std::min<std::size_t>(8, sym.size()));
        outbound_order.price = base_price + static_cast<double>(book.get_best_bid()) * 0.01;

        const std::uint64_t t1 = hft::TscClock::end();

        // ---- timed: hand the order to the kernel -----------------------------
        const std::uint64_t t1b = hft::TscClock::begin();
        struct io_uring_sqe* sqe_send = io_uring_get_sqe(&ring);
        io_uring_prep_send(sqe_send, fd, &outbound_order, sizeof(outbound_order), MSG_NOSIGNAL);
        io_uring_submit(&ring);
        cqe = wait_cqe(&ring);
        if (cqe->res < 0) { std::cerr << "Engine send error: " << std::strerror(-cqe->res) << "\n"; std::exit(1); }
        io_uring_cqe_seen(&ring, cqe);
        const std::uint64_t t2 = hft::TscClock::end();

        if (i >= g_opt.warmup) {
            g_logic.push_back(t1 - t0);
            g_send.push_back(t2 - t1b);
            g_total.push_back((t1 - t0) + (t2 - t1b));
        }

        int qa = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &qa, sizeof(qa));
    }
}

[[noreturn]] void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s [--iters N] [--warmup N] [--engine-core N] [--exchange-core N]\n"
                 "          [--engine-sq-core N] [--exchange-sq-core N] [--port N] [--csv FILE]\n",
                 argv0);
    std::exit(2);
}

void parse_args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) usage(argv[0]);
            return argv[++i];
        };
        if (a == "--iters") g_opt.iterations = std::atoi(next());
        else if (a == "--warmup") g_opt.warmup = std::atoi(next());
        else if (a == "--engine-core") g_opt.engine_core = std::atoi(next());
        else if (a == "--exchange-core") g_opt.exchange_core = std::atoi(next());
        else if (a == "--engine-sq-core") g_opt.engine_sq = std::atoi(next());
        else if (a == "--exchange-sq-core") g_opt.exchange_sq = std::atoi(next());
        else if (a == "--port") g_opt.port = std::atoi(next());
        else if (a == "--csv") g_opt.csv = next();
        else usage(argv[0]);
    }
    if (g_opt.iterations <= g_opt.warmup) usage(argv[0]);
}

}  // namespace

int main(int argc, char** argv) {
    parse_args(argc, argv);

    const double tpn = hft::TscClock::ticks_per_ns();
    const auto   ovh = hft::measure_overhead();
    std::printf("=== benchmark_tcp_loopback (AF_INET loopback, io_uring SQPOLL) ===\n");
    std::printf("clock source     : %s\n", hft::TscClock::kSource);
    std::printf("tick rate        : %.6f ticks/ns%s\n", tpn, hft::TscClock::invariant() ? "" : "   WARNING: TSC not invariant");
    std::printf("timer overhead   : median %.1f ns per begin/end bracket\n", static_cast<double>(ovh.median_ticks) / tpn);
    std::printf("cores            : engine %d (sq %d), exchange %d (sq %d)\n", g_opt.engine_core, g_opt.engine_sq,
                g_opt.exchange_core, g_opt.exchange_sq);
    std::printf("iterations       : %d (%d warmup)\n\n", g_opt.iterations, g_opt.warmup);

    std::thread exchange_thread(MockExchange);
    std::thread engine_thread([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));  // let the acceptor start
        net::io_context ioc;
        loopback_engine(ioc);
    });
    exchange_thread.join();
    engine_thread.join();

    if (!g_opt.csv.empty()) {
        if (std::FILE* f = std::fopen(g_opt.csv.c_str(), "w")) {
            std::fprintf(f, "logic_ticks,send_ticks,total_ticks\n");
            for (std::size_t i = 0; i < g_total.size(); ++i)
                std::fprintf(f, "%llu,%llu,%llu\n", static_cast<unsigned long long>(g_logic[i]),
                             static_cast<unsigned long long>(g_send[i]), static_cast<unsigned long long>(g_total[i]));
            std::fclose(f);
        }
    }

    std::printf("\nresults (%zu samples after warmup), raw ns; the timer bracket itself costs ~%.0f ns per interval:\n",
                g_total.size(), static_cast<double>(ovh.median_ticks) / tpn);
    hft::print_summary_header();
    hft::print_summary("logic: decode+book+order", hft::summarize(g_logic, tpn, 0));
    hft::print_summary("send: submit -> send CQE", hft::summarize(g_send, tpn, 0));
    hft::print_summary("total: logic + send", hft::summarize(g_total, tpn, 0));
    std::printf("\nNot a tick-to-trade figure: the receive path is excluded (see header comment).\n");
    return 0;
}
