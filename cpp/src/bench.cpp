// Latency harness: receipt -> decision on a real Bybit day, replayed faster than real time.
//
//   vc_bench <orderbook.zip> <trades.csv.gz> <model_dir> [speedup=10] [paced_seconds=1800]
//
// Every book message and trade is an event that arrives at (ts - ts0) / speedup. Each event is
// parsed, applied, and followed by a full decision (66 features + 9 decile boosters).
//  1. "simulated": all events processed back-to-back, per-event service times measured, then a
//     single-server FIFO queue replays them at 1x/10x/100x arrival schedules (captures backlog
//     from bursts; caches are warm, so this is the optimistic case).
//  2. "paced": the busiest `paced_seconds` window replayed in wall-clock time at `speedup`, with a
//     busy-wait until each arrival; latency = completion - scheduled arrival (cold-ish caches,
//     real timer and scheduler noise).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "vc/features.hpp"
#include "vc/gbdt.hpp"
#include "vc/io.hpp"

using namespace vc;
using Clock = std::chrono::steady_clock;

static inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

struct Event {
    int64_t ts;
    int32_t idx;  // >= 0 book line, < 0 trade ~idx
};

struct Pipeline {
    Replayer rep;
    FeatureEngine fe;
    Decision d;
    double q[9];
    const DecileModel& model;
    explicit Pipeline(const DecileModel& m) : model(m) {}

    // returns ns spent in (parse+book, features, model)
    void handle(const Event& e, const std::vector<std::string>& lines, const std::vector<Trade>& trades,
                int64_t* parts) {
        int64_t t0 = now_ns();
        if (e.idx >= 0) {
            Msg m;
            parse_msg(lines[e.idx], m);
            int f = rep.apply(m);
            if (f >= 0) fe.on_book(m.ts, f, rep.book);
        } else {
            const Trade& t = trades[~e.idx];
            fe.on_trade(t.ts, t.signed_vol, t.vol);
        }
        int64_t t1 = now_ns();
        fe.compute(e.ts, d);
        int64_t t2 = now_ns();
        model.predict_bp(d.x.data(), d.sigma, q);
        int64_t t3 = now_ns();
        parts[0] = t1 - t0, parts[1] = t2 - t1, parts[2] = t3 - t2;
    }
};

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    size_t k = std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

static void print_dist(const char* name, const std::vector<double>& v_us, bool last = false) {
    std::printf("    \"%s\": {\"p50_us\": %.3f, \"p99_us\": %.3f, \"p999_us\": %.3f, \"max_us\": %.3f}%s\n", name,
                pct(v_us, 0.5), pct(v_us, 0.99), pct(v_us, 0.999), *std::max_element(v_us.begin(), v_us.end()),
                last ? "" : ",");
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: vc_bench <orderbook.zip> <trades.csv.gz> <model_dir> [speedup] [paced_s]\n");
        return 2;
    }
    double speedup = argc > 4 ? std::atof(argv[4]) : 10.0;
    int64_t paced_s = argc > 5 ? std::atoll(argv[5]) : 1800;
    auto lines = read_book_lines(argv[1]);
    auto trades = read_trades(argv[2]);
    DecileModel model(argv[3], feature_names());

    std::vector<Event> ev;
    ev.reserve(lines.size() + trades.size());
    Msg m;
    for (size_t i = 0; i < lines.size(); ++i) {
        parse_msg(lines[i], m);
        ev.push_back({m.ts, (int32_t)i});
    }
    for (size_t i = 0; i < trades.size(); ++i) ev.push_back({trades[i].ts, ~(int32_t)i});
    std::stable_sort(ev.begin(), ev.end(), [](const Event& a, const Event& b) { return a.ts < b.ts; });

    // ---- 1. back-to-back service times, then queue simulation
    std::vector<double> svc(ev.size()), p_book, p_feat, p_model;
    p_book.reserve(ev.size()), p_feat.reserve(ev.size()), p_model.reserve(ev.size());
    {
        Pipeline pipe(model);
        int64_t parts[3];
        for (size_t i = 0; i < ev.size(); ++i) {
            pipe.handle(ev[i], lines, trades, parts);
            svc[i] = (double)(parts[0] + parts[1] + parts[2]);
            p_book.push_back(parts[0] / 1e3), p_feat.push_back(parts[1] / 1e3), p_model.push_back(parts[2] / 1e3);
        }
    }
    std::printf("{\n  \"events\": %zu, \"book_messages\": %zu, \"trades\": %zu, \"trees\": %zu,\n", ev.size(),
                lines.size(), trades.size(), model.num_trees());
    std::printf("  \"service\": {\n");
    print_dist("parse_and_book", p_book);
    print_dist("features", p_feat);
    print_dist("deciles_9_boosters", p_model);
    std::vector<double> svc_us(svc.size());
    for (size_t i = 0; i < svc.size(); ++i) svc_us[i] = svc[i] / 1e3;
    print_dist("total", svc_us, true);
    std::printf("  },\n  \"simulated_queue\": {\n");
    const double speeds[3] = {1, 10, 100};
    for (int s = 0; s < 3; ++s) {
        double fin = -1e300;
        std::vector<double> lat(ev.size());
        size_t backlog_max = 0, j = 0;
        for (size_t i = 0; i < ev.size(); ++i) {
            double arr = (double)(ev[i].ts - ev[0].ts) * 1e6 / speeds[s];  // ns
            double start = std::max(arr, fin);
            fin = start + svc[i];
            lat[i] = (fin - arr) / 1e3;
            while (j < i && (double)(ev[j].ts - ev[0].ts) * 1e6 / speeds[s] <= start) ++j;
            backlog_max = std::max(backlog_max, i - std::min(i, j));
        }
        char name[32];
        std::snprintf(name, sizeof name, "x%g", speeds[s]);
        std::printf("    \"%s\": {\"p50_us\": %.3f, \"p99_us\": %.3f, \"p999_us\": %.3f, \"max_us\": %.3f}%s\n", name,
                    pct(lat, 0.5), pct(lat, 0.99), pct(lat, 0.999), *std::max_element(lat.begin(), lat.end()),
                    s < 2 ? "," : "");
    }
    std::printf("  },\n");

    // ---- 2. paced replay of the busiest window
    size_t best_a = 0, best_n = 0;
    for (size_t a = 0, b = 0; a < ev.size(); ++a) {
        while (b < ev.size() && ev[b].ts < ev[a].ts + paced_s * 1000) ++b;
        if (b - a > best_n) best_n = b - a, best_a = a;
    }
    {
        Pipeline pipe(model);
        int64_t parts[3];
        // warm the state with everything before the window (not timed)
        for (size_t i = 0; i < best_a; ++i) pipe.handle(ev[i], lines, trades, parts);
        std::vector<double> lat;
        lat.reserve(best_n);
        int64_t wall0 = now_ns() + 1'000'000, ts0 = ev[best_a].ts;
        for (size_t i = best_a; i < best_a + best_n; ++i) {
            int64_t arr = wall0 + (int64_t)((double)(ev[i].ts - ts0) * 1e6 / speedup);
            while (now_ns() < arr) {
            }
            pipe.handle(ev[i], lines, trades, parts);
            lat.push_back((now_ns() - arr) / 1e3);
        }
        std::printf("  \"paced\": {\"speedup\": %g, \"window_start_ts\": %lld, \"window_s\": %lld, \"events\": %zu,\n",
                    speedup, (long long)ts0, (long long)paced_s, best_n);
        std::printf("    \"p50_us\": %.3f, \"p99_us\": %.3f, \"p999_us\": %.3f, \"max_us\": %.3f}\n}\n",
                    pct(lat, 0.5), pct(lat, 0.99), pct(lat, 0.999), *std::max_element(lat.begin(), lat.end()));
    }
    return 0;
}
