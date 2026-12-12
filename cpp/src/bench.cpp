// Latency harness: receipt -> decision on a real Bybit day, replayed faster than real time.
//
//   vc_bench <orderbook.zip> <trades.csv.gz> <model_dir> [max_trees=0] [speedup=10] [paced_s=600]
//
// Events are book messages and trades in exchange-time order. Every event is parsed and applied;
// every *book* message is followed by a full decision (66 features + 9 decile boosters), the
// cadence a quoting engine would use. Two measurements:
//  1. back-to-back over the whole day: per-event service time split into parse+book, features
//     and model; then a single-server FIFO queue fed at 1x/10x/100x the exchange timestamps
//     (bursts with equal timestamps arrive together), giving receipt->decision latency incl. backlog.
//  2. paced: the busiest `paced_s` window replayed in wall-clock time at `speedup` (busy-wait to
//     each arrival; state warmed on the preceding 310 s, untimed); latency = done - scheduled arrival.
// Single thread, no pinning (macOS has none); run on an otherwise idle machine.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "vc/features.hpp"
#include "vc/gbdt.hpp"
#include "vc/io.hpp"

using namespace vc;

static inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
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
    const CompiledDeciles& model;
    explicit Pipeline(const CompiledDeciles& m) : model(m) {}
    // parts: parse+book, features, model (ns); returns whether a decision was made
    bool handle(const Event& e, const std::vector<std::string>& lines, const std::vector<Trade>& trades, int64_t* parts) {
        int64_t t0 = now_ns();
        bool decide = false;
        if (e.idx >= 0) {
            Msg m;
            parse_msg(lines[e.idx], m);
            int f = rep.apply(m);
            if (f >= 0) fe.on_book(m.ts, f, rep.book), decide = true;
        } else {
            const Trade& t = trades[~e.idx];
            fe.on_trade(t.ts, t.signed_vol, t.vol);
        }
        int64_t t1 = now_ns(), t2 = t1, t3 = t1;
        if (decide) {
            fe.compute(e.ts, d);
            t2 = now_ns();
            model.predict_bp(d.x.data(), d.sigma, q);
            t3 = now_ns();
        }
        parts[0] = t1 - t0, parts[1] = t2 - t1, parts[2] = t3 - t2;
        return decide;
    }
};

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    size_t k = std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}
static void dist(const char* name, const std::vector<double>& v, const char* end = ",") {
    std::printf("    \"%s\": {\"n\": %zu, \"p50_us\": %.2f, \"p99_us\": %.2f, \"p999_us\": %.2f, \"max_us\": %.2f}%s\n", name,
                v.size(), pct(v, .5), pct(v, .99), pct(v, .999), v.empty() ? 0 : *std::max_element(v.begin(), v.end()), end);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: vc_bench <orderbook.zip> <trades.csv.gz> <model_dir> [max_trees] [speedup] [paced_s]\n");
        return 2;
    }
    int max_trees = argc > 4 ? std::atoi(argv[4]) : 0;
    double speedup = argc > 5 ? std::atof(argv[5]) : 10.0;
    int64_t paced_s = argc > 6 ? std::atoll(argv[6]) : 600;
    auto lines = read_book_lines(argv[1]);
    auto trades = read_trades(argv[2]);
    CompiledDeciles model(argv[3], feature_names(), max_trees);

    std::vector<Event> ev;
    ev.reserve(lines.size() + trades.size());
    Msg m;
    for (size_t i = 0; i < lines.size(); ++i) {
        parse_msg(lines[i], m);
        ev.push_back({m.ts, (int32_t)i});
    }
    for (size_t i = 0; i < trades.size(); ++i) ev.push_back({trades[i].ts, ~(int32_t)i});
    std::stable_sort(ev.begin(), ev.end(), [](const Event& a, const Event& b) { return a.ts < b.ts; });

    // ---- 1. back-to-back
    std::vector<double> svc(ev.size()), s_book, s_trade, s_feat, s_model, s_decision;
    {
        Pipeline pipe(model);
        int64_t p[3];
        for (size_t i = 0; i < ev.size(); ++i) {
            bool dec = pipe.handle(ev[i], lines, trades, p);
            svc[i] = (double)(p[0] + p[1] + p[2]);
            (ev[i].idx >= 0 ? s_book : s_trade).push_back(p[0] / 1e3);
            if (dec) s_feat.push_back(p[1] / 1e3), s_model.push_back(p[2] / 1e3), s_decision.push_back(svc[i] / 1e3);
        }
    }
    std::printf("{\n  \"events\": %zu, \"book_messages\": %zu, \"trades\": %zu, \"trees\": %zu, \"max_trees\": %d,\n",
                ev.size(), lines.size(), trades.size(), model.num_trees(), max_trees);
    std::printf("  \"service\": {\n");
    dist("parse_and_book_update", s_book);
    dist("trade_update", s_trade);
    dist("features", s_feat);
    dist("deciles_9_models", s_model);
    dist("book_message_to_decision", s_decision, "");
    std::printf("  },\n  \"simulated_queue\": {\n");
    const double speeds[3] = {1, 10, 100};
    for (int s = 0; s < 3; ++s) {
        double fin = -1e300;
        std::vector<double> lat;
        lat.reserve(s_decision.size());
        for (size_t i = 0; i < ev.size(); ++i) {
            double arr = (double)(ev[i].ts - ev[0].ts) * 1e6 / speeds[s];
            fin = std::max(arr, fin) + svc[i];
            if (ev[i].idx >= 0) lat.push_back((fin - arr) / 1e3);  // receipt of a book message -> its decision
        }
        char name[16];
        std::snprintf(name, sizeof name, "x%g", speeds[s]);
        dist(name, lat, s < 2 ? "," : "");
    }
    std::printf("  },\n");

    // ---- 2. paced replay of the busiest window
    size_t a0 = 0, best = 0;
    for (size_t a = 0, b = 0; a < ev.size(); ++a) {
        while (b < ev.size() && ev[b].ts < ev[a].ts + paced_s * 1000) ++b;
        if (b - a > best) best = b - a, a0 = a;
    }
    Pipeline pipe(model);
    int64_t p[3];
    size_t w0 = a0;
    while (w0 > 0 && ev[w0 - 1].ts >= ev[a0].ts - 310'000) --w0;
    // the book needs its last snapshot: replay book messages from the start but skip decisions cheaply
    for (size_t i = 0; i < w0; ++i)
        if (ev[i].idx >= 0) {
            parse_msg(lines[ev[i].idx], m);
            pipe.rep.apply(m);
        }
    for (size_t i = w0; i < a0; ++i) pipe.handle(ev[i], lines, trades, p);
    std::vector<double> lat;
    int64_t wall0 = now_ns() + 1'000'000, ts0 = ev[a0].ts;
    for (size_t i = a0; i < a0 + best; ++i) {
        int64_t arr = wall0 + (int64_t)((double)(ev[i].ts - ts0) * 1e6 / speedup);
        while (now_ns() < arr) {
        }
        pipe.handle(ev[i], lines, trades, p);
        if (ev[i].idx >= 0) lat.push_back((now_ns() - arr) / 1e3);
    }
    std::printf("  \"paced\": {\"speedup\": %g, \"window_start_ts\": %lld, \"window_s\": %lld, \"events\": %zu,\n", speedup,
                (long long)ts0, (long long)paced_s, best);
    dist("receipt_to_decision", lat, "");
    std::printf("  }\n}\n");
    return 0;
}
