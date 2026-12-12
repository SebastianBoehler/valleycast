// Streaming update-anchored features, mirroring src/valleycast/features.py::build_from for the
// B1 (top of book) and B2n (B1 + scale-free depth) sets. Every value at decision time t uses
// only book messages and trades with ts <= t: the caller applies all events <= t, then calls
// compute(t). Windowed sums are differences of running totals looked up as-of t and t - L.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "book.hpp"
#include "parse.hpp"

namespace vc {

constexpr int kOfiLevels = 5;
constexpr int64_t kMaxLookbackMs = 300'000;
constexpr int64_t kMaskBackMs = 60'000;
constexpr double kTick = 0.1;
constexpr double kSigmaFloor = 0.05;

// Book replayer: applies messages, tracks flags like replay.py, exposes the post-update book.
struct Replayer {
    Book book;
    bool have_snapshot = false;
    int64_t last_u = 0, prev_ts = 0;
    bool have_prev = false;

    // Returns flags (>= 0) or -1 if the message was skipped (delta before the first snapshot).
    int apply(const Msg& m) {
        int flags = 0;
        if (m.snapshot) {
            book.bid.clear();
            book.ask.clear();
            flags |= kReset;
            have_snapshot = true;
        } else {
            if (!have_snapshot) return -1;
            if (m.u != last_u + 1) flags |= kGap;
        }
        for_each_level(m.b, [&](double p, double s) { book.bid.set(p, s); });
        for_each_level(m.a, [&](double p, double s) { book.ask.set(p, s); });
        last_u = m.u;
        if (have_prev && m.ts - prev_ts > kStallMs) flags |= kStall;
        prev_ts = m.ts;
        have_prev = true;
        const auto& b = book.bid; const auto& a = book.ask;
        if (b.empty() || a.empty() || b[0].px >= a[0].px) flags |= kCrossed;
        if ((int)b.size() < kLevels || (int)a.size() < kLevels) flags |= kThin;
        return flags;
    }
};

// Feature names in engine order. Models map their own feature_names onto these.
inline const std::vector<std::string>& feature_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> n = {"ret_1s", "ret_5s", "ret_10s", "ret_30s", "ret_60s", "rv_30s", "rv_300s",
                                      "moves_5s", "moves_30s", "spread_ticks", "l1_imb", "l1_log_bid",
                                      "l1_log_ask", "book_age_ms"};
        for (int L : {1, 5, 30}) {
            auto s = std::to_string(L) + "s";
            for (auto p : {"ofi0_", "tsv_", "tv_", "tn_", "l1_bid_chg_", "l1_ask_chg_"}) n.push_back(p + s);
        }
        for (int k : {2, 3, 4, 5}) n.push_back("lvl_imb_" + std::to_string(k));
        for (int k : {2, 3, 5, 10}) n.push_back("cum_imb_l" + std::to_string(k));
        for (int w : {1, 2, 5}) n.push_back("band_imb_" + std::to_string(w) + "bp");
        n.push_back("gap_bid_l2_ticks");
        n.push_back("gap_ask_l2_ticks");
        for (int L : {1, 5, 30}) {
            auto s = std::to_string(L) + "s";
            for (int k = 1; k < kOfiLevels; ++k) n.push_back("n_ofi" + std::to_string(k) + "_" + s);
            n.push_back("n_band5_bid_rchg_" + s);
            n.push_back("n_band5_ask_rchg_" + s);
            n.push_back("n_band5_imb_chg_" + s);
        }
        return n;
    }();
    return names;
}

constexpr int kNumFeatures = 66;

struct Decision {
    std::array<double, kNumFeatures> x;
    double mid, sigma;
    bool stale;  // reset / update-id gap / > 1 s stall within the last 60 s, or no history yet
};

class FeatureEngine {
   public:
    // ---- book side -------------------------------------------------------------------
    void on_book(int64_t ts, int flags, const Book& book) {
        const auto& b = book.bid; const auto& a = book.ask;
        Upd r{};
        r.ts = ts;
        for (int k = 0; k < kLevels; ++k) {
            bpx_[k] = k < (int)b.size() ? b[k].px : kNaN;
            bsz_[k] = k < (int)b.size() ? b[k].sz : kNaN;
            apx_[k] = k < (int)a.size() ? a[k].px : kNaN;
            asz_[k] = k < (int)a.size() ? a[k].sz : kNaN;
        }
        double mid = (bpx_[0] + apx_[0]) / 2;
        static const double frac[3] = {1 * 1e-4, 2 * 1e-4, 5 * 1e-4};
        if (!b.empty() && !a.empty()) {
            Book::bands(book.bid, book.mid(), frac, 3, bdep_);
            Book::bands(book.ask, book.mid(), frac, 3, adep_);
        } else {
            for (int j = 0; j < 3; ++j) bdep_[j] = adep_[j] = kNaN;
        }
        double lr = have_prev_ ? 1e4 * (std::log(mid) - std::log(prev_mid_)) : 0.0;
        c_rv_ += lr * lr;
        c_moves_ += std::fabs(lr) > 0;
        for (int k = 0; k < kOfiLevels; ++k) {
            double e = 0.0;
            if (have_prev_ && !(flags & kReset))
                e = ofi(bpx_[k], bsz_[k], pbpx_[k], pbsz_[k], true) + ofi(apx_[k], asz_[k], papx_[k], pasz_[k], false);
            c_ofi_[k] += e;
            pbpx_[k] = bpx_[k], pbsz_[k] = bsz_[k], papx_[k] = apx_[k], pasz_[k] = asz_[k];
        }
        int64_t gap = have_prev_ ? ts - prev_ts_ : 0;
        c_bad_ += ((flags & (kReset | kGap)) != 0) || gap > kStallMs;
        prev_mid_ = mid, prev_ts_ = ts, have_prev_ = true;

        r.mid = mid, r.c_rv = c_rv_, r.c_moves = c_moves_, r.c_bad = c_bad_;
        for (int k = 0; k < kOfiLevels; ++k) r.c_ofi[k] = c_ofi_[k];
        r.bid_d5 = bdep_[2], r.ask_d5 = adep_[2], r.bid_sz0 = bsz_[0], r.ask_sz0 = asz_[0];
        if (!upd_.empty() && upd_.back().ts == ts)
            upd_.back() = r;  // same exchange ts: keep the last state (features.py: unique keep="last")
        else
            upd_.push_back(r);
        while (upd_.size() >= 2 && upd_[1].ts <= ts - kMaxLookbackMs - 1000) upd_.pop_front();
    }

    // ---- trade side ------------------------------------------------------------------
    void on_trade(int64_t ts, double signed_vol, double vol) {
        c_tsv_ += signed_vol, c_tv_ += vol, c_tn_ += 1;
        Trd r{ts, c_tsv_, c_tv_, c_tn_};
        if (!trd_.empty() && trd_.back().ts == ts)
            trd_.back() = r;
        else
            trd_.push_back(r);
        while (trd_.size() >= 2 && trd_[1].ts <= ts - kMaxLookbackMs - 1000) trd_.pop_front();
    }

    // ---- decision at time t (all events <= t applied) ---------------------------------
    void compute(int64_t t, Decision& d) const {
        double* x = d.x.data();
        const Upd* now = asof(upd_, t);
        if (!now) {  // before the first book message: only trade flow is defined (as in features.py)
            d.x.fill(kNaN);
            const Trd* tq = asof(trd_, t);
            Trd tc = tq ? *tq : Trd{0, 0, 0, 0};
            int L3[3] = {1, 5, 30};
            for (int j = 0; j < 3; ++j) {
                const Trd* p = asof(trd_, t - 1000LL * L3[j]);
                Trd q = p ? *p : Trd{0, 0, 0, 0};
                d.x[14 + 6 * j + 1] = tc.c_tsv - q.c_tsv;
                d.x[14 + 6 * j + 2] = tc.c_tv - q.c_tv;
                d.x[14 + 6 * j + 3] = (double)(tc.c_tn - q.c_tn);
            }
            d.mid = kNaN, d.sigma = kNaN, d.stale = true;
            return;
        }
        const double mid = now->mid;
        const Trd tz{0, 0, 0, 0};
        const Trd* tn = asof(trd_, t);
        if (!tn) tn = &tz;
        auto U = [&](int L) { return asof(upd_, t - 1000LL * L); };
        auto T = [&](int L) {
            const Trd* p = asof(trd_, t - 1000LL * L);
            return p ? *p : tz;
        };
        int i = 0;
        for (int L : {1, 5, 10, 30, 60}) {
            const Upd* p = U(L);
            x[i++] = p ? 1e4 * (mid / p->mid - 1) : kNaN;
        }
        for (int L : {30, 300}) {
            const Upd* p = U(L);
            x[i++] = p ? std::sqrt(std::max((now->c_rv - p->c_rv) / L, 0.0)) : kNaN;
        }
        for (int L : {5, 30}) {
            const Upd* p = U(L);
            x[i++] = p ? now->c_moves - p->c_moves : kNaN;
        }
        x[i++] = (apx_[0] - bpx_[0]) / kTick;
        x[i++] = (bsz_[0] - asz_[0]) / (bsz_[0] + asz_[0]);
        x[i++] = std::log1p(bsz_[0]);
        x[i++] = std::log1p(asz_[0]);
        x[i++] = (double)(t - now->ts);
        const Upd* p1 = U(1);
        const Upd* p5 = U(5);
        const Upd* p30 = U(30);
        const Upd* pl[3] = {p1, p5, p30};
        for (int j = 0; j < 3; ++j) {
            const Upd* p = pl[j];
            Trd q = T(j == 0 ? 1 : j == 1 ? 5 : 30);
            x[i++] = p ? now->c_ofi[0] - p->c_ofi[0] : kNaN;
            x[i++] = tn->c_tsv - q.c_tsv;
            x[i++] = tn->c_tv - q.c_tv;
            x[i++] = (double)(tn->c_tn - q.c_tn);
            x[i++] = p ? bsz_[0] - p->bid_sz0 : kNaN;
            x[i++] = p ? asz_[0] - p->ask_sz0 : kNaN;
        }
        // --- scale-free depth, reused from E02 set
        for (int k = 1; k <= 4; ++k) x[i++] = (bsz_[k] - asz_[k]) / (bsz_[k] + asz_[k]);
        double cb = 0.0 + bsz_[0], ca = 0.0 + asz_[0];
        for (int k = 1; k < kLevels; ++k) {
            cb = cb + bsz_[k];
            ca = ca + asz_[k];
            if (k == 1 || k == 2 || k == 4 || k == 9) x[i++] = (cb - ca) / (cb + ca);
        }
        for (int j = 0; j < 3; ++j) x[i++] = (bdep_[j] - adep_[j]) / (bdep_[j] + adep_[j]);
        x[i++] = (bpx_[0] - bpx_[1]) / kTick;
        x[i++] = (apx_[1] - apx_[0]) / kTick;
        // --- n_: normalised multi-level OFI and 5 bp band changes
        double top5 = 0.0;
        for (int k = 0; k < 5; ++k) top5 = top5 + bsz_[k];
        for (int k = 0; k < 5; ++k) top5 = top5 + asz_[k];
        auto imb = [](double b, double a) { return (b - a) / (b + a); };
        for (const Upd* p : pl) {
            for (int k = 1; k < kOfiLevels; ++k) x[i++] = p ? (now->c_ofi[k] - p->c_ofi[k]) / top5 : kNaN;
            x[i++] = p ? bdep_[2] / p->bid_d5 - 1 : kNaN;
            x[i++] = p ? adep_[2] / p->ask_d5 - 1 : kNaN;
            x[i++] = p ? imb(bdep_[2], adep_[2]) - imb(p->bid_d5, p->ask_d5) : kNaN;
        }
        for (int j = 0; j < kNumFeatures; ++j)
            if (std::isnan(x[j])) x[j] = kNaN;  // canonical NaN (polars nulls)
        d.mid = mid;
        double rv300 = x[6], rv30 = x[5];
        double s = !std::isnan(rv300) ? rv300 : !std::isnan(rv30) ? rv30 : kSigmaFloor;
        d.sigma = std::max(s, kSigmaFloor) * std::sqrt(5.0);
        const Upd* pm = asof(upd_, t - kMaskBackMs);
        d.stale = !pm || now->c_bad != pm->c_bad;
    }

    int64_t last_book_ts() const { return upd_.empty() ? INT64_MIN : upd_.back().ts; }

   private:
    struct Upd {
        int64_t ts;
        double mid, c_rv, c_moves, c_bad;
        double c_ofi[kOfiLevels];
        double bid_d5, ask_d5, bid_sz0, ask_sz0;
    };
    struct Trd {
        int64_t ts;
        double c_tsv, c_tv;
        int64_t c_tn;
    };

    template <class R>
    static const R* asof(const std::deque<R>& h, int64_t q) {
        // last row with ts <= q
        size_t lo = 0, hi = h.size();
        while (lo < hi) {
            size_t m = (lo + hi) / 2;
            if (h[m].ts <= q)
                lo = m + 1;
            else
                hi = m;
        }
        return lo == 0 ? nullptr : &h[lo - 1];
    }

    // Cont-style order-flow increment for one level (features.py::_ofi), NaN -> 0 per side.
    static double ofi(double px, double sz, double p0, double q0, bool bid) {
        double e;
        if (bid)
            e = (px >= p0 ? sz : 0.0) - (px <= p0 ? q0 : 0.0);
        else
            e = -((px <= p0 ? sz : 0.0) - (px >= p0 ? q0 : 0.0));
        return std::isnan(e) ? 0.0 : e;
    }

    std::deque<Upd> upd_;
    std::deque<Trd> trd_;
    double bpx_[kLevels], bsz_[kLevels], apx_[kLevels], asz_[kLevels];
    double pbpx_[kOfiLevels], pbsz_[kOfiLevels], papx_[kOfiLevels], pasz_[kOfiLevels];
    double bdep_[3], adep_[3];
    double c_rv_ = 0, c_moves_ = 0, c_bad_ = 0, c_ofi_[kOfiLevels] = {0, 0, 0, 0, 0};
    double c_tsv_ = 0, c_tv_ = 0;
    int64_t c_tn_ = 0;
    double prev_mid_ = kNaN;
    int64_t prev_ts_ = 0;
    bool have_prev_ = false;
};

}  // namespace vc
