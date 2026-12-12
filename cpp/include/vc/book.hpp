// L2 order book for Bybit spot ob200 (snapshot + delta), mirroring src/valleycast/replay.py.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace vc {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int kLevels = 10;
constexpr int64_t kStallMs = 1000;

enum Flag : int { kReset = 1, kGap = 2, kStall = 4, kCrossed = 8, kThin = 16 };

struct Level {
    double px, sz;
    uint64_t seq;  // insertion order, as in the Python dict the research replay uses
};

// numpy's pairwise summation (np.add.reduce on a contiguous float64 array), so band sums match
// the research pipeline bit for bit.
inline double pairwise_sum(const double* a, size_t n) {
    if (n < 8) {
        double r = 0.0;
        for (size_t i = 0; i < n; ++i) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// One side of the book. ob200 keeps <= ~200 levels, so a flat vector with binary search beats a
// tree. It is stored worst-first (best level at the back), so the frequent inserts and deletes
// near the touch move only a few elements. Index with s[k] = k-th best level.
template <bool IsBid>
struct Side {
    std::vector<Level> lv;  // worst ... best
    uint64_t next_seq = 0;
    Side() { lv.reserve(512); }

    static bool worse(double a, double b) { return IsBid ? a < b : a > b; }
    size_t size() const { return lv.size(); }
    bool empty() const { return lv.empty(); }
    const Level& operator[](size_t k) const { return lv[lv.size() - 1 - k]; }
    const Level& deepest() const { return lv.front(); }

    void clear() {
        lv.clear();
        next_seq = 0;
    }

    void set(double px, double sz) {
        auto it = std::lower_bound(lv.begin(), lv.end(), px,
                                   [](const Level& l, double p) { return worse(l.px, p); });
        bool found = it != lv.end() && it->px == px;
        if (sz == 0.0) {
            if (found) lv.erase(it);
        } else if (found) {
            it->sz = sz;
        } else {
            lv.insert(it, Level{px, sz, next_seq++});
        }
    }
};

struct Book {
    Side<true> bid;
    Side<false> ask;

    double mid() const {
        if (bid.empty() || ask.empty()) return kNaN;
        return 0.5 * (bid[0].px + ask[0].px);
    }

    // Cumulative resting size within each band (fraction of mid, ascending), same rule as
    // replay.py: a level counts if (mid - px) / mid <= frac (bids) or (px - mid) / mid <= frac
    // (asks); summed in dict insertion order with numpy's pairwise sum.
    template <bool IsBid>
    static void bands(const Side<IsBid>& s, double mid, const double* frac, int nb, double* out) {
        struct In {
            uint64_t seq;
            double sz, d;
        };
        thread_local std::vector<In> in;
        thread_local std::vector<double> buf;
        in.clear();
        for (auto it = s.lv.rbegin(); it != s.lv.rend(); ++it) {  // best first
            const Level& l = *it;
            double d = IsBid ? (mid - l.px) / mid : (l.px - mid) / mid;
            if (d > frac[nb - 1]) break;  // sorted best-first, so distance only grows
            in.push_back({l.seq, l.sz, d});
        }
        std::sort(in.begin(), in.end(), [](const In& a, const In& b) { return a.seq < b.seq; });
        for (int j = 0; j < nb; ++j) {
            buf.clear();
            for (const In& x : in)
                if (x.d <= frac[j]) buf.push_back(x.sz);
            out[j] = pairwise_sum(buf.data(), buf.size());
        }
    }
};

}  // namespace vc
