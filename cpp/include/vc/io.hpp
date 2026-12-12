// Offline inputs: Bybit ob200 .zip archives (via `unzip -p`) and trades .csv.gz (via `gzip -dc`).
// Only used for research replay and benchmarks; a live deployment feeds the same structs from
// the websocket instead.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "parse.hpp"

namespace vc {

struct Trade {
    int64_t ts;
    double signed_vol, vol;
};

template <class F>
inline void for_each_line(const std::string& cmd, F&& f) {
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) throw std::runtime_error("popen failed: " + cmd);
    char* buf = nullptr;
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&buf, &cap, p)) > 0) {
        if (buf[n - 1] == '\n') buf[--n] = 0;
        if (n) f(std::string_view(buf, (size_t)n));
    }
    free(buf);
    if (pclose(p) != 0) throw std::runtime_error("command failed: " + cmd);
}

inline std::string quote(const std::string& s) { return "'" + s + "'"; }

inline std::vector<std::string> read_book_lines(const std::string& zip) {
    std::vector<std::string> out;
    out.reserve(1 << 20);
    for_each_line("unzip -p " + quote(zip), [&](std::string_view l) { out.emplace_back(l); });
    return out;
}

// Columns located by header name: timestamp, volume, side.
inline std::vector<Trade> read_trades(const std::string& csv_gz) {
    std::vector<Trade> out;
    int its = -1, ivol = -1, iside = -1;
    bool header = true;
    for_each_line("gzip -dc " + quote(csv_gz), [&](std::string_view l) {
        std::vector<std::string_view> c;
        size_t s = 0;
        for (size_t i = 0; i <= l.size(); ++i)
            if (i == l.size() || l[i] == ',') {
                c.push_back(l.substr(s, i - s));
                s = i + 1;
            }
        if (header) {
            for (size_t i = 0; i < c.size(); ++i) {
                if (c[i] == "timestamp") its = (int)i;
                if (c[i] == "volume") ivol = (int)i;
                if (c[i] == "side") iside = (int)i;
            }
            if (its < 0 || ivol < 0 || iside < 0) throw std::runtime_error("unexpected trades header");
            header = false;
            return;
        }
        std::string ts(c[its]), v(c[ivol]);
        double vol = std::strtod(v.c_str(), nullptr);
        int64_t t = (int64_t)std::strtod(ts.c_str(), nullptr);  // integer ms, sometimes written as float
        out.push_back(Trade{t, c[iside] == "buy" ? vol : -vol, vol});
    });
    std::stable_sort(out.begin(), out.end(), [](const Trade& a, const Trade& b) { return a.ts < b.ts; });
    return out;
}

}  // namespace vc
