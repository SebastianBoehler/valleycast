// Minimal parser for Bybit ob200 JSON lines:
// {"topic":..,"ts":N,"type":"snapshot"|"delta","data":{"s":..,"b":[["px","sz"],..],"a":[..],"u":N,"seq":N},"cts":N}
// Specialised on purpose: no allocation, one pass, ~1 us per delta.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace vc {

struct Msg {
    int64_t ts = 0, u = 0, cts = 0;
    bool snapshot = false;
    const char* b = nullptr;  // points at '[' of the bid array
    const char* a = nullptr;
};

inline const char* find(std::string_view s, const char* key) {
    auto p = s.find(key);
    return p == std::string_view::npos ? nullptr : s.data() + p + std::strlen(key);
}

inline const char* rfind(std::string_view s, const char* key) {
    auto p = s.rfind(key);
    return p == std::string_view::npos ? nullptr : s.data() + p + std::strlen(key);
}

inline int64_t parse_int(const char* p) {
    bool neg = *p == '-';
    if (neg) ++p;
    int64_t v = 0;
    while (*p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
    return neg ? -v : v;
}

inline bool parse_msg(std::string_view line, Msg& m) {
    const char* p = find(line, "\"ts\":");
    if (!p) return false;
    m.ts = parse_int(p);
    const char* t = find(line, "\"type\":\"");
    if (!t) return false;
    m.snapshot = t[0] == 's';
    m.b = find(line, "\"b\":");
    m.a = find(line, "\"a\":");
    const char* u = rfind(line, "\"u\":");  // trailing keys: search from the end
    if (!m.b || !m.a || !u) return false;
    m.u = parse_int(u);
    const char* c = rfind(line, "\"cts\":");
    m.cts = c ? parse_int(c) : m.ts;
    return true;
}

// Calls f(px, sz) for each ["px","sz"] pair of the array starting at p ('[').
template <class F>
inline void for_each_level(const char* p, F&& f) {
    if (*p != '[') return;
    ++p;
    while (*p == '[') {
        ++p;  // at '"'
        char* end;
        double px = std::strtod(p + 1, &end);
        p = end + 1;              // past closing quote
        p = std::strchr(p, '"');  // opening quote of size
        double sz = std::strtod(p + 1, &end);
        p = end + 1;  // past quote
        while (*p != ']') ++p;
        ++p;  // past ']'
        if (*p == ',') ++p;
        f(px, sz);
    }
}

}  // namespace vc
