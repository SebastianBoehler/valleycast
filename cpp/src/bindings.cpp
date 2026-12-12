// pybind11 bindings: research access to the same code path the deployable engine runs.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "vc/features.hpp"
#include "vc/gbdt.hpp"
#include "vc/io.hpp"

namespace py = pybind11;
using namespace vc;

using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using I64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

// Full-depth replay, one row per applied message (like replay.py), plus visible reach per side.
static py::dict replay_book(const std::string& zip, std::vector<double> bands_bps, int64_t max_messages) {
    std::vector<int64_t> ts;
    std::vector<int16_t> flags;
    std::vector<double> lv[4], dep[2], reach[2], nlev[2];
    const int nb = (int)bands_bps.size();
    std::vector<double> frac(nb);
    for (int j = 0; j < nb; ++j) frac[j] = bands_bps[j] * 1e-4;
    Replayer rep;
    Msg m;
    int64_t n = 0;
    std::vector<double> tmp(nb);
    for_each_line("unzip -p " + quote(zip), [&](std::string_view line) {
        if (max_messages >= 0 && n >= max_messages) return;
        if (!parse_msg(line, m)) throw std::runtime_error("bad message");
        int f = rep.apply(m);
        if (f < 0) return;
        ++n;
        ts.push_back(m.ts);
        flags.push_back((int16_t)f);
        const auto& b = rep.book.bid; const auto& a = rep.book.ask;
        for (int k = 0; k < kLevels; ++k) {
            lv[0].push_back(k < (int)b.size() ? b[k].px : kNaN);
            lv[1].push_back(k < (int)b.size() ? b[k].sz : kNaN);
            lv[2].push_back(k < (int)a.size() ? a[k].px : kNaN);
            lv[3].push_back(k < (int)a.size() ? a[k].sz : kNaN);
        }
        double mid = rep.book.mid();
        bool ok = !b.empty() && !a.empty();
        if (ok) Book::bands(rep.book.bid, mid, frac.data(), nb, tmp.data());
        for (int j = 0; j < nb; ++j) dep[0].push_back(ok ? tmp[j] : kNaN);
        if (ok) Book::bands(rep.book.ask, mid, frac.data(), nb, tmp.data());
        for (int j = 0; j < nb; ++j) dep[1].push_back(ok ? tmp[j] : kNaN);
        reach[0].push_back(ok ? 1e4 * (mid - b.deepest().px) / mid : kNaN);
        reach[1].push_back(ok ? 1e4 * (a.deepest().px - mid) / mid : kNaN);
        nlev[0].push_back((double)b.size());
        nlev[1].push_back((double)a.size());
    });
    auto arr2 = [](std::vector<double>& v, size_t rows, size_t cols) {
        py::array_t<double> a({rows, cols});
        std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(double));
        return a;
    };
    size_t r = ts.size();
    py::dict d;
    d["ts"] = py::array_t<int64_t>(r, ts.data());
    d["flags"] = py::array_t<int16_t>(r, flags.data());
    const char* names[4] = {"bid_px", "bid_sz", "ask_px", "ask_sz"};
    for (int i = 0; i < 4; ++i) d[names[i]] = arr2(lv[i], r, kLevels);
    d["bid_depth"] = arr2(dep[0], r, nb);
    d["ask_depth"] = arr2(dep[1], r, nb);
    d["reach_bid_bp"] = py::array_t<double>(r, reach[0].data());
    d["reach_ask_bp"] = py::array_t<double>(r, reach[1].data());
    d["n_bid"] = py::array_t<double>(r, nlev[0].data());
    d["n_ask"] = py::array_t<double>(r, nlev[1].data());
    return d;
}

// Features at sorted origins: apply every book message / trade with ts <= origin, then compute.
static py::tuple features(const std::string& zip, const std::string& trades_gz, I64 origins) {
    auto o = origins.unchecked<1>();
    auto trades = read_trades(trades_gz);
    py::array_t<double> X({(size_t)o.shape(0), (size_t)kNumFeatures});
    py::array_t<double> mid(o.shape(0)), sigma(o.shape(0));
    py::array_t<bool> stale(o.shape(0));
    auto x = X.mutable_unchecked<2>();
    Replayer rep;
    FeatureEngine fe;
    Decision d;
    size_t it = 0, io = 0;
    auto emit_until = [&](int64_t t) {  // decisions for origins < t (all events < t applied)
        while (io < (size_t)o.shape(0) && o(io) < t) {
            while (it < trades.size() && trades[it].ts <= o(io)) {
                fe.on_trade(trades[it].ts, trades[it].signed_vol, trades[it].vol);
                ++it;
            }
            fe.compute(o(io), d);
            for (int j = 0; j < kNumFeatures; ++j) x(io, j) = d.x[j];
            mid.mutable_at(io) = d.mid;
            sigma.mutable_at(io) = d.sigma;
            stale.mutable_at(io) = d.stale;
            ++io;
        }
    };
    Msg m;
    for_each_line("unzip -p " + quote(zip), [&](std::string_view line) {
        if (!parse_msg(line, m)) throw std::runtime_error("bad message");
        emit_until(m.ts);  // origins strictly before this message see the book as it was
        while (it < trades.size() && trades[it].ts <= m.ts) {
            fe.on_trade(trades[it].ts, trades[it].signed_vol, trades[it].vol);
            ++it;
        }
        int f = rep.apply(m);
        if (f >= 0) fe.on_book(m.ts, f, rep.book);
    });
    emit_until(INT64_MAX);
    return py::make_tuple(X, mid, sigma, stale);
}

PYBIND11_MODULE(vcengine, mod) {
    mod.doc() = "valleycast C++ engine: ob200 replay, streaming B1/B2n features, LightGBM deciles";
    mod.def("feature_names", &feature_names);
    mod.def("replay_book", &replay_book, py::arg("zip"),
            py::arg("bands_bps") = std::vector<double>{1, 2, 5, 10, 25, 50, 100}, py::arg("max_messages") = -1);
    mod.def("features", &features, py::arg("zip"), py::arg("trades_gz"), py::arg("origins"));
    auto bind = [&](auto cls) {
        using M = typename decltype(cls)::type;
        if constexpr (std::is_same_v<M, CompiledDeciles>)
            cls.def(py::init([](const std::string& dir, int max_trees) { return new M(dir, feature_names(), max_trees); }),
                    py::arg("dir"), py::arg("max_trees") = 0);
        else
            cls.def(py::init([](const std::string& dir) { return new M(dir, feature_names()); }));
        cls.def("num_trees", &M::num_trees)
            .def("predict_z", [](const M& m, F64 X) {
                auto x = X.unchecked<2>();
                if (x.shape(1) != kNumFeatures) throw std::runtime_error("X must have 66 engine-order columns");
                py::array_t<double> out({(size_t)x.shape(0), (size_t)9});
                auto w = out.mutable_unchecked<2>();
                for (py::ssize_t i = 0; i < x.shape(0); ++i) m.predict_z(x.data(i, 0), w.mutable_data(i, 0));
                return out;
            });
    };
    bind(py::class_<CompiledDeciles>(mod, "DecileModel", "Compiled 9-decile LightGBM evaluator (production path)"));
    bind(py::class_<DecileModel>(mod, "ReferenceDecileModel", "Straightforward tree walk, for tests"));
}
