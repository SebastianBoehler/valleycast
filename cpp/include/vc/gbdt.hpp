// Dependency-free evaluator for LightGBM text models (numerical splits only), bit-compatible with
// LightGBM's Tree::NumericalDecision: NaN handling via missing_type, default_left, `<=` threshold.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vc {

class Gbdt {
   public:
    explicit Gbdt(const std::string& path) { load(path); }

    // x is indexed by *model* feature order (see remap()).
    double predict(const double* x) const {
        double s = 0.0;
        for (const Tree& t : trees_) s += t.eval(x);
        return s;
    }

    const std::vector<std::string>& feature_names() const { return names_; }
    size_t num_trees() const { return trees_.size(); }

    // Rewrite split features so predict() can read an input laid out in `order` directly.
    void remap(const std::vector<std::string>& order) {
        std::unordered_map<std::string, int> pos;
        for (size_t i = 0; i < order.size(); ++i) pos[order[i]] = (int)i;
        std::vector<int> m(names_.size());
        for (size_t i = 0; i < names_.size(); ++i) {
            auto it = pos.find(names_[i]);
            if (it == pos.end()) throw std::runtime_error("model feature not provided: " + names_[i]);
            m[i] = it->second;
        }
        for (Tree& t : trees_)
            for (auto& n : t.nodes) n.feature = m[n.feature];
    }

    friend class CompiledDeciles;

   private:
    struct Node {
        double threshold;
        int32_t feature;
        int32_t left, right;  // < 0: leaf ~index
        uint8_t missing;      // 0 none, 1 zero, 2 nan
        bool default_left;
    };
    struct Tree {
        std::vector<Node> nodes;
        std::vector<double> leaf;
        double eval(const double* x) const {
            if (nodes.empty()) return leaf[0];
            int n = 0;
            while (n >= 0) {
                const Node& d = nodes[n];
                double f = x[d.feature];
                if (std::isnan(f) && d.missing != 2) f = 0.0;
                if ((d.missing == 1 && f >= -1e-35f && f <= 1e-35f) || (d.missing == 2 && std::isnan(f)))
                    n = d.default_left ? d.left : d.right;
                else
                    n = f <= d.threshold ? d.left : d.right;
            }
            return leaf[~n];
        }
    };

    template <class T>
    static std::vector<T> parse_list(const std::string& v) {
        std::vector<T> out;
        std::istringstream ss(v);
        std::string tok;
        while (ss >> tok) {
            if constexpr (std::is_same_v<T, double>)
                out.push_back(std::strtod(tok.c_str(), nullptr));
            else
                out.push_back((T)std::stoll(tok));
        }
        return out;
    }

    void load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::string line;
        std::unordered_map<std::string, std::string> kv;
        bool in_tree = false;
        auto flush = [&] {
            if (!in_tree) return;
            Tree t;
            int nl = std::stoi(kv.at("num_leaves"));
            t.leaf = parse_list<double>(kv.at("leaf_value"));
            if (nl > 1) {
                auto sf = parse_list<int>(kv.at("split_feature"));
                auto th = parse_list<double>(kv.at("threshold"));
                auto dt = parse_list<int>(kv.at("decision_type"));
                auto lc = parse_list<int>(kv.at("left_child"));
                auto rc = parse_list<int>(kv.at("right_child"));
                for (size_t i = 0; i < sf.size(); ++i) {
                    if (dt[i] & 1) throw std::runtime_error("categorical splits not supported");
                    t.nodes.push_back(Node{th[i], sf[i], lc[i], rc[i], (uint8_t)((dt[i] >> 2) & 3), (dt[i] & 2) != 0});
                }
            }
            trees_.push_back(std::move(t));
            kv.clear();
        };
        while (std::getline(f, line)) {
            if (line.rfind("Tree=", 0) == 0) {
                flush();
                in_tree = true;
                continue;
            }
            if (line == "end of trees") {
                flush();
                in_tree = false;
                break;
            }
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = line.substr(0, eq), v = line.substr(eq + 1);
            if (!in_tree && k == "feature_names") {
                std::istringstream ss(v);
                std::string tok;
                while (ss >> tok) names_.push_back(tok);
            } else if (in_tree) {
                kv[k] = v;
            }
        }
        flush();
        if (trees_.empty()) throw std::runtime_error("no trees in " + path);
    }

    std::vector<std::string> names_;
    std::vector<Tree> trees_;
};

// Nine decile boosters (q10 … q90) trained on z = y / sigma, compiled for low latency.
//
// Every split "x <= t" is rewritten as "rank(x) <= rank(t)", where rank(x) = number of distinct
// thresholds (of that feature, over all nine models) strictly below x. This is exactly
// equivalent for every x, so decisions — and therefore outputs — are identical to LightGBM, but
// a node shrinks to 8 bytes and all trees live in one contiguous array (~4 MB instead of ~11 MB
// of scattered vectors). Features are ranked once per decision and shared by the nine models.
class CompiledDeciles {
   public:
    // max_trees > 0 keeps the first max_trees trees of each decile model (= a k-round training cap).
    CompiledDeciles(const std::string& dir, const std::vector<std::string>& engine_order, int max_trees = 0) {
        std::vector<Gbdt> models;
        for (int q = 10; q < 100; q += 10) {
            models.emplace_back(dir + "/q" + std::to_string(q) + ".txt");
            models.back().remap(engine_order);
            if (max_trees > 0 && (int)models.back().trees_.size() > max_trees) models.back().trees_.resize(max_trees);
        }
        nf_ = (int)engine_order.size();
        thr_.assign(nf_, {});
        for (auto& m : models)
            for (auto& t : m.trees_)
                for (auto& n : t.nodes) thr_[n.feature].push_back(n.threshold);
        for (auto& v : thr_) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            if (v.size() > 65535) throw std::runtime_error("too many thresholds for 16-bit ranks");
        }
        for (auto& m : models) {
            Model cm;
            cm.tree_begin = (uint32_t)trees_.size();
            for (auto& t : m.trees_) {
                Tree ct{(uint32_t)nodes_.size(), (uint32_t)leaves_.size()};
                if (t.nodes.size() > 32767 || t.leaf.size() > 32767) throw std::runtime_error("tree too large");
                for (auto& n : t.nodes) {
                    const auto& v = thr_[n.feature];
                    uint16_t r = (uint16_t)(std::lower_bound(v.begin(), v.end(), n.threshold) - v.begin());
                    if (n.feature > 1023) throw std::runtime_error("too many features");
                    uint16_t meta = (uint16_t)(n.feature | (n.missing << 10) | (n.default_left ? 1 << 12 : 0));
                    nodes_.push_back(Node8{meta, r, (int16_t)n.left, (int16_t)n.right});
                }
                for (double l : t.leaf) leaves_.push_back(l);
                ct.single = t.nodes.empty();
                ct.depth = (uint16_t)depth(t.nodes, 0);
                trees_.push_back(ct);
            }
            cm.tree_end = (uint32_t)trees_.size();
            models_.push_back(cm);
        }
        codes_.resize(nf_);
    }

    template <class N>
    static int depth(const std::vector<N>& nodes, int n) {
        if (n < 0 || nodes.empty()) return 0;
        return 1 + std::max(depth(nodes, nodes[n].left), depth(nodes, nodes[n].right));
    }

    size_t num_trees() const { return trees_.size(); }

    // z-quantiles for the selected models (default all nine), written to out[k] for k in sel.
    void predict_z(const double* x, double* out, const int* sel = nullptr, int nsel = 9) const {
        rank(x);
        for (int j = 0; j < nsel; ++j) {
            int k = sel ? sel[j] : j;
            const Model& m = models_[k];
            double s = 0.0;
            // G trees walked in lockstep with branch-free steps, so their dependent loads overlap;
            // leaf values are then added in the original tree order (bit-identical sum).
            constexpr int G = 16;
            for (uint32_t t0 = m.tree_begin; t0 < m.tree_end; t0 += G) {
                int g = (int)std::min<uint32_t>(G, m.tree_end - t0);
                int n[G];
                int dmax = 0;
                for (int i = 0; i < g; ++i) {
                    const Tree& t = trees_[t0 + i];
                    n[i] = t.single ? ~0 : 0;
                    dmax = std::max<int>(dmax, t.depth);
                }
                for (int d = 0; d < dmax; ++d)
                    for (int i = 0; i < g; ++i) n[i] = step(trees_[t0 + i], n[i]);
                for (int i = 0; i < g; ++i) s += leaves_[trees_[t0 + i].leaf0 + ~n[i]];
            }
            out[k] = s;
        }
    }
    void predict_bp(const double* x, double sigma, double* out) const {
        predict_z(x, out);
        std::sort(out, out + 9);
        for (int k = 0; k < 9; ++k) out[k] *= sigma;
    }

   private:
    struct Node8 {
        uint16_t meta;  // feature (10 bits) | missing type << 10 (2 bits) | default_left << 12
        uint16_t rank;
        int16_t left, right;
    };
    struct Tree {
        uint32_t node0, leaf0;
        bool single = false;
        uint16_t depth = 0;
    };
    struct Model {
        uint32_t tree_begin, tree_end;
    };
    struct Code {
        uint16_t rank;  // rank of x (NaN treated as 0.0, as LightGBM does unless missing type is NaN)
        uint8_t nan, zero;
    };

    void rank(const double* x) const {
        for (int f = 0; f < nf_; ++f) {
            double v = x[f];
            bool nan = std::isnan(v);
            if (nan) v = 0.0;
            const auto& t = thr_[f];
            codes_[f] = Code{(uint16_t)(std::lower_bound(t.begin(), t.end(), v) - t.begin()), (uint8_t)nan,
                             (uint8_t)(v >= -1e-35f && v <= 1e-35f)};
        }
    }

    // one branch-free step; a leaf (n < 0) stays put
    inline int step(const Tree& t, int n) const {
        const Node8& d = nodes_[t.node0 + (n < 0 ? 0 : n)];
        const Code& c = codes_[d.meta & 1023];
        int miss = (d.meta >> 10) & 3;
        bool dflt = (miss == 2 && c.nan) | (miss == 1 && c.zero);
        bool go_left = dflt ? ((d.meta >> 12) & 1) : (c.rank <= d.rank);
        int nx = go_left ? d.left : d.right;
        return n < 0 ? n : nx;
    }

    double eval(const Tree& t) const {
        const double* leaf = leaves_.data() + t.leaf0;
        if (t.single) return leaf[0];
        const Node8* nd = nodes_.data() + t.node0;
        int n = 0;
        while (n >= 0) {
            const Node8& d = nd[n];
            const Code& c = codes_[d.meta & 1023];
            int miss = (d.meta >> 10) & 3;
            bool dflt = (miss == 2 && c.nan) || (miss == 1 && c.zero);
            n = dflt ? ((d.meta >> 12) & 1 ? d.left : d.right) : (c.rank <= d.rank ? d.left : d.right);
        }
        return leaf[~n];
    }

    int nf_ = 0;
    std::vector<std::vector<double>> thr_;
    std::vector<Node8> nodes_;
    std::vector<double> leaves_;
    std::vector<Tree> trees_;
    std::vector<Model> models_;
    mutable std::vector<Code> codes_;
};

// Reference (uncompiled) evaluator, kept for tests.
class DecileModel {
   public:
    DecileModel(const std::string& dir, const std::vector<std::string>& engine_order) {
        for (int q = 10; q < 100; q += 10) {
            models_.emplace_back(dir + "/q" + std::to_string(q) + ".txt");
            models_.back().remap(engine_order);
        }
    }
    void predict_z(const double* x, double* out) const {
        for (int k = 0; k < 9; ++k) out[k] = models_[k].predict(x);
    }
    size_t num_trees() const {
        size_t n = 0;
        for (auto& m : models_) n += m.num_trees();
        return n;
    }

   private:
    std::vector<Gbdt> models_;
};

}  // namespace vc
