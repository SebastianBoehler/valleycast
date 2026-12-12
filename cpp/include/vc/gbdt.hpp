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

// Nine decile boosters (q10 … q90) trained on z = y / sigma.
class DecileModel {
   public:
    DecileModel(const std::string& dir, const std::vector<std::string>& engine_order) {
        for (int q = 10; q < 100; q += 10) {
            models_.emplace_back(dir + "/q" + std::to_string(q) + ".txt");
            models_.back().remap(engine_order);
        }
    }
    // Deciles of the 5 s mid change in bp, sorted (repairs crossing like metrics.summarize).
    void predict_bp(const double* x, double sigma, double* out) const {
        for (int k = 0; k < 9; ++k) out[k] = models_[k].predict(x);
        std::sort(out, out + 9);
        for (int k = 0; k < 9; ++k) out[k] *= sigma;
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
