"""E25 pilot: attribution controls on day-ahead electricity prices
(docs/prereg/2026-12-13-xdomain-epf-pilot.md).

Open EPF benchmark (NP, PJM, FR, BE, DE). For each exogenous family: removal, inference-time
shuffle, placebo refits at lags 1/7/364 and a random non-weekly "far" donor; GBDT (5 seeds) and a
LEAR-style per-hour Lasso. Data: data/xdomain/epf/*.csv (hash-checked).

    uv run python experiments/e25_epf_pilot.py
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Lasso
from sklearn.metrics import roc_auc_score

SRC = Path("data/xdomain/epf")
OUT = Path("results")
MARKETS = ["NP", "PJM", "FR", "BE", "DE"]
SEEDS = [0, 1, 2, 3, 4]
N_TEST, N_VAL = 728, 182
N_BOOT, BLOCK = 4000, 7
LAGS = [1, 7, 364]
GB = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
ALPHAS = np.logspace(-4, 0, 13)


def check_hashes() -> None:
    want = dict(l.split()[::-1] for l in (SRC / "SHA256SUMS").read_text().splitlines())
    for f, h in want.items():
        assert hashlib.sha256((SRC / f).read_bytes()).hexdigest() == h, f


def load(m: str):
    df = pd.read_csv(SRC / f"{m}.csv")
    a = df.iloc[:, 1:].to_numpy(float)
    n = len(a) // 24
    a = a[: n * 24].reshape(n, 24, 3)  # day, hour, [price, x1, x2]
    days = pd.to_datetime(df.iloc[::24, 0].to_numpy()[:n])
    return a[:, :, 0], a[:, :, 1], a[:, :, 2], days, list(df.columns[2:4])


def donor_index(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Index of the donor day for each day (−1 where unavailable)."""
    d = np.arange(n)
    if kind.startswith("lag"):
        src = d - int(kind[3:])
    elif kind == "far":
        src = np.full(n, -1)
        for i in range(n):
            cand = [i - k for k in range(60, 401) if k % 7 and i - k >= 7]
            if cand:
                src[i] = rng.choice(cand)
    else:
        src = d
    return np.where(src >= 0, src, -1)


def family_block(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Family inputs for day d built from donor rows idx[d] (and idx[d]-1, idx[d]-7 for lags)."""
    n = len(X)
    out = np.full((n, 24, 4), np.nan)
    ok = idx >= 7
    i = idx[ok]
    out[ok, :, 0] = X[i]
    out[ok, :, 1] = X[i - 1]
    out[ok, :, 2] = X[i - 7]
    out[ok, :, 3] = X[i].mean(1, keepdims=True)
    return out


def base_block(P: np.ndarray, days) -> np.ndarray:
    n = len(P)
    out = np.full((n, 24, 9), np.nan)
    for j, L in enumerate((1, 2, 3, 7)):
        out[L:, :, j] = P[:-L]
    out[1:, :, 4] = P[:-1].mean(1, keepdims=True)
    out[1:, :, 5] = P[:-1].min(1, keepdims=True)
    out[1:, :, 6] = P[:-1].max(1, keepdims=True)
    out[:, :, 7] = np.arange(24)[None, :]
    out[:, :, 8] = np.asarray(days.day_of_week)[:, None]
    return out


def flat(*blocks):
    return np.concatenate(blocks, axis=2).reshape(-1, sum(b.shape[2] for b in blocks))


def fit_gbdt(Xtr, ytr, Xva, yva, seed):
    m = lgb.train({**GB, "seed": seed}, lgb.Dataset(Xtr, ytr), 5000, valid_sets=[lgb.Dataset(Xva, yva)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    return lambda X: m.predict(X, num_iteration=m.best_iteration)


def fit_lasso(Xtr, ytr, Xva, yva, hour_tr, hour_va):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    models = {}
    for h in range(24):
        a, b = hour_tr == h, hour_va == h
        best = None
        for al in ALPHAS:
            m = Lasso(alpha=al, max_iter=5000).fit((Xtr[a] - mu) / sd, ytr[a])
            e = np.abs(m.predict((Xva[b] - mu) / sd) - yva[b]).mean()
            if best is None or e < best[0]:
                best = (e, m)
        models[h] = best[1]

    def pred(X):
        hrs = X[:, 7].astype(int)
        out = np.empty(len(X))
        for h in range(24):
            k = hrs == h
            out[k] = models[h].predict((X[k] - mu) / sd)
        return out
    return pred


def block_boot(la: np.ndarray, lb: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    n = len(la)
    starts = rng.integers(0, n - BLOCK + 1, (N_BOOT, -(-n // BLOCK)))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :n]
    b = 1 - la[idx].mean(1) / lb[idx].mean(1)
    return {"skill": float(1 - la.mean() / lb.mean()), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "days_better": int((la < lb).sum()), "days": n}


def detect(Wf, Xreal, Xdon, tr, te):
    rng = np.random.default_rng(0)
    A, B = np.concatenate([Wf, Xreal], 1), np.concatenate([Wf, Xdon], 1)
    def mk(rows):
        rows = rng.permutation(rows)
        return np.vstack([A[rows], B[rows]]), np.r_[np.ones(len(rows)), np.zeros(len(rows))]
    cut = int(len(tr) * 0.8)
    Xt, yt = mk(tr[:cut]); Xv, yv = mk(tr[cut:]); Xs, ys = mk(te)
    m = lgb.train({**GB, "objective": "binary", "metric": "auc", "seed": 0}, lgb.Dataset(Xt, yt), 2000,
                  valid_sets=[lgb.Dataset(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return float(roc_auc_score(ys, m.predict(Xs, num_iteration=m.best_iteration)))


def run_market(mk: str) -> dict:
    P, X1, X2, days, names = load(mk)
    n = len(P)
    rng = np.random.default_rng(0)
    W = base_block(P, days)
    fams = {"x1": X1, "x2": X2}
    donors = {k: donor_index(n, k, rng) for k in ["real"] + [f"lag{L}" for L in LAGS] + ["far"]}
    first = 364 + 14  # every arm has its donors and lags from here on
    d_all = np.arange(first, n)
    d_te = d_all[-N_TEST:]
    d_va = d_all[-N_TEST - N_VAL:-N_TEST]
    d_tr = d_all[: -N_TEST - N_VAL]
    assert (donors["far"][d_all] >= 7).all()
    rows = lambda dd: (dd[:, None] * 24 + np.arange(24)[None, :]).ravel()  # noqa: E731
    r_tr, r_va, r_te = rows(d_tr), rows(d_va), rows(d_te)
    y = P.reshape(-1)
    Wf = W.reshape(-1, W.shape[2])
    blocks = {(f, k): family_block(X, donors[k]).reshape(-1, 4) for f, X in fams.items() for k in donors}
    hour = Wf[:, 7].astype(int)

    def design(spec):  # spec: {family: donor kind or None}
        return np.concatenate([Wf] + [blocks[(f, k)] for f, k in spec.items() if k is not None], 1)

    def day_mae(pred):
        e = np.abs(pred - y[r_te]).reshape(len(d_te), 24).mean(1)
        return e

    arms = {"full": {"x1": "real", "x2": "real"}}
    for f in fams:
        other = "x2" if f == "x1" else "x1"
        arms[f"rem-{f}"] = {f: None, other: "real"}
        for k in [f"lag{L}" for L in LAGS] + ["far"]:
            arms[f"{k}-{f}"] = {f: k, other: "real"}
    loss = {"gbdt": {}, "lasso": {}}
    preds_full = {}
    for name, spec in arms.items():
        D = design(spec)
        Ls = []
        for s in SEEDS:
            p = fit_gbdt(D[r_tr], y[r_tr], D[r_va], y[r_va], s)
            Ls.append(day_mae(p(D[r_te])))
            if name == "full":
                preds_full.setdefault("gbdt", []).append(p)
        loss["gbdt"][name] = np.mean(Ls, 0)
        p = fit_lasso(D[r_tr], y[r_tr], D[r_va], y[r_va], hour[r_tr], hour[r_va])
        loss["lasso"][name] = day_mae(p(D[r_te]))
        if name == "full":
            preds_full["lasso"] = [p]
    # inference-time shuffle: full models, family replaced by its lag-1 donor at test only
    for f in fams:
        other = "x2" if f == "x1" else "x1"
        D = design({f: "lag1", other: "real"} if f == "x1" else {"x1": "real", "x2": "lag1"})
        for lr in ("gbdt", "lasso"):
            loss[lr][f"shuf-{f}"] = np.mean([day_mae(p(D[r_te])) for p in preds_full[lr]], 0)
    res = {"names": dict(zip(fams, names)), "value": {}, "G": {}, "auc": {}}
    for lr in loss:
        for f in fams:
            for c in ["rem", "shuf"] + [f"lag{L}" for L in LAGS] + ["far"]:
                res["value"][f"{lr}/{f}/{c}"] = block_boot(loss[lr]["full"], loss[lr][f"{c}-{f}"])
            for c in [f"lag{L}" for L in LAGS] + ["far"]:
                res["G"][f"{lr}/{f}/{c}"] = block_boot(loss[lr][f"{c}-{f}"], loss[lr][f"rem-{f}"])
    for f in fams:
        for k in [f"lag{L}" for L in LAGS] + ["far"]:
            res["auc"][f"{f}/{k}"] = detect(Wf, blocks[(f, "real")], blocks[(f, k)], np.r_[r_tr, r_va], r_te)
    res["mae_full"] = {lr: float(loss[lr]["full"].mean()) for lr in loss}
    res["period"] = {"train": [str(days[d_tr[0]].date()), str(days[d_tr[-1]].date())],
                     "test": [str(days[d_te[0]].date()), str(days[d_te[-1]].date())]}
    return res


def main() -> None:
    t0 = time.perf_counter()
    check_hashes()
    out = {}
    for mk in MARKETS:
        out[mk] = run_market(mk)
        v = out[mk]["value"]
        for lr in ("gbdt", "lasso"):
            for f in ("x1", "x2"):
                print(mk, lr, f, out[mk]["names"][f], " ".join(
                    f"{c} {100 * v[f'{lr}/{f}/{c}']['skill']:+.1f}%" for c in ("rem", "shuf", "lag1", "lag7", "lag364", "far")), flush=True)
        print(mk, "auc", {k: round(a, 3) for k, a in out[mk]["auc"].items()}, f"{time.perf_counter() - t0:.0f}s", flush=True)
    # go/no-go
    cells, flips = [], 0
    for mk in MARKETS:
        for f in ("x1", "x2"):
            for lr in ("gbdt", "lasso"):
                vr = out[mk]["value"][f"{lr}/{f}/rem"]["skill"]
                for c in ("shuf", "lag1", "lag7", "lag364", "far"):
                    vc = out[mk]["value"][f"{lr}/{f}/{c}"]["skill"]
                    if vr > 0 and (vc <= 0 or vc < 0.5 * vr or vc > 2 * vr):
                        cells.append(f"{mk}/{f}/{lr}/{c}")
    cell_flip = {f"{mk}/{f}" for mk in MARKETS for f in ("x1", "x2") if any(c.startswith(f"{mk}/{f}/") for c in cells)}
    # P4: |value(lag) - value(rem)| in GBDT vs G in Lasso, and vice versa, over market x family x donor
    a, b = [], []
    for mk in MARKETS:
        for f in ("x1", "x2"):
            for c in ("lag1", "lag7", "lag364", "far"):
                for la, lb in (("gbdt", "lasso"), ("lasso", "gbdt")):
                    v = out[mk]["value"]
                    a.append(abs(v[f"{la}/{f}/{c}"]["skill"] - v[f"{la}/{f}/rem"]["skill"]))
                    b.append(out[mk]["G"][f"{lb}/{f}/{c}"]["skill"])
    rho = spearmanr(a, b).statistic
    rng = np.random.default_rng(0)
    a, b = np.array(a), np.array(b)
    boots = [spearmanr(a[i], b[i]).statistic for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
    go = {"flip_cells": sorted(cells), "market_family_cells_flipped": sorted(cell_flip),
          "rule1": len(cell_flip) >= 3, "P4_spearman": float(rho),
          "P4_ci95": [float(np.nanquantile(boots, .025)), float(np.nanquantile(boots, .975))]}
    go["P4"] = go["P4_ci95"][0] > 0 and rho > 0
    go["go"] = go["rule1"] or go["P4"]
    out["go_no_go"] = go
    out["meta"] = {"experiment": "e25_epf_pilot", "prereg": "docs/prereg/2026-12-13-xdomain-epf-pilot.md",
                   "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "seeds": SEEDS,
                   "source": "zenodo.org/records/4624805", "n_test_days": N_TEST, "n_val_days": N_VAL}
    OUT.mkdir(exist_ok=True)
    (OUT / "e25_epf_pilot.json").write_text(json.dumps(out, indent=2) + "\n")
    print("go/no-go:", json.dumps(go, indent=1))
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
