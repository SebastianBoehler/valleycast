"""E20: attribution audit within one learner (docs/prereg/2026-12-13-attribution-audit.md).

GBDT, split R, E04 features. For each family X in {depth, touch, trades}: removal, lag-1 and lag-2
previous-day placebos, and a state-matched previous-day donor. Size (lag1 vs lag2), power (touch)
and donor detectability (AUC of aligned vs donor rows).

Fits are cached in data/forecasts/e20/<arm>_s<seed>.npz, so the script resumes.

    uv run python experiments/e20_attribution.py
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from valleycast import splits
from valleycast.features import add_sigma, feature_set_b2n, feature_sets
from valleycast.gbdt import PARAMS, fit_quantiles, predict
from valleycast.metrics import QUANTILES, pinball

DATA = Path("data")
FEAT = DATA / "features" / "e04"
CACHE = DATA / "forecasts" / "e20"
OUT = Path("results")
SEEDS = [0, 1, 2]
N_BOOT, BOOT_SEED = 4000, 0
TR = [d for d in splits.TRAIN_R if d >= date(2026, 9, 2)]
CA, TE = splits.CALIB_R, splits.TEST_R
TOUCH = ["spread_ticks", "l1_imb", "l1_log_bid", "l1_log_ask", "book_age_ms"] + \
    [f"{p}_{w}" for p in ("ofi0", "l1_bid_chg", "l1_ask_chg") for w in ("1s", "5s", "30s")]
TRADES = [f"{p}_{w}" for p in ("tsv", "tv", "tn") for w in ("1s", "5s", "30s")]
MATCH_VARS = {"depth": ["rv_30s", "tn_5s", "l1_imb", "spread_ticks"], "touch": ["rv_30s", "tn_5s"],
              "trades": ["rv_30s", "l1_imb", "spread_ticks"]}
BINS = {"rv_30s": 5, "tn_5s": 3, "l1_imb": 3}


def load(kind: str, days: list[date]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(FEAT / kind / f"{d.isoformat()}.parquet") for d in days])


class Donors:
    """All feature rows by day (train_prev, train, cal, test), for donors from earlier days only."""

    def __init__(self, frames: list[pl.DataFrame]):
        src = pl.concat(frames, how="vertical_relaxed").with_columns(tod=pl.col("ts") % 86_400_000)
        self.by_day = {d: g.sort("ts") for (d,), g in src.group_by("day")}

    def lag(self, df: pl.DataFrame, cols: list[str], k: int) -> pl.DataFrame:
        out = []
        for d in sorted(df["day"].unique().to_list()):
            donor = (date.fromisoformat(d) - timedelta(days=k)).isoformat()
            assert donor in self.by_day, f"no lag-{k} donor for {d}"
            g = df.filter(pl.col("day") == d).sort("ts").with_columns(tod=pl.col("ts") % 86_400_000)
            j = g.drop(cols).join_asof(self.by_day[donor].select("tod", *cols), on="tod", strategy="backward")
            out.append(j.select(df.columns))
        return pl.concat(out)

    def matched(self, df: pl.DataFrame, cols: list[str], strat: list[str], edges: dict, seed: int = 0):
        """Each row gets X from a random row of the previous day in the same state stratum."""
        rng = np.random.default_rng(seed)
        out, fb = [], np.zeros(3, dtype=np.int64)
        for d in sorted(df["day"].unique().to_list()):
            donor = self.by_day[(date.fromisoformat(d) - timedelta(days=1)).isoformat()]
            g = df.filter(pl.col("day") == d).sort("ts")
            fine_r, coarse_r = stratum(g, strat, edges), stratum(g, ["rv_30s"], edges)
            fine_d, coarse_d = stratum(donor, strat, edges), stratum(donor, ["rv_30s"], edges)
            pick = np.full(g.height, -1, dtype=np.int64)
            for level, (sr, sd) in enumerate(((fine_r, fine_d), (coarse_r, coarse_d))):
                order = np.argsort(sd, kind="stable")
                keys, start, count = np.unique(sd[order], return_index=True, return_counts=True)
                need = pick < 0
                pos = np.searchsorted(keys, sr[need])
                pos_c = np.clip(pos, 0, len(keys) - 1)
                hit = (pos < len(keys)) & (keys[pos_c] == sr[need])
                u = rng.random(need.sum())
                idx = np.where(hit, order[start[pos_c] + (u * count[pos_c]).astype(np.int64).clip(0, None)], -1)
                pick[need] = idx
                fb[level] += int(hit.sum())
            miss = pick < 0
            pick[miss] = rng.integers(0, donor.height, miss.sum())
            fb[2] += int(miss.sum())
            vals = donor.select(cols)[pick]
            out.append(g.drop(cols).hstack(vals).select(df.columns))
        return pl.concat(out), {"fine": int(fb[0]), "coarse": int(fb[1]), "any": int(fb[2])}


def stratum(df: pl.DataFrame, vars_: list[str], edges: dict) -> np.ndarray:
    key = np.zeros(df.height, dtype=np.int64)
    for v in vars_:
        x = df[v].fill_null(0).to_numpy()
        b = (x > 1).astype(np.int64) if v == "spread_ticks" else np.searchsorted(edges[v], x, side="right")
        key = key * 16 + b
    return key


def fitpred(name, seed, fit, val, cols, frames):
    path = CACHE / f"{name}_s{seed}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in frames}
    t = time.perf_counter()
    bs = fit_quantiles(fit, val, cols, "z", QUANTILES, seed=seed)
    preds = {k: predict(bs, f, cols) for k, f in frames.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **preds, iters=np.array([b.best_iteration for b in bs]))
    print(f"{name} s{seed}: fit {time.perf_counter() - t:.0f}s iters {[b.best_iteration for b in bs]}", flush=True)
    return preds


def per_day(y, q, days, order):
    s = pl.DataFrame({"day": days, "l": pinball(y, np.sort(q, axis=1))}).group_by("day").agg(pl.col("l").mean())
    m = dict(zip(s["day"].to_list(), s["l"].to_list()))
    return np.array([m[d] for d in order])


def contrast(La: np.ndarray, Lb: np.ndarray) -> dict:
    """La, Lb: (seeds, days) per-day loss of a and reference b. Skill of a over b."""
    la, lb = La.mean(0), Lb.mean(0)
    rng = np.random.default_rng(BOOT_SEED)
    n = len(la)
    idx = rng.integers(0, n, (N_BOOT, n))
    b = 1 - la[idx].mean(1) / lb[idx].mean(1)
    sa, sb = rng.integers(0, La.shape[0], N_BOOT), rng.integers(0, Lb.shape[0], N_BOOT)
    bs = 1 - np.take_along_axis(La[sa], idx, 1).mean(1) / np.take_along_axis(Lb[sb], idx, 1).mean(1)
    same = 1 - La.mean(1) / Lb.mean(1)
    sk = float(1 - la.mean() / lb.mean())
    return {"skill": sk, "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "seed_day_ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "p_one_sided": float((np.sum(b <= 0) + 1) / (N_BOOT + 1)), "days_better": int((la < lb).sum()),
            "days": n, "same_seed": [round(float(x), 6) for x in same]}


def passes(r):
    return r["ci95"][0] > 0 and r["days_better"] >= 0.6 * r["days"] and min(r["same_seed"]) > 0


def holm(ps: dict, alpha=0.05) -> dict:
    out, k = {}, len(ps)
    for i, (name, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])):
        out[name] = bool(p <= alpha / (k - i)) and all(out.values())
    return out


def detectability(real, donor, cols, fam_cols, tr_days, va_days):
    rng = np.random.default_rng(0)

    def sample(a, b, days, n):
        ia = np.flatnonzero(a["day"].is_in(days).to_numpy())
        pick = rng.choice(ia, min(n, len(ia)), replace=False)
        X = np.vstack([a.select(cols).to_numpy()[pick], b.select(cols).to_numpy()[pick]])
        return X, np.r_[np.ones(len(pick)), np.zeros(len(pick))]
    out = {}
    Xt, yt = sample(real["train"], donor["train"], tr_days, 150_000)
    Xv, yv = sample(real["train"], donor["train"], va_days, 50_000)
    m = lgb.train({**PARAMS, "objective": "binary", "metric": "auc", "seed": 0},
                  lgb.Dataset(Xt, yt), 2000, valid_sets=[lgb.Dataset(Xv, yv)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    Xs, ys = sample(real["test"], donor["test"], [d.isoformat() for d in TE], 200_000)
    out["auc_test"] = float(roc_auc_score(ys, m.predict(Xs, num_iteration=m.best_iteration)))
    imp = dict(zip(cols, m.feature_importance("gain")))
    tot = sum(imp.values()) or 1.0
    out["gain_share_family"] = float(sum(imp[c] for c in fam_cols) / tot)
    return out


def main() -> None:
    t0 = time.perf_counter()
    raw = {"train": load("train", TR), "cal": load("score", CA), "test": load("score", TE)}
    prev = [pl.read_parquet(FEAT / "train_prev" / "2026-08-31.parquet"), load("train", [date(2026, 9, 1)])]
    donors = Donors(prev + [raw["train"], raw["cal"], raw["test"]])
    b1, _ = feature_sets(raw["train"])
    b2n = feature_set_b2n(raw["train"])
    fams = {"depth": sorted(set(b2n) - set(b1)), "touch": TOUCH, "trades": TRADES}
    for f, c in fams.items():
        assert set(c) <= set(b2n), (f, set(c) - set(b2n))
    assert not {"y", "z", "sigma"} & set(b2n)
    trd = raw["train"].filter(pl.col("valid"))
    edges = {v: np.quantile(trd[v].drop_nulls().to_numpy(), np.linspace(0, 1, k + 1)[1:-1]) for v, k in BINS.items()}

    def prep(df):
        return add_sigma(df).filter("valid")

    real = {k: prep(v) for k, v in raw.items()}
    val_days = {d.isoformat() for d in TR[-5:]}
    sp = lambda df: (df.filter(~pl.col("day").is_in(val_days)), df.filter(pl.col("day").is_in(val_days)))  # noqa: E731
    order = sorted(real["test"]["day"].unique().to_list())
    y, dd = real["test"]["y"].to_numpy(), real["test"]["day"].to_numpy()
    sig = real["test"]["sigma"].to_numpy()[:, None]
    L, meta = {}, {"fallback": {}}

    def run(name, frames, cols):
        for k in ("train", "cal", "test"):
            assert frames[k]["ts"].equals(real[k]["ts"]), (name, k)
        f, v = sp(frames["train"])
        rows = []
        for s in SEEDS:
            p = fitpred(name, s, f, v, cols, {"cal": frames["cal"], "test": frames["test"]})
            rows.append(per_day(y, p["test"] * sig, dd, order))
        L[name] = np.stack(rows)

    run("full", real, b2n)
    donor_frames = {}
    for fam, cols in fams.items():
        run(f"rem-{fam}", real, [c for c in b2n if c not in cols])
        for k in (1, 2):
            fr = {s: prep(donors.lag(raw[s], cols, k)) for s in raw}
            if k == 1:
                donor_frames[("lag1", fam)] = fr
            run(f"lag{k}-{fam}", fr, b2n)
        fr, fbs = {}, {}
        for s in raw:
            m, fb = donors.matched(raw[s], cols, MATCH_VARS[fam], edges)
            fr[s], fbs[s] = prep(m), fb
        meta["fallback"][fam] = fbs
        donor_frames[("match", fam)] = fr
        run(f"match-{fam}", fr, b2n)
        print(f"{fam} done at {time.perf_counter() - t0:.0f}s", flush=True)

    res = {"value": {}, "size": {}, "registered": {}}
    for fam in fams:
        res["value"][fam] = {ctl: contrast(L["full"], L[f"{ctl}-{fam}"]) for ctl in ("rem", "lag1", "lag2", "match")}
        res["size"][fam] = contrast(L[f"lag1-{fam}"], L[f"lag2-{fam}"])
        res["size"][fam]["null_ok"] = res["size"][fam]["ci95"][0] <= 0 <= res["size"][fam]["ci95"][1]
        v = res["value"][fam]
        res["value"][fam]["ratio_rem_over_match"] = v["rem"]["skill"] / v["match"]["skill"] if v["match"]["skill"] else None
        res["value"][fam]["match_vs_lag1_rel"] = (v["match"]["skill"] - v["lag1"]["skill"]) / v["lag1"]["skill"] \
            if v["lag1"]["skill"] else None
    reg = {"H1 power: full vs lag1-touch": res["value"]["touch"]["lag1"],
           "H2 primary: full vs match-depth": res["value"]["depth"]["match"],
           "H3: full vs match-trades": res["value"]["trades"]["match"]}
    hr = holm({k: r["p_one_sided"] for k, r in reg.items()})
    for k, r in reg.items():
        res["registered"][k] = {"skill": r["skill"], "ci95": r["ci95"], "days_better": r["days_better"],
                                "same_seed": r["same_seed"], "p_one_sided": r["p_one_sided"],
                                "pass": passes(r), "holm_reject": hr[k]}
    rel = res["value"]["depth"]["match_vs_lag1_rel"]
    res["writeup_rule"] = {"depth_match_vs_lag1_rel": rel,
                           "report_matched_as_primary": bool(rel is not None and abs(rel) > 0.25)}

    tr_days = [d.isoformat() for d in TR[:-5]]
    va_days = sorted(val_days)
    res["detectability"] = {}
    for (kind, fam), fr in donor_frames.items():
        res["detectability"][f"{kind}-{fam}"] = detectability(real, fr, b2n, fams[fam], tr_days, va_days)
        print(kind, fam, res["detectability"][f"{kind}-{fam}"], flush=True)

    res["meta"] = {"experiment": "e20_attribution", "prereg": "docs/prereg/2026-12-13-attribution-audit.md",
                   "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "split": "R",
                   "train_days": [str(d) for d in TR], "seeds": SEEDS, "n_boot": N_BOOT,
                   "rows": {k: v.height for k, v in real.items()}, "families": fams,
                   "match_vars": MATCH_VARS, "edges": {k: v.tolist() for k, v in edges.items()}, **meta}
    OUT.mkdir(exist_ok=True)
    (OUT / "e20_attribution.json").write_text(json.dumps(res, indent=2) + "\n")
    for fam in fams:
        v = res["value"][fam]
        print(fam, " ".join(f"{c} {100 * v[c]['skill']:+.3f}% [{100 * v[c]['ci95'][0]:+.3f},{100 * v[c]['ci95'][1]:+.3f}]"
                            f" {v[c]['days_better']}/{v[c]['days']}" for c in ("rem", "lag1", "lag2", "match")),
              f"| size {100 * res['size'][fam]['skill']:+.3f}% ok={res['size'][fam]['null_ok']}")
    for k, r in res["registered"].items():
        print(k, f"{100 * r['skill']:+.3f}%", "pass" if r["pass"] else "FAIL", "holm" if r["holm_reject"] else "-")
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
