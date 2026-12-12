"""E11: which depth features carry the gain, within-day placebo lags, and a causal eligibility mask
(docs/prereg/2026-12-13-depth-anatomy.md; split R; E04 features, E08 rows and settings)

A. B1T (touch-equivalent), B2-R (ranks >= 2 only), B2-C (cumulative/bands), seeds 0-2
B. depth placebos lagged on the same timeline by 5 min, 1 h, 6 h, 24 h
C. eligibility at t (no bad event in [t-60 s, t], book age <= 1 s) instead of the E04 mask

Fits are cached in data/forecasts/e11/<name>.npz; B1 and B2n seeds 0-2 are read from E08's cache.

    uv run python experiments/e11_depth_anatomy.py
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.dataset import book_path
from valleycast.features import HORIZON_S, MASK_BACK_S, STALL_MS, add_sigma, feature_set_b2n, feature_sets
from valleycast.gbdt import fit_quantiles, predict
from valleycast.metrics import QUANTILES, pinball

import e08_decomposition as e08

HORIZON_MS = 1000 * HORIZON_S

DATA = Path("data")
FEAT = DATA / "features" / "e04"
CACHE = DATA / "forecasts" / "e11"
E08_CACHE = DATA / "forecasts" / "e08"
OUT = Path("results")
SEEDS = [0, 1, 2]
LAGS_MS = {"5min": 300_000, "1h": 3_600_000, "6h": 21_600_000, "24h": 86_400_000}
LAG_TOL_MS = 10_000
TR, CA, TE = splits.TRAIN_R, splits.CALIB_R, splits.TEST_R
R_GROUP = ["lvl_imb_2", "lvl_imb_3", "lvl_imb_4", "lvl_imb_5", "gap_bid_l2_ticks", "gap_ask_l2_ticks",
           *[f"n_ofi{k}_{L}s" for k in range(1, 5) for L in (1, 5, 30)]]
TOUCH_EQ = ["l1_imb_chg_1s", "l1_imb_chg_5s", "l1_imb_chg_30s", "n_ofi0_1s", "n_ofi0_5s", "n_ofi0_30s", "l1_log_ratio"]


def touch_equivalent(df: pl.DataFrame) -> pl.DataFrame:
    """Level-1-only transformations, derived from B1 columns (all as-of t)."""
    b0, a0 = pl.col("l1_log_bid").exp() - 1, pl.col("l1_log_ask").exp() - 1
    imb = lambda b, a: (b - a) / (b + a)  # noqa: E731
    ex = {"l1_log_ratio": pl.col("l1_log_bid") - pl.col("l1_log_ask")}
    for L in (1, 5, 30):
        ex[f"l1_imb_chg_{L}s"] = imb(b0, a0) - imb(b0 - pl.col(f"l1_bid_chg_{L}s"), a0 - pl.col(f"l1_ask_chg_{L}s"))
        ex[f"n_ofi0_{L}s"] = pl.col(f"ofi0_{L}s") / (b0 + a0)
    return df.with_columns(**ex).with_columns(pl.col(TOUCH_EQ).fill_nan(None))


def shift_by_lag(df: pl.DataFrame, cols: list[str], lag_ms: int, prev: pl.DataFrame | None) -> pl.DataFrame:
    """Placebo: `cols` from the same timeline at ts - lag (as-of backward, tolerance 10 s, never wraps).
    `prev` holds earlier rows (preceding partition or day) so early rows find a donor."""
    src = df if prev is None else pl.concat([prev.select(df.columns), df], how="vertical_relaxed")
    donor = src.select("ts", *cols).unique("ts", keep="last").sort("ts").rename({"ts": "q"})
    j = df.sort("ts").drop(cols).with_columns(q=pl.col("ts") - lag_ms).join_asof(
        donor, on="q", strategy="backward", tolerance=LAG_TOL_MS)
    return j.select(df.columns)


def eligible_at_t(df: pl.DataFrame) -> pl.DataFrame:
    """elig = no reset/gap/stall > 1 s in [t - 60 s, t], book age <= 1 s, label exists. Uses ts <= t only.

    "Label exists" means resolved inside the day file: an update at or after t + 5 s must exist in
    it. Otherwise the backward as-of label near midnight would take the file's last quote, not the
    mid at t + 5 s (found by the GPT-6.3 audit, 2026-12-13; 20 of 374 369 E11 test rows)."""
    out = []
    for (d,), g in df.group_by("day", maintain_order=True):
        b = pl.read_parquet(book_path(DATA, "BTCUSDT", date.fromisoformat(d)), columns=["ts", "flags"]).sort("ts")
        ts = b["ts"].to_numpy()
        gap = np.diff(ts, prepend=ts[0])
        bad = ((b["flags"].to_numpy() & 3) > 0) | (gap > STALL_MS)
        cb = pl.DataFrame({"q": ts, "c": np.cumsum(bad)}).unique("q", keep="last").sort("q")
        g = g.sort("ts")
        now = g.select(q=pl.col("ts")).join_asof(cb, on="q", strategy="backward")["c"]
        back = g.select(q=pl.col("ts") - MASK_BACK_S * 1000).join_asof(cb, on="q", strategy="backward")["c"]
        resolved = g["ts"] + HORIZON_MS <= int(ts[-1])
        el = (now - back == 0) & back.is_not_null() & (g["book_age_ms"] <= STALL_MS) & g["y"].is_not_null() & resolved
        out.append(g.with_columns(elig=el.fill_null(False)))
    return pl.concat(out)


def fitpred(name, fit, val, cols, frames, seed=0):
    for c in (E08_CACHE, CACHE):
        p = c / f"{name}.npz"
        if p.exists():
            z = np.load(p)
            return {k: z[k] for k in frames}
    t = time.perf_counter()
    bs = fit_quantiles(fit, val, cols, "z", QUANTILES, seed=seed)
    preds = {k: predict(bs, f, cols) for k, f in frames.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"{name}.npz", **preds, iters=np.array([b.best_iteration for b in bs]))
    print(f"{name}: {len(cols)} feats, fit {time.perf_counter() - t:.0f}s", flush=True)
    return preds


def main() -> None:
    t0 = time.perf_counter()
    raw = {"train": e08.load("train", TR), "cal": e08.load("score", CA), "test": e08.load("score", TE)}
    donor0 = pl.read_parquet(FEAT / "train_prev" / "2026-08-31.parquet")
    b1, _ = feature_sets(raw["train"])
    b2n = feature_set_b2n(raw["train"])
    depth = sorted(set(b2n) - set(b1))
    c_group = sorted(set(depth) - set(R_GROUP))
    assert set(R_GROUP) <= set(depth) and len(R_GROUP) == 18 and len(c_group) == 16, (len(depth), c_group)
    sets = {"B1": b1, "B1T": b1 + TOUCH_EQ, "B2-R": b1 + R_GROUP, "B2-C": b1 + c_group, "B2n": b2n}
    for cols in sets.values():
        assert not {"y", "z", "sigma", "y_early", "y_late", "elig", "valid"} & set(cols)

    def prep(df):  # E08 rows
        return touch_equivalent(add_sigma(e08.with_early_mid(df)).filter(pl.col("valid") & pl.col("y_early").is_not_null()))

    real = {k: prep(v) for k, v in raw.items()}
    rows08 = json.loads((OUT / "e08_decomposition.json").read_text())["meta"]["rows"]
    assert {k: v.height for k, v in real.items()} == rows08, ({k: v.height for k, v in real.items()}, rows08)
    prevs = {"train": donor0, "cal": raw["train"], "test": raw["cal"]}
    plac = {L: {k: prep(shift_by_lag(raw[k], depth, ms, prevs[k])) for k in raw} for L, ms in LAGS_MS.items()}
    for L in LAGS_MS:
        for k in raw:
            assert plac[L][k]["ts"].equals(real[k]["ts"]), (L, k)
    null_share = {L: {k: float(plac[L][k].select(pl.col(depth[0]).is_null().mean()).item()) for k in raw} for L in LAGS_MS}
    elig = {k: add_sigma(eligible_at_t(v)) for k, v in raw.items()}
    elig = {k: v.with_columns(z=pl.col("y") / pl.col("sigma")).filter(pl.col("elig") & pl.col("z").is_finite())
            for k, v in elig.items()}
    print({k: v.height for k, v in real.items()}, {k: v.height for k, v in elig.items()}, "placebo nulls", null_share,
          f"prep {time.perf_counter() - t0:.0f}s", flush=True)

    val_days = {d.isoformat() for d in TR[-5:]}
    sp = lambda df: (df.filter(~pl.col("day").is_in(val_days)), df.filter(pl.col("day").is_in(val_days)))  # noqa: E731
    fr, vr = sp(real["train"])
    tg = {"cal": real["cal"], "test": real["test"]}
    z = {}
    for s in SEEDS:
        for m, cols in sets.items():
            z[f"{m}_s{s}"] = fitpred(f"{m}_s{s}", fr, vr, cols, tg, s)
    for L in LAGS_MS:
        fp, vp = sp(plac[L]["train"])
        z[f"B2n-p{L}_s0"] = fitpred(f"B2n-p{L}_s0", fp, vp, b2n, {"cal": plac[L]["cal"], "test": plac[L]["test"]}, 0)
    fe, ve = sp(elig["train"])
    tge = {"cal": elig["cal"], "test": elig["test"]}
    for m in ("B1", "B2n"):
        z[f"{m}e_s0"] = fitpred(f"{m}e_s0", fe, ve, sets[m], tge, 0)

    te = real["test"]
    sig, y, days = te["sigma"].to_numpy(), te["y"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    L1 = lambda name, s_=sig, y_=y, d_=days: e08.per_day_loss(y_, z[name]["test"] * s_[:, None], d_, order)  # noqa: E731
    Ls = {m: np.stack([L1(f"{m}_s{s}") for s in SEEDS]) for m in sets}
    zq = np.quantile(real["train"]["z"].to_numpy(), QUANTILES)
    L0v = e08.per_day_loss(y, sig[:, None] * zq, days, order)

    def seeded(a, b):
        r = e08.day_boot(Ls[a].mean(0), Ls[b].mean(0))
        r["same_seed_skills"] = [round(float(1 - Ls[a][i].mean() / Ls[b][i].mean()), 6) for i in range(len(SEEDS))]
        return r

    pairs = [("B1", "B0v"), ("B1T", "B1"), ("B2-R", "B1"), ("B2-C", "B1"), ("B2n", "B1"), ("B2n", "B1T"),
             ("B2-R", "B2-C"), ("B2n", "B2-R"), ("B2n", "B2-C")]
    Ls["B0v"] = np.repeat(L0v[None], len(SEEDS), 0)
    partA = {f"{a} vs {b}": seeded(a, b) for a, b in pairs}
    full = partA["B2n vs B1"]["skill"]
    partA["share_of_B2n_gain"] = {m: partA[f"{m} vs B1"]["skill"] / full for m in ("B1T", "B2-R", "B2-C")}
    rule = lambda r: r["ci95"][0] > 0 and all(x > 0 for x in r["same_seed_skills"])  # noqa: E731
    partA["A1_depth_beats_touch_equivalent"] = rule(partA["B2n vs B1T"])
    partA["A2_ranks_ge2_alone_informative"] = rule(partA["B2-R vs B1"])

    Lb1, Lb2 = Ls["B1"][0], Ls["B2n"][0]
    partB = {"placebo_null_share": null_share}
    for L in LAGS_MS:
        Lp = L1(f"B2n-p{L}_s0")
        partB[L] = {"B2n vs placebo": e08.day_boot(Lb2, Lp), "placebo vs B1": e08.day_boot(Lp, Lb1)}
    partB["P1_placebo_robust"] = all(partB[L]["B2n vs placebo"]["ci95"][0] > 0 for L in ("1h", "6h", "24h"))

    ee = elig["test"]
    se, ye, de = ee["sigma"].to_numpy(), ee["y"].to_numpy(), ee["day"].to_numpy()
    zqe = np.quantile(elig["train"]["z"].to_numpy(), QUANTILES)
    Le = {m: L1(f"{m}e_s0", se, ye, de) for m in ("B1", "B2n")}
    Le["B0v"] = e08.per_day_loss(ye, se[:, None] * zqe, de, order)
    nv = ~ee["valid"].to_numpy()
    sub = {}
    if nv.sum() > 0:
        lz = {m: pinball(ye[nv], np.sort(z[f"{m}e_s0"]["test"][nv] * se[nv, None], 1)).mean() for m in ("B1", "B2n")}
        lz["B0v"] = pinball(ye[nv], se[nv, None] * zqe).mean()
        sub = {"B1e vs B0v": 1 - lz["B1"] / lz["B0v"], "B2ne vs B1e": 1 - lz["B2n"] / lz["B1"]}
    partC = {"rows": {k: v.height for k, v in elig.items()},
             "share_test_eligible_not_valid": float(nv.mean()),
             "B1e vs B0v": e08.day_boot(Le["B1"], Le["B0v"]), "B2ne vs B1e": e08.day_boot(Le["B2n"], Le["B1"]),
             "on_eligible_not_valid_rows": sub,
             "y_std_bp": {"eligible": float(np.std(ye)), "eligible_not_valid": float(np.std(ye[nv])) if nv.any() else None}}
    partC["E1_depth_survives_causal_mask"] = partC["B2ne vs B1e"]["ci95"][0] > 0

    res = {"meta": {"experiment": "e11_depth_anatomy", "prereg": "docs/prereg/2026-12-13-depth-anatomy.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "split": "R",
                    "rows": {k: v.height for k, v in real.items()}, "seeds": SEEDS, "lags_ms": LAGS_MS,
                    "groups": {"R": R_GROUP, "C": c_group, "touch_equivalent": TOUCH_EQ}},
           "A_depth_groups": partA, "B_placebo_lags": partB, "C_eligibility_at_t": partC}
    (OUT / "e11_depth_anatomy.json").write_text(json.dumps(res, indent=2) + "\n")
    show = lambda r: f"{100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}"  # noqa: E731
    for k in pairs:
        print(f"{k[0]} vs {k[1]}: {show(partA[f'{k[0]} vs {k[1]}'])}")
    for L in LAGS_MS:
        print(f"lag {L}: B2n vs plac {show(partB[L]['B2n vs placebo'])} | plac vs B1 {show(partB[L]['placebo vs B1'])}")
    print("elig:", partC["rows"], f"not-valid share {partC['share_test_eligible_not_valid']:.4f}",
          "B2ne vs B1e", show(partC["B2ne vs B1e"]), "subset", sub)
    print({k: v for k, v in partA.items() if k.startswith("A")}, "P1", partB["P1_placebo_robust"],
          "E1", partC["E1_depth_survives_causal_mask"], f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
