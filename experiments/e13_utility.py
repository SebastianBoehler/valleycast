"""E13 (descriptive, not pre-registered): is the 5 s signal worth anything economically?

Uses E08's cached 10-seed forecasts (split R, test days) for B1, B2n and the placebo B2n-p.
1. Directional markouts: on rows where |median| exceeds a threshold, the mean of sign(median) * y
   (bp, 5 s). A taker strategy pays the spread plus fees on entry and exit. The markout is the
   gross edge before those costs.
2. Interval width at fixed coverage: each model's 80 % interval is scaled around its median so it
   covers 80 % on the calibration days. Reported: test coverage and mean width. A narrower interval
   at the same coverage is the relevant quantity for quoting.

    uv run python experiments/e13_utility.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

import e08_decomposition as e08
from valleycast import splits
from valleycast.features import add_sigma

CACHE = Path("data/forecasts/e08")
OUT = Path("results")
THRESH_BP = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
MODELS = ("B1", "B2n", "B2n-p")


def ens(name: str, part: str) -> np.ndarray:
    return np.mean([np.sort(np.load(CACHE / f"{name}_s{s}.npz")[part], axis=1) for s in e08.SEEDS], axis=0)


def main() -> None:
    rows = json.loads((OUT / "e08_decomposition.json").read_text())["meta"]["rows"]
    prep = lambda df: add_sigma(e08.with_early_mid(df)).filter(pl.col("valid") & pl.col("y_early").is_not_null())  # noqa: E731
    fr = {"cal": prep(e08.load("score", splits.CALIB_R)), "test": prep(e08.load("score", splits.TEST_R))}
    assert {k: v.height for k, v in fr.items()} == {k: rows[k] for k in fr}
    res = {"meta": {"experiment": "e13_utility", "descriptive": True, "split": "R", "source": "E08 10-seed ensembles",
                    "rows": {k: v.height for k, v in fr.items()}}}
    y = {k: v["y"].to_numpy() for k, v in fr.items()}
    sig = {k: v["sigma"].to_numpy() for k, v in fr.items()}
    days = fr["test"]["day"].to_numpy()
    q = {m: {k: ens(m, k) * sig[k][:, None] for k in fr} for m in MODELS}

    mk = {}
    for m in MODELS:
        med = q[m]["test"][:, 4]
        rows_m = []
        for t in THRESH_BP:
            sel = np.abs(med) > t
            if sel.sum() == 0:
                continue
            g = np.sign(med[sel]) * y["test"][sel]
            nz = y["test"][sel] != 0
            per_day = pl.DataFrame({"d": days[sel], "g": g}).group_by("d").agg(pl.col("g").mean())["g"].to_numpy()
            rows_m.append({"threshold_bp": t, "share_rows": round(float(sel.mean()), 5),
                           "signals_per_day": round(float(sel.sum() / len(set(days.tolist()))), 1),
                           "mean_markout_bp": round(float(g.mean()), 4),
                           "hit_rate_nonzero": round(float(np.mean(g[nz] > 0)), 4) if nz.any() else None,
                           "days_positive": f"{int((per_day > 0).sum())}/{len(per_day)}"})
        mk[m] = rows_m
    res["markouts"] = mk

    wid = {}
    for m in MODELS:
        out = {}
        for k in fr:
            med = q[m][k][:, 4:5]
            out[k] = (q[m][k][:, [0, -1]] - med)
        # scale lo/hi offsets by one factor c so calibration coverage is 80 %
        lo, hi = out["cal"][:, 0], out["cal"][:, 1]
        r = y["cal"] - q[m]["cal"][:, 4]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(r > 0, r / hi, np.where(r < 0, r / lo, 0.0))  # covered iff ratio <= c
        ratio = np.where(np.isnan(ratio), np.inf, ratio)  # r != 0 against a zero-width side
        c = float(np.quantile(ratio, 0.8))
        lo_t, hi_t = q[m]["test"][:, 4] + c * out["test"][:, 0], q[m]["test"][:, 4] + c * out["test"][:, 1]
        cov = (y["test"] >= lo_t) & (y["test"] <= hi_t)
        wid[m] = {"scale_c": round(c, 4), "test_cov80": round(float(cov.mean()), 4),
                  "test_width80_bp": round(float(np.mean(hi_t - lo_t)), 4),
                  "raw_width80_bp": round(float(np.mean(q[m]["test"][:, -1] - q[m]["test"][:, 0])), 4),
                  "raw_cov80": round(float(np.mean((y["test"] >= q[m]["test"][:, 0]) & (y["test"] <= q[m]["test"][:, -1]))), 4)}
    zq = np.quantile(prep(e08.load("train", splits.TRAIN_R))["z"].to_numpy(), [0.1, 0.9])
    b0 = sig["test"][:, None] * zq
    wid["B0v"] = {"raw_width80_bp": round(float(np.mean(b0[:, 1] - b0[:, 0])), 4),
                  "raw_cov80": round(float(np.mean((y["test"] >= b0[:, 0]) & (y["test"] <= b0[:, 1]))), 4)}
    res["width_at_fixed_coverage"] = wid
    res["context"] = {"test_y_std_bp": round(float(y["test"].std()), 4), "test_mean_abs_y_bp": round(float(np.abs(y["test"]).mean()), 4),
                      "btc_tick_bp_at_80k": round(0.1 / 80_000 * 1e4, 4)}
    (OUT / "e13_utility.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
