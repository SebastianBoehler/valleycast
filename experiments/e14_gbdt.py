"""E14 tier 1 (exploratory, split R): LightGBM training variants on E08 rows, 3 seeds each.

  sigw     sigma-weighted pinball on z (equals the scored bp pinball): B1w, B2nw, B2n-pw
  hurdle   signed hurdle: LightGBM P(y<0, y=0, y>0) plus |z| quantiles (19 levels) fitted separately on
           down and up moves; the mixture CDF is inverted to deciles, so the zero atom is exact
  drop     family dropout: one B2n model trained on three stacked copies (real depth, depth = NaN,
           previous-day placebo depth), then scored with each input. The in-model depth contrast is
           compared with E08's refit contrast (B2n vs B1 +0.236 %).

Baselines B1, B2n and B2n-p seeds 0-2 come from E08's cache (same rows, same settings).

    uv run python experiments/e14_gbdt.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

import e08_decomposition as e08
from valleycast import splits
from valleycast.gbdt import EARLY_STOP, MAX_ROUNDS, PARAMS, fit_quantiles, predict
from valleycast.metrics import QUANTILES

CACHE = Path("data/forecasts/e14")
OUT = Path("results")
SEEDS = [0, 1, 2]
MAG_LEVELS = np.round(np.linspace(0.05, 0.95, 19), 2)
VAL = {d.isoformat() for d in splits.TRAIN_R[-5:]}


def split(df):
    return df.filter(~pl.col("day").is_in(VAL)), df.filter(pl.col("day").is_in(VAL))


def cached(name, fn):
    p = CACHE / f"{name}.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in ("cal", "test")}
    t = time.perf_counter()
    out = fn()
    np.savez(p, **out)
    print(f"{name}: {time.perf_counter() - t:.0f}s", flush=True)
    return out


def interp_rows(Q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation of quantile functions Q (n, 19) on MAG_LEVELS at levels u (n,)."""
    pos = np.clip((u - MAG_LEVELS[0]) / (MAG_LEVELS[1] - MAG_LEVELS[0]), 0, len(MAG_LEVELS) - 1)
    i = np.minimum(np.floor(pos).astype(int), len(MAG_LEVELS) - 2)
    f = pos - i
    r = np.arange(len(u))
    return Q[r, i] * (1 - f) + Q[r, i + 1] * f


def hurdle_deciles(P: np.ndarray, Qdn: np.ndarray, Qup: np.ndarray) -> np.ndarray:
    pm, p0, pp = P[:, 0], P[:, 1], P[:, 2]
    out = np.zeros((len(P), len(QUANTILES)))
    for j, tau in enumerate(QUANTILES):
        neg, pos = tau < pm, tau > pm + p0
        out[neg, j] = -interp_rows(Qdn[neg], 1 - tau / pm[neg])
        out[pos, j] = interp_rows(Qup[pos], (tau - pm[pos] - p0[pos]) / pp[pos])
    return out


def fit_hurdle(fit, val, cols, frames, seed):
    cls = lambda df: np.sign(df["z"].to_numpy()).astype(int) + 1  # noqa: E731
    dtr = lgb.Dataset(fit.select(cols).to_numpy(), cls(fit), feature_name=cols, free_raw_data=False)
    dva = lgb.Dataset(val.select(cols).to_numpy(), cls(val), reference=dtr)
    clf = lgb.train({**PARAMS, "seed": seed, "objective": "multiclass", "num_class": 3, "metric": "multi_logloss"},
                    dtr, num_boost_round=MAX_ROUNDS, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    mag = {}
    for side, cond in (("dn", pl.col("z") < 0), ("up", pl.col("z") > 0)):
        f, v = (d.filter(cond).with_columns(m=pl.col("z").abs()) for d in (fit, val))
        mag[side] = fit_quantiles(f, v, cols, "m", MAG_LEVELS, seed=seed)
    out = {}
    for k, df in frames.items():
        P = clf.predict(df.select(cols).to_numpy(), num_iteration=clf.best_iteration)
        Qd, Qu = (np.sort(predict(mag[s], df, cols).clip(0), 1) for s in ("dn", "up"))
        out[k] = hurdle_deciles(P, Qd, Qu)
    return out


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(CACHE / "rows.parquet")
    meta = json.loads((CACHE / "rows_meta.json").read_text())
    b1, b2n, depth = meta["B1"], meta["B2n"], meta["depth"]
    R = {k: df.filter(pl.col("part") == k) for k in ("train", "cal", "test")}
    # placebo frame: depth columns replaced by their previous-day values (same rows)
    plac = {k: v.with_columns([pl.col(f"p_{c}").alias(c) for c in depth]) for k, v in R.items()}
    fit, val = split(R["train"].with_columns(w=pl.col("sigma") / pl.col("sigma").mean()))
    fitp, valp = split(plac["train"].with_columns(w=pl.col("sigma") / pl.col("sigma").mean()))
    tg = {"cal": R["cal"], "test": R["test"]}
    tgp = {"cal": plac["cal"], "test": plac["test"]}

    for s in SEEDS:
        cached(f"B1w_s{s}", lambda: {k: predict(fit_quantiles(fit, val, b1, "z", QUANTILES, s, "w"), f, b1) for k, f in tg.items()})
        cached(f"B2nw_s{s}", lambda: {k: predict(fit_quantiles(fit, val, b2n, "z", QUANTILES, s, "w"), f, b2n) for k, f in tg.items()})
        cached(f"B2n-pw_s{s}", lambda: {k: predict(fit_quantiles(fitp, valp, b2n, "z", QUANTILES, s, "w"), f, b2n)
                                         for k, f in tgp.items()})
    for s in SEEDS:
        cached(f"hB1_s{s}", lambda: fit_hurdle(fit, val, b1, tg, s))
        cached(f"hB2n_s{s}", lambda: fit_hurdle(fit, val, b2n, tg, s))
        cached(f"hB2n-p_s{s}", lambda: fit_hurdle(fitp, valp, b2n, tgp, s))

    nan_depth = lambda d: d.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in depth])  # noqa: E731
    stack = lambda a, b: pl.concat([a, nan_depth(a), b.select(a.columns)])  # noqa: E731
    fs, vs = stack(fit, fitp), stack(val, valp)
    for s in SEEDS:
        def drop_fit(s=s):
            bs = fit_quantiles(fs, vs, b2n, "z", QUANTILES, s)
            return {**{f"{k}": predict(bs, f, b2n) for k, f in tg.items()},
                    **{f"{k}_nan": predict(bs, nan_depth(f), b2n) for k, f in tg.items()},
                    **{f"{k}_plac": predict(bs, f, b2n) for k, f in tgp.items()}}
        p = CACHE / f"drop_s{s}.npz"
        if not p.exists():
            t = time.perf_counter()
            np.savez(p, **drop_fit())
            print(f"drop_s{s}: {time.perf_counter() - t:.0f}s", flush=True)

    # ---- summary (seed ensembles; z -> bp)
    te = R["test"]
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    ens = lambda files, key="test": np.mean([np.sort(np.load(f)[key], 1) for f in files], 0) * sig[:, None]  # noqa: E731
    L = {}
    for m in ("B1", "B2n", "B2n-p"):
        L[m] = e08.per_day_loss(y, ens([f"data/forecasts/e08/{m}_s{s}.npz" for s in SEEDS]), days, order)
        L[f"{m}w"] = e08.per_day_loss(y, ens([CACHE / f"{m}w_s{s}.npz" for s in SEEDS]), days, order)
        L[f"h{m}"] = e08.per_day_loss(y, ens([CACHE / f"h{m}_s{s}.npz" for s in SEEDS]), days, order)
    for key, name in (("test", "drop_real"), ("test_nan", "drop_nan"), ("test_plac", "drop_plac")):
        L[name] = e08.per_day_loss(y, ens([CACHE / f"drop_s{s}.npz" for s in SEEDS], key), days, order)
    zq = np.quantile(R["train"]["z"].to_numpy(), QUANTILES)
    L["B0v"] = e08.per_day_loss(y, sig[:, None] * zq, days, order)
    pairs = [("B1", "B0v"), ("B1w", "B1"), ("B2nw", "B2n"), ("B2nw", "B1w"), ("B2nw", "B2n-pw"),
             ("hB1", "B1"), ("hB2n", "B2n"), ("hB2n", "hB1"), ("hB2n", "hB2n-p"),
             ("drop_real", "B2n"), ("drop_real", "drop_nan"), ("drop_real", "drop_plac"), ("drop_nan", "B1"),
             ("B2n", "B1"), ("B2n", "B2n-p")]
    res = {"meta": {"experiment": "e14_gbdt", "exploratory": True, "split": "R", "seeds": SEEDS, "rows_test": te.height},
           "pinball": {k: float(v.mean()) for k, v in L.items()},
           "pairs": {f"{a} vs {b}": e08.day_boot(L[a], L[b]) for a, b in pairs}}
    (OUT / "e14_gbdt.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, r in res["pairs"].items():
        print(f"{k}: {100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}")


if __name__ == "__main__":
    main()
