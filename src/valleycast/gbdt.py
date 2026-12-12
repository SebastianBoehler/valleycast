"""Shared LightGBM quantile helpers (settings identical to E02)."""

from __future__ import annotations

from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import polars as pl

PARAMS = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, verbose=-1, num_threads=12)
MAX_ROUNDS = 2000
EARLY_STOP = 100


def fit_quantiles(tr: pl.DataFrame, va: pl.DataFrame, cols: list[str], target: str, levels,
                  seed: int | None = None, weight: str | None = None, params: dict | None = None) -> list[lgb.Booster]:
    """One LightGBM quantile model per level; `weight` names an optional row-weight column (train and
    validation alike, so early stopping uses the same weighted loss). `params` overrides PARAMS
    (hyperparameter ablations only)."""
    extra = {} if seed is None else {"seed": int(seed)}
    extra.update(params or {})
    Xtr, Xva = tr.select(cols).to_numpy(), va.select(cols).to_numpy()
    wtr = None if weight is None else tr[weight].to_numpy()
    wva = None if weight is None else va[weight].to_numpy()
    dtr = lgb.Dataset(Xtr, tr[target].to_numpy(), weight=wtr, feature_name=cols, free_raw_data=False)
    out = []
    for a in levels:
        dva = lgb.Dataset(Xva, va[target].to_numpy(), weight=wva, reference=dtr)
        out.append(lgb.train({**PARAMS, **extra, "objective": "quantile", "alpha": float(a), "metric": "quantile"}, dtr,
                             num_boost_round=MAX_ROUNDS, valid_sets=[dva],
                             callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)]))
    return out


def predict(boosters: list[lgb.Booster], df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    X = df.select(cols).to_numpy()
    return np.stack([b.predict(X, num_iteration=b.best_iteration) for b in boosters], axis=1)


def shift_by_day(df: pl.DataFrame, cols: list[str], prev: pl.DataFrame | None = None) -> pl.DataFrame:
    """Placebo: give each day the values of `cols` from the previous calendar day at the same time
    of day (as-of backward on ms-of-day, so donor and recipient may use different origin grids).

    Never wraps around: donors are earlier days only. The first day takes its donor from `prev`
    (e.g. the last day of the preceding partition) and is dropped if no donor day exists.
    (Until 2026-12-12 this was cyclic within a partition, so a partition's first day received its
    last day; see docs/log.md, E08.)"""
    tod = (pl.col("ts") % 86_400_000).alias("tod")
    src = df if prev is None else pl.concat([prev.select(df.columns), df], how="vertical_relaxed")
    donors = {d: g.sort("ts").select(tod, *cols) for (d,), g in src.group_by("day")}
    out = []
    for d in sorted(df["day"].unique().to_list()):
        prev_day = (date.fromisoformat(d) - timedelta(days=1)).isoformat()
        if prev_day not in donors:
            continue
        g = df.filter(pl.col("day") == d).sort("ts").with_columns(tod)
        # both origin grids start at ms-of-day 0, so every recipient row has a donor row at or before it
        j = g.drop(cols).join_asof(donors[prev_day], on="tod", strategy="backward")
        out.append(j.select(df.columns))
    return pl.concat(out)