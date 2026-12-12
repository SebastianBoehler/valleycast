"""Shared LightGBM quantile helpers (settings identical to E02)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

PARAMS = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, verbose=-1, num_threads=12)
MAX_ROUNDS = 2000
EARLY_STOP = 100


def fit_quantiles(tr: pl.DataFrame, va: pl.DataFrame, cols: list[str], target: str, levels) -> list[lgb.Booster]:
    Xtr, Xva = tr.select(cols).to_numpy(), va.select(cols).to_numpy()
    dtr = lgb.Dataset(Xtr, tr[target].to_numpy(), feature_name=cols, free_raw_data=False)
    out = []
    for a in levels:
        dva = lgb.Dataset(Xva, va[target].to_numpy(), reference=dtr)
        out.append(lgb.train({**PARAMS, "objective": "quantile", "alpha": float(a), "metric": "quantile"}, dtr,
                             num_boost_round=MAX_ROUNDS, valid_sets=[dva],
                             callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)]))
    return out


def predict(boosters: list[lgb.Booster], df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    X = df.select(cols).to_numpy()
    return np.stack([b.predict(X, num_iteration=b.best_iteration) for b in boosters], axis=1)


def shift_by_day(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Placebo: give day i the values of `cols` from day i-1 (cyclic) at the same origin index.
    Origins follow a fixed per-day schedule, so rows align by position."""
    days = df["day"].unique(maintain_order=True).to_list()
    parts = [df.filter(pl.col("day") == d).sort("ts") for d in days]
    if len({p.height for p in parts}) != 1:
        raise ValueError("days have different origin counts; cannot align placebo")
    return pl.concat([p.drop(cols).hstack(parts[i - 1].select(cols)).select(p.columns) for i, p in enumerate(parts)])
