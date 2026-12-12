"""Clock-sampled dataset: one row per second with book state, trade flow, label and validity mask.

Leakage rules
  * book columns at grid time t come from the last book row with ts <= t (join_asof backward)
  * trade aggregates at t cover trades with t-1000 < timestamp <= t
  * label y_h = 1e4 * (mid(t+h) - mid(t)) / mid(t), where mid(t+h) also uses ts <= t+h
  * valid = no reset/update-gap/stall > 1 s in (t - CONTEXT_S, t + h]; book age at t <= 1 s
    (the same > 1 s stall rule as features.py; E01 was run with an earlier 2 s threshold)
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

STEP_MS = 1_000
HORIZONS_S = (1, 2, 5, 10, 30)
CONTEXT_S = 600
LONG_STALL_MS = 1_000  # E1: aligned with features.STALL_MS and replay.STALL_MS
BAD_FLAGS = 1 | 2  # reset, update-id gap


def book_path(root: Path, symbol: str, day: date) -> Path:
    return root / "book" / symbol / f"{day.isoformat()}.parquet"


def grid_path(root: Path, symbol: str, day: date) -> Path:
    return root / "grid1s" / symbol / f"{day.isoformat()}.parquet"


def _trade_flow(trades_csv: Path, grid: pl.DataFrame) -> pl.DataFrame:
    t = pl.read_csv(trades_csv).select(
        ts=pl.col("timestamp").cast(pl.Int64),
        signed=pl.when(pl.col("side") == "buy").then(pl.col("volume")).otherwise(-pl.col("volume")),
        vol=pl.col("volume"),
    )
    # bucket end = first grid time >= trade ts  ->  bucket (t-1000, t]
    t = t.with_columns(ts=((pl.col("ts") + STEP_MS - 1) // STEP_MS) * STEP_MS)
    agg = t.group_by("ts").agg(
        trade_signed_vol=pl.col("signed").sum(),
        trade_vol=pl.col("vol").sum(),
        trade_count=pl.len(),
    )
    return grid.join(agg, on="ts", how="left").with_columns(
        pl.col("trade_signed_vol", "trade_vol").fill_null(0.0),
        pl.col("trade_count").fill_null(0),
    )


def build_day(root: Path, symbol: str, day: date) -> pl.DataFrame:
    book = pl.read_parquet(book_path(root, symbol, day)).sort("ts")
    start = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    grid = pl.DataFrame({"ts": np.arange(start + STEP_MS, start + 86_400_000 + 1, STEP_MS, dtype=np.int64)})

    feats = book.drop("cts", "u", "flags").with_columns(book_ts=pl.col("ts"))
    df = grid.join_asof(feats, on="ts", strategy="backward")
    df = df.with_columns(book_age_ms=pl.col("ts") - pl.col("book_ts")).drop("book_ts")

    # Bad events: resets, update gaps, long stalls.  Mark the second they fall in.
    gaps = book.select("ts", "flags", gap=pl.col("ts").diff().fill_null(0))
    bad = gaps.filter(((pl.col("flags") & BAD_FLAGS) > 0) | (pl.col("gap") > LONG_STALL_MS))
    bad_sec = np.zeros(grid.height, dtype=np.int32)
    if bad.height:
        idx = ((bad["ts"].to_numpy() - start + STEP_MS - 1) // STEP_MS) - 1
        idx = idx[(idx >= 0) & (idx < grid.height)]
        np.add.at(bad_sec, idx, 1)
    # first ~ms before the day's first snapshot are always invalid
    bad_sec[df["mid"].is_null().to_numpy()] = 1
    csum = np.concatenate([[0], np.cumsum(bad_sec)])

    mid = df["mid"].to_numpy()
    n = len(mid)
    out = {}
    max_h = max(HORIZONS_S)
    for h in HORIZONS_S:
        fut = np.full(n, np.nan)
        fut[: n - h] = mid[h:]
        out[f"y_{h}s"] = 1e4 * (fut - mid) / mid
    i = np.arange(n)
    lo = np.clip(i - CONTEXT_S, 0, n)
    hi = np.clip(i + max_h + 1, 0, n)
    valid = (csum[hi] - csum[lo] == 0) & (i + max_h < n) & (df["book_age_ms"].fill_null(10**9).to_numpy() <= LONG_STALL_MS)
    df = df.with_columns(**{k: pl.Series(v) for k, v in out.items()}, valid=pl.Series(valid))
    df = _trade_flow(root / "raw" / "bybit_spot" / symbol / day.isoformat() / "trades.csv.gz", df)
    return df.with_columns(day=pl.lit(day.isoformat()))


def load_days(root: Path, symbol: str, days: list[date], columns: list[str] | None = None) -> pl.DataFrame:
    frames = [pl.read_parquet(grid_path(root, symbol, d), columns=columns) for d in days]
    return pl.concat(frames)
