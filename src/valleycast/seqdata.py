"""Raw book tensors on a 100 ms grid for sequence models (E14 tier 2).

For each UTC day the grid has 864 000 steps g = day_start + 100 ms * k. Step k holds the book
as of the last update with ts <= g, and the trades with ts in (g - 100 ms, g]. Everything at step
k is known at time g. Forecast origins are multiples of 100 ms, so an origin t maps to step
(t - day_start) / 100, and a window of T steps ending there uses only data with ts <= t.

Channels (C = 44):
- 0-9: bid offsets, log1p((mid - bid_px_k) / tick);
- 10-19: ask offsets, log1p((ask_px_k - mid) / tick);
- 20-29: bid sizes, log1p; 30-39: ask sizes, log1p;
- 40: mid log-return over the step (bp);
- 41: signed trade volume, sign * log1p(|v|); 42: trade count, log1p; 43: book age, log1p(ms).

Level 1 (the touch) is channels 0, 10, 20 and 30, plus the flow channels 40-43. Depth is levels
2-10: channels 1-9, 11-19, 21-29 and 31-39.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from .dataset import book_path
from .features import day_start_ms, tick_size

STEPS = 864_000
STEP_MS = 100
C = 44
DEPTH_CH = np.array([c for base in (0, 10, 20, 30) for c in range(base + 1, base + 10)])
TOUCH_CH = np.array([0, 10, 20, 30, 40, 41, 42, 43])


def grid_path(root: Path, symbol: str, day: date) -> Path:
    return root / "seq" / symbol / f"{day.isoformat()}.npy"


def build_arrays(b: pl.DataFrame, t: pl.DataFrame, day: date, tick: float) -> np.ndarray:
    """Grid tensor (STEPS, C) from a day's replayed book `b` and trades `t` (timestamp, side, volume)."""
    ts = b["ts"].to_numpy()
    start = day_start_ms(day)
    g = start + STEP_MS * np.arange(STEPS, dtype=np.int64)
    idx = np.searchsorted(ts, g, side="right") - 1  # last update with ts <= g
    ok = idx >= 0
    i = np.where(ok, idx, 0)
    mid = b["mid"].to_numpy()[i]
    X = np.zeros((STEPS, C), dtype=np.float32)
    for k in range(10):
        X[:, k] = np.log1p(np.clip((mid - b[f"bid_px_{k}"].to_numpy()[i]) / tick, 0, None))
        X[:, 10 + k] = np.log1p(np.clip((b[f"ask_px_{k}"].to_numpy()[i] - mid) / tick, 0, None))
        X[:, 20 + k] = np.log1p(b[f"bid_sz_{k}"].to_numpy()[i])
        X[:, 30 + k] = np.log1p(b[f"ask_sz_{k}"].to_numpy()[i])
    r = np.zeros(STEPS)
    r[1:] = 1e4 * np.diff(np.log(mid))
    X[:, 40] = np.clip(r, -50, 50)
    X[:, 43] = np.log1p(np.clip(g - ts[i], 0, None))
    tt = t["timestamp"].cast(pl.Int64).to_numpy()
    sv = np.where(t["side"].to_numpy() == "buy", 1.0, -1.0) * t["volume"].to_numpy()
    k = np.ceil((tt - start) / STEP_MS).astype(np.int64)  # trade at ts in (g - 100, g] -> step of g
    m = (k >= 0) & (k < STEPS)
    vol = np.bincount(k[m], weights=sv[m], minlength=STEPS)
    cnt = np.bincount(k[m], minlength=STEPS)
    X[:, 41] = np.sign(vol) * np.log1p(np.abs(vol))
    X[:, 42] = np.log1p(cnt)
    X[~ok] = np.nan
    return X


BOOK_COLS = ["ts", "mid"] + [f"{s}_{x}_{k}" for s in ("bid", "ask") for x in ("px", "sz") for k in range(10)]


def load_inputs(root: Path, symbol: str, day: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    b = pl.read_parquet(book_path(root, symbol, day), columns=BOOK_COLS)
    t = pl.read_csv(root / "raw" / "bybit_spot" / symbol / day.isoformat() / "trades.csv.gz",
                    columns=["timestamp", "side", "volume"])
    return b, t


def build_day(root: Path, symbol: str, day: date) -> Path:
    out = grid_path(root, symbol, day)
    if out.exists():
        return out
    b, t = load_inputs(root, symbol, day)
    X = build_arrays(b, t, day, tick_size(root, symbol))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, X.astype(np.float16))
    return out
