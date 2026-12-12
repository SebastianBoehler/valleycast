"""Statistical baselines on the 1 s grid. All fitted on training days only."""

from __future__ import annotations

import numpy as np
import polars as pl

from .metrics import QUANTILES


def realized_vol_bp(mid: np.ndarray, window: int) -> np.ndarray:
    """Trailing per-second RMS log return (bp) over `window` seconds, using data <= t."""
    r = np.zeros_like(mid)
    r[1:] = 1e4 * np.diff(np.log(mid))
    r = np.nan_to_num(r)
    c = np.concatenate([[0.0], np.cumsum(r * r)])
    i = np.arange(len(mid))
    lo = np.maximum(i + 1 - window, 0)
    return np.sqrt((c[i + 1] - c[lo]) / np.maximum(i + 1 - lo, 1))


def add_vol(df: pl.DataFrame, windows=(60, 300)) -> pl.DataFrame:
    """Per-day realized vol columns (computed inside each day so nothing crosses days)."""
    parts = []
    for _, g in df.group_by("day", maintain_order=True):
        mid = g["mid"].fill_null(strategy="forward").to_numpy()  # no backfill: leading NaNs give 0 returns
        parts.append(g.with_columns(**{f"rv_{w}": pl.Series(realized_vol_bp(mid, w)) for w in windows}))
    return pl.concat(parts)


class Unconditional:
    """No-change median + empirical deciles of the horizon change (B0)."""

    name = "B0_unconditional"

    def fit(self, train: pl.DataFrame, target: str):
        self.q = np.quantile(train[target].to_numpy(), QUANTILES)
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return np.tile(self.q, (df.height, 1))


class VolScaled:
    """B0-vol: deciles of y / (sigma_t * sqrt(h)) on train, rescaled by current sigma_t."""

    def __init__(self, window: int = 300, horizon_s: int = 5, floor_bp: float = 0.05):
        self.window, self.h, self.floor = window, horizon_s, floor_bp
        self.name = f"B0_volscaled_{window}s"

    def _scale(self, df):
        return np.maximum(df[f"rv_{self.window}"].to_numpy(), self.floor) * np.sqrt(self.h)

    def fit(self, train: pl.DataFrame, target: str):
        z = train[target].to_numpy() / self._scale(train)
        self.zq = np.quantile(z, QUANTILES)
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return self._scale(df)[:, None] * self.zq[None, :]


def conformal_shift(y_cal: np.ndarray, q_cal: np.ndarray, levels=QUANTILES) -> np.ndarray:
    """Per-level additive shift so that P(y <= q_tau + d_tau) = tau on calibration data."""
    return np.array([np.quantile(y_cal - q_cal[:, k], t) for k, t in enumerate(levels)])


def conformal_scale(y_cal: np.ndarray, q_cal: np.ndarray, levels=QUANTILES) -> np.ndarray:
    """Per-level multiplicative factor around the median (keeps zero-width at zero vol)."""
    med = q_cal[:, 4]
    out = []
    for k, t in enumerate(levels):
        if k == 4:
            out.append(1.0)
            continue
        dev = q_cal[:, k] - med
        grid = np.linspace(0.2, 5.0, 241)
        cov = np.array([np.mean(y_cal <= med + s * dev) for s in grid])
        out.append(float(grid[np.argmin(np.abs(cov - t))]))
    return np.array(out)


def apply_scale(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    med = q[:, 4:5]
    return med + (q - med) * s[None, :]
