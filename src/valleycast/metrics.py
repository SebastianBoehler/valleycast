"""Probabilistic forecast metrics on a common decile grid."""

from __future__ import annotations

import numpy as np
import polars as pl

QUANTILES = np.round(np.arange(0.1, 1.0, 0.1), 2)  # 0.1 … 0.9; 80 % interval = [q0.1, q0.9]


def pinball(y: np.ndarray, q: np.ndarray, levels: np.ndarray = QUANTILES) -> np.ndarray:
    """Mean pinball loss per sample across levels. y: (n,), q: (n, k)."""
    diff = y[:, None] - q
    return np.mean(np.maximum(levels * diff, (levels - 1) * diff), axis=1)


def summarize(name: str, y: np.ndarray, q: np.ndarray, day: np.ndarray) -> dict:
    q = np.sort(q, axis=1)  # repair crossing
    loss = pinball(y, q)
    lo, hi = q[:, 0], q[:, -1]
    cover = (y >= lo) & (y <= hi)
    per_day = (
        pl.DataFrame({"day": day, "loss": loss, "cover": cover})
        .group_by("day").agg(pl.col("loss").mean(), pl.col("cover").mean()).sort("day")
    )
    return {
        "model": name,
        "n": int(len(y)),
        "pinball": float(loss.mean()),
        "cov80": float(cover.mean()),
        "width80": float((hi - lo).mean()),
        "mae_median": float(np.abs(y - q[:, 4]).mean()),
        "per_day": per_day,
        "loss": loss,
    }


def skill_vs(a: dict, ref: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pinball skill of a vs ref = 1 - L_a / L_ref, with day-block bootstrap CI."""
    da = a["per_day"].join(ref["per_day"], on="day", suffix="_ref")
    la, lr = da["loss"].to_numpy(), da["loss_ref"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(la), (n_boot, len(la)))
    boot = 1 - la[idx].mean(1) / lr[idx].mean(1)
    return {
        "skill": float(1 - la.mean() / lr.mean()),
        "ci95": (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))),
        "days_better": int((la < lr).sum()),
        "days": int(len(la)),
    }
