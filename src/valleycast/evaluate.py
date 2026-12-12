"""Benchmark evaluator: score anyone's 5 s BTCUSDT decile forecasts on the shared origins.

Input: a parquet with columns `ts` (origin, ms UTC) and `q10` … `q90` (forecast deciles of the
5 s mid change in bp). Labels, validity and the B0v reference are rebuilt locally from the
user's own Bybit download (data are never shipped), with exactly the research pipeline:
shared origins (one per 5 s block, 100 ms phase cycling), E04 mask, y = 1e4 (mid(t+5 s) - mid(t)) / mid(t).

    uv run valleycast evaluate forecasts.parquet --split r
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from . import splits
from .features import add_sigma, build, scoring_origins, training_origins
from .metrics import QUANTILES, skill_vs, summarize

QCOLS = [f"q{int(round(100 * q))}" for q in QUANTILES]
SPLITS = {"r": (splits.TRAIN_R, splits.TEST_R), "main": (splits.TRAIN, splits.TEST), "forward": (splits.TRAIN, splits.FORWARD)}


def labels(root: Path, days: list[date], cache: Path | None = None, train: bool = False) -> pl.DataFrame:
    frames = []
    for d in days:
        p = cache / f"{d.isoformat()}.parquet" if cache else None
        if p and p.exists():
            f = pl.read_parquet(p)
        else:
            f = build(root, "BTCUSDT", d, training_origins(d) if train else scoring_origins(d))
            if p:
                p.parent.mkdir(parents=True, exist_ok=True)
                f.write_parquet(p)
        frames.append(add_sigma(f).select("ts", "day", "y", "valid", "sigma"))
    return pl.concat(frames)


def b0v_quantiles(root: Path, train_days: list[date], cache: Path | None = None) -> np.ndarray:
    """z-quantiles of the vol-scaled no-change reference, fitted on the split's training days
    at the E04 training origins (every 2 s), so B0v matches results/e04_*.json."""
    tr = labels(root, train_days, cache, train=True)
    return np.quantile(tr.filter("valid").with_columns(z=pl.col("y") / pl.col("sigma"))["z"].to_numpy(), QUANTILES)


def evaluate(forecasts: Path, split: str, root: Path = Path("data")) -> dict:
    train_days, test_days = SPLITS[split]
    cache = root / "features" / "e04" / "score"
    lab = labels(root, test_days, cache).filter("valid")
    f = pl.read_parquet(forecasts)
    missing = [c for c in ["ts", *QCOLS] if c not in f.columns]
    if missing:
        raise ValueError(f"forecast file lacks columns {missing}")
    j = lab.join(f.select("ts", *QCOLS), on="ts", how="left")
    coverage = 1 - j[QCOLS[0]].null_count() / j.height
    if coverage < 1:
        raise ValueError(f"forecasts cover {100 * coverage:.2f} % of valid origins; all {j.height} are required")
    y, day = j["y"].to_numpy(), j["day"].to_numpy()
    q = np.sort(j.select(QCOLS).to_numpy(), axis=1)
    zq = b0v_quantiles(root, train_days, root / "features" / "e04" / "train")
    ref = summarize("B0v", y, j["sigma"].to_numpy()[:, None] * zq, day)
    s = summarize("submission", y, q, day)
    sk = skill_vs(s, ref)
    return {"split": split, "test_days": [str(d) for d in test_days], "origins": int(j.height),
            "pinball": s["pinball"], "cov80": s["cov80"], "width80": s["width80"], "mae_median": s["mae_median"],
            "B0v_pinball": ref["pinball"], "skill_vs_B0v": sk["skill"], "skill_ci95": list(sk["ci95"]),
            "days_better": f"{sk['days_better']}/{sk['days']}"}


def main(forecasts: Path, split: str, root: Path) -> None:
    print(json.dumps(evaluate(forecasts, split, root), indent=2))
