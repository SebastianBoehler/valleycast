"""Spot book replay through the C++ engine (cpp/, bit-identical to replay.py per E05), writing the
same parquet schema as `valleycast prepare` except the `cts` and `u` columns, which features do not use."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from .dataset import book_path
from .download import day_dir, verify_manifest
from .replay import BAND_BPS

ENGINE = Path(__file__).resolve().parents[2] / "cpp" / "build"


def replay_spot(root: Path, symbol: str, day: date, n_levels: int = 10) -> Path:
    out = book_path(root, symbol, day)
    if out.exists():
        return out
    sys.path.insert(0, str(ENGINE))
    import vcengine as ve

    folder = day_dir(root, symbol, day)
    manifest = verify_manifest(folder)
    r = ve.replay_book(str(folder / "orderbook.zip"), [float(b) for b in BAND_BPS])
    cols: dict[str, np.ndarray] = {"ts": r["ts"], "flags": r["flags"]}
    for nm in ("bid_px", "bid_sz", "ask_px", "ask_sz"):
        for k in range(n_levels):
            cols[f"{nm}_{k}"] = r[nm][:, k]
    for side in ("bid", "ask"):
        for j, w in enumerate(BAND_BPS):
            cols[f"{side}_depth_{w}bp"] = r[f"{side}_depth"][:, j]
    df = pl.DataFrame(cols).with_columns(mid=(pl.col("bid_px_0") + pl.col("ask_px_0")) / 2,
                                         spread=pl.col("ask_px_0") - pl.col("bid_px_0"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd")
    out.with_suffix(".qa.json").write_text(json.dumps({
        "day": day.isoformat(), "engine": "cpp", "rows": df.height,
        "source_sha256": manifest["files"]["orderbook.zip"]["sha256"],
        "resets": int(((r["flags"] & 1) > 0).sum()), "gaps": int(((r["flags"] & 2) > 0).sum())}, indent=2) + "\n")
    return out
