"""Tests on real Bybit data only (no synthetic fixtures).

They run against a downloaded day (default 2026-12-02; override with VALLEYCAST_TEST_DAY) and
are skipped when that day's archive is not present locally. Fetch it with
`uv run valleycast download 2026-12-02 && uv run valleycast replay 2026-12-02`.
"""

import os
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from valleycast.download import day_dir, verify_manifest
from valleycast.replay import BAND_BPS, replay

DATA = Path(__file__).resolve().parents[1] / "data"
DAY = date.fromisoformat(os.environ.get("VALLEYCAST_TEST_DAY", "2026-12-02"))
FOLDER = day_dir(DATA, "BTCUSDT", DAY)
BOOK = DATA / "book" / "BTCUSDT" / f"{DAY.isoformat()}.parquet"

needs_raw = pytest.mark.skipif(not (FOLDER / "manifest.json").exists(), reason=f"real archive for {DAY} not downloaded")
needs_book = pytest.mark.skipif(not BOOK.exists(), reason=f"replayed book for {DAY} not present")


@needs_raw
def test_manifest_hashes_match():
    verify_manifest(FOLDER)


@needs_raw
def test_replay_prefix_is_consistent():
    df, qa = replay(FOLDER / "orderbook.zip", max_messages=20_000)
    assert df.height == qa.messages == 20_000
    assert qa.snapshots >= 1 and qa.update_id_gaps == 0 and qa.crossed == 0
    bid = df.select([f"bid_px_{i}" for i in range(10)]).to_numpy()
    ask = df.select([f"ask_px_{i}" for i in range(10)]).to_numpy()
    assert (np.diff(bid, axis=1) < 0).all() and (np.diff(ask, axis=1) > 0).all()
    assert (bid[:, 0] < ask[:, 0]).all()
    for side in ("bid", "ask"):
        bands = df.select([f"{side}_depth_{b}bp" for b in BAND_BPS]).to_numpy()
        assert (np.diff(bands, axis=1) >= -1e-9).all(), "cumulative depth bands must be monotone"


@needs_raw
@needs_book
def test_prefix_matches_full_replay():
    """A truncated replay must reproduce the first rows of the full-day replay exactly."""
    head, _ = replay(FOLDER / "orderbook.zip", max_messages=5_000)
    full = pl.read_parquet(BOOK).head(5_000)
    cols = [c for c in head.columns if c in full.columns]
    assert head.select(cols).equals(full.select(cols))


@needs_raw
@needs_book
def test_features_ignore_the_future():
    """Features for origins <= T are identical when every update and trade after T is deleted."""
    from valleycast.features import _trades, _updates, build_from, feature_sets, scoring_origins

    up, tr = _updates(DATA, "BTCUSDT", DAY), _trades(DATA, "BTCUSDT", DAY)
    origins = scoring_origins(DAY)
    T = int(origins[len(origins) // 2])
    oo = origins[origins <= T]
    full = build_from(up, tr, oo, DAY)
    cut = build_from(up.filter(pl.col("ts") <= T), tr.filter(pl.col("ts") <= T), oo, DAY)
    _, cols = feature_sets(full)
    assert not {"y", "z", "sigma"} & set(cols)
    for c in cols:
        a, b = full[c].to_numpy(), cut[c].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), c
