"""Causality of the 100 ms raw-book grid: deleting every message after a cut time must leave every
grid step at or before the cut unchanged (real data; skipped if the day is not on disk)."""

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from valleycast.features import day_start_ms, tick_size
from valleycast.seqdata import STEP_MS, build_arrays, load_inputs

ROOT, SYM, DAY = Path("data"), "BTCUSDT", date(2026, 10, 4)


@pytest.mark.skipif(not (ROOT / "book" / SYM / f"{DAY}.parquet").exists(), reason="data not on disk")
@pytest.mark.parametrize("cut_s", [3_600.05, 43_210.0, 80_000.37])
def test_grid_truncation(cut_s):
    b, t = load_inputs(ROOT, SYM, DAY)
    tick = tick_size(ROOT, SYM)
    full = build_arrays(b, t, DAY, tick)
    cut = day_start_ms(DAY) + int(cut_s * 1000)
    trunc = build_arrays(b.filter(pl.col("ts") <= cut), t.filter(pl.col("timestamp") <= cut), DAY, tick)
    last = (cut - day_start_ms(DAY)) // STEP_MS  # steps g <= cut
    np.testing.assert_array_equal(full[: last + 1], trunc[: last + 1])
