"""E03 descriptive contrasts between foundation-model input configurations (raw calibration),
from the committed per-day losses in results/e03_tsfm_panel_per_day.csv. Not registered tests.

    uv run python experiments/e03_contrasts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

import e08_decomposition as e08

PAIRS = [
    ("chronos3_small_cov-b2n", "chronos3_small_cov-b1"),
    ("chronos3_base_cov-b2n", "chronos3_base_cov-b1"),
    ("chronos2_cov-b2n", "chronos2_cov-b1"),
    ("chronos3_small_cov-b1", "chronos3_small_ret5"),
    ("chronos3_base_cov-b1", "chronos3_base_ret5"),
    ("chronos3_base_cov-b2n", "chronos3_base_ret5"),
    ("chronos3_base_ret5", "chronos3_small_ret5"),
    ("chronos3_base_cov-b1", "chronos3_small_cov-b1"),
]


def main() -> None:
    df = pl.read_csv("results/e03_tsfm_panel_per_day.csv")
    res = {"meta": {"source": "results/e03_tsfm_panel_per_day.csv", "calibration": "raw", "days": df.height}}
    for a, b in PAIRS:
        r = e08.day_boot(df[f"{a}/raw"].to_numpy(), df[f"{b}/raw"].to_numpy())
        res[f"{a} vs {b}"] = r
        print(f"{a:24s} vs {b:24s} {r['skill']:+.3%} [{r['ci95'][0]:+.3%}, {r['ci95'][1]:+.3%}] {r['days_better']}/{r['days']}")
    Path("results/e03_contrasts.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
