"""E16 descriptive diagnostic: why known-future covariate pairing (fcov) hurts. For selected
configurations on the split-R test origins: 80 % coverage and width, mean |median|, correlation of
the median with y, and the share of y above the median. Raw (unsnapped) deciles.

    uv run python experiments/e16_diag.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

import e03_tsfm_panel as e03
from valleycast.features import add_sigma

KEYS = {"chronos3_base_cov-b2n": e03.CACHE, "chronos3_base_fcov-b2n": Path("data/forecasts/e16"),
        "chronos3_base_ret5c128": Path("data/forecasts/e16"), "chronos2_cov-b2n": e03.CACHE,
        "chronos2_fcov-b2n": Path("data/forecasts/e16")}


def main() -> None:
    f = add_sigma(pl.concat([e03.origins(d) for d in e03.SPLITS["test"]]))
    y = f["y"].to_numpy()
    res = {}
    for k, cache in KEYS.items():
        a = np.load(cache / f"{k}_test.npz")
        assert np.array_equal(a["ts"], f["ts"].to_numpy())
        q = np.sort(a["q"], axis=1)
        m = np.isfinite(y)
        med = q[m, 4]
        res[k] = {"cov80": float(np.mean((y[m] >= q[m, 0]) & (y[m] <= q[m, 8]))),
                  "width80_bp": float(np.mean(q[m, 8] - q[m, 0])), "mean_abs_median_bp": float(np.mean(np.abs(med))),
                  "corr_median_y": float(np.corrcoef(med, y[m])[0, 1]), "share_y_above_median": float(np.mean(y[m] > med))}
        print(k, {kk: round(v, 4) for kk, v in res[k].items()})
    Path("results/e16_diag.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
