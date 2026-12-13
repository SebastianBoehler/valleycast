"""Day- vs row-weighted pinball skill for the headline split-R contrasts (descriptive; cached E08
10-seed ensembles, no refits). The paper reports day-weighted skill (mean of per-day mean loss);
this script shows how much the row-weighted figure differs.

    uv run python experiments/e18_weighting.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

import e08_decomposition as e08
from e14_cached import ens
from valleycast import splits
from valleycast.features import add_sigma
from valleycast.metrics import QUANTILES, pinball

OUT = Path("results")
PAIRS = [("B1", "B0v"), ("B2n", "B0v"), ("B2n", "B1"), ("B2n", "B2n-p"), ("B2n-p", "B1")]


def main() -> None:
    prep = lambda df: add_sigma(e08.with_early_mid(df)).filter(pl.col("valid") & pl.col("y_early").is_not_null())  # noqa: E731
    te = prep(e08.load("score", splits.TEST_R))
    zq = np.quantile(prep(e08.load("train", splits.TRAIN_R))["z"].to_numpy(), QUANTILES)
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    q = {"B0v": sig[:, None] * zq}
    for m in ("B1", "B2n", "B2n-p"):
        q[m] = ens(m, "test") * sig[:, None]
    row = {k: pinball(y, np.sort(v, axis=1)) for k, v in q.items()}
    day = {k: e08.per_day_loss(y, v, days, order) for k, v in q.items()}
    n = pl.DataFrame({"day": days}).group_by("day").len().sort("day")["len"].to_numpy()
    res = {"meta": {"experiment": "e18_weighting", "split": "R", "rows": int(len(y)), "days": len(order),
                    "rows_per_day_min_max": [int(n.min()), int(n.max())]}}
    for a, b in PAIRS:
        dw = 1 - day[a].mean() / day[b].mean()
        rw = 1 - row[a].mean() / row[b].mean()
        res[f"{a} vs {b}"] = {"day_weighted": dw, "row_weighted": rw, "diff": rw - dw}
        print(f"{a:6s} vs {b:6s}  day {dw:+.3%}  row {rw:+.3%}  diff {rw - dw:+.3%}")
    OUT.joinpath("e18_weighting.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
