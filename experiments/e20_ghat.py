"""E20 follow-up (descriptive, not registered): donor gain Ĝ = 1 − L(donor arm)/L(removal arm).

Reads the cached E20 fits (data/forecasts/e20/), so it must run after e20_attribution.py.
Ĝ > 0: the refit extracted something from the misaligned donor; Ĝ < 0: the donor damaged the fit
(learner artefact; the placebo then overstates). Same statistic as E25 (results/e25_epf_pilot.json).

    uv run python experiments/e20_ghat.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from e20_attribution import CA, CACHE, OUT, SEEDS, TE, TR, contrast, load, per_day  # noqa: E402, F401
from valleycast.features import add_sigma  # noqa: E402


def main() -> None:
    test = add_sigma(load("score", TE)).filter("valid")
    order = sorted(test["day"].unique().to_list())
    y, dd = test["y"].to_numpy(), test["day"].to_numpy()
    sig = test["sigma"].to_numpy()[:, None]

    def losses(arm):
        return np.stack([per_day(y, np.load(CACHE / f"{arm}_s{s}.npz")["test"] * sig, dd, order) for s in SEEDS])

    res = {}
    for fam in ("depth", "touch", "trades"):
        rem = losses(f"rem-{fam}")
        full = losses("full")
        val_rem = 1 - full.mean() / rem.mean()
        res[fam] = {"value_removal": float(val_rem)}
        for ctl in ("lag1", "lag2", "match"):
            g = contrast(losses(f"{ctl}-{fam}"), rem)
            g["share_of_removal_value"] = g["skill"] / val_rem if val_rem else None
            res[fam][ctl] = g
            print(f"{fam:6s} {ctl:5s} Ĝ {100 * g['skill']:+.4f}% [{100 * g['ci95'][0]:+.4f},{100 * g['ci95'][1]:+.4f}]"
                  f" seed×day [{100 * g['seed_day_ci95'][0]:+.4f},{100 * g['seed_day_ci95'][1]:+.4f}]"
                  f" {g['days_better']}/{g['days']}  share {g['share_of_removal_value']:+.2f}")
    (OUT / "e20_ghat.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
