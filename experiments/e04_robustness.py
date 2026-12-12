"""E04 robustness: leave-one-day-out, leave-crash-out, and forward-day scoring.

Uses the per-day losses written by e04_depth_replication.py (no refitting), so every skill here
is computed on exactly the forecasts already reported. Forward days (after 2026-12-10) are
scored with the saved main-split and R-split models; with one or a few days this is
descriptive only (docs/prereg/2026-12-12-depth-replication.md).

    uv run python experiments/e04_robustness.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.download import day_dir
from valleycast.features import add_sigma, build, load_quantile_models, predict_bp, scoring_origins
from valleycast.metrics import summarize

DATA = Path("data")
OUT = Path("results")
CRASH = ["2026-12-03", "2026-12-04", "2026-12-05"]
PAIRS = {"B1 vs B0v": ("B1", "B0v"), "B2n vs B1": ("B2n", "B1"), "B2n vs B2n-p": ("B2n", "B2n-p"),
         "B2 vs B1": ("B2", "B1"), "B2 vs B2-p": ("B2", "B2-p")}


def skill(df: pl.DataFrame, a: str, b: str) -> float:
    return float(1 - df[a].mean() / df[b].mean())


def robustness(split: str) -> dict:
    df = pl.read_csv(OUT / f"e04_{split}_per_day.csv").sort("day")
    out = {}
    for var in ("raw", "cal"):
        out[var] = {}
        for name, (a, b) in PAIRS.items():
            ca, cb = f"{a}/{var}", f"{b}/{var}"
            lodo = [skill(df.filter(pl.col("day") != d), ca, cb) for d in df["day"]]
            r = {"all": skill(df, ca, cb), "lodo_min": float(np.min(lodo)), "lodo_max": float(np.max(lodo)),
                 "lodo_all_positive": bool(min(lodo) > 0),
                 "most_influential_day": df["day"][int(np.argmax(np.abs(np.array(lodo) - skill(df, ca, cb))))]}
            if split == "main":
                r["leave_crash_out"] = skill(df.filter(~pl.col("day").is_in(CRASH)), ca, cb)
                r["crash_only"] = skill(df.filter(pl.col("day").is_in(CRASH)), ca, cb)
            out[var][name] = r
    return out


def forward() -> dict:
    days = [d for d in splits.FORWARD if (day_dir(DATA, "BTCUSDT", d) / "manifest.json").exists()]
    if not days:
        return {}
    f = add_sigma(pl.concat([build(DATA, "BTCUSDT", d, scoring_origins(d)) for d in days])).filter("valid")
    y, day = f["y"].to_numpy(), f["day"].to_numpy()
    res = {"days": [str(d) for d in days], "valid_origins": f.height, "std_bp": float(np.std(y))}
    for tag in ("e04_main", "e04_r"):
        tr_days = splits.TRAIN if tag == "e04_main" else splits.TRAIN_R
        tr = add_sigma(pl.concat([pl.read_parquet(DATA / "features" / "e04" / "train" / f"{d.isoformat()}.parquet")
                                  for d in tr_days])).filter("valid")
        zq = np.quantile(tr["z"].to_numpy(), np.round(np.arange(0.1, 1.0, 0.1), 2))
        losses = {"B0v": summarize("B0v", y, f["sigma"].to_numpy()[:, None] * zq, day)["pinball"]}
        for name in ("B1", "B2", "B2n"):
            mdir = DATA / "models" / tag / name
            if mdir.exists():
                losses[name] = summarize(name, y, predict_bp(load_quantile_models(mdir), f), day)["pinball"]
        res[tag] = {"pinball_raw": losses,
                    "skill": {k: float(1 - losses[a] / losses[b]) for k, (a, b) in
                              {"B1 vs B0v": ("B1", "B0v"), "B2n vs B1": ("B2n", "B1"), "B2 vs B1": ("B2", "B1")}.items()
                              if a in losses and b in losses}}
    return res


def main() -> None:
    res = {"r": robustness("r"), "main": robustness("main"), "forward": forward()}
    OUT.mkdir(exist_ok=True)
    (OUT / "e04_robustness.json").write_text(json.dumps(res, indent=2) + "\n")
    for split in ("r", "main"):
        print(f"--- {split} (raw)")
        for k, r in res[split]["raw"].items():
            extra = f"  leave-crash-out {100 * r['leave_crash_out']:+.3f}%  crash-only {100 * r['crash_only']:+.3f}%" \
                if "leave_crash_out" in r else ""
            print(f"{k:14s} all {100 * r['all']:+.3f}%  LODO [{100 * r['lodo_min']:+.3f}, {100 * r['lodo_max']:+.3f}]%"
                  f"  most influential {r['most_influential_day']}{extra}")
    print("forward:", json.dumps(res["forward"], indent=1))


if __name__ == "__main__":
    main()
