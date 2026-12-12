"""E01: zero-shot time-series foundation models vs. statistical baselines, 5 s mid change.

Same forecast origins for every model (valid seconds on a fixed stride). Each model is
scored raw and after a per-level conformal scale fitted on the calibration days only.

    uv run python experiments/e01_tsfm_zeroshot.py --stride 10 --models chronos2 timesfm25 tirex
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.baselines import Unconditional, VolScaled, add_vol, apply_scale, conformal_scale
from valleycast.dataset import load_days
from valleycast.metrics import skill_vs, summarize
from valleycast.tsfm import RUNNER_NAMES, RUNNERS, make_origins, run

DATA = Path("data")
CACHE = DATA / "forecasts" / "e01"
OUT = Path("results")
COLS = ["ts", "day", "mid", "valid", "y_1s", "y_2s", "y_5s", "y_10s", "y_30s"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--models", nargs="*", default=list(RUNNERS))
    ap.add_argument("--symbol", default="BTCUSDT")
    args = ap.parse_args()
    target = f"y_{args.horizon}s"
    tag = f"h{args.horizon}_c{args.context}_s{args.stride}"

    train = add_vol(load_days(DATA, args.symbol, splits.TRAIN, COLS)).filter("valid")
    frames = {name: add_vol(load_days(DATA, args.symbol, days, COLS))
              for name, days in (("calib", splits.CALIB), ("test", splits.TEST))}
    origins = {k: make_origins(v, args.context, args.horizon, args.stride) for k, v in frames.items()}
    rows = {k: frames[k].with_row_index("i") for k in frames}
    # map origins back to frame rows for baseline features
    feat = {}
    for k, o in origins.items():
        key = pl.DataFrame({"day": o.day, "ts": o.ts})
        feat[k] = key.join(rows[k], on=["day", "ts"], how="left")
    print({k: len(o.y) for k, o in origins.items()}, flush=True)

    forecasts: dict[str, dict[str, np.ndarray]] = {}
    for model in (Unconditional(), VolScaled(60, args.horizon), VolScaled(300, args.horizon)):
        model.fit(train, target)
        forecasts[model.name] = {k: model.predict(feat[k]) for k in origins}

    timing = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for key in args.models:
        runner = None
        forecasts[RUNNER_NAMES[key]] = {}
        for split, o in origins.items():
            path = CACHE / f"{key}_{split}_{tag}.npz"
            if path.exists():
                q = np.load(path)["q"]
            else:
                runner = runner or RUNNERS[key](**({"context": max(args.context, 512)} if key == "timesfm25" else {}))
                q, spt = run(runner, o, args.horizon)
                np.savez_compressed(path, q=q, ts=o.ts)
                timing[RUNNER_NAMES[key]] = round(spt * 1e3, 3)
                print(f"{key} {split}: {len(q)} series, {spt * 1e3:.2f} ms/series (batched)", flush=True)
            forecasts[RUNNER_NAMES[key]][split] = q
        del runner

    results = []
    ref_name = "B0_volscaled_300s"
    o_cal, o_test = origins["calib"], origins["test"]
    summaries = {}
    for name, f in forecasts.items():
        for variant in ("raw", "cal"):
            q = f["test"]
            if variant == "cal":
                s = conformal_scale(o_cal.y, np.sort(f["calib"], axis=1))
                q = apply_scale(np.sort(q, axis=1), s)
            summaries[(name, variant)] = summarize(f"{name}/{variant}", o_test.y, q, o_test.day)
    ref = summaries[(ref_name, "cal")]
    for (name, variant), s in summaries.items():
        sk = skill_vs(s, ref)
        results.append({
            "model": name, "variant": variant, "n_test": s["n"],
            "pinball": round(s["pinball"], 4), "cov80": round(s["cov80"], 3),
            "width80_bp": round(s["width80"], 3), "mae_median_bp": round(s["mae_median"], 4),
            f"skill_vs_{ref_name}_cal": round(sk["skill"], 4),
            "skill_ci95": [round(x, 4) for x in sk["ci95"]],
            "days_better": f"{sk['days_better']}/{sk['days']}",
            "ms_per_series_batched": timing.get(name),
        })

    table = pl.DataFrame(results).sort("pinball")
    OUT.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {"experiment": "e01_tsfm_zeroshot", "tag": tag, "stamp": stamp,
            "splits": {k: [str(d) for d in v] for k, v in
                       (("train", splits.TRAIN), ("calib", splits.CALIB), ("test", splits.TEST))},
            "n_origins": {k: len(o.y) for k, o in origins.items()}}
    (OUT / f"e01_{tag}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2) + "\n")
    with pl.Config(tbl_rows=50, tbl_cols=20, fmt_str_lengths=40, tbl_width_chars=220):
        print(table)
    per_day = pl.concat([
        s["per_day"].with_columns(model=pl.lit(f"{n}/{v}")) for (n, v), s in summaries.items() if v == "cal"
    ]).pivot(on="model", index="day", values="loss")
    per_day.write_csv(OUT / f"e01_{tag}_per_day.csv")


if __name__ == "__main__":
    main()
