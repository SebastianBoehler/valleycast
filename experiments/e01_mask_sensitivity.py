"""E1 follow-up: is the > 1 s stall mask hiding quiet periods, and do the E04 results hold there?

Certification (results/e01_certification.json) found days with up to 42 % of origins masked.
Almost all > 1 s gaps are ~1.1 s with no trade printed inside: the ob200 feed simply had nothing
to change. Without receive timestamps a quiet book and a stale feed look the same, so we compare
two rules and re-score the saved E04 models (no refitting):

  strict  (E04): reset / update-id gap / any gap between book messages > 1 s
  relaxed      : reset / update-id gap / gap > 2.5 s / gap > 1 s with >= 1 trade printed inside it
                 (a trade must change the visible book, so a silent book during trades is stale)

Both rules mask [t - 60 s, t + 5 s]. Reported per split: rows under each rule, and skills on
(a) relaxed-valid rows and (b) the "quiet" rows that only the relaxed rule admits.

    uv run python experiments/e01_mask_sensitivity.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.features import add_sigma, load_quantile_models, predict_bp
from valleycast.metrics import QUANTILES, skill_vs, summarize

DATA = Path("data")
E04 = DATA / "features" / "e04"
OUT = Path("results")
LONG_MS, STALL_MS, BACK_MS, H_MS = 2_500, 1_000, 60_000, 5_000


def relaxed_valid(day: date, ts: np.ndarray) -> tuple[np.ndarray, dict]:
    b = pl.read_parquet(DATA / "book" / "BTCUSDT" / f"{day.isoformat()}.parquet", columns=["ts", "flags"])
    bt, fl = b["ts"].to_numpy(), b["flags"].to_numpy()
    tt = np.sort(pl.read_csv(DATA / "raw" / "bybit_spot" / "BTCUSDT" / day.isoformat() / "trades.csv.gz",
                             columns=["timestamp"])["timestamp"].to_numpy().astype(np.int64))
    gap = np.diff(bt, prepend=bt[0])
    prev = np.concatenate([[bt[0]], bt[:-1]])
    n_tr = np.searchsorted(tt, bt, side="left") - np.searchsorted(tt, prev, side="right")
    long_gap = gap > STALL_MS
    bad_strict = ((fl & 3) > 0) | long_gap
    bad_relaxed = ((fl & 3) > 0) | (gap > LONG_MS) | (long_gap & (n_tr > 0))
    c = np.concatenate([[0], np.cumsum(bad_relaxed)])

    def c_at(q):  # bad count over messages with ts <= q; None-like (-1) before the first message
        i = np.searchsorted(bt, q, side="right")
        return np.where(i > 0, c[i], -1)

    lo, hi = c_at(ts - BACK_MS), c_at(ts + H_MS)
    ok = (lo >= 0) & (hi - lo == 0) & (ts + H_MS <= bt[-1])
    stats = {"gaps_gt_1s": int(long_gap.sum()), "gaps_gt_1s_with_trades": int((long_gap & (n_tr > 0)).sum()),
             "gaps_gt_2p5s": int((gap > LONG_MS).sum()), "strict_bad": int(bad_strict.sum()),
             "relaxed_bad": int(bad_relaxed.sum())}
    return ok, stats


def run(name: str, train_days: list[date], test_days: list[date]) -> dict:
    tr = add_sigma(pl.concat([pl.read_parquet(E04 / "train" / f"{d.isoformat()}.parquet") for d in train_days]))
    zq = np.quantile(tr.filter("valid")["z"].to_numpy(), QUANTILES)
    frames, day_stats = [], {}
    for d in test_days:
        f = add_sigma(pl.read_parquet(E04 / "score" / f"{d.isoformat()}.parquet"))
        ok, st = relaxed_valid(d, f["ts"].to_numpy())
        day_stats[d.isoformat()] = {**st, "strict_masked_pct": 100 * float(1 - f["valid"].mean()),
                                    "relaxed_masked_pct": 100 * float(1 - ok.mean())}
        frames.append(f.with_columns(valid_relaxed=pl.Series(ok)))
    f = pl.concat(frames).filter(pl.col("valid_relaxed") & pl.col("y").is_not_null())
    models = {"B0v": f["sigma"].to_numpy()[:, None] * zq}
    for m in ("B1", "B2n"):
        models[m] = predict_bp(load_quantile_models(DATA / "models" / f"e04_{name}" / m), f)
    y, day, strict = f["y"].to_numpy(), f["day"].to_numpy(), f["valid"].to_numpy()
    out = {"rows_strict": int(strict.sum()), "rows_relaxed": int(len(y)), "rows_quiet_only": int((~strict).sum()),
           "per_day": day_stats}
    for subset, m in (("relaxed", np.ones(len(y), bool)), ("strict", strict), ("quiet_only", ~strict)):
        s = {k: summarize(k, y[m], q[m], day[m]) for k, q in models.items()}
        out[subset] = {"pinball": {k: v["pinball"] for k, v in s.items()},
                       "cov80": {k: v["cov80"] for k, v in s.items()},
                       "y_std_bp": float(np.std(y[m])),
                       "B1 vs B0v": skill_vs(s["B1"], s["B0v"], n_boot=4000), "B2n vs B1": skill_vs(s["B2n"], s["B1"], n_boot=4000)}
    return out


def main() -> None:
    res = {"rule": {"strict": "gap > 1 s", "relaxed": f"gap > {LONG_MS / 1000} s, or gap > 1 s with a trade inside"},
           "r": run("r", splits.TRAIN_R, splits.TEST_R), "main": run("main", splits.TRAIN, splits.TEST)}
    OUT.mkdir(exist_ok=True)
    (OUT / "e01_mask_sensitivity.json").write_text(json.dumps(res, indent=2, default=list) + "\n")
    for k in ("r", "main"):
        r = res[k]
        print(f"--- {k}: rows strict {r['rows_strict']} relaxed {r['rows_relaxed']} quiet-only {r['rows_quiet_only']}")
        for sub in ("strict", "relaxed", "quiet_only"):
            s = r[sub]
            print(f"{sub:10s} std {s['y_std_bp']:.3f} bp  B1 vs B0v {100 * s['B1 vs B0v']['skill']:+.2f}% "
                  f"[{100 * s['B1 vs B0v']['ci95'][0]:+.2f}, {100 * s['B1 vs B0v']['ci95'][1]:+.2f}]  "
                  f"B2n vs B1 {100 * s['B2n vs B1']['skill']:+.3f}% [{100 * s['B2n vs B1']['ci95'][0]:+.3f}, "
                  f"{100 * s['B2n vs B1']['ci95'][1]:+.3f}]  days {s['B2n vs B1']['days_better']}/{s['B2n vs B1']['days']}  "
                  f"cov80 B1 {s['cov80']['B1']:.3f}")
        print("max masked % strict / relaxed:", round(max(v["strict_masked_pct"] for v in r["per_day"].values()), 2),
              round(max(v["relaxed_masked_pct"] for v in r["per_day"].values()), 2))


if __name__ == "__main__":
    main()
