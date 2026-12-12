"""E05a: parity of the C++ engine (cpp/) with the Python research pipeline on real days.

Checks, per day: (1) replayed book rows (top-10 levels, flags, 7 depth bands) against
data/book; (2) the 66 B1/B2n features at the shared scoring origins against the E04 feature
files; (3) decile forecasts in bp of the E04 R-split B1 and B2n models (C++ tree evaluator vs
LightGBM) on valid origins. Pass: every forecast within 0.001 bp.

    cmake -S cpp -B cpp/build -G Ninja -DPython_EXECUTABLE=$PWD/.venv/bin/python && cmake --build cpp/build
    uv run python experiments/e05_parity.py --days 2026-10-04 2026-10-13 2026-12-04
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpp" / "build"))
import vcengine as ve  # noqa: E402

from valleycast.features import add_sigma, build, load_quantile_models, predict_bp, scoring_origins  # noqa: E402
from valleycast.replay import BAND_BPS  # noqa: E402

DATA = Path("data")
OUT = Path("results")


def score_features(day: date) -> pl.DataFrame:
    path = DATA / "features" / "e04" / "score" / f"{day.isoformat()}.parquet"
    return pl.read_parquet(path) if path.exists() else build(DATA, "BTCUSDT", day, scoring_origins(day))


def check_day(day: date) -> dict:
    root = DATA / "raw" / "bybit_spot" / "BTCUSDT" / day.isoformat()
    out: dict = {"day": day.isoformat()}

    t = time.perf_counter()
    r = ve.replay_book(str(root / "orderbook.zip"), [float(b) for b in BAND_BPS])
    out["cpp_replay_s"] = round(time.perf_counter() - t, 2)
    b = pl.read_parquet(DATA / "book" / "BTCUSDT" / f"{day.isoformat()}.parquet")
    out["book_rows"] = [b.height, len(r["ts"])]
    out["book_ts_flags_equal"] = bool(np.array_equal(b["ts"].to_numpy(), r["ts"])
                                      and np.array_equal(b["flags"].to_numpy(), r["flags"]))
    lv = {nm: b.select([f"{nm}_{i}" for i in range(10)]).to_numpy() for nm in ("bid_px", "bid_sz", "ask_px", "ask_sz")}
    out["levels_equal"] = all(np.array_equal(lv[nm], r[nm], equal_nan=True) for nm in lv)
    bands = {f"{s}_{w}bp": np.array_equal(b[f"{s}_depth_{w}bp"].to_numpy(), r[f"{s}_depth"][:, j], equal_nan=True)
             for j, w in enumerate(BAND_BPS) for s in ("bid", "ask")}
    out["bands_bit_equal"] = all(bands.values())
    if not out["bands_bit_equal"]:
        out["bands_unequal"] = [k for k, v in bands.items() if not v]

    f = score_features(day)
    o = f["ts"].to_numpy()
    t = time.perf_counter()
    X, mid, sigma, stale = ve.features(str(root / "orderbook.zip"), str(root / "trades.csv.gz"), o)
    out["cpp_features_s"] = round(time.perf_counter() - t, 2)
    names = ve.feature_names()
    F = f.select(names).to_numpy()
    nan_mis = (np.isnan(F) != np.isnan(X)).sum(0)
    both = ~np.isnan(F) & ~np.isnan(X)
    absd = np.where(both, np.abs(F - X), 0.0)
    out["feature_nan_mismatches"] = int(nan_mis.sum())
    out["feature_bit_equal_share"] = float(np.mean(np.where(both, F == X, np.isnan(F) == np.isnan(X))))
    out["feature_max_abs_diff"] = {n: float(absd[:, j].max()) for j, n in enumerate(names) if absd[:, j].max() > 0}
    fs = add_sigma(f)
    out["sigma_max_abs_diff"] = float(np.nanmax(np.abs(fs["sigma"].to_numpy() - sigma)))
    valid = fs["valid"].to_numpy()
    out["valid_origins"] = int(valid.sum())
    out["stale_flag_vs_invalid_agreement"] = float(np.mean(stale == ~valid))

    out["forecast"] = {}
    for name in ("B1", "B2n"):
        mdir = DATA / "models" / "e04_r" / name
        py = predict_bp(load_quantile_models(mdir), fs)[valid]
        cz = ve.DecileModel(str(mdir)).predict_z(X)
        cpp = (np.sort(cz, axis=1) * sigma[:, None])[valid]
        d = np.abs(py - cpp)
        out["forecast"][name] = {"max_abs_diff_bp": float(d.max()), "rows_over_0.001bp": int((d > 1e-3).any(1).sum()),
                                 "pass": bool(d.max() <= 1e-3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", type=date.fromisoformat, required=True)
    a = ap.parse_args()
    res = []
    for d in a.days:
        r = check_day(d)
        print(json.dumps({k: v for k, v in r.items() if k != "feature_max_abs_diff"}), flush=True)
        res.append(r)
    summary = {"days": [r["day"] for r in res],
               "book_exact": all(r["book_ts_flags_equal"] and r["levels_equal"] and r["bands_bit_equal"] for r in res),
               "forecast_pass": all(v["pass"] for r in res for v in r["forecast"].values()),
               "max_forecast_diff_bp": max(v["max_abs_diff_bp"] for r in res for v in r["forecast"].values())}
    print(summary)
    OUT.mkdir(exist_ok=True)
    (OUT / "e05_parity.json").write_text(json.dumps({"summary": summary, "days": res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
