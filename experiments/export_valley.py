"""Export one replay segment for the valley visualiser (viz/).

Writes viz/data/<name>.js defining window.VALLEY_SEGMENTS[<name>] = {...} so the page also
works from file:// without a server.

Surface: for each second t and each absolute price p on a fixed grid, cumulative resting size
from the touch out to p (asks above the ask, bids below the bid, 0 between). Built from the
exact top-10 levels near the touch and the cumulative bp bands further out, linearly
interpolated in price. Forecasts are out-of-sample deciles of the 5 s mid change.

    uv run python experiments/export_valley.py --day 2026-12-08 --target-range-bp 60
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.baselines import VolScaled, add_vol
from valleycast.dataset import grid_path, load_days
from valleycast.replay import BAND_BPS
from valleycast.tsfm import make_origins

DATA = Path("data")
N_PRICE = 140
H = 5


def pick_window(g: pl.DataFrame, length: int, target_bp: float) -> int:
    m, v = g["mid"].to_numpy(), g["valid"].to_numpy()
    best, best_err = None, np.inf
    for s in range(900, len(m) - length - 60, 30):
        if not v[s:s + length + H].all():
            continue
        seg = m[s:s + length + H]
        rng = (seg.max() - seg.min()) / seg.mean() * 1e4
        if abs(rng - target_bp) < best_err:
            best, best_err = s, abs(rng - target_bp)
    if best is None:
        raise ValueError("no fully valid window")
    return best


def side_curve(row: dict, side: str, mid: float) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative depth as a function of absolute price for one side (monotone in distance)."""
    px = np.array([row[f"{side}_px_{i}"] for i in range(10)])
    sz = np.array([row[f"{side}_sz_{i}"] for i in range(10)])
    cum = np.cumsum(sz)
    sign = 1 if side == "ask" else -1
    band_px = np.array([mid * (1 + sign * b * 1e-4) for b in BAND_BPS])
    band_cum = np.array([row[f"{side}_depth_{b}bp"] for b in BAND_BPS])
    # keep band points beyond the 10th level only; enforce monotone cumulative size
    far = (band_px > px[-1]) if side == "ask" else (band_px < px[-1])
    p = np.concatenate([px, band_px[far]])
    c = np.maximum.accumulate(np.concatenate([cum, band_cum[far]]))
    dist = np.abs(p - mid)
    order = np.argsort(dist)
    return dist[order], c[order]


def surface(rows: list[dict], grid: np.ndarray) -> np.ndarray:
    out = np.zeros((len(rows), len(grid)), dtype=np.float32)
    for t, r in enumerate(rows):
        mid, bid, ask = r["mid"], r["bid_px_0"], r["ask_px_0"]
        for side, mask in (("ask", grid >= ask), ("bid", grid <= bid)):
            d, c = side_curve(r, side, mid)
            gd = np.abs(grid[mask] - mid)
            # from the touch (distance of best level, size 0 just inside) outward
            out[t, mask] = np.interp(gd, np.concatenate([[d[0] - 1e-9], d]), np.concatenate([[0.0], c]),
                                     right=c[-1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=date.fromisoformat, default=date(2026, 12, 8))
    ap.add_argument("--length", type=int, default=600)
    ap.add_argument("--target-range-bp", type=float, default=60)
    ap.add_argument("--margin-bp", type=float, default=18)
    ap.add_argument("--name", default=None)
    ap.add_argument("--chronos", action="store_true", help="also export Chronos-2 zero-shot deciles")
    args = ap.parse_args()
    if args.day not in splits.TEST:
        raise SystemExit("export test days only (out-of-sample forecasts)")
    name = args.name or f"{args.day.isoformat()}"

    g = pl.read_parquet(grid_path(DATA, "BTCUSDT", args.day))
    g = add_vol(g)
    s = pick_window(g, args.length, args.target_range_bp)
    seg = g.slice(s, args.length + H)
    rows = seg.to_dicts()
    mids = seg["mid"].to_numpy()
    lo = mids.min() * (1 - args.margin_bp * 1e-4)
    hi = mids.max() * (1 + args.margin_bp * 1e-4)
    price_grid = np.linspace(lo, hi, N_PRICE)
    surf = surface(rows, price_grid)

    train = add_vol(load_days(DATA, "BTCUSDT", splits.TRAIN, ["day", "mid", "valid", f"y_{H}s"])).filter("valid")
    vs = VolScaled(300, H).fit(train, f"y_{H}s")
    forecasts = {"B0 vol-scaled (300 s)": vs.predict(seg.head(args.length))}

    if args.chronos:
        from valleycast.tsfm import Chronos2, run

        sub = g.slice(s - 511, args.length + 511 + H).with_columns(day=pl.lit("x"))
        o = make_origins(sub, 512, H, stride=1)
        o_idx = o.row - 511
        q, _ = run(Chronos2(), o, H)
        full = np.full((args.length, 9), np.nan)
        keep = o_idx < args.length
        full[o_idx[keep]] = q[keep]
        forecasts["Chronos-2 zero-shot"] = full

    payload = {
        "name": name,
        "day": args.day.isoformat(),
        "t0_ms": int(seg["ts"][0]),
        "dt_s": 1,
        "horizon_s": H,
        "length": args.length,
        "mid": [round(float(x), 2) for x in mids],
        "bid": [round(float(x), 2) for x in seg["bid_px_0"]],
        "ask": [round(float(x), 2) for x in seg["ask_px_0"]],
        "price_grid": [round(float(x), 2) for x in price_grid],
        "depth": [[round(float(v), 3) for v in row] for row in surf],
        "quantile_levels": [round(0.1 * i, 1) for i in range(1, 10)],
        "forecasts_bp": {k: [[round(float(x), 3) for x in r] for r in v] for k, v in forecasts.items()},
        "note": "depth = cumulative resting BTC from the touch; forecasts = deciles of 5 s mid change, "
                "fit on train days, this day is out-of-sample",
    }
    out = Path("viz/data") / f"{name}.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.VALLEY_SEGMENTS = window.VALLEY_SEGMENTS || {};\n"
                   f"window.VALLEY_SEGMENTS[{json.dumps(name)}] = {json.dumps(payload, separators=(',', ':'))};\n")
    print(out, f"{out.stat().st_size / 1e6:.2f} MB", "window start", s, "range bp",
          round((mids.max() - mids.min()) / mids.mean() * 1e4, 1))


if __name__ == "__main__":
    main()
