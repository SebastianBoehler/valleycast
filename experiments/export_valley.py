"""Export one replay segment for the valley visualiser (viz/).

Writes viz/data/<name>.js defining window.VALLEY_SEGMENTS[<name>] = {...} so the page also
works from file:// without a server.

Book frames (format 2): the book is sampled as-of every `--frame-ms` (default 100 ms) from the
per-update replay rows. For each frame and side we store the cumulative-depth curve as up to 17
(price, cumulative BTC) knots: the exact top-10 level prices first, then the cumulative bp bands
that lie beyond the 10th level. The viewer evaluates depth at any price by linear interpolation
between knots (0 inside the spread) on the GPU, so the price resolution is not fixed here.

Encoding: prices as uint16 ticks (0.1 USD) above `price_base`, cumulative sizes as uint16 on a
log1p scale, delta-coded along time, column-major, gzipped, base64. Decoded in the page with
DecompressionStream, which also works from file://.

Forecasts stay per second (deciles of the 5 s mid change in bp, one dict entry per model, NaN
where a model has no forecast); this day is a test day, so they are out-of-sample.

    uv run python experiments/export_valley.py --day 2026-12-08 --chronos
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.baselines import VolScaled, add_vol
from valleycast.dataset import book_path, grid_path, load_days
from valleycast.replay import BAND_BPS


DATA = Path("data")
H = 5
N_LEV = 10
N_KNOT = N_LEV + len(BAND_BPS)  # 17 knots per side
TICK = 0.1
C0 = 1e-4  # BTC; log1p scale reference for size quantisation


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


def book_frames(day: date, t0_ms: int, n: int, frame_ms: int) -> pl.DataFrame:
    """Book state as-of each frame time (last replay row with ts <= frame ts)."""
    cols = ["ts"] + [f"{s}_{k}_{i}" for s in ("bid", "ask") for k in ("px", "sz") for i in range(N_LEV)] \
        + [f"{s}_depth_{b}bp" for s in ("bid", "ask") for b in BAND_BPS]
    t1 = t0_ms + (n - 1) * frame_ms
    b = (pl.scan_parquet(book_path(DATA, "BTCUSDT", day)).select(cols)
         .filter(pl.col("ts").is_between(t0_ms - 60_000, t1)).collect().sort("ts"))
    # visible reach per side (distance of the deepest of the <= 200 published levels), C++ replay (E05)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpp" / "build"))
    import vcengine as ve

    r = ve.replay_book(str(DATA / "raw" / "bybit_spot" / "BTCUSDT" / day.isoformat() / "orderbook.zip"), [1.0])
    reach = pl.DataFrame({"ts": r["ts"], "reach_bid_bp": r["reach_bid_bp"], "reach_ask_bp": r["reach_ask_bp"]})
    reach = reach.filter(pl.col("ts").is_between(t0_ms - 60_000, t1)).unique("ts", keep="last").sort("ts")
    b = b.unique("ts", keep="last").sort("ts").join(reach, on="ts", how="left")
    frames = pl.DataFrame({"ts": t0_ms + np.arange(n, dtype=np.int64) * frame_ms})
    return frames.join_asof(b, on="ts", strategy="backward")


def side_knots(f: pl.DataFrame, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(N, 17) knot prices and cumulative sizes, ordered outward from the touch."""
    px = np.column_stack([f[f"{side}_px_{i}"].to_numpy() for i in range(N_LEV)])
    sz = np.column_stack([f[f"{side}_sz_{i}"].to_numpy() for i in range(N_LEV)])
    for i in range(1, N_LEV):  # thin book: missing level -> repeat previous price with size 0
        miss = ~np.isfinite(px[:, i])
        px[miss, i], sz[miss, i] = px[miss, i - 1], 0.0
    sz = np.nan_to_num(sz)
    cum = np.cumsum(sz, axis=1)
    bid0, ask0 = f["bid_px_0"].to_numpy(), f["ask_px_0"].to_numpy()
    mid = (bid0 + ask0) / 2
    sign = 1 if side == "ask" else -1
    band_px = mid[:, None] * (1 + sign * np.asarray(BAND_BPS)[None, :] * 1e-4)
    band_c = np.column_stack([f[f"{side}_depth_{b}bp"].to_numpy() for b in BAND_BPS])
    # bands inside the 10th level carry no extra information: collapse them onto the 10th knot
    near = (band_px <= px[:, -1:]) if side == "ask" else (band_px >= px[:, -1:])
    band_px = np.where(near, px[:, -1:], band_px)
    band_c = np.where(near, cum[:, -1:], band_c)
    # bands beyond the visible reach are censored (their sum is just "everything shown"): collapse
    # them onto the deepest visible level; the viewer renders beyond the last knot as unobserved
    reach_px = mid * (1 + sign * f[f"reach_{side}_bp"].to_numpy() * 1e-4)
    far = np.asarray(BAND_BPS)[None, :] > f[f"reach_{side}_bp"].to_numpy()[:, None]
    band_px = np.where(far, reach_px[:, None], band_px)
    p = np.concatenate([px, band_px], axis=1)
    c = np.maximum.accumulate(np.concatenate([cum, band_c], axis=1), axis=1)
    return p, c


def pack(cols: np.ndarray) -> str:
    """uint16 (N, K) -> delta along time, column-major, gzip, base64."""
    d = np.diff(cols.astype(np.int64), axis=0, prepend=0) % 65536
    raw = np.ascontiguousarray(d.astype("<u2").T).tobytes()
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=date.fromisoformat, default=date(2026, 12, 8))
    ap.add_argument("--length", type=int, default=600)
    ap.add_argument("--target-range-bp", type=float, default=60)
    ap.add_argument("--frame-ms", type=int, default=100)
    ap.add_argument("--name", default=None)
    ap.add_argument("--chronos", action="store_true", help="also export Chronos-2 zero-shot deciles")
    ap.add_argument("--lgbm", action="store_true", help="also export LightGBM B1/B2 deciles")
    ap.add_argument("--models", choices=["e02", "e04_main", "e04_r"], default="e04_main",
                    help="which saved LightGBM models: e02 (B1/B2 absolute depth) or e04_* (B1/B2n scale-free "
                         "depth). The day must be a test or forward day for that split.")
    args = ap.parse_args()
    oos = splits.TEST_R if args.models == "e04_r" else splits.TEST + splits.FORWARD
    if args.day not in oos:
        raise SystemExit(f"export out-of-sample days for {args.models} only")
    if 1000 % args.frame_ms:
        raise SystemExit("--frame-ms must divide 1000")
    name = args.name or f"{args.day.isoformat()}"

    g = pl.read_parquet(grid_path(DATA, "BTCUSDT", args.day))
    g = add_vol(g)
    s = pick_window(g, args.length, args.target_range_bp)
    seg = g.slice(s, args.length + H)
    t0_ms = int(seg["ts"][0])
    per_s = 1000 // args.frame_ms
    n = (args.length + H) * per_s - per_s + 1  # frames 0 .. (length+H-1) s inclusive

    f = book_frames(args.day, t0_ms, n, args.frame_ms)
    knots = {sd: side_knots(f, sd) for sd in ("bid", "ask")}
    mid = (f["bid_px_0"].to_numpy() + f["ask_px_0"].to_numpy()) / 2
    # frames on whole seconds must agree with the 1 s grid the forecasts were made on
    assert np.allclose(mid[::per_s], seg["mid"].to_numpy(), atol=1e-6), "frame/grid mid mismatch"

    all_p = np.concatenate([knots[sd][0] for sd in knots], axis=1)
    all_c = np.concatenate([knots[sd][1] for sd in knots], axis=1)
    assert np.isfinite(all_p).all() and np.isfinite(all_c).all()
    price_base = float(np.floor(all_p.min()) - 1.0)
    qp = np.rint((all_p - price_base) / TICK)
    if qp.max() >= 65535:
        raise SystemExit("price span too wide for uint16 ticks")
    c_max = float(all_c.max()) * 1.001
    L = float(np.log1p(c_max / C0))
    qc = np.rint(np.log1p(all_c / C0) / L * 65535)
    # column order: bid_px[17], ask_px[17], bid_cum[17], ask_cum[17]
    cols = np.concatenate([qp, qc], axis=1).astype(np.uint16)
    err_c = np.abs(C0 * np.expm1(qc / 65535 * L) - all_c).max()

    train_days = splits.TRAIN_R if args.models == "e04_r" else splits.TRAIN
    train = add_vol(load_days(DATA, "BTCUSDT", train_days, ["day", "mid", "valid", f"y_{H}s"])).filter("valid")
    vs = VolScaled(300, H).fit(train, f"y_{H}s")
    forecasts = {"B0 vol-scaled (300 s)": vs.predict(seg.head(args.length))}

    # LightGBM before torch: both ship an OpenMP runtime and segfault if torch loads first
    if args.lgbm:
        from valleycast.features import add_sigma, build, load_quantile_models, predict_bp

        origins = t0_ms + 1000 * np.arange(args.length, dtype=np.int64)
        feats = add_sigma(build(DATA, "BTCUSDT", args.day, origins)).sort("ts")
        assert np.allclose(feats["mid"].to_numpy(), seg["mid"].to_numpy()[: args.length], atol=1e-6)
        test_days = splits.TEST_R if args.models == "e04_r" else splits.TEST + splits.FORWARD
        assert args.day in test_days, f"{args.day} is not out-of-sample for {args.models}"
        deep = ("B2", "B2 deeper book (LightGBM)") if args.models == "e02" else \
            ("B2n", "B2 deeper book, scale-free (LightGBM B2n)")
        for key, label in (("B1", "B1 top of book (LightGBM)"), deep):
            forecasts[label] = predict_bp(load_quantile_models(DATA / "models" / args.models / key), feats)

    if args.chronos:
        from valleycast.tsfm import Chronos2, make_origins, run

        sub = g.slice(s - 511, args.length + 511 + H).with_columns(day=pl.lit("x"))
        o = make_origins(sub, 512, H, stride=1)
        o_idx = o.row - 511
        q, _ = run(Chronos2(), o, H)
        full = np.full((args.length, 9), np.nan)
        keep = o_idx < args.length
        full[o_idx[keep]] = q[keep]
        forecasts["Chronos-2 zero-shot"] = full

    payload = {
        "format": 2,
        "name": name,
        "symbol": "BTCUSDT",
        "venue": "Bybit spot ob200",
        "day": args.day.isoformat(),
        "t0_ms": t0_ms,
        "length": args.length,           # seconds with a forecast origin
        "horizon_s": H,
        "forecast_dt_s": 1,              # forecasts_bp[model][i] is made at t0 + i s
        "frame_ms": args.frame_ms,
        "n_frames": n,
        "book": {
            "knots": N_KNOT,
            "levels": N_LEV,
            "columns": "bid_px[17], ask_px[17], bid_cum[17], ask_cum[17]; knots ordered outward from the touch",
            "price_base": price_base,
            "price_tick": TICK,
            "cum_c0": C0,
            "cum_log_range": L,          # cum = c0 * expm1(q / 65535 * cum_log_range)
            "encoding": "uint16 delta-along-time mod 2^16, column-major, gzip, base64",
            "data": pack(cols),
        },
        "quantile_levels": [round(0.1 * i, 1) for i in range(1, 10)],
        "forecasts_bp": {k: [[round(float(x), 3) for x in r] for r in v] for k, v in forecasts.items()},
        "note": "book = as-of replay state per frame (top-10 levels exact, cumulative bp bands beyond, "
                "censored bands collapsed onto the deepest visible ob200 level); "
                "forecasts = deciles of 5 s mid change, fit on train days, this day is out-of-sample",
    }
    out = Path("viz/data") / f"{name}.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.VALLEY_SEGMENTS = window.VALLEY_SEGMENTS || {};\n"
                   f"window.VALLEY_SEGMENTS[{json.dumps(name)}] = {json.dumps(payload, separators=(',', ':'))};\n")
    print(out, f"{out.stat().st_size / 1e6:.2f} MB", f"{n} frames @ {args.frame_ms} ms",
          "window start", s, "range bp", round((mid.max() - mid.min()) / mid.mean() * 1e4, 1),
          f"max cum quant err {err_c:.2e} BTC")


if __name__ == "__main__":
    main()
