"""Command-line entry points: `valleycast download ...`, `valleycast replay ...`."""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

DATA = Path("data")


def _download(args) -> None:
    from .download import download_range

    download_range(args.symbol, args.start, args.end or args.start, args.data, market=args.market)


def _replay(args) -> None:
    from .download import day_dir, verify_manifest
    from .replay import replay

    folder = day_dir(args.data, args.symbol, args.day)
    manifest = verify_manifest(folder)
    t0 = time.perf_counter()
    df, qa = replay(folder / "orderbook.zip", n_levels=args.levels)
    elapsed = time.perf_counter() - t0
    out = args.data / "book" / args.symbol / f"{args.day.isoformat()}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd")
    report = {
        "day": args.day.isoformat(),
        "source_sha256": manifest["files"]["orderbook.zip"]["sha256"],
        "replay_seconds": round(elapsed, 1),
        "rows": df.height,
        "qa": qa.as_dict(),
        "spread_ticks_p50_p99": [
            float(df["spread"].quantile(0.5) / 0.1), float(df["spread"].quantile(0.99) / 0.1)
        ],
        "mid_min_max": [float(df["mid"].min()), float(df["mid"].max())],
    }
    (out.with_suffix(".qa.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def _prepare_one(data: Path, symbol: str, day: date, levels: int) -> str:
    from .dataset import book_path, build_day, grid_path
    from .download import day_dir, verify_manifest
    from .replay import replay

    folder = day_dir(data, symbol, day)
    if not (folder / "manifest.json").exists():
        return f"{day} missing"
    bp = book_path(data, symbol, day)
    if not bp.exists():
        manifest = verify_manifest(folder)
        df, qa = replay(folder / "orderbook.zip", n_levels=levels)
        bp.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(bp, compression="zstd")
        report = {"day": day.isoformat(), "source_sha256": manifest["files"]["orderbook.zip"]["sha256"],
                  "rows": df.height, "qa": qa.as_dict()}
        bp.with_suffix(".qa.json").write_text(json.dumps(report, indent=2) + "\n")
    gp = grid_path(data, symbol, day)
    if not gp.exists():
        g = build_day(data, symbol, day)
        gp.parent.mkdir(parents=True, exist_ok=True)
        g.write_parquet(gp, compression="zstd")
    return f"{day} ok"


def _prepare(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from . import splits

    days = {"main": splits.ALL, "r": splits.ALL_R, "forward": splits.FORWARD}[args.set]
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(_prepare_one, args.data, args.symbol, d, args.levels) for d in days]
        for f in futs:
            print(f.result(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="valleycast")
    parser.add_argument("--data", type=Path, default=DATA)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("download", help="download Bybit spot ob200 + trades for a UTC day range")
    p.add_argument("start", type=date.fromisoformat)
    p.add_argument("end", type=date.fromisoformat, nargs="?")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--market", choices=["spot", "linear"], default="spot")
    p.set_defaults(func=_download)

    p = sub.add_parser("replay", help="replay one day into a top-N + depth-band parquet with QA")
    p.add_argument("day", type=date.fromisoformat)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--levels", type=int, default=10)
    p.set_defaults(func=_replay)

    p = sub.add_parser("prepare", help="replay + build 1 s grid for every split day (parallel)")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--levels", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--set", choices=["main", "r", "forward"], default="main", help="which split's days")
    p.set_defaults(func=_prepare)

    p = sub.add_parser("evaluate", help="score a forecast parquet (ts, q10..q90 in bp) on a split's test days")
    p.add_argument("forecasts", type=Path)
    p.add_argument("--split", choices=["r", "main", "forward"], default="r")
    p.set_defaults(func=lambda a: __import__("valleycast.evaluate", fromlist=["main"]).main(a.forecasts, a.split, a.data))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
