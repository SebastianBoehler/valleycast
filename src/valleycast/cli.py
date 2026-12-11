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

    download_range(args.symbol, args.start, args.end or args.start, args.data)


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


def main() -> None:
    parser = argparse.ArgumentParser(prog="valleycast")
    parser.add_argument("--data", type=Path, default=DATA)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("download", help="download Bybit spot ob200 + trades for a UTC day range")
    p.add_argument("start", type=date.fromisoformat)
    p.add_argument("end", type=date.fromisoformat, nargs="?")
    p.add_argument("--symbol", default="BTCUSDT")
    p.set_defaults(func=_download)

    p = sub.add_parser("replay", help="replay one day into a top-N + depth-band parquet with QA")
    p.add_argument("day", type=date.fromisoformat)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--levels", type=int, default=10)
    p.set_defaults(func=_replay)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
