"""E26b data: download, replay, E10 training features and 100 ms grids for the pretraining symbols
(docs/prereg/2026-12-14-e26b-target-excluded-pretrain.md). Resumable; every step skips existing files.

    uv run python experiments/e26_data.py --set sup15x
    uv run python experiments/e26_data.py --set supBe
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import e10_cross_symbol as e10  # noqa: E402
from valleycast import cppbook  # noqa: E402
from valleycast.download import download_range  # noqa: E402
from valleycast.features import tick_size  # noqa: E402
from valleycast.seqdata import build_day  # noqa: E402

DATA = Path("data")
SETS = {
    "sup15x": ([s + "USDT" for s in "HYPE MNT AAVE XRP NEAR LINK INJ PEPE DATA VVV ENA LTC".split()],
               date(2026, 8, 31), date(2026, 9, 23)),
    "supBe": (["BTCUSDT"], date(2026, 8, 7), date(2026, 8, 30)),
    # E26c (docs/prereg/2026-12-14-e26c-pretrain-confirm.md): main fitting Oct 27 - Nov 18 and forward
    # fitting Nov 13 - Dec 5, each with the day before as window history
    "e26c": (["ETHUSDT", "SOLUSDT", "DOGEUSDT"], date(2026, 10, 26), date(2026, 12, 5)),
}


def one(args: tuple[str, date]) -> str:
    sym, d = args
    t = time.perf_counter()
    e10._feat_one(sym, "train", d)  # replays the book if needed, then E10 features + validity
    build_day(DATA, sym, d)
    return f"{sym} {d} {time.perf_counter() - t:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    syms, lo, hi = SETS[a.set]
    days = [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]
    for s in syms:
        download_range(s, lo, hi, DATA)
        cppbook.replay_spot(DATA, s, lo)  # first day alone, so the tick cache is written once
        print(s, "downloaded; tick", tick_size(DATA, s), flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, [(s, d) for s in syms for d in days]):
            print(r, flush=True)


if __name__ == "__main__":
    main()
