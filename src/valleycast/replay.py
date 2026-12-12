"""Deterministic L2 replay of a Bybit spot ob200 archive.

Produces one row per book message (post-update state) with:
  * top-N price/size levels per side (model features, "first ten levels"),
  * cumulative resting size within fixed basis-point bands of the mid (the "valley walls"),
  * QA flags: snapshot resets, update-id gaps, feed stalls, crossed/thin books.

The book state is only ever built from messages with exchange ts <= the row's ts,
so downstream code that aligns forecasts on ``ts`` cannot see the future as long as it
uses rows at or before the forecast time.
"""

from __future__ import annotations

import heapq
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import orjson
import polars as pl

BAND_BPS = (1, 2, 5, 10, 25, 50, 100)
STALL_MS = 1_000  # a gap between pushes longer than this marks a stale segment


@dataclass
class ReplayQA:
    messages: int = 0
    snapshots: int = 0
    update_id_gaps: int = 0
    stalls: int = 0
    crossed: int = 0
    thin: int = 0  # fewer than N levels on a side
    max_gap_ms: int = 0
    first_ts: int | None = None
    last_ts: int | None = None
    stall_segments: list[tuple[int, int]] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["stall_segments"] = d["stall_segments"][:50]
        return d


def iter_messages(path: Path):
    """Yield parsed JSON messages from an ob200 .data.zip (or a plain .data/.jsonl)."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            (name,) = zf.namelist()
            with zf.open(name) as raw:
                for line in io.BufferedReader(raw, buffer_size=1 << 22):
                    if line.strip():
                        yield orjson.loads(line)
    else:
        with path.open("rb") as raw:
            for line in raw:
                if line.strip():
                    yield orjson.loads(line)


def replay(path: Path, n_levels: int = 10, bands_bps: tuple[int, ...] = BAND_BPS,
           max_messages: int | None = None) -> tuple[pl.DataFrame, ReplayQA]:
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    qa = ReplayQA()
    last_u: int | None = None
    prev_ts: int | None = None

    n_bands = len(bands_bps)
    band_frac = np.asarray(bands_bps, dtype=np.float64) * 1e-4
    cols_ts, cols_cts, cols_u, cols_flags = [], [], [], []
    bid_px, bid_sz, ask_px, ask_sz = [], [], [], []
    bid_band, ask_band = [], []
    nan_levels = [np.nan] * n_levels

    for i, msg in enumerate(iter_messages(path)):
        if max_messages is not None and i >= max_messages:
            break
        data = msg["data"]
        ts = int(msg["ts"])
        u = int(data["u"])
        flags = 0
        if msg["type"] == "snapshot":
            bids.clear()
            asks.clear()
            qa.snapshots += 1
            flags |= 1  # reset
        else:
            if last_u is None:
                continue  # cannot apply a delta before the first snapshot
            if u != last_u + 1:
                qa.update_id_gaps += 1
                flags |= 2
        for px, sz in data["b"]:
            p, s = float(px), float(sz)
            if s == 0.0:
                bids.pop(p, None)
            else:
                bids[p] = s
        for px, sz in data["a"]:
            p, s = float(px), float(sz)
            if s == 0.0:
                asks.pop(p, None)
            else:
                asks[p] = s
        last_u = u

        if prev_ts is not None:
            gap = ts - prev_ts
            qa.max_gap_ms = max(qa.max_gap_ms, gap)
            if gap > STALL_MS:
                qa.stalls += 1
                qa.stall_segments.append((prev_ts, ts))
                flags |= 4
        prev_ts = ts
        qa.first_ts = ts if qa.first_ts is None else qa.first_ts
        qa.last_ts = ts
        qa.messages += 1

        top_b = heapq.nlargest(n_levels, bids)
        top_a = heapq.nsmallest(n_levels, asks)
        if not top_b or not top_a or top_b[0] >= top_a[0]:
            qa.crossed += 1
            flags |= 8
        if len(top_b) < n_levels or len(top_a) < n_levels:
            qa.thin += 1
            flags |= 16

        bp = top_b + nan_levels[len(top_b):]
        ap = top_a + nan_levels[len(top_a):]
        bid_px.append(bp)
        ask_px.append(ap)
        bid_sz.append([bids[p] for p in top_b] + nan_levels[len(top_b):])
        ask_sz.append([asks[p] for p in top_a] + nan_levels[len(top_a):])

        if top_b and top_a:
            mid = 0.5 * (top_b[0] + top_a[0])
            bp_arr = np.fromiter(bids.keys(), np.float64, len(bids))
            bs_arr = np.fromiter(bids.values(), np.float64, len(bids))
            ap_arr = np.fromiter(asks.keys(), np.float64, len(asks))
            as_arr = np.fromiter(asks.values(), np.float64, len(asks))
            bdist = (mid - bp_arr) / mid
            adist = (ap_arr - mid) / mid
            bid_band.append([float(bs_arr[bdist <= f].sum()) for f in band_frac])
            ask_band.append([float(as_arr[adist <= f].sum()) for f in band_frac])
        else:
            bid_band.append([np.nan] * n_bands)
            ask_band.append([np.nan] * n_bands)

        cols_ts.append(ts)
        cols_cts.append(int(msg.get("cts") or ts))
        cols_u.append(u)
        cols_flags.append(flags)

    out: dict[str, object] = {
        "ts": np.asarray(cols_ts, np.int64),
        "cts": np.asarray(cols_cts, np.int64),
        "u": np.asarray(cols_u, np.int64),
        "flags": np.asarray(cols_flags, np.int16),
    }
    for name, rows in (("bid_px", bid_px), ("bid_sz", bid_sz), ("ask_px", ask_px), ("ask_sz", ask_sz)):
        arr = np.asarray(rows, np.float64)
        for i in range(n_levels):
            out[f"{name}_{i}"] = arr[:, i]
    for name, rows in (("bid_depth", bid_band), ("ask_depth", ask_band)):
        arr = np.asarray(rows, np.float64)
        for j, b in enumerate(bands_bps):
            out[f"{name}_{b}bp"] = arr[:, j]
    df = pl.DataFrame(out).with_columns(
        mid=(pl.col("bid_px_0") + pl.col("ask_px_0")) / 2,
        spread=pl.col("ask_px_0") - pl.col("bid_px_0"),
    )
    return df, qa
