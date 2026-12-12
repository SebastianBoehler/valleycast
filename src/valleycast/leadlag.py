"""Symmetric spot <-> perp feature family O (docs/prereg/2026-12-12-leadlag.md, E09).

Both markets get the same features from the same code. A market's values at origin t are taken
as-of q = t - D: book messages with ts <= q and trades with ts <= q. Perp trade times are rounded
up to the next ms (perp._trades), and spot trade times are already in ms.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from . import features as spot_feat
from . import perp
from .dataset import book_path as spot_book_path

STALL_MS = 1_000
LOOKBACKS_S = (1, 5, 30)
MASK_BACK_S = 62
DAY_MS = 86_400_000
O_NAMES = [*[f"{p}_{L}s" for L in LOOKBACKS_S for p in ("ret", "nofi", "timb", "ltn")],
           "l1_imb", "cum5_imb", "rv30", "spread_bp"]
UCOLS = ["mid", "c_rv", "c_ofi0", "c_bad", "l1_imb", "cum5_imb", "top5", "spread_bp", "uts"]
TCOLS = ["c_tsv", "c_tv", "c_tn"]


def updates(b: pl.DataFrame) -> pl.DataFrame:
    """Generic per-update table from a replayed book with columns ts, flags, {bid,ask}_{px,sz}_{0..4}."""
    b = b.sort("ts")
    bp0, ap0 = b["bid_px_0"].to_numpy(), b["ask_px_0"].to_numpy()
    bs0, as0 = b["bid_sz_0"].to_numpy(), b["ask_sz_0"].to_numpy()
    mid = (bp0 + ap0) / 2
    lr = np.zeros(len(mid))
    lr[1:] = 1e4 * np.diff(np.log(mid))
    pb, qb, pa, qa = (np.roll(x, 1) for x in (bp0, bs0, ap0, as0))
    e = (np.where(bp0 >= pb, bs0, 0.0) - np.where(bp0 <= pb, qb, 0.0)) - (
        np.where(ap0 <= pa, as0, 0.0) - np.where(ap0 >= pa, qa, 0.0))
    e = np.nan_to_num(e)
    e[0] = 0.0
    flags = b["flags"].to_numpy()
    e[(flags & 1) > 0] = 0.0
    lr[(flags & 1) > 0] = 0.0
    ts = b["ts"].to_numpy()
    gap = np.diff(ts, prepend=ts[0])
    bid5 = sum(b[f"bid_sz_{k}"].to_numpy() for k in range(5))
    ask5 = sum(b[f"ask_sz_{k}"].to_numpy() for k in range(5))
    up = pl.DataFrame({
        "ts": ts, "uts": ts, "mid": mid, "c_rv": np.cumsum(lr * lr), "c_ofi0": np.cumsum(e),
        "c_bad": np.cumsum(((flags & 3) > 0) | (gap > STALL_MS)),
        "l1_imb": (bs0 - as0) / (bs0 + as0), "cum5_imb": (bid5 - ask5) / (bid5 + ask5), "top5": bid5 + ask5,
        "spread_bp": 1e4 * (ap0 - bp0) / mid,
    })
    return up.unique("ts", keep="last").sort("ts")


def load_market(root: Path, symbol: str, day: date, market: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    if market == "spot":
        b = pl.read_parquet(spot_book_path(root, symbol, day),
                            columns=["ts", "flags", *[f"{s}_{x}_{k}" for s in ("bid", "ask") for x in ("px", "sz")
                                                      for k in range(5)]])
        tr = spot_feat._trades(root, symbol, day)
    else:
        b = pl.read_parquet(perp.replay_day(root, symbol, day))
        tr = perp._trades(root, symbol, day).rename({"p_c_tsv": "c_tsv", "p_c_tv": "c_tv", "p_c_tn": "c_tn"})
    return updates(b), tr


def block(origins: np.ndarray, up: pl.DataFrame, tr: pl.DataFrame, delay_ms: int) -> pl.DataFrame:
    """O features as-of q = t - delay_ms, plus mid at q - L, validity and update age. Indexed by t."""
    o = pl.DataFrame({"ts": origins.astype(np.int64)})

    def at(offset_ms: int, suffix: str, cols=UCOLS) -> pl.DataFrame:
        a = spot_feat._asof(o, up, delay_ms + offset_ms, cols, suffix)
        b = spot_feat._asof(o, tr, delay_ms + offset_ms, TCOLS, suffix).with_columns(
            pl.col(f"{c}{suffix}" for c in TCOLS).fill_null(0))
        return a.join(b, on="ts")

    df = at(0, "")
    for L in LOOKBACKS_S:
        df = df.join(at(L * 1000, f"_m{L}"), on="ts")
    df = df.join(at(MASK_BACK_S * 1000, "_mm", ["c_bad"]).select("ts", "c_bad_mm"), on="ts")
    ex = {}
    for L in LOOKBACKS_S:
        ex[f"ret_{L}s"] = 1e4 * (pl.col("mid") / pl.col(f"mid_m{L}") - 1)
        ex[f"nofi_{L}s"] = (pl.col("c_ofi0") - pl.col(f"c_ofi0_m{L}")) / pl.col("top5")
        dv = pl.col("c_tv") - pl.col(f"c_tv_m{L}")
        ex[f"timb_{L}s"] = pl.when(dv > 0).then((pl.col("c_tsv") - pl.col(f"c_tsv_m{L}")) / dv).otherwise(0.0)
        ex[f"ltn_{L}s"] = (pl.col("c_tn") - pl.col(f"c_tn_m{L}")).cast(pl.Float64).log1p()
    ex["rv30"] = ((pl.col("c_rv") - pl.col("c_rv_m30")) / 30).clip(0).sqrt()
    q = pl.col("ts") - delay_ms
    ok = (pl.col("c_bad") == pl.col("c_bad_mm")) & pl.col("c_bad_mm").is_not_null() & (q - pl.col("uts") <= STALL_MS)
    return df.with_columns(**ex, ok=ok).select(
        "ts", *O_NAMES, "mid", *[pl.col(f"mid_m{L}") for L in LOOKBACKS_S], "ok").with_columns(
        pl.col(O_NAMES).fill_nan(None))


def label(origins: np.ndarray, up: pl.DataFrame, horizon_ms: int = 5_000) -> pl.DataFrame:
    """y (bp), sigma inputs rv300/rv30 at t, and label validity: no bad event in (t, t+h], fresh at t+h."""
    o = pl.DataFrame({"ts": origins.astype(np.int64)})
    now = spot_feat._asof(o, up, 0, ["mid", "c_rv", "c_bad"], "")
    fut = spot_feat._asof(o, up, -horizon_ms, ["mid", "c_bad", "uts"], "_f")
    r30 = spot_feat._asof(o, up, 30_000, ["c_rv"], "_m30")
    r300 = spot_feat._asof(o, up, 300_000, ["c_rv"], "_m300")
    df = now.join(fut, on="ts").join(r30, on="ts").join(r300, on="ts")
    return df.select(
        "ts", y=1e4 * (pl.col("mid_f") - pl.col("mid")) / pl.col("mid"),
        rv30=((pl.col("c_rv") - pl.col("c_rv_m30")) / 30).clip(0).sqrt(),
        rv300=((pl.col("c_rv") - pl.col("c_rv_m300")) / 300).clip(0).sqrt(),
        label_ok=(pl.col("c_bad_f") == pl.col("c_bad")) & (pl.col("ts") + horizon_ms - pl.col("uts_f") <= STALL_MS))


def assemble(own: pl.DataFrame, cross: pl.DataFrame | None, basis_own: pl.DataFrame | None = None) -> pl.DataFrame:
    """Model inputs for one direction: own O at t (prefix own_), and if given, cross O at t-D (prefix
    x_) with basis and relative-return features. `own`/`cross` are block() outputs on the same ts.
    basis_own (placebo only): the own-market leg for the basis level and changes. The placebo passes
    the previous day's own stream, so its basis is yesterday's basis at the same time."""
    bo = own if basis_own is None else basis_own
    X = own.select("ts", *[pl.col(c).alias(f"own_{c}") for c in O_NAMES], own_mid="mid",
                   **{f"own_mid_m{L}": f"mid_m{L}" for L in LOOKBACKS_S})
    if cross is None:
        return X.drop([c for c in X.columns if c.startswith("own_mid")])
    C = cross.select("ts", *[pl.col(c).alias(f"x_{c}") for c in O_NAMES], x_mid="mid",
                     **{f"x_mid_m{L}": f"mid_m{L}" for L in LOOKBACKS_S})
    B = bo.select("ts", b_mid="mid", **{f"b_mid_m{L}": f"mid_m{L}" for L in LOOKBACKS_S})
    X = X.join(C, on="ts").join(B, on="ts")
    basis = 1e4 * (pl.col("x_mid") - pl.col("b_mid")) / pl.col("b_mid")
    ex = {"basis_bp": basis}
    for L in LOOKBACKS_S:
        ex[f"basis_chg_{L}s"] = basis - 1e4 * (pl.col(f"x_mid_m{L}") - pl.col(f"b_mid_m{L}")) / pl.col(f"b_mid_m{L}")
        ex[f"x_minus_own_ret_{L}s"] = pl.col(f"x_ret_{L}s") - pl.col(f"own_ret_{L}s")
    X = X.with_columns(**ex)
    return X.drop([c for c in X.columns if "_mid" in c])


def cross_names() -> list[str]:
    return [*[f"x_{c}" for c in O_NAMES], "basis_bp", *[f"basis_chg_{L}s" for L in LOOKBACKS_S],
            *[f"x_minus_own_ret_{L}s" for L in LOOKBACKS_S]]


def own_names() -> list[str]:
    return [f"own_{c}" for c in O_NAMES]
