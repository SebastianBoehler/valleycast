"""Bybit linear BTCUSDT perpetual: book replay, trades and the scale-free perp feature set P
of docs/prereg/2026-12-12-perp-lead.md.

Perp values enter a spot forecast at origin t only as-of q = t - D (D = delay in ms), using perp
book messages with ts <= q and perp trades with timestamp <= q. Perp trade timestamps are in
seconds with 0.1 ms resolution; they are rounded **up** to the next millisecond so a trade is
never treated as known before it happened.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from .download import day_dir
from .features import _asof

STALL_MS = 1_000
MASK_BACK_S = 60
LOOKBACKS_S = (1, 5, 30)
ENGINE = Path(__file__).resolve().parents[2] / "cpp" / "build"


def book_path(root: Path, symbol: str, day: date) -> Path:
    return root / "book_linear" / symbol / f"{day.isoformat()}.parquet"


def replay_day(root: Path, symbol: str, day: date) -> Path:
    """Replay the perp ob200 archive with the C++ book builder (bit-identical to replay.py, E05)."""
    out = book_path(root, symbol, day)
    if out.exists():
        return out
    sys.path.insert(0, str(ENGINE))
    import vcengine as ve

    r = ve.replay_book(str(day_dir(root, symbol, day, "linear") / "orderbook.zip"), [5.0])
    cols = {"ts": r["ts"], "flags": r["flags"]}
    for nm in ("bid_px", "bid_sz", "ask_px", "ask_sz"):
        for k in range(5):
            cols[f"{nm}_{k}"] = r[nm][:, k]
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(cols).write_parquet(out)
    return out


def _updates(root: Path, symbol: str, day: date) -> pl.DataFrame:
    b = pl.read_parquet(replay_day(root, symbol, day)).sort("ts")
    bp0, ap0 = b["bid_px_0"].to_numpy(), b["ask_px_0"].to_numpy()
    bs0, as0 = b["bid_sz_0"].to_numpy(), b["ask_sz_0"].to_numpy()
    mid = (bp0 + ap0) / 2
    lr = np.zeros(len(mid))
    lr[1:] = 1e4 * np.diff(np.log(mid))
    # level-1 OFI (same definition as features._ofi)
    pb, qb, pa, qa = (np.roll(x, 1) for x in (bp0, bs0, ap0, as0))
    e = (np.where(bp0 >= pb, bs0, 0.0) - np.where(bp0 <= pb, qb, 0.0)) - (
        np.where(ap0 <= pa, as0, 0.0) - np.where(ap0 >= pa, qa, 0.0))
    e = np.nan_to_num(e)
    e[0] = 0.0
    flags = b["flags"].to_numpy()
    e[(flags & 1) > 0] = 0.0
    gap = np.diff(b["ts"].to_numpy(), prepend=b["ts"][0])
    bid5 = sum(b[f"bid_sz_{k}"].to_numpy() for k in range(5))
    ask5 = sum(b[f"ask_sz_{k}"].to_numpy() for k in range(5))
    up = pl.DataFrame({
        "ts": b["ts"].to_numpy(), "p_mid": mid, "p_c_rv": np.cumsum(lr * lr), "p_c_ofi0": np.cumsum(e),
        "p_c_bad": np.cumsum(((flags & 3) > 0) | (gap > STALL_MS)),
        "p_l1_imb": (bs0 - as0) / (bs0 + as0), "p_cum5_imb": (bid5 - ask5) / (bid5 + ask5), "p_top5": bid5 + ask5,
    })
    return up.unique("ts", keep="last").sort("ts")


def _trades(root: Path, symbol: str, day: date) -> pl.DataFrame:
    t = pl.read_csv(day_dir(root, symbol, day, "linear") / "trades.csv.gz",
                    columns=["timestamp", "side", "size"], schema_overrides={"timestamp": pl.Float64})
    t = t.select(ts=(pl.col("timestamp") * 1000).ceil().cast(pl.Int64),
                 s=pl.when(pl.col("side") == "Buy").then(pl.col("size")).otherwise(-pl.col("size")),
                 v=pl.col("size")).sort("ts", maintain_order=True)
    t = t.with_columns(p_c_tsv=pl.col("s").cum_sum(), p_c_tv=pl.col("v").cum_sum(), p_c_tn=pl.int_range(1, pl.len() + 1))
    return t.group_by("ts", maintain_order=True).last().select("ts", "p_c_tsv", "p_c_tv", "p_c_tn")


def load(root: Path, symbol: str, day: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    return _updates(root, symbol, day), _trades(root, symbol, day)


def features(spot: pl.DataFrame, up: pl.DataFrame, tr: pl.DataFrame, delay_ms: int,
             basis_ref: pl.DataFrame | None = None) -> pl.DataFrame:
    """Append feature set P (as-of t - delay_ms) and `valid_p` to spot rows (needs ts, mid, ret_*s, rv_30s).

    basis_ref (placebo only): spot legs (ts, mid, ret_1s/5s/30s) for the basis level and basis changes.
    The placebo uses the previous day's spot, so its basis is the previous day's basis at the same time
    instead of a 24 h price change."""
    q = spot.select("ts").with_columns(qts=pl.col("ts") - delay_ms)
    ucols = ["p_mid", "p_c_rv", "p_c_ofi0", "p_c_bad", "p_l1_imb", "p_cum5_imb", "p_top5"]
    tcols = ["p_c_tsv", "p_c_tv", "p_c_tn"]

    def at(offset_ms: int, suffix: str) -> pl.DataFrame:
        o = q.select(ts=pl.col("qts"))
        a = _asof(o, up, offset_ms, ucols, suffix)
        b = _asof(o, tr, offset_ms, tcols, suffix).with_columns(pl.col(f"{c}{suffix}" for c in tcols).fill_null(0))
        return a.join(b, on="ts").rename({"ts": "qts"})

    df = spot.with_columns(qts=pl.col("ts") - delay_ms).join(at(0, ""), on="qts", how="left")
    if basis_ref is None:
        df = df.with_columns(b_mid=pl.col("mid"), **{f"b_ret_{L}s": pl.col(f"ret_{L}s") for L in LOOKBACKS_S})
    else:
        df = df.join(basis_ref.select("ts", b_mid="mid", **{f"b_ret_{L}s": f"ret_{L}s" for L in LOOKBACKS_S}),
                     on="ts", how="left")
    for L in (*LOOKBACKS_S, MASK_BACK_S):
        df = df.join(at(L * 1000, f"_m{L}"), on="qts", how="left")
    rv30p = ((pl.col("p_c_rv") - pl.col("p_c_rv_m30")) / 30).clip(0).sqrt()
    basis = lambda pm, sm: 1e4 * (pm - sm) / sm  # noqa: E731
    ex = {}
    for L in LOOKBACKS_S:
        ex[f"p_ret_{L}s"] = 1e4 * (pl.col("p_mid") / pl.col(f"p_mid_m{L}") - 1)
        ex[f"p_minus_s_ret_{L}s"] = ex[f"p_ret_{L}s"] - pl.col(f"ret_{L}s")
        ex[f"p_nofi0_{L}s"] = (pl.col("p_c_ofi0") - pl.col(f"p_c_ofi0_m{L}")) / pl.col("p_top5")
        dv = pl.col("p_c_tv") - pl.col(f"p_c_tv_m{L}")
        ex[f"p_timb_{L}s"] = pl.when(dv > 0).then((pl.col("p_c_tsv") - pl.col(f"p_c_tsv_m{L}")) / dv).otherwise(0.0)
        ex[f"p_ltn_{L}s"] = (pl.col("p_c_tn") - pl.col(f"p_c_tn_m{L}")).cast(pl.Float64).log1p()
    ex["p_basis_bp"] = basis(pl.col("p_mid"), pl.col("b_mid"))
    for L in LOOKBACKS_S:
        smid_l = pl.col("b_mid") / (1 + pl.col(f"b_ret_{L}s") / 1e4)
        ex[f"p_basis_chg_{L}s"] = ex["p_basis_bp"] - basis(pl.col(f"p_mid_m{L}"), smid_l)
    ex["p_l1_imb"] = pl.col("p_l1_imb")
    ex["p_cum5_imb"] = pl.col("p_cum5_imb")
    ex["p_rv_ratio_30s"] = pl.when(pl.col("rv_30s") > 0).then(rv30p / pl.col("rv_30s")).otherwise(None)
    valid_p = (pl.col("p_c_bad") - pl.col(f"p_c_bad_m{MASK_BACK_S}") == 0) & pl.col(f"p_c_bad_m{MASK_BACK_S}").is_not_null()
    keep = spot.columns
    out = df.with_columns(**{k: v for k, v in ex.items() if k not in ("p_l1_imb", "p_cum5_imb")}, valid_p=valid_p)
    out = out.select(*keep, *FEATURES, "valid_p").with_columns(pl.col(FEATURES).fill_nan(None))
    return out


FEATURES = [*[f"{p}_{L}s" for L in LOOKBACKS_S for p in ("p_ret", "p_minus_s_ret", "p_nofi0", "p_timb", "p_ltn")],
            "p_basis_bp", *[f"p_basis_chg_{L}s" for L in LOOKBACKS_S], "p_l1_imb", "p_cum5_imb", "p_rv_ratio_30s"]
