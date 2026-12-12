"""Update-anchored features for B1 (top of book) and B2 (B1 + deeper book) at arbitrary origins.

Every feature at origin t uses only book updates with ts <= t and trades with timestamp <= t.
Windowed quantities are differences of per-day cumulative sums looked up as-of t and t - L,
so a window feature equals "sum over updates in (t - L, t]".

Label: y_h = 1e4 * (mid(t + h) - mid(t)) / mid(t), with mid(t + h) as-of the last update
<= t + h. Validity: no reset / update-id gap / > 1 s stall in [t - MASK_BACK_S, t + h].
"""

from __future__ import annotations

import json

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from .dataset import book_path

LOOKBACKS_S = (1, 5, 30)
RET_LOOKBACKS_S = (1, 5, 10, 30, 60)
OFI_LEVELS = 5
MASK_BACK_S = 60
STALL_MS = 1_000
HORIZON_S = 5
TICK = 0.1


def day_start_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)


def scoring_origins(day: date) -> np.ndarray:
    """Shared scoring origins: one per 5 s block, phase cycling through the 50 x 100 ms slots."""
    k = np.arange(86_400 // 5)
    return day_start_ms(day) + 5_000 * k + (k % 50) * 100


def training_origins(day: date, every_s: int = 2) -> np.ndarray:
    k = np.arange(86_400 // every_s)
    return day_start_ms(day) + every_s * 1_000 * k + (k % 10) * 100


def _ofi(px: np.ndarray, sz: np.ndarray, side: int) -> np.ndarray:
    """Cont-style order-flow contribution per update for one level (side=+1 bid, -1 ask)."""
    p0, q0 = np.roll(px, 1), np.roll(sz, 1)
    p0[0], q0[0] = px[0], sz[0]
    if side > 0:
        e = np.where(px >= p0, sz, 0.0) - np.where(px <= p0, q0, 0.0)
    else:
        e = -(np.where(px <= p0, sz, 0.0) - np.where(px >= p0, q0, 0.0))
    return np.nan_to_num(e)


def _updates(root: Path, symbol: str, day: date) -> pl.DataFrame:
    b = pl.read_parquet(book_path(root, symbol, day)).sort("ts")
    mid = b["mid"].to_numpy()
    lr = np.zeros(len(mid))
    lr[1:] = 1e4 * np.diff(np.log(mid))
    cols: dict[str, np.ndarray] = {"ts": b["ts"].to_numpy(), "mid": mid}
    cols["c_rv"] = np.cumsum(lr * lr)
    cols["c_mid_moves"] = np.cumsum(np.abs(lr) > 0)
    for k in range(OFI_LEVELS):
        e = _ofi(b[f"bid_px_{k}"].to_numpy(), b[f"bid_sz_{k}"].to_numpy(), +1) + _ofi(
            b[f"ask_px_{k}"].to_numpy(), b[f"ask_sz_{k}"].to_numpy(), -1)
        e[0] = 0.0
        e[(b["flags"].to_numpy() & 1) > 0] = 0.0  # no flow across a snapshot reset
        cols[f"c_ofi{k}"] = np.cumsum(e)
    gap = np.diff(b["ts"].to_numpy(), prepend=b["ts"][0])
    bad = ((b["flags"].to_numpy() & 3) > 0) | (gap > STALL_MS)
    cols["c_bad"] = np.cumsum(bad)
    up = pl.DataFrame(cols)
    keep = ["ts"] + [f"{s}_{x}_{k}" for s in ("bid", "ask") for x in ("px", "sz") for k in range(10)] + \
        [f"{s}_depth_{w}bp" for s in ("bid", "ask") for w in (1, 2, 5, 10, 25)]
    return up.join(b.select(keep), on="ts", how="left").unique("ts", keep="last").sort("ts")


def _trades(root: Path, symbol: str, day: date) -> pl.DataFrame:
    t = pl.read_csv(root / "raw" / "bybit_spot" / symbol / day.isoformat() / "trades.csv.gz")
    t = t.select(
        ts=pl.col("timestamp").cast(pl.Int64),
        s=pl.when(pl.col("side") == "buy").then(pl.col("volume")).otherwise(-pl.col("volume")),
        v=pl.col("volume"),
    ).sort("ts")
    t = t.with_columns(c_tsv=pl.col("s").cum_sum(), c_tv=pl.col("v").cum_sum(), c_tn=pl.int_range(1, pl.len() + 1))
    return t.group_by("ts", maintain_order=True).last().select("ts", "c_tsv", "c_tv", "c_tn")


def _asof(origins: pl.DataFrame, table: pl.DataFrame, offset_ms: int, cols: list[str], suffix: str) -> pl.DataFrame:
    q = origins.select("ts").with_columns(q=pl.col("ts") - offset_ms).sort("q")
    j = q.join_asof(table.select(["ts", *cols]).rename({"ts": "q"}), on="q", strategy="backward")
    return j.select(["ts", *[pl.col(c).alias(f"{c}{suffix}") for c in cols]])


def tick_size(root: Path, symbol: str) -> float:
    """Price tick of a symbol: BTCUSDT is fixed (0.1); others are inferred once as the smallest
    positive best-ask minus best-bid seen on their first replayed day, cached in tick.json."""
    if symbol == "BTCUSDT":
        return TICK
    f = root / "book" / symbol / "tick.json"
    if f.exists():
        return json.loads(f.read_text())["tick"]
    first = sorted((root / "book" / symbol).glob("*.parquet"))[0]
    b = pl.read_parquet(first, columns=["bid_px_0", "ask_px_0"])
    spr = (b["ask_px_0"] - b["bid_px_0"]).to_numpy()
    tick = float(f"{spr[spr > 0].min():.10g}")
    f.write_text(json.dumps({"tick": tick, "from": first.name}) + "\n")
    return tick


def build(root: Path, symbol: str, day: date, origins_ms: np.ndarray) -> pl.DataFrame:
    return build_from(_updates(root, symbol, day), _trades(root, symbol, day), origins_ms, day,
                      tick=tick_size(root, symbol))


def build_from(up: pl.DataFrame, tr: pl.DataFrame, origins_ms: np.ndarray, day: date, tick: float = TICK) -> pl.DataFrame:
    o = pl.DataFrame({"ts": np.sort(origins_ms).astype(np.int64)})

    now = o.sort("ts").join_asof(up.rename({"ts": "book_ts"}).with_columns(ts=pl.col("book_ts")), on="ts",
                                 strategy="backward")
    now = now.join_asof(tr.rename({"ts": "tr_ts"}).with_columns(ts=pl.col("tr_ts")), on="ts", strategy="backward")
    now = now.with_columns(pl.col("c_tsv", "c_tv", "c_tn").fill_null(0))

    cum_cols = ["mid", "c_rv", "c_mid_moves", *[f"c_ofi{k}" for k in range(OFI_LEVELS)], "c_bad",
                "bid_depth_5bp", "ask_depth_5bp", "bid_sz_0", "ask_sz_0"]
    lb = sorted(set(LOOKBACKS_S) | set(RET_LOOKBACKS_S) | {300, MASK_BACK_S})
    for L in lb:
        now = now.join(_asof(o, up, L * 1000, cum_cols, f"_m{L}"), on="ts", how="left")
        now = now.join(_asof(o, tr, L * 1000, ["c_tsv", "c_tv", "c_tn"], f"_m{L}"), on="ts", how="left").with_columns(
            pl.col(f"c_tsv_m{L}", f"c_tv_m{L}", f"c_tn_m{L}").fill_null(0))
    fut = _asof(o, up, -HORIZON_S * 1000, ["mid", "c_bad"], "_fut")
    now = now.join(fut, on="ts", how="left")

    mid = pl.col("mid")
    f = now.with_columns(
        book_age_ms=pl.col("ts") - pl.col("book_ts"),
        y=1e4 * (pl.col("mid_fut") - mid) / mid,
        valid=(pl.col("c_bad_fut") - pl.col(f"c_bad_m{MASK_BACK_S}") == 0)
        & pl.col(f"c_bad_m{MASK_BACK_S}").is_not_null()
        & pl.col("mid_fut").is_not_null(),
    )
    exprs: dict[str, pl.Expr] = {}
    # --- B1: price history, volatility, top of book, top-level flow, trades
    for L in RET_LOOKBACKS_S:
        exprs[f"ret_{L}s"] = 1e4 * (mid / pl.col(f"mid_m{L}") - 1)
    for L in (30, 300):
        exprs[f"rv_{L}s"] = ((pl.col("c_rv") - pl.col(f"c_rv_m{L}")) / L).clip(0).sqrt()
    for L in (5, 30):
        exprs[f"moves_{L}s"] = pl.col("c_mid_moves") - pl.col(f"c_mid_moves_m{L}")
    exprs["spread_ticks"] = (pl.col("ask_px_0") - pl.col("bid_px_0")) / tick
    exprs["l1_imb"] = (pl.col("bid_sz_0") - pl.col("ask_sz_0")) / (pl.col("bid_sz_0") + pl.col("ask_sz_0"))
    exprs["l1_log_bid"] = pl.col("bid_sz_0").log1p()
    exprs["l1_log_ask"] = pl.col("ask_sz_0").log1p()
    exprs["book_age_ms"] = pl.col("book_age_ms")
    for L in LOOKBACKS_S:
        exprs[f"ofi0_{L}s"] = pl.col("c_ofi0") - pl.col(f"c_ofi0_m{L}")
        exprs[f"tsv_{L}s"] = pl.col("c_tsv") - pl.col(f"c_tsv_m{L}")
        exprs[f"tv_{L}s"] = pl.col("c_tv") - pl.col(f"c_tv_m{L}")
        exprs[f"tn_{L}s"] = (pl.col("c_tn") - pl.col(f"c_tn_m{L}")).cast(pl.Float64)
        exprs[f"l1_bid_chg_{L}s"] = pl.col("bid_sz_0") - pl.col(f"bid_sz_0_m{L}")
        exprs[f"l1_ask_chg_{L}s"] = pl.col("ask_sz_0") - pl.col(f"ask_sz_0_m{L}")
    b1 = list(exprs)
    # --- B2: levels 2-10, multi-level OFI, near-touch bands and their changes
    cb = sum(pl.col(f"bid_sz_{i}") for i in range(1))
    ca = sum(pl.col(f"ask_sz_{i}") for i in range(1))
    for k in range(1, 10):
        cb = cb + pl.col(f"bid_sz_{k}")
        ca = ca + pl.col(f"ask_sz_{k}")
        if k in (1, 2, 4, 9):
            exprs[f"cum_imb_l{k + 1}"] = (cb - ca) / (cb + ca)
            exprs[f"cum_log_bid_l{k + 1}"] = cb.log1p()
            exprs[f"cum_log_ask_l{k + 1}"] = ca.log1p()
    for k in (1, 2, 3, 4):
        exprs[f"lvl_imb_{k + 1}"] = (pl.col(f"bid_sz_{k}") - pl.col(f"ask_sz_{k}")) / (
            pl.col(f"bid_sz_{k}") + pl.col(f"ask_sz_{k}"))
    exprs["reach_bid_bp"] = 1e4 * (pl.col("bid_px_0") - pl.col("bid_px_9")) / mid
    exprs["reach_ask_bp"] = 1e4 * (pl.col("ask_px_9") - pl.col("ask_px_0")) / mid
    exprs["gap_bid_l2_ticks"] = (pl.col("bid_px_0") - pl.col("bid_px_1")) / tick
    exprs["gap_ask_l2_ticks"] = (pl.col("ask_px_1") - pl.col("ask_px_0")) / tick
    for w in (1, 2, 5):
        exprs[f"band_imb_{w}bp"] = (pl.col(f"bid_depth_{w}bp") - pl.col(f"ask_depth_{w}bp")) / (
            pl.col(f"bid_depth_{w}bp") + pl.col(f"ask_depth_{w}bp"))
        exprs[f"band_log_tot_{w}bp"] = (pl.col(f"bid_depth_{w}bp") + pl.col(f"ask_depth_{w}bp")).log1p()
    for L in LOOKBACKS_S:
        for k in range(1, OFI_LEVELS):
            exprs[f"ofi{k}_{L}s"] = pl.col(f"c_ofi{k}") - pl.col(f"c_ofi{k}_m{L}")
        exprs[f"band5_bid_chg_{L}s"] = pl.col("bid_depth_5bp") - pl.col(f"bid_depth_5bp_m{L}")
        exprs[f"band5_ask_chg_{L}s"] = pl.col("ask_depth_5bp") - pl.col(f"ask_depth_5bp_m{L}")
    b2_extra = [k for k in exprs if k not in b1]
    # --- B2n: scale-free depth (no absolute sizes / reach); see docs/prereg/2026-12-12-depth-replication.md
    top5 = sum(pl.col(f"{sd}_sz_{i}") for sd in ("bid", "ask") for i in range(5))
    imb5 = lambda b, a: (b - a) / (b + a)  # noqa: E731
    for L in LOOKBACKS_S:
        for k in range(1, OFI_LEVELS):
            exprs[f"n_ofi{k}_{L}s"] = (pl.col(f"c_ofi{k}") - pl.col(f"c_ofi{k}_m{L}")) / top5
        for sd in ("bid", "ask"):
            exprs[f"n_band5_{sd}_rchg_{L}s"] = pl.col(f"{sd}_depth_5bp") / pl.col(f"{sd}_depth_5bp_m{L}") - 1
        exprs[f"n_band5_imb_chg_{L}s"] = imb5(pl.col("bid_depth_5bp"), pl.col("ask_depth_5bp")) - imb5(
            pl.col("bid_depth_5bp_m" + str(L)), pl.col("ask_depth_5bp_m" + str(L)))
    n_extra = [k for k in exprs if k not in b1 and k not in b2_extra]
    out = f.with_columns(**exprs).select(["ts", "y", "valid", "mid", *b1, *b2_extra, *n_extra]).with_columns(
        day=pl.lit(day.isoformat()))
    out = out.with_columns(pl.col(pl.Float64).fill_nan(None))
    return out


def feature_sets(df: pl.DataFrame) -> tuple[list[str], list[str]]:
    skip = {"ts", "y", "valid", "mid", "day", "sigma", "z", "az"}  # never let targets in
    cols = [c for c in df.columns if c not in skip]
    b2_markers = ("cum_", "lvl_imb_", "reach_", "gap_", "band_", "band5_") + tuple(
        f"ofi{k}_" for k in range(1, OFI_LEVELS))
    cols = [c for c in cols if not c.startswith("n_")]  # B2 = exactly the E02 set
    b1 = [c for c in cols if not c.startswith(b2_markers)]
    return b1, cols


# Scale-free depth features re-used from the E02 set (imbalances and tick gaps only).
DEPTH_NORMALIZED_REUSED = [
    *[f"lvl_imb_{k}" for k in (2, 3, 4, 5)],
    *[f"cum_imb_l{k}" for k in (2, 3, 5, 10)],
    *[f"band_imb_{w}bp" for w in (1, 2, 5)],
    "gap_bid_l2_ticks", "gap_ask_l2_ticks",
]


def feature_set_b2n(df: pl.DataFrame) -> list[str]:
    """B1 + scale-free depth (pre-registered set DEPTH_NORMALIZED)."""
    b1, _ = feature_sets(df)
    return b1 + DEPTH_NORMALIZED_REUSED + [c for c in df.columns if c.startswith("n_")]


SIGMA_FLOOR = 0.05  # bp per sqrt(s)


def add_sigma(df: pl.DataFrame, horizon_s: int = HORIZON_S) -> pl.DataFrame:
    """Causal scale sigma = max(rv_300s | rv_30s | floor) * sqrt(h) and standardized target z = y / sigma."""
    s = pl.coalesce(pl.col("rv_300s"), pl.col("rv_30s"), pl.lit(SIGMA_FLOOR)).clip(SIGMA_FLOOR) * np.sqrt(horizon_s)
    return df.with_columns(sigma=s).with_columns(z=pl.col("y") / pl.col("sigma"))


def load_quantile_models(model_dir: Path) -> list:
    """Load the 9 decile boosters saved by experiments/e02_lgbm_depth.py (q10 … q90)."""
    import lightgbm as lgb

    return [lgb.Booster(model_file=str(model_dir / f"q{q:02d}.txt")) for q in range(10, 100, 10)]


def predict_bp(boosters: list, df: pl.DataFrame) -> np.ndarray:
    """Decile forecasts of the h-second mid change in bp (sorted), from z-space boosters."""
    cols = boosters[0].feature_name()
    X = df.select(cols).to_numpy()
    qz = np.stack([b.predict(X) for b in boosters], axis=1)
    return np.sort(qz, axis=1) * df["sigma"].to_numpy()[:, None]

