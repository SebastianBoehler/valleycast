"""E10: cross-symbol pooling, leave-one-symbol-out universality, and depth vs tick size
(docs/prereg/2026-12-12-cross-symbol.md). Split R days, five Bybit spot pairs.

    uv run python experiments/e10_cross_symbol.py            # features + fits + scoring (resumable)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import cppbook, splits
from valleycast.features import add_sigma, build, feature_set_b2n, feature_sets, scoring_origins, tick_size, training_origins
from valleycast.gbdt import fit_quantiles, predict, shift_by_day
from valleycast.metrics import QUANTILES, pinball

DATA = Path("data")
FEAT = DATA / "features" / "e10"
CACHE = DATA / "forecasts" / "e10"
OUT = Path("results")
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT"]
TR, TE = splits.TRAIN_R, splits.TEST_R
PREV = TR[0] - timedelta(days=1)  # placebo donor for the first train day
CAL_LAST = splits.CALIB_R[-1]  # placebo donor for the first test day
STALL_MS, BACK_MS, H_MS = 1_000, 60_000, 5_000
N_BOOT, SEED = 4000, 0
LOG_SIZE = ["l1_log_bid", "l1_log_ask"]
ABS_PREFIX = ("ofi0_", "tsv_", "tv_", "tn_", "l1_bid_chg_", "l1_ask_chg_")


def valid_e10(sym: str, day: date, ts: np.ndarray) -> np.ndarray:
    """Bad event: reset, update-id gap, or book silence > 1 s with >= 1 trade printed inside it."""
    b = pl.read_parquet(DATA / "book" / sym / f"{day.isoformat()}.parquet", columns=["ts", "flags"])
    bt, fl = b["ts"].to_numpy(), b["flags"].to_numpy()
    tt = np.sort(pl.read_csv(DATA / "raw" / "bybit_spot" / sym / day.isoformat() / "trades.csv.gz",
                             columns=["timestamp"])["timestamp"].to_numpy().astype(np.int64))
    prev = np.concatenate([[bt[0]], bt[:-1]])
    n_tr = np.searchsorted(tt, bt, side="left") - np.searchsorted(tt, prev, side="right")
    bad = ((fl & 3) > 0) | ((bt - prev > STALL_MS) & (n_tr > 0))
    c = np.concatenate([[0], np.cumsum(bad)])

    def c_at(q):
        i = np.searchsorted(bt, q, side="right")
        return np.where(i > 0, c[i], -1)

    lo, hi = c_at(ts - BACK_MS), c_at(ts + H_MS)
    return (lo >= 0) & (hi - lo == 0) & (ts + H_MS <= bt[-1])


def _feat_one(sym: str, kind: str, day: date) -> str:
    path = FEAT / sym / kind / f"{day.isoformat()}.parquet"
    if path.exists():
        return f"{sym} {day}"
    cppbook.replay_spot(DATA, sym, day)
    origins = training_origins(day) if kind == "train" else scoring_origins(day)
    f = build(DATA, sym, day, origins)
    f = f.with_columns(valid=pl.Series(valid_e10(sym, day, f["ts"].to_numpy())))
    path.parent.mkdir(parents=True, exist_ok=True)
    f.write_parquet(path)
    return f"{sym} {day}"


def load(sym: str, kind: str, days: list[date]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(FEAT / sym / kind / f"{d.isoformat()}.parquet") for d in days])


def fitpred(name: str, fit: pl.DataFrame, val: pl.DataFrame, cols: list[str], targets: dict[str, pl.DataFrame]) -> dict:
    path = CACHE / f"{name}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in targets}
    t = time.perf_counter()
    bs = fit_quantiles(fit, val, cols, "z", QUANTILES, seed=0)
    preds = {k: predict(bs, f, cols) for k, f in targets.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **preds, iters=np.array([b.best_iteration for b in bs]))
    print(f"{name}: {len(cols)} feats, {fit.height} rows, fit {time.perf_counter() - t:.0f}s", flush=True)
    return preds


def per_day(y, q, days, order) -> np.ndarray:
    s = pl.DataFrame({"d": days, "l": pinball(y, np.sort(q, 1))}).group_by("d").agg(pl.col("l").mean())
    m = dict(zip(s["d"].to_list(), s["l"].to_list()))
    return np.array([m[d] for d in order])


def ci(b: np.ndarray) -> list[float]:
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def main() -> None:
    t0 = time.perf_counter()
    jobs = [(s, "train", d) for s in SYMS for d in [PREV, *TR]] + [(s, "score", d) for s in SYMS for d in [CAL_LAST, *TE]]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(_feat_one, *zip(*jobs)))
    print(f"features ready in {time.perf_counter() - t0:.0f}s", flush=True)

    raw = {s: {"prev": load(s, "train", [PREV]), "train": load(s, "train", TR), "cal_last": load(s, "score", [CAL_LAST]),
            "test": load(s, "score", TE)} for s in SYMS}
    b1, _ = feature_sets(raw["BTCUSDT"]["train"])
    b2n = feature_set_b2n(raw["BTCUSDT"]["train"])
    depth = sorted(set(b2n) - set(b1))
    absf = [c for c in b2n if c.startswith(ABS_PREFIX)]
    assert not {"y", "z", "sigma"} & set(b2n)

    data, meta = {}, {}
    for s in SYMS:
        r = raw[s]
        pl_tr = shift_by_day(r["train"], depth, prev=r["prev"])
        pl_te = shift_by_day(r["test"], depth, prev=r["cal_last"])
        real_tr = add_sigma(r["train"]).filter("valid")
        # per-symbol scale constants from train rows only (no target data)
        scale = {c: float(real_tr[c].abs().median() or real_tr[c].abs().mean() or 1.0) or 1.0 for c in absf}
        shift = {c: float(real_tr[c].median()) for c in LOG_SIZE}
        keep = ["ts", "day", "y", "z", "sigma", "mid", *b2n]
        norm = lambda df: df.select(keep).with_columns(  # noqa: E731
            *[(pl.col(c) / scale[c]).alias(c) for c in absf], *[(pl.col(c) - shift[c]).alias(c) for c in LOG_SIZE])
        te = add_sigma(r["test"]).filter("valid")
        data[s] = {"train": norm(real_tr), "test": norm(te),
                   "ptrain": norm(add_sigma(pl_tr).filter("valid")), "ptest": norm(add_sigma(pl_te).filter("valid"))}
        assert data[s]["test"]["ts"].equals(data[s]["ptest"]["ts"])
        raw[s] = None
        tick = tick_size(DATA, s)
        px = float(te["mid"].median())
        meta[s] = {"tick": tick, "median_price_test": px, "tick_bp": 1e4 * tick / px,
                   "valid_share_train": real_tr.height / r["train"].height, "valid_share_test": te.height / r["test"].height,
                   "rows_train": real_tr.height, "rows_test": te.height,
                   "test_share_y_zero": float((te["y"] == 0).mean()), "test_std_y_bp": float(te["y"].std())}
        print(s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta[s].items()}, flush=True)

    val_days = {d.isoformat() for d in TR[-5:]}
    sp = lambda df: (df.filter(~pl.col("day").is_in(val_days)), df.filter(pl.col("day").is_in(val_days)))  # noqa: E731
    tests = {s: data[s]["test"] for s in SYMS}
    preds: dict[tuple[str, str], np.ndarray] = {}
    for s in SYMS:  # per-symbol models
        f, v = sp(data[s]["train"])
        preds[(s, "B1")] = fitpred(f"{s}_B1", f, v, b1, {"t": tests[s]})["t"]
        preds[(s, "B2n")] = fitpred(f"{s}_B2n", f, v, b2n, {"t": tests[s]})["t"]
        fp, vp = sp(data[s]["ptrain"])
        preds[(s, "B2n-p")] = fitpred(f"{s}_B2n-p", fp, vp, b2n, {"t": data[s]["ptest"]})["t"]
    for name, cols in (("B1", b1), ("B2n", b2n)):  # pooled
        tr_all = pl.concat([data[s]["train"].select("day", "z", *cols) for s in SYMS])
        f, v = sp(tr_all)
        out = fitpred(f"pool_{name}", f, v, cols, tests)
        for s in SYMS:
            preds[(s, f"{name}_pool")] = out[s]
        del tr_all
    for s in SYMS:  # leave one symbol out
        for name, cols in (("B1", b1), ("B2n", b2n)):
            tr_o = pl.concat([data[o]["train"].select("day", "z", *cols) for o in SYMS if o != s])
            f, v = sp(tr_o)
            preds[(s, f"{name}_loso")] = fitpred(f"loso_{s}_{name}", f, v, cols, {"t": tests[s]})["t"]

    order = [d.isoformat() for d in TE]
    L = {}
    for s in SYMS:
        te = tests[s]
        y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
        zq = np.quantile(data[s]["train"]["z"].to_numpy(), QUANTILES)
        L[(s, "B0v")] = per_day(y, sig[:, None] * zq, days, order)
        for (s2, m), q in preds.items():
            if s2 == s:
                L[(s, m)] = per_day(y, q * sig[:, None], days, order)

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(order), (N_BOOT, len(order)))
    sk = lambda a, b: 1 - a[idx].mean(1) / b[idx].mean(1)  # noqa: E731
    pt = lambda a, b: float(1 - a.mean() / b.mean())  # noqa: E731

    def pair(s, a, b):
        la, lb = L[(s, a)], L[(s, b)]
        return {"skill": pt(la, lb), "ci95": ci(sk(la, lb)), "days_better": int((la < lb).sum()), "days": len(order)}

    per_sym = {s: {k: pair(s, a, b) for k, (a, b) in {
        "B1 vs B0v": ("B1", "B0v"), "B2n vs B1": ("B2n", "B1"), "B2n vs B2n-p": ("B2n", "B2n-p"),
        "B2n-p vs B1": ("B2n-p", "B1"), "B1_pool vs B1": ("B1_pool", "B1"), "B2n_pool vs B2n": ("B2n_pool", "B2n"),
        "B1_loso vs B1": ("B1_loso", "B1"), "B1_loso vs B0v": ("B1_loso", "B0v"), "B2n_loso vs B2n": ("B2n_loso", "B2n"),
        "B2n_pool vs B1_pool": ("B2n_pool", "B1_pool")}.items()} for s in SYMS}
    u1b = np.mean([sk(L[(s, "B1_pool")], L[(s, "B1")]) for s in SYMS], axis=0)
    u2b = np.mean([sk(L[(s, "B1_loso")], L[(s, "B0v")]) / sk(L[(s, "B1")], L[(s, "B0v")]) for s in SYMS], axis=0)
    u1 = float(np.mean([pt(L[(s, "B1_pool")], L[(s, "B1")]) for s in SYMS]))
    u2 = float(np.mean([pt(L[(s, "B1_loso")], L[(s, "B0v")]) / pt(L[(s, "B1")], L[(s, "B0v")]) for s in SYMS]))
    verdict = {"U1_pooling_helps": ci(u1b)[0] > 0, "U1_mean_skill": u1, "U1_ci95": ci(u1b),
               "U2_universal": u2 >= 0.9 and ci(u2b)[0] >= 0.8, "U2_mean_ratio": u2, "U2_ci95": ci(u2b)}
    res = {"meta": {"experiment": "e10_cross_symbol", "prereg": "docs/prereg/2026-12-12-cross-symbol.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "symbols": meta,
                    "abs_features_normalised": absf, "log_size_centred": LOG_SIZE},
           "verdict": verdict, "per_symbol": per_sym, "days": order,
           "per_day_loss": {f"{s}:{m}": [round(float(x), 6) for x in v] for (s, m), v in L.items()}}
    OUT.mkdir(exist_ok=True)
    (OUT / "e10_cross_symbol.json").write_text(json.dumps(res, indent=2) + "\n")
    for s in SYMS:
        r = per_sym[s]
        print(f"{s:9s} tick {meta[s]['tick_bp']:.3f} bp | B1 vs B0v {100 * r['B1 vs B0v']['skill']:+.2f}% | "
              f"B2n vs B1 {100 * r['B2n vs B1']['skill']:+.3f}% {[round(100 * x, 3) for x in r['B2n vs B1']['ci95']]} | "
              f"vs plac {100 * r['B2n vs B2n-p']['skill']:+.3f}% | pool {100 * r['B1_pool vs B1']['skill']:+.3f}% | "
              f"loso {100 * r['B1_loso vs B1']['skill']:+.3f}%")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
