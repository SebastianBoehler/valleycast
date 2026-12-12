"""E02: does deeper-book information help? Matched LightGBM quantile models B1 vs B2.

Target z = y / sigma, sigma = max(rv_300s, floor) * sqrt(h) from data <= t.  Quantile
forecasts in bp = q_z * sigma.  All models share: train days (first 23 fit, last 5 early
stopping), hyper-parameters, calibration days and the shared scoring origins on test days.

Models
  B0v   no-change, train-day deciles of z scaled by sigma (vol-scaled random walk)
  B0s   scale-only: zero median, symmetric width from |z| quantile GBDT on scale features
  B1    GBDT on top-of-book / price / trade features
  B2    GBDT on B1 + levels 2-10, multi-level OFI, near-touch band features

    uv run python experiments/e02_lgbm_depth.py
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from valleycast import splits
from valleycast.baselines import apply_scale, conformal_scale
from valleycast.features import SIGMA_FLOOR, add_sigma, build, feature_sets, scoring_origins, training_origins
from valleycast.metrics import QUANTILES, skill_vs, summarize

DATA = Path("data")
FEAT = DATA / "features" / "e02"
OUT = Path("results")
H = 5
CRASH = {"2026-12-03", "2026-12-04", "2026-12-05"}
SCALE_FEATURES = ["rv_30s", "rv_300s", "moves_5s", "moves_30s", "spread_ticks", "l1_log_bid", "l1_log_ask",
                  "tv_1s", "tv_5s", "tv_30s", "tn_1s", "tn_5s", "tn_30s"]
PARAMS = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, verbose=-1, num_threads=12)


def _feat_one(kind: str, day: date) -> str:
    path = FEAT / kind / f"{day.isoformat()}.parquet"
    if not path.exists():
        origins = training_origins(day) if kind == "train" else scoring_origins(day)
        f = build(DATA, "BTCUSDT", day, origins)
        path.parent.mkdir(parents=True, exist_ok=True)
        f.write_parquet(path)
    return f"{kind} {day}"


def features(kind: str, days: list[date]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(FEAT / kind / f"{d.isoformat()}.parquet") for d in days])


def fit_quantiles(tr: pl.DataFrame, va: pl.DataFrame, cols: list[str], target: str, levels) -> list[lgb.Booster]:
    Xtr, Xva = tr.select(cols).to_numpy(), va.select(cols).to_numpy()
    ytr, yva = tr[target].to_numpy(), va[target].to_numpy()
    dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=False)
    boosters = []
    for a in levels:
        dva = lgb.Dataset(Xva, yva, reference=dtr)
        b = lgb.train({**PARAMS, "objective": "quantile", "alpha": float(a), "metric": "quantile"}, dtr,
                      num_boost_round=2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        boosters.append(b)
    return boosters


def predict(boosters, df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    X = df.select(cols).to_numpy()
    return np.stack([b.predict(X, num_iteration=b.best_iteration) for b in boosters], axis=1)


def shift_depth_by_day(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Placebo: give day i the depth-only features of day i-1 (cyclic) at the same origin index.
    Origins are a fixed schedule per day, so rows align by position."""
    days = df["day"].unique(maintain_order=True).to_list()
    parts = [df.filter(pl.col("day") == d).sort("ts") for d in days]
    if len({p.height for p in parts}) != 1:
        raise ValueError("days have different origin counts; cannot align placebo")
    out = []
    for i, p in enumerate(parts):
        donor = parts[i - 1].select(cols)
        out.append(p.drop(cols).hstack(donor).select(p.columns))
    return pl.concat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--placebo", action="store_true",
                    help="replace each day's depth-only features with the previous day's (same time of day)")
    args = ap.parse_args()
    tag = "e02_placebo" if args.placebo else "e02"
    t0 = time.perf_counter()
    jobs = [("train", d) for d in splits.TRAIN] + [("score", d) for d in splits.CALIB + splits.TEST]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(_feat_one, *zip(*jobs)):
            pass
    print(f"features ready in {time.perf_counter() - t0:.0f}s", flush=True)

    frames = {"train": features("train", splits.TRAIN), "cal": features("score", splits.CALIB),
              "test": features("score", splits.TEST)}
    if args.placebo:
        b1_cols, all_cols = feature_sets(frames["train"])
        depth_cols = [c for c in all_cols if c not in b1_cols]
        frames = {k: shift_depth_by_day(v, depth_cols) for k, v in frames.items()}
    train = add_sigma(frames["train"]).filter("valid")
    cal = add_sigma(frames["cal"]).filter("valid")
    test = add_sigma(frames["test"]).filter("valid")
    val_days = {d.isoformat() for d in splits.TRAIN[-5:]}
    fit, val = train.filter(~pl.col("day").is_in(val_days)), train.filter(pl.col("day").is_in(val_days))
    b1, b2 = feature_sets(train)
    assert not {"y", "z", "sigma", "az"} & set(b2), "target leaked into features"
    print(f"rows fit/val/cal/test = {fit.height}/{val.height}/{cal.height}/{test.height}; "
          f"B1 {len(b1)} feats, B2 {len(b2)} feats", flush=True)

    preds: dict[str, dict[str, np.ndarray]] = {}
    sig = {"cal": cal["sigma"].to_numpy(), "test": test["sigma"].to_numpy()}

    zq = np.quantile(train["z"].to_numpy(), QUANTILES)
    preds["B0v"] = {k: s[:, None] * zq[None, :] for k, s in sig.items()}

    abs_levels = [0.2, 0.4, 0.6, 0.8]
    if args.placebo:
        SCALE_FEATURES_ = []  # B0s is not part of the placebo run
    else:
        SCALE_FEATURES_ = SCALE_FEATURES
    tr_abs, va_abs = fit.with_columns(az=pl.col("z").abs()), val.with_columns(az=pl.col("z").abs())
    if SCALE_FEATURES_:
        t = time.perf_counter()
        bs = fit_quantiles(tr_abs, va_abs, SCALE_FEATURES_, "az", abs_levels)
        print(f"B0s fit {time.perf_counter() - t:.0f}s, iters {[b.best_iteration for b in bs]}", flush=True)
        preds["B0s"] = {}
        for k, df in (("cal", cal), ("test", test)):
            a = predict(bs, df, SCALE_FEATURES_)  # |z| quantiles 0.2..0.8 -> symmetric deciles
            qz = np.concatenate([-a[:, ::-1], np.zeros((len(a), 1)), a], axis=1)
            preds["B0s"][k] = qz * sig[k][:, None]

    importances = {}
    for name, cols in (("B1", b1), ("B2", b2)):
        t = time.perf_counter()
        bs = fit_quantiles(fit, val, cols, "z", QUANTILES)
        print(f"{name} fit {time.perf_counter() - t:.0f}s, iters {[b.best_iteration for b in bs]}", flush=True)
        preds[name] = {k: predict(bs, df, cols) * sig[k][:, None] for k, df in (("cal", cal), ("test", test))}
        mdir = DATA / "models" / tag / name
        mdir.mkdir(parents=True, exist_ok=True)
        for a, b in zip(QUANTILES, bs):
            b.save_model(str(mdir / f"q{int(round(a * 100)):02d}.txt"), num_iteration=b.best_iteration)
        imp = np.mean([b.feature_importance("gain") for b in bs], axis=0)
        importances[name] = sorted(zip(cols, (imp / imp.sum()).round(4).tolist()), key=lambda x: -x[1])[:20]

    y_cal, y_test, days = cal["y"].to_numpy(), test["y"].to_numpy(), test["day"].to_numpy()
    summ = {}
    for name, p in preds.items():
        q_raw = np.sort(p["test"], axis=1)
        s = conformal_scale(y_cal, np.sort(p["cal"], axis=1))
        summ[(name, "raw")] = summarize(f"{name}/raw", y_test, q_raw, days)
        summ[(name, "cal")] = summarize(f"{name}/cal", y_test, apply_scale(q_raw, s), days)

    rows = []
    for (name, var), s in summ.items():
        sk_v = skill_vs(s, summ[("B0v", var)])
        sk_1 = skill_vs(s, summ[("B1", var)])
        rows.append({"model": name, "variant": var, "pinball": round(s["pinball"], 4), "cov80": round(s["cov80"], 3),
                     "width80": round(s["width80"], 3), "skill_vs_B0v": round(sk_v["skill"], 4),
                     "ci_vs_B0v": [round(x, 4) for x in sk_v["ci95"]], "days_vs_B0v": f"{sk_v['days_better']}/12",
                     "skill_vs_B1": round(sk_1["skill"], 4), "ci_vs_B1": [round(x, 4) for x in sk_1["ci95"]],
                     "days_vs_B1": f"{sk_1['days_better']}/12"})
    table = pl.DataFrame(rows).sort(["variant", "pinball"])

    # robustness of B2 vs B1: leave-one-day-out and leave-crash-out
    rob = {}
    for var in ("raw", "cal"):
        d2 = summ[("B2", var)]["per_day"].join(summ[("B1", var)]["per_day"], on="day", suffix="_b1")
        l2, l1, dd = d2["loss"].to_numpy(), d2["loss_b1"].to_numpy(), d2["day"].to_list()
        lodo = [1 - np.delete(l2, i).mean() / np.delete(l1, i).mean() for i in range(len(l2))]
        nc = np.array([d not in CRASH for d in dd])
        rob[var] = {"lodo_min": round(float(min(lodo)), 4), "lodo_max": round(float(max(lodo)), 4),
                    "no_crash_skill": round(float(1 - l2[nc].mean() / l1[nc].mean()), 4),
                    "crash_skill": round(float(1 - l2[~nc].mean() / l1[~nc].mean()), 4)}

    per_day = pl.concat([s["per_day"].with_columns(model=pl.lit(f"{n}/{v}")) for (n, v), s in summ.items()]).pivot(
        on="model", index="day", values="loss")
    OUT.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (OUT / f"{tag}_lgbm_depth.json").write_text(json.dumps({
        "meta": {"stamp": stamp, "horizon_s": H, "rows": {"fit": fit.height, "val": val.height, "cal": cal.height,
                 "test": test.height}, "params": PARAMS, "n_features": {"B1": len(b1), "B2": len(b2)}},
        "results": rows, "robustness_B2_vs_B1": rob, "top_gain_features": importances}, indent=2) + "\n")
    per_day.write_csv(OUT / f"{tag}_lgbm_depth_per_day.csv")
    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=250, fmt_str_lengths=30):
        print(table)
        print(per_day.select("day", "B0v/cal", "B1/cal", "B2/cal"))
    print("B2 vs B1 robustness:", json.dumps(rob))
    print("top B2 features:", importances["B2"][:12])
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
