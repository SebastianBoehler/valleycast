"""E04: pre-registered depth replication (docs/prereg/2026-12-12-depth-replication.md).

Models B0v, B1, B2, B2n and placebos B2-p, B2n-p with identical settings on one split.
`--split r` is the primary, untouched replication; `--split main` repeats it on the original
split (exploratory there, since that data was already seen) and also scores the forward days.

    uv run python experiments/e04_depth_replication.py --split r
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.baselines import apply_scale, conformal_scale
from valleycast.features import add_sigma, build, feature_set_b2n, feature_sets, scoring_origins, training_origins
from valleycast.gbdt import fit_quantiles, predict, shift_by_day
from valleycast.metrics import QUANTILES, summarize

DATA = Path("data")
FEAT = DATA / "features" / "e04"
OUT = Path("results")
N_BOOT, SEED = 4000, 0


def _feat_one(kind: str, day: date) -> str:
    path = FEAT / kind / f"{day.isoformat()}.parquet"
    if not path.exists():
        origins = training_origins(day) if kind == "train" else scoring_origins(day)
        f = build(DATA, "BTCUSDT", day, origins)
        path.parent.mkdir(parents=True, exist_ok=True)
        f.write_parquet(path)
    return str(day)


def load(kind: str, days: list[date]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(FEAT / kind / f"{d.isoformat()}.parquet") for d in days])


def compare(a: pl.DataFrame, b: pl.DataFrame, days: list[str] | None = None) -> dict:
    """Skill of a over b (per-day mean pinball frames with columns day, loss), day-block bootstrap."""
    j = a.join(b, on="day", suffix="_ref")
    if days is not None:
        j = j.filter(pl.col("day").is_in(days))
    la, lb = j["loss"].to_numpy(), j["loss_ref"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(la), (N_BOOT, len(la)))
    boot = 1 - la[idx].mean(1) / lb[idx].mean(1)
    return {"skill": float(1 - la.mean() / lb.mean()), "ci95": [float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975))], "days_better": int((la < lb).sum()), "days": int(len(la))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["r", "main"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.split == "r":
        TR, CA, TE, FW = splits.TRAIN_R, splits.CALIB_R, splits.TEST_R, []
    else:
        TR, CA, TE = splits.TRAIN, splits.CALIB, splits.TEST
        FW = [d for d in splits.FORWARD if (DATA / "raw" / "bybit_spot" / "BTCUSDT" / d.isoformat() / "manifest.json").exists()]
        print(f"forward days available: {[str(d) for d in FW]}", flush=True)
    t0 = time.perf_counter()
    jobs = [("train", d) for d in TR] + [("score", d) for d in CA + TE + FW]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(_feat_one, *zip(*jobs)))
    print(f"features ready in {time.perf_counter() - t0:.0f}s", flush=True)

    raw = {"train": load("train", TR), "cal": load("score", CA), "test": load("score", TE)}
    if FW:
        raw["fwd"] = load("score", FW)
    b1, b2 = feature_sets(raw["train"])
    b2n = feature_set_b2n(raw["train"])
    depth_cols = sorted((set(b2) | set(b2n)) - set(b1))
    assert not {"y", "z", "sigma"} & (set(b2) | set(b2n))
    # placebo donors: previous calendar day, across partition boundaries, never wrapping around
    plac = {"train": shift_by_day(raw["train"], depth_cols),
            "cal": shift_by_day(raw["cal"], depth_cols, prev=raw["train"]),
            "test": shift_by_day(raw["test"], depth_cols, prev=raw["cal"])}

    def prep(df):
        return add_sigma(df).filter("valid")

    real = {k: prep(v) for k, v in raw.items()}
    plac = {k: prep(v) for k, v in plac.items()}

    # calm-day threshold fixed from training days only (pre-registered rule)
    tr_std = real["train"].group_by("day").agg(pl.col("y").std())["y"].median()
    test_std = real["test"].group_by("day").agg(pl.col("y").std().alias("s")).sort("day")
    calm_days = test_std.filter(pl.col("s") <= 2 * tr_std)["day"].to_list()
    print(f"train median daily std {tr_std:.3f} bp; calm test days {len(calm_days)}/{test_std.height}", flush=True)

    val_days = {d.isoformat() for d in TR[-5:]}
    split_fit = lambda df: (df.filter(~pl.col("day").is_in(val_days)), df.filter(pl.col("day").is_in(val_days)))  # noqa: E731

    targets = [k for k in ("cal", "test", "fwd") if k in real]
    preds: dict[str, dict[str, np.ndarray]] = {}
    zq = np.quantile(real["train"]["z"].to_numpy(), QUANTILES)
    preds["B0v"] = {k: real[k]["sigma"].to_numpy()[:, None] * zq[None, :] for k in targets}
    iters = {}
    for name, cols, src in (("B1", b1, real), ("B2", b2, real), ("B2n", b2n, real),
                            ("B2-p", b2, plac), ("B2n-p", b2n, plac)):
        t = time.perf_counter()
        fit, val = split_fit(src["train"])
        bs = fit_quantiles(fit, val, cols, "z", QUANTILES)
        iters[name] = [b.best_iteration for b in bs]
        print(f"{name}: {len(cols)} feats, fit {time.perf_counter() - t:.0f}s, iters {iters[name]}", flush=True)
        tg = [k for k in targets if k in src]
        preds[name] = {k: predict(bs, src[k], cols) * src[k]["sigma"].to_numpy()[:, None] for k in tg}
        mdir = DATA / "models" / f"e04_{args.split}" / name
        mdir.mkdir(parents=True, exist_ok=True)
        for a, b in zip(QUANTILES, bs):
            b.save_model(str(mdir / f"q{int(round(a * 100)):02d}.txt"), num_iteration=b.best_iteration)

    # placebo and real test rows must be the same origins for paired comparisons
    assert real["test"]["ts"].equals(plac["test"]["ts"]), "placebo/real test rows differ"
    y_cal, y_test, days = real["cal"]["y"].to_numpy(), real["test"]["y"].to_numpy(), real["test"]["day"].to_numpy()
    summ = {}
    for name, p in preds.items():
        qr = np.sort(p["test"], axis=1)
        s = conformal_scale(y_cal, np.sort(p["cal"], axis=1))
        summ[(name, "raw")] = summarize(name, y_test, qr, days)
        summ[(name, "cal")] = summarize(name, y_test, apply_scale(qr, s), days)

    table, tests = [], {}
    for (name, var), s in summ.items():
        table.append({"model": name, "variant": var, "pinball": round(s["pinball"], 4),
                      "cov80": round(s["cov80"], 3), "width80": round(s["width80"], 3)})
    pairs = {"H0: B1 vs B0v": ("B1", "B0v", None), "H1a: B2n vs B1": ("B2n", "B1", None),
             "H1b: B2n vs B2n-p": ("B2n", "B2n-p", None), "H2: B2 vs B2-p (calm days)": ("B2", "B2-p", calm_days),
             "expl: B2 vs B1": ("B2", "B1", None), "expl: B2 vs B2-p": ("B2", "B2-p", None),
             "expl: B2n-p vs B1": ("B2n-p", "B1", None), "expl: B2n vs B1 (calm days)": ("B2n", "B1", calm_days)}
    for var in ("raw", "cal"):
        tests[var] = {k: compare(summ[(a, var)]["per_day"], summ[(b, var)]["per_day"], d) for k, (a, b, d) in pairs.items()}

    def verdict(v):
        h0 = v["H0: B1 vs B0v"]
        h1a, h1b, h2 = v["H1a: B2n vs B1"], v["H1b: B2n vs B2n-p"], v["H2: B2 vs B2-p (calm days)"]
        ok = lambda r: r["ci95"][0] > 0 and r["days_better"] >= 0.6 * r["days"]  # noqa: E731
        return {"H0": h0["skill"] >= 0.01 and h0["ci95"][0] > 0, "H1": ok(h1a) and ok(h1b),
                "H1_material": ok(h1a) and ok(h1b) and h1a["skill"] >= 0.01, "H2": h2["ci95"][0] > 0}

    result = {"meta": {"split": args.split, "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                       "prereg": "docs/prereg/2026-12-12-depth-replication.md",
                       "days": {"train": [str(d) for d in TR], "cal": [str(d) for d in CA], "test": [str(d) for d in TE]},
                       "calm_days": calm_days, "train_median_daily_std_bp": tr_std,
                       "rows": {k: v.height for k, v in real.items()}, "n_features": {"B1": len(b1), "B2": len(b2),
                       "B2n": len(b2n)}, "best_iterations": iters},
              "table": table, "tests": tests, "verdict_raw_primary": verdict(tests["raw"]),
              "verdict_cal": verdict(tests["cal"])}
    if "fwd" in real:
        yf, df_ = real["fwd"]["y"].to_numpy(), real["fwd"]["day"].to_numpy()
        result["forward_descriptive"] = {n: round(summarize(n, yf, np.sort(p["fwd"], axis=1), df_)["pinball"], 4)
                                         for n, p in preds.items() if "fwd" in p}
    OUT.mkdir(exist_ok=True)
    (OUT / f"e04_{args.split}.json").write_text(json.dumps(result, indent=2) + "\n")
    pl.concat([s["per_day"].with_columns(model=pl.lit(f"{n}/{v}")) for (n, v), s in summ.items()]).pivot(
        on="model", index="day", values="loss").write_csv(OUT / f"e04_{args.split}_per_day.csv")
    with pl.Config(tbl_rows=30, tbl_width_chars=200):
        print(pl.DataFrame(table).sort(["variant", "pinball"]))
    for var in ("raw", "cal"):
        print(f"--- {var}")
        for k, r in tests[var].items():
            print(f"{k:32s} skill {100 * r['skill']:+.3f}%  CI [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}]%  "
                  f"days {r['days_better']}/{r['days']}")
    print("verdict (raw, primary):", result["verdict_raw_primary"])
    print("verdict (cal):", result["verdict_cal"])
    if "forward_descriptive" in result:
        print("forward day pinball:", result["forward_descriptive"])
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
