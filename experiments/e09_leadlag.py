"""E09: symmetric spot <-> perp information flow at 5 s (docs/prereg/2026-12-12-leadlag.md).

For target market m in {S (spot), P (perp)}, compare:
- own: O_m at t
- cross@D: own + O_c at t - D (plus basis features)
- placebo@D: cross@D, with c's stream taken from the previous calendar day shifted by +24 h

All models use one common row set. Per-day features are cached in data/features/e09/<kind>/<day>.parquet.

    uv run python experiments/e09_leadlag.py --split r
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import leadlag as ll
from valleycast import splits
from valleycast.features import SIGMA_FLOOR, scoring_origins, training_origins
from valleycast.gbdt import fit_quantiles, predict
from valleycast.metrics import QUANTILES, pinball

DATA = Path("data")
FEAT = DATA / "features" / "e09"
OUT = Path("results")
SYM = "BTCUSDT"
DELAYS = (0, 50, 100, 250, 500, 1000, 2000)
PRIMARY_D = 250
N_BOOT, SEED = 4000, 0
OTHER = {"S": "P", "P": "S"}
MKT = {"S": "spot", "P": "linear"}


def _shift(up: pl.DataFrame, tr: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    return (up.with_columns(pl.col("ts") + ll.DAY_MS, pl.col("uts") + ll.DAY_MS),
            tr.with_columns(pl.col("ts") + ll.DAY_MS))


def _feat_one(kind: str, day: date) -> str:
    path = FEAT / kind / f"{day.isoformat()}.parquet"
    if path.exists():
        return str(day)
    origins = training_origins(day) if kind == "train" else scoring_origins(day)
    real = {m: ll.load_market(DATA, SYM, day, "spot" if m == "S" else "perp") for m in "SP"}
    prev = {m: _shift(*ll.load_market(DATA, SYM, day - timedelta(days=1), "spot" if m == "S" else "perp")) for m in "SP"}
    cols = [pl.DataFrame({"ts": origins.astype(np.int64)})]
    oks = []
    for m in "SP":
        lab = ll.label(origins, real[m][0])
        sig = pl.coalesce(pl.col("rv300"), pl.col("rv30"), pl.lit(SIGMA_FLOOR)).clip(SIGMA_FLOOR) * np.sqrt(5)
        cols.append(lab.select(**{f"y_{m}": "y", f"sigma_{m}": sig}))
        oks.append(lab["label_ok"])
        own = ll.block(origins, *real[m], 0)
        oks.append(own["ok"])
        cols.append(ll.assemble(own, None).drop("ts").rename(lambda c: f"{m}|{c}"))
        own_prev = ll.block(origins, *prev[m], 0)  # placebo basis leg: yesterday's own market
        c = OTHER[m]
        for D in DELAYS:
            for tag, src in (("", real[c]), ("p", prev[c])):
                x = ll.block(origins, *src, D)
                oks.append(x["ok"])
                a = ll.assemble(own, x, own_prev if tag else None).select(ll.cross_names())
                cols.append(a.rename(lambda n, D=D, tag=tag: f"{m}|{n}@{D}{tag}"))
    ok = oks[0]
    for o in oks[1:]:
        ok = ok & o
    out = pl.concat(cols, how="horizontal").with_columns(ok=ok.fill_null(False), day=pl.lit(day.isoformat()))
    fcols = [c for c in out.columns if "|" in c]
    out = out.with_columns(pl.col(fcols).cast(pl.Float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path, compression="zstd")
    return str(day)


def load(kind: str, days: list[date], cols: list[str]) -> pl.DataFrame:
    files = [str(FEAT / kind / f"{d.isoformat()}.parquet") for d in days]
    return pl.scan_parquet(files).filter("ok").select("ts", "day", *cols).collect()


def per_day(y: np.ndarray, q: np.ndarray, days: np.ndarray, order: list[str]) -> np.ndarray:
    s = pl.DataFrame({"d": days, "l": pinball(y, np.sort(q, 1))}).group_by("d").agg(pl.col("l").mean())
    m = dict(zip(s["d"].to_list(), s["l"].to_list()))
    return np.array([m[d] for d in order])


def boot(la, lb, lc=None, ld=None) -> dict:
    """Skill 1 - la/lb with day bootstrap; with lc, ld also the paired difference of two skills."""
    rng = np.random.default_rng(SEED)
    n = len(la)
    idx = rng.integers(0, n, (N_BOOT, n))
    s = lambda a, b: 1 - a[idx].mean(1) / b[idx].mean(1)  # noqa: E731
    if lc is None:
        b = s(la, lb)
        return {"skill": float(1 - la.mean() / lb.mean()), "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
                "days_better": int((la < lb).sum()), "days": int(n)}
    b = s(la, lb) - s(lc, ld)
    return {"diff": float((1 - la.mean() / lb.mean()) - (1 - lc.mean() / ld.mean())),
            "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]}


def ok(r: dict) -> bool:
    return r["ci95"][0] > 0 and r["days_better"] >= 0.6 * r["days"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["r", "main"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    TR, TE = (splits.TRAIN_R, splits.TEST_R) if a.split == "r" else (splits.TRAIN, splits.TEST)
    t0 = time.perf_counter()
    jobs = [("train", d) for d in TR] + [("score", d) for d in TE]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(_feat_one, *zip(*jobs)))
    print(f"features ready in {time.perf_counter() - t0:.0f}s", flush=True)

    val_days = {d.isoformat() for d in TR[-5:]}
    order = [d.isoformat() for d in TE]
    L, iters, rows = {}, {}, {}
    for m in "SP":
        own = [f"{m}|{c}" for c in ll.own_names()]
        specs = {"own": own, **{f"x@{D}{t}": own + [f"{m}|{c}@{D}{t}" for c in ll.cross_names()]
                                for D in DELAYS for t in ("", "p")}}
        for name, cols in specs.items():
            t = time.perf_counter()
            tr = load("train", TR, [f"y_{m}", f"sigma_{m}", *cols]).with_columns(z=pl.col(f"y_{m}") / pl.col(f"sigma_{m}"))
            te = load("score", TE, [f"y_{m}", f"sigma_{m}", *cols])
            rows[m] = {"train": tr.height, "test": te.height}
            fit, val = tr.filter(~pl.col("day").is_in(val_days)), tr.filter(pl.col("day").is_in(val_days))
            if name == "own":  # vol-scaled random walk for reference
                zq = np.quantile(tr["z"].to_numpy(), QUANTILES)
                L[(m, "B0v")] = per_day(te[f"y_{m}"].to_numpy(), te[f"sigma_{m}"].to_numpy()[:, None] * zq,
                                        te["day"].to_numpy(), order)
            bs = fit_quantiles(fit, val, cols, "z", QUANTILES)
            iters[f"{m}:{name}"] = [b.best_iteration for b in bs]
            qz = predict(bs, te, cols) * te[f"sigma_{m}"].to_numpy()[:, None]
            L[(m, name)] = per_day(te[f"y_{m}"].to_numpy(), qz, te["day"].to_numpy(), order)
            print(f"{m}:{name} {len(cols)} feats fit {time.perf_counter() - t:.0f}s", flush=True)

    res: dict = {"G": {}, "Gp": {}, "A": {}, "own_vs_B0v": {}}
    for m in "SP":
        res["own_vs_B0v"][m] = boot(L[(m, "own")], L[(m, "B0v")])
        for D in DELAYS:
            res["G"][f"{m}@{D}"] = boot(L[(m, f"x@{D}")], L[(m, "own")])
            res["Gp"][f"{m}@{D}"] = boot(L[(m, f"x@{D}")], L[(m, f"x@{D}p")])
    for D in DELAYS:
        res["A"][str(D)] = boot(L[("S", f"x@{D}")], L[("S", "own")], L[("P", f"x@{D}")], L[("P", "own")])
    passes = {m: [D for D in DELAYS if ok(res["G"][f"{m}@{D}"]) and ok(res["Gp"][f"{m}@{D}"])] for m in "SP"}
    D0 = PRIMARY_D
    verdict = {"L1_perp_to_spot": D0 in passes["S"], "L2_spot_to_perp": D0 in passes["P"],
               "L3_asymmetry_perp_leads": res["A"][str(D0)]["ci95"][0] > 0,
               "delays_passing": passes, "max_delay_passing": {m: max(v, default=None) for m, v in passes.items()}}
    out = {"meta": {"experiment": "e09_leadlag", "split": a.split, "prereg": "docs/prereg/2026-12-12-leadlag.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "rows": rows,
                    "delays_ms": list(DELAYS), "primary_delay_ms": D0, "best_iterations": iters},
           "verdict": verdict, **res,
           "per_day_loss": {f"{m}:{n}": [round(float(x), 6) for x in v] for (m, n), v in L.items()}, "days": order}
    OUT.mkdir(exist_ok=True)
    (OUT / f"e09_{a.split}.json").write_text(json.dumps(out, indent=2) + "\n")
    for D in DELAYS:
        g, p, A = res["G"], res["Gp"], res["A"][str(D)]
        print(f"D={D:5d}  S: {100 * g[f'S@{D}']['skill']:+.3f}% (vs plac {100 * p[f'S@{D}']['skill']:+.3f}%)   "
              f"P: {100 * g[f'P@{D}']['skill']:+.3f}% (vs plac {100 * p[f'P@{D}']['skill']:+.3f}%)   "
              f"A {100 * A['diff']:+.3f}% [{100 * A['ci95'][0]:+.3f}, {100 * A['ci95'][1]:+.3f}]")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
