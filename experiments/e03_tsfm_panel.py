"""E03: foundation-model panel on the shared origins (docs/prereg/2026-12-12-tsfm-panel.md).

    uv run python experiments/e03_tsfm_panel.py grid            # 100 ms context grids per day
    uv run python experiments/e03_tsfm_panel.py forecast --runs chronos2:level chronos2:ret5 ...
    uv run python experiments/e03_tsfm_panel.py score           # scores whatever forecasts exist

Every forecast is cached per (model, input, split) so runs are resumable.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.baselines import apply_scale, conformal_scale
from valleycast.features import _trades, _updates, add_sigma, build_from, day_start_ms, load_quantile_models, predict_bp
from valleycast.metrics import QUANTILES, summarize

DATA = Path("data")
GRID = DATA / "features" / "e03" / "grid100"
E04 = DATA / "features" / "e04"
CACHE = DATA / "forecasts" / "e03"
OUT = Path("results")
N_BOOT, SEED = 4000, 0
EVERY, MIN_AGE_S = 8, 1300
STEP_MS = 100
COV_B1 = ["l1_imb", "ofi0_5s", "tsv_5s", "tn_5s", "rv_30s", "l1_log_bid", "l1_log_ask"]
COV_DEPTH = ["cum_imb_l5", "band_imb_5bp", "n_band5_imb_chg_5s", "n_ofi1_5s"]
INPUTS = {"level": dict(C=512, h=5), "ret5": dict(C=256, h=1), "cov-b1": dict(C=128, h=1),
          "cov-b2n": dict(C=128, h=1)}
SPLITS = {"cal": splits.CALIB_R, "test": splits.TEST_R}


# ---------------------------------------------------------------- 100 ms context grid
def _grid_one(day: date) -> str:
    path = GRID / f"{day.isoformat()}.parquet"
    if path.exists():
        return str(day)
    up, tr = _updates(DATA, "BTCUSDT", day), _trades(DATA, "BTCUSDT", day)
    t = day_start_ms(day) + STEP_MS * np.arange(86_400_000 // STEP_MS, dtype=np.int64)
    parts = [build_from(up, tr, chunk, day).select("ts", "mid", *COV_B1, *COV_DEPTH)
             for chunk in np.array_split(t, 8)]
    g = pl.concat(parts).sort("ts").with_columns(pl.col(pl.Float64).exclude("mid").cast(pl.Float32))
    assert g.height == len(t) and (np.diff(g["ts"].to_numpy()) == STEP_MS).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    g.write_parquet(path)
    return str(day)


# ---------------------------------------------------------------- origins and contexts
def origins(day: date) -> pl.DataFrame:
    """Every EVERY-th shared scoring origin that is valid and old enough for every context."""
    s = add_sigma(pl.read_parquet(E04 / "score" / f"{day.isoformat()}.parquet")).with_row_index("k")
    return s.filter((pl.col("k") % EVERY == 0) & pl.col("valid")
                    & (pl.col("ts") - day_start_ms(day) >= MIN_AGE_S * 1000)).drop("k")


def contexts(day: date, ts: np.ndarray, inp: str) -> tuple[np.ndarray, dict | None, np.ndarray]:
    g = pl.read_parquet(GRID / f"{day.isoformat()}.parquet")
    mid = g["mid"].to_numpy().astype(np.float64)
    i = (ts - day_start_ms(day)) // STEP_MS
    assert (g["ts"].to_numpy()[i] == ts).all()
    C = INPUTS[inp]["C"]
    if inp == "level":
        idx = i[:, None] - 10 * np.arange(C - 1, -1, -1)[None, :]
        return mid[idx], None, mid[i]
    idx = i[:, None] - 50 * np.arange(C, -1, -1)[None, :]      # C + 1 points -> C returns
    ret = 1e4 * np.diff(np.log(mid[idx]), axis=1)
    covs = None
    if inp.startswith("cov"):
        names = COV_B1 + (COV_DEPTH if inp == "cov-b2n" else [])
        covs = {n: np.nan_to_num(g[n].to_numpy().astype(np.float64)[idx[:, 1:]]) for n in names}
    return ret, covs, mid[i]


def _runner(model: str, inp: str):
    from valleycast.tsfm import RUNNERS

    kw = {}
    if model == "timesfm25":
        kw = {"context": 512, "positive": inp == "level"}
    return RUNNERS[model](**kw)


def forecast(model: str, inp: str, split: str, runner=None):
    path = CACHE / f"{model}_{inp}_{split}.npz"
    if path.exists():
        return runner
    if inp.startswith("cov") and not model.startswith("chronos"):
        raise ValueError("covariates only for Chronos-2/3")
    runner = runner or _runner(model, inp)
    h = INPUTS[inp]["h"]
    qs, tss, t0, n = [], [], time.perf_counter(), 0
    for day in SPLITS[split]:
        o = origins(day)
        ts = o["ts"].to_numpy()
        ctx, covs, last = contexts(day, ts, inp)
        q = runner.predict(ctx, h, covs) if covs else runner.predict(ctx, h)
        q = 1e4 * (q - last[:, None]) / last[:, None] if inp == "level" else 1e4 * np.expm1(q / 1e4)
        qs.append(q), tss.append(ts)
        n += len(ts)
        print(f"  {model}:{inp} {split} {day} n={len(ts)} {1e3 * (time.perf_counter() - t0) / n:.2f} ms/series",
              flush=True)
    spt = (time.perf_counter() - t0) / n
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, q=np.concatenate(qs), ts=np.concatenate(tss), ms_per_series=1e3 * spt,
                        host=platform.node())  # batched timing depends on the host (M4 Max vs cluster H100)
    return runner


def single_latency(model: str, inp: str, n: int = 50) -> dict:
    """Wall time for one series at a time (batch of 1), the deployment-relevant number."""
    runner = _runner(model, inp)
    day = SPLITS["test"][0]
    ts = origins(day)["ts"].to_numpy()[:n]
    ctx, covs, _ = contexts(day, ts, inp)
    h, lat = INPUTS[inp]["h"], []
    for j in range(len(ts)):
        c = {k: v[j:j + 1] for k, v in covs.items()} if covs else None
        t = time.perf_counter()
        runner.predict(ctx[j:j + 1], h, c) if c else runner.predict(ctx[j:j + 1], h)
        lat.append(time.perf_counter() - t)
    lat = 1e3 * np.array(lat[5:])
    return {"p50_ms": float(np.median(lat)), "p99_ms": float(np.quantile(lat, 0.99))}


# ---------------------------------------------------------------- scoring
def compare(a: pl.DataFrame, b: pl.DataFrame) -> dict:
    j = a.join(b, on="day", suffix="_ref")
    la, lb = j["loss"].to_numpy(), j["loss_ref"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(la), (N_BOOT, len(la)))
    boot = 1 - la[idx].mean(1) / lb[idx].mean(1)
    return {"skill": float(1 - la.mean() / lb.mean()), "boot": boot, "days_better": int((la < lb).sum()),
            "days": int(len(la))}


def holm(boots: dict[str, np.ndarray], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down on one-sided bootstrap p-values (H0: skill <= 0), stopping at the first
    non-rejection; plus Bonferroni simultaneous lower bounds, reported separately."""
    p = {k: float(np.mean(b <= 0)) for k, b in boots.items()}
    order = sorted(p, key=p.get)
    m, out, stopped = len(order), {}, False
    for r, k in enumerate(order):
        stopped = stopped or p[k] > alpha / (m - r)
        out[k] = {"p_one_sided": p[k], "holm_reject": not stopped,
                  "bonferroni_lower": float(np.quantile(boots[k], alpha / m))}
    return out


def score() -> None:
    frames = {s: pl.concat([origins(d) for d in days]) for s, days in SPLITS.items()}
    tr = add_sigma(pl.concat([pl.read_parquet(E04 / "train" / f"{d.isoformat()}.parquet") for d in splits.TRAIN_R]))
    zq = np.quantile(tr.filter("valid")["z"].to_numpy(), QUANTILES)
    preds: dict[str, dict[str, np.ndarray]] = {"B0v": {s: f["sigma"].to_numpy()[:, None] * zq for s, f in frames.items()}}
    for name in ("B1", "B2n"):
        bs = load_quantile_models(DATA / "models" / "e04_r" / name)
        preds[name] = {s: predict_bp(bs, f) for s, f in frames.items()}
    timing = {}
    for path in sorted(CACHE.glob("*_test.npz")):
        key = path.stem.removesuffix("_test")
        cal = CACHE / f"{key}_cal.npz"
        if not cal.exists():
            continue
        z = {s: np.load(CACHE / f"{key}_{s}.npz") for s in SPLITS}
        for s, f in frames.items():
            assert np.array_equal(z[s]["ts"], f["ts"].to_numpy()), f"{key} {s}: origins differ"
        preds[key] = {s: np.sort(z[s]["q"], axis=1) for s in SPLITS}
        timing[key] = float(z["test"]["ms_per_series"])

    y = {s: f["y"].to_numpy() for s, f in frames.items()}
    days = {s: f["day"].to_numpy() for s, f in frames.items()}
    test_days = [d.isoformat() for d in SPLITS["test"]]
    all_days = [d.isoformat() for d in SPLITS["cal"]] + test_days
    summ = {}
    for name, p in preds.items():
        qc, qt = np.sort(p["cal"], axis=1), np.sort(p["test"], axis=1)
        summ[(name, "raw")] = summarize(name, y["test"], qt, days["test"])
        summ[(name, "frozen")] = summarize(name, y["test"], apply_scale(qt, conformal_scale(y["cal"], qc)), days["test"])
        # rolling: scale for day d fitted on the 5 preceding days (calibration + earlier test days)
        yy, qq, dd = np.concatenate([y["cal"], y["test"]]), np.concatenate([qc, qt]), np.concatenate(
            [days["cal"], days["test"]])
        roll = np.empty_like(qt)
        for d in test_days:
            k = all_days.index(d)
            fit = np.isin(dd, all_days[k - 5:k])
            m = days["test"] == d
            roll[m] = apply_scale(qt[m], conformal_scale(yy[fit], qq[fit]))
        summ[(name, "rolling")] = summarize(name, y["test"], roll, days["test"])

    comps = ["B0v", "B1", "B2n"]
    tsfm = [k for k in preds if k not in comps]
    table, tests = [], {}
    for (name, var), s in summ.items():
        table.append({"model": name, "variant": var, "pinball": round(s["pinball"], 4), "cov80": round(s["cov80"], 3),
                      "width80": round(s["width80"], 3), "mae_median": round(s["mae_median"], 4),
                      "ms_per_series_batched": timing.get(name)})
    for var in ("raw", "frozen", "rolling"):
        tests[var] = {}
        for c in comps:
            res = {k: compare(summ[(k, var)]["per_day"], summ[(c, var)]["per_day"]) for k in tsfm + [x for x in comps if x != c]}
            hm = holm({k: res[k]["boot"] for k in tsfm}) if tsfm else {}
            tests[var][c] = {k: {"skill": r["skill"], "ci95": [float(np.quantile(r["boot"], 0.025)),
                                 float(np.quantile(r["boot"], 0.975))], **hm.get(k, {}),
                                 "days_better": f"{r['days_better']}/{r['days']}"} for k, r in res.items()}
    beats = {var: {c: [k for k in tsfm if tests[var][c][k]["holm_reject"]
                       and int(tests[var][c][k]["days_better"].split("/")[0]) >= 0.6 * len(test_days)]
                   for c in comps} for var in tests}
    result = {"meta": {"experiment": "e03_tsfm_panel", "prereg": "docs/prereg/2026-12-12-tsfm-panel.md",
                       "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                       "origins": {s: f.height for s, f in frames.items()}, "every": EVERY, "min_age_s": MIN_AGE_S,
                       "inputs": INPUTS, "cov_b1": COV_B1, "cov_depth": COV_DEPTH},
              "table": table, "tests": tests, "tsfm_beats": beats}
    lat = OUT / "e03_latency.json"
    if lat.exists():
        result["single_series_latency"] = json.loads(lat.read_text())
    OUT.mkdir(exist_ok=True)
    (OUT / "e03_tsfm_panel.json").write_text(json.dumps(result, indent=2) + "\n")
    pl.concat([s["per_day"].with_columns(model=pl.lit(f"{n}/{v}")) for (n, v), s in summ.items()]).pivot(
        on="model", index="day", values="loss").write_csv(OUT / "e03_tsfm_panel_per_day.csv")
    with pl.Config(tbl_rows=80, tbl_width_chars=200, fmt_str_lengths=30):
        print(pl.DataFrame(table).filter(pl.col("variant") == "raw").sort("pinball"))
        print(pl.DataFrame(table).filter(pl.col("variant") == "rolling").sort("pinball"))
    for c in comps:
        print(f"--- raw skill vs {c}")
        for k, r in sorted(tests["raw"][c].items(), key=lambda kv: -kv[1]["skill"]):
            print(f"{k:28s} {100 * r['skill']:+.3f}%  CI [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}]  "
                  f"holm {r.get('holm_reject')}  days {r['days_better']}")
    print("beats:", beats)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--workers", type=int, default=4)
    f = sub.add_parser("forecast")
    f.add_argument("--runs", nargs="+", required=True, help="model:input, e.g. chronos2:ret5")
    lt = sub.add_parser("latency")
    lt.add_argument("--runs", nargs="+", required=True)
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "grid":
        days = SPLITS["cal"] + SPLITS["test"]
        with ProcessPoolExecutor(a.workers) as pool:
            for d in pool.map(_grid_one, days):
                print("grid", d, flush=True)
    elif a.cmd == "forecast":
        for run in a.runs:
            model, inp = run.split(":")
            runner = None
            for split in SPLITS:
                t = time.perf_counter()
                runner = forecast(model, inp, split, runner)
                print(f"{run} {split} done in {time.perf_counter() - t:.0f}s", flush=True)
            del runner
    elif a.cmd == "latency":
        path = OUT / "e03_latency.json"
        res = json.loads(path.read_text()) if path.exists() else {}
        for run in a.runs:
            res[run] = single_latency(*run.split(":"))
            print(run, res[run], flush=True)
        path.write_text(json.dumps(res, indent=2) + "\n")
    else:
        score()


if __name__ == "__main__":
    main()
