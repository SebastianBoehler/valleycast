"""E08: where does the 5 s skill come from, and is the depth gain above training noise?
(docs/prereg/2026-12-12-decomposition.md; split R; E04 features, origins, mask and settings)

A. seeds 0-9 for B1, B2n and the non-cyclic placebo B2n-p; seed x day bootstrap
B. scale vs direction: B0s, B1-scale (B1 minus its median), B1-loc (B0v shape on B1's median)
C. stale-quote catch-up: refits on y_late = mid(t+5 s) - mid(t+250 ms) and y_early; book-age buckets

Every fit is cached in data/forecasts/e08/<name>.npz (z-unit deciles for cal and test rows),
so the script can be re-run to resume.

    uv run python experiments/e08_decomposition.py
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from valleycast import splits
from valleycast.dataset import book_path
from valleycast.features import add_sigma, feature_set_b2n, feature_sets
from valleycast.gbdt import fit_quantiles, predict, shift_by_day
from valleycast.metrics import QUANTILES, pinball, summarize

DATA = Path("data")
FEAT = DATA / "features" / "e04"
CACHE = DATA / "forecasts" / "e08"
OUT = Path("results")
SEEDS = list(range(10))
N_BOOT, BOOT_SEED, BLOCK = 4000, 0, 3
EARLY_MS = 250
AGE_EDGES = [0, 25, 50, 100, 250, np.inf]
SCALE_FEATURES = ["rv_30s", "rv_300s", "moves_5s", "moves_30s", "spread_ticks", "l1_log_bid", "l1_log_ask",
                  "tv_1s", "tv_5s", "tv_30s", "tn_1s", "tn_5s", "tn_30s"]  # E02's B0s inputs
TR, CA, TE = splits.TRAIN_R, splits.CALIB_R, splits.TEST_R


def load(kind: str, days: list[date]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(FEAT / kind / f"{d.isoformat()}.parquet") for d in days])


def with_early_mid(df: pl.DataFrame) -> pl.DataFrame:
    """Add y_early (t -> t+250 ms) and y_late (t+250 ms -> t+5 s), bp of mid(t); book as-of, ts <= t+250 ms."""
    out = []
    for (d,), g in df.group_by("day", maintain_order=True):
        b = pl.read_parquet(book_path(DATA, "BTCUSDT", date.fromisoformat(d)), columns=["ts", "mid"])
        b = b.unique("ts", keep="last").sort("ts").rename({"ts": "q", "mid": "mid_e"})
        g = g.sort("ts").with_columns(q=pl.col("ts") + EARLY_MS).join_asof(b, on="q", strategy="backward")
        out.append(g.with_columns(y_early=1e4 * (pl.col("mid_e") - pl.col("mid")) / pl.col("mid"))
                    .with_columns(y_late=pl.col("y") - pl.col("y_early")).drop("q", "mid_e"))
    return pl.concat(out)


def fitpred(name: str, fit: pl.DataFrame, val: pl.DataFrame, cols: list[str], target: str,
            frames: dict[str, pl.DataFrame], seed: int | None = 0, levels=QUANTILES) -> dict[str, np.ndarray]:
    path = CACHE / f"{name}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in frames}
    t = time.perf_counter()
    bs = fit_quantiles(fit, val, cols, target, levels, seed=seed)
    preds = {k: predict(bs, f, cols) for k, f in frames.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **preds, iters=np.array([b.best_iteration for b in bs]))
    print(f"{name}: fit {time.perf_counter() - t:.0f}s iters {[b.best_iteration for b in bs]}", flush=True)
    return preds


def per_day_loss(y: np.ndarray, q: np.ndarray, days: np.ndarray, order: list[str]) -> np.ndarray:
    loss = pinball(y, np.sort(q, axis=1))
    s = pl.DataFrame({"day": days, "l": loss}).group_by("day").agg(pl.col("l").mean())
    m = dict(zip(s["day"].to_list(), s["l"].to_list()))
    return np.array([m[d] for d in order])


def day_boot(la: np.ndarray, lb: np.ndarray, block: int = 1) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    n = len(la)
    if block == 1:
        idx = rng.integers(0, n, (N_BOOT, n))
    else:  # moving-block bootstrap over consecutive days
        starts = rng.integers(0, n - block + 1, (N_BOOT, -(-n // block)))
        idx = (starts[:, :, None] + np.arange(block)).reshape(N_BOOT, -1)[:, :n]
    b = 1 - la[idx].mean(1) / lb[idx].mean(1)
    return {"skill": float(1 - la.mean() / lb.mean()), "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
            "days_better": int((la < lb).sum()), "days": int(n)}


def seed_day_boot(La: np.ndarray, Lb: np.ndarray) -> dict:
    """La, Lb: (seeds, days). Resample days and draw one seed per model independently."""
    rng = np.random.default_rng(BOOT_SEED)
    S, n = La.shape
    idx = rng.integers(0, n, (N_BOOT, n))
    sa, sb = rng.integers(0, S, N_BOOT), rng.integers(0, S, N_BOOT)
    b = 1 - np.take_along_axis(La[sa], idx, 1).mean(1) / np.take_along_axis(Lb[sb], idx, 1).mean(1)
    same = 1 - La.mean(1) / Lb.mean(1)
    return {"q025": float(np.quantile(b, 0.025)), "q975": float(np.quantile(b, 0.975)), "median": float(np.median(b)),
            "same_seed_skills": [round(float(x), 6) for x in same], "same_seed_positive": int((same > 0).sum()),
            "seeds": int(S)}


def ok(r: dict) -> bool:
    return r["ci95"][0] > 0 and r["days_better"] >= 0.6 * r["days"]


def main() -> None:
    t0 = time.perf_counter()
    raw = {"train": load("train", TR), "cal": load("score", CA), "test": load("score", TE)}
    b1, _ = feature_sets(raw["train"])
    b2n = feature_set_b2n(raw["train"])
    depth = sorted(set(b2n) - set(b1))
    for cols in (b1, b2n, SCALE_FEATURES):
        assert not {"y", "z", "sigma", "y_early", "y_late"} & set(cols)
    prev = FEAT / "train_prev" / "2026-08-31.parquet"
    donor0 = pl.read_parquet(prev) if prev.exists() else None
    plac = {"train": shift_by_day(raw["train"], depth, prev=donor0),
            "cal": shift_by_day(raw["cal"], depth, prev=raw["train"]),
            "test": shift_by_day(raw["test"], depth, prev=raw["cal"])}

    def prep(df: pl.DataFrame) -> pl.DataFrame:
        df = add_sigma(with_early_mid(df)).filter(pl.col("valid") & pl.col("y_early").is_not_null())
        return df.with_columns(z_late=pl.col("y_late") / pl.col("sigma"), z_early=pl.col("y_early") / pl.col("sigma"))

    real = {k: prep(v) for k, v in raw.items()}
    plac = {k: prep(v) for k, v in plac.items()}
    for k in ("cal", "test"):
        assert real[k]["ts"].equals(plac[k]["ts"]), k
    print({k: v.height for k, v in real.items()}, f"placebo train {plac['train'].height}",
          f"prep {time.perf_counter() - t0:.0f}s", flush=True)

    val_days = {d.isoformat() for d in TR[-5:]}
    sp = lambda df: (df.filter(~pl.col("day").is_in(val_days)), df.filter(pl.col("day").is_in(val_days)))  # noqa: E731
    fr, vr = sp(real["train"])
    fp, vp = sp(plac["train"])
    tg = {"cal": real["cal"], "test": real["test"]}
    tgp = {"cal": plac["cal"], "test": plac["test"]}

    # fit order: everything at seed 0 first, then the remaining seeds
    z = {}
    z["B1_s0"] = fitpred("B1_s0", fr, vr, b1, "z", tg, 0)
    z["B2n_s0"] = fitpred("B2n_s0", fr, vr, b2n, "z", tg, 0)
    z["B2n-p_s0"] = fitpred("B2n-p_s0", fp, vp, b2n, "z", tgp, 0)
    abs_lv = [0.2, 0.4, 0.6, 0.8]
    a = fitpred("B0s_abs", fr.with_columns(az=pl.col("z").abs()), vr.with_columns(az=pl.col("z").abs()),
                SCALE_FEATURES, "az", tg, 0, abs_lv)
    z["B0s"] = {k: np.concatenate([-v[:, ::-1], np.zeros((len(v), 1)), v], axis=1) for k, v in a.items()}
    z["B1late"] = fitpred("B1late_s0", fr, vr, b1, "z_late", tg, 0)
    z["B2nlate"] = fitpred("B2nlate_s0", fr, vr, b2n, "z_late", tg, 0)
    z["B1early"] = fitpred("B1early_s0", fr, vr, b1, "z_early", tg, 0)
    for s in SEEDS[1:]:
        z[f"B1_s{s}"] = fitpred(f"B1_s{s}", fr, vr, b1, "z", tg, s)
        z[f"B2n_s{s}"] = fitpred(f"B2n_s{s}", fr, vr, b2n, "z", tg, s)
        z[f"B2n-p_s{s}"] = fitpred(f"B2n-p_s{s}", fp, vp, b2n, "z", tgp, s)

    te = real["test"]
    sig, y, days = te["sigma"].to_numpy(), te["y"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    bp = lambda name: z[name]["test"] * sig[:, None]  # noqa: E731
    trz = real["train"]
    zq = {t: np.quantile(trz[t].to_numpy(), QUANTILES) for t in ("z", "z_late", "z_early")}
    q = {"B0v": sig[:, None] * zq["z"]}

    # ---- A. seeds
    L = {m: np.stack([per_day_loss(y, bp(f"{m}_s{s}"), days, order) for s in SEEDS]) for m in ("B1", "B2n", "B2n-p")}
    ens = {m: np.mean([np.sort(bp(f"{m}_s{s}"), axis=1) for s in SEEDS], axis=0) for m in ("B1", "B2n", "B2n-p")}
    Le = {m: per_day_loss(y, ens[m], days, order) for m in ens}
    L0v = per_day_loss(y, q["B0v"], days, order)
    partA = {
        "B2n vs B1 (seed x day)": seed_day_boot(L["B2n"], L["B1"]),
        "B2n vs B2n-p (seed x day)": seed_day_boot(L["B2n"], L["B2n-p"]),
        "B2n-p vs B1 (seed x day)": seed_day_boot(L["B2n-p"], L["B1"]),
        "B1 vs B0v (seed x day)": seed_day_boot(L["B1"], np.repeat(L0v[None], len(SEEDS), 0)),
        "ensemble": {f"{a_} vs {b_}": {"day": day_boot(Le[a_], Le[b_]), "block3": day_boot(Le[a_], Le[b_], BLOCK)}
                     for a_, b_ in (("B2n", "B1"), ("B2n", "B2n-p"), ("B2n-p", "B1"))},
        "best_iterations": {k: np.load(CACHE / f"{k}.npz")["iters"].tolist() for k in
                            [f"{m}_s{s}" for m in ("B1", "B2n", "B2n-p") for s in SEEDS]},
    }
    rule = lambda r: r["q025"] > 0 and r["same_seed_positive"] >= 9  # noqa: E731
    partA["D1_depth_above_training_noise"] = rule(partA["B2n vs B1 (seed x day)"])
    partA["D2_depth_beats_placebo"] = rule(partA["B2n vs B2n-p (seed x day)"])

    # ---- B. scale vs direction (seed 0)
    q1 = np.sort(bp("B1_s0"), axis=1)
    med = q1[:, 4:5]
    zc = zq["z"] - zq["z"][4]
    q["B1"] = q1
    q["B0s"] = z["B0s"]["test"] * sig[:, None]
    q["B1-scale"] = q1 - med
    q["B1-loc"] = sig[:, None] * zc + med
    q["B2n"] = np.sort(bp("B2n_s0"), axis=1)
    summ = {k: summarize(k, y, v, days) for k, v in q.items()}
    dec = {k: np.mean(np.maximum(QUANTILES * (y[:, None] - np.sort(v, 1)), (QUANTILES - 1) * (y[:, None] - np.sort(v, 1))),
                      axis=0).round(5).tolist() for k, v in q.items()}
    Ld = {k: per_day_loss(y, v, days, order) for k, v in q.items()}
    vs0 = {k: day_boot(Ld[k], Ld["B0v"]) for k in ("B0s", "B1-scale", "B1-loc", "B1", "B2n")}
    strong = np.abs(med[:, 0]) > 0.1 * sig
    partB = {"table": {k: {"pinball": round(s["pinball"], 5), "q50_loss": round(s["mae_median"] / 2, 5),
                           "width80": round(s["width80"], 4), "cov80": round(s["cov80"], 4)} for k, s in summ.items()},
             "per_decile_loss": dec, "skill_vs_B0v": vs0,
             "B1_median_corr_y": float(np.corrcoef(med[:, 0], y)[0, 1]),
             "B1_sign_accuracy_when_median_gt_0.1sigma": float(np.mean(np.sign(med[strong, 0]) == np.sign(y[strong]))),
             "share_rows_median_gt_0.1sigma": float(strong.mean()),
             "share_rows_y_zero": float(np.mean(y == 0))}
    partB["scale_share_of_B1_skill"] = vs0["B1-scale"]["skill"] / vs0["B1"]["skill"]
    partB["S_mostly_scale"] = partB["scale_share_of_B1_skill"] >= 2 / 3

    # ---- C. stale-quote catch-up
    yl, ye = te["y_late"].to_numpy(), te["y_early"].to_numpy()
    Ll = {"B0v": per_day_loss(yl, sig[:, None] * zq["z_late"], days, order),
          "B1": per_day_loss(yl, bp("B1late"), days, order), "B2n": per_day_loss(yl, bp("B2nlate"), days, order)}
    Lr = {"B0v": per_day_loss(ye, sig[:, None] * zq["z_early"], days, order), "B1": per_day_loss(ye, bp("B1early"), days, order)}
    late_b1 = day_boot(Ll["B1"], Ll["B0v"])
    full_b1 = vs0["B1"]
    age = te["book_age_ms"].to_numpy()
    buckets = {}
    for lo, hi in zip(AGE_EDGES[:-1], AGE_EDGES[1:]):
        m = (age >= lo) & (age < hi)
        if m.sum() < 1000:
            continue
        lb = {k: pinball(y[m], np.sort(v[m], 1)).mean() for k, v in (("B0v", q["B0v"]), ("B1", q["B1"]), ("B2n", q["B2n"]))}
        buckets[f"{lo}-{hi} ms"] = {"share_rows": round(float(m.mean()), 4), "B1_vs_B0v": round(1 - lb["B1"] / lb["B0v"], 5),
                                    "B2n_vs_B1": round(1 - lb["B2n"] / lb["B1"], 5)}
    partC = {"late_B1_vs_B0v": late_b1, "late_B2n_vs_B1": day_boot(Ll["B2n"], Ll["B1"]),
             "early_B1_vs_B0v": day_boot(Lr["B1"], Lr["B0v"]), "full_B1_vs_B0v": full_b1,
             "late_share_of_full_B1_skill": late_b1["skill"] / full_b1["skill"],
             "std_bp": {"y": float(y.std()), "y_early": float(ye.std()), "y_late": float(yl.std())},
             "share_y_early_nonzero": float(np.mean(ye != 0)),
             "book_age_buckets_pooled": buckets}
    partC["C_mostly_catch_up"] = partC["late_share_of_full_B1_skill"] < 1 / 3
    partC["depth_survives_catch_up"] = ok(partC["late_B2n_vs_B1"])

    res = {"meta": {"experiment": "e08_decomposition", "prereg": "docs/prereg/2026-12-12-decomposition.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "split": "R",
                    "rows": {k: v.height for k, v in real.items()}, "placebo_train_rows": plac["train"].height,
                    "seeds": SEEDS, "n_boot": N_BOOT, "block": BLOCK, "early_ms": EARLY_MS},
           "A_seeds": partA, "B_scale_direction": partB, "C_staleness": partC}
    OUT.mkdir(exist_ok=True)
    (OUT / "e08_decomposition.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"A": {k: v for k, v in partA.items() if k != "best_iterations"}, "B": partB["skill_vs_B0v"],
                      "S": partB["S_mostly_scale"], "C": {k: v for k, v in partC.items() if k != "book_age_buckets_pooled"}},
                     indent=1))


if __name__ == "__main__":
    main()
