"""E07: does the BTCUSDT perpetual lead spot at 5 s? (docs/prereg/2026-12-12-perp-lead.md)

Spot features and origins are exactly E04's (data/features/e04); perp feature set P is added
as-of t - D. All models are fitted and scored on the same rows: E04-valid and perp-valid for
every delay in the curve, so skills are paired.

    uv run python experiments/e07_perp_lead.py --split r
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

from valleycast import perp, splits
from valleycast.baselines import apply_scale, conformal_scale
from valleycast.dataset import book_path as spot_book_path
from valleycast.download import day_dir
from valleycast.features import _asof, add_sigma, build, feature_set_b2n, feature_sets, scoring_origins
from valleycast.gbdt import fit_quantiles, predict
from valleycast.metrics import QUANTILES, summarize

DATA = Path("data")
E04 = DATA / "features" / "e04"
FEAT = DATA / "features" / "e07"
OUT = Path("results")
PRIMARY_D = 100
DELAYS = (0, 50, 100, 250, 500, 1000, 2000)
N_BOOT, SEED = 4000, 0
SPOT_COLS = ["ts", "mid", "ret_1s", "ret_5s", "ret_30s", "rv_30s"]


DAY_MS = 86_400_000


def _perp_block(spot: pl.DataFrame, up: pl.DataFrame, tr: pl.DataFrame, ref: pl.DataFrame | None = None) -> pl.DataFrame:
    parts = []
    for D in DELAYS:
        f = perp.features(spot, up, tr, D, basis_ref=ref).select("ts", *perp.FEATURES, "valid_p")
        f = f.rename({c: f"{c}@{D}" for c in [*perp.FEATURES, "valid_p"]})
        parts.append(f.drop("ts") if parts else f)
    return pl.concat(parts, how="horizontal")


def _spot_ref(day: date, ts: pl.Series) -> pl.DataFrame:
    """Spot mid and 1/5/30 s returns of `day`, shifted +24 h and taken as-of the next day's origins `ts`."""
    b = pl.read_parquet(spot_book_path(DATA, "BTCUSDT", day), columns=["ts", "mid"]).unique("ts", keep="last")
    b = b.sort("ts").with_columns(pl.col("ts") + DAY_MS)
    o = pl.DataFrame({"ts": ts})
    r = _asof(o, b, 0, ["mid"], "")
    for L in perp.LOOKBACKS_S:
        r = r.join(_asof(o, b, L * 1000, ["mid"], f"_m{L}"), on="ts")
    return r.select("ts", "mid", **{f"ret_{L}s": 1e4 * (pl.col("mid") / pl.col(f"mid_m{L}") - 1) for L in perp.LOOKBACKS_S})


def _feat_one(kind: str, day: date) -> str:
    """Real P (same-day perp stream) and placebo P (previous calendar day's perp stream, shifted by
    +24 h). Perp-minus-spot returns and the vol ratio use today's spot. The basis level and its
    changes use the previous day's spot too, i.e. yesterday's basis at the same time
    (prereg amendment 2)."""
    spot = None
    for tag, src_day, shift in (("", day, 0), ("_plac", day - timedelta(days=1), DAY_MS)):
        path = FEAT / f"{kind}{tag}" / f"{day.isoformat()}.parquet"
        if path.exists() or not (day_dir(DATA, "BTCUSDT", src_day, "linear") / "manifest.json").exists():
            continue
        if spot is None:
            spot = pl.read_parquet(E04 / kind / f"{day.isoformat()}.parquet", columns=SPOT_COLS)
        up, tr = perp.load(DATA, "BTCUSDT", src_day)
        ref = None
        if shift:
            up, tr = up.with_columns(pl.col("ts") + shift), tr.with_columns(pl.col("ts") + shift)
            ref = _spot_ref(src_day, spot["ts"])
        path.parent.mkdir(parents=True, exist_ok=True)
        _perp_block(spot, up, tr, ref).write_parquet(path)
    return str(day)


def load(kind: str, days: list[date], tag: str = "") -> pl.DataFrame:
    days = [d for d in days if (FEAT / f"{kind}{tag}" / f"{d.isoformat()}.parquet").exists()]
    spot = pl.concat([pl.read_parquet(E04 / kind / f"{d.isoformat()}.parquet") for d in days])
    p = pl.concat([pl.read_parquet(FEAT / f"{kind}{tag}" / f"{d.isoformat()}.parquet") for d in days])
    assert spot["ts"].equals(p["ts"])
    return pl.concat([spot, p.drop("ts")], how="horizontal")


def compare(a: pl.DataFrame, b: pl.DataFrame) -> dict:
    j = a.join(b, on="day", suffix="_ref")
    la, lb = j["loss"].to_numpy(), j["loss_ref"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(la), (N_BOOT, len(la)))
    boot = 1 - la[idx].mean(1) / lb[idx].mean(1)
    return {"skill": float(1 - la.mean() / lb.mean()), "ci95": [float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975))], "days_better": int((la < lb).sum()), "days": int(len(la))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["r", "main"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.split == "r":
        TR, CA, TE, FW = splits.TRAIN_R, splits.CALIB_R, splits.TEST_R, []
    else:
        TR, CA, TE = splits.TRAIN, splits.CALIB, splits.TEST
        FW = [d for d in splits.FORWARD if (day_dir(DATA, "BTCUSDT", d, "linear") / "manifest.json").exists()
              and (day_dir(DATA, "BTCUSDT", d) / "manifest.json").exists()]
        for d in FW:  # spot features for forward days, same builder and origins as E04
            p = E04 / "score" / f"{d.isoformat()}.parquet"
            if not p.exists():
                build(DATA, "BTCUSDT", d, scoring_origins(d)).write_parquet(p)
    t0 = time.perf_counter()
    jobs = [("train", d) for d in TR] + [("score", d) for d in CA + TE + FW]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(_feat_one, *zip(*jobs)))
    print(f"features ready in {time.perf_counter() - t0:.0f}s", flush=True)

    raw = {"train": load("train", TR), "cal": load("score", CA), "test": load("score", TE)}
    if FW:
        raw["fwd"] = load("score", FW)
    plac = {k: load(kind, days, "_plac") for k, kind, days in (("train", "train", TR), ("cal", "score", CA),
                                                               ("test", "score", TE))}
    b1, _ = feature_sets(raw["train"].select([c for c in raw["train"].columns if "@" not in c]))
    b2n = feature_set_b2n(raw["train"].select([c for c in raw["train"].columns if "@" not in c]))
    P = lambda D: [f"{c}@{D}" for c in perp.FEATURES]  # noqa: E731
    sets = {"B1": b1, "B2n": b2n, "B1P": b1 + P(PRIMARY_D), "B2nP": b2n + P(PRIMARY_D),
            **{f"B1P@{D}": b1 + P(D) for D in DELAYS if D != PRIMARY_D}}
    for cols in sets.values():
        assert not {"y", "z", "sigma"} & set(cols)

    # one row set for every model: E04-valid, real perp valid and placebo perp valid at every delay
    vp = pl.all_horizontal([pl.col(f"valid_p@{D}") for D in DELAYS])
    keep = {k: plac[k].filter(vp).select("ts") for k in plac}
    real = {k: add_sigma(v).filter(pl.col("valid") & vp) for k, v in raw.items()}
    for k in keep:
        real[k] = real[k].join(keep[k], on="ts", how="semi")
        plac[k] = add_sigma(plac[k]).join(real[k].select("ts"), on="ts", how="semi")
    for k in ("cal", "test"):
        assert real[k]["ts"].equals(plac[k]["ts"])
    print({k: v.height for k, v in real.items()}, "rows (E04-valid, real and placebo perp valid at every delay);",
          f"placebo train {plac['train'].height} (first day only if its previous perp day exists)", flush=True)

    val_days = {d.isoformat() for d in TR[-5:]}
    split_fit = lambda df: (df.filter(~pl.col("day").is_in(val_days)), df.filter(pl.col("day").is_in(val_days)))  # noqa: E731
    targets = [k for k in ("cal", "test", "fwd") if k in real]
    zq = np.quantile(real["train"]["z"].to_numpy(), QUANTILES)
    preds = {"B0v": {k: real[k]["sigma"].to_numpy()[:, None] * zq for k in targets}}
    iters, imp = {}, {}
    runs = [(n, c, real) for n, c in sets.items()] + [
        ("B1P-p" if D == PRIMARY_D else f"B1P-p@{D}", b1 + P(D), plac) for D in DELAYS]
    for name, cols, src in runs:
        t = time.perf_counter()
        fit, val = split_fit(src["train"])
        bs = fit_quantiles(fit, val, cols, "z", QUANTILES)
        iters[name] = [b.best_iteration for b in bs]
        if name == "B1P":
            g = np.sum([b.feature_importance("gain", iteration=b.best_iteration) for b in bs], axis=0)
            imp = dict(sorted(zip(cols, (g / g.sum()).round(4).tolist()), key=lambda kv: -kv[1])[:20])
        preds[name] = {k: predict(bs, src[k], cols) * src[k]["sigma"].to_numpy()[:, None] for k in targets if k in src}
        mdir = DATA / "models" / f"e07_{a.split}" / name
        mdir.mkdir(parents=True, exist_ok=True)
        for q, b in zip(QUANTILES, bs):
            b.save_model(str(mdir / f"q{int(round(q * 100)):02d}.txt"), num_iteration=b.best_iteration)
        print(f"{name}: {len(cols)} feats, fit {time.perf_counter() - t:.0f}s", flush=True)

    y_cal, y_test, days = real["cal"]["y"].to_numpy(), real["test"]["y"].to_numpy(), real["test"]["day"].to_numpy()
    summ = {}
    for name, p in preds.items():
        qr = np.sort(p["test"], axis=1)
        summ[(name, "raw")] = summarize(name, y_test, qr, days)
        summ[(name, "cal")] = summarize(name, y_test, apply_scale(qr, conformal_scale(y_cal, np.sort(p["cal"], axis=1))), days)
    pd_ = lambda D: "B1P" if D == PRIMARY_D else f"B1P@{D}"  # noqa: E731
    pp_ = lambda D: "B1P-p" if D == PRIMARY_D else f"B1P-p@{D}"  # noqa: E731
    pairs = {"H3a: B1P vs B1": ("B1P", "B1"), "H3b: B1P vs B1P-p": ("B1P", "B1P-p"), "H4: B2nP vs B1P": ("B2nP", "B1P"),
             "B1 vs B0v": ("B1", "B0v"), "B1P-p vs B1": ("B1P-p", "B1"), "B2n vs B1": ("B2n", "B1"),
             "B2nP vs B2n": ("B2nP", "B2n"),
             **{f"delay {D} ms: B1P vs B1": (pd_(D), "B1") for D in DELAYS},
             **{f"delay {D} ms: B1P vs placebo": (pd_(D), pp_(D)) for D in DELAYS}}
    tests = {v: {k: compare(summ[(x, v)]["per_day"], summ[(y, v)]["per_day"]) for k, (x, y) in pairs.items()}
             for v in ("raw", "cal")}
    ok = lambda r: r["ci95"][0] > 0 and r["days_better"] >= 0.6 * r["days"]  # noqa: E731
    passes = lambda t, D: ok(t[f"delay {D} ms: B1P vs B1"]) and ok(t[f"delay {D} ms: B1P vs placebo"])  # noqa: E731
    verdict = {v: {"H3": ok(t["H3a: B1P vs B1"]) and ok(t["H3b: B1P vs B1P-p"]),
                   "H3_material": ok(t["H3a: B1P vs B1"]) and ok(t["H3b: B1P vs B1P-p"]) and t["H3a: B1P vs B1"]["skill"] >= 0.01,
                   "H4": ok(t["H4: B2nP vs B1P"]),
                   "delays_passing_H3_rule_ms": [D for D in DELAYS if passes(t, D)],
                   "max_delay_ms_passing": max([D for D in DELAYS if passes(t, D)], default=None)}
               for v, t in tests.items()}
    table = [{"model": n, "variant": v, "pinball": round(s["pinball"], 4), "cov80": round(s["cov80"], 3),
              "width80": round(s["width80"], 3)} for (n, v), s in summ.items()]
    result = {"meta": {"split": a.split, "prereg": "docs/prereg/2026-12-12-perp-lead.md",
                       "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "primary_delay_ms": PRIMARY_D,
                       "delays_ms": list(DELAYS), "rows": {k: v.height for k, v in real.items()},
                       "n_features": {k: len(v) for k, v in sets.items()}, "best_iterations": iters,
                       "mask": "E04 valid AND real and placebo perp valid (no reset/gap/>1 s stall in [q-60 s, q]) at every delay",
                       "placebo": "previous calendar day perp stream shifted +24 h, P recomputed against today's spot, one placebo per delay"},
              "table": table, "tests": tests, "verdict": verdict, "B1P_gain_importance_top20": imp}
    if "fwd" in real:
        yf, dfw = real["fwd"]["y"].to_numpy(), real["fwd"]["day"].to_numpy()
        result["forward_descriptive"] = {n: round(summarize(n, yf, np.sort(p["fwd"], axis=1), dfw)["pinball"], 4)
                                         for n, p in preds.items() if "fwd" in p}
    OUT.mkdir(exist_ok=True)
    (OUT / f"e07_{a.split}.json").write_text(json.dumps(result, indent=2) + "\n")
    pl.concat([s["per_day"].with_columns(model=pl.lit(f"{n}/{v}")) for (n, v), s in summ.items()]).pivot(
        on="model", index="day", values="loss").write_csv(OUT / f"e07_{a.split}_per_day.csv")
    with pl.Config(tbl_rows=40, tbl_width_chars=200):
        print(pl.DataFrame(table).filter(pl.col("variant") == "raw").sort("pinball"))
    for k, r in tests["raw"].items():
        print(f"{k:28s} {100 * r['skill']:+.3f}%  CI [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}]  "
              f"days {r['days_better']}/{r['days']}")
    print("verdict:", verdict)
    print("forward:", result.get("forward_descriptive"))


if __name__ == "__main__":
    main()
