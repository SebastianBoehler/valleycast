"""E12: forward confirmation of the depth gain on days after the registration
(docs/prereg/2026-12-13-forward.md)

    uv run python experiments/e12_forward.py fit     # train + hash frozen models (days <= 2026-12-10)
    uv run python experiments/e12_forward.py score   # download, replay, certify and score forward days
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from valleycast.features import add_sigma, feature_set_b2n, feature_sets, scoring_origins
from valleycast.gbdt import fit_quantiles, shift_by_day
from valleycast.metrics import QUANTILES, pinball

sys.path.insert(0, str(Path(__file__).parent))
import e04_depth_replication as e04  # noqa: E402
import e08_decomposition as e08  # noqa: E402
from e11_depth_anatomy import eligible_at_t  # noqa: E402

DATA = Path("data")
MODELS = DATA / "models" / "e12"
OUT = Path("results")
SEEDS = list(range(10))
FIT_DAYS = [date(2026, 11, 13) + timedelta(days=i) for i in range(28)]  # 11-13 … 12-10
DONOR0 = date(2026, 11, 12)
FWD_START = date(2026, 12, 14)
N_FINAL = 28
MIN_VALID = 0.90
MODEL_NAMES = ("B1", "B2n", "B2n-p")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit() -> None:
    assert FIT_DAYS[-1] == date(2026, 12, 10) and FIT_DAYS[-1] < FWD_START
    for d in [DONOR0, *FIT_DAYS]:
        e04._feat_one("train", d)
    tr = e04.load("train", FIT_DAYS)
    donor = e04.load("train", [DONOR0])
    b1, _ = feature_sets(tr)
    b2n = feature_set_b2n(tr)
    depth = sorted(set(b2n) - set(b1))
    assert not {"y", "z", "sigma"} & set(b2n)
    real = add_sigma(tr).filter("valid")
    plac = add_sigma(shift_by_day(tr, depth, prev=donor)).filter("valid")
    val = {d.isoformat() for d in FIT_DAYS[-5:]}
    sp = lambda df: (df.filter(~pl.col("day").is_in(val)), df.filter(pl.col("day").is_in(val)))  # noqa: E731
    MODELS.mkdir(parents=True, exist_ok=True)
    manifest = {"fit_days": [d.isoformat() for d in FIT_DAYS], "rows": real.height, "features": {"B1": b1, "B2n": b2n},
                "z_deciles_B0v": np.quantile(real["z"].to_numpy(), QUANTILES).tolist(), "files": {}}
    for name, cols, df in (("B1", b1, real), ("B2n", b2n, real), ("B2n-p", b2n, plac)):
        f, v = sp(df)
        for s in SEEDS:
            paths = [MODELS / f"{name}_s{s}_q{int(round(q * 100))}.txt" for q in QUANTILES]
            if not all(p.exists() for p in paths):
                t = time.perf_counter()
                bs = fit_quantiles(f, v, cols, "z", QUANTILES, seed=s)
                for b, p in zip(bs, paths):
                    b.save_model(str(p), num_iteration=b.best_iteration)
                print(f"{name} s{s}: fit {time.perf_counter() - t:.0f}s", flush=True)
            for p in paths:
                manifest["files"][p.name] = _sha(p)
    manifest["stamp"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (OUT / "e12_models.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(manifest['files'])} model files hashed -> results/e12_models.json")


def _ensemble(name: str, df: pl.DataFrame, cols: list[str], man: dict) -> np.ndarray:
    X = df.select(cols).to_numpy()
    out = []
    for s in SEEDS:
        qs = []
        for q in QUANTILES:
            p = MODELS / f"{name}_s{s}_q{int(round(q * 100))}.txt"
            assert _sha(p) == man["files"][p.name], f"model file changed: {p}"
            qs.append(lgb.Booster(model_file=str(p)).predict(X))
        out.append(np.sort(np.stack(qs, axis=1), axis=1))
    return np.mean(out, axis=0)


def _ready(d: date) -> bool:
    """Download (spot) and replay day d; False if Bybit has not published it or it fails."""
    from valleycast.cppbook import replay_spot
    from valleycast.download import day_dir, download_day
    try:
        if not (day_dir(DATA, "BTCUSDT", d) / "manifest.json").exists():
            download_day("BTCUSDT", d, DATA)
        replay_spot(DATA, "BTCUSDT", d)
        e04._feat_one("score", d)
        return True
    except Exception as exc:  # noqa: BLE001 - logged, day skipped
        print(f"{d}: not ready ({type(exc).__name__}: {exc})", flush=True)
        return False


def score() -> None:
    man = json.loads((OUT / "e12_models.json").read_text())
    b1, b2n = man["features"]["B1"], man["features"]["B2n"]
    depth = sorted(set(b2n) - set(b1))
    zq = np.array(man["z_deciles_B0v"])
    today = datetime.now(timezone.utc).date()
    certified, skipped = [], {}
    d = FWD_START
    while d < today and len(certified) < N_FINAL:
        if not (_ready(d) and _ready(d - timedelta(days=1))):
            break  # days must arrive in order; stop at the first unpublished day
        f = e04.load("score", [d])
        share = float(f["valid"].mean())
        if share < MIN_VALID:
            skipped[d.isoformat()] = f"valid share {share:.3f} < {MIN_VALID}"
        else:
            certified.append(d)
        d += timedelta(days=1)
    print(f"certified {len(certified)} forward days; skipped {skipped}", flush=True)
    if not certified:
        return
    raw = e04.load("score", certified)
    donors = e04.load("score", sorted({c - timedelta(days=1) for c in certified} - set(certified)))
    plac_raw = shift_by_day(raw, depth, prev=donors)
    assert plac_raw["ts"].equals(raw.sort("ts")["ts"])
    full = add_sigma(eligible_at_t(raw.sort("ts")))
    pl_full = add_sigma(plac_raw.sort("ts"))
    assert full["ts"].equals(pl_full["ts"])
    sig = full["sigma"].to_numpy()
    # models predict z = y / sigma; forecasts in bp are sigma x z-deciles (amendment 2: the first
    # version of this script compared z-deciles with y in bp; caught before any forward day was scored)
    q = {"B1": _ensemble("B1", full, b1, man), "B2n": _ensemble("B2n", full, b2n, man),
         "B2n-p": _ensemble("B2n-p", pl_full, b2n, man)}
    q = {k: sig[:, None] * v for k, v in q.items()}
    q["B0v"] = sig[:, None] * zq
    y, days = full["y"].to_numpy(), full["day"].to_numpy()
    masks = {"valid": full["valid"].to_numpy(), "eligible_at_t": full["elig"].to_numpy() & np.isfinite(y)}
    order = [c.isoformat() for c in certified]
    res = {"meta": {"experiment": "e12_forward", "prereg": "docs/prereg/2026-12-13-forward.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "certified_days": order,
                    "skipped_days": skipped, "n_final": N_FINAL, "final": len(certified) >= N_FINAL}}
    for mk, m in masks.items():
        L = {k: e08.per_day_loss(y[m], v[m], days[m], order) for k, v in q.items()}
        lo, hi = {k: v[m][:, 0] for k, v in q.items()}, {k: v[m][:, -1] for k, v in q.items()}
        r = {"rows": int(m.sum()),
             "pinball": {k: float(pinball(y[m], v[m]).mean()) for k, v in q.items()},
             "cov80": {k: float(np.mean((y[m] >= lo[k]) & (y[m] <= hi[k]))) for k in q},
             "width80": {k: float(np.mean(hi[k] - lo[k])) for k in q},
             "per_day_loss": {k: v.round(6).tolist() for k, v in L.items()}}
        if res["meta"]["final"]:
            for a, b, key in (("B2n", "B1", "F1"), ("B2n", "B2n-p", "F2"), ("B1", "B0v", "F3")):
                t = e08.day_boot(L[a], L[b])
                t["block3"] = e08.day_boot(L[a], L[b], 3)
                t["pass"] = e08.ok(t)
                r[f"{key}: {a} vs {b}"] = t
        res[mk] = r
    (OUT / "e12_forward.json").write_text(json.dumps(res, indent=1) + "\n")
    v = res["valid"]
    print(f"{len(order)} days | pinball {json.dumps({k: round(x, 4) for k, x in v['pinball'].items()})}"
          + (" | " + " ".join(f"{k} pass={t['pass']}" for k, t in v.items() if k[:1] == "F") if res["meta"]["final"]
             else f" | interim, no verdict before {N_FINAL} days"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "score"])
    {"fit": fit, "score": score}[ap.parse_args().cmd]()
