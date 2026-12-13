"""E16: foundation-model adaptation (docs/prereg/2026-12-13-tsfm-adapt.md). Split R, E03 origins.

    uv run python experiments/e16_tsfm_adapt.py forecast --runs chronos3_base:ret1 chronos2:fcov-b2n ...
    uv run python experiments/e16_tsfm_adapt.py finetune --cov cov-b2n --mode lora --seed 0
    uv run python experiments/e16_tsfm_adapt.py score

Zero-shot runs and fine-tuned forecasts are cached in data/forecasts/e16/<key>_<split>.npz
(same origins as E03, asserted). Every context ends at the origin (ts <= t).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

import e03_tsfm_panel as e03
from valleycast import splits
from valleycast.features import add_sigma
from valleycast.metrics import QUANTILES

DATA = Path("data")
CACHE = DATA / "forecasts" / "e16"
MODELS = DATA / "models" / "e16"
OUT = Path("results")
GRID = e03.GRID
COV_B1, COV_DEPTH = e03.COV_B1, e03.COV_DEPTH
C_GRID = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
PHASES = [0, 10, 20, 30, 40]  # 100 ms steps; training series offsets within the 5 s grid
FIT_DAYS = splits.TRAIN_R[:-5]
VAL_DAYS = splits.TRAIN_R[-5:]
# input -> (C steps, step in 100 ms units, horizon h, aggregation)
INPUTS = {"ret5c128": (128, 50, 1, None), "ret1": (1024, 10, 5, "sum"), "cov1-b2n": (1024, 10, 5, "sum"),
          "fcov-b1": (128, 50, 1, None), "fcov-b2n": (128, 50, 1, None)}


def _grid(day: date) -> pl.DataFrame:
    return pl.read_parquet(GRID / f"{day.isoformat()}.parquet")


def cov_names(inp: str) -> list[str]:
    if inp.endswith("b1"):
        return COV_B1
    if "b2n" in inp:
        return COV_B1 + COV_DEPTH
    return []


def cov_values(day: date, names: list[str], placebo: bool) -> dict[str, np.ndarray]:
    """Covariate columns of the day's 100 ms grid; with placebo, depth columns come from the
    previous calendar day at the same step (never later data)."""
    g = _grid(day)
    out = {n: np.nan_to_num(g[n].to_numpy().astype(np.float64)) for n in names}
    if placebo:
        p = _grid(day - timedelta(days=1))
        assert p.height == g.height
        for n in COV_DEPTH:
            if n in out:
                out[n] = np.nan_to_num(p[n].to_numpy().astype(np.float64))
    return out


def contexts(day: date, ts: np.ndarray, inp: str, placebo: bool = False):
    """Returns (target context in bp log returns, covariate dict or None, future covariate dict or None, mid at t)."""
    C, step, h, _ = INPUTS[inp]
    g = _grid(day)
    mid = g["mid"].to_numpy().astype(np.float64)
    i = (ts - e03.day_start_ms(day)) // e03.STEP_MS
    assert (g["ts"].to_numpy()[i] == ts).all()
    idx = i[:, None] - step * np.arange(C, -1, -1)[None, :]  # C + 1 points -> C returns, last point = t
    assert idx.min() >= 0
    ret = 1e4 * np.diff(np.log(mid[idx]), axis=1)
    names = cov_names(inp)
    if not names:
        return ret, None, None, mid[i]
    cv = cov_values(day, names, placebo)
    if inp.startswith("fcov"):
        past = {n: v[idx[:, :-1]] for n, v in cv.items()}           # covariates at each return's start
        fut = {n: v[idx[:, -1:]] for n, v in cv.items()}            # covariates at t, for the step (t, t + 5 s]
        return ret, past, fut, mid[i]
    return ret, {n: v[idx[:, 1:]] for n, v in cv.items()}, None, mid[i]


def _items(ret, past, fut, lo, hi):
    out = []
    for k in range(lo, hi):
        d = {"target": ret[k].astype(np.float32)}
        if past:
            d["past_covariates"] = {n: v[k].astype(np.float32) for n, v in past.items()}
        if fut:
            d["future_covariates"] = {n: v[k].astype(np.float32) for n, v in fut.items()}
        out.append(d)
    return out


def predict(pipe, ret, past, fut, h: int, agg: str | None, batch: int = 256, chronos3: bool = False) -> np.ndarray:
    out = []
    for lo in range(0, len(ret), batch):
        hi = min(lo + batch, len(ret))
        x = _items(ret, past, fut, lo, hi) if (past or fut) else ret[lo:hi, None, :].astype(np.float32)
        kw = {"cross_learning": False}
        if chronos3:
            kw.update(clip_nonnegative=False, snap_integers=False)
            if agg:
                kw["aggregation"] = agg
        q, _ = pipe.predict_quantiles(x, prediction_length=h, quantile_levels=list(QUANTILES), **kw)
        out.append(np.stack([qi[0, -1].float().cpu().numpy() for qi in q]))
    return np.concatenate(out)


def _save(key: str, split: str, q: np.ndarray, ts: np.ndarray, spt: float) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{key}_{split}.npz", q=q, ts=ts, ms_per_series=1e3 * spt, host=platform.node())


def forecast(model: str, inp: str) -> None:
    from valleycast.tsfm import _device

    key = f"{model}_{inp}"
    if all((CACHE / f"{key}_{s}.npz").exists() for s in e03.SPLITS):
        return
    C, step, h, agg = INPUTS[inp]
    chronos3 = model.startswith("chronos3")
    if model == "chronos2":
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=_device())
    elif chronos3:
        from chronos import Chronos3Pipeline
        pipe = Chronos3Pipeline.from_pretrained(f"amazon/chronos-3-{model.split('_')[1]}", device_map=_device(True))
    else:  # timesfm25 / tirex, univariate 5 s returns only
        assert inp == "ret5c128", (model, inp)
        pipe = e03._runner(model, "ret5")
    if agg:
        assert chronos3, "aggregation is a Chronos-3 feature"
    for split, days in e03.SPLITS.items():
        if (CACHE / f"{key}_{split}.npz").exists():
            continue
        qs, tss, n, t0 = [], [], 0, time.perf_counter()
        for day in days:
            ts = e03.origins(day)["ts"].to_numpy()
            ret, past, fut, _ = contexts(day, ts, inp)
            if model in ("chronos2",) or chronos3:
                q = predict(pipe, ret, past, fut, h, agg, chronos3=chronos3)
            else:
                q = pipe.predict(ret, h)
            qs.append(1e4 * np.expm1(q / 1e4)), tss.append(ts)
            n += len(ts)
        _save(key, split, np.concatenate(qs), np.concatenate(tss), (time.perf_counter() - t0) / n)
        print(f"{key} {split} {n} origins {time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- fine-tuning (Chronos-2)
def train_series(days: list[date], cov: str, phases: list[int]) -> list[dict]:
    """One long 5 s return series per (day, phase) with past covariates at each return's end."""
    names, placebo = cov_names(cov), cov.endswith("-p")
    out = []
    for d in days:
        g = _grid(d)
        mid = g["mid"].to_numpy().astype(np.float64)
        cv = cov_values(d, names, placebo)
        for p in phases:
            idx = np.arange(p, len(mid), 50)
            item = {"target": (1e4 * np.diff(np.log(mid[idx]))).astype(np.float32),
                    "past_covariates": {n: v[idx[1:]].astype(np.float32) for n, v in cv.items()}}
            out.append(item)
    return out


def finetune(cov: str, mode: str, seed: int, steps: int = 2000) -> None:
    from chronos import Chronos2Pipeline
    from valleycast.tsfm import _device

    key = f"ft-{mode}-s{seed}_{cov}"
    if all((CACHE / f"{key}_{s}.npz").exists() for s in e03.SPLITS):
        return
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=_device())
    tr, va = train_series(FIT_DAYS, cov, PHASES), train_series(VAL_DAYS, cov, [0])
    t0 = time.perf_counter()
    kw = dict(finetune_mode=mode, context_length=128, learning_rate=1e-5 if mode == "lora" else 1e-6,
              num_steps=steps, batch_size=256, output_dir=str(MODELS / key), seed=seed, report_to=[])
    if mode == "lora":
        import peft  # noqa: F401  - chronos silently falls back to full fine-tuning without peft
    ft = pipe.fit(tr, prediction_length=1, validation_inputs=va, **kw)
    print(f"{key}: fine-tuned in {time.perf_counter() - t0:.0f}s", flush=True)
    for split, days in e03.SPLITS.items():
        qs, tss, n, t1 = [], [], 0, time.perf_counter()
        for day in days:
            ts = e03.origins(day)["ts"].to_numpy()
            inp = "cov-b2n" if "b2n" in cov else "cov-b1"
            ret, covs, _ = e03.contexts(day, ts, inp)   # identical inputs to the zero-shot E03 cov arms
            if cov.endswith("-p"):  # same 128-step end-aligned grid, depth columns from the previous day
                g_idx = ((ts - e03.day_start_ms(day)) // e03.STEP_MS)[:, None] - 50 * np.arange(128, -1, -1)[None, :]
                cv = cov_values(day, COV_B1 + COV_DEPTH, placebo=True)
                covs = {k: v[g_idx[:, 1:]] for k, v in cv.items()}
            q = predict(ft, ret, covs, None, 1, None)
            qs.append(1e4 * np.expm1(q / 1e4)), tss.append(ts)
            n += len(ts)
        _save(key, split, np.concatenate(qs), np.concatenate(tss), (time.perf_counter() - t1) / n)
        print(f"{key} {split} done", flush=True)


# ---------------------------------------------------------------- scoring
def snap(q: np.ndarray, sig: np.ndarray, c: float) -> np.ndarray:
    return np.where(np.abs(q) < c * sig[:, None], 0.0, q)


def score() -> None:
    import e08_decomposition as e08  # imports LightGBM: kept out of the GPU paths (libomp clash with TimesFM on macOS)
    from valleycast.features import load_quantile_models, predict_bp

    frames = {s: add_sigma(pl.concat([e03.origins(d) for d in days])) for s, days in e03.SPLITS.items()}
    tr = add_sigma(pl.concat([pl.read_parquet(e03.E04 / "train" / f"{d.isoformat()}.parquet") for d in splits.TRAIN_R]))
    zq = np.quantile(tr.filter("valid")["z"].to_numpy(), QUANTILES)
    P = {"B0v": {s: f["sigma"].to_numpy()[:, None] * zq for s, f in frames.items()}}
    for name in ("B1", "B2n"):
        bs = load_quantile_models(DATA / "models" / "e04_r" / name)
        P[name] = {s: predict_bp(bs, f) for s, f in frames.items()}

    def load(cache: Path, key: str) -> dict | None:
        z = {s: cache / f"{key}_{s}.npz" for s in e03.SPLITS}
        if not all(p.exists() for p in z.values()):
            return None
        out = {}
        for s, p in z.items():
            a = np.load(p)
            assert np.array_equal(a["ts"], frames[s]["ts"].to_numpy()), (key, s)
            out[s] = np.sort(a["q"], axis=1)
        return out

    for p in sorted(e03.CACHE.glob("*_test.npz")):
        k = p.stem.removesuffix("_test")
        if (v := load(e03.CACHE, k)) is not None:
            P[k] = v
    ft: dict[str, list] = {}
    for p in sorted(CACHE.glob("*_test.npz")):
        k = p.stem.removesuffix("_test")
        if (v := load(CACHE, k)) is None:
            continue
        if k.startswith("ft-"):  # seed ensemble: ft-<mode>-s<seed>_<cov> -> ft-<mode>_<cov>
            mode_seed, cov = k.split("_", 1)
            ft.setdefault(f"{mode_seed.rsplit('-s', 1)[0]}_{cov}", []).append(v)
        else:
            P[f"e16:{k}"] = v
    for k, vs in ft.items():
        P[k] = {s: np.mean([v[s] for v in vs], 0) for s in e03.SPLITS}

    y = {s: f["y"].to_numpy() for s, f in frames.items()}
    sig = {s: f["sigma"].to_numpy() for s, f in frames.items()}
    days = {s: f["day"].to_numpy() for s, f in frames.items()}
    order = [d.isoformat() for d in e03.SPLITS["test"]]
    L, Lsnap, cbest = {}, {}, {}
    for k, p in P.items():
        L[k] = e08.per_day_loss(y["test"], p["test"], days["test"], order)
        cal_loss = [e08.pinball(y["cal"], np.sort(snap(p["cal"], sig["cal"], c), 1)).mean() for c in C_GRID]
        cbest[k] = C_GRID[int(np.argmin(cal_loss))]
        Lsnap[k] = e08.per_day_loss(y["test"], np.sort(snap(p["test"], sig["test"], cbest[k]), 1), days["test"], order)

    def boot(a, b, LL=L):
        r = e08.day_boot(LL[a], LL[b])
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(order), (4000, len(order)))
        r["p_one_sided"] = float(np.mean(1 - LL[a][idx].mean(1) / LL[b][idx].mean(1) <= 0))
        r["pass"] = e08.ok(r)
        return r

    reg = {"G2 ft-lora cov-b2n vs zero-shot chronos2 cov-b2n": ("ft-lora_cov-b2n", "chronos2_cov-b2n"),
           "G3 ft-lora cov-b2n vs ft-lora cov-b2n-p": ("ft-lora_cov-b2n", "ft-lora_cov-b2n-p"),
           "G4 chronos3_base ret1 vs ret5c128": ("e16:chronos3_base_ret1", "e16:chronos3_base_ret5c128"),
           "G5 chronos3_base fcov-b2n vs cov-b2n": ("e16:chronos3_base_fcov-b2n", "chronos3_base_cov-b2n"),
           "G6 ft-lora cov-b2n vs B1": ("ft-lora_cov-b2n", "B1")}
    tests = {n: boot(a, b) for n, (a, b) in reg.items() if a in L and b in L}
    m = len(reg)
    for r_, n in enumerate(sorted(tests, key=lambda n: tests[n]["p_one_sided"])):
        prev_ok = all(tests[x]["holm_reject"] for x in sorted(tests, key=lambda n: tests[n]["p_one_sided"])[:r_])
        tests[n]["holm_reject"] = bool(prev_ok and tests[n]["p_one_sided"] <= 0.05 / (m - r_))
    desc = {}
    for a, b in [("e16:chronos3_base_ret5c128", "chronos3_base_ret5"), ("chronos3_base_cov-b2n", "e16:chronos3_base_ret5c128"),
                 ("chronos3_small_cov-b2n", "e16:chronos3_small_ret5c128"), ("chronos2_cov-b2n", "e16:chronos2_ret5c128"),
                 ("e16:chronos2_fcov-b2n", "chronos2_cov-b2n"), ("e16:chronos3_base_cov1-b2n", "e16:chronos3_base_ret1"),
                 ("e16:chronos3_base_cov1-b2n", "chronos3_base_cov-b2n"), ("ft-full_cov-b2n", "ft-lora_cov-b2n"),
                 ("ft-lora_cov-b1", "chronos2_cov-b1"), ("ft-lora_cov-b2n", "ft-lora_cov-b1"), ("ft-lora_cov-b2n", "B2n")]:
        if a in L and b in L:
            desc[f"{a} vs {b}"] = boot(a, b)
    g1 = {k: {"c": cbest[k], "vs_B0v_snapped": boot(k, "B0v", Lsnap), "vs_B1_snapped": boot(k, "B1", Lsnap)}
          for k in P if k not in ("B0v", "B1")}
    res = {"meta": {"experiment": "e16_tsfm_adapt", "prereg": "docs/prereg/2026-12-13-tsfm-adapt.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                    "origins": {s: f.height for s, f in frames.items()}, "c_grid": C_GRID},
           "pinball_raw_day_weighted": {k: float(v.mean()) for k, v in L.items()},
           "pinball_snap_day_weighted": {k: float(v.mean()) for k, v in Lsnap.items()},
           "raw_vs_B0v": {k: boot(k, "B0v") for k in P if k != "B0v"},
           "raw_vs_B1": {k: boot(k, "B1") for k in P if k != "B1"},
           "registered": tests, "descriptive": desc, "G1_snapped": g1}
    OUT.mkdir(exist_ok=True)
    (OUT / "e16_tsfm_adapt.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda r: f"{100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}"  # noqa: E731
    for k in sorted(L, key=lambda k: L[k].mean()):
        print(f"{k:34s} raw {L[k].mean():.5f} snap(c={cbest[k]}) {Lsnap[k].mean():.5f}"
              + ("" if k == "B0v" else f"  vsB0v {f(res['raw_vs_B0v'][k])}"))
    for n, r in tests.items():
        print(n, f(r), "pass", r["pass"], "holm", r["holm_reject"])
    for n, r in desc.items():
        print(n, f(r))
    print("G1 snapped, beat snapped B0v:", [k for k, v in g1.items() if v["vs_B0v_snapped"]["pass"]])
    print("G1 snapped, beat snapped B1:", [k for k, v in g1.items() if v["vs_B1_snapped"]["pass"]])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--runs", nargs="+", required=True)
    t = sub.add_parser("finetune")
    t.add_argument("--cov", required=True, choices=["cov-b1", "cov-b2n", "cov-b2n-p"])
    t.add_argument("--mode", default="lora", choices=["lora", "full"])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=2000)
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "forecast":
        for r in a.runs:
            forecast(*r.split(":"))
    elif a.cmd == "finetune":
        finetune(a.cov, a.mode, a.seed, a.steps)
    else:
        score()


if __name__ == "__main__":
    main()
