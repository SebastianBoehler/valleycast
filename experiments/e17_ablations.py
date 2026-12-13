"""E17: ablations of the GBDT's own settings and of the forecast horizon (docs/prereg/2026-12-13-ablations.md).
Split R, the E08/E14 rows; LightGBM settings otherwise as E08; seeds 0-2; forecasts averaged over seeds.

    uv run python experiments/e17_ablations.py labels            # local: horizon labels from raw books
    uv run python experiments/e17_ablations.py gbdt --part hp|h   # cluster CPU: fits, cached per (arm, seed)
    uv run python experiments/e17_ablations.py score             # local

Horizon labels: y_H = bp change of the mid from t to t + H (as-of backward, ts <= t + H), defined
only when an update at or after t + H exists in the same day file, and only on rows with no reset,
update-id gap or > 1 s stall in (t, t + H] ("clean"). sigma_H = sigma * sqrt(H / 5).
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

import e08_decomposition as e08
import e14_seq as e14
from valleycast.dataset import book_path
from valleycast.features import STALL_MS
from valleycast.gbdt import fit_quantiles, predict
from valleycast.metrics import QUANTILES

DATA = Path("data")
CACHE = DATA / "forecasts" / "e17"
OUT = Path("results")
SEEDS = [0, 1, 2]
HP = {"leaves15": {"num_leaves": 15}, "leaves255": {"num_leaves": 255, "min_data_in_leaf": 200},
      "lr003": {"learning_rate": 0.03}, "mdl100": {"min_data_in_leaf": 100}, "mdl5000": {"min_data_in_leaf": 5000},
      "nobag": {"feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0}}
HORIZONS = [1, 2, 10, 30]
HYB = ["T1", "T20", "T300", "d32", "d128", "notr"]  # E17 C settings (arms defined in e14_seq.py)


def labels() -> None:
    """Horizon labels for every E14 row (train, cal, test)."""
    R = e14.rows()
    out = []
    for part, df in R.items():
        for (d,), g in df.select("ts", "day").group_by("day", maintain_order=True):
            b = pl.read_parquet(book_path(DATA, "BTCUSDT", date.fromisoformat(d)), columns=["ts", "mid", "flags"])
            b = b.sort("ts")
            ts_b = b["ts"].to_numpy()
            gap = np.diff(ts_b, prepend=ts_b[0])
            bad = ((b["flags"].to_numpy() & 3) > 0) | (gap > STALL_MS)
            cb = pl.DataFrame({"q": ts_b, "c": np.cumsum(bad), "m": b["mid"].to_numpy()}).unique("q", keep="last").sort("q")
            g = g.sort("ts")
            now = g.select(q=pl.col("ts")).join_asof(cb, on="q", strategy="backward")
            cols = {"ts": g["ts"]}
            for H in HORIZONS:
                fut = g.select(q=pl.col("ts") + 1000 * H).join_asof(cb, on="q", strategy="backward")
                resolved = (g["ts"] + 1000 * H <= int(ts_b[-1])).to_numpy()
                # a stall longer than 1 s that is still running at t + H shows up as a gap at the next update
                nxt = np.searchsorted(ts_b, g["ts"].to_numpy() + 1000 * H, side="left")
                tail_ok = (nxt < len(ts_b)) & ((ts_b[np.minimum(nxt, len(ts_b) - 1)] - (g["ts"].to_numpy() + 1000 * H)) <= STALL_MS)
                clean = (fut["c"].to_numpy() - now["c"].to_numpy() == 0) & resolved & tail_ok
                y = 1e4 * (fut["m"].to_numpy() - now["m"].to_numpy()) / now["m"].to_numpy()
                cols[f"y_{H}s"] = np.where(clean, y, np.nan)
            out.append(pl.DataFrame(cols))
    lab = pl.concat(out)
    CACHE.mkdir(parents=True, exist_ok=True)
    lab.write_parquet(CACHE / "labels.parquet")
    print({f"y_{H}s": float(lab[f"y_{H}s"].is_not_nan().mean()) for H in HORIZONS})


def _rows(H: int | None = None) -> dict[str, pl.DataFrame]:
    R = e14.rows()
    if H is None:
        return R
    lab = pl.read_parquet(CACHE / "labels.parquet").select("ts", f"y_{H}s")
    out = {}
    for k, df in R.items():
        j = df.join(lab, on="ts", how="left").filter(pl.col(f"y_{H}s").is_not_nan() & pl.col(f"y_{H}s").is_not_null())
        out[k] = j.with_columns(y=pl.col(f"y_{H}s"), sigma=pl.col("sigma") * np.sqrt(H / 5)).with_columns(
            z=pl.col("y") / pl.col("sigma"))
    return out


def _fit(name: str, seed: int, R: dict, cols: list[str], params: dict | None, plac: list[str] | None = None) -> None:
    path = CACHE / f"{name}_s{seed}.npz"
    if path.exists():
        return
    use = (lambda df: df.drop(plac).rename({f"p_{c}": c for c in plac})) if plac else (lambda df: df)  # noqa: E731
    tr = use(R["train"])
    bs = fit_quantiles(tr.filter(pl.col("day").is_in(e14.FIT_DAYS)), tr.filter(pl.col("day").is_in(e14.VAL_DAYS)),
                       cols, "z", QUANTILES, seed=seed, params=params)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: predict(bs, use(R[k]), cols) for k in ("cal", "test")}, ts=R["test"]["ts"].to_numpy(),
             iters=np.array([b.best_iteration for b in bs]))
    print(f"{name} s{seed} iters {[b.best_iteration for b in bs]}", flush=True)


def gbdt(part: str) -> None:
    meta = json.loads((e14.CACHE / "rows_meta.json").read_text())
    if part == "hp":
        R = _rows()
        for s in SEEDS:
            for cfg, params in HP.items():
                for m in ("B1", "B2n"):
                    _fit(f"{cfg}_{m}", s, R, list(meta[m]), params)
    else:
        for H in HORIZONS:
            R = _rows(H)
            for s in SEEDS:
                for m in ("B1", "B2n", "B2n-p"):
                    cols = list(meta["B1" if m == "B1" else "B2n"])
                    _fit(f"h{H}_{m}", s, R, cols, None, plac=meta["depth"] if m == "B2n-p" else None)


def score() -> None:
    res = {"meta": {"experiment": "e17_ablations", "prereg": "docs/prereg/2026-12-13-ablations.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "hp": HP, "horizons": HORIZONS},
           "hp": {}, "horizon": {}}

    def ens(name: str, n_rows: int) -> np.ndarray | None:
        fs = [CACHE / f"{name}_s{s}.npz" for s in SEEDS]
        if not all(f.exists() for f in fs):
            return None
        q = np.mean([np.sort(np.load(f)["test"], 1) for f in fs], 0)
        assert len(q) == n_rows
        return q

    R = _rows()
    te = R["test"]
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    base = {m: np.mean([np.sort(np.load(f"data/forecasts/e08/{m}_s{s}.npz")["test"], 1) for s in SEEDS], 0)
            for m in ("B1", "B2n")}
    Lb = {m: e08.per_day_loss(y, q * sig[:, None], days, order) for m, q in base.items()}
    res["hp"]["default"] = {"B2n vs B1": e08.day_boot(Lb["B2n"], Lb["B1"])}
    reg: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}  # registered R1-R3: (L_a, L_b, result)
    for cfg in HP:
        q1, q2 = ens(f"{cfg}_B1", len(y)), ens(f"{cfg}_B2n", len(y))
        if q1 is None or q2 is None:
            continue
        L1, L2 = (e08.per_day_loss(y, q * sig[:, None], days, order) for q in (q1, q2))
        res["hp"][cfg] = {"B2n vs B1": e08.day_boot(L2, L1), "B1 vs default B1": e08.day_boot(L1, Lb["B1"]),
                          "B2n vs default B2n": e08.day_boot(L2, Lb["B2n"])}
        reg[f"R1 {cfg}"] = (L2, L1, res["hp"][cfg]["B2n vs B1"])
    for H in HORIZONS:
        RH = _rows(H)
        t = RH["test"]
        yH, sH, dH = t["y"].to_numpy(), t["sigma"].to_numpy(), t["day"].to_numpy()
        oH = sorted(set(dH.tolist()))
        qs = {m: ens(f"h{H}_{m}", len(yH)) for m in ("B1", "B2n", "B2n-p")}
        if any(v is None for v in qs.values()):
            continue
        zq = np.quantile(RH["train"]["z"].to_numpy(), QUANTILES)
        L = {m: e08.per_day_loss(yH, q * sH[:, None], dH, oH) for m, q in qs.items()}
        L["B0v"] = e08.per_day_loss(yH, sH[:, None] * zq, dH, oH)
        res["horizon"][f"{H}s"] = {"rows_test": int(len(yH)), "zero_share": float(np.mean(yH == 0)),
                                   **{f"{a} vs {b}": e08.day_boot(L[a], L[b]) for a, b in
                                      (("B1", "B0v"), ("B2n", "B1"), ("B2n", "B2n-p"), ("B2n-p", "B1"))}}
        reg[f"R2 {H}s"] = (L["B2n"], L["B2n-p"], res["horizon"][f"{H}s"]["B2n vs B2n-p"])
    # C. hybrid settings (forecasts from experiments/e14_seq.py, 3 seeds each, same E08 rows)
    res["hybrid"] = {}
    hc = Path("data/forecasts/e14")
    hy = lambda a: (np.mean([np.sort(np.load(hc / f"{a}_s{s}.npz")["test"], 1) for s in SEEDS], 0)  # noqa: E731
                    if all((hc / f"{a}_s{s}.npz").exists() for s in SEEDS) else None)
    Lh = {}
    for a in ["hyb_full", "hyb_L1", "mlp_B1"] + [f"hyb_{k}_{c}" for c in HYB for k in ("full", "L1")]:
        if (q := hy(a)) is not None:
            assert len(q) == len(y)
            Lh[a] = e08.per_day_loss(y, q * sig[:, None], days, order)
    for c in ["default", *HYB]:
        f_, l_ = ("hyb_full", "hyb_L1") if c == "default" else (f"hyb_full_{c}", f"hyb_L1_{c}")
        if f_ in Lh and l_ in Lh:
            res["hybrid"][c] = {"full vs L1": e08.day_boot(Lh[f_], Lh[l_])}
            if c != "default":
                res["hybrid"][c] |= {"full vs default full": e08.day_boot(Lh[f_], Lh["hyb_full"]),
                                     "L1 vs default L1": e08.day_boot(Lh[l_], Lh["hyb_L1"]),
                                     "L1 vs mlp_B1": e08.day_boot(Lh[l_], Lh["mlp_B1"])}
            if c != "default":
                reg[f"R3 {c}"] = (Lh[f_], Lh[l_], res["hybrid"][c]["full vs L1"])
    # registered family R1-R3: pass rule per test; Holm on one-sided day-bootstrap p-values (seed 0)
    for n, (La, Lb_, r) in reg.items():
        ix = np.random.default_rng(0).integers(0, len(La), (4000, len(La)))
        r["p_one_sided"] = float(np.mean(1 - La[ix].mean(1) / Lb_[ix].mean(1) <= 0))
        r["pass"] = e08.ok(r)
    ranked = sorted(reg, key=lambda n: reg[n][2]["p_one_sided"])
    for i, n in enumerate(ranked):
        reg[n][2]["holm_reject"] = bool(all(reg[x][2]["holm_reject"] for x in ranked[:i])
                                        and reg[n][2]["p_one_sided"] <= 0.05 / (len(ranked) - i))
    res["registered"] = {n: {k: r[k] for k in ("skill", "ci95", "days_better", "days", "p_one_sided", "pass", "holm_reject")}
                         for n, (_, _, r) in reg.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / "e17_ablations.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda r: f"{100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}"  # noqa: E731
    for k, v in res["hp"].items():
        print("hp", k, {a: f(b) for a, b in v.items()})
    for k, v in res["horizon"].items():
        print("H", k, v["rows_test"], f"zeros {v['zero_share']:.3f}", {a: f(b) for a, b in v.items() if isinstance(b, dict)})
    for k, v in res["hybrid"].items():
        print("hyb", k, {a: f(b) for a, b in v.items()})
    for k, r in res["registered"].items():
        print("REG", k, f(r), f"p={r['p_one_sided']:.4f} pass={r['pass']} holm={r['holm_reject']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    g = sub.add_parser("gbdt")
    g.add_argument("--part", choices=["hp", "h"], required=True)
    sub.add_parser("score")
    a = ap.parse_args()
    {"labels": labels, "score": score}.get(a.cmd, lambda: gbdt(a.part))()


if __name__ == "__main__":
    main()
