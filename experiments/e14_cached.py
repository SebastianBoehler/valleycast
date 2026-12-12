"""E14 tier 0 (exploratory, split R): diagnostics on E08's cached 10-seed forecasts. No refits.

1. Scalar-scale decomposition (GPT 1A): how much skill survives when B1/B2n keep only
   (a) one predicted width on a fixed symmetric shape, (b) symmetric per-decile half-widths,
   (c) their own shape minus the median (E08's "B1-scale"), (d) everything.
2. Calibration at the zero atom (GPT 2B): P(Y < q) and P(Y <= q) per decile.
3. Online pinball recalibration (Opus E1): q_tau + sigma * b_tau, with b_tau updated by
   eta * (tau - 1{y <= q}) once a label has resolved (t_label + 5 s <= now). Eta is chosen on the
   calibration days. The same updater is applied to B0v.

    uv run python experiments/e14_cached.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

import e08_decomposition as e08
from valleycast import splits
from valleycast.features import add_sigma
from valleycast.metrics import QUANTILES, pinball

CACHE = Path("data/forecasts/e08")
OUT = Path("results")
ETAS = [0.0, 0.0003, 0.001, 0.003, 0.01, 0.03]
MODELS = ("B1", "B2n", "B2n-p")


def ens(name: str, part: str) -> np.ndarray:
    return np.mean([np.sort(np.load(CACHE / f"{name}_s{s}.npz")[part], axis=1) for s in e08.SEEDS], axis=0)


def sym(q: np.ndarray) -> np.ndarray:
    """Symmetric half-widths around 0: q'_tau = (q_tau - q_{1-tau}) / 2, median 0."""
    h = (q - q[:, ::-1]) / 2
    h[:, 4] = 0.0
    return h


def online(q: np.ndarray, y: np.ndarray, sig: np.ndarray, ts: np.ndarray, eta: float) -> np.ndarray:
    """Causal additive recalibration in sigma units; a label is used once ts_j + 5 s <= ts_i."""
    b = np.zeros(9)
    out = np.empty_like(q)
    j = 0
    for i in range(len(y)):
        while j < i and ts[j] + 5_000 <= ts[i]:
            b += eta * (QUANTILES - (y[j] <= out[j]))  # against the forecast issued at t_j
            j += 1
        out[i] = q[i] + sig[i] * b
    return np.sort(out, axis=1)


def main() -> None:
    prep = lambda df: add_sigma(e08.with_early_mid(df)).filter(pl.col("valid") & pl.col("y_early").is_not_null())  # noqa: E731
    fr = {"cal": prep(e08.load("score", splits.CALIB_R)), "test": prep(e08.load("score", splits.TEST_R))}
    zq = np.quantile(prep(e08.load("train", splits.TRAIN_R))["z"].to_numpy(), QUANTILES)
    zs = (zq - zq[::-1]) / 2
    y = {k: v["y"].to_numpy() for k, v in fr.items()}
    sig = {k: v["sigma"].to_numpy() for k, v in fr.items()}
    ts = {k: v["ts"].to_numpy() for k, v in fr.items()}
    days = fr["test"]["day"].to_numpy()
    order = sorted(set(days.tolist()))
    q = {m: {k: ens(m, k) * sig[k][:, None] for k in fr} for m in MODELS}
    q["B0v"] = {k: sig[k][:, None] * zq for k in fr}
    yt = y["test"]
    L = lambda v: e08.per_day_loss(yt, v, days, order)  # noqa: E731
    res = {"meta": {"experiment": "e14_cached", "exploratory": True, "split": "R", "source": "E08 10-seed ensembles",
                    "rows": {k: v.height for k, v in fr.items()}}}

    # 1. decomposition
    dec = {"B0v": L(q["B0v"]["test"]), "B0v-sym": L(sig["test"][:, None] * zs)}
    for m in ("B1", "B2n"):
        v = q[m]["test"]
        w = (v[:, 8] - v[:, 0]) / (zs[8] - zs[0])
        dec[f"{m}:scalar-width"] = L(w[:, None] * zs)
        dec[f"{m}:sym-halfwidths"] = L(sym(v))
        dec[f"{m}:shape-minus-median"] = L(v - v[:, 4:5])
        dec[f"{m}:full"] = L(v)
    r1 = {k: e08.day_boot(v, dec["B0v"]) for k, v in dec.items() if k != "B0v"}
    for m in ("B1", "B2n"):
        full = r1[f"{m}:full"]["skill"]
        r1[f"{m}:shares_of_full_skill"] = {p: r1[f"{m}:{p}"]["skill"] / full for p in ("scalar-width", "sym-halfwidths", "shape-minus-median")}
    r1["depth_gain_by_layer"] = {p: e08.day_boot(dec[f"B2n:{p}"], dec[f"B1:{p}"])
                                 for p in ("scalar-width", "sym-halfwidths", "shape-minus-median", "full")}
    res["decomposition"] = r1

    # 2. zero atom
    atom = {}
    for m in ("B0v", "B1", "B2n"):
        v = q[m]["test"]
        atom[m] = {"P(Y<q)": np.mean(yt[:, None] < v, axis=0).round(4).tolist(),
                   "P(Y<=q)": np.mean(yt[:, None] <= v, axis=0).round(4).tolist(),
                   "share_|q|<0.01bp": np.mean(np.abs(v) < 0.01, axis=0).round(4).tolist()}
    atom["share_y_zero"] = float(np.mean(yt == 0))
    res["zero_atom"] = atom

    # 3. online recalibration (eta picked on calibration days, then run cal -> test continuously)
    yc = np.concatenate([y["cal"], yt])
    sc = np.concatenate([sig["cal"], sig["test"]])
    tc = np.concatenate([ts["cal"], ts["test"]])
    nc = len(y["cal"])
    rec, Lrec = {}, {}
    for m in ("B0v", "B1", "B2n", "B2n-p"):
        qc = np.concatenate([q[m]["cal"], q[m]["test"]])
        cal_loss = {}
        for eta in ETAS:
            o = online(qc[:nc], y["cal"], sig["cal"], ts["cal"], eta)
            cal_loss[eta] = float(pinball(y["cal"], o).mean())
        best = min(cal_loss, key=cal_loss.get)
        o = online(qc, yc, sc, tc, best)[nc:]
        Lrec[m] = L(o)
        lo, hi = o[:, 0], o[:, -1]
        rec[m] = {"cal_pinball_by_eta": cal_loss, "eta": best, "test_pinball": float(pinball(yt, o).mean()),
                  "test_pinball_raw": float(pinball(yt, q[m]["test"]).mean()),
                  "cov80": float(np.mean((yt >= lo) & (yt <= hi))), "width80": float(np.mean(hi - lo)),
                  "recal_vs_raw": e08.day_boot(Lrec[m], L(q[m]["test"]))}
    rec["B1rec vs B0vrec"] = e08.day_boot(Lrec["B1"], Lrec["B0v"])
    rec["B2nrec vs B1rec"] = e08.day_boot(Lrec["B2n"], Lrec["B1"])
    rec["B2nrec vs B2n-prec"] = e08.day_boot(Lrec["B2n"], Lrec["B2n-p"])
    res["online_recalibration"] = rec

    (OUT / "e14_cached.json").write_text(json.dumps(res, indent=1) + "\n")
    show = lambda r: f"{100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}"  # noqa: E731
    for k, v in r1.items():
        if k.endswith("shares_of_full_skill"):
            print(k, {a: round(b, 3) for a, b in v.items()})
        elif k == "depth_gain_by_layer":
            for a, b in v.items():
                print("depth gain at layer", a, show(b))
        else:
            print(f"{k} vs B0v: {show(v)}")
    print("atom", json.dumps(atom))
    for m in ("B0v", "B1", "B2n", "B2n-p"):
        r = rec[m]
        print(m, "eta", r["eta"], f"raw {r['test_pinball_raw']:.5f} -> rec {r['test_pinball']:.5f}", show(r["recal_vs_raw"]),
              f"cov {r['cov80']:.3f} w {r['width80']:.3f}")
    for k in ("B1rec vs B0vrec", "B2nrec vs B1rec", "B2nrec vs B2n-prec"):
        print(k, show(rec[k]))


if __name__ == "__main__":
    main()
