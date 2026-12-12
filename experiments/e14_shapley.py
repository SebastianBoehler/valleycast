"""Order-robust skill decomposition (answers the 2026-12-13 audit; exploratory, split R, cached E08
10-seed ensembles, no refits).

Each forecast's deciles are factored as q = m + w * s + a:
  m  median (q50);
  w  width: the 10-90 symmetric half-width span relative to B0v's symmetric z-shape;
  s  symmetric shape profile: symmetric half-widths of (q - m), divided by w;
  a  asymmetry: the antisymmetric part of (q - m) ((c + c reversed) / 2, zero at the median).
The base is B0v (m = 0, w = sigma, s = B0v's symmetric z-shape, a = sigma * B0v's asymmetric
z-part). For every subset of {W, S, A, M} a forecast takes the model's component where included
and B0v's otherwise; Shapley values average each component's marginal skill over all 24 orders.
Also reported: the original sequential order (W -> S -> A+M) and its reverse.

    uv run python experiments/e14_shapley.py
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

import e08_decomposition as e08
from e14_cached import ens
from valleycast import splits
from valleycast.features import add_sigma
from valleycast.metrics import QUANTILES

OUT = Path("results")
COMP = ("W", "S", "A", "M")


def factor(q: np.ndarray, zs: np.ndarray) -> dict[str, np.ndarray]:
    m = q[:, 4:5]
    c = q - m
    sym = (c - c[:, ::-1]) / 2
    asym = (c + c[:, ::-1]) / 2
    w = (sym[:, 8] - sym[:, 0]) / (zs[8] - zs[0])
    s = sym / np.where(w == 0, 1, w)[:, None]
    return {"M": m, "W": w[:, None], "S": s, "A": asym}


def build(f: dict, f0: dict, sub: set) -> np.ndarray:
    g = {k: (f[k] if k in sub else f0[k]) for k in COMP}
    return np.sort(g["M"] + g["W"] * g["S"] + g["A"], axis=1)


def main() -> None:
    prep = lambda df: add_sigma(e08.with_early_mid(df)).filter(pl.col("valid") & pl.col("y_early").is_not_null())  # noqa: E731
    te = prep(e08.load("score", splits.TEST_R))
    zq = np.quantile(prep(e08.load("train", splits.TRAIN_R))["z"].to_numpy(), QUANTILES)
    zs = (zq - zq[::-1]) / 2
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    L = lambda v: e08.per_day_loss(y, v, days, order)  # noqa: E731
    q0 = sig[:, None] * zq
    f0 = factor(q0, zs)
    L0 = L(q0)
    res = {"meta": {"experiment": "e14_shapley", "exploratory": True, "split": "R", "rows": int(len(y)),
                    "components": {"W": "width", "S": "symmetric shape", "A": "asymmetry", "M": "median"}}}
    for mname in ("B1", "B2n"):
        f = factor(ens(mname, "test") * sig[:, None], zs)
        skill = {}
        for r in range(5):
            for sub in itertools.combinations(COMP, r):
                skill[frozenset(sub)] = 1 - L(build(f, f0, set(sub))).mean() / L0.mean()
        full = skill[frozenset(COMP)]
        shap = {k: 0.0 for k in COMP}
        for perm in itertools.permutations(COMP):
            cur = frozenset()
            for k in perm:
                shap[k] += (skill[cur | {k}] - skill[cur]) / math.factorial(len(COMP))
                cur = cur | {k}
        seq = lambda ordr: [(k, skill[frozenset(ordr[:i + 1])] - skill[frozenset(ordr[:i])]) for i, k in enumerate(ordr)]  # noqa: E731
        res[mname] = {"full_skill": full, "shapley": shap, "shapley_share": {k: v / full for k, v in shap.items()},
                      "sequential_W_S_A_M": dict(seq(list(COMP))), "sequential_M_A_S_W": dict(seq(list(COMP)[::-1])),
                      "subset_skills": {"".join(sorted(k)) or "none": v for k, v in skill.items()}}
        print(mname, f"full {100 * full:+.3f}%",
              "shapley shares", {k: round(100 * v / full, 1) for k, v in shap.items()},
              "fwd", {k: round(100 * v / full, 1) for k, v in seq(list(COMP))},
              "rev", {k: round(100 * v / full, 1) for k, v in seq(list(COMP)[::-1])})
    sym_share = {m: res[m]["shapley_share"]["W"] + res[m]["shapley_share"]["S"] for m in ("B1", "B2n")}
    res["symmetric_share_shapley"] = sym_share
    OUT.mkdir(exist_ok=True)
    (OUT / "e14_shapley.json").write_text(json.dumps(res, indent=1) + "\n")
    print("symmetric (W+S) share by Shapley:", sym_share)


if __name__ == "__main__":
    main()
