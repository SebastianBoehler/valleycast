"""E15: simple published baselines on the E14/E08 rows (descriptive anchors requested by the
2026-12-13 audit). Same rows, days and target as E08/E14; deciles in bp; raw pinball, day bootstrap.

  RW-Gauss   zero-shot random walk: sigma * Phi^-1(tau) (no training at all)
  B0v        sigma * train quantiles of z (the project's random-walk baseline)
  HAR-RW     random walk scaled by a HAR-style volatility forecast: s = OLS of |y| on
             [1, rv_30s, rv_300s, |ret_5s|, |ret_1s|] on the fitting days; deciles = s * train
             quantiles of y / s
  MP-RW      B0v shifted by the Stoikov micro-price offset at t: (spread / 2) * l1_imb, in bp
  LinQR      linear quantile regression of z on standardised top-of-book microstructure
             features (Cont-Kukanov-Stoikov OFI at 1/5/30 s, L1 imbalance, micro-price offset,
             signed trade volume, short returns, spread), one linear model per decile
  LinQR-B1   linear quantile regression on all 32 B1 features (the learner is the only change
             from GBDT B1)

Everything is fitted on the first 23 train days (the E08 fit days); nothing uses calibration or
test outcomes. Features are as of t (E04 features, ts <= t).

    uv run python experiments/e15_simple_baselines.py --split r|main
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import norm

import e08_decomposition as e08
import e14_seq as e14
from valleycast.metrics import QUANTILES

DATA = Path("data")
OUT = Path("results")
TICK = 0.1
LINQR = ["ofi0_1s", "ofi0_5s", "ofi0_30s", "l1_imb", "mp_bp", "tsv_1s", "tsv_5s", "ret_1s", "ret_5s",
         "spread_ticks"]


def with_mid(R: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Join mid at t from the E04 feature files (train kind for train rows, score kind otherwise)."""
    out = {}
    for k, df in R.items():
        kind = "train" if k == "train" else "score"
        days = sorted(df["day"].unique().to_list())
        mids = pl.concat([pl.read_parquet(DATA / "features" / "e04" / kind / f"{d}.parquet", columns=["ts", "mid"])
                          for d in days])
        j = df.join(mids, on="ts", how="left")
        assert j["mid"].null_count() == 0 and j.height == df.height
        out[k] = j.with_columns(mp_bp=1e4 * (pl.col("spread_ticks") * TICK / 2) * pl.col("l1_imb") / pl.col("mid"))
    return out


def fit_linqr(X: np.ndarray, z: np.ndarray, Xv: np.ndarray, zv: np.ndarray, steps: int = 3000) -> torch.nn.Linear:
    """Nine linear quantile regressions, full-batch Adam on pinball, early stop on validation days."""
    torch.manual_seed(0)
    X, z, Xv, zv = (torch.tensor(a, dtype=torch.float32) for a in (X, z, Xv, zv))
    lin = torch.nn.Linear(X.shape[1], 9)
    tau = torch.tensor(QUANTILES, dtype=torch.float32)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.copy_(torch.quantile(z[::7], tau))
    opt = torch.optim.Adam(lin.parameters(), lr=0.01)
    loss = lambda q, t: (torch.maximum(tau * (t[:, None] - q), (tau - 1) * (t[:, None] - q))).mean()  # noqa: E731
    best, state = float("inf"), None
    for s in range(steps):
        opt.zero_grad()
        loss(lin(X), z).backward()
        opt.step()
        if s % 100 == 99:
            with torch.no_grad():
                v = loss(lin(Xv), zv).item()
            if v < best - 1e-7:
                best, state = v, {k: t.clone() for k, t in lin.state_dict().items()}
    lin.load_state_dict(state)
    return lin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["r", "main"], default="r")
    a = ap.parse_args()
    e14.configure(a.split)
    R = with_mid(e14.rows())
    meta = json.loads((e14.CACHE / "rows_meta.json").read_text())
    tr = R["train"]
    fit = tr.filter(pl.col("day").is_in(e14.FIT_DAYS))
    val = tr.filter(pl.col("day").is_in(e14.VAL_DAYS))
    te = R["test"]
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    tau = np.array(QUANTILES)
    zq = np.quantile(tr["z"].to_numpy(), tau)  # B0v as in E14 (all train days)
    Q: dict[str, np.ndarray] = {"RW-Gauss": sig[:, None] * norm.ppf(tau)[None, :], "B0v": sig[:, None] * zq}

    # HAR-style scale
    har = ["rv_30s", "rv_300s", "ret_5s", "ret_1s"]
    H = lambda df: np.column_stack([np.ones(df.height), *[np.abs(np.nan_to_num(df[c].to_numpy())) for c in har]])  # noqa: E731
    beta, *_ = np.linalg.lstsq(H(fit), np.abs(fit["y"].to_numpy()), rcond=None)
    s_fit = np.clip(H(fit) @ beta, 0.05, None)
    hq = np.quantile(fit["y"].to_numpy() / s_fit, tau)
    Q["HAR-RW"] = np.clip(H(te) @ beta, 0.05, None)[:, None] * hq

    Q["MP-RW"] = Q["B0v"] + te["mp_bp"].to_numpy()[:, None]

    for name, cols in (("LinQR", LINQR), ("LinQR-B1", list(meta["B1"]))):
        Xf = fit.select(cols).to_numpy().astype(np.float64)
        lo, hi = np.nanpercentile(Xf, 0.5, 0), np.nanpercentile(Xf, 99.5, 0)
        mu, sd = np.nanmean(np.clip(Xf, lo, hi), 0), np.nanstd(np.clip(Xf, lo, hi), 0) + 1e-9
        prep = lambda df: np.nan_to_num((np.clip(df.select(cols).to_numpy().astype(np.float64), lo, hi) - mu) / sd)  # noqa: E731
        lin = fit_linqr(prep(fit), np.clip(fit["z"].to_numpy(), -50, 50), prep(val), np.clip(val["z"].to_numpy(), -50, 50))
        with torch.no_grad():
            Q[name] = np.sort(lin(torch.tensor(prep(te), dtype=torch.float32)).numpy(), 1) * sig[:, None]

    if a.split == "r":
        gb = {m: [f"data/forecasts/e08/{m}_s{s}.npz" for s in range(10)] for m in ("B1", "B2n")}
    else:
        gb = {m: sorted(str(p) for p in e14.CACHE.glob(f"gbdt_{m}_s*.npz")) for m in ("B1", "B2n")}
    for m, fs in gb.items():
        if fs:
            Q[f"gbdt_{m}"] = np.mean([np.sort(np.load(f)["test"], 1) for f in fs], 0) * sig[:, None]

    L = {k: e08.per_day_loss(y, q, days, order) for k, q in Q.items()}
    pairs = [(k, "B0v") for k in Q if k != "B0v"] + [(k, "gbdt_B1") for k in Q if k not in ("gbdt_B1",)]
    res = {"meta": {"experiment": "e15_simple_baselines", "split": a.split, "descriptive": True,
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "rows_test": int(len(y)),
                    "days": order, "har_beta": beta.round(6).tolist(), "linqr_features": LINQR},
           "pinball_day_weighted": {k: float(v.mean()) for k, v in L.items()},
           "cov80": {k: float(np.mean((y >= q[:, 0]) & (y <= q[:, -1]))) for k, q in Q.items()},
           "width80": {k: float(np.mean(q[:, -1] - q[:, 0])) for k, q in Q.items()},
           "pairs": {f"{x} vs {b}": e08.day_boot(L[x], L[b]) for x, b in pairs if x in L and b in L}}
    OUT.mkdir(exist_ok=True)
    (OUT / f"e15_simple_baselines_{a.split}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, v in sorted(res["pinball_day_weighted"].items(), key=lambda kv: kv[1]):
        print(f"{k:10s} pinball {v:.5f} cov80 {res['cov80'][k]:.3f} width80 {res['width80'][k]:.3f}")
    for k, r in res["pairs"].items():
        print(f"{k}: {100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}")


if __name__ == "__main__":
    main()
