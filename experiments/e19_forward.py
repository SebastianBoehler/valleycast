"""E19: forward test of the raw-book hybrid on days after the registration
(docs/prereg/2026-12-13-forward-hybrid.md).

    uv run python experiments/e14_seq.py --split fwd --arms hyb_full hyb_L1 hyb_plac mlp_B1 --seeds 0 1 2 3 4
    uv run python experiments/e19_forward.py hash     # SHA-256 of the frozen models -> results/e19_models.json
    uv run python experiments/e19_forward.py score    # certify (E12 rule) and score forward days
    uv run python experiments/e19_forward.py score --dry-run 2026-12-09 2026-12-10   # pipeline check on
                                                      # training days; prints only, writes nothing

Days and rows are E12's: the first 28 certified forward days from 2026-12-14, E04-valid scoring
origins (primary) and eligible-at-t rows (secondary). Comparators are E12's frozen GBDT ensembles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

if sys.argv[1:2] != ["gbdt"]:  # macOS: torch's OpenMP must load before LightGBM's (as in e14_seq.py)
    import torch  # noqa: F401

sys.path.insert(0, str(Path(__file__).parent))
import e04_depth_replication as e04  # noqa: E402
import e08_decomposition as e08  # noqa: E402
import e12_forward as e12  # noqa: E402
from e11_depth_anatomy import eligible_at_t  # noqa: E402
from valleycast.features import add_sigma, day_start_ms  # noqa: E402
from valleycast.seqdata import C, STEPS, build_day, grid_path  # noqa: E402

# On macOS, LightGBM predicting in a process that has run torch segfaults (two OpenMP runtimes), so
# the GBDT comparators run in a child process that never imports torch.

DATA = Path("data")
MODELS = DATA / "models" / "e19"
OUT = Path("results")
ARMS = ("hyb_full", "hyb_L1", "hyb_plac", "mlp_B1")
SEEDS = list(range(5))
HYP = (("hyb_full", "gbdt_B2n", "H1"), ("hyb_L1", "mlp_B1", "H2"), ("hyb_full", "hyb_plac", "H3"))
DESC = (("hyb_full", "hyb_L1"), ("hyb_L1", "gbdt_B1"), ("hyb_plac", "hyb_L1"), ("gbdt_B2n", "gbdt_B1"))


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hash_models() -> None:
    import torch
    files = {f"{a}_s{s}.pt": MODELS / f"{a}_s{s}.pt" for a in ARMS for s in SEEDS}
    missing = [k for k, p in files.items() if not p.exists()]
    assert not missing, f"missing models: {missing}"
    man = {"prereg": "docs/prereg/2026-12-13-forward-hybrid.md", "fit_days": "2026-11-13 .. 2026-12-10",
           "files": {k: _sha(p) for k, p in files.items()},
           "val_loss": {k: float(torch.load(p, map_location="cpu", weights_only=False)["val"]) for k, p in files.items()},
           "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    (OUT / "e19_models.json").write_text(json.dumps(man, indent=1) + "\n")
    print(f"{len(files)} model files hashed -> results/e19_models.json")


def _grid(days: list[date]) -> tuple[np.ndarray, list[str]]:
    """Contiguous calendar-day grid; a day whose grid cannot be built is NaN (normalised to 0)."""
    big = np.full((len(days) * STEPS, C), np.nan, dtype=np.float16)
    missing = []
    for i, d in enumerate(days):
        p = grid_path(DATA, "BTCUSDT", d)
        try:
            if not p.exists():
                build_day(DATA, "BTCUSDT", d)
            big[i * STEPS:(i + 1) * STEPS] = np.load(p)
        except Exception as exc:  # noqa: BLE001 - recorded in the output
            missing.append(f"{d}: {type(exc).__name__}")
    return big, missing


def _predict(arm: str, df: pl.DataFrame, g: np.ndarray, big: np.ndarray, man: dict | None) -> np.ndarray:
    """5-seed mean of sorted deciles, in bp."""
    import torch

    import e14_seq as e14
    out = []
    for s in SEEDS:
        p = MODELS / f"{arm}_s{s}.pt"
        if man is not None:
            assert _sha(p) == man["files"][p.name], f"model file changed: {p}"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        net = e14.Net(len(ck["cols"]), bool(cfg.get("seq")), cfg.get("enc", "tf"), d=cfg.get("d", 64),
                      layers=cfg.get("layers", 3), length=cfg.get("T", e14.T)).to(e14.dev)
        net.load_state_dict(ck["state"])
        net.eval()
        X = (np.clip(df.select(ck["cols"]).to_numpy().astype(np.float32), ck["lo"], ck["hi"]) - ck["mu"]) / ck["sd"]
        X = torch.tensor(np.nan_to_num(X), device=e14.dev)
        grid = None
        if cfg.get("seq"):
            grid = object.__new__(e14.Grid)
            grid.big, grid.mu, grid.sd = big, ck["grid_mu"].to(e14.dev), ck["grid_sd"].to(e14.dev)
        qs = []
        with torch.no_grad():
            for i in range(0, len(X), 4096):
                sl = slice(i, i + 4096)
                x = grid.windows(g[sl], cfg["seq"], length=cfg.get("T", e14.T), drop=tuple(cfg.get("drop", ()))) if grid else None
                qs.append(net(X[sl], x).cpu().numpy())
        out.append(np.sort(np.concatenate(qs), axis=1))
    return np.mean(out, axis=0) * df["sigma"].to_numpy()[:, None]


def score(dry_run: list[str] | None = None) -> None:
    man = None if dry_run else json.loads((OUT / "e19_models.json").read_text())
    man12 = json.loads((OUT / "e12_models.json").read_text())
    b1, b2n = man12["features"]["B1"], man12["features"]["B2n"]
    skipped: dict[str, str] = {}
    if dry_run:
        certified = [date.fromisoformat(d) for d in dry_run]
    else:  # E12's certification rule, unchanged
        today = datetime.now(timezone.utc).date()
        certified, d = [], e12.FWD_START
        while d < today and len(certified) < e12.N_FINAL:
            if not (e12._ready(d) and e12._ready(d - timedelta(days=1))):
                break
            f = e04.load("score", [d])
            share = float(f["valid"].mean())
            if share < e12.MIN_VALID:
                skipped[d.isoformat()] = f"valid share {share:.3f} < {e12.MIN_VALID}"
            else:
                certified.append(d)
            d += timedelta(days=1)
    print(f"certified {len(certified)} days; skipped {skipped}", flush=True)
    if not certified:
        return
    full = add_sigma(eligible_at_t(e04.load("score", certified).sort("ts")))
    cal = [certified[0] - timedelta(days=2) + timedelta(days=i) for i in range((certified[-1] - certified[0]).days + 3)]
    big, missing = _grid(cal)
    ix = {c.isoformat(): i for i, c in enumerate(cal)}
    off = full["ts"].to_numpy() - np.array([day_start_ms(date.fromisoformat(x)) for x in full["day"].to_list()])
    assert np.all(off % 100 == 0)
    g = np.array([ix[x] for x in full["day"].to_list()]) * STEPS + off // 100
    with tempfile.TemporaryDirectory() as tmp:  # GBDT first, in a process without torch
        full.select("ts", *sorted(set(b1) | set(b2n))).write_parquet(Path(tmp) / "rows.parquet")
        subprocess.run([sys.executable, __file__, "gbdt", "--io", tmp], check=True)
        gz = np.load(Path(tmp) / "gbdt.npz")
        sig = full["sigma"].to_numpy()[:, None]
        q = {"gbdt_B1": sig * gz["B1"], "gbdt_B2n": sig * gz["B2n"]}  # z-deciles -> bp
    q.update({a: _predict(a, full, g, big, man) for a in ARMS})
    y, days = full["y"].to_numpy(), full["day"].to_numpy()
    masks = {"valid": full["valid"].to_numpy() & np.isfinite(y), "eligible_at_t": full["elig"].to_numpy() & np.isfinite(y)}
    order = [c.isoformat() for c in certified]
    final = not dry_run and len(certified) >= e12.N_FINAL
    res = {"meta": {"experiment": "e19_forward", "prereg": "docs/prereg/2026-12-13-forward-hybrid.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "certified_days": order,
                    "skipped_days": skipped, "grid_missing": missing, "n_final": e12.N_FINAL, "final": final}}
    for mk, m in masks.items():
        L = {k: e08.per_day_loss(y[m], v[m], days[m], order) for k, v in q.items()}
        lo, hi = {k: v[m][:, 0] for k, v in q.items()}, {k: v[m][:, -1] for k, v in q.items()}
        r = {"rows": int(m.sum()), "pinball": {k: float(v.mean()) for k, v in L.items()},
             "cov80": {k: float(np.mean((y[m] >= lo[k]) & (y[m] <= hi[k]))) for k in q},
             "width80": {k: float(np.mean(hi[k] - lo[k])) for k in q},
             "per_day_loss": {k: v.round(6).tolist() for k, v in L.items()}}
        if final:
            idx = np.random.default_rng(0).integers(0, len(order), (4000, len(order)))
            tests = {}
            for a, b, key in HYP:
                t = e08.day_boot(L[a], L[b])
                t["block3"] = e08.day_boot(L[a], L[b], 3)
                t["p_one_sided"] = float(np.mean(1 - L[a][idx].mean(1) / L[b][idx].mean(1) <= 0))
                t["pass"] = e08.ok(t)
                tests[f"{key}: {a} vs {b}"] = t
            ranked = sorted(tests, key=lambda n: tests[n]["p_one_sided"])
            for i, n in enumerate(ranked):
                tests[n]["holm_reject"] = bool(all(tests[x]["holm_reject"] for x in ranked[:i])
                                               and tests[n]["p_one_sided"] <= 0.05 / (len(ranked) - i))
            r["registered"] = tests
            r["descriptive"] = {f"{a} vs {b}": e08.day_boot(L[a], L[b]) for a, b in DESC}
        res[mk] = r
    print(json.dumps({k: round(v, 5) for k, v in res["valid"]["pinball"].items()}))
    if dry_run:
        print("dry run on", order, "- nothing written")
        return
    (OUT / "e19_forward.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{len(order)} days" + ("" if final else f" | interim, no verdict before {e12.N_FINAL} days"))


def gbdt(io: str) -> None:
    """Child process: E12's frozen GBDT ensembles (hash-checked) on the rows in io/rows.parquet."""
    man12 = json.loads((OUT / "e12_models.json").read_text())
    df = pl.read_parquet(Path(io) / "rows.parquet")
    np.savez(Path(io) / "gbdt.npz", **{m: e12._ensemble(m, df, man12["features"][m], man12) for m in ("B1", "B2n")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hash", "score", "gbdt"])
    ap.add_argument("--dry-run", nargs="+", default=None, help="training days for a pipeline check (prints only)")
    ap.add_argument("--io", help="gbdt: working directory (internal)")
    a = ap.parse_args()
    {"hash": hash_models, "score": lambda: score(a.dry_run), "gbdt": lambda: gbdt(a.io)}[a.cmd]()
