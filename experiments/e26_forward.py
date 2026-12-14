"""E26c part B: forward test of target-excluded pretraining (docs/prereg/2026-12-14-e26c-pretrain-confirm.md).

    uv run python experiments/e26_forward.py score                       # certified days from 2026-12-15
    uv run python experiments/e26_forward.py score --dry-run 2026-12-09 2026-12-10   # pipeline check on
                                                                         # training days; prints only

Days: UTC days from 2026-12-15, certified by E12's rule (day and day before ready, E04 valid share
>= 0.90), first 28. Rows, grid and GBDT comparators exactly as E19 (`e19_forward.py`). Frozen arms
hyb_sup3x and hyb_none are checked against results/e26c_models.json; E19's hyb_full against
results/e19_models.json (descriptive).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import torch  # noqa: F401  (macOS: torch's OpenMP before LightGBM's; GBDT runs in a child process)

sys.path.insert(0, str(Path(__file__).parent))
import e04_depth_replication as e04  # noqa: E402
import e08_decomposition as e08  # noqa: E402
import e12_forward as e12  # noqa: E402
import e19_forward as e19  # noqa: E402
from e11_depth_anatomy import eligible_at_t  # noqa: E402
from valleycast.features import add_sigma, day_start_ms  # noqa: E402
from valleycast.seqdata import STEPS  # noqa: E402

OUT = Path("results")
FWD_START = date(2026, 12, 15)
HYP = (("hyb_sup3x", "hyb_none", "F1"), ("hyb_sup3x", "gbdt_B2n", "F2"))
DESC = (("hyb_sup3x", "hyb_full_e19"), ("hyb_none", "hyb_full_e19"), ("hyb_none", "gbdt_B2n"))


def certify() -> tuple[list[date], dict]:
    today = datetime.now(timezone.utc).date()
    certified, skipped, d = [], {}, FWD_START
    while d < today and len(certified) < e12.N_FINAL:
        if not (e12._ready(d) and e12._ready(d - timedelta(days=1))):
            break
        share = float(e04.load("score", [d])["valid"].mean())
        if share < e12.MIN_VALID:
            skipped[d.isoformat()] = f"valid share {share:.3f} < {e12.MIN_VALID}"
        else:
            certified.append(d)
        d += timedelta(days=1)
    return certified, skipped


def score(dry_run: list[str] | None) -> None:
    man26 = None if dry_run else json.loads((OUT / "e26c_models.json").read_text())
    man19 = None if dry_run else json.loads((OUT / "e19_models.json").read_text())
    man12 = json.loads((OUT / "e12_models.json").read_text())
    b1, b2n = man12["features"]["B1"], man12["features"]["B2n"]
    if dry_run:
        certified, skipped = [date.fromisoformat(d) for d in dry_run], {}
    else:
        certified, skipped = certify()
    print(f"certified {len(certified)} days; skipped {skipped}", flush=True)
    if not certified:
        return
    full = add_sigma(eligible_at_t(e04.load("score", certified).sort("ts")))
    cal = [certified[0] - timedelta(days=2) + timedelta(days=i) for i in range((certified[-1] - certified[0]).days + 3)]
    big, missing = e19._grid(cal)
    ix = {c.isoformat(): i for i, c in enumerate(cal)}
    off = full["ts"].to_numpy() - np.array([day_start_ms(date.fromisoformat(x)) for x in full["day"].to_list()])
    assert np.all(off % 100 == 0)
    g = np.array([ix[x] for x in full["day"].to_list()]) * STEPS + off // 100
    with tempfile.TemporaryDirectory() as tmp:
        full.select("ts", *sorted(set(b1) | set(b2n))).write_parquet(Path(tmp) / "rows.parquet")
        subprocess.run([sys.executable, str(Path(__file__).parent / "e19_forward.py"), "gbdt", "--io", tmp], check=True)
        gz = np.load(Path(tmp) / "gbdt.npz")
        sig = full["sigma"].to_numpy()[:, None]
        q = {"gbdt_B1": sig * gz["B1"], "gbdt_B2n": sig * gz["B2n"]}
    q["hyb_sup3x"] = e19._predict("hyb_sup3x", full, g, big, man26)
    q["hyb_none"] = e19._predict("hyb_none", full, g, big, man26)
    q["hyb_full_e19"] = e19._predict("hyb_full", full, g, big, man19)
    y, days = full["y"].to_numpy(), full["day"].to_numpy()
    masks = {"valid": full["valid"].to_numpy() & np.isfinite(y), "eligible_at_t": full["elig"].to_numpy() & np.isfinite(y)}
    order = [c.isoformat() for c in certified]
    final = not dry_run and len(certified) >= e12.N_FINAL
    res = {"meta": {"experiment": "e26c_forward", "prereg": "docs/prereg/2026-12-14-e26c-pretrain-confirm.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "certified_days": order,
                    "skipped_days": skipped, "grid_missing": missing, "n_final": e12.N_FINAL, "final": final}}
    for mk, m in masks.items():
        L = {k: e08.per_day_loss(y[m], v[m], days[m], order) for k, v in q.items()}
        r = {"rows": int(m.sum()), "pinball": {k: float(v.mean()) for k, v in L.items()},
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
    (OUT / "e26c_forward.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{len(order)} days" + ("" if final else f" | interim, no verdict before {e12.N_FINAL} days"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score"])
    ap.add_argument("--dry-run", nargs="+", default=None)
    a = ap.parse_args()
    score(a.dry_run)
