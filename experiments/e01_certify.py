"""E1: certify the study clock and the depth bands on every downloaded day.

Per day:
  * integrity: SHA-256 manifest check, snapshots, update-id gaps, crossed books, stalls > 1 s
  * masking: share of shared scoring origins that are invalid under the E04 mask
    (reset / update-id gap / > 1 s stall in [t - 60 s, t + 5 s])
  * band censoring: ob200 shows at most 200 levels per side, so a w-bp band is censored
    whenever the deepest visible level sits closer than w bp to the mid. Reported as the share
    of book messages censored per band and side (C++ replay, identical to replay.py).

Pass (plan E1): hashes verified, zero update-id gaps / crossed books, < 5 % origins masked,
and no censoring of the bands used as features (1, 2, 5 bp).

    uv run python experiments/e01_certify.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpp" / "build"))

from valleycast import splits  # noqa: E402
from valleycast.download import day_dir, verify_manifest  # noqa: E402
from valleycast.features import build, scoring_origins  # noqa: E402
from valleycast.replay import BAND_BPS  # noqa: E402

DATA = Path("data")
OUT = Path("results")
FEATURE_BANDS = (1, 2, 5)


def certify(day: date) -> dict:
    import vcengine as ve

    folder = day_dir(DATA, "BTCUSDT", day)
    out: dict = {"day": day.isoformat()}
    try:
        verify_manifest(folder)
        out["hashes_ok"] = True
    except Exception as e:  # noqa: BLE001
        out["hashes_ok"] = False
        out["hash_error"] = str(e)
    qa = json.loads((DATA / "book" / "BTCUSDT" / f"{day.isoformat()}.qa.json").read_text())["qa"]
    for k in ("messages", "snapshots", "update_id_gaps", "crossed", "thin", "stalls", "max_gap_ms"):
        out[k] = qa[k]

    f = DATA / "features" / "e04" / "score" / f"{day.isoformat()}.parquet"
    valid = (pl.read_parquet(f, columns=["valid"]) if f.exists() else build(DATA, "BTCUSDT", day, scoring_origins(day)))["valid"]
    out["origins_masked_share"] = float(1 - valid.mean())

    r = ve.replay_book(str(folder / "orderbook.zip"), [float(b) for b in BAND_BPS])
    assert len(r["ts"]) == qa["messages"]
    for side in ("bid", "ask"):
        reach = r[f"reach_{side}_bp"]
        out[f"reach_{side}_bp"] = {"min": float(np.nanmin(reach)), "p01": float(np.nanquantile(reach, 0.01)),
                                   "median": float(np.nanmedian(reach))}
        out[f"censored_{side}"] = {str(w): float(np.mean(reach < w)) for w in BAND_BPS}
        out[f"levels_{side}_min"] = int(np.min(r[f"n_{side}"]))
    out["feature_bands_censored"] = max(out[f"censored_{s}"][str(w)] for s in ("bid", "ask") for w in FEATURE_BANDS)
    out["pass"] = bool(out["hashes_ok"] and out["update_id_gaps"] == 0 and out["crossed"] == 0
                       and out["origins_masked_share"] < 0.05 and out["feature_bands_censored"] == 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    days = [d for d in splits.ALL_R + splits.ALL + splits.FORWARD if (day_dir(DATA, "BTCUSDT", d) / "manifest.json").exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(certify, days))
    for r in res:
        print(r["day"], "pass" if r["pass"] else "FAIL", f"masked {100 * r['origins_masked_share']:.2f}%",
              f"stalls {r['stalls']}", f"reach p01 bid {r['reach_bid_bp']['p01']:.1f} ask {r['reach_ask_bp']['p01']:.1f} bp",
              flush=True)
    flat = pl.DataFrame([{
        "day": r["day"], "pass": r["pass"], "hashes_ok": r["hashes_ok"], "messages": r["messages"],
        "snapshots": r["snapshots"], "update_id_gaps": r["update_id_gaps"], "crossed": r["crossed"],
        "stalls_gt_1s": r["stalls"], "max_gap_ms": r["max_gap_ms"], "origins_masked_pct": 100 * r["origins_masked_share"],
        "reach_bid_p01_bp": r["reach_bid_bp"]["p01"], "reach_ask_p01_bp": r["reach_ask_bp"]["p01"],
        "reach_bid_median_bp": r["reach_bid_bp"]["median"], "reach_ask_median_bp": r["reach_ask_bp"]["median"],
        **{f"censored_{w}bp_pct": 100 * max(r["censored_bid"][str(w)], r["censored_ask"][str(w)]) for w in BAND_BPS},
    } for r in res])
    summary = {"days": len(res), "pass": int(flat["pass"].sum()),
               "max_masked_pct": float(flat["origins_masked_pct"].max()),
               "total_update_id_gaps": int(flat["update_id_gaps"].sum()), "total_crossed": int(flat["crossed"].sum()),
               "max_censored_pct": {str(w): float(flat[f"censored_{w}bp_pct"].max()) for w in BAND_BPS},
               "mean_censored_pct": {str(w): float(flat[f"censored_{w}bp_pct"].mean()) for w in BAND_BPS}}
    print(json.dumps(summary, indent=2))
    OUT.mkdir(exist_ok=True)
    (OUT / "e01_certification.json").write_text(json.dumps({"summary": summary, "days": res}, indent=2) + "\n")
    flat.write_csv(OUT / "e01_certification.csv")


if __name__ == "__main__":
    main()
