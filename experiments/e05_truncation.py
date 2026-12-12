"""E05b: accuracy vs. size of the deployable model.

Boosting is sequential, so keeping only the first k trees of each saved E04 quantile model is
exactly the model that training with a k-round cap would have produced. We score B1 and B2n
truncated at k trees per decile on the R test days (raw, same origins as E04) and report pinball,
skill vs B0v and vs the full model. The latency side is measured by cpp/build/vc_bench.

    uv run python experiments/e05_truncation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from valleycast import splits
from valleycast.features import add_sigma
from valleycast.metrics import QUANTILES, skill_vs, summarize

DATA = Path("data")
OUT = Path("results")
CAPS = (10, 25, 50, 100, 200, 400, 800, None)


def main() -> None:
    tr = add_sigma(pl.concat([pl.read_parquet(DATA / "features" / "e04" / "train" / f"{d}.parquet") for d in splits.TRAIN_R]))
    zq = np.quantile(tr.filter("valid")["z"].to_numpy(), QUANTILES)
    te = add_sigma(pl.concat([pl.read_parquet(DATA / "features" / "e04" / "score" / f"{d}.parquet") for d in splits.TEST_R])).filter("valid")
    y, day, sig = te["y"].to_numpy(), te["day"].to_numpy(), te["sigma"].to_numpy()
    ref = summarize("B0v", y, sig[:, None] * zq, day)
    res = {}
    for name in ("B1", "B2n"):
        bs = [lgb.Booster(model_file=str(DATA / "models" / "e04_r" / name / f"q{q}.txt")) for q in range(10, 100, 10)]
        X = te.select(bs[0].feature_name()).to_numpy()
        full = None
        res[name] = []
        for cap in CAPS:
            n = [b.num_trees() if cap is None else min(cap, b.num_trees()) for b in bs]
            q = np.sort(np.stack([b.predict(X, num_iteration=k) for b, k in zip(bs, n)], axis=1), axis=1) * sig[:, None]
            s = summarize(f"{name}@{cap}", y, q, day)
            full = s if cap is None else full
            res[name].append({"cap": cap, "trees_total": int(sum(n)), "pinball": s["pinball"], "cov80": s["cov80"],
                              "skill_vs_B0v": skill_vs(s, ref)["skill"], "_s": s})
        for r in res[name]:
            r["loss_vs_full"] = 1 - full["pinball"] / r["pinball"]
            r["skill_vs_full"] = skill_vs(r.pop("_s"), full)
        for r in res[name]:
            print(f"{name} cap {str(r['cap']):>4s} trees {r['trees_total']:5d}  pinball {r['pinball']:.4f}  "
                  f"vs B0v {100 * r['skill_vs_B0v']:+.2f}%  vs full {100 * r['skill_vs_full']['skill']:+.3f}%  cov80 {r['cov80']:.3f}")
    OUT.mkdir(exist_ok=True)
    (OUT / "e05_truncation.json").write_text(json.dumps(res, indent=2, default=list) + "\n")


if __name__ == "__main__":
    main()
