"""E26a: supervised multi-symbol pretraining of the hybrid's sequence encoder
(docs/prereg/2026-12-14-e26a-multisymbol-pretrain.md). Split R.

    uv run python experiments/e26_pretrain.py pretrain --kinds sup1 sup4 --seeds 0 1 2
    uv run python experiments/e26_pretrain.py finetune --kinds sup1 sup4 --seeds 0 1 2
    uv run python experiments/e26_pretrain.py score
    uv run python experiments/e26_pretrain.py pretrain --kinds sup4 --seeds 0 --smoke   # timing only

Pretraining uses only the split-R fitting days (Sep 1-23) of every symbol, plus Aug 31 as window
history; each symbol's grid is standardised with its own fitting-day statistics. Encoders are
saved per (kind, seed) in data/forecasts/e26/; fine-tuned forecasts land in data/forecasts/e14/
as hyb_<kind>_s<seed>.npz (E14 fit_arm, unchanged apart from the encoder initialisation).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
import e08_decomposition as e08  # noqa: E402
import e14_seq as e14  # noqa: E402
from valleycast.features import add_sigma, day_start_ms  # noqa: E402
from valleycast.seqdata import STEPS, grid_path  # noqa: E402

DATA = Path("data")
CACHE = DATA / "forecasts" / "e26"
OUT = Path("results")
SEEDS = [0, 1, 2]
PT_STEPS, PT_BS = 8000, 512
KINDS = {"sup1": ["BTCUSDT"], "sup4": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT"],
         "sup3x": ["ETHUSDT", "SOLUSDT", "DOGEUSDT"],
         # E26b (docs/prereg/2026-12-14-e26b-target-excluded-pretrain.md)
         "sup15x": ["ETHUSDT", "SOLUSDT", "DOGEUSDT"] + [s + "USDT" for s in
                                                         "HYPE MNT AAVE XRP NEAR LINK INJ PEPE DATA VVV ENA LTC".split()],
         "supBe": ["BTCUSDT"]}
FIT: list[date] = []
GRID_DAYS: list[date] = []


def setup(split: str) -> None:
    """Split R (default; E26a/b), main (E26c part A) or fwd (E26c part B, E19's window)."""
    global FIT, GRID_DAYS, CACHE
    e14.configure(split)
    FIT = sorted(date.fromisoformat(d) for d in e14.FIT_DAYS)
    GRID_DAYS = [FIT[0] - timedelta(days=1)] + FIT
    CACHE = DATA / "forecasts" / ("e26" if split == "r" else f"e26_{split}")
    assert len(FIT) == 23 and FIT == [FIT[0] + timedelta(days=i) for i in range(23)]
    assert {"r": date(2026, 9, 1), "main": date(2026, 10, 27), "fwd": date(2026, 11, 13)}[split] == FIT[0]


setup("r")
EARLY = [date(2026, 8, 7) + timedelta(days=i) for i in range(24)]  # supBe: Aug 7 history + Aug 8-30
assert EARLY[-1] == date(2026, 8, 30)
dev = e14.dev


class SymData:
    """One symbol: raw grid over GRID_DAYS, own standardisation, E10 training origins on FIT days."""

    def __init__(self, sym: str, days: list[date] | None = None):
        """days[0] is window history only; origins come from days[1:]. The concatenated grid is a
        memory-mapped file (data/seq_cat/), so 15 symbols fit in RAM; values equal the day files."""
        self.sym = sym
        days = days or GRID_DAYS
        cat = DATA / "seq_cat" / f"{sym}_{days[0].isoformat()}_{days[-1].isoformat()}.npy"
        if not cat.exists():
            cat.parent.mkdir(parents=True, exist_ok=True)
            tmp = cat.with_suffix(".tmp.npy")
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(days) * STEPS, e14.C))
            for i, d in enumerate(days):
                mm[i * STEPS:(i + 1) * STEPS] = np.load(grid_path(DATA, sym, d))
            mm.flush()
            del mm
            tmp.rename(cat)
        self.big = np.load(cat, mmap_mode="r")
        ix = np.concatenate([np.arange(i * STEPS, (i + 1) * STEPS, 97) for i in range(1, len(days))])
        s = self.big[ix].astype(np.float32)
        self.mu = torch.tensor(np.nanmean(s, 0), device=dev)
        self.sd = torch.tensor(np.nanstd(s, 0) + 1e-3, device=dev)
        g, z = [], []
        for i, d in enumerate(days[1:], start=1):
            f = pl.read_parquet(DATA / "features" / "e10" / sym / "train" / f"{d.isoformat()}.parquet")
            f = add_sigma(f).filter(pl.col("valid") & pl.col("y").is_not_null() & pl.col("y").is_not_nan())
            off = f["ts"].to_numpy() - day_start_ms(d)
            assert np.all(off % 100 == 0) and off.min() >= 0 and off.max() < 86_400_000
            g.append(i * STEPS + off // 100)
            z.append(np.clip((f["y"] / f["sigma"]).to_numpy(), -50, 50))
        self.g, self.z = np.concatenate(g), np.concatenate(z).astype(np.float32)
        assert self.g.min() - e14.T + 1 >= 0  # windows of Sep 1 reach into Aug 31, never before

    def batch(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.g[rows][:, None] + np.arange(-e14.T + 1, 1)
        x = torch.from_numpy(self.big[idx].astype(np.float32)).to(dev)
        x = torch.nan_to_num((x - self.mu) / self.sd)
        return x, torch.from_numpy(self.z[rows]).to(dev)


class PNet(nn.Module):
    """E14 encoder + E14-style non-crossing decile head on the last step (sequence only)."""

    def __init__(self):
        super().__init__()
        self.enc = e14.Enc()
        self.head = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 9))

    def forward(self, x):
        o = self.head(self.enc(x)[:, -1])
        return torch.cat([o[:, :1], o[:, :1] + torch.cumsum(nn.functional.softplus(o[:, 1:]), 1)], 1)


def pretrain(kind: str, seed: int, data: dict, smoke: bool = False) -> None:
    path = CACHE / f"enc_{kind}_s{seed}.pt"
    if path.exists() and not smoke:
        return
    syms = KINDS[kind]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = 50 if smoke else PT_STEPS
    t0, curve = time.perf_counter(), []
    for it in range(steps):
        who = rng.integers(0, len(syms), PT_BS)  # equal probability per symbol
        xs, zs = [], []
        for j, s in enumerate(syms):
            n = int((who == j).sum())
            if n:
                x, z = data[s].batch(rng.integers(0, len(data[s].g), n))
                xs.append(x)
                zs.append(z)
        loss = e14.pinball_t(torch.cat(zs), net(torch.cat(xs)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        for gr in opt.param_groups:
            gr["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * it / steps))
        if it % 500 == 0 or it == steps - 1:
            curve.append((it, float(loss.item())))
            print(f"pretrain {kind} s{seed} {it}/{steps} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    if smoke:
        print(f"smoke: {(time.perf_counter() - t0) / steps:.3f}s/step -> {PT_STEPS * (time.perf_counter() - t0) / steps / 60:.0f} min per run")
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(net.enc.state_dict(), path)
    (CACHE / f"curve_{kind}_s{seed}.json").write_text(json.dumps({"curve": curve, "symbols": syms,
                                                                  "rows": {s: len(data[s].g) for s in syms},
                                                                  "seconds": time.perf_counter() - t0}) + "\n")


def finetune(kinds: list[str], seeds: list[int]) -> None:
    for k in kinds:
        e14.ARMS[f"hyb_{k}"] = ({"tab": "B1", "seq": "full"} if k == "none"  # E26b same-run reference
                                else {"tab": "B1", "seq": "full", "pretrain": k, "per_seed": True})
    e14.pretrain = lambda kind, grid, seed=0, **kw: torch.load(CACHE / f"enc_{kind}_s{seed}.pt", map_location=dev)
    R = e14.rows()
    meta = json.loads((e14.CACHE / "rows_meta.json").read_text())
    grid = e14.Grid(e14.load_grid())
    for s in seeds:
        for k in kinds:
            assert k == "none" or (CACHE / f"enc_{k}_s{s}.pt").exists(), (k, s)
            t = time.perf_counter()
            e14.fit_arm(f"hyb_{k}", s, R, grid, meta)
            print(f"finetune hyb_{k} s{s} done {time.perf_counter() - t:.0f}s", flush=True)


def score() -> None:
    te = e14.rows()["test"]
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))

    def L(files):
        q = np.mean([np.sort(np.load(f)["test"], 1) for f in files], 0)
        assert len(q) == len(y)
        return e08.per_day_loss(y, q * sig[:, None], days, order)

    arms = {"hyb_full": [e14.CACHE / f"hyb_full_s{s}.npz" for s in SEEDS],
            "gbdt_B2n": [DATA / "forecasts" / "e08" / f"B2n_s{s}.npz" for s in range(10)]}
    for k in KINDS:
        arms[f"hyb_{k}"] = [e14.CACHE / f"hyb_{k}_s{s}.npz" for s in SEEDS]
    Ls = {a: L(fs) for a, fs in arms.items() if all(f.exists() for f in fs)}
    same = {}
    for a in Ls:
        if a.startswith("hyb_"):
            same[a] = [float(e08.per_day_loss(y, np.sort(np.load(f)["test"], 1) * sig[:, None], days, order).mean())
                       for f in arms[a]]
    pairs = [("hyb_sup4", "hyb_sup1"), ("hyb_sup4", "hyb_full"), ("hyb_sup1", "hyb_full"), ("hyb_sup3x", "hyb_full"),
             ("hyb_sup3x", "hyb_sup1"), ("hyb_sup4", "hyb_sup3x")] + [(a, "gbdt_B2n") for a in Ls if a.startswith("hyb_")]
    res = {"meta": {"experiment": "e26_pretrain", "prereg": "docs/prereg/2026-12-14-e26a-multisymbol-pretrain.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "rows_test": int(len(y)),
                    "pt_steps": PT_STEPS, "pt_batch": PT_BS, "kinds": KINDS, "seeds": SEEDS},
           "pinball": {a: float(v.mean()) for a, v in Ls.items()}, "seed_pinball": same,
           "curves": {p.stem: json.loads(p.read_text()) for p in sorted(CACHE.glob("curve_*.json"))},
           "pairs": {f"{a} vs {b}": e08.day_boot(Ls[a], Ls[b]) for a, b in pairs if a in Ls and b in Ls}}
    reg = {"P1 hyb_sup4 vs hyb_sup1": ("hyb_sup4", "hyb_sup1"), "P2 hyb_sup4 vs hyb_full": ("hyb_sup4", "hyb_full")}
    if all(a in Ls and b in Ls for a, b in reg.values()):
        idx = np.random.default_rng(0).integers(0, len(order), (4000, len(order)))
        tests = {}
        for n, (a, b) in reg.items():
            r = e08.day_boot(Ls[a], Ls[b])
            r["p_one_sided"] = float(np.mean(1 - Ls[a][idx].mean(1) / Ls[b][idx].mean(1) <= 0))
            r["pass"] = e08.ok(r)
            tests[n] = r
        ranked = sorted(tests, key=lambda n: tests[n]["p_one_sided"])
        for i, n in enumerate(ranked):
            tests[n]["holm_reject"] = bool(all(tests[x]["holm_reject"] for x in ranked[:i])
                                           and tests[n]["p_one_sided"] <= 0.05 / (len(ranked) - i))
        res["registered"] = tests
        res["decision"] = "run E26 scaling arm" if tests["P1 hyb_sup4 vs hyb_sup1"]["pass"] else "scaling arm not run"
    OUT.mkdir(exist_ok=True)
    (OUT / "e26_pretrain.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, r in res["pairs"].items():
        print(f"{k}: {100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}")
    for k, r in res.get("registered", {}).items():
        print(f"REG {k}: {100 * r['skill']:+.3f}% p={r['p_one_sided']:.4f} pass={r['pass']} holm={r['holm_reject']}")
    print("decision:", res.get("decision"), "| seed pinball:", {a: [round(v, 5) for v in s] for a, s in same.items()})


def score_b() -> None:
    """E26b: Q1-Q3 (Holm) and mechanism M1-M3 against the same-run reference hyb_none."""
    te = e14.rows()["test"]
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    arms = {a: [e14.CACHE / f"{a}_s{s}.npz" for s in SEEDS]
            for a in ("hyb_none", "hyb_full", "hyb_sup3x", "hyb_sup15x", "hyb_supBe")}
    arms["gbdt_B2n"] = [DATA / "forecasts" / "e08" / f"B2n_s{s}.npz" for s in range(10)]
    Ls = {}
    for a, fs in arms.items():
        if all(f.exists() for f in fs):
            q = np.mean([np.sort(np.load(f)["test"], 1) for f in fs], 0)
            assert len(q) == len(y)
            Ls[a] = e08.per_day_loss(y, q * sig[:, None], days, order)
    seed = {a: [float(e08.per_day_loss(y, np.sort(np.load(f)["test"], 1) * sig[:, None], days, order).mean())
                for f in arms[a]] for a in Ls if a.startswith("hyb_")}
    idx = np.random.default_rng(0).integers(0, len(order), (4000, len(order)))

    def test(a, b):
        r = e08.day_boot(Ls[a], Ls[b])
        r["p_one_sided"] = float(np.mean(1 - Ls[a][idx].mean(1) / Ls[b][idx].mean(1) <= 0))
        r["pass"] = e08.ok(r)
        return r

    reg = {"Q1 hyb_sup15x vs hyb_none": ("hyb_sup15x", "hyb_none"), "Q2 hyb_sup3x vs hyb_none": ("hyb_sup3x", "hyb_none"),
           "Q3 hyb_sup15x vs hyb_sup3x": ("hyb_sup15x", "hyb_sup3x")}
    mech = {"M1 hyb_supBe vs hyb_none": ("hyb_supBe", "hyb_none"), "M2 hyb_sup3x vs hyb_supBe": ("hyb_sup3x", "hyb_supBe"),
            "M3 hyb_sup15x vs hyb_supBe": ("hyb_sup15x", "hyb_supBe")}
    desc = [("hyb_none", "hyb_full"), *[(a, "gbdt_B2n") for a in Ls if a.startswith("hyb_")]]
    res = {"meta": {"experiment": "e26b_pretrain", "prereg": "docs/prereg/2026-12-14-e26b-target-excluded-pretrain.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "kinds": KINDS, "seeds": SEEDS},
           "pinball": {a: float(v.mean()) for a, v in Ls.items()}, "seed_pinball": seed,
           "curves": {p.stem: json.loads(p.read_text()) for p in sorted(CACHE.glob("curve_sup*.json"))},
           "registered": {n: test(a, b) for n, (a, b) in reg.items() if a in Ls and b in Ls},
           "mechanism": {n: test(a, b) for n, (a, b) in mech.items() if a in Ls and b in Ls},
           "descriptive": {f"{a} vs {b}": e08.day_boot(Ls[a], Ls[b]) for a, b in desc if a in Ls and b in Ls}}
    if len(res["registered"]) == 3:
        t = res["registered"]
        ranked = sorted(t, key=lambda n: t[n]["p_one_sided"])
        for i, n in enumerate(ranked):
            t[n]["holm_reject"] = bool(all(t[x]["holm_reject"] for x in ranked[:i])
                                       and t[n]["p_one_sided"] <= 0.05 / (len(ranked) - i))
        q1, q2 = t["Q1 hyb_sup15x vs hyb_none"], t["Q2 hyb_sup3x vs hyb_none"]
        res["decision"] = "E26c (main split + forward)" if (q1["pass"] and q1["holm_reject"]) or (
            q2["pass"] and q2["holm_reject"]) else "pretraining line closes (negative on split R)"
    (OUT / "e26b_pretrain.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda r: f"{100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}"  # noqa: E731
    for blk in ("registered", "mechanism", "descriptive"):
        for k, r in res[blk].items():
            print(blk[:4], k, f(r), *([f"pass={r['pass']}"] if "pass" in r else []),
                  *([f"holm={r['holm_reject']}"] if "holm_reject" in r else []))
    print("decision:", res.get("decision"), "| seed pinball:", {a: [round(v, 5) for v in s] for a, s in seed.items()})


def score_main() -> None:
    """E26c part A (split main): A1 hyb_sup3x vs hyb_none; descriptive vs cached hyb_full and GBDT."""
    te = e14.rows()["test"]
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    arms = {a: [e14.CACHE / f"{a}_s{s}.npz" for s in SEEDS] for a in ("hyb_none", "hyb_full", "hyb_sup3x")}
    for m in ("B1", "B2n"):
        arms[f"gbdt_{m}"] = sorted(e14.CACHE.glob(f"gbdt_{m}_s*.npz"))
    Ls = {}
    for a, fs in arms.items():
        if fs and all(f.exists() for f in fs):
            q = np.mean([np.sort(np.load(f)["test"], 1) for f in fs], 0)
            assert len(q) == len(y)
            Ls[a] = e08.per_day_loss(y, q * sig[:, None], days, order)
    seed = {a: [float(e08.per_day_loss(y, np.sort(np.load(f)["test"], 1) * sig[:, None], days, order).mean())
                for f in arms[a]] for a in Ls if a.startswith("hyb_")}
    res = {"meta": {"experiment": "e26c_main", "prereg": "docs/prereg/2026-12-14-e26c-pretrain-confirm.md",
                    "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "days": order, "rows_test": int(len(y))},
           "pinball": {a: float(v.mean()) for a, v in Ls.items()}, "seed_pinball": seed,
           "descriptive": {f"{a} vs {b}": e08.day_boot(Ls[a], Ls[b]) for a, b in
                           [("hyb_none", "hyb_full"), ("hyb_sup3x", "hyb_full"), ("hyb_sup3x", "gbdt_B2n"),
                            ("hyb_none", "gbdt_B2n")] if a in Ls and b in Ls}}
    if "hyb_sup3x" in Ls and "hyb_none" in Ls:
        r = e08.day_boot(Ls["hyb_sup3x"], Ls["hyb_none"])
        idx = np.random.default_rng(0).integers(0, len(order), (4000, len(order)))
        r["p_one_sided"] = float(np.mean(1 - Ls["hyb_sup3x"][idx].mean(1) / Ls["hyb_none"][idx].mean(1) <= 0))
        r["pass"] = e08.ok(r)
        res["registered"] = {"A1 hyb_sup3x vs hyb_none": r}
    (OUT / "e26c_main.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda r: f"{100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}"  # noqa: E731
    for blk in ("registered", "descriptive"):
        for k, r in res.get(blk, {}).items():
            print(blk[:4], k, f(r), *([f"pass={r['pass']}"] if "pass" in r else []))
    print("seed pinball:", {a: [round(v, 5) for v in s] for a, s in seed.items()})


def hash_fwd(seeds: list[int]) -> None:
    """E26c part B: SHA-256 of the frozen forward models and their pretrained encoders."""
    import hashlib
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    files = {f"{a}_s{s}.pt": e14.MODELS_FWD / f"{a}_s{s}.pt" for a in ("hyb_sup3x", "hyb_none") for s in seeds}
    files |= {f"enc_sup3x_s{s}.pt": CACHE / f"enc_sup3x_s{s}.pt" for s in seeds}
    missing = [k for k, p in files.items() if not p.exists()]
    assert not missing, missing
    man = {"prereg": "docs/prereg/2026-12-14-e26c-pretrain-confirm.md", "fit_days": "2026-11-13 .. 2026-12-05",
           "val_days": "2026-12-06 .. 2026-12-10", "forward_from": "2026-12-15",
           "files": {k: sha(p) for k, p in files.items()},
           "val_loss": {k: float(torch.load(p, map_location="cpu", weights_only=False)["val"])
                        for k, p in files.items() if not k.startswith("enc_")},
           "stamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    assert datetime.now(timezone.utc).date() < date(2026, 12, 15), "too late: forward window has started"
    (OUT / "e26c_models.json").write_text(json.dumps(man, indent=1) + "\n")
    print(f"{len(files)} files hashed -> results/e26c_models.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pretrain", "finetune", "score", "score_b", "score_main", "hash"])
    ap.add_argument("--split", choices=["r", "main", "fwd"], default="r")
    ap.add_argument("--kinds", nargs="+", default=["sup1", "sup4"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    setup(a.split)
    torch.set_num_threads(4)
    if a.cmd == "pretrain":
        assert not ("supBe" in a.kinds and len(a.kinds) > 1), "supBe uses other days; run it alone"
        syms = sorted({s for k in a.kinds for s in KINDS[k]})
        data = {s: SymData(s, EARLY if a.kinds == ["supBe"] else GRID_DAYS) for s in syms}
        print({s: len(d.g) for s, d in data.items()}, "device", dev, flush=True)
        for s in a.seeds:
            for k in a.kinds:
                pretrain(k, s, data, smoke=a.smoke)
    elif a.cmd == "finetune":
        finetune(a.kinds, a.seeds)
    elif a.cmd == "score":
        score()
    elif a.cmd == "score_main":
        score_main()
    elif a.cmd == "hash":
        hash_fwd(a.seeds)
    else:
        score_b()


if __name__ == "__main__":
    main()
