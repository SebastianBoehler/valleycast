"""E14 tier 2 (exploratory, split R): neural quantile models, raw book tensors, masked and causal
pretraining, each with a depth placebo. Runs on the Apple-silicon GPU (MPS).

Arms (target z = y / sigma; 9 non-crossing deciles from one network; E08 rows, origins, days):
  mlp_B1, mlp_B2n, mlp_B2n-p   joint quantile MLP on hand features (no trees); -p = previous-day depth
  hyb_L1                       B1 features + causal transformer over the last T steps (100 ms grid),
                               depth channels (levels 2-10) zeroed
  hyb_full                     same, all channels
  hyb_plac                     same, depth channels from the previous calendar day at the same step
  hyb_mae, hyb_causal          hyb_full after self-supervised pretraining on the first 23 train days:
                               masked-span reconstruction, or causal next-step change prediction
  dlob_full, dlob_touch,       B3: DeepLOB (Zhang, Zohren & Roberts 2019) on the raw 10-level book
  dlob_plac                    window, no hand features; touch = depth zeroed, plac = previous-day
                               depth. Adaptation: our book is mid-relative, so the 4 flow channels
                               (mid return, signed volume, trade count, book age) join the
                               inception output before the LSTM; 9 non-crossing deciles replace
                               the 3-class softmax.

Everything in a window ends at the origin (ts <= t). Pretraining sees only fitting days.
Forecasts are cached in data/forecasts/e14/<arm>_s<seed>.npz.

    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python experiments/e14_seq.py [--arms ...] [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

import e08_decomposition as e08
from valleycast import splits
from valleycast.features import add_sigma, day_start_ms, feature_set_b2n, feature_sets
from valleycast.gbdt import shift_by_day
from valleycast.metrics import QUANTILES
from valleycast.seqdata import C, DEPTH_CH, STEPS, grid_path

DATA = Path("data")
CACHE = DATA / "forecasts" / "e14"
OUT = Path("results")
T = 100  # 10 s of 100 ms steps
# Split-dependent globals; configure() switches them (split R is the default and the cache layout
# of the original runs; split main writes to data/forecasts/e14_main/).
SPLITS = {"r": (splits.TRAIN_R, splits.CALIB_R, splits.TEST_R, date(2026, 8, 31)),
          "main": (splits.TRAIN, splits.CALIB, splits.TEST, date(2026, 10, 26)),
          # E19 forward (docs/prereg/2026-12-13-forward-hybrid.md): E12's training window, no cal/test
          # days; models are saved to data/models/e19/ and scored by experiments/e19_forward.py.
          "fwd": ([date(2026, 11, 13) + timedelta(days=i) for i in range(28)], [], [], date(2026, 11, 12))}
MODELS_FWD = DATA / "models" / "e19"


def configure(split: str) -> None:
    global SPLIT, DAYS, DAY_IX, FIT_DAYS, VAL_DAYS, CACHE
    tr, ca, te, day0 = SPLITS[split]
    SPLIT = split
    DAYS = [day0] + tr + ca + te  # day0 only feeds the placebo of the first training day
    DAY_IX = {d.isoformat(): i for i, d in enumerate(DAYS)}
    FIT_DAYS = {d.isoformat() for d in tr[:-5]}
    VAL_DAYS = {d.isoformat() for d in tr[-5:]}
    CACHE = DATA / "forecasts" / ("e14" if split == "r" else f"e14_{split}")


configure("r")
ARMS = {
    "mlp_B1": {"tab": "B1"}, "mlp_B2n": {"tab": "B2n"}, "mlp_B2n-p": {"tab": "B2n", "tab_plac": True},
    "hyb_L1": {"tab": "B1", "seq": "touch"}, "hyb_full": {"tab": "B1", "seq": "full"},
    "hyb_plac": {"tab": "B1", "seq": "placebo"},
    "hyb_mae": {"tab": "B1", "seq": "full", "pretrain": "mae"},
    "hyb_causal": {"tab": "B1", "seq": "full", "pretrain": "causal"},
    # time-of-day control: does previous-day depth help only because it encodes the clock?
    "mlp_B1_tod": {"tab": "B1", "tod": True}, "hyb_L1_tod": {"tab": "B1", "seq": "touch", "tod": True},
    "hyb_full_tod": {"tab": "B1", "seq": "full", "tod": True}, "hyb_plac_tod": {"tab": "B1", "seq": "placebo", "tod": True},
    # B3 published baseline (GPU): DeepLOB on the raw book only
    "dlob_full": {"seq": "full", "enc": "deeplob"}, "dlob_touch": {"seq": "touch", "enc": "deeplob"},
    "dlob_plac": {"seq": "placebo", "enc": "deeplob"},
}
# E17 ablations of the hybrid's own settings (docs/prereg/2026-12-13-ablations.md): each setting
# with all channels (full) and with depth zeroed (L1), so the depth gain is measured per setting.
for _s, _kw in {"T1": {"T": 1}, "T20": {"T": 20}, "T300": {"T": 300}, "d32": {"d": 32}, "d128": {"d": 128},
                "notr": {"drop": [41, 42]}}.items():
    ARMS[f"hyb_full_{_s}"] = {"tab": "B1", "seq": "full", **_kw}
    ARMS[f"hyb_L1_{_s}"] = {"tab": "B1", "seq": "touch", **_kw}
QT = torch.tensor(QUANTILES, dtype=torch.float32)
dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- data
def rows() -> dict[str, pl.DataFrame]:
    """E08 rows (valid, y_early defined) with B1/B2n features and the previous-day depth placebo."""
    p = CACHE / "rows.parquet"
    if p.exists():
        df = pl.read_parquet(p)
        return {k: df.filter(pl.col("part") == k).drop("part") for k in ("train", "cal", "test")}
    tr_days, ca_days, te_days, day0 = SPLITS[SPLIT]
    raw = {"train": e08.load("train", tr_days)}
    if ca_days:
        raw["cal"], raw["test"] = e08.load("score", ca_days), e08.load("score", te_days)
    b1, _ = feature_sets(raw["train"])
    b2n = feature_set_b2n(raw["train"])
    depth = sorted(set(b2n) - set(b1))
    # placebo donor for the first training day: the day before the split (as-of on ms-of-day, so
    # the 5 s score grid of 2026-10-26 can donate to the 2 s train grid of 2026-10-27)
    donor0 = pl.read_parquet(DATA / "features" / "e04" / {"r": "train_prev", "main": "score", "fwd": "train"}[SPLIT]
                             / f"{day0.isoformat()}.parquet")
    prevs = {"train": donor0, "cal": raw["train"], "test": raw.get("cal")}
    prep = lambda df: add_sigma(e08.with_early_mid(df)).filter(pl.col("valid") & pl.col("y_early").is_not_null())  # noqa: E731
    out = []
    rows08 = json.loads((OUT / "e08_decomposition.json").read_text())["meta"]["rows"] if SPLIT == "r" else None
    for k, v in raw.items():
        r = prep(v)
        assert rows08 is None or r.height == rows08[k], (k, r.height, rows08[k])
        pv = prep(shift_by_day(v, depth, prev=prevs[k])).select("ts", *[pl.col(c).alias(f"p_{c}") for c in depth])
        r = r.join(pv, on="ts", how="left").with_columns(part=pl.lit(k))
        out.append(r.select("part", "ts", "day", "y", "z", "sigma", *b2n, *[f"p_{c}" for c in depth]))
    df = pl.concat(out)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.write_parquet(p)
    (CACHE / "rows_meta.json").write_text(json.dumps({"B1": b1, "B2n": b2n, "depth": depth}) + "\n")
    return {k: df.filter(pl.col("part") == k).drop("part") for k in ("train", "cal", "test")}


def load_grid() -> np.ndarray:
    big = np.empty((len(DAYS) * STEPS, C), dtype=np.float16)
    for i, d in enumerate(DAYS):
        big[i * STEPS:(i + 1) * STEPS] = np.load(grid_path(DATA, "BTCUSDT", d))
    return big


def gidx(df: pl.DataFrame) -> np.ndarray:
    ts, days = df["ts"].to_numpy(), df["day"].to_list()
    start = np.array([day_start_ms(date.fromisoformat(d)) for d in days])
    off = ts - start
    assert np.all(off % 100 == 0)
    return np.array([DAY_IX[d] for d in days]) * STEPS + off // 100


class Grid:
    def __init__(self, big: np.ndarray):
        self.big = big
        fit_ix = np.concatenate([np.arange(DAY_IX[d] * STEPS, (DAY_IX[d] + 1) * STEPS, 97) for d in sorted(FIT_DAYS)])
        s = big[fit_ix].astype(np.float32)
        self.mu = torch.tensor(np.nanmean(s, 0), device=dev)
        self.sd = torch.tensor(np.nanstd(s, 0) + 1e-3, device=dev)
        self.off = np.arange(-T + 1, 1)

    def windows(self, g: np.ndarray, mode: str, extra: int = 0, length: int = T, drop: tuple = ()) -> torch.Tensor:
        idx = g[:, None] + np.arange(-length + 1, 1 + extra)
        assert idx.min() >= (STEPS if mode == "placebo" else 0) and idx.max() < len(self.big)
        x = self.big[idx]
        if mode == "placebo":
            x = x.copy()
            x[:, :, DEPTH_CH] = self.big[idx - STEPS][:, :, DEPTH_CH]  # previous calendar day, same step
        x = torch.from_numpy(x.astype(np.float32)).to(dev)
        x = torch.nan_to_num((x - self.mu) / self.sd)
        if mode == "touch":
            x[:, :, DEPTH_CH] = 0.0
        if drop:
            x[:, :, list(drop)] = 0.0
        return x


# ---------------------------------------------------------------- model
class Enc(nn.Module):
    def __init__(self, d: int = 64, layers: int = 3, heads: int = 4, length: int = T):
        super().__init__()
        self.inp = nn.Linear(C, d)
        self.pos = nn.Parameter(torch.zeros(length, d))
        self.mask_tok = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.register_buffer("causal", torch.triu(torch.full((length, length), float("-inf")), 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.inp(x)
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_tok.expand_as(h), h)
        L = h.shape[1]
        return self.tf(h + self.pos[:L], mask=self.causal[:L, :L], is_causal=True)


# DeepLOB channel order per level k: ask offset, ask size, bid offset, bid size (40 book channels)
LOB_ORDER = [c for k in range(10) for c in (10 + k, 30 + k, k, 20 + k)]
FLOW_CH = [40, 41, 42, 43]


class DeepLOB(nn.Module):
    """DeepLOB encoder: three conv blocks collapse (price, size) -> side -> levels, an inception
    module over time, then an LSTM. Time convolutions are 'valid' or symmetric inside the window,
    and the window ends at the origin, so nothing after t enters."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        lrelu = lambda: nn.LeakyReLU(0.01)  # noqa: E731
        self.c1 = nn.Sequential(nn.Conv2d(1, 32, (1, 2), stride=(1, 2)), lrelu(), nn.BatchNorm2d(32),
                                nn.Conv2d(32, 32, (4, 1)), lrelu(), nn.BatchNorm2d(32),
                                nn.Conv2d(32, 32, (4, 1)), lrelu(), nn.BatchNorm2d(32))
        self.c2 = nn.Sequential(nn.Conv2d(32, 32, (1, 2), stride=(1, 2)), nn.Tanh(), nn.BatchNorm2d(32),
                                nn.Conv2d(32, 32, (4, 1)), nn.Tanh(), nn.BatchNorm2d(32),
                                nn.Conv2d(32, 32, (4, 1)), nn.Tanh(), nn.BatchNorm2d(32))
        self.c3 = nn.Sequential(nn.Conv2d(32, 32, (1, 10)), lrelu(), nn.BatchNorm2d(32),
                                nn.Conv2d(32, 32, (4, 1)), lrelu(), nn.BatchNorm2d(32),
                                nn.Conv2d(32, 32, (4, 1)), lrelu(), nn.BatchNorm2d(32))
        self.i1 = nn.Sequential(nn.Conv2d(32, 64, 1), lrelu(), nn.BatchNorm2d(64),
                                nn.Conv2d(64, 64, (3, 1), padding=(1, 0)), lrelu(), nn.BatchNorm2d(64))
        self.i2 = nn.Sequential(nn.Conv2d(32, 64, 1), lrelu(), nn.BatchNorm2d(64),
                                nn.Conv2d(64, 64, (5, 1), padding=(2, 0)), lrelu(), nn.BatchNorm2d(64))
        self.i3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)),
                                nn.Conv2d(32, 64, 1), lrelu(), nn.BatchNorm2d(64))
        self.lstm = nn.LSTM(192 + len(FLOW_CH), hidden, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c3(self.c2(self.c1(x[:, None, :, LOB_ORDER])))           # (B, 32, T', 1)
        h = torch.cat([self.i1(h), self.i2(h), self.i3(h)], 1)[..., 0]     # (B, 192, T')
        h = h.transpose(1, 2)
        h = torch.cat([h, x[:, -h.shape[1]:, FLOW_CH]], 2)                 # flow aligned to the last T' steps
        out, _ = self.lstm(h)
        return out


class Net(nn.Module):
    def __init__(self, n_tab: int, seq: bool, enc: str = "tf", d: int = 64, layers: int = 3, length: int = T):
        super().__init__()
        self.tab = nn.Sequential(nn.Linear(n_tab, 128), nn.GELU(), nn.Linear(128, 64)) if n_tab else None
        self.enc = (DeepLOB() if enc == "deeplob" else Enc(d=d, layers=layers, length=length)) if seq else None
        din = (64 if n_tab else 0) + ((64 if enc == "deeplob" else d) if seq else 0)
        self.head = nn.Sequential(nn.Linear(din, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.GELU(),
                                  nn.Linear(128, 9))

    def forward(self, tab: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        hs = [self.tab(tab)] if self.tab is not None else []
        if self.enc is not None:
            hs.append(self.enc(x)[:, -1])
        h = torch.cat(hs, 1)
        o = self.head(h)
        return torch.cat([o[:, :1], o[:, :1] + torch.cumsum(F.softplus(o[:, 1:]), 1)], 1)  # non-crossing


def pinball_t(z: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    d = z[:, None] - q
    qt = QT.to(q.device)
    return torch.maximum(qt * d, (qt - 1) * d).mean()


# ---------------------------------------------------------------- pretraining
def pretrain(kind: str, grid: Grid, steps: int = 6000, bs: int = 256, seed: int = 0) -> dict:
    p = CACHE / f"enc_{kind}.pt"
    if p.exists():
        return torch.load(p, map_location=dev)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = Enc().to(dev)
    rec = nn.Linear(64, C).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(rec.parameters()), lr=1e-3, weight_decay=1e-4)
    fit_days = np.array(sorted(DAY_IX[d] for d in FIT_DAYS))
    t0 = time.perf_counter()
    for it in range(steps):
        dsel = rng.choice(fit_days, bs)
        g = dsel * STEPS + rng.integers(T, STEPS - 2, bs)  # windows stay inside fitting days
        if kind == "mae":
            x = grid.windows(g, "full")
            m = torch.zeros(bs, T, dtype=torch.bool, device=dev)
            for _ in range(3):  # three spans of 1 s each
                s = torch.randint(0, T - 10, (bs, 1), device=dev)
                m |= (torch.arange(T, device=dev)[None] >= s) & (torch.arange(T, device=dev)[None] < s + 10)
            h = enc(x, mask=m)
            loss = F.mse_loss(rec(h)[m], x[m])
        else:  # causal: predict the next step's change of every channel
            x = grid.windows(g, "full", extra=1)
            h = enc(x[:, :-1])
            loss = F.mse_loss(rec(h), x[:, 1:] - x[:, :-1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        for gr in opt.param_groups:
            gr["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * it / steps))
        if it % 1000 == 0:
            print(f"pretrain {kind} {it}/{steps} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    state = enc.state_dict()
    torch.save(state, p)
    return state


# ---------------------------------------------------------------- supervised
def fit_arm(name: str, seed: int, R: dict, grid: Grid | None, meta: dict, max_ep: int = 8, bs: int = 1024) -> dict:
    path = CACHE / f"{name}_s{seed}.npz"
    mpath = MODELS_FWD / f"{name}_s{seed}.pt"
    if SPLIT == "fwd" and mpath.exists():
        return {}
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in ("cal", "test")}
    cfg = ARMS[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cols = (list(meta[cfg["tab"]]) if cfg.get("tab") else []) + (["tod_sin", "tod_cos"] if cfg.get("tod") else [])
    if cfg.get("tab_plac"):
        cols = [f"p_{c}" if c in meta["depth"] else c for c in cols]
    tod = lambda df: df.with_columns(tod_sin=(2 * math.pi * (pl.col("ts") % 86_400_000) / 86_400_000).sin(),  # noqa: E731
                                     tod_cos=(2 * math.pi * (pl.col("ts") % 86_400_000) / 86_400_000).cos())
    R = {k: tod(v) for k, v in R.items()}
    tr = R["train"]
    fit = tr.filter(pl.col("day").is_in(FIT_DAYS))
    val = tr.filter(pl.col("day").is_in(VAL_DAYS))
    Xf = fit.select(cols).to_numpy().astype(np.float32) if cols else np.zeros((fit.height, 0), np.float32)
    lo, hi = np.nanpercentile(Xf, 0.5, 0), np.nanpercentile(Xf, 99.5, 0)
    clipped = np.clip(Xf, lo, hi)
    mu, sd = np.nanmean(clipped, 0), np.nanstd(clipped, 0) + 1e-6

    def tab(df):
        if not cols:  # raw-book-only arms (DeepLOB): polars select([]) would return zero rows
            return torch.zeros(df.height, 0, device=dev)
        a = (np.clip(df.select(cols).to_numpy().astype(np.float32), lo, hi) - mu) / sd
        return torch.tensor(np.nan_to_num(a), device=dev)

    parts = {"fit": fit, "val": val, **{k: R[k] for k in ("cal", "test") if R[k].height}}
    TB = {k: tab(v) for k, v in parts.items()}
    Z = {k: torch.tensor(np.clip(v["z"].to_numpy(), -50, 50).astype(np.float32), device=dev) for k, v in parts.items()}
    G = {k: gidx(v) for k, v in parts.items()} if cfg.get("seq") else None
    TL, drop = cfg.get("T", T), tuple(cfg.get("drop", ()))
    net = Net(len(cols), bool(cfg.get("seq")), cfg.get("enc", "tf"), d=cfg.get("d", 64), layers=cfg.get("layers", 3),
              length=TL).to(dev)
    enc_lr = 1e-3
    if cfg.get("pretrain"):
        net.enc.load_state_dict(pretrain(cfg["pretrain"], grid, seed=seed if cfg.get("per_seed") else 0))
        enc_lr = 3e-4
    groups = [{"params": [p for n, p in net.named_parameters() if not n.startswith("enc.")], "lr": 1e-3}]
    if net.enc is not None:
        groups.append({"params": net.enc.parameters(), "lr": enc_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    def predict(k: str) -> torch.Tensor:
        net.eval()
        out = []
        with torch.no_grad():
            eb = max(256, 4096 * T // max(TL, T))  # eval batch shrinks for long windows (memory only)
            for i in range(0, len(Z[k]), eb):
                sl = slice(i, i + eb)
                x = grid.windows(G[k][sl], cfg["seq"], length=TL, drop=drop) if G else None
                out.append(net(TB[k][sl], x))
        net.train()
        return torch.cat(out)

    best, best_state, bad = float("inf"), None, 0
    t0 = time.perf_counter()
    n = len(Z["fit"])
    for ep in range(max_ep):
        perm = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]
            x = grid.windows(G["fit"][b], cfg["seq"], length=TL, drop=drop) if G else None
            loss = pinball_t(Z["fit"][b], net(TB["fit"][b], x))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        v = pinball_t(Z["val"], predict("val")).item()
        print(f"{name} s{seed} ep{ep} val {v:.5f} {time.perf_counter() - t0:.0f}s", flush=True)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break
    net.load_state_dict(best_state)
    if SPLIT == "fwd":  # E19: freeze weights and every normalisation statistic; no forecasts here
        MODELS_FWD.mkdir(parents=True, exist_ok=True)
        torch.save({"arm": name, "seed": seed, "cfg": cfg, "cols": cols, "lo": lo, "hi": hi, "mu": mu, "sd": sd,
                    "grid_mu": grid.mu.cpu() if G else None, "grid_sd": grid.sd.cpu() if G else None,
                    "val": best, "state": {k: v.cpu() for k, v in best_state.items()}}, mpath)
        print(f"saved {mpath}", flush=True)
        return {}
    preds = {k: predict(k).cpu().numpy() for k in ("cal", "test")}
    np.savez(path, **preds, val=best)
    return preds


def fit_gbdt(m: str, seed: int, R: dict, meta: dict) -> None:
    """LightGBM comparators on the same rows (E08 settings): B1, B2n, and B2n-p (previous-day depth)."""
    from valleycast.gbdt import fit_quantiles, predict as gpredict
    path = CACHE / f"gbdt_{m}_s{seed}.npz"
    if path.exists():
        return
    cols = list(meta["B1" if m == "B1" else "B2n"])
    use = (lambda df: df.drop(meta["depth"]).rename({f"p_{c}": c for c in meta["depth"]})) if m == "B2n-p" else (lambda df: df)  # noqa: E731
    tr = use(R["train"])
    t0 = time.perf_counter()
    bs = fit_quantiles(tr.filter(pl.col("day").is_in(FIT_DAYS)), tr.filter(pl.col("day").is_in(VAL_DAYS)),
                       cols, "z", QUANTILES, seed=seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: gpredict(bs, use(R[k]), cols) for k in ("cal", "test")})
    print(f"gbdt_{m} s{seed} fit {time.perf_counter() - t0:.0f}s iters {[b.best_iteration for b in bs]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--no-summary", action="store_true", help="cluster runs: forecasts only (summary needs E08 caches)")
    ap.add_argument("--split", choices=list(SPLITS), default="r")
    ap.add_argument("--gbdt", nargs="*", default=[], help="LightGBM comparators to fit on these rows: B1 B2n B2n-p")
    ap.add_argument("--rows-only", action="store_true", help="build the row cache and exit")
    args = ap.parse_args()
    configure(args.split)
    torch.set_num_threads(4)
    R = rows()
    meta = json.loads((CACHE / "rows_meta.json").read_text())
    if args.rows_only:
        print({k: v.height for k, v in R.items()})
        return
    for s in args.seeds:
        for m in args.gbdt:
            fit_gbdt(m, s, R, meta)
    need_grid = any(ARMS[a].get("seq") for a in args.arms)
    if not args.arms:
        need_grid = False
    grid = Grid(load_grid()) if need_grid else None
    print({k: v.height for k, v in R.items()}, "device", dev, flush=True)
    for s in args.seeds:
        for a in args.arms:
            fit_arm(a, s, R, grid, meta)
    if not args.no_summary:
        summarize(R)


def summarize(R: dict) -> None:
    te = R["test"]
    y, sig, days = te["y"].to_numpy(), te["sigma"].to_numpy(), te["day"].to_numpy()
    order = sorted(set(days.tolist()))
    L = {}
    for m in ("B1", "B2n", "B2n-p"):  # split R: E08 GBDT 10-seed ensembles; main: fit_gbdt seeds; same rows
        fs = ([f"data/forecasts/e08/{m}_s{s}.npz" for s in range(10)] if SPLIT == "r"
              else sorted(CACHE.glob(f"gbdt_{m}_s*.npz")))
        if fs:
            q = np.mean([np.sort(np.load(f)["test"], 1) for f in fs], 0)
            L[f"gbdt_{m}"] = e08.per_day_loss(y, q * sig[:, None], days, order)
    seeds_done = {}
    for a in ARMS:
        fs = sorted(CACHE.glob(f"{a}_s*.npz"))
        if not fs:
            continue
        q = np.mean([np.sort(np.load(f)["test"], 1) for f in fs], 0)  # seed ensemble
        L[a] = e08.per_day_loss(y, q * sig[:, None], days, order)
        seeds_done[a] = len(fs)
    zq = np.quantile(R["train"]["z"].to_numpy(), QUANTILES)
    L["B0v"] = e08.per_day_loss(y, sig[:, None] * zq, days, order)
    pairs = [(a, "B0v") for a in L if a != "B0v"] + [(a, "gbdt_B1") for a in seeds_done] + [
        ("mlp_B2n", "mlp_B1"), ("mlp_B2n", "mlp_B2n-p"), ("hyb_full", "hyb_L1"), ("hyb_full", "hyb_plac"),
        ("hyb_L1", "mlp_B1"), ("hyb_mae", "hyb_full"), ("hyb_causal", "hyb_full"), ("gbdt_B2n", "gbdt_B1"),
        ("hyb_full", "gbdt_B2n"), ("hyb_plac", "hyb_L1"), ("hyb_L1_tod", "hyb_L1"), ("hyb_plac_tod", "hyb_L1_tod"),
        ("hyb_full_tod", "hyb_plac_tod"), ("hyb_full_tod", "hyb_L1_tod"), ("mlp_B1_tod", "mlp_B1"),
        ("hyb_full_tod", "gbdt_B2n"), ("gbdt_B2n", "gbdt_B2n-p"), ("dlob_full", "dlob_touch"), ("dlob_full", "dlob_plac"),
        ("dlob_plac", "dlob_touch"), ("dlob_full", "gbdt_B2n"), ("hyb_full", "dlob_full")]
    for _s in ("T1", "T20", "T300", "d32", "d128", "notr"):  # E17: depth gain per setting, setting vs default
        pairs += [(f"hyb_full_{_s}", f"hyb_L1_{_s}"), (f"hyb_full_{_s}", "hyb_full"), (f"hyb_L1_{_s}", "hyb_L1")]
    res = {"meta": {"experiment": "e14_seq", "exploratory": True, "split": SPLIT, "seeds_per_arm": seeds_done,
                    "T_steps": T, "rows_test": te.height},
           "pinball": {k: float(v.mean()) for k, v in L.items()},
           "pairs": {f"{a} vs {b}": e08.day_boot(L[a], L[b]) for a, b in pairs if a in L and b in L}}
    if SPLIT == "main":  # prereg docs/prereg/2026-12-13-e14-main.md: M1-M4, pass = lower bound > 0 and >= 60 % days; Holm
        reg = {"M1 hyb_full vs hyb_plac": ("hyb_full", "hyb_plac"), "M2 hyb_full vs gbdt_B2n": ("hyb_full", "gbdt_B2n"),
               "M3 hyb_L1 vs mlp_B1": ("hyb_L1", "mlp_B1"), "M4 hyb_full vs hyb_L1": ("hyb_full", "hyb_L1")}
        idx = np.random.default_rng(0).integers(0, len(order), (4000, len(order)))
        tests = {}
        for n, (a, b) in reg.items():
            r = e08.day_boot(L[a], L[b])
            r["p_one_sided"] = float(np.mean(1 - L[a][idx].mean(1) / L[b][idx].mean(1) <= 0))
            r["pass"] = e08.ok(r)
            tests[n] = r
        ranked = sorted(tests, key=lambda n: tests[n]["p_one_sided"])
        for i, n in enumerate(ranked):
            tests[n]["holm_reject"] = bool(all(tests[x]["holm_reject"] for x in ranked[:i])
                                           and tests[n]["p_one_sided"] <= 0.05 / (len(ranked) - i))
        res["registered"] = tests
    (OUT / ("e14_seq.json" if SPLIT == "r" else f"e14_seq_{SPLIT}.json")).write_text(json.dumps(res, indent=1) + "\n")
    for k, r in res["pairs"].items():
        print(f"{k}: {100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] {r['days_better']}/{r['days']}")
    for k, r in res.get("registered", {}).items():
        print(f"REG {k}: {100 * r['skill']:+.3f}% [{100 * r['ci95'][0]:+.3f}, {100 * r['ci95'][1]:+.3f}] "
              f"{r['days_better']}/{r['days']} p={r['p_one_sided']:.4f} pass={r['pass']} holm={r['holm_reject']}")


if __name__ == "__main__":
    main()
