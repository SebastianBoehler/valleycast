"""Zero-shot time-series foundation-model forecasters on the 1 s mid series.

Every runner gets the same inputs: for each forecast origin t (a valid grid second), the
last `context` mid prices up to and including t. Each returns deciles 0.1..0.9 of the mid at
t + h, which we convert to a bp change relative to mid(t).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from .metrics import QUANTILES


@dataclass
class Origins:
    day: np.ndarray       # (n,) str
    ts: np.ndarray        # (n,) int64
    context: np.ndarray   # (n, C) float64 mid prices, last element = mid(t)
    y: np.ndarray         # (n,) bp change at horizon
    row: np.ndarray       # (n,) row index into the day frame


def make_origins(df: pl.DataFrame, context: int, horizon_s: int, stride: int, offset: int = 0) -> Origins:
    """Origins every `stride` seconds on valid rows, contexts never crossing a day."""
    days, tss, ctxs, ys, rows = [], [], [], [], []
    for (day,), g in df.group_by("day", maintain_order=True):
        mid = g["mid"].to_numpy()
        valid = g["valid"].to_numpy()
        y = g[f"y_{horizon_s}s"].to_numpy()
        ts = g["ts"].to_numpy()
        idx = np.arange(context - 1 + offset, len(g), stride)
        idx = idx[valid[idx] & np.isfinite(y[idx])]
        win = np.lib.stride_tricks.sliding_window_view(mid, context)[idx - context + 1]
        ok = np.isfinite(win).all(1)
        idx, win = idx[ok], win[ok]
        days.append(np.full(len(idx), day)); tss.append(ts[idx]); ctxs.append(win)
        ys.append(y[idx]); rows.append(idx)
    return Origins(np.concatenate(days), np.concatenate(tss), np.concatenate(ctxs),
                   np.concatenate(ys), np.concatenate(rows))


def _to_bp(q_price: np.ndarray, last: np.ndarray) -> np.ndarray:
    return 1e4 * (q_price - last[:, None]) / last[:, None]


def _device(float64: bool = False) -> str:
    """CUDA first (cluster runs), then MPS unless the model needs float64 (MPS lacks it), else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() and not float64 else "cpu"


class Chronos2:
    name = "Chronos-2"

    def __init__(self, repo: str = "amazon/chronos-2", device: str | None = None, batch: int = 256):
        from chronos import Chronos2Pipeline

        self.pipe = Chronos2Pipeline.from_pretrained(repo, device_map=device or _device())
        self.batch = batch

    def predict(self, ctx: np.ndarray, h: int, covs: dict[str, np.ndarray] | None = None) -> np.ndarray:
        out = []
        for i in range(0, len(ctx), self.batch):
            if covs:
                x = _dict_inputs(ctx, covs, i, min(i + self.batch, len(ctx)))
            else:
                x = ctx[i:i + self.batch, None, :].astype(np.float32)
            q, _ = self.pipe.predict_quantiles(x, prediction_length=h, quantile_levels=list(QUANTILES),
                                               cross_learning=False)
            out.append(np.stack([qi[0, h - 1].float().cpu().numpy() for qi in q]))
        return np.concatenate(out)


def _dict_inputs(target: np.ndarray, covs: dict[str, np.ndarray] | None, lo: int, hi: int) -> list[dict]:
    out = []
    for i in range(lo, hi):
        d = {"target": target[i].astype(np.float32)}
        if covs:
            d["past_covariates"] = {k: v[i].astype(np.float32) for k, v in covs.items()}
        out.append(d)
    return out


class TimesFM25:
    name = "TimesFM-2.5"

    def __init__(self, repo: str = "google/timesfm-2.5-200m-pytorch", context: int = 1024, batch: int = 256,
                 positive: bool = True):
        import timesfm

        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(repo)
        self.model.compile(timesfm.ForecastConfig(
            max_context=context, max_horizon=128, normalize_inputs=True, per_core_batch_size=batch,
            use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=positive, fix_quantile_crossing=True,  # positive=False for returns
        ))

    def predict(self, ctx: np.ndarray, h: int) -> np.ndarray:
        _, q = self.model.forecast(horizon=h, inputs=list(ctx.astype(np.float32)))
        return np.asarray(q)[:, h - 1, 1:10]  # index 0 is the mean


class TiRex:
    name = "TiRex"

    def __init__(self, repo: str = "NX-AI/TiRex", device: str | None = None, batch: int = 512):
        from tirex import load_model

        self.model = load_model(repo, device=device or _device(float64=True))
        self.batch = batch

    def predict(self, ctx: np.ndarray, h: int) -> np.ndarray:
        q, _ = self.model.forecast(context=torch.tensor(ctx, dtype=torch.float32), prediction_length=h,
                                   batch_size=self.batch, output_type="numpy")
        return np.asarray(q)[:, h - 1, :]


class Chronos3:
    """Chronos-3. cross_learning MUST be off: origins in a batch overlap in time, so attending
    across them would leak the future of earlier origins into their forecasts."""

    def __init__(self, size: str = "small", device: str | None = None, batch: int = 256):
        from chronos import Chronos3Pipeline

        self.name = f"Chronos-3-{size}"
        self.pipe = Chronos3Pipeline.from_pretrained(f"amazon/chronos-3-{size}", device_map=device or _device(float64=True))
        self.batch = batch

    def predict(self, ctx: np.ndarray, h: int, covs: dict[str, np.ndarray] | None = None) -> np.ndarray:
        out = []
        for i in range(0, len(ctx), self.batch):
            if covs:
                x = _dict_inputs(ctx, covs, i, min(i + self.batch, len(ctx)))
            else:
                x = ctx[i:i + self.batch, None, :].astype(np.float32)
            q, _ = self.pipe.predict_quantiles(
                x, prediction_length=h, quantile_levels=list(QUANTILES),
                cross_learning=False, clip_nonnegative=False, snap_integers=False,
            )
            out.append(np.stack([qi[0, h - 1].float().cpu().numpy() for qi in q]))
        return np.concatenate(out)


RUNNERS = {
    "chronos2": Chronos2,
    "chronos3_small": lambda **kw: Chronos3("small", **kw),
    "chronos3_base": lambda **kw: Chronos3("base", **kw),
    "timesfm25": TimesFM25,
    "tirex": TiRex,
}
RUNNER_NAMES = {"chronos2": "Chronos-2", "chronos3_small": "Chronos-3-small", "chronos3_base": "Chronos-3-base",
                "timesfm25": "TimesFM-2.5", "tirex": "TiRex"}


def run(runner, origins: Origins, h: int, chunk: int = 4096) -> tuple[np.ndarray, float]:
    """Returns (deciles in bp, mean seconds per series)."""
    qs, t0 = [], time.perf_counter()
    for i in range(0, len(origins.y), chunk):
        qp = runner.predict(origins.context[i:i + chunk], h)
        qs.append(_to_bp(qp, origins.context[i:i + chunk, -1]))
    dt = time.perf_counter() - t0
    return np.concatenate(qs), dt / max(len(origins.y), 1)
