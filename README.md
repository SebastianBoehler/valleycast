# valleycast

![Order-book valley viewer, paused with the B0 forecast whisker for mid at t+5 s](docs/img/valley-paused-forecast.png)

<sub>[Viewer](viz/README.md) · Bid and ask depth at 100 ms above, mid-price and depth heatmap below. The violet whisker forecasts the mid five seconds ahead. [Reveal](docs/img/valley-revealed.png) shows the realised path. [Playback](docs/img/valley-playing.png)</sub>

**Does the shape and recent movement of deeper order-book liquidity tell us anything about
the next BTC mid-price move that recent prices and the best quotes don't already tell us?**

Stack cumulative bid and ask depth through time with an absolute price axis and you get two
rising walls with the mid-price snaking along the valley floor. valleycast pauses that valley
at any moment, shows a *probabilistic* forecast of where the mid could be 5 s later, then
reveals what happened. The valley is observed liquidity; the forecast band is a model's belief
about future price. The two are drawn so they can never be confused.

Inspiration: Steffen Lehmann's [order-book valley visualisation](https://proderivatives.com/blog/2021/5/24/experiments-in-data-visualization).

## Question and controlled comparison

| id | model input | role |
|----|-------------|------|
| B0 | none (no-change mid) + historical error quantiles | floor |
| B1 | recent mid returns, spread, best-quote sizes, top-of-book order-flow imbalance | **control** |
| B2 | B1 + levels 1–10 depth, multi-level OFI, depth-band shape/changes | **treatment** |
| B3 | published baseline: DeepLOB (Zhang et al. 2019) with a quantile head, trained on the same raw book, target and days | −0.22 % vs B1; depth vs placebo +0.27 % (E14, 3 seeds) |

B1 and B2 share the model family, training budget, calibration and test days, so any gap
between them is attributable to the deeper-book information. Then and only then do we try
bigger models.

**Target:** mid-price change (in bp) 5 clock-seconds ahead of the forecast time. Outputs are
the nine deciles q10 … q90 (the 80 % interval is [q10, q90]).

**Metrics:** pinball (quantile) loss, 80 % interval coverage and width, skill vs. B0/B1,
per-day breakdown (a gain must not come from one unusual day), and p99 latency from
receiving a book update to producing a forecast under bursty replay.

## Evaluation rules

- Features at time *t* use only messages with exchange `ts <= t`.
- Train / calibrate / test are whole UTC days in time order; calibration uses only outcomes
  that had already resolved before the test period starts (UQ-LOB style).
- Windows that overlap a snapshot reset, update-id gap, or feed stall (> 1 s) are excluded.
- No live orders in this phase. A robust forecasting signal motivates a separate execution
  study (fees, latency, queue position, adverse selection); it is not evidence of profit.

## Data

Bybit public historical data, free, consecutive days:

- spot `orderbook.200.BTCUSDT` archives (`quote-saver.bycsi.com`, ~70–170 MB/day zipped,
  snapshot + deltas pushed every ~100 ms, available from mid-2025),
- spot trades (`public.bybit.com/spot/BTCUSDT/`).

Caveats: pushes are conflated to ~100 ms; timestamps are exchange-side, so there are no
local receive times (Tardis `local_timestamp` would add that; its free tier covers the
first day of each month and can serve as a cross-check). RPI orders are excluded from
the public feed.

```sh
uv sync
uv run valleycast download 2026-12-01 2026-12-07   # -> data/raw/bybit_spot/BTCUSDT/<day>/
uv run valleycast replay 2026-12-02                # -> data/book/BTCUSDT/<day>.parquet + .qa.json
uv run pytest
```

## Results so far

Paper draft: [docs/writeup.md](docs/writeup.md). Every number comes from a committed script, under a
pre-registration in [docs/prereg/](docs/prereg/), and is logged in [docs/log.md](docs/log.md).
Split R is Sep–Oct 2026 (calm, 23 test days); the main split is Nov–Dec 2026 (crash, 12 test days).

| Question | Answer (pinball skill, 95 % day-bootstrap interval) |
|---|---|
| Does top of book beat a volatility-scaled random walk? | Yes. +6.3 % on R (23/23 days), +4.6 % against a recalibrated random walk, and +2.7 % in the crash (12/12). A scalar width explains 13 % of it; 42 % is symmetric shape and 58 % directional, carried by asymmetric deciles around the zero atom (Shapley over all orders, E14). |
| Is that skill stale-quote catch-up? | No. 82 % survives when the first 250 ms after the origin are cut from the target (E08). |
| Does deeper depth help beyond top of book? | A little, in calm markets. +0.24 % [+0.21, +0.27] with 10 seeds, 23/23 days, and the same margin over a previous-day placebo, which itself adds nothing. It holds against placebos lagged 5 min to 24 h, under a causal mask, under all 7 LightGBM settings tried and at every horizon from 1 to 30 s, largest near 5 s (E11, E17). In the crash period: +0.00 % (E04, E08). |
| Is that one model's quirk? | No. Depth vs placebo is +0.18 % to +0.33 % in GBDT, MLP, a raw-book transformer and DeepLOB. Zeroing DeepLOB's depth channels instead costs 3.1 %: removal ablations overstate depth tenfold (E14). |
| What beats hand features? | The raw 100 ms book grid: an MLP on B1 plus a causal transformer over it beats GBDT with depth by +0.43 % (23/23 days). Most of the gain is the last 100 ms frame of the touch and trades, not depth or history (E17-C). It replicates in the registered crash-period test (+0.21 %, 12/12 days), where depth adds nothing. DeepLOB is behind GBDT B1 in both periods; linear quantile regression recovers 42–58 % of B1's skill (E14, E15). |
| Is that BTC-specific? | No. It replicates with placebo control on ETH, SOL and DOGE, and reverses on ADA (4.4 bp tick) (E10). |
| Does one model work across symbols? | Not without help. Pooling hurts the large-tick pairs. Leave-one-symbol-out models keep 43–98 % of own-symbol skill, falling with tick size (E10). |
| Does the BTC perpetual lead spot? | Only within ≲ 100 ms, which exchange timestamps cannot separate from publication timing. At ≥ 250 ms it adds nothing beyond a strong spot model, and the 0 ms effect does not replicate in the crash (E07, E09). |
| Do time-series foundation models help? | Zero-shot on prices they lose to the random walk. On returns with order-book covariates the best (Chronos-3-base) beats it by +3.2 %, still 3.1 % behind B1 on every test day. LoRA, full fine-tuning, 1 s inputs and known-future covariates do not close the gap (E01, E03, E16). |
| Is it fast enough? | C++ book → B2n features → GBDT: p50 40 µs, p99 203 µs; bit-exact with Python (E05). |

**Pending:** two **forward tests** on the first 28
certified days from 2026-12-14, both registered before those days existed: depth in GBDT (E12,
models hashed and committed) and the raw-book hybrid (E19, models hashed before scoring). The soundness ledger is [docs/claims.md](docs/claims.md).

## References

- TLOB, Berti & Kasneci 2025 — [paper](https://arxiv.org/html/2502.15757v3) · [code](https://github.com/LeonardoBerti00/TLOB).
  Its F1 is for direction labels on Binance perpetuals with row-based horizons; not directly
  comparable to a 5 s spot quantile forecast. We retrain it on our setup.
- UQ-LOB (2026) — [arXiv:2609.31491](https://arxiv.org/abs/2609.31491). Distributional
  short-horizon crypto forecasts; we borrow its calibration-on-resolved-outcomes protocol.
- Xu, Gould & Howison, Multi-Level Order-Flow Imbalance — [arXiv:1907.06230](https://arxiv.org/abs/1907.06230).
  Contemporaneous stock results; predictive value for future BTC moves is what we test.
