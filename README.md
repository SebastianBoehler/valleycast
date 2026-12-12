# valleycast

![Order-book valley viewer, paused with the B0 forecast whisker for mid at t+5 s](docs/img/valley-paused-forecast.png)

<sub>[viz/](viz/README.md): cumulative bid/ask depth at 100 ms on an absolute price axis (top), depth heatmap with exact top-10 levels (bottom). Violet = model forecast for t+5 s, red = what happened ([revealed](docs/img/valley-revealed.png), [playing](docs/img/valley-playing.png)).</sub>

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
| B3 | published baseline (TLOB repo) retrained on the same data, target, days | external comparator |

B1 and B2 share the model family, training budget, calibration and test days, so any gap
between them is attributable to the deeper-book information. Then and only then do we try
bigger models.

**Target:** mid-price change (in bp) 5 clock-seconds ahead of the forecast time. Outputs are
quantiles (5/10/25/50/75/90/95).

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

## Status

See [docs/plan.md](docs/plan.md) for milestones and [docs/log.md](docs/log.md) for results as
they come in.

## References

- TLOB, Berti & Kasneci 2025 — [paper](https://arxiv.org/html/2502.15757v3) · [code](https://github.com/LeonardoBerti00/TLOB).
  Its F1 is for direction labels on Binance perpetuals with row-based horizons; not directly
  comparable to a 5 s spot quantile forecast. We retrain it on our setup.
- UQ-LOB (2026) — [arXiv:2609.31491](https://arxiv.org/abs/2609.31491). Distributional
  short-horizon crypto forecasts; we borrow its calibration-on-resolved-outcomes protocol.
- Xu, Gould & Howison, Multi-Level Order-Flow Imbalance — [arXiv:1907.06230](https://arxiv.org/abs/1907.06230).
  Contemporaneous stock results; predictive value for future BTC moves is what we test.
