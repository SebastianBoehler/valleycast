# Pre-registration: E3 foundation-model panel on the shared origins

Written and committed before any E3 forecast was run. Already seen: E01 (zero-shot TSFMs on the
1 s grid of the original split, all lost to vol-scaled no-change by 0.6–1.1 %), E02, E04.

## Question
Does any time-series foundation model, zero-shot or given order-book covariates, forecast the
5 s BTCUSDT mid change better than the small LightGBM models (B1 top of book, B2n scale-free
depth) on the same origins?

## Data and origins (fixed now)
- Replication split R: calibration 2026-09-29 … 10-03 (5 days), test 2026-10-04 … 10-26 (23 days).
- Origins: every 8th shared E04 scoring origin (one per 40 s, 100 ms phase cycling), valid
  under the E04 mask, at least 1 300 s after 00:00 UTC so every context fits inside the day.
  All models are scored on exactly these origins.
- Context series are as-of the origin on a 100 ms grid built from the same update-anchored
  pipeline (`features.build_from`), so nothing after the origin is used.

## Inputs
- `level`: 512 one-second mid prices ending at t; forecast 5 steps, score step 5.
- `ret5`: 256 non-overlapping 5 s log returns (bp) ending at t; forecast 1 step.
- `cov-b1`: `ret5` target with 128 steps of 7 top-of-book past covariates on the same 5 s grid
  (l1_imb, ofi0_5s, tsv_5s, tn_5s, rv_30s, l1_log_bid, l1_log_ask). Chronos-2 / Chronos-3 only.
- `cov-b2n`: `cov-b1` plus 4 scale-free depth covariates (cum_imb_l5, band_imb_5bp,
  n_band5_imb_chg_5s, n_ofi1_5s).

Models: Chronos-2, Chronos-3-small, Chronos-3-base, TimesFM-2.5, TiRex (Chronos-3 always with
`cross_learning=False`). Comparators: B0v, B1, B2n — the E04 R-split models, unchanged.

## Scoring
Pinball loss on deciles in bp. Primary: raw forecasts. Secondary: frozen per-level conformal
scale from the calibration days; rolling scale refitted each test day on the 5 preceding days.
Paired day-block bootstrap (4 000 draws, seed 0).

## Claims
- **TSFM beats X** only if the lower 95 % bound of skill vs X is > 0 after Holm adjustment over
  all TSFM configurations, and it is better on ≥ 60 % of test days.
- **Beat claim (plan E3)** requires that against the strongest comparator, with skill ≥ 1 %, and
  confirmation on forward days after 2026-12-10 before it is published as such.
- If no configuration beats B1, we report that the 5 s problem is dominated by microstructure
  features a foundation model does not see, and quantify the gap.
