# Pre-registration: cross-symbol universality and tick size (E10)

Written 2026-12-12, before any model was fitted on any symbol other than BTCUSDT. For the four
new symbols only a one-day profile (tick, spread, activity on 2026-09-15) has been looked at.

## Questions
1. **Pooling:** does one model trained on five spot pairs forecast each pair better than a model
   trained on that pair alone?
2. **Universality:** does a model that never saw a pair (leave-one-symbol-out) keep most of that
   pair's own-model skill? This is Sirignano & Cont's universality question, asked here for 5 s
   crypto quantile forecasts.
3. **Tick size:** does the placebo-controlled value of depth change with relative tick size?

## Data
Bybit spot ob200 and trades, split R days (train 2026-09-01 … 09-28, last 5 train days for early
stopping; test 2026-10-04 … 10-26), for five symbols:

| Symbol | Price (09-15) | Relative tick |
|---|---|---|
| BTCUSDT | 77k | 0.013 bp |
| ETHUSDT | 2.5k | 0.04 bp |
| SOLUSDT | — | to be measured |
| DOGEUSDT | — | to be measured |
| ADAUSDT | 0.20 | 4.9 bp |

Books are replayed with the C++ engine. It matches the Python replay bit for bit: E05, and all
58 columns on BTCUSDT 2026-10-04. The tick is the smallest positive spread on a symbol's first day.

## Rows
E04 features and origins (2 s train grid, 5 s shared scoring origins) and the target z = y / σ.
The stall rule changes for every symbol, BTC included. The 1 s silence rule was built for BTC,
and on less active pairs silence is normal. An event is **bad** if it is a reset, an update-id
gap, or a book silence > 1 s with at least one trade printed inside it: a trade must change the
book, so a silent book during trades is stale. A row is valid if there is no bad event in
[t − 60 s, t + 5 s]. Per-symbol valid shares are reported.

## Features for pooling
Pooled models need comparable inputs. Absolute-size features (log level-1 sizes, OFI, signed and
total trade volume, level-1 size changes, trade counts) are divided by that symbol's train-day
median of |feature|; log sizes have the median subtracted instead. This uses no target data.
Trees are invariant to per-feature monotone rescaling, so per-symbol models are unaffected. The
pooled model gets no symbol identifier.

## Models (LightGBM as E04, raw deciles)
- **Per symbol s:** B0v_s, B1_s, B2n_s, and B2n-p_s, where depth comes from the previous calendar
  day at the same time of day and never wraps around.
- **Pooled:** B1_pool and B2n_pool, trained on all five symbols' train rows.
- **Leave-one-symbol-out:** B1_loso(s) and B2n_loso(s), trained on the other four.

## Hypotheses (day bootstrap paired across symbols; test days are shared)
- **U1 (pooling helps):** mean over symbols of skill(B1_pool vs B1_s) has a lower 95 % bound > 0.
  Per-symbol skills are reported.
- **U2 (universality):** mean over symbols of skill(B1_loso vs B0v) ÷ skill(B1_s vs B0v) ≥ 0.9.
  Reported with a bootstrap interval; U2 holds if its lower bound ≥ 0.8.
- **T1 (depth by tick, descriptive):** per symbol, B2n vs B1 and B2n vs B2n-p with day-bootstrap
  intervals, plotted against log relative tick. With five symbols this is descriptive. We report
  the sign pattern and do not fit a law.
- Secondary: B2n_pool vs B2n_s; per-symbol B1 vs B0v; valid shares; skill per symbol vs activity.
