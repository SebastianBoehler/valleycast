# Pre-registration: where does the 5 s skill come from, and is the depth gain above training noise? (E08)

Written 2026-12-12 in response to the two referee reports in `docs/review/`, before any E08
model was fitted. **This is not a blind test.** E04's R-split results (B1 +6.25 % vs B0v,
B2n +0.146 % vs B1) have been seen. E08 asks whether those numbers survive the controls the
referees asked for. Decision rules are fixed here, so the conclusions cannot be chosen after the
fact.

## Data, rows, settings
Split R (train 2026-09-01 … 09-28, last 5 train days for early stopping; calibration 09-29 …
10-03; test 10-04 … 10-26). E04 features, shared scoring origins, E04 validity mask, target
z = y / σ, LightGBM settings and deciles are all unchanged. Raw forecasts are primary.

## A. Training noise (seed variance)
Models B1, B2n and B2n-p are each fitted with LightGBM `seed` ∈ {0, …, 9}. The seed sets the
bagging and feature-fraction draws; early stopping is kept, because it is part of the pipeline.
B2n-p is the placebo: B2n's depth columns taken from the *previous calendar day* at the same time
of day. The donor never wraps around: the first test day takes its donor from the last
calibration day. This corrects E04's placebo, which was cyclic within a partition.
- **Seed × day bootstrap:** each replicate resamples the 23 test days and draws one seed per model
  independently (4000 replicates).
- **Rule D1 (depth above training noise):** B2n vs B1 has a seed × day 2.5 % quantile > 0
  **and** at least 9 of the 10 same-seed pairs are positive.
- **Rule D2 (depth beats its placebo):** the same rule for B2n vs B2n-p.
- Also reported: the 10-seed ensemble (mean quantiles) with a day bootstrap and a
  consecutive-day block bootstrap (block length 3), and the per-seed spread.

## B. Scale vs direction
On B1 (seed-0) and the same rows:
- **B0s** (E02's scale-only model): zero median and symmetric widths from |z|-quantile GBDTs on
  scale features.
- **B1-scale:** B1's deciles minus B1's median (B1's shape, no location).
- **B1-loc:** B0v's deciles centred on zero, shifted by B1's median (B1's location, B0v's shape).
- Reported for B0v, B0s, B1-scale, B1-loc and B1: pinball, q50 loss, width, 80 % coverage and
  per-decile losses. Also the correlation of B1's median with y, and sign accuracy where
  |median| > 0.1 σ.
- **Rule S:** we call the headline "mostly scale" if B1-scale captures ≥ 2/3 of B1's skill over
  B0v. Otherwise we call it "location matters".

## C. Stale-quote catch-up
Book pushes arrive about every 100 ms. Part of a 5 s change may be the next push revealing a move
that had already happened.
- **Late target:** y_late = 1e4 · (mid(t + 5 s) − mid(t + 250 ms)) / mid(t). Inputs stay frozen
  at t. B1 and B2n are refitted on z_late = y_late / σ; B0v_late uses the train deciles of z_late.
- **Early target:** y_early = 1e4 · (mid(t + 250 ms) − mid(t)) / mid(t), with B1 refitted on it.
- **Rule C:** the 5 s skill is "mostly stale-quote catch-up" if B1_late vs B0v_late keeps
  < 1/3 of B1's skill vs B0v. Depth survives catch-up if B2n_late beats B1_late under E04's rule
  (lower 95 % day-bootstrap bound > 0 and better on ≥ 60 % of days).
- Also reported: B1 vs B0v and B2n vs B1 by book-age bucket (0–25, 25–50, 50–100, 100–250,
  > 250 ms).

All three parts run in `experiments/e08_decomposition.py`, which writes
`results/e08_decomposition.json`.
