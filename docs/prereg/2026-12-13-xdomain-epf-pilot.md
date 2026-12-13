# Pre-registration: E25 pilot — attribution controls on day-ahead electricity prices (EPF)

Registered 2026-12-13, before any E25 fit. Context: `docs/review/2026-12-13-novelty-synthesis.md`
(research-gap check) and `docs/method-note.md`. Script: `experiments/e25_epf_pilot.py`.

## Purpose (go / no-go for a cross-domain paper)
Test, on a second real-data domain whose covariates are known to matter, whether:
- the choice of control (removal, inference-time shuffle, placebo refits at different lags)
  changes the measured value of an input family; and
- the diagnostics of `docs/method-note.md` flag the controls that mislead.

## Data
The open EPF benchmark (Lago et al. 2021; Zenodo record 4624805; SHA-256 in
`data/xdomain/epf/SHA256SUMS`): NP, PJM, FR, BE, DE. Each has 6 years of hourly day-ahead prices
and two day-ahead exogenous forecasts, available before the auction, for the delivery day.
Standard split: the last 728 days are the test; the 182 days before them are validation; the
rest are training.

## Task and features
- One row per (delivery day d, hour h). Target: price(d, h). Loss: absolute error (median
  forecast). Score: MAE per day, then a mean over days.
- Base inputs W:
  - price at (d−1, h), (d−2, h), (d−3, h) and (d−7, h);
  - the d−1 daily mean, min and max price;
  - hour and day of week.
- Family Xk, for each exogenous series k ∈ {1, 2}:
  - Xk at (d, h), (d−1, h) and (d−7, h);
  - the daily mean of Xk on d.
- No input uses information unavailable at the day-ahead auction of d−1.

## Learners
- **GBDT:** LightGBM L1 objective; 0.05 learning rate; 31 leaves; early stopping on
  validation; seeds 0–4.
- **LEAR-style:** one Lasso per hour on standardised inputs, α chosen on validation;
  deterministic, so one fit.

## Arms per family Xk (all refit unless stated)
- `full`: all inputs real.
- `rem`: Xk removed.
- `shuf`: the `full` model, with Xk replaced at test time by its lag-1 donor (permute-and-predict,
  no refit).
- `lagL`, L ∈ {1, 7, 364}: Xk taken from day d − L at the same hour, in training, validation
  and test alike.
- `far`: Xk from a day drawn at random among days d − 400 to d − 60 that are not a multiple of
  7 days before d (seed 0); same draw for all learners.
- Other-family inputs stay real.

## Contrasts and diagnostics
- Value of Xk under control c: 1 − MAE(full) / MAE(c). Moving-block day bootstrap (block 7,
  4000 draws, seed 0); GBDT losses are averaged over seeds.
- Donor information Ĝ(c) = 1 − MAE(c) / MAE(rem), in each learner.
- Detectability: a binary LightGBM separating (W, Xk) from (W, X̃k) per donor; AUC on test days.

## Registered expectations (from the method note; not tuned on these data)
- **P1:** `rem` gives a positive value for every market × family × learner.
- **P2:** `lag7` and `lag364` understate relative to `rem` (Ĝ > 0) wherever Xk is weekly or
  yearly seasonal. The method note predicts this failure mode.
- **P3:** `shuf` overstates relative to `rem` in GBDT (extrapolation; Hooker et al.).
- **P4:** across the 5 × 2 × 2 cells, the cells where |value(lag) − value(rem)| is largest also
  have the largest Ĝ in the other learner, i.e. the diagnostic generalises across learners.
  Spearman correlation > 0 with a bootstrap interval excluding 0.

## Go / no-go
Go for the cross-domain paper (E25 full) if **at least one** holds:
- some control reverses or halves the sign or size of a family's value in ≥ 3 of the 10
  market × family cells;
- P4 holds.

Otherwise the paper stays finance-focused, and this pilot is reported as a boundary case for the
placebo: it is invalid for seasonal covariates, and the diagnostics say so.
