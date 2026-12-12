# Pre-registration: does contemporaneous depth help? (replication on untouched days)

Written and committed **before** downloading or looking at any of the replication data
(2026-09-01 … 2026-10-26) or 2026-12-11. What we had already seen: E01, E02 and the E02
placebo on the original split (train Oct 27 – Nov 23, calib Nov 24–28, test Nov 29 – Dec 10).

## Why
E02's B2-over-B1 gain (+0.06–0.08 % pinball) did not survive a placebo: B2 trained on the
*previous day's* depth matched it. The only remaining signal was post-hoc: on calm days real
depth beat placebo depth by +0.07–0.09 %. Absolute depth levels plausibly proxy the regime, so
we also test depth features that cannot carry level information.

## Data and splits (fixed now)
- **Replication split R** (all untouched): train 2026-09-01 … 09-28 (28 days; last 5 for early
  stopping), calibration 09-29 … 10-03 (5), test 10-04 … 10-26 (23 days).
- **Forward day F**: 2026-12-11, scored with models trained on the original split. Descriptive
  only (one day cannot test anything); more forward days are added as Bybit publishes them.
- Same pipeline, origins (one per 5 s block, 100 ms phase cycling), masking, target
  z = y / σ (σ = causal 300 s realized vol × √5), LightGBM settings (lr 0.1, 63 leaves,
  min 1000/leaf, early stopping 100, cap 2000), deciles, pinball loss in bp.

## Models
- **B0v**: vol-scaled no-change. **B1**: 32 top-of-book features (unchanged from E02).
- **B2**: B1 + the 44 E02 depth features (unchanged).
- **B2n** (new, defined in `src/valleycast/features.py::DEPTH_NORMALIZED`): B1 + depth features that
  are scale-free and carry no absolute size or reach: level imbalances 2–5, cumulative
  imbalances through levels 2/3/5/10, band imbalances 1/2/5 bp, level-2 gaps in ticks,
  multi-level OFI (levels 2–5) over 1/5/30 s divided by current top-5 depth, relative change of
  5 bp band depth per side over 1/5/30 s, change of 5 bp band imbalance over 1/5/30 s.
- **Placebos** B2-p and B2n-p: depth-only columns replaced by the previous day's values at the
  same origin index (cyclic within each split), in train, calibration and test.

## Hypotheses and decision rules (raw variant primary, calibrated reported alongside)
Skill = 1 − mean daily pinball(model) / mean daily pinball(reference). CI = 95 % day-block
bootstrap (4000 resamples, seed 0) over test days.

- **H0 (replicates main finding)**: B1 beats B0v by ≥ 1 % on R with CI > 0.
- **H1 (normalized depth, primary)**: on R, B2n beats B1 **and** B2n beats B2n-p, both with
  CI lower bound > 0 and better on ≥ 60 % of test days. Only if both hold do we say
  "contemporaneous depth adds information"; "material" additionally needs ≥ 1 % over B1.
- **H2 (calm-day effect of E02 features)**: on R calm days, B2 beats B2-p with CI > 0.
  Calm day := daily std of the 5 s mid change ≤ 2 × the median daily std of the R training days
  (computed once, before scoring models).
- Anything else we look at is exploratory and labelled as such.

## What would change our plan
- H1 holds → depth features move into the neural (B3/TCN) phase with the placebo kept as a gate.
- H1 fails and H2 fails → report depth as "no detectable contemporaneous value at 5 s on this
  venue/feed" and focus the deployable model on scale/top-of-book (quote width / pull filter).
