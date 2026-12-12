# Pre-registration: what in "depth" carries the signal, and is the placebo the right null? (E11)

Written 2026-12-13, before any E11 model was fitted. **Not a blind test:** E04 and E08 results on
split R are known (B2n vs B1 +0.24 % with 10 seeds, +0.24 % vs the previous-day placebo). E11
answers three referee questions still open in `docs/review/synthesis.md`: Q5 (touch-equivalent
ablation), Q4 (within-day placebo lags) and the "eligibility at t" mask defect. The rules below are
fixed before fitting.

## Data, rows, settings
Split R, E04 features and origins, target z = y / σ, LightGBM settings and deciles as E08. Rows are
E08's rows (E04-valid and a book exists at t + 250 ms), so E08's cached seed-0…2 fits of B1 and B2n
are reused; the script asserts that the row counts match E08's.

## A. Which depth features carry the gain (Q5)
B2n adds 34 depth features to B1's 32. They split into two disjoint groups:
- **R (beyond the touch only, 18):** `lvl_imb_2…5`, `gap_{bid,ask}_l2_ticks` and the
  normalised multi-level OFI `n_ofi{1..4}_{1,5,30}s` (levels 2–5; normalised by top-5 size).
- **C (cumulative, includes level 1, 16):** `cum_imb_l{2,3,5,10}`, `band_imb_{1,2,5}bp` and
  `n_band5_*` changes.

A touch-equivalent control, **B1T**, adds 7 features computed only from level-1 data already in
B1: `l1_imb_chg_{1,5,30}s` (change of level-1 imbalance), `n_ofi0_{1,5,30}s` (level-1 OFI ÷ level-1
size, the same normalisation as B2n's OFI) and `l1_log_ratio`. If B1T recovers depth's gain, the gain
is feature engineering of the touch, not depth.

Models (seeds 0, 1, 2 each): B1, B1T, B2-R = B1 + R, B2-C = B1 + C, B2n.
Inference: per-day loss averaged over the 3 seeds, day bootstrap (4000).
- **A1 (depth beats touch transformations):** B2n vs B1T has lower 95 % bound > 0 and all three
  same-seed skills > 0.
- **A2 (ranks ≥ 2 carry information on their own):** the same rule for B2-R vs B1.
- Descriptive: B2-C vs B1, B2-R vs B2-C, and the share of B2n's gain over B1 each group recovers.

## B. Within-day placebo lags (Q4)
The previous-day placebo could be too easy a null if day-level regime differences make shifted
depth actively misleading. E11 adds placebos that take B2n's 34 depth columns from the **same
timeline lagged by L**: as-of backward on ts − L, never wrapping, crossing into the preceding day or
partition (Aug 31 for the first train day) when needed; tolerance 10 s, otherwise null.
L ∈ {5 min, 1 h, 6 h, 24 h}. One fit each (seed 0), compared with B2n seed 0.
- **P1 (placebo robust):** B2n vs B2n-p(L) has lower 95 % bound > 0 for L = 1 h, 6 h and 24 h.
- Descriptive: B2n-p(L) vs B1 for all L. The 5-min lag is a persistence check, not a placebo: if
  depth state persists for minutes, B2n-p(5 min) recovers part of the gain.

## C. Eligibility at t (validity defect)
The E04 mask drops rows with a bad event in (t, t + 5 s], which a live forecaster cannot know.
**Eligible at t** := no reset, update-id gap or > 1 s stall in [t − 60 s, t], book age at t ≤ 1 s,
and a label exists. B1e and B2ne (seed 0) are refitted on eligible train rows and scored on all
eligible test rows.
- **E1 (depth survives the causal mask):** B2ne vs B1e has lower 95 % bound > 0 on eligible rows.
- Descriptive: share of eligible test rows that are not E04-valid, and skills on that subset.

## Not changed
Splits, origins, target, quantile levels, LightGBM settings and the decile scoring. Any deviation
gets an amendment here before results are seen.
