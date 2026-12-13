# Pre-registration: forward test of the raw-book hybrid (E19)

Written 2026-12-13 (UTC 2026-12-13 morning), and committed and pushed to GitHub before the first
forward day (2026-12-14 UTC) exists and before any E19 model is fitted. The commit timestamp on
GitHub is the registration record.

## Why
On split R the hybrid (an MLP on the 32 B1 features plus a causal transformer over the last 10 s
of the 100 ms raw-book grid) beat GBDT with depth by +0.43 % (23/23 days, exploratory). In the
registered crash-period replication (`2026-12-13-e14-main.md`) it again beat GBDT B2n (M2,
+0.21 %, 12/12) and its touch-history gain held (M3), while depth inside the hybrid did not
(M1, M4). Both periods had been seen by earlier experiments. The forward window has not.

## Days and rows (identical to E12, `2026-12-13-forward.md` + amendment 1)
- Forward days: UTC days from 2026-12-14 in calendar order, certified by E12's rule (manifest,
  replay without error, ≥ 90 % of shared scoring origins E04-valid). The confirmatory sample is
  the **first 28 certified days**, the same days E12 scores.
- Rows: E12's primary rows (E04-valid shared scoring origins). Secondary: E12's eligible-at-t
  rows.
- Raw-book grid: the 100 ms grid of `valleycast.seqdata`, built for every forward day and the
  two days before the first one (window and placebo donors). Nothing after t enters a window.

## Models (frozen before the first forward day is scored)
- Code: `experiments/e14_seq.py` as of this commit (architecture, T = 100 steps, d = 64, 3
  layers, epochs ≤ 8 with early stopping patience 2, learning rates, batch size, row filter),
  with a `fwd` split that only changes the days.
- Training window: E12's, 2026-11-13 … 2026-12-10. Fitting on the first 23 days, early stopping
  on the last 5 (12-06 … 12-10). E08-style rows (E04-valid, early label defined) on the 2 s
  training grid. Placebo depth from the previous calendar day at the same time of day; donor for
  11-13 is 11-12. Feature and grid normalisation from the fitting days only.
- Arms: **hyb_full**, **hyb_L1** (depth channels zeroed), **hyb_plac** (previous-day depth
  channels), **mlp_B1**. **Seeds 0–4** each; the forecast is the 5-seed mean of the deciles.
- Comparators: E12's frozen 10-seed GBDT ensembles **B1** and **B2n** (hashes in
  `results/e12_models.json`).
- Weights and normalisation statistics are saved under `data/models/e19/`. Their SHA-256 hashes
  go to `results/e19_models.json`, committed before the first forward day is scored. Scoring
  refuses a file whose hash differs.

## Hypotheses (day bootstrap over the 28 days, 4000 replicates, seed 0)
A comparison **passes** if its skill's lower 95 % bound > 0 and the challenger is better on
≥ 60 % of days (≥ 17/28). Holm over H1–H3 on one-sided bootstrap p-values is reported alongside.
- **H1 (best model):** hyb_full beats E12's GBDT B2n.
- **H2 (touch history):** hyb_L1 beats mlp_B1.
- **H3 (depth, raw book):** hyb_full beats hyb_plac.
- Secondary (descriptive): hyb_full vs hyb_L1; hyb_L1 vs GBDT B1; hyb_plac vs hyb_L1; 80 %
  coverage and width; eligible-at-t rows; a 3-day block bootstrap.

## Reading
- H1 and H2 passing: the raw-book sequence result is confirmed out of sample.
- H1 failing: the hybrid's advantage was specific to the two seen periods.
- H3 is read together with E12's F1/F2: depth confirmed in both families, in one, or in neither.

## Script
`experiments/e14_seq.py --split fwd --arms hyb_full hyb_L1 hyb_plac mlp_B1 --seeds 0 1 2 3 4`
fits and saves the models; `experiments/e19_forward.py hash` writes the manifest;
`experiments/e19_forward.py score` scores the certified forward days and writes
`results/e19_forward.json`. The verdict is computed only when 28 certified days exist.
