# Claims, controls and ablations — the soundness ledger

Every claim the paper makes, the evidence for it, which controls it survived, which ablations
were run on the model's own settings and across model families, data periods, symbols and
horizons, and what is still missing. Status: **confirmatory** = pre-registered and tested on data
not used for any decision before; **registered-exploratory** = pre-registered but on seen data;
**exploratory** = not pre-registered. Updated 2026-12-13. Entries point to `docs/log.md`.

## C1. Top-of-book GBDT (B1) beats a volatility-scaled random walk
- Evidence: E04 R +6.3 % 23/23; main +2.7 % 12/12; E08 10 seeds.
- Controls: whole-day splits; truncation test (no look-ahead); causal online recalibration of the
  baseline (+4.6 % remains); causal validity mask (E11: +6.2 % on eligible-at-t rows).
- Own-settings ablations: seeds (E08, 10); LightGBM settings (E17-A: default near-optimal; lr 0.03 +0.06 %).
- Across families: linear QR on the same features +3.7 %, classic OFI/micro-price linear QR
  +2.7 %, HAR-RW +0.6 %, Gaussian RW −2.0 % (E15); MLP ≈ GBDT (E14); zero-shot TSFMs ≤ +3.2 %
  (E03).
- Across data: two periods (R, main); five symbols (E10); horizons 1–30 s (E17-B: +9.9 % at 1 s → +1.7 % at 30 s).
- Status: registered-exploratory on R; forward confirmation E12 (F3) *pending*.

## C2. Depth adds a small, real increment beyond the touch
- Evidence: E08 B2n vs B1 +0.236 % [+0.205, +0.266] 23/23 (10 seeds).
- Controls: previous-day placebo (+0.24 % vs placebo; placebo ≈ B1); placebo lags 5 min – 24 h
  (E11-B, all +0.23 … +0.26 %); touch-equivalent transforms (E11-A1 +0.16 %); causal mask
  (E11-E1 +0.23 %); main split (vanishes in the crash period, E04 main).
- Own-settings ablations: seeds; LightGBM settings (E17-A R1 holds: +0.06 … +0.22 % under all 7); feature groups (E11-A:
  aggregates carry 89 %, single ranks 12 %).
- Across families: GBDT, MLP (+0.18 % vs placebo), raw-book transformer (+0.33 % vs placebo, 3
  seeds), DeepLOB (+0.27 % vs placebo, 3 seeds; its removal ablation overstates depth 10x),
  Chronos-3 with depth covariates (small +0.37 %, base +0.25 % over touch covariates; no placebo).
- Across data: symbols (E10: ETH, SOL, DOGE yes; ADA reverses); horizons (E17-B R2 holds at 1, 2, 10, 30 s;
  absolute increment peaks near 5 s);
  period (main: no).
- Status: registered-exploratory on R; **confirmatory test E12 (F1, F2) pending** (forward days
  from 2026-12-14).

## C3. The raw-book sequence hybrid beats every hand-feature model
- Evidence: E14 hyb_full vs GBDT B2n +0.43 % 23/23 (3 seeds).
- Controls: depth placebo inside the model; touch-only arm; truncation test of the grid.
- Own-settings ablations (E17-C, registered): depth gain holds under window T 1/20/300, width
  32/128 and without trade channels (R3, 6/6, Holm). The touch gain is the state at t: one
  100 ms frame keeps 90 % of it (+0.47 % vs MLP), 30 s of history adds ~0.12 %, the 100 ms trade
  channels carry 60 %. Pretraining: masked −0.11 %, causal ≈ 0.
- Across families: MLP on the same features (−0.10 % vs GBDT); DeepLOB −0.22 % vs GBDT B1, and the
  hybrid beats DeepLOB by +0.88 % 23/23.
- Across data: main split (E14 main, registered): M2 hybrid vs GBDT B2n +0.214 % 12/12 and M3
  raw touch +0.116 % 9/12 hold (Holm); M1/M4 (depth inside the hybrid) fail, as for GBDT in
  that period. Symbols and forward *not yet*.
- Status: exploratory on R; registered replication on main holds for M2, M3; **forward test E19
  registered** (H1–H3, models hashed 687c7fe, first 28 certified days from 2026-12-14).

## C4. Skill structure: ~40 % symmetric (scale/activity), ~60 % directional
- Evidence: E14 tier 0 on cached forecasts.
- Order robustness: Shapley over all 24 orders gives width 13 %, symmetric 42 % (39–46 % across
  orders), directional 58 % (`e14_shapley.py`). Done.
- Status: exploratory.

## C5. Cross-market (perp → spot) information is confined to ≲ 100 ms and depends on the baseline
- Evidence: E07 R/main, E09 R/main.
- Controls: placebo perp; delays 0–2000 ms; strong vs weak own-market baselines.
- Across data: two periods; the D = 0 effect does not replicate on main.
- Status: registered (R), registered-exploratory (main).

## C6. Pooling across symbols helps BTC and hurts large-tick pairs
- Evidence: E10 (U1, U2 fail as registered universality claims). One seed.
- Gap: seeds; a second period.
- Status: registered.

## C7. Zero-shot foundation models do not reach B1; the zero atom and input resolution explain
part of the gap
- Evidence: E03 (pre-registered; all 16 cells, 8 beat B0v, 0 beat B1), audit sensitivity (snap +0.3 … +1.8 pp).
- Controls: equal-information post-processing, matched context, 1 s contexts, known-future
  covariates, LoRA and full fine-tuning with a depth placebo (E16, registered: G2–G4 pass, G5–G6
  fail; best +3.5 % vs B0v; none within 2.6 % of B1). LoRA's depth-vs-placebo pass is a placebo
  artefact (depth vs no depth +0.015 %).
- Across families: Chronos-2, Chronos-3 small/base, TimesFM-2.5, TiRex; linear and GBDT
  comparators on the same origins.
- Status: registered (E03, E16).

## C8. Statistical, not economic, value
- Evidence: E13 gross markouts below one fee leg.
- Status: descriptive; no trading claim is made.

## Cross-cutting checks
| Check | Where | Status |
|---|---|---|
| No look-ahead (truncation test, ts ≤ t) | `tests/`, E05, `tests/test_seqdata.py` | done |
| Fixed whole-day splits, untouched forward period | `splits.py`, E12 | forward pending |
| Seeds and seed × day inference | E08, E11, E14 | done for GBDT, 3 seeds for neural |
| Negative controls (placebo, lags) | E04, E08, E11, E14 | done |
| Multiplicity (Holm within each registered family) | E03, E16, E17, E14 main | done per family |
| Day weighting vs row weighting stated | write-up §2, `e18_weighting.py` (≤ 0.03 pp) | done |
| Block bootstrap sensitivity (consecutive days) | E12 | partially |
| Simple published baselines | E15 | done (R, main) |
| Code/library audit by two independent reviewers | `docs/review/` | done 2026-12-13 |
| Verified citations | `docs/related/` | done (44/44) |
