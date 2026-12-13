# Novelty review synthesis, 2026-12-13

Three independent reads from the same brief ([brief](2026-12-13-novelty-brief.md)):
- my own, written before reading the scouts ([own](2026-12-13-novelty-own.md));
- Opus 5.5 ([opus](2026-12-13-novelty-opus.md));
- GPT-6.3 ([gpt](2026-12-13-novelty-gpt.md)).

## Verdict (all three agree)
| Venue | Today | After the additions below |
|---|---|---|
| NeurIPS / ICML main | reject: known tools, small effects | still unlikely |
| NeurIPS D&B | weak reject: one venue; redistribution terms unsettled | plausible as protocol + benchmark |
| TMLR | major revision / likely accept | best fit |
| ICAIF | borderline; hinges on the forward test | accept-level |
| Finance journal | reject: one venue, two periods, no economics | needs venues, periods, economics |

## What is new, and what is not
- **Not new:** each ingredient. LOCO, remove-and-retrain, permute-and-relearn (Hooker, Mentch &
  Zhou), knockoffs, conditional importance, shift tests and negative controls all exist. A
  time-shifted feature-family placebo exists in electricity-price forecasting (Ning & Zhu), and
  refit-against-shuffle designs exist on crypto futures (Jeon) and Hyperliquid (Ding & Zhai).
  Top-of-book skill, small depth increments, DeepLOB ≤ GBDT and weak TSFMs confirm prior work.
- **New, to our knowledge:** a measured comparison of removal, in-model masking and placebo for
  the same feature family in LOB forecasting; placebo-controlled depth across four model
  families, horizons and symbols; the width / shape / direction decomposition around the zero
  atom; "state, not history" for the raw-book gain; a forward test with models hashed in advance.
- **Correction:** the placebo tests a marginal null (value of correct within-day timing given the
  donor day), not total information. The removal, placebo and masking numbers come from
  different learners and must not be chained into one ratio. The write-up now says both.

## Disagreements
- Opus ranks a **trade-event encoder** first and Binance cross-venue inputs second; GPT ranks
  a **signed hurdle head** on the hybrid first. Both put the other's pick in their top three.
- GPT is harsher on D&B (benchmark breadth); Opus calls it plausible.

## Ranked additions (proposals; none tested)
1. **Attribution audit, within learner (E20).** For each feature family (touch, trades, depth,
   perp) and each learner (GBDT, MLP, hybrid, DeepLOB): removal, in-model masking, conditional
   permutation, previous-day placebo, *state-matched* donors (spread, activity, volatility), and
   lead/lag donors. Size from placebo-vs-placebo; power from the touch family; a donor
   detectability check (can a classifier tell aligned from donor inputs?). Real data only.
2. **SOTA comparators under our protocol (E21).** TLOB and MLPLOB with decile heads, a UQ-LOB-style
   calibrated head, Kronos zero-shot on 1 s bars.
3. **Architectures with an edge (E22).** A signed hurdle head (P(down), P(no move), P(up) plus sizes)
   on the hybrid, and an encoder of the individual trades between 100 ms pushes. Give GBDT and MLP
   the same eight touch/flow channels first, so the comparison is matched.
4. **Second venue (E23).** Binance public archives (futures bookTicker, bookDepth, trades; spot
   trades; no spot L2): replicate depth and the hybrid, and a delay-resolved cross-venue panel with
   per-delay placebos in both directions.
5. **Online training (E24, separate prereg).** E12/E19 stay frozen. Shadow arms: recalibration only,
   head-only updates from fully resolved labels, daily refits with uniform vs exponential weights
   at equal compute. Test head updates against recalibration first.
6. **The forward test** (E12, E19) — report it whichever way it goes.

Cheapest decisive check: item 1 for GBDT only (all inputs already exist). If state-matched donors
or conditional permutation change the depth estimate materially, the method section changes
before anything else is built.
