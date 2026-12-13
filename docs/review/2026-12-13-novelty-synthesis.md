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

## Research-gap check (GPT-6.3, [report](2026-12-13-gap-gpt.md))
- **Partly filled.** Auditing text and multimodal forecasting gains with shuffled or misaligned
  context exists: Sridhar et al. (arXiv:2608.22321) find Time-MMD text perturbations change MSE by
  ≤ 0.16 %; TaTS, TRACE and MUSE-Bench shuffle or misalign text; Ning & Zhu refit with 28-day
  shifted text. A pure "audit multimodal claims" paper would be a replication.
- **Open, to our knowledge:** a within-learner comparison of removal, inference-time shuffles,
  placebo refits, seasonal shifts and state-matched donors across numeric and text input families,
  with a theory of what each estimates and diagnostics that predict where they disagree.
- Draft theory: [docs/method-note.md](../method-note.md) (placebo = removal − donor gain; the
  removal–placebo gap = donor gain + learner artefact; detectability and placebo-vs-placebo as
  diagnostics). E20 is the in-domain pilot of the diagnostics.
- Go / no-go for the cross-domain paper (E25): pilot on EPF-DE (load and renewable forecasts) and
  Time-MMD/TaTS. Proceed only if the choice of control changes a conclusion reproducibly or the
  diagnostics predict disagreement on held-out tasks; otherwise keep the paper finance-focused.

## E25 pilot outcome (2026-12-13; `docs/log.md`)
The rule said "go", but on substance it is not a go: the flips are mostly the known
shuffle overstatement and noise around zero, and P4 failed in the opposite direction. The
transferable result is a protocol rule, not a new paper: report placebo **and** removal with
Ĝ = 1 − L(placebo)/L(removal). In 38/80 EPF cells Ĝ < 0 (donor refit worse than removal), so
"beats its placebo" overstated the value. Next for the cross-domain question, only if pursued:
a rolling-recalibration rerun with an interval-based rule, registered first.

## E20 outcome (2026-12-13; `docs/log.md`)
- Addition 1 is done. H2 and H3 pass: depth and trade flow keep their value against a
  state-matched donor (+0.210 %, +0.277 %, 23/23). H1 failed because the positive control
  (touch) is redundant given depth, not because the placebo lacks power. Size fails narrowly for
  depth (lag-1 vs lag-2 −0.016 %).
- On BTC GBDT, Ĝ ≈ 0 for every family and donor, while E25 found Ĝ significantly negative in 38 of
  80 EPF cells. Donor AUC is near 1 on BTC and ≈ 0.5 for EPF seasonal donors, and predicts Ĝ in
  neither. The paper's methodological contribution narrows to: (i) the identity
  Δ_plac = Δ_rem − G, (ii) Ĝ as the reported diagnostic, (iii) two real regimes where it is ≈ 0
  and where it is strongly negative. A main-track paper would need a third regime and a
  learner-side explanation (sample size, drift, regularisation) of when Ĝ < 0. That is E25b's
  job: rolling recalibration on EPF plus a sample-size sweep on BTC (subsample training days),
  with a new pre-registration.
