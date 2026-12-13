# Own contribution review (written before reading the scouts' reports), 2026-12-13

## Verdict today
A careful empirical study with tiny effect sizes (+0.24 % depth, +0.43 % hybrid). Workshop / ICAIF /
TMLR level; not NeurIPS/ICML main track. Most substantive findings confirm prior work:
- top-of-book predictability (Cont et al., Kolm et al., Wang 2025 on the same Bybit pair);
- depth adds little (Tran 2022, Xu–Gould–Howison);
- DeepLOB ≤ GBDT on good features (Wang 2025, LOBCAST);
- TSFMs ≈ no-change on returns (Upadhyay 2026, Wan et al. 2026).

## What is new
1. Time-shifted placebo plus pre-registered decision rules in LOB forecasting (both 2026-12-12
   referees found nothing like it).
2. **Attribution-method spread:** removal 3.1 %, placebo 0.27 %, in-model masking 0.015 % for the
   same depth question — about 200x. This is the most memorable single result and is under-sold.
   *(Correction after the GPT scout: the three numbers come from different learners — removal and
   placebo from DeepLOB, masking from a GBDT — so they must not be chained into one ratio. Each
   within-learner ratio (about 10x, about 15x) stands.)*
3. Shapley decomposition of distributional skill into width, symmetric shape and direction around
   the 49 % zero atom.
4. "State, not history": one 100 ms raw frame carries 90 % of the hybrid's gain.
5. A forward test with hashed models (pending).

## Novelty threats not yet in the related work (my knowledge; unchecked)
- Model-X knockoffs (Candès et al. 2018) and conditional permutation importance (Strobl et al.
  2008): placebos that keep the marginal distribution but break the link to y.
- LOCO (Lei et al. 2018) and remove-and-retrain (ROAR; Hooker et al. 2019): "removal".
- Hooker, Mentch & Zhou 2021: permutation forces extrapolation.
- Surrogate-data and circular-shift tests (Theiler et al. 1992; neuroscience spike-train shuffles).

The time-shifted placebo is a time-series knockoff. The claim must be framed as such, or a
referee will say it is known.

## Weaknesses a referee will hit
- Effects of a few tenths of a percent with no economic translation beyond gross markouts.
- One venue and one main asset; two test periods; split R reused for many decisions.
- The nine "controls that changed conclusions" are our own near-misses; only about five match
  common published practice (placebo vs none, baseline recalibration, removal ablation, lead–lag
  placebo, single seed). The others are our own analysis errors.
- The day bootstrap treats days as exchangeable.

## What would most raise it (proposals)
1. **Audit published claims with the controls.** Re-run published depth, lead–lag and
   architecture claims (LOBCAST models, DeepLOB/TLOB depth claims, multi-level OFI) under placebo
   vs removal vs masking on public data. The finding becomes "k of n published feature-value claims
   shrink by more than x", not "our own near-misses".
2. **Generalize the attribution triad** (removal / placebo / masking) to every feature family
   (touch, trades, depth, perp) and every model family. It costs little with existing code.
3. **A second venue** with public L2 archives, and longer history (Bybit archives start mid-2025).
4. **Mechanism for "state, not history"**: link the one-frame gain to queue depletion and the
   micro-price (queue-reactive model, Huang–Lehalle–Rosenbaum 2015).
5. **Validate the placebo on real data**: known-null families (another symbol's features
   from another day) should give about 0, and known-positive families (touch) a large value. No
   synthetic simulation, per the project rules.
6. The forward test result.
