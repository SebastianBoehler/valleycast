# Brief: novelty, state of the art, and what would give an edge (2026-12-13)

You are an independent research scout. Read the repo at `~/Documents/GitHub/valleycast`
(start with `docs/writeup.md`, `docs/claims.md`, `docs/related/sources.md`,
`docs/review/synthesis.md`, `AGENTS.md`). Do not edit files. Do not read other scouts' reports
in `docs/review/` dated 2026-12-13-novelty-*.

## Problem
We forecast the Bybit BTC/USDT spot mid-price 5 s ahead as nine deciles (pinball loss, day-weighted,
paired day bootstrap), from public exchange archives (100 ms conflated L2 book, 200 levels; trades;
perp). Current best: a hybrid of a LightGBM quantile model on hand-built top-of-book features plus a
small causal transformer on the raw 100 ms book grid; +0.43 % pinball over GBDT with depth, and
~5–6 % over a recalibrated volatility-scaled random walk. Depth beyond level 1 adds +0.2–0.3 % under a
time-shifted placebo control; removal ablations overstate it ~10x and in-model masking understates
it ~15x. TSFMs (Chronos-2/3, TimesFM-2.5, TiRex; zero-shot, LoRA, full FT) recover at most half
of the GBDT's skill. One 100 ms frame of the raw book keeps 90 % of the hybrid's touch gain.
A forward test with hashed models runs from 2026-12-14 for 28 days.

## Binding constraints
- Real data only. No simulated or synthetic market data anywhere (the owner forbids it).
- Causal: features use ts <= origin; targets never features; whole-day time-ordered splits.
- Public data only (Bybit archives; other venues' free public archives are allowed).
- Compute: one M4 Max laptop plus H100s on a Slurm cluster (short jobs).

## Your tasks
1. **State of the art (2025–2026, published or arXiv).** Find the strongest recent results on
   LOB / high-frequency price forecasting, distributional or point, especially crypto, seconds
   horizons, and LOB foundation models. For each: claim, data, horizon, metric, whether it has
   controls comparable to ours, link. Say which ones a referee would expect us to compare against,
   and which are reproducible on our data.
2. **Novelty threats.** Search for prior uses of time-shifted / circular-shift placebos,
   negative-control features, knockoffs, conditional permutation importance, LOCO,
   remove-and-retrain, surrogate-data tests, and "removal vs masking vs placebo" attribution
   comparisons, in any field. How novel is our main methodological claim really?
3. **Transferable concepts.** From ML and other fields (econometrics, epidemiology, neuroscience,
   speech, weather/nowcasting, physics, ads/click prediction, online learning, causal inference),
   name concepts that transfer to this problem. Group them into 4–6 distinct basins by mechanism
   before listing ideas; ideas within a basin must differ in mechanism.
4. **Online / continual training of our own model.** What is known about online learning, test-time
   adaptation, continual fine-tuning, or recency-weighted retraining for HF forecasting? What
   would a sound, causal online-learning experiment look like here?
5. **Architectures that could give a real edge** at 100 ms–5 s on a conflated L2 feed: e.g. event/
   message-level models, state-space models (Mamba/S4), point processes, discrete/atom-aware
   distributional heads, cross-asset/cross-venue models, pretraining on many symbols. Rank by
   expected gain × feasibility on our data, and say what is evidence vs your guess.
6. **Contribution verdict.** As a referee for ICAIF, NeurIPS (main and D&B), TMLR and a finance
   journal: is the contribution big enough today? What 2–3 additions would most raise it?

Mark every novelty or SOTA claim as **checked** (with a URL you opened) or **unchecked**.
Return a structured report (≤ 1500 words) with links.
