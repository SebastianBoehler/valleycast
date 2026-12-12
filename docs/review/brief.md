# Review brief: is this a paper-level contribution?

You are an independent, adversarial reviewer (think: a demanding referee at a top quantitative
finance / ML venue — e.g. NeurIPS datasets & benchmarks, ICAIF, Quantitative Finance, J. Financial
Econometrics). The authors intend to post a preprint, but want it to meet the bar of an accepted
paper: a **significant, novel contribution**, not "we built a visualiser and ran some benchmarks".
Your job is to question everything, find what is weak or not novel, and say concretely what would
make it significant. Be blunt. Do not be polite at the expense of being useful.

## Repository (read-only for you, except your one output file)
`/Users/sebastianboehler/Documents/GitHub/valleycast` — read, don't modify code or data, and don't
run heavy compute (the machine is busy with experiments). Most useful:
- `docs/log.md` — every result so far, in order, with tables (main source).
- `docs/prereg/*.md` — pre-registrations (depth replication, TSFM panel, perp lead).
- `docs/plan.md`, `docs/debate/synthesis.md` — the plan and an earlier architecture debate.
- `results/*.json` — raw outputs behind each number.
- `src/valleycast/features.py`, `perp.py`, `experiments/e04_depth_replication.py`,
  `experiments/e07_perp_lead.py`, `cpp/include/vc/*.hpp` — method and engine.

## The study in brief
Task: probabilistic forecast (deciles) of the BTC/USDT spot mid-price change 5 s ahead, Bybit
spot, real public archives (ob200 book + trades), Sep 1 – Dec 11 2026 (102 days). Whole-day
time-ordered splits; features at origin t use only messages with exchange ts ≤ t (tested,
including perturbing future messages); shared scoring origins (one per 5 s, 100 ms phase cycling);
target standardised by causal realised vol; pinball loss; day-block bootstrap; pre-registration.

Findings so far (details and CIs in docs/log.md):
1. Top-of-book LightGBM (B1) beats a vol-scaled random walk by +6.25 % pinball in a calm period
   (23/23 days) and +2.69 % in a crash period (Nov–Dec, BTC 80k→44k).
2. "Does deeper book depth help?" — an apparent depth gain on the first split was matched by a
   **placebo** (previous day's depth at the same time of day): depth acted as a regime proxy.
   A pre-registered replication on untouched days with *scale-free* depth features found a
   small, robust gain in calm markets (+0.146 %, 21/23 days, beats its placebo 23/23) and none
   in the crash regime. Statistically robust, economically tiny.
3. Zero-shot time-series foundation models (Chronos-2/3, TimesFM-2.5, TiRex) on price levels
   lose to the random walk; Chronos-2 on 5 s returns beats it by +1.1 % but is −5.3 % vs B1.
   (Full panel incl. covariates still running; partial results in results/e03_tsfm_panel.json.)
4. Data certification: ob200 shows only ~8–16 bp of book, so wide depth bands are censored;
   the "> 1 s stall" mask mostly removes quiet periods (results unchanged under a relaxed rule).
5. A C++ engine reproduces the research pipeline bit-for-bit (book) and to 1e-13 bp
   (forecasts); a tree-budget curve shows 50 trees/decile keeps most of the skill; latency
   measurement in progress.
6. Running now: pre-registered test of whether the BTCUSDT **perpetual** leads spot at 5 s
   (scale-free perp features as-of t − 100 ms, placebo, delay curve 0–2000 ms). Early training-
   day correlations suggest perp order flow/imbalance carries information that decays with delay.
Not yet done (GPUs busy): LOB deep models (DeepLOB/TLOB/MLPLOB), fine-tuned TSFMs (frozen vs
LoRA vs scratch), distillation.

## What we want from you
Write your review to `docs/review/2026-12-12-<your-model-name>.md` with these sections:
1. **Novelty audit.** For each claimed contribution, what prior work already shows it (search the
   literature; cite papers with links — e.g. lead-lag / price discovery between crypto futures
   and spot, OFI / multi-level OFI, deep LOB benchmarks like LOBCAST and Briola et al., TSFMs on
   financial/high-frequency data, placebo/permutation tests in feature attribution). Mark each
   contribution novel / incremental / known. Verify citations exist; do not invent any.
2. **Ten hard questions** a referee would ask, each with why it matters and what evidence would
   answer it.
3. **Threats to validity** (leakage, timestamp alignment between feeds, conflation at 100 ms,
   selection by masking, multiple testing, regime dependence, one venue / one asset, metric choice).
4. **What would make it significant.** Rank 3–5 concrete paths to a paper-level contribution
   (a method that wins, a new insight, a benchmark), with the experiments each requires, rough
   effort, and the risk that it fails. Be specific about which result would be the headline.
5. **Recommended framing**: title, one-paragraph abstract, and the 3 contribution bullets you
   would sign off on *given the evidence that exists or is realistically obtainable*.
6. **Verdict**: as it stands, and with your recommended additions (reject / weak / accept-level).

Keep it under ~2 500 words. Your final message should be a 10-line summary of the verdict and
top recommendations.
