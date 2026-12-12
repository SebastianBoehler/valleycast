# Pre-registration: E16 foundation-model adaptation (written before any E16 forecast or fit)

**Why.** The 2026-12-13 audit (GPT-6.3, Opus; `docs/review/`) found no bug in E03 but four
reasons the zero-shot panel may understate what foundation models can do here: (1) the target
has an exact-zero atom (49 %) that B0v encodes from training data and a zero-shot model cannot;
(2) covariate arms used 128-step contexts, return arms 256; (3) all inputs were 5 s-sampled while
B1/E14 use sub-second information; (4) no adaptation (fine-tuning) was tried. Split R's test days
are seen, so every E16 result is a registered *exploratory* follow-up, not a confirmation.

**Common setup.** Split R; the E03 origins (every 8th shared scoring origin, valid, ≥ 1300 s into
the day), the E03 calibration/test days, deciles in bp, raw pinball (day-weighted), paired day
bootstrap (4000, seed 0). Comparators B0v, B1, B2n exactly as in E03. GPU runs on Ferranti H100s.
`cross_learning=False` everywhere. Contexts end at the origin (ts ≤ t).

## Arms
- **a. Atom-aware post-processing (CPU, all E03 and E16 configurations and B0v/B1/B2n alike).**
  Set every decile with |q| < c·σ_t to 0, c ∈ {0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5}, c chosen per
  model by pooled pinball on the calibration days only.
- **b. Matched context.** `ret5c128`: 5 s returns, C = 128 (as the covariate arms) for
  Chronos-2, Chronos-3-small/base, TimesFM-2.5, TiRex.
- **c. 1 s resolution.** `ret1`: 1024 one-second log returns (bp), h = 5, Chronos-3 native
  `aggregation="sum"` → quantiles of the 5 s log return (Chronos-3-small/base). `cov1-b2n`: the
  same plus the 11 E03 covariates sampled at 1 s (Chronos-3-base).
- **d. Known-future pairing.** `fcov-b1`, `fcov-b2n`: 5 s returns, C = 128; each past return is
  paired with covariates as of its *start*, and the covariates at t are passed as the known
  future covariate for the forecast step (Chronos-2, Chronos-3-base).
- **e. Fine-tuned Chronos-2.** LoRA (lr 1e-5, 2000 steps, batch 256, context 128,
  prediction length 1) on the 23 E08 fit days of split R, 5 s returns with 5 phase offsets per
  day, past covariates `cov-b1`, `cov-b2n`, and `cov-b2n-p` (depth covariates from the previous
  calendar day at the same 100 ms step, in training and at inference); seeds 0, 1, 2; forecasts
  averaged across seeds. One full fine-tune (lr 1e-6, 2000 steps) of `cov-b2n`, seed 0,
  descriptive. Validation loss on the last 5 train days is logged, not used for selection.

## Hypotheses (raw pinball; pass = lower 95 % bound > 0 and better on ≥ 60 % of the 23 days;
Holm over G2–G6 on one-sided bootstrap p-values)
- **G1 (descriptive):** after arm a applied to every model, which TSFM configurations beat
  post-processed B0v, and does any beat post-processed B1?
- **G2 (adaptation):** `ft-lora cov-b2n` beats zero-shot Chronos-2 `cov-b2n`.
- **G3 (depth in a fine-tuned foundation model):** `ft-lora cov-b2n` beats `ft-lora cov-b2n-p`.
- **G4 (resolution):** Chronos-3-base `ret1` beats Chronos-3-base `ret5c128`.
- **G5 (known-future pairing):** Chronos-3-base `fcov-b2n` beats Chronos-3-base `cov-b2n`.
- **G6 (rival):** `ft-lora cov-b2n` beats B1.
- Descriptive: the matched-context contrasts (`cov-b1`/`cov-b2n` vs `ret5c128`), Chronos-2
  `fcov`, `cov1-b2n`, full vs LoRA.

**Not changed after seeing results:** arms, hyperparameters, seeds, c grid, origins, rules.
