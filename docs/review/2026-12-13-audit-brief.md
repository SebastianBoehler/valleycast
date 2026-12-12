# Review brief, 2026-12-13: foundation-model audit, approach check, paper review

You are an independent reviewer. Another reviewer gets the same brief and works in parallel;
you will not see each other's work. Be adversarial and concrete: file:line, a reproducible check,
or a citation for every claim. Separate what you **verified** (ran or read in the code) from what
you **suspect**.

## Project in one paragraph
valleycast forecasts the Bybit BTC/USDT spot mid-price 5 clock-seconds ahead as 9 deciles (in
bp), scored by pinball loss on whole-day, time-ordered splits, using only data with ts ≤ origin.
The model ladder is B0v (volatility-scaled random walk: σ × train quantiles of z = y/σ), B1
(LightGBM on top-of-book features), B2n (B1 + scale-free depth features), placebo depth
(previous day, same time of day), neural sequence models on a raw 100 ms book grid (E14), and a
panel of zero-shot time-series foundation models (E01, E03). Real Bybit data only; nothing
synthetic. Repo: `/Users/sebastianboehler/Documents/GitHub/valleycast`.

## The surprise to investigate
Zero-shot foundation models (Chronos-2, Chronos-3-small/base, TimesFM-2.5, TiRex) lose to the
random walk B0v when given price levels, and at best reach +3.2 % over B0v (Chronos-3-base with
order-book covariates) when given 5 s returns, against +6.1 % for LightGBM B1. Results:
`results/e03_tsfm_panel.json`, `docs/log.md` (sections E01 and "E03 — foundation-model panel,
final"). The question is whether this is real or whether we are holding the models wrong.

## Part A — implementation audit (bugs and flaws that could handicap the foundation models)
Read and check, at minimum:
- `experiments/e03_tsfm_panel.py` (origins, context construction, input variants `level`,
  `ret5`, `cov-b1`, `cov-b2n`, conversion of model output to bp, scoring, calibration variants)
- `src/valleycast/tsfm.py` (model wrappers: Chronos-2, Chronos-3, TimesFM-2.5, TiRex; device,
  batching, quantile extraction, normalisation and config flags)
- `experiments/e01_tsfm_zeroshot.py`, `src/valleycast/baselines.py`, `src/valleycast/metrics.py`,
  `src/valleycast/features.py` (`add_sigma`, target y and z), `docs/prereg/2026-12-12-tsfm-panel.md`
- the installed library sources under `.venv/lib/python3.12/site-packages/` (chronos,
  timesfm, tirex) to confirm we call each API as intended (quantile order and indexing, output
  shapes, horizon indexing, what `normalize_inputs`, `force_flip_invariance`,
  `infer_is_positive`, `cross_learning` actually do).
Look for: off-by-one in horizon or context, wrong sampling interval, unit or scale errors,
quantile-level mismatch, look-ahead or its opposite (stale context), precision loss (fp32 on
~1e5 price levels with sub-bp moves), anything that makes the comparison against B0v / B1
unfair in either direction, and structural properties of the target that a continuous forecaster
cannot express. You may run short read-only checks with `.venv/bin/python` on the cached data
(`data/features/e03/grid100/`, `data/features/e04/score/`, `data/forecasts/e03/*.npz`), niced,
under ~2 CPU-minutes each. Do not start training, GPU jobs or long runs: the machine is running
an experiment queue.

## Part B — approach check against the research
Using the literature (search the web; cite arXiv/venue links you actually opened):
- What is known about foundation models on financial returns and on high-frequency /
  limit-order-book data? What performance is realistic for 5 s mid-price changes?
- Are we approaching it from the wrong perspective: input representation (price levels vs
  returns, clock time vs event time, sampling resolution, context length), target (5 s change
  with a large mass at exactly zero), zero-shot vs fine-tuned (LoRA, full fine-tune, linear
  probe), finance-specific foundation models (e.g. ones trained on K-lines or order books),
  covariate handling, calibration?
- Recommend the few experiments most likely to change the conclusion, each with expected
  effect, cost, and a leakage risk note. GPU time on H100s is available for short runs.

## Part C — paper review
Read `docs/writeup.md` (the draft), `README.md`, `docs/log.md` and the pre-registrations in
`docs/prereg/`. Judge:
- Is it paper quality? What would a referee at ICAIF / a quantitative-finance or ML venue
  reject it for? Missing baselines, statistics, ablations, threats to validity, clarity.
- Is the contribution novel and large enough? Check novelty claims against the literature and
  name the closest prior work. Which single result is the paper's strongest, and should the
  framing change (e.g. towards the raw-book sequence result in E14, or the controls/placebo
  methodology)?
- Concrete list of what must change before submission, ordered by importance.

## Output
Write your review to `docs/review/2026-12-13-audit-<your-name>.md` with sections A, B, C and a
short ranked summary at the top (bugs first, by expected impact on the results). Do not modify any
other file, do not commit, do not push.
