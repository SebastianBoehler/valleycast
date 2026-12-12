# Debate brief — valleycast architecture & strategy

You are one of two senior quant-ML researchers (the other is a different AI model) debating
how to run this project. Be concrete, opinionated, and falsifiable. Disagree where you
actually disagree. Repo: /Users/sebastianboehler/Documents/GitHub/valleycast (read README.md,
docs/plan.md, docs/log.md, src/valleycast/*.py). Do NOT modify any file except your own memo.

## The project
Question: does the shape and recent movement of deeper order-book liquidity (levels 1–10,
depth bands, multi-level order-flow imbalance) improve probabilistic forecasts of the BTC/USDT
spot mid-price change 5 clock-seconds ahead, beyond recent prices + best quotes + top-of-book
flow? Deliverables: (1) reproducible results table (pinball loss, 80 % interval coverage and
width, per-day skill, p99 update→forecast latency under bursty replay), (2) a pause-and-reveal
"order-book valley" replay (cumulative bid/ask depth through time with absolute price axis,
mid snaking along the valley floor; pause → show forecast fan; reveal → actual path; toggle
top-of-book vs deeper-book model; the valley is observed liquidity, the fan is model belief,
they must never look alike), (3) short write-up. Owner's ambitions: publish a model on
Hugging Face that beats the strongest existing baselines, and eventually a profitable
strategy (separate gated execution study; no live orders now). Audience: quant research
firms (G-Research suggested it) — credibility beats hype.

## Controlled comparison (fixed)
B0 no-change + historical error quantiles; B1 control = price history, spread, best-quote
sizes, top-of-book flow; B2 treatment = B1 + levels 1–10 depth, multi-level OFI, depth-band
shape; B3 published comparator (TLOB repo: TLOB/MLPLOB/DeepLOB) retrained on same data,
target, days. Whole-day time-ordered splits; calibrate only on resolved outcomes before the
test days; mask windows crossing resets/stalls; check gains aren't driven by one day.

## New direction from the owner
Use time-series foundation models from Hugging Face as baselines and see if we can beat
them — or use/adapt one (e.g. TimesFM). Installed and importable already: Chronos-2
(chronos-forecasting 3.0; supports past-only and known covariates, group attention, quantile
head), TimesFM 2.5 / TimesFM 3 (timesfm 3.0.2), TiRex (tirex-ts). Others possible: Moirai 2.0,
Toto, Timer-S1 (8.3B MoE, recent GIFT-Eval #1 by a hair), PatchTST-FM, FlowState, TTM.
Spring-2026 GIFT-Eval: Timer-S1 ≈ Chronos-2 ≈ TimesFM-2.5 (gaps within noise).

## Data facts (measured, 2026-12-02)
Bybit spot ob200 public archive: snapshot+deltas every ~100 ms (conflated), exchange
timestamps only (no receive times), 815k msgs/day, clean (0 update-id gaps, 0 crossed).
Trades file: ~940k prints/day, aligned with book ts (no lag). 45 consecutive days
(2026-10-27…12-10) being downloaded. Spread = exactly 1 tick (0.1 USDT ≈ 0.017 bp) at p50 AND
p99 → spread uninformative. Median depth: ~0.5 BTC at touch, ~22 BTC/side within 10 bp,
47/77 BTC bid/ask within 50 bp. 5 s mid change: 26.6 % exactly zero, std 1.70 bp, quantiles
5/25/50/75/95 % = −2.56/−0.57/0/+0.57/+2.54 bp. Python replay: 58 s/day.
Hardware: Apple M4 Max, 36 GB unified memory, MPS; no NVIDIA GPU locally (cloud GPU possible
if justified). Bybit spot fees at base tier roughly 0.1 % taker / 0.1 % maker (check), i.e.
far larger than a typical 5 s move.

## Debate these, with a concrete recommendation each
1. Model strategy: (a) zero-shot TSFMs as baselines only, (b) fine-tune/adapt a TSFM
   (e.g. Chronos-2 with order-book covariates, LoRA/full FT), (c) train our own model
   inspired by SOTA LOB architectures (TLOB dual attention, DeepLOB, Mamba/TCN over the depth
   surface), (d) GBDT quantile regression on engineered features, or a staged mix. Which
   ordering gives the most credible "beat the baselines" claim, and what would falsify it?
2. Baselines that are genuinely hard to beat here (hint: volatility-scaled no-change).
   Exactly how to make TSFM baselines fair (input series: price level vs returns; clock
   1 s vs 100 ms vs event time; context length; univariate vs covariates; calibration).
3. Target/representation/loss: point mass at zero, heavy tails, horizon choice, whether to
   predict multiple horizons, quantile vs distributional head, conformal recalibration.
4. Features that plausibly carry signal beyond top-of-book on a 1-tick-spread, 100 ms
   conflated feed; what is likely to be noise.
5. Implementation languages/stack: research (Python/polars/torch?), replay/feature engine
   (Rust? C++? numba?), streaming inference + latency harness (ONNX/CoreML/Rust),
   visualization (three.js/WebGPU/deck.gl vs 2D heatmap; how the fan must differ from the
   valley). Owner has C/C++/Rust/TS experience.
6. HF release and the profitability question: what is realistically publishable, what claim
   is defensible, and what execution study would be needed before any trading.

## Output
Write your memo (≤ 1800 words, headings per question, a ranked final plan of the next 5
concrete experiments with pass/fail criteria) to the path given in your task. Then reply with
a 5-line summary.
