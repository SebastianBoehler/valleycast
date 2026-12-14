# Plan

Decisions behind this plan: [docs/debate/synthesis.md](debate/synthesis.md).

Ambition: a result credible to quant researchers, a released model plus evaluator on Hugging
Face, and — if a robust signal survives — an execution study on BTCUSDT perps through the
existing C++ market-making stack. Each stage has a gate. No live orders in this sprint.

## Done
- [x] Bybit spot ob200 + trades downloader with SHA-256 manifests; 45 days (Oct 27 – Dec 10)
- [x] Deterministic replay → top-10 levels + depth bands + QA; 1 s grid with labels/validity
- [x] Zero-shot TSFM harness (Chronos-2, Chronos-3, TimesFM-2.5, TiRex) with leak check
- [x] Valley viewer v0 (3-D walls + 2-D heatmap pane, pause → forecast → reveal)
- [x] Two-round architecture debate
- [x] E1 certification (102 days, 0 update-id gaps); band censoring found and handled
- [x] E2/E4 depth test with placebo; pre-registered replication on split R (E04)
- [x] E5 C++ engine: bit-exact parity, p50 40 µs / p99 203 µs (loaded); full idle-machine latency run still open
- [x] Referee reviews (GPT-6.3, Fable) → `docs/review/synthesis.md`; defects fixed
- [x] E08 decomposition (seeds, scale vs direction, catch-up); E07/E09 perp ↔ spot timing (R);
      E10 cross-symbol (BTC, ETH, SOL, DOGE, ADA)
- [x] Write-up draft `docs/writeup.md`

## In progress (2026-12-13)
- E07 and E09 on the main split; E11 depth anatomy (`docs/prereg/2026-12-13-depth-anatomy.md`)
- [x] E3 remaining TSFM runs (Ferranti H100) and final Holm scoring
- **E12 forward confirmation** (`docs/prereg/2026-12-13-forward.md`): frozen models, first 28
  certified days from 2026-12-14; verdict at day 28 (earliest about mid-January 2027)
- Open: economic utility (markouts / width at fixed coverage), idle-machine latency, HF release

## Next: contribution upgrades (2026-12-13 novelty review)
From [docs/review/2026-12-13-novelty-synthesis.md](review/2026-12-13-novelty-synthesis.md). Each
needs a pre-registration before it is scored.
- E20 attribution audit within learner (removal / masking / conditional permutation /
  previous-day / state-matched / lead-lag donors; size and power checks) — GBDT first
- E21 TLOB, MLPLOB, UQ-LOB-style head, Kronos zero-shot under the protocol
- E22 signed hurdle head on the hybrid; trade-event encoder; matched channels for GBDT/MLP
- E23 Binance public archives: second-venue replication and cross-venue delay panel
- E24 online training shadow arms (E12/E19 stay frozen)

## E1 — certify the study clock
- Mask resets/gaps and any >1 s stall from context start to label resolution (currently 2 s)
- Shared scoring origins: one per 5 s block, 100 ms phase cycling; update-anchored features
- Invariance test: forecasts unchanged when messages after the origin are perturbed
- Band-censoring audit: visible reach per side per row; mask bands beyond reach
- **Pass:** hashes verified, zero unexplained integrity failures, < 5 % rows masked per day

## E2 — baseline ladder and depth test (headline)
- B0 (unconditional), B0v (vol-scaled), B0s (scale-only: vol/spread/touch/intensity)
- GBDT quantile B1 vs B2, target y/σ; ablations B2a (ranks 2–10), B2b (1–5 bp bands); placebo
  B2 with depth shifted by one day; 5 s primary, 1 s and 30 s secondary
- Frozen calibration (headline) + rolling recalibration (secondary)
- **Detectable:** paired day-block CI excludes 0, ≥ 8/12 days, survives leave-one-day-out and
  leave-crash-out (Dec 3–5), placebo null. **Material:** additionally ≥ 1 % pinball lift.
  Otherwise publish the null with its uncertainty.

## E3 — foundation-model panel
- Chronos-2, Chronos-3-small/base, TimesFM-2.5 (and -3 locally), TiRex on the shared origins;
  price-level and 5 s-return inputs; Chronos-2/3 with B1 and B2 past covariates
- **Beat claim:** positive Holm-adjusted paired bounds vs each named comparator, ≥ 1 % vs
  the strongest, confirmed on fresh days after Dec 10

## E4 — architectural lift (Tübingen GPUs)
- TLOB / MLPLOB / DeepLOB with quantile heads, ≥ 3 seeds; matched B1/B2 TCN
- Three-arm Chronos-2: frozen vs LoRA vs same-architecture scratch, equal compute, logged GPU-h
- Distillation: winning teacher → < 100k-param student (vs student on labels alone)
- **Promote** at ≥ 1 % over the best simpler model, positive paired bounds, 80 % coverage
  within ±3 pp, width ≤ 5 % wider at matched coverage

## E5 — deployable engine
- C++ library: book builder, features, compiled GBDT/ONNX inference; pybind11 for research
- **Pass:** offline/streaming parity ≤ 0.001 bp; p99 ≤ 1 ms receipt→decision at 10× bursty
  replay with no backlog (stretch: compute ≤ 50 µs); viewer toggle shows B1 vs B2 live

## E6 — execution study (separate, gated, no orders)
- Read-only receive-timestamped recording from AWS ap-northeast-1 (spot + BTCUSDT perp,
  L1/L50, trades) ≥ 14 days; measure network round trip
- Post-only quote-pull/skew filter in the A–S quoter vs inventory-only quoting, pessimistic
  fills, measured and 2× delays, real account fee tier, zero-rebate stress
- **Viable only if** net and incremental P&L have paired day-block lower bounds > 0 on fresh
  days; otherwise write up why not

## Release
- Write-up (where depth helped, where not, latency cost), results table, evaluator, manifests,
  eligible weights + model card on HF; check Bybit redistribution terms before any data

## E26 (proposal, 2026-12-14): what does pretraining buy at 5 s, and from what?
Prompted by public LOB foundation-model releases (e.g. TickSSM, Kronos). Not registered yet.
- Question: does pretraining a streaming model on many Bybit symbols beat per-symbol training
  on BTC 5 s deciles, and does the gain come from more data (better state encoding) or from
  history? E17-C predicts the latter is small (one 100 ms frame keeps 90 % of the hybrid gain).
- Model: small causal streaming encoder on the 100 ms grid with O(1) state per step (diagonal
  SSM or GRU; latency is a brief metric), scale-free inputs (ticks, log size relative to depth),
  zero-atom head (P(no move) plus signed quantiles of non-zero moves).
- Scaling arm: pretraining symbols N ∈ {1, 4, 16, 64}, all on pre-test days only; 3 seeds each.
- Controls: GBDT B2n and E14 hybrid (same days, refit); Chronos/Kronos zero-shot; history
  placebo (last frame real, earlier window from a state-matched other time); depth placebo
  inside the pretrained model; Ĝ for each.
- Cheapest decisive check first: the E14 hybrid's frame encoder pretrained on BTC+ETH+SOL+DOGE
  vs BTC only, scored on split R. If that is flat, the scaling arm is unlikely to pay.

### E26a outcome (2026-12-14, `docs/log.md`)
P1 passed, P2 failed. Pretraining on other symbols *without* BTC helped (+0.17 %, 23/23; best
split-R model), and BTC in the pretraining mix hurt. E26b re-centres the scaling arm on
target-excluded pretraining vs no pretraining, with a BTC-earlier-days control.
