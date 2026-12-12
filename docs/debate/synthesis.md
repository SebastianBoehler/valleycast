# Debate synthesis (Fable 5.2 vs GPT-6.2-sol, two rounds) — decisions

Inputs: [brief](brief.md) · [Fable R1](round1-fable.md) · [GPT R1](round1-gpt.md) ·
[addendum](addendum-r2.md) · [Fable R2](round2-fable.md) · [GPT R2](round2-gpt.md).

## Agreed by both (adopted)

- **Strategy:** compact supervised models first: GBDT quantile regression for matched B1/B2.
  Time-series foundation models (TSFMs) are pinned comparators, not the product. Fine-tuning
  is tested as a three-arm experiment, not assumed.
- **Opponent:** the hardest baseline is volatility-scaled no-change (B0v). Add a scale-only
  model, B0s: zero median with symmetric width from vol, spread, touch size and trade
  intensity. It tells "knows the volatility" apart from "knows the direction".
- **Target:** keep the 5 s spot study as the primary result. Train on y/σ with a causal σ and a
  half-tick floor. Quantiles may coincide at zero. Defer a separate zero-mass head.
- **Split:** keep the fixed 28 / 5 / 12-day split. Tune only inside the train days, and treat
  the last 5 train days as validation.
- **Depth features:** matched-price net depth changes at a fixed reference mid. Run ranks 2–10
  and price bands (1–5 bp first) as separate ablations. Audit band censoring: mask bands
  beyond visible reach, because the 200-level cap makes the 50/100 bp bands identical in most
  calm rows. Give B1 and B2 identical trade flow.
- **TSFM fairness:**
  - Use shared origins and turn cross-origin learning off.
  - Add an invariance test: shuffling the batch or replacing later origins must not change
    earlier forecasts.
  - Compare two input forms: price levels anchored to the last mid, and trailing 5 s returns,
    reading only the terminal step.
  - Never sum one-step quantiles. Chronos-3 can aggregate log returns with `aggregation="sum"`,
    then convert with `1e4·expm1`.
  - Disable signed clipping.
  - Keep Chronos-3 zero-shot only, since its pipeline doesn't support fine-tuning yet. Run the
    frozen / LoRA / scratch test on Chronos-2.
  - Keep TimesFM-3 local only (non-commercial licence).
- **Published comparators:** run TLOB, MLPLOB and DeepLOB with quantile heads unconditionally,
  with multiple seeds, on the GPUs.
- **Execution:** taking liquidity is dead at VIP0 (20 bp spot round trip, 11 bp perp). The
  first executable hypothesis is a post-only adverse-selection / quote-pull / skew filter
  inside the existing C++ Avellaneda–Stoikov perp quoter on BTCUSDT linear perps. It needs
  its own receive-timestamped recording and a separate paper study. No orders this sprint.
- **Deployment:** no TSFM and no GPU in the hot path. One pinned C++ CPU process (existing
  Bybit client), incremental book and features, compiled GBDT or a distilled network under
  100k parameters, preallocated state. Feature code is shared with Python through bindings,
  with parity tests. Run on AWS Tokyo `ap-northeast-1` (Bybit documents `apne1-az4` after the
  November migration) and measure the network round trip before designing around it.
- **GPUs (Tübingen, opportunistic, checkpoint and resume):** spend them on seeds, the
  published comparators, the three-arm Chronos-2 test, walk-forward folds, a placebo test and
  distillation, not on bigger models.

## Disagreements and my calls

| Issue | Fable | GPT | Decision |
|---|---|---|---|
| Calibration | Rolling recalibration on trailing resolved outcomes. A static correction fitted on calm days will fail in the crash. | One frozen correction on Nov 24–28. Rolling as secondary. | **Headline = frozen calibration** (pre-registered protocol), trained on the y/σ target so the scale adapts causally. **Rolling recalibration (frozen weights, resolved outcomes only) is reported as a declared secondary.** If frozen fails coverage in the crash, that is a finding, not a reason to switch silently. |
| Depth gate | Gate on sign and robustness; ≥1 % can't be reached. | ≥1 % lift + day-block CI. | **Report two tiers.** *Detectable*: paired day-block CI excludes 0, ≥8/12 days, survives leave-one-day-out and leave-crash-out, and the placebo shows no gain. *Material*: also ≥1 % lift. |
| Clock | 1 s grid; concedes update-anchored features. | 100 ms clock for the headline table. | **One scoring origin per 5 s block, with the phase cycling on the 100 ms grid**, for every model. Features are update-anchored. TSFMs get 1 s context sampled at the origin. |
| Latency target | Compute p99 ≤ 50 µs. | p99 ≤ 1 ms from receipt to decision (250 µs for inference). | **Hard gate: p99 ≤ 1 ms receipt→decision at 10× bursty replay. Stretch: decode+features+inference ≤ 50 µs.** Both are measured, not assumed. |
| Viz | 2D heatmap primary. | 3D valley primary, forecast in a flat pane. | Already built that way: 3D valley on top, 2D heatmap pane with the forecast whisker below. The forecast is never drawn as a surface. |
| Chronos-3 contamination | Weights created Nov 27–30 overlap the test days. | Amazon reports a 2025-01-15 training-data cutoff. | Lower risk, but still **confirm any TSFM-relevant claim on fresh days after Dec 10**. |

## Falsifiable predictions on record
- Fable: total skill over B0v at 5 s is ≤ 3 %. Depth gain is in [−0.6 %, −0.1 %] pinball (a
  negative change means depth helps). No zero-shot TSFM beats recalibrated B0v by more
  than 1 %. LoRA does not beat GBDT-B2 by more than 0.3 %.
- GPT: near-touch replenishment (levels 2–5, 0.5–5 s depth changes) carries the gain. A small
  supervised model beats zero-shot TSFMs.
