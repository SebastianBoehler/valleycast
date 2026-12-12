# Round 2 — Fable

Nothing new was measured here. Numbers come from the addendum, my round-1 probe (five days, scratch code), or cited pages. The zero-shot pilot has no scores yet.

## 1. Where I disagree with GPT

**Static calibration on Nov 24–28 will fail, and the addendum now shows why.** GPT freezes one held-out correction from calm days and predicts raw bp. Daily 5 s std runs 0.42 → 8.46 bp, with the crash inside test. In my probe a calm-trained raw-bp GBDT was 3–7 % worse than volatility-scaled no-change, and unconditional coverage of a nominal 80 % interval fell to 43–50 %. Hold: target is y/σ, and calibration rolls over trailing resolved outcomes. That respects the brief's rule just as well.

**A ≥1 % B2-over-B1 gate is a null by construction.** In my probe, B1's total skill over volatility-scaled no-change was 0.2–1.0 %. Depth cannot plausibly add more than everything else combined. Gate on sign and robustness; report the effect size and call ≥1 % "material".

**GPT has no scale-only baseline.** Without B0s (volatility, intensity, touch size; no directional inputs), nobody can tell "better interval width" from "knows direction". My probe's mean forecast had R² ≤ 0, so I expect most skill to be scale. That matters for question A.

**"p99 < 10 ms" is not a deployment target.** It is 100× looser than a compiled tree model should need and is tied to nothing physical. See B.

**"Profile before porting" no longer applies.** The owner wants a deployable path, so the native engine is a deliverable.

**Band censoring is unaddressed.** GPT's matched-price rule does not fix the 200-level cap, which made my 50/100 bp bands identical in 94 % of calm rows.

## 2. Concessions (question D)

GPT's memo is better on these, and I adopt them:

- **Keep the fixed 28/5/12 split as the headline.** It is already in `splits.py`; moving it after seeing the crash is a forking path. My rolling-origin retraining becomes a declared secondary protocol.
- **Three-arm pretraining test:** frozen, LoRA, and scratch training of the same architecture under one compute budget. Cleaner than my single LoRA arm.
- **Shared scoring origins:** one per 5 s block, cycling 100 ms phases. This removes the 50× label overlap my 1 s grid only reduced.
- **Update-anchored features.** A deployed model fires on each update, so my "1 s clock" was a research convenience.
- **TSFM input trick:** feed the trailing 5 s return series so the terminal step is the target; never sum marginal quantiles.
- **Matched-price depth changes** with a fixed reference mid.
- **Half-tick volatility floor.** With 84 % zeros on Nov 7, σ collapses.
- **Hygiene I missed:** checkpoint pinning, the TimesFM-3 licence, Bybit redistribution terms, multiplicity adjustment, leave-one-day-out.
- **B3 runs unconditionally.** With GPUs, my "only if GBDT passes" gate saves nothing.

## 3. Addendum questions

### A. Executable use

**Spot at VIP0 is not an execution venue.** Bybit lists 10 bp maker and 10 bp taker on spot, so even a maker–maker round trip costs 20 bp against a 0.017 bp spread and a 0.4–8.5 bp 5 s std.

**Perps at VIP0 are marginal.** Listed fees are 2 bp maker / 5.5 bp taker: 11 bp taker round trip, 4 bp maker–maker. Taker signals stay dead (my probe's p99.9 predicted mean was 6–14 bp, crash days included). Maker–maker needs a rebate tier; the sources I found disagree on the rebate size, so read it from the account's fee page.

**The plausible use is a maker-side filter in the owner's existing Avellaneda–Stoikov perp code:**
- conditional σ sets quote width;
- tail quantiles trigger quote pulling before toxic flow;
- the median, if it carries any signal, skews the reservation price.

If skill is mostly scale, as I expect, the product is a short-horizon volatility and toxicity forecast. That suits market making and execution timing, not directional taking.

**Horizon.** 100 ms–1 s for quote pulling (quote lifetime plus cancel latency), 5 s for inventory skew. The archive cannot support 100 ms work: it is conflated at about that interval. Bybit's docs list live spot pushes at 10 ms (level 1), 20 ms (level 50) and 200 ms (level 200).

**Consequence for features.** A deployed model reads the 50-level stream, so deployable depth features must fit inside it.

**Recommendation.** Keep the 5 s spot study fixed. Promote the 1 s head (already in `dataset.py`) to a declared secondary. Execution is a follow-on on BTCUSDT perp with our own receive-timestamped recording.

### B. Deployable inference

**The budget is set by the network and the feed, not the model.** Bybit's press release reports moving its matching infrastructure from Singapore to Tokyo. I could not confirm region, zone or round-trip time from an official source; one unofficial blog claims 10–15 ms. Measure it from AWS ap-northeast-1 before designing anything.

| stage | target | status |
|---|---|---|
| feed conflation | 10–20 ms | Bybit docs |
| network round trip | low ms | unmeasured |
| decode → book → features → forecast | p99 ≤ 50 µs | to build |

Compute below ~100 µs is invisible next to the other rows.

- **Model class:** quantile GBDT compiled to native code, or a distilled MLP/TCN under ~100k parameters, on CPU. Ship 5 quantiles plus σ, not 19.
- **TSFMs are out of the hot path.** The addendum's 6–120 ms per series exceeds the feed interval. A GPU does not fix batch-1 latency and adds transfer overhead. No TensorRT.
- **Language: C++, revising my Rust + PyO3 call.** The owner already has a C++ Bybit client and market-making code. One library (book builder, features, tree inference) with pybind11 bindings, so training and serving share feature code.
- **Details:** single pinned thread, no allocation in the hot path, Bybit's binary SBE feeds instead of JSON.

### C. GPU budget for credibility

1. **Seeds.** Five per neural comparator (TLOB, MLPLOB, DeepLOB with a quantile head). Report seed spread beside day-bootstrap intervals.
2. **Three-arm pretraining test** on Chronos-2, whose weights pre-date the whole dataset. Chronos-3 weights were created Nov 27–30 and test starts Nov 29, so contamination cannot be excluded; report it flagged.
3. **Walk-forward retraining** as the secondary protocol. Affordable only with GPUs.
4. **Placebo:** B2 with depth features shifted by one day. Any "gain" exposes a pipeline leak.
5. **Distillation:** large sequence teacher → deployable student, gap reported.

Skip Timer-S1. Slurm access is opportunistic: jobs must checkpoint and resume.

## 4. Merged plan

### Next five experiments

1. **Freeze protocol and baseline ladder.** Regime table, censoring mask, fixed split, rolling recalibration, B0 / B0v / B0s.
   - *Pass:* B0v 80 % coverage within ±3 points on ≥ 10 of 12 test days, crash included. Static calibration reported alongside.
   - *Fail:* > 5 % of rows masked on any day.
2. **Depth test.** GBDT on y/σ: B1 vs B2a (levels 2–10) vs B2b (bands to 5 bp); 5 s primary, 1 s and 30 s secondary.
   - *Pass:* paired day-block 95 % interval excludes zero; B2 better on ≥ 8 of 12 days; survives dropping any one day; negative in calm and crash subsets separately; placebo interval includes zero.
   - *Fail:* publish the null.
3. **Comparator panel (GPU).** Zero-shot Chronos-2/3, TimesFM-2.5, TiRex; B3 × 5 seeds; three-arm Chronos-2. Shared origins.
   - *Beat claim:* positive paired day-block lower bound against each named comparator, Holm-adjusted.
   - *I am wrong if* any zero-shot arm beats recalibrated B0v by > 1 %, or LoRA beats GBDT-B2 by > 0.3 %.
4. **Deployable engine.** C++ replay, features and inference.
   - *Pass:* offline/streaming parity within 0.001 bp; p99 ≤ 50 µs at 1× and ≤ 200 µs at 10× burst with no backlog; distilled model within 0.2 % pinball of the research model.
5. **Live recording and markout gate (no orders).** Record spot and perp level-1 and level-50 streams with receive timestamps from Tokyo for ≥ 14 days. Refit on perp with deployable features only.
   - *Pass:* a quote-pull filter improves net markout per hypothetical passive fill, under a pessimistic fill rule (filled only when price trades through), with day-block interval above zero and improvement on ≥ 70 % of days.
   - *Kill:* if the gain is below the maker fee at the account's real tier, write that the strategy is not viable there.

### Deployment sketch

```
Bybit Tokyo ── SBE L1 (10 ms) + L50 (20 ms), spot and perp
      │
AWS ap-northeast-1, one pinned core  (zone: pick by measured round trip)
      │  C++: decode → book → features → compiled GBDT   p99 ≤ 50 µs
      ▼
σ + 5 quantiles → existing C++ Avellaneda–Stoikov quoter
                  (width, skew, pull) → orders: gated, off this sprint
```

Training stays in Python on the Tübingen GPUs, calling the same C++ features.

## Sources

- Bybit, [Trading Fee Structure](https://www.bybit.com/en/help-center/article/Trading-Fee-Structure).
- Bybit, [WebSocket orderbook push frequencies](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook); [SBE level-50 feed](https://bybit-exchange.github.io/docs/v5/sbe/level-50/sbe-level-50).
- Bybit, [infrastructure upgrade press release](https://www.bybit.com/en/press/post/bybit-upgrades-trading-infrastructure-to-support-deeper-liquidity-tighter-spreads-and-better-execution-bb7fe27ea6211c4c2b8) (Singapore → Tokyo).
- [Unofficial round-trip claim](https://nikhilpadala-site.pages.dev/blog/exchange-co-location-cloud).
- [Bybit guide, conflicting rebate figures](https://www.bybit.com/en/learn/bybit-guide/bybit-trading-fees).
