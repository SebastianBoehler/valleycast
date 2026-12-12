# Round 1 — Fable

## What I measured first

I replayed 2026-12-01…12-05 into a scratch directory (repo untouched) and ran a rough probe: 1 s clock, 5 s target, untuned LightGBM quantile regression, ~86k samples per day. It is a sanity check, not a result: five days, two or three test days, scratch code. I commit to the direction of each finding, not the third decimal.

**1. The brief's data facts describe one calm day. The sample contains a crash.**

| day | mid range | 5 s std (bp) | exact zeros | touch size (BTC) | spread p99 (ticks) | levels 1–10 reach (bp) |
|---|---|---|---|---|---|---|
| 12-02 | 58.8k–60.7k | 1.70 | 26.7 % | 0.54 | 1 | 0.75 |
| 12-03 | 59.6k→50.8k | 6.36 | 6.6 % | 0.26 | 45 | 1.5 |
| 12-04 | 53.6k→41.9k | 7.97 | 1.0 % | 0.13 | 90 | 2.1 |
| 12-05 | 40.9k–45.9k | 8.47 | 0.8 % | 0.075 | 78 | 2.5 |

Trade prices confirm the move. "Spread uninformative" and "26.6 % zeros" hold only in the calm regime. A 28/5/10 split puts the whole crash in test with calm-only calibration.

**2. Levels 1–10 are not deep.** They span a median 0.75 bp on the calm day. The price-space bands are the real "deeper book" treatment.

**3. The outer bands are censored by the 200-level cap.** On calm days the bid 25 bp and 50 bp bands are identical in 38–62 % of rows, and the 50/100 bp bands in 94 %. The brief's "47/77 BTC within 50 bp" is truncated; its asymmetry may be an artefact.

**4. Volatility-scaled no-change is nearly the whole game.** Train 12-01…03, test 12-04/05, mean pinball over 7 quantiles:

| model | 12-04 | 12-05 | 80 % coverage |
|---|---|---|---|
| B0 unconditional | 1.667 | 2.053 | 0.50 / 0.43 |
| B0v (σ from EWMA of 1 s returns × train quantiles of y/σ) | 1.401 | 1.671 | 0.81 / 0.82 |
| B1 GBDT, target y/σ | 1.388 | 1.668 | 0.79 / 0.77 |
| B2 GBDT, target y/σ | 1.387 | 1.664 | 0.80 / 0.79 |

- Unconditional B0 is 19–36 % worse than B0v. GBDT beats B0v by only 0.2–1.0 %; trained on calm days only, it loses by 0.1–1.1 %.
- B2 − B1 is −0.11 % to −0.55 % across five test-day cells. The half-hour block-bootstrap CI excludes zero in four of five.
- Without target standardisation, calm-trained GBDT is 3–7 % worse than B0v.
- Zero-shot Chronos-2 (3,000 sampled points on 12-05; B0v = 1.623, B2 = 1.610): 1 s or 5 s returns 1.636–1.639, 1 s levels 1.642, 5 s levels 1.681–1.700. Statistically tied with B0v; the input representation alone moves it 3–5 %.
- Mean forecast: out-of-sample R² ≤ 0, correlation 0.02–0.06, p99.9 of |predicted mean| 6–14 bp.

## 1. Model strategy

**Recommendation: (d) → (a) → (c), with (b) as one comparator arm, never the product.**

- **GBDT first.** It is the decision vehicle for B1 vs B2: cheap, and "same model, different inputs" is clean.
- **TSFMs as baselines.** Cheap to run, but "we beat Chronos-2" is a weak claim: zero-shot they see one price series and no book, so beating them shows only that features matter. A quant reader will ask whether we beat a volatility-scaled random walk, per day. That is the headline.
- **Own sequence model only if GBDT shows B2 > B1.** Then a TCN or small transformer over the 100 ms band surface can look for shape dynamics hand features miss.
- **Fine-tuning Chronos-2** with covariates belongs in that same stage, as a competitor to our sequence model. Its prior (seasonality, trend) is mostly irrelevant at 5 s, and finance evaluations find TSFMs weak on returns even after fine-tuning (Rahimikia et al. 2025).

**Falsifiable predictions for the full 45 days:**
- Total skill over B0v at 5 s is at most 3 % pinball.
- B2 − B1 lands in [−0.6 %, −0.1 %].
- No zero-shot TSFM beats recalibrated B0v by more than 1 %.
- LoRA-tuned Chronos-2 with B2 covariates does not beat GBDT-B2 by more than 0.3 %.

If these fail clearly, I am wrong about where the signal is and the deep-model track deserves priority.

## 2. Baselines and TSFM fairness

**A ladder, each rung reported:**
1. B0 unconditional (strawman, kept for scale).
2. **B0v**: σ_t × empirical quantiles of y/σ, σ from an EWMA mix (30 s and 300 s half-lives).
3. **B0s**: a scale-only GBDT with volatility, trade intensity, spread, touch size and time of day, and no directional inputs. This is the hard one: it separates "better interval width" from "knows where price is going". I expect it to capture most of B1's gain.

**TSFM protocol:**
- **Clock:** 1 s. 100 ms wastes context on conflation noise; event time breaks their fixed-frequency prior.
- **Input:** run both levels (log-mid minus last value) and returns, 1 s and 5 s spacing. Pick the best per model on calibration days; report all.
- **Context:** 512 and 2048.
- **Output:** native quantile head, differenced against the last mid, with the same rolling recalibration every model gets.
- **Arms:** univariate; Chronos-2 with B1 as past covariates; Chronos-2 with B2 as past covariates. The last two give a free zero-shot B1-vs-B2 contrast.

## 3. Target, representation, loss

- **Predict y/σ_t, not raw bp.** This was the largest effect in my probe.
- **No hurdle head in v1.** Quantile regression handles the atom (quantiles collapse onto zero), and the atom disappears in stress (27 % → 1 %). Report P(zero) calibration as a diagnostic.
- **Loss:** pinball on 19 quantiles (5…95 %), monotone-sorted. Add tail pinball at 1 % and 99 %, since kurtosis is 15–54.
- **Horizons:** 5 s primary and pre-registered; 1 s and 30 s as auxiliary heads and secondary results. Calm-day 1 s returns have lag-1 autocorrelation +0.12, so short-horizon continuation exists.
- **Calibration:** static split-conformal on five calm days will fail in the crash. Use rolling conformalised quantile regression over the trailing N resolved outcomes (N ≈ 6 h), which respects the resolved-outcomes rule.
- **Splits:** rolling origin. For each test day, train through day − 2, calibrate on day − 1. Report calm and stress days separately and pooled.

## 4. Features

**Plausible signal:**
- Cumulative size imbalance over levels 2–5. In my B2 model the 3- and 5-level imbalances ranked first and third by gain, above touch imbalance.
- Net depth change in the 1–5 bp bands over 1–5 s (replenishment versus pulling).
- Signed trade flow in the last 100 ms, which the conflated book has not shown yet. B1 gets this too.
- Price-impact asymmetry: BTC needed to move the mid 1 bp up versus down.
- Spread and touch thinning as stress indicators.

**Likely noise:**
- Individual sizes at levels 6–10.
- Bands beyond 25 bp. Censored and too slow for 5 s. Store the 200-level reach per side in the replay and mask those bands.
- Multi-level OFI at levels 6–10 on a 100 ms conflated feed. Conflation destroys the event ordering OFI relies on; my per-level OFI features carried almost no gain.

**Split the treatment:** B2a = levels 2–10 (level space), B2b = bands to 25 bp (price space). "Depth helps" should say which.

## 5. Stack

- **Research:** Python, polars, LightGBM, torch. Keep it.
- **Replay and features:** Rust with PyO3 bindings. One implementation for training and streaming, so no train/serve skew; golden-test it against the Python replay.
- **Streaming inference:** GBDT compiled to native code (treelite/tl2cgen or ONNX Runtime) called from the Rust engine. A sequence model, if earned, goes through ONNX Runtime with the CoreML provider.
- **Latency claim:** the feed has no receive timestamps, so report compute latency (update in → forecast out) under replay at 1×, 10× and burst. Never imply wire-to-wire.
- **Visualization:** a 2D time × price heatmap (WebGL2 via regl or deck.gl) plus a live depth-profile side panel is the primary view. The three.js 3D valley is a second view and hero image. No WebGPU dependency.
- **Fan versus valley:** the valley is filled, single-hue luminance, and lives only left of the "now" line. The fan is unfilled quantile contour lines in a contrasting hue, only right of "now", on a visibly different background. The revealed path gets a third colour.

## 6. Release and profitability

**Publishable:** a small model, the dataset builder, and the benchmark harness with the baseline ladder.

**Defensible claim:** "On Bybit spot BTCUSDT, 45 days including a 30 % drawdown, the model improves pinball loss over volatility-scaled no-change by X % (day-bootstrap CI), with depth contributing Y %." TSFM results sit in the table, not the title.

**Profitability:** Bybit lists 0.1 % maker and 0.1 % taker for non-VIP spot, so a taker round trip costs 20 bp. My probe's p99.9 predicted mean move is 6–14 bp. Taker trading at base tier is dead, and the write-up should say so. What could survive is maker-side quote skewing or execution timing.

**Required before any trading:**
- our own recorded feed with receive timestamps;
- a queue-position and fill model with adverse selection;
- markouts at 1, 5 and 30 s;
- the actual fee tier;
- gate: positive net markout out of sample on at least 70 % of days.

## Ranked next five experiments

1. **Regime and censoring audit, all 45 days.** Per-day table; fix band censoring. *Pass:* table committed and split protocol frozen before any model sees test days. *Fail:* more than 5 % of rows masked on any day.
2. **Baseline ladder B0 / B0v / B0s, rolling origin.** *Pass:* B0v coverage within 80 ± 3 % on at least 80 % of days after rolling recalibration, and B0s frozen as the reference.
3. **B1 vs B2a vs B2b, GBDT on y/σ.** *Pass:* B2 − B1 ≤ −0.3 % pinball, day-bootstrap 95 % CI excluding zero, B2 better on at least 70 % of days, and negative in calm and stress subsets separately. *Fail:* publish the null for 5 s and report the pre-registered 1 s and 30 s heads.
4. **TSFM panel** (Chronos-2, TimesFM-2.5, TiRex; protocol in §2). *Pass for "beats TSFMs":* GBDT-B2 beats the best recalibrated TSFM arm by at least 1 % with CI excluding zero. *My prediction is falsified* if any zero-shot arm beats B0v by more than 1 %.
5. **Sequence model and TLOB retrain versus GBDT-B2**, with Chronos-2 LoRA as an arm. Run only if experiment 3 passes. *Pass:* at least 0.5 % over GBDT-B2 with CI excluding zero; otherwise ship the GBDT.

## Sources

- Bybit, [Spot Trading: Fees Explained](https://www.bybit.com/en-US/help-center/s/article/Bybit-Spot-Fees-Explained) (rates vary by region).
- [Chronos-2](https://arxiv.org/abs/2510.15821).
- Berti & Kasneci, [TLOB](https://arxiv.org/abs/2502.15757): performance deteriorates net of spread.
- Kolm, Turiel & Westray, [Deep Order Flow Imbalance](https://papers.ssrn.com/abstract=3900141): order-flow inputs beat raw book states; effective horizon about two price changes.
- Xu, Gould & Howison, [Multi-Level OFI](https://arxiv.org/abs/1907.06230).
- Rahimikia, Ni & Wang, [Re(Visiting) TSFMs in Finance](https://arxiv.org/abs/2511.18578).
- Manoharan et al., [UQ-LOB](https://arxiv.org/abs/2609.31491).
