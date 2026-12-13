# Valleycast novelty review | 13 December 2026

**Lead with how the choice of control changes the measured value of depth.** A shifted-depth refit tests whether alignment helps a learner. It cannot establish the true information content of depth. The strongest next model test is a signed hurdle head on identical, high-resolution inputs. It predicts down, unchanged and up probabilities, then the size of each nonzero move.

## 1. Closest 2025–26 results

**Checked** means I opened the linked source and verified what it reports, without rerunning it. I cite the arXiv versions here. **Unchecked** means a hypothesis or priority claim. None of the following comparisons establishes a ranking on Bybit five-second, equal-day, nine-decile pinball loss.

| Study | Data, target and reported result | Controls and reproducibility on Bybit |
|---|---|---|
| **Checked** [Manoharan et al., UQ-LOB, 2026, Table 3](https://arxiv.org/pdf/2609.31491) | Seven Kraken crypto pairs, 5/10/15 s. At 5 s Gaussian intervals cover 68.2% at nominal 68%, only 90.4% at 95%. | Chronological split, resolved context, separate calibration. Reimplement the head on our encoder, convert Gaussian outputs to deciles and score every origin. Exact event inputs unavailable. |
| **Checked** [Berti & Kasneci, TLOB, 2025, §6.2 and Table 6](https://arxiv.org/pdf/2502.15757) | Binance BTC perpetual, smoothed trend at 10/20/50/100 steps. At 50, F1 is 48.54% versus DeepLOB 45.13%. Section 6.2 and footnote 4 disagree on cadence. | Final-day test and attention ablations. Adapt TLOB and MLPLOB to the same causal grid and decile head. Avoid equating 50 steps with 5 s. |
| **Checked** [Wang, 2025, Tables 1–2 and §5.3](https://arxiv.org/pdf/2506.05764) | Bybit BTC/USDT, 100–1,000 ms. Raw 1 s binary scores are about 0.65 for logistic regression and XGBoost versus 0.64 for DeepLOB. The text discusses accuracy and F1 without clearly labeling Table 2. | One-day split. Depth changes eligible rows. Refit raw-input baselines on identical origins. |
| **Checked** [Bieganowski & Ślepaczuk, 2026, §§3–4](https://arxiv.org/pdf/2602.00776) | Five Binance perpetuals, 1 s inputs, **3 s** mid returns. The authors find stable CatBoost feature rankings across assets and evaluate R² and directional loss. | Purged rolling folds. Reproduce the feature comparison. Ranking stability alone cannot establish incremental skill. |
| **Checked** [Shabashev, 2026, Tables 4, 7–8](https://arxiv.org/pdf/2611.14117) | Bitstamp/Bitfinex Level-3 pretraining, Bitstamp BTC/USD microprice. Fine-tuning beats boosting in return correlation across 15/15 window–horizon cells at 0.2/0.5/1 s. At 5 s neither head clearly beats imbalance. | Embargo, paired block intervals, later windows. No 5 s boosting comparison. Individual orders unavailable. |
| **Checked** [Linna et al., LOBERT, 2025, revised 2026, Table 3](https://arxiv.org/pdf/2511.12563) | Four US stocks, 10/50/100 events. Full-coverage macro-F1 at 10 is 0.51 versus 0.44 for DeepLOB, tied at 0.55 at 100. | Retrained comparator and coverage curves. Message stream unavailable. |

**Referee priority.** Run UQ-LOB’s head and TLOB/MLPLOB first. Include an equally informed tree baseline. Discuss both message models separately from generic time-series models. **Checked.** I found no matched depth placebo in those comparisons.

## 2. What survives the novelty search?

- **Checked, direct methodological precedent.** [Ning & Zhu, §4.3](https://arxiv.org/pdf/2610.32379) shift electricity-market text inputs by 28 days, refit with shifted inputs in training and prediction, and retain numerical features and targets. This already tests whether alignment adds skill.
- **Checked, close crypto precedents.** [Jeon, §4.3 and Table 1](https://arxiv.org/pdf/2607.09230) refits after 64 trade-flow shuffles within month, symbol and liquidity state, holding the book fixed. On Binance BTC/ETH futures, the pooled mean improvement across log loss and Brier score is 0.010 for both 1- and 5-minute liquidity states. BTC evidence is weaker. [Ding & Zhai](https://arxiv.org/pdf/2611.05218) compare Hyperliquid BTC/ETH/SOL wallet features against 200 activity-matched cohorts. One-second ridge R² rises from 10.88% to 12.31%. Transfer the control design. Bybit lacks wallet IDs.
- **Checked, prior ingredients.** [Tran et al.](https://arxiv.org/pdf/2203.07922) already mask book levels and find the best quotes dominate. [Zhang et al.](https://arxiv.org/abs/1906.04404) forecast return quantiles from books. [HFformer](https://arxiv.org/pdf/2302.13850) uses quantile loss for Bitcoin. [Negative controls](https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/), [day-aligned circular label shifts](https://arxiv.org/pdf/2608.21888) and [truncated time-shift surrogates](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002758) have distinct assumptions. A fixed historical donor supplies no exact randomization test.
- **Checked, direct attribution threat.** [Hooker, Mentch & Zhou, pp. 12–16](https://arxiv.org/pdf/1905.03151) compare [leave-one-covariate-out](https://arxiv.org/abs/1604.04173), permutation and conditional replacement with retraining. [ROAR](https://arxiv.org/pdf/1806.10758) tests removal with retraining. [Covert et al., Tables 6–8](https://jmlr.org/papers/volume22/20-1316/20-1316.pdf) show that zeroing, surrogate masking and retraining can change explanation rankings.

**Unchecked priority.** I found no exact precedent combining past-only depth shifts, matched refits, masking and preregistered seed-by-day comparisons for seconds-level mid-price deciles. Claim a domain-specific empirical comparison. Avoid claiming invention or identification of pure information.

**Why the ratios mislead.** E14 refits DeepLOB with standardized zeros across nine levels. DeepLOB gains 3.13% over zeroed depth but only 0.271% over previous-day depth. That ratio measures sensitivity to the control. The hybrid gains less against zeroing (0.245%) than against the shift (0.333%). The 0.014–0.017% masking gap comes from a different learner, a GBDT trained on stacked real, missing and shifted copies. Those contrasts measure different things. A previous-day shift preserves within-block structure but can disrupt dependence on today’s touch, trade flow and volatility. [Conditional permutation](https://arxiv.org/abs/2006.04628) addresses dependence, and [model-X knockoffs](https://arxiv.org/pdf/1610.02351) require swap exchangeability (**checked**). Lagging alone guarantees neither.

## 3. Five mechanisms to transfer

**Proposals, unchecked.** Separate observation timing, outcome structure, spatial dependence, adaptation and attribution.

1. **Timing, speech and neuroscience.** Encode elapsed time between actual trades. Separately estimate how activity decays after a trade burst.
2. **Outcome structure, weather nowcasting.** Predict whether the midpoint moves. Estimate magnitudes by sign, invert the mixture and check P(Y < q) ≤ τ ≤ P(Y ≤ q) by activity bucket.
3. **Spatial dependence, physics.** Pool volume by tick distance. Test bid/ask reflection symmetry through shared weights on observed sides.
4. **Adaptation, ads.** Update a small prediction head on delayed feedback. Separately test a change detector that gates full refits.
5. **Attribution, epidemiology and econometrics.** Match past donors on observed market state. Test whether a classifier can still distinguish aligned and donor inputs on later days.

## 4. Continual training

**Checked.** [Tsaknaki et al., abstract](https://arxiv.org/abs/2307.02375) improve Nasdaq order-flow and impact predictions with online regime detection. [Jha et al., §3](https://arxiv.org/pdf/2010.01241) found longer training windows useful for Coinbase BTC at 2 s. [Shabashev, p. 5](https://arxiv.org/pdf/2611.14117) found recency helped token loss more convincingly than downstream correlation. [Dutta](https://arxiv.org/pdf/2607.28577) reports 0.0428% lower negative log likelihood than continuous maintenance from selectively promoting refits across 48 Binance weeks at **300 s**. [Fentazi et al., abstract](https://arxiv.org/abs/2610.12232) show premature labels can inflate adaptation gains on nonfinancial benchmarks.

**Proposed causal test.** Leave E12/E19 frozen. Tune on historical whole days, purge labels crossing split boundaries, then register a separate untouched window. Compare frozen hybrid, recalibration alone, hourly head-only updates with the encoder frozen, and equal-budget daily 28-day refits with uniform versus exponential weights. Freeze the half-life before testing. Treat this as historical replay. Predict and log first. Update only from archived origins whose five-second outcomes are fully observed, including data and compute delay. Reject updates spanning gaps. Never expose labels as features. Carry state across midnight and verify prefix replay. Log checkpoint hashes, update completion and lag. Keep serving the prior checkpoint until each update finishes. Test head updates against recalibration first. Use equal-day pinball, paired consecutive-day blocks, matched seeds and Holm correction. Report worst-day loss and calibration.

## 5. Expected gain × feasibility

**Unchecked ranking.** Evidence in parentheses motivates each bet.

1. Signed hurdle hybrid with monotone conditional quantiles (E14 hurdle GBDT gained 0.237% over B2n).
2. Small trade-event encoder alongside the current snapshot (E17 one frame retained 90% of touch gain). First give trees and an MLP all eight current touch/flow channels.
3. Pretrain across symbols with tick-size conditioning and asset-specific heads (E10 pooling hurt larger ticks).
4. Delayed public cross-venue trades with reverse-direction controls (E07’s perpetual gain was fragile). Exchange timestamps cannot establish arrival order.
5. Binned Hawkes model on observed trades and quote changes. **Checked** [HawkesTime, 2026, §4.2](https://link.springer.com/article/10.1007/s10203-026-00570-z) beats pure Hawkes on BTC/USD next-move sign accuracy in 30-minute train, two-minute test windows. Conflation limits direct replication.
6. Compact Mamba/S4 (limited history gain). **Checked** [Mohl et al.](https://arxiv.org/pdf/2610.28753) decode imbalance from equity message states. This provides no five-second forecast comparison. Exclude reconstructed individual orders.

## 6. Referee verdict today

**Judgment.** ICAIF is borderline given the strong controls and pending confirmation. I would request major revisions at TMLR for generalizability. I lean weak reject at NeurIPS main on methodological novelty and at D&B on benchmark breadth. I would reject at a finance journal pending independent venue and regime evidence.

### Three additions, in order

1. Complete E12/E19 on the first 28 certified days from 14 December 2026. Report failures alongside successes.
2. Compare all controls within each learner. Include a native touch-only architecture and earlier real depth windows matched on spread, activity and volatility. Require gains over both touch and donor. Report donor balance and coverage.
3. Replicate on another public venue and release a rebuildable benchmark with matched-input baselines, manifests and origin IDs.
