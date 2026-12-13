# What survives the controls? Decomposing 5-second order-book forecast skill on public crypto archives

Draft, 2026-12-13. Every number below comes from a committed script and is logged in
[`docs/log.md`](log.md), with the pre-registration it was tested under. Results marked
*pending* are running or waiting for forward days.

## Abstract
We forecast the Bybit BTC/USDT spot mid-price 5 s ahead as nine deciles, using only public
exchange archives, and ask a narrow question: does the order book beyond the best quotes help?
We answer it under a set of negative controls that are standard in empirical economics but rare in
limit-order-book (LOB) forecasting:
- whole-day, time-ordered splits with an untouched replication period;
- update-anchored features that a truncation test proves causal;
- **time-shifted placebos** that keep each feature family's distribution but break its timing;
- seed × day inference;
- decision rules fixed in a pre-registration committed to GitHub before each test.

The paper's main point is that these controls change conclusions. Nine times in this project a
result that would have been reported under the usual protocol changed sign, size or meaning once a
control was added (Section 5.1). The findings that survive:
1. **Top-of-book skill is mostly not volatility.** A gradient-boosted quantile model on
   top-of-book features beats a volatility-scaled random walk by 6.3 % pinball on all 23 test
   days, and by 4.6 % once the random walk is recalibrated as carefully as the model. An
   order-robust (Shapley) decomposition puts 13 % of the skill in a scalar width, 42 % in the
   symmetric shape and 58 % in direction. With half of all outcomes at exactly zero, direction
   sits in the asymmetric inner deciles, not in the median.
2. **Depth adds a small, real increment.** Scale-free depth features add +0.24 % (10 seeds, 23/23
   days); a placebo built from the previous day's depth adds nothing (−0.004 %). The same
   placebo-controlled answer comes from four model families (GBDT +0.24 %, MLP +0.18 %, a raw-book
   transformer +0.33 %, DeepLOB +0.27 %), under every LightGBM setting tried, at every horizon
   from 1 to 30 s (largest near 5 s), and on ETH, SOL and DOGE. It reverses on the largest-tick
   pair (ADA) and vanishes in a crash period.
3. **Removal ablations can overstate depth tenfold.** Zeroing DeepLOB's depth channels costs
   3.1 %; the placebo, which keeps the input distribution, says depth is worth 0.27 %. Removal
   measures architecture damage as well as information.
4. **The raw book beats hand features, and published deep models do not.** A hybrid of the
   top-of-book features and a causal transformer over the last 10 s of the raw 100 ms book grid
   beats the GBDT with depth by +0.43 % (23/23 days). Most of that gain is neither depth nor
   history: a window of one 100 ms frame keeps 90 % of the touch-only gain, and removing the
   100 ms trade channels loses 60 % of it. In a pre-registered replication on the crash period
   the hybrid again beats GBDT on every day (+0.21 %, 12/12) and the raw touch input again
   carries the gain, while depth inside the hybrid adds nothing. DeepLOB, the published baseline, is behind GBDT on top-of-book features in both
   periods (−0.22 %, −0.82 %).
5. **The perpetual's lead over spot** is confined to ≲ 100 ms, does not replicate in the crash
   period, and appears longer against a weaker own-market baseline.
6. **Time-series foundation models** recover at most about half of the top-of-book model's skill
   over the random walk, and only when given the order-book covariates the GBDT is built from.
   LoRA, full fine-tuning, 1 s inputs and known-future covariates do not change this.

We release the evaluator, the manifests, a C++ replay engine that is bit-exact with the research
pipeline, a viewer, and a forward test whose models were hashed and committed before its first
day existed.

## Related work and what we build on

Every source below was opened and checked (`docs/related/sources.md`, BibTeX in
`docs/related/refs.bib`).

**Deep learning on limit-order books.** DeepLOB [zhang2019deeplob] learns spatial and temporal
book structure with convolutions and an LSTM. TLOB [berti2025tlob] adds dual attention and finds
that predictability has declined over time. The LOBCAST benchmark [prata2024lobcast] shows large
out-of-sample drops for 15 published models. Lucchese et al. [lucchese2024shortterm] find
short-term predictability almost everywhere and show that the book representation matters. Kolm
et al. [kolm2023deep] find that stationary order-flow inputs beat raw book states. Briola et al.
[briola2025deep] show that microstructure, including tick size, governs how well deep models work.
On Bybit BTC/USDT, Wang [wang2025exploring] finds that logistic regression and XGBoost on good
inputs match DeepLOB. Our ladder sits in this line: a strong GBDT on hand-built features, raw-book
sequence models (E14), and DeepLOB itself as the published baseline.

**Is depth informative beyond the touch?** Tran et al. [tran2022informative] find that the best
levels carry most of the information, with a residual gain from deeper levels. Xu, Gould and
Howison [xu2018multilevel] relate multi-level order-flow imbalance to *contemporaneous* mid-price
changes. Sirignano and Cont [sirignano2019universal] report a universal, pooled price-formation
model across stocks. Our E10 finds the opposite for crypto pairs of different tick sizes: pooling
helps BTC and hurts the large-tick pairs. Bieganowski and Ślepaczuk [bieganowski2026explainable]
find stable GBDT feature effects across crypto assets at 1 s. What we add is the size of the depth
increment *under a negative control*. To our knowledge, a time-shifted copy of a feature family
has not been used as a placebo in LOB forecasting. The nearest design we found is a time-shifted
placebo for text features in electricity-price forecasting [ning2026llm]. Jeon [jeon2026orderflow]
refits after shuffling trade flow within month, symbol and liquidity state on Binance futures, and
Ding and Zhai [ding2026wallet] compare wallet features with activity-matched cohorts on
Hyperliquid; both are refit-against-a-null designs close to ours. The idea is the
negative-control exposure of epidemiology [lipsitch2010negative].

**Attribution by removal, permutation and placebo.** None of our attribution tools is new.
Leave-one-covariate-out refits [lei2018loco] and remove-and-retrain [hooker2019roar] measure
importance by removal; Covert et al. [covert2021removing] show that zeroing, surrogate masking
and retraining are different removal operators that can rank features differently. Hooker,
Mentch and Zhou [hooker2021unrestricted] show that permute-and-predict extrapolates and that
refitting with a permuted copy ("permute-and-relearn") avoids it; our placebo is that design with
a whole-day time shift as the permutation. Model-X knockoffs [candes2018panning], their time-series
version [chi2021tski] and conditional importance [blesch2023conditional] build nulls that keep the
dependence on the other inputs, which a time shift does not guarantee. Harris's shift test
[harris2020shift] uses time shifts as a null for dependence between series. Our placebo therefore
tests a *marginal* null: it measures the value of correct within-day timing of a family, given
the other inputs and a donor day that shares slow regime state with the target day. It is not a
measure of total information. What we add is a measured comparison of removal, in-model masking
and the placebo for the same feature family, within the same learners, on LOB forecasts.

**Distributional forecasts at seconds.** UQ-LOB [manoharan2026uqlob] gives uncertainty-aware
5–15 s crypto LOB forecasts from already-resolved windows, the closest target to ours. We score
deciles with the pinball loss, a strictly proper scoring rule for quantiles
[gneiting2007strictly; koenker1978regression]. Our online recalibration is in the spirit of
adaptive conformal inference [gibbs2021adaptive], and conditional calibration follows Gneiting and
Resin [gneiting2023regression]. Holý [holy2025pitfalls] warns that continuous distributions misfit
discrete high-frequency price changes. At 5 s our version of this is the 49 % atom at exactly zero.

**Foundation models on financial series.** We use Chronos [ansari2024chronos], Chronos-2
[ansari2025chronos2], Chronos-3 [chronos3blog2026], TimesFM [das2024decoder; timesfm25card] and
TiRex [auer2025tirex] zero-shot and, for Chronos-2, with LoRA [hu2021lora]. Upadhyay
[upadhyay2026tsfm] pre-registers a panel of frozen foundation models on index futures at 5–120 min
and finds 0 of 160 cells beat no-change. Noguer i Alonso and Franklin [noguer2026pretrained] and
Rahimikia et al. [rahimikia2025revisiting] report small or no gains on equity returns. Wan et al.
[wan2026forecastcollapse] document near-flat "forecast collapse" on hourly returns. Fu et al.
[fu2024financial] show that continual pre-training on financial data helps. Das et al.
[das2026multivariate] find multivariate Chronos-2 gains on related monthly series. Finance-native
models exist for K-lines (Kronos [shi2025kronos]), trades (TradeFM [kawawa2026tradefm]), orders
(MarS [li2024mars]) and LOB messages (LOBERT [linna2025lobert]; LOBench [zhong2025lobench]).
Shabashev [shabashev2026finetuning] reports that a fine-tuned Level-3 order-flow model beats GBDT
at sub-second crypto horizons, but not clearly at 5 s. Event-level models such as MBOFormer
[schaurecker2026mboformer] and diffusion forecasters such as LOBGrad [chen2026lobgrad] are recent
alternatives to snapshot models. Bybit's conflated feed does not identify individual orders, so we
test adaptation on the observed features instead (E16).

**Methods we build on.** Order-flow imbalance [cont2014price]; the micro-price
[stoikov2018microprice]; HAR-style volatility scaling [corsi2009simple]; LightGBM quantile
regression [ke2017lightgbm]; transformers [vaswani2017attention] with masked-span pretraining
after masked autoencoders [he2021mae]; Diebold–Mariano-style paired loss comparisons
[diebold1995comparing], here as a paired day bootstrap.

## 1. Data and clock
- **Source:** Bybit public archives. Spot `ob200` (200-level snapshots plus deltas at about a
  100 ms push cadence) and trades for BTCUSDT; the linear perpetual for BTCUSDT (E07, E09); spot
  for ETH, SOL, DOGE and ADA (E10). SHA-256 manifests are verified for every day.
- **Book replay:** deterministic. The C++ engine `vcengine` is bit-identical to the Python replay
  on every row and all 58 columns (E05; BTC 2026-10-04 for E10).
- **Clock:** forecast origins are shared by all models, one per 5 s block, with 100 ms phase
  cycling through the block. Features use only messages with `ts ≤ t`. A truncation test checks
  this: features are bit-identical when every message after t is deleted or perturbed. Training
  origins are every 2 s.
- **Validity:** a row is excluded if a reset, an update-id gap or a > 1 s book stall falls in
  [t − 60 s, t + 5 s]. Across 102 days there were 0 update-id gaps and 0 crossed books (E1).
  The > 1 s rule also masks quiet weekend periods. A relaxed rule changes no headline number
  (E1). Because the mask looks 5 s ahead, E11 refits under a causal "eligible at t" mask; the
  depth result is unchanged (+0.233 %, 23/23 days).
- **Feed censoring:** ob200 reaches only about 8–16 bp from the mid. Depth bands at 25 bp and
  beyond are censored and not used. The viewer hatches them as unobserved.

## 2. Target, models, metric
- **Target:** y = 5 s mid change in bp, modelled as z = y / σ with
  σ = max(rv₃₀₀, 0.05) · √5, with rv₃₀ standing in when rv₃₀₀ is missing; all causal.
- **B0v:** σ times the training-set deciles of z (a volatility-scaled random walk).
- **B1 (32 features):** returns, realised volatility, mid-move counts, spread, level-1 sizes and
  imbalance, level-1 OFI and trade flow, at 1, 5 and 30 s.
- **B2n (66 features):** B1 plus 34 scale-free depth features: cumulative and per-level
  imbalances through level 10, normalised multi-level OFI for levels 2–5, and relative changes in
  near-touch band depth.
- **Learner:** LightGBM quantile regression, one model per decile, early stopping on the last 5
  training days.
- **Score:** mean pinball loss over the nine deciles. Skill is 1 − loss / loss_reference. We also
  report 80 % coverage and width.
- **Weighting:** every test day counts equally. Loss is averaged within a day, then across days,
  so a volatile day with many valid rows cannot dominate. Row weighting moves the headline
  contrasts by at most 0.03 percentage points (`e18_weighting.py`).
- **Status of each claim:** *confirmatory* (pre-registered, tested on data not used for any
  earlier decision), *registered-exploratory* (pre-registered, but on data seen before), or
  *exploratory*. Split R was registered before download, but has since been used for many
  decisions, so only the forward test E12 is fully confirmatory. The ledger in
  [`docs/claims.md`](claims.md) gives the status, controls and ablations of every claim.
- **Inference:** a day bootstrap (4000 replicates) with a 3-day block bootstrap as a check, and a
  seed × day bootstrap where seeds vary.

## 3. Splits
| Split | Train | Calibration | Test | Character |
|---|---|---|---|---|
| R (replication) | 2026-09-01 … 09-28 | 09-29 … 10-03 | 10-04 … 10-26 (23 d) | calm; registered before download |
| main | 10-27 … 11-23 | 11-24 … 11-28 | 11-29 … 12-10 (12 d) | crash; exploratory |
| forward | 11-13 … 12-10 (refit) | — | first 28 certified days from 12-14 | registered before the days exist (E12) |

## 4. Results

### 4.1 Where the top-of-book skill comes from (E04, E08, E14; split R)
| What is kept from the forecast (10-seed ensemble) | Skill vs B0v | Share of B1 |
|---|---|---|
| One predicted width on a fixed symmetric shape | +0.88 % | 14 % |
| Symmetric per-decile half-widths, median 0 | +2.49 % | 39 % |
| Own asymmetric shape, median removed | +5.29 % | 84 % |
| B1, full | +6.30 % (23/23 days) | 100 % |
| B1 vs online-recalibrated B0v | +4.56 % [+4.22, +4.93] | — |

| Shapley share of B1's skill (all 24 orders) | Width | Symmetric shape | Asymmetry | Median |
|---|---|---|---|---|
| B1 | 12.9 % | 29.3 % | 39.5 % | 18.3 % |
| B2n | 12.6 % | 29.5 % | 34.7 % | 23.3 % |

- **Mostly not volatility.** A scalar width explains 13 % of B1's skill in every order of the
  decomposition. Width and symmetric shape (tail weight vs zero mass) together explain 42 %
  (39–46 % across orders); the remaining 58 % is directional. The sequential table above is one
  of the 24 orders; the individual layers move by up to 8 points with the order, the
  symmetric/directional split by at most 4 (`e14_shapley.py`). Depth moves skill from asymmetry
  towards the median.
- **Direction matters more than the median suggests.** The median's correlation with y is only
  0.18 and B1 puts it within 0.01 bp of zero on 72 % of rows. But half of all outcomes are exactly
  0, so the directional signal sits in the asymmetric inner deciles.
- **Erratum.** An earlier version (E08, Rule S) called 76 % of the skill "scale". That
  decomposition kept the forecast's asymmetry; an independent referee caught the error.
- **Not catch-up.** Refit on y from t + 250 ms to t + 5 s with inputs frozen at t, B1 keeps
  +5.08 % (82 %). The first 250 ms are very predictable (+9.9 %) but tiny: std 0.24 bp, and only
  7.7 % of rows move.
- **The baseline needs recalibrating too.** Causal online pinball recalibration improves B0v by
  1.8 % and leaves B1 and B2n unchanged. The fair top-of-book margin is therefore +4.6 %.
- **Regime.** In the main-split crash period B1 beats B0v by +2.69 %, still on 12/12 days.
- **Horizon (E17-B).** B1's skill over B0v falls monotonically with horizon: +9.9 % at 1 s,
  +8.2 % at 2 s, +6.3 % at 5 s, +4.2 % at 10 s, +1.7 % at 30 s, as the zero share falls from
  81 % to 12 %.

### 4.2 Depth, under placebo control (E02, E04, E08, E11, E17)
| Comparison (split R) | Skill | 95 % interval | Days better |
|---|---|---|---|
| B2n vs B1, 10-seed ensemble | +0.236 % | [+0.205, +0.266] | 23/23 |
| B2n vs B1, seed × day | — | [+0.158, +0.294] | 10/10 seeds > 0 |
| B2n vs previous-day placebo | +0.240 % | [+0.214, +0.266] | 23/23 |
| placebo vs B1 | −0.004 % | [−0.015, +0.007] | 11/23 |
| B2n vs B1, late target (t + 250 ms → t + 5 s) | +0.180 % | [+0.155, +0.203] | 23/23 |

- **Main split (crash):** B2n vs B1 +0.003 % [−0.03, +0.04]. Depth adds nothing when 5 s
  volatility is four times higher.
- **The protocol overturned a claim (E02).** On the main split, the original 44-feature depth set
  "helped" (+0.08 %, CI excluding zero). A previous-day placebo matched it, so the claim was
  withdrawn before any replication.
- A cyclic-donor bug in the placebo, found by a referee, inflated the E04 contrast. The corrected,
  non-cyclic placebo is used from E08 on.
- **Which depth (E11).** Depth beats a touch-equivalent control that gives B1 the same
  transforms of level 1 (B2n vs B1T +0.161 % [+0.128, +0.189], 22/23). Cumulative and band
  aggregates carry 89 % of the gain; individual ranks 2–5 carry 12 % (the registered rank-only
  claim A2 fails on one negative seed).
- **Placebo lags (E11).** Against depth lagged within the day by 5 min, 1 h, 6 h and 24 h, B2n
  gains +0.233 %, +0.243 %, +0.259 % and +0.255 % (22–23/23 days). Depth lagged by ≥ 1 h is worth
  nothing over B1; the book state that helps at 5 s does not persist over minutes.
- **State-matched null (E20, registered).** A referee can object that the previous-day placebo
  breaks depth's link to the current market state and so handicaps the refit. Against depth drawn
  from a random previous-day row in the same state stratum (volatility, trade count, L1 imbalance,
  spread), B2n gains +0.210 % [+0.184, +0.235], 23/23 days (3 seeds, train Sep 2–28), against
  +0.212 % for the previous-day placebo and +0.216 % for removal. Trade-flow features behave the
  same way (+0.277 % matched, +0.274 % removal). The donor gain Ĝ = 1 − L(placebo)/L(removal) is
  within ±0.03 % for every family and donor, even though a classifier tells donor from aligned rows
  apart with AUC 0.91–0.997: the GBDT simply ignores misaligned inputs. One registered check
  failed: depth lagged two days is 0.016 % [0.007, 0.025] less harmful than one day (7 % of the
  depth value), so the previous-day placebo is not an exactly clean null for depth. The registered
  positive control also failed: top-of-book features add nothing once depth and trades are in the
  model (removal −0.08 %), and every control agrees on that.
- **Causal mask (E11).** Refit on rows eligible at t, without the forward-looking validity mask:
  +0.233 % [+0.197, +0.269], 23/23.
- **The learner's own settings (E17-A, registered).** Under seven LightGBM settings (15 to 255
  leaves, learning rate 0.03 and 0.1, minimum leaf 100 to 5000, with and without bagging), depth
  helps every time: +0.06 % to +0.22 %, 20–23/23 days. The gain is smallest with 15 leaves:
  depth's information is in interactions a shallow tree cannot use. The default setting is within
  0.06 % of the best.
- **Horizon (E17-B, registered).** Depth vs its placebo is positive at every horizon tried:

| Horizon | 1 s | 2 s | 5 s | 10 s | 30 s |
|---|---|---|---|---|---|
| B2n vs placebo | +0.111 % | +0.172 % | +0.240 % | +0.167 % | +0.089 % |
| Days better | 21/23 | 23/23 | 23/23 | 23/23 | 22/23 |
| Placebo vs B1 | −0.009 % | −0.053 % | −0.004 % | +0.000 % | −0.004 % |

  The increment peaks near 5 s, the horizon fixed in the brief before any data was seen. At 1–2 s
  most outcomes are still zero and the touch dominates; by 30 s the book state at t has been
  overwritten.

### 4.3 Model families: simple baselines, neural models and DeepLOB (E14, E15; split R)
Every arm is scored on the same 372 951 rows and 23 days. Neural arms are 3-seed ensembles; GBDT
arms are 10-seed ensembles (which favours GBDT).

| Model | Inputs | vs B0v | vs GBDT B1 |
|---|---|---|---|
| Gaussian random walk | σ | −2.04 % | −8.90 % |
| B0v (volatility-scaled random walk) | σ | — | −6.72 % |
| B0v + micro-price offset [stoikov2018microprice] | σ, level 1 | −0.01 % | −6.73 % |
| HAR-style scale [corsi2009simple] | σ, \|y\| history | +0.58 % | −6.10 % |
| Linear QR, classic OFI / imbalance / micro-price set | 9 features | +2.66 % | −3.88 % |
| Linear QR on B1's 32 features | B1 | +3.67 % | −2.81 % |
| DeepLOB [zhang2019deeplob] | raw book, 10 levels | +6.10 % | −0.22 % |
| MLP | B1 | +6.21 % | −0.10 % |
| **GBDT B1** | B1 | +6.30 % | — |
| GBDT B2n | B1 + depth | +6.52 % | +0.24 % |
| Hybrid, depth channels zeroed | B1 + 10 s of raw touch | +6.69 % | +0.42 % |
| **Hybrid** (MLP on B1 + causal transformer) | B1 + 10 s of raw book | **+6.92 %** | **+0.66 %** |

- **The classic linear benchmark recovers 42 % of B1's skill**; the same 32 features in a linear
  model recover 58 %. Nonlinearity is worth the rest. The micro-price shift adds nothing on BTC,
  where the spread is almost always one tick.
- **The published deep baseline does not beat GBDT.** DeepLOB is 0.22 % [−0.33, −0.11] behind
  GBDT B1 and 0.45 % behind B2n, in line with LOBCAST [prata2024lobcast] and with Wang
  [wang2025exploring] on the same pair.
- **The raw touch is the largest gain after B1 itself.** The hybrid with depth zeroed beats the
  MLP on B1 by +0.517 % [+0.482, +0.552], 23/23. Adding depth channels gives a further +0.245 %
  (vs zeroed) and +0.333 % (vs placebo). The hybrid beats GBDT B2n by +0.428 %
  [+0.353, +0.501], 23/23, and DeepLOB by +0.88 %, 23/23.
- **It is the state at t, not the history (E17-C, registered settings).** The touch-only hybrid's
  gain over the MLP by window length and other settings (3 seeds each):

| Setting | Touch-only hybrid vs MLP on B1 | Depth gain (full vs touch-only, R3) |
|---|---|---|
| 1 frame (100 ms) | +0.466 % (23/23) | +0.223 % (23/23) |
| 20 frames (2 s) | +0.547 % (23/23) | +0.190 % (22/23) |
| 100 frames (10 s, default) | +0.517 % (23/23) | +0.245 % (18/23) |
| 300 frames (30 s) | +0.638 % (23/23) | +0.207 % (20/23) |
| width 32 / 128 | +0.596 % / +0.458 % | +0.131 % / +0.286 % |
| trade channels zeroed | +0.203 % (21/23) | +0.116 % (21/23) |

  The last 100 ms frame of the raw book and trades carries 90 % of the gain; 30 s of history adds
  about 0.12 %. The 100 ms trade flow (signed volume and count) matters most: without it the gain
  falls by 60 %, although B1 already has trade flow at 1, 5 and 30 s. The depth gain holds under
  every setting (R3, Holm over all 16 registered E17 tests: every one passes).
- **The baselines' ranking depends on the regime (E15 main).** In the crash period the
  train-fitted shape of B0v is too wide (80 % coverage 0.82) and the Gaussian random walk beats it
  by 1.25 %, the reverse of split R. The linear baselines fall to the random walk's level, while
  GBDT B1 keeps +2.8 % on 12/12 days and beats every simple baseline by at least 1.6 %.
- **Pretraining does not help at this budget.** Masked-span pretraining [he2021mae] costs 0.11 %;
  next-step pretraining is neutral.
- **Modelling the zero atom exactly helps GBDT (E14 tier 1).** A signed hurdle model
  (P(down, zero, up) plus |z| quantiles on each side, inverted to deciles) beats the quantile GBDT
  by +0.23 % (23/23) with or without depth, as much as depth itself. Weighting the loss by σ does
  not help.
- **Clock control.** Adding time of day changes almost nothing (+0.03 to +0.05 %); with the clock
  given, depth still adds +0.24 % and the placebo is neutral.
- **Crash-period replication (registered, M1–M4).** Written and committed before any neural fit
  on the main split; 3 seeds per arm, 12 test days.

| | Contrast | Split R | Crash period | Verdict |
|---|---|---|---|---|
| M2 | hybrid vs GBDT B2n | +0.428 % (23/23) | +0.214 % [+0.125, +0.339] (12/12) | holds (Holm) |
| M3 | hybrid with depth zeroed vs MLP on B1 (raw touch) | +0.517 % (23/23) | +0.116 % [+0.020, +0.295] (9/12) | holds (Holm) |
| M1 | hybrid: depth vs placebo | +0.333 % (19/23) | +0.106 % [−0.013, +0.208] (10/12) | fails |
| M4 | hybrid: depth vs zeroed | +0.245 % (18/23) | +0.010 % [−0.024, +0.052] (7/12) | fails |

  The raw-book result replicates at about half its size, in a period where every model's skill
  over B0v is less than half as large. Depth does not, matching GBDT (+0.001 %) in the same
  period. DeepLOB is 0.82 % behind GBDT B1 on every crash day.
- **Status.** Exploratory on split R, registered-replicated on the crash period (which earlier
  experiments had seen, so not fully out of sample). The hybrid's window length, width and trade
  channels are ablated in E17-C (above).

### 4.4 The same depth question in every family
| Family | Depth vs previous-day placebo | Days | Placebo vs no depth |
|---|---|---|---|
| GBDT (10 seeds) | +0.240 % | 23/23 | −0.004 % |
| MLP (3 seeds) | +0.18 % | — | — |
| Raw-book transformer hybrid (3 seeds) | +0.333 % [+0.251, +0.405] | 19/23 | −0.088 % |
| DeepLOB (3 seeds) | +0.271 % [+0.200, +0.349] | 22/23 | — |
| Chronos-3-small, depth vs top-of-book covariates (zero-shot) | +0.366 % (no placebo) | 23/23 | — |
| Chronos-3-base, depth vs top-of-book covariates (zero-shot) | +0.253 % (no placebo) | 21/23 | — |

- The four trained families give +0.18 % to +0.33 %.
- **Removal ablations overstate depth.** Zeroing DeepLOB's depth channels costs 3.13 %, more
  than ten times its placebo contrast. A network whose convolutions span ten levels is damaged,
  not merely deprived of information, when nine levels are zero. The placebo keeps the input
  distribution and breaks only the timing, so it measures information. For the transformer,
  whose depth enters as extra channels, removal and placebo roughly agree (+0.25 % vs +0.33 %).
  Depth ablations by removal in LOB deep-learning work should be read with this in mind.
- **Masking inside one model understates depth.** A GBDT trained on stacked copies with real,
  missing and placebo depth credits depth with only +0.014–0.017 % when the input is switched at
  test time, against +0.22 % from refitting. Removal overstates and in-model masking
  understates. The refit against a placebo arm is the control we rely on. It measures the
  value of correct timing given the donor day, not total information, and the three numbers
  come from different learners, so they should not be chained into a single ratio. Within the
  GBDT, removal, the previous-day placebo and a state-matched placebo agree to within 0.01 %
  (E20); on day-ahead electricity prices the same controls disagree, because refits on misaligned
  covariates are often worse than no covariate (E25). The donor gain Ĝ separates the two cases.

### 4.5 Across symbols and tick sizes (E10; split R; one seed)
| Pair | Relative tick | B1 vs B0v | B2n vs B1 | B2n vs placebo | Pooled B1 vs own | Leave-one-out / own |
|---|---|---|---|---|---|---|
| BTC | 0.012 bp | +6.41 % | +0.217 % (22/23) | +0.182 % | +0.154 % | 0.91 |
| ETH | 0.041 bp | +4.51 % | +0.109 % (21/23) | +0.157 % | +0.034 % | 0.98 |
| SOL | 0.94 bp | +4.49 % | +0.150 % (19/23) | +0.177 % | −0.150 % | 0.76 |
| DOGE | 1.22 bp | +2.62 % | +0.214 % (23/23) | +0.242 % | −0.091 % | 0.64 |
| ADA | 4.38 bp | +6.61 % | −0.185 % (1/23) | −0.094 % | −0.314 % | 0.43 |

- The depth gain is not a BTC artefact. It replicates with placebo control on every pair with a
  relative tick ≤ 1.2 bp, and reverses at 4.4 bp.
- On ADA the placebo also loses to B1. The per-symbol fit overfits the extra columns. In the
  pooled model, ADA's depth effect is neutral.
- **Neither pre-registered universality claim holds:**
  - U1 (pooling helps): mean −0.073 % [−0.102, −0.044].
  - U2 (leave-one-symbol-out keeps ≥ 90 %): mean 0.75 [0.73, 0.76].
- Every leave-one-out model still beats B0v on 23/23 days for every pair.

### 4.6 Cross-market timing: does the perpetual lead? (E07, E09; split R)
- **E07, full spot baseline B1:**
  - At the pre-registered 100 ms delay the perp adds +0.080 % [−0.034, +0.195]: **H3 fails**.
  - At delay 0 it adds +0.44 %, but its placebo adds +0.51 %.
  - At ≥ 250 ms it is negative, and the intervals become too narrow (coverage 0.79).
  - Perp features do not add beyond spot depth: B2nP vs B2n +0.048 %, not significant.
- **E09, symmetric compact baselines, both directions:**

| Delay | perp → spot | spot → perp | Asymmetry |
|---|---|---|---|
| 0 ms | +0.71 % | +0.10 % | +0.61 % |
| 100 ms | +0.35 % | +0.06 % | +0.28 % |
| 250 ms | +0.20 % (placebo-controlled +0.12 %) | +0.06 % | +0.14 % [+0.004, +0.29] |
| 2 s | +0.10 % | +0.04 % | +0.06 % (n.s.) |

- **Reconciliation.** Against the full B1, cross-market information at ≥ 250 ms is zero.
  Against a weaker own-market model it appears to persist to about 0.5 s. The apparent length of
  a lead–lag relation is a property of the baseline as well as of the market.
- Arrival-time evidence would need receive-timestamped capture, which public archives do not
  provide.
- **Main split (crash).** E07: the perp adds nothing at any delay (0 ms +0.18 % [−0.02, +0.49];
  100 ms −0.05 % [−0.16, +0.12]). E09: perp → spot fails at every delay, including 0 ms
  (+0.015 % [−0.26, +0.41]); spot → perp holds at every delay (+0.085 % at 250 ms, 11/12 days).
  The split-R lead at 0 ms does not replicate; the small spot → perp flow does.
- **A placebo alone would have read as a lead.** In the crash period, adding the perp block to
  the spot model *hurts* (−0.08 to −0.19 % from 50 ms to 1 s) but still beats the placebo perp
  block (by up to +0.11 %). Both 23-feature additions overfit; the real perp overfits less. A cross-market
  gain needs the own-market comparison as well as the placebo.

### 4.7 Foundation models (E01, E03, E16)
- **Zero-shot on price levels,** every model (Chronos-2, Chronos-3-small/base, TimesFM-2.5,
  TiRex) loses to the volatility-scaled random walk B0v (−0.6 % to −3.5 %).
- **On 5 s returns,** Chronos-3-base (+2.2 %), Chronos-3-small (+2.0 %) and Chronos-2 (+1.1 %)
  beat B0v after Holm correction; TiRex and TimesFM-2.5 do not. In all, 8 of the 16 registered
  configurations beat B0v.
- **With order-book covariates,** Chronos-3-base reaches +3.2 % over B0v (23/23 days), the best
  foundation-model result. Depth covariates add +0.37 % to Chronos-3-small (23/23 days) and
  +0.25 % to Chronos-3-base (21/23) over top-of-book covariates alone: zero-shot, the same size
  as the GBDT's depth increment.
- **No configuration beats B1 or B2n** under any calibration variant. The best is 3.1 % behind
  B1 and worse on every test day: zero-shot models recover about half of B1's skill over the
  random walk, and only when handed the order-book covariates that B1 is built from.
- **Why they struggle (independent audits, `docs/review/`).** Two reviewers reproduced the panel
  and found no implementation error that changes a conclusion. The main handicap is the target:
  49 % of 5 s outcomes are exactly zero, and continuous forecasters spread mass over the atom.
  Snapping near-zero deciles to zero lifts them by 0.3–1.8 points without closing the gap. Chronos-3 fails on windows where the spread is pinned
  and the series is constant.
- **Adaptation (E16, registered).** On E03's origins (where B1 is +6.1 % over B0v):

| Adaptation | Result |
|---|---|
| LoRA [hu2021lora] on Chronos-2 with depth covariates, vs zero-shot | +0.15 % (23/23), passes |
| Full fine-tuning vs LoRA (one seed) | +0.70 %; reaches +1.5 % over B0v |
| 1 s instead of 5 s returns, same span (Chronos-3-base) | +0.31 % (18/23), passes |
| Best configuration: Chronos-3-base, 1 s returns + depth covariates | +3.5 % over B0v |
| Covariates declared known for the forecast step | −4.5 % (0/23), fails |
| LoRA Chronos-2 vs GBDT B1 | −5.7 % (0/23), fails |

  - No adaptation brings a foundation model within 2.6 % of B1.
  - At matched context the covariates are worth more (+1.6 %) than E03's unmatched comparison
    showed, so the audit's context confound had worked against the covariate arms.
  - Known-future covariates give the most directional medians but intervals that are far too
    narrow (80 % coverage 0.70): the model treats the covariate as explaining the step.
  - **Another placebo that needs the no-depth arm.** After LoRA, depth beats its placebo
    (+0.19 %, passes), but depth vs no depth is +0.015 % (12/23). The placebo hurts; depth does
    not help.

### 4.8 Forward confirmation (E12, *pending*)
The registration was pushed before the first forward day (2026-12-14) existed.
- **Models:** frozen 10-seed ensembles of B1, B2n and the previous-day placebo, trained on
  2026-11-13 … 12-10. Model hashes are committed before scoring.
- **Sample:** the first 28 certified days.
- **Hypotheses:** F1, B2n beats B1; F2, B2n beats the placebo; F3, B1 beats B0v.
- **Reading:** the R split (calm) says yes, the main split (crash) says no. This is the test
  that decides between "depth helps in calm markets" and "depth helped in one period".
- **E19, the hybrid,** on the same days (registered 2026-12-13, models hashed before the first
  forward day): H1, the hybrid beats E12's GBDT with depth; H2, the raw touch input beats the MLP
  on B1; H3, depth beats its placebo inside the hybrid. 5 seeds per arm, Holm over H1–H3.
- **A scoring bug caught in time.** E12's first scorer compared the GBDT's z-deciles with
  outcomes in bp. A dry run on training days, run while building E19, exposed it before any
  forward day existed; the fix is amendment 2 of the registration.

### 4.9 Economic utility (E13, descriptive)
- **Gross edge.** Trading in the direction of the forecast median earns 0.2 bp over 5 s on
  average. On the 0.2 % most confident rows (|median| > 1 bp, about 37 per day for B2n) it earns
  about 1 bp, before spread, fees and latency.
- **Not a taker strategy.** This is below a single exchange fee leg. It also includes the first
  250 ms, which a taker cannot capture.
- **What depth adds.** Depth increases the number of confident signals by about 60 %. At fixed
  80 % coverage it narrows intervals by 0.9 % (B1 is 8.5 % narrower than B0v).
- **Where it could pay.** Quote placement and skew in market making. That needs a fill and queue
  model, and is out of scope here.

### 4.10 Latency (E05)
- C++ path from book message to decision (book, B2n features, compiled GBDT): p50 40 µs,
  p99 203 µs back-to-back on a loaded workstation.
- Offline/streaming forecast parity: max difference 1.6e-13 bp.
- Foundation models, one series at a time on the M4 Max (upper bounds; the GPU was shared):
  Chronos-2 p99 12–16 ms, Chronos-3-small 109 ms, TiRex 230 ms, TimesFM-2.5 3.7 s.

## 5. What this does and does not show

### 5.1 Controls that changed conclusions
Each row is a result that the usual protocol would have reported, and what the control turned it
into.

| Without the control | Control | With the control |
|---|---|---|
| A 44-feature depth set helps (+0.08 %, CI > 0; E02) | previous-day placebo | the placebo helps as much; claim withdrawn |
| B1 beats the random walk by 6.3 % | causal online recalibration of the baseline too | +4.6 %; a third of the margin was baseline miscalibration |
| Depth is worth 3.1 % to DeepLOB | placebo instead of removal | 0.27 % |
| The perp leads spot (+0.44 % at 0 ms) | per-delay placebo | the placebo adds +0.51 % |
| The perp lead lasts about 0.5 s (E09) | strong own-market baseline | zero at ≥ 250 ms |
| Yesterday's depth "helps" the hybrid (+0.18 %, seed 0) | 3 seeds | −0.09 %, as a placebo should |
| Depth beats its placebo after LoRA (+0.19 %, registered G3 passes) | the no-depth arm | depth vs no depth +0.015 %; the placebo hurts |
| "Depth only looks useful because the placebo breaks its link to market state" (referee) | state-matched donor (E20) | +0.210 % vs +0.212 %; same value |
| The hybrid's touch gain is "10 s of top-of-book history" (E14) | window-length ablation | one 100 ms frame keeps 90 % of it |
| 76 % of B1's skill is "scale" (E08) | factor out asymmetry; all 24 orders | 13 % width, 42 % symmetric |

- **Shows:** on liquid, small-tick crypto spot books, a small piece of 5 s information sits
  beyond level 1. It is a few tenths of a percent of pinball loss. It survives seeds, catch-up,
  timing placebos lagged from 5 minutes to a day, a causal mask, every learner setting tried,
  horizons from 1 to 30 s, and four model families. It appears in calm markets and on three
  other small-tick pairs.
- **Shows:** at this horizon the skill splits into about 42 % symmetric (volatility and the
  chance that the price moves at all) and about 58 % directional, carried by asymmetric deciles
  around the zero atom. A baseline must be recalibrated as carefully as the model, or the
  reported skill is inflated by about a third.
- **Shows, in two periods:** the raw top-of-book state and last 100 ms of trades at the origin,
  fed to a small network beside the hand features, is worth more than depth and more than a
  published deep LOB model. History beyond the last frame adds little. The second
  period was registered before fitting but had been seen by earlier experiments; a forward test
  of the hybrid is the next confirmatory step.
- **Does not show:**
  - economic value beyond gross markouts (E13): no fills, fees or queue positions are modelled;
  - that depth helps in every regime: it does not in the crash period, and the forward test (E12)
    decides between "calm markets" and "one period";
  - venue-arrival lead–lag.
- **Limitations:** one venue; five symbols (descriptive across tick sizes, one seed outside
  BTC); 3 seeds for neural models against 10 for GBDT; split R has been used for many decisions,
  so only E12 is fully confirmatory; and the exchange's 100 ms conflation hides sub-push
  dynamics. Where the phase cycle wraps (every 50 blocks, i.e. every 250 s), two consecutive
  scoring origins are 100 ms apart, so their labels overlap. Inference resamples whole days, so
  this does not bias the intervals.

## 6. Protocol (reusable)
1. Fix splits by whole day; register hypotheses and decision rules in a commit before the test.
2. Build update-anchored features; prove causality with truncation and perturbation tests.
3. For every feature-family claim, fit a time-shifted placebo of that family. Non-cyclic
   donors; same rows; same seeds. Prefer it to removal, which also measures architecture damage.
   Report removal too, with Ĝ = 1 − L(placebo)/L(removal): Ĝ < 0 means the misaligned donor
   damaged the refit and the placebo overstates. Donor detectability (AUC) does not predict Ĝ.
4. Report seed × day intervals; never a single default seed.
5. Decompose skill into scale and location; remove the catch-up window.
6. For cross-market claims, use a per-delay placebo and both directions, against a strong
   own-market baseline.
7. Recalibrate the baseline with the same causal procedure as the model.
8. Ablate the learner's own settings and the horizon, and repeat the key contrast in several
   model families.
9. Confirm on days that did not exist when the protocol was registered; hash the models first.

## Reproduction
Each `experiments/eNN_*.py` writes `results/eNN_*.json`. Pre-registrations are in
`docs/prereg/`, referee reports in `docs/review/`, and the research log in `docs/log.md`.
