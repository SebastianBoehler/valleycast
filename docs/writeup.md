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

Four findings:
1. A gradient-boosted quantile model on top-of-book features beats a volatility-scaled random walk
   by 6.3 % pinball on every one of 23 test days. Against the same baseline after causal online
   recalibration, the margin is 4.6 %. **Only 14 % of the skill is a scalar volatility forecast.**
   About 40 % is symmetric shape (how likely any move is), and about 60 % is directional. With
   half of all outcomes at exactly zero, direction lives in which side of the zero atom the inner
   deciles leave from, not in the median. 82 % of the skill survives when the first 250 ms after
   the origin, the stale-quote catch-up window, are removed from the target.
2. Scale-free depth features add a further **+0.24 %** (10 seeds, 23/23 days). A placebo built
   from the previous day's depth adds exactly nothing (−0.004 %). The gain replicates, with
   placebo control, on ETH, SOL and DOGE. It **reverses** on the largest-tick pair (ADA, 4.4 bp
   tick). It vanishes in a high-volatility period.
3. The BTC perpetual's apparent lead over spot is confined to ≲ 100 ms, inside what exchange
   timestamps can resolve. How long a "lead" appears to be depends on how strong the own-market
   baseline is.
4. Models do not transfer cleanly across symbols. Pooling five pairs helps BTC and hurts the
   large-tick pairs, and leave-one-symbol-out models keep 43–98 % of own-symbol skill, falling
   with relative tick size.

The protocol also overturned one of our own earlier claims: E02's significant depth gain did
not survive its placebo. We release the evaluator, the manifests, a C++ replay engine that is
bit-exact with the research pipeline, and a viewer.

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
placebo for text features in electricity-price forecasting (Ning & Zhu, arXiv:2610.32379). The
idea is the negative-control exposure of epidemiology [lipsitch2010negative].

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
at sub-second crypto horizons. Bybit's conflated feed does not identify individual orders, so we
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
  (E1). Because the mask looks 5 s ahead, E11 refits under a causal "eligible at t" mask
  (*pending*).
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

- **Mostly not volatility.** Pure scalar volatility explains 14 % of B1's skill. The symmetric
  shape (tail weight vs zero mass) adds 25 %.
- **Direction matters more than the median suggests.** The median's correlation with y is only
  0.18 and B1 puts it within 0.01 bp of zero on 72 % of rows. But half of all outcomes are exactly
  0, so the directional signal sits in the asymmetric inner deciles. Asymmetry and median together
  are about 60 % of the skill.
- **Erratum.** An earlier version (E08, Rule S) called 76 % of the skill "scale". That
  decomposition kept the forecast's asymmetry; an independent referee caught the error.
- **Not catch-up.** Refit on y from t + 250 ms to t + 5 s with inputs frozen at t, B1 keeps
  +5.08 % (82 %). The first 250 ms are very predictable (+9.9 %) but tiny: std 0.24 bp, and only
  7.7 % of rows move.
- **The baseline needs recalibrating too.** Causal online pinball recalibration improves B0v by
  1.8 % and leaves B1 and B2n unchanged. The fair top-of-book margin is therefore +4.6 %.
- **Regime.** In the main-split crash period B1 beats B0v by +2.69 %, still on 12/12 days.

### 4.2 Depth, under placebo control (E02, E04, E08, E11)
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
- **What in depth carries the gain (E11, *pending*):**
  - ranks ≥ 2 alone vs cumulative imbalances;
  - depth vs a touch-only feature control;
  - placebos lagged within the day by 5 min, 1 h, 6 h and 24 h.

### 4.3 Across symbols and tick sizes (E10; split R; one seed)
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

### 4.4 Cross-market timing: does the perpetual lead? (E07, E09; split R)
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
- **Main split (crash), E07:** the perp adds nothing at any delay. At 0 ms: +0.18 % [−0.02, +0.49].
  At 100 ms: −0.05 % [−0.16, +0.12]. E09's main-split replication: *pending*.

### 4.5 Foundation models (E01, E03)
- **Zero-shot on price levels,** every model (Chronos-2, Chronos-3-small/base, TimesFM-2.5,
  TiRex) loses to the volatility-scaled random walk B0v (−0.6 % to −3.5 %).
- **On 5 s returns,** Chronos-3-base (+2.2 %), Chronos-3-small (+2.0 %) and Chronos-2 (+1.1 %)
  beat B0v after Holm correction; TiRex and TimesFM-2.5 do not.
- **With order-book covariates,** Chronos-3-base reaches +3.2 % over B0v (23/23 days), the best
  foundation-model result, and depth covariates add +0.37 % to Chronos-3-small over top-of-book
  covariates alone (23/23 days).
- **No configuration beats B1 or B2n** under any calibration variant. The best is 3.1 % behind
  B1 and worse on every test day: zero-shot models recover about half of B1's skill over the
  random walk, and only when handed the order-book covariates that B1 is built from.

### 4.6 Forward confirmation (E12, *pending*)
The registration was pushed before the first forward day (2026-12-14) existed.
- **Models:** frozen 10-seed ensembles of B1, B2n and the previous-day placebo, trained on
  2026-11-13 … 12-10. Model hashes are committed before scoring.
- **Sample:** the first 28 certified days.
- **Hypotheses:** F1, B2n beats B1; F2, B2n beats the placebo; F3, B1 beats B0v.
- **Reading:** the R split (calm) says yes, the main split (crash) says no. This is the test
  that decides between "depth helps in calm markets" and "depth helped in one period".

### 4.7 Economic utility (E13, descriptive)
- **Gross edge.** Trading in the direction of the forecast median earns 0.2 bp over 5 s on
  average. On the 0.2 % most confident rows (|median| > 1 bp, about 37 per day for B2n) it earns
  about 1 bp, before spread, fees and latency.
- **Not a taker strategy.** This is below a single exchange fee leg. It also includes the first
  250 ms, which a taker cannot capture.
- **What depth adds.** Depth increases the number of confident signals by about 60 %. At fixed
  80 % coverage it narrows intervals by 0.9 % (B1 is 8.5 % narrower than B0v).
- **Where it could pay.** Quote placement and skew in market making. That needs a fill and queue
  model, and is out of scope here.

### 4.8 Latency (E05)
- C++ path from book message to decision (book, B2n features, compiled GBDT): p50 40 µs,
  p99 203 µs back-to-back on a loaded workstation.
- Offline/streaming forecast parity: max difference 1.6e-13 bp.

## 5. What this does and does not show
- **Shows:** on liquid, small-tick crypto spot books, a small piece of 5 s information sits
  beyond level 1. It is a few tenths of a percent of pinball loss. It is robust to seeds,
  catch-up and a timing placebo, and it appears in calm markets.
- **Shows:** at this horizon the skill splits into about 40 % symmetric (volatility and the
  chance that the price moves at all) and about 60 % directional, carried by asymmetric deciles
  around the zero atom. Depth adds only to the directional part. A baseline must be recalibrated
  as carefully as the model, or the reported skill is inflated by about a third.
- **Does not show:**
  - economic value beyond gross markouts (E13): no fills, fees or queue positions are modelled;
  - deep-architecture results: DeepLOB, TLOB and MLPLOB are deferred to GPU time;
  - venue-arrival lead–lag.
- **Limitations:** one venue; five symbols (descriptive across tick sizes); single-seed fits
  outside BTC; and the exchange's 100 ms conflation, which hides sub-push dynamics. Where the phase cycle wraps
  (every 50 blocks, i.e. every 250 s), two consecutive scoring origins are 100 ms apart, so their
  labels overlap. Inference resamples whole days, so this does not bias the intervals.

## 6. Protocol (reusable)
1. Fix splits by whole day; register hypotheses and decision rules in a commit before the test.
2. Build update-anchored features; prove causality with truncation and perturbation tests.
3. For every feature-family claim, fit a time-shifted placebo of that family. Non-cyclic
   donors; same rows; same seeds.
4. Report seed × day intervals; never a single default seed.
5. Decompose skill into scale and location; remove the catch-up window.
6. For cross-market claims, use a per-delay placebo and both directions, against a strong
   own-market baseline.
7. Confirm on days that did not exist when the protocol was registered.

## Reproduction
Each `experiments/eNN_*.py` writes `results/eNN_*.json`. Pre-registrations are in
`docs/prereg/`, referee reports in `docs/review/`, and the research log in `docs/log.md`.
