# Novelty, state of the art and edge: scout report (Opus 5.5, 2026-12-13)

**Legend.** **checked** means I opened the arXiv abstract record (through the arXiv API) or the listed page today. **unchecked** means the claim rests on a search snippet or on memory. **repo-verified** means the source is already verified in `docs/related/sources.md` and I did not reopen it.

## 1. State of the art, 2025–2026

| Work | Claim · data · horizon · metric | Controls like ours? | Referee expects? | Reproducible on our data? |
|---|---|---|---|---|
| Shabashev, [2611.14117](https://arxiv.org/abs/2611.14117) (**checked**) | 300M L3 order-flow FM, fine-tuned; beats GBDT on handcrafted features for microprice return at sub-second horizons; zero-shot transfer to other assets; Bitstamp and Bitfinex | No placebo; GBDT baseline only | **Yes**: closest crypto "FM vs GBDT" result | No. It needs L3 data, and Bybit gives conflated L2 |
| UQ-LOB, [2609.31491](https://arxiv.org/abs/2609.31491) (**checked**) | Gaussian or categorical UQ head on pretrained LOB encoders; 7 crypto assets, 5/10/15 s; near-nominal 68 % coverage; selective-prediction F1 | No | **Yes**: distributional crypto LOB at our horizon | Partly. The head can sit on our transformer. Its context set of resolved windows is an online-adaptation idea (§4) |
| LOBGrad, [2610.25495](https://arxiv.org/abs/2610.25495) (**checked**) | Conditional DDPM with an RNN encoder; BTC/USDT, GOOGL, META; probabilistic queue and price forecasts; "reasonably calibrated" intervals | No | Maybe | Yes, but it is costly and was built on 5 s snapshots |
| TLOB / MLPLOB, [2502.15757](https://arxiv.org/abs/2502.15757) (**checked**) | A simple MLP and a dual-attention transformer beat previous SOTA on FI-2010, NASDAQ and BTC; F1 on trend labels | No | **Yes**: the current deep-LOB baseline, with public code | **Yes**, on L2 snapshots |
| MBOFormer, [2610.02917](https://arxiv.org/abs/2610.02917) (**checked**) | A 7k-parameter causal transformer on L3 event history beats larger L2-snapshot models in 11 of 12 settings; macro-F1 | No | Maybe | Only as an analogue: run it on trade events plus L2 deltas |
| Mamba-3 LOB FM, [2610.28753](https://arxiv.org/abs/2610.28753) (**checked**) | Message-level SSM; OFI decodable at R²≈0.59; probing study, not a forecast benchmark | Probing controls | No | No (needs L3) |
| LOBERT [2511.12563](https://arxiv.org/abs/2511.12563), LOB-Bench [2502.09172](https://arxiv.org/abs/2502.09172) (**checked**) | Message FM claiming "leading" mid-price performance; benchmark for generative LOB models (ICML 2025) | No | Cite them | No (LOBSTER messages) |
| Wang, [2506.05764](https://arxiv.org/abs/2506.05764) (**checked**) | Same Bybit BTC/USDT data at 100 ms and up; simple models match DeepLOB; accuracy | No | **Yes**, same data | Yes |
| Kronos, TradeFM, Upadhyay TSFM prereg | (repo-verified) | Upadhyay is preregistered | Kronos zero-shot is expected | Kronos on 1 s bars: yes |

**Bottom line.** No 2025–2026 paper I found pairs crypto LOB forecasting at seconds horizons with placebo or negative-control attribution. The strongest *skill* claims (Shabashev, MBOFormer, LOBERT) rely on L3 or message data that Bybit does not publish. A referee will most likely ask for **TLOB and MLPLOB** under our protocol, a **UQ-LOB-style calibrated head**, and **Kronos zero-shot**. All three are feasible.

## 2. Novelty threats to the method

The **ingredients are old**:
- **Time-shift nulls.** Harris's shift test builds the null by shifting a stationary series −N…N steps ([2012.06862](https://arxiv.org/abs/2012.06862), **checked**). Truncated time-shift tests (Yuan & Shou, PLOS Biol 2024) are **unchecked**.
- **Shift surrogates break under shared drift.** A known failure mode, and the fix is a block-restricted null ([2604.23716](https://arxiv.org/abs/2604.23716), **checked**).
- **Negative-control exposures**, including future and lagged exposures in air-pollution time series. The Shi–Miao–Tchetgen review is [2009.05641](https://arxiv.org/abs/2009.05641) (**checked**, abstract); the lead/lag details are **unchecked**.
- **Shadow (permuted-copy) features as a null.** Boruta (**unchecked**, CRAN snippet).
- **Retraining-based importance.** LOCO ([1604.04173](https://arxiv.org/abs/1604.04173), **checked**) and its correlation pathology ([2303.05981](https://arxiv.org/abs/2303.05981), [2111.10853](https://arxiv.org/abs/2111.10853), **checked**).
- **Permute-and-predict extrapolates; refitting fixes it** ([1905.03151](https://arxiv.org/abs/1905.03151), **checked**). "Permute-and-relearn" (Mentch & Hooker 2016) is **unchecked**, snippet only.
- **Conditional importance and time-series knockoffs**: CPI ([2210.03047](https://arxiv.org/abs/2210.03047)) and TSKI ([2112.09851](https://arxiv.org/abs/2112.09851)), both **checked**.
- **Removal-method taxonomy**: Explaining by Removing ([2011.14878](https://arxiv.org/abs/2011.14878), **checked**).
- **Retrain vs mask leakage**: ROAR ([1806.10758](https://arxiv.org/abs/1806.10758)), ROAD ([2202.00449](https://arxiv.org/abs/2202.00449)) and the ROAR pitfalls paper ([2304.13836](https://arxiv.org/abs/2304.13836)), all **checked**.
- **Falsification audits with "microstructure placebos"** in financial ML ([2604.15531](https://arxiv.org/abs/2604.15531), **checked**). They are synthetic nulls, but a referee will cite them.
- **Closest design.** Time-shifted feature-family placebos in a LightGBM forecasting study of electricity prices ([2610.32379](https://arxiv.org/abs/2610.32379), **checked**).

**What a referee will say.** Our placebo is permute-and-relearn with a day-block permutation. It tests a *marginal* null (the family's timing is uninformative given the other inputs), not a conditional one. Because the donor day shares slow regime state with today, the test is conservative for regime-level information and measures **within-day timing** information only. The paper should say this.

**What I did not find:** a published **three-way, quantified comparison of removal, in-model masking and time-shifted placebo** on a forecasting task, and no use of such placebos in LOB forecasting. The novelty is real but narrow: known tools, a new domain, and a measured ~10x / ~15x discrepancy. It is not a new method. Phrase it "to our knowledge" and frame it as an empirical audit of attribution estimators.

## 3. Transferable concepts, by mechanism

**A. Null construction (what "no information" means)**
- Restricted or block permutation within volatility strata, instead of whole-day shifts ([2604.23716](https://arxiv.org/abs/2604.23716)).
- Model-X / time-series knockoffs fitted on real data as a conditional null (CPI/TSKI).
- A double negative control from epidemiology (lead *and* lag donors) to bound the effect of shared regime.

**B. Information timing and staleness**
- Speech and nowcasting "lookahead budget" curves: skill as a function of input delay, applied to every family, not only the perp.
- Ads "delayed feedback" modelling, for labels that arrive 5 s late.
- Neuroscience temporal response functions: lag-resolved kernels per feature family.

**C. Target structure**
- Hurdle or zero-inflated discrete heads: P(no move) plus a categorical over ticks plus continuous tails. Supported by Holý ([2510.09785](https://arxiv.org/abs/2510.09785), **checked**) and our own zero-atom finding.
- Weather post-processing (EMOS, quantile mapping) to separate calibration from discrimination. The Gneiting–Resin MCB/DSC split is repo-verified.

**D. Adaptation over time**
- Adaptive conformal or quantile tracking (repo-verified ACI).
- Drift-aware proactive adaptation, Proceed ([2412.08435](https://arxiv.org/abs/2412.08435), **checked**).
- Normalisation-statistic test-time adaptation ([2602.00073](https://arxiv.org/abs/2602.00073), **checked**: BN-stat refresh is a robust default for financial series; aggressive TTA can hurt).

**E. Pooling and transfer**
- Hierarchical or partial pooling across symbols, as in empirical Bayes or multi-task learning. E10 suggests pooling should be tick-size conditional.
- Cross-venue information (econometric price-discovery shares, Hasbrouck-style) used as features, with per-delay placebos.

## 4. Online / continual training

**Evidence.** Proceed shows that the label-delay gap itself induces drift (checked). TTA on financial series gains little, and aggressive adaptation hurts (checked). UQ-LOB conditions on recently *resolved* windows, which is an implicit form of online adaptation (checked). I found no rigorous HF LOB study of retraining cadence (search returned nothing on point), so I treat that as an open gap.

**Sound experiment.** Pre-register it, and leave the hashed E19 models frozen; the online arms run as separate shadow arms.
- **Arms:** (i) frozen; (ii) daily warm-start refit on the last k days (k ∈ {1, 3, 7}) and on an expanding window; (iii) exponential recency weights (half-life 1, 3 or 7 days); (iv) intraday online update of the quantile offsets or last layer only, using labels whose t+5 s is at or before the update time; (v) ACI on each decile.
- **Causality:** an update at time τ uses only rows with origin + 5 s ≤ τ minus a guard gap. Run a truncation test on the update stream.
- **Controls:** a "refit on placebo-shifted days" arm, so the gain is not just level recalibration; the same compute budget across arms; and a scale/location decomposition of any gain.
- **Inference:** paired day bootstrap on forward days, with Holm correction across arms.

## 5. Architectures, ranked by expected gain × feasibility

1. **Trade-event encoder** for sub-frame tick trades between 100 ms book pushes, as an attention or point-process embedding. Evidence: the trade channels carry 60 % of the hybrid's touch gain (ours), and MBOFormer's event-history result (checked). Feasible on CPU and GPU. *Guess: largest in-venue gain.*
2. **Cross-venue inputs** from Binance: futures `bookTicker`, `bookDepth` and `trades`, plus spot `trades`, all in the public archive (S3 listing **checked**: [data.binance.vision](https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=data/futures/um/daily/)). Spot has no L2 archive. That Bybit perps lag Binance is **unchecked** (Cucuringu et al. snippet). Clock-offset placebos are mandatory. *Guess: possibly the largest gain overall.*
3. **Atom-aware discrete distributional head** on the hybrid. Evidence: half of all outcomes are exactly zero, and the TSFM snap sensitivity (ours). Cheap. *Guess: small gain, but cleaner calibration and no quantile crossing.*
4. **Multi-symbol pretraining** of the raw-book transformer, conditioned on tick size. Evidence: Sirignano–Cont (repo-verified) and Shabashev's zero-shot transfer (checked), but E10 found that pooling hurts large-tick pairs. Medium.
5. **SSM/Mamba or long-context models.** Low priority: history beyond one frame adds about 0.12 % (ours).
6. **Neural Hawkes processes** ([2502.17417](https://arxiv.org/abs/2502.17417), **checked**: built for simulation, not forecasting). Low.

## 6. Contribution verdict

- **ICAIF:** borderline accept *if* the forward test (E19, E12) confirms. It is workshop-level otherwise.
- **NeurIPS main:** reject. The method combines known tools, and the effect sizes are small.
- **NeurIPS D&B:** plausible as a *protocol and benchmark* resource (placebo harness, frozen forward split, baselines). Blocked until the Bybit redistribution terms are settled (AGENTS rule 6); rebuild-from-archive scripts plus origin IDs may be enough.
- **TMLR:** best fit. It rewards correctness and controls over significance. Likely accept after the additions below.
- **Finance journal (QF, JFEC, JFM):** needs economic framing, multiple venues and more periods. A +0.24 % pinball depth increment is incremental next to Cao–Hansch–Wang, Xu–Gould–Howison and Tran et al.

**The additions that would raise it most:**
1. **Validate the attribution estimators, not only one case.** Run removal, masking, CPI or knockoffs, permute-and-relearn and the time-shifted placebo (lead and lag donors, within-volatility-block shifts) across many feature families × 5+ symbols. Report size by comparing placebo with a second placebo, and power on families known to be informative, such as touch imbalance. This turns the anecdote into a measured result, and it uses real data only.
2. **A cross-venue, delay-resolved panel** from public Binance archives, with per-delay placebos and both directions. This answers the perp-lead question at the venue level and is the most likely source of new skill.
3. **SOTA comparators under the protocol:** TLOB, MLPLOB, a calibrated UQ head, and Kronos zero-shot. Add the trade-event encoder, so the architecture claim reaches beyond DeepLOB.
