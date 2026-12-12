# Audit, 2026-12-13 — reviewer "opus"

Scope: as set out in `docs/review/2026-12-13-audit-brief.md`. I did not read the other
reviewer's file. **[V]** means verified: I read the code or ran a check, and the command or
script is given. **[S]** means suspected and not verified. All checks were read-only. They ran
niced at ≤ 2 threads, each under about 80 CPU-seconds, on the cached E03 data. Nothing in the
repo was modified apart from this file.

## Ranked summary (bugs and flaws first, by expected impact on the E03 conclusions)

1. **[V] There is no implementation bug that flips a conclusion.** I checked these and found
   them correct:
   - quantile order and indexing for all four libraries;
   - horizon indexing;
   - bp conversion;
   - context alignment and the absence of look-ahead;
   - cross-learning off;
   - fp32 precision.

   Recomputing Chronos-3-small locally reproduces the cached forecasts to 1.4e-6 bp (`ret5`)
   and 0.0075 bp (`level`).
2. **[V] Structural flaw, high impact: the zero atom.** 49.1 % of test outcomes are exactly 0.
   B0v encodes this in its training-fitted z-deciles, with 5 of 9 deciles exactly 0. Zero-shot
   continuous forecasters cannot place mass there. The E03 "frozen" and "rolling" calibrations
   only rescale around the median, so they cannot create an atom either. One causal parameter
   fixes much of it: snap |q| < c·σ to 0, with c chosen on the calibration days. That moves
   every TSFM up by 0.3–1.8 pp:
   - TimesFM-2.5 `ret5` goes from −0.41 % to +1.09 %;
   - TiRex `ret5` goes from +0.07 % to +1.20 %;
   - TimesFM `level` goes from −0.60 % to +0.60 %.

   The "loses to the random walk" verdicts for TimesFM, TiRex and the `level` inputs are
   therefore partly an output-representation artefact. "None beats B1" is robust: the best
   snapped TSFM reaches +3.57 %, against +6.20 % for snapped B1.
3. **[V] Fairness of the comparison: B0v is a trained model.** Its 28-day z-shape is worth
   about 6–7 % on its own. A σ-scaled Gaussian random walk scores −6.68 % against B0v, and B0v
   without the atom scores −5.94 %. "Zero-shot TSFM vs B0v" compares zero-shot against
   in-domain-fitted on the distribution shape. The write-up should say so.
4. **[V] Confound: covariate and context length.** The `cov-*` runs use C = 128 and `ret5` uses
   C = 256 (`e03_tsfm_panel.py:38-39`). The "+1.05 % from covariates" contrast (Chronos-3-base
   `cov-b2n` vs `ret5`) therefore also includes a halved context.
5. **[V] Information-set gap, not a bug.** The TSFMs see only 5 s-sampled returns and
   covariates. B1 also has 1 s returns, move counts and trades up to t. E14 shows 10 s of
   100 ms touch history is worth +0.52 %. The E03 claim is about this representation, not about
   foundation models in general.
6. **[V] TSFMs carry no information complementary to B1.** Blending B1 with the best TSFM at the
   *test-oracle* weight gains at most +0.011 %. With weights chosen on the calibration days, the
   blend loses 0.07–0.23 %.
7. **[V] Minor items:**
   - TimesFM normalises over the zero padding when C = 256 < `max_context` = 512. This is
     affine, so it is probably harmless.
   - Covariate NaN values are replaced with 0 (share ≤ 0.03 %).
   - Chronos-3's default `context_upsampling` widens `level` intervals (width/σ 4.0 vs 3.3) but
     makes no significant pinball difference.
   - The log's skill figures are day-weighted, while its pinball columns are row-weighted.
   - "TimesFM covariates would be look-ahead" is avoidable by lagging the covariates one step.
8. **Paper:** this is not yet referee-ready, mainly for these reasons:
   - the write-up is stale (no E14, and the README says E03 is "pending");
   - there is no related-work section;
   - simple published baselines are missing (linear OFI or imbalance quantile regression,
     microprice, EWMA/HAR-scaled random walk);
   - the forward test (E12) is pending;
   - split R has been reused heavily.

   The best framing is **"controls change the conclusions"**, with the placebo, recalibrated
   baseline, strong-baseline lead–lag and atom-aware TSFM comparison as case studies. The E14
   raw-book result is the strongest positive finding once it replicates on the main split.

---

## A. Implementation audit

### A.1 What I verified as correct

| Item | Where | Check |
|---|---|---|
| `level` context = 512 one-second mids ending at the origin; horizon step 5 = t + 5 s | `e03_tsfm_panel.py:73-75`, `INPUTS` l.38 | `idx = i - 10*arange(C-1..0)`; the last element is `i`; `q[:, h-1]` |
| `ret5` = 256 non-overlapping 5 s log returns ending at the origin; forecast 1 step | l.76-77 | last index = `i`; there is no stale gap and no future point |
| Covariates are sampled at the return end-points (origin value included), past-only | l.81 | `idx[:, 1:]` |
| bp conversion matches the label | l.108 vs `features.py:6,171` | y is the simple return in bp. `level` uses `(q-last)/last`. `ret5` uses `expm1(q/1e4)`, which converts the log-return forecast to a simple return. |
| Grid mid at the origin equals the score-frame mid | ran | `np.array_equal(grid.mid[i], score.mid)` → True (2026-10-04) |
| Chronos-2 quantiles | `chronos2/pipeline.py:764-818` | Output is (n_variates, h, q). The deciles are a subset of the training quantiles, so no interpolation is needed. `qi[0, h-1]` is correct. |
| Chronos-3 quantiles | `chronos3/pipeline.py` and the config (101 levels include 0.1..0.9) | Same API; `cross_learning=False`, `clip_nonnegative=False`, `snap_integers=False` are all set |
| TimesFM-2.5 | `timesfm_2p5_torch.py:530`; `timesfm_2p5_base.py:92` | Output index 0 is the mean and indices 1..9 are the deciles, so `[:, h-1, 1:10]` is correct. `infer_is_positive` only clamps outputs ≥ 0 for positive inputs. It is correctly off for returns. |
| TiRex | checkpoint `model_config.quantiles = [0.1..0.9]`; `api_adapter/forecast.py` returns (batch, h, q) | `[:, h-1, :]` is correct |
| Cross-learning | `tsfm.py:76,145` | Off. Overlapping origins in a batch would otherwise leak. |
| Reproducibility | `diag_up.py` (below) | Chronos-3-small recomputed on CPU matches the cache: max error 1.4e-6 bp (`ret5`) and 0.0075 bp (`level`) |

**Precision. [V] Not an issue.**
- fp32 ULP at about 85k USD is 2⁻⁷ USD, which is about 0.001 bp.
- Every wrapped model standardises inside the library in fp32 before casting to the model
  dtype:
  - Chronos-2 and Chronos-3: mean/std, then arcsinh (`chronos3/layers.py:40-85`);
  - TiRex: `StandardScaler` (`tirex/models/patcher.py:14-26`);
  - TimesFM: `revin` (`timesfm_2p5_torch.py:438-441`).
- None of them uses the original Chronos mean-|x| scaling and binning. Ansari et al.
  ([arXiv:2403.07815](https://arxiv.org/abs/2403.07815)) note that this scheme loses precision
  when the scale is large relative to the variance.
- The 0.0075 bp reproduction error on `level` is about 0.5 % of σ. It would matter only if the
  model tried to put deciles exactly on the atom, and the snap analysis below covers that.

### A.2 Findings

**A2.1 [V] The zero atom is the dominant structural handicap, and E03's calibration variants
cannot repair it.**
- The data:
  - y = 0 occurs in 49.1 % of E03 test origins, 41.8 % of calibration origins and 46.6 % of
    training z.
  - B0v's deciles are σ·[−1.33, −0.45, 0, 0, 0, 0, 0, 0.48, 1.35]: five of nine are exactly 0.
  - Per-decile pinball (×1000, test, raw) shows that the TSFM losses sit in the inner deciles.
    For example, TimesFM `ret5` has q40–q60 = 323/326/323 against B0v's 310/310/310, while its
    q20 and q80 (269, 266) *beat* B0v (281, 278).
  - The `level` models show the same pattern. They learn scale and lose on the atom.
- Why calibration cannot help:
  - `baselines.conformal_scale`/`apply_scale` (l.62-85) rescale each decile around the median,
    with factors in [0.2, 5].
  - They can neither move the median to 0 nor collapse the inner deciles onto 0.
  - This explains why "frozen" and "rolling" barely change the TSFM rankings.
- A causal one-parameter repair: set q_k to 0 when |q_k| < c·σ_t, with c chosen from {0,
  0.05, …, 0.6} on the 5 calibration days. Day-weighted skill vs B0v, as in the log:

| Configuration | raw | snapped (c) | snapped + frozen scale |
|---|---|---|---|
| B1 | +6.13 % | +6.20 % (0.10) | +6.18 % |
| Chronos-3-base cov-b2n | +3.24 % | +3.57 % (0.20) | +3.39 % |
| Chronos-3-small cov-b2n | +2.56 % | +2.96 % | +2.95 % |
| Chronos-3-base ret5 | +2.21 % | +2.42 % | +2.34 % |
| Chronos-2 ret5 | +1.11 % | +1.88 % (0.30), 23/23 days | +1.66 % |
| Chronos-2 cov-b2n | +0.62 % | +1.60 %, 22/23 | +1.61 % |
| TiRex ret5 | +0.07 % | +1.20 % (0.40), 20/23 | +1.19 % |
| TimesFM-2.5 ret5 | −0.41 % | +1.09 % (0.40), 20/23 | +1.17 %, 23/23 |
| TimesFM-2.5 level | −0.60 % | +0.60 % | +0.84 % |
| Chronos-3-small level | −2.21 % | −0.40 % | +0.14 % |
| Chronos-3-base level | −3.52 % | −1.82 % | −0.92 % |
| Chronos-2 level | −2.72 % | −0.93 % | −0.79 % |

The registered verdicts stand, because raw is primary. The *reading* changes:
- "Every model loses to the RW on prices" is mostly about the atom, not about prices versus
  returns. The `level` contexts still trail `ret5`.
- With one atom parameter, 11 of the 12 non-`level` configurations exceed +1 % over B0v.

A rougher mixture check, with p0·δ₀ + (1 − p0)·F_model and p0 fitted on the calibration days
(`diag1.py`), points the same way: TimesFM `level` goes from −0.35 % to +1.46 % on a 12k
subsample.

**A2.2 [V] B0v is not a zero-shot baseline.**
- B0v is σ × the 28-day empirical z-deciles (`e03_tsfm_panel.py:163-164`).
- Swapping in a Gaussian shape with matched train sd gives −6.68 %. Using the z ≠ 0 quantiles
  only gives −5.94 %.
- So about 6 % of B0v's score is in-domain shape learning, the same order as B1's entire
  margin.
- A fair zero-shot comparison either gives TSFMs the same train-day post-processing (A2.1, or a
  hurdle P(y = 0) model) or adds a zero-shot random walk (σ·N⁻¹).

**A2.3 [V] Covariate contrasts are confounded with context length.** `INPUTS` (l.38-39)
assigns C = 128 to `cov-b1`/`cov-b2n` and C = 256 to `ret5`. The log's "Chronos-3-base cov-b2n
vs ret5 +1.05 %" is therefore "covariates and half the context". The `cov-b2n` vs `cov-b1`
contrast (+0.37 % for Chronos-3-small) is clean. Fix: rerun `ret5` at C = 128, or `cov-*` at
C = 256. That is minutes on an H100.

**A2.4 [V] Information set and sampling resolution.**
- The TSFMs get one point per 5 s.
- B1 gets `ret_1s`, `moves_5s`, `ofi0_1s`, `tsv_1s` and trades up to t (`features.py:180-198`).
- E08 shows the t → t + 250 ms window alone is +9.9 % predictable for B1. E14 shows that raw
  100 ms touch history adds +0.52 % over hand features.
- A 5 s-sampled context throws this away by construction.
- Chronos-3 supports `aggregation="sum"` over forecast steps (`chronos3/pipeline.py:143-201`).
  A 100 ms or 1 s return context can therefore be forecast directly as the 5 s sum (see B.3,
  experiment 2).

**A2.5 [V] The blend test shows no complementary information** (`diag3.py`, `diag4.py`).
- Forecasts used: q_mix = (1 − w)·B1 + w·TSFM.
- With w chosen on the calibration days (0.05–0.2), every blend loses to B1 or B2n. For
  example, Chronos-3-base cov-b2n + B1 gives −0.074 % [−0.145, −0.007].
- With w chosen on the *test* set (oracle), the best gain is +0.011 % (w = 0.05).
- Whatever a zero-shot TSFM extracts from these inputs, B1 already has. This is a useful
  sentence for the paper.

**A2.6 [V] Chronos-3 defaults not documented.** `predict` defaults to
`context_upsampling=True` (every step repeated 4×, forecast averaged back) and
`symmetric_averaging=True` (`chronos3/pipeline.py:147-215, 475-511`). Our contexts are ≤ 1024
steps, so every series is upsampled. Ablation on Chronos-3-small, calibration day 2026-09-29
(`diag_up.py`):

| input | n | default pinball | no-upsample pinball | Δ ± se | width80/σ (def vs no-up) | cov80 |
|---|---|---|---|---|---|---|
| ret5 | 300 | 0.3168 | 0.3172 | +0.0004 ± 0.0012 | 3.53 vs 3.35 | 0.79 vs 0.77 |
| level | 200 | 0.3013 | 0.3037 | +0.0023 ± 0.0046 | 4.00 vs 3.28 | 0.865 vs 0.82 |

There is no significant handicap. Upsampling explains part of Chronos-3 `level`'s
over-coverage (0.85). Report the flags in the paper.

**A2.7 [V] TimesFM normalisation includes the zero padding.**
- `forecast()` left-pads C = 256 to `max_context` = 512 with zeros (`timesfm_2p5_base.py:177-182`).
- `_compiled_decode` then computes `mu` and `sigma` over all 512 values, padding included
  (`timesfm_2p5_torch.py:438-441`).
- The transform is affine and the padding is masked, so it is probably harmless **[S]**.
- Set `max_context` equal to C for `ret5` (`e03_tsfm_panel.py:90` hard-codes 512) to remove the
  doubt.

**A2.8 [V] Covariate NaN handling.** `np.nan_to_num` (l.81) replaces NaN with 0. Chronos
handles NaN natively as missing. The NaN share in the grid columns is ≤ 0.03 % (rv_30s), so the
impact is negligible. Prefer to pass NaN through.

**A2.9 [V] The TimesFM covariates claim in the log is too strong.**
- `forecast_with_covariates` needs dynamic covariates over context + horizon.
- Lagging each covariate by one step makes the forecast-step value equal to the value at the
  origin, with no look-ahead.
- The same trick gives Chronos `future_covariates`.
- The log line "would be look-ahead here" should read "needs lagged covariates; not run".

**A2.10 [V] Reporting nits.**
- `compare()` (l.137-143) computes skill on per-day mean losses, which is day-weighted. The
  table pinball is row-weighted. For example, Chronos-3-base `level` is −3.52 % day-weighted
  and −3.17 % row-weighted. State which one is used.
- `score()` keeps the results JSON stamp; this is fine.
- The README still lists "remaining foundation-model runs" as pending.
- The E01 log says the TSFMs "extrapolate short-term trends". I measured corr(q50, y) of
  +0.02 to +0.04 for the `level` models, which is not evidence of harmful trend-following.
  Verify that claim or drop it **[S]**.

**A2.11 [S] Things I did not verify.**
- Chronos-3-base dtype on the H100. The config says `float16`. On CPU, `from_pretrained` gave
  float32 for -small.
- Whether MPS-vs-CUDA hardware differences change Chronos-2 forecasts beyond rounding.
- Re-running one cached H100 file on CPU would settle both.

Reproduction: the scripts are in the session scratchpad and are not part of the repo. Their
core is:
```python
# snap check (A2.1), uses e03_tsfm_panel.origins, cached npz, B0v as in score()
snap = lambda q, s, c: np.where(np.abs(q) < c * s[:, None], 0.0, q)
c = argmin over {0,.05,.1,.15,.2,.3,.4,.5,.6} of pinball(y_cal, snap(q_cal, sigma_cal, c))
skill = day-weighted 1 - L(snap(q_test, sigma_test, c)) / L(B0v)
```

## B. Approach check against the literature (sources opened)

### B.1 What is known

- **Zero-shot TSFMs on returns do not beat no-change.**
  - Upadhyay ([arXiv:2611.12141](https://arxiv.org/abs/2611.12141), Nov 2026) is the closest
    analogue and is also preregistered. Frozen Chronos-Bolt, Chronos-2, TimesFM-2.5, Moirai-2.0
    and TiRex on NQ/ES futures at 5–120 min: **0/160 cells beat no-change** (SPA p = 1.0).
    Input transforms (prices, log returns, vol-standardised returns, volume clock) "changed
    forecast magnitude but not accuracy". A ridge regression matched the TSFMs.
  - Rahimikia et al. ([arXiv:2511.18578](https://arxiv.org/abs/2511.18578)): off-the-shelf TSFMs
    "generally perform poorly" on daily returns. Finance-native pre-training helps some
    specifications.
  - Fu, Hirano and Imajo ([arXiv:2412.09880](https://arxiv.org/abs/2412.09880)): TimesFM applied
    directly to prices is unsatisfactory. Continual pre-training on about 100M financial points
    improves it.
  - Wan et al. ([arXiv:2608.14106](https://arxiv.org/abs/2608.14106)): "forecast collapse".
    Predictions on hourly returns are near-flat, which the authors tie to low predictability.
  - Our E03 is therefore *more* positive than this literature: 7 configurations beat a strong
    random walk at 5 s. That is plausibly because, at 5 s, scale and the zero atom are
    predictable from context, while direction is not.
- **Finance-specific foundation models.**
  - Kronos ([arXiv:2508.02739](https://arxiv.org/abs/2508.02739)) is pre-trained on 12B K-line
    records. It reports +93 % RankIC over the leading TSFM. It is not designed for second-level
    mid quantiles.
  - Order- or message-level models: TradeFM ([arXiv:2602.23784](https://arxiv.org/abs/2602.23784)),
    MarS ([arXiv:2409.07486](https://arxiv.org/abs/2409.07486)),
    LOBERT ([arXiv:2511.12563](https://arxiv.org/abs/2511.12563)) and
    LOBench ([arXiv:2505.02139](https://arxiv.org/abs/2505.02139)).
  - Of these, LOBERT and LOBench are the relevant "foundation models for the book". None
    reports a zero-shot 5 s quantile benchmark against a GBDT. *(The second group of four was
    opened by my literature sub-search, not re-opened by me.)*
- **LOB deep learning realism.**
  - DeepLOB ([arXiv:1808.03668](https://arxiv.org/abs/1808.03668)).
  - TLOB ([arXiv:2502.15757](https://arxiv.org/abs/2502.15757)): a simple MLP already beats the
    prior state of the art; trend labels relative to the spread cut performance; predictability
    is falling over time.
  - LOBCAST ([arXiv:2308.01915](https://arxiv.org/abs/2308.01915)): large drops on new data.
  - Wang ([arXiv:2506.05764](https://arxiv.org/abs/2506.05764)): on **Bybit BTC/USDT** at 100 ms
    to seconds, logistic regression and XGBoost match or beat DeepLOB.
  - Kolm, Turiel and Westray ([Math. Finance 33(4), 2023](https://ideas.repec.org/a/bla/mathfi/v33y2023i4p1044-1081.html)):
    stationary order-flow inputs beat raw book states. The effective horizon is about two
    average price changes.
  - Briola et al. ([arXiv:2403.09267](https://arxiv.org/abs/2403.09267)): microstructure governs
    deep-learning efficacy, and forecast skill is not tradability.
  - Lucchese et al. ([arXiv:2211.13777](https://arxiv.org/abs/2211.13777)): predictability is
    ubiquitous, and the book representation matters.
  - Our findings fit this literature: B1 at about +6 %, raw sequences adding about 0.4–0.5 %,
    depth adding about 0.2 %.
- **Discreteness.**
  - Holý ([arXiv:2510.09785](https://arxiv.org/abs/2510.09785)): continuous models of discrete
    high-frequency price changes need interval likelihoods.
  - This is exactly the zero-atom problem in A2.1. At this horizon the relevant discreteness is
    "no move", not the tick.
- **Calibration.** UQ-LOB ([arXiv:2609.31491](https://arxiv.org/abs/2609.31491)) produces
  distributional 5–15 s crypto LOB forecasts, with Gaussian displacement plus a
  down/stationary/up head, and conditions on recently resolved windows. It is direct prior work
  for the online recalibration (E14 tier 0) and should be a baseline or at least a comparison.

### B.2 Are we holding the models wrong?

- **Partly, on the output side.**
  - The target is a mixture: about 50 % at exactly 0, plus a continuous part. That mass is
    "worth" about 6 % pinball.
  - No zero-shot continuous forecaster is told about it, and E03's calibrations cannot add it.
  - A hurdle or snap post-processor fitted on training or calibration days is the minimum fair
    treatment (A2.1).
- **Partly, on the input side.**
  - 5 s sampling discards the sub-second information that drives most of B1 and E14 (A2.4).
  - Price levels are the wrong representation for these models. Upadhyay finds representation
    changes magnitude, not accuracy, and our data agree once the atom is fixed: `level` stays
    behind `ret5`.
- **Context length.** 256 × 5 s = 21 min is reasonable for scale. Longer context is unlikely to
  help direction at 5 s, because the Kolm horizon is about two price changes.
- **Not on the API side.** The calls are correct (A.1).
- **Zero-shot vs fine-tuned is the real open question.**
  - Chronos-2 supports full and LoRA fine-tuning in the installed library
    (`chronos2/pipeline.py:98-114`, `finetune_mode: "full" | "lora"`).
  - Chronos-3 does not: `fit` raises `NotImplementedError` (`chronos3/pipeline.py`).
  - The literature (Fu et al.; Rahimikia et al.) says finance adaptation is where gains come
    from.
- **Event time.** Sampling per mid change (Kolm) would remove most of the atom from the
  *context*. Scoring must stay in clock time, though, so the model would have to forecast "number
  of changes in 5 s" as well. That is costly to do right. **[S]** It would help zero-shot
  models less than fine-tuning would.

### B.3 Experiments most likely to change the conclusion

| # | Experiment | Expected effect | Cost | Leakage risk |
|---|---|---|---|---|
| 1 | **Equal-information post-processing.** Apply B0v's train-day treatment to each TSFM: a hurdle P(y = 0) from a σ-only logistic model, or the snap/mixture of A2.1 fitted on training days, then the TSFM shape for y ≠ 0. Also add a zero-shot RW (σ·N⁻¹). | TSFM vs B0v rises by +0.3 to +1.8 pp (already shown with calibration-fitted snapping). TimesFM, TiRex and Chronos-2 `ret5` pass Holm. The B1 gap stays about 2.6 pp. | CPU minutes on the cache; H100 minutes to forecast training days if fitted there | Fit only on training or calibration days. One parameter per model. Pre-register it as an amendment, because R is seen. |
| 2 | **Higher-resolution context.** 1 s (or 100 ms) returns plus the same 11 covariates at that resolution, C = 1024–4096, Chronos-3 `aggregation="sum"` over the 5 s horizon (h = 5 or 50). Keep C fixed across covariate arms (A2.3). | Closes some of the B1 gap if sub-5 s dynamics matter (E14 says +0.5 % for GBDT-type models). Zero-shot expectation: +0.3 to +1 pp. **[S]** | H100: tens of minutes per run | Contexts must end at the origin. Aggregate only over forecast steps. |
| 3 | **Chronos-2 fine-tuning** (LoRA, then full) on R training days. Target: 5 s return at the origin, quantile loss, z-scaled, covariates as past covariates, cross-learning off. Early-stop on the last 5 training days. Arms with and without depth covariates, plus a previous-day depth placebo. | The only experiment that could make an FM rival B1 or E14. Prior: it lands between B1 and hyb_full. **[S]** | H100: 1–4 h per arm × 3 seeds | Overlapping windows at the fit/early-stop boundary need a 1-day gap. Normalisation stats must be per-context only. |
| 4 | **Lagged "future" covariates.** Pass covariate values at t as known-future values for TimesFM XReg (A2.9) and Chronos-2/3 `future_covariates`. | Completes the panel. Probably small (≤ 0.3 pp). | H100 minutes | No look-ahead only if the value used for the horizon step is from time ≤ t. Unit-test with the truncation harness. |
| 5 | **Cross-learning with contemporaneous series** (BTC perp, ETH spot, same window ending at t). | Small. E07/E09 show the perp adds ≤ 0.1 % beyond B1 at ≥ 100 ms. | H100 minutes | Never group overlapping BTC origins. Group only different instruments over the same time window. |
| 6 | **Kronos zero-shot** on 1 s or 5 s K-lines built from trades. | Likely ≤ Chronos-3. Only completes the "finance FM" box. | H100 minutes | K-lines must close at or before t. |
| 7 | **TSFM embeddings as GBDT features (stacking).** | Low prior: the oracle blend gains only +0.011 % (A2.5). Skip unless 2 or 3 succeed. | moderate | Fit the stack on training days only. |

## C. Paper review

### C.1 Is it paper quality?

Not yet. The protocol is better than most LOB-forecasting papers I know of:
- whole-day splits;
- a truncation test;
- preregistrations committed before tests;
- non-cyclic placebos;
- seed × day inference;
- a bit-exact C++ replay.

The *manuscript* is a results digest, not a paper. A referee at ICAIF or a QF venue would reject
it now for the following reasons.

1. **No related-work section and no positioning.**
   - The draft cites nothing.
   - The README cites only TLOB, UQ-LOB and Xu–Gould–Howison.
   - It must engage with:
     - DeepLOB, TLOB and LOBCAST;
     - Kolm et al. and Cont–Kukanov–Stoikov OFI ([arXiv:1011.6402](https://arxiv.org/abs/1011.6402));
     - Sirignano and Cont ([arXiv:1803.06917](https://arxiv.org/abs/1803.06917)), whose
       "universal model" beats stock-specific models across stocks and tick sizes. E10 finds the
       *opposite* for crypto pairs (pooling hurts large-tick pairs). That contrast is a
       publishable point and is currently invisible.
     - Briola et al. on tick size;
     - Wang 2025 on Bybit BTC;
     - UQ-LOB;
     - Upadhyay 2026 for TSFMs.
2. **Missing baselines.**
   - Linear quantile regression on OFI, L1 imbalance and microprice (Cont et al.; Stoikov's
     micro-price) is the standard "simple microstructure" benchmark.
   - EWMA/HAR-scaled random walks for the scale part.
   - A published deep LOB model trained on this target. DeepLOB arms are running; TLOB is listed
     as B3 but still "deferred".
   - UQ-LOB as the distributional comparator.
   - Without these, "+6 % over a random walk" has no anchor.
3. **Selection on the future.** The validity mask looks at [t, t + 5 s] (`features.py:8`). It
   removes stall futures, which are mostly y = 0 outcomes. The E11 causal-mask refit is pending
   and must be in the paper, for every headline number.
4. **Forking paths on split R.** E04, E07–E11, E13, E14 and E03 all use the same 23 test days.
   Preregistrations help, but many later analyses are explicitly "exploratory, data seen". The
   forward test (E12, 28 days from 12-14) must be completed before submission, and the paper
   should state which claims are confirmatory.
5. **The decomposition is order-dependent.** The "14 % / 25 % / 45 % / 16 %" layering (E14
   tier 0) attributes shares in one fixed order. A referee will ask for the reverse order or a
   Shapley-style average.
   - Forecast verification has established quantile-score decompositions
     (reliability/resolution/uncertainty).
   - I have **not opened** a source for this, so check before citing.
6. **Effect sizes vs economics.**
   - Depth's +0.24 % pinball is statistically robust and economically unproven: E13's gross
     markouts are below one fee leg.
   - Say clearly that the contribution is statistical and methodological, or add a
     queue-position and fill model (E6).
7. **Stale and inconsistent text.**
   - §5 says deep-architecture results are "deferred", but E14 exists.
   - The README says E03 is "pending".
   - E01 numbers used a 2 s stall rule (log l.247).
   - The skill weighting (day vs row) is not stated.
   - The TSFM section repeats the atom-blind reading (A2.1).

### C.2 Novelty and strongest result

- **The placebo methodology.**
  - A previous-day, same-time-of-day placebo for a feature family appears new in LOB
    forecasting. Neither I nor the literature sub-search found prior use. That is absence of
    evidence, not proof.
  - E02 being overturned, E04 and E08 surviving, E10 replicating across symbols and failing on
    ADA, and E09's baseline-dependence of "lead" make a coherent methodological story.
  - Together this is the most *novel* contribution.
- **Strongest single result: the E14 raw-book hybrid.**
  - hyb_full beats GBDT B2n by +0.43 % [+0.35, +0.50], 23/23 days.
  - Touch-sequence history adds +0.52 % over hand features.
  - Raw-book depth beats its placebo by +0.33 %.
  - This is the largest controlled gain in the project, and it shows depth surviving the
    placebo inside a neural model. It is single-split and exploratory.
  - **Do not move the framing to E14 until the preregistered main-split replication
    (`docs/prereg/2026-12-13-e14-main.md`) passes.** The main split is the crash regime where
    depth vanished for GBDT, so M1/M4 may well fail there.
- **TSFM result.** It is not novel as a negative (Upadhyay 2026 already preregistered the same
  model panel on futures). It becomes novel if reframed: at 5 s, zero-shot TSFMs *do* beat a
  zero-shot random walk, and they recover half of B1 with covariates. The gap to B0v is largely
  the zero atom, which a train-fitted baseline encodes and a zero-shot model cannot. This is
  another instance of the paper's theme that **the baseline's training matters as much as the
  model's** (cf. the +1.8 % from recalibrating B0v).
- **Recommended framing:** "Controls change conclusions in LOB forecasting". Four case studies,
  each with numbers already in hand:
  1. placebo overturning and then confirming depth;
  2. baseline recalibration shrinking the headline by a third;
  3. baseline strength setting the apparent perp-lead length;
  4. atom-aware treatment flipping TSFM-vs-RW verdicts.

  E14 is the positive result, and E12 the forward confirmation.

### C.3 What must change before submission (ordered)

1. Finish **E12** (forward, 28 days) and the **E14 main-split** replication. Report confirmatory
   claims separately from exploratory ones.
2. Report every headline under the **causal validity mask (E11)**.
3. Add **related work** (C.1 item 1) and **simple published baselines**: linear OFI/imbalance
   quantile regression, microprice, EWMA/HAR-scaled RW, UQ-LOB-style Gaussian, and DeepLOB/TLOB
   on this target.
4. Rewrite §4.5 with the **zero-atom analysis**:
   - an equal-information post-processing arm (B.3 #1);
   - a zero-shot RW;
   - the context-length confound fixed (A2.3);
   - the blend null result (A2.5);
   - model flags stated (upsampling, symmetric averaging, normalisation).
5. Make the **skill decomposition** order-robust (reverse order or Shapley-style average).
6. State the **inference unit and weighting**:
   - day-weighted vs row-weighted;
   - the day bootstrap with n = 23 or 12;
   - add a block-bootstrap or DM/GW sensitivity table in the appendix;
   - multiplicity across the experiment family.
7. **Sync the README, write-up and log**: E14, E03 final, the E01 stall rule, the TimesFM
   covariate sentence.
8. **Cut the abstract** to 3 claims, give the economic caveat one sentence, and move protocol
   details to §6.
