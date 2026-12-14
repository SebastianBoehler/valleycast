# Research log

## 2026-12-12 — M0: one-day replay validation (BTCUSDT spot, 2026-12-02)

Source: Bybit spot `ob200` archive, sha256 `2cf2058b…dea5`, 815,142 messages
(2 snapshots + 815,140 deltas), 943,029 trades.

Feed health
- Push cadence: p50 100 ms, p90 102 ms, p99 298 ms, max 1.2 s. 18 gaps > 1 s (all ≤ 1.2 s),
  none > 5 s. Zero update-id gaps, zero crossed books, never fewer than 10 levels per side.
- One mid-day snapshot reset (handled: book cleared and rebuilt).
- Python replay: 58 s/day on an M4 Max — fine for research, not the streaming path.

Market shape
- Spread is **exactly one tick (0.1 USDT ≈ 0.017 bp)** at both p50 and p99. Spread carries
  ~no information here; top-of-book sizes and imbalance will carry the B1 signal.
- Median depth: ~0.5 BTC at the touch, ~22 BTC per side within 10 bp, 47 / 77 BTC
  (bid / ask) within 50 bp.
- 5 s mid change (100 ms clock): 26.6 % exactly zero, std 1.70 bp,
  quantiles 5/25/50/75/95 % = −2.56 / −0.57 / 0 / +0.57 / +2.54 bp. Tick size is negligible
  relative to the move, so the target is effectively continuous with a point mass at zero.

Timestamp alignment (book `ts` vs. trade `timestamp`)
- Book `ts` − `cts` is 1–4 ms.
- Fraction of trades inside [bid, ask] of the latest book at/before the trade peaks at
  **0 ms offset (67.8 %)** and falls on either side (−50 ms: 46.5 %, +50 ms: 62.4 %), so there
  is no systematic lag between the two clocks.
- 98.6 % of trades lie within the envelope of the books just before and just after them.
  The rest of the mismatch is intra-100 ms price movement hidden by conflation, not a bug.

Implications
- Features at time *t*: book rows with `ts ≤ t`, trades with `timestamp ≤ t`. Because the book
  is conflated, trades inside the last ≤ 100 ms carry information the book doesn't yet show —
  a fair input for both B1 and B2, as long as both get it.
- Stall threshold of 1 s is tight for this feed (flags harmless 1.1 s gaps); revisit when
  defining exclusion windows — probably mask windows only around gaps > 2 s and resets.

## 2026-12-12 — E02: LightGBM top-of-book (B1) vs deeper book (B2), 5 s, BTCUSDT spot

Setup: train Oct 27 – Nov 23 (first 23 days fit, last 5 early-stopping), calibration
Nov 24–28, test Nov 29 – Dec 10 (12 days, includes the Dec 3–5 crash). Target z = y / σ with
σ = causal 300 s realized vol × √5. Shared scoring origins: one per 5 s block with 100 ms phase
cycling (204,712 valid test origins). Features are update-anchored and pass a truncation test
(features for origins ≤ T are bit-identical when all data after T is deleted). B1 = 32
features (returns, realized vol, mid-move counts, spread, L1 sizes/imbalance, L1 OFI, trade
flow); B2 = B1 + 44 (cumulative imbalance/size at levels 2–10, level imbalances 2–5, multi-level
OFI 2–5, near-touch band imbalance/size/changes, reach, gaps). Identical LightGBM settings
(lr 0.1, 63 leaves, min 1000/leaf, early stopping 100). Mean pinball over deciles, bp.

| model | variant | pinball | 80 % cov | 80 % width (bp) | skill vs B0v [95 % day-boot CI] | days | skill vs B1 [CI] | days |
|---|---|---|---|---|---|---|---|---|
| B2 | raw | 1.0082 | 0.793 | 7.75 | +2.77 % [2.36, 3.46] | 12/12 | **+0.08 % [0.05, 0.11]** | 10/12 |
| B1 | raw | 1.0090 | 0.793 | 7.80 | +2.69 % [2.28, 3.38] | 12/12 | — | |
| B0s | raw | 1.0164 | 0.794 | 7.86 | +1.97 % [1.83, 2.07] | 12/12 | −0.74 % | 2/12 |
| B0v | raw | 1.0368 | 0.817 | 8.93 | — | | −2.77 % | |
| B2 | cal | 1.0082 | 0.806 | 8.06 | +2.24 % [1.81, 3.00] | 12/12 | **+0.06 % [0.02, 0.09]** | 8/12 |
| B1 | cal | 1.0088 | 0.800 | 7.95 | +2.18 % [1.74, 2.94] | 12/12 | — | |
| B0s | cal | 1.0246 | 0.790 | 7.78 | +0.64 % | 12/12 | −1.57 % | 0/12 |
| B0v | cal | 1.0311 | 0.830 | 9.29 | — | | −2.23 % | |

B2 vs B1 robustness: leave-one-day-out skill +0.07…+0.09 % (raw), +0.05…+0.07 % (cal);
calm days +0.07 % / +0.04 %, crash days +0.10 % / +0.08 % (raw / cal).

Reading
- Total skill over the vol-scaled random walk is ~2.2–2.8 %, every test day, crash included.
  Most of it is *scale*: the scale-only model B0s already gets +2.0 % raw. Direction adds
  ~0.7–1.6 % on top.
- Depth helps, but barely: +0.06–0.08 % pinball, CI excludes zero, robust to dropping any
  day and present in both calm and crash days. It meets the pre-registered **"detectable"**
  tier on the raw variant (10/12 days) and borderline on calibrated (8/12); it is ~15× short
  of the **"material"** ≥ 1 % tier. **Superseded by the placebo test below: the depth claim
  does not survive it.**
- Most useful depth features: cumulative imbalance through levels 2–5 (`cum_imb_l2/l3/l5`),
  i.e. near-touch queue imbalance, consistent with GPT's round-1 hypothesis. Far bands and
  multi-level OFI add little.
- Predictions on record: Fable's "total skill ≤ 3 %" holds; its depth range (0.1–0.6 %) was
  too optimistic — the measured gain is smaller.
- Calibration: frozen per-level scaling from the calm calibration days still gives 80–83 %
  coverage on the test days; B1/B2 raw coverage is already 79 %.

## 2026-12-12 — E01 pilot: zero-shot time-series foundation models, 5 s, price-only

Setup: same splits; origins every 60 s on the 1 s grid (17,107 test origins — a different
origin set from E02, so compare *skill vs B0v* across tables, not raw pinball). Input = last
512 s of 1 s mid prices; output = deciles of mid at t+5 s converted to bp. Cross-origin
attention disabled (Chronos-3) and verified batched == solo. "cal" = per-level scale fitted on
the calibration days. Batched cost on the M4 Max (Chronos-2/TimesFM on MPS, Chronos-3/TiRex on
CPU).

| model | variant | pinball | 80 % cov | width (bp) | median MAE (bp) | skill vs B0v-300 cal [CI] | days | ms/series |
|---|---|---|---|---|---|---|---|---|
| B0v 60 s | cal | 1.0031 | 0.801 | 8.31 | 2.457 | +0.17 % [0.04, 0.33] | 9/12 | – |
| B0v 300 s | cal | 1.0048 | 0.802 | 8.03 | 2.457 | — | | – |
| TiRex | raw | 1.0109 | 0.778 | 7.98 | 2.511 | −0.61 % [−1.30, −0.09] | 3/12 | 75 |
| Chronos-3-small | cal | 1.0135 | 0.792 | 7.86 | 2.517 | −0.87 % [−1.31, −0.40] | 2/12 | 21 |
| Chronos-2 | raw | 1.0138 | 0.768 | 7.61 | 2.526 | −0.90 % [−1.48, −0.56] | 0/12 | 1.9 |
| TimesFM-2.5 | raw | 1.0162 | 0.793 | 8.42 | 2.518 | −1.14 % [−1.75, −0.61] | 1/12 | 6.2 |
| B0 unconditional | cal | 1.0908 | 0.622 | 3.99 | 2.457 | −8.56 % | 0/12 | – |

Reading
- **Every zero-shot foundation model loses to the vol-scaled random walk** (−0.6 % to −1.1 %,
  CIs exclude zero, worse on 9–12 of 12 days). Their medians are worse than "no change"
  (MAE 2.51–2.53 vs 2.46 bp): they extrapolate short-term trends that don't persist at 5 s.
  Their interval widths are reasonable — they've learned scale, not direction.
- For contrast, E02's LightGBM B1/B2 beat B0v by +2.2–2.8 % on every test day. The
  "beat the TSFMs" claim is therefore easy and not interesting on its own; the real bar is B0v.
- Not yet tried (E3): trailing-return inputs instead of price levels, Chronos-2/3 with order-book
  covariates, Chronos-3-base, scoring on the shared E02 origins, LoRA / fine-tuning.

## 2026-12-12 — E02 placebo: depth features from the previous day

Setup identical to E02, except every B2-only feature on day i is replaced by day i-1's value at
the same origin index (cyclic within each split), in train, calibration and test alike. B1 is
retrained and is bit-identical to E02's B1. Script: `experiments/e02_lgbm_depth.py --placebo`;
results in `results/e02_placebo_*`.

| comparison | variant | skill | 95 % day-boot CI | days better | calm days | crash days (Dec 3–5) |
|---|---|---|---|---|---|---|
| placebo B2 vs B1 | raw | +0.04 % | [−0.03, +0.09] % | 7/12 | −0.02 % | +0.12 % |
| placebo B2 vs B1 | cal | +0.06 % | [−0.03, +0.12] % | 6/12 | −0.02 % | +0.14 % |
| **real B2 vs placebo B2** | raw | +0.04 % | [−0.01, +0.11] % | 9/12 | **+0.09 %** | −0.02 % |
| **real B2 vs placebo B2** | cal | +0.01 % | [−0.06, +0.09] % | 7/12 | **+0.07 %** | −0.06 % |

Reading
- **The E02 depth gain is not established.** A model given *yesterday's* depth at the same time
  of day matches the real B2 on the crash days and over the whole test set; the real-vs-placebo
  difference has a CI that includes zero. The pre-registered "detectable" tier required a null
  placebo, so it is **not met**.
- Why the placebo "helps" on crash days: slow-moving depth levels (book thickness at the same
  time of day) carry regime / scale information, and 44 extra columns add capacity. That is not
  information about the next 5 s from the current book.
- What survives as a hypothesis: on calm days, real depth beats the placebo by +0.07–0.09 %
  (B2 vs B1 on calm days was +0.04–0.07 %, placebo −0.02 %). This is small, post-hoc and must
  be pre-registered and tested on fresh days (after Dec 10) before any claim.
- Next: (1) depth features normalised by their own trailing level (changes and imbalances, no
  absolute sizes) so they can't proxy regime; (2) fresh test days; (3) the same placebo for
  every future depth claim, including neural models.

## 2026-12-12 — E04: pre-registered depth replication

Pre-registration: [docs/prereg/2026-12-12-depth-replication.md](prereg/2026-12-12-depth-replication.md)
(committed in 31869b7 before the replication days were downloaded). Script:
`experiments/e04_depth_replication.py`; results `results/e04_{r,main}.json` and per-day CSVs.
Raw variant is primary; calibrated shown in brackets. Skill = pinball reduction, 95 %
day-block bootstrap CI.

**Replication split R (untouched; train Sep 1–28, calib Sep 29 – Oct 3, test Oct 4–26, 23 days).**
Calm regime: test 5 s std 1.17 bp, BTC 79–87k; all 23 test days are "calm" under the
pre-registered rule.

| test | skill | 95 % CI | days better | verdict |
|---|---|---|---|---|
| H0: B1 vs B0v | +6.25 % (+5.96 %) | [+6.00, +6.56] % | 23/23 | **pass** |
| H1a: B2n vs B1 | +0.146 % (+0.123 %) | [+0.100, +0.185] % | 21/23 | |
| H1b: B2n vs B2n placebo | +0.253 % (+0.298 %) | [+0.221, +0.285] % | 23/23 | **H1 pass**, not material (< 1 %) |
| H2: B2 vs B2 placebo (calm) | +0.097 % (+0.109 %) | [+0.065, +0.129] % | 21/23 | **pass** |
| expl: B2 vs B1 | +0.054 % | [+0.012, +0.092] % | 18/23 | |
| expl: B2n placebo vs B1 | −0.108 % | [−0.134, −0.081] % | 2/23 | placebo features hurt |

**Original split (exploratory — data already seen; crash regime: test 5 s std 4.58 bp, BTC 41–61k).**

| test | skill | 95 % CI | days better |
|---|---|---|---|
| H0: B1 vs B0v | +2.69 % (+2.18 %) | [+2.27, +3.39] % | 12/12 |
| H1a: B2n vs B1 | +0.003 % (−0.012 %) | [−0.03, +0.04] % | 7/12 |
| H1b: B2n vs B2n placebo | −0.014 % | [−0.08, +0.08] % | 6/12 |
| H2: B2 vs B2 placebo (8 calm days) | +0.071 % (+0.058 %) | [+0.013, +0.154] % | 6/8 |

Reading
- **H0 replicates strongly**: top-of-book GBDT beats the vol-scaled random walk on every day of
  both periods (+6.3 % in the calm Sep–Oct period, +2.7 % in the Nov–Dec crash period).
- **H1 passes on the untouched replication**: scale-free depth (imbalances through levels 2–10,
  normalised multi-level OFI, relative near-touch depth changes) beats top-of-book by +0.15 %
  on 21/23 days and beats its own placebo on 23/23 days. **H2 also passes**: the calm-day effect
  of the original E02 depth set replicates (+0.10 % over placebo, 21/23 days).
- **Regime-dependent**: in the Nov–Dec crash period the scale-free set adds nothing (+0.00 %),
  and the original set's gain is not separable from its placebo. Depth information helps in
  calm markets and is swamped when volatility is 4× higher.
- **Size**: statistically robust, economically tiny: about 0.1–0.15 % of pinball loss,
  ~7–10× below the pre-registered "material" 1 % tier. Placebo models score *worse* than B1 in
  the calm period (−0.11 %), so B2n vs its placebo (+0.25 %) overstates the effect; quote the
  B2n vs B1 number.
- Forward day 2026-12-11: trades archive not yet published (404); not scored.
- Plan consequence (per pre-registration): depth features move into the neural phase with the
  placebo kept as a gate, and the headline is regime-conditional, not universal.

## 2026-12-12 — E04 robustness and the first forward day

Script `experiments/e04_robustness.py` → `results/e04_robustness.json` (no refitting; per-day
losses of the E04 forecasts). Raw variant.

| comparison | split R: all days | R: leave-one-day-out range | main: all | main: leave-crash-out (Dec 3–5) |
|---|---|---|---|---|
| B1 vs B0v | +6.25 % | [+6.20, +6.31] % | +2.69 % | +3.38 % (crash days only +1.90 %) |
| B2n vs B1 | +0.146 % | [+0.139, +0.163] % | +0.003 % | +0.005 % |
| B2n vs B2n placebo | +0.253 % | [+0.248, +0.264] % | −0.014 % | +0.063 % |

No single day drives either split. Forward day **2026-12-11** (published today; 17 154 valid
origins, 5 s std 2.55 bp), descriptive only. With the main-split models: B1 vs B0v +3.04 %,
B2n vs B1 +0.02 %, B2 vs B1 +0.03 %. With the R-split models: B1 vs B0v +5.48 %, B2n vs B1 −0.02 %.

## 2026-12-12 — E05a: C++ engine, parity with the research pipeline

`cpp/` (header-only C++20 + pybind11 module `vcengine`): ob200 book builder, streaming B1/B2n
features (66), dependency-free LightGBM text-model evaluator. Script
`experiments/e05_parity.py` → `results/e05_parity.json`, days 2026-10-04 (calm), 10-13 (feed
stalls incl. a 14 s gap), 12-04 (crash), 12-11 (forward):

- Book: every replayed row (ts, flags, top-10 prices/sizes, 7 depth bands) **bit-identical** to
  `replay.py`. Matching the bands bit for bit needed numpy's pairwise summation in Python-dict
  insertion order; plain sequential sums differed by ~1e-15 relative and flipped near-zero
  splits on 3 of 14 547 origins (max 0.012 bp).
- Features: no NaN mismatches; 99.6 % of values bit-equal, the rest differ at ~1e-14 (log/expm1).
- Forecasts (E04 R-split B1 and B2n deciles, valid origins): max |C++ − Python| = **1.6e-13 bp**
  over all four days. Pass (≤ 0.001 bp).
- Tests: `tests/test_replay.py` now also checks C++ vs Python book equality and that features
  are unchanged when every message after the origin is *perturbed* (not just deleted).

## 2026-12-12 — E1: clock and depth-band certification (102 days)

Script `experiments/e01_certify.py` → `results/e01_certification.{json,csv}`; follow-up
`experiments/e01_mask_sensitivity.py` → `results/e01_mask_sensitivity.json`.

- Integrity: SHA-256 manifests verified on all 102 days; **0 update-id gaps, 0 crossed books**.
- **Depth bands are censored by the feed.** ob200 shows ≤ 200 levels per side, which reaches
  only ~8–16 bp from the mid (1st percentile per day). Share of book messages where a band is
  wider than the visible book (mean over days / worst day): 1 bp 0/0, 2 bp 0/0, 5 bp 0.05/5.6 %,
  10 bp 3.4/16.6 %, 25 bp 78/100 %, 50 bp 97/100 %, 100 bp 99.9/100 %. The 25–100 bp bands are
  therefore "everything shown", not depth at that distance. No model uses them (features use
  1/2/5 bp). The viewer drew them as plateaus; it now collapses censored bands onto the deepest
  visible level and renders everything beyond as hatched "unobserved".
- **The > 1 s stall rule masks quiet periods, not just broken feed.** 27 days exceed the
  pre-set < 5 % masked-origin gate (worst 2026-09-12, 42 %), almost all weekends. Of the 2 835
  gaps > 1 s on R test days, only 134 had a trade printed inside the gap; the rest are ~1.1 s
  stretches where nothing in the top 200 levels changed. Relaxed rule (stall = gap > 2.5 s, or
  > 1 s with a trade inside) → worst test day 1.9 % (R) / 1.0 % (main) masked, i.e. passes.
- Re-scoring the saved E04 models under the relaxed rule (no refit):

| split | rows strict → relaxed | B1 vs B0v strict / relaxed | B2n vs B1 strict / relaxed | quiet-only rows: B1 vs B0v, B2n vs B1 |
|---|---|---|---|---|
| R | 372 951 → 395 469 | +6.25 % / +6.29 % | +0.146 % / +0.146 % (22/23 days) | +7.9 % [+7.0, +9.0]; +0.12 % [−0.00, +0.24] |
| main | 204 712 → 206 900 | +2.69 % / +2.69 % | +0.003 % / +0.005 % | +2.7 %; +0.47 % [+0.06, +0.81] (2 188 rows) |

  Headline results do not depend on the mask. In the quiet rows (5 s std 0.53 bp) B1's 80 %
  intervals over-cover (0.875): the models never saw quiet rows in training. The strict rule
  stays the pre-registered one; the relaxed rule is reported as a sensitivity.
- The 1 s grid (`dataset.py`, used by E01 and the viewer) now uses the same 1 s stall rule
  as the update-anchored features (it used 2 s; E01 numbers were produced with 2 s).

## 2026-12-12 · External referee reviews and corrections
Two referees (GPT-6.3, Fable 5.2) reviewed the project as a paper. Both verdicts are reject as
it stands. Reports: `docs/review/`; synthesis and plan: `docs/review/synthesis.md`.

Defects confirmed and fixed:
- **Placebo wraparound (erratum for E04 H1b/H2 and E02 placebo).** `gbdt.shift_by_day` was
  cyclic within each partition. A partition's first day received that partition's *last* day,
  so the first train day received a validation day and the first test day received the last
  test day. The donor is now the previous calendar day, across partition boundaries and never
  wrapping. The as-of join on ms-of-day lets train (2 s grid) donate to calibration (5 s grid).
  The logged E04 placebo contrasts stand as originally computed. **E08 re-estimates them with
  the corrected placebo and 10 seeds**, and E08 supersedes them.
- **E07 amended before any fit** (prereg amendment 1):
  - The placebo recomputes P from the previous day's perp stream against today's spot.
  - There is one placebo per delay, and the delay verdict requires both comparisons.
  - All models use common rows.
  - B2nP vs B2n is added.
  - The first run was stopped after feature construction.
- **E03 multiplicity.** `holm_lower` was not a step-down procedure. It is replaced by Holm
  rejection on one-sided bootstrap p-values plus separate Bonferroni lower bounds. The E03 panel
  has not been finally scored yet.

New pre-registered analysis: **E08** (`docs/prereg/2026-12-12-decomposition.md`) covers seed
variance, scale vs direction, and stale-quote catch-up on R. It is not blind: R results have
been seen. Its rules are fixed in advance.

## 2026-12-12 · E08 — skill decomposition and training noise (split R; prereg `2026-12-12-decomposition.md`)
`experiments/e08_decomposition.py` → `results/e08_decomposition.json`. 372 951 test rows, 23 days.

**A. Training noise (10 LightGBM seeds, non-cyclic placebo).**

| comparison | same-seed skills (10 seeds) | seed × day 95 % | 10-seed ensemble, day bootstrap | 3-day block bootstrap |
|---|---|---|---|---|
| B2n vs B1 | +0.168 … +0.256 %, 10/10 > 0 | [+0.158, +0.294] % | +0.236 % [+0.205, +0.266], 23/23 days | [+0.212, +0.266] |
| B2n vs B2n-p (placebo) | +0.179 … +0.282 %, 10/10 > 0 | [+0.164, +0.305] % | +0.240 % [+0.214, +0.266], 23/23 | [+0.216, +0.265] |
| B2n-p vs B1 | −0.058 … +0.047 %, 4/10 > 0 | [−0.079, +0.068] % | −0.004 % [−0.015, +0.007], 11/23 | |
| B1 vs B0v | +6.16 … +6.26 % | [+5.96, +6.52] % | | |

- D1 (depth above training noise) **holds**; D2 (depth beats its placebo) **holds**.
- Seed noise on the depth contrast is about ±0.04 %, far below the effect.
- With the corrected placebo, previous-day depth is worth exactly nothing (B2n-p ≈ B1). E04's
  placebo was 0.108 % *worse* than B1, an artefact of the cyclic donor and/or one seed. That made
  E04's "B2n vs placebo" contrast (+0.253 %) look inflated relative to B2n vs B1 (+0.146 %).
- E04's single default-seed estimate (+0.146 %) sits below all 10 seeded fits. The seed-averaged
  depth gain on R is **+0.22–0.24 %**.

**B. Scale vs direction (seed 0).**

| model | pinball | skill vs B0v | q50 loss | 80 % width | cov80 |
|---|---|---|---|---|---|
| B0v | 0.2709 | — | 0.3020 | 1.97 | 0.788 |
| B0s (scale-only GBDT, E02) | 0.2633 | +2.81 % | 0.3020 | 1.99 | 0.797 |
| B1-loc (B0v shape, B1 median) | 0.2665 | +1.59 % | 0.2981 | 1.97 | 0.796 |
| B1-scale (B1 shape, zero median) | 0.2581 | +4.74 % | 0.3020 | 1.86 | 0.804 |
| B1 | 0.2541 | +6.22 % | 0.2981 | 1.86 | 0.806 |
| B2n | 0.2534 | +6.46 % | 0.2979 | 1.86 | 0.807 |

- **Rule S holds: 76 % of B1's skill is conditional scale** (B1-scale / B1).
- Location adds 1.6 % alone and 1.5 % on top of scale.
- Correlation of B1's median with y is 0.176. Sign accuracy is 60.8 % on the 15 % of rows where
  |median| > 0.1 σ. Half of all 5 s outcomes are exactly zero.
- Depth's gain sits in the inner deciles (q40–q60) as well as the tails. Per-decile losses are in
  the JSON.

**C. Stale-quote catch-up.**
- The early window (t → t+250 ms) is very predictable: B1 +9.9 % vs B0v. It is also tiny: std
  0.24 bp vs 1.21 bp, and only 7.7 % of rows move at all.
- The late window (t+250 ms → t+5 s), with inputs frozen at t, keeps **+5.08 %** (B1 vs B0v),
  i.e. **82 % of the full-horizon skill**. Rule C ("mostly catch-up") **does not hold**.
- Depth survives catch-up: late B2n vs B1 is +0.180 % [+0.155, +0.203], 23/23 days.
- Book-age buckets: 92 % of origins sit 50–100 ms after the last book push; there are almost no
  origins below 50 ms. The 100 ms phase cycling therefore barely varies the position within the
  push cycle (GPT-6.3's point). Skill is lower at older book ages (B1 vs B0v 6.3 % → 4.6–4.7 %).

**Bottom line for the paper.**
- The headline 6 % is mostly a better *volatility forecast*, not direction.
- It is not a stale-quote artefact.
- On BTC/Bybit, depth adds a small, robust, placebo-surviving ~0.2 % that does not come from
  training noise.

## 2026-12-12 · E07 — does the perp lead spot at 5 s? (split R; prereg `2026-12-12-perp-lead.md` + amendments 1–2)
`experiments/e07_perp_lead.py --split r` → `results/e07_r.json`. Rows: 372 881 test origins, 23 days, common to all
models. Each delay has a placebo: the previous day's perp stream, shifted +24 h.

| delay D | B1P@D vs B1 | B1P@D vs its placebo | width80 (B1 1.86) |
|---|---|---|---|
| 0 ms | **+0.440 %** [+0.313, +0.574], 22/23 | **+0.513 %** [+0.397, +0.641], 23/23 | 1.66 |
| 50 ms | +0.109 % [−0.031, +0.246], 17/23 | +0.153 % [+0.028, +0.281], 19/23 | 1.68 |
| **100 ms (primary)** | +0.080 % [−0.034, +0.195], 16/23 | +0.149 % [+0.046, +0.260], 18/23 | 1.69 |
| 250 ms | −0.094 % [−0.205, +0.022], 12/23 | −0.040 % | 1.69 |
| 500 ms | −0.088 % | −0.038 % | 1.73 |
| 1000 ms | −0.112 % [−0.203, −0.019] | −0.080 % | 1.72 |
| 2000 ms | −0.155 % [−0.223, −0.086], 7/23 | −0.100 % [−0.160, −0.034] | 1.75 |

- **H3 fails** at the registered D = 100 ms: B1P vs B1 has a lower bound below 0. H3-material
  fails too. The H3 rule passes **only at D = 0**.
- By the pre-registered interpretation, the perp's "lead" lives inside 50–100 ms of exchange-stamp
  difference. It is **indistinguishable from timestamp/publication offset**, not a usable
  5 s signal.
- From 250 ms on, perp features *hurt* out of sample. The models narrow their 80 % intervals
  (width 1.66–1.75 vs 1.86) and under-cover (0.79 vs 0.81). They also lose pinball.
  Likely cause, untested: non-stationary perp features (basis level, perp/spot vol ratio) learned
  on September do not transfer to October.
- H4 holds: B2nP beats B1P by +0.111 % [+0.081, +0.139], 22/23. Depth still adds on top of the perp.
- B2nP vs B2n: +0.048 % [−0.053, +0.153]. The perp adds nothing reliable after spot depth.
- B1P-p vs B1: −0.069 %. The placebo slightly hurts, consistent with the shift explanation.
- E09 (symmetric spot↔perp) tests whether the D = 0 effect is one-way or shared.

## 2026-12-12 · E09 — symmetric spot ↔ perp information flow (split R; prereg `2026-12-12-leadlag.md` + amendment 1)
`experiments/e09_leadlag.py --split r` → `results/e09_r.json`.
- Rows: 346 888 test origins, common to both directions and all 30 models. Both feeds are clean,
  and so are both placebo feeds.
- Own-market model: the compact 16-feature family O. Spot own vs B0v is +5.76 %; perp own vs
  B0v is +4.67 %.
- G = cross@D vs own; Gp = cross@D vs placebo@D; A = G_S − G_P (paired day bootstrap).

| D | G_S perp→spot | Gp_S | G_P spot→perp | Gp_P | A(D) |
|---|---|---|---|---|---|
| 0 ms | +0.711 % [+0.575, +0.859] 23/23 | +0.697 % | +0.102 % [+0.072, +0.131] 21/23 | +0.138 % | +0.609 % [+0.458, +0.771] |
| 50 ms | +0.420 % | +0.388 % | +0.079 % | +0.110 % | +0.341 % [+0.178, +0.507] |
| 100 ms | +0.345 % | +0.268 % | +0.063 % | +0.082 % | +0.282 % [+0.145, +0.428] |
| **250 ms** | **+0.198 %** [+0.079, +0.334] 19/23 | **+0.121 %** [+0.006, +0.256] 18/23 | **+0.058 %** [+0.031, +0.085] 19/23 | +0.087 % | **+0.140 %** [+0.004, +0.293] |
| 500 ms | +0.188 % | +0.158 % | +0.041 % | +0.083 % | +0.147 % [+0.032, +0.280] |
| 1000 ms | +0.162 % | +0.077 % [−0.027, +0.199] | +0.045 % | +0.073 % | +0.117 % [−0.002, +0.256] |
| 2000 ms | +0.099 % | +0.043 % | +0.037 % | +0.061 % | +0.062 % [−0.042, +0.183] |

- **Registered verdicts:** L1 (perp→spot at 250 ms) holds. L2 (spot→perp at 250 ms) holds.
  L3 (asymmetry at 250 ms) holds, but its lower bound is barely above zero (+0.004 %). Both
  comparisons pass up to 500 ms for spot as the target, and up to 2000 ms for perp as the target.
- **Shape:**
  - Perp→spot information is large at D = 0 (+0.7 %). It halves by 50–100 ms and is about
    +0.1–0.2 % from 250 ms to 1 s.
  - Spot→perp is small (≤ 0.1 %) but persists and beats its placebo out to 2 s.
  - Information flows both ways and is mostly perp→spot. Most of it sits inside the first
    ~100 ms, where exchange stamps cannot separate leadership from publication timing.
- **Reconciliation with E07 (important caveat).** Against the *full* top-of-book spot model B1
  (32 features, +6.28 % vs B0v), the perp adds nothing at D ≥ 250 ms (E07: −0.09 %, and −0.04 %
  vs placebo). E09's own model is weaker (+5.76 %). Part of what the perp "adds" at ≥ 250 ms in
  E09 is therefore spot information that B1 already contains, which GPT-6.3 warned about.
  Defensible statement: **beyond a strong own-market baseline, cross-market information at 5 s is
  confined to delays at or below ~100 ms. A weaker baseline makes the perp look like it leads
  for up to ~0.5 s.** The size of an apparent lead depends on the strength of the own-market
  baseline; that is a methodological finding in itself.

## 2026-12-12 · E10 — cross-symbol pooling, universality and depth by tick size (split R; prereg `2026-12-12-cross-symbol.md`)
`experiments/e10_cross_symbol.py` → `results/e10_cross_symbol.json`. Five Bybit spot pairs, books
replayed with the C++ engine, trade-aware stall rule (bad = reset | gap | >1 s book silence with a
trade inside). One seed per model; 23 shared test days; day bootstrap paired across symbols.

| Symbol | Tick | Valid train/test | y = 0 (test) | B1 vs B0v | B2n vs B1 | B2n vs B2n-p | B1_pool vs B1 | B2n_pool vs B1_pool | B1_loso vs B0v (ratio) |
|---|---|---|---|---|---|---|---|---|---|
| BTC | 0.012 bp | 0.99 / 0.995 | 0.51 | +6.41 % | +0.217 % [+0.182, +0.250] 22/23 | +0.182 % | **+0.154 %** [+0.096, +0.215] | +0.143 % | +5.86 % (0.91) |
| ETH | 0.041 bp | 0.98 / 0.98 | 0.36 | +4.51 % | +0.109 % [+0.074, +0.146] 21/23 | +0.157 % | +0.034 % [−0.004, +0.080] | +0.139 % | +4.41 % (0.98) |
| SOL | 0.94 bp | 0.68 / 0.84 | 0.43 | +4.49 % | +0.150 % [+0.100, +0.201] 19/23 | +0.177 % | −0.150 % | +0.160 % | +3.42 % (0.76) |
| DOGE | 1.22 bp | 0.86 / 0.87 | 0.37 | +2.62 % | +0.214 % [+0.169, +0.261] 23/23 | +0.242 % | −0.091 % | +0.163 % | +1.69 % (0.64) |
| ADA | 4.38 bp | 0.91 / 0.88 | 0.63 | +6.61 % | **−0.185 %** [−0.230, −0.141] 1/23 | −0.094 % | −0.314 % | +0.002 % [−0.106, +0.097] | +2.86 % (0.43) |

- **U1 (pooling helps): does not hold.** Mean skill of B1_pool vs B1_s is −0.073 %
  [−0.102, −0.044]. Pooling helps BTC (+0.15 %, and B2n_pool beats B2n by +0.08 %), is neutral
  for ETH and hurts SOL, DOGE and ADA. Pooled models carry no symbol id (pre-registered).
- **U2 (universality): does not hold.** Mean ratio of LOSO to own skill is 0.75 [0.73, 0.76].
  Transfer works among the small-tick pairs (BTC 0.91, ETH 0.98) and falls with tick size (SOL
  0.76, DOGE 0.64, ADA 0.43). Every LOSO model still beats B0v on 23/23 days for every symbol.
- **T1 (depth by tick, descriptive):** placebo-controlled depth value is positive on all four
  pairs with tick ≤ 1.2 bp (+0.16 to +0.24 % vs placebo; 20–23/23 days) and negative on ADA
  (4.4 bp). On ADA the placebo itself also loses to B1 (−0.091 %), so adding 34 depth columns
  hurts even without real depth information: the per-symbol ADA fit overfits them. In the pooled
  model ADA's depth effect is neutral (+0.002 %), and depth helps the other four pairs by
  +0.14 to +0.16 %. Five symbols are descriptive; we do not fit a tick law.
- **Validity caveat:** SOL has many > 1 s book silences with trades inside (daily valid shares
  40–86 %, lowest 2026-09-26/27), so its train set is 32 % smaller. Results on SOL use only the
  clean rows.
- **Reading:** the depth result from E04/E08 is not a BTC artefact: it replicates with placebo
  control on ETH, SOL and DOGE. It stops at the largest relative tick tried. A model trained on
  other pairs transfers well only between pairs with similar tick regimes, and naive pooling
  without a symbol or tick identifier hurts the large-tick pairs. Extension (not pre-registered,
  would need its own prereg): pooled model with log relative tick as a feature.

## 2026-12-13 · Queue restart; E11 and E12 registered
- The background queue (`queue.sh`), the running E07 main fit and the paused Chronos-3 E03 chain
  all died at about 23:00 on 12-12 without an exit line or a memory-pressure entry in the system
  log. Most likely the tool shell that launched them was cleaned up. Jobs now start in their own
  session (`setsid`). E07 main restarted from cached features. No results were lost: E07 main
  writes nothing until all fits finish, and every E03 forecast file finished before the crash is
  kept.
- **E11** (`docs/prereg/2026-12-13-depth-anatomy.md`, committed 19e7e5b before any fit):
  - depth groups (ranks ≥ 2 vs cumulative/bands) against a touch-only control;
  - placebos lagged on the same timeline by 5 min, 1 h, 6 h and 24 h;
  - refits under a causal eligible-at-t mask.

  Smoke test on 3 days: lagged donors are exact; every E04-valid row is eligible at t; 0.5 % of
  rows are eligible but not E04-valid.
- **E12** (`docs/prereg/2026-12-13-forward.md`, committed 4d35e58 before 2026-12-14 exists):
  - forward confirmation with frozen 10-seed B1/B2n/placebo ensembles trained on 11-13 … 12-10;
  - the first 28 certified days from 12-14;
  - F1–F3 verdicts only at day 28.

  2026-12-11 … 12-13 are excluded because they were seen.

## 2026-12-13 · E13 — economic utility, descriptive (split R; not pre-registered)
`experiments/e13_utility.py` → `results/e13_utility.json`. Source: E08's cached 10-seed ensembles;
no new fits. 372 951 test rows. Test 5 s |y| averages 0.60 bp; the BTC tick is 0.0125 bp.

**Directional markout** = mean of sign(median) · y over 5 s, in bp: the gross edge of trading
in the direction of the forecast median, before spread, fees and latency.

| Rows with \|median\| > | B1: share · markout · hit rate* | B2n: share · markout · hit rate* | Placebo B2n-p |
|---|---|---|---|
| 0 bp | 97.7 % · 0.195 · 67.1 % | 98.4 % · 0.198 · 67.3 % | 0.192 |
| 0.1 bp | 12.4 % · 0.574 · 74.9 % | 15.4 % · 0.537 · 73.9 % | 0.563 |
| 0.5 bp | 1.83 % · 0.776 · 70.6 % (23/23 days > 0) | 2.95 % · 0.805 · 74.2 % (23/23) | 0.790 (2.05 %) |
| 1 bp | 0.14 % · 0.91 (≈ 25/day) | 0.22 % · 1.06 (≈ 37/day, 23/23 days) | 1.02 |

\* hit rate on rows where y ≠ 0.

- Gross edges are below about 1 bp even on the rarest, strongest signals. They include the first
  250 ms after the origin, which a taker cannot capture at realistic latency (E08: that window
  is predictable). A round trip costs two fee legs plus the spread, and exchange taker fees are
  in the bp range per leg. **The signal is not a taker strategy.**
- Depth raises the number of confident signals: rows with |median| > 0.5 bp go up by 61 % at
  equal or better markout. The placebo does not.
- **80 % interval width after scaling to 80 % coverage on the calibration days:** B0v 1.965 bp
  (raw, cov 0.788); B1 1.799; B2n 1.782; B2n-p 1.792. Test coverage is 0.798–0.799 for all three.
  Depth narrows the interval by 0.9 % at equal coverage. B1 is 8.5 % narrower than B0v. For a
  quoting strategy, this kind of width reduction is the relevant quantity. Its value depends on
  fills, queue position and adverse selection, which these data cannot simulate (plan E6).

## 2026-12-13 · Idea round (three independent maps) and E14 tier 0: a headline correction
Idea maps are in `docs/ideas/`:
- the shared brief;
- own basins, written first;
- Opus;
- GPT-6.3;
- the merged map (8 basins).

GPT-6.3 found two documentation and analysis issues, both verified:
- σ is coalesce(rv₃₀₀, rv₃₀, floor) with a floor, not max(rv₃₀₀, rv₃₀). The docs were wrong; the
  code is unchanged.
- E08's "B1-scale" kept B1's **asymmetry**.

`experiments/e14_cached.py` → `results/e14_cached.json`. These are exploratory diagnostics on
E08's cached 10-seed ensembles, with no refits, on 372 951 R test rows.

**1. Decomposition, redone (supersedes E08's Rule S reading).** Skill vs B0v:

| Layer kept from the model | B1 | Share of B1 skill | B2n | Depth gain at this layer |
|---|---|---|---|---|
| One scalar width on B0v's symmetric shape | +0.88 % | 14 % | +0.87 % | −0.012 % (4/23) |
| Symmetric per-decile half-widths, median 0 | +2.49 % | 39 % | +2.46 % | −0.023 % (2/23) |
| Own (asymmetric) shape minus median | +5.29 % | 84 % | +5.09 % | −0.215 % (0/23) |
| Full forecast | +6.30 % | 100 % | +6.52 % | **+0.236 %** (23/23) |

- **The model is not mostly a volatility forecast.**
  - Pure scalar volatility gives only 14 % of the skill.
  - The symmetric shape gives a further 25 %: tail weight vs zero mass, i.e. how likely a move is
    at all.
  - Asymmetry gives about 45 %: which side of the zero atom the inner deciles leave from.
  - The median gives the last ~16 %.
- With half of all outcomes at exactly 0, direction is expressed mainly through asymmetric inner
  deciles, not through the median. E08's "76 % is scale" counted that asymmetry as scale.
  **Corrected reading:** about 40 % of the skill is symmetric (scale and activity) and about 60 %
  is directional (asymmetry plus median).
- **Depth's gain is entirely directional.** It is zero or slightly negative at every symmetric
  layer. Removing the median from B2n costs more than removing it from B1: depth moves the
  median.

**2. Zero atom.** 49.5 % of outcomes are y = 0. B1 places its median within 0.01 bp of 0 on 72 % of
rows. The P(Y ≤ q50) − P(Y < q50) gap is only 2 pp, so the deciles sit near the atom but rarely
exactly on it. The cached probe shows that snapping |q| < 0.1 bp to 0 is worth about 0.1 %.

**3. Online pinball recalibration** (causal: a label is used only after it resolves; η chosen on
the calibration days; the same updater is applied to every model):
- B0v improves by **+1.83 %** [+1.49, +2.18], 23/23 days (η = 0.01).
- B1 and the placebo pick η = 0 (no gain). B2n gains +0.008 %.
- **B1 vs the recalibrated B0v: +4.56 %** [+4.22, +4.93], 23/23 days. The raw +6.3 % was partly
  B0v's miscalibration.
- Depth after recalibration: B2n vs B1 +0.244 % [+0.209, +0.277]; B2n vs placebo +0.248 %. Both
  unchanged.

## 2026-12-13 · E07 — perp lead, main split (exploratory: data seen; Nov 29 – Dec 10 crash period)
`experiments/e07_perp_lead.py --split main` → `results/e07_main.json`. 204 681 common test rows,
12 days. Raw pinball; skill with 95 % day-bootstrap intervals.

| Comparison | Skill | 95 % interval | Days better |
|---|---|---|---|
| B1 vs B0v | +2.72 % | [+2.31, +3.41] | 12/12 |
| H3a: B1P vs B1 (100 ms) | −0.045 % | [−0.160, +0.119] | 6/12 |
| H3b: B1P vs placebo | −0.066 % | [−0.233, +0.150] | 7/12 |
| H4: B2nP vs B1P | +0.040 % | [−0.010, +0.082] | 6/12 |
| B2nP vs B2n | +0.018 % | [−0.040, +0.116] | 8/12 |
| delay 0 ms: B1P vs B1 / vs placebo | +0.183 % / +0.211 % | [−0.021, +0.493] / [−0.029, +0.551] | 10/12 |
| delay ≥ 50 ms | −0.06 … −0.02 % | all include 0 (2000 ms: −0.043 %, excludes 0) | |

- No delay passes. The crash-period replication agrees with split R. The perp's only
  information sits at D = 0, and even there it is not significant on 12 days.
- Forward day 2026-12-11 is descriptive only and excluded from E12. Pinball: B0v 0.700, B1 0.679,
  B1P 0.678, B1P@0 0.676.

## 2026-12-13 · E09 — spot ↔ perp information flow, main split (exploratory: data seen; Nov 29 – Dec 10 crash period)
`experiments/e09_leadlag.py --split main` → `results/e09_main.json`. 201 188 common test rows,
12 days. Own-market model vs B0v: spot +1.97 % [+1.52, +2.62], perp +1.18 % [+0.54, +2.04].
G = cross@D vs own, Gp = cross@D vs placebo@D, A = G_S − G_P.

| D | G_S perp→spot | Gp_S | G_P spot→perp | Gp_P | A(D) |
|---|---|---|---|---|---|
| 0 ms | +0.015 % [−0.257, +0.414] 8/12 | +0.206 % | +0.107 % [+0.056, +0.153] 12/12 | +0.206 % | −0.092 % [−0.406, +0.356] |
| 50 ms | −0.190 % [−0.404, +0.094] 6/12 | +0.001 % | +0.106 % [+0.057, +0.149] 12/12 | +0.201 % | −0.296 % [−0.551, +0.032] |
| 100 ms | −0.164 % [−0.372, +0.110] 7/12 | +0.084 % | +0.122 % [+0.049, +0.179] 11/12 | +0.259 % | −0.286 % [−0.552, +0.056] |
| **250 ms** | **−0.096 %** [−0.238, +0.056] 7/12 | +0.110 % [+0.065, +0.166] 11/12 | **+0.085 %** [+0.043, +0.120] 11/12 | +0.260 % | **−0.181 %** [−0.356, +0.013] |
| 500 ms | −0.079 % [−0.197, +0.045] 7/12 | +0.109 % | +0.099 % [+0.041, +0.147] 10/12 | +0.206 % | −0.178 % [−0.343, +0.004] |
| 1000 ms | −0.100 % [−0.209, +0.016] 7/12 | +0.056 % | +0.118 % [+0.057, +0.170] 11/12 | +0.238 % | −0.218 % [−0.379, −0.042] |
| 2000 ms | +0.009 % [−0.067, +0.090] 10/12 | +0.265 % | +0.033 % [+0.009, +0.049] 9/12 | +0.119 % | −0.024 % [−0.115, +0.076] |

- **Verdicts (same rules as split R):** L1 perp→spot fails at every delay, including D = 0.
  L2 spot→perp holds at every delay. L3 (perp leads) fails; the point estimate points the other
  way at every delay.
- For spot as the target, adding the perp block *hurts* relative to the own-market model
  (G_S < 0 from 50 ms to 1 s) while still beating its placebo (Gp_S > 0). Both 23-feature
  additions overfit in the crash period; the real perp hurts less than yesterday's perp. Gp alone
  would have read as a lead. This is the same lesson as E09 R: a cross-market "gain" is only
  meaningful against a strong own-market model.
- Replication status: the split-R D = 0 perp→spot effect (+0.71 %) does not replicate in the
  crash period (+0.015 %); E07 main also found nothing significant at D = 0 (+0.18 %). The
  small, persistent spot→perp flow replicates in both splits.

## 2026-12-13 · E14 tier 2 — neural quantile models on raw book windows (split R; exploratory, not pre-registered)
`experiments/e14_seq.py` → `results/e14_seq.json`. Apple M4 Max GPU (MPS). Same E08 rows, origins
and days as every split-R comparison (372 951 test rows, 23 days). Each neural arm is a 3-seed
ensemble (quantiles averaged); GBDT comparators are the E08 10-seed ensembles. Target z = y/σ,
9 non-crossing deciles. Hybrid = B1 features (MLP) + causal transformer (d 64, 3 layers) over the
last 10 s of the 100 ms raw-book grid (44 channels, ts ≤ t; truncation test passes).

| Arm | Pinball | vs B0v | vs GBDT B1 |
|---|---|---|---|
| **hyb_full** (raw book, all 10 levels) | **0.24698** | +6.92 % | **+0.663 %** [+0.577, +0.747] 23/23 |
| hyb_causal (next-step pretraining) | 0.24702 | +6.91 % | +0.647 % |
| hyb_mae (masked-span pretraining) | 0.24725 | +6.82 % | +0.555 % |
| hyb_L1 (depth channels zeroed) | 0.24759 | +6.69 % | +0.419 % [+0.345, +0.501] 23/23 |
| hyb_plac (previous-day depth) | 0.24781 | +6.61 % | +0.331 % |
| gbdt_B2n | 0.24804 | +6.52 % | +0.236 % |
| mlp_B2n | 0.24843 | +6.38 % | +0.082 % |
| gbdt_B1 | 0.24863 | +6.30 % | — |
| mlp_B1 | 0.24888 | +6.21 % | −0.099 % |

Contrasts (day bootstrap, 95 %):
- **Depth inside the hybrid:** hyb_full vs hyb_L1 **+0.245 %** [+0.171, +0.308] 18/23; vs hyb_plac
  **+0.333 %** [+0.251, +0.405] 19/23. GBDT's hand-built depth gives +0.236 % (vs B1) and +0.24 %
  (vs placebo): the raw-book model extracts at least as much from depth, slightly more against
  the placebo.
- **Sequence of the touch:** hyb_L1 vs mlp_B1 **+0.517 %** [+0.482, +0.552] 23/23. The largest
  single gain on the ladder after B1 itself comes from 10 s of top-of-book history fed raw,
  not from depth.
- hyb_full vs gbdt_B2n **+0.428 %** [+0.353, +0.501] 23/23 — the best split-R model so far.
- Placebo: hyb_plac vs hyb_L1 −0.088 % [−0.114, −0.062] 2/23. The seed-0 reading that
  yesterday's depth "helps" (+0.18 %) was single-seed noise; with 3 seeds it hurts, as a placebo
  should. The time-of-day arms (queued) remain as a control but are no longer needed to explain
  an anomaly.
- MLP on hand features ≈ GBDT (mlp_B1 −0.10 %, mlp_B2n vs mlp_B2n-p +0.18 %): the gain is the raw
  window, not the learner.
- **Pretraining does not help at this budget:** masked-span −0.108 % [−0.149, −0.058] 6/23; causal
  next-step −0.016 % [−0.067, +0.039] 11/23 (6000 steps on the 23 fitting days).
- Caveats: exploratory on split R, which has been used for many decisions; GBDT ensembles have 10
  seeds and neural ones 3 (favours GBDT). Needs main-split and forward confirmation before any
  claim; the DeepLOB B3 arms run on the Ferranti H100s.

## 2026-12-13 · E03 — foundation-model panel, final (split R; prereg `2026-12-12-tsfm-panel.md`)
`experiments/e03_tsfm_panel.py score` → `results/e03_tsfm_panel.json`. All 17 registered
configurations are in. Chronos-2, TimesFM-2.5 and Chronos-3-small `ret5` ran on the M4 Max; the
other 8 ran on Ferranti H100s (`scripts/slurm/e03_tsfm.sbatch`, 2–6 min per run; the cache files
record the host). Same code and inputs on both. Batched ms/series therefore mixes hardware and is
not a latency result; single-series latency comes from the local latency run.

| Configuration | Pinball | Cov80 | Width80 | Skill vs B0v [95 %], days | Holm |
|---|---|---|---|---|---|
| B2n | 0.2606 | 0.799 | 1.86 | +6.24 % [+5.93, +6.61] 23/23 | — |
| B1 | 0.2610 | 0.800 | 1.88 | +6.13 % [+5.82, +6.48] 23/23 | — |
| **Chronos-3-base cov-b2n** | **0.2690** | 0.792 | 1.88 | **+3.24 %** [+2.90, +3.62] 23/23 | ✓ |
| Chronos-3-small cov-b2n | 0.2709 | 0.802 | 2.03 | +2.56 % [+2.20, +2.91] 23/23 | ✓ |
| Chronos-3-base ret5 | 0.2718 | 0.818 | 2.25 | +2.21 % [+1.91, +2.54] 23/23 | ✓ |
| Chronos-3-small cov-b1 | 0.2719 | 0.806 | 2.08 | +2.20 % [+1.84, +2.56] 23/23 | ✓ |
| Chronos-3-small ret5 | 0.2723 | 0.831 | 2.36 | +2.03 % [+1.69, +2.36] 23/23 | ✓ |
| Chronos-2 ret5 | 0.2749 | 0.788 | 1.99 | +1.11 % [+0.67, +1.58] 22/23 | ✓ |
| Chronos-2 cov-b2n | 0.2762 | 0.795 | 2.04 | +0.62 % [+0.12, +1.10] 14/23 | ✓ |
| Chronos-2 cov-b1 | 0.2764 | 0.795 | 2.03 | +0.54 % [+0.05, +1.00] 12/23 | ✗ |
| TiRex ret5 | 0.2777 | 0.770 | 1.91 | +0.07 % [−0.50, +0.64] 10/23 | ✗ |
| B0v | 0.2779 | 0.782 | 1.97 | — | |
| TimesFM-2.5 ret5 | 0.2790 | 0.760 | 1.77 | −0.41 % [−1.00, +0.18] 6/23 | ✗ |
| TimesFM-2.5 level | 0.2795 | 0.765 | 1.93 | −0.60 % | ✗ |
| TiRex level | 0.2804 | 0.769 | 2.03 | −0.97 % | ✗ |
| Chronos-3-small level | 0.2836 | 0.837 | 2.59 | −2.21 % | ✗ |
| Chronos-2 level | 0.2852 | 0.774 | 1.94 | −2.72 % | ✗ |
| Chronos-3-base level | 0.2867 | 0.851 | 2.85 | −3.52 % | ✗ |

- **Registered verdicts:** 7 configurations beat B0v (raw; Holm + ≥ 60 % of days), all Chronos
  on returns or with covariates. **None beats B1 or B2n** under raw, frozen or rolling
  calibration; the best (Chronos-3-base with depth covariates) is 3.1 % behind B1, worse on
  23/23 days. The plan's "beat" claim fails; per the prereg we report the gap: zero-shot
  foundation models recover about half of B1's skill over the random walk, and only when handed
  order-book covariates.
- Price-level inputs lose to B0v for every model; 5 s returns are the right input.
- **Depth covariates help the foundation models too** (descriptive, paired day bootstrap):
  Chronos-3-small cov-b2n vs cov-b1 +0.366 % [+0.307, +0.429] 23/23; Chronos-2 +0.087 %
  [+0.022, +0.153] 18/23; Chronos-3-base cov-b2n vs ret5 +1.05 % 23/23. Larger and newer is better
  (Chronos-3-base vs small on ret5 +0.19 %, 20/23).
- TimesFM-2.5 covariates were not run: its covariate mode needs covariate values over the
  forecast horizon, which would be look-ahead here.

## 2026-12-13 · E11 — depth anatomy, placebo lags, eligibility at t (split R; prereg `2026-12-13-depth-anatomy.md`)
`experiments/e11_depth_anatomy.py` → `results/e11_depth_anatomy.json`. 372 951 test rows, 23 days;
part A per-day loss averaged over seeds 0–2 (E08 forecasts *averaged* into an ensemble instead;
the two estimands differ slightly: B2n vs B1 +0.214 % here, +0.236 % in E08).

**A. Which depth?**

| Contrast | Skill | 95 % | Days | Same-seed |
|---|---|---|---|---|
| B1T (touch-equivalent transforms) vs B1 | +0.053 % | [+0.036, +0.069] | 21/23 | +, +, + |
| B2-R (ranks 2–5, R group) vs B1 | +0.027 % | [+0.010, +0.042] | 17/23 | −0.011, +0.031, +0.061 % |
| B2-C (cumulative / band) vs B1 | +0.190 % | [+0.164, +0.216] | 23/23 | +, +, + |
| B2n vs B1 | +0.214 % | [+0.183, +0.243] | 23/23 | +, +, + |
| **B2n vs B1T** | **+0.161 %** | [+0.128, +0.189] | 22/23 | +, +, + |
| B2n vs B2-C | +0.024 % | [+0.008, +0.040] | 16/23 | +, +, + |

- **A1 holds:** depth beats a touch-equivalent feature set that gives B1 the same transforms of
  level 1. **A2 fails:** the rank-only group's interval excludes 0, but seed 0 is negative, which
  the registered rule forbids. Cumulative and band aggregates recover 89 % of B2n's gain over B1;
  individual ranks 2–5 recover 12 %. Caveat (GPT-6.3): the R group's n_ofi terms are normalised by
  top-5 size including level 1, and gaps reference level 1, so "ranks ≥ 2 alone" is not pure.

**B. Placebo lags** (seed 0): B2n vs depth lagged by L — 5 min +0.233 %, 1 h +0.243 %, 6 h
+0.259 %, 24 h +0.255 %, all 22–23/23 days. **P1 holds.** Lagged depth is worth nothing vs B1 at
≥ 1 h (+0.013 %, −0.003 %, +0.001 %) and only +0.022 % at 5 min: book state that helps at 5 s is
not persistent over minutes.

**C. Eligibility at t:** 374 369 eligible test rows, 0.38 % of them not E04-valid. B2ne vs B1e
(refitted on eligible rows) **+0.233 %** [+0.197, +0.269] 23/23. **E1 holds.** The forward-looking
E04 mask does not create the depth effect.

**Label defect found afterwards (GPT-6.3 audit).** "Label exists" was implemented as y non-null.
Near midnight the backward as-of label can take the day file's last quote instead of the mid at
t + 5 s. 20 of the 374 369 eligible test rows are affected (all excluded by the E04 mask); E11's
numbers are not rerun. `eligible_at_t` now also requires an update at or after t + 5 s in the
same file. **E12 amendment** (before any forward day was scored and before the E12 manifest
exists): the secondary eligible-at-t rows use this corrected definition. Primary E12 rows (E04
valid) are unchanged.

## 2026-12-13 · Audit round (GPT-6.3 and Opus, independent; briefs in `docs/review/`) — first fixes
GPT-6.3 (`docs/review/2026-12-13-audit-gpt-6.3.md`) reproduced all 18 E03 daily loss series to
< 2e−15 bp and found no horizon, unit, decile-order or cross-origin error. Findings acted on:
- **Missing registered cell.** The prereg implies 16 TSFM configurations; 15 were run (the
  cluster array omitted Chronos-3-base `cov-b1`; the "17" above counted B0v/B1/B2n wrongly). The
  cell is now submitted (completion after inspection, disclosed here). Chronos-2 `cov-b2n`'s
  Holm win vs B0v is marginal (tail 21/4000 passes .05/9, fails .05/10) and is not relied on.
- **Midnight label** fixed in `eligible_at_t` (see E11 entry; E12 amendment 1).
- **Flat price windows (verified, model behaviour).** 23 of 45 934 E03 test origins have a
  512 s level context with a single mid (21 on 2026-10-04 01:49–04:50 UTC, 2 on 10-10). They are
  genuine: in each window the book updated 3 700–4 700 times, level-1 sizes changed hundreds of
  times and 99–122 trades printed, with the spread pinned at one tick. Chronos-3-small on such a
  window returns deciles 0, 0, 0, +0.09, +2.2, +15, +31, +63, +148 bp, identically batched and
  solo; one tick of movement at the end shrinks the upper tail to +23 bp, and the same window
  centred at zero gives all-zero deciles. So Chronos-3 treats a constant positive series as
  one-sided (intermittent-demand-like) — a failure mode of zero-shot level inputs on
  tick-constrained prices, not a wrapper bug. Sensitivity (GPT-6.3, diagnostic only): zeroing
  forecasts on input-flat windows moves Chronos-3-base level from −3.52 % to −1.02 % vs B0v;
  return-input arms change by < 0.001 pp. Registered raw scores stand.

## 2026-12-13 · Audit round — merged verdict and plan
Opus (`docs/review/2026-12-13-audit-opus.md`) independently agrees with GPT-6.3: no bug changes a
conclusion (API calls, quantile order, horizon, units, alignment, fp32 all verified; cached
Chronos-3-small forecasts recomputed to 1.4e−6 bp). Shared findings:
- **The zero atom is the main handicap for zero-shot models.** 49 % of outcomes are exactly 0;
  B0v's train-fitted deciles q30–q70 are exactly 0, a continuous zero-shot forecaster has none.
  Snapping deciles within c·σ of 0 (c on calibration days) lifts every TSFM by 0.3–1.8 pp vs B0v
  (TimesFM ret5 −0.41 → +1.09 %, TiRex ret5 +0.07 → +1.20 %) but leaves the B1 gap (~2.6 pp).
  A σ-scaled Gaussian random walk scores −6.7 % vs B0v: B0v is not zero-shot.
- **Confounds in E03:** covariate arms use C = 128 steps, return arms 256; all TSFM inputs are
  5 s-sampled while B1/E14 see sub-second information.
- **No complementary information:** the best B1 + TSFM blend gains ≤ +0.011 %.
- **TimesFM covariates** are possible without look-ahead by passing covariates lagged one step
  as known-future values (the E03 entry's sentence above is wrong).
- **Paper:** not ready. No related work; missing simple published baselines (linear OFI /
  imbalance / microprice quantile regression, EWMA/HAR-scaled RW); order-dependent skill
  decomposition; stale text; confirmatory vs exploratory claims must be separated; E12 and the
  E14 main replication must finish first. Suggested framing (Opus): "controls change conclusions"
  — placebo, baseline recalibration, baseline strength vs perp lead, atom-aware TSFM verdicts —
  with E14 as the positive result once replicated.

Plan from this round: E15 simple published baselines (CPU); E16 foundation-model adaptation on
the Ferranti H100s (equal-information post-processing, matched context length, 1 s contexts,
lagged known-future covariates, Chronos-2 LoRA fine-tuning with a depth placebo), registered
before running; related-work section with verified citations; write-up rewrite after E12 and
E14 main.

## 2026-12-13 · E15 — simple published baselines (split R; descriptive, requested by the audit)
`experiments/e15_simple_baselines.py --split r` → `results/e15_simple_baselines_r.json`. Same
372 951 E08/E14 rows and 23 days; fitted on the 23 E08 fit days (linear QR early-stopped on the
last 5 train days); day-weighted pinball.

| Baseline | Pinball | Cov80 | Width80 | vs B0v | vs GBDT B1 |
|---|---|---|---|---|---|
| RW-Gauss (σ·Φ⁻¹, zero-shot) | 0.27075 | 0.779 | 1.88 | −2.04 % [−3.53, −0.91] 5/23 | −8.90 % |
| B0v (σ × train z-quantiles) | 0.26535 | 0.788 | 1.97 | — | −6.72 % |
| MP-RW (B0v + Stoikov micro-price offset) | 0.26536 | 0.789 | 1.97 | −0.006 % [−0.034, +0.014] | −6.73 % |
| HAR-RW (HAR-style |y| regression scale) | 0.26380 | 0.789 | 1.96 | +0.58 % [+0.47, +0.73] 23/23 | −6.10 % |
| LinQR (CKS OFI, imbalance, micro-price, flow, returns, spread) | 0.25829 | 0.791 | 1.78 | +2.66 % [+2.51, +2.82] 23/23 | −3.88 % |
| LinQR-B1 (linear QR on the 32 B1 features) | 0.25562 | 0.795 | 1.95 | +3.67 % [+3.42, +3.95] 23/23 | −2.81 % |
| GBDT B1 (E08 10-seed) | 0.24863 | 0.808 | 1.87 | +6.30 % | — |
| GBDT B2n | 0.24804 | 0.807 | 1.85 | +6.52 % | +0.236 % |

- The classic linear microstructure benchmark recovers 42 % of B1's skill over B0v; the same 32
  features in a linear model recover 58 %; nonlinearity (GBDT) is worth the remaining ~2.6 pp.
  The micro-price shift adds nothing at 5 s on BTC (one-tick spread almost always: the offset is
  ≤ 0.006 bp). HAR scaling adds +0.6 %.
- The Gaussian random walk loses 2 % to B0v: the empirical z-shape (zero atom, fat tails) is
  worth that much on these rows.
- Caveat: linear QR is fitted with full-batch Adam (3000 steps, early stopping every 100); it is a
  baseline, not a tuned model.

## 2026-12-13 · E12 frozen models committed (before any forward day is scored)
`experiments/e12_forward.py fit` → 270 model files (B1, B2n, B2n-p × 10 seeds × 9 deciles) fitted
on 2026-11-13 … 12-10 (early stopping on 12-06 … 12-10), 1 194 679 rows; SHA-256 manifest
`results/e12_models.json` committed here. Forward days from 2026-12-14 are scored only against
these hashes (prereg `2026-12-13-forward.md` + amendment 1).

## 2026-12-13 · E14 tier 0 follow-up — order-robust (Shapley) skill decomposition (exploratory)
`experiments/e14_shapley.py` → `results/e14_shapley.json`. Same rows and cached E08 10-seed
ensembles. Deciles are factored into width W, symmetric shape S, asymmetry A and median M; B0v
supplies every component not taken from the model; Shapley values average over all 24 orders.

| Share of full skill | W width | S sym. shape | A asymmetry | M median | W+S symmetric |
|---|---|---|---|---|---|
| B1 (+6.30 %) Shapley | 12.9 % | 29.3 % | 39.5 % | 18.3 % | **42.2 %** |
| B1 order W→S→A→M | 13.9 % | 25.5 % | 44.6 % | 16.0 % | 39.4 % |
| B1 order M→A→S→W | 13.0 % | 33.3 % | 31.4 % | 22.3 % | 46.3 % |
| B2n (+6.52 %) Shapley | 12.6 % | 29.5 % | 34.7 % | 23.3 % | 42.1 % |

- The audit's concern (order dependence) is real for individual layers — S and A move by
  ±7–8 pp with the order — but the headline survives: about **40–46 % symmetric (scale and
  activity), 54–60 % directional**, with width alone ~13 % in every order. Depth shifts skill
  from asymmetry towards the median (M 18 → 23 %).
- The write-up's "14 % / ~40 % / ~60 %" becomes: width 13 %, symmetric 42 % (Shapley; 39–46 %
  over orders), directional 58 %.

## 2026-12-13 · E15 — simple published baselines, main split (descriptive; crash period seen)
`experiments/e15_simple_baselines.py --split main` → `results/e15_simple_baselines_main.json`.
204 712 test rows, 12 days (Nov 29 – Dec 10); GBDT comparators = same-row 3-seed ensembles
(E14 main `fit_gbdt`).

| Baseline | Pinball | Cov80 | vs B0v | vs GBDT B1 |
|---|---|---|---|---|
| GBDT B2n | 1.00239 | 0.797 | +2.77 % | +0.001 % [−0.029, +0.046] 7/12 |
| GBDT B1 | 1.00240 | 0.796 | +2.77 % [+2.35, +3.46] 12/12 | — |
| RW-Gauss | 1.01804 | 0.766 | **+1.25 %** [+0.78, +1.49] 10/12 | −1.56 % |
| LinQR (OFI / micro-price) | 1.02978 | 0.799 | +0.11 % [−0.47, +1.03] 9/12 | −2.73 % |
| MP-RW | 1.03058 | 0.817 | +0.03 % | −2.81 % |
| B0v | 1.03091 | 0.817 | — | −2.85 % |
| HAR-RW | 1.03505 | 0.804 | −0.40 % | −3.26 % |
| LinQR-B1 | 1.05111 | 0.762 | −1.96 % [−4.20, +1.10] 8/12 | −4.86 % |

- In the crash period the train-fitted z-shape of B0v is miscalibrated (cov80 0.817, too wide):
  a zero-shot Gaussian random walk beats it by 1.25 %. The same ordering on split R was the
  reverse (−2.0 %). The random-walk baseline's ranking depends on regime.
- The linear baselines do not transfer to the crash period (LinQR ≈ B0v, LinQR-B1 −2 %), while
  GBDT B1 keeps +2.8 % on every day and beats every simple baseline by ≥ 1.6 %. Depth adds
  nothing here, as in E04 main.

## 2026-12-13 · E14 tier 2 — time-of-day control arms (split R; exploratory; 3 seeds)
`experiments/e14_seq.py` (tod arms: B1 features + sin/cos of time of day) → `results/e14_seq.json`.

| Contrast | Skill | 95 % | Days |
|---|---|---|---|
| hyb_full_tod vs hyb_L1_tod (depth, clock given) | +0.241 % | [+0.163, +0.316] | 19/23 |
| hyb_full_tod vs hyb_plac_tod (depth vs placebo, clock given) | +0.257 % | [+0.180, +0.332] | 18/23 |
| hyb_plac_tod vs hyb_L1_tod (placebo, clock given) | −0.016 % | [−0.051, +0.022] | 11/23 |
| hyb_L1_tod vs hyb_L1 (value of the clock) | +0.049 % | [+0.020, +0.076] | 16/23 |
| mlp_B1_tod vs mlp_B1 | +0.031 % | [−0.005, +0.068] | 16/23 |
| hyb_full_tod vs gbdt_B2n | +0.473 % | [+0.375, +0.573] | 23/23 |

- Giving the models the clock changes almost nothing (+0.03 … +0.05 %). The raw-book depth gain
  is unchanged with the clock supplied (+0.24 % vs touch, +0.26 % vs placebo), and the placebo
  is then neutral (−0.016 %, CI includes 0). The seed-0 hypothesis that yesterday's depth acts as
  a clock proxy is not needed: with 3 seeds the placebo never helped. The depth result does not
  depend on time-of-day information.
- Seed-ensemble growth visible in the log: the tod contrasts tighten from 1 to 3 seeds (e.g.
  hyb_L1_tod vs hyb_L1 −0.235 % → −0.067 % → +0.049 %); single-seed neural contrasts are not
  reliable at this effect size, which is why every neural claim uses ≥ 3 seeds.

## 2026-12-13 · E14 B3 — DeepLOB on the raw book (split R; exploratory; 3 seeds; Ferranti H100)
`experiments/e14_seq.py` arms dlob_* (DeepLOB conv/inception/LSTM, 40 book channels in DeepLOB
order + 4 flow channels before the LSTM, 9 non-crossing deciles, no hand features) →
`results/e14_seq.json`.

| Arm | Pinball | vs B0v | vs GBDT B1 |
|---|---|---|---|
| hyb_full (B1 MLP + raw-book transformer) | 0.24698 | +6.92 % | +0.663 % |
| gbdt_B2n | 0.24804 | +6.52 % | +0.236 % |
| gbdt_B1 | 0.24863 | +6.30 % | — |
| **dlob_full** | 0.24917 | +6.10 % [+5.87, +6.36] 23/23 | −0.216 % [−0.326, −0.107] 5/23 |
| dlob_plac (previous-day depth) | 0.24984 | +5.84 % | −0.488 % |
| dlob_touch (depth channels zeroed) | 0.25722 | +3.06 % | −3.456 % |

- **The published deep baseline B3 is not better than GBDT on hand features** (−0.22 % vs B1,
  −0.45 % vs B2n), consistent with Wang (2025) on Bybit BTC/USDT and with LOBCAST. The hybrid
  beats DeepLOB by +0.88 % [+0.78, +0.98] 23/23.
- **Depth vs placebo inside DeepLOB: +0.271 % [+0.200, +0.349] 22/23** — the fourth model family
  (GBDT +0.24 %, MLP +0.18 %, raw-book transformer +0.33 %, DeepLOB +0.27 %) with the same
  answer.
- **Removal ablation vs placebo, a methodological point.** Zeroing DeepLOB's depth channels costs
  3.13 % — ten times the placebo contrast — because a model whose convolutions are built across
  ten levels is broken, not merely deprived of information, when nine of them are zero. The
  placebo keeps the input distribution and only breaks the timing, so it measures information,
  not architecture damage. (For the transformer, removal and placebo agree: +0.25 % vs +0.33 %.)
  Removal ablations of depth in LOB deep-learning papers can therefore overstate depth's value.

## 2026-12-13 · E17 A/B — GBDT-setting and horizon ablations (split R; prereg `2026-12-13-ablations.md`)
`experiments/e17_ablations.py` (fits on a Ferranti CPU node) → `results/e17_ablations.json`.
Seeds 0–2, forecasts averaged; default = E08 seeds 0–2 (B2n vs B1 +0.223 % on this 3-seed basis).

**A. LightGBM's own settings — depth gain B2n vs B1 under each:**

| Setting | B2n vs B1 | Days | B1 vs default B1 |
|---|---|---|---|
| default (63 leaves, lr 0.1, min leaf 1000, bagging) | +0.223 % [+0.192, +0.252] | 23/23 | — |
| leaves15 | +0.063 % [+0.037, +0.091] | 20/23 | −0.360 % |
| leaves255 (min leaf 200) | +0.149 % [+0.121, +0.175] | 23/23 | −0.019 % |
| lr003 | +0.198 % [+0.167, +0.227] | 23/23 | **+0.057 %** |
| mdl100 | +0.199 % [+0.171, +0.224] | 23/23 | −0.062 % |
| mdl5000 | +0.200 % [+0.167, +0.229] | 23/23 | −0.039 % |
| nobag | +0.180 % [+0.155, +0.203] | 23/23 | −0.453 % |

- **R1 holds:** depth helps under every setting (lower bounds +0.04 … +0.19 %, 20–23/23 days).
  The increment shrinks with capacity (15 leaves: +0.06 %): depth's information is in
  interactions a small tree cannot use. The default is near-optimal; a lower learning rate is
  slightly better (+0.06 %) and leaves the depth gain unchanged. No setting reverses a conclusion.

**B. Horizon — clean, file-resolved labels at t + H; depth vs its previous-day placebo:**

| H | Zero share | B1 vs B0v | B2n vs B1 | **B2n vs B2n-p** | B2n-p vs B1 |
|---|---|---|---|---|---|
| 1 s | 81 % | +9.89 % | +0.102 % | **+0.111 %** [+0.078, +0.146] 21/23 | −0.009 % |
| 2 s | 70 % | +8.22 % | +0.119 % | **+0.172 %** [+0.144, +0.197] 23/23 | −0.053 % |
| 5 s (E08) | 49 % | +6.30 % | +0.236 % | **+0.240 %** 23/23 | −0.004 % |
| 10 s | 33 % | +4.22 % | +0.168 % | **+0.167 %** [+0.141, +0.192] 23/23 | +0.000 % |
| 30 s | 12 % | +1.68 % | +0.084 % | **+0.089 %** [+0.068, +0.113] 22/23 | −0.004 % |

- **R2 holds at every horizon.** The placebo is worth nothing at every H. Top-of-book skill decays
  monotonically with horizon (9.9 % → 1.7 %), while the depth increment is hump-shaped, peaking
  near 5 s: at 1–2 s the touch dominates (most outcomes are still zero), and by 30 s the book state
  at t has been overwritten. The *absolute* increment peaks near 5 s (the horizon fixed in the
  brief before any data); depth's *share* of B1's skill rises with horizon (1.1 % at 1 s, 3.8 % at
  5 s, 5.3 % at 30 s of a much smaller total).

## 2026-12-13 · E18 — day- vs row-weighted skill (descriptive) and write-up revision
`experiments/e18_weighting.py` → `results/e18_weighting.json`. Cached E08 10-seed ensembles,
split R, 372 951 rows, 23 days.

| Contrast | Day-weighted (reported) | Row-weighted | Difference |
|---|---|---|---|
| B1 vs B0v | +6.300 % | +6.272 % | −0.028 pp |
| B2n vs B0v | +6.521 % | +6.494 % | −0.027 pp |
| B2n vs B1 | +0.236 % | +0.237 % | +0.001 pp |
| B2n vs B2n-p | +0.240 % | +0.241 % | +0.001 pp |
| B2n-p vs B1 | −0.004 % | −0.004 % | +0.000 pp |

Weighting changes no conclusion. The write-up now states the weighting and each claim's status,
and is reorganised around the controls that changed conclusions (§5.1): E14 (hybrid, DeepLOB),
E15, E17 A/B, the Shapley decomposition and E09 main are folded in; the "pending" E11 bullets
are replaced by results. Model families are compared on one table (§4.3) and the depth contrast
across families on another (§4.4).

## 2026-12-13 · E03 — registered cell Chronos-3-base `cov-b1` added (split R; prereg `2026-12-12-tsfm-panel.md`)
The cell the audit found missing ran on Ferranti (job 540237_8). `e03_tsfm_panel.py score` now
covers all 16 registered configurations. Chronos-3-base cov-b1: +2.99 % [+2.65, +3.36] vs B0v
(Holm reject, 23/23); −3.34 % vs B1 and −3.47 % vs B2n (0/23 days each). **8 of 16
configurations beat B0v** (raw); none beats B1 or B2n under any calibration. Verdicts unchanged.

Descriptive input contrasts (`experiments/e03_contrasts.py` → `results/e03_contrasts.json`,
raw calibration, day bootstrap):

| Contrast | Skill | 95 % | Days |
|---|---|---|---|
| Chronos-3-small depth covariates vs top-of-book covariates | +0.366 % | [+0.307, +0.429] | 23/23 |
| **Chronos-3-base depth covariates vs top-of-book covariates** | **+0.253 %** | [+0.186, +0.319] | 21/23 |
| Chronos-2 depth vs top-of-book covariates | +0.087 % | [+0.025, +0.153] | 18/23 |
| Chronos-3-base top-of-book covariates vs returns only | +0.796 % | [+0.620, +1.012] | 22/23 |
| Chronos-3-base vs small, top-of-book covariates | +0.810 % | [+0.694, +0.958] | 23/23 |

The depth increment in the two Chronos-3 models (+0.25 %, +0.37 %) is the size GBDT finds
(+0.24 %), with no training on this data. There is no placebo arm for the zero-shot models; E16
adds one for the fine-tuned Chronos-2.

## 2026-12-13 · E14 main — registered replication of the raw-book models (crash period; prereg `2026-12-13-e14-main.md`)
`experiments/e14_seq.py --split main --arms` → `results/e14_seq_main.json` (the registered M1–M4
block and Holm step were added to `summarize()` before this scoring; they follow the prereg's
rules exactly). 204 712 test rows, 12 days (Nov 29 – Dec 10); every arm 3 seeds, quantiles
averaged; GBDT comparators 3 seeds on the same rows. Ferranti H100s; the MLP arms and the first
attempts at hyb_full s2, dlob_full s2 ran on node mlcbm002, whose CUDA failed to initialise, so
they ran on CPU. The MLP arms finished there (device does not change the model definition); the
two slow ones were cancelled and rerun on mlcbm011.

| Arm | Pinball | vs B0v | vs GBDT B1 |
|---|---|---|---|
| **hyb_full** | **1.00024** | +2.98 % | +0.215 % [+0.107, +0.372] 11/12 |
| hyb_L1 (depth zeroed) | 1.00035 | +2.97 % | +0.205 % |
| hyb_plac (previous-day depth) | 1.00131 | +2.87 % | +0.109 % |
| mlp_B1 | 1.00151 | +2.85 % | +0.089 % |
| gbdt_B2n | 1.00239 | +2.77 % | +0.001 % |
| gbdt_B1 | 1.00240 | +2.77 % | — |
| mlp_B2n | 1.00299 | +2.71 % | −0.059 % |
| dlob_full | 1.01060 | +1.97 % | −0.819 % [−1.103, −0.578] 0/12 |
| dlob_plac | 1.01289 | +1.75 % | −1.047 % |
| B0v | 1.03091 | — | −2.85 % |
| dlob_touch | 1.03187 | −0.09 % | −2.94 % |

**Registered verdicts** (pass = 95 % lower bound > 0 and better on ≥ 8/12 days; Holm over M1–M4):

| | Contrast | Skill | 95 % | Days | p (one-sided) | Pass | Holm |
|---|---|---|---|---|---|---|---|
| M1 | hyb_full vs hyb_plac (depth vs placebo) | +0.106 % | [−0.013, +0.208] | 10/12 | 0.045 | ✗ | ✗ |
| **M2** | **hyb_full vs gbdt_B2n** | **+0.214 %** | [+0.125, +0.339] | 12/12 | < 0.001 | ✓ | ✓ |
| **M3** | **hyb_L1 vs mlp_B1 (touch history)** | **+0.116 %** | [+0.020, +0.295] | 9/12 | 0.007 | ✓ | ✓ |
| M4 | hyb_full vs hyb_L1 (depth vs zeroed) | +0.010 % | [−0.024, +0.052] | 7/12 | 0.302 | ✗ | ✗ |

- **What replicates:** the raw-book hybrid is the best model in the crash period too, beating GBDT
  with depth on every day (M2), and the gain comes from raw top-of-book history (M3). Both effects
  are about half their split-R size (+0.43 % → +0.21 %; +0.52 % → +0.12 %), in a period where
  every model's skill over B0v is less than half as large (B1 +6.3 % → +2.8 %).
- **What does not:** depth inside the hybrid (M1, M4). This matches GBDT (B2n vs B1 +0.001 %) and
  E04 main: in the crash period depth adds nothing in any well-performing model. M1's point
  estimate is positive only because the placebo *hurts* (hyb_plac vs hyb_L1 −0.096 %, 1/12 days).
- **DeepLOB** is 0.82 % behind GBDT B1 on every day. Its depth-vs-placebo contrast is positive
  (+0.226 % [+0.083, +0.346], 10/12), but within a model that is far behind; zeroing its depth
  channels again costs far more (2.06 %) than the placebo contrast, as on split R.
- Reading: the raw-book sequence result (C3) now holds in two periods, the second one registered
  before fitting. The depth result (C2) remains calm-market only; E12 is the test that decides it.

## 2026-12-13 · E16 — foundation-model adaptation (split R; prereg `2026-12-13-tsfm-adapt.md`)
`experiments/e16_tsfm_adapt.py score` → `results/e16_tsfm_adapt.json`. E03's 45 934 sparse test
origins (23 days), 10 025 calibration origins; day-weighted raw pinball; LoRA arms are 3-seed
means, full fine-tuning one seed. Zero-shot runs on Ferranti H100s and the M4 Max; the TimesFM
run on CPU after the libomp fix. On these origins B1 is +6.13 % and B2n +6.24 % over B0v.

**Registered (pass = lower bound > 0 and ≥ 60 % of days; Holm over G2–G6):**

| | Contrast | Skill | 95 % | Days | Verdict |
|---|---|---|---|---|---|
| G2 | LoRA Chronos-2 cov-b2n vs zero-shot Chronos-2 cov-b2n | +0.154 % | [+0.130, +0.184] | 23/23 | ✓ (Holm) |
| G3 | LoRA cov-b2n vs LoRA with previous-day depth | +0.186 % | [+0.044, +0.320] | 14/23 | ✓ (Holm) |
| G4 | Chronos-3-base 1 s returns vs 5 s returns, same 640 s span | +0.314 % | [+0.056, +0.569] | 18/23 | ✓ (Holm) |
| G5 | Chronos-3-base known-future covariates vs past covariates | −4.535 % | [−4.963, −4.151] | 0/23 | ✗ |
| G6 | LoRA cov-b2n vs GBDT B1 | −5.700 % | [−6.269, −5.186] | 0/23 | ✗ |

**Descriptive:**
- *Adaptation helps a little and closes nothing.* LoRA adds +0.15–0.23 % to Chronos-2; full
  fine-tuning adds +0.70 % over LoRA (one seed) and reaches +1.47 % over B0v, still below
  zero-shot Chronos-3-base with covariates (+3.24 %) and 4.7 % below B1.
- *Depth after LoRA is a placebo artefact.* G3 passes, but LoRA with depth vs LoRA with top of
  book only is +0.015 % [−0.051, +0.081] (12/23): the real depth columns add nothing, and the
  previous-day depth columns *hurt*. A placebo contrast alone would have read as a depth gain;
  read together with the no-depth arm it is not. (Same pattern as M1 in E14 main.)
- *Context confound (audit):* at matched context (C = 128), covariates add +1.61 %
  (Chronos-3-base) and +1.41 % (Chronos-3-small) over returns alone, more than E03's unmatched
  +1.05 %; the shorter context costs Chronos-3-base 0.58 % on returns. The confound favoured
  the return-only arms, so E03 understated the covariate gain.
- *1 s inputs* help Chronos-3-base (+0.31 %, G4), and with depth covariates reach +3.49 % over
  B0v, the best foundation-model configuration (n.s. vs E03's 5 s cov-b2n, +0.26 %, 12/23).
- *Known-future pairing fails by overconfidence* (`experiments/e16_diag.py` →
  `results/e16_diag.json`, raw deciles). Chronos-3-base fcov-b2n has the most directional
  median of the arms checked (corr with y 0.092 vs 0.058 for cov-b2n and −0.001 for returns
  only), but its 80 % interval covers 0.70 of outcomes with width 1.27 bp (cov-b2n: 0.79,
  1.88 bp). Chronos-2 shows the same (0.74, 1.61 bp). Declaring the covariate known for the
  step makes the model treat it as explaining the step. The pairing is the correct predictive
  alignment (covariate at each return's start; value at t for the step), checked in code.
- TimesFM-2.5 at C = 128: −1.10 % vs B0v; TiRex −1.29 %.
- After the registered snapping (c chosen on calibration days), only B2n beats snapped B1 (G1).

Reading for C7: no adaptation we tried — LoRA, full fine-tuning, 1 s inputs, matched context,
known-future covariates — brings a foundation model within 2.6 % of the GBDT on top-of-book
features. The order-book covariates are where their skill comes from.

## 2026-12-13 · E19 registered; E12 scoring bug fixed before any forward day (amendment 2)
- **E19** (`docs/prereg/2026-12-13-forward-hybrid.md`, commit 5416b71, pushed before any E19 fit):
  forward test of the raw-book hybrid on E12's 28 days. H1 hyb_full vs E12 GBDT B2n, H2 hyb_L1 vs
  mlp_B1, H3 hyb_full vs hyb_plac; 5 seeds per arm, trained on E12's window (11-13 … 12-10).
  `e14_seq.py --split fwd` fits and saves weights and normalisation; `e19_forward.py` hashes and
  scores. Training rows: 1 194 679, the same count as E12's fit.
- **E12 bug.** `e12_forward.py score` compared the GBDT's z-deciles with y in bp (σ missing).
  Found by E19's dry run on training days; fixed and recorded as amendment 2 of the E12 prereg.
  No forward day had been scored, and the frozen models are unchanged.
- **macOS OpenMP.** LightGBM predicting in a process that has run torch segfaults, and torch
  segfaults if LightGBM's runtime loads first. E19 loads torch first and runs the GBDT
  comparators in a child process that never imports torch.

## 2026-12-13 · E14 tier 1 — GBDT training variants (split R; exploratory; 3 seeds)
`experiments/e14_gbdt.py` → `results/e14_gbdt.json` (local CPU). Same E08 rows and days;
baselines are E08 seeds 0–2 (B2n vs B1 +0.223 % on this basis).

| Contrast | Skill | 95 % | Days |
|---|---|---|---|
| σ-weighted training, B1w vs B1 | −0.020 % | [−0.055, +0.014] | 5/23 |
| σ-weighted training, B2nw vs B2n | −0.093 % | [−0.125, −0.064] | 3/23 |
| **hurdle hB1 vs B1** | **+0.232 %** | [+0.178, +0.303] | 23/23 |
| **hurdle hB2n vs B2n** | **+0.237 %** | [+0.184, +0.308] | 23/23 |
| hB2n vs hB1 (depth, hurdle) | +0.229 % | [+0.192, +0.262] | 23/23 |
| hB2n vs hB2n-p (depth vs placebo, hurdle) | +0.239 % | [+0.211, +0.266] | 23/23 |
| family dropout: real vs NaN depth, same model | +0.014 % | [+0.010, +0.019] | 22/23 |
| family dropout: real vs placebo depth, same model | +0.017 % | [+0.012, +0.022] | 22/23 |
| family dropout (real input) vs B2n | −0.244 % | [−0.275, −0.215] | 0/23 |

- **The zero atom, modelled exactly, is worth as much as depth.** A signed hurdle (LightGBM
  P(down, zero, up) plus separate |z| quantiles for each side, mixture CDF inverted to deciles)
  beats the plain quantile GBDT by +0.23 % with or without depth, on every day. Depth's gain is
  unchanged inside the hurdle model (+0.23 %, +0.24 % vs placebo).
- **σ-weighting** the training loss (which matches the scored bp pinball) does not help.
- **In-model masking understates a feature family.** One model trained on stacked copies with
  real, missing and placebo depth credits depth with +0.014–0.017 % when the input is switched,
  against +0.22 % from refitting with and without depth, and the shared model is 0.24 % worse
  than B2n. With DeepLOB, removal overstated depth tenfold; here masking inside one model
  understates it about fifteenfold. Only the refit with a placebo arm measures the information.

## 2026-12-13 · E19 frozen models committed (before any forward day exists)
20 models (hyb_full, hyb_L1, hyb_plac, mlp_B1 × seeds 0–4) fitted on Ferranti H100s (job 540834,
CUDA checked per task) on 2026-11-13 … 12-10; validation pinball 0.3548–0.3558 (z). SHA-256
manifest `results/e19_models.json` committed here; `e19_forward.py score` refuses changed files.
Dry run on training days 12-08 … 12-10 (pipeline check only): pinball GBDT B1 0.8052, B2n 0.8050,
hyb_full 0.8040, hyb_L1 0.8038, hyb_plac 0.8039, mlp_B1 0.8047.

## 2026-12-13 · E17 C — hybrid settings, and Holm over all registered E17 tests (split R; prereg `2026-12-13-ablations.md`)
`experiments/e17_ablations.py score` → `results/e17_ablations.json` (now also scores the hybrid
arms of `e14_seq.py`, 3 seeds each: seeds 0 and the T300 cells on Ferranti, seed 2 and seed 1's
other ten arms on the M4 Max). The Holm step over R1–R3 that the prereg asks for was not in the
first scorer; it is added here before reading R3, on one-sided day-bootstrap p-values (seed 0).

| Setting | R3: full vs depth zeroed | full vs default full | touch-only vs default | **touch-only vs mlp_B1** |
|---|---|---|---|---|
| default (T 100, d 64) | +0.245 % [+0.171, +0.308] 18/23 | — | — | +0.517 % |
| T 1 (last frame only) | +0.223 % [+0.193, +0.253] 23/23 | −0.073 % | −0.051 % | **+0.466 %** 23/23 |
| T 20 | +0.190 % [+0.151, +0.229] 22/23 | −0.025 % | +0.030 % | +0.547 % |
| T 300 | +0.207 % [+0.148, +0.267] 20/23 | +0.084 % | +0.122 % | +0.638 % |
| d 32 | +0.131 % [+0.102, +0.160] 21/23 | −0.035 % | +0.079 % | +0.596 % |
| d 128 | +0.286 % [+0.234, +0.338] 23/23 | −0.018 % | −0.059 % | +0.458 % |
| no trade channels | +0.116 % [+0.087, +0.147] 21/23 | −0.445 % | −0.316 % | +0.203 % |

- **R3 holds** under all six settings. **All 16 registered E17 tests** (R1 × 6 GBDT settings,
  R2 × 4 horizons, R3 × 6 hybrid settings) pass the rule and survive Holm (every p < 0.0003).
- **Correction to the E14 reading.** The hybrid's touch gain was described as "10 s of
  top-of-book history". A one-frame window (the 100 ms grid row at t: raw level offsets and sizes
  plus the last 100 ms of mid return, signed volume, trade count and book age) keeps +0.466 % of
  the +0.517 %, i.e. 90 %. History adds little at 10 s and about +0.12 % at 30 s. Zeroing the two
  100 ms trade channels removes 60 % of the gain, although B1 already has trade flow at 1, 5 and
  30 s. The gain is resolution of the current state, not sequence modelling. Write-up, README
  and ledger corrected; E19's H2 is unchanged (it tests hyb_L1 vs mlp_B1, whatever the source).

## 2026-12-13 · E03 — foundation-model single-series latency (descriptive)
`experiments/e03_tsfm_panel.py latency` → `results/e03_latency.json`. One series at a time (batch
1), 50 origins of 2026-10-04, first 5 discarded; M4 Max while a hybrid was training on its GPU, so
these are upper bounds. Devices from `valleycast.tsfm._device`: Chronos-2 on MPS; Chronos-3 and
TiRex on CPU (float64 paths).

| Configuration | p50 | p99 |
|---|---|---|
| Chronos-2, returns | 10.6 ms | 11.5 ms |
| Chronos-2, depth covariates | 14.7 ms | 16.0 ms |
| Chronos-3-small, returns | 94.6 ms | 109 ms |
| TiRex, returns | 171 ms | 230 ms |
| TimesFM-2.5, returns | 2 629 ms | 3 677 ms |

Against the C++ GBDT path (p99 203 µs, E05), the fastest foundation model is about 50× slower
per forecast; TimesFM-2.5 on this setup does not fit a 5 s cadence at all.

## 2026-12-13 · E25 pilot — attribution controls on day-ahead electricity prices (prereg `2026-12-13-xdomain-epf-pilot.md`)
`experiments/e25_epf_pilot.py` → `results/e25_epf_pilot.json`. Open EPF benchmark (NP, PJM, FR, BE,
DE; Zenodo 4624805, hashes in `data/xdomain/epf/SHA256SUMS`); last 728 days test, one fit per arm
(no rolling recalibration); GBDT (5 seeds) and per-hour Lasso; 2 families × 5 markets × 2 learners.

- **Registered go/no-go: "go" by rule 1** (8 of 10 market × family cells have a control that
  halves, doubles or reverses the removal value). **P4 fails, in the opposite direction:**
  Spearman −0.32 [−0.52, −0.10] between one learner's placebo–removal gap and the other learner's
  donor gain. The diagnostic does not transfer across learners here.
- **Why rule 1 fired (read before using the "go"):**
  - 8 of the 16 flip cells are the inference-time shuffle, which overstates removal in 17 of 20
    cells (e.g. DE PV+wind: removal +19–22 %, shuffle +39–41 %). This is the known
    permute-and-predict extrapolation (Hooker et al.), not a new finding.
  - Several of the others sit on removal values within ±1.5 % of zero, where a relative rule
    flips on noise. The rule had no interval requirement; that was a design flaw of the prereg.
- **The substantive finding: donor refits are often worse than removal.** In 38 of 80
  learner × family × donor cells the model refitted on a misaligned donor is significantly worse
  than the model without the family (Ĝ < 0, interval excludes 0); 8 are significantly positive.
  So the placebo contrast exceeded the removal contrast, which the population identity
  (`docs/method-note.md`) forbids. The excess is learner artefact: a misaligned covariate
  damages a one-shot model under the non-stationarity of these test years (example: NP GBDT
  with the load forecast, test MAE 8.1 in 2018 vs 4.2 without it, 1.52 vs 1.58 in 2017). Where
  this happens, "beats its placebo" can coexist with "worse than not using it" (FR Lasso
  generation forecast: removal −10.5 %, lag-1 placebo +7.1 %).
- **Same pattern as BTC row 7 of §5.1** (LoRA: depth beat its placebo, but not the no-depth
  arm). On BTC GBDT, Ĝ ≈ 0 (placebo vs no depth −0.004 %), so the BTC GBDT placebo
  contrasts are not inflated this way.
- **Detectability:** lag-1 and far donors are easy to tell from the aligned family (AUC
  0.63–0.86); lag-7 and lag-364 are hard (0.42–0.71, mostly ≈ 0.5). Low AUC did not imply a
  clean placebo (seasonal donors carry information, as the method note predicts).
- **Caveats:** one fit for two test years. Base models are weak against the published
  daily-recalibrated LEAR/DNN benchmarks, and covariates often *hurt* (13 of 20 removal values
  ≤ +1.5 %). A rerun with rolling recalibration and an interval-based rule needs its own
  pre-registration before any claim.
- **Reading:** the cross-domain "go" is not earned on substance. What transfers is a
  protocol rule: always report the placebo **and** removal contrasts with Ĝ; a negative Ĝ
  flags a learner artefact that makes the placebo overstate.

## 2026-12-13 · E20 — attribution audit within one learner (prereg `2026-12-13-attribution-audit.md`)
`experiments/e20_attribution.py` → `results/e20_attribution.json`; donor gain from
`experiments/e20_ghat.py` → `results/e20_ghat.json`. GBDT, split R, train Sep 2–28 for every arm,
seeds 0–2, 23 test days, 372 951 test rows identical across arms (asserted). 39 fits, 8975 s.

Value of each family (skill of full B2n over the arm; day-bootstrap 95 % interval; days better):

| Family | Removal | Lag-1 placebo | Lag-2 placebo | State-matched donor |
|---|---|---|---|---|
| depth (34) | +0.216 % [+0.181, +0.247] 23/23 | +0.212 % [+0.188, +0.235] 23/23 | +0.196 % [+0.169, +0.220] 23/23 | +0.210 % [+0.184, +0.235] 23/23 |
| touch (14) | −0.079 % [−0.145, −0.018] 8/23 | −0.071 % [−0.136, −0.011] 8/23 | −0.066 % [−0.130, −0.006] 8/23 | −0.070 % [−0.134, −0.010] 8/23 |
| trades (9) | +0.274 % [+0.226, +0.323] 23/23 | +0.249 % [+0.203, +0.293] 23/23 | +0.265 % [+0.224, +0.306] 23/23 | +0.277 % [+0.231, +0.323] 23/23 |

- **H2 (primary) passes:** full vs state-matched depth +0.210 %, 23/23 days, all three seeds
  positive, Holm-rejected. Depth's value is not a by-product of breaking its link to the market
  state (volatility, trade count, L1 imbalance, spread). Every row found a donor in its fine
  stratum (fallback rate 0).
- **H3 passes:** full vs state-matched trades +0.277 %, 23/23, Holm-rejected.
- **H1 (power) fails.** Full vs lag-1 touch −0.071 %: the touch family is not worth anything once
  depth, trades, returns and volatility are in the model; removing it *helps* by 0.08 % (8/23
  days). The prereg reads an H1 failure as "the placebo has no power". The same run contradicts
  that reading: the same placebo detects depth and trades on 23/23 days, and for touch it agrees
  with removal to within 0.01 %. The registered positive control was badly chosen (touch is
  redundant given the depth aggregates, which contain level 1). H1 is still recorded as failed;
  no other positive control is substituted after the fact.
- **Write-up rule:** |match − lag1| / lag1 for depth = 0.8 % (< 25 %), so the write-up reports the
  previous-day and state-matched nulls as agreeing.
- **Size: fails for depth, holds for touch and trades.** Lag-1 vs lag-2 depth −0.016 %
  [−0.025, −0.007] (7/23 days; the seed × day interval [−0.038, +0.009] contains 0). Per the prereg,
  the previous-day placebo is not an exactly clean null for depth: a two-day-old donor is
  0.016 % less harmful than yesterday's. The effect is 7 % of the depth value and does not change
  any depth conclusion; touch +0.005 % [−0.003, +0.014], trades +0.017 % [−0.002, +0.034].
- **Donor gain Ĝ = 1 − L(donor)/L(removal) (descriptive):** |Ĝ| ≤ 0.026 % in all 9 cells; as a
  share of the removal value, depth 2 % / 9 % / 3 % (lag1 / lag2 / match), trades 9 % / 3 % / −1 %.
  Only depth lag-2 (+0.020 % [+0.009, +0.031]) and touch lag-2 (−0.013 % [−0.025, −0.002]) exclude
  0 on the day bootstrap, and no cell does on the seed × day interval. The GBDT refit neither
  extracts nor suffers from misaligned donors: on BTC at 5 s, removal, placebo and matched
  placebo measure the same thing.
- **Detectability does not predict Ĝ.** A classifier separates aligned from donor rows almost
  perfectly (AUC: depth lag1 0.996, match 0.980; touch 0.997, 0.996; trades 0.944, 0.911), yet
  Ĝ ≈ 0. In E25 (EPF) low-AUC seasonal donors still carried information and high-AUC lag-1
  donors damaged fits. Donor AUC is not a usable diagnostic in either direction; Ĝ is.
- **Reading:** the referee objection the audit was built for (the placebo handicaps the model by
  breaking state dependence) is answered for depth and trades: the matched null gives the same
  value. The contrast with E25 is the cross-domain result: with ~1 M rows and a family the
  learner can ignore, Ĝ ≈ 0 and removal is safe; with ~1–2 k daily rows under drift (EPF), Ĝ is
  often significantly negative and the placebo overstates. Which control is safe depends on the
  learner–data regime, and Ĝ measures it.

## 2026-12-14 · E26a — supervised multi-symbol pretraining of the hybrid encoder (prereg `2026-12-14-e26a-multisymbol-pretrain.md`)
`experiments/e26_pretrain.py` → `results/e26_pretrain.json`. Split R, E14 `hyb_full` fine-tuning
(B1 + causal transformer, all channels), encoder pretrained with the decile loss on z for 8000
steps × 512 windows on the fitting days Sep 1–23 only; one encoder per seed (0–2); M4 Max (MPS).
Reference `hyb_full` = cached E14 seeds 0–2 (no pretraining). 3-seed ensembles, 23 test days.

| Comparison | Skill | 95 % interval | Days better |
|---|---|---|---|
| **P1** sup4 (BTC+ETH+SOL+DOGE) vs sup1 (BTC) | +0.113 % | [+0.067, +0.166] | 20/23 — **pass, Holm** |
| **P2** sup4 vs no pretraining | −0.008 % | [−0.042, +0.032] | 11/23 — fail |
| sup1 vs no pretraining | −0.121 % | [−0.163, −0.079] | 5/23 |
| sup3x (ETH+SOL+DOGE, no BTC) vs no pretraining | +0.167 % | [+0.141, +0.196] | 23/23 |
| sup3x vs sup4 | +0.175 % | [+0.143, +0.207] | 22/23 |
| sup3x vs GBDT B2n | +0.594 % | [+0.515, +0.678] | 23/23 |
| no pretraining vs GBDT B2n (E14) | +0.428 % | [+0.353, +0.501] | 23/23 |

Per-seed test pinball (z): none 0.24730 / 0.24801 / 0.24773; sup1 0.24826 / 0.24788 / 0.24768;
sup4 0.24763 / 0.24784 / 0.24770; sup3x 0.24676 / 0.24720 / 0.24744 (each sup3x seed beats the
same seed without pretraining).

- **Registered outcome:** P1 passes, P2 fails; the registered decision is "run the scaling arm".
- **What P1 means:** pretraining on BTC alone *hurts* (−0.12 %); adding three other symbols
  only undoes that harm. P1 is "more symbols beat BTC-only pretraining", not "pretraining helps".
- **The descriptive arm is the finding:** pretraining on the three other symbols, with no BTC
  at all, improves the BTC hybrid by +0.17 % on every test day, every seed, and makes it the best
  model on split R (+0.59 % over GBDT with depth). The more BTC in the pretraining mix, the worse
  (none of BTC > 1/4 BTC > all BTC). The likeliest mechanism is double use of the fitting days:
  the BTC share of pretraining fits the same rows that fine-tuning fits again, and early
  stopping on Sep 24–28 does not undo it. Cross-symbol data acts as transfer plus regulariser.
  This is a hypothesis, not tested here.
- **Caveats:** sup3x was a descriptive arm, so its result is exploratory. Split R has served many
  decisions. The no-pretraining reference was fitted earlier (E14), not in this run; a same-run
  refit is part of the next design. The sup3x seed-0 pretraining was killed at step 6000 by
  memory pressure and rerun from step 0 (same seed, same code) before any sup3x forecast existed.
- **Next (E26b, to be registered):** scaling with the target symbol excluded from pretraining.
  Primary: pretrained on N other symbols vs no pretraining (refit in the same run), N ∈ {3, 15}.
  A control arm pretrains on BTC from days *before* the fitting window, to separate "double use
  of the fitting days" from "other symbols carry transferable structure". Confirmation on the
  main split and in the forward test (E19-style frozen models).

## 2026-12-14 · E26b — target-excluded pretraining: scaling and mechanism (prereg `2026-12-14-e26b-target-excluded-pretrain.md`)
`experiments/e26_data.py`, `experiments/e26_pretrain.py score_b` → `results/e26b_pretrain.json`.
Split R, E26a settings, 3 seeds, M4 Max. The same-run reference `hyb_none` (no pretraining,
refitted today) is **bit-identical** to the E14 `hyb_full` forecasts (max abs difference 0 on all
three seeds): MPS training is deterministic here, so earlier E14 references are reproducible.

| Test | Skill | 95 % interval | Days better | |
|---|---|---|---|---|
| **Q1** 15 non-BTC symbols vs none | +0.074 % | [+0.048, +0.104] | 20/23 | pass, Holm |
| **Q2** ETH+SOL+DOGE vs none | +0.167 % | [+0.141, +0.196] | 23/23 | pass, Holm |
| **Q3** 15 symbols vs 3 | −0.093 % | [−0.121, −0.065] | 3/23 | fail |
| M1 BTC Aug 8–30 vs none | +0.054 % | [+0.024, +0.088] | 15/23 | pass |
| M2 ETH+SOL+DOGE vs BTC Aug 8–30 | +0.113 % | [+0.082, +0.144] | 21/23 | pass |
| M3 15 symbols vs BTC Aug 8–30 | +0.020 % | [−0.007, +0.045] | 14/23 | fail |

vs GBDT B2n: none +0.428 %, BTC-early +0.481 %, 15 symbols +0.502 %, ETH+SOL+DOGE +0.594 %
(all 23/23).

- **Registered decision: E26c** (Q1 and Q2 pass with Holm). E26a's descriptive result
  replicates against a same-run reference, and a second target-excluded set also helps.
- **Mechanism, by the reading fixed in the prereg:** M1 passes (pretraining on BTC rows that are
  not the fine-tuning rows helps a little, so E26a's BTC-only harm was double use of the fitting
  days) and M2 passes (ETH+SOL+DOGE beat extra BTC days by +0.11 %), so the three large pairs carry
  transferable information beyond more BTC data.
- **No scaling in N at fixed compute.** 15 symbols are worse than 3 and no better than extra BTC
  days. The 12 added pairs are smaller, thinner and often large-tick (HYPE 0.01 at ~$40, DATA,
  VVV), and at 8000 steps each symbol gets a fifth of the samples. What transfers looks like
  *similar microstructure* (liquid, small-tick), not *more symbols*. Untested hypothesis: weight
  or select pretraining symbols by relative tick size and liquidity.
- **Paper framing this supports:** "pretraining on other assets helps a 5 s BTC forecaster, the
  target's own fitting rows hurt, and symbol similarity matters more than symbol count", with
  the attribution controls (same-run reference, earlier-days control) that make it readable.

## 2026-12-14 · E26c — confirmation of target-excluded pretraining (prereg `2026-12-14-e26c-pretrain-confirm.md`)
`experiments/e26_data.py --set e26c`, `experiments/e26_pretrain.py --split main|fwd`,
`experiments/e26_forward.py`. ETH+SOL+DOGE pretraining (E26a `sup3x` recipe) on each split's own
fitting days, M4 Max.

**Part A, crash period (split main, 12 test days, 3 seeds) → `results/e26c_main.json`:**

| Comparison | Skill | 95 % interval | Days better |
|---|---|---|---|
| **A1** sup3x vs none (same machine) | −0.034 % | [−0.067, +0.010] | 4/12 — **fail** |
| none vs cached E14-main `hyb_full` (CUDA) | −0.005 % | [−0.031, +0.019] | 4/12 |
| sup3x vs GBDT B2n | +0.175 % | [+0.082, +0.311] | 10/12 |
| none vs GBDT B2n | +0.208 % | [+0.135, +0.322] | 12/12 |

- **A1 fails.** In the crash period, the +0.17 % split-R gain from pretraining on ETH, SOL and
  DOGE is gone (point estimate slightly negative, interval contains 0). This is the same period
  in which depth adds nothing (§4.2) and 5 s volatility is about four times higher. Per the
  prereg, unless the forward test (F1) passes, target-excluded pretraining is reported as a
  split-R (calm-market) finding only.
- **Part B, forward:** 10 frozen models (sup3x, none × seeds 0–4) and 5 encoders hashed in
  `results/e26c_models.json` (commit 0a6a197, 2026-12-14 10:21 UTC, before the window opens on
  2026-12-15 UTC). Validation pinball: sup3x 0.35509–0.35533, none 0.35491–0.35533. Scorer
  dry-run on training days passes (pipeline check only). F1/F2 verdict after 28 certified days.
