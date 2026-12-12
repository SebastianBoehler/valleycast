# Review synthesis, 2026-12-12

Two independent referees reviewed the project as a full paper, not a preprint:
- GPT-6.3: [2026-12-12-gpt-6.3.md](2026-12-12-gpt-6.3.md)
- Fable 5.2: [2026-12-12-fable.md](2026-12-12-fable.md)

Both worked from the brief [brief.md](brief.md) at commit c8196d7.

## Verdicts
Both reject the paper as it stands.
- **GPT-6.3:** "weak" with corrections alone. Accept-level at ICAIF or an empirical-finance venue
  if feed timing is separated from cross-market prediction and the result replicates
  independently.
- **Fable:** workshop-level at ICAIF today. Accept at ICAIF and borderline-to-accept at NeurIPS
  D&B with a multi-asset negative-control benchmark plus a skill decomposition.

Both agree on the novelty audit. Top-of-book predictability is known: Cont–Kukanov–Stoikov,
Kolm–Turiel–Westray, and Wang 2025 on the *same* Bybit BTC/USDT data. "Depth adds little" is
incremental: Cao–Hansch–Wang, Xu–Gould–Howison, Cont–Cucuringu–Zhang. Zero-shot TSFMs failing on
returns is expected. The C++ engine is engineering. The one element neither referee found
elsewhere in LOB forecasting is the **time-shifted placebo with pre-registered decision rules**.

## Defects found (all confirmed in code)
| Defect | Effect | Status |
|---|---|---|
| `gbdt.shift_by_day` was cyclic within a partition | The first train day got the last train (validation) day; the first test day got the last test day | **Fixed.** Donor is the previous calendar day across partition boundaries, never wrapping. E04 placebo numbers are superseded by E08 |
| E07 placebo copied P wholesale | Mixed features (basis, perp−spot return, vol ratio) also carried the shifted *spot* leg | **Fixed before any E07 result** (prereg amendment 1): P is recomputed from the previous day's perp stream against today's spot |
| E07 `max_delay_ms_passing` checked only B1P vs B1 | The delay curve had no control | **Fixed.** One placebo per delay; both comparisons must pass |
| E03 `holm_lower` was not a step-down | Family-wise error not controlled | **Fixed.** Proper Holm rejection plus separate Bonferroni bounds |
| Validity mask uses bad events in [t, t+5 s] | Retrospective row selection | Partly addressed: E01 relaxed-mask rescoring. **Open:** refit with eligibility at t only |
| No seed variance | +0.146 % is the size of the truncation-induced loss changes | **E08 A:** 10 seeds, seed × day bootstrap |
| +6.25 % may be mostly scale | Fable: median MAE improves only 1.2 % | **E08 B:** B0s, B1-scale and B1-loc decomposition |
| Stale-quote catch-up | 100 ms conflation; trades after the last push | **E08 C:** late target t+250 ms → t+5 s, book-age buckets |
| Days treated as iid | Volatility clusters | **E08:** consecutive-day block bootstrap |
| 200 ms spacing at the phase wraparound | Overlapping labels | Open, minor |

## The ten questions, merged
1. **What does B1 predict: scale or direction?** E08 B.
2. **Is the 5 s skill stale-quote catch-up?** E08 C.
3. **Is +0.146 % above training noise?** E08 A.
4. **Is the placebo the right null?** Partly addressed. Within-day lags and stratified
   conditional permutation are still open.
5. **Does depth add beyond touch transformations?** For example, `cum_imb_l2` contains level 1.
   Open: ablate ranks 2–10 vs bands vs touch-equivalent features.
6. **Perp lead vs clock offset.** E07 (amended) gives a delay curve with per-delay placebos.
   Needs the reverse direction (spot → perp). Fully settling it needs receive-time capture.
7. **Does P add after spot depth?** B2nP vs B2n is now in E07.
8. **Does anything hold off BTC/Bybit?** Needs more assets. Bybit archives for other symbols are
   public, so this is CPU-only.
9. **Are the pre-registrations credible?** All commits are local and minutes apart. Needs an
   externally timestamped registration (signed tag pushed to GitHub, or OSF) **before** a
   forward window.
10. **What is the economic value?** Open: markouts or interval width at fixed coverage. Profit
    claims only with fills, fees and queue assumptions.

## Recommended paper
The referees' paths converge. The strongest paper combines Fable's Path A + D with GPT's Path 1:

> **What survives the controls? Decomposing short-horizon order-book forecast skill into scale,
> staleness, depth and cross-market timing on public crypto archives.**

- **Contribution 1 (method):** a negative-control protocol for LOB feature and architecture
  claims. It combines time-shifted placebos per feature family and per delay, seed × day
  inference and pre-registered rules. It comes with a worked case where it overturned a
  "significant" depth gain (E02).
- **Contribution 2 (finding):** a skill decomposition: how much of the skill over a
  volatility-scaled random walk is conditional scale, feed staleness, signed top-of-book state,
  depth, and off-venue (perp) information. The decomposition is resolved by delay and replicated
  across assets and tick sizes.
- **Contribution 3 (resource):** evaluator, manifests, origin IDs and exclusion reasons, a
  bit-exact replay engine, and a frozen forward window registered with an external timestamp.

**Do not headline** +6.25 %, "depth helps in calm markets", the engine, or TSFM losses.

### What this needs beyond the current repo
- **CPU only, can start now:**
  - E08 and the amended E07 (running).
  - Reverse-direction E07b.
  - Touch-equivalent ablation (Q5).
  - Eligibility-at-t refit.
  - Within-day placebo lags.
  - Three or more additional Bybit symbols across tick sizes, ideally ETHUSDT, SOLUSDT and two
    large-tick alts.
- **GPU (deferred):** DeepLOB, TLOB or MLPLOB under the same protocol, so the "architecture
  gains vs placebo" claim covers deep models.
- **User decisions:**
  - Externally timestamped forward registration (push a signed tag, then wait for fresh days).
  - Optional receive-time capture (a small VM near Bybit's matching engine for 2+ weeks) to
    turn the perp-lead curve from "exchange-stamp" into "arrival" evidence.
