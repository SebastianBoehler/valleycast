# Pre-registration: E20 — attribution audit within one learner (GBDT, split R)

Registered 2026-12-13, before any E20 fit. Source of the idea:
`docs/review/2026-12-13-novelty-synthesis.md` (addition 1). Script: `experiments/e20_attribution.py`.

## Question
Our placebo (a feature family copied from the previous day at the same time of day) tests a
*marginal* timing null. A referee can object that the donor breaks the family's dependence on
today's market state, so the model fitted on placebo inputs is handicapped and the "real" family
looks better than it is. Does the family's value survive a *state-matched* null, and do the
placebos behave as nulls (size) and detect a family we know is informative (power)?

## Data and settings
- Split R, E04 features, origins, validity mask, target z = y/σ, LightGBM settings of `gbdt.PARAMS`,
  nine deciles, validation on the last 5 train days. Seeds 0, 1, 2 for every arm.
- Training days Sep 2–28 for **every** arm (Sep 1 is dropped because its lag-2 donor does not
  exist), so all arms see the same training rows. Test rows: the 23 R test days, identical
  across arms (asserted).

## Families
- **depth** D: B2n minus B1 (34 features).
- **touch** T: `spread_ticks, l1_imb, l1_log_bid, l1_log_ask, book_age_ms`, `ofi0_*`,
  `l1_bid_chg_*`, `l1_ask_chg_*` (14).
- **trades** F: `tsv_*, tv_*, tn_*` (9).
- Always real: returns, `rv_*`, `moves_*`.

## Arms (each refit; "full" = B2n with all families real)
For each family X:
- `rem-X`: X removed;
- `lag1-X`: X from the previous calendar day, same time of day (the existing placebo);
- `lag2-X`: X from two days earlier, same time of day;
- `match-X`: X from a random row of the previous day in the same **state stratum**. Strata are
  quantile bins fixed on training days of the matching variables not in X, chosen from
  `rv_30s` (quintiles), `tn_5s` (terciles), `l1_imb` (terciles), `spread_ticks` (1 vs > 1).
  For depth all four variables are used; for touch only `rv_30s, tn_5s`; for trades
  `rv_30s, l1_imb, spread_ticks`. Empty stratum → fall back to the `rv_30s` quintile, then to any
  row; fallback rates are reported. Donor draws use seed 0. Donors are earlier days only, so
  no arm uses data after the origin.

## Hypotheses and decision rules
Contrast skill = 1 − loss(a)/loss(b), per-day loss averaged over seeds, day bootstrap (4000
draws, seed 0), plus the seed × day interval of E08. "Pass" = lower 95 % bound > 0, better on
≥ 60 % of days, and all three same-seed skills positive.
- **H1 (power):** full vs `lag1-touch` passes.
- **H2 (primary):** full vs `match-depth` passes.
- **H3:** full vs `match-trades` passes.
- H1–H3 are one family; Holm at 5 % on one-sided day-bootstrap p-values.
- **S (size, three checks):** `lag1-X` vs `lag2-X`. Expected: 95 % interval contains 0. A
  failure is reported as evidence that the previous-day placebo is not a clean null for X.

## Descriptive (no verdict)
- For each X: value under removal, `lag1`, `lag2`, `match` (full vs each), and the ratio
  removal / match.
- **Decision rule for the write-up:** if |match-depth − lag1-depth| > 25 % of lag1-depth, the
  method section reports the state-matched null as primary and says the previous-day placebo
  was biased; otherwise it reports both as agreeing.
- **Donor detectability:** for X ∈ {depth, touch, trades} and donor ∈ {lag1, match}, a binary
  LightGBM (seed 0; 300 k training rows, half real, half donor, from Sep 2–23) separates
  aligned from donor rows given all B2n inputs; AUC on the R test days. AUC near 0.5 means the
  donor is indistinguishable from the real family given the market state.

## What would change conclusions
- H2 fails: depth's value is a by-product of breaking its dependence on state; the depth claim
  is withdrawn as a timing claim.
- H1 fails: the placebo has no power and every "placebo null" in the paper is uninformative.
- Any S check fails: the previous-day placebo is not a valid null for that family.
