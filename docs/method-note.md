# What does a placebo refit estimate? (draft method note, 2026-12-13)

Status: derivation only. Nothing here is a new empirical result. E20 tests the diagnostics.

## Setup
Target Y, other inputs W, a feature family X, and a donor copy X̃ (e.g. X from the previous day at
the same time of day). S is a strictly proper scoring rule (pinball loss for quantiles, squared loss
for means). For any input set V, let R(V) be the Bayes risk: the expected score of the best forecast
of Y given V. Then:
- the removal gain is Δ_rem = R(W) − R(W, X);
- the placebo gain is Δ_plac = R(W, X̃) − R(W, X);
- the donor's own gain over omission is G(X̃) = R(W) − R(W, X̃) ≥ 0.

## Identity
Δ_plac = Δ_rem − G(X̃), exactly, for every proper scoring rule.

So in the population:
1. The placebo contrast never exceeds the removal contrast.
2. They are equal iff the donor adds no information about Y given W: G(X̃) = 0, i.e. the
   donor is conditionally uninformative.
3. A seasonal donor that repeats the signal (a perfectly periodic X shifted by one period) has
   G(X̃) = Δ_rem, and the placebo contrast is 0 even though X is informative. Placebos must use lags
   off the family's dominant periods. Check: placebo-vs-placebo at two lags (E20 "size").

## Finite learners
A fitted learner adds a learner term to each risk: R̂(V) = R(V) + ε(V), where ε depends on the
architecture, optimisation and the input distribution. Then

  Δ̂_rem − Δ̂_plac = G(X̃) + [ε(W) − ε(W, X̃)].

On fitted losses this identity is just algebra: Δ̂_rem − Δ̂_plac = L̂(rem) − L̂(plac). One learner
alone cannot separate G(X̃) from the learner term. The separation needs a second learner whose
removal operator is clean (trees, the Lasso), or a placebo-vs-placebo check.

When G(X̃) ≈ 0, a gap between removal and placebo measures **learner artefact**: how much the
model is damaged by the removal operator itself, not information. In DeepLOB, removal costs
3.13 % and the placebo 0.271 %. GBDT's placebo-vs-removal contrast (−0.004 %) bounds G(X̃) near 0
on the same rows, so most of the 2.86 % gap is DeepLOB's architecture artefact from zeroed
channels (a cross-learner argument; E20 makes it within-learner for GBDT).

## When the placebo identifies conditional information value
If (i) G(X̃) = 0 and (ii) (W, X̃) has the same distribution as (W, X), then a learner fitted on
(W, X̃) faces the same input distribution as one fitted on (W, X), and ε(W, X̃) = ε(W, X) for
learners whose error depends on the input law. Then Δ̂_plac estimates Δ_rem with no removal
artefact. Condition (ii) is the knockoff-style exchangeability requirement without its swap
condition. Both conditions are testable:
- **(i)** placebo vs placebo at two lags, and placebo vs removal in a learner with a clean removal
  operator (trees);
- **(ii)** donor detectability: the AUC of a classifier that separates (W, X) from (W, X̃). AUC near
  0.5 supports (ii). The state-matched donor of E20 is built to lower this AUC.

## In-model masking
A single model trained on a mixture of real and masked X is a compromise between both input
regimes. Switching X off at test time measures the compromise model's sensitivity, not Δ_rem.
Masking estimates are therefore not comparable with refit contrasts. In our case masking gave
0.014–0.017 % against a refit placebo of 0.22 %.

## What this buys the paper
A three-term decomposition (information, donor leakage, learner artefact) with two diagnostics
that can be computed on any forecasting task. The cross-domain question is whether those
diagnostics predict where removal and placebo disagree.
