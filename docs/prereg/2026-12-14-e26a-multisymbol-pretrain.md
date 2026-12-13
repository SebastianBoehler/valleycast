# Pre-registration: E26a — does multi-symbol pretraining help the BTC 5 s hybrid? (pilot)

Registered 2026-12-14, before any E26a pretraining or fit. Proposal: `docs/plan.md` (E26).
Script: `experiments/e26_pretrain.py`. Exploratory pilot that gates the E26 scaling arm.

## Question
E14 found that self-supervised pretraining of the hybrid's sequence encoder on BTC alone did not
help (masked −0.11 %, causal −0.02 % vs no pretraining). Does **supervised** pretraining of the
encoder on more symbols help, at a fixed compute budget? The comparison of interest is
BTC+ETH+SOL+DOGE against BTC only, same steps, same batch, same schedule: more varied data,
same compute.

## Data
- Pretraining origins: E10 training rows (`data/features/e10/<sym>/train/`, every 2.1 s,
  E10 validity mask, `y` not null) on the split-R **fitting days** Sep 1–23, for BTCUSDT,
  ETHUSDT, SOLUSDT, DOGEUSDT. No pretraining row is on a validation (Sep 24–28), calibration or
  test day of any symbol. ADAUSDT (large tick, where depth reverses in E10) is excluded.
- Inputs: the E14 100 ms raw grid (`valleycast.seqdata`, 44 channels, window T = 100 steps
  ending at the origin, ts ≤ t). Each symbol is standardised with its own channel means and
  standard deviations from its own fitting days (same subsampling as E14's `Grid`). Windows may
  reach into the previous calendar day (Aug 31 grid for Sep 1).
- Target: z = y / σ with σ from `add_sigma` per symbol, clipped to ±50.

## Pretraining (per seed 0, 1, 2; one encoder per seed and arm)
Network: E14 `Enc` (d 64, 3 layers, 4 heads) + a decile head on the last step (non-crossing,
as in E14 `Net`), pinball loss on z. AdamW, lr 1e-3 cosine to 0, weight decay 1e-4, batch 512,
**8000 steps** for every arm. Symbols are sampled with equal probability per batch row.
- `sup1`: BTC only. `sup4`: BTC, ETH, SOL, DOGE. `sup3x`: ETH, SOL, DOGE (no BTC; descriptive).

## Fine-tuning and scoring
Exactly E14 `hyb_full` (B1 tabular branch + causal transformer over all channels; E08 rows;
fit Sep 1–23, early stopping on Sep 24–28; max 8 epochs, patience 2), with the encoder
initialised from the arm's pretrained weights for the same seed and an encoder learning rate of
3e-4 (as E14 `hyb_mae`/`hyb_causal`). Arms `hyb_sup1`, `hyb_sup4`, `hyb_sup3x`; reference
`hyb_full` uses the cached E14 seeds 0–2 (no pretraining). Forecasts: 3-seed ensemble of sorted
deciles, 23 R test days, 372 951 rows; day bootstrap 4000 draws, seed 0.

## Hypotheses (Holm at 5 % over P1, P2; one-sided day-bootstrap p-values)
Pass = lower 95 % bound > 0 and better on ≥ 60 % of days (E08 `ok`).
- **P1 (primary): `hyb_sup4` vs `hyb_sup1` passes.** More symbols beat BTC alone at equal compute.
- **P2: `hyb_sup4` vs `hyb_full` passes.** Supervised multi-symbol pretraining beats none.

## Descriptive
`hyb_sup1` vs `hyb_full`; `hyb_sup3x` vs `hyb_full` and vs `hyb_sup1`; every arm vs GBDT B2n
(E08 10-seed ensemble); same-seed skills; pretraining loss curves.

## Decision rule
- P1 passes → run the E26 scaling arm (16 and 64 symbols), with its own pre-registration.
- P1 fails → the scaling arm is not run for this architecture; the result is logged as a
  negative finding ("more symbols do not help BTC at 5 s at this compute").
- P2 alone does not trigger the scaling arm.

## Known limits
One architecture and one compute budget; pretraining on GPU (MPS or CUDA) is not bit-for-bit
deterministic; split R has been used for many decisions, so this is a pilot, not a confirmation.
