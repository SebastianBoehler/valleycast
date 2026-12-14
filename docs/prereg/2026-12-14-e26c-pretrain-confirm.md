# Pre-registration: E26c — confirm target-excluded pretraining (crash period + forward test)

Registered 2026-12-14 (about 08:00 UTC), after E26b (`docs/log.md`) and before any E26c
download, pretraining or fit. Code: `experiments/e26_pretrain.py --split main|fwd`,
`experiments/e26_data.py --set e26c`, scorer `experiments/e26_forward.py`.

## What is confirmed
The best arm of E26a/b: the E14 hybrid (`hyb_full` architecture) whose sequence encoder is first
pretrained with the decile loss on **ETHUSDT, SOLUSDT, DOGEUSDT** (no BTC), exactly the E26a
`sup3x` recipe (8000 steps × 512, each symbol standardised with its own fitting-day statistics,
equal probability per symbol), then fine-tuned on BTC as E14 with encoder lr 3e-4. Pretraining
uses only each split's own **fitting days** (no validation, calibration, test or forward day).

## Part A — crash period (split `main`, registered in `2026-12-13-e14-main.md`)
Fitting Oct 27 – Nov 18, early stopping Nov 19–23, test Nov 29 – Dec 10 (12 days), E14 main rows.
Seeds 0–2. Reference: `hyb_full` on split main (cached E14 main forecasts, seeds 0–2), refitted
on this machine as `hyb_none` if the cached seeds differ in hardware (both are reported).
- **A1:** `hyb_sup3x` vs `hyb_none` passes (lower 95 % > 0, ≥ 60 % of days, i.e. ≥ 8/12).
- Descriptive: vs GBDT B2n (E14 main comparators), 3-seed same-seed skills.

## Part B — forward test (days after this registration)
Training window E19's: fit Nov 13 – Dec 5, early stopping Dec 6–10; ETH/SOL/DOGE pretraining on
Nov 13 – Dec 5 (Nov 12 as window history). Seeds 0–4. Frozen arms, saved in `data/models/e19/`:
`hyb_sup3x` and a same-machine reference `hyb_none` (= `hyb_full` recipe, no pretraining).
SHA-256 hashes of all model and encoder files go to `results/e26c_models.json`, committed and
pushed **before 2026-12-15 00:00 UTC**.
- Forward days: UTC days from **2026-12-15**, certified by E12's rule (both the day and the day
  before published and replayable; E04 valid share ≥ 0.90), first 28 certified days; E04-valid
  scoring origins (primary), eligible-at-t rows (secondary), exactly E19's rows and grid.
- **F1 (primary):** `hyb_sup3x` vs `hyb_none` passes. **F2:** `hyb_sup3x` vs E12 GBDT B2n passes.
  Holm at 5 % over F1, F2; one-sided day-bootstrap p (4000, seed 0); the 3-day block bootstrap
  is reported. Descriptive: vs the E19 frozen `hyb_full` (CUDA-fitted).
- Interim scores may be printed; no verdict before 28 certified days.

## What would change conclusions
A1 or F1 failing means the split-R gain does not travel to another period; the write-up then
reports target-excluded pretraining as a split-R finding only.
