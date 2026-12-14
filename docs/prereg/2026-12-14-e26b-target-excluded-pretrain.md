# Pre-registration: E26b — target-excluded pretraining: scaling and mechanism (split R)

Registered 2026-12-14, after E26a (`docs/log.md`) and before any E26b download, pretraining or
fit. Script: `experiments/e26_pretrain.py` (new kinds), data: `experiments/e26_data.py`.

## Why
In E26a, pretraining the hybrid's encoder on ETH, SOL and DOGE (no BTC) improved the BTC hybrid
by +0.17 % (23/23 days, a descriptive arm), while BTC in the pretraining mix hurt. Two questions:
does the gain grow with more symbols, and is it cross-asset structure or only "pretrain on rows
other than the fine-tuning rows"?

## Symbols (rule fixed before any data is downloaded)
`sup15x` = the E26a three (ETHUSDT, SOLUSDT, DOGEUSDT) plus the next 12 Bybit USDT spot pairs by
24 h turnover on 2026-12-14 (Bybit v5 tickers snapshot), excluding BTC, stablecoins and pegged
or wrapped assets (USDC, USDE, RLUSD, XAUT, STETH, BBSOL), in rank order: HYPE, MNT, AAVE, XRP,
NEAR, LINK, INJ, PEPE, DATA, VVV, ENA, LTC (all with archives for Aug 31 – Sep 23). Each symbol
is standardised with its own fitting-day statistics, as in E26a.
`supBe` = BTCUSDT on Aug 8–30 (23 days, the same count as the fitting days), Aug 7 as window
history only; no day overlaps the split-R fitting, validation, calibration or test days.

## Arms (3 seeds; one pretrained encoder per seed and arm; E26a settings)
Pretraining exactly as E26a (8000 steps × 512, decile loss on z, equal probability per symbol,
same network and schedule). Fine-tuning exactly as E14 `hyb_full` with the pretrained encoder.
- `hyb_none`: `hyb_full` refitted in this run, no pretraining (same code and machine).
- `hyb_sup3x`: the E26a forecasts (already fitted; not refitted).
- `hyb_sup15x`: 15 symbols, BTC excluded.
- `hyb_supBe`: BTC, earlier days only.

## Hypotheses (Holm at 5 % over Q1–Q3; pass = lower 95 % bound > 0 and ≥ 60 % of days)
- **Q1 (primary):** `hyb_sup15x` vs `hyb_none` passes.
- **Q2:** `hyb_sup3x` vs `hyb_none` passes (E26a's descriptive result against a same-run reference).
- **Q3:** `hyb_sup15x` vs `hyb_sup3x` passes (more symbols help at equal compute).

## Mechanism (reported with intervals; not in the Holm family)
- M1 `hyb_supBe` vs `hyb_none`; M2 `hyb_sup3x` vs `hyb_supBe`; M3 `hyb_sup15x` vs `hyb_supBe`.
- Reading fixed now: if M1 passes and the M2 interval contains 0, the gain is "pretraining on
  rows other than the fine-tuning rows", with no cross-asset claim. If M2 or M3 passes, other
  symbols carry information beyond more BTC data. If M1 fails while Q2 passes, the benefit is
  specific to other symbols.

## Next stage
If Q1 or Q2 passes: E26c, a separate pre-registration, replicates the best target-excluded arm
on the main split and freezes hashed models for the forward test. Otherwise the pretraining line
closes as a negative result on split R.

## Known limits
Split R has served many decisions; one architecture and budget; MPS training is not bit-exact;
the symbol ranking is a December snapshot (it does not touch BTC test data).
