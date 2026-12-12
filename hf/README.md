---
license: other  # owner to choose before upload; the repository has no LICENSE yet
library_name: lightgbm
tags:
  - finance
  - limit-order-book
  - quantile-regression
  - probabilistic-forecasting
  - crypto
---

# valleycast — 5-second BTC/USDT mid-price deciles from the order book

> Draft, not uploaded. The upload waits for the E12 forward verdict and the owner's go-ahead.

LightGBM quantile models that forecast the Bybit BTC/USDT **spot** mid-price change 5 s ahead, in
bp, as nine deciles (q10 … q90). Two feature sets:
- **B1:** top of book, 32 features.
- **B2n:** B1 plus scale-free depth through level 10, 66 features.

Each set ships as a 10-seed ensemble; the forecast is the mean of the sorted deciles. The models
are the frozen E12 models, trained on 2026-11-13 … 2026-12-10. Their SHA-256 hashes are in
`results/e12_models.json` of the code repository.

## Use
- **Inputs:** features computed from Bybit spot ob200 messages and trades with `ts ≤ t`, by
  `valleycast.features.build`. The C++ engine `vcengine` produces the same features, bit-exact
  with Python.
- **Output:** z-deciles. Multiply by σ = max(rv₃₀₀ (rv₃₀ if missing), 0.05) · √5 to get bp.
- Inference takes about 20 µs per origin in C++.

## Evaluation
Pinball skill vs a volatility-scaled random walk (B0v). Day bootstrap, 95 % intervals.

| Period | B1 vs B0v | B2n vs B1 | Notes |
|---|---|---|---|
| Sep–Oct 2026, calm (split R, 23 days) | +6.2 % | +0.24 % [+0.21, +0.27] | 10 seeds; placebo-controlled |
| Nov–Dec 2026, crash (12 days) | +2.7 % | +0.00 % | depth adds nothing |
| Forward, 28 days from 2026-12-14 | *pending* | *pending* | pre-registered (E12) |

- Only 14 % of B1's skill is a scalar volatility forecast; about 60 % is directional (E14).
- The gross directional edge is ≤ about 1 bp per 5 s (E13). **This is not a trading signal on its
  own.**

## Limitations
- One venue (Bybit) and one symbol. Other symbols need their own fit: leave-one-symbol-out
  transfer degrades with tick size (E10).
- Exchange timestamps only. Pushes are conflated to 100 ms.
- Not tested under live latency. No fills, fees or queue modelling.
- Trained on a calm-to-crash autumn 2026 window; regime dependence is documented.

## Data
Bybit public historical archives. The data is **not** redistributed here. Download it with
`valleycast download`.

## Citation
See the repository's `docs/writeup.md`.
