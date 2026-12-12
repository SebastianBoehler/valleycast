#!/bin/zsh
# E05c: latency of the C++ engine on the crash day (2026-12-04, busiest) and a calm day,
# B2n deciles at several tree budgets (see experiments/e05_truncation.py for the accuracy side).
# Run on an idle machine; results/e05_latency_<day>_B2n_cap<k>.json (cap 0 = all trees).
set -e
cd "$(dirname "$0")/.."
for day in 2026-12-04 2026-10-04; do
  R=data/raw/bybit_spot/BTCUSDT/$day
  for cap in 25 50 200 0; do
    cpp/build/vc_bench $R/orderbook.zip $R/trades.csv.gz data/models/e04_r/B2n $cap 10 300 > results/e05_latency_${day}_B2n_cap$cap.json
  done
done
