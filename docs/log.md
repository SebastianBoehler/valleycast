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
