# Round-2 addendum — new facts and new owner input

## New measured facts (45 days, 2026-10-27 … 12-10)
- All 45 days clean: 0 update-id gaps, 0 crossed books, 2–4 snapshot resets/day, 97.8–99.3 %
  of seconds valid.
- Strong regime shift: BTC fell from ~80k to ~44k. 5 s mid-change std per day ranges 0.42 bp
  (Nov 7) → 8.46 bp (Dec 5, crash Dec 3–5); exact-zero share 84 % → 1 %. The fixed test split
  (Nov 29 – Dec 10) contains the crash. Train = Oct 27 – Nov 23, calib = Nov 24–28.
- **Chronos-3** exists on HF (amazon/chronos-3-{tiny,mini,small,base,large}, Apache-2.0, created
  2026-11-27…30). Card claims SOTA zero-shot on fev-bench, GIFT-Eval and TIME; supports
  univariate, multivariate and covariates, 103 quantile levels, `aggregation="sum"` over the
  horizon. Note its weights post-date part of our test window (pretraining corpus unknown).
- Leakage trap found: Chronos-3 defaults `cross_learning=True` (attention across series in a
  batch). With overlapping forecast origins in one batch that leaks future prices. We force it
  off and verify batched == solo forecasts. Chronos-2 defaults to False.
- Batched zero-shot cost on the M4 Max, 512 s context: Chronos-2 ≈ 6 ms/series (MPS),
  TimesFM-2.5 ≈ 37 ms, Chronos-3-small ≈ 110 ms (CPU; MPS lacks float64), TiRex ≈ 120 ms (CPU).
  Zero-shot pilot (stride 60 s, all four + B0 baselines, raw and conformal-scaled) is running.
- TimesFM-3 weights are non-commercial research licence (GPT round 1) — comparator only.

## New owner input
1. Compute: opportunistic access to NVIDIA GPUs on the Tübingen ML Cloud (Slurm, when not used
   by another project). Training budget is not the bottleneck; plan for it.
2. Owner's stance: with coding agents, software in any language can be written, profiled and
   optimised against a verifiable target, so the limit should be hardware and physics, not
   code. They want an **inference path that could actually be deployed** in fast crypto
   markets and a strategy that is viable **execution-wise**, not only as a forecast score.
   (Still: no live orders this sprint; execution remains a gated, separate study.)
3. Facts relevant to execution (verify): Bybit spot VIP0 fees ≈ 10 bp per side (GPT round 1);
   Bybit linear perps ≈ 2 bp maker / 5.5 bp taker at VIP0; market-maker programmes can give
   rebates. The owner already has a C++ Bybit client and a Bybit market-making codebase
   (Avellaneda–Stoikov pilot on SOLUSDT perps with queue-sensitivity bounds).

## Round-2 questions (answer in addition to rebutting the other memo)
A. Given the fee/latency physics, what is the most plausible *executable* use of a short-horizon
   distributional forecast here: taker signals, maker quote skew / adverse-selection filter,
   spot vs perp, which horizon (100 ms – 30 s)? Does that change the primary target of the
   research study, or should the 5 s spot study stay fixed and execution be a follow-on?
B. Deployable inference: latency budget versus network round-trip to the matching engine; what
   model class/size fits (GBDT, distilled small net, TSFM?), what language/runtime (Rust, C++,
   ONNX, TensorRT on GPU vs CPU) and where it would run (co-located cloud region).
C. How to use the GPU budget so it improves credibility (e.g. fine-tuning Chronos-3/2 with
   order-book covariates, B3 retraining, seeds/ablations), not just bigger models.
D. Concede or hold: where does the other memo beat yours?
