# Plan

Ambition: a result credible enough to show quant researchers, a model card + weights on
Hugging Face, and — only if a robust signal survives — a separate execution study to see
whether any of it survives fees and latency. Each stage has a gate; we don't skip gates.

## M0 — data you can trust (current)
- [x] Bybit spot ob200 + trades downloader with SHA-256 manifests
- [x] Deterministic replay → top-10 levels + cumulative depth bands, QA flags
- [ ] Validate one day end to end: reset handling, gaps, spread/mid sanity vs. trades
- [ ] Download ~30–45 consecutive days; QA table per day

**Gate:** replayed mid agrees with trade prices (trades fall inside [bid, ask] at the prior
book state for > 99 % of prints), no unexplained gaps.

## M1 — dataset and baselines
- [ ] Event-time feature builder sampled on a fixed clock (e.g. every 100 ms), label = mid(t+5 s) − mid(t) in bp
- [ ] Stale-segment masking; day-level split (e.g. 28 train / 5 calibrate / 10 test)
- [ ] B0 no-change + empirical quantiles (unconditional and volatility-scaled)
- [ ] B1 vs B2 with LightGBM quantile regression (same hyper-parameters, same days)
- [ ] Conformal / quantile recalibration on the calibration days only
- [ ] Results table: pinball loss, 80 % coverage/width, per-day skill, bootstrap CIs over days

**Gate:** B2 beats B1 on pinball loss with a day-bootstrap CI excluding zero and on most days.
If not, that's the finding — write it up honestly.

## M2 — published comparator + stronger models
- [ ] Port TLOB (and its MLPLOB / DeepLOB baselines) to our inputs, target and days
- [ ] Our own sequence model over the depth surface (small transformer / TCN with quantile head)
- [ ] Ablations: which depth bands, how much history, imbalance vs. shape

## M3 — latency
- [ ] Streaming feature path (incremental, no pandas) + compiled inference (ONNX / numba)
- [ ] Bursty replay harness: p50/p99 update→forecast latency on this machine

## M4 — the replay
- [ ] Web replay: valley surface (depth walls, absolute price axis), mid trace, pause, forecast fan, reveal
- [ ] Toggle top-of-book (B1) vs. deeper-book (B2) forecast

## M5 — write-up and release
- [ ] Short write-up: where depth helped, where it didn't, latency cost
- [ ] HF: model card, weights, dataset-building script (not raw Bybit data unless licence allows)

## M6 — (separate study) execution
Only if M1/M2 show a robust signal: taker/maker cost model, fee tier, queue assumptions,
paper trading. No real orders without an explicit, separate decision.
