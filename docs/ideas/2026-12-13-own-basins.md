# Own basin map (written before reading the GPT-6.3 or Opus outputs)

1. **Self-supervised masked pretraining on unlabeled LOB streams.**
   - Mask book levels, time steps or message types and reconstruct them.
   - Pretrain on all days and symbols (including unlabeled and "invalid" rows), then fine-tune a
     quantile head.
   - Assumption changed: labels are the only training signal.
2. **Distribution and target design.**
   - A zero-inflated / tick-discrete mixture (point mass at 0, about 50 %).
   - Separate scale and sign heads (skill is 76 % scale).
   - CRPS or a joint, non-crossing multi-quantile loss instead of 9 independent models.
   - Multi-horizon auxiliary targets: 0.25, 1, 5 and 30 s.
   - Assumption changed: y as a continuous variable predicted per decile.
3. **Sample and clock design.**
   - Denser training origins (100 ms instead of 2 s).
   - Event-time origins at book pushes and trades.
   - Longer training history, recency or regime weighting, rolling refits.
   - Assumption changed: 2 s clock rows from 28 days are the right sample.
4. **Representation of the book.**
   - Raw normalised top-k tensors, or message-level decomposition of deltas into add, cancel and
     trade-consumption per level.
   - Queue-depletion hazards.
   - Small CPU nets (MLP / 1-D conv).
   - Assumption changed: hand-built aggregates capture the information.
5. **Robustness and regularisation by masking.**
   - Random level/feature dropout.
   - Placebo-aware invariance penalties (penalise reliance that a time-shifted copy also
     provides).
   - Training across regimes and days as environments (IRM / group-DRO).
   - Assumption changed: ERM on pooled rows generalises across regimes.
6. **Pooling and transfer.**
   - Cross-symbol pretraining with tick and symbol conditioning.
   - Multi-task across spot and perp.
   - Assumption changed: per-symbol models.
7. **Post-hoc calibration and combination.**
   - Online conformal / adaptive quantile recalibration.
   - Stacking GBDT and TSFM.
   - Distillation.
   - Assumption changed: raw deciles are final.
