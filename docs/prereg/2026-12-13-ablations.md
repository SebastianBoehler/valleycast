# Pre-registration: E17 ablations (written before any E17 fit)

**Why.** Every headline should survive changes to the model's own settings, and the depth
question should be answered across model families and horizons, not for one configuration.
Split R (seen; exploratory robustness), E08/E14 rows, seeds 0–2, forecasts averaged over seeds,
raw day-weighted pinball, paired day bootstrap (4000, seed 0).

## A. GBDT settings (B1 and B2n each refitted per setting)
leaves15 (num_leaves 15); leaves255 (255, min_data_in_leaf 200); lr003 (learning rate 0.03);
mdl100 / mdl5000 (min_data_in_leaf); nobag (no feature/row subsampling). Default = E08 seeds 0–2.
- **R1:** B2n beats B1 (lower bound > 0, ≥ 60 % of days) under **every** setting.
- Descriptive: each setting vs the default, for B1 and B2n.

## B. Horizon (GBDT B1, B2n, B2n-p previous-day placebo; H ∈ {1, 2, 10, 30} s; 5 s = E08)
Labels y_H as of t + H, defined only when resolved inside the day file and clean (no reset,
update-id gap or > 1 s stall in (t, t + H]); σ_H = σ·√(H/5); z = y_H/σ_H; same features.
- **R2:** at each H, B2n beats B2n-p (depth survives its placebo at every horizon).
- Descriptive: B1 vs B0v and B2n vs B1 by horizon (how skill and the depth increment decay).

## C. Neural hybrid settings (GPU; each setting run with all channels and with depth zeroed)
Window T ∈ {1 (last frame only), 20, 300} steps (default 100); encoder width d ∈ {32, 128}
(default 64); trade channels (signed volume, count) zeroed ("notr").
- **R3:** hyb_full beats hyb_L1 under every setting (depth gain is not an artefact of one
  architecture choice).
- Descriptive: each setting vs the default hybrid; T = 1 isolates the value of history.

Holm over R1–R3 settings is reported alongside. Nothing here changes after results are seen.
