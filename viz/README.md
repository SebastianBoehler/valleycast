# Order-book valley viewer

Open `viz/index.html` in a browser (works from `file://`). Data segments are produced by

```sh
uv run python experiments/export_valley.py --day 2026-12-08 --chronos
```

which writes `viz/data/<day>.js`. Only test days can be exported, so every forecast shown
is out-of-sample.

- **Top (3-D):** cumulative resting BTC from the touch outward on an absolute price axis,
  bid wall teal, ask wall amber, mid on the valley floor. Only liquidity observed up to the
  playhead is drawn. Drag to orbit, scroll to zoom.
- **Bottom (2-D):** the same depth as a heatmap with touch and mid lines. Pause (Space) to
  show the selected model's forecast for mid at t+5 s as a violet whisker (10–90 % and
  30–70 %); intermediate times are left blank because they are not forecast. Reveal (R)
  draws what actually happened in red and states whether it landed inside the 80 % band.
- Arrow keys step one second while paused. The forecast selector will gain the
  top-of-book (B1) and deeper-book (B2) models once trained.
