# Order-book valley viewer

![Paused on a test-day second: B0 forecast whisker for mid at t+5 s](../docs/img/valley-paused-forecast.png)

| playing | revealed |
|---|---|
| ![playing](../docs/img/valley-playing.png) | ![revealed: realised path in red, inside the 80 % band](../docs/img/valley-revealed.png) |

Open `viz/index.html` in a browser (works from `file://`; needs a WebGL2 browser and network
access for three.js r160 and the fonts). Data segments are produced by

```sh
uv run python experiments/export_valley.py --day 2026-12-08 --chronos
```

which writes `viz/data/<day>.js` (about 0.6 MB; gitignored until Bybit redistribution terms are
checked). Add new segment names to `window.VALLEY_FILES` in `index.html`. Only test days can be
exported, so every forecast shown is out-of-sample.

- **Top (3-D):** cumulative resting BTC from the touch outward on an absolute price axis, bid wall
  teal, ask wall amber, mid as a white step line on the valley floor. Time runs toward the viewer;
  the last 90 s are shown, with 10 s ribs and iso-depth contours on the walls. Only liquidity
  observed up to the playhead is drawn. Drag to orbit, right-drag to pan, scroll to zoom.
- **Bottom (2-D):** the same depth as a heatmap (100 ms columns), bright ticks at the exact top-10
  level prices, mid in white. Pause (Space) to show the selected model's forecast for mid at
  t+5 s as a violet whisker (10–90 % and 30–70 %, median tick); intermediate times are left blank
  because they are not forecast. Reveal (R) animates what actually happened in red and states
  whether it landed inside the 80 % band.
- ←/→ step one second (Shift: 10 s). Pausing snaps to the nearest whole second, where forecasts
  exist. The forecast selector will gain the top-of-book (B1) and deeper-book (B2) models once
  trained: add them as further keys of `forecasts_bp` in the exporter.

## How it is built

- **Data (format 2).** The book is sampled as-of every 100 ms from the replay rows. Per frame and
  side the exporter stores 17 knots of the cumulative-depth curve: the exact top-10 level prices,
  then the cumulative bp bands beyond level 10. Prices are uint16 ticks, sizes uint16 on a log
  scale (max error < 0.01 BTC), delta-coded along time, gzipped and base64'd; the page inflates
  them with `DecompressionStream`. Forecasts stay per second, as before.
- **Rendering.** The knots live in one float texture. The 3-D surface is a fixed grid (440 price
  columns × 100 ms rows) whose vertex shader evaluates depth, height and normals from the
  texture. Each frame only uniforms change: the grid is snapped to whole frames and columns, so
  data never swims under the vertices. The heatmap is a fragment shader on the same texture, so
  it stays exact at any zoom and costs no CPU. Fat lines (three.js `Line2`) draw the mid,
  realised path and forecast; the mid path is one static buffer windowed by clipping planes.
  Axes and labels are HTML or a DPR-scaled 2-D canvas. Nothing renders when nothing changes.
- **Frame time** (Chrome, Apple M4 Max, 1600×1000 at 2×, playing at 4× and 16×): rAF interval
  16.7 ms at p50 and p95 (steady 60 fps). JS time per frame is 0.4 ms at p50 and 0.6 ms at p95.

## Screenshots

```sh
uv run --with playwright python viz/shoot.py          # docs/img/valley-*.png at 1600×1000 @2x
uv run --with playwright python viz/shoot.py --perf   # plus frame-time stats
```

This uses the installed Google Chrome (`--channel chromium` for Playwright's own build) with GPU
flags, and drives the page through `window.__valley.set({t, reveal, play, speed, orbit})`.
