# Order-book valley viewer

![Paused on a test-day second: B0 forecast whisker for mid at t+5 s](../docs/img/valley-paused-forecast.png)

| playing | revealed |
|---|---|
| ![playing](../docs/img/valley-playing.png) | ![revealed: dashed realised path, inside the 80 % band](../docs/img/valley-revealed.png) |

Open `viz/index.html` in a browser (works from `file://`; needs a WebGL2 browser and network
access for three.js r160). Data segments are produced by

```sh
uv run python experiments/export_valley.py --day 2026-12-08 --chronos
```

which writes `viz/data/<day>.js` (about 0.6 MB; gitignored until Bybit redistribution terms are
checked). Add new segment names to `window.VALLEY_FILES` in `index.html`. Only test days can be
exported, so every forecast shown is out-of-sample.

- The upper view shows up to 90 seconds of observed cumulative depth in BTC. Bids are teal,
  asks amber and the white line is the mid. Drag to orbit and scroll or pinch to zoom.
- Space plays or pauses at a whole second. Scrub or use ←/→ to step (Shift for 10 seconds).
  The heatmap shows the last 45 seconds (15 on narrow screens), with best quotes and mid.
- Pause to see the five-second forecast. The violet whisker spans D10–D90, with a thick
  D30–D70 interval and a median crossbar. R traces the realised mid and marks the outcome
  inside (ring) or outside (diamond) the central 80% interval.
- Models selects B0 or Chronos-2. B1 and B2 activate when their keys appear in
  `forecasts_bp` (use the code alone or followed by a space and description).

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
  the future stays blank. A static three.js `Line2` buffer draws the observed mid between
  clipping planes. A DPR-scaled canvas draws the lower traces, deciles and axes.
- **Frame time** (Chrome, Apple M4 Max, 1600×1000 at 2×, 4× and 16× playback). Both eight-second
  runs rendered 480 frames. Frame intervals were 16.7 ms at p50 and p95. JavaScript took
  0.2 ms at p50 and 0.3 ms at p95.

## Screenshots

```sh
uv run --with playwright python viz/shoot.py          # docs/img/valley-*.png at 1600×1000 @2x
uv run --with playwright python viz/shoot.py --perf   # plus frame-time stats
```

This uses the installed Google Chrome (`--channel chromium` for Playwright's own build) with GPU
flags, and drives the page through `window.__valley.set({t, reveal, play, speed, orbit})`.
