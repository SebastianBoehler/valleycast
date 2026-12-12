# Valley viewer

Read the book first, then compare two estimates of the same outcome. The [static study](mockup.html) shows a synthetic pause. Its B2 values illustrate layout only. The [desktop](mockup-desktop.png) and [phone](mockup-phone.png) renders use the dark palette.

## Composition

- **1440 × 900.** Inset 32 px. Instrument, mid, spread and UTC timestamp share 62 px. Split remaining plot space 1.65:1 between the valley and price pane. Give model selection and quantiles a single 56 px row between them. Reserve 60 px below for playback.
- **390 × 844.** Inset 16 px. Put UTC on a second line. Stack the model tabs above their values in two 44 px rows. Split plot space 1.15:1. Keep a 64 px transport row. Shorten visible 2-D history from 45 to 15 seconds so +5 s stays legible. Keep the same time scale on either side of zero within each view.
- Use the platform sans stack (-apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif) at 14 px, instrument 16 px semibold. Use Menlo, monospace with tabular figures for mid (19 px, phone 16), readouts (13/12) and ticks (12/11). Reserve signed number widths. Use two decimals for mid and spread, one for basis points.

## Palette

Hex in sRGB. Ramps run from shallow to deep. Keep labels on the background.

| Role | Dark | Light |
|---|---|---|
| Background / hairline grid | #0C1015 / #29313A | #F8FAFC / #D8E0E6 |
| Text / secondary | #EDF1F5 / #A7B3BF | #131B24 / #485765 |
| Bid | #10242B → #227F84 → #84DBCF | #E9F3F4 → #379497 → #07545A |
| Ask | #2B1F18 → #B46F34 → #FFCD88 | #F9EFE5 → #B87230 → #863D09 |
| Mid / realised | #EDF1F5 / #F8FBFF | #131B24 / #111820 |
| Forecast | #C4A4FF | #6435B8 |
| Inside / outside | #A7B3BF / #EDF1F5 | #485765 / #131B24 |

Checked relative luminance against each background in sRGB and after full-severity Machado protan, deutan and tritan simulations in linear RGB. Across checks, secondary text ≥6.9:1, forecast ≥6.6:1, mid and realised ≥16:1, ramp midpoints ≥3.1:1. These are token checks. Shallow fills and grid are deliberately low contrast. Use a background keyline under the mid. Identify sides by position and direct labels, forecast by shape, outcomes by words and marker shape. Colour alone carries no decision.

## Observations

Look back over 90 s from just beyond the newest slice, elevated enough to see the floor. Keep the vanishing point centred and the nearest profile nearly full width. Map horizontal position to absolute USDT and height linearly to cumulative BTC. Frame roughly ±50 bp and 0–70 BTC for this example. Fit actual data without clipping. Hold scales during comparison.

Use matte surfaces, broad overhead light, gentle distance attenuation and a fine bright leading edge. No specular highlights. Draw sparse price rails and 10 s cross-lines at zero height. Label three to five front prices and three depth ticks with BTC once. Anchor Bid and Ask to their respective walls on orbit. Stop both meshes and the solid mid at the playhead. Only floor rails continue forward.

In 2-D, sample the same cumulative depth at each price. Use a fixed, tighter colour range for the cropped pane to resolve near-touch changes. Draw best quotes as thin side-coloured steps at their true prices, then the 1.6 px mid above them. Let subpixel spreads merge. End all heat at the zero rule. Keep the next six seconds empty except for axes and the marks below.

## Comparison and reveal

Pause shows one violet whisker at +5 s. Cap D10 and D90, thicken D30–D70, tick the other deciles and extend the median crossbar. Print median and central 80% endpoints in bp. Intermediate horizons have no predictions.

Keep B1 Top of book and B2 Deeper book adjacent. Underline the selection. Switch instantly in place, keeping the union of both forecast ranges in view. Freeze timestamp, camera, price scale, history and any revealed outcome. Only the underline, whisker and aligned numbers change. Models opens the volatility baseline and Chronos-2 choices. Show the selected alternative by name. Omit unavailable models and report a missing forecast inline.

Reveal traces the realised mid from zero to +5 s over 900 ms at constant replay speed. Keep the original book frozen. Use a neutral dashed step trace and a ring at the endpoint with a background keyline. Replace Reveal with the signed result and **Inside** (ring) or **Outside** (diamond), inclusive of D10 and D90. Recompute membership when switching models.

## Input and restraint

Space plays or pauses. R reveals once while paused. Left/right step one second and clear the outcome. Scrubbing pauses. The speed value opens 1×, 4× and 16×. The timestamp selects a segment. Drag to orbit and wheel or pinch to zoom. Use native controls, 44 px touch targets, visible focus, scoped shortcuts and accessible names. Announce results once. Interpolate camera motion at display refresh, hold observed values until their next update, and skip easing and reveal animation under reduced motion.

No title block, permanent key guide, prose legend, playback narration, icon buttons or status badges. No forecast on the walls, projected fan, median connector, auto-orbit or animated model morph.
