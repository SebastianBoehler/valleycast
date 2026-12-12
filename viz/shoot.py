"""Render README screenshots of the valley viewer (and optionally measure frame time).

    uv run --with playwright python viz/shoot.py            # writes docs/img/valley-*.png
    uv run --with playwright python viz/shoot.py --perf     # also prints frame-time stats while playing

Needs a segment in viz/data/ (experiments/export_valley.py). Uses headless Chromium with the
GPU enabled where available (ANGLE/Metal on macOS); falls back to SwiftShader otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
PAGE = (ROOT / "index.html").as_uri()
OUT = ROOT.parent / "docs" / "img"
GPU_ARGS = ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=metal", "--enable-unsafe-swiftshader"]


def settle(page, ms: int = 700) -> None:
    page.wait_for_timeout(ms)


def pick(page) -> dict:
    """Choose illustrative seconds: a visible move that lands inside the 80 % band, and one outside."""
    rows = page.evaluate("window.__valley.findForecasts()")
    rows = [r for r in rows if 160 <= r[0] <= 560]
    inside = [r for r in rows if r[1] <= r[4] <= r[3]]
    outside = [r for r in rows if not (r[1] <= r[4] <= r[3])]
    # inside, but a real move (a large share of the band), so the realised path is readable
    best_in = max(inside, key=lambda r: abs(r[4]) / max(r[3] - r[1], 1e-6) - (abs(r[4]) > 0.95 * max(abs(r[1]), abs(r[3]))))
    best_out = max(outside, key=lambda r: abs(r[4])) if outside else best_in
    return {"inside": best_in, "outside": best_out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--scale", type=float, default=2)
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--channel", default="chrome", help="chrome (installed Google Chrome, GPU) or chromium")
    ap.add_argument("--t", type=float, default=None, help="override the paused second")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, args=GPU_ARGS)
        page = browser.new_page(viewport={"width": args.width, "height": args.height}, device_scale_factor=args.scale)
        page.on("console", lambda m: print("console:", m.text) if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: print("pageerror:", e))
        page.goto(PAGE)
        page.wait_for_function("window.__valley && window.__valley.ready === true", timeout=60_000)
        page.evaluate("document.fonts.ready")
        gl = page.evaluate("""() => { const g = document.createElement('canvas').getContext('webgl2');
            const e = g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'n/a'; }""")
        print("WebGL renderer:", gl)
        sel = pick(page)
        print("picked", json.dumps(sel))
        t_in = args.t if args.t is not None else sel["inside"][0]

        page.evaluate("window.__valley.set({t: %f, play: true, speed: 4})" % (t_in - 22))
        settle(page, 1500)
        page.evaluate("window.__valley.set({speed: 4})")
        page.screenshot(path=str(OUT / "valley-playing.png"))

        page.evaluate("window.__valley.set({t: %d})" % t_in)
        settle(page)
        page.screenshot(path=str(OUT / "valley-paused-forecast.png"))

        page.evaluate("window.__valley.set({t: %d, reveal: true})" % t_in)
        settle(page)
        page.screenshot(path=str(OUT / "valley-revealed.png"))

        if args.perf:
            page.evaluate("window.__valley.set({t: 30, play: true, speed: 4}); window.__valley.resetStats()")
            page.wait_for_timeout(8000)
            print("perf (playing 4x):", page.evaluate("window.__valley.stats()"))
        browser.close()
    for f in sorted(OUT.glob("valley-*.png")):
        print(f, f"{f.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
