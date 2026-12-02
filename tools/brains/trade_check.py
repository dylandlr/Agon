"""Swap / shove collision test: counts trades of place that pass and that the step check refuses (AGON_P.swDbg), per world.
Usage: AGON_PAGE=... trade_check.py biome seed [biome seed ...]"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from playwright.sync_api import sync_playwright
PAGE = os.environ.get('AGON_PAGE', 'file:///tmp/ab4/app_zoom/Agon.html'); W = [(sys.argv[i], int(sys.argv[i + 1])) for i in range(1, len(sys.argv), 2)]
def go(w):
    with sync_playwright() as pw:
        b = pw.chromium.launch(); pg = b.new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
        pg.add_init_script("window.AGON_P=" + json.dumps({'paused': 1, 'headless': 1, 'swDbg': 1})); pg.goto(PAGE)
        pg.wait_for_function("() => window.__agon && window.__agon.state && window.__agon.state.tick >= 0", timeout=120000)
        pg.evaluate("([b, s]) => window.__agon.setWorld(undefined, undefined, b, s)", list(w)); pg.wait_for_timeout(1500)
        r = pg.evaluate("(T) => { const g = window.__agon; g.setState({ playing: false }); for (let i = 0; i < T; i++) g.advance(); return { trades: window.__SW || {}, alive: g.state.agents.filter((a) => a.alive && !a.fac).length }; }", 6000)
        b.close(); return w, r, errs[:2]
with ThreadPoolExecutor(2) as ex:
    for w, r, e in ex.map(go, W): print(w, r, 'errors', e, flush=True)
