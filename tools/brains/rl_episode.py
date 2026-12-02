"""One RL episode: a fresh headless page, the given brain acting for every adult, T ticks. Returns the per-tick log
(perceived features, action, temperature, needs) and how each colonist ended (alive / cause of death)."""
import json
from playwright.sync_api import sync_playwright
import os
PAGE = os.environ.get('AGON_PAGE', 'file:///tmp/ab3/app_zoom/Agon.html')
JS = """(T) => { const g = window.__agon; g.setState({ playing: false }); window.AGON_RLLOG = [];
  for (let i = 0; i < T; i++) g.advance();
  const end = {}; for (const a of g.state.agents) if (!a.fac) end[a.id] = a.alive ? 'alive' : String(a.cause || 'dead');
  return { log: window.AGON_RLLOG, end, tick: g.state.tick }; }"""
def episode(biome, seed, brain, T):
    with sync_playwright() as pw:
        b = pw.chromium.launch(); pg = b.new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
        pg.add_init_script("window.AGON_P=" + json.dumps({'paused': 1, 'headless': 1, 'brainRL': 1, 'brain': brain})); pg.goto(PAGE)
        pg.wait_for_function("() => window.__agon && window.__agon.state && window.__agon.state.tick >= 0", timeout=120000)
        pg.evaluate("([b, s]) => window.__agon.setWorld(undefined, undefined, b, s)", [biome, seed]); pg.wait_for_timeout(1500)
        r = pg.evaluate(JS, T); b.close(); r['errs'] = errs[:2]; return r
