"""Smoke test for the in-life personal layer: runs one world per arm, reports survival and how far colonists' own weights moved."""
import json, sys
from playwright.sync_api import sync_playwright
from concurrent.futures import ThreadPoolExecutor
PAGE = 'file:///tmp/ab4/app_zoom/Agon.html'; base = json.load(open(sys.argv[1])); T = int(sys.argv[2]); world = (sys.argv[3], int(sys.argv[4]))
JS = """(T) => { const g = window.__agon; g.setState({ playing: false }); for (let i = 0; i < T; i++) g.advance();
  const ag = g.state.agents.filter((a) => !a.fac), pl = ag.filter((a) => a.pl);
  return { alive: ag.filter((a) => a.alive).length, dead: ag.filter((a) => !a.alive).length,
    causes: ag.filter((a) => !a.alive).map((a) => String(a.cause || '')),
    learners: pl.length, updates: pl.map((a) => a.pl.n), wmax: pl.map((a) => Math.max(...a.pl.w.map(Math.abs))),
    knobs: pl.filter((a) => a.pl.w.length === 7).map((a) => a.pl.w.map((v) => +v.toFixed(2))).slice(0, 4) }; }"""
def go(arm):
    with sync_playwright() as pw:
        b = pw.chromium.launch(); pg = b.new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
        brain = {**base, 'tau': 1.0, 'follow': 1, **({'personal': arm} if arm else {})}
        pg.add_init_script("window.AGON_P=" + json.dumps({'paused': 1, 'headless': 1, 'brain': brain})); pg.goto(PAGE)
        pg.wait_for_function("() => window.__agon && window.__agon.state && window.__agon.state.tick >= 0", timeout=120000)
        pg.evaluate("([b, s]) => window.__agon.setWorld(undefined, undefined, b, s)", list(world)); pg.wait_for_timeout(1500)
        r = pg.evaluate(JS, T); b.close(); r['errs'] = errs[:2]; return arm, r
with ThreadPoolExecutor(2) as ex:
    for arm, r in ex.map(go, ['C', 'A']):
        st = lambda v: (min(v), round(sum(v) / len(v), 2), max(v)) if v else None
        print(arm, 'alive', r['alive'], 'dead', r['dead'], 'learners', r['learners'], 'updates min/mean/max', st(r['updates']), 'max|w|', st(r['wmax']), 'errs', r['errs'])
        if r['knobs']: print('  sample knobs [none eat drink sleep | hunger thirst tired]:', r['knobs'])
