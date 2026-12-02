"""Personality check (criterion 2): when does each adult START a meal or a drink? Tracks the rules' eat / drink flags turning on,
with the TRUE fullness / hydration at that moment, then reports the spread between colonists and correlation with each trait.
Usage: AGON_PAGE=... meal_starts.py '{"pneed":1}' biome seed [biome seed ...]"""
import json, sys, os, numpy as np
from playwright.sync_api import sync_playwright
PAGE = os.environ.get('AGON_PAGE', 'file:///tmp/ab3/app_zoom/Agon.html'); P = {'paused': 1, 'headless': 1, **json.loads(sys.argv[1])}
W = [(sys.argv[i], int(sys.argv[i + 1])) for i in range(2, len(sys.argv), 2)]
JS = """(T) => { const g = window.__agon; g.setState({ playing: false }); const prev = {}, rec = {};
  for (let i = 0; i < T; i++) { g.advance();
    for (const a of g.state.agents) { if (!a.alive || a.fac || a.build === 'child') continue; const p = prev[a.id] || [0, 0];
      const R = rec[a.id] = rec[a.id] || { pers: a.pers, intel: a.g.intel, e: [], d: [] };
      if (a.eatM && !p[0]) R.e.push(a.sat); if (a.drM && !p[1]) R.d.push(a.hyd); prev[a.id] = [a.eatM ? 1 : 0, a.drM ? 1 : 0]; } }
  return rec; }"""
cols = []
with sync_playwright() as pw:
    for b, s in W:
        br = pw.chromium.launch(); pg = br.new_page(); pg.add_init_script("window.AGON_P=" + json.dumps(P)); pg.goto(PAGE)
        pg.wait_for_function("() => window.__agon && window.__agon.state && window.__agon.state.tick >= 0", timeout=120000)
        pg.evaluate("([b, s]) => window.__agon.setWorld(undefined, undefined, b, s)", [b, s]); pg.wait_for_timeout(1500)
        cols += [r for r in pg.evaluate(JS, 3000).values() if len(r['e']) >= 3 and len(r['d']) >= 3]; br.close()
E = np.array([np.mean(c['e']) for c in cols]); D = np.array([np.mean(c['d']) for c in cols])
X = np.array([list(c['pers'][:8]) + [c['intel']] for c in cols]); names = [f'trait{i}' for i in range(8)] + ['intel']
print(f"colonists {len(cols)}  meal-start fullness mean {E.mean():.3f} sd {E.std():.3f}  drink-start hydration mean {D.mean():.3f} sd {D.std():.3f}")
for j, n in enumerate(names):
    if X[:, j].std() > 1e-9: print(f"  {n:7} r(meal start) {np.corrcoef(X[:, j], E)[0, 1]:+.2f}  r(drink start) {np.corrcoef(X[:, j], D)[0, 1]:+.2f}")
