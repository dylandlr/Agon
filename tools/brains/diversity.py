"""Colony diversity test: how differently do colonies play out? Runs worlds to T ticks and records, per run: technology order
with ticks, the house plan and the order its walls went up, fires and beds, strong friendships, name styles (tongues),
population and deaths by cause, plus the whole event log (for hunts, fights, firsts). Two sets are compared:
the SAME map replayed with different colony seeds (AGON_P.rseed: what colonists' own choices change) and DIFFERENT maps.
Usage: AGON_PAGE=... diversity.py out.json T biome:seed:rseed [...]"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from playwright.sync_api import sync_playwright
PAGE = os.environ.get('AGON_PAGE', 'file:///tmp/ab4/app_zoom/Agon.html'); OUT, T = sys.argv[1], int(sys.argv[2])
RUNS = [(a.split(':')[0], int(a.split(':')[1]), int(a.split(':')[2])) for a in sys.argv[3:]]
EXTRA = json.loads(os.environ.get('AGON_EXTRA', '{}'))
JS = """(T) => { const g = window.__agon, E = g.E, logs = [], tech = []; let seenT = -1, prevTech = [];
  for (let i = 0; i < T; i++) { g.advance(); const s = g.state, st = s.store || {};
    for (const t of (st.techs || [])) if (!prevTech.includes(t)) tech.push([t, s.tick]); prevTech = (st.techs || []).slice();
    for (const l of (s.log || [])) if (l.t === s.tick) logs.push([l.t, l.text, l.kind || '']); }   // the state keeps only the last 5 lines: read this tick's every tick
  const s = g.state, st = s.store || {}, ours = s.agents.filter((a) => !a.fac), alive = ours.filter((a) => a.alive);
  const rel = []; for (const a of alive) for (const id in (a.relc || {})) if (a.id < id && a.relc[id] >= 0.5) rel.push([a.id, id, +a.relc[id].toFixed(2)]);
  const tongues = {}; for (const a of alive) tongues[a.tongue] = (tongues[a.tongue] || 0) + 1;
  const deaths = {}; for (const a of ours) if (!a.alive) deaths[String(a.cause || '?')] = (deaths[String(a.cause || '?')] || 0) + 1;
  return { tick: s.tick, tech, built: (st.built || []).slice(), plan: E && E.campTodo ? null : null, walls: [...(E.WALLS || [])].sort(), beds: (E.BEDS || []).map((b) => b.join(',')),
    fires: (s.fires || []).map((f) => f.x + ',' + f.y), alive: alive.length, born: ours.filter((a) => a.born || a.mom).length, deaths, rel, tongues, food: st.food, logs }; }"""
def go(run):
    b_, s_, rs = run
    with sync_playwright() as pw:
        br = pw.chromium.launch(); pg = br.new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
        pg.add_init_script("window.AGON_P=" + json.dumps({'paused': 1, 'headless': 1, 'rseed': rs, **EXTRA})); pg.goto(PAGE)
        pg.wait_for_function("() => window.__agon && window.__agon.state && window.__agon.state.tick >= 0", timeout=120000)
        pg.evaluate("([b, s]) => window.__agon.setWorld(undefined, undefined, b, s)", [b_, s_]); pg.wait_for_timeout(1500)
        r = pg.evaluate(JS, T); br.close()
    r.update(biome=b_, seed=s_, rseed=rs, errs=errs[:3]); print(b_, s_, rs, 'alive', r['alive'], 'techs', len(r['tech']), 'built', len(r['built']), 'logs', len(r['logs']), errs[:1], flush=True); return r
with ThreadPoolExecutor(2) as ex: res = list(ex.map(go, RUNS))
json.dump(res, open(OUT, 'w'))
