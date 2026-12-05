"""Headless game runner for the brains experiment: loads the built Agon page in Chromium, runs one world, returns survival
metrics and (optionally) the brain training log. Usage is from collect.py / evaluate.py."""
import json
from playwright.sync_api import sync_playwright
import os
PAGE = os.environ.get('AGON_PAGE', 'file:///tmp/ab4/app_zoom/Agon.html')
JS = """([T, wantLog]) => { const g = window.__agon; g.setState({ playing: false }); const T0 = performance.now(), s0 = g.state; let neglect = 0, starve = 0, thirst = 0;
  const seenDead = new Set(), alive0 = s0.agents.filter(a => a.alive && !a.fac).length, ourDeaths = [], ours = { dead: 0, starve: 0, cold: 0, child: 0 }; let minAlive = alive0, pticks = 0;
  for (let i = 0; i < T; i++) { g.advance(); const s = g.state;
    for (const a of s.agents) if (!a.alive && !seenDead.has(a.id)) { seenDead.add(a.id); const c = String(a.cause || a.death || '');
      if (/starv|hunger/i.test(c)) starve++; if (/thirst|dehydr/i.test(c)) thirst++; if (!a.fac) { ourDeaths.push(s.tick); ours.dead++; if (/starv|hunger/i.test(c)) ours.starve++; if (/cold|freez|expos/i.test(c)) ours.cold++; if (a.build === 'child') ours.child++; } }
    { let n = 0; for (const a of s.agents) if (a.alive && !a.fac) n++; pticks += n; if (n < minAlive) minAlive = n; } }
  const s = g.state, h = (t) => { let n = 5381; for (let i = 0; i < t.length; i++) n = ((n * 33) ^ t.charCodeAt(i)) >>> 0; return n.toString(36); };
  /* die-off: the most of OUR colonists dead inside any 300-tick window (a famine or massacre shows here, a slow trickle does not) */
  let dieoff = 0; for (let i = 0, j = 0; i < ourDeaths.length; i++) { while (ourDeaths[i] - ourDeaths[j] >= 300) j++; dieoff = Math.max(dieoff, i - j + 1); }
  const out = { ms: Math.round(performance.now() - T0), alive: s.agents.filter(a => a.alive && !a.fac).length, dead: seenDead.size, starve, thirst, alive0, dieoff, causes: {}, ours, minAlive, pticks, born: s.agents.filter(a => !a.fac).length - alive0 };
  for (const a of s.agents) if (!a.alive) { const c = String(a.cause || a.death || '?').slice(0, 24); out.causes[c] = (out.causes[c] || 0) + 1; }
  out.hash = h(JSON.stringify(s.agents) + '|' + JSON.stringify(s.store));
  if (wantLog) out.log = (window.AGON_BRAINLOG || []).map(r => [r[2], r[3].map(v => Math.round(v * 1000) / 1000)]);
  return out; }"""
def run(biome, seed, P, T=6000, want_log=False):
    with sync_playwright() as pw:
        b = pw.chromium.launch(); pg = b.new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
        pg.add_init_script("window.AGON_P=" + json.dumps(P)); pg.goto(PAGE)
        pg.wait_for_function("() => window.__agon && window.__agon.state && window.__agon.state.tick >= 0", timeout=120000)
        pg.evaluate("([b, s]) => window.__agon.setWorld(undefined, undefined, b, s)", [biome, seed]); pg.wait_for_timeout(1500)
        pg.evaluate("() => { window.AGON_BRAINLOG = []; }")
        r = pg.evaluate(JS, [T, want_log]); b.close(); r['errs'] = errs[:2]; return r
