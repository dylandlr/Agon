"""All 24 held-out worlds (12 biomes x seeds 3, 21), 6000 ticks, for several arms. Usage: eval24.py out.json name=brain.json|rules ...
Rules runs are checked against ref_rules.json (rules after the trade-of-places fix)."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
REF = {(r['biome_'], r['seed']): r for r in json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'ref_rules.json')))['B']}
WORLDS = sorted(REF); out_path = sys.argv[1]; arms = [a.split('=', 1) for a in sys.argv[2:]]; out = []
def one(job):
    name, src, (b, s) = job
    src, *opt = src.split(':')  # brain.json[:key=val...] keys: personal, plr, tau, absorb, fear; a bare token = personal (old form)
    kv = dict(o.split('=', 1) if '=' in o else ('personal', o) for o in opt)
    if len(opt) > 1 and '=' not in opt[1]: kv = {'personal': opt[0], 'plr': opt[1]}
    extra = {k: (v if k == 'personal' else float(v)) for k, v in kv.items() if k in ('personal', 'plr')}
    tau = float(kv.get('tau', 1.0))
    P = {'paused': 1, 'headless': 1}
    if src == 'rules': P.update({k: float(v) for k, v in kv.items()})  # e.g. rules:pneed=1:pfall=1
    else:
        P['brain'] = {**json.load(open(src)), 'tau': tau, 'follow': 1, **extra}
        if 'absorb' in kv: P['brainAbsorb'] = float(kv['absorb'])
        if 'fear' in kv: P['brainFear'] = float(kv['fear'])
    r = run(b, s, P); r.pop('log', None); r.update(arm=name, biome=b, seed=s)
    if src == 'rules' and not kv: r['ref_match'] = r['hash'] == REF[(b, s)]['hash']
    print(name, b, s, 'alive', r['alive'], 'dead', r['dead'], 'starve', r['starve'], 'thirst', r['thirst'], r.get('ref_match', ''), r['errs'], flush=True)
    out.append(r); json.dump(out, open(out_path, 'w'))
with ThreadPoolExecutor(2) as ex: list(ex.map(one, [(n, s, w) for n, s in arms for w in WORLDS]))
