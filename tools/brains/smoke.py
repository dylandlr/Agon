import json, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
R = {(r['biome_'], r['seed']): r for r in json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'ref_rules.json')))['B']}
def one(j):
    b, s, P, lab = j; r = run(b, s, P, 6000, P.get('brainLog', 0)); n = len(r.pop('log', []))
    print(b, s, lab, 'MATCH' if r['hash'] == R[(b, s)]['hash'] else 'diff', 'ref-alive', R[(b, s)]['alive'], {k: r[k] for k in ('alive', 'dead', 'starve', 'thirst', 'errs')}, 'logrows', n, flush=True)
jobs = [('temperate', 21, {'paused': 1}, 'off'), ('jungle', 3, {'paused': 1, 'brainLog': 1}, 'log')]
with ThreadPoolExecutor(2) as ex: list(ex.map(one, jobs))
