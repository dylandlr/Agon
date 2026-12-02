"""Evaluate brains vs rules on canonical worlds. Rules reference: ref_rules.json."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
R = {(r['biome_'], r['seed']): r for r in json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'ref_rules.json')))['B']}
WORLDS = [('temperate', 21), ('desert', 21), ('tundra', 21), ('alpine', 3)]
brain = json.load(open(sys.argv[1])); taus = [float(t) for t in sys.argv[2].split(',')]; out = []
def one(j):
    (b, s), tau = j; P = {'paused': 1, 'headless': 1, 'brain': {**brain, 'tau': tau}}; r = run(b, s, P); r['biome'], r['seed'], r['tau'] = b, s, tau
    print(f"{b}{s:<3} tau {tau}: alive {r['alive']:>2} (rules {R[(b, s)]['alive']:>2})  dead {r['dead']} starve {r['starve']} thirst {r['thirst']} {r['errs']}", flush=True); out.append(r)
with ThreadPoolExecutor(2) as ex: list(ex.map(one, [(w, t) for t in taus for w in WORLDS]))
json.dump(out, open(sys.argv[3], 'w'))
