"""Collect behaviour-cloning data: rules' eat/drink/sleep/none choices with each colonist's observation, on held-out training seeds."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
TRAIN = [('temperate', 5), ('desert', 5), ('tundra', 9), ('jungle', 9)]
def one(w):
    r = run(w[0], w[1], {'paused': 1, 'brainLog': 1}, 6000, True)
    json.dump(r['log'], open(f'/tmp/brains_{w[0]}{w[1]}.json', 'w')); print(w, len(r['log']), r['alive'], r['errs'], flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(one, TRAIN))
