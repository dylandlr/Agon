"""DAgger: run the current brain on the training worlds, label every state it visits with the rules' choice, add to the data, retrain.
Fixes behaviour cloning's compounding error (the brain drifts into states the rules never showed it)."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
TRAIN = [('temperate', 5), ('desert', 5), ('tundra', 9), ('jungle', 9)]
brain = 'brain_bc.json'
for it in range(1, 4):
    B = json.load(open(brain))
    def one(w):
        r = run(w[0], w[1], {'paused': 1, 'brainLog': 1, 'brain': {**B, 'tau': 1.0}}, 6000, True)
        json.dump(r['log'], open(f'/tmp/brains_d{it}_{w[0]}{w[1]}.json', 'w')); print('iter', it, w, 'rows', len(r['log']), 'alive', r['alive'], 'starve', r['starve'], 'thirst', r['thirst'], r['errs'], flush=True)
    with ThreadPoolExecutor(2) as ex: list(ex.map(one, TRAIN))
    brain = f'brain_dagger{it}.json'
    print(subprocess.run(['python3', 'train_bc.py', '/tmp/brains_*.json', brain], capture_output=True, text=True).stdout, flush=True)
