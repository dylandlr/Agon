"""DAgger: run the current brain on the training worlds, label every state it visits with the rules' choice, add to the data, retrain.
Fixes behaviour cloning's compounding error (the brain drifts into states the rules never showed it)."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
TRAIN = [('temperate', 5), ('desert', 5), ('tundra', 9), ('jungle', 9)]
brain = 'brain_mlp1.json'
for it in range(2, 5):
    B = json.load(open(brain))
    def one(w):
        r = run(w[0], w[1], {'paused': 1, 'brainLog': 1, 'brain': {**B, 'tau': 1.0}}, 6000, True)
        json.dump(r['log'], open(f'/tmp/brdata/brains_d{it}_{w[0]}{w[1]}.json', 'w')); print('iter', it, w, 'rows', len(r['log']), 'alive', r['alive'], 'starve', r['starve'], 'thirst', r['thirst'], r['errs'], flush=True)
    with ThreadPoolExecutor(2) as ex: list(ex.map(one, TRAIN))
    brain = f'brain_mlp{it}.json'
    pr = subprocess.run(['python3', 'train_mlp.py', '/tmp/brdata/*.json', brain], capture_output=True, text=True); print(pr.stdout[-400:], pr.stderr[-400:], flush=True)
