"""DAgger for START decisions under follow-through: the brain plays with follow on; only ticks where it actually chooses are
logged, each labelled with the rules' choice in that state (start eating / drinking / sleeping, or carry on). The original
brain was cloned per tick (mostly 'keep doing what you are doing'); under follow-through only start decisions matter.
Usage: AGON_PAGE=... dagger_follow.py init.json iters out_prefix"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
TRAIN = [('temperate', 5), ('desert', 9), ('tundra', 13), ('jungle', 17), ('grassland', 25), ('savanna', 29), ('wetland', 5), ('badlands', 9)]
D = os.environ.get('DAGGER_DIR', '/tmp/brdata_f'); os.makedirs(D, exist_ok=True); brain, iters, pre = sys.argv[1], int(sys.argv[2]), sys.argv[3]
for it in range(iters):
    B = json.load(open(brain))
    def one(w):
        r = run(w[0], w[1], {'paused': 1, 'headless': 1, 'brainLog': 1, 'brain': {**B, 'tau': 1.0, 'follow': 1}}, 6000, True)
        json.dump(r['log'], open(f'{D}/d{it}_{w[0]}{w[1]}.json', 'w'))
        lab = [0] * 5
        for o, _ in r['log']: lab[o] += 1
        print('iter', it, w, 'decisions', len(r['log']), 'labels none/eat/drink/sleep/both', lab, 'alive', r['alive'], 'starve', r['starve'], 'thirst', r['thirst'], r['errs'], flush=True)
    with ThreadPoolExecutor(2) as ex: list(ex.map(one, TRAIN))
    brain = f'{pre}_{it + 1}.json'
    pr = subprocess.run(['python3', 'train_mlp.py', f'{D}/*.json', brain], capture_output=True, text=True); print(pr.stdout[-500:], pr.stderr[-400:], flush=True)
