"""Harsh worlds x several colony seeds, for several arms. Reports survivors and deaths together, because alive-at-end alone
penalises any rule that slows births and one colony seed per world cannot separate a real effect from bottleneck luck.
Usage: multiseed.py out.json name=rules[:key=val...] ...   (AGON_PAGE = built page)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from run_world import run
WORLDS = [('forest', 3), ('forest', 21), ('jungle', 3), ('jungle', 21), ('wetland', 3), ('alpine', 3), ('alpine', 21), ('tundra', 3), ('tundra', 21), ('volcanic', 3)]
SEEDS = [99, 7, 23]
import os
if os.environ.get('MS_SET') == 'mild':   # the other 14 of the 24 reference worlds, two colony seeds: they vary less
    WORLDS = [(b, sd) for b in ('badlands', 'desert', 'grassland', 'highlands', 'savanna', 'temperate') for sd in (3, 21)] + [('volcanic', 21), ('wetland', 21)]; SEEDS = [99, 7]
out_path = sys.argv[1]; arms = [a.split('=', 1) for a in sys.argv[2:]]; out = []
def one(job):
    name, src, (b, s), rs = job
    P = {'paused': 1, 'headless': 1, 'rseed': rs}
    P.update({k: float(v) for k, v in (o.split('=', 1) for o in src.split(':')[1:])})
    r = run(b, s, P); r.pop('log', None); r.update(arm=name, biome=b, seed=s, rseed=rs)
    print(name, b, s, rs, 'alive', r['alive'], 'dead', r['ours']['dead'], 'starve', r['ours']['starve'], 'cold', r['ours']['cold'], 'born', r['born'], 'min', r['minAlive'], r['errs'], flush=True)
    out.append(r); json.dump(out, open(out_path, 'w'))
with ThreadPoolExecutor(2) as ex: list(ex.map(one, [(n, s, w, rs) for n, s in arms for w in WORLDS for rs in SEEDS]))
