"""Headless must give the same world as the browser default: compare hashes on 2 worlds, and time both."""
import json, time
from run_world import run
R = {(r['biome_'], r['seed']): r for r in json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), __import__('os').environ.get('AGON_REF', 'ref_rules.json'))))['B']}
for b, s in [('temperate', 21), ('alpine', 3)]:
    t = time.time(); r = run(b, s, {'paused': 1, 'headless': 1, **json.loads(__import__('os').environ.get('AGON_EXTRA', '{}'))}); dt = time.time() - t
    print(b, s, 'MATCH' if r['hash'] == R[(b, s)]['hash'] else 'DIFF', 'alive', r['alive'], f'{dt:.0f}s total', r['ms'], 'ms ticks', r['errs'], flush=True)
