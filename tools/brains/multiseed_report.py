"""Compare multiseed.py runs against a base run. Usage: multiseed_report.py base.json other.json ..."""
import json, sys, math, statistics as st
def load(p): return {(r['biome'], r['seed'], r['rseed']): r for r in json.load(open(p))}
B = load(sys.argv[1])
M = [('alive', lambda r: r['alive']), ('deaths', lambda r: r['ours']['dead']), ('starved', lambda r: r['ours']['starve']), ('froze', lambda r: r['ours']['cold']),
     ('born', lambda r: r['born']), ('smallest', lambda r: r['minAlive']), ('extinct', lambda r: int(r['alive'] == 0)), ('person-ticks/1000', lambda r: r['pticks'] / 1000)]
print('base', sys.argv[1], len(B), 'runs:', '  '.join('%s %.0f' % (n, sum(f(r) for r in B.values())) for n, f in M), 'errs', sum(len(r['errs']) for r in B.values()))
for p in sys.argv[2:]:
    F = load(p); K = sorted(set(B) & set(F)); print('\n' + p, len(K), 'paired runs', 'errs', sum(len(F[k]['errs']) for k in K))
    for n, f in M:
        d = [f(F[k]) - f(B[k]) for k in K]; sd = st.stdev(d) if len(d) > 1 else 0
        t = st.mean(d) / (sd / math.sqrt(len(d))) if sd else 0
        print('  %-18s %6.0f -> %6.0f   t %+5.2f   runs up %2d down %2d' % (n, sum(f(B[k]) for k in K), sum(f(F[k]) for k in K), t, sum(x > 0 for x in d), sum(x < 0 for x in d)))
    W = sorted({k[:2] for k in K})
    print('  alive by world (3 seeds):', '  '.join('%s%d %d>%d' % (w[0][:4], w[1], sum(B[k]['alive'] for k in K if k[:2] == w), sum(F[k]['alive'] for k in K if k[:2] == w)) for w in W))
