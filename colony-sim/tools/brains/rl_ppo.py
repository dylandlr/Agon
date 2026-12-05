"""PPO fine-tuning of the survival brain from homeostatic reward (Keramati & Gutkin 2014 style), initialised from the
DAgger brain. The game samples actions; Python recomputes log-probabilities from the logged perceived features.
Reward per colonist-tick: -deficit drive (needs below comfort) + small bonus for being free (option 'none' = working,
socialising) ; -3 on death. Usage: python3 rl_ppo.py init.json iters out_prefix
Options mode (brain 'follow'): a started meal/drink/sleep runs to its stop point, so only ticks where the brain actually
chose (log field 8 = 1) are policy samples. Each decision is credited with the discounted reward until the next decision
and discounted by gamma**(ticks elapsed) (semi-MDP), with GAE over decisions."""
import json, sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from rl_episode import episode
BIOMES = ['alpine', 'badlands', 'desert', 'forest', 'grassland', 'highlands', 'jungle', 'savanna', 'temperate', 'tundra', 'volcanic', 'wetland']
SEEDS = [5, 9, 13, 17, 25, 29]  # canonical evaluation seeds 3 and 21 are never trained on
T, GAMMA, LAM, CLIP, LR = 2000, 0.99, 0.95, 0.2, 3e-4
init, iters, pre = sys.argv[1], int(sys.argv[2]), sys.argv[3]
B = json.load(open(init)); B.pop('hold', None); B['tau'] = B.get('tau', 1.0); B['follow'] = 1
P = {k: np.array(B[k], float) for k in ('W1', 'b1', 'W2', 'b2')}; mu, sd = np.array(B['mu']), np.array(B['sd'])
rng = np.random.default_rng(1); F = len(mu); H = 32
C = {'W1': rng.normal(0, 1 / np.sqrt(F), (H, F)), 'b1': np.zeros(H), 'W2': rng.normal(0, 1 / np.sqrt(H), (1, H)), 'b2': np.zeros(1)}
def adam_state(D): return {k: [np.zeros_like(v), np.zeros_like(v)] for k, v in D.items()}
AP, AC = adam_state(P), adam_state(C); STEP = {'P': 0, 'C': 0}  # separate Adam step counts per network (bias correction)
def adam(D, S, G, lr, who):
    STEP[who] += 1; t = STEP[who]
    for k in D: m, v = S[k]; m[:] = 0.9 * m + 0.1 * G[k]; v[:] = 0.999 * v + 0.001 * G[k] ** 2; D[k] -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
def net(D, Z): h = np.tanh(Z @ D['W1'].T + D['b1']); return h, h @ D['W2'].T + D['b2']
def drive(s, h, e): c = 0.6; return (np.maximum(0, c - s) ** 2 + np.maximum(0, c - h) ** 2 + 0.5 * np.maximum(0, 0.4 - e) ** 2) / (c * c)
def rollouts(it):
    brain = {**{k: v.round(5).tolist() for k, v in P.items()}, 'mu': mu.tolist(), 'sd': sd.tolist(), 'tau': B['tau'], 'follow': 1}
    worlds = [(BIOMES[(it * 4 + j) % 12], SEEDS[(it * 4 + j) // 12 % len(SEEDS)]) for j in range(4)]
    with ThreadPoolExecutor(2) as ex: return worlds, list(ex.map(lambda w: episode(w[0], w[1], brain, T), worlds))
for it in range(iters):
    t0 = time.time(); worlds, eps = rollouts(it); Xs, As, Taus, Rs, Advs, Rets = [], [], [], [], [], []; deaths = alive = 0; need_deaths = 0
    for ep in eps:
        by = {}
        for row in ep['log']: by.setdefault(row[0], []).append(row)
        for aid, rows in by.items():
            rows.sort(key=lambda r: r[1]); X = np.array([r[4] for r in rows]); A = np.array([r[2] for r in rows]); tau = np.array([r[3] for r in rows])
            s, h, e = (np.array([r[i] for r in rows]) for i in (5, 6, 7))
            rew = -0.05 * drive(s, h, e) + 0.003 * (A == 0)
            fate = ep['end'].get(aid, 'alive'); died = fate != 'alive'
            if died:
                deaths += 1; hunger = any(w in fate.lower() for w in ('starv', 'hunger', 'thirst', 'dehydr')); need_deaths += hunger
                rew[-1] -= 3.0 if hunger else 1.0
            else: alive += 1
            Z = (X - mu) / sd; tk = np.array([r[1] for r in rows]); D = np.flatnonzero(np.array([r[8] for r in rows]) == 1)
            Rs.append(rew.sum())
            if len(D) == 0: continue
            _, vall = net(C, Z); vall = vall[:, 0]; v = vall[D]
            ends = np.append(D[1:], len(rows))  # decision i owns rows D[i] .. ends[i]-1
            R = np.array([(rew[a:b] * GAMMA ** (tk[a:b] - tk[a])).sum() for a, b in zip(D, ends)])
            Gm = np.array([GAMMA ** ((tk[b] if b < len(rows) else tk[-1] + 1) - tk[a]) for a, b in zip(D, ends)])
            vn = np.append(v[1:], 0.0 if died else vall[-1])
            d = R + Gm * vn - v; adv = np.zeros_like(d); g = 0
            for t in range(len(d) - 1, -1, -1): g = d[t] + Gm[t] * LAM * g; adv[t] = g
            Xs.append(Z[D]); As.append(A[D]); Taus.append(tau[D]); Advs.append(adv); Rets.append(adv + v)
    Z = np.concatenate(Xs); A = np.concatenate(As); tau = np.concatenate(Taus); adv = np.concatenate(Advs); ret = np.concatenate(Rets)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    _, q0 = net(P, Z); q0 = q0 / tau[:, None]; q0 -= q0.max(1, keepdims=True); lp0 = q0[np.arange(len(A)), A] - np.log(np.exp(q0).sum(1))
    n = len(A)
    for ep_ in range(4):
        for b in np.array_split(rng.permutation(n), max(1, n // 256)):
            h, q = net(P, Z[b]); qt = q / tau[b, None]; qt -= qt.max(1, keepdims=True); p = np.exp(qt); p /= p.sum(1, keepdims=True)
            lp = np.log(p[np.arange(len(b)), A[b]] + 1e-12); ratio = np.exp(lp - lp0[b]); ab = adv[b]
            use = np.where(ab >= 0, ratio < 1 + CLIP, ratio > 1 - CLIP)  # PPO clip: gradient only where unclipped
            coef = -(ab * ratio * use) / len(b)  # d(-obj)/d(logp)
            ent_c = 0.003
            dq = (np.eye(4)[A[b]] - p) * coef[:, None]  # d(-obj)/d(logits_t)
            ent = -(p * np.log(p + 1e-12)).sum(1); dq += ent_c * p * (np.log(p + 1e-12) + ent[:, None]) / len(b)
            dq = dq / tau[b, None]
            G = {'W2': dq.T @ h, 'b2': dq.sum(0)}; dh = (dq @ P['W2']) * (1 - h * h); G['W1'] = dh.T @ Z[b]; G['b1'] = dh.sum(0)
            adam(P, AP, G, LR, 'P')
            hc, v = net(C, Z[b]); dv = (v[:, 0] - ret[b]) / len(b); Gc = {'W2': dv[None] @ hc, 'b2': dv.sum(keepdims=True)}; dhc = (dv[:, None] @ C['W2']) * (1 - hc * hc); Gc['W1'] = dhc.T @ Z[b]; Gc['b1'] = dhc.sum(0)
            adam(C, AC, Gc, 1e-3, 'C')
    mix = np.bincount(A, minlength=4) / n
    print(f"iter {it} {worlds} alive {alive} died {deaths} (needs {need_deaths}) meanR {np.mean(Rs):.2f} rows {n} mix none/eat/drink/sleep {mix.round(3)} {time.time()-t0:.0f}s {[e['errs'] for e in eps if e['errs']]}", flush=True)
    if it % 5 == 4 or it == iters - 1:
        json.dump({**{k: v.round(5).tolist() for k, v in P.items()}, 'mu': mu.tolist(), 'sd': sd.tolist(), 'tau': B['tau'], 'follow': 1}, open(f'{pre}_{it+1}.json', 'w'))
