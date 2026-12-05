"""What does each loss term do to the trunk and to need-contingency over the first updates?

The real learner (ppo_multi.make_train, window mode, 4 epochs x minibatches), the real society30
world shrunk to N founders and B worlds, same seed in every condition. After every few updates a
FIXED batch of real observations is pushed through each agent's network (memoryless, reset carry)
and four things are read:
  h_var      mean variance of the 128 GRU outputs across the batch   (0 = collapsed)
  h_rank     participation-ratio effective rank of h                  (1..128)
  needs_r2   held-out linear R^2 of the 8 need scalars from h         (does the trunk still carry them)
  v_sd       sd of V across the batch                                 (0 = constant critic)
  thirst_dP  P(drink or seek_water | water=0.1) - P(same | water=0.9) (>0 = acts on thirst)
  thirst_dV  V(water=0.9) - V(water=0.1)
             NOT ">0 = values water". The shaping term puts -W(state) into the critic's target, and
             water 0.1 -> 0.9 raises W by 0.24 at the shipped config, so shaping alone asks for
             -0.24. Read thirst_dV + 0.24 (docs/REVIEW.md 2.7 item 4, tests/test_shaping_cancels.py).
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _probe_common as bm  # noqa: E402
import numpy as np, jax, jax.numpy as jnp
import lifesim.env as E
from lifesim import genotype as gt
from lifesim.policy import DECODE_INDEX
from lifesim.ppo_multi import MAConfig, make_train

cond, budget_s = sys.argv[1], float(sys.argv[2])
N, B, T = 8, 2, 64
env_cfg, p = bm.build("society30", agents=N, founders=N)
kw = {"default": {}, "no_wm_loss": {"wm_coef": 0.0}, "no_imitation": {"imitation_coef": 0.0},
      "neither": {"wm_coef": 0.0, "imitation_coef": 0.0}}[cond]
cfg = MAConfig(**{**dict(num_worlds=B, num_steps=T, total_ticks=10**9, world_model=True, num_minibatches=min(4, B), agent_chunk=2,
                         day_ticks=env_cfg.day_length, tick_scale=1.0, memory_span=env_cfg.day_length, seed=0), **kw})
net, init, update = make_train(env_cfg, cfg)
runner, pop = init(jax.random.PRNGKey(0))
A, M, H = E.N_ACTIONS, E.EXTRA_LOGITS, 128
NWIN = env_cfg.view_size ** 2 * E.N_OBS_CHANNELS

# ---- a fixed batch of real observations (uniform-random actions, one world, same in every condition)
def collect(ticks=160):
    key = jax.random.PRNGKey(123)
    s = E.reset(key, env_cfg, pop.genotype, pop.appearance)
    stp = jax.jit(lambda s, a: E.step(s, a, env_cfg)); obf = jax.jit(lambda s: E.observe(s, env_cfg)); mkf = jax.jit(lambda s: E.action_mask(s, env_cfg))
    O, MK = [], []
    for t in range(ticks):
        o, mk, al = np.asarray(obf(s)), np.asarray(mkf(s)), np.asarray(s.alive)
        O.append(o[al]); MK.append(mk[al])
        key, k = jax.random.split(key)
        s, _, _, _ = stp(s, jax.random.randint(k, (N,), 0, A))
        if not np.asarray(s.alive).any(): break
    return np.concatenate(O), np.concatenate(MK)
OBS, MASK = collect()
OBS, MASK = OBS[:256], MASK[:256]      # 256, and one agent at a time below: the CPU conv path builds 9x64 patches per cell
P = len(OBS)
full = np.concatenate([MASK, np.ones((P, M), bool)], 1)
WATER = NWIN + DECODE_INDEX[1]
SC = NWIN + np.asarray(DECODE_INDEX)

@jax.jit
def probe(params, obs):
    def one(pp):
        _, out = net.apply(pp, jnp.zeros((P, H)), (obs[None], jnp.ones((1, P), bool), jnp.asarray(full)[None]), method=net.trace)
        pr = jax.nn.softmax(out["logits"][0, :, :A])
        return out["h"][0], out["value"][0], pr
    return jax.lax.map(one, params)

def r2_heldout(X, Y):
    rng = np.random.default_rng(0); idx = rng.permutation(len(X)); tr, te = idx[:int(.7*len(X))], idx[int(.7*len(X)):]
    mu, sd = X[tr].mean(0), X[tr].std(0); live = sd > 1e-8
    Z = np.zeros_like(X); Z[:, live] = (X[:, live] - mu[live]) / sd[live]; Z = np.concatenate([Z, np.ones((len(X), 1))], 1)
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if y[te].var() < 1e-10: continue
        w = np.linalg.solve(Z[tr].T @ Z[tr] + 1.0 * np.eye(Z.shape[1]), Z[tr].T @ y[tr])
        out.append(1 - ((y[te] - Z[te] @ w) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    return float(np.mean(out))

def read(params):
    h, v, pr = [np.asarray(x, np.float64) for x in probe(params, jnp.asarray(OBS))]
    lo, hi = OBS.copy(), OBS.copy(); lo[:, WATER] = 0.1; hi[:, WATER] = 0.9
    _, v_lo, p_lo = [np.asarray(x, np.float64) for x in probe(params, jnp.asarray(lo))]
    _, v_hi, p_hi = [np.asarray(x, np.float64) for x in probe(params, jnp.asarray(hi))]
    res = {"h_var": [], "h_rank": [], "needs_r2": [], "v_sd": [], "thirst_dP": [], "thirst_dV": [], "p_drink": [], "ent": []}
    for i in range(N):
        hc = h[i] - h[i].mean(0); ev = np.linalg.eigvalsh(hc.T @ hc / P); ev = np.clip(ev, 0, None)
        res["h_var"].append(h[i].var(0).mean()); res["h_rank"].append(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-30))
        res["needs_r2"].append(r2_heldout(h[i], OBS[:, SC].astype(np.float64)))
        res["v_sd"].append(v[i].std())
        d = lambda q: q[i][:, 11] + q[i][:, 77]
        res["thirst_dP"].append((d(p_lo) - d(p_hi)).mean()); res["thirst_dV"].append((v_hi[i] - v_lo[i]).mean())
        res["p_drink"].append(d(pr).mean()); res["ent"].append(-(pr[i] * np.log(pr[i] + 1e-12)).sum(1).mean())
    return {k: round(float(np.mean(x)), 5) for k, x in res.items()}

rows = [{"update": 0, **read(runner[0])}]
print(json.dumps(rows[-1]), flush=True)
t0, u = time.time(), 0
while time.time() - t0 < budget_s:
    runner, m = update(runner, pop); u += 1
    row = {"update": u, "sec": round(time.time() - t0), "value_ev": round(float(m["value_ev"]), 4), "entropy": round(float(m["entropy"]), 4),
           "imit": round(float(m["imitation_loss"]), 4), "watched": round(float(m["watched_fraction"]), 4),
           "wm_latent": round(float(m["wm_latent"]), 6), "wm_own": round(float(m["wm_own"]), 5), "alive": int(m["alive"]), "deaths": int(m["deaths"])}
    if u % 4 == 0 or u == 1:
        row.update(read(runner[0]))
    rows.append(row); print(json.dumps(row), flush=True)
