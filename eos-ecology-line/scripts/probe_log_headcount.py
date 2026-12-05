"""Two checks the Drive/literature report raised (docs/REVIEW.md 2.9b and 2.9f).

    python scripts/probe_log_headcount.py        # CPU, about 10 minutes on 2 cores

1. Is the logged entropy_coef, like entropy, a mean over all brains with absent brains as 0?
   With entropy_target=0 each brain's value is exactly ent_coef or exactly 0, so
   logged * N / ent_coef must be a whole number: the count of brains that learned something.
2. What range do observations already have? (Is observation normalisation doing anything?)"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, jax
import _probe_common as bm  # noqa: E402
import lifesim.env as E
from lifesim.ppo_multi import MAConfig, make_train
N, B, T = 8, 2, 64
env_cfg, p = bm.build("society30", agents=N, founders=N)
cfg = MAConfig(num_worlds=B, num_steps=T, total_ticks=10**9, world_model=True, num_minibatches=2, agent_chunk=2,
               day_ticks=env_cfg.day_length, tick_scale=1.0, memory_span=env_cfg.day_length, seed=0)
net, init, update = make_train(env_cfg, cfg)
runner, pop = init(jax.random.PRNGKey(0))
# ---- observations
key = jax.random.PRNGKey(123)
s = E.reset(key, env_cfg, pop.genotype, pop.appearance)
stp = jax.jit(lambda s, a: E.step(s, a, env_cfg)); obf = jax.jit(lambda s: E.observe(s, env_cfg))
O = []
for t in range(200):
    o, al = np.asarray(obf(s)), np.asarray(s.alive); O.append(o[al])
    key, k = jax.random.split(key)
    s, _, _, _ = stp(s, jax.random.randint(k, (N,), 0, E.N_ACTIONS))
    if not np.asarray(s.alive).any(): break
O = np.concatenate(O).astype(np.float64)
NWIN = env_cfg.view_size ** 2 * E.N_OBS_CHANNELS
def summ(X):
    sd = X.std(0); mu = X.mean(0)
    return {"dims": int(X.shape[1]), "min": float(X.min()), "max": float(X.max()),
            "share_outside_-1_1": float((np.abs(X) > 1).mean()), "share_outside_-5_5": float((np.abs(X) > 5).mean()),
            "dims_constant": int((sd < 1e-9).sum()), "sd_p10_p50_p90_of_varying": [float(q) for q in np.percentile(sd[sd >= 1e-9], [10, 50, 90])],
            "abs_mean_p50_p90_p100": [float(q) for q in np.percentile(np.abs(mu), [50, 90, 100])],
            "dims_with_sd_over_1": int((sd > 1).sum()), "dims_with_abs_mean_over_1": int((np.abs(mu) > 1).sum())}
print(json.dumps({"n_obs": len(O), "window": summ(O[:, :NWIN]), "other": summ(O[:, NWIN:])}), flush=True)
# ---- entropy_coef head count
for u in range(1, 15):
    runner, m = update(runner, pop)
    ec, en, al = float(m["entropy_coef"]), float(m["entropy"]), int(m["alive"])
    k = ec * N / cfg.ent_coef
    print(json.dumps({"update": u, "alive": al, "entropy": round(en, 4), "entropy_coef": ec, "brains_x": round(k, 4),
                      "entropy_per_learning_brain": round(en * N / k, 4) if k > 0.01 else None}), flush=True)
