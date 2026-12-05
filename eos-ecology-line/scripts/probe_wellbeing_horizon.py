"""How far ahead does felt well-being alone see a death?

value.death_auc_gain credits the critic only with what it adds to felt well-being W when ranking
who dies within k ticks (ppo_multi.death_rank, docs/tickets/T-27). If W already ranks them almost
perfectly at some k, the critic has no room there and the figure can only read about 0. This rolls
the world with random legal actions, with no network, and reports W's own AUC at several horizons.

    python scripts/probe_wellbeing_horizon.py stage1 [ticks=1500] [worlds=2]     # CPU, a few minutes
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax
import jax.numpy as jnp
import numpy as np

import _probe_common as bm  # noqa: E402
import lifesim.env as E  # noqa: E402
from lifesim.ppo_multi import death_rank, hazard_labels  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "stage1"
ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
worlds = int(sys.argv[3]) if len(sys.argv) > 3 else 2
env_cfg, _ = bm.build(name)
n = env_cfg.n_agents


def one_world(seed):
    key = jax.random.PRNGKey(seed)
    s = E.reset(key, env_cfg)
    step = jax.jit(lambda s, k: E.step(s, jax.random.categorical(k, jnp.where(E.action_mask(s, env_cfg), 0.0, -1e9)), env_cfg))
    W, D, V = [], [], []
    for _ in range(ticks):
        key, k = jax.random.split(key)
        W.append(np.asarray(E.felt_wellbeing(s, env_cfg))); V.append(np.asarray(s.alive))
        s, _, done, info = step(s, k)
        D.append(np.asarray(info.died))
        if not np.asarray(s.alive).any():
            break
    return np.stack(W), np.stack(D), np.stack(V)


out = {"preset": name, "ticks": ticks, "worlds": worlds, "horizons": {}}
runs = [one_world(100 + w) for w in range(worlds)]
out["deaths"] = int(sum(d.sum() for _, d, _ in runs))
out["agent_steps"] = int(sum(v.sum() for _, _, v in runs))
for k in (6, 12, 24, 48, 96, 192, 384):
    num = den = dying = living = 0.0
    for W, D, V in runs:
        T = len(W)
        if T <= k:
            continue
        label, _ = hazard_labels(jnp.asarray(D), k)
        settled = (np.arange(T) <= T - k)[:, None]
        _, auc_w, n_die, n_live = (float(x) for x in death_rank(jnp.zeros_like(jnp.asarray(W)), jnp.asarray(W), label,
                                                                 jnp.asarray(V & settled)))
        if np.isfinite(auc_w):
            num += auc_w * n_die * n_live; den += n_die * n_live; dying += n_die; living += n_live
    out["horizons"][k] = {"days": round(k / env_cfg.day_length, 2), "auc_wellbeing": round(num / den, 4) if den else None,
                          "dying_steps": int(dying), "surviving_steps": int(living)}
print(json.dumps(out, indent=1))
