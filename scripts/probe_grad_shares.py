"""Which loss term drives each brain's gradient? Exact, from the real learner.

In `consolidation="pending"` mode the learner stores the raw per-agent gradient of one rollout in
memory.pending (ppo_multi.py: pending = fade*pending + grads, before clipping and Adam). The total
loss is linear in its coefficients, so running the SAME first update (same seed => same rollout,
because the weights that act are the same) with one coefficient switched off isolates that term:
    g(all) - g(imitation_coef=0) = imitation's gradient, and so on.
No reimplementation of the loss: every number comes out of ppo_multi.make_train itself.
"""
import sys, json, dataclasses, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _probe_common as bm  # noqa: E402
import numpy as np, jax, jax.numpy as jnp
from lifesim.ppo_multi import MAConfig, make_train, TRUNK

N, B, T = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
env_cfg, p = bm.build("society30", agents=N, founders=N)
base = dict(num_worlds=B, num_steps=T, total_ticks=T, consolidation="pending", world_model=True,
            num_minibatches=min(4, B), day_ticks=env_cfg.day_length, tick_scale=1.0, memory_span=env_cfg.day_length, seed=0)
variants = {
    "all":      {},
    "no_imit":  {"imitation_coef": 0.0},
    "no_vf":    {"vf_coef": 0.0},
    "no_wm":    {"wm_coef": 0.0},
    "no_ent":   {"ent_coef": 0.0, "msg_ent_coef": 0.0},
}
G, M = {}, {}
for name, kw in variants.items():
    t = time.time()
    cfg = MAConfig(**{**base, **kw})
    net, init, update = make_train(env_cfg, cfg)
    runner, pop = init(jax.random.PRNGKey(0))
    runner, m = update(runner, pop)
    G[name] = jax.tree_util.tree_map(np.asarray, runner[8].pending)
    M[name] = {k: float(np.asarray(v).mean()) for k, v in m.items() if np.asarray(v).ndim == 0}
    print(f"[{name}] {time.time()-t:.0f}s watched={M[name].get('watched_fraction')} imit_loss={M[name].get('imitation_loss')}", file=sys.stderr, flush=True)

def group(path):
    k = [getattr(q, "key", str(q)) for q in path][1]
    if k in ("pol_hidden", "pol_out"): return "policy_head"
    if k in ("msg_hidden", "msg_head"): return "message_head"
    if k in ("val_hidden", "val_out"): return "value_head"
    if k in TRUNK and k not in ("dyn1", "dyn2", "rew_hidden", "rew_out", "dec_hidden", "dec_out"): return "trunk"
    return "world_model"

def sq(tree):
    out = {}
    for path, x in jax.tree_util.tree_leaves_with_path(tree):
        g = group(path)
        out[g] = out.get(g, 0) + (x.reshape(x.shape[0], -1) ** 2).sum(1) if x.ndim >= 1 else out.get(g, 0)
    return out   # group -> (N,) squared norm

diff = lambda a, b: jax.tree_util.tree_map(lambda x, y: x - y, a, b)
terms = {"imitation": diff(G["all"], G["no_imit"]), "value": diff(G["all"], G["no_vf"]),
         "world_model": diff(G["all"], G["no_wm"]), "entropy": diff(G["all"], G["no_ent"])}
rest = G["all"]
for t_ in terms.values():
    rest = diff(rest, t_)
terms["policy_gradient"] = rest
res = {"N": N, "B": B, "T": T, "metrics_all": M["all"], "norms": {}, "share_of_sum_sq": {}}
groups = ["trunk", "policy_head", "message_head", "value_head", "world_model"]
tot = {g: 0 for g in groups}
for tn, tr in terms.items():
    s = sq(tr)
    res["norms"][tn] = {g: float(np.sqrt(np.asarray(s.get(g, np.zeros(N))).mean())) for g in groups}
    for g in groups: tot[g] += float(np.asarray(s.get(g, np.zeros(N))).mean())
for tn in terms:
    res["share_of_sum_sq"][tn] = {g: round(res["norms"][tn][g] ** 2 / max(tot[g], 1e-30), 4) for g in groups}
alls = sq(G["all"])
res["total_norm_per_agent"] = [round(float(np.sqrt(sum(np.asarray(alls[g])[i] for g in alls))), 4) for i in range(N)]
# cosine between the imitation gradient and the policy gradient on the trunk+policy head
def flat(tree, keep):
    return np.concatenate([np.asarray(x).reshape(N, -1) for path, x in jax.tree_util.tree_leaves_with_path(tree) if group(path) in keep and np.asarray(x).ndim >= 1], 1)
a, b = flat(terms["imitation"], ("trunk", "policy_head")), flat(terms["policy_gradient"], ("trunk", "policy_head"))
res["cos_imitation_vs_pg"] = [round(float((a[i] @ b[i]) / (np.linalg.norm(a[i]) * np.linalg.norm(b[i]) + 1e-30)), 4) for i in range(N)]
print(json.dumps(res, indent=1))
