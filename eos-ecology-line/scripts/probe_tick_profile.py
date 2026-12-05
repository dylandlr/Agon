"""Where does a tick go? society30-shaped config, CPU. Ratios, not absolute GPU numbers."""
import sys, time, json, dataclasses
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, jax, jax.numpy as jnp
import lifesim.env as E
from lifesim import genotype as gt
from lifesim.policy import make_network, sample_outputs
import _probe_common as m  # noqa: E402

name = sys.argv[1]; N_over = int(sys.argv[2]) if len(sys.argv) > 2 else None; B = int(sys.argv[3]) if len(sys.argv) > 3 else 2
over = {"agents": N_over} if N_over else {}
c, p = m.build(name, **over)
N = c.n_agents; D = E.obs_dim(c); A = E.N_ACTIONS; M = E.EXTRA_LOGITS; H = 128
net = make_network(c, hidden=H, encoder="conv", messages=True, world_model=True)
key = jax.random.PRNGKey(0)
geno = gt.sample(key, N); app = jax.random.uniform(key, (N, E.N_APPEARANCE))
reset = jax.jit(lambda k: jax.vmap(lambda kk: E.reset(kk, c, geno, app))(jax.random.split(k, B)))
step = jax.jit(lambda s, a, msg: jax.vmap(lambda ss, aa, mm: E.step(ss, aa, c, mm))(s, a, msg))
obsf = jax.jit(lambda s: (jax.vmap(lambda ss: E.observe(ss, c))(s), jax.vmap(lambda ss: E.action_mask(ss, c))(s)))
dummy = (jnp.zeros((1, B, D)), jnp.zeros((1, B), bool), jnp.ones((1, B, A + M), bool))
params = jax.vmap(lambda k: net.init(k, jnp.zeros((B, H)), dummy))(jax.random.split(key, N))
fwd = jax.jit(jax.vmap(lambda pp, cc, o, r, mk: net.apply(pp, cc, (o, r, mk))))

def timeit(f, *a, n=5):
    t = time.time(); out = f(*a); jax.block_until_ready(out); first = time.time() - t
    t = time.time()
    for _ in range(n):
        out = f(*a); jax.block_until_ready(out)
    return first, (time.time() - t) / n, out

r = {"preset": name, "N": N, "B": B, "grid": c.grid_size, "obs_dim": D}
first, per, s = timeit(reset, key, n=3); r["reset_compile_s"] = round(first, 1); r["reset_ms_per_world"] = round(1000 * per / B, 1)
first, per, (o, mk) = timeit(obsf, s); r["observe_compile_s"] = round(first, 1); r["observe_ms"] = round(1000 * per, 1)
o2 = jnp.swapaxes(o, 0, 1); mk2 = jnp.concatenate([jnp.swapaxes(mk, 0, 1), jnp.ones((N, B, M), bool)], -1)
carry = jnp.zeros((N, B, H))
first, per, (carry2, logits, val) = timeit(fwd, params, carry, o2[:, None], jnp.zeros((N, 1, B), bool), mk2[:, None]); r["forward_compile_s"] = round(first, 1); r["forward_ms"] = round(1000 * per, 1)
act, msg = sample_outputs(key, logits[:, 0])
a_b, m_b = jnp.swapaxes(act, 0, 1), jnp.swapaxes(msg, 0, 1)
first, per, _ = timeit(step, s, a_b, m_b); r["step_compile_s"] = round(first, 1); r["step_ms"] = round(1000 * per, 1)
state_bytes = sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(s)) / B
big = sorted(((x.size * x.dtype.itemsize / B, n_) for n_, x in zip(s._fields, s) if hasattr(x, "size")), reverse=True)[:8]
r["state_MB_per_world"] = round(state_bytes / 2**20, 2)
r["biggest_state_fields_MB"] = [(n_, round(b / 2**20, 2)) for b, n_ in big]
tick = r["observe_ms"] + r["forward_ms"] + r["step_ms"]
r["tick_ms"] = round(tick, 1); r["share"] = {k: round(r[k] / tick, 3) for k in ("observe_ms", "forward_ms", "step_ms")}
r["slot_steps_per_s_cpu"] = round(N * B / (tick / 1000), 1)
r["reset_cost_in_ticks"] = round(r["reset_ms_per_world"] * B / tick, 1)
print(json.dumps(r, indent=1))
