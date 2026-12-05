"""The need-dependence probe: does what a brain does depend on what its body needs?

Each brain is shown the same fixed set of real observations, memory reset, with one need set to
"unmet" and then to "satisfied". Nothing else in the observation differs, so unlike the replayed
rates (drink-when-thirsty against drink-when-full) there is no availability effect: water is in
reach in both or in neither (docs/REVIEW.md 2.9a).

Per need (thirst, hunger, cold):
  dP   P(matching acts | need unmet) - P(matching acts | need satisfied).   > 0: acts on the need
  dV   V(need satisfied) - V(need unmet), as the critic reports it
  dU   dV + [W(satisfied) - W(unmet)].   THE ONE TO READ. The reward is shaped by the change in
       felt well-being W, so the return from a state contains -W(state) and a critic that has
       learned only that has dV = -0.24 for thirst and dU = 0. dV > 0 does not mean "values water".
For the set as given:
  h_var, h_rank  variance and participation-ratio rank of the memory state
  needs_r2       held-out linear R2 of the eight need inputs from the memory state
  v_sd           spread of the critic's output
  entropy        of the action distribution, over waking observations only

In scripts/, not lifesim/, so the instrument does not change `code_version`. docs/tickets/T-04.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifesim import env as E  # noqa: E402
from lifesim.policy import DECODE_INDEX  # noqa: E402

# need -> (position in policy.DECODE_NAMES, the acts that answer it)
NEEDS = {"thirst": (1, ("drink", "seek_water")),
         "hunger": (0, ("eat", "seek_food")),
         "cold": (4, ("seek_shelter",))}
# need -> (unmet, satisfied), in the units the observation carries (the raw state value)
LOW_HIGH = {"thirst": (0.1, 0.9), "hunger": (0.1, 0.9), "cold": (-0.8, 0.0)}
_OWN_ASLEEP = 20      # position of `asleep` in observe()'s own-state vector


def _nwin(env_cfg):
    return env_cfg.view_size ** 2 * E.N_OBS_CHANNELS


def need_index(need, env_cfg, nwin=None):
    """Where in the flat observation this need's own value sits."""
    return (_nwin(env_cfg) if nwin is None else nwin) + DECODE_INDEX[NEEDS[need][0]]


def ASLEEP(env_cfg):
    return _nwin(env_cfg) + _OWN_ASLEEP


def wellbeing_change(need, env_cfg):
    """W(need satisfied) - W(need unmet), everything else equal. W is a sum over needs, so the rest
    cancels and this is one number per need for a given config."""
    field = {"thirst": "hydration", "hunger": "satiety", "cold": "body_temp"}[need]

    def w(v):
        x = {"satiety": 0.5, "hydration": 0.5, "body_temp": 0.0, field: v}
        return float(E.wellbeing(1.0, x["satiety"], x["hydration"], 0.5, x["body_temp"], 0.0, 1.0, env_cfg, 0.0))
    unmet, met = LOW_HIGH[need]
    return w(met) - w(unmet)


# ------------------------------------------------------------------ the fixed set

def make_probe_set(env_cfg, pop, n=512, seed=123, ticks=200):
    """(obs (n, D), mask (n, A)) as numpy: observations and legal-action masks of living, awake
    agents from one world rolled with uniform-random actions. Same seed, same set, on any machine.
    Fewer than n are returned if the world empties first."""
    import jax
    key = jax.random.PRNGKey(seed)
    s = E.reset(key, env_cfg, pop.genotype, pop.appearance)
    step = jax.jit(lambda s, a: E.step(s, a, env_cfg))
    see = jax.jit(lambda s: (E.observe(s, env_cfg), E.action_mask(s, env_cfg)))
    obs, masks, have = [], [], 0
    for _ in range(ticks):
        o, m = (np.asarray(x) for x in see(s))
        keep = np.asarray(s.alive) & ~np.asarray(s.asleep)
        obs.append(o[keep]); masks.append(m[keep]); have += int(keep.sum())
        if have >= n:
            break
        key, k = jax.random.split(key)
        s = step(s, jax.random.randint(k, (env_cfg.n_agents,), 0, E.N_ACTIONS))[0]
        if not np.asarray(s.alive).any():
            break
    return np.concatenate(obs)[:n].astype(np.float32), np.concatenate(masks)[:n].astype(bool)


# ------------------------------------------------------------------ the readings

def r2_heldout(X, Y, ridge=1.0, seed=0):
    """Mean held-out R2 of each column of Y from X by ridge regression (70/30 split). Inputs are
    standardised on the training rows and the intercept is appended AFTER scaling, so it survives
    (the bug that once zeroed it is pinned in tests/test_probe_ridge.py)."""
    idx = np.random.default_rng(seed).permutation(len(X))
    tr, te = idx[:int(0.7 * len(X))], idx[int(0.7 * len(X)):]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    live = sd > 1e-8
    Z = np.zeros_like(X, np.float64)
    Z[:, live] = (X[:, live] - mu[live]) / sd[live]
    Z = np.concatenate([Z, np.ones((len(X), 1))], 1)
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if y[te].var() < 1e-10:
            continue
        w = np.linalg.solve(Z[tr].T @ Z[tr] + ridge * np.eye(Z.shape[1]), Z[tr].T @ y[tr])
        out.append(1 - ((y[te] - Z[te] @ w) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    return float(np.mean(out)) if out else float("nan")


def effects(forward, obs, mask, env_cfg, nwin=None):
    """One brain's probe block. `forward(obs, mask) -> (probs (P, A), value (P,), h (P, H))`."""
    nwin = _nwin(env_cfg) if nwin is None else nwin
    obs = np.asarray(obs, np.float32)
    out = {}
    for need, (_, acts) in NEEDS.items():
        col, (unmet, met) = need_index(need, env_cfg, nwin), LOW_HIGH[need]
        lo, hi = obs.copy(), obs.copy()
        lo[:, col], hi[:, col] = unmet, met
        ids = [E.ACTION_NAMES.index(a) for a in acts]
        p_lo, v_lo, _ = (np.asarray(x, np.float64) for x in forward(lo, mask))
        p_hi, v_hi, _ = (np.asarray(x, np.float64) for x in forward(hi, mask))
        dv = float((v_hi - v_lo).mean())
        out[f"{need}_dP"] = float((p_lo[:, ids].sum(1) - p_hi[:, ids].sum(1)).mean())
        out[f"{need}_dV"] = dv
        out[f"{need}_dU"] = dv + wellbeing_change(need, env_cfg)
    p, v, h = (np.asarray(x, np.float64) for x in forward(obs, mask))
    hc = h - h.mean(0)
    ev = np.clip(np.linalg.eigvalsh(hc.T @ hc / len(h)), 0, None)
    needs = obs[:, [nwin + i for i in DECODE_INDEX if nwin + i < obs.shape[1]]].astype(np.float64)
    out.update(h_var=float(h.var(0).mean()),
               h_rank=float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-30)),
               needs_r2=r2_heldout(h, needs) if h.var() > 0 else 0.0,
               v_sd=float(v.std()),
               entropy=float(-(p * np.log(np.maximum(p, 1e-12))).sum(1).mean()))
    return out


def summarise(blocks):
    """The mean over brains of every field, plus the worst brain's thirst_dP."""
    out = {k: float(np.nanmean([b[k] for b in blocks])) for k in blocks[0]}
    if "thirst_dP" in out:
        out["thirst_dP_min"] = float(min(b["thirst_dP"] for b in blocks))
    return out


def due(update, last, every):
    """Probe this logged update? The first logged row always, then whenever `every` updates have
    passed since the last probe. Not `update % every == 0`: with a sparse log that never fires."""
    return every > 0 and (last is None or update - last >= every)


# ------------------------------------------------------------------ on the real network

def make_forward(net, hidden):
    """jitted (one brain's params, obs (P, D), mask (P, A)) -> (probs, value, h), memory reset."""
    import jax
    import jax.numpy as jnp
    A, M = E.N_ACTIONS, E.EXTRA_LOGITS

    @jax.jit
    def forward(p, obs, mask):
        n = obs.shape[0]
        full = jnp.concatenate([mask, jnp.ones((n, M), bool)], 1)
        _, out = net.apply(p, jnp.zeros((n, hidden)), (obs[None], jnp.ones((1, n), bool), full[None]), method=net.trace)
        return jax.nn.softmax(out["logits"][0, :, :A]), out["value"][0], out["h"][0]
    return forward


def probe_block(forward, params, obs, mask, env_cfg):
    """The `probe` entry of a history.json row: every brain's block, averaged. One brain at a time
    on purpose: vmapping the conv encoder over brains costs gigabytes on CPU."""
    import jax
    import jax.numpy as jnp
    n = jax.tree_util.tree_leaves(params)[0].shape[0]
    mask_j = jnp.asarray(mask)
    blocks = []
    for i in range(n):
        p = jax.tree_util.tree_map(lambda x: x[i], params)
        blocks.append(effects(lambda o, m: forward(p, jnp.asarray(o), mask_j), obs, mask, env_cfg))
    return {k: round(v, 5) for k, v in summarise(blocks).items()}
