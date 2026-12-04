"""Can this network represent "drink when thirsty" at all? Teach it directly, with no reinforcement learning.

One network, the real architecture and inputs, copies the arena's scripted rule that reacts to needs and predators
(behaviour cloning). If it learns the rule, the network and its inputs are fine and the fault lies in what
reinforcement learning gets to learn from. If it cannot, no training method on these inputs will work.

    python scripts/bc_test.py --steps 2000 --out runs/bc.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import arena as AR                                                             # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim.policy import make_network, sample_outputs                        # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    AR.add_args(ap)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=128)
    ap.add_argument("--score-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.set_defaults(predators=4.0, need_shock=0.02, out="runs/bc.json")
    args = ap.parse_args()
    cfg = dataclasses.replace(AR.arena_cfg(args), channel="none")
    n, A, M = cfg.n_agents, E.N_ACTIONS, E.EXTRA_LOGITS
    net = make_network(cfg, AR.HIDDEN, "conv", messages=True, world_model=False)
    dummy = (jnp.zeros((1, 1, E.obs_dim(cfg))), jnp.zeros((1, 1), bool), jnp.ones((1, 1, A + M), bool))
    params = net.init(jax.random.PRNGKey(args.seed), jnp.zeros((1, AR.HIDDEN)), dummy)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
    opt = tx.init(params)
    rule = AR.scripted("reacts", cfg)

    def world(key):
        s = E.reset(key, cfg)

        def tick(s, k):
            obs, mask = E.observe(s, cfg), E.action_mask(s, cfg)
            hunt, _ = AR.facts(s, cfg)
            a = jnp.argmax(rule(s, mask, hunt), -1)
            on = s.alive & ~s.asleep
            s2, _, _, _ = E.step(s, a, cfg, jnp.zeros((n, E.OUT_SLOTS), jnp.int32))
            return s2, (obs, mask, a, on)
        _, out = jax.lax.scan(tick, s, jax.random.split(key, args.ticks))
        return out

    @jax.jit
    def collect(key):
        obs, mask, a, on = jax.vmap(world)(jax.random.split(key, args.worlds))           # (W, T, N, ...)
        sw = lambda x: jnp.swapaxes(x, 0, 1).reshape((args.ticks, args.worlds * n) + x.shape[3:])
        return sw(obs), sw(mask), sw(a), sw(on)

    def loss(p, obs, mask, a, on):
        B = obs.shape[1]
        reset = jnp.zeros((args.ticks, B), bool).at[0].set(True)
        full = jnp.concatenate([mask, jnp.ones(mask.shape[:-1] + (M,), bool)], -1)
        _, lg, _ = net.apply(p, jnp.zeros((B, AR.HIDDEN)), (obs, reset, full))
        la = jax.nn.log_softmax(jnp.where(mask, lg[..., :A], -1e9))
        w = on.astype(jnp.float32)
        nll = -jnp.take_along_axis(la, a[..., None], -1)[..., 0]
        return (nll * w).sum() / jnp.maximum(w.sum(), 1.0), ((jnp.argmax(la, -1) == a) * w).sum() / jnp.maximum(w.sum(), 1.0)

    @jax.jit
    def step(p, opt, batch):
        (l, acc), g = jax.value_and_grad(loss, has_aux=True)(p, *batch)
        up, opt = tx.update(g, opt, p)
        return optax.apply_updates(p, up), opt, l, acc

    many = lambda p: jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), p)

    def net_policy(ps):
        def policy(carry, s, obs, mask, hunt, k, first):
            full = jnp.concatenate([mask, jnp.ones((n, M), bool)], -1)
            carry, lg, _ = jax.vmap(lambda p_, c_, o_, m_: net.apply(p_, c_, (o_[None, None], jnp.broadcast_to(first, (1, 1)), m_[None, None])))(ps, carry, obs, full)
            lg = lg[:, 0, 0]
            a, msg = sample_outputs(k, lg)
            return carry, jnp.exp(jax.nn.log_softmax(jnp.where(mask, lg[:, :A], -1e9))), a, msg
        return policy

    held = AR.held_need(cfg, net_policy)
    ev = jax.jit(lambda ps, k: AR._eval_tree(cfg, k, args.eval_worlds, args.eval_days, net_policy(ps)))
    rows, key, t0 = [], jax.random.PRNGKey(args.seed + 1), time.time()
    for u in range(args.steps + 1):
        key, k = jax.random.split(key)
        batch = collect(k)
        params, opt, l, acc = step(params, opt, batch)
        if u % args.score_every == 0:
            ps = many(params)
            sc = AR.scorecard(jax.tree_util.tree_map(np.asarray, ev(ps, jax.random.PRNGKey(5))))
            row = dict(step=u, minutes=round((time.time() - t0) / 60, 1), loss=round(float(l), 3), copies_rule=round(float(acc), 3), **held(ps), ticks_per_death=sc["ticks_per_death"], deaths=sc["deaths"],
                       bites_per_1000=sc["bites_per_1000"], flee_near=sc["flee_near"], flee_safe=sc["flee_safe"])
            rows.append(row)
            print(json.dumps(row), flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
