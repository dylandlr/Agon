"""Do a brain's choices follow its needs? Hold one need at a fixed level for days and compare, same worlds.

Natural thirst is rare and tangled with what else went wrong in that life. Here each agent lives on with its own
memory while hydration (or satiety) is held at a level each tick; health is held too, so nobody dies of it. The
other need is held full. Paired by seed: only the held level differs.

    JAX_PLATFORMS=cpu python scripts/need_test.py --run <run folder> --out need_test.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decision_check as DC                                                    # noqa: E402
from lifesim import checkpoint as ckpt                                         # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim.policy import make_network, sample_outputs                        # noqa: E402

A, M = E.N_ACTIONS, E.EXTRA_LOGITS
SETS = {"seek_water": [E.SEEK_WATER], "drink": [E.DRINK], "seek_food": [E.SEEK_FOOD], "eat": [E.EAT], "flee": [E.FLEE], "sleep": [E.SLEEP], "rest": [E.REST],
        "move": list(range(E.MOVE_N, E.MOVE_NW + 1))}
GM = jnp.asarray([[i in v for i in range(A)] for v in SETS.values()], jnp.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--days", type=float, default=2.0)
    ap.add_argument("--settle", type=int, default=24, help="ticks at the level before counting (memory catches up)")
    ap.add_argument("--founders", type=int, default=8)
    ap.add_argument("--out", default="need_test.json")
    args = ap.parse_args()
    run = Path(args.run)
    ns = argparse.Namespace(grid=32, agents=64, underground=False, tick_minutes=30.0, run=str(run), preset=None)
    cfg, h = DC.build_cfg(ns, run)
    hidden = h.get("hidden", 128)
    state = ckpt.load(run / "checkpoint.pkl")
    params = jax.tree_util.tree_map(jnp.asarray, state["runner"][0])
    pop = state["pop"]
    net = make_network(cfg, hidden, h.get("encoder", "conv"), messages=True, world_model=bool(h.get("world_model")), msg_net=h.get("msg_net", "branch"))
    n, F = cfg.n_agents, args.founders
    dummy = (jnp.zeros((1, 1, E.obs_dim(cfg))), jnp.zeros((1, 1), bool), jnp.ones((1, 1, A + M), bool))
    fresh = jax.vmap(lambda k: net.init(k, jnp.zeros((1, hidden)), dummy))(jax.random.split(jax.random.PRNGKey(7), n))
    T = int(args.days * cfg.day_length)

    def live(P, key, hyd, sat):
        s = E.reset(jax.random.fold_in(key, 1), cfg, jax.tree_util.tree_map(jnp.asarray, pop.genotype), jnp.asarray(pop.appearance))

        def tick(c, t):
            s, carry, k = c
            k, ka = jax.random.split(k)
            s = s._replace(hydration=jnp.where(s.alive, hyd, s.hydration), satiety=jnp.where(s.alive, sat, s.satiety), health=jnp.where(s.alive, jnp.maximum(s.health, 0.9), s.health), injury=jnp.zeros_like(s.injury))
            obs, mask = E.observe(s, cfg), E.action_mask(s, cfg)
            full = jnp.concatenate([mask, jnp.ones((n, M), bool)], -1)
            carry, lg, v = jax.vmap(lambda p, c_, o_, m_: net.apply(p, c_, (o_[None, None], jnp.broadcast_to(t == 0, (1, 1)), m_[None, None])))(P, carry, obs, full)
            lg = lg[:, 0, 0]
            a, msg = sample_outputs(ka, lg)
            pr = jnp.exp(jax.nn.log_softmax(jnp.where(mask, lg[:, :A], -1e9)))
            s2, _, _, _ = E.step(s, a, cfg, msg)
            on = (s.alive & ~s.asleep)[:F].astype(jnp.float32) * (t >= args.settle)
            pg = pr[:F] @ GM.T
            can_drink, can_eat = mask[:F, E.DRINK].astype(jnp.float32) * on, mask[:F, E.EAT].astype(jnp.float32) * on
            return (s2, carry, k), dict(p=(pg * on[:, None]).sum(0), n=on.sum(), v=(v[:F, 0, 0] * on).sum(), drink_legal=can_drink.sum(), drink_when_legal=(pr[:F, E.DRINK] * can_drink).sum(), eat_legal=can_eat.sum(), eat_when_legal=(pr[:F, E.EAT] * can_eat).sum(),
                                        per=pg * on[:, None], per_n=on, asleep=(s.asleep & s.alive)[:F].sum(), alive=s.alive[:F].sum())
        _, st = jax.lax.scan(tick, (s, jnp.zeros((n, 1, hidden)), jax.random.fold_in(key, 2)), jnp.arange(T))
        return jax.tree_util.tree_map(lambda x: x.sum(0), st)

    run_ = jax.jit(live)
    rows = []
    levels = (0.95, 0.6, 0.3, 0.1)
    for label, P in (("trained", params), ("untrained", fresh)):
        for need in ("hydration", "satiety"):
            for lv in levels:
                tot, per, per_n = None, [], []
                for sd in range(args.seeds):
                    hyd, sat = (lv, 0.95) if need == "hydration" else (0.95, lv)
                    st = jax.tree_util.tree_map(np.asarray, run_(P, jax.random.PRNGKey(200 + sd), jnp.float32(hyd), jnp.float32(sat)))
                    per.append(st.pop("per"))
                    per_n.append(st.pop("per_n"))
                    tot = st if tot is None else jax.tree_util.tree_map(lambda a_, b_: a_ + b_, tot, st)
                c = max(float(tot["n"]), 1.0)
                row = dict(brain=label, need=need, level=lv, ticks=int(c), value=float(tot["v"]) / c, asleep=float(tot["asleep"]) / max(float(tot["alive"]), 1.0), **{g: float(tot["p"][i]) / c for i, g in enumerate(SETS)},
                           drink_legal=int(tot["drink_legal"]), drink_when_legal=float(tot["drink_when_legal"]) / max(float(tot["drink_legal"]), 1.0), eat_legal=int(tot["eat_legal"]), eat_when_legal=float(tot["eat_when_legal"]) / max(float(tot["eat_legal"]), 1.0))
                pn = np.sum(per_n, 0)
                pv = np.sum(per, 0) / np.maximum(pn[:, None], 1.0)
                row["per_brain_water"] = [round(float(x), 3) for x in pv[:, 0]]
                row["per_brain_food"] = [round(float(x), 3) for x in pv[:, 2]]
                rows.append(row)
                print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items() if not k.startswith("per_")}), flush=True)
                json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
