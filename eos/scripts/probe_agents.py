"""What does a brain make of a predator? Show each agent the same scene with and without one.

Reads action probabilities and the value estimate of a trained run and of untrained brains, for a
predator (or a deer, as a control) at several distances, by day and by night, healthy and hurt. No
stepping of the world: only what the network says.

    JAX_PLATFORMS=cpu python scripts/probe_agents.py --run <run folder> --out probe.json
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
import export_playback as X                                                    # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim import fauna as fa                                                # noqa: E402

THINGS = ["none", "wolf", "big cat", "bear", "deer"]
DISTS = [1, 2, 3, 5]


def groups():
    A = E.N_ACTIONS
    idx = {"flee": [E.FLEE], "strike": list(range(E.STRIKE_N, E.STRIKE_N + 8)), "move": list(range(E.MOVE_N, E.MOVE_NW + 1)),
           "seek_water": [E.SEEK_WATER], "seek_food": [E.SEEK_FOOD], "seek_shelter": [E.SEEK_SHELTER], "rest": [E.REST], "sleep": [E.SLEEP],
           "touch": list(range(E.TOUCH_N, E.TOUCH_N + 8))}
    return {k: jnp.asarray([i in v for i in range(A)]) for k, v in idx.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--spots", type=int, default=12)
    ap.add_argument("--brains", type=int, default=8, help="the founders' slots")
    ap.add_argument("--warm", type=int, default=4, help="ticks of the same scene before reading (memory settles)")
    ap.add_argument("--out", default="probe.json")
    args = ap.parse_args()
    run = Path(args.run)
    ns = argparse.Namespace(grid=32, agents=64, underground=False, tick_minutes=30.0, run=str(run), preset=None)
    cfg, h = DC.build_cfg(ns, run)
    hidden, encoder = h.get("hidden", 128), h.get("encoder", "conv")
    net, params, pop = X.load_population(run, cfg, hidden, encoder)
    n = cfg.n_agents
    dummy = (jnp.zeros((1, 1, E.obs_dim(cfg))), jnp.zeros((1, 1), bool), jnp.ones((1, 1, E.N_ACTIONS + E.EXTRA_LOGITS), bool))
    fresh = jax.vmap(lambda k: net.init(k, jnp.zeros((1, hidden)), dummy))(jax.random.split(jax.random.PRNGKey(7), n))
    s0 = E.reset(jax.random.PRNGKey(11), cfg, jax.tree_util.tree_map(jnp.asarray, pop.genotype), jnp.asarray(pop.appearance))
    off = lambda an: an._replace(alive=jnp.zeros_like(an.alive))
    s0 = s0._replace(small=off(s0.small), large=off(s0.large), predators=off(s0.predators), conditions=jnp.zeros_like(s0.conditions))
    t = np.asarray(s0.terrain)
    g = t.shape[0]
    ok = [(r, c) for r in range(2, g - 2) for c in range(2, g - 8) if (t[r, c:c + 7] != E.WATER).all()]
    rng = np.random.default_rng(0)
    spots = [ok[i] for i in rng.choice(len(ok), min(args.spots, len(ok)), replace=False)]
    night = np.asarray([bool(E.is_night(jnp.int32(i), cfg)) for i in range(cfg.day_length)])
    hour = {"day": int(np.argmax(~night)) + int((~night).sum()) // 2, "night": int(np.argmax(night))}
    SP = E.species_params(cfg)
    G = groups()

    def scene(i, spot, kind, dist, health, tick):
        pos = s0.pos.at[i].set(jnp.asarray(spot, jnp.int32))
        alive = jnp.zeros(n, bool).at[i].set(True)
        s = s0._replace(pos=pos, alive=alive, health=jnp.where(alive, health, 0.0), satiety=jnp.full(n, 0.8), hydration=jnp.full(n, 0.8),
                        energy=jnp.full(n, 0.8), stress=jnp.zeros(n), t=s0.t - s0.t % cfg.day_length + tick,
                        birth_age=jnp.full(n, int(25 * cfg.ticks_per_bio_year), jnp.int32), asleep=jnp.zeros(n, bool))
        cell = jnp.asarray(spot, jnp.int32) + jnp.asarray([0, dist], jnp.int32)
        ks = jnp.asarray([fa.IDX[x] for x in THINGS[1:]], jnp.int32)
        k = ks[jnp.maximum(kind, 0)]
        is_deer = kind == THINGS.index("deer") - 1
        is_pred = (kind >= 0) & ~is_deer

        def place(an, on):
            return an._replace(pos=an.pos.at[0].set(cell), alive=an.alive.at[0].set(on), species=an.species.at[0].set(k),
                               hp=an.hp.at[0].set(SP["hp"][k]), rest=an.rest.at[0].set(0))
        return s._replace(large=place(s.large, is_deer), predators=place(s.predators, is_pred))

    def read(p, o, m):
        full = jnp.concatenate([m, jnp.ones((E.EXTRA_LOGITS,), bool)])
        carry = jnp.zeros((1, hidden))
        for w in range(args.warm):
            carry, lg, v = net.apply(p, carry, (o[None, None], jnp.asarray([[w == 0]]), full[None, None]))
        la = jax.nn.log_softmax(jnp.where(m, lg[0, 0, :E.N_ACTIONS], -1e9))
        return jnp.exp(la), jnp.squeeze(v)

    @jax.jit
    def one(p, i, spot, kind, dist, health, tick):
        out = []
        s = scene(i, spot, kind, dist, health, tick)
        return read(p, E.observe(s, cfg)[i], E.action_mask(s, cfg)[i])

    rows = []
    for label, P in (("trained", params), ("untrained", fresh)):
        for tod, tick in hour.items():
            for health in (0.9, 0.4):
                base = {}
                for kind, thing in enumerate(THINGS):
                    for dist in ([0] if thing == "none" else DISTS):
                        acc = {k: [] for k in list(G) + ["value", "kl", "dv", "top_flee", "top_strike"]}
                        for i in range(args.brains):
                            pi = jax.tree_util.tree_map(lambda x: x[i], P)
                            for si, spot in enumerate(spots):
                                pr, v = one(pi, i, jnp.asarray(spot), jnp.int32(kind - 1), jnp.int32(dist), jnp.float32(health), jnp.int32(tick))
                                pr = np.asarray(pr)
                                if thing == "none":
                                    base[(i, si)] = (pr, float(v))
                                b, bv = base[(i, si)]
                                acc["kl"].append(float((pr * (np.log(pr + 1e-12) - np.log(b + 1e-12))).sum()))
                                acc["dv"].append(float(v) - bv)
                                acc["value"].append(float(v))
                                for k, mask in G.items():
                                    acc[k].append(float(pr[np.asarray(mask)].sum()))
                                acc["top_flee"].append(float(pr.argmax() == E.FLEE))
                                acc["top_strike"].append(float(np.asarray(G["strike"])[pr.argmax()]))
                        row = dict(brain=label, time=tod, health=health, thing=thing, dist=dist, **{k: float(np.mean(v)) for k, v in acc.items()},
                                   dv_sd=float(np.std(acc["dv"])), n=len(acc["dv"]))
                        rows.append(row)
                        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
