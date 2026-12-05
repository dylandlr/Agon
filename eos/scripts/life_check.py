"""Where do predator safety and births come from, or break down? Trained, untrained and random agents in a run's world.

Predators: bites per hour near a hunting predator, predation deaths, and how agents meet a predator: fleeing,
ending farther away, or staying in company (two or more defenders deter most predators, so grouping is a response
too). Births, step by step: ticks when mating is possible, the share of those in which the agent chooses it,
mutual matings, conceptions, pregnancies lost with the mother, and births.

    JAX_PLATFORMS=cpu python scripts/life_check.py --run <run folder> --days 40 --seeds 2 --out life_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import decision_check as DC                                                    # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim.policy import make_network                                        # noqa: E402

KEYS = ("alive_ticks", "awake_ticks", "near_ticks", "bites", "bites_near", "flee_near", "away_near", "company_near", "company", "predation_deaths", "deaths",
        "mate_possible", "chose_mate", "chose_mate_possible", "courted", "answered", "mated", "conceived", "pregnant_ticks", "pregnant_deaths", "born")


def run(cfg, kind, seed, days, hidden, encoder, run_dir):
    key = jax.random.PRNGKey(seed)
    k_env, key = jax.random.split(key)
    n = cfg.n_agents
    state = E.reset(k_env, cfg)
    if kind != "random":
        if kind == "trained":
            import export_playback as X
            net, params, pop = X.load_population(run_dir, cfg, hidden, encoder)
            state = E.reset(k_env, cfg, jax.tree_util.tree_map(jnp.asarray, pop.genotype), jnp.asarray(pop.appearance))
        else:
            net = make_network(cfg, hidden, encoder, messages=True, world_model=True)
            dummy = (jnp.zeros((1, 1, E.obs_dim(cfg))), jnp.zeros((1, 1), bool), jnp.ones((1, 1, E.N_ACTIONS + E.EXTRA_LOGITS), bool))
            key, k_net = jax.random.split(key)
            params = jax.vmap(lambda k: net.init(k, jnp.zeros((1, hidden)), dummy))(jax.random.split(k_net, n))
        act = DC._policy(net, hidden)
        carry = jnp.zeros((n, 1, hidden))

    @jax.jit
    def tick(s, a, msg):
        P = s.predators
        hunting = P.alive & ~P.below & (P.rest <= 0)
        d = jnp.where(hunting[None], jnp.abs(s.pos[:, None, :] - P.pos[None]).max(-1), 10 ** 6)
        near = (d.min(1) <= 2) & s.alive & ~s.asleep
        nearest = jnp.argmin(d, 1)
        dp = jnp.abs(s.pos[:, None, :] - s.pos[None]).max(-1) + 10 ** 6 * (~s.alive[None] | jnp.eye(n, dtype=bool))
        comp = (dp.min(1) <= 1) & s.alive
        mask = E.action_mask(s, cfg)
        s2, _, _, info = E.step(s, a, cfg, msg)
        after = jnp.abs(s2.pos - P.pos[nearest]).max(-1)
        possible = mask[:, E.MATE] & s.alive & ~s.asleep
        chose = (a == E.MATE) & s.alive & ~s.asleep
        # courted: someone of the other sex beside it is visibly courting (an open offer to mate)
        beside = (jnp.abs(s.pos[:, None, :] - s.pos[None]).max(-1) <= 1) & ~jnp.eye(n, dtype=bool) & s.alive[None]
        courted = possible & jnp.any(beside & (s.courting[None] > 0) & (s.sex[:, None] != s.sex[None]), axis=1)
        pregnant = (s.gestation > 0) & s.alive
        f = lambda x: x.astype(jnp.int32).sum()
        out = dict(alive_ticks=f(s.alive), awake_ticks=f(s.alive & ~s.asleep), near_ticks=f(near), bites=f(info.attacked_by_predator & s.alive),
                   bites_near=f(info.attacked_by_predator & near), flee_near=f(near & (a == E.FLEE)), away_near=f(near & (after > d.min(1))),
                   company_near=f(near & comp), company=f(comp), predation_deaths=f(info.died & (info.death_cause == E.CAUSE_NAMES.index("predation"))),
                   deaths=f(info.died), mate_possible=f(possible), chose_mate=f(chose), chose_mate_possible=f(chose & possible),
                   courted=f(courted), answered=f(courted & chose), mated=f(info.mated),
                   conceived=f(info.conceived), pregnant_ticks=f(pregnant), pregnant_deaths=f(pregnant & info.died), born=f(info.born))
        return s2, out

    tot = {k: 0 for k in KEYS}
    for t in range(int(days * cfg.day_length)):
        obs, mask = E.observe(state, cfg), E.action_mask(state, cfg)
        key, k = jax.random.split(key)
        if kind == "random":
            a = jax.random.categorical(k, jnp.where(mask, 0.0, -1e9))
            msg = jnp.zeros((n, E.OUT_SLOTS), jnp.int32)
        else:
            carry, a, msg = act(params, carry, obs, mask, jnp.asarray(t == 0), k)
        state, out = tick(state, a, msg)
        for k_, v in out.items():
            tot[k_] += int(v)
        if not bool(np.asarray(state.alive).any()):
            break
    tot["days_lived"] = round((t + 1) / cfg.day_length, 1)
    tot["alive_at_end"] = int(np.asarray(state.alive).sum())
    return tot


def summary(t):
    r = lambda a, b: round(a / b, 4) if b else None
    return dict(days=t["days_lived"], alive_at_end=t["alive_at_end"], deaths=t["deaths"], predation_deaths=t["predation_deaths"],
                bites_per_100_near_ticks=r(100 * t["bites_near"], t["near_ticks"]), bites_per_1000_ticks=r(1000 * t["bites"], t["alive_ticks"]), near_share=r(t["near_ticks"], t["awake_ticks"]),
                flee_near=r(t["flee_near"], t["near_ticks"]), away_near=r(t["away_near"], t["near_ticks"]), company_near=r(t["company_near"], t["near_ticks"]), company=r(t["company"], t["alive_ticks"]),
                mate_possible_share=r(t["mate_possible"], t["awake_ticks"]), chose_mate_when_possible=r(t["chose_mate_possible"], t["mate_possible"]), chose_mate_ticks=t["chose_mate"],
                courted_ticks=t["courted"], answered_when_courted=r(t["answered"], t["courted"]),
                mated=t["mated"], conceived=t["conceived"], pregnant_ticks=t["pregnant_ticks"], pregnant_deaths=t["pregnant_deaths"], born=t["born"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--days", type=float, default=40.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--kinds", default="random,untrained,trained")
    ap.add_argument("--out", default="life_check.json")
    args = ap.parse_args()
    run_dir = Path(args.run)
    ns = argparse.Namespace(grid=32, agents=16, underground=False, tick_minutes=30.0, run=str(run_dir), preset=None)
    cfg, h = DC.build_cfg(ns, run_dir)
    hidden, encoder = h.get("hidden", 128), h.get("encoder", "conv")
    res = {}
    for kind in args.kinds.split(","):
        tots = [run(cfg, kind, s, args.days, hidden, encoder, run_dir) for s in range(args.seeds)]
        res[kind] = dict(summary={k: v for k, v in summary({k: sum(t[k] for t in tots) if k not in ("days_lived",) else min(t[k] for t in tots) for k in tots[0]}).items()},
                         per_seed=[summary(t) for t in tots])
        print(kind, json.dumps(res[kind]["summary"]), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
