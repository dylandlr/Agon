"""Does responding to a predator pay? Scripted people meet one predator for a day, many seeds.

For each predator setting (as designed, dangerous), species, group size and response (stand still, the FLEE
skill, fight), reports attacks, deaths, health lost and predators killed per person. No learning: this
measures the world's payoffs, the thing a policy would have to discover.

    JAX_PLATFORMS=cpu python scripts/predator_encounter.py --out encounter.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from lifesim import env as E
from lifesim import fauna as fa
from lifesim.config import EnvConfig, living_world, with_tick_minutes, with_time_scale
from lifesim.threats import with_threats

N = 3
REST, FLEE, FIGHT = 0, 1, 2
POLICIES = {"stand still": REST, "flee": FLEE, "fight": FIGHT}


def world(rest, kill_below):
    cfg = living_world(EnvConfig(grid_size=24, n_agents=N, skills=True, climate_volatility=0.0, lightning_prob=0.0,
                                 season_temp=(18.0,) * 4, day_temp_swing=0.0, reward_mode="survival"))   # what training uses
    cfg = with_time_scale(cfg, 40, 40.0)
    cfg = with_threats(cfg, predator_rest=rest, predator_kill_below=kill_below)
    cfg = with_tick_minutes(cfg, 30.0)
    return dataclasses.replace(cfg, animal_sleep=0.0)


def start(cfg):
    s = E.reset(jax.random.PRNGKey(4), cfg)
    off = lambda an: an._replace(alive=jnp.zeros_like(an.alive))
    t = np.asarray(s.terrain)
    r, c = next((r, c) for r in range(3, 20) for c in range(3, 15)
                if (t[r - 1:r + 2, c - 1:c + 8] != E.WATER).all() and (t[r - 1:r + 2, c - 1:c + 8] != E.FOREST).all())
    s = s._replace(small=off(s.small), large=off(s.large), predators=off(s.predators),
                   conditions=jnp.zeros_like(s.conditions), immunity=jnp.ones(N),
                   birth_age=jnp.full(N, int(25 * cfg.ticks_per_bio_year), jnp.int32),
                   pos=jnp.asarray([(r, c), (r, c + 1), (r, c + 2)], jnp.int32))
    return s, (r, c + 5)                   # the predator starts three cells from the nearest person


def make_sim(cfg, ticks):
    deltas = E.NEIGHBORS8

    def act(s, policy):
        d = jnp.sign(s.predators.pos[0][None] - s.pos)                            # (N, 2)
        k = jnp.argmax(jnp.all(deltas[None] == d[:, None], axis=-1), axis=1)
        beside = jnp.abs(s.predators.pos[0][None] - s.pos).max(-1) <= 1
        fight = jnp.where(beside, E.STRIKE_N + k, E.MOVE_N + k)
        return jnp.where(policy == REST, E.REST, jnp.where(policy == FLEE, E.FLEE, fight)).astype(jnp.int32)

    def one(s0, key, species, active, policy, health, hour):
        P = s0.predators
        hp = E.species_params(cfg)["hp"][jnp.maximum(species, 0)]
        pred = P._replace(alive=P.alive.at[0].set(species >= 0), species=P.species.at[0].set(jnp.maximum(species, 0)), hp=P.hp.at[0].set(hp),
                          rest=P.rest.at[0].set(0), temper=P.temper.at[0].set(0.5))
        s = s0._replace(key=key, predators=pred, alive=active, health=jnp.where(active, health, 0.0),
                        t=s0.t + hour)

        def tick(st, _):
            n = st.alive.shape[0]
            st = st._replace(satiety=jnp.ones(n), hydration=jnp.ones(n), energy=jnp.ones(n), stress=jnp.zeros(n))
            st2, r, _, info = E.step(st, act(st, policy), cfg)
            return st2, (info.attacked_by_predator, info.died, info.deterred, r)

        end, (att, died, det, rew) = jax.lax.scan(tick, s, None, ticks)
        f = active.astype(jnp.float32)
        disc = cfg.shaping_gamma ** jnp.arange(ticks)
        return dict(ret=((disc[:, None] * rew).sum(0) * f).sum() / f.sum(), attacks=(att.sum(0) * f).sum() / f.sum(), died=(died.any(0) * f).sum() / f.sum(),
                    bitten=(att.any(0) * f).sum() / f.sum(), deterred=(det.sum(0) * f).sum() / f.sum(),
                    health=(end.health * f).sum() / f.sum(), pred_dead=(~end.predators.alive[0]).astype(jnp.float32))

    return jax.jit(jax.vmap(one, in_axes=(None, 0, None, None, None, None, 0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--ticks", type=int, default=48, help="48 half-hour ticks: one day")
    ap.add_argument("--out", default="encounter.json")
    args = ap.parse_args()
    keys = jax.random.split(jax.random.PRNGKey(0), args.seeds)
    settings = {"as designed": (1.0, 0.0), "dangerous": (0.25, 0.5)}
    rows = []
    for name, (rest, kill) in settings.items():
        cfg = world(rest, kill)
        s0, spot = start(cfg)
        s0 = s0._replace(predators=s0.predators._replace(pos=s0.predators.pos.at[0].set(jnp.asarray(spot, jnp.int32))))
        sim = make_sim(cfg, args.ticks)
        hours = jnp.asarray(np.random.default_rng(0).integers(0, cfg.day_length, args.seeds), jnp.int32)
        for species in ("no predator", "wolf", "big cat", "bear"):
            for size in (1, 2, 3):
                # the person nearest the predator is the last slot; a group of k is the k nearest
                active = jnp.asarray([i >= N - size for i in range(N)])
                for pol, code in POLICIES.items():
                    for health in (0.9, 0.4):
                        t0 = time.time()
                        m = sim(s0, keys, jnp.int32(fa.IDX.get(species, -1)), active, jnp.int32(code), jnp.float32(health), hours)
                        row = dict(setting=name, species=species, group=size, response=pol, start_health=health,
                                   **{k: float(jnp.mean(v)) for k, v in m.items()}, seeds=args.seeds, ticks=args.ticks)
                        rows.append(row)
                        print(json.dumps(row), f"{time.time() - t0:.1f}s", flush=True)
                        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
