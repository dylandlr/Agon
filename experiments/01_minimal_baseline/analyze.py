"""Behavior diagnostics on the evaluation worlds: what agents do, why they die, whom they strike.

Plays trained checkpoints (stochastic, as in training) and the random and scripted policies on
the baselines' worlds (seed 12345) and records, beyond the evaluation measures:

  actions      how often each kind of action is chosen, and what comes of it (outcomes)
  per agent    lifespan and death causes of each of the N individuals (one network each)
  thirst       at each death from thirst: distance to the nearest drinkable cell, to the nearest
               water the agent remembers, ticks since it last drank, and drinks in its life
  strikes      the victim's and striker's health and hydration against everyone's, whether the
               victim was at water, and whether the strike killed
  map          how far agents start from water, and how much of the land is near it
  critic       (trained only) how well the value head predicts the discounted return

    python experiments/01_minimal_baseline/analyze.py                         # s0-s2, random, scripted
    python experiments/01_minimal_baseline/analyze.py --policies solo_s0 random scripted --agents 1 --worlds 256

Runs on the CPU by default (JAX_PLATFORMS=cpu) so it can run beside training. Writes
results/analysis_a<agents>.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
EXP = HERE                  # experiment folder whose runs/ and results/ are read and written

from lifesim import baselines as B  # noqa: E402
from lifesim import checkpoint as ckpt  # noqa: E402
from lifesim import env as E  # noqa: E402
from lifesim.ppo_multi import make_train  # noqa: E402
from lifesim.presets import code_version  # noqa: E402
from train import minimal_env_config, minimal_ma_config  # noqa: E402

# Action groups, by name prefix
GROUPS = ["rest", "move", "grasp", "eat", "drink", "strike", "touch", "select", "place", "release", "other"]
GROUP_OF = np.array([next((k for k, g in enumerate(GROUPS[:-1]) if name.startswith(g)), len(GROUPS) - 1)
                     for name in E.ACTION_NAMES])
DIST_BINS = [0, 1, 2, 4, 8, 16, 99]          # distance histogram edges (Chebyshev cells)


def cheb_to(mask_gg, pos):
    """Chebyshev distance from pos (2,) to the nearest True cell of mask_gg (G, G); 99 if none."""
    g = mask_gg.shape[0]
    r, c = jnp.arange(g)[:, None], jnp.arange(g)[None, :]
    d = jnp.maximum(jnp.abs(r - pos[0]), jnp.abs(c - pos[1]))
    return jnp.min(jnp.where(mask_gg, d, 99))


def make_policy(name, env_cfg, worlds):
    """Returns (step_fn, extra_carry0, args). step_fn(extra, states, key) -> (extra, action, msg, value)."""
    n = env_cfg.n_agents
    if name in ("random", "scripted"):
        def act(extra, s, key):
            mask = jax.vmap(lambda x: E.action_mask(x, env_cfg))(s)                       # (B, N, A)
            if name == "random":
                a = jax.vmap(B.random_action)(jax.random.split(key, worlds), mask)
            else:
                a = jax.vmap(lambda x, m: jax.vmap(lambda i: B.scripted_forager(x, m, env_cfg, i))(
                    jnp.arange(n)))(s, mask)
            return extra, a, None, jnp.zeros((worlds, n))
        return act, (), None

    args = json.load(open(EXP / "results" / name / "history.json"))["args"]
    state = ckpt.load(EXP / "runs" / name / "checkpoint.pkl")
    params, pop = state["runner"][0], state["pop"]
    cfg = minimal_ma_config(env_cfg, worlds, args["steps"], 1, args["seed"], args["encoder"],
                            args["gamma"], args["alpha"])
    net, _, _ = make_train(env_cfg, cfg)
    A, L, V = E.N_ACTIONS, E.MSG_LEN, E.VOCAB
    swap = lambda x: jnp.swapaxes(x, 0, 1)

    def act(extra, s, key):
        carry, first = extra
        obs = swap(jax.vmap(lambda x: E.observe(x, env_cfg))(s))
        mask = swap(jax.vmap(lambda x: E.action_mask(x, env_cfg))(s))
        full = jnp.concatenate([mask, jnp.ones(mask.shape[:-1] + (L * V,), bool)], -1)
        reset = jnp.full((n, worlds), first)
        carry, logits, value = jax.vmap(lambda p, c, o, r, m: net.apply(p, c, (o[None], r[None], m[None])))(
            params, carry, obs, reset, full)
        ka, km = jax.random.split(key)
        a = jax.random.categorical(ka, logits[:, 0, :, :A])
        msg = jax.random.categorical(km, logits[:, 0, :, A:].reshape(n, worlds, L, V))
        return (carry, False), swap(a), swap(msg), swap(value[:, 0])
    return act, (jnp.zeros((n, worlds, cfg.hidden)), True), {"args": args, "pop": pop, "update": int(state["update"])}


def analyze(name, env_cfg, worlds, seed):
    hist_path = EXP / "results" / name / "history.json"
    if hist_path.exists() and json.load(open(hist_path))["args"].get("harmless_strikes"):
        env_cfg = dataclasses.replace(env_cfg, agent_strike_scale=0.0)          # 02's ablation: its own world
    n, T = env_cfg.n_agents, env_cfg.max_steps
    act, extra0, meta = make_policy(name, env_cfg, worlds)
    pop = meta["pop"] if meta else None
    group = jnp.asarray(GROUP_OF)
    bins = jnp.asarray(DIST_BINS)
    hist = lambda d, w: jnp.zeros(len(DIST_BINS) - 1).at[jnp.clip(jnp.searchsorted(bins, d, side="right") - 1, 0,
                                                                  len(DIST_BINS) - 2)].add(w)

    def tick(c, key):
        s, extra, since_drink, drinks = c
        extra, a, msg, value = act(extra, s, key)
        alive = s.alive                                                                # (B, N)
        nxt, reward, done, info = jax.vmap(lambda st, aa, m: E.step(st, aa, env_cfg, m))(s, a, msg) \
            if msg is not None else jax.vmap(lambda st, aa: E.step(st, aa, env_cfg))(s, a)
        live = alive.astype(jnp.float32)
        drink_now = (info.outcome == E.OUT_DRINK) & alive
        since_drink = jnp.where(drink_now, 0, since_drink + 1)
        drinks = drinks + drink_now
        water = jax.vmap(lambda t: E.drinkable(t))(s.terrain)                          # (B, G, G)
        d_water = jax.vmap(lambda w, ps: jax.vmap(lambda p: cheb_to(w, p))(ps))(water, s.pos)          # (B, N)
        d_known = jax.vmap(lambda mm, ps: jax.vmap(lambda m, p: cheb_to(m[..., 0] > 0, p))(mm, ps))(s.mind_map, s.pos)
        died = info.died
        thirst = died & (info.death_cause == E.CAUSE_NAMES.index("thirst"))
        tw = thirst.astype(jnp.float32)
        at_water = (d_water <= 1)
        # Strikes: hits[b, i, j] = i struck j this tick
        hits = info.hits.astype(jnp.float32)                                            # (B, N, N)
        victim_hits = hits.sum(1)                                                       # (B, N) times struck
        striker_hits = hits.sum(2)                                                      # (B, N) strikes made
        violent = died & (info.death_cause == E.CAUSE_NAMES.index("violence"))
        out = {
            "actions": jnp.zeros(len(GROUPS)).at[group[a].reshape(-1)].add(live.reshape(-1)),
            "outcomes": jnp.zeros(len(E.OUTCOME_NAMES)).at[info.outcome.reshape(-1)].add(live.reshape(-1)),
            "agent_alive_ticks": live.sum(0),
            "agent_deaths": died.sum(0),
            "agent_cause": jnp.stack([(died & (info.death_cause == k)).sum(0) for k in range(len(E.CAUSE_NAMES))], 1),
            "agent_strikes": striker_hits.sum(0),
            "alive_ticks": live.sum(),
            "health_sum": (s.health * live).sum(),
            "hydration_sum": (s.hydration * live).sum(),
            "at_water_ticks": (at_water * live).sum(),
            "thirst_deaths": tw.sum(),
            "thirst_d_water_hist": hist(d_water.reshape(-1), tw.reshape(-1)),
            "thirst_d_known_hist": hist(d_known.reshape(-1), tw.reshape(-1)),
            "thirst_knew_no_water": ((d_known >= 99) * tw).sum(),
            "thirst_since_drink_sum": (since_drink * tw).sum(),
            "thirst_drinks_sum": (drinks * tw).sum(),
            "thirst_never_drank": ((drinks == 0) * tw).sum(),
            "all_deaths_drinks_sum": (drinks * died).sum(),
            "deaths": died.sum(),
            "hits": hits.sum(),
            "victim_health_sum": (victim_hits * s.health).sum(),
            "victim_hydration_sum": (victim_hits * s.hydration).sum(),
            "victim_at_water": (victim_hits * at_water).sum(),
            "victim_weak": (victim_hits * (s.health < 0.3)).sum(),
            "striker_health_sum": (striker_hits * s.health).sum(),
            "striker_hydration_sum": (striker_hits * s.hydration).sum(),
            "striker_at_water": (striker_hits * at_water).sum(),
            "weak_ticks": ((s.health < 0.3) * live).sum(),
            "hits_that_killed": (victim_hits * violent).sum(),
            "violent_deaths": violent.sum(),
            "value": value, "reward": reward, "alive": alive, "died": died,
        }
        return (nxt, extra, since_drink, drinks), out

    @jax.jit
    def play():
        keys = jax.random.split(jax.random.PRNGKey(seed), worlds)
        s = jax.vmap(lambda k: E.reset(k, env_cfg, pop.genotype, pop.appearance))(keys) if pop is not None \
            else jax.vmap(lambda k: E.reset(k, env_cfg))(keys)
        water = jax.vmap(E.drinkable)(s.terrain)
        start_d = jax.vmap(lambda w, ps: jax.vmap(lambda p: cheb_to(w, p))(ps))(water, s.pos)
        g = env_cfg.grid_size
        cells = jnp.stack(jnp.meshgrid(jnp.arange(g), jnp.arange(g), indexing="ij"), -1).reshape(-1, 2)
        land = jax.vmap(lambda t: (t != E.WATER) & (t != E.ROCK))(s.terrain).reshape(worlds, -1)
        cell_d = jax.vmap(lambda w: jax.vmap(lambda p: cheb_to(w, p))(cells))(water)                  # (B, G*G)
        zero = jnp.zeros((worlds, n), jnp.int32)
        _, out = jax.lax.scan(tick, (s, extra0, zero, zero), jax.random.split(jax.random.PRNGKey(seed + 1), T))
        per = {k: out.pop(k) for k in ("value", "reward", "alive", "died")}
        tot = jax.tree_util.tree_map(lambda x: x.sum(0), out)
        tot["start_d_hist"] = hist(start_d.reshape(-1), jnp.ones(start_d.size))
        tot["land_d_hist"] = hist(cell_d.reshape(-1), land.reshape(-1).astype(jnp.float32))
        tot["water_cells"] = water.sum() / worlds
        return tot, per

    t0 = time.time()
    tot, per = play()
    tot = jax.tree_util.tree_map(np.asarray, tot)
    r = summarize(name, tot, per, env_cfg, meta)
    r["seconds"] = round(time.time() - t0, 1)
    return r


def explained_variance(per, gamma, horizon_cut):
    """Value head against the realized discounted return of the training reward, per life. Lives
    still running at episode end are cut off; ticks within horizon_cut of the end are dropped so
    the missing tail is negligible (gamma^horizon_cut)."""
    v, r, alive, died = (np.asarray(per[k]) for k in ("value", "reward", "alive", "died"))
    T = r.shape[0]
    G = np.zeros_like(r)
    nxt = np.zeros(r.shape[1:], r.dtype)
    for t in range(T - 1, -1, -1):
        nxt = r[t] + gamma * np.where(died[t], 0.0, nxt)
        G[t] = nxt
    keep = alive.copy()
    keep[T - horizon_cut:] = False
    g, vv = G[keep], v[keep]
    return {"explained_variance": round(float(1 - np.var(g - vv) / np.var(g)), 3),
            "corr": round(float(np.corrcoef(g, vv)[0, 1]), 3),
            "mean_return": round(float(g.mean()), 3), "mean_value": round(float(vv.mean()), 3), "n": int(keep.sum())}


def summarize(name, t, per, env_cfg, meta):
    alive = max(float(t["alive_ticks"]), 1.0)
    hits = max(float(t["hits"]), 1.0)
    td = max(float(t["thirst_deaths"]), 1.0)
    share = lambda h: [round(float(x) / max(float(h.sum()), 1.0), 3) for x in h]
    edges = [f"{a}-{b - 1}" if b - 1 > a else f"{a}" for a, b in zip(DIST_BINS, DIST_BINS[1:])]
    edges[-1] = f"{DIST_BINS[-2]}+"
    ad = np.maximum(t["agent_deaths"], 1)
    r = {
        "policy": name, "agents": env_cfg.n_agents,
        "actions_share": dict(zip(GROUPS, share(t["actions"]))),
        "outcomes_share": {k: v for k, v in zip(E.OUTCOME_NAMES, share(t["outcomes"])) if v > 0},
        "per_agent": {
            "lifespan": [round(float(x), 1) for x in t["agent_alive_ticks"] / ad],
            "deaths": [int(x) for x in t["agent_deaths"]],
            "violence_deaths": [int(x) for x in t["agent_cause"][:, E.CAUSE_NAMES.index("violence")]],
            "thirst_deaths": [int(x) for x in t["agent_cause"][:, E.CAUSE_NAMES.index("thirst")]],
            "strikes_made": [int(x) for x in t["agent_strikes"]],
        },
        "population": {"health": round(float(t["health_sum"]) / alive, 3),
                       "hydration": round(float(t["hydration_sum"]) / alive, 3),
                       "share_at_water": round(float(t["at_water_ticks"]) / alive, 3),
                       "share_weak": round(float(t["weak_ticks"]) / alive, 3),
                       "drinks_per_life": round(float(t["all_deaths_drinks_sum"]) / max(float(t["deaths"]), 1.0), 2)},
        "thirst_deaths": {
            "count": int(t["thirst_deaths"]),
            "distance_bins": edges,
            "to_nearest_water": share(t["thirst_d_water_hist"]),
            "to_nearest_remembered_water": share(t["thirst_d_known_hist"]),
            "remembered_no_water": round(float(t["thirst_knew_no_water"]) / td, 3),
            "never_drank": round(float(t["thirst_never_drank"]) / td, 3),
            "mean_ticks_since_drink": round(float(t["thirst_since_drink_sum"]) / td, 1),
            "mean_drinks_in_life": round(float(t["thirst_drinks_sum"]) / td, 2),
        },
        "strikes": {
            "count": int(t["hits"]),
            "victim_health": round(float(t["victim_health_sum"]) / hits, 3),
            "victim_hydration": round(float(t["victim_hydration_sum"]) / hits, 3),
            "victim_at_water": round(float(t["victim_at_water"]) / hits, 3),
            "victim_weak": round(float(t["victim_weak"]) / hits, 3),
            "striker_health": round(float(t["striker_health_sum"]) / hits, 3),
            "striker_hydration": round(float(t["striker_hydration_sum"]) / hits, 3),
            "striker_at_water": round(float(t["striker_at_water"]) / hits, 3),
            "share_that_killed": round(float(t["hits_that_killed"]) / hits, 3),
            "violent_deaths": int(t["violent_deaths"]),
        },
        "map": {"water_cells_per_world": round(float(t["water_cells"]), 1),
                "distance_bins": edges,
                "start_distance_to_water": share(t["start_d_hist"]),
                "land_distance_to_water": share(t["land_d_hist"])},
    }
    if meta:
        r["update"] = meta["update"]
        r["critic"] = explained_variance(per, meta["args"]["gamma"], horizon_cut=1000)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="+", default=["s0", "s1", "s2", "random", "scripted"],
                    help="run names (trained checkpoints), random, scripted")
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--exp-dir", default=None, help="experiment folder to read runs from and write results to "
                    "(default: this one); baselines.json is always this folder's")
    args = ap.parse_args()
    global EXP
    EXP = Path(args.exp_dir).resolve() if args.exp_dir else HERE
    env_cfg = minimal_env_config(agents=args.agents)
    print(f"backend={jax.default_backend()} {args.agents} agents, {args.worlds} worlds, seed {args.seed}", flush=True)
    found = []
    for name in args.policies:
        r = analyze(name, env_cfg, args.worlds, args.seed)
        found.append(r)
        print(json.dumps(r), flush=True)
    path = EXP / "results" / f"analysis_a{args.agents}.json"
    json.dump({"code_version": code_version(), "agents": args.agents, "worlds": args.worlds, "seed": args.seed,
               "analyses": found}, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
