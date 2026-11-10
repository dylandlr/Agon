"""Held-out evaluation of trained checkpoints, beside the random and scripted baselines.

Plays each run's final weights on the baselines' worlds (seed 12345 by default, never used in
training) for whole one-year episodes, and reports the same measures as results/baselines.json:

    python experiments/01_minimal_baseline/evaluate.py                       # s0 s1 s2, both modes
    python experiments/01_minimal_baseline/evaluate.py --runs s0 --modes greedy

  stochastic  actions and messages sampled from the policy, as in training
  greedy      each agent takes its most likely action and message

Each run plays its own trained population (the genotypes and appearances it was trained with).
Worlds use the same reset keys as the baselines, so terrain and starting positions match; the
baselines sample fresh individuals per world instead. Writes results/eval.json.
"""
from __future__ import annotations

import os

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

from lifesim import checkpoint as ckpt  # noqa: E402
from lifesim import env as E  # noqa: E402
from lifesim.ppo_multi import make_train  # noqa: E402
from lifesim.presets import code_version  # noqa: E402
from train import minimal_env_config, minimal_ma_config  # noqa: E402


def evaluate_run(run: str, mode: str, worlds: int, seed: int) -> dict:
    args = json.load(open(EXP / "results" / run / "history.json"))["args"]
    state = ckpt.load(EXP / "runs" / run / "checkpoint.pkl")
    params, pop = state["runner"][0], state["pop"]
    env_cfg = minimal_env_config(args["agents"], args["grid"], args["scarcity"], args["gamma"])
    if args.get("harmless_strikes"):                                    # 02's ablation: played in its own world
        env_cfg = dataclasses.replace(env_cfg, agent_strike_scale=0.0)
    cfg = minimal_ma_config(env_cfg, worlds, args["steps"], 1, args["seed"], args["encoder"],
                            args["gamma"], args["alpha"])
    net, _, _ = make_train(env_cfg, cfg)
    n, A, L, V = env_cfg.n_agents, E.N_ACTIONS, E.MSG_LEN, E.VOCAB
    swap = lambda x: jnp.swapaxes(x, 0, 1)                              # (B, N, ...) <-> (N, B, ...)

    def policy(carry, obs, mask, reset, key):
        """One tick for all agents in all worlds: obs (N, B, D), carry (N, B, H)."""
        full = jnp.concatenate([mask, jnp.ones(mask.shape[:-1] + (L * V,), bool)], -1)
        carry, logits, _ = jax.vmap(lambda p, c, o, r, m: net.apply(p, c, (o[None], r[None], m[None])))(
            params, carry, obs, reset, full)
        la, lm = logits[:, 0, :, :A], logits[:, 0, :, A:].reshape(n, worlds, L, V)
        if mode == "greedy":
            return carry, jnp.argmax(la, -1), jnp.argmax(lm, -1)
        ka, km = jax.random.split(key)
        return carry, jax.random.categorical(ka, la), jax.random.categorical(km, lm)

    def observe(s):
        return (swap(jax.vmap(lambda x: E.observe(x, env_cfg))(s)),
                swap(jax.vmap(lambda x: E.action_mask(x, env_cfg))(s)))

    def tick(c, key):
        s, carry, first = c
        obs, mask = observe(s)
        carry, action, msg = policy(carry, obs, mask, jnp.full((n, worlds), first), key)
        alive_before = s.alive                                          # (B, N)
        nxt, reward, done, info = jax.vmap(lambda st, a, m: E.step(st, a, env_cfg, m))(s, swap(action), swap(msg))
        died = info.died
        live = alive_before.astype(jnp.float32)
        out = {
            "alive_ticks": live.sum(1),
            "live_world_ticks": jnp.any(alive_before, 1).astype(jnp.float32),
            "own_reward": ((reward - info.moral_reward) * live).sum(1),
            "deaths": died.sum(1),
            "age_at_death": jnp.where(died, s.age + 1, 0).sum(1),
            "cause": jnp.stack([(died & (info.death_cause == k)).sum(1) for k in range(len(E.CAUSE_NAMES))], 1),
            "hits": info.hits.reshape(worlds, -1).sum(1),
            "gifts": jnp.any(info.gifts, axis=-1).reshape(worlds, -1).sum(1),
            "deterred": info.deterred.reshape(worlds, -1).sum(1),
            "company": info.company.reshape(worlds, -1).sum(1),
            "large_kills": info.kills[:, :, 1].sum(1),
            "winter_night_ticks": (info.winter_night[:, None] & alive_before).sum(1),
            "winter_huddle_ticks": (info.winter_night[:, None] & info.huddling).sum(1),
        }
        return (nxt, carry, False), out

    @jax.jit
    def play():
        s = jax.vmap(lambda k: E.reset(k, env_cfg, pop.genotype, pop.appearance))(
            jax.random.split(jax.random.PRNGKey(seed), worlds))
        carry = jnp.zeros((n, worlds, cfg.hidden))
        last, out = jax.lax.scan(tick, (s, carry, True), jax.random.split(jax.random.PRNGKey(seed + 1), env_cfg.max_steps))
        tot = jax.tree_util.tree_map(lambda x: x.sum(0), out)            # per world
        tot["survivors"] = last[0].alive.sum(1)
        tot["reached_year_end"] = jnp.any(last[0].alive, 1)
        return tot

    t0 = time.time()
    res = jax.tree_util.tree_map(np.asarray, play())
    alive_ticks = max(float(res["alive_ticks"].sum()), 1.0)
    deaths = float(res["deaths"].sum())
    world_ticks = max(float(res["live_world_ticks"].sum()), 1.0)
    per_k = lambda x: round(1000 * float(np.sum(x)) / alive_ticks, 3)
    return {
        "run": run, "mode": mode, "update": int(state["update"]), "worlds": worlds,
        "seconds": round(time.time() - t0, 1),
        "mean_age_at_death": round(float(res["age_at_death"].sum()) / deaths, 1) if deaths else None,
        "share_alive_at_episode_end": round(float(res["survivors"].sum()) / (worlds * n), 3),
        "share_of_worlds_reaching_year_end": round(float(res["reached_year_end"].mean()), 3),
        "survival_score_per_world_day": round((env_cfg.alive_reward * alive_ticks - env_cfg.death_penalty * deaths)
                                              / world_ticks * env_cfg.day_length, 4),
        "global_reward_per_world_day": round(float(res["own_reward"].sum()) / world_ticks * env_cfg.day_length, 4),
        "deaths": {E.CAUSE_NAMES[k]: int(c) for k, c in enumerate(res["cause"].sum(0)) if k and c},
        "per_1000_agent_ticks": {"strikes_on_agents": per_k(res["hits"]), "gifts": per_k(res["gifts"]),
                                 "deterred": per_k(res["deterred"])},
        "in_company_share": round(float(res["company"].sum()) / alive_ticks, 3),
        "winter_huddle_share": round(float(res["winter_huddle_ticks"].sum())
                                     / max(float(res["winter_night_ticks"].sum()), 1.0), 3),
        "large_prey_kills": int(res["large_kills"].sum()),
        "survivors_per_world": [int(x) for x in res["survivors"]],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["s0", "s1", "s2"])
    ap.add_argument("--modes", nargs="+", default=["stochastic", "greedy"], choices=["stochastic", "greedy"])
    ap.add_argument("--worlds", type=int, default=None, help="default: as in results/baselines.json")
    ap.add_argument("--seed", type=int, default=None, help="default: as in results/baselines.json")
    ap.add_argument("--exp-dir", default=None, help="experiment folder to read runs from and write results to "
                    "(default: this one); baselines.json is always this folder's")
    args = ap.parse_args()
    global EXP
    EXP = Path(args.exp_dir).resolve() if args.exp_dir else HERE
    base = json.load(open(HERE / "results" / "baselines.json"))
    worlds, seed = args.worlds or base["worlds"], args.seed if args.seed is not None else base["seed"]
    print(f"backend={jax.default_backend()} {worlds} worlds, seed {seed} (first run compiles)", flush=True)
    found = []
    for run in args.runs:
        for mode in args.modes:
            r = evaluate_run(run, mode, worlds, seed)
            found.append(r)
            print(json.dumps(r), flush=True)
    path = EXP / "results" / "eval.json"
    json.dump({"code_version": code_version(), "worlds": worlds, "seed": seed, "evaluations": found},
              open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
