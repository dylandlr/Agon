"""Experiment 01's setup with one policy shared by all agents (approximate parameter sharing).

Same world, reward (own survival only) and learner as 01. The only change: all agents start from
the same weights, and after every PPO update their weights and Adam moments are replaced by the
mean over agents. Each agent still learns from its own experience and its own reward (nothing
about the incentives changes); the merge makes what any agent learns available to all. This
approximates a single shared network (MAPPO-style parameter sharing) without changing lifesim/:
each update is 16 local Adam steps per agent (4 epochs x 4 minibatches), then one merge.

    python experiments/02_shared_baseline/train.py --agent-steps 1e7 --run-name s0
    python experiments/02_shared_baseline/train.py --agent-steps 2e7 --run-name s0 --resume   # extend
    python experiments/02_shared_baseline/train.py --share none --run-name check   # = experiment 01
    python experiments/02_shared_baseline/train.py --harmless-strikes --run-name harmless_s0   # ablation

Outputs: checkpoints in runs/<run-name>/ (git-ignored), history in results/<run-name>/.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import dataclasses
import importlib.util
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from lifesim import checkpoint as ckpt  # noqa: E402
from lifesim.ppo_multi import make_train  # noqa: E402
from lifesim.presets import code_version  # noqa: E402

# Experiment 01's configuration, loaded under its own name (this file is also called train.py)
_spec = importlib.util.spec_from_file_location("exp01_train", HERE.parent / "01_minimal_baseline" / "train.py")
exp01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp01)


def per_agent(x, n):
    """Leaves with a leading agent axis (weights, Adam moments); not counters or scalars."""
    return x.ndim >= 1 and x.shape[0] == n


@jax.jit
def merge(params, opt_state):
    """Replace every agent's weights and Adam moments by the mean over agents. Also returns how far
    the agents had drifted apart: mean |w_i - mean(w)| over all weights."""
    n = jax.tree_util.tree_leaves(params)[0].shape[0]
    mean = lambda x: jnp.broadcast_to(x.mean(0, keepdims=True), x.shape) if per_agent(x, n) else x
    leaves = jax.tree_util.tree_leaves(params)
    spread = sum(jnp.abs(x - x.mean(0, keepdims=True)).sum() for x in leaves) / sum(x.size for x in leaves)
    return jax.tree_util.tree_map(mean, params), jax.tree_util.tree_map(mean, opt_state), spread


def same_start(params):
    """Every agent starts from agent 0's weights."""
    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[:1], x.shape), params)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", choices=["mean", "none"], default="mean",
                    help="mean: merge agents' weights after every update; none: experiment 01")
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--agent-steps", type=float, default=2e7)
    ap.add_argument("--encoder", choices=["conv", "mlp"], default="mlp")
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--scarcity", type=float, default=1.0)
    ap.add_argument("--harmless-strikes", action="store_true",
                    help="ablation: strikes on agents do no damage (agent_strike_scale = 0); the action stays")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--run-name", default="s0")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.code_version = code_version()

    env_cfg = exp01.minimal_env_config(args.agents, args.grid, args.scarcity, args.gamma)
    if args.harmless_strikes:
        env_cfg = dataclasses.replace(env_cfg, agent_strike_scale=0.0)
    args.agent_strike_scale = env_cfg.agent_strike_scale
    total_ticks = int(args.agent_steps // (args.worlds * args.agents))
    cfg = exp01.minimal_ma_config(env_cfg, args.worlds, args.steps, total_ticks, args.seed, args.encoder,
                                  args.gamma, args.alpha)
    out, res = HERE / "runs" / args.run_name, HERE / "results" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    net, init, update = make_train(env_cfg, cfg)
    runner, pop = init(jax.random.PRNGKey(cfg.seed))
    if args.share == "mean":
        runner = (same_start(runner[0]),) + tuple(runner[1:])
    history, acc, start, spreads = [], None, 0, []
    ck_path, hist_path = out / "checkpoint.pkl", res / "history.json"
    if args.resume and ck_path.exists():
        old = json.load(open(hist_path))["args"]
        for k in ("code_version", "share", "agents", "grid", "worlds", "steps", "encoder", "alpha", "scarcity",
                  "harmless_strikes", "seed"):
            if old.get(k, False if k == "harmless_strikes" else None) != getattr(args, k):
                raise SystemExit(f"{args.run_name}: --{k} was {old.get(k)!r}, now {getattr(args, k)!r}; "
                                 "use a new --run-name")
        state = ckpt.load(ck_path)
        runner, pop, start = state["runner"], state["pop"], int(state["update"])
        history = json.load(open(hist_path))["history"]
        print(f"resumed from update {start}", flush=True)
    elif ck_path.exists():
        raise SystemExit(f"{out} already has a checkpoint: pass --resume, or use a new --run-name")
    print(f"backend={jax.default_backend()} share={args.share} updates={cfg.num_updates} "
          f"({cfg.num_updates * cfg.num_steps * cfg.num_worlds * args.agents:,} agent-steps); "
          f"first update compiles for a few minutes", flush=True)
    t0, u0 = time.time(), start
    for u in range(start, cfg.num_updates):
        runner, m = update(runner, pop)
        if args.share == "mean":
            params, opt_state, spread = merge(runner[0], runner[1])
            runner = (params, opt_state) + tuple(runner[2:])
            spreads.append(spread)
        m = jax.tree_util.tree_map(np.asarray, m)
        acc = m if acc is None else jax.tree_util.tree_map(lambda a, x: a + x, acc, m)
        if (u + 1) % args.log_every == 0 or u == cfg.num_updates - 1:
            sps = (u + 1 - u0) * cfg.num_steps * cfg.num_worlds * args.agents / (time.time() - t0)
            row = exp01.row_from(acc, m, u, cfg, env_cfg, args.agents, sps)
            if spreads:
                row["param_spread"] = float(np.mean([float(s) for s in spreads]))
            history.append(row)
            print(json.dumps(row), flush=True)
            acc, spreads = None, []
        if (u + 1) % args.ckpt_every == 0 or u == cfg.num_updates - 1:
            ckpt.save(ck_path, {"runner": runner, "pop": pop, "update": u + 1})
            json.dump({"args": vars(args), "history": history}, open(hist_path, "w"), indent=1)
    print(f"saved: checkpoint in {out}, history in {hist_path}")


if __name__ == "__main__":
    main()
