"""Optional LLM minds for chosen agents: a world where some agents ask a language model what to do.

Off unless asked for. Each chosen agent is told in words only what it can perceive (its body, what is in sight,
which acts are possible) and names one act. Everyone else, and any agent whose answer is late, broken or not a
legal act, acts on its own network. The world's rules are unchanged.

  --llm-mode control   the named act is done (every --every ticks; the network acts in between)
  --llm-mode advise    the named act gets --advice extra logit in the network's choice, so the network can still refuse

An LLM brings human knowledge about thirst, fire and predators that nothing in this world taught it, so these runs
do not measure what agents learned or invented. Their summaries carry "llm_assisted": true: keep them apart from
the learning results.

The model is served separately, by anything with an OpenAI-style /v1/chat/completions (vLLM on Grace: see
hprc/llm_world.slurm). --llm-backend mock answers with a simple rule and needs no model, for checking the plumbing.

    python scripts/llm_world.py --run <run folder> --llm-agents 0,1,2 --llm-backend mock --days 5 --out-dir runs/llm_test
    python scripts/llm_world.py --run <run folder> --llm-agents all --llm-url http://localhost:8000/v1 --llm-model <model> --out-dir runs/llm
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import decision_check as DC                                                    # noqa: E402
import export_playback as X                                                    # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim.policy import make_network, sample_outputs                        # noqa: E402

SYSTEM = ("You are a person living in a harsh wild land, with no tools and no knowledge beyond what you are told here. "
          "You want to stay alive. Each moment you are told what you feel and see, and the acts you can do. "
          "Reply with exactly one act from the list, and nothing else.")


def parse_agents(text, n):
    """'' or 'none' = nobody, 'all', or a comma list of slots."""
    if text in ("", "none"):
        return np.zeros(n, bool)
    if text == "all":
        return np.ones(n, bool)
    chosen = np.zeros(n, bool)
    for part in text.split(","):
        i = int(part)
        if not 0 <= i < n:
            raise ValueError(f"--llm-agents: slot {i} is not in 0..{n - 1}")
        chosen[i] = True
    return chosen


def word(x, levels):
    for limit, name in levels:
        if x < limit:
            return name
    return levels[-1][1]


THIRST = [(0.15, "desperately thirsty"), (0.35, "very thirsty"), (0.6, "thirsty"), (0.85, "slightly thirsty"), (9, "not thirsty")]
HUNGER = [(0.15, "starving"), (0.35, "very hungry"), (0.6, "hungry"), (0.85, "slightly hungry"), (9, "not hungry")]
TIRED = [(0.2, "exhausted"), (0.5, "tired"), (9, "rested")]
HURT = [(0.3, "badly hurt"), (0.6, "hurt"), (0.9, "a little hurt"), (9, "unhurt")]


def _direction(delta):
    """Compass name of the step closest to a (row, col) offset, using the world's own moves."""
    step = np.sign(np.asarray(delta))
    for k in range(8):
        if (np.asarray(E.MOVE_DELTAS[1 + k]) == step).all():
            return E.ACTION_NAMES[1 + k].split("_")[1]
    return "here"


def describe(s, cfg, i, mask):
    """What agent i perceives, in words, and the names of the acts open to it. Only what its own senses give: nothing
    out of sight, and nothing the observation hides (a resting predator looks like a hunting one)."""
    me = np.asarray(s.pos[i])
    night = bool(E.is_night(s.t, cfg))
    reach = int(E.sight_radius(s, cfg)[i])
    if night:
        reach = min(reach, int(E.dark_radius(s, cfg)[i]))
    lines = [f"It is {'night' if night else 'day'}. You are {word(float(s.hydration[i]), THIRST)}, {word(float(s.satiety[i]), HUNGER)}, "
             f"{word(float(s.energy[i]), TIRED)} and {word(float(s.health[i]), HURT)}."]
    seen = []

    def nearest(cells):
        if len(cells) == 0:
            return None
        d = np.abs(cells - me).max(1)
        k = int(d.argmin())
        return (int(d[k]), cells[k]) if d[k] <= reach else None

    water = nearest(np.argwhere(np.asarray(s.terrain) == E.WATER))
    if water:
        seen.append(f"water {water[0]} steps {_direction(water[1] - me)}" if water[0] else "water right here")
    plants = nearest(np.argwhere(np.asarray(E.forage_grid(s, cfg)) > 0.05 * cfg.plant_max))
    if plants:
        seen.append(f"edible plants {plants[0]} steps {_direction(plants[1] - me)}" if plants[0] else "edible plants right here")
    SP = E.species_params(cfg)
    for an in (s.small, s.large, s.predators):
        alive = np.asarray(an.alive & ~an.below)
        for j in np.flatnonzero(alive):
            p = np.asarray(an.pos[j])
            d = int(np.abs(p - me).max())
            if d > reach:
                continue
            sp = int(an.species[j])
            size = "big" if float(SP["size"][sp]) > 0.5 else "small"
            fangs = " with fangs" if float(SP["fangs"][sp]) > 0.3 else ""
            seen.append(f"a {size} animal{fangs} {d} steps {_direction(p - me)}" if d else f"a {size} animal{fangs} right beside you")
    for j in np.flatnonzero(np.asarray(s.alive)):
        if j != i:
            d = int(np.abs(np.asarray(s.pos[j]) - me).max())
            if d <= reach:
                seen.append(f"a person {d} steps {_direction(np.asarray(s.pos[j]) - me)}" if d else "a person beside you")
    lines.append("You see: " + ("; ".join(seen) if seen else "nothing of note") + ".")
    legal = [E.ACTION_NAMES[a] for a in np.flatnonzero(np.asarray(mask))]
    lines.append("Acts you can do: " + ", ".join(legal) + ".")
    return "\n".join(lines), legal


def parse_act(reply, legal):
    """The legal act named in a reply (the longest match, so seek_water is not read as a shorter name), or None."""
    if not reply:
        return None
    text = reply.strip().lower()
    for name in sorted(legal, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9_]){re.escape(name.lower())}(?![a-z0-9_])", text):
            return name
    return None


class MockBackend:
    """A rule in place of a model, reading the same words a model would get. Checks the plumbing only."""

    def ask(self, prompts):
        out = []
        for p in prompts:
            legal = p.split("Acts you can do: ")[1].rstrip(".").split(", ")
            want = "seek_water" if "thirsty" in p and "not thirsty" not in p else "seek_food" if "hungry" in p.split("You see")[0] and "not hungry" not in p else "rest"
            out.append(want if want in legal else legal[0])
        return out


class OpenAIBackend:
    """Any server with an OpenAI-style chat endpoint. The key, if the server wants one, comes from LLM_API_KEY."""

    def __init__(self, url, model, workers=16, timeout=60.0, max_tokens=16, temperature=0.2):
        self.url, self.model, self.timeout = url.rstrip("/") + "/chat/completions", model, timeout
        self.max_tokens, self.temperature = max_tokens, temperature
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.key = os.environ.get("LLM_API_KEY")

    def _one(self, prompt):
        body = json.dumps(dict(model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
                               messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)])).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        try:
            req = urllib.request.Request(self.url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
            return None                      # the network acts instead; counted as a failure

    def ask(self, prompts):
        return list(self.pool.map(self._one, prompts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="a trained run's folder (its world and brains)")
    ap.add_argument("--untrained", action="store_true", help="the run's world with untrained brains")
    ap.add_argument("--days", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out-dir", default="runs/llm_world")
    ap.add_argument("--llm-agents", default="none", help="'none' (default), 'all', or slots such as 0,1,2")
    ap.add_argument("--llm-mode", choices=["control", "advise"], default="control")
    ap.add_argument("--llm-backend", choices=["openai", "mock"], default="openai")
    ap.add_argument("--llm-url", default="http://localhost:8000/v1")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-workers", type=int, default=16)
    ap.add_argument("--llm-timeout", type=float, default=60.0)
    ap.add_argument("--every", type=int, default=4, help="ticks between questions to the model (each costs time)")
    ap.add_argument("--advice", type=float, default=3.0, help="--llm-mode advise: logit added to the named act")
    ap.add_argument("--log-limit", type=int, default=5000, help="questions and answers to keep in llm_log.jsonl")
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--agents", type=int, default=16)
    args = ap.parse_args()
    run = Path(args.run) if args.run else None
    ns = argparse.Namespace(grid=args.grid, agents=args.agents, underground=False, tick_minutes=30.0, run=args.run, preset=None)
    cfg, h = DC.build_cfg(ns, run)
    n, A, M, hidden = cfg.n_agents, E.N_ACTIONS, E.EXTRA_LOGITS, h.get("hidden", 128)
    chosen = parse_agents(args.llm_agents, n)
    backend = None
    if chosen.any():
        if args.llm_backend == "mock":
            backend = MockBackend()
        elif not args.llm_model:
            raise SystemExit("--llm-model is required with --llm-backend openai")
        else:
            backend = OpenAIBackend(args.llm_url, args.llm_model, args.llm_workers, args.llm_timeout)
    key = jax.random.PRNGKey(args.seed)
    if run is not None and not args.untrained:
        net, params, pop = X.load_population(run, cfg, hidden, h.get("encoder", "conv"))
        s = E.reset(jax.random.fold_in(key, 1), cfg, jax.tree_util.tree_map(jnp.asarray, pop.genotype), jnp.asarray(pop.appearance))
    else:
        net = make_network(cfg, hidden, h.get("encoder", "conv"), messages=True, world_model=bool(h.get("world_model", False)), msg_net=h.get("msg_net", "branch"))
        dummy = (jnp.zeros((1, 1, E.obs_dim(cfg))), jnp.zeros((1, 1), bool), jnp.ones((1, 1, A + M), bool))
        params = jax.vmap(lambda k: net.init(k, jnp.zeros((1, hidden)), dummy))(jax.random.split(jax.random.PRNGKey(args.seed + 1), n))
        s = E.reset(jax.random.fold_in(key, 1), cfg)

    @jax.jit
    def think(carry, obs, mask, first):
        full = jnp.concatenate([mask, jnp.ones((n, M), bool)], -1)
        carry, lg, _ = jax.vmap(lambda p, c_, o_, m_: net.apply(p, c_, (o_[None, None], jnp.broadcast_to(first, (1, 1)), m_[None, None])))(params, carry, obs, full)
        return carry, lg[:, 0, 0]

    sense = jax.jit(lambda st: (E.observe(st, cfg), E.action_mask(st, cfg)))
    stepper = jax.jit(lambda st, a, m: E.step(st, a, cfg, m))
    sample = jax.jit(sample_outputs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "llm_log.jsonl", "w") if backend else None
    carry = jnp.zeros((n, 1, hidden))
    counts = dict(asked=0, used=0, failed=0, not_legal=0, logged=0)
    deaths, alive_ticks, acts = {}, np.zeros(n, np.int64), {}
    t0, llm_seconds = time.time(), 0.0
    T = int(args.days * cfg.day_length)
    for t in range(T):
        obs, mask = sense(s)
        carry, lg = think(carry, obs, mask, jnp.asarray(t == 0))
        key, k = jax.random.split(key)
        a, msg = sample(k, lg)
        a = np.array(a)
        alive = np.asarray(s.alive)
        alive_ticks += alive
        ask = np.flatnonzero(chosen & alive & ~np.asarray(s.asleep)) if backend and t % args.every == 0 else []
        if len(ask):
            mk = np.asarray(mask)
            told = [describe(s, cfg, int(i), mk[i]) for i in ask]
            t1 = time.time()
            replies = backend.ask([p for p, _ in told])
            llm_seconds += time.time() - t1
            counts["asked"] += len(ask)
            logits = np.array(lg)
            for i, (prompt, legal), reply in zip(ask, told, replies):
                name = parse_act(reply, legal)
                if reply is None:
                    counts["failed"] += 1
                elif name is None:
                    counts["not_legal"] += 1
                else:
                    counts["used"] += 1
                    act = E.ACTION_NAMES.index(name)
                    if args.llm_mode == "control":
                        a[i] = act
                    else:
                        logits[i, act] += args.advice
                        key, k2 = jax.random.split(key)
                        a[i] = int(jax.random.categorical(k2, jnp.where(mask[i], jnp.asarray(logits[i, :A]), -1e9)))
                    acts[name] = acts.get(name, 0) + 1
                if counts["logged"] < args.log_limit:
                    log.write(json.dumps(dict(t=t, agent=int(i), prompt=prompt, reply=reply, act=name, done=E.ACTION_NAMES[int(a[i])])) + "\n")
                    counts["logged"] += 1
        s, _, _, info = stepper(s, jnp.asarray(a), msg)
        for c in np.asarray(info.death_cause)[np.asarray(info.died)]:
            deaths[E.CAUSE_NAMES[int(c)]] = deaths.get(E.CAUSE_NAMES[int(c)], 0) + 1
        if not np.asarray(s.alive).any():
            break
    if log:
        log.close()
    llm, rest = chosen, ~chosen
    used = alive_ticks > 0
    summary = dict(llm_assisted=bool(backend), llm_mode=args.llm_mode if backend else None, llm_backend=args.llm_backend if backend else None, llm_model=args.llm_model if backend else None,
                   llm_agents=np.flatnonzero(chosen).tolist(), every=args.every, ticks=t + 1, days=round((t + 1) / cfg.day_length, 2), minutes=round((time.time() - t0) / 60, 1), minutes_waiting_for_llm=round(llm_seconds / 60, 1),
                   questions=counts, acts_named=dict(sorted(acts.items(), key=lambda x: -x[1])), deaths=deaths,
                   lived_ticks_llm_agents=int(alive_ticks[llm & used].sum()), lived_ticks_network_agents=int(alive_ticks[rest & used].sum()),
                   alive_at_end=int(np.asarray(s.alive).sum()), alive_at_end_llm_agents=int((np.asarray(s.alive) & llm).sum()), run=args.run, untrained=bool(args.untrained or run is None))
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
