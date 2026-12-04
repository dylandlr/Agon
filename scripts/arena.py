"""Can this learner learn at all? A small arena: needs and predators, the same network and learner.

  baselines   what scripted agents reach here: random, a fixed routine, and a rule that reacts. If the routine
              does as well as the rule, the arena does not ask for decisions and proves nothing.
  train       one learner variant, scored as it learns; PLAIN turns off everything but PPO, the others add one
              feature back each.
  report      the variants side by side.

    python scripts/arena.py baselines --out runs/arena
    python scripts/arena.py train --variant plain --out runs/arena
    python scripts/arena.py report --out runs/arena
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifesim import env as E                                                   # noqa: E402
from lifesim.config import EnvConfig, with_reproduction, with_tick_minutes, with_time_scale       # noqa: E402
from lifesim.policy import sample_outputs                                      # noqa: E402
from lifesim.ppo_multi import MAConfig, make_train                             # noqa: E402
from lifesim.threats import with_threats                                       # noqa: E402

GROUPS = {"flee": [E.FLEE], "strike": list(range(E.STRIKE_N, E.STRIKE_N + 8)), "water": [E.SEEK_WATER, E.DRINK], "food": [E.SEEK_FOOD, E.EAT],
          "sleep": [E.SLEEP], "rest": [E.REST], "move": list(range(E.MOVE_N, E.MOVE_NW + 1)), "shelter": [E.SEEK_SHELTER]}
GMASK = jnp.asarray([[i in v for i in range(E.N_ACTIONS)] for v in GROUPS.values()], jnp.float32)     # (G, A)
COND = ["awake", "thirsty", "hyd_full", "hungry", "sat_full", "hunt_1", "hunt_2", "safe", "cold", "warm"]
COLD_FELT, WARM_FELT = -0.35, -0.15          # body temperature: chilled (damage starts at cold_threshold, -0.7) and comfortable
# Share of each act in the trained routine (probe_live, the dangerous run), the rest spread over legal acts
ROUTINE = {E.SEEK_WATER: 0.33, E.SEEK_FOOD: 0.19, E.FLEE: 0.03, E.SLEEP: 0.07, E.REST: 0.01}
PLAIN = dict(channel="none", msg_frozen=True, imitation_coef=0.0, retention_coef=0.0, sleep_learning=False, world_model=False, per_agent_lr=False)
VARIANTS = {"plain": {}, "plain_lr_low": dict(lr=1e-4), "plain_lr_high": dict(lr=1e-3), "plain_gamma": dict(gamma=0.99),
            "speech": dict(channel="full", msg_frozen=False), "speech_stopgrad": dict(channel="full", msg_frozen=False, msg_net="stopgrad"),
            "imitation": dict(imitation_coef=0.5), "retention": dict(sleep_learning=True, retention_coef=0.1, consolidation="window"),
            "sleep": dict(sleep_learning=True), "world_model": dict(world_model=True), "share_trunk": dict(share_trunk=True), "gene_lr": dict(per_agent_lr=True),
            "as_trained": dict(channel="full", msg_frozen=False, imitation_coef=0.5, retention_coef=0.1, sleep_learning=True, world_model=True, per_agent_lr=True),
            "as_trained_shared": dict(channel="full", msg_frozen=False, imitation_coef=0.5, retention_coef=0.1, sleep_learning=True, world_model=True, per_agent_lr=True, share_trunk=True)}


def arena_cfg(args) -> EnvConfig:
    cfg = EnvConfig(grid_size=args.grid, n_agents=args.agents, skills=True, reward_mode="survival", climate_volatility=0.0, lightning_prob=0.0,
                    season_temp=(18.0,) * 4, day_temp_swing=0.0, shaping_gamma=args.gamma, water_fraction=args.water, plant_abundance=args.food,
                    camp_water_radius=args.camp_water, overfull_cost=args.overfull, need_shock=args.need_shock,
                    show_behaviour=args.show_behaviour)
    cfg = with_time_scale(cfg, 4 * args.episode_days if args.cold > 0 else 40, 40.0)   # cold arena: one long spring (its extremes: drought, cold snap)
    if args.reproduction:      # adult founders in half the slots, the rest free for children; conception odds as society30
        cfg = with_reproduction(dataclasses.replace(cfg, n_agents=2 * args.agents), n_founders=args.agents, offer_rests=args.offer_rests,
                                desire_weight=args.desire_weight, desire_cost=args.desire_cost)
    cfg = with_threats(cfg, disease=0.0, hazards=0.0, predator_rest=args.predator_rest, predator_kill_below=args.kill_below)
    cfg = with_tick_minutes(cfg, 30.0)
    n_pred = args.predators / (args.grid ** 2 / 1000.0)
    cfg = dataclasses.replace(cfg, predators_per_1000=n_pred, animal_sleep=0.0, max_steps=args.episode_days * cfg.day_length)
    if args.cold > 0:
        # Cold snaps that come and go, by the world's own weather: mild air that is safe in the open, and spells
        # --cold degrees colder that are safe only under cover (forest halves the gap to comfort). Drought, the
        # other extreme of spring, is made harmless here so that cold is the only thing the weather asks about.
        cfg = dataclasses.replace(cfg, season_temp=(args.base_temp,) * 4, day_temp_swing=4.0, climate_volatility=args.snap_chance,
                                  extreme_temp_shift=args.cold, drought_thirst_mult=1.0, drought_regrow_mult=1.0)
    return cfg


def facts(s, cfg):
    """Per agent (N,): the conditions each probability is read under."""
    P = s.predators
    d = jnp.abs(s.pos[:, None, :] - P.pos[None]).max(-1)
    hunt = jnp.where(P.alive[None] & (P.rest[None] <= 0), d, 10 ** 6).min(1)
    anyp = jnp.where(P.alive[None], d, 10 ** 6).min(1)
    awake = s.alive & ~s.asleep
    return hunt, jnp.stack([awake, awake & (s.hydration < 0.3), awake & (s.hydration >= 0.9), awake & (s.satiety < 0.3), awake & (s.satiety >= 0.9),
                            awake & (hunt <= 1), awake & (hunt <= 2), awake & (anyp > 5),
                            awake & (s.body_temp < COLD_FELT), awake & (s.body_temp > WARM_FELT)])        # (C, N)


def scripted(kind, cfg):
    A = E.N_ACTIONS
    weights = jnp.zeros(A).at[jnp.asarray(list(ROUTINE))].set(jnp.asarray(list(ROUTINE.values())))
    left = 1.0 - weights.sum()

    def probs(s, mask, hunt):
        if kind == "random":
            return mask / jnp.maximum(mask.sum(-1, keepdims=True), 1)
        if kind == "routine":
            w = weights + left * mask / jnp.maximum(mask.sum(-1, keepdims=True), 1)
            w = w * mask
            return w / jnp.maximum(w.sum(-1, keepdims=True), 1e-9)
        # Next to a predator, flee; else a need that is getting urgent comes first, then a predator nearby
        need = jnp.where(s.hydration < 0.5, E.SEEK_WATER, jnp.where(s.satiety < 0.5, E.SEEK_FOOD,
                         jnp.where((s.sleepiness > 0.5) | (s.energy < 0.3), E.SLEEP, E.REST)))
        urgent = (s.hydration < 0.25) | (s.satiety < 0.2)
        need = jnp.where((s.body_temp < COLD_FELT) & ~urgent, E.SEEK_SHELTER, need)     # chilled: get under cover
        pick = jnp.where((hunt <= 1) | ((hunt <= 2) & ~urgent), E.FLEE, need)
        ok = jnp.take_along_axis(mask, pick[:, None], 1)[:, 0]
        return jax.nn.one_hot(jnp.where(ok, pick, E.REST), A) * mask + 1e-6 * mask
    return probs


HIDDEN = 128


def scorecard(st):
    p, c = st["p"], st["n"].astype(float)
    rate = lambda cond, g: float(p[COND.index(cond), list(GROUPS).index(g)] / c[COND.index(cond)]) if c[COND.index(cond)] > 0 else None

    def lift(a, b):
        return round(a / b, 2) if a is not None and b else None
    alive, died = float(st["alive"]), float(st["died"])
    near = max(float(c[COND.index("hunt_2")]), 1.0)
    out = dict(company=round(float(st["company"]) / max(alive, 1), 3), near_company=round(float(st["near_company"]) / near, 3), near_away=round(float(st["away"]) / near, 3), near_closer=round(float(st["closer"]) / near, 3),
               deterred_per_1000=round(1000 * float(st["deterred"]) / max(alive, 1), 2), predators_killed=int(st["kills_pred"]), asleep=round(float(st["asleep"]) / max(alive, 1), 3), near_ticks_per_1000=round(1000 * near / max(alive, 1), 1))
    out.update(alive_ticks=int(alive), deaths=int(died), ticks_per_death=round(alive / died, 1) if died else None, bites_per_1000=round(1000 * float(st["bites"]) / max(alive, 1), 2),
               deaths_by_cause={E.CAUSE_NAMES[i]: int(k) for i, k in enumerate(st["cause"]) if i and k}, ticks={k: int(c[i]) for i, k in enumerate(COND)})
    out.update(water_thirsty=rate("thirsty", "water"), water_full=rate("hyd_full", "water"), food_hungry=rate("hungry", "food"), food_full=rate("sat_full", "food"),
               flee_near=rate("hunt_2", "flee"), flee_adjacent=rate("hunt_1", "flee"), flee_safe=rate("safe", "flee"), strike_adjacent=rate("hunt_1", "strike"))
    per = lambda a_, b_: round(float(a_) / float(b_), 4) if float(b_) > 0 else None
    out.update(mate_possible_share=per(st["possible"], c[COND.index("awake")]), offer_when_possible=per(st["offered"], st["possible"]),
               answered_when_courted=per(st["answered"], st["courted"]), courted_ticks=int(st["courted"]),
               matings_per_1000=round(1000 * float(st["mated"]) / max(alive, 1), 2), conceptions=int(st["conceived"]))
    out.update(lift_water=lift(out["water_thirsty"], out["water_full"]), lift_food=lift(out["food_hungry"], out["food_full"]), lift_flee=lift(out["flee_near"], out["flee_safe"]))
    # Cold: seeking shelter when chilled against when comfortable, time under cover in a cold snap against calm weather
    out.update(shelter_cold=rate("cold", "shelter"), shelter_warm=rate("warm", "shelter"), cover_in_snap=per(st["snap_cover"], st["snap_alive"]),
               cover_in_calm=per(st["calm_cover"], st["calm_alive"]), snap_share=per(st["snap_alive"], alive), freezing_per_1000=round(1000 * float(st["freezing"]) / max(alive, 1), 2))
    out.update(lift_shelter=lift(out["shelter_cold"], out["shelter_warm"]), lift_cover=lift(out["cover_in_snap"], out["cover_in_calm"]))
    return out


def add_args(ap):
    ap.add_argument("--out", default="runs/arena")
    ap.add_argument("--grid", type=int, default=12)
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--predators", type=float, default=2.0, help="predators on the map")
    ap.add_argument("--predator-rest", type=float, default=0.25)
    ap.add_argument("--kill-below", type=float, default=0.5)
    ap.add_argument("--episode-days", type=int, default=20)
    ap.add_argument("--water", type=float, default=0.08, help="share of the map that is water")
    ap.add_argument("--food", type=float, default=1.0, help="x plants")
    ap.add_argument("--camp-water", type=int, default=4, help="the band starts within this many cells of water; -1 anywhere")
    ap.add_argument("--overfull", type=float, default=0.0, help="energy and stress from eating or drinking on a full need")
    ap.add_argument("--need-shock", type=float, default=0.0, help="chance per tick that a need falls to a low level")
    ap.add_argument("--show-behaviour", action=argparse.BooleanOptionalAction, default=True, help="animals' acts are seen (attacking, coming at someone, moving away)")
    ap.add_argument("--reproduction", action="store_true", help="births: --agents adult founders, as many free slots for children")
    ap.add_argument("--offer-rests", action=argparse.BooleanOptionalAction, default=True, help="an offer to mate rests the body (EnvConfig.offer_rests)")
    ap.add_argument("--desire-weight", type=float, default=0.0, help="desire felt like a need (EnvConfig.desire_weight); 0 off")
    ap.add_argument("--desire-cost", type=float, default=0.0, help="real cost per tick of unmet desire (EnvConfig.desire_cost); 0 off")
    ap.add_argument("--cold", type=float, default=0.0, help="cold arena: degrees a cold snap drops the air (0 off; 14 is safe only under cover)")
    ap.add_argument("--base-temp", type=float, default=10.0, help="cold arena: air between snaps, C (10 is safe in the open)")
    ap.add_argument("--snap-chance", type=float, default=0.6, help="cold arena: chance a new weather spell is an extreme (half of them cold snaps)")
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--eval-worlds", type=int, default=16)
    ap.add_argument("--eval-days", type=float, default=20)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines")
    add_args(b)
    t = sub.add_parser("train")
    add_args(t)
    t.add_argument("--variant", choices=sorted(VARIANTS), default="plain")
    t.add_argument("--worlds", type=int, default=16)
    t.add_argument("--steps", type=int, default=128)
    t.add_argument("--lived-steps", type=float, default=2e6, help="stop after this many ticks actually lived, all agents together")
    t.add_argument("--eval-every", type=int, default=100)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--chunk", type=int, default=0)
    r = sub.add_parser("report")
    add_args(r)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "report":
        return report(out)
    cfg = arena_cfg(args)

    if args.cmd == "baselines":
        res = {}
        for kind in ("random", "routine", "reacts"):
            fn = scripted(kind, cfg)

            def policy(carry, s, obs, mask, hunt, k, first, fn=fn):
                pr = fn(s, mask, hunt)
                a = jax.random.categorical(k, jnp.log(jnp.maximum(pr, 1e-9)))
                return carry, pr / jnp.maximum(pr.sum(-1, keepdims=True), 1e-9), a, jnp.zeros((cfg.n_agents, E.OUT_SLOTS), jnp.int32)
            t0 = time.time()
            st = jax.jit(lambda k: _eval_tree(cfg, k, args.eval_worlds, args.eval_days, policy))(jax.random.PRNGKey(5))
            res[kind] = scorecard(jax.tree_util.tree_map(np.asarray, st))
            print(kind, json.dumps(res[kind]), f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(out / "baselines.json", "w"), indent=1)
        return

    v = {**PLAIN, **VARIANTS[args.variant]}
    gamma = v.pop("gamma", args.gamma)
    channel = v.pop("channel")
    cfg = dataclasses.replace(cfg, channel=channel, shaping_gamma=gamma)
    mc = MAConfig(num_worlds=args.worlds, num_steps=args.steps, gamma=gamma, seed=args.seed, hidden=HIDDEN, num_minibatches=min(4, args.worlds), day_ticks=cfg.day_length,
                  memory_span=cfg.day_length, agent_chunk=args.chunk, **v)
    net, init, update = make_train(cfg, mc)
    runner, pop = init(jax.random.PRNGKey(args.seed))
    M = E.EXTRA_LOGITS

    def net_policy(params):
        def policy(carry, s, obs, mask, hunt, k, first):
            full = jnp.concatenate([mask, jnp.ones((cfg.n_agents, M), bool)], -1)
            carry, lg, _ = jax.vmap(lambda p, c_, o_, m_: net.apply(p, c_, (o_[None, None], jnp.broadcast_to(first, (1, 1)), m_[None, None])))(params, carry, obs, full)
            lg = lg[:, 0, 0]
            a, msg = sample_outputs(k, lg)
            return carry, jnp.exp(jax.nn.log_softmax(jnp.where(mask, lg[:, :E.N_ACTIONS], -1e9))), a, msg
        return policy

    def ev(params, key):
        return evaluate_jit(params, key)
    evaluate_jit = jax.jit(lambda params, key: _eval_tree(cfg, key, args.eval_worlds, args.eval_days, net_policy(params)))
    held_jit = held_need(cfg, net_policy)
    name = f"{args.variant}_s{args.seed}"
    rows, lived, t0, u, acc_alive = [], 0.0, time.time(), 0, 0.0
    print("backend", jax.default_backend(), "variant", args.variant, json.dumps(v), flush=True)
    while True:
        if u % args.eval_every == 0:
            st = jax.tree_util.tree_map(np.asarray, ev(runner[0], jax.random.PRNGKey(5)))
            row = dict(update=u, lived=int(lived), minutes=round((time.time() - t0) / 60, 1), **scorecard(st), **held_jit(runner[0]))
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("update", "lived", "minutes", "ticks_per_death", "offer_when_possible", "answered_when_courted", "matings_per_1000", "conceptions", "bites_per_1000", "held_water", "held_food", "water_at_low", "water_at_full", "food_at_low", "food_at_full", "lift_food", "lift_flee", "flee_near", "company", "shelter_cold", "shelter_warm", "lift_shelter", "cover_in_snap", "cover_in_calm", "lift_cover", "snap_share", "freezing_per_1000", "deaths_by_cause")}), flush=True)
            json.dump(dict(variant=args.variant, seed=args.seed, settings={k: str(x) for k, x in v.items()}, rows=rows), open(out / f"{name}.json", "w"), indent=1)
            if lived >= args.lived_steps:
                break
        runner, m = update(runner, pop)
        lived += float(m["alive"])
        u += 1


def _eval_tree(cfg, key, worlds, days, policy):
    n = cfg.n_agents

    def one(k):
        k0, k1 = jax.random.split(k)
        s = E.reset(k0, cfg)

        def tick(c, _):
            s, carry, k_, first = c
            k_, ka = jax.random.split(k_)
            obs, mask = E.observe(s, cfg), E.action_mask(s, cfg)
            hunt, cond = facts(s, cfg)
            carry, pr, a, msg = policy(carry, s, obs, mask, hunt, ka, first)
            s2, _, _, info = E.step(s, a, cfg, msg)
            # How it stays safe: company (another person within 1 cell), distance kept from predators, away after a tick near one
            dp = jnp.abs(s.pos[:, None, :] - s.pos[None]).max(-1) + 10 ** 6 * (~s.alive[None] | jnp.eye(n, dtype=bool))
            comp = (dp.min(1) <= 1) & s.alive
            near = cond[COND.index("hunt_2")]
            d2 = jnp.where(s.predators.alive[None] & (s.predators.rest[None] <= 0), jnp.abs(s2.pos[:, None, :] - s.predators.pos[None]).max(-1), 10 ** 6).min(1)
            # Mating: possible (a partner beside it, awake), offered (chose it then), courted (one of the other sex beside
            # it is visibly courting) and answered (chose it then), matings and conceptions
            possible = mask[:, E.MATE] & s.alive & ~s.asleep
            chose = a == E.MATE
            beside = (jnp.abs(s.pos[:, None, :] - s.pos[None]).max(-1) <= 1) & ~jnp.eye(n, dtype=bool) & s.alive[None]
            courted = possible & jnp.any(beside & (s.courting[None] > 0) & (s.sex[:, None] != s.sex[None]), axis=1)
            mating = dict(possible=possible.sum(), offered=(possible & chose).sum(), courted=courted.sum(), answered=(courted & chose).sum(),
                          mated=(info.mated & s.alive).sum(), conceived=info.conceived.sum())
            terr = s.terrain[s.pos[:, 0], s.pos[:, 1]]
            covered, snap = s.alive & ((terr == E.FOREST) | (terr == E.CAVE)), s.weather == E.COLD_SNAP
            cold = dict(snap_alive=(s.alive & snap).sum(), snap_cover=(covered & snap).sum(), calm_alive=(s.alive & ~snap).sum(), calm_cover=(covered & ~snap).sum(),
                        freezing=(s.alive & (s.body_temp < cfg.cold_threshold)).sum())
            stat = dict(**mating, **cold, p=jnp.einsum("cn,ng->cg", cond.astype(jnp.float32), pr @ GMASK.T), n=cond.sum(1), alive=s.alive.sum(), died=info.died.sum(), bites=(info.attacked_by_predator & s.alive).sum(),
                        company=comp.sum(), near_company=(comp & near).sum(), away=(near & (d2 > hunt)).sum(), closer=(near & (d2 < hunt)).sum(), deterred=info.deterred.sum(),
                        kills_pred=info.kills[:, 2].sum(), asleep=(s.asleep & s.alive).sum(),
                        cause=jnp.stack([(info.died & (info.death_cause == c_)).sum() for c_ in range(len(E.CAUSE_NAMES))]))
            return (s2, carry, k_, jnp.asarray(False)), stat
        _, st = jax.lax.scan(tick, (s, jnp.zeros((n, 1, HIDDEN)), k1, jnp.asarray(True)), None, int(days * cfg.day_length))
        return jax.tree_util.tree_map(lambda x: x.sum(0), st)
    return jax.tree_util.tree_map(lambda x: x.sum(0), jax.lax.map(one, jax.random.split(key, worlds)))


def held_need(cfg, net_policy, worlds=8, days=2, settle=24):
    """The controlled test (scripts/need_test.py): one need held low or full for days, same worlds, with memory.
    Returns the share of water and food acts at each level, and how many times more at low."""
    n = cfg.n_agents

    def share(params, hyd, sat, key):
        policy = net_policy(params)
        k0, k1 = jax.random.split(key)
        s = E.reset(k0, cfg)

        def tick(c, t):
            s, carry, k_ = c
            k_, ka = jax.random.split(k_)
            s = s._replace(hydration=jnp.where(s.alive, hyd, s.hydration), satiety=jnp.where(s.alive, sat, s.satiety), health=jnp.where(s.alive, jnp.maximum(s.health, 0.9), s.health))
            obs, mask = E.observe(s, cfg), E.action_mask(s, cfg)
            hunt, _ = facts(s, cfg)
            carry, pr, a, msg = policy(carry, s, obs, mask, hunt, ka, t == 0)
            on = (s.alive & ~s.asleep).astype(jnp.float32) * (t >= settle)
            s2, _, _, _ = E.step(s, a, cfg, msg)
            return (s2, carry, k_), (((pr @ GMASK.T) * on[:, None]).sum(0), on.sum())
        _, (x, y) = jax.lax.scan(tick, (s, jnp.zeros((n, 1, HIDDEN)), k1), jnp.arange(int(days * cfg.day_length)))
        return x.sum(0), y.sum()

    @jax.jit
    def run(params):
        keys = jax.random.split(jax.random.PRNGKey(11), worlds)
        out = {}
        for name, h, s_ in (("hl", 0.1, 0.95), ("hf", 0.95, 0.95), ("sl", 0.95, 0.1)):
            x, y = jax.lax.map(lambda k: share(params, jnp.float32(h), jnp.float32(s_), k), keys)
            out[name] = x.sum(0) / jnp.maximum(y.sum(), 1.0)
        return out
    w, f = list(GROUPS).index("water"), list(GROUPS).index("food")

    def fn(params):
        o = jax.tree_util.tree_map(np.asarray, run(params))
        ratio = lambda a_, b_: round(float(a_) / float(b_), 2) if b_ > 0 else None
        return dict(water_at_low=round(float(o["hl"][w]), 4), water_at_full=round(float(o["hf"][w]), 4), food_at_low=round(float(o["sl"][f]), 4), food_at_full=round(float(o["hf"][f]), 4),
                    held_water=ratio(o["hl"][w], o["hf"][w]), held_food=ratio(o["sl"][f], o["hf"][f]))
    return fn


def report(out):
    keys = ("ticks_per_death", "bites_per_1000", "held_water", "held_food", "water_at_low", "water_at_full", "food_at_low", "food_at_full", "lift_water", "lift_food", "lift_flee", "flee_near", "near_away", "near_company", "company", "near_ticks_per_1000", "predators_killed")
    if (out / "baselines.json").exists():
        for k, r in json.load(open(out / "baselines.json")).items():
            print(f"{k:22}", " ".join(f"{q}={r.get(q)}" for q in keys))
    for f in sorted(out.glob("*.json")):
        if f.name == "baselines.json":
            continue
        d = json.load(open(f))
        r0, r = d["rows"][0], d["rows"][-1]
        print(f"{f.stem:22} lived {r['lived']:>9} {r['minutes']:6.1f} min", " ".join(f"{q}={r.get(q)}" for q in keys), "| start", r0["ticks_per_death"])


if __name__ == "__main__":
    main()
