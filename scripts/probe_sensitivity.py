"""What can a brain see, and what does it care about? Three checks on a trained run against untrained brains.

  calibration  how far the policy and value move for a predator, against things any working brain reacts to
               (thirst, hunger, tiredness, pain, night). Same legal actions on both sides, so the action mask
               cannot pass for a reaction.
  saliency     how strongly each input moves the action logits (gradient size, per observation channel).
  decode       can a linear read-out of the memory state tell a predator from a deer or from nothing?

No stepping of the world: only what the network says.

    JAX_PLATFORMS=cpu python scripts/probe_sensitivity.py --run <run folder> --out sensitivity.json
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

T = E.N_TERRAIN
CHANNELS = {"terrain": list(range(T)), "forage": [T], "meat": [T + 1], "people": [T + 2], "small prey": [T + 3], "large prey": [T + 4],
            "predator": [T + 5], "animal size": [T + 22], "animal fangs": [T + 23], "animal colour": [T + 24]}
OWN = ["satiety", "hydration", "energy", "health", "age", "body_temp", "air_temp", "injury", "infected", "stress"]
CHANGES = {"thirsty (0.1)": dict(hydration=0.1), "hungry (0.1)": dict(satiety=0.1), "tired (0.1)": dict(energy=0.1), "hurt (health 0.2)": dict(health=0.2),
           "injured (0.5)": dict(injury=0.5), "stressed (0.8)": dict(stress=0.8)}
THINGS = {"wolf": "wolf", "big cat": "big cat", "bear": "bear", "deer": "deer"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--spots", type=int, default=12)
    ap.add_argument("--brains", type=int, default=8, help="the founders' slots")
    ap.add_argument("--warm", type=int, default=4, help="ticks of the same scene before reading (memory settles)")
    ap.add_argument("--decode", type=int, default=240, help="scenes per brain for the read-out")
    ap.add_argument("--out", default="sensitivity.json")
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
    ok = [(r, c) for r in range(6, g - 6) for c in range(6, g - 6) if (t[r - 3:r + 4, c - 3:c + 4] != E.WATER).all()]
    rng = np.random.default_rng(0)
    spots = [ok[i] for i in rng.choice(len(ok), min(args.spots, len(ok)), replace=False)]
    night = np.asarray([bool(E.is_night(jnp.int32(i), cfg)) for i in range(cfg.day_length)])
    noon = int(np.argmax(~night)) + int((~night).sum()) // 2
    dusk = int(np.argmax(night))
    SP = E.species_params(cfg)
    ids = jnp.asarray([fa.IDX[x] for x in THINGS], jnp.int32)
    deer = list(THINGS).index("deer")
    n_win = cfg.view_size ** 2 * E.N_OBS_CHANNELS

    def scene(i, spot, kind, off_rc, tick, ch):
        """Agent i alone at spot; kind < 0 nothing, else THINGS[kind] at spot + off_rc. ch: dict of body values."""
        alive = jnp.zeros(n, bool).at[i].set(True)
        s = s0._replace(pos=s0.pos.at[i].set(spot), alive=alive, satiety=jnp.full(n, ch.get("satiety", 0.8)), hydration=jnp.full(n, ch.get("hydration", 0.8)),
                        energy=jnp.full(n, ch.get("energy", 0.8)), stress=jnp.full(n, ch.get("stress", 0.0)), injury=jnp.full(n, ch.get("injury", 0.0)),
                        health=jnp.where(alive, ch.get("health", 0.9), 0.0), t=s0.t - s0.t % cfg.day_length + tick,
                        birth_age=jnp.full(n, int(25 * cfg.ticks_per_bio_year), jnp.int32), asleep=jnp.zeros(n, bool))
        k = ids[jnp.maximum(kind, 0)]
        cell = spot + off_rc

        def place(an, on):
            return an._replace(pos=an.pos.at[0].set(cell), alive=an.alive.at[0].set(on), species=an.species.at[0].set(k),
                               hp=an.hp.at[0].set(SP["hp"][k]), rest=an.rest.at[0].set(0))
        return s._replace(large=place(s.large, kind == deer), predators=place(s.predators, (kind >= 0) & (kind != deer)))

    def settle(p, o, full):
        carry = jnp.zeros((1, hidden))
        lg, v = None, None
        for w in range(args.warm):
            prev = carry
            carry, lg, v = net.apply(p, carry, (o[None, None], jnp.asarray([[w == 0]]), full[None, None]))
        return prev, carry, lg[0, 0, :E.N_ACTIONS], jnp.squeeze(v)

    def read(p, i, spot, kind, off_rc, tick, ch, base_mask=None):
        s = scene(i, spot, kind, off_rc, tick, ch)
        m = E.action_mask(s, cfg)[i] if base_mask is None else base_mask
        full = jnp.concatenate([m, jnp.ones((E.EXTRA_LOGITS,), bool)])
        _, carry, lg, v = settle(p, E.observe(s, cfg)[i], full)
        return jax.nn.log_softmax(jnp.where(m, lg, -1e9)), v, m, carry

    east = lambda d: jnp.asarray([0, d], jnp.int32)
    zero = jnp.zeros(2, jnp.int32)

    @jax.jit
    def base(p, i, spot, tick):
        return read(p, i, spot, jnp.int32(-1), zero, tick, {})

    # Calibration ------------------------------------------------------------------------
    def change_fn(ch):
        return jax.jit(lambda p, i, spot, tick, m: read(p, i, spot, jnp.int32(-1), zero, tick, ch, m)[:2])

    def thing_fn():
        return jax.jit(lambda p, i, spot, kind, d, tick, m: read(p, i, spot, kind, east(d), tick, {}, m)[:2])

    change = {k: change_fn(v) for k, v in CHANGES.items()}
    thing = thing_fn()
    flee, water, food, rest = E.FLEE, E.SEEK_WATER, E.SEEK_FOOD, E.REST
    strike = np.arange(E.STRIKE_N, E.STRIKE_N + 8)
    rows = []
    brains = (("trained", params), ("untrained", fresh))

    def add(rec, la0, v0, la, v):
        la0, la = np.asarray(la0), np.asarray(la)
        p0, p = np.exp(la0), np.exp(la)
        rec["kl"].append(float((p * (la - la0))[p > 0].sum()))
        rec["tv"].append(0.5 * float(np.abs(p - p0).sum()))
        rec["dv"].append(float(v) - float(v0))
        for name, a in (("flee", [flee]), ("water", [water]), ("food", [food]), ("rest", [rest]), ("strike", strike)):
            rec["d_" + name].append(float(p[a].sum() - p0[a].sum()))

    for label, P in brains:
        recs = {}
        for tod, tick in (("day", noon), ("night", dusk)):
            for i in range(args.brains):
                pi = jax.tree_util.tree_map(lambda x: x[i], P)
                for spot in spots:
                    sp = jnp.asarray(spot, jnp.int32)
                    la0, v0, m, _ = base(pi, i, sp, jnp.int32(tick))
                    jobs = {f"{k} {tod}": fn(pi, i, sp, jnp.int32(tick), m) for k, fn in change.items()}
                    for ki, x in enumerate(THINGS):
                        for d in (1, 2, 3, 5):
                            jobs[f"{x} d{d} {tod}"] = thing(pi, i, sp, jnp.int32(ki), jnp.int32(d), jnp.int32(tick), m)
                    if tod == "day":
                        la1, v1, _, _ = base(pi, i, sp, jnp.int32(dusk))
                        jobs["night vs day (same mask?)"] = (la1, v1)
                    for name, (la, v) in jobs.items():
                        add(recs.setdefault(name, {k: [] for k in ("kl", "tv", "dv", "d_flee", "d_water", "d_food", "d_rest", "d_strike")}), la0, v0, la, v)
        for name, rec in recs.items():
            row = dict(check="calibration", brain=label, scene=name, **{k: float(np.mean(v)) for k, v in rec.items()}, dv_sd=float(np.std(rec["dv"])),
                       kl_p90=float(np.percentile(rec["kl"], 90)))
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        json.dump(rows, open(args.out, "w"), indent=1)

    # Saliency ---------------------------------------------------------------------------
    def grad_sizes(p, i, spot, tick, key):
        s = scene(i, spot, jnp.int32(0), east(2), tick, {})
        o = E.observe(s, cfg)[i]
        m = E.action_mask(s, cfg)[i]
        full = jnp.concatenate([m, jnp.ones((E.EXTRA_LOGITS,), bool)])
        prev, _, _, _ = settle(p, o, full)
        c = jax.random.normal(key, (E.N_ACTIONS,)) * m

        def f(x):
            _, lg, _ = net.apply(p, prev, (x[None, None], jnp.zeros((1, 1), bool), full[None, None]))
            return (lg[0, 0, :E.N_ACTIONS] * c).sum()
        return jax.grad(f)(o)

    gs = jax.jit(grad_sizes)
    v = cfg.view_size
    for label, P in brains:
        win, own = [], []
        for i in range(args.brains):
            pi = jax.tree_util.tree_map(lambda x: x[i], P)
            for si, spot in enumerate(spots):
                for z in range(4):
                    d = np.asarray(gs(pi, i, jnp.asarray(spot, jnp.int32), jnp.int32(noon), jax.random.PRNGKey(1000 * i + 10 * si + z)))
                    win.append(d[:n_win].reshape(v, v, -1) ** 2)
                    own.append(d[n_win:n_win + len(OWN)] ** 2)
        win, own = np.mean(win, 0), np.mean(own, 0)
        row = dict(check="saliency", brain=label)
        for name, ix in CHANNELS.items():
            row["ch " + name] = float(np.sqrt(win[:, :, ix].sum(-1).mean()))
        for j, name in enumerate(OWN):
            row["own " + name] = float(np.sqrt(own[j]))
        rows.append(row)
        print(json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)

    # Read-out ---------------------------------------------------------------------------
    @jax.jit
    def state_of(p, i, spot, kind, off_rc, tick):
        return read(p, i, spot, kind, off_rc, tick, {})[3][0]

    def probe_acc(X_, y, spot_of):
        """Ridge read-out, tested on spots it never saw."""
        tr = spot_of % 4 != 0
        mu, sd = X_[tr].mean(0), X_[tr].std(0) + 1e-6
        A = (X_ - mu) / sd
        w = np.linalg.solve(A[tr].T @ A[tr] + 1.0 * np.eye(A.shape[1]), A[tr].T @ (2.0 * y[tr] - 1.0))
        return float((((A[~tr] @ w) > 0) == y[~tr].astype(bool)).mean())

    all_spots = [ok[i] for i in rng.permutation(len(ok))[:40]]
    for label, P in brains:
        res = {"predator or nothing": [], "predator or deer": []}
        for i in range(args.brains):
            pi = jax.tree_util.tree_map(lambda x: x[i], P)
            Hs, kinds, sps = [], [], []
            for a in range(args.decode):
                si = int(rng.integers(len(all_spots)))
                kind = int(rng.choice([-1, 0, 1, 2, 3], p=[0.4, 0.15, 0.15, 0.15, 0.15]))
                off_rc = rng.integers(-3, 4, 2)
                off_rc[int(rng.integers(2))] = int(rng.choice([-3, -2, -1, 1, 2, 3]))
                Hs.append(np.asarray(state_of(pi, i, jnp.asarray(all_spots[si], jnp.int32), jnp.int32(kind), jnp.asarray(off_rc, jnp.int32), jnp.int32(noon))))
                kinds.append(kind)
                sps.append(si)
            Hs, kinds, sps = np.stack(Hs), np.asarray(kinds), np.asarray(sps)
            pred = (kinds >= 0) & (kinds != deer)
            a = (kinds == -1) | pred
            res["predator or nothing"].append(probe_acc(Hs[a], pred[a], sps[a]))
            b = kinds >= 0
            res["predator or deer"].append(probe_acc(Hs[b], pred[b], sps[b]))
        row = dict(check="decode", brain=label, **{k: float(np.mean(x)) for k, x in res.items()}, **{k + " min": float(np.min(x)) for k, x in res.items()})
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
