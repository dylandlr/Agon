"""Does what a brain does depend on what is happening? Measured in real lives, with real memory.

Lets a run's agents (and untrained ones) live, and at each tick reads, for every agent awake, the probability
of each kind of action and how it changes if only one thing were different in that same moment, with the same
memory and legal actions: no predators in sight, thirsty, hungry, hurt. Also conditions action on need level,
predator distance and time since a bite, and counts units of the network that never fire or always fire.

    JAX_PLATFORMS=cpu python scripts/probe_live.py --run <run folder> --out live.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decision_check as DC                                                    # noqa: E402
import export_playback as X                                                    # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim.policy import make_network, sample_outputs                        # noqa: E402

GROUPS = {"flee": [E.FLEE], "strike": list(range(E.STRIKE_N, E.STRIKE_N + 8)), "move": list(range(E.MOVE_N, E.MOVE_NW + 1)),
          "water": [E.SEEK_WATER, E.DRINK], "food": [E.SEEK_FOOD, E.EAT], "shelter": [E.SEEK_SHELTER], "rest": [E.REST], "sleep": [E.SLEEP]}


def bins(x, edges):
    return np.digitize(x, edges)


def table(rec, key_of, labels, ok=None):
    k = key_of(rec)
    m = rec["awake"] if ok is None else rec["awake"] & ok
    out = []
    for j, lab in enumerate(labels):
        s = m & (k == j)
        row = dict(bin=lab, n=int(s.sum()))
        if s.sum():
            row.update({g: float(rec["p"][g][s].mean()) for g in GROUPS})
        out.append(row)
    return out


def live(net, params, s0, cfg, hidden, seed, days, n):
    A, M = E.N_ACTIONS, E.EXTRA_LOGITS
    masks = jnp.asarray([[i in v for i in range(A)] for v in GROUPS.values()])    # (G, A)

    def forward(c, o, full):
        return jax.vmap(lambda p, c_, o_, m_: net.apply(p, c_, (o_[None, None], jnp.zeros((1, 1), bool), m_[None, None])))(params, c, o, full)

    def probs(lg, mask):
        return jnp.exp(jax.nn.log_softmax(jnp.where(mask, lg[:, 0, 0, :A], -1e9)))

    def units(o, h):
        enc = jax.vmap(lambda p, x: net.apply(p, x[None, None], method=lambda m, y: m.encode(y)))(params, o)[:, 0, 0]
        ph = jax.vmap(lambda p, x: net.apply(p, x, method=lambda m, y: nn.relu(m.pol_hidden(y))))(params, h)
        return enc > 0, ph > 0

    @jax.jit
    def tick(s, carry, key):
        obs, mask = E.observe(s, cfg), E.action_mask(s, cfg)
        full = jnp.concatenate([mask, jnp.ones((n, M), bool)], -1)
        c2, lg, v = forward(carry, obs, full)
        pr = probs(lg, mask)
        out = dict(p=pr @ masks.T.astype(jnp.float32), v=v[:, 0, 0], logits=lg[:, 0, 0, :A], mask=mask)
        P = s.predators
        no_pred = s._replace(predators=P._replace(alive=jnp.zeros_like(P.alive)))
        worlds = {"predators gone": no_pred, "thirsty": s._replace(hydration=jnp.full(n, 0.1)), "hungry": s._replace(satiety=jnp.full(n, 0.1)),
                  "hurt": s._replace(health=jnp.where(s.alive, 0.2, 0.0))}
        for name, w in worlds.items():
            _, lg2, v2 = forward(carry, E.observe(w, cfg), full)
            p2 = probs(lg2, mask)
            out["tv " + name] = 0.5 * jnp.abs(pr - p2).sum(-1)
            out["dp " + name] = (pr - p2) @ masks.T.astype(jnp.float32)      # real minus changed, per group
            out["dv " + name] = v[:, 0, 0] - v2[:, 0, 0]
        d = jnp.abs(s.pos[:, None, :] - P.pos[None]).max(-1)
        d = jnp.where(P.alive[None], d, 10 ** 6)
        near = jnp.argmin(d, 1)
        out.update(dist=d.min(1), species=P.species[near], hunting=P.rest[near] <= 0, alive=s.alive, asleep=s.asleep, hyd=s.hydration, sat=s.satiety,
                   health=s.health, night=E.is_night(s.t, cfg))
        out["enc_on"], out["pol_on"] = units(obs, c2[:, 0])
        ka, kb = jax.random.split(key)
        a, msg = sample_outputs(ka, lg[:, 0, 0])
        s2, r, _, info = E.step(s, a, cfg, msg)
        out.update(r=r, bitten=info.attacked_by_predator)
        return s2, c2, out

    key = jax.random.PRNGKey(seed)
    s = s0(jax.random.fold_in(key, 1))
    carry = jnp.zeros((n, 1, hidden))
    rows = []
    enc, pol, seen = np.zeros((n, hidden)), np.zeros((n, hidden)), np.zeros(n)
    since = np.full(n, 10 ** 6)
    for t in range(int(days * cfg.day_length)):
        key, k = jax.random.split(key)
        s, carry, o = tick(s, carry, k)
        o = jax.tree_util.tree_map(np.asarray, o)
        a = o["alive"]
        if a.sum() == 0:
            break
        enc[a] += o.pop("enc_on")[a]
        pol[a] += o.pop("pol_on")[a]
        seen[a] += 1
        o["since"] = since.copy()
        o["who"] = np.arange(n)
        o["t"] = np.full(n, t)
        o["night"] = np.full(n, bool(o["night"]))
        since = np.where(o["bitten"], 0, since + 1)
        rows.append({k_: v[a] for k_, v in o.items()})
    rec = {k_: np.concatenate([r[k_] for r in rows]) for k_ in rows[0]}
    return rec, enc, pol, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--days", type=float, default=15.0)
    ap.add_argument("--only", choices=["trained", "untrained"], default=None)
    ap.add_argument("--out", default="live.json")
    args = ap.parse_args()
    run = Path(args.run)
    ns = argparse.Namespace(grid=32, agents=64, underground=False, tick_minutes=30.0, run=str(run), preset=None)
    cfg, h = DC.build_cfg(ns, run)
    hidden, encoder = h.get("hidden", 128), h.get("encoder", "conv")
    net, params, pop = X.load_population(run, cfg, hidden, encoder)
    n = cfg.n_agents
    dummy = (jnp.zeros((1, 1, E.obs_dim(cfg))), jnp.zeros((1, 1), bool), jnp.ones((1, 1, E.N_ACTIONS + E.EXTRA_LOGITS), bool))
    fresh = jax.vmap(lambda k: net.init(k, jnp.zeros((1, hidden)), dummy))(jax.random.split(jax.random.PRNGKey(7), n))
    s0 = lambda k: E.reset(k, cfg, jax.tree_util.tree_map(jnp.asarray, pop.genotype), jnp.asarray(pop.appearance))
    result = {}
    for label, P in (("trained", params), ("untrained", fresh)):
        if args.only not in (None, label):
            continue
        t0 = time.time()
        recs, enc, pol, seen = [], np.zeros((n, hidden)), np.zeros((n, hidden)), np.zeros(n)
        for seed in range(args.seeds):
            rec, e, p, c = live(net, P, s0, cfg, hidden, seed, args.days, n)
            recs.append(rec)
            enc, pol, seen = enc + e, pol + p, seen + c
            print(label, "seed", seed, "agent ticks", len(rec["who"]), f"{time.time() - t0:.0f}s", flush=True)
        rec = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
        rec["p"] = {g: rec["p"][:, i] for i, g in enumerate(GROUPS)}
        dp = {k: {g: rec[k][:, i] for i, g in enumerate(GROUPS)} for k in list(rec) if k.startswith("dp ")}
        aw = ~rec["asleep"]
        rec["awake"] = aw
        res = dict(agent_ticks=int(len(aw)), awake=int(aw.sum()), bites=int(rec["bitten"].sum()), overall={g: float(rec["p"][g][aw].mean()) for g in GROUPS})
        lab = ["<0.3", "0.3-0.6", "0.6-0.9", ">=0.9"]
        res["by hydration"] = table(rec, lambda r: bins(r["hyd"], [0.3, 0.6, 0.9]), lab)
        res["by satiety"] = table(rec, lambda r: bins(r["sat"], [0.3, 0.6, 0.9]), lab)
        res["by health"] = table(rec, lambda r: bins(r["health"], [0.3, 0.6, 0.9]), lab)
        res["by night"] = table(rec, lambda r: r["night"].astype(int), ["day", "night"])
        dlab = ["1", "2", "3", "4-5", "6-10", ">10 or none"]
        res["by predator distance (day)"] = table(rec, lambda r: bins(r["dist"], [2, 3, 4, 6, 11]), dlab, ~rec["night"])
        res["by predator distance (hunting, day)"] = table(rec, lambda r: bins(r["dist"], [2, 3, 4, 6, 11]), dlab, ~rec["night"] & rec["hunting"])
        res["since a bite"] = table(rec, lambda r: bins(r["since"], [2, 5, 13, 49, 10 ** 5]), ["1", "2-4", "5-12", "13-48", ">48", "never"])
        # one change, same moment
        cf = {}
        near = rec["dist"] <= 3
        for name in ("predators gone", "thirsty", "hungry", "hurt"):
            m = aw & near if name == "predators gone" else aw
            cf[name] = dict(n=int(m.sum()), tv=float(rec["tv " + name][m].mean()) if m.sum() else None,
                            tv_p90=float(np.percentile(rec["tv " + name][m], 90)) if m.sum() else None, dv=float(rec["dv " + name][m].mean()) if m.sum() else None,
                            **{g: float(dp["dp " + name][g][m].mean()) if m.sum() else None for g in GROUPS})
        res["one change"] = cf
        # how much of the logits is the moment and how much is fixed
        lg, mk = rec["logits"][aw], rec["mask"][aw]
        vs = []
        for w in np.unique(rec["who"][aw]):
            sel = rec["who"][aw] == w
            if sel.sum() < 50:
                continue
            l_, m_ = lg[sel], mk[sel]
            mean_l = (l_ * m_).sum(0) / np.maximum(m_.sum(0), 1)
            ok_a = m_.mean(0) > 0.5
            sd_time = np.sqrt((((l_ - mean_l) ** 2) * m_).sum(0) / np.maximum(m_.sum(0), 1))
            vs.append(dict(brain=int(w), between_actions=float(mean_l[ok_a].std()), over_time=float(sd_time[ok_a].mean())))
        res["logit spread"] = dict(between_actions=float(np.mean([v["between_actions"] for v in vs])), over_time=float(np.mean([v["over_time"] for v in vs])), brains=len(vs))
        # value: how much of what happened did it foresee?
        res["value"] = dict(mean=float(rec["v"][aw].mean()), sd=float(rec["v"][aw].std()))
        al = rec["r"]
        bit = rec["bitten"]
        res["reward"] = dict(mean=float(al.mean()), sd=float(al.std()), p01=float(np.percentile(al, 1)), p99=float(np.percentile(al, 99)),
                             at_bite=float(al[bit].mean()) if bit.any() else None, at_bite_sd=float(al[bit].std()) if bit.any() else None,
                             not_bite_sd=float(al[~bit].std()), bite_share_of_variance=float(((al[bit] - al.mean()) ** 2).sum() / ((al - al.mean()) ** 2).sum()))
        on = seen > 0
        en, po = enc[on] / seen[on, None], pol[on] / seen[on, None]
        res["units"] = dict(encoder_never=float((en == 0).mean()), encoder_always=float((en == 1).mean()), encoder_varies=float(((en > 0) & (en < 1)).mean()),
                            policy_never=float((po == 0).mean()), policy_always=float((po == 1).mean()), policy_varies=float(((po > 0) & (po < 1)).mean()))
        result[label] = res
        json.dump(result, open(args.out, "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("agent_ticks", "awake", "bites", "overall", "one change", "logit spread", "units")}), flush=True)


if __name__ == "__main__":
    main()
