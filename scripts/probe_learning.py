"""What drives a brain's learning, and where does the signal of the moment get lost? Nothing is trained.

Lets a run's agents live, then measures on what they lived:
  advantage   does the advantage estimate favour the right act (flee near a hunting predator, drink when thirsty)?
  gradients   how big is each term of the loss (action, aim, speech, value, entropy, world model, imitation,
              retention), by part of the network; and do separate stretches of life agree on the action gradient?
  layers      a one-thing change in a real moment (thirsty, no predators): how much survives at each layer, and
              how much of each layer's activity varies at all from moment to moment.
  logits      how much of the logits is fixed bias, fixed use of the features, and the moment.
  inputs      how much weight each group of inputs has, against untrained brains.

The sleep weights on experience are left out (each step counts once; in training almost all are learned anyway).

    JAX_PLATFORMS=cpu python scripts/probe_learning.py --run <run folder> --out learning.json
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
from lifesim import checkpoint as ckpt                                         # noqa: E402
from lifesim import env as E                                                   # noqa: E402
from lifesim import social                                                     # noqa: E402
from lifesim import genotype as _gt                                            # noqa: E402,F401
from lifesim.policy import DECODE_INDEX, make_network, sample_outputs, split_logits  # noqa: E402
from lifesim.ppo_multi import gae                                              # noqa: E402

TERMS = ["action", "aim", "speech", "value", "entropy", "world model", "imitation", "retention"]


def summarize(adv, cond, act_in):
    """Mean advantage of the acts in the set against the others, among the ticks where cond holds."""
    a, b = adv[cond & act_in], adv[cond & ~act_in]
    if len(a) < 5 or len(b) < 5:
        return dict(n_act=int(len(a)), n_other=int(len(b)))
    se = float(np.sqrt(a.var() / len(a) + b.var() / len(b)))
    return dict(n_act=int(len(a)), n_other=int(len(b)), adv_act=float(a.mean()), adv_other=float(b.mean()), gap=float(a.mean() - b.mean()), se=se)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--days", type=float, default=15.0)
    ap.add_argument("--founders", type=int, default=8)
    ap.add_argument("--window", type=int, default=176, help="ticks in a learning window (128 new + 48 carried)")
    ap.add_argument("--windows", type=int, default=4, help="windows per seed for the gradients")
    ap.add_argument("--out", default="learning.json")
    args = ap.parse_args()
    run = Path(args.run)
    ns = argparse.Namespace(grid=32, agents=64, underground=False, tick_minutes=30.0, run=str(run), preset=None)
    cfg, h = DC.build_cfg(ns, run)
    hidden, encoder = h.get("hidden", 128), h.get("encoder", "conv")
    state = ckpt.load(run / "checkpoint.pkl")
    print("checkpoint at update", int(state["update"]), flush=True)
    params, memory, pop = state["runner"][0], state["runner"][8], state["pop"]
    params = jax.tree_util.tree_map(jnp.asarray, params)
    net = make_network(cfg, hidden, encoder, messages=True, world_model=bool(h.get("world_model")), msg_net=h.get("msg_net", "branch"))
    n, F, A, M, L = cfg.n_agents, args.founders, E.N_ACTIONS, E.EXTRA_LOGITS, E.MSG_LEN
    n_win = cfg.view_size ** 2 * E.N_OBS_CHANNELS
    dec_idx = jnp.asarray(DECODE_INDEX) + n_win
    dummy = (jnp.zeros((1, 1, E.obs_dim(cfg))), jnp.zeros((1, 1), bool), jnp.ones((1, 1, A + M), bool))
    fresh = jax.vmap(lambda k: net.init(k, jnp.zeros((1, hidden)), dummy))(jax.random.split(jax.random.PRNGKey(7), n))
    gam, lam = float(h.get("gamma", 0.997)), 0.95
    sl = jnp.asarray(pop.genotype.social_learning)
    imit_coef, ret_coef, vf_coef, ent_coef = h.get("imitation", 0.5), h.get("retention_coef", 0.1), 0.5, h.get("ent_coef", 0.005)
    msg_ent = h.get("msg_ent_coef", 0.0005)
    write_on = 1.0 if cfg.writing else 0.0
    speak_on = 0.0 if cfg.channel == "none" else 1.0

    def full_of(m):
        return jnp.concatenate([m, jnp.ones(m.shape[:-1] + (M,), bool)], -1)

    @jax.jit
    def tick(s, carry, key):
        obs, mask = E.observe(s, cfg), E.action_mask(s, cfg)
        c2, lg, v = jax.vmap(lambda p, c_, o_, m_: net.apply(p, c_, (o_[None, None], jnp.zeros((1, 1), bool), m_[None, None])))(params, carry, obs, full_of(mask))
        ka, kb = jax.random.split(key)
        a, msg = sample_outputs(ka, lg[:, 0, 0])
        P = s.predators
        d = jnp.abs(s.pos[:, None, :] - P.pos[None]).max(-1)
        d = jnp.where(P.alive[None], d, 10 ** 6)
        dh = jnp.where(P.alive[None] & (P.rest[None] <= 0), d, 10 ** 6)
        thirst = E.observe(s._replace(hydration=jnp.full(n, 0.1)), cfg)
        nopred = E.observe(s._replace(predators=P._replace(alive=jnp.zeros_like(P.alive))), cfg)
        s2, r, _, info = E.step(s, a, cfg, msg)
        rec = dict(obs=obs[:F], mask=mask[:F], carry=carry[:F, 0], action=a[:F], msg=msg[:F], value=v[:F, 0, 0], reward=r[:F], died=info.died[:F], valid=s.alive[:F], pos=s.pos[:F],
                   health=s.health[:F], night=jnp.broadcast_to(E.is_night(s.t, cfg), (F,)), hyd=s.hydration[:F], sat=s.satiety[:F], dist=d.min(1)[:F], dist_hunt=dh.min(1)[:F],
                   asleep=s.asleep[:F], bitten=info.attacked_by_predator[:F], thirst=thirst[:F], nopred=nopred[:F])
        return s2, c2, rec

    # ---- lives
    lives = []
    t0 = time.time()
    for seed in range(args.seeds):
        key = jax.random.PRNGKey(100 + seed)
        s = E.reset(jax.random.fold_in(key, 1), cfg, jax.tree_util.tree_map(jnp.asarray, pop.genotype), jnp.asarray(pop.appearance))
        carry = jnp.zeros((n, 1, hidden))
        rows = []
        for t in range(int(args.days * cfg.day_length)):
            key, k = jax.random.split(key)
            s, carry, rec = tick(s, carry, k)
            rec = {k_: np.asarray(v, np.float32 if v.dtype == jnp.float32 else None) for k_, v in rec.items()}
            if t % 4:                                  # the changed moments are only sampled
                rec.pop("thirst"), rec.pop("nopred")
            else:
                rec["sampled"] = True
            rows.append(rec)
            if not rec["valid"].any():
                break
        life = {k_: np.stack([r[k_] for r in rows]) for k_ in rows[0] if k_ not in ("thirst", "nopred", "sampled")}
        life["adv"] = np.asarray(gae(jnp.asarray(life["reward"]), jnp.asarray(life["value"]), jnp.asarray(life["died"]), jnp.zeros_like(life["reward"]), jnp.asarray(life["value"][-1]), gam, lam))
        life["ret"] = np.asarray(gae(jnp.asarray(life["reward"]), jnp.asarray(life["value"]), jnp.asarray(life["died"]), jnp.zeros_like(life["reward"]), jnp.asarray(life["value"][-1]), gam, 1.0)) + life["value"]
        life["samples"] = [(i, {k_: r[k_] for k_ in ("obs", "thirst", "nopred", "carry", "valid", "dist", "mask", "asleep")}) for i, r in enumerate(rows) if "sampled" in r]
        lives.append(life)
        print("seed", seed, "ticks", len(rows), "agent ticks", int(life["valid"].sum()), f"{time.time() - t0:.0f}s", flush=True)

    result = {"run": str(run), "update": int(state["update"]), "seeds": args.seeds, "days": args.days}

    # ---- advantage: does it favour the right act?
    cat = lambda k: np.concatenate([x[k].reshape(-1, *x[k].shape[2:]) for x in lives])
    ok = cat("valid") & ~cat("asleep")
    act, adv, v, ret = cat("action"), cat("adv"), cat("value"), cat("ret")
    who = np.concatenate([np.broadcast_to(np.arange(F), x["valid"].shape).reshape(-1) for x in lives])
    an = adv.copy()
    for i in range(F):
        m = (who == i) & ok
        if m.sum() > 10:
            an[m] = (adv[m] - adv[m].mean()) / (adv[m].std() + 1e-8)
    dist, hunt, hyd, sat = cat("dist"), cat("dist_hunt"), cat("hyd"), cat("sat")
    isin = lambda acts: np.isin(act, list(acts))
    FLEE = {E.FLEE}
    STRIKE = set(range(E.STRIKE_N, E.STRIKE_N + 8))
    WATER = {E.SEEK_WATER, E.DRINK}
    FOOD = {E.SEEK_FOOD, E.EAT}
    tests = {"flee, hunting predator within 1": (ok & (hunt <= 1), FLEE), "flee, hunting predator within 3": (ok & (hunt <= 3), FLEE),
             "flee, any predator within 3": (ok & (dist <= 3), FLEE), "flee, resting predators only within 3": (ok & (dist <= 3) & (hunt > 3), FLEE), "flee, no predator within 6": (ok & (dist > 6), FLEE),
             "strike, hunting predator within 1": (ok & (hunt <= 1), STRIKE),
             "water, thirsty (<0.3)": (ok & (hyd < 0.3), WATER), "water, middling (0.3-0.9)": (ok & (hyd >= 0.3) & (hyd < 0.9), WATER), "water, full (>=0.9)": (ok & (hyd >= 0.9), WATER),
             "food, hungry (<0.3)": (ok & (sat < 0.3), FOOD), "food, middling (0.3-0.9)": (ok & (sat >= 0.3) & (sat < 0.9), FOOD), "food, full (>=0.9)": (ok & (sat >= 0.9), FOOD)}
    result["advantage"] = {k: dict(summarize(adv, c, isin(s_)), norm_gap=summarize(an, c, isin(s_)).get("gap")) for k, (c, s_) in tests.items()}
    al = cat("valid")
    res_var = (ret[al] - v[al]).var()
    result["value"] = dict(explained_variance=float(1 - res_var / ret[al].var()), v_mean=float(v[al].mean()), v_sd=float(v[al].std()), ret_mean=float(ret[al].mean()), ret_sd=float(ret[al].std()),
                           adv_sd=float(adv[ok].std()), td_share_bites=None)
    result["moments"] = dict(awake=int(ok.sum()), hunting_within_1=int((ok & (hunt <= 1)).sum()), hunting_within_3=int((ok & (hunt <= 3)).sum()), any_within_3=int((ok & (dist <= 3)).sum()), thirsty=int((ok & (hyd < 0.3)).sum()), hungry=int((ok & (sat < 0.3)).sum()))
    json.dump(result, open(args.out, "w"), indent=1)
    print(json.dumps(result["advantage"], indent=0), flush=True)
    print(result["value"], result["moments"], flush=True)

    # ---- gradients, term by term
    res = jax.tree_util.tree_map(jnp.asarray, memory.reservoir)

    def terms_fn(p, ic, tr, d_obs, d_act, d_msg, d_mask, d_w, sl_i, rs):
        t = net.apply(p, ic, (tr["obs"], tr["reset"], full_of(tr["mask"])), tr["action"], method=net.learn_terms)
        logits, value = t["logits"], t["value"]
        w = tr["valid"].astype(jnp.float32)
        denom = jnp.maximum(w.sum(), 1.0)

        def logps(lg, a_, o_):
            act_l, aim_l, sym = split_logits(lg)
            la, lk, ls = jax.nn.log_softmax(act_l), jax.nn.log_softmax(aim_l), jax.nn.log_softmax(sym)
            striking = ((a_ >= E.STRIKE_N) & (a_ < E.STRIKE_N + 8)).astype(jnp.float32)
            said = jnp.concatenate([jnp.ones(o_.shape[:-1] + (1,)), jnp.broadcast_to((o_[..., :1] > 0).astype(jnp.float32), o_.shape[:-1] + (L - 1,))], -1) * speak_on
            written = jnp.broadcast_to(((a_ == E.WRITE).astype(jnp.float32) * write_on)[..., None], o_.shape[:-1] + (L,))
            tok = jnp.take_along_axis(ls, o_[..., :2 * L, None], -1)[..., 0]
            lp = [jnp.take_along_axis(la, a_[..., None], -1)[..., 0], jnp.take_along_axis(lk, o_[..., 2 * L:2 * L + 1], -1)[..., 0] * striking,
                  (tok[..., :L] * said).sum(-1) + (tok[..., L:] * written).sum(-1)]
            return lp, la, lk, ls, said, striking, written

        lp, la, lk, ls, said, striking, written = logps(logits, tr["action"], tr["msg"])
        an_ = tr["an"]
        pg = [-(jnp.exp(x - jax.lax.stop_gradient(x)) * an_ * w).sum() / denom for x in lp]
        vf = vf_coef * (0.5 * (value - tr["target"]) ** 2 * w).sum() / denom
        ent = -(jnp.exp(la) * jnp.where(tr["mask"], la, 0.0)).sum(-1)
        ent_a = -(jnp.exp(lk) * lk).sum(-1) * striking
        h_sym = -(jnp.exp(ls) * ls).sum(-1)
        ent_m = (h_sym[..., :L] * said).sum(-1) + (h_sym[..., L:] * written).sum(-1)
        e = -((ent_coef * (ent + ent_a) + msg_ent * ent_m) * w).sum() / denom
        pair = (tr["valid"][:-1] & tr["valid"][1:] & ~tr["done"][:-1]).astype(jnp.float32)
        np_ = jnp.maximum(pair.sum(), 1.0)
        lat = ((t["z"][:-1] - jax.lax.stop_gradient(t["h"][1:])) ** 2).mean(-1)
        own = ((t["own"][:-1] - net.own_scale * (tr["obs"][1:][..., dec_idx] - tr["obs"][:-1][..., dec_idx])) ** 2).mean(-1)
        rew = (t["r"] - tr["reward"]) ** 2
        wm = (lat * pair).sum() / np_ + (rew * w).sum() / denom + (own * pair).sum() / np_
        _, dl, _ = net.apply(p, jnp.zeros_like(ic), (d_obs, jnp.ones(d_act.shape, bool), full_of(d_mask)))
        dlp = logps(dl, d_act, d_msg)[0]
        nll = -(dlp[0] + dlp[1] + dlp[2])
        imit = imit_coef * sl_i * (nll * d_w).sum() / jnp.maximum((d_w > 0).sum(), 1.0)
        full = full_of(rs["mask"])
        _, lg_r, _ = net.apply(p, rs["carry"], (rs["obs"][None], rs["reset"][None], full[None]))
        la_r = jax.nn.log_softmax(lg_r[0, :, :A])
        kl = jnp.where(rs["mask"] & (rs["probs"] > 0), rs["probs"] * (jnp.log(jnp.maximum(rs["probs"], 1e-12)) - la_r), 0.0).sum(-1)
        f = rs["filled"].astype(jnp.float32)
        ret_l = ret_coef * (kl * f).sum() / jnp.maximum(f.sum(), 1.0)
        return jnp.stack([pg[0], pg[1], pg[2], vf, e, wm, imit, ret_l])

    @jax.jit
    def grads_of(p, ic, tr, d_obs, d_act, d_msg, d_mask, d_w, sl_i, rs):
        def parts(o, a_, m_, ms, dw):
            return terms_fn(p, ic, tr, o, a_, ms, m_, dw, sl_i, rs)
        J = jax.jacrev(lambda q: terms_fn(q, ic, tr, d_obs, d_act, d_msg, d_mask, d_w, sl_i, rs))(p)
        return J

    def group_of(path):
        k = path[1].key if len(path) > 1 else path[0].key
        return {"conv1": "encoder", "conv2": "encoder", "conv3": "encoder", "win_dense": "encoder", "feat_dense": "encoder", "mid_dense": "encoder", "gru": "memory", "pol_hidden": "policy",
                "pol_out": "policy", "val_hidden": "value", "val_out": "value", "msg_hidden": "speech", "msg_head": "speech"}.get(k, "world model")

    sums = {t_: {} for t_ in TERMS}
    total_norms = []
    action_vecs, total_vecs = {i: [] for i in range(F)}, {i: [] for i in range(F)}
    for li, life in enumerate(lives):
        T = life["valid"].shape[0]
        starts = list(range(0, max(T - args.window, 1), max((T - args.window) // max(args.windows, 1), 1)))[:args.windows]
        for st in starts:
            sel = lambda k: jnp.asarray(life[k][st:st + args.window])
            Tw = min(args.window, T - st)
            pos, valid, health, adv_w = sel("pos"), sel("valid"), sel("health"), sel("adv")
            tn = lambda x: jnp.swapaxes(x, 1, 1)[:, :, None]                # (T, F, ...) -> (T, F, 1, ...)
            spoke = jnp.any(sel("msg")[..., :L] > 0, -1)
            k_demo = jax.random.PRNGKey(1000 * li + st)
            demo, demo_w = social.select_demonstrators(k_demo, tn(pos), tn(valid), tn(health), tn(adv_w), jnp.asarray(pop.appearance)[:F], cfg.view_radius, h.get("imitation_bias", "success"), 5.0,
                                                       not h.get("imitate_all", False), spoke=tn(spoke), speech_attention=h.get("speech_attention", 0.0), teach_bonus=h.get("teach_bonus", 0.0))
            d_obs = social.restrict_to_observer_view(social.gather_demo(tn(sel("obs")), demo), social.gather_demo(tn(pos), demo), tn(pos), tn(sel("night")), cfg)
            d_act, d_mask, d_msg = social.gather_demo(tn(sel("action")), demo), social.gather_demo(tn(sel("mask")), demo), social.gather_demo(tn(sel("msg")), demo)
            for i in range(F):
                vw = valid[:, i]
                if int(vw.sum()) < 40:
                    continue
                w_ = vw.astype(jnp.float32)
                m_ = (adv_w[:, i] * w_).sum() / w_.sum()
                s_ = jnp.sqrt((((adv_w[:, i] - m_) ** 2) * w_).sum() / w_.sum()) + 1e-8
                tr = dict(obs=sel("obs")[:, i, None], reset=jnp.zeros((Tw, 1), bool).at[0].set(True), mask=sel("mask")[:, i, None], action=sel("action")[:, i, None], msg=sel("msg")[:, i, None],
                          valid=vw[:, None], an=((adv_w[:, i] - m_) / s_)[:, None], target=(adv_w[:, i] + sel("value")[:, i])[:, None], reward=sel("reward")[:, i, None], done=sel("died")[:, i, None])
                pi = jax.tree_util.tree_map(lambda x: x[i], params)
                ic = jnp.zeros((1, hidden))
                rs = {k_: getattr(res, k_)[i] for k_ in ("obs", "mask", "carry", "reset", "probs", "filled")}
                J = grads_of(pi, ic, tr, d_obs[:, i], d_act[:, i], d_msg[:, i], d_mask[:, i], demo_w[:, i], sl[i], rs)
                flat = jax.tree_util.tree_flatten_with_path(J)[0]
                vec_a, vec_t, sq_total = [], [], 0.0
                for path, g in flat:
                    g = np.asarray(g)                                       # (terms, ...)
                    gr = group_of(path)
                    for j, t_ in enumerate(TERMS):
                        sums[t_].setdefault(gr, []).append(float((g[j] ** 2).sum()))
                    vec_a.append(g[0].ravel())
                    vec_t.append(g.sum(0).ravel())
                    sq_total += float((g.sum(0) ** 2).sum())
                action_vecs[i].append(np.concatenate(vec_a))
                total_vecs[i].append(np.concatenate(vec_t))
                total_norms.append(sq_total ** 0.5)
            print("grads: seed", li, "start", st, f"{time.time() - t0:.0f}s", flush=True)
    leaves = len(jax.tree_util.tree_leaves(params))
    n_grads = len(total_norms)

    def per_grad_rss(lst):
        a = np.asarray(lst).reshape(n_grads, -1)
        return float(np.sqrt(a.sum(1)).mean())
    result["gradient_norm"] = {t_: {g_: per_grad_rss(v_) for g_, v_ in sums[t_].items()} for t_ in TERMS}
    result["gradient_total_norm"] = dict(mean=float(np.mean(total_norms)), clip_at=0.5, share_clipped=float(np.mean(np.asarray(total_norms) > 0.5)), windows=n_grads)

    def agreement(vecs):
        cs = []
        for i, vs in vecs.items():
            for a_ in range(len(vs)):
                for b_ in range(a_ + 1, len(vs)):
                    cs.append(float(vs[a_] @ vs[b_] / (np.linalg.norm(vs[a_]) * np.linalg.norm(vs[b_]) + 1e-12)))
        return dict(mean=float(np.mean(cs)), sd=float(np.std(cs)), pairs=len(cs)) if cs else None
    result["gradient_agreement"] = dict(action=agreement(action_vecs), total=agreement(total_vecs))
    json.dump(result, open(args.out, "w"), indent=1)
    print(result["gradient_norm"], result["gradient_total_norm"], result["gradient_agreement"], flush=True)

    # ---- layers: where does a change in the moment die?
    def layers(m, obs, carry):
        win = obs[:, :n_win].reshape(-1, m.view_size, m.view_size, m.channels)
        fe = obs[:, n_win:]
        z = nn.relu(m.conv1(win))
        z = nn.relu(m.conv2(z))
        z = nn.relu(m.conv3(z))
        z = z.reshape(z.shape[0], -1)
        w_d, f_d = nn.relu(m.win_dense(z)), nn.relu(m.feat_dense(fe))
        mid = nn.relu(m.mid_dense(jnp.concatenate([w_d, f_d], -1)))
        _, h_ = m.gru(carry[None][None] if False else carry, (mid[None][:, :], jnp.zeros((1, mid.shape[0]), bool)))
        h_ = h_[0]
        ph = nn.relu(m.pol_hidden(h_))
        lg = m.pol_out(ph)[:, :A]
        return dict(conv=z, window=w_d, body=f_d, mid=mid, memory=h_, policy=ph, logits=lg)

    @jax.jit
    def layer_outputs(p, o, c):
        return net.apply(p, o, c, method=layers)

    labelled = (("trained", params), ("untrained", fresh))
    result["layers"], result["logits"] = {}, {}
    for label, P in labelled:
        acc = {}
        logit_parts = []
        for i in range(F):
            pi = jax.tree_util.tree_map(lambda x: x[i], P)
            O, Th, No, Ca, near = [], [], [], [], []
            for life in lives:
                for _, r in life["samples"]:
                    if r["valid"][i] and not r["asleep"][i]:
                        O.append(r["obs"][i]), Th.append(r["thirst"][i]), No.append(r["nopred"][i]), Ca.append(r["carry"][i]), near.append(r["dist"][i] <= 3)
            if len(O) < 30:
                continue
            take = np.random.default_rng(i).permutation(len(O))[:256]
            O, Th, No, Ca, near = (np.stack(O)[take], np.stack(Th)[take], np.stack(No)[take], np.stack(Ca)[take], np.asarray(near)[take])
            base = layer_outputs(pi, jnp.asarray(O), jnp.asarray(Ca))
            th = layer_outputs(pi, jnp.asarray(Th), jnp.asarray(Ca))
            np_ = layer_outputs(pi, jnp.asarray(No), jnp.asarray(Ca))
            for ln in base:
                x, t_, q = np.asarray(base[ln]), np.asarray(th[ln]), np.asarray(np_[ln])
                nx = np.linalg.norm(x, axis=1) + 1e-9
                d = acc.setdefault(ln, {"thirst": [], "predators": [], "varying": [], "never": [], "always": []})
                d["thirst"].append(float((np.linalg.norm(x - t_, axis=1) / nx).mean()))
                if near.sum():
                    d["predators"].append(float((np.linalg.norm(x - q, axis=1) / nx)[near].mean()))
                d["varying"].append(float(x.var(0).sum() / max((x ** 2).mean(0).sum(), 1e-12)))
                if ln not in ("memory", "logits"):
                    d["never"].append(float((x <= 0).all(0).mean()))
                    d["always"].append(float((x > 0).all(0).mean()))
            phi = np.asarray(base["policy"])
            kern, bias = np.asarray(pi["params"]["pol_out"]["kernel"])[:, :A], np.asarray(pi["params"]["pol_out"]["bias"])[:A]
            legal = O.shape[0] and np.asarray(life["mask"]).any((0, 1))
            fixed = phi.mean(0) @ kern
            moment = (phi - phi.mean(0)) @ kern
            leg = legal[:A]
            logit_parts.append(dict(bias=float(bias[leg].std()), fixed_features=float(fixed[leg].std()), moment=float(moment[:, leg].std(0).mean())))
        result["layers"][label] = {ln: {k_: float(np.mean(v_)) if v_ else None for k_, v_ in d.items()} for ln, d in acc.items()}
        result["logits"][label] = {k_: float(np.mean([x[k_] for x in logit_parts])) for k_ in logit_parts[0]}
        print(label, result["layers"][label], result["logits"][label], flush=True)
    json.dump(result, open(args.out, "w"), indent=1)

    # ---- inputs: how much weight has each group?
    s0 = jax.tree_util.tree_map(lambda x: x[0] if False else x, E.reset(jax.random.PRNGKey(0), cfg))
    n_parts, n_cond = s0.part_damage.shape[-1], s0.conditions.shape[-1]
    n_own = 25 + n_parts + 2 + n_cond
    sizes = [("own body", n_own), ("carried", s0.inv.shape[-1]), ("in hand", E.N_MAT), ("torch", 1), ("time and weather", 5 + E.N_WEATHER)]
    total = E.obs_dim(cfg) - n_win
    used = sum(x[1] for x in sizes)
    heard = E.heard_messages(s0, cfg).shape[-1]
    marks = E.read_marks(s0, cfg).shape[-1]
    sizes += [("heard speech", heard), ("written marks", marks), ("remembered map", total - used - heard - marks)]
    chan = {"terrain": list(range(E.N_TERRAIN)), "forage": [E.N_TERRAIN], "people": [E.N_TERRAIN + 2], "large prey": [E.N_TERRAIN + 4], "predator": [E.N_TERRAIN + 5]}
    out = {}
    for label, P in labelled:
        K = np.asarray(P["params"]["feat_dense"]["kernel"])[:F]                 # (F, D, 64)
        C1 = np.asarray(P["params"]["conv1"]["kernel"])[:F]                     # (F, 3, 3, C, 16)
        rows, at = {}, 0
        for name, sz in sizes:
            rows[name] = dict(size=sz, weight_per_input=float(np.sqrt((K[:, at:at + sz] ** 2).sum(-1).mean())))
            at += sz
        cc = {k_: float(np.sqrt((C1[:, :, :, ix] ** 2).sum((1, 2, 4)).mean())) for k_, ix in chan.items()}
        out[label] = dict(body_inputs=rows, window_channels=cc)
    result["inputs"] = out
    json.dump(result, open(args.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
