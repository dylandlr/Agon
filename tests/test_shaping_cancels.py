"""A critic that learns the shaping potential switches the shaping off, and the log calls it success.

The reward pays `gamma * W(after) - W(before)` on top of survival, where W is felt well-being
(`env._survival_reward`). That is potential-based shaping, so it telescopes: the return from a state
is the survival return minus W(state). Write `u = V + W`. Then every TD error under the shaped
reward with critic V equals the TD error under the UNSHAPED reward with critic u (Wiewiora 2003,
"Potential-Based Shaping and Q-Value Initialization are Equivalent").

Two consequences the design depends on (docs/REVIEW.md 2.7 item 4, finding L-15):

  * explained variance of V against its targets rewards learning -W, which carries no information
    about survival. A critic that knows -W and nothing else scores ~1.
  * that same critic's advantages contain no trace of the shaping term. The dense "that felt
    better" signal reaches the policy only while the critic has NOT fitted W.

These tests pin both on `ppo_multi.gae` itself, with deaths and time-limit cut-offs in the data,
so that `value.unshaped_ev` (docs/tickets/T-04) is defined against something that is checked.
"""
import jax.numpy as jnp
import numpy as np

from lifesim.ppo_multi import gae

GAMMA, LAM = 0.997, 0.95
T, N, B = 96, 3, 4
# Deaths per agent-step. 0.002 is what the learner's own short runs showed (2.2 to 2.8 per 1,000,
# docs/REVIEW.md 2.7 item 6). The identity test also runs at ten times that, to load it with deaths.
MEASURED, HEAVY = 0.002, 0.02


def _lives(seed, death_rate=MEASURED):
    """Random lives in (T, N, B): survival reward, well-being, deaths and clock cut-offs.

    w[t] is well-being at tick t; w_next[t] is well-being of the state the tick leads to within the
    same life: the next tick's, 0 after a death (the dead feel nothing), and a fresh draw after a
    cut-off (the world went on; the window did not). A new life starts after every `done`.
    """
    rng = np.random.default_rng(seed)
    shape = (T, N, B)
    died = rng.random(shape) < death_rate
    cut = (rng.random(shape) < 0.01) & ~died
    done = died | cut
    w = rng.uniform(0.2, 2.0, shape)
    after_cut = rng.uniform(0.2, 2.0, shape)
    last_w = rng.uniform(0.2, 2.0, (N, B))
    w_next = np.concatenate([w[1:], last_w[None]], 0)
    w_next = np.where(died, 0.0, np.where(cut, after_cut, w_next))
    r_env = 0.01 - died.astype(float) + rng.normal(0.0, 0.01, shape)
    return dict(done=done, cut=cut, w=w, w_next=w_next, last_w=last_w, r_env=r_env, rng=rng)


def _adv(reward, value, done, boot, last_val):
    f = lambda x: jnp.asarray(x, jnp.float32)
    return np.asarray(gae(f(reward), f(value), jnp.asarray(done), f(boot), f(last_val),
                          jnp.full((N, B), GAMMA), LAM), np.float64)


def _both_ways(d, value, boot_v, last_v):
    """Advantages from (shaped reward, critic V) and from (unshaped reward, critic V + W)."""
    shaped = d["r_env"] + GAMMA * d["w_next"] - d["w"]
    a_shaped = _adv(shaped, value, d["done"], boot_v, last_v)
    boot_u = np.where(d["cut"], boot_v + d["w_next"], 0.0)
    a_plain = _adv(d["r_env"], value + d["w"], d["done"], boot_u, last_v + d["last_w"])
    return shaped, a_shaped, a_plain


def test_shaped_reward_with_v_is_unshaped_reward_with_v_plus_w():
    """Any critic at all, deaths and cut-offs included: the two advantage streams are the same."""
    for seed in range(5):
        d = _lives(seed, HEAVY if seed % 2 else MEASURED)
        value = d["rng"].normal(0.0, 0.3, (T, N, B))
        boot_v = np.where(d["cut"], d["rng"].normal(0.0, 0.3, (T, N, B)), 0.0)
        last_v = d["rng"].normal(0.0, 0.3, (N, B))
        _, a_shaped, a_plain = _both_ways(d, value, boot_v, last_v)
        assert np.abs(a_shaped - a_plain).max() < 2e-4, "float32 round-off only"


def test_a_critic_that_knows_only_minus_w_scores_high_and_has_learned_nothing_about_survival():
    d = _lives(11)
    value = -d["w"]                                                   # u = V + W = 0: no survival knowledge
    boot_v = np.where(d["cut"], -d["w_next"], 0.0)
    _, adv, _ = _both_ways(d, value, boot_v, -d["last_w"])
    target = value + adv
    resid = np.var(target - value)
    logged_ev = 1.0 - resid / np.var(target)
    survival_ev = 1.0 - resid / np.var(target + d["w"])
    # u = 0 everywhere, so target + W is the advantage itself and the survival part is exactly 0.
    assert abs(survival_ev) < 1e-3, f"it knows nothing about survival: {survival_ev:.5f}"
    assert logged_ev > 0.8, f"and the log calls it a good critic: {logged_ev:.3f}"


def test_once_the_critic_has_fitted_w_the_shaping_signal_is_gone_from_the_advantages():
    """With a constant critic the advantage follows the one-step change in well-being. With a
    critic equal to -W it does not: it is the advantage of the unshaped reward with u = 0, in which
    W appears nowhere."""
    d = _lives(23)
    zeros = np.zeros((T, N, B))
    shaped, a_const, _ = _both_ways(d, zeros, zeros, np.zeros((N, B)))
    felt = GAMMA * d["w_next"] - d["w"]
    assert np.corrcoef(a_const.ravel(), felt.ravel())[0, 1] > 0.5       # 0.65 on this seed

    boot_v = np.where(d["cut"], -d["w_next"], 0.0)
    _, a_fitted, _ = _both_ways(d, -d["w"], boot_v, -d["last_w"])
    w_free = _adv(d["r_env"], zeros, d["done"], zeros, np.zeros((N, B)))
    assert np.abs(a_fitted - w_free).max() < 2e-4
    # What is left is the death itself (it ends well-being and costs 1), not the shaping term.
    assert abs(np.corrcoef(a_fitted.ravel(), felt.ravel())[0, 1]) < 0.1  # 0.01 on this seed
