"""Three readings in the training log that misled, and the ones that replace them
(docs/tickets/T-04 steps 6 and 7; docs/REVIEW.md 2.7 and 2.9).

  entropy, entropy_coef   a mean over ALL brains, where a brain with no learned step counts as 0.
                          They tracked how many agents were alive (r = 0.94 to 0.96).
                          -> entropy_live, entropy_coef_live, brains_learning
  watched_fraction        counted over every slot and step, empty ones included.
                          -> watched_fraction_live
  value_ev                rewards the critic for learning the shaping term alone.
                          -> value_unshaped_ev

The old fields keep their old meaning, so runs made before and after stay comparable.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lifesim import env as E
from lifesim.config import EnvConfig
from lifesim.ppo_multi import MAConfig, Transition, explained_variances, make_train

ENV = EnvConfig(grid_size=12, n_agents=3)
N = 3


# ------------------------------------------------------------------ the critic's fit, shaping taken out

def _old_ev(value, target, valid):
    """The formula as it stood in learn_core before it was moved into a function."""
    m = valid.astype(jnp.float32)
    n = jnp.maximum(m.sum(), 1.0)
    resid = (((target - value) ** 2) * m).sum() / n
    mean = (target * m).sum() / n
    var = (((target - mean) ** 2) * m).sum() / n
    return 1.0 - resid / jnp.maximum(var, 1e-8)


def _sample(seed=0, shape=(40, 3, 2)):
    rng = np.random.default_rng(seed)
    phi = jnp.asarray(rng.uniform(0.2, 2.0, shape), jnp.float32)
    valid = jnp.asarray(rng.random(shape) > 0.2)
    noise = jnp.asarray(rng.normal(0, 0.02, shape), jnp.float32)
    return phi, valid, noise


def test_a_critic_that_knows_only_the_shaping_term_scores_high_on_one_and_nothing_on_the_other():
    phi, valid, noise = _sample()
    ev, sev = explained_variances(-phi, -phi + noise, phi, valid)
    assert float(ev) > 0.9
    assert float(sev) < 0.1


def test_an_untrained_critic_scores_the_other_way_round():
    """Found by the first stage 1 smoke run: a critic that had learned nothing read 0.91 on the
    unshaped figure. A constant critic leaves well-being standing in for value, and well-being
    explains the unshaped target. So the unshaped figure alone cannot be a gate: the untrained
    network passes it. It is the PAIR that separates untrained from learned-only-the-shaping-term."""
    phi, valid, noise = _sample(5)
    value = jnp.zeros_like(phi)
    ev, unshaped = explained_variances(value, value + noise, phi, valid)
    assert float(ev) < 0.05
    assert float(unshaped) > 0.9


def test_a_perfect_critic_scores_one_on_both():
    phi, valid, noise = _sample(1)
    target = -phi + 5 * noise + jnp.linspace(0, 1, phi.shape[0])[:, None, None]
    ev, sev = explained_variances(target, target, phi, valid)
    assert float(ev) == pytest.approx(1.0) and float(sev) == pytest.approx(1.0)


def test_the_plain_figure_is_exactly_what_was_logged_before():
    phi, valid, noise = _sample(2)
    value, target = 3 * noise, -phi + noise
    ev, _ = explained_variances(value, target, phi, valid)
    assert float(ev) == pytest.approx(float(_old_ev(value, target, valid)), abs=1e-6)


def test_steps_nobody_lived_do_not_count():
    phi, valid, noise = _sample(3)
    value, target = noise, -phi + noise
    junk = jnp.where(valid, target, 1e3)
    a = explained_variances(value, target, phi, valid)
    b = explained_variances(value, junk, phi, valid)
    assert float(a[0]) == pytest.approx(float(b[0]), abs=1e-5) and float(a[1]) == pytest.approx(float(b[1]), abs=1e-5)


def test_with_no_shaping_term_the_two_are_the_same_number():
    phi, valid, noise = _sample(4)
    ev, sev = explained_variances(noise, 2 * noise + 0.1, jnp.zeros_like(phi), valid)
    assert float(ev) == pytest.approx(float(sev), abs=1e-6)


# ------------------------------------------------------------------ W(state): what the reward subtracts

@pytest.fixture(scope="module")
def world():
    cfg = MAConfig(num_worlds=1, num_steps=8, total_ticks=10 ** 6, num_minibatches=1, encoder="mlp",
                   hidden=32, world_model=False, update_epochs=2, sleep_learning=False)
    _, init, update = make_train(ENV, cfg)
    runner, pop = init(jax.random.PRNGKey(3))
    return cfg, update, runner, pop


@pytest.mark.slow
def test_felt_wellbeing_is_the_potential_the_reward_uses_and_zero_for_the_dead(world):
    _, _, runner, _ = world
    s = jax.tree_util.tree_map(lambda x: x[0], runner[2])
    w = E.felt_wellbeing(s, ENV)
    want = E.wellbeing(s.health, s.satiety, s.hydration, s.energy, s.body_temp, s.stress, s.pain_aversion, ENV,
                       s.sleepiness)
    np.testing.assert_allclose(np.asarray(w), np.asarray(want), rtol=1e-6)
    assert float(w.min()) > 0
    dead = s._replace(alive=s.alive.at[1].set(False))
    assert float(E.felt_wellbeing(dead, ENV)[1]) == 0.0


# ------------------------------------------------------------------ the learner's log

def _lived(world, ticks=8):
    """Eight ticks of one world, recorded as the continuous world records them."""
    _, update, runner, _ = world
    params, opt_state, states, obs, mask, reset, carry, key, _ = runner
    s = jax.tree_util.tree_map(lambda x: x[0], states)
    init_carry, rows = carry, []
    for _ in range(ticks):
        o, m = E.observe(s, ENV)[:, None], E.action_mask(s, ENV)[:, None]
        key, k = jax.random.split(key)
        carry, a, msg, logp, v = update.act(params, carry, o, m, reset, k)
        s2, r, _, info = E.step(s, a[:, 0], ENV, msg[:, 0])
        rows.append(Transition(reset, info.died[:, None], s.alive[:, None], a, v, r[:, None], logp, o, m, msg,
                               (info.spoke & s.alive)[:, None], s.pos[:, None], s.health[:, None],
                               jnp.broadcast_to(E.is_night(s.t, ENV), (N, 1)), info.died[:, None],
                               info.slept.astype(jnp.float32)[:, None], jnp.ones((N, 1)), jnp.zeros((N, 1)),
                               jnp.zeros((N, 1), jnp.int32), E.felt_wellbeing(s, ENV)[:, None]))
        reset, s = info.born[:, None], s2
    traj = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *rows)
    o, m = E.observe(s, ENV)[:, None], E.action_mask(s, ENV)[:, None]
    _, _, _, _, last_v = update.act(params, carry, o, m, reset, key)
    return params, opt_state, traj, init_carry, last_v


@pytest.fixture(scope="module")
def logs(world):
    cfg, update, _, pop = world
    params, opt_state, traj, ic, last_v = _lived(world)
    learn = lambda t: {k: np.asarray(v) for k, v in
                       update.learn_core(params, opt_state, t, ic, last_v, jax.random.PRNGKey(9), pop)[3].items()}
    absent = traj._replace(valid=traj.valid.at[:, 2].set(False))            # brain 2 was not there
    return cfg, traj, learn(traj), learn(absent), learn(traj._replace(phi=jnp.zeros_like(traj.phi)))


@pytest.mark.slow
def test_every_transition_carries_the_wellbeing_it_started_from(logs):
    _, traj, *_ = logs
    assert traj.phi.shape == traj.reward.shape and float(traj.phi.min()) > 0


@pytest.mark.slow
def test_with_everyone_present_the_old_and_new_entropy_agree(logs):
    cfg, _, full, _, _ = logs
    assert float(full["brains_learning"]) == N
    assert float(full["entropy_live"]) == pytest.approx(float(full["entropy"]), rel=1e-5)
    assert float(full["entropy_coef_live"]) == pytest.approx(cfg.ent_coef, rel=1e-5)


@pytest.mark.slow
def test_an_absent_brain_drags_the_old_entropy_down_and_not_the_new_one(logs):
    """The whole finding in one assertion: entropy = entropy_live x (brains learning / brains)."""
    cfg, _, full, absent, _ = logs
    assert float(absent["brains_learning"]) == N - 1
    assert float(absent["entropy"]) == pytest.approx(float(absent["entropy_live"]) * (N - 1) / N, rel=1e-5)
    assert float(absent["entropy_live"]) > 0.9 * float(full["entropy_live"]), "the living did not stop exploring"
    assert float(absent["entropy"]) < 0.75 * float(full["entropy"]), "but the old figure says they did"


@pytest.mark.slow
def test_the_entropy_coefficient_is_diluted_the_same_way_and_the_live_one_is_not(logs):
    cfg, _, _, absent, _ = logs
    assert float(absent["entropy_coef"]) == pytest.approx(cfg.ent_coef * (N - 1) / N, rel=1e-5)
    assert float(absent["entropy_coef_live"]) == pytest.approx(cfg.ent_coef, rel=1e-5)


@pytest.mark.slow
def test_watching_is_counted_over_the_steps_someone_lived(logs):
    _, traj, full, absent, _ = logs
    for m, t in ((full, traj), (absent, traj._replace(valid=traj.valid.at[:, 2].set(False)))):
        share_lived = float(np.asarray(t.valid).mean())
        assert float(m["watched_fraction_live"]) == pytest.approx(float(m["watched_fraction"]) / share_lived, rel=1e-5, abs=1e-7)
    assert float(absent["watched_fraction_live"]) >= float(absent["watched_fraction"])


@pytest.mark.slow
def test_the_unshaped_fit_is_logged_and_differs_from_the_plain_one_only_through_wellbeing(logs):
    _, _, full, _, no_phi = logs
    assert np.isfinite(full["value_unshaped_ev"]) and np.isfinite(full["value_ev"])
    assert float(no_phi["value_unshaped_ev"]) == pytest.approx(float(no_phi["value_ev"]), abs=1e-6)
    assert float(no_phi["value_ev"]) == pytest.approx(float(full["value_ev"]), abs=1e-6), "the plain figure ignores phi"
    assert abs(float(full["value_unshaped_ev"]) - float(full["value_ev"])) > 1e-4
