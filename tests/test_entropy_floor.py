"""MAConfig.entropy_target: an entropy floor keeps a policy from collapsing to a few acts."""
import jax
import numpy as np

from lifesim.config import EnvConfig
from lifesim.ppo_multi import MAConfig, make_train

ENV = EnvConfig(grid_size=12, n_agents=3)
ENT_COEF = 0.0005


def _run(target, updates=10, ent_coef=ENT_COEF):
    cfg = MAConfig(num_worlds=2, num_steps=32, total_ticks=10 ** 6, num_minibatches=2, encoder="mlp",
                   hidden=32, sleep_learning=False, update_epochs=4, lr=3e-3, ent_coef=ent_coef,
                   entropy_target=target)
    _, init, update = make_train(ENV, cfg)
    runner, pop = init(jax.random.PRNGKey(0))
    ents, coefs = [], []
    for _ in range(updates):
        runner, m = update(runner, pop)
        ents.append(float(m["entropy"]))
        coefs.append(float(m["entropy_coef"]))
    return np.array(ents), np.array(coefs)


def test_above_the_target_the_floor_is_the_plain_bonus():
    # A fresh policy starts near 2.5 nats; a target of 0.4 is far under it, so the first update must be
    # the baseline's exactly (the old floor shrank the bonus to 1/55 here and collapsed faster)
    free_e, free_c = _run(0.0, updates=1)
    low_e, low_c = _run(0.4, updates=1)
    np.testing.assert_allclose(low_c, free_c, rtol=1e-4)
    np.testing.assert_allclose(low_e, free_e, rtol=1e-3)


def test_logged_entropy_and_bonus_are_over_the_agents_who_lived_not_every_slot():
    # Half the slots empty (founders 2 of 4): averaged over every slot, the logged bonus read half of
    # ent_coef and the entropy half of the policy's (in society30, 8 of 64 alive: ~10x too low)
    from lifesim.config import with_reproduction
    env = with_reproduction(EnvConfig(grid_size=12, n_agents=4, reward_mode="survival"), n_founders=2)
    cfg = MAConfig(num_worlds=2, num_steps=32, total_ticks=10 ** 6, num_minibatches=2, encoder="mlp",
                   hidden=32, sleep_learning=False, update_epochs=1, ent_coef=ENT_COEF)
    _, init, update = make_train(env, cfg)
    runner, pop = init(jax.random.PRNGKey(0))
    _, m = update(runner, pop)
    np.testing.assert_allclose(float(m["entropy_coef"]), ENT_COEF, rtol=1e-4)
    assert float(m["entropy"]) > 1.0                      # a fresh policy: near ln(acts), not halved
    assert 0.9 < float(m["entropy_share"]) <= 1.0 + 1e-5  # and near uniform over the legal acts


def test_under_the_target_the_bonus_grows_to_its_ceiling():
    # A target above any entropy here keeps the boost on from the start, at its ceiling (55x).
    # Not tested: that entropy then ends higher. A fresh policy is already near uniform over the
    # legal acts (about 12 of 84 on average, ln 12 = 2.5 nats), so no bonus can raise it, and the
    # raw nats rise and fall with how many acts are open (asleep, hurt), not with the policy
    free_e, free_c = _run(0.0, updates=3)
    high_e, high_c = _run(5.0, updates=3)
    assert np.all(np.isfinite(high_e))
    np.testing.assert_allclose(high_c, ENT_COEF * np.exp(4.0), rtol=1e-3)
    np.testing.assert_allclose(free_c, ENT_COEF, rtol=1e-4)
