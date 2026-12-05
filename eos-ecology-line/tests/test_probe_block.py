"""The need-dependence probe (docs/tickets/T-04, docs/DESIGN.md D-11).

The failure this project has to fix is that behaviour does not depend on need. Until now that could
only be seen by finishing a run and replaying it. The probe shows each brain the same real
observations with one need set low and then high, and reads how far the matching act moves. Unlike
the replayed rates it has no availability effect: the observation is the same, only the need
differs (docs/REVIEW.md 2.9a).
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lifesim import env as E
from lifesim.config import EnvConfig
from lifesim.policy import DECODE_INDEX, make_network

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _probe_common as pc  # noqa: E402
import _probe_set as ps  # noqa: E402

ENV = EnvConfig(grid_size=12, n_agents=3)
A, M = E.N_ACTIONS, E.EXTRA_LOGITS
NWIN = ENV.view_size ** 2 * E.N_OBS_CHANNELS
D = E.obs_dim(ENV)
DRINK, SEEK_WATER = E.ACTION_NAMES.index("drink"), E.ACTION_NAMES.index("seek_water")
P = 64


def _obs(seed=0):
    """Observations with plausible need values; everything legal."""
    obs = np.random.default_rng(seed).uniform(0.2, 0.8, (P, D)).astype(np.float32)
    return obs, np.ones((P, A), bool)


def _policy(drink_logit, value=lambda o: np.zeros(len(o))):
    """A hand-built brain: drink_logit(observations) -> the drink logit; every other act at 0."""
    def forward(obs, mask):
        logits = np.zeros((len(obs), A))
        logits[:, DRINK] = drink_logit(obs)
        z = np.where(mask, logits, -1e9)
        p = np.exp(z - z.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True), value(obs), np.zeros((len(obs), 8))
    return forward


WATER = NWIN + DECODE_INDEX[1]


# ------------------------------------------------------------------ dP: does the act follow the need

def test_a_brain_that_drinks_when_thirsty_scores_high():
    f = _policy(lambda o: 20.0 * (0.5 - o[:, WATER]))
    assert ps.effects(f, *_obs(), ENV)["thirst_dP"] > 0.5


def test_a_brain_that_drinks_when_full_scores_negative():
    f = _policy(lambda o: 20.0 * (o[:, WATER] - 0.5))
    assert ps.effects(f, *_obs(), ENV)["thirst_dP"] < -0.5


def test_a_brain_whose_drinking_ignores_thirst_scores_exactly_zero():
    f = _policy(lambda o: np.full(len(o), 1.5))
    assert ps.effects(f, *_obs(), ENV)["thirst_dP"] == 0.0


def test_seeking_water_counts_as_acting_on_thirst():
    def f(obs, mask):
        logits = np.zeros((len(obs), A))
        logits[:, SEEK_WATER] = 20.0 * (0.5 - obs[:, WATER])
        p = np.exp(logits - logits.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True), np.zeros(len(obs)), np.zeros((len(obs), 8))
    assert ps.effects(f, *_obs(), ENV)["thirst_dP"] > 0.5


def test_each_need_is_read_on_its_own_input():
    """Drinking that follows FOOD must not show up as acting on thirst."""
    f = _policy(lambda o: 20.0 * (0.5 - o[:, NWIN + DECODE_INDEX[0]]))
    out = ps.effects(f, *_obs(), ENV)
    assert out["thirst_dP"] == 0.0
    assert set(k for k in out if k.endswith("_dP")) == {"thirst_dP", "hunger_dP", "cold_dP"}


# ------------------------------------------------------------------ dV and dU: the critic, shaping removed

def _wellbeing_from_obs(obs, cfg):
    o = lambda i: obs[:, NWIN + i]
    return np.asarray(E.wellbeing(o(3), o(0), o(1), o(2), o(5), o(9), o(10) * 4.0, cfg, o(19)))


def test_the_change_in_wellbeing_from_thirsty_to_full_is_what_the_review_computed():
    cfg, _ = pc.build("stage1")
    assert ps.wellbeing_change("thirst", cfg) == pytest.approx(0.24, abs=1e-6)
    assert ps.wellbeing_change("hunger", cfg) == pytest.approx(0.24, abs=1e-6)
    assert ps.wellbeing_change("cold", cfg) > 0


def test_a_critic_that_learned_only_the_shaping_term_has_negative_dV_and_zero_dU():
    """V = -W is what shaping alone asks for. dV reads -0.24 and looks like 'values thirst';
    dU, with well-being added back, reads 0: this critic knows nothing about survival."""
    cfg, _ = pc.build("stage1")
    obs = np.random.default_rng(1).uniform(0.2, 0.8, (P, NWIN + 40)).astype(np.float32)
    f = _policy(lambda o: np.zeros(len(o)), value=lambda o: -_wellbeing_from_obs(o, cfg))
    out = ps.effects(f, obs, np.ones((P, A), bool), cfg, nwin=NWIN)
    assert out["thirst_dV"] == pytest.approx(-0.24, abs=1e-5)
    assert out["thirst_dU"] == pytest.approx(0.0, abs=1e-5)


def test_a_constant_critic_has_zero_dV_and_the_whole_wellbeing_change_as_dU():
    cfg, _ = pc.build("stage1")
    obs = np.random.default_rng(2).uniform(0.2, 0.8, (P, NWIN + 40)).astype(np.float32)
    out = ps.effects(_policy(lambda o: np.zeros(len(o))), obs, np.ones((P, A), bool), cfg, nwin=NWIN)
    assert out["thirst_dV"] == 0.0
    assert out["thirst_dU"] == pytest.approx(0.24, abs=1e-6)


# ------------------------------------------------------------------ the set as given

def test_entropy_of_a_uniform_brain_is_the_log_of_the_legal_acts():
    obs, mask = _obs()
    mask[:, 20:] = False
    out = ps.effects(_policy(lambda o: np.zeros(len(o))), obs, mask, ENV)
    assert out["entropy"] == pytest.approx(np.log(20), abs=1e-6)


def test_memory_and_critic_spread_are_reported():
    rng = np.random.default_rng(3)
    h = rng.normal(0, 1, (P, 8))

    def f(obs, mask):
        p = np.full((len(obs), A), 1.0 / A)
        return p, obs[:, WATER] * 2.0, h[:len(obs)]
    out = ps.effects(f, *_obs(), ENV)
    assert out["h_var"] == pytest.approx(h.var(0).mean(), rel=1e-6)
    assert 4.0 < out["h_rank"] <= 8.0
    assert out["v_sd"] > 0.1


def test_brains_are_averaged_and_the_worst_one_is_named():
    blocks = [{"thirst_dP": 0.4, "entropy": 2.0}, {"thirst_dP": -0.2, "entropy": 1.0}]
    out = ps.summarise(blocks)
    assert out["thirst_dP"] == pytest.approx(0.1) and out["entropy"] == pytest.approx(1.5)
    assert out["thirst_dP_min"] == pytest.approx(-0.2)


# ------------------------------------------------------------------ when to probe

def test_the_first_logged_row_is_probed_and_then_one_per_interval():
    probed, last = [], None
    for update in range(1, 31):
        if ps.due(update, last, every=10):
            probed.append(update)
            last = update
    assert probed == [1, 11, 21]


def test_probe_every_zero_switches_it_off():
    assert not any(ps.due(u, None, every=0) for u in range(1, 50))


def test_a_sparse_log_still_gets_probes():
    """With --log-every 3 no logged update is a multiple of 10; the rule is 'at least 10 updates
    since the last probe', not 'update divisible by 10'."""
    probed, last = [], None
    for update in range(3, 40, 3):
        if ps.due(update, last, every=10):
            probed.append(update)
            last = update
    assert probed == [3, 15, 27, 39]


# ------------------------------------------------------------------ on the real world and network

def _pop():
    from lifesim.ppo_multi import MAConfig, make_train
    cfg = MAConfig(num_worlds=1, num_steps=8, total_ticks=10 ** 6, num_minibatches=1, encoder="mlp",
                   hidden=32, world_model=False, update_epochs=1, sleep_learning=False)
    net, init, _ = make_train(ENV, cfg)
    runner, pop = init(jax.random.PRNGKey(3))
    return net, runner, pop


@pytest.fixture(scope="module")
def built():
    net, runner, pop = _pop()
    obs, mask = ps.make_probe_set(ENV, pop, n=40, seed=123, ticks=30)
    return net, runner, pop, obs, mask


@pytest.mark.slow
def test_the_probe_moves_the_inputs_the_agents_own_needs_arrive_on(built):
    """If the observation layout ever changes, the probe would silently poke the wrong input."""
    _, runner, _, _, _ = built
    s = jax.tree_util.tree_map(lambda x: x[0], runner[2])
    o = np.asarray(E.observe(s, ENV))
    for need, field in (("thirst", s.hydration), ("hunger", s.satiety), ("cold", s.body_temp)):
        np.testing.assert_allclose(o[:, ps.need_index(need, ENV)], np.asarray(field), rtol=1e-6, err_msg=need)


@pytest.mark.slow
def test_the_probe_set_is_the_same_every_time_and_holds_only_the_living_and_awake(built):
    _, _, pop, obs, mask = built
    again, mask2 = ps.make_probe_set(ENV, pop, n=40, seed=123, ticks=30)
    np.testing.assert_array_equal(obs, again)
    np.testing.assert_array_equal(mask, mask2)
    assert obs.shape == (40, D) and mask.shape == (40, A)
    assert (obs[:, ps.ASLEEP(ENV)] == 0).all(), "sleepers have one or two legal acts and would swamp entropy"
    assert (obs[:, NWIN + 3] > 0).all(), "the dead have health 0"


@pytest.mark.slow
def test_an_untrained_network_does_not_act_on_thirst(built):
    """The Done-when of the ticket, at small scale: every field present and finite, and dP near 0."""
    net, runner, _, obs, mask = built
    block = ps.probe_block(ps.make_forward(net, 32), runner[0], obs, mask, ENV)
    want = {f"{n}_{k}" for n in ("thirst", "hunger", "cold") for k in ("dP", "dV", "dU")} | \
        {"h_var", "h_rank", "needs_r2", "v_sd", "entropy", "thirst_dP_min"}
    assert set(block) == want
    assert all(np.isfinite(v) for v in block.values())
    assert abs(block["thirst_dP"]) < 0.01
    assert block["entropy"] > 1.0


@pytest.mark.slow
def test_probing_does_not_change_the_weights(built):
    net, runner, _, obs, mask = built
    before = [np.asarray(x).copy() for x in jax.tree_util.tree_leaves(runner[0])]
    ps.probe_block(ps.make_forward(net, 32), runner[0], obs, mask, ENV)
    for a, b in zip(before, jax.tree_util.tree_leaves(runner[0])):
        np.testing.assert_array_equal(a, np.asarray(b))
