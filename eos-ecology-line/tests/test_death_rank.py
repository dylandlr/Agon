"""A check on the critic that the critic did not write (docs/tickets/T-27, docs/REVIEW.md L-17).

Every explained-variance figure compares the critic with a target that is mostly its own output,
so an untrained critic can score 0.91 on one form and a critic that learned only the shaping term
0.98 on the other. `death_rank` uses a label the critic had no hand in: does this agent die within
the next k ticks. It asks how well u = V + W ranks survivors above the about-to-die, and how well
felt well-being W does alone. The critic earns only the difference.

The two properties everything rests on, pinned first:
  * a constant critic gains exactly nothing        (an untrained network must not pass a gate)
  * a critic that learned only -W scores 0.5       (and so loses to well-being itself)
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lifesim import env as E
from lifesim.config import EnvConfig
from lifesim.ppo_multi import MAConfig, Transition, death_rank, make_train


def _auc_by_hand(score, dies, valid):
    """P(a survivor's score > an about-to-die step's score), ties counting half. O(n^2), obvious."""
    s, d, v = (np.asarray(x).ravel() for x in (score, dies, valid))
    live, dead = s[v & (d == 0)], s[v & (d == 1)]
    if len(live) == 0 or len(dead) == 0:
        return float("nan")
    return float(((live[:, None] > dead[None, :]) + 0.5 * (live[:, None] == dead[None, :])).mean())


def _world(seed=0, shape=(30, 3, 2), death_rate=0.15):
    rng = np.random.default_rng(seed)
    dies = (rng.random(shape) < death_rate).astype(np.float32)
    # well-being is a weak predictor of death, as in the simulation: lower when about to die
    phi = (rng.uniform(0.5, 1.5, shape) - 0.25 * dies).astype(np.float32)
    valid = rng.random(shape) > 0.2
    return phi, dies, valid, rng


def _f(x):
    return [float(v) for v in x]


# ------------------------------------------------------------------ the two properties

def test_a_constant_critic_gains_exactly_nothing_over_wellbeing():
    phi, dies, valid, _ = _world()
    auc_u, auc_w, _, _ = _f(death_rank(jnp.zeros_like(phi), phi, dies, valid))
    assert auc_u == auc_w
    assert 0.5 < auc_w < 1.0, "well-being alone does predict death here, so there is something to beat"


def test_a_critic_shifted_by_a_constant_is_still_gaining_nothing():
    phi, dies, valid, _ = _world(1)
    auc_u, auc_w, _, _ = _f(death_rank(jnp.full_like(phi, -3.7), phi, dies, valid))
    assert auc_u == pytest.approx(auc_w, abs=2e-3)       # float32 rounding of phi + c can merge two values


def test_a_critic_that_learned_only_the_shaping_term_scores_a_coin_flip():
    """V = -W makes u constant: every comparison is a tie. It ranks no better than chance and
    WORSE than well-being, which is the cancellation of L-15 seen from the outside."""
    phi, dies, valid, _ = _world(2)
    auc_u, auc_w, _, _ = _f(death_rank(-phi, phi, dies, valid))
    assert auc_u == pytest.approx(0.5, abs=1e-6)
    assert auc_u - auc_w < -0.05


# ------------------------------------------------------------------ it measures what it says

def test_it_matches_the_obvious_pairwise_count_ties_included():
    phi, dies, valid, rng = _world(3)
    value = np.round(rng.normal(0, 0.3, phi.shape), 1).astype(np.float32)        # rounded: plenty of ties
    phi_r = np.round(phi, 1)
    auc_u, auc_w, n_die, n_live = _f(death_rank(value, phi_r, dies, valid))
    assert auc_u == pytest.approx(_auc_by_hand(value + phi_r, dies, valid), abs=1e-5)
    assert auc_w == pytest.approx(_auc_by_hand(phi_r, dies, valid), abs=1e-5)
    assert n_die == (valid & (dies == 1)).sum() and n_live == (valid & (dies == 0)).sum()


def test_a_known_table_gives_the_hand_computed_number():
    """Scores 1,1,2 for the dying and 1,2,2,3 for survivors: of 12 pairs, 7 survivor-higher and 4
    ties, so (7 + 2) / 12 = 0.75."""
    score = jnp.asarray([1, 1, 2, 1, 2, 2, 3], jnp.float32)[:, None, None]
    dies = jnp.asarray([1, 1, 1, 0, 0, 0, 0], jnp.float32)[:, None, None]
    auc_u, _, n_die, n_live = _f(death_rank(score, jnp.zeros_like(score), dies, jnp.ones_like(dies, bool)))
    assert (auc_u, n_die, n_live) == (pytest.approx(0.75), 3, 4)


def test_a_critic_that_sees_death_coming_scores_one():
    phi, dies, valid, _ = _world(4)
    auc_u, _, _, _ = _f(death_rank(-10.0 * dies - phi, phi, dies, valid))
    assert auc_u == pytest.approx(1.0)


def test_a_critic_that_adds_real_information_gains_and_one_that_adds_noise_does_not():
    phi, dies, valid, rng = _world(5, shape=(200, 4, 4))
    informed = (-0.5 * dies + rng.normal(0, 0.3, phi.shape)).astype(np.float32)
    noise = rng.normal(0, 0.3, phi.shape).astype(np.float32)
    gain = lambda v: (lambda a: a[0] - a[1])(_f(death_rank(v, phi, dies, valid)))
    assert gain(informed) > 0.1
    assert gain(noise) < 0.0, "noise on top of well-being can only blur its ranking"


def test_steps_nobody_lived_or_that_are_not_settled_do_not_count():
    phi, dies, valid, rng = _world(6)
    value = rng.normal(0, 0.3, phi.shape).astype(np.float32)
    a = _f(death_rank(value, phi, dies, valid))
    junk_v = np.where(valid, value, 1e6).astype(np.float32)
    junk_d = np.where(valid, dies, 1.0 - dies).astype(np.float32)
    assert _f(death_rank(junk_v, phi, junk_d, valid)) == pytest.approx(a, abs=1e-6)


# ------------------------------------------------------------------ when there is nothing to rank

def test_a_window_with_no_deaths_has_no_answer_rather_than_a_coin_flip():
    phi, dies, valid, _ = _world(7)
    auc_u, auc_w, n_die, n_live = _f(death_rank(jnp.zeros_like(phi), phi, np.zeros_like(dies), valid))
    assert np.isnan(auc_u) and np.isnan(auc_w) and n_die == 0 and n_live > 0


def test_a_window_where_everyone_is_dying_has_no_answer_either():
    phi, dies, valid, _ = _world(8)
    auc_u, auc_w, _, n_live = _f(death_rank(jnp.zeros_like(phi), phi, np.ones_like(dies), valid))
    assert np.isnan(auc_u) and np.isnan(auc_w) and n_live == 0


# ------------------------------------------------------------------ in the learner's log

ENV = EnvConfig(grid_size=12, n_agents=3)
N, T, K = 3, 10, 2


@pytest.fixture(scope="module")
def lived():
    """Ten ticks of one world recorded as the continuous world records them, with hazard_k = 2 so
    labels settle inside the window."""
    cfg = MAConfig(num_worlds=1, num_steps=T, total_ticks=10 ** 6, num_minibatches=1, encoder="mlp", hidden=32,
                   world_model=False, update_epochs=1, sleep_learning=False, hazard_k=K)
    _, init, update = make_train(ENV, cfg)
    runner, pop = init(jax.random.PRNGKey(3))
    params, opt_state, states, obs, mask, reset, carry, key, _ = runner
    s = jax.tree_util.tree_map(lambda x: x[0], states)
    ic, rows = carry, []
    for _ in range(T):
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
    learn = lambda t: {k: np.asarray(v) for k, v in
                       update.learn_core(params, opt_state, t, ic, last_v, jax.random.PRNGKey(9), pop)[3].items()}
    return traj, learn


def _kill(traj, agent, tick):
    """Agent `agent` dies at `tick` and is gone afterwards."""
    died = traj.died.at[tick, agent, 0].set(True)
    valid = traj.valid.at[tick + 1:, agent, 0].set(False)
    return traj._replace(died=died, done=traj.done | died, valid=valid)


@pytest.mark.slow
def test_with_no_deaths_the_log_has_no_ranking_and_says_so(lived):
    traj, learn = lived
    assert not bool(np.asarray(traj.died).any()), "the fixture world is expected to be quiet for ten ticks"
    m = learn(traj)
    assert np.isnan(m["value_death_auc"]) and np.isnan(m["value_death_auc_wellbeing"])
    assert float(m["value_dying_steps"]) == 0


@pytest.mark.slow
def test_a_death_in_the_window_is_ranked_and_its_run_up_counted(lived):
    """Agent 1 dies at tick 5 with k = 2: ticks 4 and 5 are 'dies within 2 ticks'."""
    traj, learn = lived
    m = learn(_kill(traj, 1, 5))
    assert float(m["value_dying_steps"]) == 2
    assert 0.0 <= float(m["value_death_auc"]) <= 1.0 and 0.0 <= float(m["value_death_auc_wellbeing"]) <= 1.0


@pytest.mark.slow
def test_the_last_ticks_of_a_window_are_left_out_because_their_fate_is_not_known_yet(lived):
    """A death on the final tick is settled, but the survivors beside it are not (nobody knows yet
    whether they live another 2 ticks). Counting the dying and not the living from the same ticks
    would stack the comparison, so those ticks are left out altogether."""
    traj, learn = lived
    m = learn(_kill(traj, 1, T - 1))
    assert float(m["value_dying_steps"]) == 1, "tick 8 counts (ticks 8 and 9 are both seen); tick 9 does not"
    m = learn(_kill(traj, 1, T - 2))
    assert float(m["value_dying_steps"]) == 2, "ticks 7 and 8 are both settled"


@pytest.mark.slow
def test_the_untrained_networks_gain_is_small(lived):
    traj, learn = lived
    m = learn(_kill(_kill(traj, 1, 5), 2, 3))
    gain = float(m["value_death_auc"]) - float(m["value_death_auc_wellbeing"])
    assert abs(gain) < 0.25, f"an untrained critic is near constant, so it should track well-being: {gain:+.3f}"


# ------------------------------------------------------------------ in history.json

def _trainer():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("tp2_dr", Path(__file__).resolve().parents[1] / "scripts" / "train_phase2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_answer_is_written_as_null_and_never_as_a_number():
    """json would write NaN as a bare token that is not JSON, and 0.5 or 0 would read as a result."""
    tp2 = _trainer()
    block = tp2.death_rank_row({"value_death_auc": np.float32("nan"), "value_death_auc_wellbeing": np.float32("nan"),
                                "value_dying_steps": np.int32(0), "value_surviving_steps": np.int32(900)})
    assert block == {"death_auc": None, "death_auc_wellbeing": None, "death_auc_gain": None, "dying_steps": 0}
    import json
    assert "NaN" not in json.dumps(block)


def test_the_gain_is_the_critics_ranking_minus_wellbeings():
    tp2 = _trainer()
    block = tp2.death_rank_row({"value_death_auc": np.float32(0.71234), "value_death_auc_wellbeing": np.float32(0.6),
                                "value_dying_steps": np.int32(37), "value_surviving_steps": np.int32(900)})
    assert block == {"death_auc": 0.7123, "death_auc_wellbeing": 0.6, "death_auc_gain": 0.1123, "dying_steps": 37}


# ------------------------------------------------------------------ a second, longer horizon

@pytest.mark.slow
def test_the_check_is_also_made_twice_as_far_ahead(lived):
    """Measured (scripts/probe_wellbeing_horizon.py, stage1, random actions): felt well-being alone
    ranks who dies within one day at 0.91, within two days at 0.79, within four at 0.69. At one day
    the critic has almost nothing to add, so 'gain above 0' there could fail for a good critic.
    Foresight beyond what the body already says is the point of a critic, so the same check is
    logged at twice the horizon, where there is room. With k = 2 here, 'far' is 4 ticks."""
    traj, learn = lived
    m = learn(_kill(traj, 1, 5))
    assert float(m["value_dying_steps"]) == 2            # ticks 4, 5
    assert float(m["value_dying_steps_far"]) == 4        # ticks 2, 3, 4, 5
    assert 0.0 <= float(m["value_death_auc_far"]) <= 1.0 and 0.0 <= float(m["value_death_auc_wellbeing_far"]) <= 1.0


@pytest.mark.slow
def test_the_far_check_needs_twice_the_room_at_the_end_of_the_window(lived):
    traj, learn = lived
    m = learn(_kill(traj, 1, T - 1))                     # dies at tick 9; far label covers ticks 6..9
    assert float(m["value_dying_steps_far"]) == 1, "only tick 6 has 4 whole ticks of window from it"


def test_the_row_carries_both_horizons():
    tp2 = _trainer()
    nan = np.float32("nan")
    block = tp2.death_rank_row({"value_death_auc": np.float32(0.95), "value_death_auc_wellbeing": np.float32(0.9),
                                "value_dying_steps": np.int32(96),
                                "value_death_auc_far": nan, "value_death_auc_wellbeing_far": nan,
                                "value_dying_steps_far": np.int32(0)})
    assert block["death_auc_gain"] == 0.05 and block["dying_steps"] == 96
    assert block["death_auc_gain_far"] is None and block["death_auc_far"] is None and block["dying_steps_far"] == 0
