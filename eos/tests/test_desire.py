"""Desire, a drive like hunger: it builds in adults, mating empties it, and its relief is felt at once.
It enters the reward only through felt well-being (potential-based), so it guides learning without paying for acts."""
import dataclasses

import jax.numpy as jnp
import numpy as np

from lifesim import env as E
from test_reproduction import MATE, REST, _world, fed

BOTH, ALONE = jnp.asarray([MATE, MATE, REST, REST], jnp.int32), jnp.asarray([REST, REST, REST, REST], jnp.int32)


def _desirous(s, d=0.8):
    return fed(s)._replace(desire=jnp.full(s.pos.shape[0], d))


def test_desire_builds_in_adults_and_mating_empties_it():
    cfg, s = _world(conception_prob=0.0, desire_weight=0.3)
    s = _desirous(s, 0.3)
    rested = E.step(s, ALONE, cfg)[0]
    assert (np.asarray(rested.desire[:2]) > 0.3).all()                      # the two adults want more
    mated = E.step(s, BOTH, cfg)
    assert bool(mated[3].mated[0]) and bool(mated[3].mated[1])
    assert np.allclose(np.asarray(mated[0].desire[:2]), 0.0)                # and mating empties it
    child = s._replace(birth_age=s.birth_age.at[0].set(0))
    assert float(E.step(child, ALONE, cfg)[0].desire[0]) == 0.0             # a child feels none


def test_relief_is_felt_when_mating():
    cfg, s = _world(conception_prob=0.0, desire_weight=0.3)
    s = _desirous(s)
    r_mate, r_wait = E.step(s, BOTH, cfg)[1], E.step(s, ALONE, cfg)[1]
    gain = np.asarray(r_mate[:2] - r_wait[:2])
    assert (gain > 0.05).all()                                              # about 0.5 x 0.3 x (1 - 0.8^2) = 0.054 and more


def test_desire_is_sensed_and_can_be_switched_off():
    cfg, s = _world(conception_prob=0.0, desire_weight=0.3)
    lo, hi = np.asarray(E.observe(_desirous(s, 0.0), cfg))[0], np.asarray(E.observe(_desirous(s, 0.9), cfg))[0]
    assert (lo != hi).sum() >= 1                                            # one's own desire is felt
    off = dataclasses.replace(cfg, desire_weight=0.0)
    s_off = E.step(_desirous(s, 0.0), ALONE, off)[0]
    assert float(s_off.desire[0]) == 0.0
    assert np.isclose(float(E.wellbeing(*(jnp.ones(1),) * 4, jnp.zeros(1), jnp.zeros(1), jnp.ones(1), off, 0.0, jnp.ones(1))[0]),
                      float(E.wellbeing(*(jnp.ones(1),) * 4, jnp.zeros(1), jnp.zeros(1), jnp.ones(1), off, 0.0, jnp.zeros(1))[0]))


def test_unmet_desire_costs_every_tick_and_mating_ends_the_cost():
    """desire_cost alone (no shaping): an ache paid each tick it lasts, so mating pays over the whole cycle."""
    cfg, s = _world(conception_prob=0.0, desire_weight=0.0, desire_cost=0.01)
    wanting, calm = _desirous(s, 0.8), _desirous(s, 0.0)
    assert (np.asarray(E.step(calm, ALONE, cfg)[0].desire[:2]) > 0.0).all()         # the drive runs on the cost alone
    ache = np.asarray(E.step(calm, ALONE, cfg)[1][:2] - E.step(wanting, ALONE, cfg)[1][:2])
    assert (ache > 0.005).all() and (ache < 0.01).all()                             # about 0.01 x 0.8^2 = 0.0064 a tick
    off = dataclasses.replace(cfg, desire_cost=0.0)
    with_cost = np.asarray(E.step(wanting, BOTH, cfg)[1][:2] - E.step(wanting, ALONE, cfg)[1][:2])
    without = np.asarray(E.step(wanting, BOTH, off)[1][:2] - E.step(wanting, ALONE, off)[1][:2])
    assert (with_cost - without > 0.005).all()                                      # mating ends the ache at once
    child = wanting._replace(birth_age=wanting.birth_age.at[0].set(0))
    grown = np.asarray(E.step(child, ALONE, cfg)[1])
    assert float(E.step(child, ALONE, cfg)[0].desire[0]) == 0.0 and grown[0] > grown[1]   # a child pays nothing
