"""Dangerous predators (with_threats predator_rest, predator_kill_below; experiment design 9): an
ambusher's strike kills outright someone already hurt, and a predator is back on the hunt sooner."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lifesim import env as E
from lifesim import threats
from test_fauna import CFG, KEYS, _world, put
from test_taming import _cells, _far

AWAKE = dataclasses.replace(CFG, animal_sleep=0.0)


def _strikes(cfg, species, health):
    """Over many seeds: of agent 0 (at `health`, beside a `species`), how often it was attacked, and
    of the attacked how many died of predation."""
    s, land = _world()
    a, p = _cells(land, 2)
    s = s._replace(pos=jnp.asarray([a, _far(land, a)], jnp.int32), predators=put(s.predators, 0, species, p),
                   health=s.health.at[0].set(health))
    info = jax.vmap(lambda k: E.step(s._replace(key=k), jnp.full(2, E.REST, jnp.int32), cfg))(KEYS)[3]
    hit = np.asarray(info.attacked_by_predator[:, 0])
    killed = np.asarray(info.died[:, 0]) & (np.asarray(info.death_cause[:, 0]) == E.CAUSE_PREDATION)
    return hit, killed


def test_an_ambusher_kills_the_already_hurt_outright_only_when_switched_on():
    deadly = dataclasses.replace(AWAKE, predator_kill_below=0.5)
    hit, killed = _strikes(deadly, "big cat", 0.3)
    assert hit.sum() > 10                                         # it does strike
    assert (killed == hit).all()                                  # and every strike kills
    hit, killed = _strikes(AWAKE, "big cat", 0.3)                 # as designed: a bite of ~0.18, survived
    assert hit.sum() > 10 and not killed.any()


def test_the_healthy_and_a_non_ambusher_get_a_second_chance():
    deadly = dataclasses.replace(AWAKE, predator_kill_below=0.5)
    hit, killed = _strikes(deadly, "big cat", 0.9)                # above the threshold: wounded, not killed
    assert hit.sum() > 10 and not killed.any()
    hit, killed = _strikes(deadly, "wolf", 0.3)                   # a wolf hunts in the open, not from cover
    assert hit.sum() > 10 and not killed.any()


def test_predator_rest_scales_the_pause_and_both_knobs_are_checked():
    base = CFG
    c = threats.with_threats(base, predator_rest=0.25, predator_kill_below=0.5)
    assert c.predator_rest_ticks == round(base.predator_rest_ticks * 0.25)
    assert c.predator_kill_below == 0.5
    same = threats.with_threats(base)
    assert same.predator_rest_ticks == base.predator_rest_ticks and same.predator_kill_below == 0.0
    for bad in (dict(predator_rest=0.0), dict(predator_kill_below=1.5)):
        with pytest.raises(ValueError):
            threats.with_threats(base, **bad)
