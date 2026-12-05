"""Conception follows safety: stress lowers the chance of conceiving, but a band under threat still has children."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from lifesim import env as E
from test_reproduction import MATE, REST, _world

KEYS = jax.random.split(jax.random.PRNGKey(3), 400)


def _rate(cfg, s, stress):
    s = s._replace(satiety=jnp.ones(4), hydration=jnp.ones(4), energy=jnp.ones(4), stress=jnp.full(4, stress))
    acts = jnp.asarray([MATE, MATE, REST, REST], jnp.int32)
    info = jax.vmap(lambda k: E.step(s._replace(key=k), acts, cfg)[3])(KEYS)
    return float(np.asarray(info.conceived[:, 0]).mean())


def test_a_calm_life_conceives_more_but_fear_does_not_stop_it():
    cfg, s = _world(conception_prob=0.5)
    calm, afraid = _rate(cfg, s, 0.0), _rate(cfg, s, 0.95)
    assert 0.42 < calm < 0.58                                   # the full chance
    assert 0.08 < afraid < 0.22                                 # 0.5 x (1 - 0.75 x 0.95) = 0.14: lower, not zero
    old = dataclasses.replace(cfg, conception_stress_block=True)
    assert _rate(old, s, 0.95) == 0.0                           # the old rule, kept as an option
