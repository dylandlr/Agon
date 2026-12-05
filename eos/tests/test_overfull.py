"""Acting on a full need costs something only when switched on, and never when the need is real."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from lifesim import env as E
from lifesim.config import EnvConfig

CFG = EnvConfig(grid_size=16, n_agents=2, skills=True, overfull_cost=0.05)
OFF = dataclasses.replace(CFG, overfull_cost=0.0)


def _beside_water():
    s = E.reset(jax.random.PRNGKey(8), CFG)
    t = np.asarray(s.terrain)
    g = t.shape[0]
    spot = next((r, c) for r in range(1, g - 1) for c in range(1, g - 1)
                if t[r, c] != E.WATER and (t[r - 1:r + 2, c - 1:c + 2] == E.WATER).any())
    return s._replace(pos=jnp.asarray([spot, spot], jnp.int32), stress=jnp.zeros(2), energy=jnp.full(2, 0.8))


def _after(s, cfg, act):
    return E.step(s, jnp.array([act, E.REST]), cfg)[0]


def test_drinking_on_a_full_need_costs_energy_and_stress():
    s = _beside_water()._replace(hydration=jnp.full(2, 0.95))
    on, off = _after(s, CFG, E.DRINK), _after(s, OFF, E.DRINK)
    assert float(off.energy[0] - on.energy[0]) > 0.04
    assert float(on.stress[0] - off.stress[0]) > 0.04


def test_drinking_when_thirsty_costs_nothing_extra():
    s = _beside_water()._replace(hydration=jnp.full(2, 0.3))
    on, off = _after(s, CFG, E.DRINK), _after(s, OFF, E.DRINK)
    assert float(on.energy[0]) == float(off.energy[0]) and float(on.stress[0]) == float(off.stress[0])
    assert float(on.hydration[0]) > 0.3


def test_the_seek_water_skill_pays_it_too_when_it_ends_in_drinking():
    s = _beside_water()._replace(hydration=jnp.full(2, 0.95))
    on, off = _after(s, CFG, E.SEEK_WATER), _after(s, OFF, E.SEEK_WATER)
    assert float(off.energy[0] - on.energy[0]) > 0.04


def test_eating_on_a_full_stomach_costs_but_a_hungry_meal_does_not():
    s = _beside_water()
    s = s._replace(inv=s.inv.at[0, E.PLANT].set(1.0), hand=s.hand.at[0].set(E.PLANT))
    full, hungry = s._replace(satiety=jnp.full(2, 0.95)), s._replace(satiety=jnp.full(2, 0.3))
    assert float(_after(full, OFF, E.EAT).energy[0] - _after(full, CFG, E.EAT).energy[0]) > 0.04
    assert float(_after(hungry, OFF, E.EAT).energy[0]) == float(_after(hungry, CFG, E.EAT).energy[0])


def test_off_by_default():
    assert EnvConfig().overfull_cost == 0.0
