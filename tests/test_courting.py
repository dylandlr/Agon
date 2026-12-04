"""An offer to mate costs no more than resting: the body rests while the agent waits beside someone."""
import jax.numpy as jnp
import numpy as np

from lifesim import env as E
from test_reproduction import MATE, REST, _world


def test_an_unanswered_offer_rests_the_body_like_resting():
    cfg, s = _world()
    s = s._replace(energy=jnp.full(4, 0.5))
    offer = E.step(s, jnp.asarray([MATE, REST, REST, REST], jnp.int32), cfg)
    rest = E.step(s, jnp.asarray([REST, REST, REST, REST], jnp.int32), cfg)
    assert not bool(offer[3].mated[0])                                    # nobody answered
    assert np.isclose(float(offer[0].energy[0]), float(rest[0].energy[0]))
    assert int(offer[0].courting[0]) > 0                                  # and the offer stays open, visibly
    assert int(offer[0].last_outcome[0]) == E.OUTCOME_NAMES.index("mate")  # still seen as courting, not resting


def test_the_old_rule_is_kept_as_an_option():
    import dataclasses
    cfg, s = _world()
    old = dataclasses.replace(cfg, offer_rests=False)
    s = s._replace(energy=jnp.full(4, 0.5))
    offer = E.step(s, jnp.asarray([MATE, REST, REST, REST], jnp.int32), old)
    rest = E.step(s, jnp.asarray([REST, REST, REST, REST], jnp.int32), old)
    assert float(offer[0].energy[0]) < float(rest[0].energy[0])           # an offer costs energy like work
