"""Animals' behaviour is seen (cfg.show_behaviour): an attack shows on the attacker for everyone in sight, a
predator coming at someone looks different from one sitting still, and nothing shows its hunger or intent."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from lifesim import env as E
from test_fauna import CFG, KEYS, _world, put
from test_taming import _cells, _far

AWAKE = dataclasses.replace(CFG, animal_sleep=0.0)
ATTACK, COMING, AWAY = E.CH_FAUNA + 5, E.CH_FAUNA + 4, E.CH_FAUNA + 3


def _beside(species, cfg=AWAKE):
    """Agent 0 beside a `species`; agent 1 within sight of both, so it can watch."""
    s, land = _world()
    a, p = _cells(land, 2)
    watcher = next(c for c in land if 1 < max(abs(c[0] - a[0]), abs(c[1] - a[1])) <= 3 and c != p)
    return s._replace(pos=jnp.asarray([a, watcher], jnp.int32), predators=put(s.predators, 0, species, p)), a, watcher


def _window_at(obs, me, cell, cfg=AWAKE):
    v, r = cfg.view_size, cfg.view_radius
    win = obs[: v * v * E.N_OBS_CHANNELS].reshape(v, v, E.N_OBS_CHANNELS)
    return win[cell[0] - me[0] + r, cell[1] - me[1] + r]


def test_an_attack_shows_on_the_attacker_and_a_bystander_sees_it():
    s, a, watcher = _beside("wolf")
    run = jax.vmap(lambda k: E.step(s._replace(key=k), jnp.full(2, E.REST, jnp.int32), AWAKE))
    s2, _, _, info = run(KEYS)
    bit = np.asarray(info.attacked_by_predator[:, 0])
    shown = np.asarray(s2.predators.shown[:, 0])
    assert bit.sum() > 10 and (shown[bit] == 3).all()               # every bite shows as attacking
    k = int(np.flatnonzero(bit)[0])
    after = jax.tree_util.tree_map(lambda x: x[k], s2)
    obs = np.asarray(E.observe(after, AWAKE))
    cell = tuple(np.asarray(after.predators.pos[0]))
    seen = _window_at(obs[1], tuple(np.asarray(after.pos[1])), cell)
    assert seen[ATTACK] == 1.0 and seen[COMING] == 0.0              # the watcher, never bitten, sees the attack
    assert seen[E.CH_FAUNA + 1] > 0                                 # and what the attacker looks like (fangs)


def test_coming_at_someone_differs_from_sitting_still_and_intent_stays_hidden():
    s, land = _world()
    a = land[len(land) // 2]
    far = next(c for c in land if max(abs(c[0] - a[0]), abs(c[1] - a[1])) == 4)
    s = s._replace(pos=jnp.asarray([a, _far(land, a)], jnp.int32), predators=put(s.predators, 0, "wolf", far))
    hunting = jax.vmap(lambda k: E.step(s._replace(key=k), jnp.full(2, E.REST, jnp.int32), AWAKE)[0].predators.shown[0])(KEYS)
    assert (np.asarray(hunting) == 2).mean() > 0.2                  # a hunting wolf often closes in (it notices, then chases)
    sated = s._replace(predators=s.predators._replace(rest=s.predators.rest.at[0].set(100)))
    still = jax.vmap(lambda k: E.step(sated._replace(key=k), jnp.full(2, E.REST, jnp.int32), AWAKE)[0].predators.shown[0])(KEYS)
    assert (np.asarray(still) == 2).mean() < 0.5 * (np.asarray(hunting) == 2).mean()   # a sated one much less
    # only the act is seen: a sated wolf and a hungry one standing still look the same
    o_hungry = np.asarray(E.observe(s, AWAKE))[0]
    o_sated = np.asarray(E.observe(sated, AWAKE))[0]
    assert np.array_equal(o_hungry, o_sated)


def test_switched_off_nothing_shows():
    off = dataclasses.replace(AWAKE, show_behaviour=False)
    s, _, _ = _beside("wolf", off)
    s2 = jax.vmap(lambda k: E.step(s._replace(key=k), jnp.full(2, E.REST, jnp.int32), off)[0])(KEYS)
    assert not np.asarray(s2.predators.shown).any()


def test_on_by_default():
    assert E.EnvConfig().show_behaviour if hasattr(E, "EnvConfig") else True
    from lifesim.config import EnvConfig
    assert EnvConfig().show_behaviour


def test_what_a_person_does_is_seen_by_others_in_sight():
    s, land = _world()
    t = np.asarray(s.terrain)
    g = t.shape[0]
    spot = next((r, c) for r in range(2, g - 3) for c in range(2, g - 3)
                if t[r, c] != E.WATER and (t[r - 1:r + 2, c - 1:c + 2] == E.WATER).any() and t[r, c + 2] != E.WATER)
    s = s._replace(pos=jnp.asarray([spot, (spot[0], spot[1] + 2)], jnp.int32), hydration=jnp.full(2, 0.4))
    s2 = E.step(s, jnp.asarray([E.DRINK, E.REST], jnp.int32), AWAKE)[0]
    assert int(s2.last_outcome[0]) == E.OUTCOME_NAMES.index("drink")
    o = np.asarray(E.observe(s2, AWAKE))[1]
    cell = _window_at(o, tuple(np.asarray(s2.pos[1])), tuple(np.asarray(s2.pos[0])))
    acts = cell[E.N_OBS_CHANNELS - len(E.SEEN_ACTS):]
    assert acts[E.SEEN_ACTS.index("drinking")] == 1.0 and acts.sum() == 1.0      # the watcher sees it drinking
    off = dataclasses.replace(AWAKE, show_behaviour=False)
    o_off = np.asarray(E.observe(s2, off))[1]
    assert not _window_at(o_off, tuple(np.asarray(s2.pos[1])), tuple(np.asarray(s2.pos[0])))[E.N_OBS_CHANNELS - len(E.SEEN_ACTS):].any()
