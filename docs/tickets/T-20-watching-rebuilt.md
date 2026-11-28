# T-20  Learning by watching, rebuilt so that hidden means hidden

| | |
|---|---|
| Stage | G3 preparation |
| Fixes | L-1 (properly) |
| Depends on | T-07 (its table decides the starting point), T-18 passed |
| Changes `code_version` | yes |
| Size | medium |

## Why

Stage 3 asks whether knowledge passes between agents by being watched. That needs a copying
mechanism that does not teach nonsense about need. T-07 measured two repairs; this ticket turns the
better one into the stage 3 design, with its control.

## Steps

1. Take the `--imitation-hidden` setting that T-07 found least harmful to the need-dependence probe
   (`own` or `mean`). If neither was better than `off`, do not use policy cloning at all and go to
   step 3.
2. Rerun `scripts/validate_system.py`'s "Watching transmits behavior" check with that setting: an
   observer that only watches must still pick up a demonstrated action. Add the reverse check: the
   observer's *own* drink-when-thirsty rate must not fall after watching a neighbour who drinks when
   full.
3. Alternative, if cloning cannot be made safe: an auxiliary head that predicts a visible
   neighbour's next act from the watcher's own observation, with weight `social_learning`. It trains
   the trunk to attend to others and leaves it to the policy to use what it sees. (Whether the
   literature supports this over cloning is in the research report; read it before choosing.)
4. The control stays what `culture` already defines: `solitary` (`--imitation 0`) against `social`,
   same map, same founders, different histories, 5 replicates each.

## Tests

- Both validation checks in step 2 pass.
- `tests/test_social.py` passes.

## Done when

`DESIGN.md` D-4 names the mechanism used in stage 3 and why.
