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

0. **Order of preference, set by the literature check (review §2.9g).** Build step 3 first. Two
   published results found that agents learn from others when given a loss that predicts them and a
   reason to care, and that agents trained by imitation transfer poorly (Ndousse et al. 2021;
   Cultural General Intelligence Team 2023; relayed from the research report, not re-read). Steps 1
   and 2 are the comparison arm, kept only if T-07 found a cloning input that does no harm.
1. Take the `--imitation-hidden` setting that T-07 found least harmful to the need-dependence probe
   (`own` or `mean`). If neither was better than `off`, do not use policy cloning at all and go to
   step 3.
2. Rerun `scripts/validate_system.py`'s "Watching transmits behavior" check with that setting: an
   observer that only watches must still pick up a demonstrated action. Add the reverse check: the
   observer's *own* drink-when-thirsty rate must not fall after watching a neighbour who drinks when
   full.
3. Alternative, if cloning cannot be made safe: an auxiliary head that predicts a visible
   neighbour's next act from the watcher's own observation, with weight `social_learning`. It trains
   the trunk to attend to others and leaves it to the policy to use what it sees. Set the loss to
   zero when no one is in view, and do not predict or clone message tokens. The `social_learning`
   gene then sets how much of the brain is spent on modelling others, and survival reward decides
   whether that is used.
4. The control stays what `culture` already defines: `solitary` (`--imitation 0`) against `social`,
   same map, same founders, different histories, 5 replicates each.

## Tests

- Both validation checks in step 2 pass.
- `tests/test_social.py` passes.

## Done when

`DESIGN.md` D-4 names the mechanism used in stage 3 and why.
