# T-07  Find out what copying neighbours does to behaviour, and switch it off for stage 1

| | |
|---|---|
| Stage | G0 |
| Fixes | L-1, L-9 (part), E-4 |
| Depends on | T-01, T-02, T-04 |
| Changes `code_version` | yes (`lifesim/social.py`, `lifesim/ppo_multi.py`) |
| Size | medium |

## Why

When an agent copies a neighbour, its network is shown the neighbour's situation with the
neighbour's hidden needs multiplied by zero (`social.restrict_to_observer_view`, `body * keep`).
Zero on food, water, energy and health is how this network's input says "starving, dehydrated,
exhausted, dying". So each copied example teaches a response to extreme need that has nothing to do
with need. At initialisation this supplies 36.5% of the policy head's gradient while a neighbour is
visible in 8.2% of steps, and it has never been switched off in a training run.

The trained policy drinks 2.9x more when full than when thirsty. This is the first mechanism found
that predicts that particular symptom. It is a hypothesis until this ticket runs.

## Outcome

A measured answer, and a stage 1 default with no copying.

## Steps

1. **Add the corrected input as an option, without changing the default.** In `lifesim/social.py`
   give `restrict_to_observer_view` a parameter `hidden: str = "zero"`:
   - `"zero"`: today's behaviour, bit for bit;
   - `"own"`: the hidden part of the body block is replaced by the *watcher's own* values at that
     tick, so the copied example is conditioned on a state the watcher is really in;
   - `"mean"`: replaced by a fixed neutral value per feature (0.7 for food, water, energy and
     health; 0 for the rest) — a stand-in for "not known".
   The function needs the watcher's own observation for `"own"`: add an argument `obs_self` and pass
   `traj.obs` from `ppo_multi.learn_core`.
2. `MAConfig.imitation_hidden: str = "zero"`, threaded to the call in `learn_core`;
   `--imitation-hidden {zero,own,mean}` in `train_phase2.py`.
3. **Run the comparison on `stage1`**, 3 seeds each, 2e6 slot-steps, 4 worlds, `--probe-every 5`,
   everything else at today's defaults so that only this varies:

   | condition | flags |
   |---|---|
   | `imit_default` | (none) |
   | `imit_off` | `--imitation 0` |
   | `imit_own` | `--imitation-hidden own` |
   | `imit_mean` | `--imitation-hidden mean` |

   Add them as kind `g0_imitation` in `experiment.py` (`items()` returns the four names x seeds
   0, 1, 2).
4. Tabulate with `ablation_table.py --baseline imit_default --metrics probe.thirst_dP
   probe.hunger_dP probe.cold_dP entropy value.explained_variance watched_fraction imitation_loss
   mean_age_at_death`.
5. Record the table in `MEASUREMENT.md` §0 under "What copying neighbours does", whichever way it
   comes out.
6. Set `stage1`'s preset to `imitation=0.0` regardless of the result. Stage 1 asks whether one
   agent can learn from its own life; copying is a stage 3 factor (T-20).

## Tests  (`tests/test_imitation_hidden.py`, new)

- `hidden="zero"` returns exactly what the function returns today (compare against a stored array).
- `hidden="own"`: the need features of the result equal the watcher's; the window is still masked
  by the watcher's sight; time and weather are still the demonstrator's (they are the same for
  both, so assert equality).
- `hidden="mean"`: need features equal 0.7; no feature is NaN.
- With `--imitation 0` the trainer's `imitation_loss` is 0.0 and `watched_fraction` is still logged.
- `tests/test_social.py` and `tests/test_sharing.py` still pass.

## Done when

- The four-condition table is in `MEASUREMENT.md`.
- The prediction is checked and written down either way: **if the hypothesis is right,
  `probe.thirst_dP` and `probe.hunger_dP` are higher under `imit_off` than under `imit_default`,
  with the paired interval excluding zero.** If they are not, L-1 stays a defect in the code but is
  struck as a cause of the over-drinking, and the review is corrected.

## If it goes wrong

2e6 steps may be too few for any condition to move the probe. Then the result is "no difference
detectable at this budget", which is not the same as "no difference". Rerun the two extreme
conditions at 1e7 before concluding.
