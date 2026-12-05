# T-07  Find out what copying neighbours and the pull toward old habits do to behaviour

| | |
|---|---|
| Stage | G0 |
| Fixes | L-1, L-9 (part), E-4, E-6 |
| Depends on | T-01, T-02, T-04 |
| Changes `code_version` | yes (`lifesim/social.py`, `lifesim/ppo_multi.py`) |
| Size | medium |

> **Part of this ticket runs first as an arm of the merged screen**, [`../G0_SCREEN.md`](../G0_SCREEN.md)
> (`experiment.py g0`): whatever the existing flags can express, against one shared baseline. The
> comparison written below, with its own baseline and order, is superseded for those arms. The
> steps that need new code are the second screen.

## Why

When an agent copies a neighbour, its network is shown the neighbour's situation with the
neighbour's hidden needs multiplied by zero (`social.restrict_to_observer_view`, `body * keep`).
Zero on food, water, energy and health is how this network's input says "starving, dehydrated,
exhausted, dying". So each copied example teaches a response to extreme need that has nothing to do
with need. At initialisation this supplies 36.5% of the policy head's gradient while a neighbour is
visible in 8.2% of steps, and it has never been switched off in a training run.

One trained policy drinks 2.9x more when full than when thirsty, and this mechanism would predict
that. It is a hypothesis until this ticket runs.

**The evidence moved on 2026-11-28 (review §2.9a).** Four trained policies have a decision check.
Thirsty-minus-full drinking is −0.152, −0.004, +0.003 and +0.107, against +0.022 for an untrained
network. All four had copying on. So copying is not enough to invert drinking, and the failure to
explain is "no reliable dependence on need". The +0.107 is the run with the retention loss off
(`--retention-coef 0`): the only ablation on record with a result in the right direction. It is one
training seed, and one of its three evaluation rollouts carries most of it. That is weak, and it is
still stronger than anything on record for copying. So this ticket crosses the two.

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
   | `noret` | `--retention-coef 0` |
   | `imit_off_noret` | `--imitation 0 --retention-coef 0` |

   The first, second, fifth and sixth form a two-by-two: copying on or off, retention on or off.
   Sleep learning stays as the preset has it for all six, because the retention loss only exists
   under it; say which setting that is in the table's caption.
   Add them as kind `g0_imitation` in `experiment.py` (`items()` returns the six names x seeds
   0, 1, 2).
4. Tabulate with `ablation_table.py --baseline imit_default --metrics probe.thirst_dP
   probe.hunger_dP probe.cold_dP probe.entropy value.unshaped_ev watched_fraction_live
   imitation_loss sleep_memory.retention_kl survival_score_per_world_day`. Not `entropy`,
   `watched_fraction` or `mean_age_at_death`: the first two count absent brains as zero and the
   third counts only the dead (review §2.9b, c; E-7).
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

- The six-condition table is in `MEASUREMENT.md`.
- Two predictions are checked and written down either way.
  - **Copying:** if it is a cause, `probe.thirst_dP` and `probe.hunger_dP` are higher under
    `imit_off` than under `imit_default`, with the paired interval excluding zero. If not, L-1
    stays a defect in the code and is struck as a cause.
  - **Retention:** if the November result was real, they are higher under `noret` than under
    `imit_default`, and under `imit_off_noret` than under `imit_off`. If not, the +0.107 was one
    rollout's luck and is recorded as that.
- Three seeds make this a screen (`DESIGN.md` D-10). Whichever factor moves the probe gets two more
  seeds before it changes a default. Stage 1 runs without copying either way (step 6).

## If it goes wrong

2e6 steps may be too few for any condition to move the probe. Then the result is "no difference
detectable at this budget", which is not the same as "no difference". Rerun the two extreme
conditions at 1e7 before concluding.
