# T-27  A check on the critic that the critic did not write

| | |
|---|---|
| Stage | G0 (before T-08, T-09, T-11 and the gate) |
| Fixes | L-15 (properly), L-17 |
| Depends on | T-04 |
| Changes `code_version` | yes (`lifesim/ppo_multi.py`, `scripts/train_phase2.py`) |
| Size | small |
| Status | **done 2026-11-28** (see "What was built differently") |

## Why

Every number this project has used to judge the critic is circular.

The critic's training target is its own output plus a short advantage (GAE at λ = 0.95 reaches
about 13 ticks). So explained variance is `1 − var(advantage) / var(critic's output + advantage)`.
It goes up whenever the critic's output varies a lot compared with its one-step errors, whatever
that output means.

I tried to repair this on 2026-11-28 by adding felt well-being back to both sides
(`value.unshaped_ev`, first named `survival_ev`) and wrote that the critic should be judged on it.
The first stage 1 smoke run showed that was wrong:

| critic | `explained_variance` | `unshaped_ev` |
|---|---|---|
| untrained, near constant (measured, stage 1, update 1) | −0.12 | **0.91** |
| has learned `−W` and nothing else (unit test) | 0.98 | 0.00 |
| knows survival (toy) | 0.99 | 0.98 |
| any high-variance output (toy) | 0.98 | 0.99 |

An untrained critic passes "unshaped_ev above 0". Gate G0 would have passed at initialisation.
The pair is still worth logging, because it tells "untrained" from "learned the shaping term
only". But neither number, nor both together, says the critic knows anything about survival.

That needs a label the critic did not produce. One already exists: whether the agent dies within
the next `k` ticks, settled inside the rollout window (`ppo_multi.hazard_labels`, built and tested
for the hazard head).

## Outcome

`value.death_auc_gain` in every logged row: how much better the critic's view of a state ranks
who is about to die than felt well-being does alone.

## Steps

1. `ppo_multi.death_rank(value, phi, label, valid) -> (auc_u, auc_w, n_die, n_live)`, module level:
   - `label`: 1 where the agent dies within `k` ticks, from `hazard_labels`; `valid`: lived steps
     whose label is settled inside the window;
   - `u = value + phi`: the critic's estimate with the shaping term removed;
   - `auc_u`: the chance that a randomly chosen survivor step has higher `u` than a randomly chosen
     about-to-die step (Mann-Whitney, ties counted half, by rank so it needs one sort);
   - `auc_w`: the same for `phi` alone. Felt well-being is itself a predictor of survival, and the
     critic only earns credit for what it adds.
2. In `learn_core`, call it with `k = cfg.hazard_k` whether or not the hazard head is on (the
   labels need no head). Log in the row's `value` block: `death_auc`, `death_auc_wellbeing`,
   `death_auc_gain = auc_u − auc_w`, and `deaths_labelled = n_die`. When `n_die` or `n_live` is 0
   the three AUC fields are `null`, never 0.5 and never 0.
3. `ablation_table.py`: `window()` already skips `null`. Add the three fields to the default
   metrics and report `deaths_labelled` summed over the window, so a gain resting on a handful of
   deaths is visible.
4. Replace the critic criterion in `gate.py g0` (T-12) and the adoption rules in T-08, T-09 and
   T-11 with: last-fifth `value.death_auc_gain`, interval above 0.

## What was built differently

1. **Field names:** `value.death_auc`, `value.death_auc_wellbeing`, `value.death_auc_gain` and
   `value.dying_steps` (not `deaths_labelled`: it counts steps within `k` ticks of a death, about
   48 per death, and calling that a count of deaths would overstate the evidence by that factor).
2. **Which steps count.** A step counts only if the window shows the `k` ticks after it, with no
   clock cut-off among them. The run-up to a death in the last `k − 1` ticks is left out even
   though the death settles it, because the survivors on those same ticks are not settled, and
   taking one group without the other would stack the comparison. Steps carried over from the
   previous window count only if they were unsettled then, so no step is counted twice.
3. **`hazard_labels` is used as it is**, with no change to the hazard head. A clock cut-off is
   handled by a second call on the cut-off flags.
4. **`ablation_table.py`'s default metrics now lead with** the probe and `value.death_auc_gain`,
   and no longer include `entropy`, `watched_fraction` or `mean_age_at_death`. The table reports
   the mean of `dying_steps` per row, not a sum over the window.
5. **Two horizons, and the gate uses the longer one.** The first untrained run showed felt
   well-being alone ranking who dies within a day at 0.91 to 0.997, which leaves the critic
   nothing to add at `k = 48`. `scripts/probe_wellbeing_horizon.py` then measured how that falls
   off (stage 1, random legal actions, 2 worlds, 16 deaths, so read it to one digit):

   | dies within | well-being's own ranking (AUC) |
   |---|---|
   | 3 to 6 hours | 0.93 |
   | 1 day (`k = 48`) | 0.91 |
   | 2 days (`k = 96`) | 0.79 |
   | 4 days (`k = 192`) | 0.69 |

   Seeing a death coming before the body shows it is what a critic is for. So the same check is
   logged at twice the horizon (`death_auc_far`, `death_auc_wellbeing_far`, `death_auc_gain_far`,
   `dying_steps_far`), and **the gate and the adoption rules read `death_auc_gain_far`.** The
   one-day figure stays as a reference. Four days does not fit a 128-tick window.
6. **What the first run says, and the limit it shows.** Stage 1, 2 worlds, learning rate 0 (so the
   critic stays untrained), 8 updates, 24 deaths, CPU:

   | | one day ahead | two days ahead |
   |---|---|---|
   | untrained critic's gain, mean over 7 rows | −0.009 | −0.009 |
   | range across rows | −0.042 to +0.017 | −0.028 to +0.013 |
   | well-being's own ranking, mean | 0.964 | 0.931 |
   | range across rows | 0.918 to 0.997 | 0.789 to 0.999 |

   - **The check does what it was built for:** an untrained critic gains nothing, at both
     horizons.
   - **Its ceiling is low.** Inside training windows well-being alone ranked the dying at 0.93 on
     average even two days ahead (the standalone probe said 0.79; they disagree, on 24 and 16
     deaths). A perfect critic could gain a few hundredths at most, and one row at this scale moves
     by about ±0.03. So the figure can show a critic that has learned only the shaping term
     (clearly negative) and can screen changes over many rows and seeds. Whether it can show a good
     critic is not established.
   - **Consequence:** in gate G0 it is reported with its interval and is **not a pass condition**
     (T-12). In this world a death a day or two away is mostly written on the body already. What a
     critic can add is foresight over many days, which a 128-tick window cannot settle. The check
     that can is on evaluation rollouts with whole lifetimes; T-12 carries that step.
7. The pooled-across-updates version (see "If it goes wrong") is not built. Whether it is needed
   depends on how noisy the per-row figure is at G0 scale; the smoke run below is the first look.

## Tests  (`tests/test_death_rank.py`, new)

- A constant critic: `auc_u == auc_w` exactly, gain 0. (An untrained network must not pass.)
- `value = −phi`: `u` is constant, `auc_u == 0.5`, gain equals `0.5 − auc_w`, negative when
  well-being predicts death at all. (A critic that only learned the shaping term must fail.)
- `value = −label·c − phi`: `auc_u == 1.0`.
- A critic that adds an independent signal of death to `phi` scores a gain above 0.
- No deaths among valid steps: the three AUCs are NaN in the metrics and `null` in the row.
- Ties: `u` with two distinct values and a known contingency table gives the hand-computed AUC.
- Invalid steps do not move any of the four outputs.

## Done when

The tests pass, a stage 1 smoke run logs the four fields, and the untrained network's
`death_auc_gain` over its first updates is within noise of 0 (state the number and the count of
labelled deaths).

## If it goes wrong

- Too few deaths per window for a stable number at G0 scale (4 worlds x 8 agents x 128 ticks;
  the smoke runs saw about 2 deaths per 1,000 agent-steps, so about 8 per update). Then pool: keep
  running sums of the rank statistic across updates in the trainer and report the pooled AUC per
  logged row, with its death count.
- The gain is positive for an untrained network. Then the label leaks through `phi` and the test
  for the constant critic is wrong; fix that before reading any run.
