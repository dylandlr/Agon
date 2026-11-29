# T-27  A check on the critic that the critic did not write

| | |
|---|---|
| Stage | G0 (before T-08, T-09, T-11 and the gate) |
| Fixes | L-15 (properly), L-17 |
| Depends on | T-04 |
| Changes `code_version` | yes (`lifesim/ppo_multi.py`, `scripts/train_phase2.py`) |
| Size | small |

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
