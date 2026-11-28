# T-10  Measure what sleep-weighting, the pull toward old habits and the entropy bonus each cost

| | |
|---|---|
| Stage | G0 |
| Fixes | L-9, D-7 |
| Depends on | T-07, T-08 |
| Changes `code_version` | no (flags exist) |
| Size | small |

## Why

Three things act on how much and how freely an agent learns, and none has been read:

- **Sleep weighting** decides what share of each step counts. In the gradient probe only 29% of
  experience counted at initialisation.
- **Retention** pulls each policy toward what it did at 256 stored moments (`--retention-coef 0.1`).
- **Entropy**: the bonus is 0.005 and the floor is off. The October audit read a collapse to 0.07
  nats; `experiment.py` now records that as a logging error. The corrected figure still averages in
  sleeping agents (review L-9), so whether policies stop exploring is not known.

`validate` already defines four of these, and some may have run in November. T-03 reads them; this ticket runs the same
question on `stage1` where each brain has enough data for the answer to mean something.

## Steps

1. Kind `g0_learning` in `experiment.py`, `stage1`, 3 seeds, 2e6 slot-steps, `--probe-every 5`,
   defaults from T-07 and T-08:

   | condition | flags |
   |---|---|
   | `plain` | `--no-sleep-learning` |
   | `sleep` | (sleep learning on, retention 0.1) |
   | `sleep_no_retention` | `--retention-coef 0` |
   | `plain_floor` | `--no-sleep-learning --entropy-target 1.5` |
   | `sleep_floor` | `--entropy-target 1.5` |

2. Tabulate `probe.entropy` (waking observations), `entropy` (the log's, for comparison), `learned_share`, `sleep_memory.retention_kl`, `probe.thirst_dP`,
   `value.explained_variance`, `mean_age_at_death`, `survival_score_per_world_day`.
3. Decide the stage 1 baseline by this rule: `plain` unless `sleep` matches it on
   `survival_score_per_world_day` (interval of the difference includes zero or favours `sleep`).
   Adopt the entropy floor if `probe.entropy` in the unfloored arm falls below 1.0 nat before the run
   ends.
4. Write the result into `DESIGN.md` D-7 — including, if sleep learning costs survival, by how
   much. That number is what decision 7.3 needs.

## Done when

The table and the three one-line verdicts are in `MEASUREMENT.md`, and `stage1`'s preset carries the
chosen flags.
