# T-10  Measure what sleep-weighting, the pull toward old habits and the entropy bonus each cost

| | |
|---|---|
| Stage | G0 |
| Fixes | L-9, L-16, D-7 |
| Depends on | T-07, T-08 |
| Changes `code_version` | yes (`lifesim/ppo_multi.py`, the one-sided floor) |
| Size | small |

> **Part of this ticket runs first as an arm of the merged screen**, [`../G0_SCREEN.md`](../G0_SCREEN.md)
> (`experiment.py g0`): whatever the existing flags can express, against one shared baseline. The
> comparison written below, with its own baseline and order, is superseded for those arms. The
> steps that need new code are the second screen.

## Why

Three things act on how much and how freely an agent learns, and none has been read:

- **Sleep weighting** decides what share of each step counts. In the gradient probe only 29% of
  experience counted at initialisation.
- **Retention** pulls each policy toward what it did at 256 stored moments (`--retention-coef 0.1`).
- **Entropy**: the bonus is 0.005 and the floor is off. The October audit read a collapse to 0.07
  nats; `experiment.py` now records that as a logging error. The corrected figure still averages in
  sleeping agents (review L-9), so whether policies stop exploring is not known.

**The entropy floor is two-sided, and that has to be fixed first (L-16).** With a target set, the
coefficient is `ent_coef × exp(clip(10 × (target − entropy), −4, 4))`. Above the target it shrinks,
to 1.8% of its setting at 0.4 nats over. A floor at 1.5 therefore removes almost all of the bonus
whenever entropy is above 1.9, which on living agents it usually is (1.3 to 2.9 measured). The
`*_floor` arms below would have tested "no entropy bonus", not "a floor".

**Retention moved to T-07** (review §2.9a), where it is crossed with copying. It stays here only
under the sleep-on arm, so its interaction with sleep weighting is read once.

**One thing the literature check raised that the code rules out:** deaths are not muted by sleep
weighting. `consolidation_weights` gives a life that ends in the window full weight.

`validate` already defines four of these, and some may have run in November. T-03 reads them; this ticket runs the same
question on `stage1` where each brain has enough data for the answer to mean something.

## Steps

0. **Make the floor a floor.** `MAConfig.entropy_floor_only: bool = False`; when true the lower
   clip is 0 instead of −4, so the coefficient is never below `ent_coef`. Flag
   `--entropy-floor-only`. Default false so existing runs reproduce. Test
   (`tests/test_entropy_floor.py`): at entropy = target + 1 the coefficient equals `ent_coef` with
   the flag and `ent_coef·e⁻⁴` without; at entropy = target − 0.2 both give `ent_coef·e²`.
1. Kind `g0_learning` in `experiment.py`, `stage1`, 3 seeds, 2e6 slot-steps, `--probe-every 5`,
   defaults from T-07 and T-08:

   | condition | flags |
   |---|---|
   | `plain` | `--no-sleep-learning` |
   | `sleep` | (sleep learning on, retention 0.1) |
   | `sleep_no_retention` | `--retention-coef 0` |
   | `plain_floor` | `--no-sleep-learning --entropy-target 1.5 --entropy-floor-only` |
   | `sleep_floor` | `--entropy-target 1.5 --entropy-floor-only` |

2. Tabulate `probe.entropy` (waking observations), `entropy_live` and `entropy` (the log's two,
   for comparison), `entropy_coef_live`, `learned_share`, `sleep_memory.retention_kl`,
   `probe.thirst_dP`, `value.unshaped_ev`, `survival_score_per_world_day`.
3. Decide the stage 1 baseline by this rule: `plain` unless `sleep` matches it on
   `survival_score_per_world_day` (interval of the difference includes zero or favours `sleep`).
   Adopt the entropy floor if `probe.entropy` in the unfloored arm falls below 1.0 nat before the run
   ends.
4. Write the result into `DESIGN.md` D-7 — including, if sleep learning costs survival, by how
   much. That number is what `DESIGN.md` §7 (sleep learning) rests on.

## Done when

The table and the three one-line verdicts are in `MEASUREMENT.md`, and `stage1`'s preset carries the
chosen flags.
