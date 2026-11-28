# T-21  G3: every social behaviour reported against its control

| | |
|---|---|
| Stage | G3 — answers RQ3 |
| Fixes | E-1 for the social measures |
| Depends on | T-18 passed, T-20 |
| Changes `code_version` | no |
| Size | large |

## Why

`hierarchy.py`, `culture.py`, `society.py` and `analysis.py` already compute the measures. What is
missing is the comparison that makes each one mean something: a number for dominance linearity is
not a finding until it is set beside what shuffled outcomes give.

## Steps

1. `scripts/_null.py`: permutation helpers that work on a continuous world's `trace.npz` and life
   records — `shuffle_positions(within_world)`, `shuffle_relatedness`, `permute_outcomes`.
2. For each row of `DESIGN.md` §4 add a `--null N` option to the script that computes it. With it
   the script reports the observed value, the null distribution's mean and 95% range from N
   permutations, and the share of permutations at or beyond the observed value.
3. Arms, 5 replicate worlds each, 3,000 days, from the G2 founders:

   | arm | flags |
   |---|---|
   | `social` | stage 3 defaults |
   | `solitary` | `--imitation 0` |
   | `silent` | `--channel none` |
   | `frozen_speech` | `--msg-frozen` |

4. `scripts/g3_report.py --root R` → `docs/RESULTS_G3.md`: one table per behaviour, rows = arms,
   columns = observed (IQM, interval over replicates), null range, verdict in words ("above its
   null in 5 of 5 worlds", "not distinguishable from its null").
5. Communication is reported with both tests from Lowe et al. (2019) that the code already
   supports: messages carry information about the world (`language_metrics`), and listeners change
   behaviour when the channel is scrambled (`--channel shuffled`).

## Tests

- Each null helper preserves marginals (same number of agents per tick, same multiset of
  relatedness values, same number of wins and losses).
- On a synthetic world with a planted linear hierarchy, linearity is above its null in 99% of
  permutations; on random outcomes it is not.

## Done when

`docs/RESULTS_G3.md` exists. There is no pass or fail: this table is the answer to RQ3, including
every row that says "not distinguishable".
