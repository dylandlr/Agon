# T-14  The course experiment: what sharing reward does to a group

| | |
|---|---|
| Stage | after G1 — answers RQC (CSCE 642) |
| Fixes | — |
| Depends on | T-13 passed |
| Changes `code_version` | no |
| Size | medium (compute) |

## Why

The `core` design already exists: reward sharing `alpha` in {0, 0.5, 1} x food {1.0, 0.4} x 3
seeds, 8 agents, one-year episodes. It has never been worth running, because the agents under it
could not survive. After G1 it is.

## Steps

1. Change `core` to inherit the learner defaults chosen at G0 (today it pins only agents, founders
   and episode length). The world stays as `core` defines it.
2. Raise seeds from 3 to 5 for the four corner conditions (alpha 0 and 1 at both food levels); keep
   3 for alpha 0.5. That is 26 runs.
3. Keep `--share-living` off, as `MEASUREMENT.md` §5b argues: the 1/N dilution is the effect the
   hypothesis is about.
4. Report with `ablation_table.py --kind core --baseline a0.0_f1.0`: lifespan, large-prey kills,
   deterrence, huddling, gifts, strikes on agents, hunting Gini — the seven measures the design
   names — each with an interval, plus `probe.*` so a change in cooperation can be told apart from a
   change in basic competence.
5. State the result as differences between alpha levels with intervals. No claim from a comparison
   whose interval includes zero.

## Done when

The table and a half-page reading of it are in `docs/RESULTS_core.md`.
