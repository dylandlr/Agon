# T-12  Gate G0: the learner makes behaviour depend on need

| | |
|---|---|
| Stage | G0 (gate) |
| Fixes | — |
| Depends on | T-04, T-07 to T-11 |
| Changes `code_version` | no |
| Size | small |

## Why

G0 is the cheapest possible evidence that learning works: hours, on your own GPU. Nothing larger
should run until it passes.

## Steps

1. `scripts/gate.py g0 --root R` reads `R/g0/<design>_s<seed>/history.json` and
   `R/g0/untrained_s<seed>/history.json` and writes `R/gate_G0.json` and prints a table.
   Criteria, each computed with `_stats.py` over seeds:

   | criterion | passes when |
   |---|---|
   | acts on thirst | last-fifth `probe.thirst_dP` minus the untrained network's, interval above 0 |
   | acts on hunger | same for `probe.hunger_dP` |
   | critic is informative about survival | last-fifth `value.death_auc_gain`, interval above 0 (T-27). Not explained variance in either form: a critic that learned only the shaping term passes one, and an untrained critic passes the other (L-15, L-17) |
   | still exploring | last-fifth `probe.entropy` above 1.0 nat in every seed (not the log's `entropy`, which counts every absent brain as zero) |

   The untrained reference is the same config run with `--lr 0` for 10 updates (a new kind item
   `untrained`): the probe on a network that never learns.
2. Kind `g0` in `experiment.py`: `stage1` with every default chosen in T-07 to T-11, 5 seeds
   (three screen a single change; a gate needs five, `DESIGN.md` D-10),
   2e6 slot-steps, 4 worlds, plus the `untrained` item.
3. The script exits non-zero when any criterion fails and prints which, with the numbers.
4. `experiment.py g1` refuses to start unless `gate_G0.json` exists in the root with
   `"passed": true` (`--skip-gate` overrides, as for the existing gate).

## Tests  (`tests/test_gate.py`, new)

- Synthetic histories that satisfy all four criteria → `passed: true`.
- One seed with `probe.entropy` 0.3 → `passed: false`, criterion named.
- Trained probe equal to untrained → fails "acts on thirst".
- A missing seed is an error, not a pass.

## Done when

`gate_G0.json` says `passed: true` on your machine, or says which criterion failed. A failure here
is a result: `DESIGN.md` §8 says how to read each kind of failure.
