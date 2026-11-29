# T-11  Test the hazard head on the config it was designed for

| | |
|---|---|
| Stage | G0 |
| Fixes | L-11, review §4 item 1 |
| Depends on | T-09 |
| Changes `code_version` | no |
| Size | small |

> **Part of this ticket runs first as an arm of the merged screen**, [`../G0_SCREEN.md`](../G0_SCREEN.md)
> (`experiment.py g0`): whatever the existing flags can express, against one shared baseline. The
> comparison written below, with its own baseline and order, is superseded for those arms. The
> steps that need new code are the second screen.

## Why

The "dies within 48 ticks" head was built and tested on November 23 and has never run at scale. The
comparison handed over that day used the 1-minute preset, where neither arm could learn. This is
the comparison that should have been specified.

## Steps

1. Kind `g0_hazard`, `stage1`, 3 seeds, 2e6 slot-steps, defaults from T-07 to T-09:

   | condition | flags |
   |---|---|
   | `haz_off` | — |
   | `haz_0.5` | `--hazard-coef 0.5` |
   | `haz_0.1` | `--hazard-coef 0.1` |
   | `haz_2.0` | `--hazard-coef 2.0` |

   `--hazard-k 48` with `--steps 128`: the horizon is shorter than the window, so labels settle.
   (At `k` ≥ the window every hazard metric reads 0.0 and looks like a dead head.)
2. Tabulate `value.unshaped_ev`, `value.explained_variance`, `hazard.loss`, `hazard.acc` against
   `hazard.rate`, `probe.thirst_dU`, `probe.cold_dU`, `mean_age_at_death`.
3. Adopt the coefficient with the largest `value.death_auc_gain_far` (T-27) whose interval excludes zero
   (not logged explained variance, which rewards learning the shaping term: L-15);
   otherwise leave it off and record that.
4. If it is adopted: `export_playback.load_population` builds the network without the head and
   Flax then drops the head's weights silently when it loads a run (checked: no error, keys gone).
   Acting does not need the head, so playback and the decision check are unaffected — but a
   continuous world that goes on learning would do so without it. Thread `hazard=` from the run's
   `history.json` through `load_population` and the continuous world's `MAConfig`, and test that a
   loaded hazard run still has `haz_hidden` in its parameters.

## Done when

The table is in `MEASUREMENT.md` §5d under candidate C, replacing "has never run at scale".
