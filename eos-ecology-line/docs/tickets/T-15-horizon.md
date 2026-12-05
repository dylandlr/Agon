# T-15  Find out whether a longer horizon buys behaviour a week cannot see

| | |
|---|---|
| Stage | after G1 |
| Fixes | O-1 |
| Depends on | T-13 passed |
| Changes `code_version` | no (`--gamma` exists) |
| Size | small |

## Why

At a discount of 0.997 the objective sees 6.9 days. An event one 40-day year ahead weighs 0.3%.
Preparing for winter cannot be learned from reward at that horizon.

## Steps

1. Kind `horizon`, `stage1` at G1 defaults, 3 seeds, 1e8 slot-steps:

   | condition | `--gamma` | horizon |
   |---|---|---|
   | `g997` | 0.997 | 6.9 days |
   | `g9995` | 0.9995 | 41.7 days |

   `--gamma` already sets the shaping discount to the same value (`train_phase2.py`,
   `shaping_gamma=args.gamma`), which is what keeps the well-being shaping loop-proof. Assert it in
   a test so it cannot drift.
2. With the longer horizon the return range grows from 4.3 to 21 (`0.01/0.0005 + 1`). Run it with
   `--value-norm` on whether or not T-09 adopted it, and say so.
3. Compare cold deaths by season (`deaths_by_season`, `cold_deaths`), `winter_huddle_share`,
   seek-shelter rate in autumn against summer, and mean life.
4. Adopt 0.9995 only if winter deaths fall with the interval excluding zero and mean life does not.

## Tests

- `tests/test_shaping_gamma.py`: for `--gamma g` at 30-minute ticks, `env_cfg.shaping_gamma == g`
  and the learner's per-tick discount equals it.

## Done when

The comparison is in `MEASUREMENT.md` §3 under "GAE's reach", with the decision.
