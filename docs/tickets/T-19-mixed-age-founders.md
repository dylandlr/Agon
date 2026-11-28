# T-19  (only if G2 fails on infants)  Let the inherited brain have been a child

| | |
|---|---|
| Stage | G2 remedy — contingent |
| Fixes | the "known gap" in D-3 |
| Depends on | T-18 failed on infant deaths |
| Changes `code_version` | yes (`lifesim/env.py`, `lifesim/presets.py`) |
| Size | medium |

## Why

Founders start aged 18–35. The brain a child inherits has never seen the world from an infant's
body: unable to walk, carried, nursed. If newborns die for that reason, the brain's "deep past" has
to include childhood.

## Steps

1. `EnvConfig.founder_children: int = 0`. In `E.reset`, when > 0, the last `founder_children` slots
   start as children: ages drawn uniformly from 0 to 12 biological years, each assigned a `mother`
   among the adult women (round-robin), placed on her cell, `relatedness` 0.5 to her.
2. Preset `stage1c`: 8 slots, 5 adults and 3 children. Train 5 seeds as G1.
3. Repeat T-18 from these populations.

## Tests

- After reset, each child stands on its mother's cell, `mother[child]` is an adult woman, and
  infants under one year cannot move (existing infant rule).
- With `founder_children=0` reset is identical to today's.

## Done when

G2 is rerun and its "children grow up" row is compared with the first attempt.
