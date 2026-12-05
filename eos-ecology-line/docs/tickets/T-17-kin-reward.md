# T-17  Decide what an agent may feel about relatives it cannot see

| | |
|---|---|
| Stage | G2 preparation — needs your decision (`DESIGN.md` §7, still open) |
| Fixes | O-2 |
| Depends on | — |
| Changes `code_version` | yes (`lifesim/env.py`, `lifesim/config.py`) |
| Size | small |

## Why

`env.py` adds to every agent's reward, each tick, `relatedness x (alive reward − death penalty)` for
every relative, "seen or not". It is the only part of the reward the agent cannot perceive. The
rest of the design is explicit that others are felt only through what one perceives. One living
child is worth half of one's own survival stream, and a child's death anywhere on the map costs
0.5 with nothing in the observation to explain it — noise in every value target once births start.

It is zero in stage 1 (no relatives). It has to be settled before G2.

## Steps

1. `EnvConfig.kin_reward: str = "omniscient"` with three settings:
   - `omniscient`: today's behaviour, bit for bit;
   - `perceived`: the same term, computed from `new_impression` (how each relative looked when last
     seen) in place of true survival — a relative's death is felt on seeing the body, like every
     other feeling about others;
   - `none`: the term is zero; kin care rests on the `kin_care` gene in `_survival_reward`.
2. Flag `--kin-reward`.
3. If you choose to measure before deciding: three continuous worlds per setting from the same
   merged founders (T-16), 1,200 days, comparing nursing and provisioning by relatedness, orphan
   survival, births, and `value.explained_variance` during learning.

## Tests  (`tests/test_kin_reward.py`, new)

- `omniscient` reproduces a stored reward trace exactly.
- `perceived`: a relative dying out of sight changes no reward that tick; the cost arrives on the
  tick the body is seen.
- `none`: reward equals `_survival_reward`'s output.

## Done when

The setting for research runs is chosen and written into `DESIGN.md` D-9.
