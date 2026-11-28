# T-04  Every training log says whether behaviour depends on need

| | |
|---|---|
| Stage | foundation (the instrument for G0) |
| Fixes | D-11 |
| Depends on | T-01 |
| Changes `code_version` | yes (`scripts/train_phase2.py`) |
| Size | medium |

## Why

The one result that defines the failure — the policy drinks more when full than when thirsty —
could only be seen by finishing a run and then running `decision_check.py`. A probe that answers
the same question in seconds, during training, is what makes one-change-at-a-time affordable.
`scripts/probe_trunk_health.py` already computes it; this ticket moves it into the trainer.

## Outcome

A `probe` block in every logged row of `history.json`.

## Steps

1. New module `scripts/_probe_set.py`:
   - `make_probe_set(env_cfg, pop, n=512, seed=123)`: roll one world with uniform-random actions,
     keep observations and action masks of living, awake agents, return the first `n`. Same seed →
     same set, on any machine.
   - `NEEDS = {"thirst": (1, (DRINK, SEEK_WATER)), "hunger": (0, (EAT, SEEK_FOOD)),
     "cold": (4, (SEEK_SHELTER,))}`, where the first number indexes `policy.DECODE_INDEX` and the
     tuple is the matching acts (`E.ACTION_NAMES.index(...)`).
   - `LOW_HIGH = {"thirst": (0.1, 0.9), "hunger": (0.1, 0.9), "cold": (-0.8, 0.0)}`.
2. In `train_phase2.py` after `init`: build the set once, save it as `<out>/probe_set.npz`, and on
   `--resume` load that file instead of rebuilding.
3. Build one jitted function `probe(params)` that, per brain (`jax.lax.map` over the agent axis —
   `vmap` here costs 2 GB on the CPU conv path, which is how the first version of the probe was
   killed), with reset memory, returns for each need:
   - `dP`: mean over the set of `P(matching acts | need low) − P(matching acts | need high)`;
   - `dV`: mean of `V(need satisfied) − V(need unmet)`;
   and for the set as given: `h_var` (mean variance of the memory state), `h_rank` (participation
   ratio), `v_sd`, and `entropy` (of the action distribution, over waking observations only — the
   log's existing `entropy` averages in sleeping agents with one or two actions allowed and reads
   near zero for that reason alone).
4. Add `--probe-every` (default 10, 0 = off). On those updates add to the row:
   ```json
   "probe": {"thirst_dP": .., "hunger_dP": .., "cold_dP": .., "thirst_dV": .., "hunger_dV": ..,
             "cold_dV": .., "h_var": .., "h_rank": .., "v_sd": .., "entropy": ..}
   ```
   each the mean over brains, plus `"thirst_dP_min"` (the worst brain).
5. `MEASUREMENT.md` §4: document the block. Positive `dP` means the agent is more likely to do the
   thing when it needs it. The untrained value is about 0.

## Tests  (`tests/test_probe_block.py`, new)

- `make_probe_set` is deterministic and returns only living agents' observations.
- A hand-built policy whose drink logit is `−10·water` gives `thirst_dP > 0.5`; one with `+10·water`
  gives `< −0.5`; a constant policy gives exactly 0.
- With `--probe-every 0` the row has no `probe` key (old and new runs stay comparable).
- The probe changes neither `params` nor the rollout: two runs with the same seed, one with the
  probe and one without, produce identical `entropy` and `survival_score_per_world_day` for three
  updates.

## Done when

The tests pass and a two-update `stage1` smoke run shows a `probe` block with `thirst_dP` within
0.01 of zero (an untrained network does not act on thirst).
