# T-16  Generations happen only where an individual is one individual

| | |
|---|---|
| Stage | G2 preparation |
| Fixes | L-7, L-8, review L-13 |
| Depends on | T-13 passed |
| Changes `code_version` | yes (`scripts/continuous_world.py`, `lifesim/ppo_multi.py` docs) |
| Size | medium |

## Why

In training, a slot is one individual living B parallel lives — until the first birth. After that
slot 9 holds one couple's child in world 1 and another couple's in world 2, sharing one brain, and
the learner goes on using the founder's learning genes for both. A newborn's brain is whatever the
slot held. Only the continuous world treats a child as a new individual with an inherited brain,
and it already passes the living individual's genes to the learner.

## Outcome

Births are a continuous-world matter, stated in code. Research runs inherit the brain a parent was
born with.

## Steps

1. `scripts/train_phase2.py`: when `--reproduction` is on and `--agents > --founders`, print a
   three-line warning at start: children born in training take the slot's brain, not a parent's;
   slots hold different individuals in different worlds; use a continuous world for generations.
   `experiment.py` refuses kinds `g1`, `core` and `horizon` on such a config.
2. `scripts/continuous_world.py`: change the default of `--inherit` from `parent` to `innate` and
   make `--learn` the default when `--inherit innate` (it is required anyway). Keep `parent` as the
   named Lamarckian comparison.
3. Founders for a 16-person band from 8-brain runs: `scripts/merge_populations.py --runs A B --out
   M` concatenates two finished `stage1` runs' `params.msgpack` and `population.pkl` along the agent
   axis and writes a `history.json` whose `args` are A's with `agents`/`founders` doubled and a
   `merged_from` list. `load_population` then reads it like any run.
4. Record in each life's record (`LifeLog.start`) the `brain_source`: `founder`, or the parent's
   slot and whether innate or current. The G2 gate needs lineages.
5. `lifesim/ppo_multi.py` module docstring: replace "Dead agents stay dead until their world
   resets" with what is true now, and state the identity rule in two sentences.

## Tests

- `tests/test_merge_populations.py`: merging two 8-agent runs gives 16 agents; agent 9's parameters
  equal run B's agent 1's exactly; genotypes likewise.
- `tests/test_continuous_inherit.py` (extend the existing inheritance test): with `--inherit innate`
  a child's weights equal the parent's `innate` entry plus noise of the configured size, and differ
  from the parent's current weights after the parent has learned.
- The training warning appears for 64 slots / 8 founders and not for 8 / 8.

## Done when

The tests pass and a 20-day continuous world started from a merged 16-founder population runs to
the end with `--learn --inherit innate`.
