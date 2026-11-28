# T-09  Give the critic the standard equipment, one piece at a time

| | |
|---|---|
| Stage | G0 |
| Fixes | L-5, L-6 |
| Depends on | T-07, T-08 (so they are not confounded with it) |
| Changes `code_version` | yes (`lifesim/policy.py`, `lifesim/ppo_multi.py`) |
| Size | medium |

## Why

The critic predicts a return that spans 4.3 units with no rescaling, may change by at most 0.2 per
update, sees the world only through the memory state, and is trained on minibatches of one
128-step stretch. Eight need values predict remaining lifetime at R² 0.709 by themselves; a random
trunk manages 0.110. Its explained variance in training is about zero.

## Outcome

Four flags, each measured alone against the same seeds, and the ones that help switched on.

## Steps

1. **Return scale.** `MAConfig.value_norm: bool = False`. Keep a running mean and variance of the
   value targets per brain (in the runner state; update once per rollout from `targets` over valid
   steps, momentum 0.99). The value head predicts the normalised target; un-normalise when computing
   advantages and the bootstrap. Flag `--value-norm`.
2. **Value clipping.** `MAConfig.value_clip: bool = True`; when false, `vf = 0.5 * (value − tg)²`.
   Flag `--no-value-clip`.
3. **A direct line from needs to value.** `ActorCritic.value_skip: bool = False`; when true,
   `value_of(h, obs)` concatenates the eight `DECODE_INDEX` features of the current observation to
   `h` before `val_hidden`. Only the value head — the policy keeps reading `h`, so this cannot leak
   into behaviour except through better advantages. Flag `--value-skip`. `hazard_of` gets the same
   input under the same flag.
4. **Minibatches.** `--minibatches K` (today fixed at `min(4, worlds)`). With 16+ worlds, 4
   minibatches already mix 4+ worlds each; the flag exists so the 4-world case can be run as one
   batch.
5. Compare on `stage1`, 3 seeds, 2e6 slot-steps, with the defaults chosen by T-07 and T-08:

   | condition | flags |
   |---|---|
   | `critic_base` | — |
   | `critic_norm` | `--value-norm` |
   | `critic_noclip` | `--no-value-clip` |
   | `critic_skip` | `--value-skip` |
   | `critic_all` | all three |

   Kind `g0_critic`.
6. Tabulate `value.explained_variance`, `value.rmse`, `value.target_sd`, `probe.thirst_dV`,
   `probe.cold_dV`, `probe.thirst_dP`, `mean_age_at_death`.
7. Switch on each flag whose explained-variance gain over `critic_base` has an interval excluding
   zero. Record the rest as measured and not adopted.

## Tests  (`tests/test_critic_flags.py`, new)

- Every flag off → the network's parameter count and one update's loss are identical to today's.
- `value_norm`: after 50 updates on synthetic targets with mean 3 and sd 0.5, the running stats are
  within 5% and un-normalised predictions have the target's scale.
- `value_skip`: `d value / d obs[need]` is non-zero at initialisation; `d logits / d (skip path)`
  is exactly zero.
- `--no-value-clip`: the value loss equals the plain squared error on a fixed batch.
- `tests/test_hazard_head.py` still passes with `--value-skip` on and off.

## Done when

The five-condition table is in `MEASUREMENT.md` with a one-line verdict per flag, read against the
scale in §5d (the target carries R² 0.27 of remaining lifetime, so explained variance near 1 is not
the bar; clearly and durably above 0 is).
