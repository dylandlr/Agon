# T-09  Give the critic the standard equipment, one piece at a time

| | |
|---|---|
| Stage | G0 |
| Fixes | L-5, L-6, L-15 |
| Depends on | T-27 (`value.death_auc_gain`), T-07, T-08 (so they are not confounded with it) |
| Changes `code_version` | yes (`lifesim/policy.py`, `lifesim/ppo_multi.py`) |
| Size | medium |

## Why

The critic predicts a return that spans 4.3 units with no rescaling, may change by at most 0.2 per
update, sees the world only through the memory state, and is trained on minibatches of one
128-step stretch. Eight need values predict remaining lifetime at R² 0.709 by themselves; a random
trunk manages 0.110. Its explained variance in training is about zero.

**Read this before judging any flag (L-15).** The reward's shaping term puts `−W` (current
well-being, sign flipped) into the critic's target. Two things follow, both pinned in
`tests/test_shaping_cancels.py`:

- explained variance goes up when the critic learns `−W`, which says nothing about survival;
- once it has learned `−W`, the shaping term is cancelled out of the advantages, and the policy
  stops hearing that drinking when thirsty felt better.

`--value-skip` hands the critic the needs directly, and `W` is a simple function of the needs.
**Prediction:** `critic_skip` raises `value.explained_variance` more than any other flag, drives
`value.unshaped_ev` toward 0 (the signature of a critic that learned the shaping term only),
leaves `value.death_auc_gain` at or below 0, and `probe.thirst_dP` does not improve or falls. If
that is what happens, the flag has made the number better and the learner worse. If
`death_auc_gain` and `thirst_dP` both rise, the prediction is wrong and the flag is good.

**How much the in-training figure can decide (L-18).** `value.death_auc_gain_far` has a ceiling of a
few hundredths, because felt well-being alone already ranks who dies within two days at about
0.93. It will catch a flag that makes the critic learn only the shaping term (clearly negative).
It will rarely separate two decent critics. So for each flag also run the whole-lifetime check from
T-12 (`diagnose.py --sections critic`) on the finished runs, and expect the decision to rest on
that, on `probe.thirst_dP` and on survival. A flag none of them separates is not adopted.

## Outcome

Six flags, each measured alone against the same seeds, and the ones that help the critic learn about survival switched on.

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
4a. **Observation normalisation** (literature check). `MAConfig.obs_norm: bool = False`: a running
   mean and variance per input, per brain, updated once per rollout from valid steps, applied
   before the encoder, clipped to ±5. Flag `--obs-norm`. Andrychowicz et al. 2021 say "always use"
   it, on five MuJoCo tasks. Here inputs already lie within about [−1, 2] with small spreads and
   about half never vary (review §2.9f), so this magnifies small inputs. Give constant inputs a
   variance floor of 1e-2 so they are not blown up. Expected to help by the paper; unproven here.
4b. **Advantages recomputed on each pass.** `MAConfig.recompute_adv: bool = False`: at the start of
   each of the 4 epochs, run the critic over the rollout again and rebuild `adv` and `targets`
   with `gae`. Flag `--recompute-adv`. Same source, same caveat. Costs one extra forward pass per
   epoch; report `agent_sps`.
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
   | `critic_obsnorm` | `--obs-norm` |
   | `critic_readv` | `--recompute-adv` |
   | `critic_all` | every flag that passed step 7 alone |

   Kind `g0_critic`.
6. Tabulate `value.death_auc_gain_far`, `value.dying_steps_far`, `value.death_auc_gain`, `value.explained_variance`,
   `value.unshaped_ev`, `value.rmse`, `value.target_sd`,
   `probe.thirst_dU`, `probe.cold_dU`, `probe.thirst_dP`, `mean_age_at_death`.
7. Switch on each flag whose `value.death_auc_gain_far` over `critic_base` has an interval excluding
   zero **and** whose `probe.thirst_dP` and `mean_age_at_death` are not below `critic_base`'s with
   an interval excluding zero. Record the rest as measured and not adopted. A gain in
   `value.explained_variance` alone adopts nothing.
8. Write the outcome of the prediction above into `MEASUREMENT.md`, whichever way it went.

## Tests  (`tests/test_critic_flags.py`, new)

- Every flag off → the network's parameter count and one update's loss are identical to today's.
- `value_norm`: after 50 updates on synthetic targets with mean 3 and sd 0.5, the running stats are
  within 5% and un-normalised predictions have the target's scale.
- `value_skip`: `d value / d obs[need]` is non-zero at initialisation; `d logits / d (skip path)`
  is exactly zero.
- `--no-value-clip`: the value loss equals the plain squared error on a fixed batch.
- `tests/test_hazard_head.py` still passes with `--value-skip` on and off.

## Done when

The seven-condition table is in `MEASUREMENT.md` with a one-line verdict per flag, read against the
scale in §5d (the target carries R² 0.27 of remaining lifetime, so explained variance near 1 is not
the bar; clearly and durably above 0 is). The verdict is given on `value.death_auc_gain`
(T-27). Neither explained variance nor `unshaped_ev` can give it: both are circular (L-17).
