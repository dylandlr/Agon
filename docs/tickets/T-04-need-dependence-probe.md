# T-04  Every training log says whether behaviour depends on need

| | |
|---|---|
| Stage | foundation (the instrument for G0) |
| Fixes | D-11, L-9, L-15 |
| Depends on | T-01 |
| Changes `code_version` | yes (`scripts/train_phase2.py`, `lifesim/ppo_multi.py`) |
| Size | medium |
| Status | **done 2026-11-28** (see "What was built differently") |

## Why

The one result that defines the failure — the policy drinks more when full than when thirsty —
could only be seen by finishing a run and then running `decision_check.py`. A probe that answers
the same question in seconds, during training, is what makes one-change-at-a-time affordable.
`scripts/probe_trunk_health.py` already computes it; this ticket moves it into the trainer.

## Outcome

A `probe` block in every logged row of `history.json`, an entropy figure that does not count
absent brains, and a critic-fit figure that does not reward learning the shaping term.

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
   - `dU`: `dV` plus the change in well-being between the two settings, computed with
     `env.wellbeing` on the same two need values (for thirst 0.1 → 0.9 at the shipped config this
     adds 0.24). **`dU` is the one to read.** The shaping term puts `−W` into the critic's target,
     so a correct critic has *negative* `dV` for a need that only affects well-being, and `dV`
     above zero does not mean "values water" (review §2.7 item 4);
   and for the set as given: `h_var` (mean variance of the memory state), `h_rank` (participation
   ratio), `needs_r2` (held-out linear R² of the eight need values from the memory state, computed
   in NumPy outside the jitted function as `probe_trunk_health.r2_heldout` does), `v_sd`, and `entropy` (of the action distribution, over waking observations only — the
   log's existing `entropy` averages in sleeping agents with one or two actions allowed and reads
   near zero for that reason alone).
4. Add `--probe-every` (default 10, 0 = off). On those updates add to the row:
   ```json
   "probe": {"thirst_dP": .., "hunger_dP": .., "cold_dP": .., "thirst_dV": .., "hunger_dV": ..,
             "cold_dV": .., "thirst_dU": .., "hunger_dU": .., "cold_dU": ..,
             "h_var": .., "h_rank": .., "needs_r2": .., "v_sd": .., "entropy": ..}
   ```
   each the mean over brains, plus `"thirst_dP_min"` (the worst brain).
5. `MEASUREMENT.md` §4: document the block. Positive `dP` means the agent is more likely to do the
   thing when it needs it. The untrained value is about 0.
6. **Entropy over the brains that learned something** (`lifesim/ppo_multi.py`). `agent_loss`
   returns `(ent * w).sum() / wsum`, which is 0 for a brain with no learned step in the window, and
   `total_loss` takes `ents.mean()` over all brains. Return each brain's `w.sum()` alongside, and
   log `entropy_live = Σ_brains ent_i·[w_i > 0] / max(Σ_brains [w_i > 0], 1)` and
   `brains_learning` (that count). Leave `entropy` as it is so old and new runs stay comparable.
   The same applies to `entropy_coef`; log `entropy_coef_live` the same way. Measured on
   2026-11-28: logged `entropy_coef` x 8 / 0.005 took only whole and half values (8, 7, 5, 4.5, 3
   …), which is the count of brains with something to learn from (review §2.9b).
   `watched_fraction` is `(demo_w > 0).mean()` over every slot and step; also log
   `watched_fraction_live`, the same count divided by valid agent-steps.
7. **The critic's fit with the shaping term taken out** (`lifesim/ppo_multi.py`).
   - Add `phi` to `Transition`: `jnp.where(alive_before, E.wellbeing(<the state before the
     step>), 0.0)`, the same `W(before)` that `_survival_reward` subtracts.
   - Move the explained-variance arithmetic into a module-level function
     `explained_variances(value, target, phi, valid) -> (ev, survival_ev)` with
     `survival_ev = 1 − mean((target − value)²) / var(target + phi)` over valid steps.
   - Log `value.unshaped_ev` next to `value.explained_variance`.
   The residual is the same in both; only the denominator differs. `tests/test_shaping_cancels.py`
   already pins the algebra on `gae`.

## What was built differently

1. **The probe is `scripts/_probe_set.py` end to end** (`make_probe_set`, `effects`, `summarise`,
   `due`, `make_forward`, `probe_block`), built around `effects(forward, obs, mask, env_cfg)` so
   it can be tested with hand-built brains and no network. Each brain is probed in turn in Python,
   not with `lax.map`: one jitted forward, called per brain and per need.
2. **When to probe:** the first logged row, then whenever `--probe-every` updates have passed since
   the last probe. "Update divisible by 10" never fires under a sparse `--log-every`.
3. **`--probe-every` is not part of a run's identity.** The probe only reads the weights.
4. **Log names:** `value.unshaped_ev` in the row; `value_unshaped_ev` in the learner's metrics.
   Step 7 above calls it `survival_ev` and says to judge the critic on it. **Both are withdrawn.**
   The smoke run for this ticket showed an untrained critic reading 0.91 on it. It is logged as one
   half of a pair that tells "untrained" from "learned only the shaping term", and the figure the
   critic is judged on is T-27's.
   `brains_learning` is per minibatch, so it can be a half (measured: 4.5, 5.5).
5. **The hand-built policy in the tests is steeper than `−10·water`.** With 84 acts that slope gives
   a drink probability of 0.004, so "above 0.5" could never hold; the tests use `20·(0.5 − water)`.
6. **"The probe changes nothing" is checked by the smoke run** (two stage 1 runs, probe on and off,
   same seed, identical logs), and by a unit test that the weights are untouched. A unit test of
   two full training runs would take about ten minutes on CPU.
7. `Transition` gained `phi`, so the continuous world and `tests/test_world_model.py` supply it,
   through a new `env.felt_wellbeing(state, cfg)`.
8. `value.unshaped_ev` is only defined under `--reward-mode survival` with no reward sharing.
   Under `--alpha > 0` the target mixes in the group's reward and is no longer "survival minus own
   well-being". The `core` experiment (T-14) must read it with that in mind.

## Tests  (`tests/test_probe_block.py`, new)

- `make_probe_set` is deterministic and returns only living agents' observations.
- A hand-built policy whose drink logit is `−10·water` gives `thirst_dP > 0.5`; one with `+10·water`
  gives `< −0.5`; a constant policy gives exactly 0.
- With `--probe-every 0` the row has no `probe` key (old and new runs stay comparable).
- `dU`: a hand-built critic `V = −W(obs)` gives `thirst_dV ≈ −0.24` and `thirst_dU ≈ 0`; one with
  `V = 0` gives `thirst_dV = 0` and `thirst_dU ≈ +0.24`.
- `entropy_live`: with two of eight brains given all-zero learning weight, `entropy_live` equals
  the mean of the other six and `entropy` equals three-quarters of it; `brains_learning == 6`.
- `explained_variances`: `value = −phi`, `target = −phi + small noise` gives `ev > 0.9` and
  `survival_ev < 0.1`; `value = target` gives both equal to 1.
- The probe changes neither `params` nor the rollout: two runs with the same seed, one with the
  probe and one without, produce identical `entropy` and `survival_score_per_world_day` for three
  updates.

## Done when

The tests pass and a two-update `stage1` smoke run shows a `probe` block with `thirst_dP` within
0.01 of zero (an untrained network does not act on thirst).
