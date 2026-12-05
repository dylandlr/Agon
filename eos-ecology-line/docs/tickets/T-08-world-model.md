# T-08  Measure what the world model does to the brain; skip imagination while it has no effect

| | |
|---|---|
| Stage | G0 |
| Fixes | L-2, L-10, C-2 |
| Depends on | T-01, T-02, T-04, T-27 |
| Changes `code_version` | yes (`lifesim/policy.py`, `lifesim/ppo_multi.py`) |
| Size | medium |

> **Part of this ticket runs first as an arm of the merged screen**, [`../G0_SCREEN.md`](../G0_SCREEN.md)
> (`experiment.py g0`): whatever the existing flags can express, against one shared baseline. The
> comparison written below, with its own baseline and order, is superseded for those arms. The
> steps that need new code are the second screen.

## Why

The encoder and memory get 81% of their gradient from one loss: predict your own next belief
(`lat = (z[:-1] − stop_gradient(h[1:]))²`, `ppo_multi.py`). The policy contributes 0.01%. A belief
that does not change from tick to tick is perfectly predictable, so the cheapest way to satisfy
that loss would be to stop noticing things.

**That mechanism has one small test against it.** In review §2.7 (8 founders, 2 worlds, one seed,
80 updates) the trunk used *fewer* dimensions with this loss off (1.89 against 2.97) and carried the
needs no better (R² 0.756 against 0.729). So this ticket is a measurement with no expected winner,
and `full` stays the default unless something beats it.

Separately, every decision runs the model forward for 6
actions x 6 ticks, and the weight that lets those imagined futures affect the decision ("trust") has
stayed near zero in every run.

## Outcome

A switch for what the world model may shape, an imagination loop that is skipped while it has no
effect, and a default that changes only if the measurement says so.

## Steps

1. `MAConfig.wm_shapes: str = "full"`; flag `--wm-shapes {full,grounded,none}`.
2. In `policy.ActorCritic.learn_terms` return, as well as today's terms, `z_detached =
   self.dyn(jax.lax.stop_gradient(out["h"]), actions)`.
3. In `ppo_multi.agent_loss`, world-model block:
   - `full`: unchanged;
   - `grounded`: compute `lat` from `terms["z_detached"]` (trains the dynamics network, leaves the
     trunk alone); keep `rew` and `own` on `terms["z"]` so that predicting real reward and real
     changes in need still shapes the trunk;
   - `none`: all three from the detached path (`r` and `own` recomputed from `z_detached`).
4. **Skip imagination when it cannot matter.** Add `ActorCritic.imagination: bool = True` and
   `MAConfig.imagination`, flag `--no-imagination`. When false, `trace` does not call `imagine` at
   all: `logits = prior`, and `cand`/`q` are not returned. The dynamics, reward and own-needs heads
   and their losses are untouched, and the `trust` parameter still exists, so a checkpoint moves
   freely between the two settings.
   This has to be a build-time switch. A run-time test on `trust` (`jax.lax.cond`) would save
   nothing: the networks are `vmap`ped over agents, and under `vmap` a `cond` on a per-agent value
   runs both branches.
5. Log `world_model.idea_spread`: the standard deviation of imagined returns across the 6
   candidates, averaged over steps, before standardisation. If this is ~0 the model does not tell
   actions apart, whatever trust is. (The October audit asked for this and it was never added.)
6. Compare on `stage1`, 3 seeds, 2e6 slot-steps, `--imitation 0`, `--probe-every 5`:

   | condition | flags |
   |---|---|
   | `wm_full` | (today: imagination on, model shapes the trunk) |
   | `wm_grounded` | `--wm-shapes grounded --no-imagination` |
   | `wm_none` | `--wm-shapes none --no-imagination` |
   | `wm_full_noimag` | `--no-imagination` |
   | `wm_off` | `--no-world-model` |

   Kind `g0_world_model` in `experiment.py`.
7. Tabulate `probe.h_var`, `probe.h_rank`, `probe.needs_r2`, `probe.v_sd`, `probe.thirst_dP`,
   `value.unshaped_ev`, `value.explained_variance`, `agent_sps`, `world_model.idea_spread`.
   Read `h_rank` together with `h_var` and `needs_r2`: it is a participation ratio, so one direction
   growing lowers it without anything being lost (review §2.7 item 2).
8. Choose the default by this rule and write the rule and the result in `MEASUREMENT.md`: the
   option with the highest `value.death_auc_gain_far` (T-27) in the last fifth of updates whose interval over
   `wm_full` excludes zero **and** whose `probe.thirst_dP` is not lower than `wm_full`'s. If none
   qualifies, the default stays `full` and the table says the data did not separate them.
   `--no-imagination` is decided separately, on `agent_sps` alone: adopt it for stage 1 if
   `wm_full_noimag` is faster than `wm_full` and its probe readings are within the seed interval.

## Tests  (extend `tests/test_world_model.py`)

- `wm_shapes="full"` reproduces today's loss value on a fixed batch to 1e-6.
- Under `grounded`, the gradient of the latent term with respect to every trunk parameter
  (`ppo_multi.TRUNK` minus the dynamics and heads) is exactly zero, and with respect to `dyn1`/`dyn2`
  is not.
- Under `none`, the gradient of the whole world-model loss with respect to the trunk is zero.
- With `imagination=False`, logits equal `prior` exactly and the parameter tree has the same
  shapes as with it on; with it on and trust 0.5 the logits differ from `prior`.
- `scripts/probe_grad_shares.py` rerun under `grounded` shows the world model's share of the trunk
  gradient below today's 81%.

## Done when

The table is recorded, a default is chosen by the rule in step 8, and `agent_sps` for
`wm_full_noimag` is reported against `wm_full` (what skipping imagination saves, with nothing else
changed).
