# T-28  Sleep stages, and a loop that runs during them

| | |
|---|---|
| Stage | **backlog** — a feature request for later (Dyl, 2026-11-30), not part of the second screen |
| Fixes | nothing measured yet. This is Dyl's proposal of 2026-11-29, written down so it is not lost |
| Depends on | T-10 (whether the sleep learning that exists does anything at all), T-08 (whether the world model helps), T-12 (G0) |
| Changes `code_version` | yes (`lifesim/env.py`, `lifesim/ppo_multi.py`, `lifesim/policy.py`) |
| Size | large to build (three mechanisms), medium to run |

> **Not scheduled.** Dyl filed this as a feature request for later, and the measurement order agrees:
> see "Why not now" at the bottom. That is not a formality here: two of the three parts here are extensions of machinery whose effect on
> behaviour has never been measured, and `plain` (`--no-sleep-learning`) is an arm of
> [`../G0_SCREEN.md`](../G0_SCREEN.md) precisely to find that out.

## Why

The proposal: sleep should run a loop that sorts memories, processes emotions, and works on the
day's problems. Three of those four things (counting the stages themselves) already exist in some
form. This ticket exists to say exactly which, and to build only the rest.

### What the code does today

| the proposal asks for | what exists | where |
|---|---|---|
| **sort memories** | **Most of it.** The day's experience waits across updates for the deep sleep that follows it (up to `memory_span` = 48 ticks); a step is learned in full once `consolidation_ticks` = 8 ticks of deep sleep have followed it, in proportion otherwise, and in full if the life ended. Replayed steps are then reweighted by surprise, `abs(TD error) ** 0.5`, mixed half-and-half with uniform weight. A long-term store of 256 moments per agent is interleaved and pulls the policy back toward what it did then (KL, `retention_coef` 0.1), with 1/16 of it replaced each update | `ppo_multi.consolidation_weights`, `consolidation_plan`, `Reservoir`, `learn_core` |
| | **And in the world, separately.** A cell in the remembered map fades with a half-life of one day until deep sleep stamps it consolidated; after that, ten days | `env.update_mind_map(consolidate=deep_sleep)`, `cfg.map_fresh_half_life` |
| **process emotions** | **Only in the body.** Deep sleep removes stress (`sleep_stress_relief` 0.01 a tick), heals 1.5x faster, and adds energy. Sleep debt adds stress. Nothing reprocesses an emotional *memory*: replay is weighted by prediction error, never by how the moment felt | `env.step` (stress, calm, rest\_gain) |
| **work on the day's problems** | **The parts, in the wrong place.** The world model imagines: at each decision it takes its 6 most likely actions, rolls each 6 ticks forward through learned dynamics, and nudges the choice by a learned `trust` that starts at 0. That runs *at decision time, while awake.* Its training is gated on sleep like everything else. There is no loop that revisits stored situations offline | `policy.imagine`, called from `policy.__call__` |
| **sleep stages at all** | **No.** `sleep_depth` counts ticks of unbroken sleep; `depth = min(depth, 4) / 4` reaches 1 after four ticks (2 hours) and stays there until waking. Sleep is one flat state, and `deep_sleep` is one boolean | `env.step` lines ~3246, ~3754 |

So: memory sorting is built and unmeasured. Emotional reprocessing does not exist. Offline problem
solving does not exist. Stages do not exist.

## Outcome

Three mechanisms, each its own flag and its own arm, none of them a default until measured.

### Part A — sleep cycles instead of one flat state

Replace the saturating depth with a phase. A night is about 16 ticks at 30-minute ticks, which fits
four cycles of four ticks. Within a cycle, three ticks NREM and one REM, with the REM share rising
across the night as it does in people (cycle 1: 4 NREM, 0 REM; cycle 4: 2 NREM, 2 REM).

1. `SleepStage` from `sleep_depth`: a lookup table of length `sleep_cycle_ticks * n_cycles`, so the
   stage is a pure function of ticks-since-falling-asleep. Being woken resets it, which is the
   right behaviour: a broken night gets no late-night REM.
2. Two flags out of one: `nrem_q` and `rem_q` in place of the single `depth`, both (N,) in 0..1.
   `deep_sleep` becomes `nrem_q > 0` for everything that reads it today, so Part A alone changes
   nothing but the schedule.
3. `consolidation_ticks` splits into `nrem_ticks` (the memory gate, default 6 so a full night still
   earns full consolidation) and `rem_ticks` (Parts B and C's gate). Map consolidation keys off
   NREM, because that is where replay is thought to happen.
4. `--sleep-stages` off by default. With it off, `nrem_q` is today's `depth` and `rem_q` is 0, so
   every run before this ticket reproduces exactly (a test).

**What Part A alone is worth:** nothing on its own. It is the schedule the other two parts need. Do
not run it as an arm by itself.

### Part B — replay weighted by how the moment felt

The surprise weighting is already in place and `Transition.phi` (felt well-being entering the step)
is already carried and currently read-only. So:

1. `affect_priority` and `affect_power` mirroring `surprise_priority` and `surprise_power`:
   a consolidated step's weight gains a term in `abs(phi[t+1] - phi[t]) ** affect_power`,
   normalised to keep the mean weight at 1 exactly as the surprise term is.
2. Combine the two multiplicatively, then renormalise once. Keep them separate flags so the screen
   can tell "replay what surprised me" from "replay what hurt".
3. Optionally gate it on REM (`--affect-replay-rem`): emotional reprocessing in REM rather than
   NREM is the claim in the literature, and it is a one-line difference here.

A second, different mechanism worth one line of thought and no code yet: the social habituation
decay (`fresh = exp(-habit)` in `env.step`) only advances while awake. Making REM advance it would
make sleep blunt grudges and attachments. That is a change to the world, not the learner, and it
belongs in its own ticket if Part B shows anything.

### Part C — the REM loop: planning on stored situations

This is Dyna (Sutton & Barto ch. 8: planning is learning from model-generated experience), and
saying so is the point — it is a known method with known failure modes, not a new idea.

The reservoir already holds, per agent, 256 moments of exactly what a rollout needs: `obs`, `mask`,
`carry`, `reset`, and the action probabilities at the time. So:

1. On each REM tick's worth of earned credit, sample `rem_batch` moments from the reservoir.
2. Roll the world model forward `imagine_h` ticks from each, with the policy acting (not the
   `top_k` candidate sweep that waking imagination uses — a full rollout, so the gradient is a
   policy gradient and not a one-step nudge).
3. Take one policy-gradient step on the imagined returns, with the imagined reward head's output as
   the reward.
4. **Scale that step by the learned `trust`, clipped below at 0.** This is a requirement, not a
   refinement. A model trained on one agent's short life is wrong, and Dyna with a wrong model
   trains the policy on the model's mistakes. Waking imagination is protected: `trust` starts at 0
   and the agent only acts on ideas as far as they have paid off. An offline loop with no such gate
   has nothing stopping it from learning a fantasy. The same gate makes the loop do nothing until
   the model has earned it, which is the correct default.
5. `--rem-planning` off by default.

**Cost:** one extra forward and backward per REM tick per agent, over `rem_batch` samples. At four
REM ticks a night and `rem_batch` 32 that is roughly a 15% add to the learner's work, which the
preflight must confirm before any long run, and `agent_sps` in the table must be read as a result
and not a nuisance.

## Steps

1. Part A, test-first: the stage table, `nrem_q`/`rem_q`, the split of `consolidation_ticks`,
   `--sleep-stages`. Prove the off path is bit-identical to today.
2. Part B, test-first: the affect weighting, normalised, with its own flags.
3. Part C, test-first: the reservoir sampler, the imagined rollout, the trust-scaled gradient.
4. Arms, on `stage1`, 3 seeds, against whatever is the default by then as baseline:
   `stages` (A alone, to show it costs nothing), `affect` (A+B), `affect_rem` (A+B, REM-gated),
   `rem_plan` (A+C), `all` (A+B+C). Five arms, 15 runs.
5. Read with `ablation_table.py`, leading on `probe.thirst_dP`, `probe.hunger_dP`,
   `survival_score_per_world_day`, `value.death_auc_gain_far`, and `agent_sps`.
6. Write the result into `MEASUREMENT.md` whichever way it goes.

## Tests

- `--sleep-stages` off reproduces a stored two-update run exactly (tolerance 0).
- The stage table: a 16-tick unbroken night gives 10 NREM and 6 REM ticks in the designed order;
  being woken at tick 5 and sleeping again starts the schedule over.
- A full night still earns full consolidation under the split (`nrem_ticks` default chosen so).
- Affect weighting with `affect_priority 0` equals today's weights; with it at 1 the mean weight is
  still 1 (that is what normalisation means) and the step with the largest well-being change has
  the largest weight.
- Part C with `trust` at 0 leaves every parameter unchanged (the gate works), and with `trust`
  forced to 1 changes the policy and not the world model.
- Part C's gradient never reads a real observation that was not in the reservoir (it is planning,
  not replay; a test that the sampler is the only input).

## Done when

The five-arm table is in `MEASUREMENT.md` with a reading named, and each part is either a default
with a measured reason or off with a measured reason.

## Why not now

1. **It stacks three unmeasured mechanisms on a fourth.** Sleep consolidation, surprise replay and
   the reservoir have never been shown to change behaviour in this simulation. `plain`
   (`--no-sleep-learning`) is an arm of the G0 screen for exactly that reason. If `plain` matches
   or beats `base`, the sleep machinery is not earning its keep, and Parts A and B are extensions
   of something that does not work.
2. **Part C depends on the world model, which is also on trial.** `wm_off` is a G0 arm. Offline
   planning with a model that hurts is worse than no planning.
3. **The probe cannot currently see what this would improve.** The need-dependence probe asks
   whether the act follows the need. A better-sorted memory or a blunted grudge might not move it
   at all, which would make the arms unreadable. If this ticket is taken up, it needs a measure of
   its own first — most likely the whole-lifetime critic check from T-12, which is not built.
4. **Cost.** G0 is hours. This is days of building plus 15 runs.

None of that says the idea is wrong. The sleep-gated learner is the most distinctive thing in this
project and the one part of it with a real story behind it. It says the order is: find out whether
the sleep that exists does anything, then make it richer.

What would move this out of the backlog: G0 showing that `plain` is clearly worse than `base` (the
sleep machinery earns its keep) and `wm_off` not better than `base` (the world model is not
hurting). Part B alone could move earlier than parts A and C, since it is a mirrored pair of flags
on weighting that already exists and needs no new mechanism.
