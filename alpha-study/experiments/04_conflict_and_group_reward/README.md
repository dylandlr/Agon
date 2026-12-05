# 04 · Conflict and group reward: what caps survival on the shared policy?

| | |
| --- | --- |
| **Status** | Done: group reward (`alpha1_s0`, `alpha1_s1`) and harmless strikes (`harmless_s0`, `harmless_s1`), 10M agent-steps each, evaluated and analyzed |
| **Branch** | `minimal-baseline` |
| **Code version** | `32b65fbbdc97` (unchanged: both treatments are flags of 02's script) |
| **Builds on** | [02 Shared baseline](../02_shared_baseline/README.md): same world, learner and approximate parameter sharing; 02's `s0`/`s1` are the baseline |
| **Hardware** | GTX 1660 Ti Max-Q (about 4 GB usable under WSL2), JAX 0.11.2 + CUDA 12 |
| **Owner** | Preston |

## Question

With one shared policy (02), every agent learns to drink, but survival stays where 01 left it
(living ticks per death 319–386) because the agents kill each other at the water camp: violence is
over half of all deaths. Two explanations, one run each way:
- **Conflict:** how much survival does violence cost? Make strikes on agents harmless and see what
  the same learner, reward and world can reach. A ceiling, not a treatment.
- **Incentive:** do agents stop killing, and cooperate, if they are rewarded for everyone's survival?
  Group reward with alpha = 1.

What the outcomes would mean:
- **Harmless far above the baseline:** conflict is the limit; any route to cooperation has to deal
  with violence. **Close to the baseline:** something else limits survival.
- **Group reward near the harmless ceiling:** the selfish incentive is the whole problem.
  **Violence gone but survival short of it:** shared reward stops the killing but costs something
  else. **No change:** the learner cannot use the group signal.

## Setup

02's `train.py` (shared policy, weights and Adam moments merged after every update), run from this
folder by `train.py` here, with one flag per treatment:
- **Group reward:** `--alpha 1`. Each agent's reward is the mean over the group of everyone's
  own-survival reward (`ppo_multi.py`: `(1-a)*own + a*mean`), so dying or keeping someone alive
  counts the same whoever it is.
- **Harmless strikes (ablation):** `--harmless-strikes` sets `agent_strike_scale = 0`, so a blow on
  another agent does no damage (and so no injury, no coup kill: `lifesim/env.py` 2170–2179). The
  strike action and its mask stay, so the action space is unchanged; strikes on animals are as
  before. `evaluate.py` and `analyze.py` play such a run in its own harmless world (read from the
  run's `history.json`).

## Decisions log

| Decision | Choice | Why | Made by |
| --- | --- | --- | --- |
| Treatments after 02 `s0` | Group reward and harmless strikes, 2 seeds each at 10M, run overnight with 02's `s1` | 02 `s0` showed the learner fixed and violence dominant; these two tell more than extra seeds of one setup | Preston + Claude |
| Alpha | 1 (fully shared reward) | The clean extreme first; a smaller dose can follow | Claude |
| Imitation | Not run | Sharing already spreads skills | Claude |
| Own experiment | 04, split from 02 after the write-up | A different question from 02's; the follow-ups (alpha dose, critic) build on this one | Preston + Claude |

## Reference policies

Random and scripted, as in `../01_minimal_baseline/results/baselines.json`. Comparison runs: 02's
`s0`/`s1` (shared, own-survival reward); 01's `solo_s0` (one agent alone: 1,433 living ticks per
death on the same worlds); scripted forager in a group of 8: 1,170.

## Success criteria

Not set in advance: the overnight plan fixed the runs and the question each answers, but this section
and the list of outcomes under Question were written after the results (corrected 2026-12-01). On the
held-out worlds (seed 12345, stochastic play):
- **Harmless strikes:** how far living ticks per death rise over 02's 319–386. Above one agent
  alone (1,433) would mean the world rewards groups once violence is gone.
- **Group reward:** violence share of deaths, and living ticks per death against both the baseline
  and the harmless ceiling.
- **Reported either way:** time in company, winter huddling, gifts, large prey kills, critic
  explained variance.

## How to run

```bash
source .venv/bin/activate                                                 # from the repo root
python experiments/04_conflict_and_group_reward/train.py --agent-steps 1e7 --alpha 1 --run-name alpha1_s0
python experiments/04_conflict_and_group_reward/train.py --agent-steps 1e7 --alpha 1 --seed 1 --run-name alpha1_s1
python experiments/04_conflict_and_group_reward/train.py --agent-steps 1e7 --harmless-strikes --run-name harmless_s0
python experiments/04_conflict_and_group_reward/train.py --agent-steps 1e7 --harmless-strikes --seed 1 --run-name harmless_s1
R="alpha1_s0 alpha1_s1 harmless_s0 harmless_s1"
python experiments/01_minimal_baseline/evaluate.py --exp-dir experiments/04_conflict_and_group_reward --runs $R
python experiments/01_minimal_baseline/analyze.py --exp-dir experiments/04_conflict_and_group_reward --policies $R
```

10M agent-steps take about 1 h 10 min (2,300 agent-steps/s). The runs were made overnight with 02's
`train.py` directly and moved here afterwards; `runs/overnight.sh` (not in git) is the chain that
ran them, one after another, each waiting for the previous log to end with `saved:`.

## Files

| Path | In git | Contents |
| --- | --- | --- |
| `README.md` | yes | This document |
| `train.py` | yes | Runs 02's `train.py` with outputs in this folder |
| `results/<run>/history.json` | yes | Arguments and one row per 10 updates, with `param_spread` |
| `results/eval.json`, `results/analysis_a8.json` | yes | Held-out evaluation and diagnostics (scripts in 01) |
| `runs/<run>/` | no | Checkpoints and raw logs; `runs/overnight.sh` and its log |

## Results

### Group reward and harmless strikes, 10M agent-steps (overnight 2026-10-27 → 28)

Verified from outputs: every run ended with `saved:` at update 1220 of 1220, 9,994,240
agent-steps, 122 history rows. `param_spread` never exceeded 0.00024. Each run took 1 h 9–12 min;
the chain ran 23:24–06:45, evaluation and analysis exited cleanly.

**Held-out evaluation** (32 worlds, seed 12345, stochastic play). Living ticks per death is the
fairer survival measure here: mean age at death leaves out survivors, and harmless runs have many.
Baseline columns are 02's runs.

| | Shared `s0` (20M) / `s1` | Group reward `s0` / `s1` | Harmless strikes `s0` / `s1` |
| --- | --- | --- | --- |
| Living ticks per death (all living ticks / all deaths) | 386 / 319 | **773 / 1,255** | **2,219 / 2,331** |
| Range across individuals | 243–596 / 200–426 | 658–980 / 1,086–1,434 | 1,851–2,753 / 1,824–2,986 |
| Mean age at death | 313 / 283 | 669 / 828 | 1,042 / 1,120 |
| Worlds with a survivor at year end | 22% / 16% | 16% / 41% | **59% / 59%** |
| Individuals alive at year end | 3% / 2% | 6% / 16% | **42% / 40%** |
| Deaths by violence | 60% / 52% | **1% / 0%** | 0% (by design) |
| Deaths by thirst | 10% / 16% | **57%** / 25% | 27% / 13% |
| Deaths by cold | 6% / 8% | 13% / 16% | **38% / 38%** |
| Strikes on agents per 1,000 agent-ticks | 14.3 / 15.6 | 0.5 / 0.1 | 90 / 94 (harmless) |
| Gifts per 1,000 agent-ticks | 0.06 / 0.06 | **1.1 / 0.8** | 0.7 / 0.5 |
| Time in company | 57% / 52% | 93% / 94% | 98% / 97% |
| Winter huddling (share of winter-night ticks) | 15% / 0% | **83% / 82%** | 88% / 87% |
| Large prey killed | 3 / 2 | 0 / 0 | 0 / 1 |
| Critic explained variance | 0.30 / 0.25 | 0.19 / 0.06 | 0.16 / 0.11 |

Greedy play (most likely action) was much worse than sampling in every condition (lifespan 217–473,
no world with a survivor except shared `s0`): the policies rely on their randomness.

**Training curves (5M–10M window):** mean age at death 331 / 237 (shared), 618 / 719 (group reward),
1,118 / 1,147 (harmless); the order is the same as on held-out worlds.

**Behavior** (`results/analysis_a8.json`):
- **Group reward:** strikes almost vanish (0.1% of actions); touching appears (14–15% of actions,
  against ~0% for the shared selfish policy). Agents stay together (93–94%) and huddle through
  winter nights. Thirst is the main cause of death in `s0`: 138 thirst deaths, half of them agents that never
  drank, 56% of them 8 or more cells from water. Thirst is also the top cause in training (49–57%),
  so it is not specific to the held-out worlds.
- **Harmless strikes:** agents strike each other constantly (7% of actions, ~31,000–34,000 strikes
  per evaluation) even though it does nothing; they touch as often (5–6%). Cold becomes the main
  cause of death (38%), then thirst.

### Reading

- **Conflict is what caps survival in this world.** Remove the damage of strikes and the same
  learner, same reward, same world gives about 6x the living ticks per death, 59% of worlds with
  a survivor, and 40% of individuals alive at year end. Groups then outlive one agent alone by
  about 1.6x (2,300 vs 1,433): the world does reward groups
  (the likely reason, huddling through winter, was not tested).
  Selfish agents that can kill do not get there.
- **Group reward removes the violence but recovers only part of the gap.** Killing stops, huddling
  (82–83%) and gifts (~15x) rise, and living ticks per death go up 2–4x. It stays below the harmless ceiling (773–1,255 vs ~2,300). Thirst
  is the main cause only in `s0` (57% of deaths; 25% in `s1`), and why is untested: an agent's own
  alive and death terms are diluted to one eighth, but its return still ends at its own death
  (`agent_done` in `ppo_multi.py`), so dying also forfeits future group reward. The critic is weak in
  both treatments (explained variance 0.06–0.19, and 0.11–0.16 with harmless strikes).
- **Cooperation is not specific to group reward.** Selfish agents with harmless strikes huddle as
  much (87–88%) and also give gifts (0.5–0.7 per 1,000 agent-ticks), so these may follow from
  living together peacefully. Huddling counts only agents alive on winter nights, when few selfish
  agents are left, and has no random baseline. Predator deterrence (0.94 / 1.45 per 1,000
  agent-ticks) is in one seed close to random play (0.80).
- **Not seen in any condition:** cooperative hunting of large prey (0–3 kills per evaluation).
- **Open questions:** why one group-reward seed loses agents to thirst (dose of alpha, critic, or wandering
  with the group); why harmless strikes persist (no cost, so no pressure to unlearn, or a signal);
  whether violence falls under kin reward or reproduction without fully shared reward.

Caveats: two seeds per condition, 10M agent-steps each, approximate sharing. The harmless ablation
changes the world, not the agents: it is a ceiling, not a treatment.

## Next

Options (not yet chosen):
- **Alpha dose** (0.25, 0.5): how much shared reward is needed to stop the killing, and whether a
  partial dose keeps individual upkeep (thirst).
- **Centralized critic** (the other half of MAPPO): the critic is weak under group reward and harmless strikes alike.
- **Exact parameter sharing in `lifesim/ppo_multi.py`** (with the partner; changes `code_version`).
- **Reproduction (03)** with kin reward: relatedness-weighted alpha, the evolutionary version of
  the group reward that worked here.
