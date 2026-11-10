# 02 · Shared baseline: do selfish agents survive better with one shared policy?

| | |
| --- | --- |
| **Status** | Done: shared policy (`s0` to 20M, `s1`), group reward (`alpha1_s0`, `alpha1_s1`) and harmless strikes (`harmless_s0`, `harmless_s1`), 10M each, evaluated and analyzed. Next: see [Next](#next) |
| **Branch** | `minimal-baseline` |
| **Code version** | `32b65fbbdc97` (unchanged: sharing is done in this folder) |
| **Builds on** | [01 Minimal baseline](../01_minimal_baseline/README.md): same world, reward and learner; agents' weights merged after every update |
| **Hardware** | GTX 1660 Ti Max-Q (about 4 GB usable under WSL2), JAX 0.11.2 + CUDA 12 |
| **Owner** | Preston |

## Question

In 01, independent learners plateaued far below what one agent alone achieves in the same world
(held-out living ticks per death 294–442 in groups of 8, against 1,433 alone). Diagnostics showed a
few networks per run winning the water camp, often by killing, while most never learned to drink
reliably. Is that a learning failure (each network learns alone, from one eighth of the data and
mostly bad experience), or what selfish agents do even when every one of them is as capable as the
best?

A shared policy answers it. Incentives stay exactly as in 01: each agent's actions are credited
only with its own survival. What changes is that everything any agent learns is available to all.
- **If survival rises toward the solo level and violence falls:** 01's failure was mostly a
  learning artifact.
- **If survival rises but agents still fight over water:** the conflict is a real feature of
  selfish incentives in this world, and the honest baseline for treatments that change incentives
  (group reward, kin reward in 03).
- **If nothing improves:** sharing alone does not help, and the problem lies elsewhere (critic,
  credit assignment, the world).

## Setup

Everything as in 01 (`minimal_env_config`, `minimal_ma_config`, `row_from` are imported from
`01_minimal_baseline/train.py`), plus:

- **Same start:** all agents begin from agent 0's initial weights.
- **Merge after every update:** after each PPO update (4 epochs × 4 minibatches = 16 Adam steps
  per agent on its own experience), every agent's weights and Adam moments are replaced by their
  mean over agents (`merge` in `train.py`). This approximates one shared network: a true shared
  network would average gradients at every step instead of merging weights after 16 steps.
- **Drift check:** `param_spread` in the log is how far agents' weights moved apart in one update
  (mean absolute deviation from the mean, before merging). Small values mean the approximation is
  close to true sharing. In the smoke test it was about 0.0001–0.0003.
- `--share none` gives 01's learner exactly (no merge, independent initial weights).

Treatments on the shared policy (overnight 2026-10-27 → 28):
- **Group reward:** `--alpha 1`. Each agent's reward is the mean over the group of everyone's
  own-survival reward (`ppo_multi.py`: `(1-a)*own + a*mean`), so dying or keeping someone alive
  counts the same whoever it is.
- **Harmless strikes (ablation):** `--harmless-strikes` sets `agent_strike_scale = 0`, so a blow on
  another agent does no damage (and so no injury, no coup kill: `lifesim/env.py` 2170–2179). The
  strike action and its mask stay, so the action space is unchanged; strikes on animals are as
  before. It measures how much survival violence costs. `evaluate.py` and `analyze.py` play such a
  run in its own harmless world (read from the run's `history.json`).

## Decisions log

| Decision | Choice | Why | Made by |
| --- | --- | --- | --- |
| Next lever after 01 | Shared network before group reward or imitation | Fix the learner first so later incentive tests (alpha, kin reward) are compared against capable agents; keep own survival as the main line, since group reward builds prosociality in | Preston + Claude |
| Exact or approximate sharing | Approximate (weight merging), in this folder | No `lifesim/` change, so `code_version` and the partner's runs are untouched; if it works, build exact sharing in `ppo_multi.py` with the partner | Preston |
| First run length | `s0` to 10M agent-steps, extended to 20M with `--resume` | Results before the 17:30 partner meeting; 01 plateaued by ~4M and the solo agent got most of its gain by 3M, so 10M is a fair first comparison | Preston + Claude |
| Experiment number | 02; reproduction becomes 03 | Experiments are numbered in the order started | Claude |
| Overnight runs after `s0` | Group reward and harmless strikes, 2 seeds each, plus `s1`; `s0` extended to 20M last | `s0` showed the learner fixed and violence dominant, so incentive vs. conflict was the open question; the treatments tell more than extra seeds of one setup | Preston + Claude |
| Alpha | 1 (fully shared reward) | The clean extreme first; a smaller dose can follow | Claude |
| Where the treatments live | Runs in this folder | Same `train.py` and baseline, one flag each; can be split into its own experiment later | Claude |

## Reference policies

Random and scripted, as in `../01_minimal_baseline/results/baselines.json` (same world and
evaluation worlds). Comparison runs: 01's `s0`–`s2` (independent learners) and `solo_s0` (one agent
alone).

## Success criteria

Set before seeing results. On the held-out worlds (seed 12345, stochastic play):
- **Survival:** mean lifespan above 450 (01's best seed: 351) and more worlds with a survivor at
  year end than 01's 9–38%.
- **No winners-and-losers split:** living ticks per death roughly even across the 8 individuals
  (01: 160 to 940 within one run).
- **Reported either way:** violence share of deaths, time near others, winter huddling, large prey
  kills (the cooperation signals), and the critic's explained variance.

Failure modes to watch: merging destroys learning (curves stuck near random); one shared policy
makes every agent violent; `param_spread` growing large (the approximation breaking down).

## How to run

```bash
source .venv/bin/activate                                                 # from the repo root
python experiments/02_shared_baseline/train.py --agent-steps 1e7 --run-name s0      # ~1 h 10 min
python experiments/02_shared_baseline/train.py --agent-steps 2e7 --run-name s0 --resume   # extend to 20M
python experiments/02_shared_baseline/train.py --agent-steps 1e7 --seed 1 --run-name s1
python experiments/02_shared_baseline/train.py --agent-steps 1e7 --alpha 1 --run-name alpha1_s0
python experiments/02_shared_baseline/train.py --agent-steps 1e7 --harmless-strikes --run-name harmless_s0
R="s0 s1 alpha1_s0 alpha1_s1 harmless_s0 harmless_s1"
python experiments/01_minimal_baseline/evaluate.py --exp-dir experiments/02_shared_baseline --runs $R
python experiments/01_minimal_baseline/analyze.py --exp-dir experiments/02_shared_baseline --policies $R
```

10M agent-steps take about 1 h 10 min here (2,300 agent-steps/s). The overnight chain
(`runs/overnight.sh`, not in git) ran them one after another, each waiting for the previous log
to end with `saved:`.

## Files

| Path | In git | Contents |
| --- | --- | --- |
| `README.md` | yes | This document |
| `train.py` | yes | 01's setup plus weight merging (`--share mean`), `--alpha`, `--harmless-strikes` |
| `results/<run>/history.json` | yes | Arguments and one row per 10 updates, with `param_spread`; runs `s0` (20M), `s1`, `alpha1_s0`, `alpha1_s1`, `harmless_s0`, `harmless_s1` |
| `results/eval.json`, `results/analysis_a8.json` | yes | Held-out evaluation and diagnostics of all six runs (scripts in 01; `s0` at 20M, its 10M numbers are in git history at `9d19d73`) |
| `runs/<run>/` | no | Checkpoints and raw logs |

## Results

### s0, 10M agent-steps (2026-10-27)

(Numbers in this section are `s0` at 10M; `results/eval.json` now holds it at 20M, see below.)

Verified from outputs: update 1220 of 1220, 9,994,240 agent-steps, 122 history rows, checkpoint
finite, all 8 agents' weights identical after the final merge. Took 1 h 16 min (about 2,300
agent-steps/s, faster than 01's runs). `param_spread` stayed at 0.0001–0.0002 throughout
(highest 0.00022), so the merge stayed close to true sharing.

**Held-out evaluation** (32 worlds, seed 12345, stochastic play; 01 at 20M, `s0` here at 10M):

| | 01 `s0` | 01 `s1` | 01 `s2` | **02 `s0`** |
| --- | --- | --- | --- | --- |
| Mean lifespan (age at death) | 276 | 351 | 337 | **317** |
| Worlds with a survivor at year end | 9% | 38% | 19% | **16%** |
| Deaths by violence | 36% | 24% | 29% | **55%** |
| Deaths by thirst | 40% | 50% | 48% | **14%** |
| Strikes on agents per 1,000 agent-ticks | 12.2 | 6.1 | 8.3 | **14.4** |
| Time in company | 37% | 31% | 39% | **59%** |
| Winter huddling, large prey kills | ~0, 0 | ~0, 0 | ~0, 0 | **0, 0** |

Greedy play was again no better (lifespan 281, 9% of worlds; fewer killings, many more thirst
deaths).

**Diagnostics** (`results/analysis_a8.json`, same worlds):

| | 01 `s0`–`s2` | **02 `s0`** |
| --- | --- | --- |
| Living ticks per death, per individual | 161–434, 171–944, 203–816 | **234–501** |
| Share of time at water | 61–66% | **82%** |
| Drinks per life | 43–55 | **81** |
| Thirst deaths in the evaluation | 104–118 | **39** (92% of them never drank: agents that left early) |
| Violent deaths / strikes / share of strikes that kill | 60–92 / 664–920 / 9–10% | **131 / 1,299 / 13%** |
| Victims vs strikers (health) | weaker | weaker (0.58 vs 0.69) |
| Critic explained variance | 0.20–0.33 | **0.21** |

**Training curve:** at equal experience it is not ahead of 01. Between 5M and 10M, mean age at
death in training was 331 (01: 372–378), violence 53% of deaths (01: 24–25%), thirst 15%
(01: 42–44%). The violence share rose within the first million steps and stayed.

### Reading

Against the three outcomes in the Question, this is the second: **sharing fixed the learning
failure, and what is left is conflict.**
- **The learning artifact is gone.** In 01 most networks never learned to drink reliably. With one
  shared policy every individual drinks (81 drinks per life), stays at water 82% of the time, and
  thirst deaths fell by two thirds. Survival per individual is far more even (234–501, against
  splits up to 5.5x in 01); the remaining spread comes from bodies and starting positions, since
  the policy is the same.
- **Survival did not improve.** Everyone now holds the water camp, and with own-survival reward
  the shared policy kills there: violence took the place of thirst as the main cause of death.
  Lifespan (317) is inside 01's range and below the 450 criterion; worlds with a survivor (16%)
  are inside 01's 9–38%.
- **No cooperation signals.** More time in company (59%) is crowding at the camp, not huddling or
  hunting together.

Success criteria: survival not met; even survival met; the rest reported above.

Caveats: one seed, and 10M against 01's 20M (01 had plateaued by about 4M, and the training curve
here is flat after 4M too). The approximation averages after 16 local Adam steps, not every step.

What it implies for the next step: the learner is no longer the main limit; the incentive is. A
selfish policy that every agent shares finds killing at the water camp worth it. That makes the
incentive levers (group reward, alpha; later kin reward in 03) the informative next test, with
this run as their baseline. A no-violence ablation would measure the ceiling that conflict costs.

### Treatments: group reward and harmless strikes (overnight 2026-10-27 → 28)

Verified from outputs: every new run ended with `saved:` at update 1220 of 1220, 9,994,240
agent-steps, 122 history rows; `s0` resumed to update 2441, 19,996,672 agent-steps, 245 rows.
`param_spread` never exceeded 0.00024 in any run. Each 10M run took 1 h 9–12 min; the chain ran
23:24–06:45, evaluation and analysis exited cleanly.

**Held-out evaluation** (32 worlds, seed 12345, stochastic play). Living ticks per death is the
fairer survival measure here: mean age at death leaves out survivors, and harmless runs have many.

| | Shared `s0` (20M) / `s1` | Group reward `s0` / `s1` | Harmless strikes `s0` / `s1` |
| --- | --- | --- | --- |
| Living ticks per death (mean of the 8 individuals) | 390 / 320 | **776 / 1,261** | **2,239 / 2,361** |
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

Reference points from 01 (same worlds): one agent alone 1,433 living ticks per death; scripted
forager in a group of 8, 1,170; 01's independent learners 295–461.

Greedy play (most likely action) was much worse than sampling in every condition (lifespan 217–473,
no world with a survivor except shared `s0`): the policies rely on their randomness.

**Training curves (5M–10M window):** mean age at death 331 / 237 (shared), 618 / 719 (group reward),
1,118 / 1,147 (harmless); the order is the same as on held-out worlds. `s0` from 15M to 20M: 343,
violence 59% of deaths: no gain from the second 10M (held-out lifespan 313 at 20M, 317 at 10M).

**Behavior** (`results/analysis_a8.json`):
- **Shared, `s1`:** reproduces `s0`: violence over half of deaths, strikers healthier than their
  victims (0.64–0.80 vs 0.56–0.60), 70–85% of time at water.
- **Group reward:** strikes almost vanish (0.1% of actions); touching appears (14–15% of actions,
  against ~0% for the shared selfish policy). Agents stay together (93–94%) and huddle through
  winter nights. The main cost is thirst in `s0`: 138 thirst deaths, half of them agents that never
  drank, 56% of them 8 or more cells from water. Thirst is also the top cause in training (49–57%),
  so it is not specific to the held-out worlds.
- **Harmless strikes:** agents strike each other constantly (7% of actions, ~31,000–34,000 strikes
  per evaluation) even though it does nothing; they touch as often (5–6%). Cold becomes the main
  cause of death (38%), then thirst.

### Reading (treatments)

- **Conflict is what caps survival in this world.** Remove the damage of strikes and the same
  learner, same reward, same world gives about 6x the living ticks per death, 59% of worlds with
  a survivor, and 40% of individuals alive at year end. Groups then outlive one agent alone by
  about 1.6x (2,300 vs 1,433): huddling through winter pays, so the world does reward groups.
  Selfish agents that can kill do not get there.
- **Group reward removes the violence and brings out cooperation, but recovers only part of the
  gap.** Killing stops, huddling (82–83%) and gifts (~15x) appear, and living ticks per death
  double to quadruple. It stays below the harmless ceiling (776–1,261 vs ~2,300), mostly through
  thirst. A likely reason: with alpha = 1 an agent's own drinking is worth one eighth of its reward,
  and the critic is weakest here (explained variance 0.06–0.19), so individual upkeep is learned
  poorly. Untested.
- **The shared baseline is robust:** `s1` matches `s0`, and `s0` plateaus by 10M.
- **Not seen in any condition:** cooperative hunting of large prey (0–3 kills per evaluation).
- **Open questions:** why group reward loses agents to thirst (dose of alpha, critic, or wandering
  with the group); why harmless strikes persist (no cost, so no pressure to unlearn, or a signal);
  whether violence falls under kin reward or reproduction without fully shared reward.

Caveats: two seeds per condition, 10M agent-steps each, approximate sharing. The harmless ablation
changes the world, not the agents: it is a ceiling, not a treatment.

## Next

Options after the treatments (not yet chosen):
- **Alpha dose** (0.25, 0.5): how much shared reward is needed to stop the killing, and whether a
  partial dose keeps individual upkeep (thirst).
- **Centralized critic** (the other half of MAPPO): the critic is weakest under group reward.
- **Exact parameter sharing in `lifesim/ppo_multi.py`** (with the partner; changes `code_version`).
  The approximation has held so far (drift ≤ 0.00024 per update).
- **Reproduction (03)** with kin reward: relatedness-weighted alpha, the evolutionary version of
  the group reward that worked here.
