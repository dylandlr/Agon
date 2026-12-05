# 02 · Shared baseline: do selfish agents survive better with one shared policy?

| | |
| --- | --- |
| **Status** | Done: `s0` (10M, extended to 20M) and `s1` (10M), evaluated and analyzed. Treatments on this policy continue in [04](../04_conflict_and_group_reward/README.md) |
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
- `--alpha` and `--harmless-strikes` are the treatments of [04](../04_conflict_and_group_reward/README.md),
  which runs this script from its own folder.

## Decisions log

| Decision | Choice | Why | Made by |
| --- | --- | --- | --- |
| Next lever after 01 | Shared network before group reward or imitation | Fix the learner first so later incentive tests (alpha, kin reward) are compared against capable agents; keep own survival as the main line, since group reward builds prosociality in | Preston + Claude |
| Exact or approximate sharing | Approximate (weight merging), in this folder | No `lifesim/` change, so `code_version` and the partner's runs are untouched; if it works, build exact sharing in `ppo_multi.py` with the partner | Preston |
| First run length | `s0` to 10M agent-steps, extended to 20M with `--resume` | Results before the 17:30 partner meeting; 01 plateaued by ~4M and the solo agent got most of its gain by 3M, so 10M is a fair first comparison | Preston + Claude |
| Experiment number | 02; reproduction becomes 03 | Experiments are numbered in the order started | Claude |
| After `s0` | `s1` and `s0` to 20M here; group reward and harmless strikes as experiment 04, run the same night | `s0` showed the learner fixed and violence dominant, so incentive vs. conflict became the open question: a new question, so a new experiment | Preston + Claude |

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
python experiments/01_minimal_baseline/evaluate.py --exp-dir experiments/02_shared_baseline --runs s0 s1
python experiments/01_minimal_baseline/analyze.py --exp-dir experiments/02_shared_baseline --policies s0 s1
```

10M agent-steps take about 1 h 10 min here (2,300 agent-steps/s).

## Files

| Path | In git | Contents |
| --- | --- | --- |
| `README.md` | yes | This document |
| `train.py` | yes | 01's setup plus weight merging (`--share mean`); also 04's flags `--alpha`, `--harmless-strikes` |
| `results/<run>/history.json` | yes | Arguments and one row per 10 updates, with `param_spread`; `s0` (20M) and `s1` (10M) |
| `results/eval.json`, `results/analysis_a8.json` | yes | Held-out evaluation and diagnostics of `s0` (at 20M; its 10M numbers are in git history at `9d19d73`) and `s1` (scripts in 01) |
| `runs/<run>/` | no | Checkpoints and raw logs |

## Results

### s0, 10M agent-steps (2026-10-27)

(Numbers in this section are `s0` at 10M; `results/eval.json` now holds it at 20M, see the next section.)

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

### s1 and s0 to 20M (overnight 2026-10-27 → 28)

Verified from outputs: `s1` ended at update 1220 of 1220, 9,994,240 agent-steps, 122 rows; `s0`
resumed to update 2441, 19,996,672 agent-steps, 245 rows. `param_spread` at most 0.00022 / 0.00021.

| Held-out (stochastic) | `s0` at 10M | `s0` at 20M | `s1` (10M) |
| --- | --- | --- | --- |
| Living ticks per death (all living ticks / all deaths; range over individuals) | 366 (234–501) | 386 (243–596) | 319 (200–426) |
| Mean age at death | 317 | 313 | 283 |
| Worlds with a survivor at year end | 16% | 22% | 16% |
| Deaths by violence / thirst | 55% / 14% | 60% / 10% | 52% / 16% |
| Strikes on agents per 1,000 agent-ticks | 14.4 | 14.3 | 15.6 |
| Winter huddling | 0% | 15% | 0% |
| Critic explained variance | 0.21 | 0.30 | 0.25 |

- **`s1` reproduces `s0`:** violence over half of deaths, strikers healthier than their victims
  (0.64 vs 0.60; `s0` at 20M 0.80 vs 0.56), 70% of time at water, thirst deaths low.
- **No gain from the second 10M:** in training, mean age at death 343 from 15M to 20M against 331
  from 5M to 10M, violence 59% of deaths.
- Greedy play is worse than sampling (lifespan 236 / 217).

The conclusion of `s0` holds on two seeds: sharing fixes the learner, and violence is what is left.
[04](../04_conflict_and_group_reward/README.md) tests the two explanations: the incentive (group
reward) and the conflict itself (harmless strikes).

## Next

Continued in [04 Conflict and group reward](../04_conflict_and_group_reward/README.md), which uses
`s0`/`s1` as its baseline. Still open from here: exact parameter sharing in `lifesim/ppo_multi.py`
(with the partner; changes `code_version`). The approximation has held so far (drift ≤ 0.00024 per
update in every run).
