# Project status: Agon: Eos (as of 2026-11-09, corrected 2026-12-01, 05 added 2026-12-02 to 04; experiments frozen 2026-12-04 for the paper)

Written to inform the literature survey and the status write-up. It covers what has changed since
the proposal (`Project Proposal.pdf`, Dylan De La Rosa and Preston Piercey), which experiments have
run, where their outputs live, and what else from the work so far matters for the write-up. Every
number below comes from a committed README or results file in `experiments/`; the per-experiment
READMEs have the full tables, settings and decisions.

## Summary

The α = 0 baseline the proposal planned as its first result has run, and it did not produce the
expected stable surviving set: independent PPO agents rewarded for their own survival learn to
drink, then plateau far below a single agent alone in the same world, because they disperse and
kill each other at the water. Sharing one policy across agents fixed the learning failure (every
agent learns, survival is even) but not survival: violence rose to over half of deaths. Two
follow-ups separate the causes: with strikes made harmless, the same learner survives about 6x
longer and groups outlive a lone agent (the world rewards groups); with a fully shared group reward
(α = 1), violence nearly disappears and survival is 2–4x the selfish baseline, still short of the
no-violence ceiling. Huddling and gifts rise, but they also rise for selfish agents with harmless
strikes, so they are not evidence for group reward specifically. That is early support for the proposal's hypothesis that social reward
increases survival and global reward, on a simplified world, two seeds. Experiment 05 fills in
α = 0.25, 0.5, 0.75 on three seeds: violence falls mostly by 0.25, every α > 0 run outlives every
α = 0 run, and survival peaks at α = 0.5–0.75; the dip at α = 1 narrows with twice the training but does not close.

## The proposal in brief

- **Question:** how does the weight an agent puts on the group's reward change cooperation, group
  survival and collective strategy? Training reward r̃ᵢ = (1 − α)·rᵢ + α·mean(r), α ∈ {0, ½, 1}.
- **Hypothesis:** individual actions without social reward create a surviving set of agents; with
  social reward, the number of surviving agents and the global reward increase.
- **Environment:** Agon: Eos, a partially observable stochastic game in JAX; 32 × 32 for testing
  (64 × 64 default); 11 × 11 view; 42 actions in six groups plus messages; animals, predators
  deterred by neighbors, large prey that pay off for two hunters, fire, weather, heritable traits.
- **Reward:** +0.01 alive, −1 death, health lost × pain aversion, novelty and touch bonuses; six
  proposed moral sentiments (empathy, kin care, envy, guilt, reciprocity, vengefulness).
- **Learner:** one recurrent policy per agent (conv encoder + GRU), independent PPO (IPPO);
  γ = 0.997, GAE λ = 0.95, clip 0.2, entropy 0.005; learning rate scaled per agent by a gene;
  PureJaxRL-style JAX training.
- **Baselines and measures:** random and a scripted forager with full map knowledge; compare group
  survival (agents alive, mean lifespan), global reward, and cooperative behaviors (predator
  deterrence, group hunting, food sharing, violence).
- **Plan:** MVP baseline (Oct 6–19): α = 0 with 3 seeds on Grace, curves against baselines, a
  playback. Project goal (Oct 20 – Nov 16): α ∈ {0, 0.5, 1}, with and without social learning,
  normal vs. scarce food (40%), 64 × 64 vs. 32 × 32; core experiment 3 α × 2 food × 3 seeds = 18
  runs. Stretch: LLM-as-planner integration; behavioral analysis from replays.
- **Compute:** TAMU HPRC Grace (A100s), Colab and local GPUs for development.

## What has changed since the proposal, and why

| Area | Proposal | Now | Why (decided in) |
| --- | --- | --- | --- |
| Starting world | The full Agon: Eos design | A **minimal world** (`minimal_env_config` in `01_minimal_baseline/train.py`): classic 32 × 32 world, 8 agents, one 40-day year per episode; sleep, minerals, extra fauna, bees and termites, byproducts and the living-world layers off. Food, water, cold, disease, prey, predators, huddling, fire, messages, touch, gifts and strikes kept | The full society design stacks many layers on the learner and no multi-agent configuration had been shown to train; test the smallest setting where the question still means something, then add one layer at a time (01) |
| Environment size | 11 × 11 × 26 view + 198 personal values; 42 actions | The code base grew: 8,298 observation values per agent (11 × 11 × 61 view plus personal state), 84 actions, 4 × 32-symbol messages | Partner's development of the environment after the proposal |
| Reward | Survival terms plus novelty and touch; moral sentiments proposed | **Own survival only**: +0.01 alive, −1 death, plus potential-based shaping on felt well-being (Ng, Harada & Russell 1999); every channel through which others' fortunes enter one's reward set to zero (care weights, heartache, attachment) | So that any cooperation is learned, not paid for (01) |
| Learner | IPPO, conv encoder, per-agent learning-rate gene | IPPO in 01 with an **MLP encoder** and the same learning rate for everyone; then **approximate parameter sharing** (02, 04): agents' weights and Adam moments averaged after every PPO update | MLP is faster on our GPU (1,763 vs 1,352 agent-steps/s); the gene is a confound. Sharing because diagnostics showed most of 01's eight networks never learned (02) |
| α values | 0, 0.5, 1 | 0, 0.25, 0.5, 0.75 and 1 run | The extreme first, to see whether shared reward changes anything (04); then the doses between (05) |
| Food and world size conditions | Normal vs. 40% food; 32 × 32 vs. 64 × 64 | Not run; normal food, 32 × 32 only | The baseline had to work first: food did not limit survival (water access and violence did) |
| Social learning (imitation) | With and without | Not run | Parameter sharing already spreads skills; imitation is less informative now (04) |
| Seeds | 3 per condition | 3 for 01 and for every α in 05 (0–1, 10M), and for α 0.5 and 1 at 20M; 2 for 02 and 04's harmless strikes | Overnight compute on one GPU |
| Added experiments | — | One-agent control; behavior diagnostics; harmless-strike ablation | To find why the baseline plateaued and how much violence costs |
| Evaluation | Training curves vs. baselines | Plus held-out evaluation on 32 worlds never seen in training (seed 12345), with living ticks per death as the main survival measure | Training statistics are not comparable with baseline runs; mean lifespan ignores survivors (01, 04) |
| Reproduction and steady-state societies | Not in the core plan (heritable traits only) | Planned as experiment 03, after a stronger baseline | Preston's longer-term goal: bands with births that reach a steady, cooperative state; deferred because the baseline did not sustain a population (01) |
| Compute | Grace (A100) | A local GTX 1660 Ti Max-Q under WSL2 (about 4 GB usable), 10–20M agent-steps per run, about 2,300 agent-steps/s with sharing | Available and fast enough for 10M runs overnight; Grace remains available for the full design |
| Timeline | MVP by Oct 19; core experiment by Nov 16 | MVP baseline done Oct 20–27 (one week late); follow-ups Oct 27–28; core 18-run grid not started | The baseline's failure changed the order: learner and conflict first |

Unchanged: the world's code (`lifesim/`, `code_version` `32b65fbbdc97` throughout; all changes
live in `experiments/`), γ = 0.997 and the other PPO settings, the random and scripted baselines,
the measures (survival, global reward, deterrence, hunting, gifts, violence), and the counters the
proposal named.

## Experiments run

| # | Experiment | Question | Runs | Status |
| --- | --- | --- | --- | --- |
| 01 | [Minimal baseline](01_minimal_baseline/README.md) | Does IPPO with own-survival reward learn to survive, and does cooperation appear? | `s0`–`s2` (20M agent-steps each), `solo_s0` (1 agent, 10M) | Done |
| 02 | [Shared baseline](02_shared_baseline/README.md) | Do selfish agents survive better with one shared policy? | `s0` (10M, extended to 20M), `s1` (10M) | Done |
| 03 | Reproduction | Can bands with births reach a steady-state, collaborative society? | — | Planned |
| 04 | [Conflict and group reward](04_conflict_and_group_reward/README.md) | What caps survival on the shared policy: the selfish incentive or the conflict itself? | `alpha1_s0`, `alpha1_s1`, `harmless_s0`, `harmless_s1` (10M each) | Done |
| 05 | [Alpha dose](05_alpha_dose/README.md) | How does a partial dose of group reward change striking and survival? (tables in its README) | `alpha025/050/075_s0`–`_s2`, `alpha100_s2`, `alpha000_s0`, `alpha000_s2` (10M each); `alpha050_s0`–`s2_20m`, `alpha100_s0`–`s2_20m` | Done |

Held-out results (32 worlds, seed 12345, stochastic play). Living ticks per death counts the time
of survivors as well as the dead; global reward is all agents' own base reward before α mixing,
per world-day.

| | Random | Scripted | 01 IPPO (3 seeds) | 02 shared (2) | 04 group reward α = 1 (2) | 04 harmless strikes (2) |
| --- | --- | --- | --- | --- | --- | --- |
| Living ticks per death | 190 | 1,171 | 294 / 442 / 385 | 386 / 319 | 773 / 1,255 | 2,219 / 2,331 |
| Mean age at death | 206 | 831 | 276 / 351 / 337 | 313 / 283 | 669 / 828 | 1,042 / 1,120 |
| Worlds with a survivor at year end | 0% | 41% | 9% / 38% / 19% | 22% / 16% | 16% / 41% | 59% / 59% |
| Global reward per world-day | −2.50 | 0.48 | −0.74 / −0.38 / −0.48 | −0.50 / −0.72 | 0.07 / 0.31 | 0.77 / 0.63 |
| Deaths by violence | 16% | 0% | 36% / 24% / 29% | 60% / 52% | 1% / 0% | 0% (by design) |
| Predators deterred per 1,000 agent-ticks | 0.80 | 1.29 | 0.36 / 0.26 / 0.30 | 0.49 / 0.43 | 0.94 / 1.45 | 0.75 / 0.65 |
| Winter huddling | | | ~0 | 15% / 0% | 83% / 82% | 88% / 87% |

One agent alone, same learner and world (`solo_s0`): 1,433 living ticks per death. Scripted
forager alone: 570. 02's `s0` here is at 20M; at 10M it was 366 living ticks per death.

## Key findings so far

1. **Independent learners plateau (01).** Lifespan rises from random level to about 370 in the
   first ~4M agent-steps, then stays at 330–440, about half the scripted forager's, across three
   seeds. Most of the gain is learning to drink.
2. **The world is survivable and rewards groups (01).** The same learner alone reaches 1,433 living
   ticks per death, above the scripted forager; the scripted forager lives twice as long in a group
   as alone (1,171 vs 570) with no cooperation. So the plateau comes from the other agents.
3. **Selfish independent learners disperse and fight (01).** Time near others falls below random
   (0.36–0.39 vs 0.73); violence doubles to about 30% of deaths and strikes become more lethal
   rather than more frequent; victims are weaker than strikers. A few networks hold the water
   camp and survive (up to ~940 living ticks per death), the rest never learn to drink (as low as
   161): independent learners lock in early winners.
4. **Parameter sharing fixes the learning failure, not survival (02).** Every agent drinks (81
   drinks per life vs 43–55), thirst deaths fall by two thirds, and survival is even across
   individuals; but the shared selfish policy kills at the camp (violence 52–60% of deaths), so
   survival stays in 01's range. No gain from 10M to 20M.
5. **Violence is what caps survival (04).** With harmless strikes, the same learner, reward and
   world give about 6x the living ticks per death, 59% of worlds with a survivor and 40% of agents
   alive at year end; groups then outlive a lone agent by about 1.6x.
6. **Group reward nearly stops the killing and recovers part of the survival gap (04).** At α = 1 violence is
   0–1% of deaths, winter huddling 82–83%, gifts about 15x, predator deterrence 2–3x 02's
   (0.94 in one seed, near random's 0.80), global reward positive; living ticks per death 2–4x the
   selfish baseline but below the harmless ceiling. Thirst is 57% of deaths in one seed, 25% in the
   other. Huddling (87–88%) and gifts (0.5–0.7 per 1,000) are also high with harmless strikes and
   selfish reward, so they may come from living together peacefully rather than from group reward.
7. **Not seen anywhere:** sustained cooperative hunting of large prey (0–3 kills per evaluation),
   though the world makes two hunters much faster than one.
8. **Policies depend on their randomness:** greedy (most likely action) play is worse than sampling
   in every condition; in 01 it is no better than random (lifespan 187–212).
9. **A partial dose of group reward is enough (05, 3 seeds, 10M).** Living ticks per death by α
   (seed means): 0 → 310, 0.25 → 1,105, 0.5 → 1,735, 0.75 → 1,454, 1 → 956. Strikes per 1,000
   agent-ticks fall 17.5 → 3.3 → 1.0 → 0.3 → 0.3, violence 57% → 17% → 5% → under 1%. 0.5 beats 0.25
   and 1 by more than the seed range; 0.5 and 0.75 cannot be separated. Extending α = 0.5 and 1 to
   20M (3 seeds each): α = 1 rose 956 → 1,270 (thirst deaths 42% → 19%), α = 0.5 rose 1,735 → 1,955;
   no α = 1 run reached α = 0.5's 20M range, so the dip at α = 1 is partly slower learning and partly
   lasting.

Against the proposal's hypothesis: part one (a surviving set under α = 0) did not hold as stated;
only a few agents survive, in a minority of worlds. Part two (social reward increases survival and
global reward) is supported at every α > 0 on three seeds (05), most strongly at α = 0.5–0.75.

## Where outputs live

All paths relative to the repo root, branch `minimal-baseline`. Results (`results/`) are in git;
checkpoints and raw logs (`runs/`) are git-ignored and exist only on Preston's machine.

| Experiment | In git | Not in git (`runs/`) |
| --- | --- | --- |
| 01 | `experiments/01_minimal_baseline/`: `README.md`; `train.py`, `evaluate.py`, `analyze.py`, `playback.py`; `results/baselines.json` (random, scripted), `results/<run>/history.json` (`s0`–`s2`, `solo_s0`), `results/eval.json` (held-out), `results/analysis_a8.json`, `results/analysis_a1.json` (diagnostics) | 408 MB: `runs/<run>/checkpoint.pkl` and `train.log`; `runs/s1/playback.html` (8-day replay of `s1`); evaluation and analysis logs |
| 02 | `experiments/02_shared_baseline/`: `README.md`; `train.py` (sharing, plus 04's flags); `results/s0/`, `results/s1/` histories; `results/eval.json`, `results/analysis_a8.json` | 240 MB: `runs/s0/`, `runs/s1/` |
| 04 | `experiments/04_conflict_and_group_reward/`: `README.md`; `train.py` (runs 02's script); `results/<run>/history.json` for the four runs; `results/eval.json`, `results/analysis_a8.json` | 480 MB: `runs/<run>/`; `runs/overnight.sh` and its log |
| 05 | `experiments/05_alpha_dose/`: `README.md`; `train.py` (runs 02's script); `results/<run>/history.json` for the eighteen runs; `results/eval.json`, `results/analysis_a8.json` (all nights) | 2.2 GB: `runs/<run>/`; `runs/overnight*.sh`, `afternoon*.sh`, `resume.sh`, `pause.sh` and their logs |
| Index | `experiments/README.md` (conventions and index), `experiments/TEMPLATE.md`, this file | |

Each `history.json` stores the run's arguments and one row per 10 updates (survival, deaths by
cause, cooperation counters, strikes, entropy, and for 02/04 `param_spread`). Both evaluation
scripts take `--exp-dir` to read another experiment's runs. Commits: `74491f4` (01 setup) through
the one adding this file; everything after `74491f4` is not yet pushed (see Admin).

## Notes for the methods and results write-up

- **IPPO vs. MAPPO.** 01 is IPPO (de Witt et al. 2020): one network and one critic per agent, each
  on its own data. MAPPO (Yu et al. 2022) adds parameter sharing and a centralized critic. 02 and
  04 approximate the first half only: every agent trains 16 local Adam steps on its own experience
  per update, then weights and Adam moments are averaged. Measured drift between agents within an
  update stayed ≤ 0.00024 per weight in every run, so it behaves close to true sharing. The critic
  is still local (no centralized critic).
- **Group reward on a shared policy is close to a fully cooperative team reward, with one
  exception.** At α = 1 all agents get the same per-tick reward, but an agent's return ends at its
  own death (`agent_done` in `ppo_multi.py`), so dying forfeits future group reward and what happens
  to the group afterwards is not credited. Why one seed loses many agents to thirst is untested. The
  critic is weak in both 04 conditions (explained variance 0.06–0.19 with group reward, 0.11–0.16
  with harmless strikes, against 0.20–0.33 in 01 and 0.45 alone).
- **The harmless-strike run is an ablation of the world, not a treatment**: strikes on agents still
  happen (agents strike constantly, ~90 per 1,000 agent-ticks) but deal no damage. It gives a
  ceiling for any intervention against violence.
- **Evaluation protocol:** 32 held-out worlds (seed 12345), one year each, each run playing its own
  trained population, stochastic and greedy modes. Living ticks per death is preferred to mean age
  at death (which leaves out survivors) and to the survival score per world-day, which is
  normalized by the time anyone is alive and so ranks 01's trained policies (0.80–0.85) below
  random (1.25).
- **Statistics:** 2–3 seeds per condition, 32 evaluation worlds; differences inside 01's seed range
  (for example worlds with a survivor, 9–38%) should not be read as effects. CPU and GPU runs of the
  same policy diverge slowly over a year (scripted: 14% vs 18% surviving), within sampling noise.
- **Verification:** every run was checked from its outputs (final update count, agent-steps,
  history rows, finite checkpoint, normal-exit line), not from timing.
- **Training length:** 01 plateaued by ~4M agent-steps; 10M was used for 02 and 04, and extending
  02 to 20M changed nothing. The proposal's full experiments assumed far longer runs on Grace.

## Open questions and candidate next steps

- **Alpha dose:** done in 05 on three seeds, with α = 0.5 and 1 at 20M. Open: whether the α = 1 gap
  closes with much longer training, and whether a centralized critic closes it.
- **Centralized critic** (the other half of MAPPO), for the weak critic under group reward.
- **Exact parameter sharing in `lifesim/ppo_multi.py`**, with the partner (changes `code_version`).
- **Reproduction (03)** with kin reward (relatedness-weighted α, Hamilton's rule), toward a
  steady-state society.
- **The proposal's remaining conditions:** scarce food, 64 × 64 worlds, imitation, a third seed.
- **Puzzles:** thirst under group reward; persistent harmless striking (no cost, or a signal); no
  large-prey hunting in any condition.

## Literature areas the results touch

Starting points to check, not verified citations. Several are already in the proposal's
references (marked *).

- **Independent vs. shared-parameter and centralized learners in MARL:** de Witt et al. 2020 (IPPO)*;
  Yu et al. 2022 (MAPPO)*; Gupta, Egorov & Kochenderfer 2017 (parameter sharing); Terry et al.
  2020 (revisiting parameter sharing); Christianos et al. 2021 (selective parameter sharing).
- **Credit assignment under team reward** (relevant to α = 1's thirst deaths): Foerster et al.
  2018 (COMA, counterfactual baselines); Sunehag et al. 2018 (VDN, the "lazy agent" problem);
  Rashid et al. 2018 (QMIX); Wolpert & Tumer (difference rewards).
- **Social dilemmas, conflict over resources and prosocial reward:** Leibo et al. 2017*; Perolat et
  al. 2017*; Hughes et al. 2018*; Peysakhovich & Lerer 2018 (prosocial agents in stag hunts);
  McKee et al. 2020 (social value orientation in mixed-motive RL); Jaques et al. 2019*;
  Leibo et al. 2021 (Melting Pot)*.
- **Kin selection and the evolution of cooperation** (for 03): Hamilton 1964; Axelrod & Hamilton
  1981; Epstein & Axtell 1996 (Sugarscape)*.
- **Reward shaping:** Ng, Harada & Russell 1999 (potential-based shaping, used in our reward).
- **Open-ended multi-agent survival environments:** Suarez et al. 2019 (Neural MMO)*; Baker et al.
  2020 (emergent tool use from multi-agent autocurricula).
- **Social learning:** Ndousse et al. 2021*; Bhoopchand et al. 2023* (for the imitation condition).

## Project admin

- **Unpushed commits:** everything on `minimal-baseline` after `74491f4` (01's results through
  this file); the GitHub
  "Main Protection" ruleset targets all branches (`~ALL`) and requires approvals, which blocks
  pushes. The partner needs to retarget it to the default branch and lower approvals to 1.
- **GPU:** under WSL2 the GPU occasionally disappears (`nvidia-smi` fails, JAX falls back to the
  CPU); `wsl --shutdown` from Windows restores it.
- **The proposal PDF** is in the repo root, untracked.
