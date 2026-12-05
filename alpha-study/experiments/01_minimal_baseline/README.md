# 01 · Minimal baseline: does it learn to survive, and does cooperation appear?

| | |
| --- | --- |
| **Status** | Done: seeds `s0`–`s2` (20M agent-steps each), held-out evaluation, and diagnostics (one-agent control, behavior analysis, playback). Next: a stronger baseline ([02](../02_shared_baseline/README.md)) before reproduction (03) |
| **Branch** | `minimal-baseline` (from `ecology` at `94d678a`) |
| **Code version** | `32b65fbbdc97` (`lifesim.presets.code_version()`; unchanged by this experiment) |
| **Hardware** | GTX 1660 Ti Max-Q (6 GB; about 4 GB usable under WSL2), JAX 0.11.2 + CUDA 12 |
| **Owner** | Preston |

## Question

The full society design (the `society30` preset) layers reproduction, sleep-gated learning, a
world model, imitation, given skills, a living ecology and disposition-weighted social rewards on
top of the learner at once, and no multi-agent configuration has yet been shown to train. Before
adding any of that, we test the smallest setting where the research question still means something:

1. **Does it learn?** Do independent recurrent PPO agents, rewarded only for their own survival,
   learn to live clearly longer than random agents, and approach or exceed a scripted forager?
2. **Does cooperation appear?** With nothing in the reward for acts toward others, do behaviors
   that need or benefit from others (group hunting, standing together against predators,
   huddling in winter) show up because they keep the learner alive?

If (1) fails here, it will fail in the full design too, and the problem is in the learner or the
world's balance, not the social layers. If (1) passes, the later experiments add one layer at a
time and attribute changes to it.

## Setup

Everything is defined in `train.py` (`minimal_env_config`, `minimal_ma_config`), with a comment on
each departure from the defaults.

### World
- **Classic world** on a **32 × 32** map: grass, forest, rock and water terrain, Markov
  weather (rain, drought, cold snaps, heat waves), seasons, day and night. At 30-minute ticks a
  cell is 2 km.
- **8 agents**, one network each, starting as a band within 3 cells of each other near water.
  No reproduction: the same 8 individuals per episode.
- **Episodes** last one compressed year: 40 days, 1,920 ticks, with winter in the last 10 days.
  A world restarts at year end or when everyone has died.
- **Kept** (everything that makes another agent useful): food, water and cold; disease
  (raw meat, water, contact); falls and injury; small prey; large prey that need two or more
  hunters striking in the same tick; predators that won't attack an agent with a neighbor;
  huddling for warmth; fire physics (sparks, lightning, cooking); 4 × 32-symbol messages, which
  cost energy; touch; gifts (dropping food); striking other agents.
- **Turned off** to simplify:

| Setting | Value | Why |
| --- | --- | --- |
| `sleep_pressure` | 0 | No sleep need, so SLEEP is never available. Sleep also gates learning in the default trainer, which this experiment doesn't use. |
| `mineral_abundance` | 0 | No minerals or metals; fewer things to select, carry and place. |
| `fauna_diversity` | False | One species per animal group (small prey, large prey, predator). |
| `hive_density`, `mound_density` | 0 | No bees or termites: no honey, grubs or stings. |
| `byproducts` | False | No hides, bones, feathers, leaf litter or fiber. |
| living-world features | off | No biomes, moving weather, plant ecology, camp fouling, caves or "downed" state. |

### Reward: own survival only
`reward_mode="survival"`: +0.01 per tick alive, −1 on death, plus `γ·W(after) − W(before)`,
where W is felt well-being from the agent's own body (health weighted by pain aversion, food,
water, energy, warmth, calm). This is potential-based shaping (Ng, Harada & Russell 1999): any
loop of actions that ends where it started earns about zero, so the shaping can't be farmed.

Every channel through which another agent's fortunes reach one's own reward is zeroed:

| Setting | Value | What it would have done |
| --- | --- | --- |
| `care_empathy`, `care_kin`, `care_reciprocity`, `care_revenge`, `care_sadism`, `care_attachment` | 0 | Feel visible others' gains and losses, weighted by inherited dispositions |
| `care_inequity` | 0 | Envy and guilt over well-being gaps |
| `saint_rate` | 0 | The rare agent born selfless toward everyone |
| `heartache_empathy`, `heartache_grief` | 0 | Seeing wounds or losing an attached companion raises stress, and calm is part of well-being |
| `attach_absence`, `attach_calm` | 0 | Stress from missing attached companions, and calm from their company |

**Kept on purpose:** loneliness raises stress and company eases it, for agents in general rather
than particular ones. This is the body's response to company, one of the physical reasons staying
together can pay off, alongside predator deterrence and huddling. It is world physics, not a reward
for social acts. Verified: over 300 random ticks the social reward term is exactly 0.

### Learner
Plain recurrent PPO, one GRU actor-critic per individual, all running in parallel over 8
replica worlds (`lifesim/ppo_multi.py`):

| Setting | Value | Why |
| --- | --- | --- |
| `sleep_learning` | False | Plain PPO on every rollout. Required: without sleep, the default trainer would wait forever for sleep before learning. |
| `imitation_coef` | 0 | No social learning; isolates individual RL. |
| `world_model` | False | No imagined rollouts. |
| `per_agent_lr` | False | Same learning rate for everyone; the default scales it per agent by a gene. |
| `alpha` | 0 | Selfish: each agent trains on its own reward. |
| `gamma` | 0.997 | Default; a horizon of about 330 ticks (about 7 days). |
| `encoder` | mlp | Fastest on this GPU (1,763 vs 1,352 agent-steps/s for conv). |
| `num_worlds` | 8 | 16 runs out of the GPU's memory; 4 → 8 gave only 1.16×, so more would add little. |
| rollout, epochs, minibatches, lr, clip, entropy | 128, 4, 4, 3e-4, 0.2, 0.005 | Defaults. The learning rate is constant, so a run can be extended with `--resume`. |

**Budget:** 20M agent-steps is 2.5M per individual network, about 40 world-years per replica,
roughly 3.5 hours. It's checkpointed every 50 updates (about 410k steps); stop early or extend
with `--resume`.

## Decisions log

| Decision | Choice | Why | Made by |
| --- | --- | --- | --- |
| Agents per world | 8 | More encounters, so more chances to cooperate; the world's animal densities are tuned for 8 on 32 × 32; comparable with the project's baselines | Preston |
| Reward | Own survival only | Nothing pays for social acts, so any cooperation is learned | Preston |
| Social stress channels | Off (except loneliness and buffering) | They would bring others' suffering into one's reward through stress | Claude, agreed |
| Make the world easier first? | **No** | The random (206 ticks) to scripted (831 ticks) gap is wide enough to show learning; the shaping reward is dense; retuning the balance now would mean revalidating it later and would part ways with the world used in the partner's experiments. The difficulty dials (`--scarcity`, predators, disease) are the fallback if nothing is learned. | Claude, agreed |
| Code location | `experiments/01_minimal_baseline/` | One self-contained folder; doesn't touch `code_version` | Preston + Claude |
| Training length | 20M agent-steps | Phase 1 needed about 5M on one shared network; here each of the 8 networks gets one eighth of the data | Claude |
| Reproduction (now 03) before or after a stronger baseline? | **After** | Three seeds plateau far below what a society needs; improve individual survival first | Preston |
| Shared network across agents | Open to it | Matches how the agents were meant to relate; the diagnostics point to it | Preston |
| Easier world | Acceptable if needed | Must remain genuine survival, not trivial; difficulty can be raised again later | Preston |
| One-agent control | 1 agent, 64 worlds, 10M agent-steps, seed 0 (`solo_s0`) | Same 64 streams per update as the 8-agent runs; 10M covers 4x the per-network experience of an 8-agent run, and its curve shows the matched point | Claude |

## Reference policies

Same world, 32 worlds never seen in training (seed 12345), one year each. From
`results/baselines.json`:

| Policy | Mean lifespan (ticks) | Alive at year end | Worlds with a survivor at year end | Survival score per world-day | Time near others | Large prey kills | Main causes of death |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 206 | 0% | 0% | 1.25 | 0.73 | 0 | thirst 143, violence 40 |
| Scripted forager | 831 | 18.4% | 40.6% | 2.52 | 0.94 | 0 | thirst 96, injury 43, falls 28 |

- **Random** picks a uniformly random valid action each tick. It is the floor.
- **Scripted forager** sees the whole map and follows fixed priorities: flee predators, drink
  when below 50% water, eat, rest at night, gather, seek forest when cold. It never cooperates and
  is not optimal: it walks across rock, ignores injury, and waits too long to head for water. It is
  a reference point, not a ceiling.

**Reading the cooperation measures:** "time near others" is already high for random agents (0.73),
because the band starts together. On its own it is not evidence of cooperation; it counts only if
it rises above random and agents stay together after their starting area runs out of food. The
cleanest signal is **large prey kills**, which need two hunters striking the same animal in the same
tick, and which neither reference policy ever achieves.

## Success criteria

- **Learns (main result):** mean lifespan rises clearly and keeps rising, well above random's
  206, and thirst's share of deaths falls. Reaching the scripted forager's 831 ticks or 18% alive
  at year end is a strong result.
- **Cooperation (exploratory):** any of these, sustained over training:
  - large prey kills above 0
  - predator attacks deterred by a neighbor, per 1,000 agent-ticks, above random's 0.80
  - winter huddling share rising
  - time near others above 0.73 later in episodes
- **Failure modes to watch:** entropy collapsing early (premature commitment to one action); lifespan
  flat after about 5M steps; deaths dominated by violence (agents learn to hit each other).

## How to run

```bash
source .venv/bin/activate                                          # from the repo root
python experiments/01_minimal_baseline/train.py --baselines        # writes results/baselines.json (~3 min)
python experiments/01_minimal_baseline/train.py --run-name s0      # 20M agent-steps (~3.5 h on the 1660 Ti)
python experiments/01_minimal_baseline/train.py --run-name s0 --resume --agent-steps 3e7   # extend
tail -f experiments/01_minimal_baseline/runs/s0/train.log          # progress: one JSON line per 10 updates
python experiments/01_minimal_baseline/evaluate.py                 # held-out evaluation of s0-s2 (~5 min)
python experiments/01_minimal_baseline/train.py --agents 1 --worlds 64 --agent-steps 1e7 --run-name solo_s0   # one-agent control (~1.75 h)
python experiments/01_minimal_baseline/analyze.py                  # behavior diagnostics, 8 agents (CPU, ~30 min)
python experiments/01_minimal_baseline/analyze.py --agents 1 --worlds 256 --policies solo_s0 random scripted
python experiments/01_minimal_baseline/playback.py --run s1 --days 8   # runs/s1/playback.html (open in a browser)
```

Seeds: `--seed 1 --run-name s1`, and so on. A run refuses to resume if the code version, agents,
grid, worlds, rollout length, encoder, alpha, scarcity or seed has changed.

## Files

| Path | In git | Contents |
| --- | --- | --- |
| `README.md` | yes | This document: design, decisions, results |
| `train.py` | yes | Config and training loop; `--baselines` for the reference policies |
| `results/baselines.json` | yes | Random and scripted measures |
| `results/<run>/history.json` | yes | Arguments and one row of measures per 10 updates (small) |
| `evaluate.py` | yes | Held-out evaluation of final checkpoints on the baselines' worlds |
| `results/eval.json` | yes | Held-out measures per run and mode, beside `baselines.json` |
| `analyze.py` | yes | Behavior diagnostics: actions, per-agent survival, thirst deaths, strikes, map, critic |
| `results/analysis_a8.json`, `analysis_a1.json` | yes | Diagnostics for 8 agents (s0-s2, random, scripted) and 1 agent (solo_s0, random, scripted) |
| `playback.py` | yes | Wraps `scripts/export_playback.py` so it plays this experiment's world |
| `runs/<run>/playback.html` | no | Recorded playback (about 5 MB) |
| `runs/<run>/checkpoint.pkl`, `train.log` | no | Network weights and optimizer state (large), raw log |

## Results

### `s0` (seed 0, 20M agent-steps, about 3.5 h at 1,584 agent-steps/s)

Training statistics from `results/s0/history.json`: each row averages 25 log lines (about 2M
agent-steps); shares of deaths are over all deaths in the window.

| Agent-steps | Mean lifespan | Alive at year end | Worlds with survivor at year end | Thirst share of deaths | Violence share of deaths | Strikes on agents / 1k | Time near others | Deterred / 1k | Large prey kills | Entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.08M (first log) | 197 | – | – | 57% | 15% | 15.5 | 0.71 | 0.71 | 0 | 2.43 |
| 0.1–2.0M | 313 | 1.3% | 11% | 56% | 15% | 8.9 | 0.39 | 0.37 | 5 | 1.18 |
| 2.1–4.1M | 373 | 3.1% | 21% | 51% | 20% | 6.8 | 0.34 | 0.23 | 8 | 0.95 |
| 4.2–6.1M | 355 | 2.4% | 17% | 47% | 21% | 7.3 | 0.39 | 0.30 | 7 | 0.93 |
| 6.2–8.2M | 392 | 2.8% | 20% | 46% | 23% | 7.2 | 0.40 | 0.25 | 8 | 0.80 |
| 8.3–10.2M | 367 | 2.8% | 19% | 39% | 27% | 8.3 | 0.41 | 0.28 | 8 | 0.73 |
| 10.3–12.3M | 372 | 3.0% | 23% | 39% | 29% | 8.6 | 0.39 | 0.29 | 6 | 0.70 |
| 12.4–14.3M | 355 | 3.3% | 23% | 39% | 29% | 8.4 | 0.36 | 0.23 | 7 | 0.67 |
| 14.4–16.4M | 368 | 3.4% | 23% | 38% | 32% | 8.6 | 0.37 | 0.22 | 8 | 0.73 |
| 16.5–18.4M | 329 | 2.8% | 19% | 39% | 33% | 10.3 | 0.33 | 0.28 | 17 | 0.68 |
| 18.5–20.0M | 341 | 2.5% | 20% | 39% | 32% | 9.4 | 0.35 | 0.24 | 12 | 0.72 |

Over the whole run there were 16,235 deaths: thirst 44%, violence 25%, cold 10%, predation 8%,
injury 6%, everything else 2% or less. There were 86 large prey kills in total, and the highest
winter huddling share in any window was 0.11.

**Reading (one seed, training statistics; provisional):**
- **It learns, then plateaus.** Lifespan rose from random level (197) to about 370 within the
  first ~4M steps and stayed at 330–390 after that, well short of the scripted forager's 831.
  About 20% of worlds keep someone alive to year end, against the scripted forager's 41%. Most of
  the gain is learning to drink: thirst fell from 57% to 39% of deaths. More steps alone are
  unlikely to help; the next gains need a change in the setup.
- **Agents disperse.** Time near others fell from 0.71 to 0.33–0.41 in the first 2M steps and
  stayed below random (0.73). Neighbor deterrence and huddling are below random or near zero. With
  a selfish reward, spreading out to avoid competition for food beats the safety of company.
- **Violence grows.** Violence went from 15% to about a third of deaths. Strikes on other agents
  first fell well below random (15.5 → 6.8 per 1,000), then climbed back to 9–10 while deaths from
  them rose. That pattern suggests that later in training, strikes are aimed and finish people off,
  rather than being random flailing. Whether this is competition (removing rivals near food or
  water) is untested.
- **Cooperation does not appear.** Large prey kills are sporadic (about 7 per 2M steps, never
  sustained), and nothing else indicates group behavior.
- **Exploration settled, not collapsed:** entropy fell from 2.4 to about 0.7 and held there.

**Caveats:** one seed; training statistics from a stochastic policy on training worlds, not a
held-out evaluation, so the numbers are not yet strictly comparable with `baselines.json`.

### Seeds `s0`–`s2` compared

`s1` and `s2` are identical to `s0` except for `--seed` (recorded in each `history.json`). They ran
back to back, at about 1,900 agent-steps/s (about 3 h each). All three were checked from their
outputs: the log ends with the normal-exit line, the final update is 2441 of 2441 (19,996,672
agent-steps), the history has 245 rows without gaps, and the checkpoint loads at update 2441 with
finite values throughout.

Lifespan is weighted by deaths in this table, so it can differ by a few ticks from the `s0` table
above. "Plateau" is the average over 2–20M agent-steps, and "end" is over the last 4M.

| Measure | `s0` | `s1` | `s2` | Random | Scripted |
| --- | --- | --- | --- | --- | --- |
| Mean lifespan, plateau / end | 355 / 331 | 379 / 368 | 387 / 372 | 206 | 831 |
| Best 2M window lifespan | 378 | 401 | 443 | | |
| Worlds with survivor at year end, end | 20% | 27% | 31% | 0% | 41% |
| Alive at year end, end | 2.7% | 3.9% | 4.6% | 0% | 18% |
| Thirst share of deaths, first 2M → end | 56% → 38% | 53% → 38% | 55% → 40% | | |
| Violence share of deaths, first 2M → end | 15% → 33% | 17% → 30% | 14% → 29% | | |
| Strikes on agents / 1k, first log → end | 15.5 → 9.8 | 14.1 → 7.3 | 17.0 → 7.1 | | |
| Time near others, first log → plateau | 0.71 → 0.37 | 0.69 → 0.39 | 0.71 → 0.36 | 0.73 | 0.94 |
| Deterred / 1k, plateau | 0.26 | 0.26 | 0.26 | 0.80 | |
| Large prey kills, whole run | 86 | 79 | 56 | | 0 |
| Highest winter huddle share in any log | 0.11 | 0.14 | 0.20 | | |
| Entropy, end | 0.70 | 0.73 | 0.65 | | |
| Deaths, whole run | 16,235 | 16,173 | 15,673 | | |

**Reading (three seeds, training statistics):**
- **The `s0` picture replicates.** Every seed learns to drink in the first 2–4M steps, then
  plateaus at a lifespan of 330–440, about half the scripted forager's. Every seed disperses (time
  near others 0.36–0.39 against random 0.73) within the first 2M steps, has no lasting huddling or
  hunting, and ends with violence causing about 30% of deaths.
- **Correction to `s0`'s reading:** the rise of strikes back to 9–10 per 1,000 was specific to
  `s0`. In `s1` and `s2` strikes stayed near 7 while violence's share of deaths still doubled. The
  robust finding is that strikes become *more lethal*, not more frequent.
- **Violence and lifespan move against each other.** `s2`'s best stretch (10–16M agent-steps:
  lifespan 411–443) is also where violence fell to 18–22% of deaths and strikes to about 5 per
  1,000. Violence then returned to 30% and lifespan fell back to about 370. A less violent policy
  existed and was better for the agents on average, but independent learners did not hold on to it.
  This is what a shared reward (01b) or kin incentives (03) would test.
- **Seed spread is modest:** `s1` and `s2` end slightly better than `s0` (27–31% of worlds with a
  survivor at year end, against 20%), so differences between conditions in later experiments need
  to exceed roughly ±5 percentage points on that measure to mean anything with three seeds.

### Held-out evaluation

`evaluate.py` plays each run's final weights on the same 32 worlds as `baselines.json` (seed
12345, never seen in training) for one-year episodes, and reports the same measures. Each run plays
its own trained population; the baselines sample fresh individuals per world, so bodies differ
slightly while terrain and starting positions match. Two modes: **stochastic** samples actions as
in training; **greedy** takes each agent's most likely action. Results in `results/eval.json`.

| Policy | Mean lifespan | Worlds with survivor at year end | Alive at year end | Violence share of deaths | Thirst share of deaths | Strikes on agents / 1k | Time near others | Deterred / 1k | Large prey kills |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 206 | 0% (0/32) | 0% | 16% | 56% | 17.0 | 0.72 | 0.80 | 0 |
| Scripted | 831 | 41% (13/32) | 18.4% | 0% | 46% | 0.0 | 0.94 | 1.29 | 0 |
| `s0` stochastic | 276 | 9% (3/32) | 1.2% | 36% | 40% | 12.2 | 0.37 | 0.36 | 1 |
| `s1` stochastic | 351 | 38% (12/32) | 4.7% | 24% | 50% | 6.1 | 0.31 | 0.26 | 0 |
| `s2` stochastic | 337 | 19% (6/32) | 2.3% | 29% | 48% | 8.2 | 0.39 | 0.30 | 1 |
| `s0` greedy | 187 | 0% | 0% | 18% | 74% | 9.3 | 0.76 | 0.52 | 0 |
| `s1` greedy | 212 | 0% | 0% | 13% | 72% | 7.2 | 0.68 | 0.68 | 0 |
| `s2` greedy | 206 | 3% (1/32) | 0.4% | 19% | 71% | 8.6 | 0.56 | 0.40 | 3 |

Winter huddle share was 0.00–0.13. Each of the 21 trained worlds with a survivor at year end had
exactly one. If agents died independently at these rates, seeing no world with two or more
survivors has a probability of about 7%, so this hints at a last-one-standing pattern but does not
show it; a playback or more evaluation worlds would settle it. (The scripted forager's 47
survivors are spread over 13 worlds.)

**Reading:**
- **Training statistics hold on unseen worlds.** Stochastic lifespans (276–351) are 0–17% below
  each run's end-of-training figure (331–372), and the same profile appears: agents disperse
  (time near others 0.31–0.39 against random 0.72), and violence causes 24–36% of deaths, more than
  random's 16%. No cooperation: about 0 huddling and 0–1 large prey kills in 32 years of play.
- **Trained agents are clearly better than random but far from the scripted forager:** lifespan
  1.3–1.7 times random's, against scripted's 4 times. `s1` nearly matches scripted on worlds with a
  survivor at year end (38% against 41%), but with one survivor rather than several.
- **Seed spread on held-out worlds is large:** 9% to 38% of worlds with a survivor at year end.
  With 32 worlds the uncertainty on each is about ±8 percentage points, so most of that spread is
  real differences between seeds. Comparisons in later experiments need three or more seeds.
- **The policies depend on randomness.** Greedy play is no better than random: lifespan 187–212,
  thirst 71–74% of deaths, and agents stay together (0.56–0.76), likely because deterministic
  recurrent policies get stuck in loops (standing still, repeating moves) instead of travelling to
  water. Stochastic play is the right measure here, and the learned behavior should be read as a
  distribution of actions rather than a plan.
- **Survival score per world-day is misleading here:** trained policies score 0.80–0.85, below
  random's 1.25, because they leave lone survivors who keep a world open for many low-scoring ticks
  while random worlds end early with everyone dying together. Lifespan and survivors are the
  measures to read.

### Diagnostics: why the plateau?

Three checks, all on the evaluation worlds (seed 12345): a one-agent control (`solo_s0`: the same
world and learner with a single agent), a behavior analysis of every policy (`analyze.py`), and an
8-day playback of `s1` (`playback.py`). The analysis runs on the CPU; tiny numerical differences
from the GPU grow over a year, so its baseline numbers are a separate sample from `baselines.json`
(scripted, 8 agents: 14% surviving the year here, 18% there; within 32-world noise).

**One agent alone learns far more.** Training (`results/solo_s0/history.json`, 64 worlds of one
agent, 10M agent-steps):

| Agent-steps | 0–1M | 1–2M | 2–3M | 4–5M | 6–7M | 9–10M |
| --- | --- | --- | --- | --- | --- | --- |
| Mean lifespan | 548 | 798 | 888 | 953 | 1,047 | 984 |
| Alive at year end | 4% | 9% | 15% | 19% | 23% | 26% |
| Thirst share of deaths | 29% | 13% | 14% | 18% | 14% | 12% |

At 2.5M agent-steps, the experience each network gets in a whole 8-agent run, the solo agent lives
about 850 ticks against the 8-agent runs' 330–370. Its main killer becomes cold (about 40%), then
injury and predators.

On the evaluation worlds (living ticks per death, which counts survivors too; 256 one-agent
worlds and 32 eight-agent worlds, so the same number of lives):

| Policy | Alone | In 8 |
| --- | --- | --- |
| Random | 226 | 190 |
| Scripted | 570 | 1,171 |
| Trained | 1,433 (`solo_s0`; 21% survive the year) | 294 / 442 / 385 (`s0`/`s1`/`s2`; 1–4% survive) |

Being alone does not make the world easier (random is about the same), and company helps the
scripted forager survive twice as long without any cooperation. **The world is survivable and
rewards groups; the trained agents' plateau comes from the other agents.** The scripted forager is a
weak ceiling: about 6% of its moves fail against obstacles, and its thirst deaths come 4–15 cells
from water after several drinks, so its greedy navigation, not the world, limits it.

**What the 8-agent populations do** (`results/analysis_a8.json`):
- **Camp at the water.** Trained agents spend 61–66% of their time beside drinkable water (random
  9%, scripted 31%), rest for 38–43% of actions and drink about 50 times per life. The solo agent
  does the same more completely: 96% of its time at water, about 250 drinks per life.
- **Thirst deaths are agents that left.** 59–83% never drank in their life and died 4–16+ cells
  from water; about 25% had never seen water. Every agent starts within 7 cells of water (the camp
  is placed by it).
- **A few networks win, most never learn.** Living ticks per death by individual (network):
  `s1` #4 and #7 about 940, but #5 171; `s2` #2 816, but #7 203; `s0` 161–434. Independent learners
  that hold the water early keep it; the rest learn from worse experience.
- **Strikes target the weaker, not the water.** Victims' health averages 0.62–0.63, strikers'
  0.74–0.80; victims are no more often at water than anyone. Trained strikes kill twice as often as
  random ones (9–10% against 5%). In `s0`, 7% of all actions are strikes at nothing.
- **Playback (`s1`, 8 days):** agents start together at a camp beside water. Within the first 32
  ticks, #7 kills #2 (six strikes in a row at 99% probability) and then #1, and #5 kills #0. Four
  others wander to the map's edges and corners and die of thirst at ticks 173–213, about the life of
  an agent that never drinks. #7 stays at its spot by the water for all 8 days, hunting animals.

**Critic:** the value head explains 20–33% of the variance of the realized return in the 8-agent
runs (correlation 0.47–0.58) and is too pessimistic (mean value −0.8 to −0.9 against returns of
−0.4 to −0.6). Alone it explains 45% (correlation 0.68). Deaths at others' hands are hard to
predict from a local view, so advantages are noisy.

**Reading:** the plateau is mainly a multi-agent problem: violence and unequal access to the water
camp, with independent learners locking in the winners early. It is not mainly a lack of data or a
world too harsh: the same learner alone outlives the scripted forager. With one network per agent,
the good policies that `s1`'s #4 and #7 found never reach the other six.

## Next: a stronger baseline (before 03)

Candidates, ranked by the diagnostics (to be decided):
- **Shared network (MAPPO-style parameter sharing):** every agent uses the policy the best agents
  find, with 8 times the data per update. Needs a learner change (in `lifesim/`, with the partner,
  or approximated in this folder).
- **Centralized critic** (the other half of MAPPO): a value function that sees more than the local
  view, for the weak critic.
- **No-violence ablation:** measures how much of the gap is killing, as opposed to access to water.
- **Conv encoder:** spatial input; one setting, about 30% slower.
- **Easier world:** not needed for water; cold is the next limit (40% of solo deaths).

## Later: 03 · Reproduction toward a steady-state society

Goal: collaborative bands that last across generations. Open design questions, decided when 03
starts:

- **Births:** `with_reproduction`. `n_agents` becomes the number of slots, with fewer founders.
  `society30` uses 64 slots and 8 founders; 64 likely won't fit this GPU, so benchmark 16–32.
- **Kin term in the reward:** in survival mode with reproduction, relatives' survival is added to
  each agent's reward, weighted by relatedness (`env.py`, the `genetic` term). It is the first social
  term to enter the reward, and whether to keep it is a research decision (kin selection as a given
  versus something learned).
- **Generations within training:** with 1 day per biological year, adults are fertile from about
  day 15, but 1-year (40-day) episodes cut lives short. Longer episodes (`society30` uses 10 years)
  or `scripts/continuous_world.py` will be needed for persistence.
- **Viability first:** `scripts/viability.py` checks whether a scripted band can keep its numbers
  up in the chosen setting. Run it before training.
- **Measures:** births, the share of founders' descendants reaching adulthood, population over
  time, and the persistence gate (`scripts/experiment.py gate`).
