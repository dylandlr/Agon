# 05 · Alpha dose: how does partial group reward change striking and survival?

| | |
| --- | --- |
| **Status** | Done (2026-12-04), experiments frozen for the paper: alpha 0–1 × 3 seeds at 10M, and alpha 0.5 and 1 × 3 seeds at 20M |
| **Branch** | `minimal-baseline` |
| **Code version** | `32b65fbbdc97` |
| **Builds on** | [02](../02_shared_baseline/README.md) (shared policy, alpha = 0) and [04](../04_conflict_and_group_reward/README.md) (alpha = 1): same world and learner; strikes do damage |
| **Hardware** | GTX 1660 Ti Max-Q (about 4 GB usable under WSL2), JAX 0.11.2 + CUDA 12 |
| **Owner** | Preston |

## Question

The proposal's main question: how does the weight an agent puts on the group's reward change
cooperation, group survival and collective strategy? 02 and 04 cover the ends (alpha = 0 and 1).
This adds 0.25, 0.5 and 0.75, with strikes doing damage, to see where striking stops.
- **Striking falls gradually with alpha:** each bit of shared reward buys some peace.
- **Striking collapses at a threshold:** a partial dose is enough.
- **Survival peaks between the ends:** full sharing costs individual upkeep.
- **Only alpha = 1 differs from 0:** partial group reward does not work in this setting.

## Setup

02's `train.py`, run from this folder, with `--alpha`: reward `(1-a)*own + a*mean over agents`. An
agent's return ends at its own death at every alpha. Two seeds (0, 1), 10M agent-steps each.

## Decisions log

| Decision | Choice | Why | Made by |
| --- | --- | --- | --- |
| Conditions | alpha 0.25, 0.5, 0.75, shared policy, strikes on | Target the central question; the shared policy fixed the learning problem | Preston |
| Seeds | 0 and 1; seed 0 of every alpha first | Two seeds fit the night; a cut-short night still has the full sweep | Preston + Claude |
| `alpha000_s0` (10M) | Added last, if time allows | 02's `s0` was extended to 20M and its 10M checkpoint is gone | Claude |
| Scarce food, imitation, 64x64, centralized critic | If time allows | Paper due 2026-12-04 | Preston |
| Night 2 (2026-12-02 → 03) | Seed 2 of alpha 0.5, 1, 0.75, 0.25; then 10M → 20M for alpha 1 (`s0`, `s1`) and 0.5 (`s0`, `s1`), alternating; then `alpha000_s2` if time allows | The proposal promised 3 seeds; one alpha = 1 seed was still improving at 10M, and 0.5 gets the same extra training so the comparison stays fair | Preston + Claude |
| Extensions | Copy the 10M checkpoint and history to `<run>_20m`, then `--resume` | `--resume` overwrites in place (how 02's 10M `s0` was lost); learning rate is constant, so 10M + 10M equals one 20M run | Claude |
| Night 2 evaluation | New runs only; merged with the committed night 1 files | GPU play is not bit-exact, so re-evaluating would shift published numbers | Claude |
| Seed 1 20M pair (2026-12-03 → 04) | `alpha100_s1_20m`, then `alpha050_s1_20m` (skipped on night 2 by the time guard); the second was paused twice at a checkpoint (laptop off the charger, a restart for GPU throttling) and resumed from it | Completes the two 20M pairs the night 2 criteria named | Preston + Claude |
| Night 3 (2026-12-04, 02:00 → noon freeze) | `alpha000_s2` (10M), then `alpha100_s2` and `alpha050_s2` → 20M; a run starts only before 07:45; nothing finishing after noon enters the paper | alpha = 0 had only two evaluable seeds; a third 20M pair; centralized critic deferred (needs a `lifesim/` change and testing) | Preston + Claude |

## Reference policies

Random and scripted, as in `../01_minimal_baseline/results/baselines.json`. Ends of the sweep: 02's
`s1` and `alpha000_s0` (alpha = 0), 04's `alpha1_s0`, `alpha1_s1`.

## Success criteria

Written 2026-12-01 just after the first run started, before any result was seen. On the
held-out worlds (seed 12345, stochastic play), per alpha:
- **Striking (main measure):** strikes on agents per 1,000 agent-ticks, share of strikes that kill,
  violence share of deaths.
- **Survival:** living ticks per death (all living ticks / all deaths), worlds with a survivor at
  year end, global reward per world-day.
- **Cooperation:** gifts, winter huddling, predator deterrence, time in company, large prey kills.
- Differences smaller than the gap between two seeds of one alpha are not read as effects.

Night 2, written 2026-12-02 before any of its runs started:
- The main alpha claims are read from the 3-seed table at 10M (seeds 0–2). Two alphas differ only if
  their seed means differ by more than the larger of their seed ranges.
- Whether alpha = 1 catches up with 0.5 is read from the 20M pair (seeds 0 and 1 of each): it
  catches up if its 20M runs are within the seed range of 0.5's 20M runs.
- If seed 2 reverses yesterday's 0.5 > 0.25 / 1 ordering, the peak claim is dropped.

Night 3, written 2026-12-04 before any of its runs started (the seed 1 20M pair was also still
training and unseen):
- The alpha = 0 row of the 3-seed table uses `alpha000_s0`, 02's `s1` and `alpha000_s2`; the same
  seed-gap rule applies to every pairwise claim, and any claim it overturns is dropped.
- The 20M question is read from all available pairs (seeds 0–2): alpha = 1 catches up if its 20M
  runs fall within the seed range of 0.5's 20M runs; with fewer than 3 pairs, it is reported as
  a per-seed comparison, not a claim.

## How to run

```bash
source .venv/bin/activate                                                 # from the repo root
python experiments/05_alpha_dose/train.py --agent-steps 1e7 --alpha 0.5 --seed 0 --run-name alpha050_s0
python experiments/01_minimal_baseline/evaluate.py --exp-dir experiments/05_alpha_dose --runs alpha050_s0
python experiments/01_minimal_baseline/analyze.py --exp-dir experiments/05_alpha_dose --policies alpha050_s0
```

## Files

| Path | In git | Contents |
| --- | --- | --- |
| `train.py` | yes | Runs 02's `train.py` with outputs in this folder |
| `results/` | yes | Histories, `eval.json`, `analysis_a8.json` |
| `runs/` | no | Checkpoints, logs, `overnight.sh` |

## Results

Overnight 2026-12-01 → 02 (22:49–07:48). Verified from outputs: all seven runs ended with `saved:` at
update 1220, 9,994,240 agent-steps, 122 history rows; checkpoints finite, the eight agents' weights
identical; `param_spread` at most 0.00023; arguments differ only in run name, seed and alpha.

Held-out worlds (32, seed 12345, stochastic play), seed 0 / seed 1. Alpha = 0 is `alpha000_s0` and 02's
`s1`; alpha = 1 is 04's runs. All 10M agent-steps. Living ticks per death are pooled.

| | alpha 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- |
| Strikes on agents per 1,000 agent-ticks | 20.9 / 15.6 | 4.2 / 1.8 | 1.2 / 0.7 | 0.5 / 0.2 | 0.5 / 0.1 |
| Share of strikes that kill | 13% / 12% | 7% / 3% | 4% / 5% | 5% / 2% | 2% / 0% |
| Deaths by violence | 69% / 52% | 21% / 10% | 5% / 4% | 1% / 0% | 1% / 0% |
| Living ticks per death | 288 / 319 | 922 / 1,302 | 1,731 / 1,544 | 1,150 / 1,618 | 773 / 1,255 |
| Worlds with a survivor at year end | 28% / 16% | 34% / 50% | 53% / 41% | 34% / 63% | 16% / 41% |
| Global reward per world-day | −0.62 / −0.72 | 0.19 / 0.37 | 0.70 / 0.47 | 0.48 / 0.53 | 0.07 / 0.31 |
| Gifts per 1,000 agent-ticks | 0.06 / 0.06 | 0.40 / 0.86 | 0.23 / 0.07 | 0.57 / 0.70 | 1.11 / 0.83 |
| Predators deterred per 1,000 agent-ticks | 0.38 / 0.43 | 0.99 / 1.09 | 1.22 / 1.33 | 1.32 / 1.20 | 0.94 / 1.45 |
| Winter huddling | 0% / 0% | 70% / 79% | 91% / 86% | 89% / 83% | 83% / 82% |
| Time in company | 42% / 52% | 94% / 97% | 98% / 98% | 97% / 97% | 93% / 94% |
| Large prey killed | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Deaths by thirst | 11% / 16% | 4% / 9% | 10% / 3% | 18% / 12% | 57% / 25% |

Random play: 190 living ticks per death, 0.80 deterred. Scripted: 1,171. Harmless strikes (04): 2,219 / 2,331.

**Training length** (mean survival score per world-day over eighths of training, last four windows):
alpha 0.25 2.1, 2.1, 2.0, 2.0 (`s0`) and 2.1, 2.2, 2.4, 2.2; alpha 0.5 2.6, 2.6, 2.6, 2.7 and 2.6, 2.5, 2.5, 2.6;
alpha 0.75 2.3, 2.5, 2.5, 2.5 and 2.3, 2.4, 2.5, 2.5; alpha 1 2.0, 2.0, 2.0, 2.1 and 1.7, 2.3, 2.2, 2.3.
Alpha 0.25–0.75 have nearly flattened; alpha 1 learns more slowly and its `s1` was still rising late
(mean age at death 481 → 784 → 732 → 870).

### Reading

Differences smaller than the gap between two seeds of one alpha are not read as effects.
- **Striking falls with alpha, most of it by 0.25.** Strikes fall from 16–21 to 2–4 per 1,000 at 0.25 and
  under 1.3 from 0.5 on; violence falls from 52–69% of deaths to 10–21%, 4–5%, then 0–1%. The grid is too
  coarse to separate a threshold below 0.25 from a steep gradual fall.
- **A partial dose is enough to raise survival.** Every alpha > 0 run is above every alpha = 0 run
  (773 or more against 319 or less; 02's `s0` at 20M is 386).
- **Survival is highest at 0.5, but the peak is not established.** Both 0.5 runs are above both runs of
  0.25 and of 1, and the differences of seed means (526 and 624) exceed the seed gaps (380 and 482),
  narrowly for a two-seed comparison; 0.5 and 0.75 are not distinguishable (254 against 468). One
  alpha = 1 seed was still improving at 10M (the other was nearly flat), so the drop at the top may
  partly be slower learning rather than a cost of full sharing.
- **Cooperation:** deterrence and huddling rise at 0.25 and stay high, like time in company. Gifts are
  not ordered by alpha (lowest at 0.5 among alpha > 0). 04's harmless-strike agents show the
  same huddling and gifts under selfish reward, so this is not evidence for group reward specifically.
- **No cooperative hunting:** 0 large prey killed at any alpha > 0.
- **Greedy play** is much worse than sampling at every alpha (mean age at death 210–493), as before.

Caveats: two seeds per alpha, 32 worlds, one simplified world, approximate sharing. `alpha000_s0` has the
same seed and arguments as 02's `s0` (10M part) but diverged from the first logged row (288 against
366 living ticks per death at 10M), so a seed does not reproduce a run; the cause is untested. The
alpha = 0 runs are therefore three runs of two seeds, and are all at or below 386.

### Night 2: third seed and one 20M run (2026-12-02 → 03)

Chain `runs/overnight2.sh`, 23:39–10:54. The GPU was power-limited all night (P5, about 25 W, on an
underpowered charger): about 1,300 agent-steps/s against 2,370 on night 1, so each 10M took 2 h 7–14
min. The time guard (written for 1 h 15 min runs) ran the four third seeds and the first extension,
then skipped `alpha050_s0_20m`, `alpha100_s1_20m`, `alpha050_s1_20m` and `alpha000_s2`.

Verified from outputs: the four seeds ended with `saved:` at update 1220, 9,994,240 agent-steps, 122
rows; `alpha100_s0_20m` logged `resumed from update 1220` and ended at update 2441, 19,996,672
agent-steps, 245 rows (122 copied, 123 new). Checkpoints are finite, with the agents' weights identical;
`param_spread` at most 0.00024; arguments differ from `alpha000_s0` only in seed, alpha, run name
(and length and resume for the extension). 04's 10M `alpha1_s0` checkpoint is unchanged (Oct 28).
Evaluation covered only the new runs; its entries were appended to the committed night 1 files,
whose entries are unchanged.

**Three seeds at 10M** (held-out, stochastic play; seed 0 / 1 / 2, then mean and range). Alpha = 0 has
two 10M runs (`alpha000_s0`, 02's `s1`); alpha = 1's seeds 0 and 1 are 04's runs.

| alpha | Living ticks per death | Mean | Range | Strikes per 1,000 | Deaths by violence | Worlds with a survivor |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 288 / 319 | 303 | 31 | 20.9 / 15.6 | 69% / 52% | 28% / 16% |
| 0.25 | 922 / 1,302 / 1,090 | 1,105 | 380 | 4.2 / 1.8 / 3.8 | 21% / 10% / 19% | 34% / 50% / 44% |
| 0.5 | 1,731 / 1,544 / 1,930 | **1,735** | 386 | 1.2 / 0.7 / 1.2 | 5% / 4% / 6% | 53% / 41% / 63% |
| 0.75 | 1,150 / 1,618 / 1,595 | 1,454 | 468 | 0.5 / 0.2 / 0.2 | 1% / 0% / 1% | 34% / 63% / 44% |
| 1 | 773 / 1,255 / 839 | 956 | 482 | 0.5 / 0.1 / 0.2 | 1% / 0% / 0% | 16% / 41% / 16% |

Seed means of other measures, alpha 0 / 0.25 / 0.5 / 0.75 / 1:
- Global reward per world-day: −0.67 / 0.25 / 0.61 / 0.49 / 0.14.
- Individuals alive at year end: 3% / 13% / 25% / 20% / 9%.
- Deaths by thirst: 13% / 6% / 8% / 19% / 42%.
- Predators deterred per 1,000: 0.41 / 1.05 / 1.25 / 1.28 / 1.19 (random 0.80).
- Winter huddling: 0% / 72% / 90% / 87% / 78%. Time in company: 47% / 95% / 98% / 96% / 93%.
- Gifts per 1,000: 0.06 / 0.98 / 0.25 / 0.52 / 1.15 (range within an alpha up to 1.28).
- Large prey killed: 2 per run at alpha 0, none at any alpha > 0.
- Critic explained variance: 0.27 / 0.09 / 0.11 / 0.15 / 0.11.

Greedy play stays far worse than sampling (mean age at death 307–468 for the new runs).

**Pairwise, by the night 2 rule** (seed means differ by more than the larger seed range):

| Comparison | Difference of means | Larger range | Read as an effect |
| --- | --- | --- | --- |
| Every alpha > 0 vs 0 | 652 or more | 482 | Yes |
| 0.5 vs 0.25 | 630 | 386 | Yes |
| 0.5 vs 1 | 779 | 482 | Yes |
| 0.75 vs 1 | 498 | 482 | Narrowly |
| 0.5 vs 0.75 | 281 | 468 | No |
| 0.75 vs 0.25 | 349 | 468 | No |
| 0.25 vs 1 | 149 | 482 | No |

Training curves: `alpha050_s2`, `alpha075_s2` and `alpha025_s2` level off in the second half;
`alpha100_s2`, like 04's `alpha1_s1`, was still rising at 10M (mean age at death by eighths:
243, 304, 359, 451, 580, 627, 677, 740).

**Training length: alpha = 1, seed 0, at 20M.** Living ticks per death 773 → **1,326**; deaths by
thirst 57% → 18%; worlds with a survivor 16% → 41%; global reward 0.07 → 0.53; strikes stay low (0.15 per
1,000), and violence 0.5% of deaths. The training curve rose until about 14M and then levelled off
(survival score by sixteenths, last eight: 2.22, 2.20, 2.30, 2.44, 2.45, 2.49, 2.40, 2.27). The
matched alpha = 0.5 extension did not run, so the night 2 criterion for catching up cannot be
applied. At 20M, alpha = 1 `s0` is still below every alpha = 0.5 run at 10M (1,544–1,930), and 0.5's
curves had flattened by 10M, but whether 0.5 also gains from 20M is untested.

### Reading (three seeds)

- **Violence falls steeply with alpha.** Strikes fall from 18 per 1,000 to 3.3 at 0.25, 1.0 at 0.5 and
  about 0.3 at 0.75 and 1; violence from 61% of deaths to 17%, 5% and under 1%. Most of the drop is
  by 0.25, and violence is essentially gone by 0.75.
- **Any group reward raises survival a lot:** every alpha > 0 run beats every 10M alpha = 0 run, by 2.4x
  or more (2.0x against 02's `s0` at 20M, 386).
- **Survival peaks in the middle at 10M:** 0.5 is above 0.25 and 1 by the rule; 0.5 and 0.75 cannot be
  separated. Seed 2 kept the ordering (its 0.5 run is the best run in the sweep), so the peak claim
  stands **at 10M**.
- **But full sharing mostly learns slower, rather than ending worse, as far as one run shows.** Two of three
  alpha = 1 seeds were still improving at 10M, and the one extended gained 72% and lost most of its
  thirst deaths. The fall at alpha = 1 should be reported as a 10M result with this caveat, not as a
  cost of full sharing.
- **Thirst rises with alpha at 10M** (6–8% of deaths at 0.25–0.5, 19% at 0.75, 42% at 1) and fell at
  20M for the one extended run: a sign that, at 10M, individual upkeep is learned later when the own-reward
  share is small, not tested further.
- **Cooperation:** deterrence, huddling and time in company jump at 0.25 and stay high; gifts vary
  more between seeds than between alphas. As in 04, selfish agents with harmless strikes also huddle
  and give gifts, so these follow peace at least as much as group reward. No cooperative hunting at
  any alpha > 0.

Caveats: three seeds (two for alpha = 0 at 10M), 32 worlds, one world configuration, approximate
sharing; one 20M run only. *(Superseded in part by night 3, below.)*

### Night 3: third alpha = 0 seed and three 20M pairs (2026-12-03 → 04)

Runs: `alpha100_s1_20m` (`runs/afternoon4.sh`, 17:24–18:47), `alpha050_s1_20m` (`afternoon5.sh` and
`resume.sh`: paused twice at a checkpoint, at updates 1450 and 2250, and resumed from it; done 01:56),
then `runs/overnight3.sh`: `alpha000_s2` (02:04–03:16), `alpha100_s2_20m` (–04:28), `alpha050_s2_20m`
(–05:41), evaluation done 05:51. Everything finished before the noon freeze; no run was skipped.

Verified from outputs: every run ended with `saved:`; the 20M runs at update 2441 (245 rows) and
`alpha000_s2` at 1220 (122 rows); updates step by 10 with no duplicates (including across the two
resumes of `alpha050_s1_20m`); checkpoints finite with the agents' weights identical; `param_spread`
at most 0.00023; arguments differ from the source run only in run name, length and resume (and in seed
for `alpha000_s2` against `alpha000_s0`). The source 10M checkpoints are unchanged (04's `alpha1_s1`
Oct 28; `alpha050_s1` Dec 2; `alpha050_s2`, `alpha100_s2` Dec 3). The pre-evaluation snapshots equal
the committed files; the seed 1 and night 3 entries were appended with no overlaps.

**Alpha = 0 now has three 10M runs:** 288 / 319 / 324 living ticks per death (`alpha000_s0`, 02's
`s1`, `alpha000_s2`), mean **310**, range 36. Seed means: strikes 17.5 per 1,000, violence 57% of
deaths, thirst 16%. Every pairwise call above stands: the smallest gap to alpha = 0 is 646 (alpha = 1)
against a larger range of 482. Updated seed means for alpha = 0 (replacing the two-run values above):
global reward −0.66, worlds with a survivor 20%, deterred 0.36, critic explained variance 0.25.

**10M → 20M, three matched pairs** (held-out, stochastic play; see `paper/tables.md`, Table C):

| Run | Living ticks per death | Worlds with a survivor | Deaths by thirst | Deaths by violence |
| --- | --- | --- | --- | --- |
| alpha = 1, seeds 0 / 1 / 2 | 773 → 1,326 / 1,255 → 1,547 / 839 → 938 | 16→41% / 41→38% / 16→16% | 57→18% / 25→13% / 42→27% | ≤ 1% |
| alpha = 1, mean | **956 → 1,270** (20M range 938–1,547) | 24% → 31% | 42% → 19% | 1% → 0% |
| alpha = 0.5, seeds 0 / 1 / 2 | 1,731 → 1,740 / 1,544 → 1,969 / 1,930 → 2,157 | 53→53% / 41→56% / 62→56% | 10→8% / 3→17% / 12→5% | 5→2% / 4→3% / 6→3% |
| alpha = 0.5, mean | **1,735 → 1,955** (20M range 1,740–2,157) | 52% → 55% | 8% → 10% | 5% → 3% |

By the criteria written before night 3:
- **Alpha = 1 does not catch up.** None of its 20M runs (938, 1,326, 1,547) falls inside alpha = 0.5's
  20M range (1,740–2,157). By the seed-gap rule, 0.5 is still above 1 at 20M (gap 685 against a larger
  range of 609).
- Both gained from the extra 10M: alpha = 1 by 33% on average (most of it seed 0), alpha = 0.5 by 13%
  (seed 0 flat, seeds 1 and 2 up). The earlier note that 0.5 "had flattened by 10M" held for seed 0
  only.
- At alpha = 1, thirst deaths fell from 42% to 19% with training but stayed above alpha = 0.5's.
- Training curves (`paper/figures/fig3_training.png`): alpha = 0.5 is flat from about 5M to 18M, then
  rises again in the last 2M; alpha = 1 rises until about 15M and then levels off below it.

Greedy play remains far worse than sampling (mean age at death 197 for `alpha000_s2`, 386–682 for the
20M runs).

### Reading (final, three seeds and three 20M pairs)

- **Violence falls steeply with alpha,** mostly by 0.25, and is essentially gone by 0.75 (strikes
  17.5 → 3.3 → 1.0 → 0.3 → 0.3 per 1,000; violence 57% → 17% → 5% → under 1% of deaths).
- **Any group reward raises survival a lot:** every alpha > 0 run beats every alpha = 0 run, by 2.4×
  or more.
- **Survival peaks at intermediate alpha:** 0.5 is above 0.25 and 1 by the seed-gap rule at 10M, and
  above 1 at 20M; 0.5 and 0.75 cannot be separated. **The drop at alpha = 1 is partly slower learning
  and partly a lasting cost:** doubling training narrowed it (779 → 685) but did not close it.
- **The cost at alpha = 1 shows up as thirst,** individual upkeep, while violence is already absent:
  consistent with a credit-assignment reading (an agent's own reward weighs 0.125 at alpha = 1), not
  tested directly.
- **Cooperation:** deterrence, huddling and time in company jump at 0.25 and stay high; gifts vary
  more between seeds than between alphas; no cooperative hunting at any alpha > 0.

Caveats: three seeds, 32 held-out worlds, one world configuration, approximate sharing, no
centralized critic; the 20M comparison covers only alpha 0.5 and 1.
