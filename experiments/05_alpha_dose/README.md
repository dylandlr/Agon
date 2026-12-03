# 05 · Alpha dose: how does partial group reward change striking and survival?

| | |
| --- | --- |
| **Status** | Done (2026-12-02): alpha 0.25, 0.5, 0.75 × 2 seeds, plus `alpha000_s0` |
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
