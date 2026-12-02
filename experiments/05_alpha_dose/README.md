# 05 · Alpha dose: how does partial group reward change striking and survival?

| | |
| --- | --- |
| **Status** | Running: overnight 2026-12-01 → 02 (started 22:49) |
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

## Reference policies

Random and scripted, as in `../01_minimal_baseline/results/baselines.json`. Ends of the sweep: 02's
`s1` and `alpha000_s0` (alpha = 0), 04's `alpha1_s0`, `alpha1_s1`.

## Success criteria

Written 2026-12-01 about 10 minutes after the runs started, before any result was seen. On the
held-out worlds (seed 12345, stochastic play), per alpha:
- **Striking (main measure):** strikes on agents per 1,000 agent-ticks, share of strikes that kill,
  violence share of deaths.
- **Survival:** living ticks per death (all living ticks / all deaths), worlds with a survivor at
  year end, global reward per world-day.
- **Cooperation:** gifts, winter huddling, predator deterrence, time in company, large prey kills.
- Differences smaller than the gap between two seeds of one alpha are not read as effects.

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

Pending.
