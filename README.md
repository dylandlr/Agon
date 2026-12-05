# Agon: Eos

Course project for CSCE 642 at Texas A&M University, by Preston Piercey and Dylan De La Rosa.

Agon asks whether social behavior can emerge from survival pressure alone. Simulated people are rewarded for staying alive and nothing else. This repository holds the simulator (Agon: Eos), the experiments, and a colony game on the same theme.

The report's main question: how does the weight an agent places on the group's reward (α) change violence, cooperation and survival?

## What is where

Each part of the project has its own folder. Nothing is shared between folders.

| Folder | What it is | Report section | Copied from branch |
| --- | --- | --- | --- |
| `eos/` | **Research version.** The Agon: Eos simulator and training code (Python package `lifesim`, written in JAX). This is the current line: arena tests, the needs fix and the continuous world. | 3.1, 6.1 | `needs-arena` |
| `eos-ecology-line/` | A second line of the research code that is not merged into `eos/` yet: staged conditions, a heritable sharing gene and measurement tooling. | none | `measurement` (contains `ecology`) |
| `alpha-study/` | **The α study.** The reduced world and the four experiments behind the report's results: 01 the minimal baseline, 02 the shared policy, 04 conflict and group reward, and 05 the α sweep. Each has its design, its decisions and its committed results. The script that builds the report's figures and tables is here too. | 3.2 to 5 | `minimal-baseline` |
| `colony-sim/` | **Game version.** A browser colony game: scripted survival rules with learned layers on top. | 6.2 | `brains` |
| `demos/` | Pages you can open without installing anything. | none | built from `eos/` and `colony-sim/` |
| `archive/` | Older lines kept for the record: the October prototype, the first colony-game source, and a two-engine workspace. | none | old `main`, `game/p14-r18-survival-walls`, `codex/reconcile-eos-colony` |

## Run it

### Research version (`eos/`)

Needs Python 3.12 or newer (the JAX and Flax versions it installs require it). A GPU is optional: NVIDIA on Linux, or Windows through WSL2.

```bash
cd eos
bash setup_local.sh                    # Windows without WSL: .\setup_local.ps1
source .venv/bin/activate
python scripts/run_local.py --quick    # the whole pipeline at tiny settings, about 10 minutes on a CPU
pytest -q                              # the tests
```

`run_local.py --quick` checks the install, runs the tests, trains a small population and writes a playback page to `runs/`. Start with `eos/docs/partner-summary.md` for a two-page overview, then `eos/README.md` for the world, the learner and every script.

### α study (`alpha-study/`)

```bash
cd alpha-study
bash setup_local.sh
source .venv/bin/activate
python experiments/01_minimal_baseline/train.py --baselines      # random and scripted reference policies, about 3 minutes
python experiments/05_alpha_dose/train.py --agent-steps 1e7 --alpha 0.5 --seed 0 --run-name alpha050_s0    # one run of the sweep, a little over an hour on a GTX 1660 Ti
python experiments/01_minimal_baseline/evaluate.py --exp-dir experiments/05_alpha_dose --runs alpha050_s0   # the 32 held-out worlds
python paper/figures.py                                          # rebuilds the report's figures and tables from the committed results
```

`alpha-study/experiments/README.md` lists the experiments, and `alpha-study/experiments/STATUS.md` gives the overall picture. Each experiment's own README records its design, every setting and why it was chosen, and its results. The numbers the report uses are committed under each experiment's `results/`, so the figures and tables can be rebuilt without training anything. `alpha-study/paper/` holds the Markdown drafts of the report.

### Game version (`colony-sim/`)

Open `demos/Agon-colony-game.html` in a browser, then choose New colony, Next three times, and Begin colony.

To build it from source you need Node.js:

```bash
cd colony-sim
MAINONLY=1 node pack/build.js src /tmp/ab/app_zoom    # writes /tmp/ab/app_zoom/Agon.html
```

## Demos

| File | What it shows |
| --- | --- |
| `demos/Agon-colony-game.html` | The colony game, built from `colony-sim/`. |
| `demos/Eos-playback-untrained.html` | Two days in the full Eos world with untrained agents. It shows the world and the playback tool, not a result. |

## Related repositories

Two side projects from the report's Section 6.3 live in their own repositories:

- [MARLCraft](https://github.com/dylandlr/marlcraft): language-model agents in a shared Minecraft world.
- [Common Ground information experiment](https://github.com/dylandlr/common-ground-information-experiment): language-model residents in a village simulation.

## Outside code and ideas

- The training loop follows the structure of PureJaxRL (Lu et al., 2022). The code is built on JAX, Flax and Optax.
- Some mechanics in the full world (being downed, pain shock) are modeled on the game RimWorld, and the colony game's wall rendering is ported from RimWorld's linked-texture drawing (`colony-sim/docs/walls-rimworld-linked-atlas.md`).
- Most commits were written with AI assistance (Anthropic's Claude) under the authors' direction. The report's code and assistance statement gives the details.

## Branches

The folders are unchanged copies of branch tips. Each branch's history is part of `main`, and the branches themselves are untouched. To refresh a folder after more work on its branch:

```bash
tools/sync_from_branch.sh origin/brains colony-sim
```
