# Experiments

Each folder here is one research question: its design, its code, its decisions and its results,
in one place. The rest of the repo is the shared toolkit these experiments build on.

## How this fits the repo

| Folder | What it is | Changed by experiments? |
| --- | --- | --- |
| `lifesim/` | The simulator and learners (world, policy, PPO). Shared by everyone. | Rarely, and on purpose: any change alters `code_version`, so runs made before it cannot be resumed or mixed with runs after |
| `scripts/` | The project's general tools: training (`train_phase2.py`), evaluation, playback, analyses, the thesis pipeline (`experiment.py`) | No; experiments import from them |
| `tests/` | Unit tests for every mechanic | Only alongside a `lifesim/` change |
| `hprc/`, `colab/` | Cluster and Colab job scripts for the full-scale pipeline | No |
| **`experiments/NN_name/`** | **One question: README, its own config and training script, results** | Owned by the experiment |

An experiment configures the world and learner in its own script (calling `EnvConfig`,
`MAConfig` and `make_train` directly) instead of editing shared code. This keeps `code_version`
stable and makes the experiment readable on its own. If an experiment needs a new mechanic or a
fix in `lifesim/`, that is a separate change with tests, and the README records the new code
version.

## Layout of an experiment

```
experiments/NN_short_name/
  README.md          question, setup, decisions log, references, success criteria, results
  train.py           the configuration (one function each for world and learner) and the run
  results/           small outputs, committed: baselines.json, <run>/history.json, figures
  runs/              large outputs, git-ignored: checkpoints, raw logs, recordings
```

Start a new one by copying `TEMPLATE.md` to `NN_name/README.md`. Number experiments in the order
they are started. A later experiment that builds on an earlier one imports its config functions
and changes only what it is testing, so the difference between the two is visible in code.

## Conventions

- **Results:** a run is `--run-name sK` for seed K. Report several seeds before drawing conclusions.
- **Decisions:** every choice that could change the result goes in the README's decisions log,
  with why and who decided, at the time it is made.
- **Commits:** commit the README, the script and `results/`. Never commit `runs/`; it is ignored
  repo-wide.
- **Code version:** record `lifesim.presets.code_version()` in the README when a run starts. The
  training scripts refuse to resume across a version change.
- **Status:** keep the index below and each README's status line current.

## Index

For the project-level picture (changes since the proposal, findings so far, where outputs live), see
[STATUS.md](STATUS.md).

| # | Experiment | Question | Status |
| --- | --- | --- | --- |
| 01 | [Minimal baseline](01_minimal_baseline/README.md) | Does independent recurrent PPO learn to survive with an own-survival reward, and does cooperation appear? | Done, 3 seeds + evaluation + diagnostics: plateaus at lifespan 276–351 (random 206, scripted 831) while one agent alone reaches ~1,000; agents fight over the water camp, a few networks win and most never learn; no cooperation. Next: shared network |
| 02 | [Shared baseline](02_shared_baseline/README.md) | Do selfish agents survive better with one shared policy (weights merged after every update)? | Done, 2 seeds: sharing fixes the learner (every agent drinks, even survival) but violence rises to over half of deaths; survival unchanged (319–386 living ticks per death). Next: 04 |
| 03 | Reproduction | Can bands with births reach a steady-state, collaborative society? | Planned (after a stronger baseline) |
| 04 | [Conflict and group reward](04_conflict_and_group_reward/README.md) | What caps survival on the shared policy: the selfish incentive or the conflict itself? | Done, 2 treatments × 2 seeds: harmless strikes ~2,300 living ticks per death (above one agent alone, 1,433); group reward (alpha = 1) nearly ends violence (773–1,255); huddling and gifts rise under both |
| 05 | [Alpha dose](05_alpha_dose/README.md) | How does the dose of group reward (alpha 0.25, 0.5, 0.75) change striking, violence and survival on the shared policy? | Done (frozen 2026-12-04), alpha 0–1 × 3 seeds: strikes and violence fall with alpha, mostly by 0.25; every alpha > 0 outlives alpha = 0 (seed means 956–1,735 vs 310 living ticks per death); highest at 0.5–0.75; at 20M (3 seeds) alpha = 1 rises to 1,270 but stays below 0.5 (1,955) |
