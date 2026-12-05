#!/bin/bash
# Validation: each array task is one design of `experiment.py validate` (the list is there), trained,
# then lived in a continuous world. 0 caveman, 1 entropy floor, 2 no retention, 3 shared trunk, 4 no world
# model, 5 no sleep learning, 6 blank, 7, 8 floor tuning, 9 dangerous predators, 10, 11 retention 0.03, 0.3,
# 12 the design at 16 slots, 13 needs fix + shared trunk at 16 slots (compare 13 with 12).
# Choose with --array (it overrides the default below). 4 worlds fit an A100 on society30; 8 ran out of memory.
#   sbatch --export=ALL,PRESET=society30,WORLDS=4 --array=0,9,10,11 hprc/validate.slurm
#   sbatch --export=ALL,PRESET=society30,WORLDS=4,STEPS=2e8 --array=0 hprc/validate.slurm  # a bigger budget
# Then: python scripts/experiment.py report --root $SCRATCH/runs/exp_<code version>_<preset>
#SBATCH --job-name=lifesim-validate
#SBATCH --array=0-3
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
##SBATCH --account=YOUR_PROJECT_ACCOUNT    # only needed if not your default (myproject -l)
module purge
module load GCCcore Python
source "$SCRATCH/venvs/lifesim/bin/activate"
cd "$SCRATCH/lifesim"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p logs
# One results folder per code version (experiment.py refuses to reuse runs made by other code)
# and per world count (a checkpoint is never resumed with another batch size)
ROOT="$SCRATCH/runs/exp_$(python -c 'from lifesim.presets import code_version; print(code_version())')_${PRESET:-society}_w${WORLDS:-64}"
python scripts/experiment.py validate --root "$ROOT" --preset ${PRESET:-society} --worlds ${WORLDS:-64} \
  --agent-steps ${STEPS:-1e8} --playback-every 4 --only $SLURM_ARRAY_TASK_ID
