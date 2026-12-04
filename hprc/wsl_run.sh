#!/bin/bash
# Benchmark or train on a local GPU in WSL2, in a tmux session that outlives this terminal.
#   bash ~/lifesim/hprc/wsl_run.sh bench [chunk]          # which world count fits, and how fast
#   bash ~/lifesim/hprc/wsl_run.sh train 9 1 4            # design 9 (hprc/validate.slurm lists them), 1 world, 4 agents per chunk
#   tail -f ~/runs/local_<design>.log                     # watch it; running the same train line again resumes
# On an RTX 5070 (12 GB), society30 fits only 1 world with chunk 4: about 635 agent-steps/s, 44 h per 100M steps.
set -euo pipefail
source "$HOME/venvs/lifesim/bin/activate"
cd "$HOME/lifesim"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$HOME/runs"
case "${1:-}" in
  bench)
    python scripts/benchmark.py --preset society30 --worlds 1 2 4 --agent-chunk "${2:-4}" --updates 3 --target-agent-steps 1e8
    ;;
  train)
    DESIGN="${2:?design number}"
    WORLDS="${3:?world count from the benchmark}"
    CHUNK="${4:-0}"
    ROOT="$HOME/runs/exp_$(python -c 'from lifesim.presets import code_version; print(code_version())')_society30_w$WORLDS"
    LOG="$HOME/runs/local_$DESIGN.log"
    tmux new-session -d -s "lifesim$DESIGN" \
      "XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/experiment.py validate --root '$ROOT' --preset society30 --worlds $WORLDS --agent-chunk $CHUNK --agent-steps 1e8 --playback-every 4 --only $DESIGN 2>&1 | tee -a '$LOG'"
    echo "Running in tmux session lifesim$DESIGN. Log: $LOG"
    ;;
  *)
    sed -n 2,6p "$0"; exit 2
    ;;
esac
