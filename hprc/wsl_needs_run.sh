#!/bin/bash
# The arena's needs fix in the full world (claude/research/learning-optimization-plan.md), on a local GPU in WSL2.
# Design 13 (need shocks, full-need cost, shared trunk) then its control, design 12, both at 16 slots.
# WORLDS (default 1) sets parallel worlds: births need many pair encounters to be discovered (arena_mating).
#   bash hprc/wsl_needs_run.sh check          # code version, GPU, what is already there
#   bash hprc/wsl_needs_run.sh start [steps]  # in tmux session "needs_full"; running it again resumes
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HOME/venvs/lifesim/bin/activate"
cd "$HERE"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
VERSION=$(python -c 'from lifesim.presets import code_version; print(code_version())')
ROOT="$HOME/runs/exp_${VERSION}_society30_w${WORLDS:-1}"
case "${1:-check}" in
  check)
    echo "code $VERSION  root $ROOT"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    echo "GPU processes: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
    tmux ls 2>&1 || true
    ls "$ROOT/validate" 2>/dev/null || echo "no runs yet for this code"
    ;;
  start)
    # experiment.py turns --agent-steps into ticks as if all 64 preset slots counted: at 16 slots, x4 for the same steps
    STEPS="${2:-4e7}"
    LOG="$HOME/runs/needs_full_${VERSION}.log"
    tmux new-session -d -s needs_full "cd '$HERE' && source '$HOME/venvs/lifesim/bin/activate' && export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. && \
      for D in ${DESIGNS:-13 12}; do python scripts/experiment.py validate --root '$ROOT' --preset society30 --worlds ${WORLDS:-1} --agent-chunk 4 --agent-steps $STEPS --days 120 --playback-every 4 --only \$D; done 2>&1 | tee -a '$LOG'"
    echo "started: tmux session needs_full, log $LOG"
    ;;
esac
