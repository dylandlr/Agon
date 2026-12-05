#!/bin/bash
# Stage 1 of claude/research/learning-optimization-plan.md: plain PPO, then one feature added back at a time.
#   bash ~/lifesim/hprc/arena_ladder.sh 3e6 "0" plain speech speech_stopgrad imitation sleep retention world_model share_trunk gene_lr as_trained
source "$HOME/venvs/lifesim/bin/activate"
cd "$HOME/lifesim"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
LIVED="$1"; SEEDS="$2"; shift 2
for V in "$@"; do
  for S in $SEEDS; do
    [ -f "$HOME/runs/arena/${V}_s${S}.done" ] && continue
    python scripts/arena.py train --variant "$V" --seed "$S" --predators 4 --out "$HOME/runs/arena" --lived-steps "$LIVED" --eval-every 100 2>&1 | tee "$HOME/runs/arena/${V}_s${S}.log" \
      && touch "$HOME/runs/arena/${V}_s${S}.done"
  done
done
python scripts/arena.py report --out "$HOME/runs/arena"
