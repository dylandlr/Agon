#!/bin/bash
# Does a cost for acting on a full need make choices follow needs? Scripted baselines, then the learner at each cost.
#   bash hprc/arena_overfull.sh 4e6 "1 2" 0 0.02 0.05
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
LIVED="$1"; SEEDS="$2"; shift 2
for C in "$@"; do
  OUT="$HOME/runs/arena_overfull/c$C"
  mkdir -p "$OUT"
  python scripts/arena.py baselines --predators 4 --overfull "$C" --out "$OUT" 2>&1 | cut -c1-140
done
for S in $SEEDS; do
  for C in "$@"; do
    OUT="$HOME/runs/arena_overfull/c$C"
    [ -f "$OUT/plain_s$S.done" ] && continue
    python scripts/arena.py train --variant plain --seed "$S" --predators 4 --overfull "$C" --out "$OUT" --lived-steps "$LIVED" --eval-every 100 2>&1 | tee "$OUT/plain_s$S.log" \
      && touch "$OUT/plain_s$S.done"
  done
done
