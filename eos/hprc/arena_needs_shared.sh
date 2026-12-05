#!/bin/bash
# Need shocks and the full-need cost together, with a shared trunk, for longer: does food follow as water did?
#   bash hprc/arena_needs_shared.sh 8e6 "1 2"
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
OUT="$HOME/runs/arena_needs/both_shared"
mkdir -p "$OUT"
for S in $2; do
  [ -f "$OUT/share_trunk_s$S.done" ] && continue
  python scripts/arena.py train --variant share_trunk --seed "$S" --predators 4 --overfull 0.05 --need-shock 0.02 --out "$OUT" --lived-steps "$1" --eval-every 100 2>&1 | tee "$OUT/share_trunk_s$S.log" \
    && touch "$OUT/share_trunk_s$S.done"
done
