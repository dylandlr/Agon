#!/bin/bash
# Desire, a drive like hunger (EnvConfig.desire_weight): do agents mate often enough for births? Same arena as
# arena_mating.sh (adult founders, half the slots free), two arms: desire felt (0.3) or off (0, as before).
#   bash hprc/arena_desire.sh 8e6 "1 2"
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
ROOT="$HOME/runs/arena_desire"
COMMON="--reproduction --predators 4 --overfull 0.05 --need-shock 0.02"
w() { [ "$1" = desire ] && echo 0.3 || echo 0; }
for ARM in desire none; do
  OUT="$ROOT/$ARM"; mkdir -p "$OUT"
  [ -f "$OUT/baselines.json" ] || python scripts/arena.py baselines $COMMON --desire-weight $(w $ARM) --out "$OUT" 2>&1 | cut -c1-140
done
for S in $2; do
  for ARM in desire none; do
    OUT="$ROOT/$ARM"
    [ -f "$OUT/share_trunk_s$S.done" ] && continue
    python scripts/arena.py train --variant share_trunk --seed "$S" $COMMON --desire-weight $(w $ARM) --out "$OUT" \
      --lived-steps "$1" --eval-every 100 2>&1 | tee "$OUT/share_trunk_s$S.log" && touch "$OUT/share_trunk_s$S.done"
  done
done
