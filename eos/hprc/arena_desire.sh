#!/bin/bash
# Desire, a drive like hunger: do agents mate often enough for births? Same arena as arena_mating.sh (adult
# founders, half the slots free). Four arms:
#   none    no drive (as before)
#   desire  felt only as shaping (desire_weight 0.3): the Dec 2026 result, an early burst that faded
#   cost    a real cost per tick of unmet desire (desire_cost 0.003), no shaping
#   both    the cost plus the shaping, so relief is also felt at the moment of mating
#   bash hprc/arena_desire.sh 8e6 "1 2"            # ARMS="cost both" runs only those arms
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
ROOT="$HOME/runs/arena_desire"
COMMON="--reproduction --predators 4 --overfull 0.05 --need-shock 0.02"
ARMS="${ARMS:-desire none cost both}"
w() { case "$1" in desire) echo "--desire-weight 0.3";; cost) echo "--desire-cost 0.003";; both) echo "--desire-weight 0.3 --desire-cost 0.003";; *) echo "";; esac; }
for ARM in $ARMS; do
  OUT="$ROOT/$ARM"; mkdir -p "$OUT"
  [ -f "$OUT/baselines.json" ] || python scripts/arena.py baselines $COMMON $(w $ARM) --out "$OUT" 2>&1 | cut -c1-140
done
for S in $2; do
  for ARM in $ARMS; do
    OUT="$ROOT/$ARM"
    [ -f "$OUT/share_trunk_s$S.done" ] && continue
    python scripts/arena.py train --variant share_trunk --seed "$S" $COMMON $(w $ARM) --out "$OUT" \
      --lived-steps "$1" --eval-every 100 2>&1 | tee "$OUT/share_trunk_s$S.log" && touch "$OUT/share_trunk_s$S.done"
  done
done
