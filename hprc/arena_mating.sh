#!/bin/bash
# Births start with pairs forming: do agents learn to offer and to answer a courting partner? Adult founders in
# half the slots (--reproduction), on the needs fix and visible behaviour. Two arms: an offer to mate rests the body
# (EnvConfig.offer_rests, the new rule) or costs energy like work (the old rule). Scores: offer_when_possible,
# answered_when_courted, matings_per_1000, conceptions.
#   bash hprc/arena_mating.sh 8e6 "1 2"
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
ROOT="$HOME/runs/arena_mating"
COMMON="--reproduction --predators 4 --overfull 0.05 --need-shock 0.02"
flag() { [ "$1" = rests ] && echo --offer-rests || echo --no-offer-rests; }
for ARM in rests costs; do
  OUT="$ROOT/$ARM"; mkdir -p "$OUT"
  [ -f "$OUT/baselines.json" ] || python scripts/arena.py baselines $COMMON $(flag $ARM) --out "$OUT" 2>&1 | cut -c1-140
done
for S in $2; do
  for ARM in rests costs; do
    OUT="$ROOT/$ARM"
    [ -f "$OUT/share_trunk_s$S.done" ] && continue
    python scripts/arena.py train --variant share_trunk --seed "$S" $COMMON $(flag $ARM) --out "$OUT" \
      --lived-steps "$1" --eval-every 100 2>&1 | tee "$OUT/share_trunk_s$S.log" && touch "$OUT/share_trunk_s$S.done"
  done
done
