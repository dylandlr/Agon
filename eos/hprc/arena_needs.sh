#!/bin/bash
# Why are needs not learned? Copy the rule (can the network represent it?), then reinforcement learning with low
# needs actually lived (need shocks), a cost for acting on a full need, both, and neither.
#   bash hprc/arena_needs.sh 4e6 "1 2"
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
LIVED="$1"; SEEDS="$2"
ROOT="$HOME/runs/arena_needs"
mkdir -p "$ROOT"
[ -f "$ROOT/bc.done" ] || { python scripts/bc_test.py --steps 2000 --out "$ROOT/bc.json" 2>&1 | tee "$ROOT/bc.log" && touch "$ROOT/bc.done"; }
arm() { # name overfull need_shock
  local OUT="$ROOT/$1"
  mkdir -p "$OUT"
  [ -f "$OUT/baselines.json" ] || python scripts/arena.py baselines --predators 4 --overfull "$2" --need-shock "$3" --out "$OUT" 2>&1 | cut -c1-140
  for S in $SEEDS; do
    [ -f "$OUT/plain_s$S.done" ] && continue
    python scripts/arena.py train --variant plain --seed "$S" --predators 4 --overfull "$2" --need-shock "$3" --out "$OUT" --lived-steps "$LIVED" --eval-every 100 2>&1 | tee "$OUT/plain_s$S.log" \
      && touch "$OUT/plain_s$S.done"
  done
}
arm control 0 0
arm shocks 0 0.02
arm cost 0.05 0
arm both 0.05 0.02
