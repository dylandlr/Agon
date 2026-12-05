#!/bin/bash
# Visible animal behaviour (cfg.show_behaviour) in the arena, on the needs fix (need shocks, full-need cost, shared
# trunk): does seeing attacks teach a response to predators? Waits for the GPU's full-world run to finish first.
#   bash hprc/arena_behaviour.sh 8e6 "1 2"
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
while tmux has-session -t needs_full 2>/dev/null; do sleep 120; done
ROOT="$HOME/runs/arena_behaviour"
for ARM in seen unseen; do
  FLAG=$([ "$ARM" = seen ] && echo --show-behaviour || echo --no-show-behaviour)
  OUT="$ROOT/$ARM"; mkdir -p "$OUT"
  [ -f "$OUT/baselines.json" ] || python scripts/arena.py baselines --predators 4 --overfull 0.05 --need-shock 0.02 $FLAG --out "$OUT" 2>&1 | cut -c1-140
done
for S in $2; do
  for ARM in seen unseen; do
    FLAG=$([ "$ARM" = seen ] && echo --show-behaviour || echo --no-show-behaviour)
    OUT="$ROOT/$ARM"
    [ -f "$OUT/share_trunk_s$S.done" ] && continue
    python scripts/arena.py train --variant share_trunk --seed "$S" --predators 4 --overfull 0.05 --need-shock 0.02 $FLAG --out "$OUT" \
      --lived-steps "$1" --eval-every 100 2>&1 | tee "$OUT/share_trunk_s$S.log" && touch "$OUT/share_trunk_s$S.done"
  done
done
