#!/bin/bash
# Cold: do agents learn to get under cover when a cold snap comes? The needs arena (need shocks, full-need cost,
# shared trunk) with the world's own weather: mild air, safe in the open, and cold snaps that are safe only under
# forest cover (scripts/arena.py --cold). Scores: lift_shelter (seek shelter when chilled / when comfortable),
# lift_cover (time under cover in a snap / in calm weather), freezing_per_1000, deaths_by_cause.
#   bash hprc/arena_cold.sh 6e6 "1 2"
source "$HOME/venvs/lifesim/bin/activate"
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
OUT="$HOME/runs/arena_cold/base"; mkdir -p "$OUT"
COMMON="--cold 14 --episode-days 40 --eval-days 40 --predators 4 --overfull 0.05 --need-shock 0.02"
[ -f "$OUT/baselines.json" ] || python scripts/arena.py baselines $COMMON --out "$OUT" 2>&1 | cut -c1-1200
for S in $2; do
  [ -f "$OUT/share_trunk_s$S.done" ] && continue
  python scripts/arena.py train --variant share_trunk --seed "$S" $COMMON --out "$OUT" \
    --lived-steps "$1" --eval-every 100 2>&1 | tee "$OUT/share_trunk_s$S.log" && touch "$OUT/share_trunk_s$S.done"
done
