# T-18  Gate G2: the band outlasts its founders

| | |
|---|---|
| Stage | G2 (gate) — answers RQ2 |
| Fixes | O-3 |
| Depends on | T-13 passed, T-16, T-17 decided |
| Changes `code_version` | no |
| Size | medium (compute) |

## Steps

1. Five 16-founder populations: merge G1 seeds (0,1), (1,2), (2,3), (3,4), (4,0) with
   `merge_populations.py`.
2. Kind `g2`: for each, `continuous_world.py --run M --days 3000 --chunk-days 50 --learn --inherit
   innate --no-playback --seed <i> --map-seed <i>`. 3,000 days is five generations of 600 days.
3. `scripts/gate.py g2` reads each world's `summary.json` and life records:

   | criterion | passes when |
   |---|---|
   | children grow up | in ≥ 3 of 5 worlds at least one person born there reaches 15 biological years |
   | the band is still there | population at day 1,200 ≥ 16 in ≥ 3 of 5 worlds |
   | replacement | mean number of children reaching fertility per woman who reached menopause or died, reported with an interval (no threshold: this is the measurement) |
   | not capped | `blocked_by_slot_cap` is 0 (the world, not the array size, limits numbers) |

4. Report deaths under age 3 by cause and by whether the mother was alive. This is the evidence for
   or against T-19.

## Done when

`gate_G2.json` exists. If "children grow up" fails and most deaths under 3 happen with the mother
alive and near, the newborn's brain is the suspect: do T-19. If they happen after the mother's
death, it is adult survival: go back to G1's numbers.
