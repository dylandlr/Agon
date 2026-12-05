# T-13  Gate G1: individuals keep themselves alive

| | |
|---|---|
| Stage | G1 (gate) — answers RQ1 |
| Fixes | O-3 (first half) |
| Depends on | T-05, T-12 passed |
| Changes `code_version` | no |
| Size | medium (mostly compute) |

## Why

Nothing social can be measured in agents that die in 114 days. The least mean life at which a band
can replace itself is about 480 days (review §2.3). G1 is where the project finds out whether
per-individual brains can get there on 12.5M steps each.

## Steps

1. Run `scripts/preflight.py --preset stage1 --worlds 16 32` on the machine that will do the run and
   take the largest world count that fits.
2. Kind `g1` in `experiment.py`: `stage1` with the defaults chosen at G0, seeds 0–4, 1e8 slot-steps
   each, `--probe-every 20`, `--log-every` set from the update count as `MEASUREMENT.md` §1 says.
3. After each seed finishes, the kind runs, into that seed's folder:
   - `diagnose.py --run <seed> --days 400 --seeds 3 --sections survival,probe` (survival in
     agent-years for policy, `reflex_cold`, `reflex_dusk`, random);
   - `decision_check.py --run <seed> --days 40 --seeds 5 --out decision_check.json`.
   Both read the world and the network's shape from the run's own `history.json`, so `--run` is all
   they need.
4. `scripts/gate.py g1 --root R` → `gate_G1.json`:

   | criterion | passes when (5 seeds, IQM, 95% bootstrap) |
   |---|---|
   | survives | policy agent-years minus `reflex_cold` agent-years, interval above 0 |
   | better than chance | policy minus random, interval above 0 |
   | drinks for the right reason | (`drink_when_thirsty` − `drink_when_full`) for the policy minus the same difference for the untrained network, interval above 0. The untrained network already shows +0.022, because "full" ticks include many with no water in reach (review §2.9a) |
   | eats for the right reason | same for eating |
   | avoids predators | `flee_from_predator` rate minus random's, interval above 0 |
   | lives long enough | share of founders alive at day 480 in 600-day evaluation rollouts (3 per seed) ≥ 0.5 in at least 4 of 5 seeds. Not `mean_age_at_death`, which counts only those who died (E-7). This is adult survival standing in for "a newborn can reach fertility"; G2 measures that directly |

   Five seeds decide the gate. If it passes, run seeds 5–9 before the numbers are written up
   (`DESIGN.md` D-10). `decision_check.py` needs a 600-day option and an `alive_at_day` output
   for the last row; add `--alive-at 480`.

5. Write the six rows, with numbers, into `MEASUREMENT.md` §0 as "G1".

## Done when

`gate_G1.json` exists with a verdict per criterion.

## If it fails

Read it by which rows fail (`DESIGN.md` §8):

- everything but "lives long enough" passes → the agents are competent and the world is harsh;
  measure the scripted band's mean life on the same seeds before changing anything;
- "drinks for the right reason" fails with G0 passed → the probe and the behaviour disagree; the
  probe set is unrepresentative, fix T-04 before anything else;
- survival no better than `reflex_cold` → data per brain is the remaining suspect. T-26 step A
  already says whether a shared brain does better on the same seeds. If it does, run T-26 step B and
  take the species-prior decision (`DESIGN.md` §7, answered "maybe") with those numbers in hand.
