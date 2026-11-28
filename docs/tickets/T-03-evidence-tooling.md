# T-03  One script turns a folder of runs into a table with intervals — and reads November's

| | |
|---|---|
| Stage | foundation |
| Fixes | E-1, E-3, D-10 |
| Depends on | — |
| Changes `code_version` | no |
| Size | medium |
| Status | **steps 1–3 done 2026-11-28** (`scripts/_stats.py`, `scripts/ablation_table.py`, `docs/PROTOCOL.md`, 18 tests). Steps 4–5 open: the November `history.json` files are too large to read through the Drive connector, so the table has to be made where the files are (command in step 4). |

## Why

Every diagnosis so far rests on one seed. `validate` defines eleven conditions — entropy floor,
no retention, no world model, no sleep learning, shared trunk and more. Whichever of them finished
in November, nobody has tabulated them. Three of this design's decisions (D-5, D-7 and the entropy question) may
already be answered in those files.

**Part of the reading is done (review §2.9, 2026-11-28).** Known now: the 22 November batch
(`intel_d23dd987b2ec`) ran out of memory before logging a row, so heritable sharing, staged
conditions and the higher entropy floor have never run. The runs that finished are one seed each
across three code versions (f5550, f4498, 37813). Four decision checks exist and are tabulated.
Left for this ticket: the three `history.json` files too large to read through Drive (`caveman` and
`caveman_no_retention` at 37813, `caveman` at f4498), parsed locally.

## Outcome

`scripts/ablation_table.py`, a written protocol, and a table of the November runs in
`MEASUREMENT.md`.

## Steps

1. `scripts/_stats.py` (in `scripts/`, so it does not touch `code_version`):
   - `iqm(x)`: mean of the middle 50% of values;
   - `boot_ci(x, stat=iqm, n=10_000, level=0.95, seed=0)`: percentile bootstrap over the seed axis;
   - `window(rows, key, share=(0.8, 1.0))`: mean of a `history.json` field over a share of updates.
     `key` may be dotted (`value.explained_variance`, `probe.thirst_dP`).
2. `scripts/ablation_table.py --root R [--kind validate] [--metrics ...] [--out ablations.md]`:
   - walk `R/<kind>/<design>/history.json`; split a trailing `_s<seed>` off the design name to group
     seeds;
   - for each design and metric report first-tenth, middle and last-fifth windows; where a design
     has ≥ 3 seeds give IQM and interval; where it has one, print the value and the word
     `single seed` in the interval column — never a bare number that looks like a result;
   - difference from the named baseline design (`--baseline caveman`) with a paired-by-seed
     bootstrap interval when seeds match;
   - default metrics: `entropy`, `mean_age_at_death`, `survival_score_per_world_day`,
     `value.explained_variance`, `imitation_loss`, `watched_fraction`, `learned_share`,
     `world_model.trust_in_ideas`, `per_output.action.approx_kl`, `agent_sps`.
   - four of those mislead in old runs and the table must say so in its header: `entropy`,
     `entropy_coef` and `watched_fraction` count absent brains as zero, so divide by the share of
     slots alive before comparing runs; `mean_age_at_death` counts only the dead. For runs made
     after T-04, use `entropy_live`, `watched_fraction_live` and `value.survival_ev` instead.
3. `docs/PROTOCOL.md`: seeds (3 to screen, 5 to decide a gate, 10 before a result is written up; `DESIGN.md` D-10), the statistic (IQM, 95% bootstrap over
   seeds), what a gate sentence must look like ("exceeds control X, interval excluding zero"), and
   the rule that a single-seed number is labelled as one wherever it appears.
4. Run it on the November root. The files are on Drive under folder
   `1T-mpxtiyLkPy0134B3sRq13RXHBm2Stf`, in `intel_f5550cf9ebbd_society30_w4/validate/`. From Colab:
   `python scripts/ablation_table.py --root /content/drive/MyDrive/<path>/intel_f5550cf9ebbd_society30_w4`.
5. Paste the table into `MEASUREMENT.md` §0 under a new heading "The November ablations, read", with
   one sentence per ablation saying what it changed and that each is a single seed.

## Tests  (`tests/test_stats.py`, new)

- `iqm([1,2,3,100]) == 2.5`; `boot_ci` of a constant vector is that constant twice.
- `window` handles dotted keys and rows where the key is absent.
- `ablation_table.py` on a temp folder with two designs x three seeds of synthetic rows prints both,
  with an interval; with one seed it prints `single seed`.
- The seed suffix parser: `a0.5_f1.0_s2` → design `a0.5_f1.0`, seed 2; `caveman` → seed `None`.

## Done when

The tests pass and the November table is in `MEASUREMENT.md`. If the files cannot be reached, the
ticket is still done when the script and protocol are merged; say plainly that step 4 is open.
