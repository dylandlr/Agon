# T-05  Know whether a run fits and how long it takes before starting it

| | |
|---|---|
| Stage | foundation |
| Fixes | C-3, and the two wasted runs of November 23 |
| Depends on | T-01 |
| Changes `code_version` | no |
| Size | small |
| Status | **done 2026-11-30.** Script done 2026-11-29; the RTX 5070 table is in `DESIGN.md` §6: 8 worlds run at 4,009 slot-steps/s, 16 run out of memory. See "What was built differently" and "The first run on the RTX 5070" |

## Why

Two runs died of memory six minutes in on the 12 GB card because nobody sized them first — and the
tool to do it, `train_phase2.py --memory-report`, was already in the repo. Speed at 8 slots is also
unmeasured; every hour figure in `DESIGN.md` §6 is an extrapolation until it is.

## Outcome

`python scripts/preflight.py --preset stage1 --worlds 8 16 32` prints a table and a recommendation.

## Steps

1. `scripts/preflight.py --preset P --worlds W1 W2 ... [--agent-chunk K] [--updates 3] [extra
   trainer flags]`. For each world count, as a subprocess so a failure cannot poison the next:
   - run `train_phase2.py ... --memory-report` and parse `temp_GiB`, `arguments_GiB`, `output_GiB`;
   - read the device's free memory (`nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`;
     on CPU use `psutil.virtual_memory().available`);
   - if `temp + arguments + output` is under 85% of free, run `--updates` real updates with
     `--log-every 1` into a temp folder and read `agent_sps` from the last row (the first includes
     compilation);
   - otherwise mark the row `does not fit` and do not run it.
2. Print: worlds, estimated GiB, free GiB, fits?, slot-steps/s, and hours for 1e8 and 2e6.
   Recommend the largest world count that fits.
3. Under WSL, print the device's free memory first and, if it is below 75% of total, say which
   Windows processes hold the rest (`nvidia-smi --query-compute-apps=...`). The November failure
   began with JAX being handed 3.84 GiB of a 12 GiB card.
4. `README.md` "Running on your own computer": one paragraph — run preflight before anything
   longer than ten minutes.

## What was built differently

The first real runs of the script on this machine (8 GB, CPU) changed three things in it.

1. **An estimate that fits is not a recommendation.** Without `--agent-chunk`, XLA estimated
   3.3 GiB for stage 1 at 2 worlds. The run was then killed by the system with 7.2 GiB free. So the
   estimate was less than half of the real peak, on CPU at least. The script recommends only a
   world count whose timed run completed; an estimate can only rule one out. The column is headed
   "XLA estimate GiB", not "needs".
2. **Speed is measured after both compilations.** The trainer compiles before the first update and
   again before the second (measured earlier: 95 s, 119 s, then 16 s per update). The first version
   timed from the first row and reported 26 slot-steps/s for a run doing about 60. It now times from
   the second row to the last, and runs 5 updates by default.
3. **A run the system kills says so.** The out-of-memory killer leaves no message; the first
   version printed "the trainer exited with an error".
4. It stops at the first world count that does not run, since larger ones will not either.
5. It prints one JSON line to paste back, with the device, free memory and every row.
6. It reads free memory from `nvidia-smi` and warns when under 75% of the card is free, naming the
   processes `nvidia-smi` lists and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Under WSL, Windows
   processes are usually not listed; the warning says so.

## The first run on the RTX 5070 (2026-11-30)

Through `agon_preflight.sh` (clone at `b7562c5`, `code_version` `63300ddd75f3`, JAX 0.12.1 on the
GPU, 110 fast tests passed first). 7.6 of 11.9 GiB was free; Windows held 4.1 GiB.

- **8 worlds** ran: XLA estimate 2.8 GiB, **4,009 slot-steps/s** (501 per brain), so 2e6 steps in
  8 min and 1e8 in 6.9 h.
- **16 worlds** did not: XLA estimated 5.3 GiB, under the 6.46 GiB the 85% margin allows, so the
  timed run started, and died with `RESOURCE_EXHAUSTED` allocating 4.66 GiB in `jit_update`. This
  is the second time the estimate said "fits" for a run that did not (the first was on CPU,
  above), and it confirms the rule that only a completed run is recommended. Why the real peak
  exceeds the estimate has not been measured. Two things that may matter and were not varied:
  JAX's default preallocation (75% of the card's total, which was not free), and how much
  Windows was using at the moment the run allocated.
- Not run: 32 and 64 worlds (the script stops at the first failure), `--agent-chunk`, and
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Any of them could change the 16-world result.

## Tests  (`tests/test_preflight.py`, new)

- The parser reads a recorded `--memory-report` line.
- A fake report of 20 GiB against 10 GiB free yields `does not fit` and launches nothing.
- The hours column: 1e8 slot-steps at 5,000/s prints `5.6 h`.

## Done when

The tests pass, and the table for `stage1` at 8, 16 and 32 worlds on the RTX 5070 is pasted into
`DESIGN.md` §6 in place of the estimates. This last step needs your machine.
