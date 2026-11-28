# T-05  Know whether a run fits and how long it takes before starting it

| | |
|---|---|
| Stage | foundation |
| Fixes | C-3, and the two wasted runs of November 23 |
| Depends on | T-01 |
| Changes `code_version` | no |
| Size | small |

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

## Tests  (`tests/test_preflight.py`, new)

- The parser reads a recorded `--memory-report` line.
- A fake report of 20 GiB against 10 GiB free yields `does not fit` and launches nothing.
- The hours column: 1e8 slot-steps at 5,000/s prints `5.6 h`.

## Done when

The tests pass, and the table for `stage1` at 8, 16 and 32 worlds on the RTX 5070 is pasted into
`DESIGN.md` §6 in place of the estimates. This last step needs your machine.
