# T-06  Tests that finish, a log that appends, and docs that match the code

| | |
|---|---|
| Stage | foundation |
| Fixes | C-5, C-6, E-5, review §4 item 3 |
| Depends on | — |
| Changes `code_version` | yes (`scripts/train_phase2.py`) |
| Size | small |
| Status | **step 1 done 2026-11-30**: `pytest -m "not slow"` runs 300 tests in 35 s, see below. **Step 3 done 2026-11-29** (`history.jsonl`, 9 tests). Step 4's two `MEASUREMENT.md` items were done on 2026-11-28. Open: step 2 (CI) and the `README.md` opening in step 4 |

## Steps

1. **Fast tier.** In `pyproject.toml` register a `slow` marker. Time every test file once
   (`pytest --durations=0 -q`, in four batches so no batch passes the two-hour limit) and mark every
   test over 20 seconds `@pytest.mark.slow`. Target: `pytest -m "not slow"` under five minutes on 2
   CPUs. Document both commands in `README.md` "Checking everything".
2. **CI on working branches.** In `.github/workflows/ci.yml` add `measurement` and `ecology` to the
   `push` branches for the syntax job and the fast tier only; the four slow shards stay on pull
   requests.
3. **Append-only log.** In `train_phase2.py` also append each row to `<out>/history.jsonl` (one
   JSON object per line, `flush` + `os.fsync`). `history.json` stays, so every existing reader keeps
   working. On `--resume`, if `history.json` is missing but `history.jsonl` exists, rebuild from it.
4. **Docs.**
   - `README.md`: replace the opening "Phase 1 implementation…" paragraph with two sentences on what
     the project is now, and delete "What the system does not yet do: reproduction".
   - `MEASUREMENT.md` §0 "The target is not empty…": the phrase "one gradient step per sleep" is
     wrong for the runs it describes (they took 16 steps per rollout). Replace with what is known:
     the cause of the unfitted critic is open, and `REVIEW.md` §2.5–2.7 lists three candidates.
   - `MEASUREMENT.md` §5c: add the `stage1` column.

## Evidence for step 1: the first full run (2026-11-30)

The whole suite was run once on the sandbox (2 CPUs, about 8 GB RAM, no GPU, `JAX_PLATFORMS=cpu`,
one process, no `-n`). **562 of 562 passed, none failed.** Commit `80d2e89`, `code_version`
`63300ddd75f3`.

- **It does not fit in one two-hour batch.** The first batch reached 501 tests at the two-hour
  limit; the rest took two more batches. Total wall time was over three hours.
- **Memory.** One process grows to about 5.9 GB and then stays there. On a machine with 8 GB that
  is close to the limit; on 4 GB it would not run in one process.
- **One test is most of the time.** `test_viability.py::test_a_competent_band_persists_and_its_children_reproduce`
  took **4,186 s (1 h 10 min)** alone. Its comment says it is sized for CI's CPUs; CI gives each
  shard 120 minutes, so it fits there, but it is the first test to mark `slow`.
- **Other tests over 20 s that were timed:**

  | test | seconds |
  |---|---|
  | `test_world_model.py::test_world_model_learns_to_predict_its_own_state` | 134.9 |
  | `test_world_model.py::test_learner_on_outside_experience_matches_learning_with_acting_values` | 87.6 |
  | `test_world.py::test_classic_world_has_only_the_four_old_grounds_and_no_weather_fields_in_use` | 44.3 |
  | `test_world.py::test_rain_is_local_and_moves_with_the_wind` | 25.8 |
  | `test_world.py::test_drinking_marsh_desert_thirst_and_snow_slows_walking` | 22.0 |

- **What was missing then.** Per-test times for the first 501 tests were lost: that batch was
  stopped at the limit before pytest printed its `--durations` table. That gap is closed below.

## How step 1 was finished (2026-11-30)

The plan above (time once, mark everything over 20 s) did not work as written, for a reason worth
knowing before anyone changes the slow list.

1. **Every test timed.** A small pytest plugin wrote each test's setup, run and teardown time to a
   file as it finished, so a stopped batch loses nothing. All 562 tests plus the 4 of
   `tests/test_test_tiers.py` passed.
2. **One process runs out of memory.** The single-process run was killed by the out-of-memory
   killer at about 6.1 GB (not by the time limit); the 34 tests it had not finished passed in a
   fresh process. The full suite therefore needs batches on an 8 GB machine.
3. **The cutoff moved from 20 s to 10 s**, because 20 s left an estimated 716 s in the fast tier
   against 283 s at 10 s. 147 tests were marked (commit `77cf2cc`).
4. **That fast tier took 1,015 s, not about 283 s.** A test's time depends on which tests ran
   before it in the same process. With the slow tests left out, the first quick test in a file
   paid a cost a slow test used to pay: for example
   `test_log_readings.py::test_with_everyone_present_the_old_and_new_entropy_agree` went from
   0.0 s to 60.4 s, and `test_fauna.py` from 26 s to 181 s. The tests did not change. What the
   shared cost is was not measured.
5. **So every remaining test was timed alone**, one per fresh process (415 tests, 3,673 s, none
   failed). A test's time alone does not depend on order. The split was sharp: 296 tests took 5 s
   or less (54 s together), then a gap, then tests of 10 to 63 s. Every test over 5 s alone was
   marked too: 119 more, 266 in all (commit `f152957`).
6. **Result:** `pytest -m "not slow" -q` selects 300 of 566 tests and passed in **35 s wall time,
   709 MB peak**, one process, 2 CPUs, no GPU, `code_version` `63300ddd75f3`.

`tests/slow_tests.txt` lists every slow test with its time and which pass marked it.
`tests/test_test_tiers.py` fails if a listed test is not marked, or a marked one is not listed.
**To add a slow test:** decorate it and add its line, measured alone in a fresh process; a time
taken from inside a larger run can be near zero for a test that costs a minute on its own.

## What was built differently (step 3)

- `history.jsonl`'s first line is the run's arguments, so the folder's identity (T-02) survives the
  loss of `history.json` as well as its rows do.
- **A defect found on the way:** resuming from a checkpoint older than the last logged row left the
  rows in between in the log and then logged them again (`--ckpt-every 10`, a crash at update 17:
  rows 11 to 17 twice). Rows past the checkpoint are now dropped on resume, and a row that appears
  twice in the lines is read once, the later one.
- When the two files disagree the longer record is used (a crash between appending a line and
  rewriting `history.json` leaves the lines one ahead).

## Tests

- `tests/test_history_log.py`: three rows written → three lines in `history.jsonl`, each valid
  JSON; deleting `history.json` and resuming restores all three.
- `pytest -m "not slow" -q` completes.

## Done when

The fast tier runs in under five minutes and is the command in `README.md`.
