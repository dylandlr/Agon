# T-06  Tests that finish, a log that appends, and docs that match the code

| | |
|---|---|
| Stage | foundation |
| Fixes | C-5, C-6, E-5, review §4 item 3 |
| Depends on | — |
| Changes `code_version` | yes (`scripts/train_phase2.py`) |
| Size | small |
| Status | **step 3 done 2026-11-29** (`history.jsonl`, 9 tests). Step 4's two `MEASUREMENT.md` items were done on 2026-11-28. Open: step 1 (fast test tier), step 2 (CI), and the `README.md` opening in step 4 |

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
