"""history.jsonl: the log as an append-only file beside history.json (docs/tickets/T-06 step 3).

history.json is rewritten in full on every row. That is atomic (write beside, rename), but it is
one file holding everything, and anything that removes or truncates it removes the run's only
record. history.jsonl gets one line per row, flushed and synced, and can rebuild the other.

Also pinned here: resuming from a checkpoint older than the last logged row used to leave the rows
in between in the log and then log them again.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tp2():
    spec = importlib.util.spec_from_file_location("tp2_hist", ROOT / "scripts" / "train_phase2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ARGS = {"seed": 0, "preset": "stage1", "args_hash": "ff3048a45e16", "code_version": "42facf0f7f14"}
ROWS = [{"update": u, "agent_steps": 2048 * u, "value": {"death_auc_gain_far": None}} for u in (1, 2, 3)]


def _write(tp2, out, rows=ROWS, args=ARGS):
    tp2.start_log(out, args)
    for r in rows:
        tp2.append_row(out, r)


def test_each_row_is_one_valid_json_line(tp2, tmp_path):
    _write(tp2, tmp_path)
    lines = (tmp_path / "history.jsonl").read_text().splitlines()
    assert len(lines) == 4, "the run's arguments, then three rows"
    assert json.loads(lines[0]) == {"args": ARGS}
    assert [json.loads(l)["update"] for l in lines[1:]] == [1, 2, 3]


def test_starting_the_log_twice_does_not_write_the_arguments_twice(tp2, tmp_path):
    _write(tp2, tmp_path)
    tp2.start_log(tmp_path, ARGS)                     # a resume
    tp2.append_row(tmp_path, {"update": 4})
    lines = (tmp_path / "history.jsonl").read_text().splitlines()
    assert sum('"args"' in l for l in lines) == 1 and len(lines) == 5


def test_history_json_is_used_when_it_is_there(tp2, tmp_path):
    (tmp_path / "history.json").write_text(json.dumps({"args": ARGS, "history": ROWS[:2]}))
    assert tp2.load_history(tmp_path) == ROWS[:2]
    assert tp2.stored_args(tmp_path) == ARGS


def test_with_history_json_gone_the_log_and_the_arguments_come_back_from_the_lines(tp2, tmp_path):
    _write(tp2, tmp_path)
    assert not (tmp_path / "history.json").exists()
    assert tp2.load_history(tmp_path) == ROWS
    assert tp2.stored_args(tmp_path) == ARGS


def test_a_line_torn_by_a_crash_is_skipped(tp2, tmp_path):
    _write(tp2, tmp_path)
    with open(tmp_path / "history.jsonl", "a") as f:
        f.write('{"update": 4, "agent_ste')
    assert [r["update"] for r in tp2.load_history(tmp_path)] == [1, 2, 3]


def test_a_folder_with_no_log_has_no_history_and_no_arguments(tp2, tmp_path):
    assert tp2.load_history(tmp_path) == [] and tp2.stored_args(tmp_path) is None


def test_the_longer_record_wins_when_the_two_disagree(tp2, tmp_path):
    """A crash between appending a line and rewriting history.json leaves the lines one ahead."""
    _write(tp2, tmp_path)
    (tmp_path / "history.json").write_text(json.dumps({"args": ARGS, "history": ROWS[:2]}))
    assert [r["update"] for r in tp2.load_history(tmp_path)] == [1, 2, 3]


def test_rows_logged_twice_after_a_resume_are_read_once_the_later_one(tp2, tmp_path):
    rows = ROWS + [{"update": 2, "agent_steps": 4096, "second": True}, {"update": 3, "agent_steps": 6144, "second": True}]
    _write(tp2, tmp_path, rows)
    got = tp2.load_history(tmp_path)
    assert [r["update"] for r in got] == [1, 2, 3]
    assert "second" not in got[0] and got[1]["second"] and got[2]["second"]


def test_resuming_from_an_older_checkpoint_drops_the_rows_it_is_about_to_log_again(tp2):
    """--ckpt-every 10 and a crash at update 17: the checkpoint is at 10, the log runs to 17.
    Resuming replays 11 to 17. Without this they would be in the log twice."""
    rows = [{"update": u} for u in range(1, 18)]
    kept = tp2.rows_up_to(rows, 10)
    assert [r["update"] for r in kept] == list(range(1, 11))
    assert tp2.rows_up_to(rows, 17) == rows and tp2.rows_up_to([], 5) == []
