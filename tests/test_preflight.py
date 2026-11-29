"""scripts/preflight.py: does a run fit, and how fast does it go, before it is started
(docs/tickets/T-05).

Two runs died of memory six minutes in on a 12 GB card on 2026-11-23 because nobody sized them,
and the tool to do it (train_phase2.py --memory-report) was already in the repo. These tests pin
the decisions preflight makes from what the trainer and the driver report; nothing here needs JAX
or a GPU.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pf():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("agon_preflight", ROOT / "scripts" / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REPORT = ('backend=gpu devices=[CudaDevice(id=0)]\n'
          '{"temp_GiB": 3.71, "arguments_GiB": 0.42, "output_GiB": 0.4, "agents": 8, "worlds": 16, "agent_chunk": 0}\n')


# ------------------------------------------------------------------ reading the trainer's estimate

def test_the_memory_report_is_read_out_of_the_trainers_output(pf):
    r = pf.parse_memory_report(REPORT)
    assert (r["temp_GiB"], r["arguments_GiB"], r["output_GiB"]) == (3.71, 0.42, 0.4)
    assert pf.need_gib(r) == pytest.approx(4.53)


def test_output_with_no_report_in_it_is_not_mistaken_for_one(pf):
    assert pf.parse_memory_report("Traceback (most recent call last):\n  RESOURCE_EXHAUSTED\n") is None
    assert pf.parse_memory_report('{"update": 1, "agent_steps": 2048}\n') is None


# ------------------------------------------------------------------ fits or not

def test_a_run_needs_headroom_not_just_room(pf):
    assert pf.fits(8.0, 10.0)
    assert not pf.fits(9.0, 10.0), "9 of 10 GiB leaves nothing for the allocator: 85% is the line"
    assert not pf.fits(20.0, 10.0)


class Fake:
    """Stands in for the two ways preflight starts the trainer, and records what was asked."""

    def __init__(self, report=REPORT, rows=((100.0, 2048), (220.0, 4096), (230.0, 6144), (240.0, 8192)), rc=0,
                 timed_rc=0, err=""):
        self.report, self.rows, self.rc, self.timed_rc, self.err = report, rows, rc, timed_rc, err
        self.calls = []

    def once(self, cmd):
        self.calls.append(("once", cmd))
        return self.rc, self.report, self.err

    def timed(self, cmd):
        self.calls.append(("timed", cmd))
        return self.timed_rc, list(self.rows), self.err


def test_a_run_that_does_not_fit_is_reported_and_never_started(pf):
    big = REPORT.replace('"temp_GiB": 3.71', '"temp_GiB": 19.18')
    fake = Fake(report=big)
    row = pf.size_one(16, "stage1", free_gib=10.0, run_once=fake.once, run_timed=fake.timed)
    assert row["fits"] is False and row["need_gib"] == pytest.approx(20.0) and row["sps"] is None
    assert [kind for kind, _ in fake.calls] == ["once"], "only the estimate was run"


def test_a_run_that_fits_is_timed_for_a_few_updates(pf):
    fake = Fake()
    row = pf.size_one(16, "stage1", free_gib=10.0, run_once=fake.once, run_timed=fake.timed, updates=4)
    assert row["fits"] is True and row["sps"] == pytest.approx(204.8)
    kinds = [kind for kind, _ in fake.calls]
    assert kinds == ["once", "timed"]
    once, timed = fake.calls[0][1], fake.calls[1][1]
    assert "--memory-report" in once and "--memory-report" not in timed
    assert timed[timed.index("--probe-every") + 1] == "0", "the probe would be timed as if it were training"
    assert timed[timed.index("--worlds") + 1] == "16" and timed[timed.index("--preset") + 1] == "stage1"


def test_the_trainers_own_flags_are_passed_to_both(pf):
    fake = Fake()
    pf.size_one(8, "stage1", free_gib=10.0, run_once=fake.once, run_timed=fake.timed,
                agent_chunk=4, extra=["--no-sleep-learning"])
    for _, cmd in fake.calls:
        assert cmd[cmd.index("--agent-chunk") + 1] == "4" and "--no-sleep-learning" in cmd


def test_an_estimate_that_fails_is_an_error_row_and_nothing_is_timed(pf):
    fake = Fake(report="", rc=1, err="RESOURCE_EXHAUSTED: Out of memory while trying to allocate 4.01GiB")
    row = pf.size_one(64, "society30", free_gib=10.0, run_once=fake.once, run_timed=fake.timed)
    assert row["fits"] is None and "RESOURCE_EXHAUSTED" in row["error"]
    assert [kind for kind, _ in fake.calls] == ["once"]


def test_a_run_that_fits_on_paper_and_dies_for_real_says_so(pf):
    """The estimate is XLA's, for one compiled update. It has been wrong before."""
    fake = Fake(rows=(), timed_rc=1, err="RESOURCE_EXHAUSTED: Out of memory")
    row = pf.size_one(16, "stage1", free_gib=10.0, run_once=fake.once, run_timed=fake.timed)
    assert row["fits"] is False and row["sps"] is None and "RESOURCE_EXHAUSTED" in row["error"]


# ------------------------------------------------------------------ speed, with compilation left out

def test_speed_is_measured_after_both_compilations(pf):
    """The trainer compiles twice: before the first update and again before the second (measured:
    95 s, then 119 s, then 16 s per update). Its own agent_sps averages both in. Here the rate runs
    from the SECOND row to the last, so neither is in it. The first real preflight on this machine
    timed three updates from the first row and reported 26 steps/s for a run doing about 60."""
    rows = [(100.0, 2048), (220.0, 4096), (230.0, 6144), (240.0, 8192)]
    assert pf.steady_sps(rows) == pytest.approx(204.8)
    assert pf.steady_sps(rows[:2]) is None, "two rows span the second compilation and nothing else"
    assert pf.steady_sps(rows[:1]) is None and pf.steady_sps([]) is None


def test_hours_are_printed_in_the_unit_that_reads(pf):
    assert pf.duration(1e8, 5000) == "5.6 h"
    assert pf.duration(2e6, 5000) == "7 min"
    assert pf.duration(1e8, 200) == "5.8 days"
    assert pf.duration(1e8, None) == "—"


# ------------------------------------------------------------------ what to run

def _row(worlds, fits, sps=None, need=1.0):
    return {"worlds": worlds, "fits": fits, "sps": sps, "need_gib": need, "free_gib": 10.0, "error": None}


def test_the_recommendation_is_the_fastest_that_fits(pf):
    rows = [_row(8, True, 900.0), _row(16, True, 1500.0), _row(32, True, 1400.0), _row(64, False)]
    assert pf.recommend(rows) == 16


def test_an_estimate_alone_is_never_a_recommendation(pf):
    """Measured on this machine: XLA estimated 3.3 GiB for a run that was then killed with 7.2 GiB
    free. The estimate can rule a run out. Only a run that actually ran can be recommended."""
    assert pf.recommend([_row(8, True), _row(16, True), _row(32, False)]) is None
    assert pf.recommend([_row(8, True, 900.0), _row(16, True)]) == 8


def test_when_nothing_fits_there_is_no_recommendation(pf):
    assert pf.recommend([_row(8, False), _row(16, None)]) is None


def test_the_table_says_what_does_not_fit_and_how_long_what_does_will_take(pf):
    out = pf.table([_row(8, True, 5000.0, need=1.5), _row(64, False, need=20.0)], slots=8)
    assert "does not fit" in out and "5.6 h" in out and "7 min" in out
    assert "8" in out.splitlines()[2] and "1.5" in out.splitlines()[2]


# ------------------------------------------------------------------ the device

def test_free_and_total_memory_are_read_from_nvidia_smi(pf):
    m = pf.parse_gpu_memory("3932, 12227\n")
    assert m["free_gib"] == pytest.approx(3932 / 1024) and m["total_gib"] == pytest.approx(12227 / 1024)


def test_a_card_mostly_held_by_something_else_gets_a_warning_naming_what_to_do(pf):
    """2026-11-23: JAX was handed 3.84 GiB of a 12 GiB card under WSL and a 4.01 GiB block failed."""
    w = pf.memory_warning({"free_gib": 3.84, "total_gib": 11.94}, holders=["chrome.exe 2100 MiB", "dwm.exe 900 MiB"])
    assert w and "3.8" in w and "chrome.exe" in w and "XLA_PYTHON_CLIENT_PREALLOCATE=false" in w


def test_a_mostly_free_card_gets_no_warning(pf):
    assert pf.memory_warning({"free_gib": 11.2, "total_gib": 11.94}, holders=[]) is None


def test_the_result_can_be_pasted_back_as_one_json_line(pf):
    rows = [_row(8, True, 5000.0, need=1.5)]
    line = pf.paste_line("stage1", {"free_gib": 11.2, "total_gib": 11.94, "device": "NVIDIA GeForce RTX 5070"}, rows, 8)
    d = json.loads(line)
    assert d["preset"] == "stage1" and d["recommended_worlds"] == 8 and d["rows"][0]["sps"] == 5000.0
    assert "\n" not in line


def test_a_run_the_system_killed_is_called_what_it_is(pf):
    """The out-of-memory killer leaves no message: the process is simply gone, with signal 9. The
    first real preflight printed 'the trainer exited with an error' for exactly this."""
    for rc in (-9, 137):
        fake = Fake(rows=(), timed_rc=rc, err="")
        row = pf.size_one(2, "stage1", free_gib=7.2, run_once=fake.once, run_timed=fake.timed)
        assert row["fits"] is False and "killed" in row["error"] and "memory" in row["error"]


def test_the_table_tells_an_estimate_apart_from_a_run_that_was_made(pf):
    out = pf.table([_row(8, True, 5000.0, need=1.5), _row(16, True, need=3.3), _row(64, False, need=20.0)], slots=8)
    assert "XLA estimate" in out.splitlines()[0]
    assert "not timed" in out.splitlines()[3]
