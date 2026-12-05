"""scripts/_stats.py and scripts/ablation_table.py: runs -> a table with intervals (docs/tickets/T-03).

Every diagnosis so far rested on one seed per condition with no interval. These pin the three
things the table is trusted for: the statistic (interquartile mean), the interval (percentile
bootstrap over seeds), and the rule that a single-seed number is never printed as if it were a
result.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(f"agon_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def st():
    return _load("_stats")


@pytest.fixture(scope="module")
def ab():
    return _load("ablation_table")


# ------------------------------------------------------------------ the statistic

def test_iqm_drops_the_top_and_bottom_quarter(st):
    assert st.iqm([1, 2, 3, 100]) == 2.5


def test_iqm_of_three_values_is_their_mean_because_a_quarter_of_three_is_nobody(st):
    assert st.iqm([1.0, 2.0, 6.0]) == pytest.approx(3.0)


def test_iqm_ignores_the_order_the_seeds_came_in(st):
    assert st.iqm([100, 3, 1, 2]) == st.iqm([1, 2, 3, 100])


# ------------------------------------------------------------------ the interval

def test_the_interval_of_a_constant_is_that_constant_twice(st):
    assert st.boot_ci([0.4, 0.4, 0.4, 0.4, 0.4]) == (0.4, 0.4)


def test_the_interval_contains_the_statistic_and_is_repeatable(st):
    x = [0.1, 0.5, 0.2, 0.9, 0.4]
    lo, hi = st.boot_ci(x)
    assert lo <= st.iqm(x) <= hi and lo < hi
    assert st.boot_ci(x) == (lo, hi), "same seed, same interval"


def test_a_clear_difference_excludes_zero_and_a_noisy_one_does_not(st):
    assert st.boot_ci([0.9, 1.1, 1.0, 1.2, 0.8])[0] > 0
    lo, hi = st.boot_ci([-1.0, 1.2, -0.8, 0.9, 0.1])
    assert lo < 0 < hi


# ------------------------------------------------------------------ reading a field over part of a run

ROWS = [{"entropy": float(i), "value": {"explained_variance": 10.0 * i}} for i in range(10)]


def test_window_takes_the_mean_over_a_share_of_the_updates(st):
    assert st.window(ROWS, "entropy", (0.8, 1.0)) == pytest.approx(8.5)        # rows 8 and 9
    assert st.window(ROWS, "entropy", (0.0, 0.1)) == pytest.approx(0.0)        # row 0


def test_window_follows_dotted_keys(st):
    assert st.window(ROWS, "value.explained_variance", (0.8, 1.0)) == pytest.approx(85.0)


def test_window_skips_rows_without_the_key(st):
    rows = ROWS[:8] + [{"entropy": 8.0}, {"entropy": 9.0, "probe": {"thirst_dP": 0.25}}]
    assert st.window(rows, "probe.thirst_dP", (0.8, 1.0)) == pytest.approx(0.25)


def test_window_is_none_when_no_row_in_it_has_the_key(st):
    assert st.window(ROWS, "probe.thirst_dP", (0.8, 1.0)) is None
    assert st.window([], "entropy") is None


# ------------------------------------------------------------------ run folders -> a table

def test_the_seed_is_split_off_the_design_name(ab):
    assert ab.split_seed("a0.5_f1.0_s2") == ("a0.5_f1.0", 2)
    assert ab.split_seed("caveman") == ("caveman", None)
    assert ab.split_seed("caveman_shared_trunk") == ("caveman_shared_trunk", None)
    assert ab.split_seed("imit_off_s10") == ("imit_off", 10)


def _write(root, kind, design, seed, level, n=20):
    name = design if seed is None else f"{design}_s{seed}"
    d = root / kind / name
    d.mkdir(parents=True)
    rows = [{"update": u, "survival_score_per_world_day": level + 0.01 * seed_or(seed) + 0.001 * u,
             "probe": {"thirst_dP": level / 10}} for u in range(n)]
    (d / "history.json").write_text(json.dumps({"args": {"seed": seed_or(seed)}, "history": rows}))


def seed_or(seed):
    return 0 if seed is None else seed


@pytest.fixture
def two_designs(tmp_path):
    for s in range(3):
        _write(tmp_path, "g0", "base", s, 1.0)
        _write(tmp_path, "g0", "better", s, 2.0)
    return tmp_path


M = ["survival_score_per_world_day", "probe.thirst_dP"]


def test_two_designs_with_three_seeds_each_get_an_interval(ab, two_designs):
    out = ab.table(two_designs, "g0", M, baseline="base")
    lines = [l for l in out.splitlines() if l.startswith("| base") or l.startswith("| better")]
    assert len(lines) == 4, "one line per design per metric"
    assert all("[" in l and "]" in l for l in lines)
    assert "single seed" not in out


def test_the_difference_from_the_baseline_is_paired_by_seed(ab, two_designs):
    """`better` is `base` plus exactly 1.0 on every seed, so the paired difference is 1.0 with no
    spread, even though the seeds themselves differ."""
    out = ab.table(two_designs, "g0", ["survival_score_per_world_day"], baseline="base")
    row = next(l for l in out.splitlines() if l.startswith("| better"))
    assert "+1.000 [+1.000, +1.000]" in row


def test_one_seed_is_labelled_as_one_and_never_given_an_interval(ab, tmp_path):
    _write(tmp_path, "validate", "caveman", None, 1.0)
    _write(tmp_path, "validate", "caveman_no_retention", None, 1.5)
    out = ab.table(tmp_path, "validate", ["survival_score_per_world_day"], baseline="caveman")
    rows = [l for l in out.splitlines() if l.startswith("| caveman")]
    assert len(rows) == 2 and all("single seed" in l for l in rows)
    assert not any("[" in l for l in rows)


def test_two_seeds_are_too_few_for_an_interval(ab, tmp_path):
    for s in range(2):
        _write(tmp_path, "g0", "base", s, 1.0)
    out = ab.table(tmp_path, "g0", ["survival_score_per_world_day"])
    assert "2 seeds, no interval" in out


def test_the_table_warns_about_the_fields_that_mislead(ab, two_designs):
    """entropy, entropy_coef and watched_fraction count absent brains as zero, and
    mean_age_at_death counts only the dead (docs/REVIEW.md 2.7, 2.9). A table that prints them
    without saying so repeats the mistake that cost this project a diagnosis."""
    out = ab.table(two_designs, "g0", ["entropy", "mean_age_at_death"])
    head = out.split("| design")[0]
    assert "entropy" in head and "absent brains" in head
    assert "mean_age_at_death" in head and "only" in head


def test_a_metric_no_run_logged_says_so_instead_of_printing_nan(ab, two_designs):
    out = ab.table(two_designs, "g0", ["value.unshaped_ev"])
    assert "not logged" in out and "nan" not in out.lower()


def test_a_missing_folder_is_an_error_not_an_empty_table(ab, tmp_path):
    with pytest.raises(SystemExit):
        ab.table(tmp_path, "g0", M)


def test_a_row_with_no_answer_is_skipped_not_counted_as_zero(st):
    """value.death_auc_gain is null in a window with no settled death."""
    rows = [{"value": {"death_auc_gain": None}}, {"value": {"death_auc_gain": 0.2}}, {"value": {"death_auc_gain": None}}]
    assert st.window(rows, "value.death_auc_gain", (0.0, 1.0)) == pytest.approx(0.2)


def test_the_default_table_leads_with_the_readings_that_can_be_trusted(ab):
    d = ab.DEFAULT_METRICS
    assert d[:3] == ["probe.thirst_dP", "probe.hunger_dP", "value.death_auc_gain_far"]
    assert "entropy" not in d and "watched_fraction" not in d and "mean_age_at_death" not in d
