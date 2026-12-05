"""The research presets and the guard against running research at the wrong tick length
(docs/tickets/T-01, docs/DESIGN.md D-1 and D-2).

Everything diagnosed in docs/MEASUREMENT.md ran on `society30`. `experiment.py probe` ran
`society`: 1-minute ticks, another world, and a learner path that takes at most one gradient step
per rollout. The two were mixed up once and a night's comparison was sized on the wrong one.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lifesim.presets import PRESETS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _probe_common as pc  # noqa: E402

ENV = {**os.environ, "PYTHONPATH": str(ROOT), "JAX_PLATFORMS": "cpu"}


def _run(script, *argv):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *argv], capture_output=True, text=True,
                          env=ENV, cwd=ROOT, timeout=120)


# ------------------------------------------------------------------ stage 1: founders only

def test_stage1_fills_every_slot_with_a_founder():
    cfg, _ = pc.build("stage1")
    assert (cfg.n_agents, cfg.n_founders) == (8, 8)


def test_stage1_is_the_society30_world_and_clock():
    """Same map, same half-hour tick, same calendar and episode as the runs already diagnosed, so a
    stage 1 result can be set beside them."""
    cfg, _ = pc.build("stage1")
    ref, _ = pc.build("society30")
    assert (cfg.grid_size, cfg.day_length, cfg.year_length, cfg.max_steps) == (32, 48, 1920, 48000)
    assert (cfg.grid_size, cfg.day_length, cfg.year_length, cfg.max_steps) == \
        (ref.grid_size, ref.day_length, ref.year_length, ref.max_steps)


def test_stage1_keeps_biological_time_scaled():
    """Biological time is only scaled inside with_reproduction() (review O-6). With it off a year of
    age is 286 ticks and founders die of old age within about 250 days."""
    cfg, _ = pc.build("stage1")
    ref, _ = pc.build("society30")
    assert cfg.ticks_per_bio_year == 1920
    assert cfg.max_age == ref.max_age and cfg.max_age > 20000


def test_stage1_has_no_births_even_after_a_founder_dies():
    """Eight founders in eight slots leave no room for a child only while all eight live. The
    first death frees a slot, and a child born into it would take over a dead stranger's brain
    (review L-7), which is exactly what stage 1 exists to avoid. So conception is switched off
    outright; env.py: conceive = could_conceive & (u < conception_prob)."""
    cfg, p = pc.build("stage1")
    assert p["conception_per_bio_year"] == 0.0
    assert cfg.reproduction and cfg.conception_prob == 0.0


def test_stage2_has_room_to_grow_and_can_conceive():
    cfg, _ = pc.build("stage2")
    assert (cfg.n_agents, cfg.n_founders) == (32, 16)
    assert cfg.conception_prob > 0 and cfg.ticks_per_bio_year == 1920


def test_the_presets_already_diagnosed_are_unchanged():
    """Adding a way to switch conception off must not move anything for the old presets."""
    for name in ("society", "society30", "tribe", "realtime"):
        assert "conception_per_bio_year" not in PRESETS[name]
    cfg, _ = pc.build("society30")
    assert cfg.conception_prob > 0 and (cfg.n_agents, cfg.n_founders) == (64, 8)


# ------------------------------------------------------------------ the trainer

def test_the_trainer_resolves_stage1_the_same_way():
    import json
    out = json.loads(_run("train_phase2.py", "--preset", "stage1", "--print-args-hash").stdout)["args"]
    assert (out["agents"], out["founders"], out["tick_minutes"], out["conception_per_bio_year"]) == (8, 8, 30.0, 0.0)
    assert out["reproduction"] is True and out["steps"] == 128


def test_biological_time_without_reproduction_is_refused():
    """--days-per-bio-year was accepted and silently ignored unless --reproduction was also given."""
    p = _run("train_phase2.py", "--days-per-bio-year", "40", "--agents", "4", "--worlds", "1", "--ticks", "32",
             "--out", "/nonexistent/never-written")
    assert p.returncode != 0
    assert "--reproduction" in p.stderr and "biological time" in p.stderr
    assert "Traceback" not in p.stderr


# ------------------------------------------------------------------ the harness

def test_a_research_experiment_at_one_minute_ticks_is_refused(tmp_path):
    p = _run("experiment.py", "core", "--root", str(tmp_path), "--preset", "society")
    assert p.returncode != 0
    assert "--allow-fine-ticks" in p.stderr and "1-minute" in p.stderr and "stage1" in p.stderr
    assert not any(tmp_path.iterdir()), "refused before anything is written"


def test_the_refusal_comes_before_the_persistence_gate(tmp_path):
    """The gate's own message ('no validated run') would hide the real problem."""
    p = _run("experiment.py", "stress", "--root", str(tmp_path), "--preset", "society")
    assert "--allow-fine-ticks" in p.stderr


def test_probe_is_now_showcase_and_the_old_name_still_works(tmp_path):
    """`probe` sounded like a measurement. It is the 1-minute showcase world. `--only 99` makes the
    command stop at the item list, after the kind has been resolved and before any work."""
    for name in ("showcase", "probe"):
        p = _run("experiment.py", name, "--root", str(tmp_path), "--only", "99")
        assert "invalid choice" not in p.stderr, name
        assert "--allow-fine-ticks" not in p.stderr, "the showcase is allowed its 1-minute ticks"
    assert "renamed" in p.stdout + p.stderr and "showcase" in p.stdout + p.stderr


def test_the_kind_list_in_the_docstring_matches_the_parser():
    src = (ROOT / "scripts" / "experiment.py").read_text()
    doc = src.split('"""')[1]
    assert "\nshowcase " in doc and "\nprobe " not in doc
    assert "stage1" in doc and "society30" in doc
