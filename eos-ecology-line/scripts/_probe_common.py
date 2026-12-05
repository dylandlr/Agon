"""Shared by the probes that need a real world: an EnvConfig built from a preset exactly the way
scripts/train_phase2.py builds it, with any preset field overridden.

    env_cfg, preset = build("society30", agents=8, founders=8)

Kept in scripts/, not lifesim/, on purpose: lifesim/*.py is hashed into `code_version`, and a
measuring instrument must not invalidate the runs it measures.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifesim.config import EnvConfig, living_world, with_reproduction, with_tick_minutes, with_time_scale  # noqa: E402
from lifesim.presets import PRESETS  # noqa: E402
from lifesim.threats import with_threats  # noqa: E402


def build(name: str, gamma: float = 0.997, **over):
    """(EnvConfig, preset dict). Mirrors train_phase2.main() step for step; if that changes, this
    must too -- tests/test_probe_common.py compares the two on every preset."""
    p = dict(PRESETS[name])
    p.update(over)
    c = EnvConfig(grid_size=p["grid"], n_agents=p["agents"], reward_mode=p["reward_mode"], shaping_gamma=gamma,
                  skills=p["slate"] == "caveman")
    if p["world"] == "living":
        c = living_world(c)
    c = with_time_scale(c, p.get("days_per_year", 40), p["days_per_bio_year"])
    if p["reproduction"]:
        births = {} if p.get("conception_per_bio_year") is None else {"conception_per_bio_year": p["conception_per_bio_year"]}
        c = with_reproduction(c, n_founders=p["founders"] or None, **births)
    c = with_threats(c, predators=1.0, disease=1.0, hazards=1.0)
    c = with_tick_minutes(c, p["tick_minutes"])
    c = dataclasses.replace(c, max_steps=int(round(p["episode_years"] * c.year_length)))
    return c, p
