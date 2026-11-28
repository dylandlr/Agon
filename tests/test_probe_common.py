"""scripts/_probe_common.build must give the world train_phase2.py gives.

The probes that measure the real learner (gradient shares, tick profile, trunk health) build their
EnvConfig through `build`. If it drifted from the trainer, every one of those measurements would be
of a world no run uses, and nothing would say so. Two guards: the derived numbers for each preset,
and the order in which the trainer applies its config helpers.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _probe_common as P  # noqa: E402


@pytest.mark.parametrize("name,day,year,max_steps,adult,slots,founders", [
    ("society30", 48, 1920, 48_000, 28_800, 64, 8),
    ("society", 1440, 57_600, 1_440_000, 864_000, 16, 8),
])
def test_presets_build_to_the_numbers_the_review_quotes(name, day, year, max_steps, adult, slots, founders):
    c, p = P.build(name)
    assert (c.day_length, c.year_length, c.max_steps) == (day, year, max_steps)
    assert int(c.adult_years * c.ticks_per_bio_year) == adult
    assert (c.n_agents, c.n_founders) == (slots, founders)
    assert c.reward_mode == "survival" and c.skills


def test_rates_are_rescaled_with_the_tick():
    """alive_reward is per tick, so a 1-minute tick is worth 1/30 of a 30-minute one, and the shaping
    discount is the 30th root: the two the return identity depends on."""
    c30, _ = P.build("society30")
    c1, _ = P.build("society")
    assert c1.alive_reward == pytest.approx(c30.alive_reward / 30)
    assert c1.shaping_gamma == pytest.approx(c30.shaping_gamma ** (1 / 30))
    assert c1.death_penalty == c30.death_penalty          # per act, not per tick


def test_overrides_reach_the_config():
    c, p = P.build("society30", agents=8, founders=8)
    assert (c.n_agents, c.n_founders) == (8, 8) and p["agents"] == 8


def test_the_trainer_applies_the_helpers_in_the_same_order():
    """Order matters: with_tick_minutes rescales what with_reproduction and with_threats set."""
    order = ["living_world", "with_time_scale", "with_reproduction", "with_threats", "with_tick_minutes"]

    def seq(path, start):
        src = (ROOT / path).read_text()
        body = src[src.index(start):]
        found = [(m.start(), m.group(1)) for m in re.finditer(r"=\s*(living_world|with_time_scale|with_reproduction|with_threats|with_tick_minutes)\(", body)]
        return [n for _, n in sorted(found)][:5]

    assert seq("scripts/train_phase2.py", "base = EnvConfig()") == order
    assert seq("scripts/_probe_common.py", "def build") == order


def test_biological_time_is_only_scaled_with_reproduction():
    """The trap in docs/REVIEW.md O-6, pinned: this is why stage 1 keeps reproduction on."""
    import dataclasses
    from lifesim.config import EnvConfig, with_reproduction, with_time_scale
    plain = with_time_scale(EnvConfig(n_agents=8), 40, 40.0)
    assert plain.ticks_per_bio_year == pytest.approx(20000 / 70)          # unchanged by --days-per-bio-year
    repro = with_reproduction(plain, n_founders=8)
    assert repro.ticks_per_bio_year == pytest.approx(48 * 40)
