"""Named run settings, so every machine (CPU, Colab, HPRC) runs the identical experiment,
and a fingerprint of the simulation code, so runs from different versions are never mixed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# The current design: a reproducing society on a RimWorld-sized 250 x 250 world (at 1-minute ticks
# a cell is 67 m, so the map is 16.7 km across, 280 km^2: with the plant ecology, enough land to feed
# a band; the old 32 x 32 was 4.6 km^2, which starves 16 people on realistic plants), survival as the only reward,
# sleep, the cognitive map and convex needs (all on by default in the environment), and the
# "caveman" slate: given survival skills, with social life left to learning; in the "living"
# world (biomes, dynamic weather, a climate cycle); with a learned world model that imagines.
# Biological time: a year of age lasts 40 days, the same as a calendar year (40 days per year,
# days_per_year), so people age one year per year of seasons: adults at 15 years = 600 days, lives of
# decades. (It was 1 day per year of age, which aged founders out within a year or two of seasons,
# before their children grew up.) Training episodes last 25 years (1,000 days), so a child born early
# in one can reach adulthood within it.
PRESETS = {
    "society": dict(agents=16, founders=8, reproduction=True, reward_mode="survival",
                    grid=250, steps=192, encoder="conv", slate="caveman", world="living", world_model=True,
                    episode_years=25, days_per_bio_year=40.0, tick_minutes=1.0),
    # The same society at half-hour ticks on a 32 x 32 map (a cell is 2 km at walking pace, so the map
    # is 64 km across): 30x less compute per game day than "society", so a 1e8-step budget lives ~50
    # game years per world instead of ~2, enough for many generations. Coarser in time (a tick is half
    # an hour of doing one thing), and each cell's plants are those of a 4 km^2 patch.
    # 64 slots: a cap for training worlds that the world, not the cap, should bind. With 16 a scripted
    # band filled every slot and only died of age (one of three seeds aged out by day 87); with 32 it
    # still reached the cap at its peaks; with 64 it reached 64 too, so this is the highest that is
    # affordable rather than one never reached: the logs count conceptions the cap stopped
    # (conceptions_blocked_by_slot_cap; raise --agents if it is not ~0). Continuous worlds grow their
    # slots as needed (scripts/continuous_world.py, lifesim/grow.py), so they have no cap at all.
    "society30": dict(agents=64, founders=8, reproduction=True, reward_mode="survival",
                      grid=32, steps=128, encoder="conv", slate="caveman", world="living", world_model=True,
                      episode_years=25, days_per_bio_year=40.0, tick_minutes=30.0),
    # Stage 1 of the research plan (docs/DESIGN.md D-2): founders only. 8 slots, 8 adults, so no
    # compute goes to empty slots and each brain gets 8x the experience of society30 for the same
    # budget; otherwise the society30 world, tick and clock, so results can be set beside it.
    # reproduction stays True ON PURPOSE: with_reproduction() is where biological time is scaled
    # (max_age). Without it a year of age is 286 ticks and founders die of old age in ~250 days.
    # conception_per_bio_year=0 is what stops births. Eight founders in eight slots leave no room
    # for a child only until the first death frees a slot, and a child born into it would take over
    # a dead stranger's brain, which is what this stage exists to avoid.
    "stage1": dict(agents=8, founders=8, reproduction=True, reward_mode="survival",
                   grid=32, steps=128, encoder="conv", slate="caveman", world="living", world_model=True,
                   episode_years=25, days_per_bio_year=40.0, tick_minutes=30.0, conception_per_bio_year=0.0),
    # Stage 2 (D-3): the world the continuous runs start from. 16 founders, room to grow, births on.
    "stage2": dict(agents=32, founders=16, reproduction=True, reward_mode="survival",
                   grid=32, steps=128, encoder="conv", slate="caveman", world="living", world_model=True,
                   episode_years=25, days_per_bio_year=40.0, tick_minutes=30.0),
    # A band large enough for culture to accumulate: 64 slots (24 founders) on a 300 x 300 world
    # (RimWorld's large map; 400 km^2),
    # so food and space, not the slot count, limit numbers. About 4.5x the compute of "society".
    "tribe": dict(agents=64, founders=24, reproduction=True, reward_mode="survival",
                  grid=300, steps=192, encoder="conv", slate="caveman", world="living", world_model=True,
                  episode_years=25, days_per_bio_year=40.0, tick_minutes=1.0),
    # Real time: a 365-day year and real biological time (9-month pregnancies, adults at 15
    # calendar years, lives of decades). For realism checks of a single generation: no one born in a
    # run of this length grows up, so it cannot test persistence or culture across generations.
    "realtime": dict(agents=16, founders=8, reproduction=True, reward_mode="survival",
                     grid=250, steps=192, encoder="conv", slate="caveman", world="living", world_model=True,
                     episode_years=10, days_per_year=365, days_per_bio_year=365.0, tick_minutes=1.0),
}


def code_version() -> str:
    """Short hash of the simulation and learning code (lifesim/*.py, and the training and
    continuous-world scripts, which set the episode length and how lives continue). Changes
    whenever the world, the rewards or the learner change; identical on every machine."""
    h = hashlib.sha256()
    here = Path(__file__).parent
    scripts = [here.parent / "scripts" / f for f in ("train_phase2.py", "continuous_world.py")]
    for f in sorted(here.glob("*.py")) + [f for f in scripts if f.exists()]:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- run identity (docs/tickets/T-02)
# code_version says which CODE made a run. It says nothing about the ARGUMENTS, so two conditions
# sharing a folder used to resume each other's checkpoints unless the differing flag happened to be
# one of the two checked by name. A run folder now belongs to one argument set.
#
# Left out of the identity: where the run is written, how often it logs or checkpoints, and how
# long it runs -- extending a run is legitimate. agent_chunk is out too: it computes the same
# gradients in smaller pieces, and a run that ran out of memory must be resumable with it.
# probe_every is out because the probe only reads the weights.
VOLATILE = frozenset({"out", "resume", "log_every", "ckpt_every", "ticks", "memory_report", "allow_code_change",
                      "code_version", "args_hash", "print_args_hash", "agent_chunk", "probe_every"})


def _plain(v):
    """A value as it reads back from history.json (tuples become lists, paths become strings)."""
    return json.loads(json.dumps(v, default=str))


def identity(args: dict) -> dict:
    """The part of a run's arguments that makes it the run it is."""
    return {k: _plain(v) for k, v in sorted(args.items()) if k not in VOLATILE}


def args_hash(args: dict) -> str:
    """Short hash of a run's identity. Same on every machine; unchanged by --out, --ticks, --resume."""
    return hashlib.sha256(json.dumps(identity(args), sort_keys=True).encode()).hexdigest()[:12]


def args_diff(old: dict, new: dict) -> dict:
    """{key: (old, new)} for every identity argument that differs. A key one side lacks reads None."""
    a, b = identity(old), identity(new)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def resume_refusal(stored: dict | None, args: dict, allow: bool) -> str | None:
    """Why this command may not resume the run whose history.json holds `stored`, or None if it may.

    `allow` (--allow-code-change) lets a run from before the hash existed be resumed. It never lets
    a run be resumed under different arguments: that is a different experiment, not a newer one."""
    if not stored or "args_hash" not in stored:
        return None if allow else ("the run has no args_hash (it was made before run identity was recorded, or its "
                                   "history.json is missing), so it cannot be checked. Start a new --out, or pass "
                                   "--allow-code-change to resume it anyway.")
    if stored["args_hash"] == args_hash(args):
        return None
    diff = args_diff(stored, args)
    what = ", ".join(f"{k}: {o!r} -> {n!r}" for k, (o, n) in diff.items()) or "the stored hash does not match its own arguments"
    return f"the run was started with other arguments ({what}). That is a different experiment: use a new --out."
