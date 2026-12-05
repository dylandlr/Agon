"""The first G0 screen: one experiment merged from six tickets (docs/G0_SCREEN.md).

T-07, T-08, T-10, T-11, T-26 and the gate's untrained reference each defined their own comparison,
with their own baseline. Run one after another they would cost three baselines and weeks. Here
every condition that the existing flags can express is one arm of a single experiment against one
shared baseline, on the same seeds.

These tests pin that the arms are what the plan says they are, as the TRAINER resolves them: each
arm's recorded identity is asked of train_phase2.py itself, so a mistyped or renamed flag fails
here and not three hours into a GPU run.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "JAX_PLATFORMS": "cpu"}


@pytest.fixture(scope="module")
def ex():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("agon_experiment_g0", ROOT / "scripts" / "experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.PRESET = "stage1"
    return mod


def _args(root, **over):
    return SimpleNamespace(**{**dict(root=str(root), worlds=4, agent_steps=2e6, log_every=1, ckpt_every=10,
                                     gae_lambda=0.95, hazard_coef=0.0, agent_chunk=0, days=0), **over})


ARMS = ["base", "imit_off", "noret", "imit_off_noret", "plain", "plain_imit_off", "wm_off", "shared_trunk", "haz_0.5"]


# ------------------------------------------------------------------ what is in it

def test_the_screen_is_nine_arms_and_an_untrained_reference_on_three_seeds(ex):
    names = [n for n, _ in ex.items("g0")]
    assert names == [f"{a}_s{s}" for a in ARMS + ["untrained"] for s in (0, 1, 2)]


def test_every_run_carries_its_seed_and_probes_often_enough_to_draw_a_curve(ex):
    for name, extra in ex.items("g0"):
        seed = name.rsplit("_s", 1)[1]
        assert extra[extra.index("--seed") + 1] == seed, name
        last = len(extra) - 1 - extra[::-1].index("--probe-every")          # the last one given is the one used
        assert extra[last + 1] == ("1" if name.startswith("untrained") else "5"), name


def test_the_untrained_reference_never_learns_and_is_short(ex):
    """It exists to say what the probe and the critic check read on a network that never learns.
    Ten updates of that is as good as five hundred."""
    extra = dict(ex.items("g0"))["untrained_s0"]
    assert extra[extra.index("--lr") + 1] == "0"
    assert int(extra[extra.index("--ticks") + 1]) == 10 * 128


def test_the_untrained_reference_is_probed_on_every_update(ex):
    """Found by the first end-to-end run: probed every 5 updates, a 10-update run has probes on
    updates 1 and 6 and none in its last fifth, so the table printed 'not logged' for the one
    reading the reference exists to give."""
    extra = dict(ex.items("g0"))["untrained_s0"]
    assert extra[len(extra) - 1 - extra[::-1].index("--probe-every") + 1] == "1"


# ------------------------------------------------------------------ as the trainer resolves them

@pytest.fixture(scope="module")
def identities(ex, tmp_path_factory):
    args = _args(tmp_path_factory.mktemp("g0"))
    todo = dict(ex.items("g0"))
    return {arm: ex.trainer_identity(ex.train_cmd(f"{arm}_s0", todo[f"{arm}_s0"], args, "g0"))
            for arm in ARMS + ["untrained"]}


def test_every_arm_is_a_different_experiment(identities):
    hashes = {arm: i["args_hash"] for arm, i in identities.items()}
    assert len(set(hashes.values())) == len(hashes), hashes


def test_every_arm_runs_on_stage1(identities):
    for arm, i in identities.items():
        a = i["args"]
        assert (a["preset"], a["agents"], a["founders"], a["conception_per_bio_year"], a["worlds"]) == \
            ("stage1", 8, 8, 0.0, 4), arm


WANT = {  # arm -> the arguments it changes from `base`, and to what
    "imit_off": {"imitation": 0.0},
    "noret": {"retention_coef": 0.0},
    "imit_off_noret": {"imitation": 0.0, "retention_coef": 0.0},
    "plain": {"no_sleep_learning": True},
    "plain_imit_off": {"no_sleep_learning": True, "imitation": 0.0},
    "wm_off": {"world_model": False},
    "shared_trunk": {"share_trunk": True},
    "haz_0.5": {"hazard_coef": 0.5},
    "untrained": {"lr": 0.0},
}


@pytest.mark.parametrize("arm", sorted(WANT))
def test_each_arm_differs_from_the_baseline_in_exactly_what_the_plan_says(identities, arm):
    base, mine = identities["base"]["args"], identities[arm]["args"]
    diff = {k: mine[k] for k in mine if mine[k] != base.get(k)}
    assert diff == WANT[arm], f"{arm} changes {diff}"


# ------------------------------------------------------------------ the harness around it

def _run(*argv):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "experiment.py"), *argv], capture_output=True,
                          text=True, env=ENV, cwd=ROOT, timeout=120)


def test_g0_needs_no_preset_flag_and_is_not_a_one_minute_run(tmp_path):
    """The default preset is still the 1-minute `society`. g0 must not inherit it."""
    p = _run("g0", "--root", str(tmp_path), "--only", "999")
    assert "--allow-fine-ticks" not in p.stderr and "invalid choice" not in p.stderr
    assert "30 items" in p.stderr, p.stderr[-300:]


def test_g0_has_its_own_defaults_and_the_other_kinds_keep_theirs(ex):
    g = ex.kind_defaults("g0")
    assert (g["preset"], g["worlds"], g["agent_steps"], g["days"]) == ("stage1", 4, 2e6, 0)
    v = ex.kind_defaults("validate")
    assert (v["preset"], v["worlds"], v["agent_steps"], v["days"]) == ("society", 64, 1e8, 1200)


def test_what_is_typed_wins_over_the_kinds_defaults(ex):
    a = SimpleNamespace(kind="g0", preset=None, worlds=16, agent_steps=None, days=None)
    ex.apply_kind_defaults(a)
    assert (a.preset, a.worlds, a.agent_steps, a.days) == ("stage1", 16, 2e6, 0)


def test_the_screen_is_not_held_up_by_the_persistence_gate(tmp_path):
    """The gate asks whether a validated population persisted. A learner screen has none."""
    p = _run("g0", "--root", str(tmp_path), "--only", "999")
    assert "validate" not in p.stderr.lower() or "30 items" in p.stderr


def test_a_g0_folder_is_guarded_like_any_other(ex, tmp_path):
    args = _args(tmp_path)
    todo = dict(ex.items("g0"))
    d = tmp_path / "g0" / "base_s0"
    d.mkdir(parents=True)
    ident = ex.trainer_identity(ex.train_cmd("base_s0", todo["base_s0"], args, "g0"))
    (d / "history.json").write_text(json.dumps(
        {"args": {**ident["args"], "args_hash": ident["args_hash"], "code_version": ex.code_version()}, "history": []}))
    assert ex.stale(args, "g0", [("base_s0", todo["base_s0"])]) == []
    bad = ex.stale(args, "g0", [("base_s0", todo["imit_off_s0"])])
    assert len(bad) == 1 and "imitation" in bad[0]


def test_the_harness_starts_the_trainer_where_it_can_find_the_simulation(ex, tmp_path, monkeypatch):
    """Found by the first end-to-end run of the screen: on a checkout that was not pip-installed,
    every training run died at `from lifesim import presets`. setup_local.sh does install it, so
    this bites a fresh clone, a notebook, or a cluster job that skipped that step."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(tmp_path)
    rc = ex.run([sys.executable, "-c", "import lifesim.presets"], str(tmp_path / "child.log"))
    assert rc == 0, (tmp_path / "child.log").read_text()[-300:]
