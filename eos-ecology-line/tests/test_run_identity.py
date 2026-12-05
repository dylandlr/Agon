"""A run folder belongs to one argument set (docs/tickets/T-02).

`code_version` hashes code, not arguments, and the staleness guard used to check two arguments by
name because each had been caught separately. Every other flag -- --imitation, --no-world-model,
--seed, --retention-coef -- could still resume another condition's checkpoint in a shared --root
and report it as its own. The stage 1 experiments vary exactly those flags.

tests/test_lambda_guard.py keeps pinning the two named arguments on runs made before the hash
existed; this file pins the general rule.
"""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from lifesim import presets

ROOT = Path(__file__).resolve().parents[1]
TRAIN = str(ROOT / "scripts" / "train_phase2.py")

BASE = dict(seed=0, imitation=0.5, hazard_coef=0.0, gae_lambda=0.95, retention_coef=0.1, world_model=True,
            agents=8, worlds=4, preset="society30",
            out="runs/a", resume=False, log_every=1, ckpt_every=10, ticks=1000)


# ------------------------------------------------------------------ the hash

def test_the_same_arguments_give_the_same_hash():
    assert presets.args_hash(dict(BASE)) == presets.args_hash(dict(reversed(list(BASE.items()))))


@pytest.mark.parametrize("key,new", [("seed", 1), ("imitation", 0.0), ("hazard_coef", 0.5), ("gae_lambda", 1.0),
                                     ("retention_coef", 0.0), ("world_model", False), ("agents", 16)])
def test_changing_what_a_run_is_changes_the_hash(key, new):
    assert presets.args_hash({**BASE, key: new}) != presets.args_hash(BASE)


@pytest.mark.parametrize("key,new", [("out", "runs/b"), ("log_every", 5), ("ticks", 9000), ("resume", True),
                                     ("ckpt_every", 50), ("allow_code_change", True), ("memory_report", True),
                                     ("code_version", "deadbeefcafe"), ("args_hash", "0" * 12),
                                     ("probe_every", 0)])
def test_changing_where_or_how_long_it_runs_does_not(key, new):
    """`ticks` is volatile on purpose: extending a run is legitimate."""
    assert presets.args_hash({**BASE, key: new}) == presets.args_hash(BASE)


def test_how_often_the_probe_runs_is_not_part_of_what_a_run_is():
    """The probe only reads the weights, so a run may be resumed with it off, on, or more often."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    a = _ask("--preset", "stage1", env=env)
    assert a["args"].get("probe_every") is None, "left out of the recorded identity"
    assert _ask("--preset", "stage1", "--probe-every", "0", env=env)["args_hash"] == a["args_hash"]
    assert _ask("--preset", "stage1", "--probe-every", "3", env=env)["args_hash"] == a["args_hash"]


def test_the_differing_keys_are_named_old_to_new():
    d = presets.args_diff({**BASE, "imitation": 0.5, "seed": 0}, {**BASE, "imitation": 0.0, "seed": 3, "out": "x"})
    assert d == {"imitation": (0.5, 0.0), "seed": (0, 3)}


def test_a_key_only_one_side_has_is_reported_too():
    d = presets.args_diff({"seed": 0}, {"seed": 0, "obs_norm": True})
    assert d == {"obs_norm": (None, True)}


# ------------------------------------------------------------------ resuming

def _stored(**over):
    a = {**BASE, **over}
    return {**a, "args_hash": presets.args_hash(a), "code_version": "abc"}


def test_resuming_under_the_same_arguments_is_allowed():
    assert presets.resume_refusal(_stored(), {**BASE, "ticks": 5000, "resume": True}, allow=False) is None


def test_resuming_under_other_arguments_is_refused_and_says_which():
    msg = presets.resume_refusal(_stored(), {**BASE, "imitation": 0.0}, allow=False)
    assert msg and "imitation" in msg and "0.5" in msg and "0.0" in msg


def test_a_run_from_before_the_hash_is_refused_unless_allowed():
    legacy = {k: v for k, v in _stored().items() if k != "args_hash"}
    assert "no args_hash" in presets.resume_refusal(legacy, dict(BASE), allow=False)
    assert presets.resume_refusal(legacy, dict(BASE), allow=True) is None


def test_allowing_a_code_change_does_not_allow_other_arguments():
    """--allow-code-change is for mixing code versions. It must not become a way to resume the
    wrong condition."""
    assert presets.resume_refusal(_stored(), {**BASE, "seed": 7}, allow=True)


# ------------------------------------------------------------------ the trainer says what it would hash

def _ask(*argv, env=None):
    p = subprocess.run([sys.executable, TRAIN, "--print-args-hash", *argv], capture_output=True, text=True,
                       env=env, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)


def test_print_args_hash_never_imports_jax(tmp_path):
    """experiment.py asks once per run folder, so this has to cost a fraction of a second. A jax
    that explodes on import proves the trainer does not touch it on this path."""
    (tmp_path / "jax").mkdir()
    (tmp_path / "jax" / "__init__.py").write_text("raise ImportError('jax must not be imported to print a hash')\n")
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{ROOT}"}
    t = time.time()
    out = _ask("--preset", "society30", env=env)
    assert time.time() - t < 2.0
    assert len(out["args_hash"]) == 12 and out["args"]["agents"] == 64


def test_the_trainer_hash_follows_the_same_rule():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    a = _ask("--preset", "society30", "--out", "runs/a", "--ticks", "1280", env=env)
    assert _ask("--preset", "society30", "--out", "runs/b", "--ticks", "99840", "--resume", env=env)["args_hash"] == a["args_hash"]
    assert _ask("--preset", "society30", "--imitation", "0", env=env)["args_hash"] != a["args_hash"]
    assert _ask("--preset", "society30", "--seed", "1", env=env)["args_hash"] != a["args_hash"]
    assert a["args_hash"] == presets.args_hash(a["args"]), "the printed args reproduce the printed hash"


# ------------------------------------------------------------------ experiment.py: one comparison, any flag

@pytest.fixture(scope="module")
def ex():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("agon_experiment_ri", ROOT / "scripts" / "experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _harness_args(root):
    return SimpleNamespace(root=str(root), worlds=4, agent_steps=1e6, log_every=1, ckpt_every=10, gae_lambda=0.95,
                           hazard_coef=0.0, agent_chunk=0)


def _trained_run(ex, root, name, extra):
    """A finished run folder exactly as do_item would have produced it under `extra`."""
    args = _harness_args(root)
    d = Path(root) / "validate" / name
    d.mkdir(parents=True)
    ident = ex.trainer_identity(ex.train_cmd(name, extra, args, "validate"))
    (d / "history.json").write_text(json.dumps(
        {"args": {**ident["args"], "args_hash": ident["args_hash"], "code_version": ex.code_version()}, "history": []}))
    (d / "params.msgpack").write_bytes(b"")
    return args


def test_a_run_made_by_the_same_command_is_not_stale(ex, tmp_path):
    args = _trained_run(ex, tmp_path, "caveman", [])
    assert ex.stale(args, "validate", [("caveman", [])]) == []


def test_any_other_flag_makes_it_stale_and_the_flag_is_named(ex, tmp_path):
    """--imitation was never one of the two arguments checked by name. This is the hole."""
    args = _trained_run(ex, tmp_path, "caveman", [])
    bad = ex.stale(args, "validate", [("caveman", ["--imitation", "0"])])
    assert len(bad) == 1 and "imitation" in bad[0]


def test_a_different_seed_is_stale(ex, tmp_path):
    args = _trained_run(ex, tmp_path, "caveman", ["--seed", "0"])
    assert len(ex.stale(args, "validate", [("caveman", ["--seed", "1"])])) == 1


def test_a_longer_budget_is_not_stale(ex, tmp_path):
    args = _trained_run(ex, tmp_path, "caveman", [])
    args.agent_steps = 5e6
    assert ex.stale(args, "validate", [("caveman", [])]) == []


def test_every_started_run_is_appended_to_the_registry(ex, tmp_path):
    args = _harness_args(tmp_path)
    cmd = ex.train_cmd("caveman", ["--imitation", "0"], args, "validate")
    ex.register(tmp_path, "validate", "caveman", cmd)
    ex.register(tmp_path, "validate", "caveman", cmd)
    lines = [json.loads(l) for l in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert len(lines) == 2, "append, never overwrite"
    assert set(lines[0]) == {"time", "kind", "design", "code_version", "args_hash", "argv"}
    assert lines[0]["design"] == "caveman" and "--imitation" in lines[0]["argv"]
    assert lines[0]["args_hash"] == ex.trainer_identity(cmd)["args_hash"]


# ------------------------------------------------------------------ the trainer refuses, and fast

def _folder_made_by(tmp_path, *argv):
    """A run folder with a checkpoint, as the trainer would have left it under `argv`."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    ident = _ask(*argv, env=env)
    d = tmp_path / "run"
    d.mkdir()
    (d / "checkpoint.pkl").write_bytes(b"")
    (d / "history.json").write_text(json.dumps(
        {"args": {**ident["args"], "args_hash": ident["args_hash"], "code_version": presets.code_version()}, "history": []}))
    return d, env


def test_the_trainer_refuses_to_resume_under_another_seed_before_loading_anything(tmp_path):
    d, env = _folder_made_by(tmp_path, "--preset", "society30", "--seed", "0")
    t = time.time()
    p = subprocess.run([sys.executable, TRAIN, "--preset", "society30", "--seed", "1", "--out", str(d), "--resume"],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode != 0 and time.time() - t < 5.0, "refused in seconds, not after a compile"
    assert "seed" in p.stderr and "different experiment" in p.stderr and "Traceback" not in p.stderr


def test_the_trainer_refuses_a_folder_from_another_code_version(tmp_path):
    d, env = _folder_made_by(tmp_path, "--preset", "society30")
    h = json.loads((d / "history.json").read_text())
    h["args"]["code_version"] = "deadbeefcafe"
    (d / "history.json").write_text(json.dumps(h))
    p = subprocess.run([sys.executable, TRAIN, "--preset", "society30", "--out", str(d), "--resume"],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode != 0 and "deadbeefcafe" in p.stderr and "Traceback" not in p.stderr


def test_a_folder_holding_only_a_crashed_runs_history_is_protected_too(tmp_path):
    """A run killed before its first checkpoint leaves history.json and nothing else. Another
    condition pointed at that folder with --resume used to start from scratch and overwrite it.
    Found when a smoke run was killed for memory and the next command was not refused."""
    d, env = _folder_made_by(tmp_path, "--preset", "society30", "--seed", "0")
    (d / "checkpoint.pkl").unlink()
    before = (d / "history.json").read_text()
    try:
        p = subprocess.run([sys.executable, TRAIN, "--preset", "society30", "--seed", "1", "--out", str(d), "--resume"],
                           capture_output=True, text=True, env=env, cwd=ROOT, timeout=20)
    except subprocess.TimeoutExpired:
        pytest.fail("not refused: the trainer went on to load the simulation")
    assert p.returncode != 0 and "seed" in p.stderr and "Traceback" not in p.stderr
    assert (d / "history.json").read_text() == before


def test_the_harness_also_stops_at_a_crashed_runs_folder(ex, tmp_path):
    args = _trained_run(ex, tmp_path, "caveman", [])
    (tmp_path / "validate" / "caveman" / "params.msgpack").unlink()
    assert ex.stale(args, "validate", [("caveman", [])]) == [], "same command: free to continue"
    bad = ex.stale(args, "validate", [("caveman", ["--imitation", "0"])])
    assert len(bad) == 1 and "imitation" in bad[0]
