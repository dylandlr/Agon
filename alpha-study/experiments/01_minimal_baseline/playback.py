"""Watchable playback of a trained run in this experiment's world.

scripts/export_playback.py rebuilds the world from train_phase2-style run settings, which would
put these agents in a different world (sleep, minerals, the acts reward). This wrapper makes it
use minimal_env_config() instead, and points it at this experiment's checkpoint and history:

    python experiments/01_minimal_baseline/playback.py --run s1 --days 8 --seed 7

Writes runs/<run>/playback.html (open it in a browser). Runs on the CPU by default.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import export_playback as XP  # noqa: E402
import lifesim.config as LC  # noqa: E402
import lifesim.threats as LT  # noqa: E402
from train import minimal_env_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="s1")
    ap.add_argument("--days", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    h = json.load(open(HERE / "results" / args.run / "history.json"))["args"]
    cfg = minimal_env_config(h["agents"], h["grid"], h["scarcity"], h["gamma"])

    # The exporter expects history.json and checkpoint.pkl in one folder
    view = HERE / "runs" / args.run / "playback_src"
    view.mkdir(parents=True, exist_ok=True)
    for name, src in (("history.json", HERE / "results" / args.run / "history.json"),
                      ("checkpoint.pkl", HERE / "runs" / args.run / "checkpoint.pkl")):
        link = view / name
        if not link.exists():
            link.symlink_to(src)

    # Every config the exporter builds or adjusts becomes this experiment's world, unchanged
    XP.EnvConfig = lambda **_: cfg
    LC.with_time_scale = lambda c, *_, **__: c
    LC.with_tick_minutes = lambda c, *_, **__: c
    LT.with_threats = lambda c, **_: c
    out = HERE / "runs" / args.run / "playback.html"
    sys.argv = ["export_playback.py", "--run", str(view), "--days", str(args.days), "--seed", str(args.seed),
                "--out", str(out)]
    XP.main()


if __name__ == "__main__":
    main()
