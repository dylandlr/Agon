"""Experiment 02's shared-policy training, with runs and results kept in this folder.

The treatments are flags of 02's train.py: --alpha (group reward) and --harmless-strikes (strikes on
agents do no damage). Everything else, including weight merging after every update, is 02's.

    python experiments/04_conflict_and_group_reward/train.py --agent-steps 1e7 --alpha 1 --run-name alpha1_s0
    python experiments/04_conflict_and_group_reward/train.py --agent-steps 1e7 --harmless-strikes --run-name harmless_s0

Outputs: checkpoints in runs/<run-name>/ (git-ignored), history in results/<run-name>/.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Experiment 02's script, loaded under its own name (this file is also called train.py)
_spec = importlib.util.spec_from_file_location("exp02_train", HERE.parent / "02_shared_baseline" / "train.py")
exp02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp02)

if __name__ == "__main__":
    exp02.HERE = HERE                     # runs/ and results/ in this folder
    exp02.main()
