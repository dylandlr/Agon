"""Experiment 02's shared-policy training (strikes do damage), with runs and results in this folder.

The dose of group reward is 02's --alpha flag. Everything else, including weight merging after every
update, is 02's.

    python experiments/05_alpha_dose/train.py --agent-steps 1e7 --alpha 0.5 --run-name alpha050_s0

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
