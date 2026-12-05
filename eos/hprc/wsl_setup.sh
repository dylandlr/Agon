#!/bin/bash
# One-time setup in WSL2 (Ubuntu 22.04+) on a Windows PC with an NVIDIA GPU. From inside Ubuntu:
#   bash /mnt/c/Users/<you>/agon/lifesim/hprc/wsl_setup.sh
# Copies the code to ~/lifesim (the Linux disk is far faster than /mnt/c) and makes the environment.
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader   # WSL uses the Windows driver: do not install one here
sudo apt-get update -q
sudo apt-get install -y -q python3-venv tmux
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Flax >= 0.12.10 needs Python 3.12+: use Ubuntu 24.04 (wsl --install -d Ubuntu-24.04)")'
rm -rf "$HOME/lifesim"
cp -r "$SRC" "$HOME/lifesim"
python3 -m venv "$HOME/venvs/lifesim"
source "$HOME/venvs/lifesim/bin/activate"
pip install -q --upgrade pip
pip install -q -e "$HOME/lifesim[dev,gpu]"
python - <<'EOF'
import jax
print("jax", jax.__version__, jax.devices())
assert jax.default_backend() == "gpu", "JAX does not see the GPU"
EOF
echo "Done. Next: bash ~/lifesim/hprc/wsl_run.sh bench"
