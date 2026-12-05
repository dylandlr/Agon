#!/bin/bash
# A world where chosen agents ask an LLM (scripts/llm_world.py), with the model served on the same GPU by vLLM.
# Off by default everywhere else: only this job uses a model.
#
# One-time, on a LOGIN node (compute nodes may lack internet). vLLM gets its own environment, since its
# dependencies clash with JAX's. Pick a model you are licensed to use, and check `module spider` for what Grace offers.
#   module purge; module load GCCcore Python
#   python3 -m venv "$SCRATCH/venvs/vllm" && source "$SCRATCH/venvs/vllm/bin/activate" && pip install vllm huggingface_hub
#   huggingface-cli download <model> --local-dir "$SCRATCH/models/<name>"
#
#   sbatch --export=ALL,RUN=$SCRATCH/runs/<run folder>,MODEL=$SCRATCH/models/<name>,AGENTS=all,DAYS=5 hprc/llm_world.slurm
# Note: --export splits at commas, so to choose slots: export AGENTS=0,1,2 in your shell, then sbatch with --export=ALL,RUN=...,MODEL=...
#SBATCH --job-name=lifesim-llm
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
##SBATCH --account=YOUR_PROJECT_ACCOUNT    # only needed if not your default (myproject -l)
: "${RUN:?set RUN to a trained run folder}"
: "${MODEL:?set MODEL to a model folder}"
module purge
module load GCCcore Python
cd "$SCRATCH/lifesim"
mkdir -p logs
PORT=$((8000 + SLURM_JOB_ID % 1000))
"$SCRATCH/venvs/vllm/bin/python" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$PORT" --host 127.0.0.1 \
  --gpu-memory-utilization "${LLM_GPU_SHARE:-0.5}" --max-model-len 2048 > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM stopped: see logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "vLLM did not start in 20 minutes"; exit 1; }
source "$SCRATCH/venvs/lifesim/bin/activate"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/llm_world.py --run "$RUN" --llm-agents "${AGENTS:-all}" --llm-mode "${MODE:-control}" --llm-url "http://127.0.0.1:$PORT/v1" --llm-model "$MODEL" \
  --days "${DAYS:-5}" --every "${EVERY:-4}" --out-dir "$SCRATCH/runs/llm_$SLURM_JOB_ID"
