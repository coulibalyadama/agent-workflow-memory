#!/bin/bash
#SBATCH --job-name=awm
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

# Submit from the project folder; the options go to run.py:
#   sbatch slurm/awm.sbatch --memory none
#   sbatch slurm/awm.sbatch --memory lm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/config.sh
source "$ENV_DIR/bin/activate"

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
nvidia-smi
python --version

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
export NO_PROXY=localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY} no_proxy=localhost,127.0.0.1${no_proxy:+,$no_proxy}

# Tunnel from this node to the machine that runs the Reddit site.
ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=accept-new \
    -o ServerAliveInterval=30 -L "127.0.0.1:$REDDIT_PORT:localhost:$REDDIT_PORT" "$SITE_HOST" &
for _ in $(seq 15); do
    curl -fs -m 10 -o /dev/null "$WA_REDDIT" && break
    sleep 2
done
curl -fsS -m 30 -o /dev/null "$WA_REDDIT" || {
    echo "Cannot reach the Reddit site on $SITE_HOST. Is it running, and does 'ssh $SITE_HOST' work without a password?" >&2
    exit 1
}

# Start Qwen on this node. The port depends on the job, because nodes can be shared.
PORT=$((20000 + SLURM_JOB_ID % 20000))
"$LLAMA_SERVER" -m "$MODEL" --alias "$(basename "$MODEL" .gguf)" \
    -c 32768 -np 1 -ngl 99 --host 127.0.0.1 --port "$PORT" > "llama_$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!

export LLM_BASE_URL=http://127.0.0.1:$PORT/v1
for _ in $(seq 300); do
    curl -fs -o /dev/null "http://127.0.0.1:$PORT/health" && break
    kill -0 $SERVER 2>/dev/null || break
    sleep 2
done
curl -fs -o /dev/null "http://127.0.0.1:$PORT/health" || { echo "Qwen did not start; see llama_$SLURM_JOB_ID.log" >&2; exit 1; }

python -u run.py "$@"

echo "Job finished at $(date)"
