#!/bin/bash
#SBATCH --job-name=awm
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --dependency=singleton

# Runs the Reddit site, Qwen and the agent on one P100 node. --dependency=singleton: your
# awm jobs run one after the other, so you can submit both at once.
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

SERVER=
cleanup() {
    [ -z "$SERVER" ] || kill "$SERVER" 2>/dev/null || true
    bash slurm/reddit_singularity.sh stop
    rm -rf "$SITE_DIR"
}
trap cleanup EXIT

# A clean copy of the site for this job.
bash slurm/reddit_singularity.sh start

# Start Qwen on this node. The port depends on the job, because nodes can be shared.
LLM_PORT=$((20000 + SLURM_JOB_ID % 20000))
"$LLAMA_SERVER" -m "$MODEL" --alias "$(basename "$MODEL" .gguf)" \
    -c 32768 -np 1 -ngl 99 --cache-ram 2048 --host 127.0.0.1 --port "$LLM_PORT" > "llama_$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!

export LLM_BASE_URL=http://127.0.0.1:$LLM_PORT/v1
for _ in $(seq 300); do
    curl -fs -o /dev/null "http://127.0.0.1:$LLM_PORT/health" && break
    kill -0 $SERVER 2>/dev/null || break
    sleep 2
done
curl -fs -o /dev/null "http://127.0.0.1:$LLM_PORT/health" || { echo "Qwen did not start; see llama_$SLURM_JOB_ID.log" >&2; exit 1; }

python -u run.py "$@"

echo "Job finished at $(date)"
echo "Memory used: sacct -j $SLURM_JOB_ID --format=JobID,MaxRSS,ReqMem,Elapsed,State"
