# Settings shared by the Slurm scripts. Change them here.
module purge
module load gcc/13.2.0 cuda/12.4.1 cmake/4.1.0 python/3.11.13 apptainer/1.4.1

ENV_DIR=${ENV_DIR:-$HOME/envs/awm}
TOOLS_DIR=${TOOLS_DIR:-$HOME/awm-tools}      # needs about 17 GB
MODEL=${MODEL:-$TOOLS_DIR/Qwen3.5-9B-Q8_0.gguf}
LLAMA_SERVER=${LLAMA_SERVER:-$TOOLS_DIR/llama.cpp/build/bin/llama-server}
export SITE_IMAGE=${SITE_IMAGE:-$TOOLS_DIR/reddit.sif}

# The Reddit site runs inside the job, on the node's local disk. Each job has its own copy.
export SITE_DIR=${SITE_DIR:-/tmp/$USER-webarena-${SLURM_JOB_ID:-0}}
export PORT=${PORT:-9999}
export WA_REDDIT=http://localhost:$PORT
export NO_PROXY=localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY} no_proxy=localhost,127.0.0.1${no_proxy:+,$no_proxy}

mkdir -p "$TOOLS_DIR"
