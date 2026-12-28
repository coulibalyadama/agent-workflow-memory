# Settings shared by setup.sh and awm.sbatch. Change them here.
module purge
module load python/3.11 cuda/12.4

ENV_DIR=${ENV_DIR:-$HOME/envs/awm}
TOOLS_DIR=${TOOLS_DIR:-$HOME/awm-tools}      # needs about 12 GB
MODEL=${MODEL:-$TOOLS_DIR/Qwen3.5-9B-Q8_0.gguf}
LLAMA_SERVER=${LLAMA_SERVER:-$TOOLS_DIR/llama.cpp/build/bin/llama-server}

# The machine that runs the Reddit site, and its port. The job opens an SSH tunnel to it.
SITE_HOST=${SITE_HOST:-gpu3}
REDDIT_PORT=${REDDIT_PORT:-9999}
export WA_REDDIT=http://localhost:$REDDIT_PORT

mkdir -p "$TOOLS_DIR"
