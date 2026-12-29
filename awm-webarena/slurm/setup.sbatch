#!/bin/bash
#SBATCH --job-name=awm-setup
#SBATCH --output=%x_%j.out
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00

# Install everything, ONCE, from the project folder: sbatch slurm/setup.sbatch
# If it stops, fix the problem and submit it again: finished steps are skipped.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/config.sh
trap 'bash slurm/reddit_singularity.sh stop >/dev/null; rm -rf "$SITE_DIR"' EXIT
echo "Setup started on $(hostname) at $(date)"

echo "== 1/5 Python packages"
[ -d "$ENV_DIR" ] || python -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install -q -r requirements.txt
python -c "import nltk; nltk.data.find('tokenizers/punkt_tab')" 2>/dev/null ||
    python -c "import nltk; nltk.download('punkt_tab', raise_on_error=True)"

echo "== 2/5 Browser"
bash slurm/browser.sh

echo "== 3/5 Reddit site (4.6 GB download)"
if [ ! -f "$SITE_IMAGE" ]; then
    export APPTAINER_CACHEDIR=$SITE_DIR/cache APPTAINER_TMPDIR=$SITE_DIR/tmp
    mkdir -p "$APPTAINER_TMPDIR"
    apptainer build --fix-perms "$SITE_DIR/reddit.sif" docker://am1n3e/webarena-verified-reddit:0.1.0
    cp "$SITE_DIR/reddit.sif" "$SITE_IMAGE.part" && mv "$SITE_IMAGE.part" "$SITE_IMAGE"
    rm -rf "$SITE_DIR"
fi
bash slurm/reddit_singularity.sh start

echo "== 4/5 llama.cpp for the P100 (CUDA architecture 6.0)"
if [ ! -x "$LLAMA_SERVER" ]; then
    [ -d "$TOOLS_DIR/llama.cpp" ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp "$TOOLS_DIR/llama.cpp"
    # NATIVE=OFF: the program must also run on nodes with another processor.
    cmake -S "$TOOLS_DIR/llama.cpp" -B "$TOOLS_DIR/llama.cpp/build" \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build "$TOOLS_DIR/llama.cpp/build" --target llama-server -j 4
fi
"$LLAMA_SERVER" --list-devices 2>&1 | grep -i "cuda.*P100" || { echo "llama.cpp does not see the P100." >&2; exit 1; }

echo "== 5/5 Model (9.5 GB)"
if [ ! -f "$MODEL" ]; then
    curl -fsSL -C - -o "$MODEL.part" "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/$(basename "$MODEL")"
    mv "$MODEL.part" "$MODEL"
fi
echo "SETUP FINISHED at $(date)"
