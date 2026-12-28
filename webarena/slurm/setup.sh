#!/bin/bash
# Run ONCE on the login node (it needs internet): bash slurm/setup.sh
# Installs the Python packages, the browser, llama.cpp and the Qwen model.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/config.sh

echo "== Python packages"
[ -d "$ENV_DIR" ] || python -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install -r requirements.txt cmake
python -c "import nltk; nltk.download('punkt_tab', raise_on_error=True)"

echo "== Browser"
playwright install chromium
python -c "
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    p.chromium.launch().close()
print('The browser starts correctly.')"

echo "== llama.cpp for the P100 (CUDA architecture 6.0)"
if [ ! -x "$LLAMA_SERVER" ]; then
    [ -d "$TOOLS_DIR/llama.cpp" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$TOOLS_DIR/llama.cpp"
    cmake -S "$TOOLS_DIR/llama.cpp" -B "$TOOLS_DIR/llama.cpp/build" \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release
    cmake --build "$TOOLS_DIR/llama.cpp/build" --target llama-server -j 4
fi

echo "== Model (9.5 GB)"
if [ ! -f "$MODEL" ]; then
    curl -fL -C - -o "$MODEL.part" "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/$(basename "$MODEL")"
    mv "$MODEL.part" "$MODEL"
fi
echo "Setup finished."
