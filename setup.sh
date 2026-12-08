#!/bin/bash
# Build everything once, from an interactive Yen node, at the top of this repository:
#   export PROJECT=$PWD    (from the top of your clone, in your project directory)
#   bash setup.sh
# 1. builds Kev's Python environment in $PROJECT/kev (about 8 GB)
# 2. downloads the two models into $HF_HUB_CACHE on scratch (about 17 GB)
# 3. checks for the training, validation and test files in $PROJECT/data
# Safe to rerun: each step skips what is already there. When scratch is cleaned, rerun it to download the models again.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
KEV_COMMIT=53cb0b5                       # the Kev commit this was tested with
MODELS=(jaredpalmer/kev-4b@v1.0 Qwen/Qwen3.5-4B-Base@main)
UV=$KEV_HOME/bin/uv

echo "== 1. Kev, in $KEV_HOME"
if [ ! -x "$UV" ]; then                  # uv is not installed on the Yens; install it into KEV_HOME
  python3 -m pip install -q --target "$KEV_HOME/uv-pkg" "uv==0.13.1"
  mkdir -p "$KEV_HOME/bin" && ln -sf "$KEV_HOME/uv-pkg/bin/uv" "$UV"
fi
[ -d "$KEV_HOME/kev/.git" ] || git clone -q https://github.com/jaredpalmer/kev.git "$KEV_HOME/kev"
(
  cd "$KEV_HOME/kev" && git checkout -q "$KEV_COMMIT"
  # uv sync also finishes an environment a dropped session left half built, and is quick when it is complete
  "$UV" sync --extra serve
  # Qwen3.5's Gated DeltaNet kernels need Triton 3.7.1 on Hopper GPUs (H100, H200); uv sync puts back 3.4, so pin after it
  "$UV" pip install --python .venv/bin/python -q flash-linear-attention==0.5.2 triton==3.7.1 wandb
  # the short convolution's CUDA kernel, built for torch 2.8 / CUDA 12 / Python 3.13; --no-deps keeps Triton at 3.7.1
  "$UV" pip install --python .venv/bin/python -q --no-deps \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
)
"$PY" -c "import torch, triton, kev; print('torch', torch.__version__, 'triton', triton.__version__)"

echo "== 2. models, in $HF_HUB_CACHE"
for m in "${MODELS[@]}"; do
  if HF_HUB_OFFLINE=1 "$KEV_HOME/kev/.venv/bin/hf" download "${m%@*}" --revision "${m#*@}" > /dev/null 2>&1; then
    echo "already there: $m"
  else
    HF_HUB_OFFLINE=0 "$KEV_HOME/kev/.venv/bin/hf" download "${m%@*}" --revision "${m#*@}" > /dev/null
    echo "downloaded: $m"
  fi
done

echo "== 3. data, in $CLASS_DATA"
# With DATA set to a folder holding Jev's item502_v1.parquet, build the files from it; otherwise bring your own.
if [ ! -e "$CLASS_DATA/train.jsonl" ] && [ -n "${DATA:-}" ]; then $PY scripts/make_kev_data.py --out "$CLASS_DATA"; fi
for f in train.jsonl valid.jsonl test1000.jsonl; do
  if [ -e "$CLASS_DATA/$f" ]; then echo "found: $CLASS_DATA/$f"; else echo "missing: $CLASS_DATA/$f (add your own)"; fi
done
echo "== setup done"
