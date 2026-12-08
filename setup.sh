#!/bin/bash
# Build everything once, from an interactive Yen node, at the top of this repository:
#   bash setup.sh
# 1. clones the hackathon repository (data and scoring scripts) into $PROJECT
# 2. builds Kev's Python environment in $PROJECT/kev (about 8 GB)
# 3. downloads the two models into $HF_HUB_CACHE on scratch (about 17 GB)
# 4. builds the training, validation and test files in $PROJECT/data from Jev's labels
# Safe to rerun: each step skips what is already there. When scratch is cleaned, rerun it to download the models again.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
HACK_COMMIT=db9a3ba                      # the hackathon commit this was tested with
MODELS=(jaredpalmer/kev-4b@v1.0 Qwen/Qwen3.5-4B-Base@main)

echo "== 1. hackathon repository, in $HACK"
[ -d "$HACK/.git" ] || git clone -q https://github.com/gsbdarc/marlowe-hackathon.git "$HACK"
git -C "$HACK" checkout -q "$HACK_COMMIT"

echo "== 2. Kev, in $KEV_HOME"
# Always run: uv sync finishes an environment a dropped session left half built, and is quick when it is complete.
# It ends by checking the models, which step 3 downloads, so a missing model is not an error here.
KEV_BUILD=1 bash "$HACK/scripts/setup_kev.sh" 2>&1 | grep -v "^model missing" || true
"$PY" -c "import torch, kev" || { echo "Kev's environment did not build" >&2; exit 1; }

echo "== 3. models, in $HF_HUB_CACHE"
for m in "${MODELS[@]}"; do
  if HF_HUB_OFFLINE=1 "$KEV_HOME/kev/.venv/bin/hf" download "${m%@*}" --revision "${m#*@}" > /dev/null 2>&1; then
    echo "already there: $m"
  else
    HF_HUB_OFFLINE=0 "$KEV_HOME/kev/.venv/bin/hf" download "${m%@*}" --revision "${m#*@}" > /dev/null
    echo "downloaded: $m"
  fi
done
bash "$HACK/scripts/setup_kev.sh"        # checks Kev and the models

echo "== 4. data, in $CLASS_DATA"
if [ -e "$CLASS_DATA/train.jsonl" ]; then echo "already there: $CLASS_DATA/train.jsonl"
elif [ -r "$DATA/item502_v1.parquet" ]; then (cd "$HACK/scripts" && $PY make_kev_data.py --out "$CLASS_DATA")
else echo "no Jev labels at $DATA: put your own train.jsonl, valid.jsonl and test1000.jsonl in $CLASS_DATA"
fi
echo "== setup done"
