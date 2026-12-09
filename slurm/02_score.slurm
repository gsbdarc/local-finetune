#!/bin/bash -l
#SBATCH -J score
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_MODEL:H200
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out

# Serve a model on one GPU, answer the validation or test filings with it, and score the answers against Jev's.
#   sbatch slurm/02_score.slurm jaredpalmer/kev-4b@v1.0 released                          # Kev-4B as released
#   sbatch slurm/02_score.slurm $RUNS/epochs3 epochs3                                      # the final checkpoint
#   sbatch slurm/02_score.slurm $RUNS/epochs3-snapshots/step-0003298/checkpoint epoch1     # the end of epoch 1
#   sbatch slurm/02_score.slurm $RUNS/epochs3 epochs3 valid                                # on the 2,000 validation filings
# Arguments: the model (a Hugging Face id or a checkpoint folder, the one holding head.pt), a name for the results, and test1000 (default) or valid.
# Answers go to $RESULTS/<name>-<split>.jsonl and scores next to them.
set -euo pipefail
source env.sh
MODEL=$1 NAME=$2 SPLIT=${3:-test1000}
OUT=$RESULTS/$NAME-$SPLIT.jsonl
mkdir -p logs
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
(cd "$KEV_HOME/kev" && exec .venv/bin/python -m kev.serve --run "$MODEL" --port "$PORT") > "logs/server-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 120); do                        # wait up to 10 minutes for the model to load
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server stopped; see logs/server-$SLURM_JOB_ID.log" >&2; exit 1; }
  sleep 5
done
$PY scripts/label.py --url "http://127.0.0.1:$PORT" --data "$CLASS_DATA/$SPLIT.jsonl" --out "$OUT"
$PY scripts/score.py "$OUT" --sample "$CLASS_DATA/$SPLIT.parquet"
