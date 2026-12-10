#!/bin/bash -l
#SBATCH -J train
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_MODEL:H200
#SBATCH -c 24
#SBATCH --mem=92G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out

# Full fine-tune of Kev-4B for 3 epochs on one H200, into $RUNS/epochs3.
#   sbatch slurm/01_train.slurm
#   WANDB=1 sbatch slurm/01_train.slurm    # also chart the loss and GPU use in Weights & Biases
# If the job hits the 1-day limit, submit it again: it continues from the last epoch's resume point.
# --max_state 11008 fits the longest training filing (10,815 tokens). --save_every_steps is one epoch: 54,426 / 16 = 3,402 steps (from the log's "snapshots after optimizer steps" line).
set -euo pipefail
source env.sh
mkdir -p logs
if [ "${WANDB:-0}" = 1 ]; then
  WANDB_MODE=online $PY scripts/wandb_watch.py --log logs/train-$SLURM_JOB_ID.out --name epochs3 &
fi

cd $KEV_HOME/kev
$PY -m kev.train \
  --data $CLASS_DATA/train.jsonl \
  --base Qwen/Qwen3.5-4B-Base \
  --init_from $SCRATCH/kev-4b-full/checkpoint \
  --full_ft 1 --weights_dtype bf16 --dtype bf16 --checkpointing 1 --device cuda \
  --lr 2e-5 --batch 1 --accum 16 --max_state 11008 \
  --epochs 3 \
  --out $RUNS/epochs3 \
  --resume 1 --save_every_steps 3402 \
  --snapshot_fractions 0.333333,0.666667
