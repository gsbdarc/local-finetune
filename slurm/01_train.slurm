#!/bin/bash -l
#SBATCH -J train
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_MODEL:H200
#SBATCH -c 24
#SBATCH --mem=92G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out

# Full fine-tune of Kev-4B on one H200: every weight trains (bf16 on the GPU, fp32 master weights in host memory).
#   sbatch slurm/01_train.slurm                      # 3 epochs        -> $RUNS/epochs3
#   EPOCHS=2 sbatch slurm/01_train.slurm             # 2 epochs        -> $RUNS/epochs2
#   STEPS=100 sbatch slurm/01_train.slurm            # a 100-step test run, about 3% of an epoch -> $RUNS/steps100
#   WANDB=1 sbatch slurm/01_train.slurm              # also chart the loss and GPU use in Weights & Biases
# One GPU only: the Yen GPUs have no NVLink, so a second GPU on PCIe does not speed this up.
# Host memory peaks around 65 GB; the gpu partition allows 4 GB per CPU, hence 24 CPUs for 92 GB.
# The gpu partition stops a job after 1 day. A resume point is written at the end of each epoch: submit the same
# command again and the run continues from there. Each optimizer step trains on 16 filings (1 per micro-batch x 16 accumulated).
set -euo pipefail
source env.sh
EPOCHS=${EPOCHS:-3}
STEPS=${STEPS:-0}                                # 0: no step limit, train every epoch
# Optimizer steps in one epoch: 3,297 for this data (16 filings per step). For your own data, the log's
# "snapshots after optimizer steps" line gives the total; divide it by EPOCHS.
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-3297}
if [ "$STEPS" -gt 0 ]; then RUN=${RUN:-steps$STEPS}; else RUN=${RUN:-epochs$EPOCHS}; fi
# With no step limit, keep a checkpoint at the end of every epoch but the last (1/3,2/3 for 3 epochs)
if [ "$STEPS" -gt 0 ]; then FRACTIONS=none
else FRACTIONS=$(python3 -c "print(','.join(f'{i / $EPOCHS:.6f}' for i in range(1, $EPOCHS)) or 'none')"); fi
mkdir -p logs
echo "job start: $(date '+%F %T') on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd,)"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total --format=csv -l 15 \
  > "logs/gpu-$SLURM_JOB_ID.csv" &
if [ "${WANDB:-0}" = 1 ]; then WANDB_MODE=online $PY scripts/wandb_watch.py --log "logs/train-$SLURM_JOB_ID.out" --name "$RUN" & fi
cd "$KEV_HOME/kev"
$PY -m kev.train --data "$CLASS_DATA/train.jsonl" --base Qwen/Qwen3.5-4B-Base \
  --init_from "$SCRATCH/kev-4b-full/checkpoint" --full_ft 1 --weights_dtype bf16 --dtype bf16 --checkpointing 1 \
  --device cuda --lr 2e-5 --batch 1 --accum 16 --max_state 2048 --seed 0 \
  --epochs "$EPOCHS" --max_steps "$STEPS" --out "$RUNS/$RUN" \
  --resume 1 --save_every_steps "$STEPS_PER_EPOCH" --snapshot_fractions "$FRACTIONS"
echo "job end: $(date '+%F %T') after $((SECONDS / 60)) min"
