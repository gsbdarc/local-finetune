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
set -euo pipefail
source env.sh                        # paths and caches; see env.sh
if [ "${WANDB:-0}" = 1 ]; then       # WANDB=1 sbatch ... also sends the loss to Weights & Biases
  WANDB_MODE=online $PY scripts/wandb_watch.py --log logs/train-$SLURM_JOB_ID.out --name epochs3 &
fi

cd $KEV_HOME/kev
ARGS=(
  --data $CLASS_DATA/train.jsonl                 # the training filings
  --base Qwen/Qwen3.5-4B-Base                    # the backbone Kev-4B is built on
  --init_from $SCRATCH/kev-4b-full/checkpoint    # start from Kev-4B, merged into full weights by 00_merge.slurm
  --full_ft 1                                    # train every weight, not only the adapter
  --weights_dtype bf16 --dtype bf16              # 16-bit weights and math on the GPU
  --checkpointing 1                              # recompute activations instead of storing them, to save GPU memory
  --device cuda
  --lr 2e-5                                      # learning rate, a tenth of Kev's default
  --batch 1 --accum 16                           # one filing at a time, 16 filings per optimizer step
  --max_state 11008                              # longest filing kept, in tokens; fits all of them
  --epochs 3                                     # three passes over the training filings
  --out $RUNS/epochs3                            # where the final model goes
  --resume 1 --save_every_steps 3402             # write a resume point every epoch (54,426 / 16 = 3,402 steps)
  --snapshot_fractions 0.333333,0.666667         # also keep a loadable checkpoint after epochs 1 and 2
)
$PY -m kev.train "${ARGS[@]}"
