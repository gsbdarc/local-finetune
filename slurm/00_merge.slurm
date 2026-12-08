#!/bin/bash -l
#SBATCH -J merge-kev
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

# Once, after setup.sh and before training: fold Kev-4B's LoRA adapter into its base model, so a full fine-tune can
# start from full weights. Writes $SCRATCH/kev-4b-full/checkpoint (about 8 GB). Submit from the top of the repository:
#   sbatch slurm/00_merge.slurm
set -euo pipefail
source env.sh
cd "$KEV_HOME/kev"
$PY scripts/merge_lora_checkpoint.py --lora jaredpalmer/kev-4b@v1.0 --out "$SCRATCH/kev-4b-full" --weights_dtype bf16
du -sh "$SCRATCH/kev-4b-full/checkpoint"
