# local-finetune

Full fine-tune of an open 4-billion-parameter model for several epochs on one H200 GPU on Stanford GSB's Yen
cluster. The model, data and training stay on Stanford systems.

Write-up: [Fine-Tuning a Local Model on One Yen H200](https://rcpedia.stanford.edu/blog/2026/12/08/fine-tuning-a-local-model-on-one-yen-h200/)
on RCpedia.

This extends the one-GPU job from the [Marlowe GPU hackathon](https://gsbdarc.github.io/marlowe-hackathon/), which
trained for 100 steps (about 3% of an epoch), to three full epochs.

## What is here

| Path | What |
|---|---|
| `env.sh` | every path and cache: the environment and data in project space, models, caches and runs on scratch |
| `setup.sh` | run once: builds Kev's Python environment, downloads the models, builds the data |
| `slurm/00_merge.slurm` | once: Kev-4B's adapter folded into full weights, for a full fine-tune to start from |
| `slurm/01_train.slurm` | the full fine-tune on one H200: 3 epochs, or `STEPS=100` for the hackathon's length |
| `slurm/02_score.slurm` | serve a model, answer the test or validation filings, score against Jev |

## Run it

From an interactive Yen node, in your project directory:

```bash
git clone https://github.com/gsbdarc/local-finetune.git
cd local-finetune
export PROJECT=$PWD
source env.sh
bash setup.sh
sbatch slurm/00_merge.slurm
sbatch slurm/01_train.slurm
```

Scratch (`/scratch/users/$USER`) is cleaned regularly. When the models are gone, run `setup.sh` again: it downloads
only what is missing. Copy any checkpoint you want to keep from `$RUNS` to your project directory.

The `gpu` partition stops a job after one day. The training job writes a resume point every hour, so if it hits the
limit, submit the same command again and it continues.

One GPU only: the Yen GPUs have no NVLink, so a second GPU on PCIe does not speed up a full fine-tune.

## Data

No data is in this repository. The hackathon's labeled filings are on the Yens in DARC's project space, and
`setup.sh` builds them only where they are readable. To train on your own task, put `train.jsonl`, `valid.jsonl` and
`test1000.jsonl` in `$PROJECT/data` in Kev's record format, described on the hackathon's
[task page](https://gsbdarc.github.io/marlowe-hackathon/task/). Check your data license before training a model on
licensed data.
