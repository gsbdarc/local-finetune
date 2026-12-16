# local-finetune

Full fine-tune of an open 4-billion-parameter model for several epochs on one H200 GPU on Stanford GSB's Yen
cluster. The model, data and training stay on Stanford systems.

Write-up: [Fine-Tuning a Local Model on One Yen H200](https://rcpedia.stanford.edu/blog/2026/12/08/fine-tuning-a-local-model-on-one-yen-h200/)
on RCpedia.

The example task is labeling SEC 8-K Item 5.02 filings: what happens to the CEO, why, and whether the change was
announced in advance. The model is [Kev-4B](https://huggingface.co/jaredpalmer/kev-4b), trained on labels from
[Jev](https://docs.typesafe.ai/concepts/system-one).

## What is here

| Path | What |
|---|---|
| `env.sh` | every path and cache: the environment and data in project space, models, caches and runs on scratch |
| `setup.sh` | run once: builds Kev's Python environment and downloads the models |
| `slurm/00_merge.slurm` | once: Kev-4B's adapter folded into full weights, for a full fine-tune to start from |
| `slurm/01_train.slurm` | the full fine-tune on one H200, 3 epochs |
| `slurm/02_score.slurm` | serve a model, answer the test or validation filings, score the answers |
| `scripts/` | `make_kev_data.py` builds the data files from Jev's labels, `label.py` and `score.py` score a model, `step_times.py` reports seconds per step, `wandb_watch.py` sends the loss to Weights & Biases |

## Run it

From an interactive Yen node:

```bash
cd /yen/projects/students/<your-project-dir>
git clone https://github.com/gsbdarc/local-finetune.git
cd local-finetune
mkdir -p logs        # Slurm writes job logs here, so it must exist before sbatch
export PROJECT=$PWD
bash setup.sh
sbatch slurm/00_merge.slurm
sbatch slurm/01_train.slurm
```

Scratch (`/scratch/users/$USER`) is cleaned regularly. When the models are gone, run `setup.sh` again: it downloads
only what is missing. Copy any checkpoint you want to keep from `$RUNS` to your project directory.

The `gpu` partition stops a job after one day. The training job writes a resume point at the end of each epoch, so if it
hits the limit, submit the same command again and it continues from there.

One GPU only: `yen-gpu4` has no NVLink between its two H200s, and copying gradients over PCIe at every step would be
too slow.

## Data

No data is in this repository. Put `train.jsonl`, `valid.jsonl` and `test1000.jsonl` in `$PROJECT/data`, one example
per line in Kev's record format (the write-up shows a record). Check your data license before training a model on
licensed data.
