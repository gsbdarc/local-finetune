"""Send a training job's loss and speed to Weights & Biases while it runs.

kev.train prints a line every 10 optimizer steps:

    ep0 step 40/100 loss 0.412 kl 0.087 anchor 0.000 0.311s/rec

This script follows the job's log and sends each of those lines to W&B. slurm/01_train.slurm starts it on the GPU node
when you submit with WANDB=1, so W&B also records the node's GPU use and memory on the run's System tab. It needs
`wandb login` once (the key goes to ~/.netrc, never into this repository).
"""
import argparse
import os
import re
import signal
import sys
import time

import wandb

STEP = re.compile(r"ep(\d+) step (\d+)/(\d+) loss ([\d.]+).* ([\d.]+)s/rec")
DONE = ("saved ", "stopped after step", "Traceback")


def follow(path):
    while not os.path.exists(path):
        time.sleep(5)
    with open(path) as f:
        while True:
            line = f.readline()
            if line:
                yield line
            else:
                time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="the job's Slurm log")
    ap.add_argument("--name", required=True, help="the run's name in W&B, e.g. epochs3")
    ap.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "local-finetune"))
    a = ap.parse_args()
    run = wandb.init(project=a.project, name=f"{a.name}-{os.environ.get('SLURM_JOB_ID', 'local')}")
    signal.signal(signal.SIGTERM, lambda *_: (run.finish(exit_code=1), sys.exit(0)))   # the job ended first
    print(f"W&B run: {run.url}", flush=True)
    for line in follow(a.log):
        if m := STEP.search(line):
            ep, step, steps, loss, sec_rec = m.groups()
            run.log({"loss": float(loss), "seconds_per_filing": float(sec_rec), "epoch": int(ep),
                     "progress": int(step) / int(steps)}, step=int(step))
        elif line.startswith(DONE):
            run.finish(exit_code=0 if line.startswith("saved ") else 1)
            return


if __name__ == "__main__":
    main()
