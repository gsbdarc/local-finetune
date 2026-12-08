# Paths and caches for local-finetune on the Yens. Source it, don't run it:  source env.sh
# Set PROJECT to your own project directory before sourcing; the default is DARC's.
# Project space lasts and is backed up: Kev's Python environment, the training data, results.
# Scratch is cleaned regularly: models, caches and training runs, all of which can be downloaded or made again.
export PROJECT=${PROJECT:-/zfs/projects/darc/local-finetune}
export SCRATCH=/scratch/users/$USER/local-finetune

export KEV_HOME=$PROJECT/kev                           # Kev's code and Python environment, built by setup.sh
export PY=$KEV_HOME/kev/.venv/bin/python
export UV_PYTHON_INSTALL_DIR=$KEV_HOME/uv-python      # the environment's python links here: keep it next to the env
export UV_CACHE_DIR=$SCRATCH/.cache/uv UV_LINK_MODE=copy   # cache on scratch; copy, since it is another file system
export HACK=$PROJECT/marlowe-hackathon                 # the hackathon's data and scoring scripts, cloned by setup.sh

export DATA=${DATA:-/zfs/projects/darc/marlowe_hackathon/shared/data/jev}   # Jev's labels (DARC staff only)
export CLASS_DATA=$PROJECT/data                        # train, valid, test1000, built by setup.sh
export RESULTS=$PROJECT/results                        # scored answers

export HF_HOME=$SCRATCH/.cache/huggingface
export HF_HUB_CACHE=$SCRATCH/models                    # model weights, downloaded by setup.sh
export HF_HUB_OFFLINE=1                                # jobs never download; setup.sh turns this off to download
export HF_HUB_DISABLE_UPDATE_CHECK=1
export RUNS=$SCRATCH/runs                              # checkpoints: copy the one you keep to $PROJECT
export XDG_CACHE_HOME=$SCRATCH/.cache PIP_CACHE_DIR=$SCRATCH/.cache/pip
export TRITON_CACHE_DIR=$SCRATCH/.cache/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/.cache/inductor
export CUDA_CACHE_PATH=$SCRATCH/.cache/nv MPLCONFIGDIR=$SCRATCH/.cache/matplotlib
export FLASHINFER_WORKSPACE_DIR=$SCRATCH/.cache/flashinfer
export WANDB_MODE=disabled
mkdir -p "$KEV_HOME" "$CLASS_DATA" "$RESULTS" "$HF_HOME" "$HF_HUB_CACHE" "$RUNS" "$XDG_CACHE_HOME"
