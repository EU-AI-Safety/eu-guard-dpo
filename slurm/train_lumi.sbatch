#!/bin/bash
# DPO training on LUMI (AMD MI250X, ROCm). TEMPLATE -- UNTESTED: fill in the TODOs and debug on
# dev-g with a short run (e.g. --set dpo.max_steps=10) before submitting to standard-g.
#
#   sbatch slurm/train_lumi.sbatch configs/lumi_aya8b.yaml [extra --set overrides...]
#   sbatch --nodes=4 slurm/train_lumi.sbatch configs/lumi_aya8b.yaml
#
#SBATCH --job-name=eug-dpo
#SBATCH --account=project_XXXXXXXXX        # TODO: your LUMI project
#SBATCH --partition=dev-g                  # dev-g for debugging; standard-g for real runs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1                # one launcher per node; accelerate spawns 8 workers
#SBATCH --gpus-per-node=8                  # 8 GCDs = 4 MI250X per node
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

CONFIG=${1:?usage: sbatch slurm/train_lumi.sbatch <config.yaml> [--set k=v ...]}; shift
ACCEL_CONFIG=${ACCEL_CONFIG:-configs/accelerate/ddp.yaml}

# --- TODO: container + Python env -----------------------------------------------------------
# LUMI provides ROCm PyTorch containers (see /appl/local/containers/sif-images/ and the LUMI AI
# guide: https://github.com/Lumi-supercomputer/LUMI-AI-Guide). Install this repo's extra deps
# (trl, peft, datasets, accelerate, pyyaml, openai) into a venv on top of the container once:
#   singularity exec $SIF bash -c 'python -m venv --system-site-packages venv-lumi && \
#       venv-lumi/bin/pip install -e .'   (do NOT pip-install torch: keep the container's ROCm build)
SIF=${SIF:-/appl/local/containers/sif-images/TODO-lumi-pytorch-rocm.sif}
VENV=${VENV:-$PWD/venv-lumi}

# --- caches on scratch, not $HOME (small quota) ----------------------------------------------
export HF_HOME=${HF_HOME:-/scratch/${SLURM_JOB_ACCOUNT}/$USER/hf_cache}
export MIOPEN_USER_DB_PATH=/tmp/$USER-miopen-$SLURM_JOB_ID; export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3   # Slingshot interfaces for RCCL
export OMP_NUM_THREADS=7
export TOKENIZERS_PARALLELISM=false
mkdir -p logs

MAIN_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
NPROC=$((SLURM_NNODES * 8))

srun singularity exec --bind /scratch,/project,/flash "$SIF" bash -c "
  source $VENV/bin/activate
  accelerate launch --config_file $ACCEL_CONFIG \
    --num_machines $SLURM_NNODES --num_processes $NPROC --machine_rank \$SLURM_NODEID \
    --main_process_ip $MAIN_ADDR --main_process_port 29500 \
    -m eug_dpo.train --config $CONFIG ${*:+--set $*}
"
