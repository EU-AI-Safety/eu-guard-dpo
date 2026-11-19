#!/usr/bin/env bash
# Launch the 20-step aya-8b DPO pilot on Runpod (sky/train_runpod.yaml with pilot overrides; the
# GPU is the first in-stock card in the task's GPU order, faster cards first; retries until one is available).
# The pod is always deleted when the job ends (--down), so it never bills idle. guarded_launch.sh
# also deletes pods that never become reachable, and Ctrl+C before the pod is up cancels the launch.
#
#   bash sky/launch_pilot.sh
#
# Needs HF_TOKEN (write access) and WANDB_API_KEY in the environment (e.g. from ~/.zshrc).
set -euo pipefail
cd "$(dirname "$0")/.."

for v in HF_TOKEN WANDB_API_KEY; do
  if [ -z "${!v:-}" ]; then
    echo "error: $v is not set (source ~/.zshrc or export it first)" >&2
    exit 1
  fi
done

# Saves at step 10 and 20 so the checkpoint upload to HF is exercised during training.
PILOT_ARGS="--set dpo.max_steps=20 dpo.eval_steps=10 dpo.save_steps=10 data.max_eval_samples=64 dpo.output_dir=runs/pilot"

bash sky/guarded_launch.sh pilot sky/train_runpod.yaml \
  --secret HF_TOKEN --secret WANDB_API_KEY \
  --env TRAIN_ARGS="$PILOT_ARGS" --env WANDB_TAGS=runpod,pilot \
  --down --retry-until-up "$@"
