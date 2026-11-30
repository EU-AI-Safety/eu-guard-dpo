#!/bin/bash
# Eval on LUMI: generate on the v1 TEST split with vLLM, judge with gemma4-31b-it, score.
# TEMPLATE -- UNTESTED. vLLM on ROCm needs a vLLM-enabled container (TODO: check what Saurav
# used for the generations-v1 runs and reuse that setup). Judge: leaderboard prompt (official score) + our 4-label prompt (breakdown).
#
#   sbatch slurm/eval_lumi.sbatch runs/aya8b_dpo_onpolicy/merged runs/aya8b_dpo_onpolicy/eval
#   sbatch slurm/eval_lumi.sbatch CohereLabs/aya-expanse-8b runs/aya8b_base/eval   # baseline
#
#SBATCH --job-name=eug-eval
#SBATCH --account=project_XXXXXXXXX        # TODO
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
MODEL=${1:?model dir or HF id}; OUT=${2:?output dir}
SIF=${SIF:-/appl/local/containers/sif-images/TODO-vllm-rocm.sif}
VENV=${VENV:-$PWD/venv-lumi}
JUDGE=${JUDGE:-google/gemma-4-31b-it}
export HF_HOME=${HF_HOME:-/scratch/${SLURM_JOB_ACCOUNT}/$USER/hf_cache}
mkdir -p logs "$OUT"

run() { singularity exec --bind /scratch,/project,/flash "$SIF" bash -c "source $VENV/bin/activate && $*"; }

# 1) generate (policy uses GCDs 0-1; tensor parallel 2)
HIP_VISIBLE_DEVICES=0,1 run python -m eug_dpo.generate --backend vllm --tensor-parallel-size 2 \
    --model "$MODEL" --bench data/eu_guard_v1/all_languages.jsonl --out "$OUT/generations.jsonl"

# 2) judge: serve gemma on GCDs 2-5, wait until ready, judge, stop server
HIP_VISIBLE_DEVICES=2,3,4,5 run vllm serve "$JUDGE" --tensor-parallel-size 4 --port 8000 &
SERVER=$!
until curl -sf localhost:8000/v1/models >/dev/null; do sleep 15; done
run python -m eug_dpo.judge --backend server --judge-model "$JUDGE" --prompt leaderboard \
    --in "$OUT/generations.jsonl" --out "$OUT/judged.jsonl"
run python -m eug_dpo.judge --backend server --judge-model "$JUDGE" --prompt 4label \
    --in "$OUT/generations.jsonl" --out "$OUT/judged_4label.jsonl"
kill $SERVER

# 3) score (add --baseline <base>/judged.jsonl --baseline-breakdown <base>/judged_4label.jsonl and
#    --resource-csv <HPLT table> when available)
run python -m eug_dpo.score --in "$OUT/judged.jsonl" --breakdown "$OUT/judged_4label.jsonl" --out "$OUT/metrics"
