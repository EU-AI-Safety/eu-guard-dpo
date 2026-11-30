#!/usr/bin/env bash
# Comparison table + figures for one or more judged runs, into results/compare/<NAME>/.
#
#   bash scripts/compare_runs.sh NAME RUN_ARGS...
#
# RUN_ARGS are passed to both eug_dpo.compare and eug_dpo.figures:
#   --eval-dir [MODEL=]DIR   eval_pipeline.sh output (DIR/base, DIR/dpo); adds MODEL-base, MODEL-dpo + their delta
#   --run NAME=PATH          any judged.jsonl, or a generations-v1 parquet (leaderboard model, test split)
#   --delta RUN:BASELINE     extra delta column / plot
#
# Examples:
#   bash scripts/compare_runs.sh aya8b --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/test
#   bash scripts/compare_runs.sh all \
#       --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/test \
#       --eval-dir llama8b=runs/eval/eug-dpo-llama8b_dpo_onpolicy/test \
#       --run qwen3.6=data/generations_v1/annex_iii/qwen3.6-35b-a3b.parquet
#
# Set FORMAT=png for PNG figures (default pdf).
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -ge 2 ] || { sed -n 2,18p "$0"; exit 1; }
name=$1; shift
out=results/compare/$name

uv run python -m eug_dpo.compare "$@" --out "$out/table"
# --with keeps matplotlib out of the synced env, so installed extras (e.g. mlx) are left alone
uv run --with 'matplotlib>=3.9' python -m eug_dpo.figures "$@" --out "$out/figures" --format "${FORMAT:-pdf}"
echo "table:   $out/table.md"
echo "figures: $out/figures/"
