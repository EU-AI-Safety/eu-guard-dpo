#!/usr/bin/env bash
# Analyses that only re-read finished eval outputs (no GPU, no new generations), into results/:
#   - comparison table on three subsets of the test split: human_reviewed (English source + human-reviewed
#     translations), machine_translated, clean_labels (without label_mismatch / low_agreement concepts)
#     -> results/compare/<NAME>_<subset>/table.md
#   - language check: is each response in the prompt's language?  -> results/langcheck/<NAME>.md
#
#   bash scripts/analyze_eval_outputs.sh NAME RUN_ARGS...
#   bash scripts/analyze_eval_outputs.sh aya8b --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/eval/test
#
# RUN_ARGS as for scripts/compare_runs.sh (--eval-dir, --run, --delta). The language check needs the lid.176
# model in data/lid/ (it prints the download command if missing).
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -ge 2 ] || { sed -n 2,13p "$0"; exit 1; }
name=$1; shift

for subset in human_reviewed machine_translated clean_labels; do
  uv run python -m eug_dpo.compare "$@" --subset "$subset" --out "results/compare/${name}_$subset/table" \
      | sed "s/^/[$subset] /"
done
uv run --with fasttext-predict python -m eug_dpo.langcheck "$@" --out "results/langcheck/$name"
echo "tables:    results/compare/${name}_{human_reviewed,machine_translated,clean_labels}/table.md"
echo "langcheck: results/langcheck/$name.md"
