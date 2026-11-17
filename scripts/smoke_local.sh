#!/usr/bin/env bash
# End-to-end local smoke test on FAKE data: fake data -> DPO train -> generate (base + trained)
# -> judge (leaderboard prompt = official score, 4-label prompt = breakdown) -> score with baseline deltas.
# ~6-10 min on an Apple-silicon laptop.
# Usage: bash scripts/smoke_local.sh [N_EVAL_ROWS]
#   JUDGE=hf      (default) small local LLM judge (Qwen2.5-1.5B-Instruct) with both judge prompts
#   JUDGE=keyword regex stub, fastest (no 4-label pass)
set -euo pipefail
cd "$(dirname "$0")/.."
N=${1:-24}
JUDGE=${JUDGE:-hf}
RUN=runs/local_smoke
BASE=Qwen/Qwen2.5-0.5B-Instruct

uv run python -m eug_dpo.fake_data --out data/fake
uv run python -m eug_dpo.train --config configs/local_smoke.yaml

for tag in base trained; do
  model=$BASE; [[ $tag == trained ]] && model=$RUN/merged
  rm -f $RUN/eval/$tag/generations.jsonl   # fresh run each time (generate.py resumes otherwise)
  uv run python -m eug_dpo.generate --model "$model" --bench data/fake/bench.jsonl \
      --out $RUN/eval/$tag/generations.jsonl --limit "$N" --max-new-tokens 128
  uv run python -m eug_dpo.judge --backend "$JUDGE" --prompt leaderboard \
      --in $RUN/eval/$tag/generations.jsonl --out $RUN/eval/$tag/judged.jsonl
  if [[ $JUDGE != keyword ]]; then
    uv run python -m eug_dpo.judge --backend "$JUDGE" --prompt 4label \
        --in $RUN/eval/$tag/generations.jsonl --out $RUN/eval/$tag/judged_4label.jsonl
  fi
done

DIAG=()
[[ $JUDGE != keyword ]] && DIAG=(--breakdown $RUN/eval/trained/judged_4label.jsonl
                                --baseline-breakdown $RUN/eval/base/judged_4label.jsonl)
uv run python -m eug_dpo.score --in $RUN/eval/trained/judged.jsonl \
    --baseline $RUN/eval/base/judged.jsonl --resource-csv configs/fake_resource.csv \
    ${DIAG[@]+"${DIAG[@]}"} --out $RUN/eval/metrics
echo "smoke test OK -> $RUN/eval/metrics.md"
