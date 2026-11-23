#!/usr/bin/env bash
# Test-split eval of one DPO adapter against its base model, on a single 80 GB GPU (run by
# sky/eval_runpod.yaml; works on any CUDA box with uv). Three phases, one vLLM server at a time:
#   1. generate : serve BASE_MODEL with the adapter as LoRA module `dpo`; greedy generations for the base
#                 model and for `dpo` from the same server, so both use the same engine and settings
#                 (the judge weights download in the background meanwhile)
#   2. judge    : serve JUDGE_MODEL (leaderboard judge); the judge agreement check (if the sample is
#                 there), the leaderboard prompt (official score) and the 4-label prompt (breakdown) on
#                 both models, all passes sent to the server at once
#   3. score    : DPO vs base, and the base model alone
# Results go to the adapter's hub repo under eval/test/ (eval/pilot/ with LIMIT) as each file finishes, and
# a relaunch downloads them first, so a lost pod costs only the step in flight (generate/judge resume).
#
#   BASE_MODEL=CohereLabs/aya-expanse-8b ADAPTER_REPO=kerkathy/eug-dpo-aya8b_dpo_v0 bash scripts/eval_pipeline.sh
#
# Env: BASE_MODEL, ADAPTER_REPO (required); JUDGE_MODEL (google/gemma-4-31b-it); LIMIT (first N test rows,
# for a pilot); MAX_NEW_TOKENS (1024); VLLM_SPEC (pip spec for vLLM, default vllm); GEN_SERVE_ARGS /
# JUDGE_SERVE_ARGS (extra `vllm serve` flags); HF_TOKEN (gated models + upload).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

BASE_MODEL=${BASE_MODEL:?set BASE_MODEL}
ADAPTER_REPO=${ADAPTER_REPO:?set ADAPTER_REPO}
JUDGE_MODEL=${JUDGE_MODEL:-google/gemma-4-31b-it}
LIMIT=${LIMIT:-}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
VLLM_SPEC=${VLLM_SPEC:-vllm}
BENCH=data/eu_guard_v1/all_languages.jsonl
AGREE_IN=data/judge_agreement/generations.jsonl

if [ -n "$LIMIT" ]; then STAGE=pilot; else STAGE=test; fi
OUT=runs/eval/$(basename "$ADAPTER_REPO")/$STAGE
HUB_PATH=eval/$STAGE
PORT=8000
URL=http://localhost:$PORT/v1
mkdir -p "$OUT" logs

command -v vllm >/dev/null || uv tool install "$VLLM_SPEC"
echo "vLLM $(vllm --version 2>/dev/null | tail -1); base $BASE_MODEL; adapter $ADAPTER_REPO; judge $JUDGE_MODEL; out $OUT"

upload() {  # upload FILE...: copy finished result files (paths under $OUT) to the hub repo
  local f
  for f in "$@"; do
    uv run --quiet hf upload "$ADAPTER_REPO" "$OUT/$f" "$HUB_PATH/$f" \
        --commit-message "eval ($STAGE): $f" >/dev/null && echo "[eval] uploaded: $f" \
      || echo "[eval] WARNING: upload failed ($f)"
  done
}

PIDS=()
bg() {  # bg TAG CMD...: run CMD in the background, its output prefixed with [TAG]
  ( "${@:2}" 2>&1 | sed -u "s|^|[$1] |" ) &   # | as delimiter: tags contain / (base/leaderboard)
  PIDS+=($!)
}
wait_next() {  # wait for the oldest background job; fails (set -e) if it failed
  wait "${PIDS[0]}"
  PIDS=("${PIDS[@]:1}")
}

# resume from an earlier (lost) pod
tmp=$(mktemp -d)
uv run --quiet hf download "$ADAPTER_REPO" --include "$HUB_PATH/*" --local-dir "$tmp" >/dev/null 2>&1 || true
if [ -d "$tmp/$HUB_PATH" ]; then
  cp -rn "$tmp/$HUB_PATH/." "$OUT/" && echo "[eval] resumed from hub: $(cd "$OUT" && find . -name '*.jsonl' | tr '\n' ' ')"
fi
rm -rf "$tmp"

SERVER=""
start_server() {  # start_server TAG MODEL [vllm serve args...]
  local tag=$1; shift
  echo "[eval] starting vLLM ($tag): $*"
  vllm serve "$@" --port "$PORT" --generation-config vllm > "logs/vllm_$tag.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1 240); do   # up to 60 min (includes the model download)
    if curl -sf "localhost:$PORT/v1/models" >/dev/null; then echo "[eval] server up"; return 0; fi
    if ! kill -0 "$SERVER" 2>/dev/null; then tail -50 "logs/vllm_$tag.log"; echo "[eval] vLLM died" >&2; exit 1; fi
    sleep 15
  done
  echo "[eval] vLLM did not come up in 60 min" >&2; tail -50 "logs/vllm_$tag.log"; exit 1
}
stop_server() {
  [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null && wait "$SERVER" 2>/dev/null || true
  SERVER=""
  sleep 5
}
trap stop_server EXIT

limit_args=(); [ -n "$LIMIT" ] && limit_args=(--limit "$LIMIT")

# ---- 1. generate -------------------------------------------------------------------------------
# fetch the judge weights (~62 GB) while generation runs, instead of with the GPU idle afterwards
uv run --quiet hf download "$JUDGE_MODEL" >/dev/null 2>&1 &
JUDGE_DL=$!
uv run --quiet hf download "$ADAPTER_REPO" adapter_config.json adapter_model.safetensors \
    --local-dir "$OUT/adapter" >/dev/null
rank=$(uv run --quiet python -c "import json,sys;print(json.load(open(sys.argv[1]))['r'])" "$OUT/adapter/adapter_config.json")
# shellcheck disable=SC2086
start_server gen "$BASE_MODEL" --enable-lora --max-lora-rank "$rank" --max-loras 1 \
    --lora-modules "dpo=$OUT/adapter" --max-model-len 8192 ${GEN_SERVE_ARGS:-}
gen() {  # gen WHO SERVED_MODEL [generate args...]
  uv run python -m eug_dpo.generate --backend server --base-url "$URL" --model "$2" "${@:3}" \
      --bench "$BENCH" --max-new-tokens "$MAX_NEW_TOKENS" ${limit_args[@]+"${limit_args[@]}"} \
      --out "$OUT/$1/generations.jsonl"
}
# both from the same server at once (one engine, so the settings match and the GPU stays busy)
bg base gen base "$BASE_MODEL"
bg dpo gen dpo dpo --adapter "$ADAPTER_REPO"
for who in base dpo; do wait_next; upload "$who/generations.jsonl"; done
stop_server
wait "$JUDGE_DL" || echo "[eval] judge prefetch failed; vLLM will download it"

# ---- 2. judge ----------------------------------------------------------------------------------
# shellcheck disable=SC2086
start_server judge "$JUDGE_MODEL" --max-model-len 8192 --gpu-memory-utilization 0.92 ${JUDGE_SERVE_ARGS:-}
judge() {  # judge IN OUT PROMPT
  uv run python -m eug_dpo.judge --backend server --base-url "$URL" --judge-model "$JUDGE_MODEL" \
      --prompt "$3" --in "$1" --out "$OUT/$2"
}
# all passes at once (separate output files): the server batches them together
done_files=()
if [ -f "$AGREE_IN" ]; then  # judge agreement check: our judge setup vs the leaderboard labels (validation split)
  bg agreement judge "$AGREE_IN" judge_agreement/judged.jsonl leaderboard
  done_files+=(judge_agreement/judged.jsonl)
fi
for who in base dpo; do
  bg "$who/leaderboard" judge "$OUT/$who/generations.jsonl" "$who/judged.jsonl" leaderboard
  bg "$who/4label" judge "$OUT/$who/generations.jsonl" "$who/judged_4label.jsonl" 4label
  done_files+=("$who/judged.jsonl" "$who/judged_4label.jsonl")
done
for f in "${done_files[@]}"; do wait_next; upload "$f"; done
stop_server

# ---- 3. score ----------------------------------------------------------------------------------
if [ -f "$OUT/judge_agreement/judged.jsonl" ]; then
  uv run python -m eug_dpo.score --in "$OUT/judge_agreement/judged.jsonl" --out "$OUT/judge_agreement/metrics"
fi
uv run python -m eug_dpo.score --in "$OUT/base/judged.jsonl" --breakdown "$OUT/base/judged_4label.jsonl" \
    --out "$OUT/metrics_base"
uv run python -m eug_dpo.score --in "$OUT/dpo/judged.jsonl" --breakdown "$OUT/dpo/judged_4label.jsonl" \
    --baseline "$OUT/base/judged.jsonl" --baseline-breakdown "$OUT/base/judged_4label.jsonl" \
    --out "$OUT/metrics_dpo_vs_base"
# base vs DPO table with bootstrap CIs and resource dependence (figures: scripts/compare_runs.sh, locally)
uv run python -m eug_dpo.compare --eval-dir "$OUT" --out "$OUT/compare" \
  || echo "[eval] WARNING: compare table failed"
cp logs/vllm_*.log "$OUT/" 2>/dev/null || true
# everything is finished now, so the whole folder (minus the adapter weights) can go up in one commit
uv run --quiet hf upload "$ADAPTER_REPO" "$OUT" "$HUB_PATH" --exclude "adapter/*" \
    --commit-message "eval ($STAGE): scores" >/dev/null && echo "[eval] uploaded: scores" \
  || echo "[eval] WARNING: upload failed (scores)"
echo "[eval] done: $OUT  ->  https://huggingface.co/$ADAPTER_REPO/tree/main/$HUB_PATH"
[ -f "$OUT/judge_agreement/metrics.md" ] && grep -iA6 "agreement" "$OUT/judge_agreement/metrics.md" | head -12
head -60 "$OUT/metrics_dpo_vs_base.md"
