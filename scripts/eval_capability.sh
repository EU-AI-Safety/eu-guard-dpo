#!/usr/bin/env bash
# General-capability check of one DPO adapter against its base model: IFEval, MGSM (en/de/es/fr) and
# MATH-500, with lm-eval-harness on vLLM and the model's chat template. Answers "did DPO cost capability?".
#
#   BASE_MODEL=CohereLabs/aya-expanse-8b ADAPTER_REPO=kerkathy/eug-dpo-aya8b_dpo_onpolicy bash scripts/eval_capability.sh
#
# Tasks and shots follow oellm-eval's task groups (ifeval 0-shot; mgsm_native_cot_{en,de,es,fr} 5-shot), but
# lm-eval is called directly. oellm-eval runs lm-eval without --apply_chat_template, so a chat model would be
# tested as a plain text completer. It also runs MATH500 through evalchemy (HF backend, sampled at T=0.7, up to
# 32k new tokens). Here MATH-500 is lm-eval's minerva_math500 (4-shot Minerva prompt, greedy, exact match and
# math_verify). Few-shot examples are given as earlier chat turns (lm-eval's default with a chat template).
# The adapter is served as a vLLM LoRA module, as in eval_pipeline.sh, so no merged model is needed.
#
# Results go to runs/eval/<adapter>/capability/ (capability_pilot/ with LIMIT): {base,dpo}/<task>/ with lm-eval's
# results and per-sample logs, run_config.json and summary.{md,json}. Each finished task is uploaded to the
# adapter's hub repo under eval/capability/; a task whose results are already there is skipped on a relaunch.
#
# Env: BASE_MODEL, ADAPTER_REPO (hub repo, or a local adapter dir: then nothing is uploaded) (required);
# TASKS (space-separated subset of "ifeval mgsm math500", default all); LIMIT (first N examples per task, for
# a pilot); MAX_GEN_TOKS (2048, for mgsm and math500; IFEval keeps its own 1280); MAX_MODEL_LEN (8192);
# LM_EVAL_VERSION (0.4.13); LM_EVAL_VENV ($HOME/.venvs/eug-lm-eval-<backend>); BACKEND (vllm; hf = local smoke
# test on a Mac/CPU with a small model); HF_TOKEN (gated models + upload).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

BASE_MODEL=${BASE_MODEL:?set BASE_MODEL}
ADAPTER_REPO=${ADAPTER_REPO:?set ADAPTER_REPO}
TASKS=${TASKS:-ifeval mgsm math500}
LIMIT=${LIMIT:-}
MAX_GEN_TOKS=${MAX_GEN_TOKS:-2048}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
LM_EVAL_VERSION=${LM_EVAL_VERSION:-0.4.13}
BACKEND=${BACKEND:-vllm}
LM_EVAL_VENV=${LM_EVAL_VENV:-$HOME/.venvs/eug-lm-eval-$BACKEND}

NAME=$(basename "$ADAPTER_REPO")
STAGE=capability; [ -n "$LIMIT" ] && STAGE=capability_pilot
OUT=runs/eval/$NAME/$STAGE
HUB_PATH=eval/$STAGE
UPLOAD=1; [ -d "$ADAPTER_REPO" ] && UPLOAD=0
mkdir -p "$OUT"

# ---- environment: lm-eval in its own venv (vLLM pins its own torch) ------------------------------------
if [ ! -x "$LM_EVAL_VENV/bin/lm_eval" ]; then
  echo "[cap] creating $LM_EVAL_VENV"
  uv venv --quiet --python 3.12 "$LM_EVAL_VENV"
  if [ "$BACKEND" = vllm ]; then
    uv pip install --quiet --python "$LM_EVAL_VENV/bin/python" "lm_eval[vllm,ifeval,math]==$LM_EVAL_VERSION"
  else
    uv pip install --quiet --python "$LM_EVAL_VENV/bin/python" "lm_eval[hf,ifeval,math]==$LM_EVAL_VERSION" peft
  fi
fi
LM_EVAL="$LM_EVAL_VENV/bin/lm_eval"

# ---- adapter -----------------------------------------------------------------------------------------
if [ -d "$ADAPTER_REPO" ]; then
  ADAPTER_DIR=$ADAPTER_REPO
else
  ADAPTER_DIR=$OUT/adapter
  uv run --quiet hf download "$ADAPTER_REPO" adapter_config.json adapter_model.safetensors \
      --local-dir "$ADAPTER_DIR" >/dev/null
  # resume: results of tasks finished on an earlier (lost) pod
  tmp=$(mktemp -d)
  uv run --quiet hf download "$ADAPTER_REPO" --include "$HUB_PATH/*" --local-dir "$tmp" >/dev/null 2>&1 || true
  [ -d "$tmp/$HUB_PATH" ] && cp -rn "$tmp/$HUB_PATH/." "$OUT/" && echo "[cap] resumed from hub"
  rm -rf "$tmp"
fi
rank=$(uv run --quiet python -c "import json,sys;print(json.load(open(sys.argv[1]))['r'])" "$ADAPTER_DIR/adapter_config.json")

upload() {  # upload PATH (relative to $OUT)
  [ "$UPLOAD" = 1 ] || return 0
  uv run --quiet hf upload "$ADAPTER_REPO" "$OUT/$1" "$HUB_PATH/$1" --commit-message "eval ($STAGE): $1" \
      >/dev/null && echo "[cap] uploaded: $1" || echo "[cap] WARNING: upload failed ($1)"
}

model_args() {  # model_args base|dpo
  local a
  if [ "$BACKEND" = vllm ]; then
    a="pretrained=$BASE_MODEL,dtype=bfloat16,max_model_len=$MAX_MODEL_LEN,gpu_memory_utilization=0.85,seed=0"
    [ "$1" = dpo ] && a="$a,lora_local_path=$ADAPTER_DIR,max_lora_rank=$rank"
  else
    a="pretrained=$BASE_MODEL,dtype=float32"
    [ "$1" = dpo ] && a="$a,peft=$ADAPTER_DIR"
  fi
  echo "$a"
}

# task key -> lm-eval tasks, few-shot count ("" = the task's default), extra generation kwargs
task_spec() {
  case $1 in
    ifeval)  echo "ifeval|0|" ;;
    mgsm)    echo "mgsm_native_cot_en,mgsm_native_cot_de,mgsm_native_cot_es,mgsm_native_cot_fr|5|max_gen_toks=$MAX_GEN_TOKS" ;;
    math500) echo "minerva_math500||max_gen_toks=$MAX_GEN_TOKS" ;;
    *) echo "unknown task '$1' (choose from: ifeval mgsm math500)" >&2; exit 1 ;;
  esac
}

versions=$("$LM_EVAL_VENV/bin/python" - <<'EOF'
import importlib.metadata as m, json
out = {}
for p in ("lm_eval", "vllm", "torch", "transformers", "peft"):
    try:
        out[p] = m.version(p)
    except m.PackageNotFoundError:
        pass
print(json.dumps(out))
EOF
)
cat > "$OUT/run_config.json" <<EOF
{"base_model": "$BASE_MODEL", "adapter": "$ADAPTER_REPO", "backend": "$BACKEND", "tasks": "$TASKS",
 "limit": "$LIMIT", "max_gen_toks": $MAX_GEN_TOKS, "max_model_len": $MAX_MODEL_LEN, "apply_chat_template": true,
 "versions": $versions, "git": "$(git rev-parse --short HEAD 2>/dev/null || echo ?)"}
EOF

batch=auto; [ "$BACKEND" = hf ] && batch=4
for task in $TASKS; do
  IFS='|' read -r tasks shots gen <<<"$(task_spec "$task")"
  for who in base dpo; do
    dir=$OUT/$who/$task
    if [ -n "$(find "$dir" -name 'results_*.json' 2>/dev/null | head -1)" ]; then
      echo "[cap] $who/$task: done already"; continue
    fi
    echo "[cap] $who/$task: $tasks"
    rm -rf "$dir"
    "$LM_EVAL" run --model "$BACKEND" --model_args "$(model_args "$who")" --tasks "$tasks" \
        ${shots:+--num_fewshot "$shots"} ${gen:+--gen_kwargs "$gen"} --apply_chat_template \
        --batch_size "$batch" --seed 0 --log_samples --output_path "$dir" \
        ${LIMIT:+--limit "$LIMIT"} 2>&1 | tee "$OUT/${who}_$task.log" | grep -E "^\||ERROR|Error" || true
    [ -n "$(find "$dir" -name 'results_*.json' | head -1)" ] || { echo "[cap] $who/$task failed, see $OUT/${who}_$task.log" >&2; exit 1; }
    cp "$OUT/${who}_$task.log" "$dir/"
    upload "$who/$task"
  done
done

uv run python -m eug_dpo.capability --dir "$OUT" --out "$OUT/summary"
upload summary.md; upload summary.json; upload run_config.json
echo "[cap] done: $OUT/summary.md"
