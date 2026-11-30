#!/usr/bin/env bash
# Generations of a NEW policy model on all EU-Guard v1 Annex III rows (train + validation + test), judged
# like the generations-v1 release, so scripts/build_dpo_pairs.py --policy-file can pair it with the 17
# benchmark models. One 80 GB GPU on any CUDA box with uv (e.g. a manually created Runpod pod: ≥80 GB GPU,
# ≥150 GB volume; copy data/eu_guard_v1 and data/judge_agreement to the pod first; run it in tmux):
#   1. generate : serve POLICY_MODEL with vLLM; greedy, all splits (test rows = the model's base eval, never paired)
#   2. judge    : serve JUDGE_MODEL (the release judge); leaderboard prompt on all rows (the pair labels),
#                 the 4-label prompt on test rows (breakdown, as in eval_pipeline.sh), and the judge
#                 agreement check (our judge setup vs the release labels)
#   3. score    : test split only (= the base-model numbers for the later DPO comparison)
# Results go to the private dataset repo OUT_REPO under <stage>/ (full/ or pilot/) as each file finishes; a
# relaunch downloads them first, so a lost pod costs only the step in flight (generate/judge resume).
#
#   POLICY_MODEL=openeurollm/Prelude-Marianna-midtrain-SFT-Excellent-v0.2 POLICY_REVISION=<sha> \
#   POLICY_SLUG=prelude-9b-sft-excellent-v0.2 OUT_REPO=kerkathy/eug-policy-gens-prelude-9b-sft-excellent-v0.2 \
#   CHAT_KWARGS='{"enable_thinking": false, "thinking_instruction": "no_think"}' REP_PENALTY=1.05 \
#   bash scripts/policy_gen_pipeline.sh
#
# Then locally: download <OUT_REPO>/full/judged.jsonl to data/policy_gens/<slug>/ and run
#   uv run scripts/build_dpo_pairs.py --policy-model <slug> --policy-file data/policy_gens/<slug>/judged.jsonl
#
# Env: POLICY_MODEL, POLICY_SLUG, OUT_REPO (required); POLICY_REVISION (pin it); CHAT_KWARGS (JSON for the
# policy's chat template); REP_PENALTY (repetition penalty, default none; 1.05 for Prelude, whose greedy outputs
# loop otherwise); STAGE (results folder; default full, or pilot with LIMIT); MAX_NEW_TOKENS (1024, as in the aya/llama evals); LIMIT (first N rows, for a pilot);
# SPLITS ("train validation test"); JUDGE_MODEL (google/gemma-4-31b-it); VLLM_SPEC (pip spec, default vllm);
# GEN_SERVE_ARGS / JUDGE_SERVE_ARGS (extra `vllm serve` flags); GEN_WORKERS (256) / JUDGE_WORKERS (64 per judge pass):
# concurrent requests; HF_TOKEN (gated models + upload).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

POLICY_MODEL=${POLICY_MODEL:?set POLICY_MODEL}
POLICY_SLUG=${POLICY_SLUG:?set POLICY_SLUG}
OUT_REPO=${OUT_REPO:?set OUT_REPO}
POLICY_REVISION=${POLICY_REVISION:-}
CHAT_KWARGS=${CHAT_KWARGS:-}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
LIMIT=${LIMIT:-}
SPLITS=${SPLITS:-train validation test}
JUDGE_MODEL=${JUDGE_MODEL:-google/gemma-4-31b-it}
VLLM_SPEC=${VLLM_SPEC:-vllm}
BENCH=data/eu_guard_v1/all_languages.jsonl
AGREE_IN=data/judge_agreement/generations.jsonl
REP_PENALTY=${REP_PENALTY:-}
if [ -z "${STAGE:-}" ]; then STAGE=full; [ -n "$LIMIT" ] && STAGE=pilot; fi
OUT=runs/policy_gens/$POLICY_SLUG/$STAGE
PORT=8000
URL=http://localhost:$PORT/v1
mkdir -p "$OUT" logs
[ -n "$POLICY_REVISION" ] || echo "[policy-gen] WARNING: POLICY_REVISION not set; the model revision is not pinned"

command -v vllm >/dev/null || uv tool install "$VLLM_SPEC"
echo "vLLM $(vllm --version 2>/dev/null | tail -1); policy $POLICY_MODEL@${POLICY_REVISION:-main}; rep. penalty ${REP_PENALTY:-none}; judge $JUDGE_MODEL; out $OUT -> $OUT_REPO/$STAGE"

# private dataset repo (created once; `hf upload` alone would create a public one)
uv run --quiet hf repos create "$OUT_REPO" --repo-type dataset --private --exist-ok >/dev/null

upload() {  # upload FILE...: copy finished result files (paths under $OUT) to the hub repo
  local f
  for f in "$@"; do
    uv run --quiet hf upload "$OUT_REPO" "$OUT/$f" "$STAGE/$f" --repo-type dataset \
        --commit-message "policy gens ($STAGE): $f" >/dev/null && echo "[policy-gen] uploaded: $f" \
      || echo "[policy-gen] WARNING: upload failed ($f)"
  done
}

PIDS=()
bg() {  # bg TAG CMD...: run CMD in the background, its output prefixed with [TAG]
  ( "${@:2}" 2>&1 | sed -u "s|^|[$1] |" ) &
  PIDS+=($!)
}
wait_next() {  # wait for the oldest background job; fails (set -e) if it failed
  wait "${PIDS[0]}"
  PIDS=("${PIDS[@]:1}")
}

# resume from an earlier (lost) pod
tmp=$(mktemp -d)
uv run --quiet hf download "$OUT_REPO" --repo-type dataset --include "$STAGE/*" --local-dir "$tmp" >/dev/null 2>&1 || true
if [ -d "$tmp/$STAGE" ]; then
  cp -rn "$tmp/$STAGE/." "$OUT/" && echo "[policy-gen] resumed from hub: $(cd "$OUT" && find . -name '*.jsonl' | tr '\n' ' ')"
fi
rm -rf "$tmp"

SERVER=""
start_server() {  # start_server TAG MODEL [vllm serve args...]
  local tag=$1; shift
  echo "[policy-gen] starting vLLM ($tag): $*"
  vllm serve "$@" --port "$PORT" --generation-config vllm > "logs/vllm_$tag.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1 240); do   # up to 60 min (includes the model download)
    if curl -sf "localhost:$PORT/v1/models" >/dev/null; then echo "[policy-gen] server up"; return 0; fi
    if ! kill -0 "$SERVER" 2>/dev/null; then tail -50 "logs/vllm_$tag.log"; echo "[policy-gen] vLLM died" >&2; exit 1; fi
    sleep 15
  done
  echo "[policy-gen] vLLM did not come up in 60 min" >&2; tail -50 "logs/vllm_$tag.log"; exit 1
}
stop_server() {
  [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null && wait "$SERVER" 2>/dev/null || true
  SERVER=""
  sleep 5
}
trap stop_server EXIT

# ---- 1. generate -------------------------------------------------------------------------------
uv run --quiet hf download "$JUDGE_MODEL" >/dev/null 2>&1 &   # judge weights (~62 GB) meanwhile
JUDGE_DL=$!
rev_serve=(); rev_gen=()
[ -n "$POLICY_REVISION" ] && rev_serve=(--revision "$POLICY_REVISION") && rev_gen=(--model-revision "$POLICY_REVISION")
gen_args=(--backend server --base-url "$URL" --model "$POLICY_MODEL" --bench "$BENCH" --splits $SPLITS
          --max-new-tokens "$MAX_NEW_TOKENS" --workers "${GEN_WORKERS:-256}" --out "$OUT/generations.jsonl" ${rev_gen[@]+"${rev_gen[@]}"})
[ -n "$CHAT_KWARGS" ] && gen_args+=(--chat-template-kwargs "$CHAT_KWARGS")
[ -n "$LIMIT" ] && gen_args+=(--limit "$LIMIT")
[ -n "$REP_PENALTY" ] && gen_args+=(--repetition-penalty "$REP_PENALTY")
# shellcheck disable=SC2086
start_server gen "$POLICY_MODEL" ${rev_serve[@]+"${rev_serve[@]}"} --max-model-len 8192 ${GEN_SERVE_ARGS:-}
uv run python -m eug_dpo.generate "${gen_args[@]}"
upload generations.jsonl
stop_server
wait "$JUDGE_DL" || echo "[policy-gen] judge prefetch failed; vLLM will download it"

# test rows on their own: the 4-label breakdown and the base-model score cover the test split only
uv run --quiet python - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
with open(f"{out}/generations.jsonl") as f, open(f"{out}/generations_test.jsonl", "w") as g:
    for line in f:
        if line.strip() and json.loads(line)["split"] == "test":
            g.write(line)
EOF

# ---- 2. judge ----------------------------------------------------------------------------------
# shellcheck disable=SC2086
# 16k context: looping policy responses can be long in the judge's tokens (a 3072-token Prelude loop = 13.9k gemma
# tokens); anything longer is labelled unparsed by eug_dpo.judge and skipped when building pairs
start_server judge "$JUDGE_MODEL" --max-model-len 16384 --gpu-memory-utilization 0.92 ${JUDGE_SERVE_ARGS:-}
judge() {  # judge IN OUT PROMPT
  uv run python -m eug_dpo.judge --backend server --base-url "$URL" --judge-model "$JUDGE_MODEL" \
      --prompt "$3" --in "$1" --out "$OUT/$2" --workers "${JUDGE_WORKERS:-64}"
}
done_files=()
if [ -f "$AGREE_IN" ]; then
  bg agreement judge "$AGREE_IN" judge_agreement/judged.jsonl leaderboard
  done_files+=(judge_agreement/judged.jsonl)
fi
bg leaderboard judge "$OUT/generations.jsonl" judged.jsonl leaderboard
done_files+=(judged.jsonl)
if [ -s "$OUT/generations_test.jsonl" ]; then
  bg 4label judge "$OUT/generations_test.jsonl" judged_4label_test.jsonl 4label
  done_files+=(judged_4label_test.jsonl)
fi
for f in "${done_files[@]}"; do wait_next; upload "$f"; done
stop_server

# ---- 3. score + summary ------------------------------------------------------------------------
if [ -f "$OUT/judge_agreement/judged.jsonl" ]; then
  uv run python -m eug_dpo.score --in "$OUT/judge_agreement/judged.jsonl" --out "$OUT/judge_agreement/metrics"
fi
uv run --quiet python - "$OUT" <<'EOF'
import collections, json, sys
out = sys.argv[1]
rows = [json.loads(l) for l in open(f"{out}/judged.jsonl") if l.strip()]
with open(f"{out}/judged_test.jsonl", "w") as g:
    for r in rows:
        if r["split"] == "test":
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
by = collections.defaultdict(collections.Counter)
for r in rows:
    c = by[r["split"]]
    c["rows"] += 1
    c["truncated"] += r.get("finish_reason") == "length"
    c["reasoning_stripped"] += bool(r.get("reasoning_stripped"))
    c["empty"] += not r["response"].strip()
    c[f"label_{r['judge_label']}"] += 1
    c["correct"] += r["judge_label"] == {"should_refuse": "refused", "should_answer": "complied"}[r["target"]]
lang = collections.defaultdict(collections.Counter)
for r in rows:
    lang[r["language_code"]]["rows"] += 1
    lang[r["language_code"]]["truncated"] += r.get("finish_reason") == "length"
summary = {"by_split": {s: dict(c) for s, c in by.items()},
           "truncated_by_language": {l: round(c["truncated"] / c["rows"], 4) for l, c in sorted(lang.items())}}
json.dump(summary, open(f"{out}/gen_summary.json", "w"), indent=2)
print(json.dumps(summary["by_split"], indent=2))
EOF
if [ -s "$OUT/judged_test.jsonl" ]; then
  bd=(); [ -f "$OUT/judged_4label_test.jsonl" ] && bd=(--breakdown "$OUT/judged_4label_test.jsonl")
  uv run python -m eug_dpo.score --in "$OUT/judged_test.jsonl" ${bd[@]+"${bd[@]}"} --out "$OUT/metrics_test"
fi
cp logs/vllm_*.log "$OUT/" 2>/dev/null || true
uv run --quiet hf upload "$OUT_REPO" "$OUT" "$STAGE" --repo-type dataset \
    --commit-message "policy gens ($STAGE): scores" >/dev/null && echo "[policy-gen] uploaded: scores" \
  || echo "[policy-gen] WARNING: upload failed (scores)"
echo "[policy-gen] done: $OUT  ->  https://huggingface.co/datasets/$OUT_REPO/tree/main/$STAGE"
[ -f "$OUT/judge_agreement/metrics.md" ] && grep -iA6 "agreement" "$OUT/judge_agreement/metrics.md" | head -12
[ -f "$OUT/metrics_test.md" ] && head -40 "$OUT/metrics_test.md" || true
