#!/usr/bin/env bash
# `sky launch` on Runpod with three guards against paying for nothing:
#   1. Stuck pod: SkyPilot waits forever for a pod whose container never starts (no SSH port), and the
#      pod bills meanwhile. While the pod is booting this polls Runpod; a pod with no SSH after
#      STUCK_MIN minutes is deleted and the launch retried (up to MAX_ATTEMPTS times).
#   2. Ctrl+C: plain `sky launch` keeps provisioning on the API server after Ctrl+C. Here, Ctrl+C
#      before the pod is reachable cancels the launch and deletes the pod; after that it only detaches
#      (the job keeps running; with --down the pod is deleted when it ends).
#   3. With --down: once the launch ends, waits up to 5 min for the pod to disappear and deletes it
#      if SkyPilot's autodown did not (failed provisioning, hung pod). Not active after a detach.
#
#   bash sky/guarded_launch.sh CLUSTER TASK.yaml [sky launch args...]
#   e.g. bash sky/guarded_launch.sh dpo-rp sky/train_runpod.yaml --secret HF_TOKEN --secret WANDB_API_KEY \
#            --down --retry-until-up
#
# Env: STUCK_MIN (default 10), MAX_ATTEMPTS (default 3), POLL_S (default 30).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 2 ]; then
  echo "usage: $0 CLUSTER TASK.yaml [sky launch args...]" >&2
  exit 2
fi
cluster=$1; shift
STUCK_MIN=${STUCK_MIN:-10}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
POLL_S=${POLL_S:-30}

wd() { uv run --quiet --no-project python -I sky/runpod_watchdog.py "$@"; }  # stdlib only

req=""; logs_pid=""; ready=0

teardown() {
  [ -n "$logs_pid" ] && kill "$logs_pid" 2>/dev/null || true
  [ -n "$req" ] && sky api cancel "$req" >/dev/null 2>&1 || true
  sky down -y "$cluster" >/dev/null 2>&1 || true
  wd delete "$cluster" || true   # whatever `sky down` missed
  req=""; logs_pid=""
}

on_interrupt() {
  trap - INT TERM
  if [ "$ready" = 1 ]; then
    [ -n "$logs_pid" ] && kill "$logs_pid" 2>/dev/null || true
    echo
    echo "[guard] Detached. The job keeps running on '$cluster'."
    echo "[guard]   re-attach: sky logs $cluster    stop and delete the pod: sky down $cluster"
  else
    echo
    echo "[guard] Interrupted before the pod was reachable: cancelling the launch and deleting pods."
    teardown
  fi
  exit 130
}
trap on_interrupt INT TERM

extra=()
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  [ "$attempt" -gt 1 ] && echo "[guard] Attempt $attempt/$MAX_ATTEMPTS"
  out=$(sky launch -c "$cluster" --async ${extra[@]+"${extra[@]}"} "$@" | tee /dev/stderr)
  req=$(grep -oE 'Submitted sky\.launch request: [0-9a-f-]+' <<<"$out" | awk '{print $NF}' || true)
  if [ -z "$req" ]; then
    echo "[guard] No launch request submitted." >&2
    exit 1
  fi
  extra=(-y)   # don't re-ask for confirmation on retries

  sky api logs "$req" &
  logs_pid=$!
  ready=0
  stuck=""
  while kill -0 "$logs_pid" 2>/dev/null; do
    for _ in $(seq "$POLL_S"); do
      kill -0 "$logs_pid" 2>/dev/null || break
      sleep 1
    done
    state=$(wd check "$cluster" --stuck-min "$STUCK_MIN")
    case "$state" in
      ready) ready=1; echo "[guard] Pod reachable over SSH; stuck-pod watchdog off."; break ;;
      stuck*) stuck=$state; break ;;
    esac
  done

  if [ -n "$stuck" ]; then
    echo "[guard] $stuck. Deleting it and relaunching."
    teardown
    continue
  fi
  wait "$logs_pid" && rc=0 || rc=$?
  logs_pid=""
  # Backstop for --down: SkyPilot's autodown runs on the pod itself and is only set once the job is
  # submitted, so a launch that fails mid-provisioning, or a pod that hangs, can leave a billing pod.
  if [[ " $* " == *" --down "* ]]; then
    echo "[guard] Launch ended; checking the pod is deleted (--down)..."
    gone=0
    for _ in $(seq 10); do
      [ "$(wd check "$cluster" --stuck-min 1e9)" = none ] && { gone=1; break; }
      sleep 30
    done
    if [ "$gone" = 1 ]; then
      echo "[guard] No pods left for '$cluster'."
    else
      echo "[guard] Pod still up 5 min after the launch ended; deleting it."
      teardown
    fi
  fi
  exit "$rc"
done
echo "[guard] Giving up: $MAX_ATTEMPTS pods in a row never became reachable." >&2
exit 1
