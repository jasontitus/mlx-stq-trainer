#!/bin/bash
# PLAN_B20 s14.14 (reporting only): every 10 min, copy the M5's inline held-out reads of b20-pilot / b20-main (small
# JSONs) and run classsplit.py on every runs/b20/*/heldout-step-*.json that has no .classsplit.json yet; one line per
# read is appended to runs/r1-markers/B20_CLASSSPLIT. Exits after B20_HELDOUT once everything is processed. Detached.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; PYV="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python"
M5=m5-max-host-MacBook.local; H=~/kforge-mlxtrainer
LOG="$K/runs/b20-chain/classsplit.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "start pid $$"
while :; do
  for n in b20-pilot b20-main; do
    mkdir -p "$K/runs/b20/$n"
    rsync -a --include 'heldout-step-*.json' --exclude '*' "$M5:$H/runs/$n/" "$K/runs/b20/$n/" >/dev/null 2>&1 || true
  done
  pending=0
  while IFS= read -r f; do
    case "$f" in *.classsplit.json) continue ;; esac
    out="${f%.json}.classsplit.json"
    [ -e "$out" ] && continue
    if line="$("$PYV" "$B/classsplit.py" "$f" "$K/data/round1/b20/idiom_tasks.json" 2>> "$LOG")"; then
      echo "$(date '+%F %T') $(basename "$(dirname "$f")")/$line" >> "$MK/B20_CLASSSPLIT"; log "done $f"
    else pending=$((pending + 1)); log "failed $f"; fi
  done < <(find "$K/runs/b20" -name 'heldout-step-*.json' -not -name '*.classsplit.json' 2>/dev/null | sort)
  if [ -e "$MK/B20_HELDOUT" ] && [ "$pending" = 0 ]; then log "B20_HELDOUT present and all reads split; exiting"; exit 0; fi
  [ -e "$MK/B20_STOP" ] && { log "B20_STOP; exiting"; exit 0; }
  sleep 600
done
