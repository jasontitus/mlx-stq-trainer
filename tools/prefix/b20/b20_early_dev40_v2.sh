#!/bin/bash
# B20 EARLY kernel-generation checks (coordinator 2026-11-05 06:55, Jason: "I'd like to know if it is working before
# tomorrow"). Same procedure as b20_at112.sh part (a), for an earlier adapter: dev40 greedy on the Studio (sushi
# zig-out-b20, same args/seeds as base-dev40-g-studio) -> dist scoring (priority 90) -> FROZEN autofix on the fixed
# compile errors -> b20_dev40_compare.py vs base-dev40-g-studio (original and +autofix). Reporting only: the judged
# step stays 112; nothing here gates or changes the training run.
#   b20_early_dev40.sh <tag> local <adapter dir>          e.g. pilot-s16 local runs/b20/adapters/pilot-s16
#   b20_early_dev40.sh <tag> m5 <run name> <step>         e.g. main-s56 m5 b20-main 56   (waits for the checkpoint)
# For an m5 checkpoint the layer-local serving gate (tools/b20_layergate/run.sh) runs AFTER generation, so the compare
# is labelled UNVERIFIED-SERVING until it PASSes (re-run the compare then). Never kills, never deletes; every GPU job
# takes the Studio gpu-lock (FIFO). Markers: runs/r1-markers/B20_EARLY_<TAG>_{QUEUED,DEV40}. bash 3.2.
set -euo pipefail
TAG="${1:?tag}"; MODE="${2:?local|m5}"
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"
M5=m5-max-host-MacBook.local; S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
H=~/kforge-mlxtrainer
AD="$K/runs/b20/adapters"; CL="$K/runs/b20-chain"; LOG="$CL/early-$TAG.log"
GS="$HOME/experiments/sushi-dsv41-lora-up2/scripts/dsv41-lora"
PACKS="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
UT="$(printf '%s' "$TAG" | tr 'a-z-' 'A-Z_')"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
log "start pid $$ tag $TAG mode $MODE"
if [ "$MODE" = local ]; then
  SRC="${3:?adapter dir}"; case "$SRC" in /*) ;; *) SRC="$K/$SRC" ;; esac
  [ -s "$SRC/adapter.safetensors" ] || { log "no adapter at $SRC"; exit 1; }
  [ "$SRC" = "$AD/$TAG" ] || { mkdir -p "$AD/$TAG"; rsync -a "$SRC/" "$AD/$TAG/"; }
else
  RN="${3:?run name}"; ST="$(printf '%06d' "${4:?step}")"; C="$H/runs/$RN/ckpt/step-$ST"
  while ! $S "test -s $C/adapter/adapter.safetensors" 2>/dev/null; do
    [ -e "$MK/B20_STOP" ] && { log "B20_STOP; exiting"; exit 0; }; sleep 300; done
  sleep 60  # let the checkpoint writer finish the directory
  mkdir -p "$AD/$TAG"; rsync -a "$M5:$C/adapter/" "$AD/$TAG/" >> "$LOG" 2>&1
  log "adapter copied from $C"
fi
RUN="EVALONLY-r1-B20-$TAG-dev40-g-studio"
cd "$K"
# v2 (2026-11-05 14:45): the Studio desktop apps left 86.8 GB available; budget 92 failed InsufficientMemory. The
# expert-cache budget changes residency/speed only, so fall back. A failed load leaves no results; same run dir reused.
# v2b (15:55): gen_only.sh refuses (rc 3) while another sushi runs, so wait for the Studio's GPU instead of failing.
while pgrep -f "zig-out[^ ]*/bin/sushi |sushi-lora/zig-out/bin/sushi|sushi_eval\.sh" > /dev/null; do
  [ -e "$MK/B20_STOP" ] && { log "B20_STOP; exiting"; exit 0; }; sleep 60; done
log "Studio GPU free; starting generation"
for bud in 92 86 82 78; do
  rc=0
  SUSHI_BIN="$HOME/experiments/sushi-dsv41-lora-up2/zig-out-b20/bin/sushi" PY=/opt/homebrew/anaconda3/bin/python3 \
    KILL_OTHER_GPU_USERS=0 DSV41_BUDGET_GB=$bud /bin/bash "$GS/gen_only.sh" "$PACKS" "$RUN" "r1b20e$(printf '%s' "$TAG" | tr -cd 'a-z0-9' | cut -c1-6)" --lora "$AD/$TAG" >> "$CL/evalgen-$RUN.out" 2>&1 || rc=$?
  log "budget $bud: gen rc $rc"
  [ "$rc" = 0 ] && break
  tail -40 "$CL/evalgen-$RUN.out" | grep -q InsufficientMemory || break
  sleep 30
done
touch "runs/$RUN/EVAL-MEASUREMENT-ONLY" 2>/dev/null || true
if [ "$rc" = 0 ]; then python3 -m dist.producers add-run "$RUN" "runs/$RUN" --priority 90 --final >> "$LOG" 2>&1 || true; fi
mark "B20_EARLY_${UT}_QUEUED" "dev40 greedy $TAG gen rc $rc (scoring queued if 0); compare to EVALONLY-r1-base-dev40-g-studio"
[ "$rc" = 0 ] || exit 0
if [ "$MODE" = m5 ]; then  # serving gate for this adapter (Studio lock, after generation); appends to B20_LAYERGATE
  ( /bin/bash "$K/tools/b20_layergate/run.sh" "$AD/$TAG" "$TAG" >> "$LOG" 2>&1 || log "layergate rc $?" ) &
fi
scored() { local n s; n=$(ls -d "runs/$1"/*__*/result.json 2>/dev/null | wc -l | tr -d ' '); s=$(ls -d "runs/$1"/*__*/score.json 2>/dev/null | wc -l | tr -d ' '); [ "$n" -gt 0 ] && [ "$s" -ge "$n" ]; }
cmp() { echo "$(date '+%F %T') $1 $(python3 "$B/b20_dev40_compare.py" "${RUN#EVALONLY-r1-}" "$TAG" 2>> "$LOG" | tail -1)" > "$MK/B20_EARLY_${UT}_DEV40"; log "compare ($1) written"; }
for _ in $(seq 1 288); do scored "$RUN" && break; sleep 300; done
cmp "ORIGINAL-SCORED (autofix pending)"
python3 runs/autofix/b20_autofix_apply.py "$RUN" >> "$LOG" 2>&1 || { log "autofix apply failed"; exit 0; }
AF="runs/AUTOFIX-r1-${RUN#EVALONLY-r1-}"
if [ -s "runs/autofix/dev40-b20/$RUN.items.jsonl" ] && [ ! -d "$AF" ]; then
  python3 runs/autofix/make_af_run.py "$AF" "runs/autofix/dev40-b20/$RUN.items.jsonl" >> "$LOG" 2>&1 || true
  touch "$AF/EVAL-MEASUREMENT-ONLY" 2>/dev/null || true
  python3 -m dist.producers add-run "AUTOFIX-r1-${RUN#EVALONLY-r1-}" "$AF" --priority 90 --final >> "$LOG" 2>&1 || true
  for _ in $(seq 1 288); do
    n=$(ls -d "$AF"/*__*/response.txt 2>/dev/null | wc -l | tr -d ' ')
    s=$(ls -d "$AF"/*__*/score.json 2>/dev/null | wc -l | tr -d ' ')
    [ "$s" -ge "$n" ] && break; sleep 300; done
fi
cmp "FINAL"
