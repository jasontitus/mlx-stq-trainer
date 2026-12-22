#!/bin/bash
# B20 step-112 extras (Studio, DETACHED; PLAN_B20 s14.5-14.7). Args: <run name> <variant> <offpath 0|1>.
# When the step-112 checkpoint lands on the M5:
#  a) dev40 greedy of the step-112 adapter on the Studio (sushi zig-out-b20) vs the existing Studio base greedy
#     (base-dev40-g-studio): EVALONLY-r1-B20-s112-dev40-g-studio, scored by dist -> B20_DEV40_S112_QUEUED
#  b) read-time ablations on the Studio: full adapter, zero LoRA on L21-35, zero comp_wkv (KV variant only), each read
#     with the off-path reader against the Studio's own step-0 read -> runs/b20/<run>-ablate112/*
#  c) the step-112 verdict: waits for the judged read AND DDIFF_DONE (A/B/C calibration first) -> B20_VERDICT_112
# Never kills, never deletes; each GPU job takes the Studio gpu-lock (FIFO with the producer and other chains).
set -euo pipefail
N="${1:?run}"; VAR="${2:?variant}"; OFFP="${3:?offpath}"
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
TRF="$HOME/experiments/mlx-stq-trainer-b20full"; PYR="$HOME/experiments/mlx-stq-trainer/.venv/bin/python"
PYV="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python"
M5=m5-max-host-MacBook.local; S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
H=~/kforge-mlxtrainer; MV=/Volumes/Mover/model-work/kforge-prefix-b20
RC="$HOME/experiments/mlx-stq-trainer-cache/b20reader"
AD="$K/runs/b20/adapters"; CL="$K/runs/b20-chain"; LOG="$CL/at112.log"
GS="$HOME/experiments/sushi-dsv41-lora-up2/scripts/dsv41-lora"
PACKS="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
log "start pid $$ run $N variant $VAR offpath $OFFP"
C="$H/runs/$N/ckpt/step-000112"
while ! $S "test -s $C/adapter/adapter.safetensors"; do [ -e "$MK/B20_STOP" ] && { log "B20_STOP; exiting"; exit 0; }; sleep 600; done
mkdir -p "$AD"; rsync -a "$M5:$C/adapter/" "$AD/main-s112/" >> "$LOG" 2>&1
log "step-112 adapter copied"
# ---- a) dev40 greedy on the Studio (same args/seeds as base-dev40-g-studio), sushi b20 binary
RUN=EVALONLY-r1-B20-s112-dev40-g-studio
( cd "$K"
  # v2 (2026-11-05 20:00): wait for the Studio GPU (gen_only.sh refuses rc 3 while another sushi runs) and fall back
  # on the expert-cache budget if the desktop holds memory (residency/speed only, not the weights or sampling)
  busy() { [ "$(/bin/bash "$HOME/experiments/sushi/scripts/gpu-lock.sh" status 2>/dev/null | head -1)" != free ] || pgrep -f "zig-out[^ ]*/bin/sushi |sushi_eval\.sh" > /dev/null; }
  while busy; do sleep 60; done
  for bud in 92 86 82 78; do
    rc=0
    SUSHI_BIN="$HOME/experiments/sushi-dsv41-lora-up2/zig-out-b20/bin/sushi" PY=/opt/homebrew/anaconda3/bin/python3 \
      KILL_OTHER_GPU_USERS=0 DSV41_BUDGET_GB=$bud /bin/bash "$GS/gen_only.sh" "$PACKS" "$RUN" r1b20g --lora "$AD/main-s112" >> "$CL/evalgen-$RUN.out" 2>&1 || rc=$?
    log "s112 dev40 budget $bud: gen rc $rc"
    [ "$rc" = 0 ] && break
    tail -40 "$CL/evalgen-$RUN.out" | grep -q InsufficientMemory || break
    sleep 30
  done
  touch "runs/$RUN/EVAL-MEASUREMENT-ONLY"
  if [ "$rc" = 0 ]; then python3 -m dist.producers add-run "$RUN" "runs/$RUN" --priority 90 --final >> "$LOG" 2>&1 || true; fi
  echo "$(date '+%F %T') dev40 greedy s112 gen rc $rc (scoring queued if 0); compare to EVALONLY-r1-base-dev40-g-studio" > "$MK/B20_DEV40_S112_QUEUED"
  [ "$rc" = 0 ] || exit 0
  # s14.15: wait for scoring, apply the FROZEN autofix (sha-checked by the apply script), score the fixed answers,
  # compare with base and base+autofix; UNVERIFIED-SERVING unless a B20_LAYERGATE PASS exists for main-s112
  scored() { local n s; n=$(ls -d "runs/$1"/*__*/result.json 2>/dev/null | wc -l | tr -d ' '); s=$(ls -d "runs/$1"/*__*/score.json 2>/dev/null | wc -l | tr -d ' '); [ "$n" -gt 0 ] && [ "$s" -ge "$n" ]; }
  for _ in $(seq 1 288); do scored "$RUN" && break; sleep 600; done
  python3 runs/autofix/b20_autofix_apply.py "$RUN" >> "$LOG" 2>&1 || { echo "$(date '+%F %T') autofix apply failed" > "$MK/B20_DEV40_S112"; exit 0; }
  if [ -s "runs/autofix/dev40-b20/$RUN.items.jsonl" ] && [ ! -d "runs/AUTOFIX-r1-${RUN#EVALONLY-r1-}" ]; then
    python3 runs/autofix/make_af_run.py "runs/AUTOFIX-r1-${RUN#EVALONLY-r1-}" "runs/autofix/dev40-b20/$RUN.items.jsonl" >> "$LOG" 2>&1 || true
    touch "runs/AUTOFIX-r1-${RUN#EVALONLY-r1-}/EVAL-MEASUREMENT-ONLY"
    python3 -m dist.producers add-run "AUTOFIX-r1-${RUN#EVALONLY-r1-}" "runs/AUTOFIX-r1-${RUN#EVALONLY-r1-}" --priority 90 --final >> "$LOG" 2>&1 || true
    for _ in $(seq 1 288); do
      n=$(ls -d runs/AUTOFIX-r1-${RUN#EVALONLY-r1-}/*__*/response.txt 2>/dev/null | wc -l | tr -d ' ')
      s=$(ls -d runs/AUTOFIX-r1-${RUN#EVALONLY-r1-}/*__*/score.json 2>/dev/null | wc -l | tr -d ' ')
      [ "$s" -ge "$n" ] && break; sleep 600; done
  fi
  echo "$(date '+%F %T') $(python3 "$B/b20_dev40_compare.py" "${RUN#EVALONLY-r1-}" main-s112 2>> "$LOG" | tail -1)" > "$MK/B20_DEV40_S112"
) &
DEVPID=$!
# v2: the judged verdict first, in the background (it only needs the M5's inline step-112 read + DDIFF_DONE)
(
# ---- c) the judged verdict, after the A/B/C calibration (DDIFF_DONE)
J="$K/runs/b20/$N/heldout-step-000112.json"
for _ in $(seq 1 288); do [ -s "$J" ] && break; rsync -a "$M5:$H/runs/$N/heldout-step-000112.json" "$K/runs/b20/$N/" >/dev/null 2>&1 || true; [ -s "$J" ] && break; sleep 600; done
while [ ! -e "$K/runs/r1-verdict/DDIFF_DONE" ]; do log "step-112 verdict waits on DDIFF_DONE (A/B/C calibration first, s14.5)"; sleep 1800; done
"$PYV" "$B/verdict112.py" "$J" "$K/runs/r1-verdict/ddiff.json" > "$CL/verdict112.out" 2>&1 || true
mark B20_VERDICT_112 "$(tail -1 "$CL/verdict112.out" | cut -c1-900)"
) &
VERPID=$!
# ---- b) ablations (Studio reads; the Studio's own step-0 read is the reference for the drop)
SRC="$K/runs/b20/$N-src"; mkdir -p "$SRC/ckpt"
rsync -a "$M5:$H/runs/$N/run.json" "$SRC/" >> "$LOG" 2>&1
for st in 0 112; do rsync -a "$M5:$H/runs/$N/ckpt/step-$(printf %06d $st)" "$SRC/ckpt/" >> "$LOG" 2>&1 || true; done
COMMON=(--pack "$HOME/experiments/mlx-stq-trainer-cache/prefix-work/view" --entries "$RC/entries"
        --heldout-data "$K/data/rft3-sft/round0.rows.jsonl" --heldout-groups "$K/data/rft3-sft/round0b-offline-heldout-groups.txt"
        --s-ho "$K/data/round1/S_ho.json" --data "$K/data/round1/b20/b20.rows.jsonl" --ddiff-probe "$K/tools/round1/ddiff_probe.py"
        --read-batch 2 --ref-dir "$RC/ref-main" --train-bindings "$RC/train_bindings_b20.json")
STUDIO0="$K/runs/b20/$N"; [ "$OFFP" = 1 ] || STUDIO0="$K/runs/b20/$N-studio"
mkdir -p "$STUDIO0"
read_one() {  # read_one <run-dir> <step> <out>
  (cd "$TRF" && tools/with_gpu_lock.sh "b20-abl-$(basename "$3")" -- "$PYR" tools/b20_offpath_read.py --run-dir "$1" --step "$2" "${COMMON[@]}" --out "$3") >> "$CL/ablate112.out" 2>&1
}
for _ in $(seq 1 144); do [ -s "$RC/entries_wanted.txt" ] && break; sleep 600; done
if [ ! -s "$STUDIO0/heldout-step-000000.json" ]; then
  if [ "$OFFP" = 1 ]; then for _ in $(seq 1 144); do [ -s "$STUDIO0/heldout-step-000000.json" ] && break; sleep 600; done
  else read_one "$SRC" 0 "$STUDIO0" || log "Studio step-0 read failed"; fi
fi
[ -s "$STUDIO0/heldout-step-000112.json" ] || { [ "$OFFP" = 1 ] && for _ in $(seq 1 144); do [ -s "$STUDIO0/heldout-step-000112.json" ] && break; sleep 600; done; } || true
[ -s "$STUDIO0/heldout-step-000112.json" ] || read_one "$SRC" 112 "$STUDIO0" || log "Studio step-112 read failed"
MODES="zero21_35"; [ "$VAR" = B20-39-KV ] && MODES="zero21_35 nocomp"
for m in $MODES; do
  A="$K/runs/b20/$N-ablate112-$m"; mkdir -p "$A/src/ckpt"
  [ -e "$AD/main-s112-$m/adapter_config.json" ] || PYTHONPATH="$TRF/src" "$PYR" "$TRF/tools/b20_adapter_variants.py" --adapter "$AD/main-s112" --mode "$m" --out "$AD/main-s112-$m" >> "$LOG" 2>&1
  cp "$SRC/run.json" "$A/src/"; mkdir -p "$A/src/ckpt/step-000112"; cp -R "$SRC/ckpt/step-000112/." "$A/src/ckpt/step-000112/"
  mkdir -p "$A/src/ckpt/step-000112/adapter"; cp "$AD/main-s112-$m/adapter.safetensors" "$AD/main-s112-$m/adapter_config.json" "$A/src/ckpt/step-000112/adapter/"
  [ -s "$A/heldout-step-000000.json" ] || cp "$STUDIO0/heldout-step-000000.json" "$A/" 2>/dev/null || true
  [ -s "$A/heldout-step-000112.json" ] || read_one "$A/src" 112 "$A" || log "ablation $m read failed"
done
"$PYV" "$B/heldout_summary.py" "$STUDIO0" > "$K/runs/b20/$N-ablate112-summary.txt" 2>&1 || true
for m in $MODES; do echo "== $m" >> "$K/runs/b20/$N-ablate112-summary.txt"; "$PYV" "$B/heldout_summary.py" "$K/runs/b20/$N-ablate112-$m" >> "$K/runs/b20/$N-ablate112-summary.txt" 2>&1 || true; done
mark B20_ABLATE_112 "Studio reads at 112: full + $MODES (runs/b20/$N-ablate112-summary.txt); reported, not gated"
wait "$VERPID" || true
wait "$DEVPID" || true
