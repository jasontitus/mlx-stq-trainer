#!/bin/bash
# 2026-11-05 ~20:00: resume b20-main after its power stop at step 80 (battery 14% < 15%; B20_STOP 18:52). Same run dir
# (checkpoints keep their paths for the at112 chain), fresh log b20-main-r<step>.log, trainer --resume from the
# checkpoint (adapter + Adam state; data cursor replayed; references reused from the run's ref/; no step-0 read).
# The resume path was validated first (b20-resume-val: resume at 56, one step, vs the logged step 57).
# Then the tail of b20_full_v4.sh: rsync run dir, B20_TRAIN_DONE, B20_HELDOUT. Never kills, never deletes. bash 3.2.
#   b20_resume_main.sh <resume step>
set -euo pipefail
RS="${1:?resume step}"; RS6="$(printf '%06d' "$RS")"
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; CL="$K/runs/b20-chain"; LOG="$CL/full_v4.log"
TRF="$HOME/experiments/mlx-stq-trainer-b20full"; PYV="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python"
M5=m5-max-host-MacBook.local; H=~/kforge-mlxtrainer; N=b20-main; NR="b20-main-r$RS"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
VAR=B20-39-KV
ARGS="$(cat "$B/b20_args.txt")"
CMD="cd $H/tree-b20full && export MLX_METAL_GPU_ARCH=applegpu_g16s && /bin/bash $H/adoption/r0_launch.sh $H/runs/$NR.log -- tools/with_gpu_lock.sh $NR -- $H/.venv/bin/python tools/b20_r0_train.py $ARGS --out $H/runs/$N --resume $H/runs/$N/ckpt/step-$RS6 --resume-run $H/runs/$N"
log "resume launch from step $RS ($NR): $CMD"
mark B20_TRAIN_RESUMED "from step $RS (power stop 18:51, battery 14%); log $H/runs/$NR.log; same run dir and checkpoint paths"
rc=0; LAUNCH_LOGDIR="$CL" /bin/bash "$TRF/tools/launch_guarded.sh" "$NR" "$H/runs/b20-guard-ref.json" "$CMD" >> "$CL/guarded-main-r$RS.out" 2>&1 || rc=$?
mkdir -p "$K/runs/b20"; rsync -a --exclude ckpt --exclude ref "$M5:$H/runs/$N/" "$K/runs/b20/$N/" >> "$LOG" 2>&1 || true
[ "$rc" = 0 ] || { mark B20_STOP "resumed main ($NR) exit $rc (see $H/runs/$NR.log on the M5)"; exit 1; }
mark B20_TRAIN_DONE "variant $VAR, flags '--comp-wkv', 224 steps (resumed at $RS after a power stop); ckpts on the M5 under $H/runs/$N/ckpt"
"$PYV" "$B/heldout_summary.py" "$K/runs/b20/$N" > "$K/runs/b20/$N/heldout-summary.txt" 2>&1 || true
mark B20_HELDOUT "variant $VAR: $(tr '\n' ';' < "$K/runs/b20/$N/heldout-summary.txt" | cut -c1-900)"
