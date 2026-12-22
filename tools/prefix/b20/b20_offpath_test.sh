#!/bin/bash
# Section-13 item-3 test (DETACHED, Studio): the Studio off-path reader on the PILOT's checkpoints vs the M5's inline
# reads. 1) copy the reader's entries (128 held-out + the pilot and full-run train-subset rows) from the M5 Mover to a
# reader-only cache (no race with the rolling delete); 2) when the pilot run dir has init.safetensors: Studio read at
# step 0 (gpu-lock); 3) when ckpt step-16 exists: Studio read at step 16 (gpu-lock); 4) when the M5's inline
# heldout-step-000016.json is in kforge/runs/b20/b20-pilot: compare (pre-registered tolerance) -> B20_OFFPATH_TEST.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
TRF="$HOME/experiments/mlx-stq-trainer-b20full"; PYR="$HOME/experiments/mlx-stq-trainer/.venv/bin/python"
PYV="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python"
M5=m5-max-host-MacBook.local; S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
MV=/Volumes/Mover/model-work/kforge-prefix-b20; H=~/kforge-mlxtrainer
RC="$HOME/experiments/mlx-stq-trainer-cache/b20reader"; mkdir -p "$RC/entries"
SRC="$K/runs/b20/b20-pilot-src"; OUT="$K/runs/b20/b20-pilot-studio-reads"; mkdir -p "$SRC" "$OUT"
LOG="$K/runs/b20-chain/offpath_test.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
fail() { mark B20_OFFPATH_TEST "FAIL $*"; exit 1; }
log "start pid $$"
# ---- 1. reader cache: held-out rows (h*) + train-subset rows (keep list), copied from the Mover (out_m5 / out_studio)
"$PYV" - > "$RC/entries_wanted.txt" <<'PYX'
import sys, os, numpy as np
sys.path.insert(0, os.path.expanduser('~/experiments/mlx-stq-trainer-cache/prefix-work/merged'))
from exl3_mlx.prefix.writer import entry_name
z = np.load('rows_b20.npz')
names = {entry_name(z[k]) for k in z.files if k.startswith('row_h')}
names |= set(open('keep_trainsubset_entries.txt').read().split())
print("\n".join(sorted(names)))
PYX
$S "cd $MV && for d in \$(cat); do if [ -d out_m5/\$d ]; then echo out_m5/\$d; elif [ -d out_studio/\$d ]; then echo out_studio/\$d; else echo MISSING/\$d; fi; done" < "$RC/entries_wanted.txt" > "$RC/entries_src.txt"
miss="$(grep -c '^MISSING/' "$RC/entries_src.txt" || true)"
[ "$miss" = 0 ] || log "note: $miss wanted entries not on the Mover yet (full-run subset rows not produced yet; the pilot test does not need them)"
grep -v '^MISSING/' "$RC/entries_src.txt" > "$RC/entries_src_ok.txt"
while IFS= read -r p; do
  d="${p#*/}"; [ -e "$RC/entries/$d/entry.json" ] && continue
  rsync -a "$M5:$MV/$p/" "$RC/entries/$d.part/" >> "$LOG" 2>&1 || fail "rsync $p"
  mv "$RC/entries/$d.part" "$RC/entries/$d"
done < "$RC/entries_src_ok.txt"
rsync -a "$M5:$MV/train_bindings_b20.json" "$RC/train_bindings_b20.json" >> "$LOG" 2>&1 || fail "bindings copy"
log "reader cache: $(ls "$RC/entries" | grep -c '^[0-9a-f]\{64\}$') entries; free $(df -g "$HOME" | awk 'NR==2{print $4}') GB"
COMMON=(--pack "$HOME/experiments/mlx-stq-trainer-cache/prefix-work/view" --entries "$RC/entries"
        --heldout-data "$K/data/rft3-sft/round0.rows.jsonl" --heldout-groups "$K/data/rft3-sft/round0b-offline-heldout-groups.txt"
        --s-ho "$K/data/round1/S_ho.json" --data "$K/data/round1/b20/b20-pilot.rows.jsonl" --ddiff-probe "$K/tools/round1/ddiff_probe.py"
        --read-batch 2 --ref-dir "$RC/ref" --train-bindings "$RC/train_bindings_b20.json" --out "$OUT")
# ---- 2. step 0 (pilot init)
while ! $S "test -s $H/runs/b20-pilot/init.safetensors && test -s $H/runs/b20-pilot/run.json"; do
  [ -e "$MK/B20_STOP" ] && fail "B20_STOP before the pilot started"; sleep 300; done
rsync -a --exclude ckpt --exclude ref --exclude 'heldout-step-*' "$M5:$H/runs/b20-pilot/" "$SRC/" >> "$LOG" 2>&1 || fail "pilot run dir copy"
if [ ! -s "$OUT/heldout-step-000000.json" ]; then
  rc=0; (cd "$TRF" && tools/with_gpu_lock.sh b20-offpath-s0 -- "$PYR" tools/b20_offpath_read.py --run-dir "$SRC" --step 0 "${COMMON[@]}") >> "$K/runs/b20-chain/offpath_s0.out" 2>&1 || rc=$?
  [ "$rc" = 0 ] || fail "studio step-0 read rc $rc (see offpath_s0.out)"
fi
log "studio step-0 read done"
# ---- 3. step 16
while ! $S "test -s $H/runs/b20-pilot/ckpt/step-000016/adapter/adapter.safetensors"; do
  [ -e "$MK/B20_STOP" ] && fail "B20_STOP before pilot step 16"; sleep 300; done
mkdir -p "$SRC/ckpt"; rsync -a "$M5:$H/runs/b20-pilot/ckpt/step-000016" "$SRC/ckpt/" >> "$LOG" 2>&1 || fail "ckpt 16 copy"
if [ ! -s "$OUT/heldout-step-000016.json" ]; then
  rc=0; (cd "$TRF" && tools/with_gpu_lock.sh b20-offpath-s16 -- "$PYR" tools/b20_offpath_read.py --run-dir "$SRC" --step 16 "${COMMON[@]}") >> "$K/runs/b20-chain/offpath_s16.out" 2>&1 || rc=$?
  [ "$rc" = 0 ] || fail "studio step-16 read rc $rc (see offpath_s16.out)"
fi
log "studio step-16 read done"
# ---- 4. compare with the M5's inline read (copied by b20_train.sh after the pilot)
while [ ! -s "$K/runs/b20/b20-pilot/heldout-step-000016.json" ]; do
  [ -e "$MK/B20_STOP" ] && fail "B20_STOP before the M5 pilot read"; sleep 300; done
rc=0
"$PYR" "$TRF/tools/b20_compare_reads.py" "$K/runs/b20/b20-pilot/heldout-step-000016.json" "$OUT/heldout-step-000016.json" \
  --out "$K/runs/b20-chain/offpath_compare_s16.json" > "$K/runs/b20-chain/offpath_compare_s16.out" 2>&1 || rc=$?
if [ "$rc" = 0 ]; then mark B20_OFFPATH_TEST "PASS $(tail -1 "$K/runs/b20-chain/offpath_compare_s16.out" | cut -c1-300)"
else mark B20_OFFPATH_TEST "FAIL $(tail -1 "$K/runs/b20-chain/offpath_compare_s16.out" | cut -c1-300)"; fi
