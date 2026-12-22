#!/bin/bash
# B20 off-path reader (Studio, DETACHED; PLAN_B20 section 13 item 3): for the full run <name> on the M5, every 10 min:
# for each ckpt with a READ_REQUEST and no local heldout-step-N.json: copy run.json + that ckpt, top up the reader
# cache (held-out rows + the full-run train-subset rows, copied from the Mover; waits while any is not produced yet),
# run tools/b20_offpath_read.py under the Studio gpu-lock -> kforge/runs/b20/<name>/heldout-step-N.json.
# After step 224: summary + B20_HELDOUT. Read failure -> B20_READ_FAIL.<step> (the trainer keeps training).
set -euo pipefail
N="${1:?run name}"
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
TRF="$HOME/experiments/mlx-stq-trainer-b20full"; PYR="$HOME/experiments/mlx-stq-trainer/.venv/bin/python"
M5=m5-max-host-MacBook.local; S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
MV=/Volumes/Mover/model-work/kforge-prefix-b20; H=~/kforge-mlxtrainer
RC="$HOME/experiments/mlx-stq-trainer-cache/b20reader"; mkdir -p "$RC/entries"
SRC="$K/runs/b20/$N-src"; OUT="$K/runs/b20/$N"; mkdir -p "$SRC/ckpt" "$OUT"
LOG="$K/runs/b20-chain/reader_daemon.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
log "start pid $$ run $N"
topup() {  # 0 = every wanted entry is in the reader cache
  local miss=0 p d
  $S "cd $MV && for d in \$(cat); do if [ -d out_m5/\$d ]; then echo out_m5/\$d; elif [ -d out_studio/\$d ]; then echo out_studio/\$d; else echo MISSING/\$d; fi; done" < "$RC/entries_wanted.txt" > "$RC/entries_src.txt" || return 1
  while IFS= read -r p; do
    d="${p#*/}"
    [ -e "$RC/entries/$d/entry.json" ] && continue
    case "$p" in MISSING/*) miss=$((miss + 1)); continue ;; esac
    rsync -a "$M5:$MV/$p/" "$RC/entries/$d.part/" >> "$LOG" 2>&1 || return 1
    mv "$RC/entries/$d.part" "$RC/entries/$d"
  done < "$RC/entries_src.txt"
  rsync -a "$M5:$MV/train_bindings_b20.json" "$RC/train_bindings_b20.json" >> "$LOG" 2>&1 || return 1
  [ "$miss" = 0 ] || { log "reader cache: $miss wanted entries not produced yet; waiting"; return 1; }
  return 0
}
for st in 0 56 112 168 224; do
  f="$(printf 'heldout-step-%06d.json' "$st")"; c="$(printf 'step-%06d' "$st")"
  while [ ! -s "$OUT/$f" ]; do
    [ -e "$MK/B20_STOP" ] && { log "B20_STOP; exiting"; exit 0; }
    if ! $S "test -s $H/runs/$N/ckpt/$c/READ_REQUEST"; then sleep 600; continue; fi
    topup || { sleep 600; continue; }
    rsync -a "$M5:$H/runs/$N/run.json" "$SRC/" >> "$LOG" 2>&1 || { sleep 600; continue; }
    rsync -a "$M5:$H/runs/$N/ckpt/$c" "$SRC/ckpt/" >> "$LOG" 2>&1 || { sleep 600; continue; }
    rc=0
    (cd "$TRF" && tools/with_gpu_lock.sh "b20-read-$st" -- "$PYR" tools/b20_offpath_read.py --run-dir "$SRC" --step "$st" \
        --pack "$HOME/experiments/mlx-stq-trainer-cache/prefix-work/view" --entries "$RC/entries" \
        --heldout-data "$K/data/rft3-sft/round0.rows.jsonl" --heldout-groups "$K/data/rft3-sft/round0b-offline-heldout-groups.txt" \
        --s-ho "$K/data/round1/S_ho.json" --data "$K/data/round1/b20/b20.rows.jsonl" --ddiff-probe "$K/tools/round1/ddiff_probe.py" \
        --read-batch 2 --ref-dir "$RC/ref-main" --train-bindings "$RC/train_bindings_b20.json" --out "$OUT") >> "$K/runs/b20-chain/reader_$st.out" 2>&1 || rc=$?
    if [ "$rc" != 0 ]; then mark "B20_READ_FAIL.$st" "off-path read rc $rc (see runs/b20-chain/reader_$st.out)"; exit 1; fi
    log "read step $st done"
  done
done
"$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python" "$B/heldout_summary.py" "$OUT" > "$OUT/heldout-summary.txt" 2>&1 || true
: <<'PYX'
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + "/heldout-step-*.json")):
    r = json.load(open(f)); tr, ho, dd = r["train"], r["heldout"], r["ddiff"]
    print(f.split("/")[-1], f"D_diff {dd['D_diff']:+.4f} p {dd['p_one_sided']:.3f} f+ {dd['f_plus_diff']:.3f} | D {ho['D']:+.4f} p {ho['p_signflip']:.3f} | "
          f"train D_diff {tr['train_D_diff']:+.4f} D {tr['train_D']:+.4f} zone {tr.get('dose_zone')} nll_drop {tr.get('masked_nll_drop')} | "
          f"dP_prose {r['style']['dP_prose']:+.4f} dP_code {r['style']['dP_code']:+.4f}")
PYX
mark B20_HELDOUT "variant B20-39-KV (off-path Studio reads): $(tr '\n' ';' < "$OUT/heldout-summary.txt" | cut -c1-900)"
