#!/bin/bash
# Rolling verified-copy-then-delete of the Studio's B20 entries (Jason approved via the coordinator 2026-11-04 ~18:05,
# "Round-1 + rolling B20"; scope: prefix-work/b20/out_studio ENTRY DIRS only). DETACHED, bash 3.2. Every 10 min:
#  1. rsync out_studio -> M5 Mover kforge-prefix-b20/out_studio (--delay-updates; staging dirs, logs, lock excluded)
#  2. plan (b20_rolling_plan.py): candidates = complete entry dirs older than 15 min that are NOT in the KEEP set
#     (train-subset rows of the pilot and the full run = what the off-path reader and the dose reads need, plus any
#     entry named in keep_extra.txt); KEEP printed positively each round
#  3. check 1: local state.safetensors sha256 == its receipt == the Mover copy's sha256, and entry.json byte-identical
#     on the Mover; check 2: no live consumer (lsof on each candidate dir; no process whose args name it)
#  4. any mismatch / missing Mover copy / consumer hit -> the WHOLE batch is skipped (nothing deleted), logged
#  5. else for each: name -> out_studio/.moved_elsewhere (producer skips it), tokens_hex -> moved_hex.txt (done-watch
#     counts it), then rm -r of that ENTRY DIR only; one log line per delete with shas and bytes.
# Exits when B20_CACHE_DONE exists and a round finds no candidate, or on B20_STOP. Never deletes a parent dir.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
PY="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python"
M5=m5-max-host-MacBook.local; S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
MV=/Volumes/Mover/model-work/kforge-prefix-b20
LOG="$B/rolling.log"; DLOG="$K/runs/b20-chain/DELETE_LOG_b20_out_studio_rolling.txt"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "start pid $$"
[ -e "$DLOG" ] || echo "# rolling verified-copy-then-delete of prefix-work/b20/out_studio entry dirs; columns: time, entry dir, state sha256, entry.json sha256, bytes" > "$DLOG"
while :; do
  if [ -e "$MK/B20_STOP" ]; then log "B20_STOP present; exiting without deleting"; exit 0; fi
  rc=0
  rsync -a --delay-updates --exclude '.pending-*' --exclude '*.log' --exclude '.lock' --exclude '.moved_elsewhere' \
        out_studio/ "$M5:$MV/out_studio/" >> "$LOG" 2>&1 || rc=$?
  if [ "$rc" != 0 ]; then log "rsync rc $rc; no deletes this round"; sleep 600; continue; fi
  rc=0
  "$PY" b20_rolling_plan.py out_studio keep_trainsubset_entries.txt keep_extra.txt > rolling_plan.txt 2>> "$LOG" || rc=$?
  if [ "$rc" != 0 ]; then log "plan rc $rc; no deletes this round"; sleep 600; continue; fi
  grep '^KEEP' rolling_plan.txt >> "$LOG" || true
  n="$(grep -c '^CAND ' rolling_plan.txt || true)"
  case "$n" in ''|*[!0-9]*) log "bad candidate count '$n'; no deletes"; sleep 600; continue ;; esac
  if [ "$n" = 0 ]; then
    if [ -e "$MK/B20_CACHE_DONE" ]; then log "cache done and nothing left to delete; exiting"; exit 0; fi
    sleep 600; continue
  fi
  # check 2a: live consumers (lsof on each candidate dir; process args naming it)
  hit=""
  while IFS= read -r line; do
    d="$(echo "$line" | awk '{print $2}')"
    if lsof +D "out_studio/$d" 2>/dev/null | grep -q .; then hit="$hit lsof:$d"; fi
    if pgrep -f "$d" >/dev/null 2>&1; then hit="$hit proc:$d"; fi
  done < <(grep '^CAND ' rolling_plan.txt)
  if [ -n "$hit" ]; then log "ABORT batch ($n candidates): live consumer$hit"; sleep 600; continue; fi
  # check 1b: the Mover copies (state sha + entry.json sha), computed on the M5
  grep '^CAND ' rolling_plan.txt | awk '{print $2}' > rolling_cands.txt
  rsync -a rolling_cands.txt "$M5:/tmp/b20_rolling_cands.txt" >> "$LOG" 2>&1
  rc=0
  $S "cd $MV/out_studio && while IFS= read -r d; do if [ -f \"\$d/state.safetensors\" ] && [ -f \"\$d/entry.json\" ]; then printf '%s %s %s\n' \"\$d\" \"\$(shasum -a 256 \"\$d/state.safetensors\" | cut -c1-64)\" \"\$(shasum -a 256 \"\$d/entry.json\" | cut -c1-64)\"; else printf '%s MISSING MISSING\n' \"\$d\"; fi; done < /tmp/b20_rolling_cands.txt" > rolling_mover_sha.txt || rc=$?
  if [ "$rc" != 0 ]; then log "ABORT batch: Mover sha pass rc $rc"; sleep 600; continue; fi
  bad="$(awk 'NR==FNR { m[$1] = $2 " " $3; next } /^CAND / { if (!($2 in m) || m[$2] != $3 " " $4) print $2 }' rolling_mover_sha.txt rolling_plan.txt)"
  if [ -n "$bad" ]; then log "ABORT batch ($n candidates): Mover copy missing or different for: $(echo $bad | tr '\n' ' ')"; sleep 600; continue; fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    log "DRY RUN: $n candidates passed both checks; Mover shas: $(wc -l < rolling_mover_sha.txt | tr -d ' ') rows; nothing deleted"
    grep '^CAND ' rolling_plan.txt | awk '{print "DRY CAND", $2, $3, $6}' | head -5 >> "$LOG"; exit 0
  fi
  # delete: register as moved first (producer skip + done-watch), then remove the entry dir
  freed=0
  while IFS= read -r line; do
    d="$(echo "$line" | awk '{print $2}')"; ss="$(echo "$line" | awk '{print $3}')"; es="$(echo "$line" | awk '{print $4}')"
    hx="$(echo "$line" | awk '{print $5}')"; by="$(echo "$line" | awk '{print $6}')"
    case "$d" in *[!0-9a-f]* | '') log "refusing odd dir name '$d'"; continue ;; esac
    [ "${#d}" = 64 ] || { log "refusing dir name of length ${#d}"; continue; }
    [ -d "out_studio/$d" ] || { log "gone already: $d"; continue; }
    echo "$d" >> out_studio/.moved_elsewhere
    echo "$hx" >> moved_hex.txt
    rm -r "out_studio/$d"
    echo "$(date '+%F %T') $d $ss $es $by" >> "$DLOG"
    freed=$((freed + by))
  done < <(grep '^CAND ' rolling_plan.txt)
  log "deleted $n entry dirs ($(awk -v b="$freed" 'BEGIN { printf "%.1f", b / 1e9 }') GB); free $(df -g "$HOME" | awk 'NR==2{print $4}') GB"
  sleep 600
done
