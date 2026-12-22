#!/bin/bash
# Waits for the M5 queue to reach hold pxh1, runs the Engram container proof on the M5 Max, ALWAYS releases the hold.
set -uo pipefail
F="$HOME/experiments/flashb"
REL="$F/runs/prefix_engram_proof.done"
LOG="$F/runs/prefix_engram_proof.log"
M=m5-max-host-MacBook.local
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
trap 'log "exit: releasing hold"; touch "$REL"' EXIT
log "waiting for the M5 queue to reach hold pxh1"
n=0
until grep -q "hold pxh1: waiting" "$F/runs/m5_queue.log" 2>/dev/null; do sleep 60; n=$((n+1)); if [ $n -gt 600 ]; then log "gave up waiting (10 h)"; exit 0; fi; done
log "queue at hold pxh1; running the proof on the M5"
ssh -o BatchMode=yes $M 'cd ~/kforge-prefix/work && pgrep -x sushi >/dev/null && { echo "sushi running - abort"; exit 3; }; nice -n 10 /opt/homebrew/anaconda3/bin/python3 engram_container_proof.py --release /Volumes/Mover/model-work/deepseek-v41-1017.noindex/model/engram --container ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw-engram-internal --out ~/kforge-prefix/work/engram_container_proof.json' >> "$LOG" 2>&1
rc=$?
log "proof rc=$rc"
scp -q "$M:kforge-prefix/work/engram_container_proof.json" "$HOME/experiments/mlx-stq-trainer-cache/prefix-work/" 2>>"$LOG" || log "copy failed"
