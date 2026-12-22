#!/bin/bash
# B20 cache ETA / marker watcher (Studio, DETACHED; coordinator 2026-11-04 11:30). Every 5 min: rows/h per host from
# the producers' group lines, rows left from b20_prefix.sh's done_*.txt; writes runs/r1-markers/B20_CACHE_ETA (first
# after the first full group on each host, then refreshed), B20_PILOT_SUBSET_DONE when B20_CACHE_PILOT exists, and
# the final B20_CACHE_DONE line (row count, hosts, sha) when b20_prefix.sh has written its own. Never deletes.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
S="ssh -o BatchMode=yes -o ConnectTimeout=15 m5-max-host-MacBook.local"
MV=/Volumes/Mover/model-work/kforge-prefix-b20
LOG="$B/eta_watch.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
rate() {  # rate <log file text> -> "rows/h groups" from 'group N: R rows / T tokens in Ds' lines (full groups only)
  awk '/rows \/ .* tokens in [0-9]+s/ { for (i = 1; i <= NF; i++) { if ($i == "rows") r = $(i-1); if ($i ~ /^[0-9]+s$/) { s = $i; sub(/s$/, "", s) } } if (r + 0 >= 12) { R += r; T += s; G++ } } END { if (T > 0) printf "%.1f %d", 3600 * R / T, G; else print "0 0" }'
}
log "start pid $$"
pilot_marked=0; done_marked=0; eta_written=0; last_eta=0
while :; do
  if [ -e "$MK/B20_CACHE_PILOT" ] && [ "$pilot_marked" = 0 ]; then
    echo "$(date '+%F %T') pilot subset (256 rows: 128 held-out + 32 repair + 32 onpolicy pairs) cached on Mover: $(cat "$MK/B20_CACHE_PILOT")" > "$MK/B20_PILOT_SUBSET_DONE"
    log "MARK B20_PILOT_SUBSET_DONE"; pilot_marked=1
  fi
  if [ -e "$MK/B20_CACHE_DONE" ] && [ "$done_marked" = 0 ]; then
    n_s="$(find out_studio -name entry.json | wc -l | tr -d ' ')"
    n_m="$($S "find $MV/out_m5 -name entry.json | wc -l | tr -d ' '" 2>/dev/null || echo '?')"
    esha="$( { cat out_studio/*/entry.json; $S "cat $MV/out_m5/*/entry.json" 2>/dev/null; } | python3 -c 'import sys,re,hashlib; s=sorted(re.findall(r"\"sha256\":\s*\"([0-9a-f]{64})\"", sys.stdin.read())); print(hashlib.sha256("\n".join(s).encode()).hexdigest()[:16], len(s))' 2>/dev/null || echo '? ?')"
    echo "$(date '+%F %T') B20 cache complete: $(wc -l < keys_all.txt | tr -d ' ') rows (studio $n_s on $B/out_studio + rsynced to $MV/out_studio; m5 $n_m on $MV/out_m5); rows_b20.npz sha256 0ba1686526677b8c2752262ce50b3379aff9e1d1663df795ad0de63583d318ca; entry-sha digest $esha; producer dsv41-cpu boundary 20 (classes apple-m1-ultra, apple-m5-max; EQ gate: $(cat "$MK/B20_PRODUCER_EQ" 2>/dev/null | cut -c1-60))" > "$MK/B20_CACHE_DONE"
    log "MARK B20_CACHE_DONE (rewritten with counts)"; done_marked=1; exit 0
  fi
  rs="$({ cat out_studio/produce-b20-studio.log 2>/dev/null || true; } | rate)"
  rm="$({ $S "cat $MV/out_m5/produce-b20-m5.log 2>/dev/null" 2>/dev/null || true; } | rate)"
  gs="${rs#* }"; gm="${rm#* }"; vs="${rs%% *}"; vm="${rm%% *}"
  if [ -s done_all.txt ] && [ -s keys_all.txt ]; then
    left="$({ comm -13 <(sort -u done_all.txt) <(sort -u keys_all.txt) || true; } | wc -l | tr -d ' ')"
    lp="$({ comm -13 <(sort -u done_all.txt) <(sort -u keys_pilot.txt) || true; } | wc -l | tr -d ' ')"
  else
    left="?"; lp="?"
  fi
  now=$(date +%s)
  if [ "${gs:-0}" -ge 1 ] && [ "${gm:-0}" -ge 1 ] && { [ "$eta_written" = 0 ] || [ $((now - last_eta)) -ge 3600 ]; }; then
    tot="$(awk -v a="$vs" -v b="$vm" 'BEGIN { printf "%.1f", a + b }')"
    eta="$(awk -v l="$left" -v r="$tot" 'BEGIN { if (r > 0) printf "%.1f h", l / r; else print "?" }')"
    echo "$(date '+%F %T') boundary-20 producer: studio ${vs} rows/h (${gs} full groups), m5 ${vm} rows/h (${gm} groups), combined ${tot} rows/h; rows left ${left} (pilot subset left ${lp}); ETA ~${eta}" > "$MK/B20_CACHE_ETA"
    log "MARK B20_CACHE_ETA studio $vs m5 $vm left $left"; eta_written=1; last_eta=$now
  fi
  sleep 300
done
