#!/bin/bash
# External run guard (PLAN_C1_DOSE GU1; replaces m5_guard_generic.sh, whose pgrep pattern '[P]ython.*r0_train.py
# --round0' never matched a --capacity run, so it logged "trainer gone" at once and watched nothing).
#  - resolves the TRAINER pid: the descendant of the wrapper pid whose command line runs r0_train.py; logs
#    "guard attached pid=<pid>"; fails closed if the wrapper exits or no trainer appears within GUARD_ATTACH_S
#  - every GUARD_INTERVAL s samples (trainer RSS, swap, memory pressure, free disk, last step + its time) and logs
#    "sample n=..."; triggers: swap > GUARD_SWAP_MB | pressure == 4 | free < GUARD_FREE_GB | a completed step slower than
#    the limit (REF step_time_limit_s, or 'own' = 2x the median of this run's steps 1-8, default 431.4 s)
#  - a failed sample read, or a gap between samples > 3 x GUARD_INTERVAL (detach) -> STOP the run (fail closed)
#  - any trigger: log TRIGGER, SIGTERM the wrapper (its cleanup ends the trainer; the trainer itself if the wrapper is
#    dead or does not end it) and repeat until a check on the target finds the run gone: log "stop confirmed", exit 3.
#    Not confirmed within GUARD_STOP_S (default 1800 s, e.g. the connection stays down): log "STOP NOT DELIVERED", exit 5
#  - the trainer exiting normally: log "trainer exited samples=n", exit 0 (exit 4 if it took < 1 sample)
# The commands run through GUARD_EXEC (default: ssh to the M5); tests set GUARD_EXEC=env to run locally.
#   run_guard.sh <wrapper pid> <run dir (absolute on the target)> <ref json (absolute on the target) | ->
set -uo pipefail
WRAP="${1:?wrapper pid}"; RUNDIR="${2:?run dir}"; REF="${3:?ref json or -}"
EXEC="${GUARD_EXEC:-ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 m5-max-host-MacBook.local}"
PY="${GUARD_PY:-~/kforge-mlxtrainer/.venv/bin/python}"
IV="${GUARD_INTERVAL:-30}"; ATTACH_S="${GUARD_ATTACH_S:-300}"
SWAP_MB="${GUARD_SWAP_MB:-12288}"; FREE_GB="${GUARD_FREE_GB:-20}"; RSS_MB="${GUARD_RSS_MB:-0}"  # 0 = off
STOP_S="${GUARD_STOP_S:-1800}"; TP=""
say() { echo "$(date '+%F %T') $*"; }
# one stop attempt on the target; prints STOPPED once the trainer (the wrapper, if no trainer is known) is gone
term() {
  $EXEC /bin/bash -s <<EOF 2>/dev/null
live() { kill -0 \$1 2>/dev/null || return 1; s="\$(ps -o stat= -p \$1 2>/dev/null)"; [ "\${s#Z}" = "\$s" ]; }  # no zombie
trainer() { live $TP || return 1; case "\$(ps -o command= -p $TP 2>/dev/null)" in ''|*r0_train.py*|*loop_sft_train.py*) return 0 ;; esac; return 1; }
run() { if [ -n "$TP" ]; then trainer; else live $WRAP; fi; }
# after an outage the wrapper's pid can belong to anything: it is the wrapper only while the trainer descends from it
wrapper() {
  p="$TP"; [ -n "\$p" ] || return 0
  while [ "\${p:-0}" -gt 1 ]; do p="\$(ps -o ppid= -p \$p 2>/dev/null | tr -d ' ')"; [ "\$p" != $WRAP ] || return 0; done
  return 1
}
if run; then if wrapper; then kill -TERM $WRAP; else kill -TERM $TP; fi; fi
i=0
while run; do
  i=\$((i + 1))
  # the wrapper's cleanup takes about 5 s, then it kills: a trainer still there after 10 s has no working wrapper
  [ \$i = 10 ] && [ -n "$TP" ] && kill -KILL $TP 2>/dev/null
  [ \$i -gt 20 ] && { echo ALIVE; exit 0; }
  sleep 1
done
echo STOPPED
EOF
}
stop_run() {
  local t0 noted=0 now
  t0=$(date +%s)
  while :; do
    if [ "$(term)" = STOPPED ]; then say "stop confirmed: the run is gone"; exit 3; fi
    now=$(date +%s)
    if [ $(( now - t0 )) -ge "$STOP_S" ]; then
      say "ALERT: STOP NOT DELIVERED in ${STOP_S}s: the run (wrapper $WRAP, trainer ${TP:-?}) may still be going, UNGUARDED"
      exit 5
    fi
    if [ $(( now - noted )) -ge 60 ]; then say "ALERT: stop not confirmed yet, retrying"; noted=$now; fi
    sleep "${GUARD_STOP_RETRY_S:-10}"
  done
}
# --- attach: the trainer is a descendant of the wrapper running r0_train.py or loop_sft_train.py
resolve() {
  $EXEC /bin/bash -s <<EOF 2>/dev/null
kill -0 $WRAP 2>/dev/null || { echo WRAPGONE; exit 0; }
todo="$WRAP"; seen=""
while [ -n "\$todo" ]; do
  nxt=""
  for p in \$todo; do
    for c in \$(pgrep -P \$p 2>/dev/null); do nxt="\$nxt \$c"; seen="\$seen \$c"; done
  done
  todo="\$nxt"
done
for c in \$seen; do
  if ps -o command= -p \$c 2>/dev/null | grep -qE '(r0_train|loop_sft_train)\.py'; then
    case "\$(ps -o comm= -p \$c 2>/dev/null)" in *[Pp]ython*|*Python*) echo \$c; exit 0 ;; esac
  fi
done
echo NONE
EOF
}
t0=$(date +%s)
while :; do
  r="$(resolve || echo ERR)"
  case "$r" in
    WRAPGONE) say "ALERT: wrapper $WRAP exited before a trainer appeared"; exit 2 ;;
    ''|NONE|ERR) ;;
    *[!0-9]*) ;;
    *) TP="$r"; break ;;
  esac
  if [ $(( $(date +%s) - t0 )) -gt "$ATTACH_S" ]; then
    say "ALERT: no trainer under wrapper $WRAP after ${ATTACH_S}s: STOP"; stop_run
  fi
  sleep 1
done
say "guard attached pid=$TP wrapper=$WRAP run=$RUNDIR"
n=0; last=$(date +%s)
while :; do
  sleep "$IV"
  out="$($EXEC /bin/bash -s <<EOF 2>/dev/null
if ! kill -0 $TP 2>/dev/null; then echo GONE; exit 0; fi
rss=\$(ps -o rss= -p $TP | awk '{print int(\$1/1024)}')
[ -n "\$rss" ] || kill -0 $TP 2>/dev/null || { echo GONE; exit 0; }  # it ended just now
sw=\$(sysctl -n vm.swapusage 2>/dev/null | awk '{gsub("M","",\$6); print int(\$6)}')
pl=\$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo 0)
rdir="$RUNDIR"; case "\$rdir" in "~/"*) rdir="\$HOME/\${rdir#\~/}" ;; esac
fr=\$(df -g "\$rdir" 2>/dev/null | tail -1 | awk '{print \$4}')
st=\$($PY - "$RUNDIR" "$REF" <<'PY'
import json, os, sys
run, ref = os.path.expanduser(sys.argv[1]), (os.path.expanduser(sys.argv[2]) if sys.argv[2] != "-" else "-")
R = json.load(open(ref)) if ref != "-" else {}
steps = []
try:
    with open(run + "/log.jsonl") as fh:
        lines = fh.readlines()
    for idx, l in enumerate(lines):
        if not l.strip():
            continue
        try:
            e = json.loads(l)
        except json.JSONDecodeError:
            if idx == len(lines) - 1 and not l.endswith("\n"):
                continue
            raise
        if e.get("event") == "step":
            steps.append((e["step"], float(e.get("t_step_s", 0.0))))
except FileNotFoundError:
    pass
lim = float(R.get("step_time_limit_s", 431.4))
if R.get("step_time") == "own":
    s8 = sorted(t for s, t in steps if s <= 8)
    lim = (s8[3] + s8[4]) if len(s8) == 8 else 1e12
slow = [(s, t) for s, t in steps if t > lim]  # EVERY completed step, not just the latest (a slow step can be
last, lt = slow[0] if slow else (steps[-1] if steps else (0, 0.0))  # followed by fast ones within one interval)
print(last, lt, 1 if slow else 0)
PY
)
echo "\${rss:-x} \${sw:-x} \${pl:-x} \${fr:-x} \${st:-x x x}"
EOF
)"
  now=$(date +%s)
  if [ "$out" = "GONE" ]; then
    say "trainer exited samples=$n"
    [ "$n" -ge 1 ] && exit 0 || exit 4
  fi
  set -- $out
  if [ $# -ne 7 ] || [ "$1" = x ] || [ "$5" = x ]; then
    say "ALERT: sample read failed ('$out'): STOP"; stop_run
  fi
  if [ $(( now - last )) -gt $(( 3 * IV + 5 )) ]; then
    say "ALERT: sample gap $(( now - last ))s > 3x interval (detached): STOP"; stop_run
  fi
  last=$now; n=$((n + 1))
  rss="$1"; sw="$2"; pl="$3"; fr="$4"; step="$5"; ts="$6"; slow="$7"
  say "sample n=$n pid=$TP rss_mb=$rss swap_mb=$sw pressure=$pl free_gb=$fr step=$step t_step_s=$ts"
  why=""
  [ "$sw" -gt "$SWAP_MB" ] 2>/dev/null && why="swap ${sw}MB > ${SWAP_MB}MB"
  [ "$pl" = 4 ] && why="${why:+$why; }memory pressure critical"
  [ "$fr" -lt "$FREE_GB" ] 2>/dev/null && why="${why:+$why; }free ${fr}GB < ${FREE_GB}GB"
  [ "$slow" = 1 ] && why="${why:+$why; }step $step took ${ts}s > the step-time limit"
  [ "$RSS_MB" -gt 0 ] && [ "$rss" -gt "$RSS_MB" ] 2>/dev/null && why="${why:+$why; }trainer rss ${rss}MB > ${RSS_MB}MB"
  if [ -n "$why" ]; then
    say "TRIGGER: $why -> SIGTERM wrapper $WRAP"; stop_run
  fi
done
