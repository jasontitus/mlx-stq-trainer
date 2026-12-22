#!/bin/bash
# Pre-registered stop conditions for a round-0 run (coordinator + round-0 agent, 2026-11-01). Every 30 s:
#  (a) memory contingency: swap > 12 GB | completed step > 431.4 s (2x r0-main steps 1-8 median) |
#      kern.memorystatus_vm_pressure_level == 4 | internal free < 20 GB
#  (b) sanity: every step listed in REF['steps'] and the step-0 eval's val_* keys (REF['eval0']) EXACTLY equal the
#      reference (runs/<REF>, from r0-main-2: step-0 val + step-1 terms, which do not depend on the learning rate)
# Any trigger -> SIGTERM the run's with_gpu_lock wrapper (pid given), print TRIGGER, exit. Status every 5 min.
#   m5_run2_guard.sh <wrapper pid>
set -uo pipefail
WRAP_PID="${1:?wrapper pid}"; RUN="${2:?run dir name}"; REF="${3:?reference json name}"; DRY="${DRY:-0}"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
n=0
while true; do
  st="$($SSH m5-max-host-MacBook.local "[ $DRY = 1 ] || pgrep -f '[P]ython.*r0_train.py --round0' >/dev/null || { echo GONE; exit 0; }
    sw=\$(sysctl -n vm.swapusage | awk '{gsub(\"M\",\"\",\$6); print int(\$6)}')
    pl=\$(sysctl -n kern.memorystatus_vm_pressure_level); fr=\$(df -g ~ | tail -1 | awk '{print \$4}')
    eq=\$(~/kforge-mlxtrainer/.venv/bin/python - <<'PY'
import json, os
H = os.path.expanduser('~/kforge-mlxtrainer/runs')
R = json.load(open(H + '/$REF'))
ref = R.get('steps', {})
bad, last, lt = [], 0, 0.0
for l in open(H + '/$RUN/log.jsonl'):
    e = json.loads(l)
    if e['event'] != 'step':
        continue
    last, lt = e['step'], e['t_step_s']
    r = ref.get(str(e['step']))
    if r:
        bad += [f\"step{e['step']}.{k}\" for k in r if e.get(k) != r[k]]
for l in open(H + '/$RUN/log.jsonl'):
    e = json.loads(l)
    if e['event'] == 'eval' and e['step'] == 0 and R.get('eval0'):
        bad += [f\"eval0.{k}\" for k, v in R['eval0'].items() if e.get(k) != v]
print(f\"{last} {lt} {'MISMATCH:' + ','.join(bad) if bad else 'eq'}\")
PY
)
    echo \"\$sw \$pl \$fr \$eq\"" 2>/dev/null || echo UNREACHABLE)"
  case "$st" in GONE) echo "$(date +%T) trainer gone: guard exits"; exit 0 ;; UNREACHABLE) echo "$(date +%T) M5 unreachable"; sleep 30; continue ;; esac
  set -- $st
  if [ $# -ne 6 ]; then echo "$(date +%T) ALERT: guard could not read the run state (fields: $st)"; sleep 30; continue; fi
  sw="$1"; pl="$2"; fr="$3"; step="$4"; ts="$5"; eq="$6"
  why=""
  [ "$sw" -gt 12288 ] && why="swap ${sw} MB > 12 GB"
  [ "$pl" = 4 ] && why="${why:+$why; }memory pressure CRITICAL"
  [ "$fr" -lt 20 ] && why="${why:+$why; }internal free ${fr} GB < 20 GB"
  awk -v t="$ts" 'BEGIN{exit !(t>431.4)}' && why="${why:+$why; }step $step took ${ts}s > 431.4 s"
  case "$eq" in MISMATCH*) why="${why:+$why; }sanity reference differs: $eq" ;; esac
  if [ -n "$why" ]; then
    [ "$DRY" = 1 ] && { echo "DRY: would SIGTERM $WRAP_PID: $why"; exit 0; }
    $SSH m5-max-host-MacBook.local "kill -TERM $WRAP_PID" 2>&1
    echo "$(date +%T) TRIGGER: $why -> SIGTERM with_gpu_lock $WRAP_PID"; exit 0
  fi
  n=$((n + 1)); [ $((n % 10)) = 1 ] && echo "$(date +%T) ok: swap ${sw}MB pressure $pl free ${fr}GB step $step ${ts}s sanity $eq"
  sleep 30
done
