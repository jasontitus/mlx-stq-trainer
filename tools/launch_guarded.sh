#!/bin/bash
# Studio side (PLAN_C1_DOSE GU1): launch ONE M5 run through the real chain - a held foreground ssh, remote HUP
# ignored, adoption/r0_launch.sh -> tools/with_gpu_lock.sh -> the trainer - then attach tools/run_guard.sh to the
# TRAINER pid (resolved under the wrapper) and a remote memwatch on that pid. Waits for the run; exit = the run's exit
# code, or 3 if the guard stopped it, or 5 if the guard wanted to stop it but could not confirm that it did (the run
# may still be going on the M5 without a guard: check by hand). Fresh run dir only; never deletes.
#   launch_guarded.sh <name> <ref json abs path on the M5 | -> <remote cmd: "cd <tree> && ... r0_launch.sh <log> -- ...">
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NAME="$1"; REF="$2"; CMD="$3"
LOGDIR="${LAUNCH_LOGDIR:-/private/tmp/claude-501/-Users-jasontitus/895de326-5628-4ca3-841d-a38b6c535ff2/scratchpad/guarded}"
mkdir -p "$LOGDIR"
RH='~/kforge-mlxtrainer'
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=10"
sp=""
gp=""
cleanup_local() {
  local sig_rc=$1
  trap '' INT TERM
  [ -n "$gp" ] && kill -TERM "$gp" 2>/dev/null || true
  [ -n "$sp" ] && kill -TERM "$sp" 2>/dev/null || true
  exit "$sig_rc"
}
trap 'cleanup_local 130' INT
trap 'cleanup_local 143' TERM
$SSH m5-max-host-MacBook.local "trap '' HUP; $CMD" > "$LOGDIR/launch-$NAME.out" 2>&1 &
sp=$!
wp=""
for _ in $(seq 1 120); do
  wp="$($SSH m5-max-host-MacBook.local "sed -n 's/.*job pid \([0-9]*\).*/\1/p' $RH/runs/$NAME.log.launch 2>/dev/null | tail -1" 2>/dev/null || true)"
  [ -n "$wp" ] && break
  kill -0 $sp 2>/dev/null || break
  sleep 5
done
echo "$(date '+%F %T') $NAME: wrapper pid ${wp:-?}"
if [ -n "$wp" ]; then
  GUARD_EXEC="$SSH m5-max-host-MacBook.local" /bin/bash "$HERE/run_guard.sh" "$wp" "$RH/runs/$NAME" "$REF" > "$LOGDIR/guard-$NAME.out" 2>&1 &
  gp=$!
  for _ in $(seq 1 120); do  # memwatch on the trainer pid once the guard attached
    tp="$(sed -n 's/.*guard attached pid=\([0-9]*\).*/\1/p' "$LOGDIR/guard-$NAME.out" | head -1)"
    [ -n "$tp" ] && { $SSH m5-max-host-MacBook.local "nohup /bin/bash $RH/adoption/memwatch_log.sh $tp $RH/runs/$NAME.memwatch >/dev/null 2>&1 &" ; break; }
    kill -0 $gp 2>/dev/null || break
    sleep 2
  done
  [ -n "${tp:-}" ] || echo "$(date '+%F %T') $NAME: ALERT guard did not attach (see guard-$NAME.out)"
fi
wait $sp; rc=$?
grc=0
if [ -n "$gp" ]; then wait $gp; grc=$?; fi
echo "$(date '+%F %T') $NAME: run exit $rc, guard exit $grc"
tail -3 "$LOGDIR/guard-$NAME.out" 2>/dev/null
[ "$grc" = 3 ] && exit 3
[ "$grc" = 5 ] && exit 5
[ "$grc" = 4 ] && exit 4
[ "$grc" = 2 ] && [ "$rc" = 0 ] && exit 2
exit $rc
