#!/bin/bash
# Run one GPU job under the host's shared gpu-lock without ever stranding the host (review F6, fleet lock grammar C4).
# - Owner grammar is the fleet's: train:mlxtrainer-<job>:<attempt>:<PID> (kforge fleet/gpulock.py make_owner), where
#   PID is this wrapper, which makes itself a process-group leader (pid == pgid) and runs the job INSIDE that group.
# - Dead-holder rule (shared with fleet/gpulock.py release_if_dead): a holder is dead iff its pid is gone AND no
#   process remains in the group that pid leads (a SIGKILLed wrapper can leave its job running). This wrapper only
#   breaks dead holders that are ours (job prefix mlxtrainer-), rechecked while it waits; live holders and other
#   owners are never touched.
# - EXIT/INT/TERM: TERM then KILL every other member of our group, abandon a pending ticket, and release the lock
#   only if we are the recorded holder.
#   tools/with_gpu_lock.sh <job-id> [--attempt N] -- <command> [args...]
set -euo pipefail
if [ "$(ps -o pgid= -p $$ | tr -d ' ')" != "$$" ]; then
  exec perl -e 'use POSIX; POSIX::setpgid(0, 0) or die "setpgid: $!"; exec @ARGV or die "exec: $!"' /bin/bash "$0" "$@"
fi
L="$HOME/experiments/sushi/scripts/gpu-lock.sh"
POLL="${GPU_LOCK_POLL_S:-5}"
job="${1:?usage: with_gpu_lock.sh <job-id> [--attempt N] -- cmd...}"; shift
attempt=0
if [ "${1:-}" = "--attempt" ]; then attempt="${2:?}"; shift 2; fi
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command" >&2; exit 2; }
case "$job$attempt" in *:* | *" "*) echo "job/attempt must not contain ':' or spaces" >&2; exit 2 ;; esac
case "$attempt" in '' | *[!0-9]*) echo "attempt must be an integer" >&2; exit 2 ;; esac
owner="train:mlxtrainer-$job:$attempt:$$"
log() { echo "$(date '+%F %T') [with_gpu_lock $owner] $*" >&2; }
holder_name() { /bin/bash "$L" status | head -1 | awk '{print $1}' || true; }
group_alive() { pgrep -g "$1" >/dev/null 2>&1; }
others_in_group() {
  perl -e 'my ($ldr, $pp) = (shift, getppid()); open(my $fh, "-|", "pgrep", "-g", $ldr) or exit 0; while (<$fh>) { chomp; print "$_\n" if $_ ne $ldr && $_ ne $$ && $_ ne $pp; }' "$$" 2>/dev/null || true
}

last_seen=""
break_if_dead_ours() {
  local holder hp
  holder="$(holder_name)"
  case "$holder" in train:mlxtrainer-*:*:*) ;; *) return 0 ;; esac
  [ "$holder" = "$owner" ] && return 0
  hp="${holder##*:}"
  case "$hp" in '' | *[!0-9]*) return 0 ;; esac
  if ! kill -0 "$hp" 2>/dev/null && ! group_alive "$hp"; then
    log "breaking dead holder $holder (pid $hp gone, its process group empty)"
    /bin/bash "$L" break "$holder" || true
  elif [ "$holder" != "$last_seen" ]; then
    log "holder $holder is alive (pid or its group); waiting"
  fi
  last_seen="$holder"
}

acq=0
running=0
cleanup() {
  rc=$?
  trap '' INT TERM
  trap - EXIT
  [ "$acq" -gt 0 ] && kill "$acq" 2>/dev/null || true
  if [ "$running" = 1 ] || [ -n "$(others_in_group)" ]; then
    for p in $(others_in_group); do kill -TERM "$p" 2>/dev/null || true; done
    for _ in 1 2 3 4 5; do [ -z "$(others_in_group)" ] && break; sleep 1; done
    for p in $(others_in_group); do kill -KILL "$p" 2>/dev/null || true; done
  fi
  if [ "$(holder_name)" = "$owner" ]; then /bin/bash "$L" release "$owner" 2>/dev/null || true; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

break_if_dead_ours
/bin/bash "$L" acquire "$owner" >/dev/null &
acq=$!
while kill -0 "$acq" 2>/dev/null; do
  sleep "$POLL"
  kill -0 "$acq" 2>/dev/null && break_if_dead_ours
done
arc=0
wait "$acq" || arc=$?
acq=0
[ "$arc" = 0 ] && [ "$(holder_name)" = "$owner" ] || { log "acquire failed (rc $arc)"; exit 1; }
log "acquired; load1 $(sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}' || echo n/a)"
running=1
rc=0
# keep the host awake for the life of the job (laptops idle-sleep mid-run: vakarismb 2026-10-31 12:25); caffeinate
# watches the job PID directly so it exits cleanly when the job ends, and lives in our process group for cleanup.
"$@" &
jpid=$!
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i -s -w "$jpid" &
fi
wait "$jpid" || rc=$?
log "job exit $rc"
exit "$rc"
