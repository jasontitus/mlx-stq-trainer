#!/bin/bash
# B20 full-run chain v3 (Studio, DETACHED; PLAN_B20 s13 + s14; REVIEW2 design F1-F8 and code F1-F9). Replaces v2.
# Owns the full-run launch: after a non-broken pilot read it stops b20_train.sh (only while that script waits for
# B20_CACHE_DONE) and NOTHING but this script launches the full run (judged 112 lives in the b20full tree).
# Before the takeover a failure never writes B20_STOP: it writes B20_SPEEDUPS_BLOCKED.<reason> / B20_GATE_*.
# Order: pilot read -> takeover -> blocking gates (F9 reference check; layer-local faithfulness on the 8-site and the
# comp_wkv-only step-16 adapters) -> drift lr rule -> speedup tests (trim, stream smoke, off-path) -> launch -> at112.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
TRF="$HOME/experiments/mlx-stq-trainer-b20full"
H=~/kforge-mlxtrainer; M5=m5-max-host-MacBook.local
S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
MV=/Volumes/Mover/model-work/kforge-prefix-b20
VIEW=~/experiments/mlx-stq-trainer-cache/prefix-work/view
PYM="$H/.venv/bin/python"; PYV="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python"
PYR="$HOME/experiments/mlx-stq-trainer/.venv/bin/python"
CL="$K/runs/b20-chain"; LOG="$CL/full_v3.log"
G="$K/tools/b20_layergate"; AD="$K/runs/b20/adapters"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
blocked() { mark "B20_SPEEDUPS_BLOCKED.$1" "${2:-}"; }
stop() { mark B20_STOP "$*"; exit 1; }   # only after the takeover
sshr() { local i; for i in 1 2 3 4 5; do $S "$@" && return 0; sleep 30; done; return 1; }   # F4: retried probes
log "start v3 pid $$"
export GUARD_ATTACH_S=3600  # a gpu-lock wait behind an M5 producer group must not trip the guard (pilot attempt 1, 19:22)
# ---- 1. pilot read
while [ ! -e "$MK/B20_PILOT_READ" ]; do [ -e "$MK/B20_STOP" ] && { log "B20_STOP before the pilot read; exiting"; exit 0; }; sleep 30; done
RL="$(cat "$MK/B20_PILOT_READ")"
case "$RL" in *FAIL-BROKEN*) log "pilot FAIL-BROKEN; nothing to do (b20_train.sh wrote B20_STOP)"; exit 0 ;; esac
# ---- 2. takeover (b20_train.sh only waits for the cache after it logged the direction-check launch)
for _ in $(seq 1 240); do grep -q "direction check launched" "$CL/chain.log" && break; sleep 5; done
grep -q 'direction check launched' "$CL/chain.log" || { blocked takeover "b20_train.sh never reached its cache wait"; exit 1; }
[ -e "$MK/B20_TRAIN_STARTED" ] && { log "full run already started by b20_train.sh; leaving it"; exit 0; }
pkill -f '[b]20_train.sh' || true
sleep 2; pgrep -f '[b]20_train.sh' >/dev/null && { blocked takeover "b20_train.sh still alive"; exit 1; }
log "took over the full-run launch from b20_train.sh"
mkdir -p "$AD"
# ---- 3a. F9: pilot step-0 references (boundary-20 path) vs the round-0 boundary-36 references, held-out overlap
F9=0
if sshr "test -d $H/runs/b20-pilot/ref" && "$PYV" "$B/ref_crosscheck.py" "$M5" "$H/runs/b20-pilot/ref" "$H/r0-ref" > "$CL/ref_crosscheck.out" 2>&1; then F9=1; fi
mark B20_GATE_REFCHECK "$( [ "$F9" = 1 ] && echo PASS || echo FAIL ) $(tail -1 "$CL/ref_crosscheck.out" | cut -c1-300)"
[ "$F9" = 1 ] || stop "faithfulness: the boundary-20 references disagree with the boundary-36 path (see $CL/ref_crosscheck.out)"
# ---- 3b. layer-local faithfulness gate (blocking; waits for the tool; F8 + design F3)
rsync -a "$M5:$H/runs/b20-pilot/ckpt/step-000016/adapter/" "$AD/pilot-s16/" >> "$LOG" 2>&1 || stop "pilot step-16 adapter copy"
for m in site8 comp; do
  [ -e "$AD/pilot-s16-$m/adapter_config.json" ] || PYTHONPATH="$TRF/src" "$PYR" "$TRF/tools/b20_adapter_variants.py" --adapter "$AD/pilot-s16" --mode "$m" --out "$AD/pilot-s16-$m" >> "$LOG" 2>&1 || stop "variant $m"
done
n=0; while [ ! -e "$G/READY" ]; do
  [ $((n % 12)) = 0 ] && log "waiting for the layer-local gate tool ($G/READY); the full-run launch stays gated on it"
  n=$((n + 1)); sleep 300
done
gate() {  # gate <mode> -> 0 PASS / 1 FAIL; re-run at alpha x16 when ILL-CONDITIONED (s14.3)
  local m="$1" tag="pilot-s16-$1" v
  [ -e "$K/runs/b20/layergate-$tag/verdict.txt" ] || /bin/bash "$G/run.sh" "$AD/$tag" "$tag" >> "$CL/layergate-$tag.out" 2>&1 || true
  v="$(head -1 "$K/runs/b20/layergate-$tag/verdict.txt" 2>/dev/null || echo MISSING)"
  case "$v" in
    *ILL*) [ -e "$AD/$tag-x16/adapter_config.json" ] || PYTHONPATH="$TRF/src" "$PYR" "$TRF/tools/b20_adapter_variants.py" --adapter "$AD/$tag" --mode scale16 --out "$AD/$tag-x16" >> "$LOG" 2>&1
           [ -e "$K/runs/b20/layergate-$tag-x16/verdict.txt" ] || /bin/bash "$G/run.sh" "$AD/$tag-x16" "$tag-x16" >> "$CL/layergate-$tag-x16.out" 2>&1 || true
           v="$(head -1 "$K/runs/b20/layergate-$tag-x16/verdict.txt" 2>/dev/null || echo MISSING)" ;;
  esac
  log "layer gate $m: $v"
  case "$v" in PASS*) return 0 ;; *) return 1 ;; esac
}
G8=0; GC=0; gate site8 && G8=1; gate comp && GC=1
mark B20_GATE_FAITHFUL "site8 $( [ "$G8" = 1 ] && echo PASS || echo FAIL ), comp_wkv $( [ "$GC" = 1 ] && echo PASS || echo FAIL ) (verdicts: runs/b20/layergate-pilot-s16-*/verdict.txt)"
if [ "$G8" = 0 ]; then mark B20_STOP.faithfulness "8-site adapter fails the layer-local gate at pilot step 16: no full run (s14.3); Jason decides"; exit 1; fi
VAR=B20-39-KV; KVARG="--comp-wkv"; INIT="$H/runs/b20-pilot/init.safetensors"
if [ "$GC" = 0 ]; then
  VAR=B20-39-Q; KVARG=""; INIT="$H/runs/b20-pilot/init-noComp.safetensors"
  sshr "test -s $INIT" || sshr "cd $H/tree-b20full 2>/dev/null || true; PYTHONPATH=$H/tree-b20full/src $PYM $H/tree-b20full/tools/b20_adapter_variants.py --strip-comp-init $H/runs/b20-pilot/init.safetensors $INIT" >> "$LOG" 2>&1 || stop "could not strip comp_wkv from the init"
  log "comp_wkv failed the gate: variant B20-39-Q (init without comp_wkv; 8-site draws unchanged)"
fi
# ---- 4. lr: pilot rule (s10) then the drift rule (s14.4, overrides toward 1e-4 only)
LR="$(sed -n 's/.*lr_full=\([0-9e.-]*\).*/\1/p' "$MK/B20_PILOT_READ")"; [ -n "$LR" ] || stop "no lr in B20_PILOT_READ"
DPC="$(sed -n 's/.*dP_code=\([-+0-9.e]*\).*/\1/p' "$MK/B20_PILOT_READ")"; DPP="$(sed -n 's/.*dP_prose=\([-+0-9.e]*\).*/\1/p' "$MK/B20_PILOT_READ")"
if awk -v c="${DPC:-0}" -v p="${DPP:-0}" 'BEGIN { exit !((c < 0 ? -c : c) >= 0.05 || p <= -0.05) }'; then
  log "drift rule fires (dP_code $DPC, dP_prose $DPP): lr 1e-4"; LR=1e-4
else log "drift rule does not fire (dP_code $DPC, dP_prose $DPP): lr $LR"; fi
"$PYV" "$B/pilot_stratum_nll.py" "$K/runs/b20/b20-pilot" "$K/data/round1/b20/b20-pilot.rows.jsonl" >> "$LOG" 2>&1 || log "per-stratum step-0 NLL not computed"
# ---- 5. speedups (failures here only switch an item off)
$S "mkdir -p $H/tree-b20full" && rsync -a --exclude .git --exclude .venv --exclude runs --exclude 'bench/out' "$TRF/" "$M5:$H/tree-b20full/" >> "$LOG" 2>&1 || stop "b20full sync"
PSHA="$(cut -c1-64 "$K/data/round1/b20/b20-pilot.sha256")"
TRIM=0; trc=0
$S "trap '' HUP; cd $H/tree-b20full && MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20-trimcheck -- $PYM tools/b20_trim_check.py --pack $VIEW --entries $MV/out_studio,$MV/out_m5 --data $H/b20data/b20-pilot.rows.jsonl --data-sha $PSHA --adapter $H/runs/b20-pilot/ckpt/step-000016/adapter --rows 4 --ddiff-probe $H/b20data/ddiff_probe.py --train-bindings $MV/train_bindings_b20.json --out-json $H/runs/b20-trimcheck.json" > "$CL/trimcheck.out" 2>&1 || trc=$?
rsync -a "$M5:$H/runs/b20-trimcheck.json" "$CL/" >> "$LOG" 2>&1 || true
if [ "$trc" = 0 ]; then TRIM=1; mark B20_TRIM_TEST "PASS $(tail -1 "$CL/trimcheck.out" | cut -c1-300)"; else mark B20_TRIM_TEST "FAIL rc $trc $(tail -1 "$CL/trimcheck.out" | cut -c1-300)"; fi
# stream smoke (F5: the withheld entry is released only after the trainer logged its wait)
SM="$MV/stream_smoke"; STR=0
rsync -a "$B/stream_smoke_pick.py" "$M5:kforge-prefix/b20/" >> "$LOG" 2>&1 || true
$S "$PYM ~/kforge-prefix/b20/stream_smoke_pick.py $H $MV" > "$CL/stream_smoke_pick.out" 2>&1 || true
if grep -q '^picked' "$CL/stream_smoke_pick.out"; then
  SSHA="$($S "shasum -a 256 $H/b20data/stream_smoke.rows.jsonl | cut -c1-64")"; WH="$($S "cat $H/b20data/stream_smoke.withheld")"
  SD="$H/runs/b20-streamsmoke-$(date +%H%M%S)"
  rsync -a "$B/stream_smoke_release.sh" "$M5:kforge-prefix/b20/" >> "$LOG" 2>&1 || true
  $S "nohup /bin/bash ~/kforge-prefix/b20/stream_smoke_release.sh $SD $MV/out_studio $SM $WH > /dev/null 2>&1 < /dev/null &"
  src=0
  $S "trap '' HUP; cd $H/tree-b20full && MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20-streamsmoke -- $PYM tools/b20_r0_train.py --pack $VIEW --entries $MV/out_m5,$SM --arm B20-STREAM-SMOKE --train-bindings $MV/train_bindings_b20.json --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py --data $H/b20data/stream_smoke.rows.jsonl --data-sha $SSHA --lr 1e-4 --comp-wkv --stream --stream-poll-s 30 --offpath-reads --smoke --max-steps 2 --smoke-groups 2 --smoke-heldout 3 --out $SD" > "$CL/streamsmoke.out" 2>&1 || src=$?
  $S "cat $SD/log.jsonl" > "$CL/streamsmoke.log.jsonl" 2>/dev/null || true
  if [ "$src" = 0 ] && python3 - "$CL/streamsmoke.log.jsonl" <<'PYX'
import json, sys
L = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ev = [r.get("event") for r in L]
st = [r for r in L if r.get("event") == "step"]
assert "wait" in ev and ev.index("wait") < ev.index("step"), "no wait before step 1"
assert [r["step"] for r in st] == [1, 2], [r["step"] for r in st]
print("stream smoke ok")
PYX
  then STR=1; mark B20_STREAM_TEST "PASS (wait before step 1, then steps 1-2; $SD)"; else mark B20_STREAM_TEST "FAIL rc $src (see $CL/streamsmoke.out)"; fi
else mark B20_STREAM_TEST "FAIL could not pick two Studio-only groups ($(tail -1 "$CL/stream_smoke_pick.out"))"; fi
for _ in $(seq 1 36); do [ -e "$MK/B20_OFFPATH_TEST" ] && break; sleep 300; done
OFFP=0; grep -q 'PASS' "$MK/B20_OFFPATH_TEST" 2>/dev/null && OFFP=1
[ -e "$MK/B20_OFFPATH_TEST" ] || mark B20_OFFPATH_TEST "FAIL no result within 3 h"
STREAM=0
if [ "$STR" = 1 ] && "$PYV" "$B/stream_disk_math.py" >> "$LOG" 2>&1; then STREAM=1; fi
if [ "$STREAM" = 1 ]; then
  $S "touch ~/kforge-prefix/b20/STOP.b20-m5" || stop "could not stop the M5 producer"
  for _ in $(seq 1 60); do $S "pgrep -f '[p]roduce_loop.sh b20-m5' >/dev/null" || break; sleep 60; done
  $S "pgrep -f '[p]roduce_loop.sh b20-m5' >/dev/null" && stop "M5 producer still running after 60 min"
  "$PYV" "$B/takeover_m5_keys.py" >> "$LOG" 2>&1 || stop "takeover of the M5 keys failed"
  pgrep -f '[p]roduce_loop.sh b20-studio' >/dev/null || stop "Studio producer not running at takeover"
else
  "$PYV" "$B/rebalance_keys.py" >> "$LOG" 2>&1 || stop "rebalance failed"
fi
FLAGS=""
[ "$TRIM" = 1 ] && FLAGS="$FLAGS --trim-tail"
[ "$STREAM" = 1 ] && FLAGS="$FLAGS --stream --stream-max-wait-h 12"
[ "$OFFP" = 1 ] && FLAGS="$FLAGS --offpath-reads"
if [ "$TRIM" = 1 ] && [ "$STREAM" = 1 ] && [ "$OFFP" = 1 ]; then mark B20_SPEEDUPS_READY "trim + streaming + off-path reads adopted:$FLAGS"
else r=""; [ "$TRIM" = 1 ] || r="${r}trim_"; [ "$STREAM" = 1 ] || r="${r}stream_"; [ "$OFFP" = 1 ] || r="${r}offpath_"
  blocked "${r%_}" "adopted:${FLAGS:- none}; not adopted: ${r%_} (see B20_TRIM_TEST / B20_STREAM_TEST / B20_OFFPATH_TEST, $LOG)"; fi
# ---- 6. launch (only this script launches; judged 112 is in the b20full PREREG)
[ "$STREAM" = 1 ] || { while [ ! -e "$MK/B20_CACHE_DONE" ]; do [ -e "$MK/B20_STOP" ] && exit 1; sleep 300; done; }
sshr "$PYM - <<'PYX'
import json
from pathlib import Path
R = Path('$MV'); out = []
for d, name in (('out_studio', 'apple-m1-ultra-b20'), ('out_m5', 'apple-m5-max-b20')):
    for f in (R / d).glob('*/entry.json'):
        e = json.loads(f.read_text())
        if not any(x['producer'] == e['producer'] and x['binding_sha256'] == e['binding_sha256'] for x in out):
            out.append({'producer': e['producer'], 'binding_sha256': e['binding_sha256'], 'class_dir': name})
json.dump(out, open('$MV/train_bindings_b20.json', 'w'), indent=1); print(len(out), 'bindings')
PYX" >> "$LOG" 2>&1 || stop "bindings (full)"
DSHA="$(sed -n 's/.*b20.rows.jsonl=\([0-9a-f]*\).*/\1/p' "$MK/B20_DATA_FROZEN" | head -1)"
SPS="$(sed -n 's/.*med_step_s=\([0-9]*\).*/\1/p' "$MK/B20_PILOT_READ")"
COMMON="--pack $VIEW --entries $MV/out_studio,$MV/out_m5 --arm B20 --train-bindings $MV/train_bindings_b20.json --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt --s-ho $H/b20data/S_ho.json --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py --read-batch 2"
N=b20-main
CMD="cd $H/tree-b20full && export MLX_METAL_GPU_ARCH=applegpu_g16s && /bin/bash $H/adoption/r0_launch.sh $H/runs/$N.log -- tools/with_gpu_lock.sh $N -- $PYM tools/b20_r0_train.py $COMMON --data $H/b20data/b20.rows.jsonl --data-sha $DSHA --lr $LR $KVARG$FLAGS --init $INIT --out $H/runs/$N"
ETA="$(awk -v s="${SPS:-460}" -v t="$TRIM" 'BEGIN { f = (t == 1) ? 0.96 : 1.0; printf "%.1f h of steps at the pilot median %s s/step; step 112 at ~%.1f h", 224 * s * f / 3600, s, 112 * s * f / 3600 }')"
if [ "$OFFP" = 1 ]; then nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' /bin/bash "$B/b20_reader_daemon.sh" "$N" > "$CL/reader_daemon.out" 2>&1 < /dev/null & log "reader daemon pid $!"; fi
nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' /bin/bash "$B/b20_at112.sh" "$N" "$VAR" "$OFFP" > "$CL/at112.out" 2>&1 < /dev/null & log "at112 chain pid $!"
mark B20_TRAIN_STARTED "variant $VAR, lr $LR, flags '$KVARG$FLAGS', 224 steps, ckpts 56/112/168/224, JUDGED 112 (b20full PREREG), init $(basename "$INIT"); ETA $ETA"
rc=0; LAUNCH_LOGDIR="$CL" /bin/bash "$TRF/tools/launch_guarded.sh" "$N" "$H/runs/b20-guard-ref.json" "$CMD" >> "$CL/guarded-main.out" 2>&1 || rc=$?
grep -q 'guard attached' "$CL/guard-$N.out" 2>/dev/null || stop "main guard did not attach (rc $rc)"
mkdir -p "$K/runs/b20"; rsync -a --exclude ckpt --exclude ref "$M5:$H/runs/$N/" "$K/runs/b20/$N/" >> "$LOG" 2>&1 || true
[ "$rc" = 0 ] || stop "main exit $rc (see $H/runs/$N.log on the M5)"
mark B20_TRAIN_DONE "variant $VAR, flags '$KVARG$FLAGS', 224 steps; ckpts on the M5 under $H/runs/$N/ckpt"
if [ "$OFFP" = 0 ]; then
  "$PYV" "$B/heldout_summary.py" "$K/runs/b20/$N" > "$K/runs/b20/$N/heldout-summary.txt" 2>&1 || true
  mark B20_HELDOUT "variant $VAR: $(tr '\n' ';' < "$K/runs/b20/$N/heldout-summary.txt" | cut -c1-900)"
fi
