#!/bin/bash
# B20 full-run handover v2 (Studio side, DETACHED; PLAN_B20 section 13; Jason's approval of the round-1 + rolling-B20
# cleanup 2026-11-04 ~18:05 is what makes streaming and off-path reads possible). Never kills anything except, after a
# GO pilot read, the original chain b20_train.sh while it only WAITS for B20_CACHE_DONE.
#  1. wait for B20_PILOT_READ (FAIL-BROKEN -> exit; b20_train.sh wrote B20_STOP)
#  2. tests: trim (M5, pilot step-16 adapter) -> B20_TRIM_TEST; stream smoke (M5: one entry withheld then released)
#     -> B20_STREAM_TEST; off-path reads: B20_OFFPATH_TEST from b20_offpath_test.sh (waited for, <= 3 h)
#  3. streaming also needs the disk math: Studio free - (transient + keep-set growth + reader-cache growth) >= floor 20
#     GB + 5 GB margin, with the rolling delete running; if adopted, the M5 producer stops after its current group and
#     the Studio takes every remaining row; else the disk rebalance of v1 (Studio keeps what fits, the rest -> M5)
#  4. B20_SPEEDUPS_READY (all three) or B20_SPEEDUPS_BLOCKED.<reason>; launch the full run with the adopted flags
#     (streaming: right away; else after B20_CACHE_DONE); off-path: start b20_reader_daemon.sh
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
TRF="$HOME/experiments/mlx-stq-trainer-b20full"
H=~/kforge-mlxtrainer; M5=m5-max-host-MacBook.local
S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
MV=/Volumes/Mover/model-work/kforge-prefix-b20
VIEW=~/experiments/mlx-stq-trainer-cache/prefix-work/view
PYM="$H/.venv/bin/python"; PYV="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/venv-mlx/bin/python"
CL="$K/runs/b20-chain"; LOG="$CL/full.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
stop() { mark B20_STOP "$*"; exit 1; }
log "start v2 pid $$"
while [ ! -e "$MK/B20_PILOT_READ" ]; do [ -e "$MK/B20_STOP" ] && { log "B20_STOP before the pilot read; exiting"; exit 0; }; sleep 120; done
RL="$(cat "$MK/B20_PILOT_READ")"
case "$RL" in *FAIL-BROKEN*) log "pilot FAIL-BROKEN; nothing to do"; exit 0 ;; esac
[ -e "$B/B20FULL_TREE_READY" ] || { mark B20_SPEEDUPS_BLOCKED.tree "b20full tree CPU tests not green"; exit 0; }
$S "mkdir -p $H/tree-b20full" && rsync -a --exclude .git --exclude .venv --exclude runs --exclude 'bench/out' "$TRF/" "$M5:$H/tree-b20full/" >> "$LOG" 2>&1 || stop "b20full sync"
PSHA="$(cut -c1-64 "$K/data/round1/b20/b20-pilot.sha256")"
# ---- 2a. trim test (M5)
trc=0
$S "trap '' HUP; cd $H/tree-b20full && MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20-trimcheck -- $PYM tools/b20_trim_check.py --pack $VIEW --entries $MV/out_studio,$MV/out_m5 --data $H/b20data/b20-pilot.rows.jsonl --data-sha $PSHA --adapter $H/runs/b20-pilot/ckpt/step-000016/adapter --rows 4 --train-bindings $MV/train_bindings_b20.json --out-json $H/runs/b20-trimcheck.json" > "$CL/trimcheck.out" 2>&1 || trc=$?
rsync -a "$M5:$H/runs/b20-trimcheck.json" "$CL/" >> "$LOG" 2>&1 || true
if [ "$trc" = 0 ]; then mark B20_TRIM_TEST "PASS $(tail -1 "$CL/trimcheck.out" | cut -c1-300)"; TRIM=1; else mark B20_TRIM_TEST "FAIL rc $trc $(tail -1 "$CL/trimcheck.out" | cut -c1-300)"; TRIM=0; fi
# ---- 2b. stream smoke (M5): 2 groups whose 4 entries exist only in Mover out_studio; 3 copied to a smoke root, the
#          4th released 120 s after launch; PASS = a 'wait' event before step 1, then steps 1-2, exit 0
SM="$MV/stream_smoke"; STR=0
rsync -a "$B/stream_smoke_pick.py" "$M5:kforge-prefix/b20/" >> "$LOG" 2>&1 || true
$S "$PYM ~/kforge-prefix/b20/stream_smoke_pick.py $H $MV" > "$CL/stream_smoke_pick.out" 2>&1 || true
if grep -q '^picked' "$CL/stream_smoke_pick.out"; then
  SSHA="$($S "shasum -a 256 $H/b20data/stream_smoke.rows.jsonl | cut -c1-64")"
  WH="$($S "cat $H/b20data/stream_smoke.withheld")"
  $S "nohup /bin/bash -c 'sleep 120; cp -R $MV/out_studio/$WH $SM/.tmp_$WH && mv $SM/.tmp_$WH $SM/$WH' > /dev/null 2>&1 < /dev/null &"
  src=0
  $S "trap '' HUP; cd $H/tree-b20full && MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20-streamsmoke -- $PYM tools/b20_r0_train.py --pack $VIEW --entries $MV/out_m5,$SM --arm B20-STREAM-SMOKE --train-bindings $MV/train_bindings_b20.json --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py --data $H/b20data/stream_smoke.rows.jsonl --data-sha $SSHA --lr 1e-4 --comp-wkv --stream --stream-poll-s 30 --offpath-reads --smoke --max-steps 2 --smoke-groups 2 --smoke-heldout 3 --out $H/runs/b20-streamsmoke-\$(date +%H%M%S)" > "$CL/streamsmoke.out" 2>&1 || src=$?
  sd="$($S "ls -td $H/runs/b20-streamsmoke-* | head -1")"
  $S "cat $sd/log.jsonl" > "$CL/streamsmoke.log.jsonl" 2>/dev/null || true
  if [ "$src" = 0 ] && python3 - "$CL/streamsmoke.log.jsonl" <<'PYX'
import json, sys
L = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ev = [r.get("event") for r in L]
st = [r for r in L if r.get("event") == "step"]
assert "wait" in ev and ev.index("wait") < ev.index("step"), "no wait before step 1"
assert [r["step"] for r in st] == [1, 2], [r["step"] for r in st]
print("stream smoke ok")
PYX
  then STR=1; mark B20_STREAM_TEST "PASS (wait before step 1, then steps 1-2; $sd)"; else mark B20_STREAM_TEST "FAIL rc $src (see $CL/streamsmoke.out)"; fi
else
  mark B20_STREAM_TEST "FAIL could not pick two Studio-only groups ($(tail -1 "$CL/stream_smoke_pick.out"))"
fi
# ---- 2c. off-path test result (b20_offpath_test.sh), waited for <= 3 h
for _ in $(seq 1 36); do [ -e "$MK/B20_OFFPATH_TEST" ] && break; sleep 300; done
OFFP=0; grep -q 'PASS' "$MK/B20_OFFPATH_TEST" 2>/dev/null && OFFP=1
[ -e "$MK/B20_OFFPATH_TEST" ] || mark B20_OFFPATH_TEST "FAIL no result within 3 h of the trim/stream tests"
# ---- 3. disk math for streaming (Studio produces every remaining row; rolling delete running)
STREAM=0
if [ "$STR" = 1 ]; then
  if "$PYV" - >> "$LOG" 2>&1 <<'PYX'
import shutil, json
from pathlib import Path
B = Path.cwd()
free = shutil.disk_usage(Path.home()).free / 1e9
done = set(open(B / "done_s.txt").read().split()) | set(open(B / "done_m.txt").read().split())
keys = [l.strip() for l in open(B / "keys_all.txt") if l.strip()]
left = [k for k in keys if k not in done]
keep = set(open(B / "keep_trainsubset_keys.txt").read().split())
need = 12 * 2 * 0.15 + len([k for k in left if k in keep]) * 0.15 * 2 + 0.15 * 60  # 2 groups in flight + kept rows (+ reader copy) + 10-min sync lag
ok = free - need >= 25
print(json.dumps({"event": "stream_disk_math", "free_gb": round(free, 1), "rows_left": len(left), "need_gb": round(need, 1), "floor_plus_margin_gb": 25, "ok": ok}))
raise SystemExit(0 if ok else 1)
PYX
  then STREAM=1; else log "streaming disk math failed"; fi
fi
if [ "$STREAM" = 1 ]; then
  # the M5 producer stops after its current group; the Studio then takes every remaining row (no alias split)
  $S "touch ~/kforge-prefix/b20/STOP.b20-m5" || stop "could not stop the M5 producer"
  for _ in $(seq 1 60); do $S "pgrep -f '[p]roduce_loop.sh b20-m5' >/dev/null" || break; sleep 60; done
  $S "pgrep -f '[p]roduce_loop.sh b20-m5' >/dev/null" && stop "M5 producer still running after 60 min"
  "$PYV" - >> "$LOG" 2>&1 <<'PYX' || stop "takeover of the M5 keys failed"
import json, os, subprocess, sys, numpy as np
from pathlib import Path
sys.path.insert(0, os.path.expanduser('~/experiments/mlx-stq-trainer-cache/prefix-work/merged'))
from exl3_mlx.prefix.writer import entry_name
B = Path.cwd()
z = np.load(B / "rows_b20.npz")
out = subprocess.run(["ssh", "-o", "BatchMode=yes", "m5-max-host-MacBook.local", "ls /Volumes/Mover/model-work/kforge-prefix-b20/out_m5 /Volumes/Mover/model-work/kforge-prefix-b20/out_studio"], capture_output=True, text=True, check=True).stdout.split()
have = set(out) | {p.name for p in (B / "out_studio").iterdir()} | set((B / "out_studio/.moved_elsewhere").read_text().split() if (B / "out_studio/.moved_elsewhere").exists() else [])
ks = [l.strip() for l in open(B / "keys_studio.txt") if l.strip()]
allk = [l.strip() for l in open(B / "keys_all.txt") if l.strip()]
names = {k: entry_name(z["row_" + k]) for k in allk}
assigned = {names[k] for k in ks}
extra, seen = [], set()
for k in allk:
    n = names[k]
    if n in have or n in assigned or n in seen:
        continue
    extra.append(k); seen.add(n)
tmp = B / "keys_studio.txt.new"; tmp.write_text("\n".join(ks + extra) + "\n"); os.replace(tmp, B / "keys_studio.txt")
print(json.dumps({"event": "takeover", "studio_keys_added": len(extra)}))
PYX
  if ! pgrep -f '[p]roduce_loop.sh b20-studio' >/dev/null; then stop "Studio producer not running at takeover"; fi
else
  "$PYV" - >> "$LOG" 2>&1 <<'PYX' || stop "rebalance failed"
import os, shutil, subprocess, json
from pathlib import Path
B = Path.cwd()
free_gb = shutil.disk_usage(Path.home()).free / 1e9
done = set(open(B / "done_s.txt").read().split()) | set(open(B / "done_m.txt").read().split())
ks = [l.strip() for l in open(B / "keys_studio.txt") if l.strip()]
left = [k for k in ks if k not in done]
cap = max(0, int((free_gb - 20 - 3) / 0.15) - 12)
keep, move = left[:cap], left[cap:]
print(json.dumps({"event": "rebalance", "free_gb": round(free_gb, 1), "studio_left": len(left), "studio_keeps": len(keep), "to_m5": len(move)}))
if move:
    newk = [k for k in ks if k in done or k in set(keep)]
    tmp = B / "keys_studio.txt.new"; tmp.write_text("\n".join(newk) + "\n"); os.replace(tmp, B / "keys_studio.txt")
    (B / "keys_m5_extra.txt").write_text("\n".join(move) + "\n")
    subprocess.run(["rsync", "-a", str(B / "keys_m5_extra.txt"), "m5-max-host-MacBook.local:kforge-prefix/b20/"], check=True)
    subprocess.run(["ssh", "-o", "BatchMode=yes", "m5-max-host-MacBook.local",
                    "cd ~/kforge-prefix/b20 && cat keys_m5.txt keys_m5_extra.txt | awk 'NF && !s[$0]++' > keys_m5.txt.new && mv keys_m5.txt.new keys_m5.txt"], check=True)
PYX
fi
# ---- 4. decision + launch
FLAGS=""; OFF=""
[ "$TRIM" = 1 ] && FLAGS="$FLAGS --trim-tail"
[ "$STREAM" = 1 ] && FLAGS="$FLAGS --stream --stream-max-wait-h 12"
[ "$OFFP" = 1 ] && FLAGS="$FLAGS --offpath-reads"
if [ "$TRIM" = 1 ] && [ "$STREAM" = 1 ] && [ "$OFFP" = 1 ]; then
  mark B20_SPEEDUPS_READY "trim + streaming + off-path reads adopted:$FLAGS"
else
  r=""; [ "$TRIM" = 1 ] || r="${r}trim_"; [ "$STREAM" = 1 ] || r="${r}stream_"; [ "$OFFP" = 1 ] || r="${r}offpath_"
  mark "B20_SPEEDUPS_BLOCKED.${r%_}" "adopted:${FLAGS:- none}; failed or not adopted: ${r%_} (see B20_TRIM_TEST / B20_STREAM_TEST / B20_OFFPATH_TEST and full.log)"
fi
if [ -z "$FLAGS" ]; then log "no speedup adopted; b20_train.sh launches the full run as before"; exit 0; fi
grep -q 'direction check launched' "$CL/chain.log" || stop "b20_train.sh not at the cache wait; refusing to take over"
[ -e "$MK/B20_TRAIN_STARTED" ] && { log "full run already started by b20_train.sh; leaving it"; exit 0; }
pkill -f '[b]20_train.sh' || true
log "took over the full-run launch from b20_train.sh (flags:$FLAGS)"
if [ "$STREAM" = 0 ]; then while [ ! -e "$MK/B20_CACHE_DONE" ]; do [ -e "$MK/B20_STOP" ] && exit 1; sleep 300; done; fi
DSHA="$(sed -n 's/.*b20.rows.jsonl=\([0-9a-f]*\).*/\1/p' "$MK/B20_DATA_FROZEN" | head -1)"
LR="$(sed -n 's/.*lr_full=\([0-9e.-]*\).*/\1/p' "$MK/B20_PILOT_READ")"; [ -n "$LR" ] || stop "no lr in B20_PILOT_READ"
SPS="$(sed -n 's/.*med_step_s=\([0-9]*\).*/\1/p' "$MK/B20_PILOT_READ")"
VAR=B20-39-KV
COMMON="--pack $VIEW --entries $MV/out_studio,$MV/out_m5 --arm B20 --train-bindings $MV/train_bindings_b20.json --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt --s-ho $H/b20data/S_ho.json --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py --read-batch 2"
N=b20-main
CMD="cd $H/tree-b20full && export MLX_METAL_GPU_ARCH=applegpu_g16s && /bin/bash $H/adoption/r0_launch.sh $H/runs/$N.log -- tools/with_gpu_lock.sh $N -- $PYM tools/b20_r0_train.py $COMMON --data $H/b20data/b20.rows.jsonl --data-sha $DSHA --lr $LR --comp-wkv$FLAGS --init $H/runs/b20-pilot/init.safetensors --out $H/runs/$N"
ETA="$(awk -v s="${SPS:-460}" -v t="$TRIM" 'BEGIN { f = (t == 1) ? 0.96 : 1.0; printf "%.1f h of steps at the pilot median %s s/step", 224 * s * f / 3600, s }')"
if [ "$OFFP" = 1 ]; then
  nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' /bin/bash "$B/b20_reader_daemon.sh" "$N" > "$CL/reader_daemon.out" 2>&1 < /dev/null &
  log "reader daemon started pid $!"
fi
mark B20_TRAIN_STARTED "variant $VAR, lr $LR, flags '$FLAGS', 224 steps, ckpts 56/112/168/224 (judged 112), init = pilot draw; ETA $ETA"
rc=0; LAUNCH_LOGDIR="$CL" /bin/bash "$TRF/tools/launch_guarded.sh" "$N" "$H/runs/b20-guard-ref.json" "$CMD" >> "$CL/guarded-main.out" 2>&1 || rc=$?
grep -q 'guard attached' "$CL/guard-$N.out" 2>/dev/null || stop "main guard did not attach (rc $rc)"
mkdir -p "$K/runs/b20"; rsync -a --exclude ckpt --exclude ref "$M5:$H/runs/$N/" "$K/runs/b20/$N/" >> "$LOG" 2>&1 || true
[ "$rc" = 0 ] || stop "main exit $rc (see $H/runs/$N.log on the M5)"
mark B20_TRAIN_DONE "variant $VAR, flags '$FLAGS', 224 steps; ckpts on the M5 under $H/runs/$N/ckpt"
if [ "$OFFP" = 0 ]; then
  python3 - "$K/runs/b20/$N" > "$K/runs/b20/$N/heldout-summary.txt" <<'PYX' || true
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + "/heldout-step-*.json")):
    r = json.load(open(f)); tr, ho, dd = r["train"], r["heldout"], r["ddiff"]
    print(f.split("/")[-1], f"D_diff {dd['D_diff']:+.4f} p {dd['p_one_sided']:.3f} f+ {dd['f_plus_diff']:.3f} | D {ho['D']:+.4f} p {ho['p_signflip']:.3f} | "
          f"train D_diff {tr['train_D_diff']:+.4f} D {tr['train_D']:+.4f} zone {tr.get('dose_zone')} nll_drop {tr.get('masked_nll_drop')} | "
          f"dP_prose {r['style']['dP_prose']:+.4f} dP_code {r['style']['dP_code']:+.4f}")
PYX
  mark B20_HELDOUT "variant $VAR: $(tr '\n' ';' < "$K/runs/b20/$N/heldout-summary.txt" | cut -c1-900)"
fi
