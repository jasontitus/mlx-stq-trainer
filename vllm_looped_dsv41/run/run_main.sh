#!/bin/bash
# Main 4xH200 run (pod side), unattended. Phases, each logged to /workspace/main.log; DONE gets the exit status on ANY
# exit (an integer, written atomically; 143/130/129 on TERM/INT/HUP; a status that skipped finish() is kept, 99 when it
# was 0). Results under /workspace/main/results (the M5 launcher copies them every few minutes).
#   P0 preflight (driver >= 580, 4 GPUs, disk)      P1 install (uv, vllm 0.34.0 cu130, plugin)
#   P2 download the official checkpoint (pinned revision) to local NVMe, sizes checked against the HF listing
#   P3 stock server (plugin, no export): held-out NLL on pilot-val / evalset-code / evalset-agent
#   P4 until the B export arrives (/workspace/exports/READY): stock LiveCodeBench calibration (hard80, seed 42); once
#      the calibration is over, at most EXPORT_WAIT_MIN (30) idle minutes more, then give up (rc 7)
#   P5 loop server (export, T=2, LoopCD off): the same NLL sets -> GATE (fail = stop, rc 10)
#   P6 LiveCodeBench hard80 x seeds 42..45, DeepInfra's settings (effort high, 32768, temperature 1, top_p 1)
# Expects (pushed by the launcher): /workspace/main/{plugin,lcb,items/{pilot-val,evalset-code,evalset-agent}},
# /workspace/main/lcb/{lcb_eval.py,hard80.jsonl,hard80.txt}; later /workspace/exports/<name>/ + READY (name inside).
# The PID file is written HERE (the launcher waits for it), after clearing a stale DONE/PID from an earlier attempt and
# cancelling an earlier run's collector deadline. On exit every process the job started (servers, clients) is killed.
# MAIN_DIR / MAIN_LOG / EXPORTS_DIR / MODEL_DIR override the paths (local tests only).
set -uo pipefail
W=${MAIN_DIR:-/workspace/main}
log() { echo "$(date '+%F %T') [main] $*"; }
# ---- job lifecycle: BEGIN (identical in probe/run_probe.sh and run/run_main.sh; tested by cloud/harness/t_joblib.sh)
FINISHED=0; TICK=; SPID=; TEE_PID=
mt() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }
write_done() { echo "$1" > $W/DONE.tmp && mv -f $W/DONE.tmp $W/DONE; }
finish() { FINISHED=1; write_done "$1"; log "done rc=$1"; exit "$1"; }
# run a long step in the background and wait for it: a TERM/INT/HUP then interrupts the wait at once (a foreground
# command would hold the trap until it ends), and the EXIT trap kills the step
bgwait() { "$@" & wait $!; }
# every process this job started: descendants of this shell, plus the rest of its process group when it leads one
# (setsid on the pod: catches servers' orphaned workers too); never this shell or its log tee. TERM, KILL after 10 s.
kill_job_tree() {
  local pg pids alive p i
  pg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
  pids=$(ps -eo pid=,ppid=,pgid= 2>/dev/null | awk -v me=$$ -v pg="$pg" -v tee="${TEE_PID:-0}" '
    { pp[$1] = $2; g[$1] = $3 }
    END { for (p in pp) { if (p == me || p == tee) continue
            x = p; d = 0; while ((x in pp) && x != me && x > 1 && d < 64) { x = pp[x]; d++ }
            if (x == me || (pg == me && g[p] == me)) print p } }')
  [ -n "$pids" ] || return 0
  kill -TERM $pids 2>/dev/null
  for i in 1 2 3 4 5 6 7 8 9 10; do
    alive=; for p in $pids; do kill -0 $p 2>/dev/null && alive="$alive $p"; done
    [ -n "$alive" ] || return 0
    sleep 1
  done
  kill -KILL $alive 2>/dev/null; log "killed leftover job processes:$alive"
}
# After the job ends, a detached deadline removes the pod if it still exists COLLECT_DEADLINE_S (15 min) later, i.e.
# nobody collected + deleted it (the Mac may be asleep); a normal delete kills it with the pod. It removes nothing if a
# NEWER run started on this pod meanwhile (PID or DONE changed), and a newer run cancels it at its start (pid file).
collector_deadline() {
  local pidc sig
  pidc=$(cat $W/PID 2>/dev/null); sig="$(mt $W/DONE):$(cat $W/DONE 2>/dev/null)"
  setsid nohup bash -c '
    L=$1; D=$2; W=$3; PIDC=$4; SIG=$5
    echo $$ > $W/collector_deadline.pid
    log() { echo "$(date "+%F %T") [collector-deadline] $*" >> $L; }
    mt() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }
    if [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; then  # an ssh-started job may lack the pod env
      while IFS= read -r kv; do case $kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export "$kv" ;; esac
      done < <(tr "\0" "\n" < /proc/1/environ 2>/dev/null)
    fi
    log "armed (pid $$): remove the pod in $D s unless it is deleted first or a newer run starts; runpodctl $(command -v runpodctl || echo MISSING); RUNPOD_POD_ID ${RUNPOD_POD_ID:-MISSING}"
    sleep $D
    if [ "$(cat $W/PID 2>/dev/null)" != "$PIDC" ] || [ "$(mt $W/DONE):$(cat $W/DONE 2>/dev/null)" != "$SIG" ]; then
      log "a newer run started on this pod (PID/DONE changed): NOT removing it"; exit 0
    fi
    if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
      log "the pod still exists $D s after the job ended: runpodctl remove pod $RUNPOD_POD_ID"
      runpodctl remove pod "$RUNPOD_POD_ID" >> $L 2>&1; log "runpodctl rc=$?"
    else
      log "the pod still exists $D s after the job ended, but runpodctl or RUNPOD_POD_ID is missing: cannot remove it"
    fi' collector-deadline $W/collector_deadline.log ${COLLECT_DEADLINE_S:-900} $W "$pidc" "$sig" >/dev/null 2>&1 </dev/null &
  log "collector deadline armed: pod removal in ${COLLECT_DEADLINE_S:-900} s unless deleted first ($W/collector_deadline.log)"
}
cancel_previous_deadline() {  # an earlier run's deadline must never remove the pod under this run
  local op; op=$(cat $W/collector_deadline.pid 2>/dev/null)
  if [[ $op =~ ^[0-9]+$ ]] && ps -o command= -p $op 2>/dev/null | grep -q collector-deadline; then
    kill $op 2>/dev/null; sleep 1; kill -0 $op 2>/dev/null && kill -KILL $op 2>/dev/null
    kill -0 $op 2>/dev/null && log "COULD NOT cancel an earlier run's collector deadline (pid $op)" \
      || log "cancelled an earlier run's collector deadline (pid $op)"
  fi
  rm -f $W/collector_deadline.pid
}
# ANY exit writes DONE: finish() its rc; a signal 143/130/129 (via finish); anything else (set -u, a bare exit) its own
# non-zero status, 99 if that was 0. Then the job's processes are killed and the collector deadline armed.
on_exit() {
  local rc=$?
  trap ':' TERM INT HUP  # a no-op handler, not an ignore: the collector deadline forked below must stay killable
  if [ "$FINISHED" != 1 ]; then
    [ "$rc" != 0 ] || rc=99
    write_done $rc; log "exited rc=$rc without finish (DONE=$rc)"
  fi
  [ -z "$TICK" ] || kill $TICK 2>/dev/null
  kill_job_tree
  collector_deadline
}
arm_traps() {
  trap on_exit EXIT
  trap 'log "got SIGTERM"; finish 143' TERM
  trap 'log "got SIGINT"; finish 130' INT
  trap 'log "got SIGHUP"; finish 129' HUP
}
# progress <label> <path>... -- <cmd...>: run a long, quiet step with a log line every 30 s while <paths> keep changing
# (silent once they stop changing for 10 min, so a hung step still looks stalled to the supervisor)
progress() {
  local label=$1; shift; local paths=(); while [ "$1" != "--" ]; do paths+=("$1"); shift; done; shift
  ( t0=$(date +%s); last=; still=0
    while sleep 30; do
      kb=$(du -sk "${paths[@]}" 2>/dev/null | awk '{s += $1} END {print s + 0}')
      if [ "$kb" != "$last" ]; then last=$kb; still=0; else still=$((still + 30)); fi
      [ $still -lt 600 ] && log "$label: $(( $(date +%s) - t0 )) s, $((kb / 1024)) MB"
    done ) & TICK=$!
  "$@" & local cp=$!; wait $cp; local rc=$?
  kill $TICK 2>/dev/null; wait $TICK 2>/dev/null; TICK=
  return $rc
}
# ---- job lifecycle: END
mkdir -p $W
rm -f $W/DONE $W/DONE.tmp $W/PID  # a DONE from a previous attempt must not count
echo $$ > $W/PID
R=$W/results; M=${MODEL_DIR:-/workspace/model}; X=${EXPORTS_DIR:-/workspace/exports}; mkdir -p $R; cd $W
exec > >(tee -a ${MAIN_LOG:-/workspace/main.log}) 2>&1; TEE_PID=$!
arm_traps
cancel_previous_deadline
EXPORT_WAIT_MIN=${EXPORT_WAIT_MIN:-30}
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1017; REV=08c8657f02291e11b6f6b63e0e16014f8e748518
GATE_PILOT_REL=${GATE_PILOT_REL:--0.05}; GATE_CODE_REL=${GATE_CODE_REL:-0.01}

log "P0 preflight; $(timeout 20 nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1)"
drv=$(timeout 20 nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[[ $drv =~ ^[0-9]+$ ]] && [ "$drv" -ge 580 ] || { log "driver '$drv' < 580 (or nvidia-smi failed)"; finish 2; }
ng=$(timeout 20 nvidia-smi -L | wc -l); [ "$ng" -ge 4 ] || { log "$ng GPUs < 4"; finish 2; }
free_gb=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "$free_gb" -ge 600 ] || { log "disk ${free_gb}G < 600G"; finish 2; }
# the grader refuses to run generated code without a sandbox: learn that here, not after the download and two servers
if grep -q -- --check-sandbox $W/lcb/lcb_eval.py; then
  python3 $W/lcb/lcb_eval.py --check-sandbox || { log "no sandbox for the generated code (see above)"; finish 2; }
fi
log "host RAM $(free -g | awk '/Mem:/ {print $2}') GB, disk ${free_gb} GB, $ng GPUs"

log "P1 install"
UV=
for how in venv uvseed script; do
  case $how in
    venv)   python3 -m venv $W/uvenv >/dev/null 2>&1 && bgwait $W/uvenv/bin/pip install -q -U uv && UV=$W/uvenv/bin/uv ;;
    uvseed) command -v uv >/dev/null && uv venv -q --seed $W/uvenv2 && bgwait $W/uvenv2/bin/pip install -q -U uv && UV=$W/uvenv2/bin/uv ;;
    script) curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$W/uvbin UV_NO_MODIFY_PATH=1 sh >/dev/null && UV=$W/uvbin/uv ;;
  esac
  [ -n "$UV" ] && $UV --version && break
  log "uv via $how failed"; UV=
done
[ -n "$UV" ] || finish 3
[ -x $W/venv/bin/python ] || $UV venv -q -p 3.12 $W/venv
. $W/venv/bin/activate
UVC=${UV_CACHE_DIR:-$HOME/.cache/uv}
progress "installing vllm" $W/venv $UVC -- $UV pip install "vllm==0.34.0" --torch-backend=cu130 \
  || progress "installing vllm (cu130 index)" $W/venv $UVC -- $UV pip install "vllm==0.34.0" \
       --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple \
       --index-strategy unsafe-best-match || finish 3
progress "installing the plugin" $W/venv $UVC -- $UV pip install -e $W/plugin "huggingface_hub[hf_xet]" || finish 3
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
python -c "from vllm.platforms import current_platform as p; import vllm._C_stable_libtorch; print('platform', p.device_name)" \
  || { log "vLLM CUDA extension does not import"; finish 3; }
# NVRTC: vLLM's JIT kernels dlopen libnvrtc-builtins.so.13.0, which lives in the venv's nvidia/ wheels and is not on the
# loader path (2026-11-28 probe: "nvrtc: error: failed to open libnvrtc-builtins.so.13.0"). Find it (install the
# cu13 NVRTC wheel if absent), export its dir, and dlopen it now so a miss fails here, not at server start.
nvrtc_dir() { python - <<'PYN'
import glob, os, site
for sp in site.getsitepackages():
    hits = sorted(glob.glob(os.path.join(sp, "nvidia", "**", "libnvrtc-builtins.so.13*"), recursive=True))
    if hits:
        print(os.path.dirname(hits[0])); break
PYN
}
NVRTC_DIR=$(nvrtc_dir)
[ -n "$NVRTC_DIR" ] || { $UV pip install "nvidia-cuda-nvrtc>=13.0,<14"; NVRTC_DIR=$(nvrtc_dir); }
[ -n "$NVRTC_DIR" ] || { log "libnvrtc-builtins.so.13 not found in the venv"; finish 3; }
export LD_LIBRARY_PATH=$NVRTC_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# DeepGEMM / deep_jit JIT-compiles with nvcc and needs >= 12.9 (2026-11-28 probe: "NVCC version must be at least 12.9"
# on the cu12.8 image). The launchers use a CUDA 13.0 image; verify the toolkit before any server starts.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; export PATH=$CUDA_HOME/bin:$PATH
nv=$(nvcc --version 2>/dev/null | grep -o 'release [0-9]*\.[0-9]*' | awk '{print $2}')
log "nvcc ${nv:-missing} at $CUDA_HOME"
python3 -c "import sys; v=tuple(int(x) for x in '${nv:-0.0}'.split('.')); sys.exit(0 if v >= (12, 9) else 1)" \
  || { log "nvcc ${nv:-missing} < 12.9: DeepGEMM JIT will fail; wrong image"; finish 3; }
python -c "import ctypes, glob; [ctypes.CDLL(f) for f in sorted(glob.glob('$NVRTC_DIR/libnvrtc*.so*'))]; print('nvrtc ok: $NVRTC_DIR')" \
  || { log "NVRTC libraries do not load"; finish 3; }

log "P2 download $REPO@$REV"
if [ ! -f $M/.complete ]; then
  mkdir -p $M
  progress "downloading $REPO" $M -- env HF_XET_HIGH_PERFORMANCE=1 hf download $REPO --revision $REV --local-dir $M \
    --max-workers 32 || finish 4
  python - <<PY || finish 4
import json, os, urllib.request
api = json.load(urllib.request.urlopen("https://huggingface.co/api/models/$REPO/revision/$REV?blobs=true"))
bad = [(s["rfilename"], s.get("size"), os.path.getsize(os.path.join("$M", s["rfilename"])) if os.path.exists(os.path.join("$M", s["rfilename"])) else None)
       for s in api["siblings"] if s.get("size") is not None]
bad = [b for b in bad if b[1] != b[2]]
print("files", len(api["siblings"]), "size mismatches", bad[:5])
raise SystemExit(1 if bad else 0)
PY
  touch $M/.complete
fi
log "P2 done: $(du -sh $M | cut -f1)"

COMMON=(--tensor-parallel-size 4 --enforce-eager --no-swa-bounded-replay --no-enable-prefix-caching
        --engram-config '{"cpu_offload":true}' --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41
        --kv-cache-dtype fp8 --max-model-len 36864 --max-num-seqs 64 --gpu-memory-utilization 0.90
        --compilation-config '{"fast_moe_cold_start": false}' --served-model-name dsv41 --port 8000)
export VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
SPID=
start_server() {  # name, env...
  local name=$1; shift
  log "server $name: starting"
  env "$@" vllm serve $M "${COMMON[@]}" > $W/serve_$name.log 2>&1 & SPID=$!
  echo $SPID > $W/SERVER_PID
  for i in $(seq 1 3600); do curl -sf localhost:8000/health >/dev/null && { log "server $name: ready after ${i}s"; return 0; }
    kill -0 $SPID 2>/dev/null || { log "server $name died"; tail -30 $W/serve_$name.log; return 1; }; sleep 1; done
  log "server $name: not ready in 1h"; return 1
}
stop_server() {
  if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then
    kill "$SPID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
    kill -0 "$SPID" 2>/dev/null && kill -KILL "$SPID" 2>/dev/null
    wait "$SPID" 2>/dev/null
  fi
  SPID=; sleep 5
}
NLL="python $W/plugin/tools/vllm_nll.py"
score_sets() {  # arm, spec
  for s in pilot-val evalset-code evalset-agent; do
    c=16; [ $s = evalset-agent ] && c=4
    bgwait $NLL score --model dsv41 --items $W/items/$s/items.jsonl --arm $1 --spec "$2" --out $R/nll --concurrency $c \
      || log "nll $1 $s: some items failed (see errors file)"
  done
}
LCB() {  # arm, seed, out; only in the background ("LCB ... &"): exec makes $! the client itself, so a kill ends it
  exec python $W/lcb/lcb_eval.py --server http://127.0.0.1:8000 --model dsv41 --problems $W/lcb/hard80.jsonl \
    --ids $W/lcb/hard80.txt --arm $1 --seed $2 --effort high --max-tokens 32768 --temperature 1.0 --top-p 1.0 \
    --concurrency 16 --out $3
}

log "P3 stock server + held-out NLL"
start_server stock || finish 5
score_sets stock "official $REPO@$REV via vllm 0.34 plugin, no export (stock), TP4 eager"

# P4: wait for $X/READY (the launcher ships the export once the training's validation passes) while the stock
# calibration ($CAL, background) runs; once it is over, wait at most EXPORT_WAIT_MIN more idle minutes, then give up
# (finish 7). The idle wait logs "waiting for the export" every 5 min: a declared, BOUNDED wait (log growth is what
# the supervisor counts as progress, so without these lines it would delete the pod as stalled after ~13 min with
# the GPUs idle); the launcher alerts on these lines and has its own deadline (SHIP_MAX_MIN, exit 86).
wait_for_export() {
  local idle_t0= last_note=0 now ms=${MIN_S:-60}
  while [ ! -s "$X/READY" ]; do
    if [ -n "$CAL" ] && ! kill -0 $CAL 2>/dev/null; then log "stock calibration finished before the export arrived"; CAL=; fi
    if [ -z "$CAL" ]; then
      now=$(date +%s); [ -n "$idle_t0" ] || idle_t0=$now
      if [ $(( now - idle_t0 )) -ge $(( EXPORT_WAIT_MIN * ms )) ]; then
        log "no export after $EXPORT_WAIT_MIN idle min: giving up (rc 7)"; finish 7
      fi
      if [ $(( now - last_note )) -ge $(( 5 * ms )) ]; then
        log "waiting for the export: $(( (now - idle_t0) / ms )) of $EXPORT_WAIT_MIN idle min"; last_note=$now
      fi
    fi
    bgwait sleep ${EXPORT_POLL_S:-20}
  done
}
log "P4 waiting for the export; stock LiveCodeBench calibration meanwhile (then at most $EXPORT_WAIT_MIN idle min)"
LCB vllm-stock 42 $R/lcb-stock-s42 > $W/lcb_stock.log 2>&1 & CAL=$!
wait_for_export
[ -z "$CAL" ] || { kill $CAL 2>/dev/null; wait $CAL 2>/dev/null; }
EXP="$X/$(head -n1 "$X/READY" | tr -d '\r')"
log "export $EXP arrived"
stop_server

log "P5 loop server (T=2, LoopCD off) + held-out NLL + gate"
# LoopCD OFF (2026-11-28 design review: at T=2 ref=first it extrapolates the adapter, not the loop, and hurt thinking)
start_server loop "VLLM_LOOPED_DSV41_EXPORT=$EXP" VLLM_LOOPED_DSV41_DEPTH=2 || finish 6
grep -m1 "looped DSV4.1" $W/serve_loop.log || { log "loop not installed in the server"; finish 6; }
score_sets loop "$EXP T=2 no LoopCD on official $REPO@$REV, TP4 eager"
for s in pilot-val evalset-code evalset-agent; do
  $NLL compare --out $R/nll --base stock --arm loop --items $W/items/$s/items.jsonl > $R/compare_$s.json || true
done
python - <<PY || finish 10
import json
def g(s):
    return json.load(open("$R/compare_" + s + ".json"))["groups"]["all"]
pv, code = g("pilot-val"), g("evalset-code")
ok = pv["rel"] <= $GATE_PILOT_REL and pv["sign_p"] <= 0.05 and code["rel"] <= $GATE_CODE_REL
print("GATE", "PASS" if ok else "FAIL", "pilot-val rel %.4f (wins %d / losses %d, p %.3g), code rel %.4f"
      % (pv["rel"], pv["wins"], pv["losses"], pv["sign_p"], code["rel"]))
raise SystemExit(0 if ok else 1)
PY

log "P6 LiveCodeBench hard80 x 4 seeds (loop)"
pids=()
for s in 42 43 44 45; do LCB loop-b $s $R/lcb-loop-s$s > $W/lcb_loop_s$s.log 2>&1 & pids+=($!); done
p6_bad=0
for p in "${pids[@]}"; do wait "$p" || p6_bad=1; done
stop_server
[ "$p6_bad" = 0 ] || { log "P6 LiveCodeBench seed failed"; finish 11; }
finish 0
