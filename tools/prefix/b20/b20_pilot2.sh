#!/bin/bash
# PILOT RELAUNCH (2026-11-04 ~19:40): the first pilot never started: its gpu-lock wait behind an M5 producer group
# (~20 min) outlasted the run guard's 300 s attach timeout, the guard stopped the wrapper and b20_train.sh wrote
# B20_STOP (no training step ran; nothing on disk but two launch logs, moved aside). Identical pilot (same tree, data,
# args, out dir) with GUARD_ATTACH_S=3600; then the same pre-registered pilot read, B20_PILOT_READ and the
# non-blocking direction check as b20_train.sh. Smoke already passed (B20_SMOKE_OK).
# B20 training chain (Studio side, DETACHED; PLAN_B20 section 10). Waits for B20_PILOT_SUBSET_DONE, stages the b20
# trainer tree + data on the M5, builds the entry bindings, runs the GPU smoke (layer-20 state, 1 step), the 16-step
# PILOT at lr 3e-4 (guarded), evaluates the pre-registered pilot read -> B20_PILOT_READ, then (GO) waits for
# B20_CACHE_DONE and launches the full 224-step run (guarded) -> B20_TRAIN_DONE / B20_HELDOUT. B20_STOP on failure.
# Never kills other jobs; never deletes.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
B="$HOME/experiments/mlx-stq-trainer-cache/prefix-work/b20"; cd "$B"
TR="$HOME/experiments/mlx-stq-trainer-b20"
H=~/kforge-mlxtrainer; M5=m5-max-host-MacBook.local
S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
MV=/Volumes/Mover/model-work/kforge-prefix-b20
VIEW=~/experiments/mlx-stq-trainer-cache/prefix-work/view
PYM="$H/.venv/bin/python"
CL="$K/runs/b20-chain"; mkdir -p "$CL"; LOG="$CL/chain.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
stop() { mark B20_STOP "$*"; exit 1; }
DSHA="$(sed -n 's/.*b20.rows.jsonl=\([0-9a-f]*\).*/\1/p' "$MK/B20_DATA_FROZEN")"
[ -n "$DSHA" ] || stop "B20_DATA_FROZEN has no rows sha"
log "start pilot2 pid $$"
export GUARD_ATTACH_S=3600
PSHA="$(cut -c1-64 "$K/data/round1/b20/b20-pilot.sha256")"  # the 64 pilot groups (only they are cached at pilot time)
COMMON="--pack $VIEW --entries $MV/out_studio,$MV/out_m5 --arm B20 --train-bindings $MV/train_bindings_b20.json --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt --s-ho $H/b20data/S_ho.json --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py --read-batch 2"
# ---- PILOT (16 steps, lr 3e-4, guarded)
N=b20-pilot
CMD="cd $H/tree-b20 && export MLX_METAL_GPU_ARCH=applegpu_g16s && /bin/bash $H/adoption/r0_launch.sh $H/runs/$N.log -- tools/with_gpu_lock.sh $N -- $PYM tools/b20_r0_train.py $COMMON --data $H/b20data/b20-pilot.rows.jsonl --data-sha $PSHA --lr 3e-4 --comp-wkv --pilot --out $H/runs/$N"
rc=0; LAUNCH_LOGDIR="$CL" /bin/bash "$TR/tools/launch_guarded.sh" "$N" "$H/runs/b20-guard-ref.json" "$CMD" >> "$CL/guarded-pilot.out" 2>&1 || rc=$?
grep -q 'guard attached' "$CL/guard-$N.out" 2>/dev/null || stop "pilot guard did not attach (rc $rc)"
mkdir -p "$K/runs/b20"; rsync -a --exclude ckpt --exclude ref "$M5:$H/runs/$N/" "$K/runs/b20/$N/" >> "$LOG" 2>&1 || true
[ "$rc" = 0 ] || stop "pilot exit $rc (see $H/runs/$N.log on the M5; copy under $K/runs/b20/$N)"
# ---- pilot read (pre-registered thresholds, PLAN_B20 section 10)
read_line="$(python3 - "$K/runs/b20/$N" <<'PYX'
import json, sys, math
from pathlib import Path
d = Path(sys.argv[1])
L = [json.loads(l) for l in open(d / "log.jsonl")]
st = [r for r in L if r.get("event") == "step"]
stops = [r for r in L if r.get("event") in ("stop", "power_stop")]
rd = json.load(open(d / "heldout-step-000016.json"))
tr, ho, dd = rd["train"], rd["heldout"], rd["ddiff"]
ts = sorted(r["t_step_s"] for r in st); med_t = ts[len(ts) // 2]
peak = max(r["peak_gb"] for r in st)
gn = [r["grad_norm"] for r in st]; gmed = sorted(gn[1:])[len(gn[1:]) // 2] if len(gn) > 1 else gn[0]
spike = max(gn) > 20 * gmed
finite = all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in st)
drop = tr["masked_nll_drop"]; tdd = tr["train_D_diff"]
a = finite and not stops and med_t <= 900 and peak <= 100
b = drop >= 0.004
c = tdd > 0
broken = (not finite) or bool(stops) or drop <= 0
stable = finite and not spike and not stops
lr = "3e-4" if stable else "1e-4"
verdict = "FAIL-BROKEN" if broken else ("PASS" if (a and b and c) else "GO-WEAK")
print(f"{verdict} lr_full={lr} steps={len(st)} med_step_s={med_t:.0f} peak_gb={peak:.1f} grad_spike={spike} "
      f"masked_nll_drop={drop:+.4f} (>=0.004:{b}) train_D_diff={tdd:+.4f} (>0:{c}) train_D={tr['train_D']:+.4f} "
      f"dose_zone={tr.get('dose_zone')} heldout_D_diff={dd['D_diff']:+.4f} p={dd['p_one_sided']:.3f} "
      f"heldout_D={ho['D']:+.4f} p={ho['p_signflip']:.3f} dP_prose={rd['style']['dP_prose']:+.4f} dP_code={rd['style']['dP_code']:+.4f}")
PYX
)" || stop "pilot read failed to evaluate"
mark B20_PILOT_READ "$read_line"
# direction check (coordinator 12:55): sushi vs trainer on the step-16 adapter, one Studio lock window, non-blocking
mkdir -p "$K/runs/b20/adapters"
rsync -a "$M5:$H/runs/b20-pilot/ckpt/step-000016/adapter/" "$K/runs/b20/adapters/pilot-s16/" >> "$LOG" 2>&1 \
  && [ -x "$K/tools/b20_direction/run.sh" ] \
  && B20_DEADLINE_MIN=30 nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' /bin/bash "$K/tools/b20_direction/run.sh" "$K/runs/b20/adapters/pilot-s16" pilot-s16 > "$CL/direction-pilot-s16.out" 2>&1 < /dev/null &
log "direction check launched (non-blocking) for pilot-s16"
case "$read_line" in FAIL-BROKEN*) stop "pilot clearly broken: $read_line" ;; esac
