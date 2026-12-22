#!/bin/bash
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
log "start pid $$ data sha $DSHA"
while [ ! -e "$MK/B20_PILOT_SUBSET_DONE" ]; do [ -e "$MK/B20_STOP" ] && exit 1; sleep 120; done
# coordinator 12:55 BLOCKER: the compwkv patch (selection-bug fix + comp_wkv) must be applied and its tests (real
# weights) + the B20 tests green before any pilot step; the tree is synced to the M5 only after this check
RT="$K/runs/b20-chain/compwkv_realtests_b20tree.log"
while ! grep -q '^rc=' "$RT" 2>/dev/null; do [ -e "$MK/B20_STOP" ] && exit 1; sleep 60; done
grep -q '^rc=0 ' "$RT" || stop "patched-tree tests failed: $(tail -1 "$RT")"
grep -q 'skipped' "$RT" && grep -E '^SKIPPED' "$RT" | grep -q test_comp_wkv && stop "real-weight comp_wkv tests were skipped (see $RT)"
grep -q 'compwkv patch' "$TR/tools/b20_r0_train.py" 2>/dev/null || grep -q '_comp_for' "$TR/tools/b20_r0_train.py" || stop "b20 tree is not patched"
log "patched tree verified: $(grep -E 'passed|failed' "$RT" | tail -1)"
# ---- stage on the M5
$S "mkdir -p $H/b20data $H/tree-b20" || stop "m5 mkdir"
rsync -a --exclude .git --exclude .venv --exclude runs --exclude 'bench/out' "$TR/" "$M5:$H/tree-b20/" >> "$LOG" 2>&1 || stop "trainer sync"
rsync -a "$K/data/round1/b20/b20.rows.jsonl" "$K/data/round1/b20/b20.rows.jsonl.meta.json" "$K/data/round1/S_ho.json" \
      "$K/data/round1/b20/b20-pilot.rows.jsonl" "$K/data/round1/b20/b20-pilot.rows.jsonl.meta.json" \
      "$K/tools/round1/ddiff_probe.py" "$M5:$H/b20data/" >> "$LOG" 2>&1 || stop "data sync"
got="$($S "shasum -a 256 $H/b20data/b20.rows.jsonl | cut -c1-64")"
[ "$got" = "$DSHA" ] || stop "data sha on the M5 $got != frozen $DSHA"
PSHA="$(cut -c1-64 "$K/data/round1/b20/b20-pilot.sha256")"  # the 64 pilot groups (only they are cached at pilot time)
got="$($S "shasum -a 256 $H/b20data/b20-pilot.rows.jsonl | cut -c1-64")"
[ "$got" = "$PSHA" ] || stop "pilot data sha on the M5 $got != $PSHA"
bindings() {  # allowed (producer, binding) list from the boundary-20 entries on Mover
  $S "$PYM - <<'PYX'
import json
from pathlib import Path
R = Path('$MV'); out = []
for d, name in (('out_studio', 'apple-m1-ultra-b20'), ('out_m5', 'apple-m5-max-b20')):
    for f in (R / d).glob('*/entry.json'):
        e = json.loads(f.read_text())
        if not any(x['producer'] == e['producer'] and x['binding_sha256'] == e['binding_sha256'] for x in out):
            out.append({'producer': e['producer'], 'binding_sha256': e['binding_sha256'], 'class_dir': name})
json.dump(out, open('$MV/train_bindings_b20.json', 'w'), indent=1); print(len(out), 'bindings')
PYX"
}
bindings >> "$LOG" 2>&1 || stop "bindings"
echo '{"step_time_limit_s": 3600}' > /tmp/b20-guard-ref.json; rsync -a /tmp/b20-guard-ref.json "$M5:$H/runs/b20-guard-ref.json" >> "$LOG" 2>&1 || stop "guard ref"
COMMON="--pack $VIEW --entries $MV/out_studio,$MV/out_m5 --arm B20 --train-bindings $MV/train_bindings_b20.json --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt --s-ho $H/b20data/S_ho.json --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py --read-batch 2"
# ---- GPU smoke on the M5 (layer-20 state, 3-row step-0 check, batched parity, one step on 2 groups)
$S "trap '' HUP; cd $H/tree-b20 && MLX_METAL_GPU_ARCH=applegpu_g16s PY=$PYM PACK=$VIEW ENTRIES=$MV/out_studio,$MV/out_m5 DATA=$H/b20data/b20-pilot.rows.jsonl DATA_SHA=$PSHA HELDOUT=$H/r0data-frozen/round0.rows.jsonl HELDOUT_GROUPS=$H/r0data-frozen/round0b-offline-heldout-groups.txt S_HO=$H/b20data/S_ho.json BINDINGS=$MV/train_bindings_b20.json DDIFF=$H/b20data/ddiff_probe.py OUT=$H/runs/b20-smoke /bin/bash tools/b20_smoke.sh" > "$CL/smoke.out" 2>&1 || stop "GPU smoke failed (see $CL/smoke.out)"
rsync -a "$M5:$H/runs/b20-smoke/" "$CL/smoke/" >> "$LOG" 2>&1 || true
python3 - "$CL/smoke/train/log.jsonl" >> "$LOG" 2>&1 <<'PYX' || stop "smoke step record missing or over limits"
import json, sys
L = [json.loads(l) for l in open(sys.argv[1])]
st = [r for r in L if r.get("event") == "step"]
assert st, "no step record"
r = st[0]; print("SMOKE step", {k: r.get(k) for k in ("t_step_s", "peak_gb", "masked_tokens", "tokens", "loss", "grad_norm")})
assert r["t_step_s"] <= 1800 and r["peak_gb"] <= 110, "smoke step over the G2 limits"
PYX
mark B20_SMOKE_OK "$(tail -1 "$LOG")"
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
LR="$(echo "$read_line" | sed -n 's/.*lr_full=\([0-9e.-]*\).*/\1/p')"
# ---- full run: needs every row cached (the loader refuses rows without entries)
while [ ! -e "$MK/B20_CACHE_DONE" ]; do [ -e "$MK/B20_STOP" ] && exit 1; sleep 300; done
bindings >> "$LOG" 2>&1 || stop "bindings (full)"
# variant (coordinator 12:20, PLAN_B20 section 11): comp_wkv at L20 only if SV_COMPWKV_READY exists at launch AND the
# b20 trainer exposes it (layer 20 must be live + the shared-KV VJP); else the 8 loadable sites = B20-39-Q. No waiting.
VAR=B20-39-Q; KVARG=""
if [ -e "$MK/SV_COMPWKV_READY" ]; then
  if $S "cd $H/tree-b20 && $PYM tools/b20_r0_train.py --help 2>/dev/null | grep -q -- '--comp-wkv'"; then
    VAR=B20-39-KV; KVARG="--comp-wkv"
  else
    log "SV_COMPWKV_READY present but the b20 trainer has no --comp-wkv (layer 20 frozen spec forward): launching B20-39-Q"
  fi
fi
N=b20-main
CMD="cd $H/tree-b20 && export MLX_METAL_GPU_ARCH=applegpu_g16s && /bin/bash $H/adoption/r0_launch.sh $H/runs/$N.log -- tools/with_gpu_lock.sh $N -- $PYM tools/b20_r0_train.py $COMMON --data $H/b20data/b20.rows.jsonl --data-sha $DSHA --lr $LR $KVARG --init $H/runs/b20-pilot/init.safetensors --out $H/runs/$N"
mark B20_TRAIN_STARTED "variant $VAR, lr $LR, 224 steps, ckpts 56/112/168/224 (judged 112), init = pilot draw"
rc=0; LAUNCH_LOGDIR="$CL" /bin/bash "$TR/tools/launch_guarded.sh" "$N" "$H/runs/b20-guard-ref.json" "$CMD" >> "$CL/guarded-main.out" 2>&1 || rc=$?
grep -q 'guard attached' "$CL/guard-$N.out" 2>/dev/null || stop "main guard did not attach (rc $rc)"
rsync -a --exclude ckpt --exclude ref "$M5:$H/runs/$N/" "$K/runs/b20/$N/" >> "$LOG" 2>&1 || true
[ "$rc" = 0 ] || stop "main exit $rc (see $H/runs/$N.log on the M5)"
mark B20_TRAIN_DONE "variant $VAR, 224 steps; ckpts on the M5 under $H/runs/$N/ckpt; reads copied to $K/runs/b20/$N"
python3 - "$K/runs/b20/$N" > "$K/runs/b20/$N/heldout-summary.txt" <<'PYX' || true
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + "/heldout-step-*.json")):
    r = json.load(open(f)); tr, ho, dd = r["train"], r["heldout"], r["ddiff"]
    print(f.split("/")[-1], f"D_diff {dd['D_diff']:+.4f} p {dd['p_one_sided']:.3f} f+ {dd['f_plus_diff']:.3f} | D {ho['D']:+.4f} p {ho['p_signflip']:.3f} | "
          f"train D_diff {tr['train_D_diff']:+.4f} D {tr['train_D']:+.4f} zone {tr.get('dose_zone')} nll_drop {tr.get('masked_nll_drop')} | "
          f"dP_prose {r['style']['dP_prose']:+.4f} dP_code {r['style']['dP_code']:+.4f}")
PYX
mark B20_HELDOUT "variant $VAR: $(cat "$K/runs/b20/$N/heldout-summary.txt" | tr '\n' ';' | cut -c1-900)"
