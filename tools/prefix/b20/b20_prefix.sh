#!/bin/bash
# B20 boundary-20 prefix cache (Studio side, DETACHED; PLAN_B20 section 10). Order: wait B20_DATA_FROZEN + CT_CACHE_DONE
# -> ship rows/keys/driver to the M5 -> sidecars on the M5 (CPU) -> rsync sidecars here -> SMOKE: the same 3 rows on
# both hosts (gpu-lock each) -> compare -> B20_PRODUCER_EQ (PASS/FAIL marker; FAIL = Studio-only production) -> bulk
# loops on both hosts, pilot keys first -> markers B20_CACHE_PILOT / B20_CACHE_DONE. Never kills, never deletes.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"
W="$HOME/experiments/mlx-stq-trainer-cache/prefix-work"; B="$W/b20"; cd "$B"
MK="$K/runs/r1-markers"; D="$K/data/round1/b20"
M5=m5-max-host-MacBook.local; S="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 $M5"
MV=/Volumes/Mover/model-work/kforge-prefix-b20
L="$HOME/experiments/mlx-stq-trainer/tools/with_gpu_lock.sh"
PY="$W/venv-mlx/bin/python"
LOG="$B/b20_prefix.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
mark() { echo "$(date '+%F %T') ${2:-}" > "$MK/$1"; log "MARK $1 ${2:-}"; }
stop() { mark B20_STOP "$*"; exit 1; }
COMMON="--spec $W/spec --prefix-src $W/merged --root $W/view --rows rows_b20.npz --boundary 20 --decode mlx"
log "start pid $$"
while [ ! -e "$MK/B20_DATA_FROZEN" ] || [ ! -e "$MK/CT_CACHE_DONE" ]; do
  [ -e "$MK/B20_STOP" ] && exit 1
  sleep 120
done
log "data frozen + CT cache done; shipping"
cp "$D/rows_b20.npz" "$D/keys_pilot.txt" "$D/keys_rest.txt" "$B/" || stop "copy data"
# smoke keys = the first 3 pilot keys; host shares: Studio = all held-out rows + every other pair; M5 = the rest
"$PY" - <<'PYX' || exit 1
from pathlib import Path
import json
B = Path.cwd()
pilot = [l.strip() for l in (B / "keys_pilot.txt").read_text().splitlines() if l.strip()]
rest = [l.strip() for l in (B / "keys_rest.txt").read_text().splitlines() if l.strip()]
rm = json.loads((Path.home() / "Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge/data/round1/b20/rowmap.json").read_text())
(B / "keys_smoke.txt").write_text("\n".join(pilot[:3]) + "\n")
ho = [k for k in pilot + rest if rm.get(k, {}).get("role") == "heldout" or k.startswith("h")]
tr = [k for k in pilot + rest if k not in set(ho)]
# balance (11:00 resequence): held-out rows (measurement rows, ONE producer class) on the M5 (faster per row);
# pilot training rows split so both hosts finish the pilot subset together (M5 ~95 s/row, Studio ~115 s/row scaled:
# M5 ~55 % of the 256 pilot rows = the 128 held-out + 12 training); the rest split ~55/45 likewise
pset = set(pilot)
tr_p = [k for k in tr if k in pset]; tr_r = [k for k in tr if k not in pset]
# rest: the M5 trains the pilot (~4.5 h) before it produces again, so the Studio takes 3/5 of the rest
m5 = ho + tr_p[:12] + [k for i, k in enumerate(tr_r) if i % 5 in (0, 1)]
studio = tr_p[12:] + [k for i, k in enumerate(tr_r) if i % 5 not in (0, 1)]
order = {k: i for i, k in enumerate(pilot + rest)}  # pilot keys first on both hosts
studio.sort(key=order.get); m5.sort(key=order.get)
(B / "keys_studio.txt").write_text("\n".join(studio) + "\n")
(B / "keys_m5.txt").write_text("\n".join(m5) + "\n")
(B / "keys_all.txt").write_text("\n".join(pilot + rest) + "\n")
print("smoke 3, studio", len(studio), "m5", len(m5), "heldout", len(ho))
PYX
$S "mkdir -p ~/kforge-prefix/b20 $MV/sidecars $MV/out_m5 $MV/out_m5_smoke" || stop "m5 mkdir"
rsync -a "$B/rows_b20.npz" "$B/keys_smoke.txt" "$B/keys_m5.txt" "$B/cpu_spec_produce_swap.py" "$B/mlx_decode_swap.py" \
      "$B/produce_loop.sh" "$B/m5_b20_sidecars.py" "$M5:kforge-prefix/b20/" >> "$LOG" 2>&1 || stop "rsync to m5"
# ---- sidecars (M5 CPU; reuses nothing: new boundary-independent sidecars keyed by row)
$S "cd ~/kforge-prefix/b20 && ~/kforge-mlxtrainer/.venv/bin/python -u m5_b20_sidecars.py" > "$B/sidecars.log" 2>&1 || stop "b20 sidecars"
mkdir -p "$B/sidecars"
rsync -a "$M5:$MV/sidecars/" "$B/sidecars/" >> "$LOG" 2>&1 || stop "rsync sidecars"
log "sidecars $(ls "$B/sidecars" | grep -c sidecar_)"
# ---- SMOKE: same 3 rows on both hosts, group 3
mkdir -p out_studio_smoke
"$L" prefix-b20-smoke-studio -- "$PY" cpu_spec_produce_swap.py $COMMON --sidecars sidecars --keys keys_smoke.txt \
  --out out_studio_smoke --group 3 --threads 18 --run-id b20-smoke-studio --host-id jasons-studio --allow-studio \
  --start-floor-gb 30 --stop-floor-gb 20 >> "$B/smoke_studio.log" 2>&1 || stop "studio smoke rc $?"
$S "cd ~/kforge-prefix/b20 && $HOME/kforge-mlxtrainer/tree-c1v/tools/with_gpu_lock.sh prefix-b20-smoke-m5 -- $W/venv-mlx/bin/python cpu_spec_produce_swap.py $COMMON --sidecars $MV/sidecars --keys keys_smoke.txt --out $MV/out_m5_smoke --group 3 --threads 16 --run-id b20-smoke-m5 --host-id m5-max-host-max --start-floor-gb 100 --stop-floor-gb 60" > "$B/smoke_m5.log" 2>&1 || stop "m5 smoke rc $?"
mkdir -p out_m5_smoke
rsync -a "$M5:$MV/out_m5_smoke/" out_m5_smoke/ >> "$LOG" 2>&1 || stop "rsync m5 smoke"
"$PY" "$HOME/experiments/mlx-stq-trainer/tools/prefix/compare_entries.py" out_studio_smoke out_m5_smoke --out eq_result.json > eq_compare.out 2>&1 || stop "compare"
if "$PY" eq_gate.py eq_result.json out_studio_smoke out_m5_smoke > eq_gate.out 2>&1; then
  mark B20_PRODUCER_EQ "PASS $(cat eq_gate.out)"; BOTH=1
else
  mark B20_PRODUCER_EQ "FAIL (Studio-only production) $(cat eq_gate.out)"; BOTH=0
fi
# smoke entries are real entries of pilot rows: adopt them into the bulk dirs (copy, never move/delete)
mkdir -p out_studio; cp -Rn out_studio_smoke/* out_studio/ 2>/dev/null || true
if [ "$BOTH" = 1 ]; then $S "cp -Rn $MV/out_m5_smoke/* $MV/out_m5/ 2>/dev/null || true"; else cp "$B/keys_all.txt" "$B/keys_studio.txt"; fi
# ---- bulk loops (detached on each host; pilot keys first by file order)
PY=$PY DRIVER=$B/cpu_spec_produce_swap.py LOCK=$L NICE=0 nohup /bin/bash ./produce_loop.sh b20-studio -- $COMMON \
  --sidecars sidecars --keys keys_studio.txt --out out_studio --group 12 --threads 18 --run-id b20-studio \
  --host-id jasons-studio --allow-studio --start-floor-gb 30 --stop-floor-gb 20 >> "$B/loop_studio.out" 2>&1 < /dev/null &
log "studio loop pid $!"
if [ "$BOTH" = 1 ]; then
  $S "cd ~/kforge-prefix/b20 && PY=$W/venv-mlx/bin/python DRIVER=\$HOME/kforge-prefix/b20/cpu_spec_produce_swap.py LOCK=\$HOME/kforge-mlxtrainer/tree-c1v/tools/with_gpu_lock.sh NICE=0 nohup /bin/bash ./produce_loop.sh b20-m5 -- $COMMON --sidecars $MV/sidecars --keys keys_m5.txt --out $MV/out_m5 --group 12 --threads 16 --run-id b20-m5 --host-id m5-max-host-max --start-floor-gb 100 --stop-floor-gb 60 > ~/kforge-prefix/b20/loop_m5.out 2>&1 < /dev/null & echo m5 loop pid \$!" >> "$LOG" 2>&1 || stop "m5 loop launch"
fi
# ---- done watch: pilot subset, then all; Studio entries are rsynced to Mover for the trainer
pilot_done=0
while :; do
  { "$PY" done_keys.py rows_b20.npz out_studio || true; } > done_s.txt
  { $S "cd ~/kforge-prefix/b20 && $W/venv-mlx/bin/python - <<'PYX'
import json, numpy as np
from pathlib import Path
z = np.load('rows_b20.npz'); w = {z[k].astype('<i8').tobytes().hex(): k[4:] for k in z.files}
for f in Path('/Volumes/Mover/model-work/kforge-prefix-b20/out_m5').glob('*/entry.json'):
    h = json.loads(f.read_text())['key']['tokens_hex']
    if h in w: print(w[h])
PYX" || true; } > done_m.txt
  sort -u done_s.txt done_m.txt > done_all.txt
  lp=$(comm -13 done_all.txt <(sort -u keys_pilot.txt) | wc -l | tr -d ' ')
  la=$(comm -13 done_all.txt <(sort -u keys_all.txt) | wc -l | tr -d ' ')
  log "left pilot $lp all $la (studio $(wc -l < done_s.txt) m5 $(wc -l < done_m.txt))"
  if [ "$pilot_done" = 0 ] && [ "$lp" = 0 ]; then
    rsync -a out_studio/ "$M5:$MV/out_studio/" >> "$LOG" 2>&1 || log "rsync pilot to Mover failed (retry next round)"
    mark B20_CACHE_PILOT "pilot rows cached on Mover ($MV/out_studio + out_m5)"; pilot_done=1
  fi
  if [ "$la" = 0 ]; then
    rsync -a out_studio/ "$M5:$MV/out_studio/" >> "$LOG" 2>&1 || stop "final rsync to Mover"
    mark B20_CACHE_DONE "all $(wc -l < keys_all.txt | tr -d ' ') rows on Mover"; exit 0
  fi
  if ! pgrep -f '[p]roduce_loop.sh b20-studio' >/dev/null && { [ "$BOTH" = 0 ] || ! $S "pgrep -f '[p]roduce_loop.sh b20-m5' >/dev/null"; }; then
    [ "$pilot_done" = 1 ] && rsync -a out_studio/ "$M5:$MV/out_studio/" >> "$LOG" 2>&1 || true
    stop "all producer loops exited with $la rows missing (see loop_*.out)"
  fi
  sleep 300
done
