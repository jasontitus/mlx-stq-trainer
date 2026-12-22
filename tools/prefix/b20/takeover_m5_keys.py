"""PLAN_B20 s13.8: after the M5 producer stopped, the Studio takes every remaining row (no alias split)."""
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
