"""Check every row of a frozen val rows file has an entry (key = input_ids[:-1]) in one class dir on Vejas."""
import json, sys, subprocess
import numpy as np
sys.path.insert(0, "~/experiments/mlx-stq-trainer/src")
from exl3_mlx.prefix.writer import entry_name
rows = [json.loads(l) for l in open(sys.argv[1])]
names = [entry_name(np.asarray(r["input_ids"], dtype=np.int64)[:-1]) for r in rows]
have = set(subprocess.run(["ssh", "Vejas-MacBook.local", f"awk '{{print $2}}' {sys.argv[2]}/MANIFEST.sha256 | cut -d/ -f1"],
                          capture_output=True, text=True, check=True).stdout.split())
missing = [i for i, n in enumerate(names) if n not in have]
print(f"{len(rows)} val rows; {len(rows) - len(missing)} have verified entries in {sys.argv[2]}; missing idx {missing[:10]}")
