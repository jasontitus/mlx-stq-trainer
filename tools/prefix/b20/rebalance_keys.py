"""PLAN_B20 s13.5: the Studio keeps the remaining rows that fit above floor + 3 GB; the rest go to the M5."""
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
