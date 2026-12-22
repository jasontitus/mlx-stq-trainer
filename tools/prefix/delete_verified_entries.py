"""Delete producer-side duplicate prefix entries ONLY when each has a sha-verified copy in BOTH training caches
(Jason-approved cleanup, 2026-11-01). Entry dirs only (<64-hex>/{entry.json,state.safetensors}); logs, binding.json and
any other file in DIR are kept. Per entry: production sha (its entry.json "sha256") must equal the MANIFEST sha of the
same entry name in the class dir of the Vejas cache AND of the M5 Max cache. Any mismatch, missing copy, open file
(lsof) or unexpected count aborts the whole run before anything is deleted.

  python delete_verified_entries.py HOST DIR CLASS [--execute]     (HOST "local" = this machine)
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

CACHES = [("Vejas-MacBook.local", "~/kforge-prefix-cache/round0"),
          ("m5-max-host-MacBook.local", "/Volumes/Mover/model-work/kforge-prefix-cache/round0")]
LOG = Path("~/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge/LOG.md").expanduser()
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def run(host, cmd):
    argv = ["/bin/bash", "-c", cmd] if host == "local" else ["ssh", "-o", "ConnectTimeout=10", host, cmd]
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.stderr.strip():
        print(f"[{host} stderr] {r.stderr.strip()[:400]}", file=sys.stderr)
    if r.returncode != 0:
        raise SystemExit(f"ABORT: {host}: rc={r.returncode} for `{cmd[:100]}`")
    return r.stdout


def main():
    host, d, cls = sys.argv[1:4]
    execute = "--execute" in sys.argv[4:]
    listing = run(host, f"cd {d} && for e in $(ls -1); do if [ -d \"$e\" ] && [ -f \"$e/entry.json\" ] && "
                        f"[ -f \"$e/state.safetensors\" ]; then printf '%s %s %s\\n' \"$e\" \"$(/usr/bin/python3 -c "
                        f"'import json,sys; print(json.load(open(sys.argv[1]))[\"sha256\"])' $e/entry.json)\" "
                        f"\"$(stat -f %z $e/state.safetensors)\"; fi; done; true")
    prod = {}
    for line in listing.split("\n"):
        if line.strip():
            n, s, z = line.split()
            if not HEX64.match(n) or not HEX64.match(s):
                raise SystemExit(f"ABORT: unexpected entry line {line!r}")
            prod[n] = (s, int(z))
    other = run(host, f"cd {d} && ls -1A | while read f; do [ -d \"$f\" ] && [ -f \"$f/entry.json\" ] && continue; "
                      f"echo \"$f\"; done; true").split()
    print(f"{host}:{d}: {len(prod)} entries; KEEP (not entries): {other}")
    for chost, croot in CACHES:
        man = {}
        for line in run(chost, f"cat {croot}/{cls}/MANIFEST.sha256").split("\n"):
            if line.strip():
                s, p = line.split()
                man[p.split("/")[0]] = s
        bad = [n for n, (s, _) in prod.items() if man.get(n) != s]
        if bad:
            raise SystemExit(f"ABORT: {len(bad)} entries lack a matching sha in {chost}:{croot}/{cls} e.g. {bad[:3]}")
        print(f"  all {len(prod)} verified in {chost}:{croot}/{cls}/MANIFEST.sha256")
    opened = run(host, f"lsof +D {d} 2>/dev/null | awk 'NR>1{{print $NF}}' || true")
    busy = [n for n in prod if n in opened]
    if busy:
        raise SystemExit(f"ABORT: open files under {d}: {busy[:3]}")
    total = sum(z for _, z in prod.values())
    stamp = time.strftime("%F %T")
    print(f"DRY RUN {stamp}: would delete {len(prod)} entry dirs, {total / 1e9:.2f} GB")
    if not execute or not prod:
        return
    with LOG.open("a") as f:
        f.write(f"\n- {stamp} [mlx-prefix] approved cleanup: deleting {len(prod)} entry dirs ({total / 1e9:.2f} GB) "
                f"in {host}:{d} (class {cls}); every one sha-verified in BOTH caches (Vejas + M5 Max MANIFEST); kept: "
                f"{other}\n")
    names = sorted(prod)
    deleted = 0
    for i in range(0, len(names), 50):
        chunk = " ".join(names[i:i + 50])
        out = run(host, f"cd {d} && n=0; for e in {chunk}; do [ ${{#e}} -eq 64 ] || exit 9; "
                        f"rm \"$e/entry.json\" \"$e/state.safetensors\" && rmdir \"$e\" && n=$((n+1)); done; echo $n")
        deleted += int(out.strip().split()[-1])
    print(f"deleted {deleted} of {len(prod)}")
    with LOG.open("a") as f:
        f.write(f"  - done: deleted {deleted} of {len(prod)} in {host}:{d}\n")
    if deleted != len(prod):
        raise SystemExit("CHECK: delete count differs")


if __name__ == "__main__":
    main()
