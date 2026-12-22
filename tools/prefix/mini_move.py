"""Move semantics for the mini's own round-0 TRAINING entries (Jason approved 2026-10-31 19:15, via the coordinator).

A mini entry (opentestimony-mini:~/kforge-prefix/round0/out_train/<64-hex>/) is deleted only when ALL of these hold:
  1. Vejas copy: Vejas:~/kforge-prefix-cache/round0/apple-m4-pro/MANIFEST.sha256 lists it with sha256 == the sha the
     mini recorded at production (entry.json "sha256"). sync_entries.sh recomputes the sha ON Vejas before writing
     the manifest line.
  2. Studio copy: this script copies it to the Studio (prefix-work/round0/mini_copies/<entry>/), recomputes sha256
     ON the Studio, requires equality with the production sha, and records it in mini_copies/MANIFEST.sha256.
  3. No live consumer: no process on the mini has the entry's files open (lsof). The trainer reads Vejas only.
Never touches out_val. Per batch: dry-run listing (count, names, sizes), appended to K/LOG.md, then deletion.
Aborts the WHOLE batch (deletes nothing) on any mismatch, unreachable host or unexpected count.

  python mini_move.py [--dry-run] [--max N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

MINI = "opentestimony-mini.local"
VEJAS = "Vejas-MacBook.local"
MINI_OUT = "~/kforge-prefix/round0/out_train"
VEJAS_MANIFEST = "~/kforge-prefix-cache/round0/apple-m4-pro/MANIFEST.sha256"
M5 = "m5-max-host-MacBook.local"
M5_MANIFEST = "/Volumes/Mover/model-work/kforge-prefix-cache/round0/apple-m4-pro/MANIFEST.sha256"
STUDIO_COPIES = Path("~/experiments/mlx-stq-trainer-cache/prefix-work/round0/mini_copies").expanduser()
LOG = Path("~/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge/LOG.md").expanduser()
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sh(host, cmd, **kw):
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SystemExit(f"ABORT: {host}: `{cmd[:80]}` rc={r.returncode} stderr={r.stderr.strip()[:300]}")
    if r.stderr.strip():
        print(f"[{host} stderr] {r.stderr.strip()[:300]}", file=sys.stderr)
    return r.stdout


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max", type=int, default=1000)
    a = ap.parse_args()

    # mini: complete entries + production shas (entry.json), never anything outside out_train
    listing = sh(MINI, f"cd {MINI_OUT} && for d in $(ls -1); do if [ -d \"$d\" ] && [ -f \"$d/entry.json\" ] && "
                       f"[ -f \"$d/state.safetensors\" ]; then printf '%s %s %s\\n' \"$d\" "
                       f"\"$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"sha256\"])' "
                       f"$d/entry.json)\" \"$(stat -f %z $d/state.safetensors)\"; fi; done; true")
    prod = {}
    for line in listing.split("\n"):
        if not line.strip():
            continue
        name, sha, size = line.split()
        if not HEX64.match(name) or not HEX64.match(sha):
            raise SystemExit(f"ABORT: unexpected entry line {line!r}")
        prod[name] = (sha, int(size))
    print(f"mini out_train complete entries: {len(prod)}")
    if not prod:
        return

    # 1. Vejas manifest
    vman = {}
    for line in sh(VEJAS, f"cat {VEJAS_MANIFEST}").split("\n"):
        if line.strip():
            s, path = line.split()
            vman[path.split("/")[0]] = s
    # 1b. stricter than approved (coordinator 19:30: the M5 Max copy is a third, not a substitute): also wait until
    #     the M5 Max manifest has it, so a moved entry can never be missing from the M5 Max cache
    m5man = {}
    for line in sh(M5, f"cat {M5_MANIFEST}").split("\n"):
        if line.strip():
            s_, path = line.split()
            m5man[path.split("/")[0]] = s_
    # 2. Studio copies (copy what is missing; recompute on the Studio)
    STUDIO_COPIES.mkdir(parents=True, exist_ok=True)
    sman_path = STUDIO_COPIES / "MANIFEST.sha256"
    sman = {}
    if sman_path.exists():
        for line in sman_path.read_text().split("\n"):
            if line.strip():
                s, path = line.split()
                sman[path.split("/")[0]] = s
    need = [n for n in prod if n in vman and n not in sman]
    if need and not a.dry_run:
        tar = subprocess.Popen(["ssh", MINI, f"cd {MINI_OUT} && tar -cf - {' '.join(need)}"], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-xf", "-", "-C", str(STUDIO_COPIES)], stdin=tar.stdout, check=True)
        if tar.wait() != 0:
            raise SystemExit("ABORT: tar from the mini failed")
        with sman_path.open("a") as f:
            for n in need:
                got = sha_file(STUDIO_COPIES / n / "state.safetensors")
                if got != prod[n][0]:
                    raise SystemExit(f"ABORT: Studio copy sha mismatch for {n}: {got} != {prod[n][0]}")
                f.write(f"{got}  {n}/state.safetensors\n")
                sman[n] = got
        print(f"Studio copies added and verified: {len(need)}")

    # candidates: both copies verified and equal to production
    cand, skipped = [], []
    for n, (s, size) in sorted(prod.items()):
        if vman.get(n) == s and sman.get(n) == s and m5man.get(n) == s:
            cand.append((n, size))
        else:
            skipped.append((n, "vejas" if vman.get(n) != s else ("studio" if sman.get(n) != s else "m5")))
    bad = [n for n, (s, _) in prod.items() if (n in vman and vman[n] != s) or (n in m5man and m5man[n] != s)]
    if bad:
        raise SystemExit(f"ABORT: Vejas manifest sha differs from production for {bad[:3]}")
    cand = cand[: a.max]
    # 3. live consumers on the mini
    if cand:
        opened = sh(MINI, f"lsof +D {MINI_OUT} 2>/dev/null | awk 'NR>1{{print $NF}}' || true")
        busy = [n for n, _ in cand if n in opened]
        if busy:
            raise SystemExit(f"ABORT: entries open on the mini: {busy[:3]}")
    total = sum(sz for _, sz in cand)
    stamp = time.strftime("%F %T")
    listing_txt = "\n".join(f"  {n}  {sz / 1e6:.0f} MB" for n, sz in cand)
    print(f"DRY RUN {stamp}: {len(cand)} mini training entries eligible ({total / 1e9:.2f} GB); "
          f"{len(skipped)} not yet doubly verified\n{listing_txt}")
    if a.dry_run or not cand:
        return
    with LOG.open("a") as f:
        f.write(f"\n- {stamp} [mlx-prefix] mini move batch: deleting {len(cand)} mini out_train entries "
                f"({total / 1e9:.2f} GB) after the copies were verified (Vejas manifest + Studio mini_copies, plus "
                f"M5 Max manifest; sha == production sha): {', '.join(n[:12] for n, _ in cand)}\n")
    names = " ".join(n for n, _ in cand)
    # record the moves FIRST so the producer never recomputes a moved entry (it only sees its local out dir)
    sh(MINI, f"cd {MINI_OUT} && printf '%s\\n' {names} >> .moved_elsewhere && sort -u -o .moved_elsewhere .moved_elsewhere")
    out = sh(MINI, f"cd {MINI_OUT} && n=0; for d in {names}; do case \"$d\" in "
                   f"[0-9a-f]*) ;; *) echo BAD; exit 9;; esac; [ ${{#d}} -eq 64 ] || exit 9; "
                   f"rm \"$d/entry.json\" \"$d/state.safetensors\" && rmdir \"$d\" && n=$((n+1)); done; echo deleted $n; "
                   f"df -g / | tail -1")
    print(out.strip())
    if f"deleted {len(cand)}" not in out:
        raise SystemExit(f"ABORT/CHECK: unexpected delete count: {out.strip()[:200]}")


if __name__ == "__main__":
    main()
