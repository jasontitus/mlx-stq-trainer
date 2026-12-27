#!/usr/bin/env bash
# Packages a self-contained ~615 MiB tarball (`dsv41-loop-friend-eval-kit.tar.gz`)
# and a lightweight ~240 MiB CUDA/adapter tarball (`dsv41-loop-adapter-r5a-000300.tar.gz`)
# ready to upload to GitHub Releases (`jasontitus/dsv41-loop-eval/releases/latest`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
R5="/Volumes/Mover/model-work/loop/r5"
STAGE="$R5/friend_eval_kit/dsv41-loop-friend-eval-kit"
OUT_TAR="$R5/dsv41-loop-friend-eval-kit.tar.gz"
OUT_ADAPTER_TAR="$R5/dsv41-loop-adapter-r5a-000300.tar.gz"

rm -rf "$STAGE"
mkdir -p "$STAGE/bench_data" "$STAGE/adapters" "$STAGE/bin/darwin-arm64"

cp "$SCRIPT_DIR/run_friend_eval" "$STAGE/run_friend_eval"
cp "$SCRIPT_DIR/install_mac.sh" "$STAGE/install_mac.sh"
[ -f "$SCRIPT_DIR/install_cuda.sh" ] && cp "$SCRIPT_DIR/install_cuda.sh" "$STAGE/install_cuda.sh"
cp "$SCRIPT_DIR/run_sparks_vllm_cluster.sh" "$STAGE/run_sparks_vllm_cluster.sh"
cp "$SCRIPT_DIR/README.md" "$STAGE/README.md"
chmod +x "$STAGE/run_friend_eval" "$STAGE/install_mac.sh" "$STAGE/run_sparks_vllm_cluster.sh"
[ -f "$STAGE/install_cuda.sh" ] && chmod +x "$STAGE/install_cuda.sh"

# Copy vllm_loop plugin (excluding caches) and scrub any local workstation path in optional test skip
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' \
  "$REPO_ROOT/vllm_loop/" "$STAGE/vllm_loop/"
python3 - "$STAGE/vllm_loop/tests/test_dsv41_loop_parity.py" <<'PY'
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
t = p.read_text()
t = re.sub(r'Path\("/Volumes/Mover[^"]*"\)', 'Path("adapters/r4bp-000200")', t)
t = re.sub(r'Path\("/Users/[^"]*"\)', 'Path("adapters/r4bp-000200")', t)
p.write_text(t)
PY

# Copy benchmark evaluator, problem definitions, and subset ID lists
cp "$R5/vllm_bundle/lcb_eval.py" "$STAGE/bench_data/lcb_eval.py"
cp "$R5/vllm_bundle/problems_lcb60_plus.jsonl" "$STAGE/bench_data/problems_lcb60_plus.jsonl"
cp "$REPO_ROOT/bench/lcb_all33.txt" "$STAGE/bench_data/all33.txt"
cp "$REPO_ROOT/bench/lcb_smoke4.txt" "$STAGE/bench_data/smoke4.txt"
cp "$REPO_ROOT/bench/lcb_v6_20.txt" "$STAGE/bench_data/lcb20.txt"
cp "$REPO_ROOT/bench/lcb_hard_R13.txt" "$STAGE/bench_data/r13.txt"
cp "$REPO_ROOT/bench/lcb_v6_60.txt" "$STAGE/bench_data/lcb60.txt"
cp "$R5/vllm_bundle/fast4_baseline_fails.txt" "$STAGE/bench_data/fast4.txt"

# Copy Apple Silicon sushi binary + patch sushi-d8 dylib paths to @executable_path/lib/* (zero Homebrew dependency!)
if [ -d "$HOME/.local/share/sushi-loop-181-cd-dspark" ]; then
  rsync -a "$HOME/.local/share/sushi-loop-181-cd-dspark/" "$STAGE/bin/darwin-arm64/sushi/"
fi
if [ -x "$R5/scratch_sushi_d8/dist/sushi" ]; then
  cp -f "$R5/scratch_sushi_d8/dist/sushi" "$STAGE/bin/darwin-arm64/sushi/sushi-d8"
  chmod +x "$STAGE/bin/darwin-arm64/sushi/sushi-d8"
  install_name_tool \
    -change /opt/homebrew/opt/webp/lib/libwebp.7.dylib @executable_path/lib/libwebp.dylib \
    -change @rpath/libmlxc.dylib @executable_path/lib/libmlxc.dylib \
    "$STAGE/bin/darwin-arm64/sushi/sushi-d8"
  codesign --force --sign - "$STAGE/bin/darwin-arm64/sushi/sushi-d8"
fi

# Also rewrite inner Homebrew install_names inside bundled libwebp/libsharpyuv if present
for dylib in "$STAGE/bin/darwin-arm64/sushi/lib/libwebp.dylib" "$STAGE/bin/darwin-arm64/sushi/lib/libsharpyuv.dylib"; do
  if [ -f "$dylib" ]; then
    chmod u+w "$dylib"
    install_name_tool -id "@loader_path/$(basename "$dylib")" "$dylib" 2>/dev/null || true
    codesign --force --sign - "$dylib" 2>/dev/null || true
  fi
done

# Copy R5-A@300, R5-A@250, and R4-B'@200 adapters (~135 MiB FP32 each) & scrub local paths
scrub_adapter_dir() {
  python3 - "$1" "$2" "$3" <<'PY'
import hashlib, json, pathlib, re, struct, sys
root, run_name, step = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
def scrub(obj):
    if isinstance(obj, dict):
        return {k: ({"run": run_name, "step": step} if k == "source" else scrub(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, str):
        s = re.sub(r"/Volumes/Mover[^\"\n]*", f"{run_name}/step-{step:06d}", obj)
        return re.sub(r"/Users/[^\"\n]*", f"{run_name}/step-{step:06d}", s)
    return obj
st_hashes = {}
for p in root.rglob("*.safetensors"):
    raw = p.read_bytes()
    if len(raw) >= 8:
        hlen = struct.unpack("<Q", raw[:8])[0]
        hdr_bytes = raw[8 : 8 + hlen]
        if b"/Volumes/Mover" in hdr_bytes or b"/Users/" in hdr_bytes:
            hdr = scrub(json.loads(hdr_bytes.decode("utf-8")))
            new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            new_hdr += b" " * ((8 - len(new_hdr) % 8) % 8)
            raw = struct.pack("<Q", len(new_hdr)) + new_hdr + raw[8 + hlen :]
            p.write_bytes(raw)
    st_hashes[p.relative_to(root).as_posix()] = hashlib.sha256(raw).hexdigest()
for p in root.rglob("*.json"):
    d = scrub(json.loads(p.read_text()))
    rel = p.relative_to(root).as_posix()
    if rel == "loop.json" and isinstance(d, dict):
        if "entry.safetensors" in st_hashes and "entry_sha256" in d:
            d["entry_sha256"] = st_hashes["entry.safetensors"]
        for part, info in (d.get("adapters") or {}).items():
            st_key = f"{part}/adapter.safetensors"
            if isinstance(info, dict) and st_key in st_hashes and "adapter_sha256" in info:
                info["adapter_sha256"] = st_hashes[st_key]
    elif p.name == "adapter_config.json" and isinstance(d, dict):
        st_key = (p.parent / "adapter.safetensors").relative_to(root).as_posix()
        if st_key in st_hashes and "adapter_sha256" in d:
            d["adapter_sha256"] = st_hashes[st_key]
    p.write_text(json.dumps(d, indent=2) + "\n")
PY
}

for step in 000300 000250 000225; do
  src=$(ls -d $R5/runs/r5mxfp4-*/results/r5a_exports/step-$step 2>/dev/null | tail -1 || true)
  if [ -n "$src" ] && [ -f "$src/loop.json" ]; then
    rsync -a --exclude 'optimizer*' "$src/" "$STAGE/adapters/r5a-$step/"
    scrub_adapter_dir "$STAGE/adapters/r5a-$step" "r5a_mxfp4" "$step"
  fi
done
if [ -f "$R5/m5_exports/r4bp/step-000200/loop.json" ]; then
  rsync -a --exclude 'optimizer*' "$R5/m5_exports/r4bp/step-000200/" "$STAGE/adapters/r4bp-000200/"
  scrub_adapter_dir "$STAGE/adapters/r4bp-000200" "r4bp_stq" "200"
fi

# Strip macOS extended attributes & verify zero secrets or workstation paths (including inside binary headers!)
xattr -cr "$STAGE" 2>/dev/null || true
PRIV_HF_ORG="$(cut -d/ -f1 "$R5/hf_cache_repo.txt" 2>/dev/null || echo "__NONE__")"
SCAN_PAT="hf_[A-Za-z0-9]{20,}|rpa_[A-Za-z0-9]{20,}|${PRIV_HF_ORG}|/Volumes/Mover"
if grep -rnalE "$SCAN_PAT" "$STAGE" >/dev/null 2>&1 || grep -rnalE --exclude-dir=bin "/Users/" "$STAGE" >/dev/null 2>&1; then
  echo "FATAL: secret/path scan tripped on $STAGE!" >&2
  grep -rnalE "$SCAN_PAT" "$STAGE" >&2 || true
  grep -rnalE --exclude-dir=bin "/Users/" "$STAGE" >&2 || true
  exit 3
fi

# Create clean POSIX tarball without macOS AppleDouble / provenance xattr headers (clean unpack on Linux DGX Sparks!)
COPYFILE_DISABLE=1 tar --no-xattrs -C "$(dirname "$STAGE")" -czf "$OUT_TAR" "$(basename "$STAGE")"
COPYFILE_DISABLE=1 tar --no-xattrs -C "$STAGE" -czf "$OUT_ADAPTER_TAR" adapters/r5a-000300 adapters/r4bp-000200 vllm_loop
ls -lh "$OUT_TAR" "$OUT_ADAPTER_TAR"
echo "[package-kit] Ready: $OUT_TAR & $OUT_ADAPTER_TAR (adapters included: $(ls "$STAGE/adapters"))"
