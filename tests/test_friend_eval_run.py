"""tools/friend_eval/run_friend_eval from start to end on stand-in machines (a Mac with sushi, a CUDA node with vLLM):
the system tools, the servers, the grader and huggingface_hub are stubs. No model, no GPU, no download."""
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "friend_eval" / "run_friend_eval"
BASH = os.environ.get("TEST_BASH", "bash")  # macOS ships 3.2
PACK_175 = "beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
FP_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
# a server that is healthy while it runs; its log is $SERVER_LOG
SERVER = '''echo "server $*" >> "$CALLS"
trap 'rm -f "$UP"; echo "server stopped" >> "$CALLS"; exit 0' TERM
printf '%b' "${SERVER_LOG:-}"
touch "$UP"
while :; do sleep 0.1; done'''
GRADER = '''import os, sys, time
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
print("grade", a["--arm"], file=open(os.environ["CALLS"], "a"))
time.sleep(float(os.environ.get("GRADE_S", "0")))
'''
HUB = '''import os, pathlib
def snapshot_download(repo_id, local_dir, max_workers):
    print("hf", repo_id, local_dir, file=open(os.environ["CALLS"], "a"))
    for f in os.environ.get("GETS", "").split():
        (pathlib.Path(local_dir) / f).write_text("x")
'''


class Machine:
    def __init__(self, tmp):
        self.home, self.bin, self.kit, self.log = tmp / "home", tmp / "bin", tmp / "kit", tmp / "calls"
        (self.kit / "bench_data").mkdir(parents=True)
        shutil.copy(SCRIPT, self.kit / "run_friend_eval")
        (self.kit / "bench_data" / "lcb_eval.py").write_text(GRADER)
        for f in ("problems_lcb60_plus.jsonl", "all33.txt"):
            (self.kit / "bench_data" / f).write_text("")
        (self.kit / "adapters" / "r5a-000300").mkdir(parents=True)
        (self.kit / "adapters" / "r5a-000300" / "loop.json").write_text("{}")
        (tmp / "lib").mkdir()
        (tmp / "lib" / "huggingface_hub.py").write_text(HUB)
        self.home.mkdir()
        self.log.write_text("")
        for d in (self.bin, tmp / "venv" / "bin"):
            d.mkdir(parents=True)
        self.stub("python", f'exec {sys.executable} "$@"', tmp / "venv" / "bin")
        self.stub("curl", '[ -e "$UP" ]')
        self.stub("df", 'echo head; echo "disk 1 1 $(( ${FREE_GIB:-1000} * 1048576 )) 1% /"')
        self.extra = {"VIRTUAL_ENV": tmp / "venv", "PYTHONPATH": tmp / "lib", "CALLS": self.log, "UP": tmp / "up"}

    def stub(self, name, body, where=None):
        p = (where or self.bin) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"#!/bin/bash\n{body}\n")
        p.chmod(0o755)

    def start(self, *args, **env):
        env = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": self.home, **self.extra, **env}
        return subprocess.Popen([BASH, str(self.kit / "run_friend_eval"), *args], env={k: str(v) for k, v in env.items()},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    def run(self, *args, **env):
        p = self.start(*args, **env)
        try:
            out = p.communicate(timeout=60)[0]
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            raise
        return p.returncode, out

    def calls(self, start=""):
        return [l for l in self.log.read_text().splitlines() if l.startswith(start)]


@pytest.fixture
def mac(tmp_path):
    m = Machine(tmp_path)
    m.stub("uname", 'case "$1" in -m) echo arm64 ;; *) echo Darwin ;; esac')
    m.stub("sysctl", "echo 137438953472")
    m.stub("sw_vers", "echo 26.3")
    m.stub("sushi", SERVER, m.kit / "bin" / "darwin-arm64" / "sushi")
    return m


def _pack(d):
    """A complete pack."""
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text('{"weight_map": {"a.trellis": "model-layer-00.safetensors"}}')
    (d / "model-layer-00.safetensors").write_text("x")
    return d


@pytest.mark.parametrize("elsewhere", [False, True])
@pytest.mark.parametrize("made", [False, True])
def test_stq_pack_dir_is_used_when_it_is_still_empty(mac, tmp_path, elsewhere, made):
    if elsewhere:
        _pack(mac.home / ".sushi" / "models" / PACK_175)
    ssd = tmp_path / "ssd" / "pack"
    if made:
        ssd.mkdir(parents=True)
    rc, out = mac.run("2", "--cd", "off", STQ_PACK_DIR=ssd)
    assert rc == 0 and mac.calls("hf") == [f"hf {PACK_175} {ssd}"], out
    assert f"--model {ssd} " in mac.calls("server ")[0]


def test_without_stq_pack_dir_an_existing_pack_is_found(mac):
    d = _pack(mac.home / ".sushi" / "models" / PACK_175)
    rc, out = mac.run("2", "--cd", "off")
    assert rc == 0 and mac.calls("hf") == [] and f"--model {d} " in mac.calls("server ")[0], out


def test_interrupted_downloads_go_on_at_the_next_run(mac, tmp_path):
    ssd = _pack(tmp_path / "ssd")
    (ssd / "model-layer-00.safetensors").unlink()
    want = [f"hf {PACK_175} {ssd}"]
    rc, out = mac.run("2", "--cd", "off", STQ_PACK_DIR=ssd, GETS="model-layer-00.safetensors")
    assert rc == 0 and mac.calls("hf") == want, out
    rc, out = mac.run("2", "--cd", "off", STQ_PACK_DIR=ssd)
    assert rc == 0 and mac.calls("hf") == want, out  # whole now
    (ssd / "model-layer-00.safetensors").write_text("")
    rc, out = mac.run("2", "--cd", "off", "--quant", "2.7bpw", STQ_PACK_DIR=ssd)
    assert rc == 3 and mac.calls("hf") == want and f"unfinished download of {PACK_175}" in out, out


@pytest.fixture
def cuda(tmp_path):
    if subprocess.run([BASH, "-c", 'set -u; a=(); : "${a[@]}"'], capture_output=True).returncode:
        pytest.skip("the vLLM part runs on Linux only: bash 4.4 or newer")
    m = Machine(tmp_path)
    m.stub("nvidia-smi", "for i in 0 1 2 3; do echo $i; done")
    m.stub("ray", 'echo "0.0/${RAY_GPUS:-0}.0 GPU"; [ -n "${RAY_GPUS:-}" ]')
    m.stub("vllm", f'[ "$2" != --help ] || exit 0\n{SERVER}')
    m.extra["HF_MODEL_DIR"] = tmp_path / "model"
    m.extra["SERVER_LOG"] = "".join(f"dsv41_loop: bound weights on tp_rank={i} device=cuda:0\\n" for i in range(4))
    return m


def test_an_interrupted_full_precision_download_goes_on(cuda, tmp_path):
    d = _pack(tmp_path / "model")
    (d / "model-layer-00.safetensors").unlink()
    rc, out = cuda.run("2", "--cd", "off", GETS="model-layer-00.safetensors")
    assert rc == 0 and cuda.calls("hf") == [f"hf {FP_REPO} {d}"], out
    rc, out = cuda.run("2", "--cd", "off")
    assert rc == 0 and len(cuda.calls("hf")) == 1, out
