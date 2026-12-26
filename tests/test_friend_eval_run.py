"""tools/friend_eval/run_friend_eval from start to end on stand-in machines (a Mac with sushi, a CUDA node with vLLM):
the system tools, the servers, the grader and huggingface_hub are stubs. No model, no GPU, no download."""
import json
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
for port in "$@"; do [ "${last:-}" != --port ] || break; last="$port"; done
trap 'rm -f "$UP.$port"; echo "stopped server" >> "$CALLS"; exit 0' TERM
printf '%b' "${SERVER_LOG:-}"
touch "$UP.$port"
while :; do sleep 0.1; done'''
GRADER = '''import json, os, pathlib, subprocess, sys, time
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if "PROGRAM_PID" in os.environ:  # as run_untrusted starts the code it grades: in a session of its own
    p = subprocess.Popen(["sleep", "300"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(p.pid, file=open(os.environ["PROGRAM_PID"], "w"))
print("grade", a["--arm"], file=open(os.environ["CALLS"], "a"))
time.sleep(float(os.environ.get("GRADE_S", "0")))
if "ANSWERS" in os.environ:  # as lcb_eval.py: keep the rows there are, 3 if a problem stays without an answer
    f = pathlib.Path(a["--out"]) / "results.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(x)["question_id"] for x in f.read_text().splitlines()] if f.exists() else []
    ids = pathlib.Path(a["--ids"]).read_text().split()
    with f.open("a") as out:
        for q in ids:
            if q in os.environ["ANSWERS"].split() and q not in done:
                out.write(json.dumps({"question_id": q, "passed": True, "cap_hit": False,
                                      "completion_tokens": 100, "wall_s": 1}) + "\\n")
                done.append(q)
    sys.exit(0 if set(ids) <= set(done) else 3)
'''
HUB = '''import os, pathlib, time
def snapshot_download(repo_id, local_dir, max_workers):
    print("hf", repo_id, local_dir, file=open(os.environ["CALLS"], "a"))
    time.sleep(float(os.environ.get("GET_S", "0")))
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
        self.stub("curl", 'for u in "$@"; do :; done; u="${u#*://*:}"; [ -e "$UP.${u%%/*}" ]')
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

    def signal_while_grading(self, sig, group, graders, *args, step="grade", **env):
        """Send sig once so many graders (or another step) run -> (exit status, output, seconds until the script ended)."""
        p = self.start(*args, GRADE_S="40", **env)
        for _ in range(300):
            if len(self.calls(step)) == graders:
                break
            time.sleep(0.1)
        time.sleep(0.3)
        t0 = time.time()
        (os.killpg if group else os.kill)(p.pid, sig)
        try:
            out = p.communicate(timeout=30)[0]
        except subprocess.TimeoutExpired:
            out = "still running"
        finally:
            left = subprocess.run(["ps", "-o", "args=", "-s", str(p.pid)], capture_output=True, text=True).stdout
            subprocess.run(["pkill", "-KILL", "-s", str(p.pid)])  # its own session
            p.communicate()
        return p.returncode, out + left, time.time() - t0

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


# what the plugin makes of its environment, and the end of its "bound weights" line
SETTINGS = """d="$DSV41_LOOP_DEPTH"; [ "${DSV41_LOOP_CONTROL_T1:-0}" = 0 ] || d=1
at="device=cuda:0 (depth=$d zero=False cd_omega=$(printf %.3f "$DSV41_LOOP_CD_OMEGA") entries=1 core=16 coda=4 anchor_only=False)"
echo "ablations ${DSV41_LOOP_CONTROL_T1:-0}${DSV41_LOOP_ANCHOR_ONLY:-0}${DSV41_LOOP_DISABLE_LORA:-0}" >> "$CALLS"
"""


@pytest.fixture
def cuda(tmp_path):
    if subprocess.run([BASH, "-c", 'set -u; a=(); : "${a[@]}"'], capture_output=True).returncode:
        pytest.skip("the vLLM part runs on Linux only: bash 4.4 or newer")
    m = Machine(tmp_path)
    m.stub("nvidia-smi", "for i in 0 1 2 3; do echo $i; done")
    m.stub("ray", 'echo "0.0/${RAY_GPUS:-0}.0 GPU"; [ -n "${RAY_GPUS:-}" ]')
    m.stub("vllm", f'[ "$2" != --help ] || exit 0\n{SETTINGS}SERVER_LOG="${{SERVER_LOG//@/$at}}"\n{SERVER}')
    m.extra["HF_MODEL_DIR"] = tmp_path / "model"
    m.extra["SERVER_LOG"] = "".join(f"dsv41_loop: bound weights on tp_rank={i}/4 @\\n" for i in range(4))
    return m


def test_an_interrupted_full_precision_download_goes_on(cuda, tmp_path):
    d = _pack(tmp_path / "model")
    (d / "model-layer-00.safetensors").unlink()
    rc, out = cuda.run("2", "--cd", "off", GETS="model-layer-00.safetensors")
    assert rc == 0 and cuda.calls("hf") == [f"hf {FP_REPO} {d}"], out
    rc, out = cuda.run("2", "--cd", "off")
    assert rc == 0 and len(cuda.calls("hf")) == 1, out


SIGNALS = [(signal.SIGINT, True, 130), (signal.SIGTERM, False, 143), (signal.SIGHUP, False, 129)]


@pytest.mark.parametrize("sig,group,want", SIGNALS)
def test_a_signal_ends_the_run_and_not_only_the_cell(mac, tmp_path, sig, group, want):
    """Ctrl-C reaches the whole foreground group; TERM and HUP here only the script."""
    d = _pack(tmp_path / "pack")
    rc, out, s = mac.signal_while_grading(sig, group, 1, "2-3", STQ_PACK_DIR=d)
    assert rc == want and s < 15, out
    assert len(mac.calls("server")) == len(mac.calls("stopped")) == len(mac.calls("grade")) == 1
    assert "lcb_eval.py" not in out and "--serve" not in out


def test_a_signal_also_stops_the_servers_of_parallel_cells(mac, tmp_path):
    d = _pack(tmp_path / "pack")
    rc, out, _ = mac.signal_while_grading(signal.SIGTERM, False, 2, "2-3", "--workers", "2", STQ_PACK_DIR=d)
    assert rc == 143 and len(mac.calls("server")) == len(mac.calls("stopped")) == 2, out
    assert "lcb_eval.py" not in out and "--serve" not in out


@pytest.mark.parametrize("workers", ["1", "2"])
def test_a_signal_ends_the_program_that_is_being_graded(mac, tmp_path, workers):
    """On a Mac nothing else does: sandbox-exec has no --die-with-parent, and the grader's time limit goes with it."""
    f = tmp_path / "program"
    rc, out, _ = mac.signal_while_grading(signal.SIGTERM, False, int(workers), "2-3", "--workers", workers,
                                          STQ_PACK_DIR=_pack(tmp_path / "pack"), PROGRAM_PID=f)
    pid = f.read_text().strip()
    left = subprocess.run(["ps", "-o", "args=", "-p", pid], capture_output=True, text=True).stdout
    if "sleep 300" in left:
        os.kill(int(pid), signal.SIGKILL)
    assert rc == 143 and "sleep 300" not in left, out


def test_parallel_cells_run_to_the_end(mac, tmp_path):
    rc, out = mac.run("2-3", "--workers", "2", STQ_PACK_DIR=_pack(tmp_path / "pack"))
    assert rc == 0 and len(mac.calls("grade")) == len(mac.calls("stopped")) == 4, out


@pytest.mark.parametrize("args", [(), ("--workers", "2"), ("--endpoint", "http://127.0.0.1:1"), "cuda"])
def test_a_run_with_unanswered_problems_does_not_look_complete(request, tmp_path, args):
    m = request.getfixturevalue("cuda" if args == "cuda" else "mac")
    _pack(tmp_path / "model")
    (m.kit / "bench_data" / "lcb60.txt").write_text("q1 q2 q3")
    args, arms = ([], 2) if args == "cuda" else (args, 1 if "--endpoint" in args else 2)
    env = dict(STQ_PACK_DIR=tmp_path / "model")
    rc, out = m.run("2", "--suite", "lcb60", *args, ANSWERS="q1 q2", **env)
    assert rc == 3 and "ALL REQUESTED EVALS COMPLETE" not in out, out
    assert "INCOMPLETE:" in out and len(m.calls("grade")) == 2 * arms  # each was tried twice
    board = (m.kit / "results" / "FRIEND_EVAL_SUMMARY.md").read_text()
    assert board.count("`run_total` (`2/3`)") == arms, board
    rc, out = m.run("2", "--suite", "lcb60", *args, ANSWERS="q1 q2 q3", **env)
    assert rc == 0 and "ALL REQUESTED EVALS COMPLETE" in out, out
    assert (m.kit / "results" / "FRIEND_EVAL_SUMMARY.md").read_text().count("`run_total` (`3/3`)") == arms


@pytest.mark.parametrize("workers", ["1", "2"])
def test_a_sushi_server_that_does_not_start_is_reported(mac, tmp_path, workers):
    mac.stub("sushi", f'case "$*" in *loopcd*) exit 1 ;; esac\n{SERVER}', mac.kit / "bin" / "darwin-arm64" / "sushi")
    rc, out = mac.run("2", "--workers", workers, STQ_PACK_DIR=_pack(tmp_path / "pack"))
    assert rc == 3 and "INCOMPLETE: r5a-000300_T2_cd (" in out and len(mac.calls("grade")) == 1, out


def _batch_speed(m, arm):
    s = json.loads((m.kit / "results" / "FRIEND_EVAL_SUMMARY.json").read_text())["arms"][arm]["run_total"]
    return s["batch_tok_per_s"]


@pytest.mark.parametrize("which", ["mac", "cuda", "endpoint"])
def test_batch_speed_counts_the_tokens_of_the_runs_it_times(request, tmp_path, which):
    m = request.getfixturevalue("cuda" if which == "cuda" else "mac")
    _pack(tmp_path / "model")
    many = " ".join(f"q{i}" for i in range(20))
    (m.kit / "bench_data" / "smoke4.txt").write_text(many)
    (m.kit / "bench_data" / "lcb60.txt").write_text(many + " z")
    args, arm = {"mac": (["2", "--cd", "off"], "r5a-000300_T2"), "cuda": (["2", "--cd", "off"], "fullres_r5a-000300_T2"),
                 "endpoint": (["--endpoint", "http://127.0.0.1:1"], "endpoint")}[which]

    def run(suite, grade_s):
        rc, out = m.run(*args, "--suite", suite, ANSWERS=many + " z", GRADE_S=grade_s, STQ_PACK_DIR=tmp_path / "model")
        assert rc == 0, out
        return _batch_speed(m, arm)
    meta = m.kit / "results" / arm / "batch_meta.json"
    first = run("smoke4", 2)
    assert 0 < first <= 1000  # 2000 tokens in 2 s and a bit
    assert run("smoke4", 1) == first  # nothing new
    assert 0 < run("lcb60", 2) < first  # 100 tokens more, and 2 s more
    meta.write_text('{"batch_wall_s": 1, "effort": "high"}')  # an earlier version's: one of many runs, not known which
    assert run("lcb60", 0) is None


@pytest.mark.parametrize("sig,group,want", SIGNALS)
def test_a_signal_ends_a_vllm_run(cuda, tmp_path, sig, group, want):
    _pack(tmp_path / "model")
    rc, out, s = cuda.signal_while_grading(sig, group, 1, "2-3")
    assert rc == want and s < 15 and len(cuda.calls("server")) == len(cuda.calls("stopped")) == 1, out


@pytest.mark.parametrize("which", ["mac", "cuda"])
@pytest.mark.parametrize("sig,group,want", SIGNALS)
def test_a_signal_ends_a_download(request, tmp_path, which, sig, group, want):
    """309 GiB or 476 GB: hours in which a TERM to the script alone did nothing."""
    m = request.getfixturevalue(which)
    rc, out, s = m.signal_while_grading(sig, group, 1, "2", step="hf", GET_S="25", STQ_PACK_DIR=tmp_path / "ssd")
    assert rc == want and s < 10 and m.calls("server") == [], out
    assert f"python - {'beamster' if which == 'mac' else 'deepseek-ai'}" not in out, out  # the download


# vLLM on a Ray cluster: like Ray's driver, folds lines that differ only in numbers unless RAY_DEDUP_LOGS=0
RAY_LOG = """if [ "${RAY_DEDUP_LOGS:-1}" = 0 ]; then for i in ${RANKS:-0 1 2 3}; do echo "(RayWorkerWrapper pid=7$i) dsv41_loop: bound weights on tp_rank=$i/4 $at"; done
else echo "(RayWorkerWrapper pid=70) dsv41_loop: bound weights on tp_rank=0/4 $at"
echo "(RayWorkerWrapper pid=71) dsv41_loop: bound weights on tp_rank=1/4 $at [repeated 3x across cluster]"; fi
"""


def _on_ray(m):
    m.stub("vllm", f'[ "$2" != --help ] || exit 0\n{SETTINGS}{RAY_LOG}{SERVER}')
    m.extra.update(SERVER_LOG="", RAY_GPUS="4")


def test_ranks_are_counted_on_a_ray_cluster(cuda, tmp_path):
    _on_ray(cuda)
    _pack(tmp_path / "model")
    rc, out = cuda.run("2", "--cd", "off")
    assert rc == 0 and "Verified all 4/4 TP ranks" in out and "--distributed-executor-backend ray" in cuda.calls("server")[0], out
    rc, out = cuda.run("2", "--cd", "off", RANKS="0 1 2 2")  # one rank twice is not two ranks
    assert rc == 6 and "saw 3 in" in out, out


def test_ranks_with_another_depth_or_omega_do_not_count(cuda, tmp_path):
    _pack(tmp_path / "model")
    for depth, omega, ok in (("2", "0.300", True), ("1", "0.300", False), ("2", "0.000", False)):
        log = "".join(f"dsv41_loop: bound weights on tp_rank={i}/4 device=cuda:0 (depth={depth} zero=False "
                      f"cd_omega={omega} entries=1)\\n" for i in range(4))
        rc, out = cuda.run("2", "--cd", "on", SERVER_LOG=log)
        assert rc == (0 if ok else 6) and ("with depth=2 cd_omega=0.300, but saw 0 in" in out) != ok, out


@pytest.mark.parametrize("which", ["cuda", "fullres"])
def test_ablations_left_in_the_shell_do_not_reach_the_server(request, tmp_path, which):
    m = request.getfixturevalue(which)
    _pack(tmp_path / "model")
    rc, out = m.run(*(["2", "--cd", "off"] if which == "cuda" else []), DSV41_LOOP_CONTROL_T1=1,
                    DSV41_LOOP_ANCHOR_ONLY=1, DSV41_LOOP_DISABLE_LORA=1)
    assert rc == 0 and set(m.calls("ablations")) == {"ablations 000"}, out


FULLRES = SCRIPT.parent.parent.parent / "vllm_loop" / "scripts" / "run_vllm_fullres_eval.sh"


@pytest.fixture
def fullres(cuda, tmp_path):
    """The same node for vllm_loop/scripts/run_vllm_fullres_eval.sh."""
    w = tmp_path / "w"
    (w / "bundle").mkdir(parents=True)
    (w / "bundle" / "lcb_eval.py").write_text(GRADER)
    cuda.stub("nvidia-smi", 'case "$*" in *index*) seq 0 3 ;; *memory.total*nounits*) echo 95000 ;; *) echo GPU ;; esac')
    cuda.stub("python", f'[ "$1" != - ] || {{ cat > /dev/null; exit 0; }}\nexec {sys.executable} "$@"')
    shutil.copy(FULLRES, cuda.kit / "run_friend_eval")  # what start() runs
    cuda.extra.update(W=w, M=tmp_path / "model", LIBRARY_PATH="", LD_LIBRARY_PATH="")
    return cuda


def test_fullres_eval_runs_all_arms(fullres):
    rc, out = fullres.run()
    assert rc == 0 and len(fullres.calls("grade")) == len(fullres.calls("stopped")) == 4, out


def test_fullres_batch_speed_counts_the_tokens_of_the_runs_it_times(fullres, tmp_path):
    fullres.stub("python", f"exec {sys.executable} \"$@\"")
    text = (fullres.kit / "run_friend_eval").read_text()
    a = text.index("run_live_math_probe() {")
    text = text[:a] + "run_live_math_probe() { :; }" + text[text.index("\nPY\n}", a) + 5:]
    cuda_home = text.index("if ! { [ -x /usr/local/cuda/bin/nvcc ]")
    text = text[:cuda_home] + text[text.index("EXTRA_VLLM_ARGS=()"):]  # needs the packages of the pod
    second = text.index("run_arm \"${CK_LABEL}_loop2_cd\"")
    text = text[:second] + text[text.index("\nstop_server\n", second):]  # one arm will do
    (fullres.kit / "run_friend_eval").write_text(text)
    many = [f"q{i}" for i in range(20)]
    ids = tmp_path / "w" / "bundle" / "lcb_all33.txt"

    def run(problems, grade_s):
        ids.write_text(" ".join(problems))
        rc, out = fullres.run(ANSWERS=" ".join(problems), GRADE_S=grade_s)
        assert rc == 0, out
        f = tmp_path / "w" / "results" / "ckpt_r4bp200_loop2" / "subsets_summary.json"
        return json.loads(f.read_text())["_batch_metrics"]
    first = run(many, 2)
    assert 0 < first["effective_batch_tok_per_s"] <= 1000
    again = run(many, 1)  # nothing new
    assert again["effective_batch_tok_per_s"] == first["effective_batch_tok_per_s"] and again["batch_tokens"] == 2000
    more = run([*many, "z"], 2)
    assert more["batch_tokens"] == more["total_completion_tokens"] == 2100
    assert more["batch_wall_s"] >= first["batch_wall_s"] + 2


@pytest.mark.parametrize("sig,group,want", SIGNALS)
def test_a_signal_ends_the_fullres_eval(fullres, sig, group, want):
    rc, out, s = fullres.signal_while_grading(sig, group, 1)
    assert rc == want and s < 15 and len(fullres.calls("server")) == len(fullres.calls("stopped")) == 1, out
    assert "lcb_eval.py" not in out


def test_fullres_eval_counts_the_ranks_on_a_ray_cluster(fullres):
    _on_ray(fullres)
    rc, out = fullres.run()
    assert rc == 0 and out.count("Verified all 4/4 TP ranks") == 4, out
    rc, out = fullres.run(RANKS="0 1 2 2")
    assert rc != 0 and "saw 3!" in out, out


@pytest.fixture
def workers(cuda, tmp_path):
    """Ray workers w1, w2 (and `off`, which ssh cannot reach): their disks are tmp/<host>, reached by stand-ins for ssh and
    rsync that put that in front of the model's path."""
    model = tmp_path / "model"
    cuda.stub("ssh", f"""while [ "$1" = -o ]; do shift 2; done
h=$1; shift; echo "ssh $h" >> "$CALLS"; [ "$h" != off ] || exit 255
exec /bin/bash -c "${{*//{str(model).replace('/', chr(92) + '/')}/{str(tmp_path).replace('/', chr(92) + '/')}\\/$h\\/model}}" """)
    cuda.stub("rsync", f"""for a in "$@"; do prev=$src; src=$last; last=$a; done; src=$prev
h="${{last%%:*}}"; echo "rsync $h" >> "$CALLS"; [ -z "${{RSYNC_FAILS:-}}" ] || exit 12
[ -z "${{COPY_S:-}}" ] || exec sleep "$COPY_S"
for f in {model}/*; do cp -L "$f" "{tmp_path}/$h/model/"; done""")
    for h in ("w1", "w2"):
        (tmp_path / h).mkdir()
    return cuda


def test_the_model_is_copied_to_the_ray_workers_that_lack_it(workers, tmp_path):
    _pack(tmp_path / "model")
    _pack(tmp_path / "w1" / "model")
    half = _pack(tmp_path / "w2" / "model")
    (half / "model-layer-00.safetensors").unlink()
    rc, out = workers.run("2", "--cd", "off", MODEL_SYNC_NODES="w1 w2 off")
    assert rc == 0 and workers.calls("rsync") == ["rsync w2"], out
    assert (half / "model-layer-00.safetensors").read_text() == "x"
    assert "WARN: no ssh to Ray worker off" in out and len(workers.calls("grade")) == 1
    (half / "model-layer-00.safetensors").unlink()
    rc, out = workers.run("2", "--cd", "off", MODEL_SYNC_NODES="w1 w2", RSYNC_FAILS="1")
    assert rc == 4 and "could not copy the model to Ray worker w2" in out and len(workers.calls("server")) == 1, out


def test_the_model_is_not_copied_to_a_worker_without_room(workers, tmp_path):
    _pack(tmp_path / "model")
    rc, out = workers.run("2", "--cd", "off", MODEL_SYNC_NODES="w1", FREE_GIB="499")
    assert rc == 4 and "w1" in out and "499 GiB free" in out and workers.calls("rsync") == workers.calls("server") == [], out
    assert not (tmp_path / "w1" / "model").exists()
    rc, out = workers.run("2", "--cd", "off", MODEL_SYNC_NODES="w1", FREE_GIB="499", SKIP_DISK_CHECK="1")
    assert rc == 0 and workers.calls("rsync") == ["rsync w1"], out


def test_a_signal_ends_the_copy_to_a_worker(workers, tmp_path):
    _pack(tmp_path / "model")
    rc, out, s = workers.signal_while_grading(signal.SIGTERM, False, 1, "2", step="rsync", COPY_S="25", MODEL_SYNC_NODES="w1")
    assert rc == 143 and s < 10 and workers.calls("server") == [] and "FATAL" not in out, out


@pytest.mark.parametrize("args,nodes", [((), "10.0.0.2 10.0.0.3"), (("--shared-fs",), "")])
def test_sparks_launcher_names_the_workers_of_a_running_cluster(tmp_path, args, nodes):
    kit, venv = tmp_path / "kit", tmp_path / "venv" / "bin"
    (kit / "vllm_loop").mkdir(parents=True)
    venv.mkdir(parents=True)
    shutil.copy(SCRIPT.parent / "run_sparks_vllm_cluster.sh", kit)

    def stub(path, text):
        path.write_text(text)
        path.chmod(0o755)
    stub(kit / "run_friend_eval", '#!/bin/bash\necho "eval $* sync=[${MODEL_SYNC_NODES:-}]"\n')
    stub(venv / "python", '#!/bin/bash\ncase "$(cat)" in *ray.nodes*) echo 10.0.0.2; echo 10.0.0.3 ;; esac\n')
    stub(venv / "ray", f"#!{venv / 'python'}\n")
    stub(venv / "ssh", "#!/bin/bash\nexit 1\n")
    p = subprocess.run([BASH, str(kit / "run_sparks_vllm_cluster.sh"), "--iface", "lo", *args, "2"], capture_output=True,
                       text=True, timeout=60, stdin=subprocess.DEVNULL,
                       env={"PATH": f"{venv}:/usr/bin:/bin", "HOME": str(tmp_path)})
    assert p.returncode == 0 and f"eval 2 --backend vllm sync=[{nodes}]" in p.stdout, p.stdout + p.stderr


def _memory(m, gib):
    m.stub("awk", f'case "$*" in *MemTotal*) echo {gib} ;; *) exec /usr/bin/awk "$@" ;; esac')


def test_eight_sparks_get_the_shared_memory_settings(cuda, fullres, tmp_path):
    """TP=8 on 119 GiB nodes: 0.95 of the memory for vLLM and 23.6 GiB of pinned Engram tables do not fit in it."""
    _on_ray(cuda)
    cuda.extra.update(RAY_GPUS="8", RANKS="0 1 2 3 4 5 6 7")
    _pack(tmp_path / "model")
    small = '--engram-config {"disk_offload":true}', "--gpu-memory-utilization 0.80"
    for gib, want in ((119, small), (500, ('--engram-config {"cpu_offload":true}', "--gpu-memory-utilization 0.95"))):
        _memory(cuda, gib)
        rc, out = cuda.run("2", "--cd", "off")
        served = cuda.calls("server")[-1]
        assert rc == 0 and "--tensor-parallel-size 8" in served and all(w in served for w in want), out + served
    _memory(fullres, 119)
    rc, out = fullres.run()
    served = fullres.calls("server")[-1]
    assert rc == 0 and "--tensor-parallel-size 8" in served and all(w in served for w in small), out + served


@pytest.mark.parametrize("gib,tp,want", [(119, 8, "disk 0.82"), (119, 4, "disk 0.82"), (500, 8, "cpu 0.92")])
def test_cuda_launcher_settings_follow_the_memory(tmp_path, gib, tp, want):
    text = (SCRIPT.parent / "install_cuda.sh").read_text()
    block = text[text.index("HOST_RAM_GIB="):text.index("# 7. Write reusable")]
    p = subprocess.run([BASH, "-c", f'awk() {{ echo {gib}; }}; TP={tp}\n{block}\necho "$DEFAULT_ENGRAM $DEFAULT_UTIL"'],
                       capture_output=True, text=True)
    kind, util = want.split()
    assert p.stdout.strip() == f'{{"{kind}_offload":true}} {util}', p.stdout + p.stderr
