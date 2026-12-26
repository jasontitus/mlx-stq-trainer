"""vllm_looped_dsv41/run/run_main.sh, P4 only: once the export is there the stock calibration's client must be gone, or it
goes on against the loop server and records its answers as the stock arm. The real lines run with stubs around them."""
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent / "vllm_looped_dsv41" / "run" / "run_main.sh"
CLIENT = """import os, sys, time
open("client.pid", "w").write(str(os.getpid()))
open("client.args", "w").write(" ".join(sys.argv[1:]))
time.sleep(20)
"""


def test_the_stock_calibration_ends_with_the_stock_server(tmp_path):
    text = RUN.read_text()
    p4 = text[text.index("LCB() {"):text.index("stop_server\n\nlog \"P5")]
    (tmp_path / "lcb").mkdir()
    (tmp_path / "x").mkdir()
    (tmp_path / "lcb" / "lcb_eval.py").write_text(CLIENT)
    code = f"""set -uo pipefail
W={tmp_path}; X=$W/x; R=$W/results; EXPORT_WAIT_MIN=1; EXPORT_POLL_S=0.2; REPO=r; REV=v; cd $W
log() {{ echo "$*"; }}; finish() {{ exit "$1"; }}; bgwait() {{ "$@" & wait $!; }}; start_server() {{ :; }}; score_sets() {{ :; }}
( for i in $(seq 100); do [ -s $W/client.args ] && break; sleep 0.1; done; echo exp > $X/READY ) &
{p4}
echo "alive: $(ps -o stat= -p $(cat $W/client.pid) | grep -v Z)"
"""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python").symlink_to(sys.executable)
    t0 = time.time()
    p = subprocess.run(["bash", "-c", code], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                       env={"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"})
    subprocess.run(["kill", (tmp_path / "client.pid").read_text()], capture_output=True)
    assert p.returncode == 0 and "alive: \n" in p.stdout and time.time() - t0 < 15, p.stdout + p.stderr
    args = (tmp_path / "client.args").read_text()
    assert "--arm vllm-stock --seed 42 " in args and args.endswith(f"--out {tmp_path}/results/lcb-stock-s42")
