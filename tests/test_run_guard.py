"""GU1 (PLAN_C1_DOSE 7): tools/run_guard.sh attaches to the TRAINER pid under a with_gpu_lock-shaped wrapper, stays
attached, samples memory >= 3 times, and a planted step-time breach stops the run. RED reference: the old guard's
pattern ('[P]ython.*r0_train.py --round0') does not match a --capacity trainer at all (it exited "trainer gone" at once
for every c1 arm on 2026-11-01). Local processes (GUARD_EXEC=env), 1 s sampling; no GPU."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parent.parent
GUARD = TREE / "tools" / "run_guard.sh"
BASH = os.environ.get("TEST_BASH", "/bin/bash")  # macOS ships 3.2

STUB = r'''
import json, os, sys, time
run, n, slow_at = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
open(run + "/trainer.pid", "w").write(str(os.getpid()))
for s in range(1, n + 1):
    t0 = time.time(); time.sleep(0.7)
    t = 5.0 if s == slow_at else time.time() - t0
    with open(run + "/log.jsonl", "a") as f:
        f.write(json.dumps({"event": "step", "step": s, "t_step_s": t}) + "\n")
open(run + "/FINISHED", "w").write("1")
'''
WRAP = r'''#!/bin/bash
# with_gpu_lock-shaped: own process group, the job as a child, TERM -> kill the job
"$@" &
job=$!
trap 'kill -TERM $job 2>/dev/null; wait $job; exit 143' TERM
wait $job
'''


def _start(tmp, n, slow_at, flag="--capacity"):
    run = tmp / "run"
    run.mkdir()
    (tmp / "r0_train.py").write_text(STUB)
    (tmp / "wrap.sh").write_text(WRAP)
    w = subprocess.Popen(["/bin/bash", str(tmp / "wrap.sh"), sys.executable, str(tmp / "r0_train.py"), flag,
                          str(run), str(n), str(slow_at)], start_new_session=True)
    return run, w


def _guard(tmp, run, wpid, ref, **env_more):
    (tmp / "ref.json").write_text(json.dumps(ref))
    env = {**os.environ, "GUARD_EXEC": "env", "GUARD_PY": sys.executable, "GUARD_INTERVAL": "1", "GUARD_ATTACH_S": "20",
           "GUARD_FREE_GB": "0", **env_more}
    return subprocess.run([BASH, str(GUARD), str(wpid), str(run), str(tmp / "ref.json")], env=env,
                          capture_output=True, text=True, timeout=120)


def test_guard_attaches_to_trainer_samples_and_detects_exit(tmp_path):
    run, w = _start(tmp_path, 8, 0)
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 60})
    w.wait(timeout=30)
    tp = (run / "trainer.pid").read_text()
    assert f"guard attached pid={tp} " in g.stdout and str(w.pid) != tp, g.stdout
    samples = [l for l in g.stdout.splitlines() if " sample n=" in l]
    assert len(samples) >= 3 and all(f"pid={tp}" in l for l in samples), g.stdout
    assert "trainer exited" in g.stdout and g.returncode == 0 and (run / "FINISHED").exists()


def test_planted_step_time_breach_stops_the_run(tmp_path):
    run, w = _start(tmp_path, 30, 3)
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 2.0})
    w.wait(timeout=30)
    assert g.returncode == 3 and "TRIGGER: step 3 took 5.0s" in g.stdout, g.stdout
    assert not (run / "FINISHED").exists()  # the trainer was stopped before its 30 steps
    tp = int((run / "trainer.pid").read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(tp, 0)


def test_breach_between_samples_is_caught(tmp_path):
    """A slow step followed by fast steps inside one sample interval (the M5 real-chain run showed the latest-step-only
    check missing it): the guard checks every completed step."""
    run, w = _start(tmp_path, 30, 2)
    env_ref = {"step_time_limit_s": 2.0}
    (tmp_path / "ref.json").write_text(json.dumps(env_ref))
    env = dict(os.environ, GUARD_EXEC="env", GUARD_PY=sys.executable, GUARD_INTERVAL="4", GUARD_ATTACH_S="20",
               GUARD_FREE_GB="0")
    g = subprocess.run([BASH, str(GUARD), str(w.pid), str(run), str(tmp_path / "ref.json")], env=env,
                       capture_output=True, text=True, timeout=120)
    w.wait(timeout=30)
    assert g.returncode == 3 and "TRIGGER: step 2 took 5.0s" in g.stdout and not (run / "FINISHED").exists(), g.stdout


CONN = r'''#!/bin/bash
# stands in for ssh: no connection from the 2nd sample until <down for> s later
c="$(cat "$0.calls" 2>/dev/null || echo 0)"; echo $((c + 1)) > "$0.calls"
if [ -e "$0.downed" ]; then [ "$(date +%s)" -ge "$(cat "$0.downed")" ] || exit 255
elif [ "$c" -ge 3 ]; then echo $(( $(date +%s) + DOWN_S )) > "$0.downed"; exit 255; fi
exec "$@"
'''


def _conn(tmp):
    (tmp / "conn.sh").write_text(CONN)
    return f"/bin/bash {tmp / 'conn.sh'}"


def _alive(run):
    st = subprocess.run(["ps", "-o", "stat=", "-p", (run / "trainer.pid").read_text()], capture_output=True, text=True)
    return st.stdout.strip()[:1] not in ("", "Z")  # nobody may reap an orphan in a container


def test_stop_is_repeated_until_the_connection_is_back(tmp_path):
    run, w = _start(tmp_path, 60, 0)
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 60}, GUARD_EXEC=_conn(tmp_path), DOWN_S="6",
               GUARD_STOP_RETRY_S="1")
    alive = _alive(run)
    w.kill() if alive else w.wait(timeout=30)
    assert not alive and g.returncode == 3 and "stop confirmed" in g.stdout, g.stdout
    assert not (run / "FINISHED").exists()


def test_stop_that_never_arrives_is_not_reported_as_a_stop(tmp_path):
    run, w = _start(tmp_path, 25, 0)
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 60}, GUARD_EXEC=_conn(tmp_path), DOWN_S="600",
               GUARD_STOP_RETRY_S="1", GUARD_STOP_S="4")
    alive = _alive(run)
    w.terminate()
    w.wait(timeout=30)
    assert alive and g.returncode == 5 and "STOP NOT DELIVERED" in g.stdout, g.stdout


def test_trainer_is_stopped_when_its_wrapper_was_killed(tmp_path):
    import threading
    run, w = _start(tmp_path, 40, 6)
    threading.Thread(target=w.wait, daemon=True).start()
    threading.Timer(3, w.kill).start()  # SIGKILL: no cleanup, the trainer lives on
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 2.0})
    alive = _alive(run)
    if alive:
        os.kill(int((run / "trainer.pid").read_text()), 9)
    assert not alive and g.returncode == 3 and "TRIGGER: step 6" in g.stdout, g.stdout


def test_launcher_passes_on_an_undelivered_stop(tmp_path):
    """launch_guarded.sh with a stand-in ssh (runs the command here) and a stand-in guard."""
    import shutil
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "ssh").write_text('''#!/bin/bash
while [ "$1" = -o ]; do shift 2; done; shift
case "$*" in *launch*) echo 4242 ;; *HUP*) exit 255 ;; esac
''')
    (tmp_path / "bin" / "ssh").chmod(0o755)
    shutil.copy(TREE / "tools" / "launch_guarded.sh", tmp_path)
    for guard_rc, want in ((5, 5), (3, 3), (0, 255)):
        (tmp_path / "run_guard.sh").write_text(f'echo "guard attached pid=1 "; exit {guard_rc}\n')
        p = subprocess.run([BASH, str(tmp_path / "launch_guarded.sh"), "n", "-", "x"], capture_output=True, text=True,
                           timeout=60, env=dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}",
                                                LAUNCH_LOGDIR=str(tmp_path / "logs"), HOME=str(tmp_path)))
        assert p.returncode == want, p.stdout + p.stderr


def test_wrapper_without_trainer_fails_closed(tmp_path):
    import threading
    w = subprocess.Popen(["/bin/bash", "-c", "sleep 3"], start_new_session=True)
    threading.Thread(target=w.wait, daemon=True).start()  # reap it, as its real parent (the launcher) would
    (tmp_path / "run").mkdir()
    g = _guard(tmp_path, tmp_path / "run", w.pid, {})
    assert g.returncode == 2 and "exited before a trainer appeared" in g.stdout, g.stdout


def test_red_reference_old_pattern_misses_a_capacity_trainer(tmp_path):
    """The old guard's liveness probe on the same stub: no match -> it would have printed 'trainer gone' at once."""
    run, w = _start(tmp_path, 6, 0)
    time.sleep(1.0)
    old = subprocess.run(["pgrep", "-f", "[P]ython.*r0_train.py --round0"], capture_output=True, text=True)
    new = subprocess.run(["pgrep", "-f", "r0_train.py"], capture_output=True, text=True)
    w.wait(timeout=30)
    assert old.returncode == 1 and new.returncode == 0


# stands in for ssh: the first sample takes 5 s and is lost, and from then on the wrapper's pid is another process's
RECYCLED = r'''#!/bin/bash
c="$(cat "$0.calls" 2>/dev/null || echo 0)"; echo $((c + 1)) > "$0.calls"
[ "$c" -ge 1 ] || exec "$@"
[ "$c" -ge 2 ] || { sleep 5; exit 255; }
sed "s/\b$OLD_PID\b/$NEW_PID/g" | "$@"
'''


@pytest.mark.parametrize("steps", [60, 3])
def test_a_stranger_with_the_wrappers_pid_is_left_alone(tmp_path, steps):
    """A stop is repeated for up to 30 min: by then the wrapper can be gone and its pid given to something else. With 60
    steps the trainer still runs and must be stopped, with 3 it has ended on its own meanwhile."""
    import threading
    run, w = _start(tmp_path, steps, 0)
    threading.Thread(target=w.wait, daemon=True).start()
    stranger = subprocess.Popen(["sleep", "60"])
    (tmp_path / "conn.sh").write_text(RECYCLED)
    try:
        g = _guard(tmp_path, run, w.pid, {}, GUARD_EXEC=f"/bin/bash {tmp_path / 'conn.sh'}", OLD_PID=str(w.pid),
                   NEW_PID=str(stranger.pid))
        alive = _alive(run)
        if alive:
            os.kill(int((run / "trainer.pid").read_text()), 9)
        assert not alive and (run / "FINISHED").exists() == (steps == 3), g.stdout
        assert stranger.poll() is None and g.returncode == 3, g.stdout
    finally:
        stranger.kill()
        stranger.wait()


# the 2nd sample's ps waits until the trainer has ended: it was there a moment before
SLOW_PS = r'''#!/bin/bash
case "$*" in *rss=*)
  if [ -e "$0.sampled" ]; then while kill -0 "$4" 2>/dev/null; do sleep 0.1; done; fi
  touch "$0.sampled" ;;
esac
exec "$REAL_PS" "$@"
'''


def test_a_trainer_that_ends_during_a_sample_has_exited(tmp_path):
    run, w = _start(tmp_path, 5, 0)
    ps = tmp_path / "bin" / "ps"
    ps.parent.mkdir()
    ps.write_text(SLOW_PS)
    ps.chmod(0o755)
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 60}, REAL_PS=shutil.which("ps"),
               PATH=f"{ps.parent}:{os.environ['PATH']}")
    w.wait(timeout=30)
    assert (run / "FINISHED").exists() and g.returncode == 0 and "trainer exited samples=1" in g.stdout, g.stdout
