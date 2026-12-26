"""tools/friend_eval/run_friend_eval: a result directory made with other settings is refused, not resumed. The grader is
a stub that writes one row; no server, model or download."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "friend_eval" / "run_friend_eval"
BASH = os.environ.get("TEST_BASH", "bash")  # macOS ships 3.2
GRADER = """import json, pathlib, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = pathlib.Path(a["--out"])
(out / "config.20261201-000000.json").write_text(json.dumps({"max_tokens": int(a["--max-tokens"]), "server": a["--server"]}))
f = out / "results.jsonl"
rows = f.read_text() if f.exists() else ""
f.write_text(rows + json.dumps({"question_id": "q%d" % rows.count("\\n"), "passed": True}) + "\\n")
"""


@pytest.fixture
def kit(tmp_path):
    k = tmp_path / "kit"
    (k / "bench_data").mkdir(parents=True)
    shutil.copy(SCRIPT, k / "run_friend_eval")
    (k / "bench_data" / "lcb_eval.py").write_text(GRADER)
    for f in ("problems_lcb60_plus.jsonl", "all33.txt"):
        (k / "bench_data" / f).write_text("")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python3").symlink_to(sys.executable)
    return k


def _env(kit):
    return {"PATH": f"{kit.parent / 'bin'}:/usr/bin:/bin", "HOME": str(kit.parent)}


def _endpoint(kit, *args):
    p = subprocess.run([BASH, str(kit / "run_friend_eval"), "--endpoint", *args], env=_env(kit), capture_output=True,
                       text=True, timeout=60)
    return p.returncode, p.stdout + p.stderr


def test_endpoint_runs_with_other_settings_do_not_share_results(kit):
    rows = kit / "results" / "endpoint" / "results.jsonl"
    assert _endpoint(kit, "http://a:1")[0] == 0 and _endpoint(kit, "http://a:1/")[0] == 0  # a plain resume
    assert len(rows.read_text().splitlines()) == 2
    for args, what in ((["http://a:1", "--max-tokens", "65536"], "max_tokens: 32768 there, 65536 now"),
                       (["http://b:1"], "server: http://a:1 there, http://b:1 now")):
        rc, out = _endpoint(kit, *args)
        assert rc == 2 and what in out
        (kit / "results" / "endpoint" / "friend_run.json").unlink(missing_ok=True)  # a directory from before the check
        rc, out = _endpoint(kit, *args)
        assert rc == 2 and what in out
        assert _endpoint(kit, "http://a:1")[0] == 0
    assert len(rows.read_text().splitlines()) == 4
    assert _endpoint(kit, "http://b:1", "--arm-label", "b")[0] == 0  # its own directory
    assert _endpoint(kit, "http://b:1", "--effort", "low,high", "--shard", "1/2")[0] == 0
    for d in ("endpoint_elow_shard1of2", "endpoint_ehigh_shard1of2"):  # the names the grader is given
        assert sorted(p.name for p in (kit / "results" / d).glob("*.json*")) == [
            "batch_meta.json", "config.20261201-000000.json", "friend_run.json", "results.jsonl"]


def test_a_moved_endpoint_can_be_confirmed_and_resumed(kit):
    """The same server behind a new address (a new port, a restarted pod) must not cost the finished problems."""
    d = kit / "results" / "endpoint"
    assert _endpoint(kit, "http://a:1")[0] == 0
    for before_the_check in (False, True):
        if before_the_check:
            (d / "friend_run.json").unlink()
        rc, out = _endpoint(kit, "http://b:1" if not before_the_check else "http://c:1")
        assert rc == 2 and "only the address" in out
        cmd = next(x for x in out.splitlines() if x.strip().startswith("echo "))
        subprocess.run([BASH, "-c", cmd], check=True)
        assert _endpoint(kit, "http://b:1" if not before_the_check else "http://c:1")[0] == 0
    assert len((d / "results.jsonl").read_text().splitlines()) == 3
    assert "only the address" not in _endpoint(kit, "http://d:1", "--max-tokens", "9")[1]


def test_local_backends_compare_pack_adapter_and_omega(kit, tmp_path):
    text = SCRIPT.read_text()
    a = text.index("check_out_dirs() {")
    fn = text[a:text.index("\n}\n", a) + 3]
    pack, adapter, res = tmp_path / "pack", tmp_path / "step-000300", tmp_path / "res"
    for d in (pack, adapter):
        d.mkdir()
    (pack / "config.json").write_text("1.75bpw")
    (adapter / "loop.json").write_text("one")

    def check(omega="0.3", prefix="fullres_", shard=""):
        code = (f"set -uo pipefail\nPY=python3 OUT_ROOT={res} MAX_TOKENS=32768 BACKEND=vllm CKPT_NAME=step-000300 "
                f"CKPT_DIR={adapter} USE_EFFORT_SUFFIX=1 SHARD_TAG='{shard}'\nEFFORTS=(high low)\n"
                f"CELLS=(2:0.0:T2 2:{omega}:T2_cd)\n{fn}check_out_dirs '{prefix}' '{pack}'\necho checked\n")
        p = subprocess.run([BASH, "-c", code], env=_env(kit), capture_output=True, text=True, timeout=60)
        assert (p.returncode == 0) == ("checked" in p.stdout), p.stderr
        return p.returncode, p.stderr
    assert check() == (0, "") and check() == (0, "")
    names = {p.name for p in res.iterdir()}
    assert names == {f"fullres_step-000300_{t}_e{e}" for t in ("T2", "T2_cd") for e in ("high", "low")}
    assert check(omega="0.5")[0] == 0  # no results yet: nothing to protect
    assert check()[0] == 0
    (res / "fullres_step-000300_T2_cd_elow" / "results.jsonl").write_text('{"question_id": "a", "passed": false}\n')
    assert check() == (0, "")
    rc, err = check(omega="0.5")
    assert rc == 2 and "omega: 0.3 there, 0.5 now" in err and err.count("FATAL") == 1
    for f, was in ((pack / "config.json", "1.75bpw"), (adapter / "loop.json", "one")):
        f.write_text("other")
        assert check()[0] == 2
        f.write_text(was)
    (res / "fullres_step-000300_T2_cd_elow" / "friend_run.json").unlink()
    rc, err = check(omega="0.5")
    assert rc == 0 and "do not record max_tokens, model_sha256, adapter_sha256, omega" in err  # cannot tell: says so
