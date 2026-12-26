"""tools/bench/swe_mini.py: the SWE-bench Verified-mini driver (mini-swe-agent bash-block protocol on native arm64
images, graded by swebench 4.1.0).

The unit tests need only the stdlib. The end-to-end test runs the driver in the swebench venv against a scripted fake
OpenAI server, on two real instances: one applies the gold patch via a heredoc and must grade resolved, the other
submits an empty patch after a format error. It needs docker, the venv and the two arm64 instance images, and skips
otherwise."""
import json
import os
import shutil
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "bench"))
import swe_mini as S  # noqa: E402

RESOLVE_ID = "django__django-12209"   # scripted: cat, gold patch via heredoc, git diff > patch.txt, submit
EMPTY_ID = "sphinx-doc__sphinx-8721"  # scripted: a two-block format error, ls, empty patch.txt, submit


def _docker_ok():
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _image_ok(iid):
    r = subprocess.run(["docker", "image", "inspect", "--format", "{{.Architecture}}", S.image_name(iid)],
                       capture_output=True, text=True, timeout=60)
    return r.returncode == 0 and r.stdout.strip() == "arm64"


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _model(server="http://127.0.0.1:9", **kw):
    sampling = {"reasoning_effort": "high", "max_tokens": 32768, "temperature": 1.0, "top_p": 1.0, "seed": 42}
    return S.SushiTextModel(server=server, model="dsv41", sampling=sampling, observation_template="",
                            format_error_template="", **kw)


# ---- unit ------------------------------------------------------------------------------------------------------------
def test_reasoning_never_goes_back_to_the_server():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "THOUGHT: x\n```mswea_bash_command\nls\n```",
             "reasoning_content": "SECRET", "tool_calls": None, "extra": {"response": {"reasoning_content": "SECRET"}}},
            {"role": "user", "content": "<returncode>0</returncode>", "extra": {"raw_output": "a"}},
            {"role": "exit", "content": "", "extra": {}}]
    p = _model().payload(msgs)
    assert "SECRET" not in json.dumps(p)
    assert [set(m) for m in p["messages"]] == [{"role", "content"}] * 4
    assert p["reasoning_effort"] == "high" and p["max_tokens"] == 32768 and p["temperature"] == 1.0
    assert p["top_p"] == 1.0 and p["seed"] == 42 and p["model"] == "dsv41" and p["stream"] is False
    assert "top_k" not in p and "tools" not in p


def test_context_overflow_is_an_outcome_and_a_dead_server_stops_the_run():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            code, msg = (400, "Prompt exceeds maximum context length: 70000 tokens requested, 65536 available") \
                if self.server.mode == "overflow" else (500, "boom")
            body = json.dumps({"error": {"message": msg, "type": "invalid_request_error"}}).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = _serve(H)
    url = f"http://127.0.0.1:{srv.server_port}"
    srv.mode = "overflow"
    with pytest.raises(S.ContextOverflow):
        _model(url, retries=0, request_timeout=30)._post({"messages": []})
    srv.mode = "500"
    with pytest.raises(S.ServerDown):
        _model(url, retries=0, request_timeout=30)._post({"messages": []})
    srv.shutdown()
    srv.server_close()
    with pytest.raises(S.ServerDown):  # connection refused
        _model(url, retries=0, request_timeout=30)._post({"messages": []})


def test_an_error_sent_with_status_200_is_a_request_failure(monkeypatch):
    replies = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(replies.pop(0)).encode())

    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    srv = _serve(H)
    post = _model(f"http://127.0.0.1:{srv.server_port}", retries=1, request_timeout=30)._post
    bad, good = {"error": {"message": "overloaded"}}, {"choices": [{"message": {"content": "x"}}]}
    replies[:] = [bad, good]
    assert post({"messages": []}) == good
    replies[:] = [bad, {"choices": []}]
    with pytest.raises(S.ServerDown, match="without an answer"):
        post({"messages": []})
    for slow in ("The upstream provider took too long to respond", "Request is taking too long"):
        replies[:] = [{"error": {"message": slow}}, good]  # a timeout, not a prompt that does not fit
        assert post({"messages": []}) == good
    for full in ("This model's maximum context length is 65536 tokens", "Prompt is too long", "input too long"):
        replies[:] = [{"error": {"message": full}}]
        with pytest.raises(S.ContextOverflow):
            post({"messages": []})
    srv.shutdown()
    srv.server_close()


def test_summary_counts_resolved_over_the_valid_set():
    rows = [{"instance_id": f"i{k}", "repo": "django/django" if k < 3 else "sphinx-doc/sphinx", "arm": "base",
             "exit_status": "Submitted", "steps": 10, "patch_chars": 5, "prompt_tokens": 100, "completion_tokens": 50,
             "reasoning_tokens": 20, "peak_prompt_tokens": 40 + k, "cap_hits": 0, "format_errors": 0, "wall_s": 60}
            for k in range(4)]
    grades = {"i0": {"completed": True, "resolved": True}, "i1": {"completed": True, "resolved": False},
              "i2": {"completed": False, "resolved": False, "error": "empty_patch"},
              "i3": {"completed": True, "resolved": True}}
    s = S.summarize(rows, grades, n_ids=5)
    assert s["resolved"] == 2 and s["resolved_rate"] == 0.4 and s["resolved_rate_attempted"] == 0.5
    assert s["empty_patch"] == 1 and s["grade_errors"] == 0 and s["max_peak_prompt_tokens"] == 43
    assert s["by_repo"]["django/django"] == {"n": 3, "resolved": 1, "rate": 1 / 3}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """swebench 4.1.0's run_instance as far as eval_patch sees it: an existing report is the answer, whatever the patch;
    else the patch is written to patch.diff and tried ('good' in it resolves)."""
    ran = []

    def run_instance(spec, pred, rm_image, force_rebuild, client, run_id, timeout):
        d = Path("logs") / run_id / pred["model_name_or_path"] / spec.instance_id
        if (d / "report.json").exists():
            return
        d.mkdir(parents=True, exist_ok=True)
        ran.append(pred["model_patch"])
        (d / "patch.diff").write_text(pred["model_patch"])
        (d / "run_instance.log").write_text("Test runtime: 12.50 seconds")
        (d / "report.json").write_text(json.dumps({spec.instance_id: {"resolved": "good" in pred["model_patch"]}}))

    for name, attrs in {"swebench": {}, "swebench.harness": {},
                        "swebench.harness.constants": {"RUN_EVALUATION_LOG_DIR": Path("logs")},
                        "swebench.harness.run_evaluation": {"run_instance": run_instance}}.items():
        mod = types.ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.chdir(tmp_path)
    images = {"img": "sha256:1"}
    client = types.SimpleNamespace(images=types.SimpleNamespace(get=lambda k: types.SimpleNamespace(id=images[k])))
    spec = types.SimpleNamespace(instance_id="i1", instance_image_key="img")
    return types.SimpleNamespace(ran=ran, images=images, logs=tmp_path / "logs" / "r" / "arm",
                                 grade=lambda patch: S.eval_patch(spec, patch, "arm", "r", client))


def test_a_changed_patch_is_graded_and_not_given_the_old_verdict(harness):
    assert harness.grade("good\n")["resolved"]
    again = harness.grade("good\n")  # a resume: from the report
    assert again["resolved"] and again["wall_s"] is None and harness.ran == ["good\n"]
    r = harness.grade("bad\n")
    assert r["completed"] and not r["resolved"] and r["wall_s"] is not None and harness.ran == ["good\n", "bad\n"]
    kept, = harness.logs.glob("i1.stale-*")  # the old logs are not lost
    assert (kept / "patch.diff").read_text() == "good\n" and (kept / "report.json").exists()


def test_a_report_of_a_rebuilt_image_is_not_reused(harness):
    harness.grade("good\n")
    harness.images["img"] = "sha256:2"
    harness.grade("good\n")
    assert len(harness.ran) == 2
    harness.grade("good\n")
    del harness.images["img"]  # the image is gone, the verdict on this patch stays
    assert harness.grade("good\n")["resolved"] and len(harness.ran) == 2


def test_an_older_report_without_an_image_id_counts_for_its_own_patch(harness):
    harness.grade("good\n")
    (harness.logs / "i1" / "image_id.txt").unlink()
    assert harness.grade("good\n")["resolved"] and len(harness.ran) == 1
    assert not harness.grade("bad\n")["resolved"] and len(harness.ran) == 2


def test_grade_reads_relative_ids_and_dataset_from_where_it_was_started(tmp_path, monkeypatch):
    docker = types.ModuleType("docker")
    docker.from_env = lambda **k: None
    monkeypatch.setitem(sys.modules, "docker", docker)
    monkeypatch.setattr(S, "_renice", lambda *a: None)
    monkeypatch.setattr(S, "check_pins", lambda: None)
    monkeypatch.setattr(S, "wait_for_memory", lambda *a: None)
    monkeypatch.setattr(S, "arm64_spec", lambda inst: inst)
    monkeypatch.setattr(S, "eval_patch", lambda *a: {"completed": True, "resolved": True})
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.jsonl").write_text('{"instance_id": "i1"}\n')
    (tmp_path / "ids.txt").write_text("i1\ni2\ni3\ni4\n")
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "results.jsonl").write_text(json.dumps(
        {"instance_id": "i1", "repo": "r", "arm": "base", "exit_status": "Submitted", "patch": "x"}) + "\n")
    S.main(["grade", "--out", "o", "--dataset", "data.jsonl", "--ids", "ids.txt"])
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert (summary["n"], summary["n_ids"], summary["resolved_rate"]) == (1, 4, 0.25)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no such --ids file"):
        S.main(["grade", "--out", "o", "--dataset", "data.jsonl", "--ids", "missing.txt"])


# ---- end to end ------------------------------------------------------------------------------------------------------
def _venv_ok():
    if not S.VENV_PY.exists():
        return False
    r = subprocess.run([str(S.VENV_PY), "-I", "-c", "import swebench, minisweagent"], capture_output=True,
                       env={**os.environ, "MSWEA_SILENT_STARTUP": "1"}, timeout=120)
    return r.returncode == 0


needs_stack = pytest.mark.skipif(not (_docker_ok() and _venv_ok()), reason="needs docker and the swebench venv")


def _block(cmd, thought="THOUGHT: next step."):
    return f"{thought}\n\n```mswea_bash_command\n{cmd}\n```"


def _scripts(insts):
    gold = insts[RESOLVE_ID]["patch"]
    files = [ln.split(" b/", 1)[1] for ln in gold.splitlines() if ln.startswith("diff --git ")]
    resolve = [_block(f"head -5 {files[0]}"),
               _block(f"cat > /tmp/fix.patch <<'SWE_MINI_EOF'\n{gold}SWE_MINI_EOF\n"
                      "git apply /tmp/fix.patch && git status --short"),
               _block(f"git diff -- {' '.join(files)} > patch.txt && cat patch.txt"),
               _block("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt")]
    empty = ["THOUGHT: two at once.\n```mswea_bash_command\nls\n```\n```mswea_bash_command\npwd\n```",
             _block("ls"), _block("git diff > patch.txt"),
             _block("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt")]
    return {RESOLVE_ID: resolve, EMPTY_ID: empty}


@needs_stack
def test_end_to_end_scripted_agent_is_graded(tmp_path):
    for iid in (RESOLVE_ID, EMPTY_ID):
        if not _image_ok(iid):
            pytest.skip(f"arm64 image for {iid} not built (tools/bench/swe_mini.py build)")
    insts = {r["instance_id"]: r for r in [json.loads(x) for x in subprocess.run(
        [str(S.VENV_PY), "-I", "-c", "import sys, json; sys.path.insert(0, sys.argv[1]); import swe_mini as S; "
         "[print(json.dumps(r)) for r in S.load_instances() if r['instance_id'] in sys.argv[2:]]",
         str(ROOT / "tools" / "bench"), RESOLVE_ID, EMPTY_ID], capture_output=True, text=True, check=True,
        env={**os.environ, "MSWEA_SILENT_STARTUP": "1"}).stdout.splitlines()]}
    scripts = _scripts(insts)
    seen, step = [], {RESOLVE_ID: 0, EMPTY_ID: 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"data": [{"id": "dsv41"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(req)
            task = req["messages"][1]["content"]
            iid = RESOLVE_ID if insts[RESOLVE_ID]["problem_statement"].strip()[:200] in task else EMPTY_ID
            k = step[iid]
            step[iid] += 1
            content = scripts[iid][min(k, len(scripts[iid]) - 1)]
            self._send({"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": content, "reasoning_content": f"RSN-{iid}-{k}"}}],
                "usage": {"prompt_tokens": 1000 + 100 * k, "completion_tokens": 50,
                          "completion_tokens_details": {"reasoning_tokens": 20}}})

    srv = _serve(H)
    ids = tmp_path / "ids.txt"
    ids.write_text(f"{RESOLVE_ID}\n{EMPTY_ID}\n")
    out = tmp_path / "out"
    cmd = ["nice", "-n", "15", str(S.VENV_PY), str(ROOT / "tools" / "bench" / "swe_mini.py"), "run",
           "--server", f"http://127.0.0.1:{srv.server_port}", "--arm", "e2e", "--out", str(out), "--ids", str(ids)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    summ = json.loads((out / "summary.json").read_text())
    per = {r["instance_id"]: r for r in summ["per_instance"]}
    assert summ["n"] == 2 and summ["resolved"] == 1 and summ["submitted"] == 2
    assert per[RESOLVE_ID]["resolved"] and per[RESOLVE_ID]["graded"] and per[RESOLVE_ID]["steps"] == 4
    assert per[RESOLVE_ID]["completion_tokens"] == 200 and per[RESOLVE_ID]["peak_prompt_tokens"] == 1300
    assert not per[EMPTY_ID]["resolved"] and per[EMPTY_ID]["grade_error"] == "empty_patch"
    assert per[EMPTY_ID]["format_errors"] == 1 and per[EMPTY_ID]["steps"] == 4
    # the run card's settings on every request; reasoning stays in the trajectory, never in a request
    assert len(seen) == 8
    for req in seen:
        assert req["model"] == "dsv41" and req["reasoning_effort"] == "high" and req["max_tokens"] == 32768
        assert req["temperature"] == 1.0 and req["top_p"] == 1.0 and "tools" not in req
        assert all(set(m) == {"role", "content"} for m in req["messages"])
        assert "RSN-" not in json.dumps(req)
    traj = json.loads((out / "traj" / f"{RESOLVE_ID}.traj.json").read_text())
    assert traj["info"]["exit_status"] == "Submitted" and "RSN-" in json.dumps(traj)
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert {r["instance_id"] for r in rows} == {RESOLVE_ID, EMPTY_ID}
    assert "not raw and" in next(r for r in rows if r["instance_id"] == RESOLVE_ID)["patch"]
    cfg = json.loads(next(out.glob("config.*.json")).read_text())
    assert cfg["scaffold"]["agent"]["step_limit"] == 100 and cfg["model"] == "dsv41"
    srv.shutdown()
    srv.server_close()
    # resumable: everything is recorded, so the rerun asks nothing of the (now dead) server and re-grades from cache
    p2 = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    assert p2.returncode == 0, p2.stdout[-3000:] + p2.stderr[-3000:]
    assert len(seen) == 8 and len((out / "results.jsonl").read_text().splitlines()) == 2
    assert json.loads((out / "summary.json").read_text())["resolved"] == 1


@needs_stack
def test_a_dead_server_mid_run_records_nothing(tmp_path):
    if not _image_ok(EMPTY_ID):
        pytest.skip(f"arm64 image for {EMPTY_ID} not built")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = _serve(H)
    ids = tmp_path / "ids.txt"
    ids.write_text(EMPTY_ID + "\n")
    out = tmp_path / "out"
    p = subprocess.run(["nice", "-n", "15", str(S.VENV_PY), str(ROOT / "tools" / "bench" / "swe_mini.py"), "run",
                        "--server", f"http://127.0.0.1:{srv.server_port}", "--model", "dsv41", "--retries", "0",
                        "--out", str(out), "--ids", str(ids)], capture_output=True, text=True, timeout=600)
    srv.shutdown()
    srv.server_close()
    assert p.returncode != 0 and "model server failed" in (p.stdout + p.stderr)
    assert not (out / "results.jsonl").exists()
