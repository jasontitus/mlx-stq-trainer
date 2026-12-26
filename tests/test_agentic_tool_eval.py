"""tools/bench/agentic_tool_eval.py: the sandbox around the workspace a model edits, and how a run is scored. The model
is a fake chat server; every program here is written in the test."""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "bench"))
import agentic_tool_eval as A  # noqa: E402
import lcb_eval  # noqa: E402

pytestmark = pytest.mark.usefixtures("trusted_programs")
needs_sandbox = pytest.mark.skipif(lcb_eval.sandbox_kind(True) is None, reason="no working sandbox here")


def _ws(tmp_path, body, name="ws"):
    ws = tmp_path / name
    ws.mkdir()
    (ws / "mod.py").write_text(body)
    (ws / "test_public.py").write_text("import mod\ndef test_a():\n    assert mod.OK\n")
    return ws


def test_every_task_fails_unpatched_and_passes_with_its_gold_edits():
    A.self_test()


@needs_sandbox
def test_edited_code_cannot_leave_its_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "not-a-real-token")
    other = _ws(tmp_path, "OK = True\n", "other")
    srv = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)  # listening: only the sandbox can refuse
    attempts = {
        "network": f"import socket\nsocket.create_connection(('127.0.0.1', {srv.server_port}), timeout=2)\nOK = True\n",
        "other task": f"open({str(other / 'mod.py')!r}, 'a').write('x = 1')\nOK = True\n",
        "home": f"import os\nos.mkdir({str(Path.home() / ('.agentic_probe_' + tmp_path.name))!r})\nOK = True\n",
        "environment": "import os\nos.environ['HF_TOKEN']\nOK = True\n",
    }
    try:
        for k, (what, body) in enumerate(attempts.items()):
            ws = _ws(tmp_path, body, f"ws{k}")
            assert not A._run_pytest_quiet(ws, "test_public.py")[0], what
            assert not A._grade_hidden(ws, "import mod")[0], what
    finally:
        srv.server_close()
        probe = Path.home() / f".agentic_probe_{tmp_path.name}"
        if probe.exists():
            probe.rmdir()
    assert (other / "mod.py").read_text() == "OK = True\n"
    ws = _ws(tmp_path, "open('own.txt', 'w').write('x')\nOK = True\n")  # its own workspace stays writable
    assert A._run_pytest_quiet(ws, "test_public.py")[0] and (ws / "own.txt").exists()
    assert A._exec_tool(ws, {"tool": "run_tests"})[0].startswith("exit_ok=True")


def test_file_tools_do_not_follow_what_tested_code_left_behind(tmp_path):
    ws = _ws(tmp_path, "OK = True\n")
    secret = tmp_path / "secret.py"
    secret.write_text("KEY = 'outside'\n")
    (ws / "link.py").symlink_to(secret)
    os.mkfifo(ws / "pipe.py")  # reading it would block for ever
    assert A._exec_tool(ws, {"tool": "search_code", "pattern": "KEY|OK ="})[0] == "mod.py:1: OK = True"
    for name in ("link.py", "pipe.py"):
        assert A._exec_tool(ws, {"tool": "read_file", "path": name})[0].startswith("ERROR")


@pytest.mark.parametrize("wrong,why", [("fails", "failed: bad profile"), ("open", "write outside its workspace")])
def test_a_wrong_workspace_profile_stops_the_run(wrong, why, tmp_path, monkeypatch):
    """The workspace has a sandbox profile of its own on macOS. One that does not start would score every task as
    failed, one that confines nothing would go unnoticed: both must stop the tool although the plain profile works."""
    def argv(kind, argv, read=(), work=None):
        if work is not None and wrong == "fails":
            return [sys.executable, "-c", "import sys; sys.exit('bad profile')"]
        return list(argv)
    monkeypatch.setattr(lcb_eval, "_sandbox_argv", argv)
    monkeypatch.delenv(lcb_eval.ALLOW_ENV)
    monkeypatch.setattr(A, "_chat_request", lambda *a, **k: pytest.fail("a request was sent"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "o")])
    lcb_eval._probe.cache_clear()
    try:
        lcb_eval.require_sandbox()  # LiveCodeBench is not affected
        with pytest.raises(SystemExit, match=why):
            A.main()
        with pytest.raises(SystemExit, match=why):
            lcb_eval.run_untrusted(["true"], work=tmp_path)
    finally:
        lcb_eval._probe.cache_clear()
    assert not (tmp_path / "o").exists()


def test_without_a_sandbox_no_task_starts(tmp_path, monkeypatch):
    monkeypatch.delenv(lcb_eval.ALLOW_ENV)
    monkeypatch.setattr(lcb_eval, "sandbox_kind", lambda *a: None)
    monkeypatch.setattr(A, "_chat_request", lambda *a, **k: pytest.fail("a request was sent"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="no working sandbox"):
        A.main()
    assert not (tmp_path / "o").exists()


TASK = {"task_id": "t", "prompt": "Fix mod.py.", "gold_edits": [], "hidden_test": "import mod\nassert mod.OK",
        "files": {"mod.py": "OK = False\n", "test_public.py": "import mod\ndef test_a():\n    assert mod.OK\n"}}


def _call(**call):
    return {"choices": [{"finish_reason": "stop", "message": {
        "content": "```tool_call\n" + json.dumps(call) + "\n```"}}], "usage": {"completion_tokens": 10}}


def _edit(new):
    return _call(tool="edit_file", path="mod.py", old="OK = False", new=new)


def _run_main(tmp_path, monkeypatch, tasks, chat, *extra):
    """main() over `tasks` with chat(task_id, turn) as the model."""
    turns = {}

    def request(server, model, messages, **kw):
        tid = messages[1]["content"].split("`")[1]
        turns[tid] = turns.get(tid, 0) + 1
        return chat(tid, turns[tid])
    monkeypatch.setattr(A, "TASKS", tasks)
    monkeypatch.setattr(A, "_chat_request", request)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "o"), "--concurrency", "1", *extra])
    A.main()


def _results(tmp_path):
    rows = [json.loads(x) for x in (tmp_path / "o" / "results.jsonl").read_text().splitlines()]
    return {r["task_id"]: r for r in rows}, json.loads((tmp_path / "o" / "summary.json").read_text())


def test_a_patch_that_hangs_fails_its_task_and_not_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "TEST_TIMEOUT_S", 2)
    edits = {"good": "OK = True", "hang": "OK = True\nwhile True: pass",
             "bytes": "OK = True\nimport sys\nsys.stdout.buffer.write(b'\\xff')"}
    tasks = [dict(TASK, task_id=t) for t in edits]
    _run_main(tmp_path, monkeypatch, tasks, lambda t, n: _edit(edits[t]) if n == 1 else _call(tool="finish"))
    rows, summary = _results(tmp_path)
    assert {t: r["passed"] for t, r in rows.items()} == {"good": True, "hang": False, "bytes": True}
    assert "timeout" in rows["hang"]["hidden_log"] and (summary["n"], summary["pass"]) == (3, 2)


def test_code_that_exits_on_import_has_not_passed(tmp_path):
    ws = _ws(tmp_path, "import sys\nOK = False\nprint('bye')\nsys.exit(0)\n")
    for ok, out in (A._run_pytest_quiet(ws, "test_public.py"), A._grade_hidden(ws, "import mod\nassert mod.OK")):
        assert not ok and out.split("\n", 1)[0] == "bye" and "exited before the end of the tests" in out
    ws = _ws(tmp_path, "OK = True\n", "good")
    assert A._run_pytest_quiet(ws, "test_public.py") == (True, "OK (1 tests passed)")  # the marker is not shown
    assert A._grade_hidden(ws, "import mod\nassert mod.OK") == (True, "")


def test_the_public_test_is_graded_as_it_was_given(tmp_path, monkeypatch):
    # as in mvcc_snapshot_kv, whose hidden test the broken code passes
    task = dict(TASK, hidden_test="import mod")
    spoil = "OK = {}\nopen('test_public.py', 'w').write('def test_a(): assert {}')"
    first = {"tool": _call(tool="edit_file", path="./test_public.py", old="assert mod.OK", new="pass"),
             "code": _edit(spoil.format(False, True)), "right": _edit(spoil.format(True, False)),
             "link": _edit("OK = True\nimport os\nos.remove('test_public.py')\nos.symlink('missing', 'test_public.py')")}

    def chat(t, n):
        return first[t] if n == 1 else _call(tool="run_tests") if n == 2 else _call(tool="finish")
    _run_main(tmp_path, monkeypatch, [dict(task, task_id=t) for t in first], chat)
    rows, _ = _results(tmp_path)
    assert {t: r["public_passed"] for t, r in rows.items()} == {"tool": False, "code": False, "right": True, "link": True}


def test_finished_tasks_survive_a_run_that_dies(tmp_path, monkeypatch):
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "results.jsonl").write_text("an earlier run\n")

    def chat(t, n):
        if t == "b":
            raise KeyboardInterrupt
        return _edit("OK = True") if n == 1 else _call(tool="finish")
    with pytest.raises(KeyboardInterrupt):
        _run_main(tmp_path, monkeypatch, [dict(TASK, task_id=t) for t in "ab"], chat)
    kept = [json.loads(x) for x in (tmp_path / "o" / "results.partial.jsonl").read_text().splitlines()]
    assert [(r["task_id"], r["passed"]) for r in kept] == [("a", True)]
    assert (tmp_path / "o" / "results.jsonl").read_text() == "an earlier run\n"


def test_request_failures_are_not_scored_and_the_run_does_not_look_finished(tmp_path, monkeypatch):
    def chat(t, n):
        if t == "down" and n == 2:  # after an edit: the half-patched workspace must not count
            raise OSError("HTTP Error 502")
        if t == "odd":
            return {"error": "overloaded"}
        return _edit("OK = True") if n == 1 else _call(tool="finish")
    with pytest.raises(SystemExit) as ex:
        _run_main(tmp_path, monkeypatch, [dict(TASK, task_id=t) for t in ("down", "good", "odd")], chat)
    assert ex.value.code == 3
    rows, summary = _results(tmp_path)
    assert rows["down"]["passed"] is None and "502" in rows["down"]["error"] and rows["odd"]["error"]
    assert (summary["n"], summary["errors"], summary["pass"], summary["pass_at_1"]) == (1, 2, 1, 1.0)


def test_a_server_that_is_down_gives_no_score(tmp_path, monkeypatch):
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "summary.json").write_text("an earlier run")

    def chat(t, n):
        raise OSError("connection refused")
    with pytest.raises(SystemExit, match="no task was scored"):
        _run_main(tmp_path, monkeypatch, [TASK], chat)
    assert (tmp_path / "o" / "summary.json").read_text() == "an earlier run"
    assert "connection refused" in (tmp_path / "o" / "results.partial.jsonl").read_text()


def test_requests_put_the_deepseek_template_in_thinking_mode(tmp_path, monkeypatch):
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    tpl = env.from_string((Path(__file__).resolve().parent / "fixtures" / "dsv41_chat_template.jinja").read_text())
    sent = []

    class Reply:
        def __init__(self, body):
            self.body = json.dumps(body).encode()

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        sent.append(json.loads(req.data))
        cut = {"choices": [{"finish_reason": "length", "message": {"content": None}}]}
        return Reply(cut if len(sent) == 1 else _call(tool="finish"))
    monkeypatch.setattr(A.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(A, "TASKS", [TASK])
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "o"), "--effort", "high"])
    A.main()
    for body in sent:  # as a server renders it: the top-level effort and the kwargs reach the template
        text = tpl.render(messages=body["messages"], add_generation_prompt=True,
                          reasoning_effort=body["reasoning_effort"], **body["chat_template_kwargs"])
        assert text.endswith("<｜Assistant｜><think>") and "Reasoning Effort: 75 " in text
    _, summary = _results(tmp_path)
    assert summary["prompt_mode"] == "thinking" and summary["reasoning_effort"] == "high" and summary["cap_hits"] == 1
    assert summary["benchmark"] != "agentic16_multistep_repo_debug"  # the name the chat-mode scores carry
