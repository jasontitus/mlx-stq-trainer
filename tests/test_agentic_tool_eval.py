"""tools/bench/agentic_tool_eval.py: the sandbox around the workspace a model edits, and how a run is scored. The model
is a fake chat server; every program here is written in the test."""
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "bench"))
import agentic_tool_eval as A  # noqa: E402
import lcb_eval  # noqa: E402

pytestmark = pytest.mark.usefixtures("trusted_programs")
needs_sandbox = pytest.mark.skipif(lcb_eval.sandbox_kind() is None, reason="no working sandbox here")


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


def test_without_a_sandbox_no_task_starts(tmp_path, monkeypatch):
    monkeypatch.delenv(lcb_eval.ALLOW_ENV)
    monkeypatch.setattr(lcb_eval, "sandbox_kind", lambda: None)
    monkeypatch.setattr(A, "_chat_request", lambda *a, **k: pytest.fail("a request was sent"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="no working sandbox"):
        A.main()
    assert not (tmp_path / "o").exists()
