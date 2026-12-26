"""tools/loop_build_r5_prompts.py and tools/loop_generate_verify.py: the sandbox around generated code and the
exact-literals check. No model or API is called; every program here is written in the test."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import loop_build_r5_prompts as B  # noqa: E402
import loop_generate_verify as G  # noqa: E402
from lcb_eval import ALLOW_ENV, sandbox_kind  # noqa: E402

pytestmark = pytest.mark.usefixtures("trusted_programs")


@pytest.mark.parametrize("tool", [B, G])
@pytest.mark.skipif(sandbox_kind() is None, reason="no working sandbox (sandbox-exec or bwrap) here")
def test_generated_code_has_no_network_and_no_home(tool, tmp_path):
    assert tool.run_py_sandboxed("print(input())", stdin_data="hi\n")[:2] == (True, "hi\n")
    srv = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        net = f"import socket\nsocket.create_connection(('127.0.0.1', {srv.server_port}), timeout=2)"
        assert not tool.run_py_sandboxed(net)[0]
    finally:
        srv.shutdown()
        srv.server_close()
    target = Path.home() / f".r5_sandbox_probe_{tmp_path.name}"
    try:
        assert not tool.run_py_sandboxed(f"open({str(target)!r}, 'w').write('x')")[0] and not target.exists()
    finally:
        target.unlink(missing_ok=True)


@pytest.mark.parametrize("tool", [B, G])
def test_generated_code_does_not_see_the_api_key(tool, monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "not-a-real-key")
    ok, out = tool.run_py_sandboxed("import os\nprint('DEEPINFRA_API_KEY' in os.environ)")[:2]
    assert ok and out.strip() == "False"


@pytest.mark.parametrize("tool,args", [(B, ["--out-dir", "o"]), (G, ["--prompts", "p.jsonl", "--out", "o/t.jsonl"])])
def test_without_a_sandbox_the_tool_does_not_start(tool, args, tmp_path, monkeypatch):
    import lcb_eval
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ALLOW_ENV)
    monkeypatch.setattr(lcb_eval, "sandbox_kind", lambda: None)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "not-a-real-key")
    (tmp_path / "p.jsonl").write_text(json.dumps({"id": "a"}) + "\n")
    monkeypatch.setattr(sys, "argv", ["tool", *args])
    if tool is G:
        monkeypatch.setattr(G, "call_teacher", lambda *a, **k: pytest.fail("a paid request was sent"))
    with pytest.raises(SystemExit, match="no working sandbox"):
        tool.main()
    assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit, match="no working sandbox"):  # and never a plain False
        tool.run_py_sandboxed("print(1)")
