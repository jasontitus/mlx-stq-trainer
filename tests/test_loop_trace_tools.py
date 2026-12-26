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
    monkeypatch.setattr(lcb_eval, "sandbox_kind", lambda *a: None)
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


@pytest.mark.parametrize("vtype", ["py_assert", "py_perf"])
def test_a_repair_that_exits_before_the_unit_tests_is_not_verified(vtype):
    item = {"verify_type": vtype, "tests": "assert f(2) == 4", "naive_code": "import time\ndef f(x): time.sleep(.2)",
            "bench": "f(2)"}
    wrong, right = "def f(x):\n    return 5\n", "def f(x):\n    return 2 * x\n"
    ends = ["import unittest\nif __name__ == '__main__':\n    unittest.main()", "sys.exit(0)"]
    for end in ends:
        ok, info = G.verify_item(item, f"```python\n{wrong}{end}\n```")
        assert not ok
    assert info["err"] == "exited before the end of the tests"
    assert not G.verify_item(item, f"```python\n{wrong}```")[0]
    assert G.verify_item(item, f"```python\n{right}```")[0]


def _trace(must, answer):
    return G.verify_item({"verify_type": "exact_literals", "must_contain": must}, answer)[0]


@pytest.mark.parametrize("must,answer", [
    ("state = 3", "After 3 steps: `state = 13`"),
    ("state = 3", "3 steps later the result is `state = 4`"),
    ("state = 3", "state = 3.5"),
    ("state = 3", "substate = 3"),
    ("state = 3", "the answer is 3"),
    ("state = 3", "First `state = 3`, then CLEAR.\n\nFinal result:\n- `state = 1`"),
    ("ans = 23", "ans = 23 + 4 = 27"),
    ("res = [1, 2]", "res = [1, 2, 3]"),
    ("res = [1, 2]", "arr = [1, 2]\nres = [2, 1]"),
    ("best_span = (0, 3)", "best_span = (0, 31)"),
    ("final_mask = 9` (`0b001001`)", "- `final_mask = 9` (`0b001011`)"),
    ("final_mask = 9` (`0b001001`)", "- Step 5: mask = `9` (`001001`)\n- `final_mask = 8` (`0b001000`)"),
    ("mode = OPEN", "mode = OPEN, then mode = CLOSED"),
    ("state = 2", "state = 2 → 3"),
    ("state = 1", "state: 1 -> 2 -> 3"),
    ("ans = 23", "ans = 23 + 4"),
    ("ans = 23", "ans = min(23, 40) = 40"),
    ("flags = {1: True}", "flags = {1: 1}"),
    ("state = 3", ""),
])
def test_exec_trace_rejects_a_wrong_final_value(must, answer):
    assert not _trace([must], answer)


@pytest.mark.parametrize("must,answer", [
    ("state = 3", "`state = 13` after step 1.\n\nFinal result:\n- `state = 3`."),
    ("ans = 23", "**ans** = **23**"),
    ("ans = 23", "The final `ans` is 23."),
    ("ans = 23", "| `ans` | `23` |"),
    ("ans = 23", "ans = 5 + 18 = 23"),
    ("ans = 23", "ans = dp_table[-1][-1] = 23, where `ans` is the smallest sum"),
    ("ans = -23", "ans=-23"),
    ("dp_table[-1] = [4, 9, 23]", "`dp_table[-1]` (bottom row): `[4,9,23]`"),
    ("res = [1, -1]", "res = [-1] * 2\n...\nres =\n[1, -1]"),
    ("best_span = (0, 3)", "best_len = 4, best_span = (0, 3)"),
    ("final_mask = 9` (`0b001001`)", "- `final_mask = 9` (`0b001001`)"),
    ("final_mask = 9` (`0b001001`)", "final_mask = 9 (binary 001001)"),
    ("mode = OPEN", "mode = CLOSED, then mode = OPEN"),
    ("state = 3", "state = 2 → 3"),
    ("state = 3", "state: 1 -> 2 -> 3"),
    ("state = 3", "state = 3, since state = 1 + 2"),
    ("ans = 23", "ans = min(23, 40) = 23"),
    ("ans = 23", "ans = 20 + max(a, 3) = 23"),
    ("last_state = 3", "$$\\text{last\\_state} = 3$$"),
    ("d = {1: 2, 3: 4}", "d = {3: 4, 1: 2}"),
    ("s = 'f(x)'", "s = 'f(x)'"),
    ("ans = 1000000", "ans = 1_000_000"),
])
def test_exec_trace_accepts_the_right_final_value_in_any_layout(must, answer):
    assert _trace([must], answer)


def test_exec_trace_needs_every_assignment():
    item = {"verify_type": "exact_literals", "must_contain": ["a = 1", "b = 2"]}
    assert G.verify_item(item, "a = 1\nb = 2") == (True, {"missing": []})
    assert G.verify_item(item, "a = 1\nb = 12") == (False, {"missing": ["b = 2"]})
    t = "-" * 20000 + "a" * 20000 + " = " + "[" * 20000  # no slow or deep match on an odd answer
    assert not _trace(["a = 1"], t)
    assert not _trace(["a = 1"], "a = " + "b." * 20000 + "(" * 20000)
