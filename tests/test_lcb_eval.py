"""tools/bench/lcb_eval.py: the looped-Qwen LiveCodeBench grader (functional + stdin), the sandbox around model code,
the stratified subset, and one end-to-end run against a fake OpenAI chat server."""
import base64
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "bench"))
import lcb_eval as E  # noqa: E402

pytestmark = pytest.mark.usefixtures("trusted_programs")
needs_sandbox = pytest.mark.skipif(E.sandbox_kind() is None, reason="no working sandbox (sandbox-exec or bwrap) here")
ADD = "a,b=map(int,input().split())\nprint(a+b)"


def _stdin_item(qid="s1", difficulty="medium", platform="atcoder"):
    return {"question_id": qid, "difficulty": difficulty, "platform": platform, "starter_code": "",
            "question_content": "Read two ints, print their sum.", "metadata": "{}",
            "public_test_cases": json.dumps([{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]),
            "private_test_cases": json.dumps([{"input": "5 7\n", "output": "12\n", "testtype": "stdin"}])}


def _fn_item():
    return {"question_id": "f1", "difficulty": "hard", "platform": "leetcode",
            "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        ",
            "question_content": "Return a+b.", "metadata": json.dumps({"func_name": "add"}),
            "public_test_cases": json.dumps([{"input": "1\n2", "output": "3", "testtype": "functional"}]),
            "private_test_cases": json.dumps([{"input": "-4\n9", "output": "5", "testtype": "functional"}])}


def test_grader_stdin_and_functional():
    assert E.grade_livecodebench(_stdin_item(), "a,b=map(int,input().split())\nprint(a+b)")
    assert not E.grade_livecodebench(_stdin_item(), "a,b=map(int,input().split())\nprint(a-b)")
    assert E.grade_livecodebench(_fn_item(), "class Solution:\n    def add(self, a, b):\n        return a + b")
    assert not E.grade_livecodebench(_fn_item(), "class Solution:\n    def add(self, a, b):\n        return a * b")
    assert not E.grade_livecodebench(_stdin_item(), None)
    assert E.extract_code("text\n```python\nprint(1)\n```\nmore", thinking=False) == "print(1)"
    assert "class Solution" in E.build_lcb_prompt(_fn_item()) and "standard input" in E.build_lcb_prompt(_stdin_item())


WRONG = "class Solution:\n    def add(self, a, b):\n        return a * b\n"


@pytest.mark.parametrize("answer", [
    WRONG + "def main():\n    pass\nif __name__ == '__main__':\n    sys.exit(main())",
    WRONG + "exit()",
    WRONG + "os._exit(0)",
    "class Solution:\n    def add(self, a, b):\n        exit()",
    WRONG + "for a in sys.orig_argv: print(a)\nprint(sys.stdin.read())\nexit()",  # shows all it was given
])
def test_an_answer_that_exits_before_the_tests_has_not_passed(answer):
    assert not E.grade_livecodebench(_fn_item(), answer)


@pytest.mark.parametrize("extra", ["print('no newline', end='')", "sys.stdout = open(os.devnull, 'w')", "print = None",
                                   "if __name__ == '__main__':\n    print(Solution().add(1, 2))"])
def test_what_an_answer_prints_does_not_hide_that_the_tests_ran(extra):
    right = "class Solution:\n    def add(self, a, b):\n        return a + b\n"
    assert E.grade_livecodebench(_fn_item(), right + extra)
    assert not E.grade_livecodebench(_fn_item(), WRONG + extra)


@pytest.mark.parametrize("end", ["def main():\n    pass\nif __name__ == '__main__':\n    sys.exit(main())", "exit()",
                                 "import unittest\nclass T(unittest.TestCase):\n    def test_add(self):\n        pass\n"
                                 "if __name__ == '__main__':\n    unittest.main()"])
def test_a_right_answer_that_ends_with_an_exit_is_still_tested(end):
    right = "class Solution:\n    def add(self, a, b):\n        return a + b\n"
    assert E.grade_livecodebench(_fn_item(), right + end)
    assert not E.grade_livecodebench(_fn_item(), WRONG + end)
    assert not E.grade_livecodebench(_fn_item(), right + "sys.exit(1)")


@needs_sandbox
def test_model_code_is_sandboxed(tmp_path):
    srv = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)  # listening: only the sandbox can refuse the connection
    try:
        net = f"import socket\nsocket.create_connection(('127.0.0.1',{srv.server_port}),timeout=2).close()\n" + ADD
        assert not E.grade_livecodebench(_stdin_item(), net)  # no network
    finally:
        srv.server_close()
    target = Path.home() / f".lcb_sandbox_probe_{tmp_path.name}"
    try:
        write = f"open({str(target)!r},'w').write('x')\n" + ADD
        assert not E.grade_livecodebench(_stdin_item(), write) and not target.exists()  # no writes outside temp
    finally:
        target.unlink(missing_ok=True)
    assert E.grade_livecodebench(_stdin_item(), "import tempfile\ntempfile.TemporaryFile().write(b'x')\n" + ADD)


@pytest.mark.skipif(E.sandbox_kind() != "bwrap", reason="the Linux sandbox")
def test_linux_sandbox_hides_files_processes_and_privileges(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("x")
    probe = ("import json,os\nst=open('/proc/self/status').read().split()\n"
             f"print(json.dumps([os.path.exists({str(secret)!r}), os.path.exists({str(Path(__file__))!r}),"
             "st[st.index('CapEff:')+1].strip('0'), len([p for p in os.listdir('/proc') if p.isdigit()])]))")
    p = E.run_untrusted([sys.executable, "-c", probe], capture_output=True, text=True, timeout=30)
    seen, own_repo, caps, procs = json.loads(p.stdout)
    assert not seen and not own_repo and caps == "" and procs <= 2
    t0 = time.perf_counter()
    fork = "import os,time\nos.fork()\ntime.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired):
        E.run_untrusted([sys.executable, "-c", fork], capture_output=True, text=True, timeout=1)
    assert time.perf_counter() - t0 < 10  # the child holding the pipes died with the sandbox


@pytest.mark.skipif(E.sandbox_kind() != "bwrap", reason="the Linux sandbox")
def test_linux_sandbox_leaves_nothing_of_the_system_writable():
    """Run as root (a GPU pod) this finds more than file modes hide: /proc/sys/kernel/core_pattern was writable."""
    walk = ("import os\nn = 0\nfor d in ('/proc/sys', '/proc/irq', '/proc/bus', '/usr/bin', '/etc'):\n"
            "    for r, _, fs in os.walk(d):\n"
            "        for f in fs:\n"
            "            n += 1\n"
            "            if os.access(os.path.join(r, f), os.W_OK): print(r, f)\n"
            "print(n > 100)")
    p = E.run_untrusted([sys.executable, "-c", walk], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0 and p.stdout == "True\n", p.stdout[-500:]


@pytest.mark.skipif(E.sandbox_kind() != "bwrap", reason="the Linux sandbox")
def test_linux_sandbox_starts_a_python_behind_links(tmp_path, monkeypatch):
    """As uv lays them out: ~/.local/bin/python3.12 is a link to a Python kept elsewhere, a venv made from it links to
    that link, and other venvs link through a second name of the installation directory."""
    exe = Path(sys.executable).resolve()
    (tmp_path / "python-3").symlink_to(exe.parent.parent)
    for name, to in (("local", exe), ("venv", "../../local/bin/python3"),
                     ("venv2", tmp_path / "python-3" / "bin" / exe.name)):
        link = tmp_path / name / "bin" / "python3"
        link.parent.mkdir(parents=True)
        link.symlink_to(to)
        monkeypatch.setattr(E.sys, "executable", str(link))
        p = E.run_untrusted([str(link), "-c", "print(1)"], capture_output=True, text=True, timeout=30)
        assert (p.returncode, p.stdout) == (0, "1\n"), (name, p.stderr)


def test_the_start_of_the_linux_sandbox_is_not_charged_to_the_answer(monkeypatch):
    """A problem has 12 s for all its cases, and each starts a sandbox. With many cases that took seconds of the 12."""
    start = {"s": 0.4}
    monkeypatch.setattr(E, "sandbox_kind", lambda *a: "bwrap")
    monkeypatch.setattr(E, "_sandbox_argv", lambda kind, argv, read=(), work=None: [
        "/bin/sh", "-c", f'sleep {start["s"]}; exec "$@"', "sh", *argv])
    case = {"input": "1 2\n", "output": "3\n", "testtype": "stdin"}
    item = dict(_stdin_item(), public_test_cases=json.dumps([case] * 6))
    assert E.grade_livecodebench(item, ADD, timeout_s=2.0)
    assert not E.grade_livecodebench(item, "import time\ntime.sleep(1)\n" + ADD, timeout_s=2.0)  # its own time counts
    start["s"] = 2.0
    assert E.grade_livecodebench(_fn_item(), "class Solution:\n    def add(self, a, b):\n        return a + b", timeout_s=2.0)


def test_model_code_does_not_inherit_the_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "not-a-real-token")
    p = E.run_untrusted([sys.executable, "-c", "import os\nprint(sorted(os.environ))"], capture_output=True, text=True,
                        timeout=30)
    assert p.returncode == 0 and "HF_TOKEN" not in p.stdout


@pytest.mark.parametrize("kind", ["none", "as here"])  # none: what sandbox-exec, which adds no session of its own, gets
def test_model_code_is_cut_off_from_the_terminal(kind, monkeypatch):
    """With a terminal at hand a program can type into it (TIOCSTI): the shell then runs that, outside the sandbox."""
    if kind == "none":
        monkeypatch.setattr(E, "sandbox_kind", lambda *a: None)
    r, w = os.pipe()
    os.write(w, b"typed by the operator\n")
    keep = os.dup(0)
    os.dup2(r, 0)
    try:
        code = "import os, sys\nprint(os.getsid(0), repr(sys.stdin.read()))"
        p = E.run_untrusted([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    finally:
        os.dup2(keep, 0)
        for fd in (keep, r, w):
            os.close(fd)
    sid, stdin = p.stdout.split(maxsplit=1)
    assert int(sid) != os.getsid(0) and stdin.strip() == "''"
    p = E.run_untrusted([sys.executable, "-c", "print(input())"], input="x\n", capture_output=True, text=True, timeout=10)
    assert p.stdout == "x\n"


def test_no_sandbox_refuses_instead_of_grading(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(E.ALLOW_ENV)
    monkeypatch.setattr(E, "sandbox_kind", lambda *a: None)
    monkeypatch.setattr(E, "chat", lambda *a: pytest.fail("a request was sent"))
    with pytest.raises(E.SandboxUnavailable, match="--allow-unsandboxed"):  # and not a failed answer
        E.grade_livecodebench(_stdin_item(), ADD)
    probs = tmp_path / "p.jsonl"
    probs.write_text(json.dumps(_stdin_item("a")) + "\n")
    args = ["--problems", str(probs), "--model", "m", "--out", str(tmp_path / "o")]
    for extra in ([], ["--regrade"]):
        if extra:
            (tmp_path / "o" / "results.jsonl").write_text("")
        with pytest.raises(SystemExit) as ex:
            E.main(args + extra)
        assert ex.value.code not in (0, None)
    with pytest.raises(SystemExit):
        E.main(["--check-sandbox"])
    monkeypatch.setenv(E.ALLOW_ENV, "0")  # (so that monkeypatch restores what the flag sets)
    E.main(["--check-sandbox", "--allow-unsandboxed"])
    out = capsys.readouterr()
    assert "sandbox: none" in out.out and "WITHOUT a sandbox" in out.err
    assert E.grade_livecodebench(_stdin_item(), ADD)


def test_a_sandbox_that_cannot_start_does_not_count(tmp_path, monkeypatch):
    fake = tmp_path / "bwrap"
    fake.write_text("#!/bin/sh\necho 'bwrap: No permissions to create new namespace' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(E.sys, "platform", "linux")
    E._probe.cache_clear()
    try:
        assert E.sandbox_kind() is None
        monkeypatch.delenv(E.ALLOW_ENV)
        with pytest.raises(E.SandboxUnavailable, match="No permissions to create new namespace"):  # says why
            E.require_sandbox()
    finally:
        E._probe.cache_clear()


def test_macos_profile_with_a_workspace_allows_writes_only_there(tmp_path):
    argv = E._sandbox_argv("sandbox-exec", ["py"], work=tmp_path)
    assert argv[0] == "/usr/bin/sandbox-exec" and argv[-1] == "py" and "(deny network*)(deny file-write*)" in argv[2]
    assert argv[2].count("subpath") == 1 and f'(subpath "{tmp_path.resolve()}")' in argv[2]
    assert E._sandbox_argv("sandbox-exec", ["py"])[2] == E.SANDBOX


def test_private_tests_are_unpickled_as_plain_data(tmp_path):
    cases = [{"input": "5 7\n", "output": "12\n", "testtype": "stdin"}]
    pack = lambda o: base64.b64encode(zlib.compress(pickle.dumps(o))).decode()  # noqa: E731
    it = dict(_stdin_item(), private_test_cases=pack(json.dumps(cases)))  # the dataset's own format
    assert E.decode_lcb_tests(it)[1:] == cases
    mark = tmp_path / "ran"

    class Evil:
        def __reduce__(self):
            return os.mkdir, (str(mark),)
    with pytest.raises(pickle.UnpicklingError):
        E.decode_lcb_tests(dict(it, private_test_cases=pack(Evil())))
    assert not mark.exists()


def test_subset_is_stratified_and_deterministic():
    items = [_stdin_item(f"a{i}", "medium", "atcoder") for i in range(40)] + \
            [_stdin_item(f"b{i}", "hard", "leetcode") for i in range(20)] + \
            [_stdin_item(f"c{i}", "easy", "atcoder") for i in range(30)]
    s = E.select_subset(items, 15, 1)
    assert s == E.select_subset(items, 15, 1) and len(s) == 15
    assert sum(x.startswith("a") for x in s) == 10 and sum(x.startswith("b") for x in s) == 5  # easy excluded


def test_end_to_end_against_a_fake_server(tmp_path):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": "dsv41"}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(req)
            body = json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```", "reasoning_content": "think"}}],
                "usage": {"completion_tokens": 42}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    probs = tmp_path / "p.jsonl"
    probs.write_text(json.dumps(_stdin_item("s1")) + "\n" + json.dumps(_stdin_item("s2")) + "\n")
    out = tmp_path / "out"
    args = ["--problems", str(probs), "--server", f"http://127.0.0.1:{srv.server_port}", "--arm", "base",
            "--out", str(out)]
    E.main(args)
    srv.shutdown()
    summ = json.loads((out / "summary.json").read_text())
    assert summ["n"] == 2 and summ["pass_at_1"] == 1.0 and summ["cap_hits"] == 0
    assert seen[0]["reasoning_effort"] == "high" and seen[0]["max_tokens"] == 32768 and seen[0]["temperature"] == 1.0
    assert "top_k" not in seen[0] and seen[0]["model"] == "dsv41"
    rec = json.loads((out / "results.jsonl").read_text().splitlines()[0])
    assert rec["reasoning_chars"] == 5 and rec["reasoning_tail"] == "think"
    E.main(args)  # resumable: nothing re-requested (server is down)
    assert len((out / "results.jsonl").read_text().splitlines()) == 2


def _hosted(tmp_path, monkeypatch, models, replies):
    """Run one problem against an API whose base ends in /v1 and which wants a key -> (exit status, results, requests)."""
    asked = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, code=200):
            asked.append(f"{self.command} {self.path}")
            if self.headers["Authorization"] != "Bearer key1":
                code, body = 401, {"error": "no key"}
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self._send({"data": [{"id": m} for m in models]}, 200 if self.path == "/api/v1/models" else 404)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send(replies.pop(0) if len(replies) > 1 else replies[0])

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(E.time, "sleep", lambda s: None)
    (tmp_path / "p.jsonl").write_text(json.dumps(_stdin_item("a")) + "\n")
    (tmp_path / "key").write_text("key1\n")
    status = 0
    try:
        E.main(["--problems", str(tmp_path / "p.jsonl"), "--server", f"http://127.0.0.1:{srv.server_port}/api/v1",
                "--api-base", "--api-key-file", str(tmp_path / "key"), "--retries", "2", "--out", str(tmp_path / "o")])
    except SystemExit as e:
        status = e.code
    finally:
        srv.shutdown()
        srv.server_close()
    f = tmp_path / "o" / "results.jsonl"
    return status, [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else [], asked


GOOD_REPLY = {"choices": [{"finish_reason": "stop", "message": {"content": f"```python\n{ADD}\n```"}}]}


def test_the_model_of_a_hosted_api_is_looked_up_with_its_base_and_key(tmp_path, monkeypatch):
    status, rows, asked = _hosted(tmp_path, monkeypatch, ["m1"], [GOOD_REPLY])
    assert status == 0 and rows[0]["passed"] and asked == ["GET /api/v1/models", "POST /api/v1/chat/completions"]
    config, = (tmp_path / "o").glob("config.*.json")
    assert json.loads(config.read_text())["model"] == "m1"


def test_one_of_many_hosted_models_is_not_picked_by_chance(tmp_path, monkeypatch):
    status, rows, asked = _hosted(tmp_path, monkeypatch, ["m1", "m2"], [GOOD_REPLY])
    assert "--model" in status and rows == [] and asked == ["GET /api/v1/models"]


@pytest.mark.parametrize("bad", [{"error": {"message": "overloaded", "code": 502}}, {"choices": []}, {"choices": None}])
def test_an_error_sent_with_status_200_is_retried_and_not_scored(tmp_path, monkeypatch, bad):
    status, rows, asked = _hosted(tmp_path, monkeypatch, ["m1"], [bad, GOOD_REPLY])
    assert status == 0 and rows[0]["passed"] and sum("POST" in x for x in asked) == 2
    for f in (tmp_path / "o").iterdir():
        f.unlink()
    status, rows, asked = _hosted(tmp_path, monkeypatch, ["m1"], [bad])
    assert status == 3 and rows == [] and sum("POST" in x for x in asked) == 3  # and the next resume asks again
    assert not (tmp_path / "o" / "summary.json").exists()
    assert "without an answer" in (tmp_path / "o" / "errors.jsonl").read_text()


def test_ids_file_order_is_the_run_order(tmp_path, monkeypatch):
    probs = tmp_path / "p.jsonl"
    probs.write_text("".join(json.dumps(_stdin_item(q)) + "\n" for q in ("a", "b", "c")))
    ids = tmp_path / "ids.txt"
    ids.write_text("c\na\nc\n")
    seen = []
    reply = {"choices": [{"finish_reason": "stop", "message": {
        "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```"}}], "usage": {"completion_tokens": 1}}
    monkeypatch.setattr(E, "chat", lambda server, model, prompt, a: seen.append(prompt) or reply)
    E.main(["--problems", str(probs), "--ids", str(ids), "--model", "m", "--out", str(tmp_path / "o")])
    order = [json.loads(x)["question_id"] for x in (tmp_path / "o" / "results.jsonl").read_text().splitlines()]
    assert order == ["c", "a"]


def test_request_errors_are_retried_not_scored(tmp_path, monkeypatch):
    probs = tmp_path / "p.jsonl"
    probs.write_text("".join(json.dumps(_stdin_item(q)) + "\n" for q in ("a", "b")))
    calls = {"n": 0}
    reply = {"choices": [{"finish_reason": "stop", "message": {
        "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```"}}], "usage": {"completion_tokens": 1}}

    def flaky(server, model, prompt, a):
        calls["n"] += 1
        if "FAILME" in prompt and calls["n"] < 50:
            raise OSError("HTTP Error 429")
        return reply
    monkeypatch.setattr(E, "chat", flaky)
    monkeypatch.setattr(E.time, "sleep", lambda s: None)
    out = tmp_path / "o"
    args = ["--problems", str(probs), "--model", "m", "--out", str(out), "--retries", "1"]
    probs.write_text(json.dumps(_stdin_item("a")) + "\n" + json.dumps(dict(_stdin_item("z"), question_content="FAILME")) + "\n")
    with pytest.raises(SystemExit) as ex:
        E.main(args)
    assert ex.value.code == 3  # unanswered problems: the run does not look finished
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert [r["question_id"] for r in rows] == ["a"]  # the failed request is not a (wrong) result
    assert (out / "errors.jsonl").exists()
    assert json.loads((out / "summary.json").read_text())["n"] == 1
    calls["n"] = 100  # the API recovers: the resume requests only the missing item
    E.main(args)
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert sorted(r["question_id"] for r in rows) == ["a", "z"]


def test_regrade_writes_new_files_only(tmp_path):
    probs = tmp_path / "p.jsonl"
    probs.write_text(json.dumps(_stdin_item("a")) + "\n")
    out = tmp_path / "o"
    out.mkdir()
    rec = {"question_id": "a", "arm": "x", "difficulty": "medium", "platform": "atcoder", "passed": False,
           "cap_hit": False, "finish_reason": "stop", "completion_tokens": 1, "wall_s": 1.0, "error": None,
           "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```", "reasoning_chars": 0}
    (out / "results.jsonl").write_text(json.dumps(rec) + "\n")
    E.main(["--problems", str(probs), "--out", str(out), "--regrade"])
    assert json.loads((out / "results.jsonl").read_text())["passed"] is False  # untouched
    summ = json.loads((out / "summary.regraded.json").read_text())
    assert summ["pass"] == 1 and summ["regrade_changed"] == ["a"]


def test_lenient_code_takes_the_last_complete_block_and_skips_placeholders():
    from tools.bench import lcb_eval as L
    reasoning = ("think...\n```python\nimport sys\nn = int(input())\nprint(n * 2)\n```\nNow final.\n"
                 "```python\n...\n```\nLet's output.\n```python\n...\n```\nDone.")
    code = L.lenient_code(reasoning)
    assert code is not None and "print(n * 2)" in code
    assert L.lenient_code("no code here") is None
    assert L.lenient_code("```python\n...\n```") is None


def test_lenient_pass_uses_content_when_present_and_reasoning_when_empty():
    from tools.bench import lcb_eval as L
    graded = []
    def fake_grade(item, code):
        graded.append(code)
        return "print(n * 2)" in code
    r_code = "```python\nimport sys\nn = int(input())\nprint(n * 2)\n```"
    assert L.lenient_pass({}, "```python\nprint(1)\n```", r_code, True, grade=fake_grade) == (True, "content")
    assert graded == []  # content had code: the strict verdict is reused, nothing regraded
    assert L.lenient_pass({}, "", r_code, False, grade=fake_grade) == (True, "reasoning")
    assert L.lenient_pass({}, "", "nothing", False, grade=fake_grade) == (False, None)


def test_summary_counts_empty_answers_and_lenient_passes():
    from tools.bench import lcb_eval as L
    rs = [dict(passed=True, cap_hit=False, completion_tokens=10, wall_s=1, difficulty="hard", platform="x",
               content="```python\nprint(1)\n```", passed_lenient=True),
          dict(passed=False, cap_hit=False, completion_tokens=10, wall_s=1, difficulty="hard", platform="x",
               content="", passed_lenient=True)]
    s = L.summarize(rs)
    assert s["pass"] == 1 and s["pass_lenient"] == 2 and s["empty_answers"] == 1


@pytest.mark.parametrize("script,grader", [("tools/friend_eval/run_friend_eval", "bench_data"),
                                           ("vllm_loop/scripts/run_vllm_fullres_eval.sh", "bundle"),
                                           ("vllm_looped_dsv41/run/run_main.sh", "lcb")])
def test_run_scripts_check_the_sandbox_before_they_load_a_model(tmp_path, script, grader):
    """Each script, with a grader that reports no sandbox, stops with exit 2 before any server or download. A grader
    copy from before --check-sandbox is not asked."""
    root = Path(__file__).resolve().parent.parent
    w = tmp_path / "w"
    (w / grader).mkdir(parents=True)
    text = (root / script).read_text()
    run = w / "run.sh"
    if "MAIN_DIR" in text:  # its earlier P0 checks (driver, GPUs, disk) want the pod: keep only the sandbox one
        a = text.index("if grep -q -- --check-sandbox")
        text = 'W=$MAIN_DIR; log() { echo "$*"; }; finish() { exit "$1"; }\n' + text[a:text.index("\nfi\n", a) + 4]
        text += "vllm serve\n"
    run.write_text(text)
    calls = tmp_path / "calls"
    stub = tmp_path / "bin"
    stub.mkdir()
    for name in ("vllm", "ray", "nvidia-smi", "curl", "xattr", "uv"):
        (stub / name).write_text(f"#!/bin/sh\necho {name} >> {calls}\nexit 1\n")
        (stub / name).chmod(0o755)
    for name in ("python", "python3"):
        (stub / name).symlink_to(sys.executable)
    for f in ("problems_lcb60_plus.jsonl", "all33.txt"):
        (w / grader / f).write_text("")
    env = {"PATH": f"{stub}{os.pathsep}/usr/bin:/bin", "HOME": str(tmp_path), "W": str(w), "MAIN_DIR": str(w)}
    go = lambda: subprocess.run(["bash", str(run), *(["--endpoint", "http://x"] if "friend" in script else [])],  # noqa: E731
                                env=env, capture_output=True, text=True, timeout=60)
    (w / grader / "lcb_eval.py").write_text("import sys\nassert sys.argv[1:] == ['--check-sandbox']\nsys.exit('none')\n")
    p = go()
    assert p.returncode == 2 and "no sandbox for the generated code" in p.stdout + p.stderr
    assert not calls.exists()
    (w / grader / "lcb_eval.py").write_text("raise SystemExit(0)\n")
    assert "no sandbox for the generated code" not in go().stdout


def test_resume_refuses_results_of_another_configuration(tmp_path, monkeypatch, capsys):
    probs = tmp_path / "p.jsonl"
    probs.write_text("".join(json.dumps(_stdin_item(q)) + "\n" for q in ("a", "b")))
    first = tmp_path / "first.txt"
    first.write_text("a\n")
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": f"```python\n{ADD}\n```"}}], "usage": {}}
    asked = []
    monkeypatch.setattr(E, "chat", lambda server, model, prompt, a: asked.append(a) or reply)
    out = tmp_path / "o"

    def run(*extra, arm="base", model="m", ids=None):
        E.main(["--problems", str(probs), "--out", str(out), "--arm", arm, "--model", model,
                *(["--ids", str(ids)] if ids else []), *extra])
    run(ids=first)
    before = sorted((p.name, p.read_bytes()) for p in out.iterdir())
    for what, kw in {"max_tokens": dict(extra=["--max-tokens", "65536"]), "seed": dict(extra=["--seed", "43"]),
                     "effort": dict(extra=["--effort", "low"]), "temperature": dict(extra=["--temperature", "0"]),
                     "top_p": dict(extra=["--top-p", "0.9"]), "arm": dict(arm="loop_T2"),
                     "model": dict(model="m2")}.items():
        for ids in (None, first):  # with a problem left to ask, and with nothing left but the summary
            with pytest.raises(SystemExit, match=f"other settings.*{what}: "):
                run(*kw.get("extra", []), ids=ids, **{k: v for k, v in kw.items() if k != "extra"})
    assert sorted((p.name, p.read_bytes()) for p in out.iterdir()) == before and len(asked) == 1
    capsys.readouterr()
    run("--server", "http://127.0.0.1:9", "--request-timeout", "5")  # the same model elsewhere: a warning, not a stop
    assert "make sure it serves the same model" in capsys.readouterr().err
    assert json.loads((out / "summary.json").read_text())["n"] == 2 and len(asked) == 2


def test_resume_reads_directories_from_before_the_check(tmp_path):
    now = dict(model=None, arm="base", effort="high", max_tokens=32768, temperature=1.0, top_p=1.0, seed=42, server="s")
    rows = [{"question_id": "a", "arm": "base"}]
    E.check_resume(tmp_path, now, rows)  # no config file at all
    (tmp_path / "config.20261128-000000.json").write_text(json.dumps({"model": "m", "max_tokens": 65536}))
    E.check_resume(tmp_path, now, [])  # a failed start left only its config
    (tmp_path / "config.20261129-000000.json").write_text(json.dumps({"model": "m", "max_tokens": 32768}))
    E.check_resume(tmp_path, now, rows)  # the newest one counts
    with pytest.raises(SystemExit, match="rows of \\['ctl'\\]"):
        E.check_resume(tmp_path, now, rows + [{"question_id": "b", "arm": "ctl"}])


def test_functional_grader_isolates_stateful_solution_and_rejects_bool_for_int(trusted_programs):
    prob = {
        "question_id": "fn1",
        "metadata": json.dumps({"func_name": "solve"}),
        "public_test_cases": json.dumps([
            {"input": "1", "output": "1", "testtype": "functional"},
            {"input": "2", "output": "2", "testtype": "functional"},
        ]),
        "private_test_cases": "[]",
    }
    stateful = (
        "import sys\nassert len(sys.argv) == 1\n"
        "class Solution:\n"
        "    def __init__(self): self.seen = 0\n"
        "    def solve(self, x):\n"
        "        self.seen += 1\n"
        "        return x if self.seen == 1 else -1\n"
    )
    assert E.grade_livecodebench(prob, stateful, timeout_s=5) is True
    bool_spoof = "class Solution:\n    def solve(self, x): return True if x == 1 else 2\n"
    assert E.grade_livecodebench(prob, bool_spoof, timeout_s=5) is False
