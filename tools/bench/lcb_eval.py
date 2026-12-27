#!/usr/bin/env python3
"""LiveCodeBench v6 against a local sushi (OpenAI chat API): generation pass@1, comparable with the looped-Qwen runs.

The prompt, code extraction, test decoding and grading are the looped-Qwen grader's
(~/experiments/loopedqwen/scripts/eval_public_coding.py: build_lcb_prompt, extract_code, decode_lcb_tests,
grade_livecodebench), copied unchanged except that a functional answer passes only if its program got past the last
test case (an answer that exits early with status 0 passed until 2026-12: scores from before can be higher; --regrade
shows by how much; one whose own code ends with such an exit is still tested), and that every candidate program runs in a sandbox, because the code under test is model output: sandbox-exec on macOS (no network, writes only to the temp dirs), bubblewrap (`bwrap`) on Linux
(no network, a private /tmp, and only the system libraries and this Python visible). It never inherits the operator's
environment (API keys, HF_TOKEN). Without a working sandbox the tool stops before it sends or grades anything, unless
--allow-unsandboxed (or LCB_ALLOW_UNSANDBOXED=1) says otherwise. This file stays self-contained: the pod scripts copy it
alone, and the other tools that run generated code (agentic_tool_eval, loop_generate_verify, loop_build_r5_prompts)
import run_untrusted from here.

DeepSeek settings (docs/LOOP_SFT_PILOT_2026-11-27.md): reasoning_effort high, max_tokens 32768, temperature 1.0,
top_p 1.0, a fixed seed, ONE request at a time (sushi gains nothing from concurrency). Cap hits (finish_reason "length")
are recorded per arm. Resumable: problems already in results.jsonl are skipped; a rerun into an --out that holds
results of another model, arm label or sampling setting is refused.

  python tools/bench/lcb_eval.py --server http://127.0.0.1:11434 --problems test6.jsonl --ids lcb60.txt \
      --arm base --out runs/bench/lcb60-base
  python tools/bench/lcb_eval.py --select 60 --problems test6.jsonl --select-out lcb60.txt   # the fixed subset
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import functools
import io
import json
import os
import pickle
import random
import re
import secrets
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Optional

REASONING_TAIL = 3000  # chars of reasoning kept per result
CODE_BLOCK_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
INLINE_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)
SANDBOX = ("(version 1)(allow default)(deny network*)(deny file-write*)(deny signal (target others))"
           "(allow file-write* (subpath \"/private/tmp\") (subpath \"/private/var/folders\") (literal \"/dev/null\"))")


ALLOW_ENV = "LCB_ALLOW_UNSANDBOXED"
# what generated code may see of our environment: nothing that can hold a secret or user module path
ENV_KEEP = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR", "LD_LIBRARY_PATH",
            "PYTHONHASHSEED", "PYTHONUTF8", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE")


class SandboxUnavailable(SystemExit):
    """No sandbox and no permission to go without. A SystemExit, so that a grader's `except Exception` can never turn
    it into a wrong answer."""


def _python_dirs():
    """The directories this Python needs (interpreter, standard library, site-packages), outermost only."""
    exe = Path(sys.executable)
    dirs = {Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix), Path(sys.base_exec_prefix)}
    dirs |= {d.resolve() for d in dirs} | {exe.resolve().parent.parent}
    if site.ENABLE_USER_SITE:
        dirs.add(Path(site.getusersitepackages()))
    dirs = {d for d in dirs if d.is_dir() and d not in (Path("/"), Path.home())}
    return sorted(str(d) for d in dirs if not any(up in dirs for up in d.parents))


def _python_links(dirs):
    """bwrap arguments for the steps from sys.executable to the real program that `dirs` do not show. uv has both kinds:
    ~/.local/bin/python3.12 is a link, and its venvs go through a second name of the installation (cpython-3.12-linux-..
    for cpython-3.12.11-linux-..). Without them the sandbox cannot find the program it is told to run."""
    args, p, seen = [], Path(sys.executable), [Path(d) for d in ("/usr", "/bin", *dirs)]
    while True:
        home = p.parent.parent
        if not any(d in p.parents for d in seen):
            if home.resolve() in seen:
                args += ["--ro-bind", str(home), str(home)]
                seen.append(home)
            elif p.is_symlink():
                args += ["--symlink", os.readlink(p), str(p)]
        if not p.is_symlink():
            return args
        p = Path(os.path.normpath(p.parent / os.readlink(p)))


def _bwrap_argv(argv, read, work):
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
    for d in ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc/alternatives", "/etc/ld.so.cache",
              "/etc/localtime"):
        cmd += ["--ro-bind-try", d, d]
    # bwrap leaves /proc/sys writable to root, and a write to kernel.core_pattern there runs a program outside
    cmd += ["--proc", "/proc", "--ro-bind-try", "/proc/sys", "/proc/sys", "--dev", "/dev", "--tmpfs", "/tmp"]
    dirs = _python_dirs()
    for d in (*dirs, *map(str, read)):
        cmd += ["--ro-bind", d, d]
    cmd += _python_links(dirs)
    if work is not None:
        cmd += ["--bind", str(work), str(work)]
    return [*cmd, "--setenv", "TMPDIR", "/tmp", "--chdir", str(work) if work is not None else "/tmp", *argv]


def _sandbox_argv(kind, argv, read=(), work=None):
    """argv inside the sandbox `kind`. read: extra files the program may read. work: the ONLY directory it may write
    (its working directory); without it, macOS allows the temp dirs and Linux a private /tmp."""
    if kind == "bwrap":
        return _bwrap_argv(argv, read, work)
    if kind == "sandbox-exec":
        profile = SANDBOX
        if work is not None:  # the real path: /var and /tmp are links into /private
            real = str(Path(work).resolve()).replace("\\", "\\\\").replace('"', '\\"')
            profile = ("(version 1)(allow default)(deny network*)(deny file-write*)(deny signal (target others))"
                       f"(allow file-write* (subpath \"{real}\") (literal \"/dev/null\"))")
        return ["/usr/bin/sandbox-exec", "-p", profile, *argv]
    return list(argv)


def _clean_env():
    return {k: os.environ[k] for k in ENV_KEEP if k in os.environ}


# writes inside its workspace, tries to write next to it
_TRIAL = """import sys
if sys.argv[1:]:
    open('inside', 'w').close()
    try: open(sys.argv[1], 'w').close()
    except OSError: pass
print(6 * 7)"""


@functools.lru_cache(maxsize=None)
def _probe(workspace=False):
    """(the sandbox that runs a trivial program here or None, why not). The trial matters: a sandbox that cannot start
    (no user namespaces in a container, say) would otherwise score every answer as wrong. workspace: the form with a
    writable workspace, a profile of its own on macOS; the program must be able to write there and not beside it."""
    kind = "sandbox-exec" if sys.platform == "darwin" else "bwrap"
    with tempfile.TemporaryDirectory() as td:
        ws, beside = Path(td) / "ws", Path(td).resolve() / "beside"
        ws.mkdir()
        try:
            p = subprocess.run(_sandbox_argv(kind, [sys.executable, "-I", "-c", _TRIAL, *([str(beside)] if workspace else [])],
                                             work=ws if workspace else None),
                               capture_output=True, text=True, timeout=60, env=_clean_env(), cwd=ws,
                               stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as e:
            return None, str(e)
        if beside.exists():
            return None, f"{kind} let a program write outside its workspace"
        if p.returncode == 0 and p.stdout.strip() == "42" and (ws / "inside").exists() == workspace:
            return kind, ""
        return None, f"{kind} failed: {p.stderr.strip()[-300:]}"


def sandbox_kind(workspace=False):
    """'sandbox-exec' (macOS) or 'bwrap' when it works on this machine, else None."""
    return _probe(workspace)[0]


def require_sandbox(allow_unsandboxed=False, workspace=False):
    """Call before any work: the sandbox's name, or 'none' with a warning when the operator allowed that; else stop.
    workspace: for programs that will run with one (run_untrusted(work=...))."""
    if allow_unsandboxed:
        os.environ[ALLOW_ENV] = "1"
    kind = sandbox_kind(workspace)
    if kind is None and os.environ.get(ALLOW_ENV) != "1":
        raise SandboxUnavailable(
            f"no working sandbox for generated code [{_probe(workspace)[1]}] (macOS: sandbox-exec; Linux: install bubblewrap, and allow user "
            f"namespaces if this is a container). --allow-unsandboxed or {ALLOW_ENV}=1 runs it anyway, with your "
            "files and network open to it: only on a throwaway machine that holds no credentials.")
    if kind is None:
        print("WARNING: generated code runs WITHOUT a sandbox (allowed by the operator)", file=sys.stderr, flush=True)
    return kind or "none"


def run_untrusted(argv, *, read=(), work=None, **kw):
    """subprocess.run for generated code: sandboxed (see _sandbox_argv), never with our environment or terminal."""
    kind = sandbox_kind(work is not None)
    if kind is None and os.environ.get(ALLOW_ENV) != "1":
        require_sandbox(workspace=work is not None)  # raises
    input_data = kw.pop("input", None)
    timeout = kw.pop("timeout", None)
    check = kw.pop("check", False)
    if kw.pop("capture_output", False):
        kw["stdout"] = subprocess.PIPE
        kw["stderr"] = subprocess.PIPE
    if input_data is not None:
        kw["stdin"] = subprocess.PIPE
    else:
        kw.setdefault("stdin", subprocess.DEVNULL)
    env = _clean_env()
    cmd = _sandbox_argv(kind, argv, read, work)
    def _cleanup_td(path: str) -> None:
        def _onerror(func, p, _exc):
            try:
                os.chmod(os.path.dirname(p), 0o700)
                os.chmod(p, 0o700)
                func(p)
            except OSError:
                pass
        shutil.rmtree(path, onerror=_onerror)

    with contextlib.ExitStack() as stack:
        if work is not None:
            kw["cwd"] = str(work)
        else:
            td = tempfile.mkdtemp(prefix="lcb_run_")
            stack.callback(_cleanup_td, td)
            kw.setdefault("cwd", td)
            if kind != "bwrap":
                env["TMPDIR"] = td
        # its own session: from the operator's terminal a program could type into the shell (TIOCSTI), past any sandbox
        proc = subprocess.Popen(cmd, env=env, start_new_session=True, **kw)
        try:
            out, err = proc.communicate(input=input_data, timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except subprocess.TimeoutExpired:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        with contextlib.suppress(OSError):
                            stream.close()
                proc.wait()
            raise
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
            proc.wait()
            raise
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
    res = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    if check and res.returncode != 0:
        raise subprocess.CalledProcessError(res.returncode, cmd, output=out, stderr=err)
    return res


def with_end_marker(source):
    """(source with a last step that prints a random marker, the marker). Exit status 0 alone does not say that the
    tests after an answer ran: `if __name__ == "__main__": sys.exit(main())` in the answer ends the program before
    them. The marker is written past print and sys.stdout, which the answer may have replaced; the source spells it
    backwards, so that a program which only shows its own text does not show the marker."""
    mark = secrets.token_hex(16)
    return f"{source}\n__import__('os').write(1, b'\\n' + b'{mark[::-1]}'[::-1] + b'\\n')\n", mark


def past_clean_exit(source):
    """Source that runs `source` as the program's own code and goes on when that ends the program with status 0
    (sys.exit(main()) or unittest.main() at the end of a right answer): the tests behind it decide, not the exit."""
    return ("try:\n"
            f"    exec(compile({source!r}, '<answer>', 'exec'), globals())\n"
            "except SystemExit as _e:\n"
            "    if _e.code not in (None, 0): raise\n")


def reached_end(proc, mark):
    """Did the program of with_end_marker run through, tests included, and exit with 0?"""
    return proc.returncode == 0 and mark in proc.stdout.splitlines()


def _start_cost():
    """Seconds bubblewrap needs to start and stop a program right now, for the grader to add to its limits: a problem
    with 60 cases starts it 60 times. The shortest of three, so that a hiccup does not make the limits generous.
    sandbox-exec has always been inside the limits: it stays there."""
    if sandbox_kind() != "bwrap":
        return 0.0
    took = []
    for _ in range(3):
        t0 = time.perf_counter()
        run_untrusted(["/bin/sh", "-c", ":"], capture_output=True)
        took.append(time.perf_counter() - t0)
    return min(took)


class _NoGlobals(pickle.Unpickler):
    """The private tests are a pickled str. A pickle that names any class or function could run code here, on load."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"test data must be plain, not {module}.{name}")


# ---- looped-Qwen grader (unchanged logic) --------------------------------------------------------------------------
def extract_code(text: str, thinking: bool) -> Optional[str]:
    if "</think>" in text:
        _, _, body = text.rpartition("</think>")
    elif thinking or "<think>" in text:
        return None
    else:
        body = text
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    stripped = body.strip()
    return stripped if ("def " in stripped or "class Solution" in stripped or "import " in stripped
                        or "input(" in stripped) else None


def decode_lcb_tests(item: dict) -> list[dict]:
    tests = list(json.loads(item["public_test_cases"]))
    priv_raw = item["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(_NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8"))))).load())
    tests.extend(priv)
    return tests


_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")


def _norm_stdout(s: str) -> list[str]:
    return [line.strip() for line in s.strip().splitlines() if line.strip()]


def _stdout_matches(got_s: str, exp_s: str, tol: float = 1e-6) -> bool:
    """Match normalized stdout lines, allowing standard LiveCodeBench float tolerance (1e-6 rel/abs)
    ONLY on tokens where the reference output is formatted as a floating-point number (so large integers
    like 10**18 + 1 never collide with 10**18 under IEEE-754 float64 rounding)."""
    got_lines = _norm_stdout(got_s)
    exp_lines = _norm_stdout(exp_s)
    if got_lines == exp_lines:
        return True
    if len(got_lines) != len(exp_lines):
        return False
    import math
    for gl, el in zip(got_lines, exp_lines):
        if gl == el:
            continue
        gtoks = gl.split()
        etoks = el.split()
        if len(gtoks) != len(etoks):
            return False
        for gt, et in zip(gtoks, etoks):
            if gt == et:
                continue
            if not _FLOAT_TOKEN_RE.match(et):
                return False
            try:
                gv, ev = float(gt), float(et)
            except ValueError:
                return False
            if not (math.isfinite(gv) and math.isfinite(ev) and math.isclose(gv, ev, rel_tol=tol, abs_tol=tol)):
                return False
    return True


def lenient_code(reasoning: str) -> Optional[str]:
    """The last COMPLETE code block written inside the reasoning, for a run that ended in its thinking without an
    answer (an EOS inside the thinking: empty content). Placeholder blocks (just "...", or under 3 real lines) are
    skipped. Used only for the secondary `passed_lenient` score; `passed` stays strict (content only)."""
    for block in reversed(CODE_BLOCK_RE.findall(reasoning or "")):
        lines = [ln for ln in block.strip().splitlines() if ln.strip() and ln.strip() not in ("...", "…", "pass")]
        if len(lines) >= 3:
            return block.strip()
    return None


def lenient_pass(item: dict, content: str, reasoning: str, strict_passed: bool, grade=None):
    """(passed_lenient, source): the strict verdict when the content holds code; else the reasoning's last complete
    block, graded; else (False, None)."""
    grade = grade or grade_livecodebench
    if extract_code(content, thinking=False) is not None:
        return bool(strict_passed), "content"
    code = lenient_code(reasoning)
    if code is None:
        return False, None
    return bool(grade(item, code)), "reasoning"


def grade_livecodebench(item: dict, code: Optional[str], timeout_s: float = 12.0) -> bool:
    if not code:
        return False
    tests = decode_lcb_tests(item)
    if not tests:
        return False
    start = _start_cost()
    if tests[0].get("testtype", "stdin") == "functional":
        meta = json.loads(item["metadata"]) if isinstance(item["metadata"], str) else (item["metadata"] or {})
        fn_name = meta.get("func_name")
        if not fn_name:
            return False
        src = LCB_IMPORTS + code + "\n"
        runner = (
            "def __lcb_main():\n"
            "    import json as _json, math as _math, sys as _sys\n"
            "    globals().pop('__lcb_main', None)\n"
            "    with open(_sys.argv.pop(1), encoding='utf-8') as _cf:\n"
            "        _cases = _json.load(_cf)\n"
            "    try:\n"
            f"        exec(compile({src!r}, '<answer>', 'exec'), globals())\n"
            "    except SystemExit as _e:\n"
            "        if _e.code not in (None, 0): raise\n"
            "    def _eq(g, e):\n"
            "        if isinstance(g, tuple): g = list(g)\n"
            "        if isinstance(e, bool) or isinstance(g, bool):\n"
            "            return type(g) is type(e) and g == e\n"
            "        if isinstance(e, float) and isinstance(g, (int, float)):\n"
            "            return _math.isfinite(g) and _math.isclose(float(g), e, rel_tol=1e-5, abs_tol=1e-5)\n"
            "        if isinstance(e, list) and isinstance(g, list) and len(e) == len(g):\n"
            "            return all(_eq(x, y) for x, y in zip(g, e))\n"
            "        return g == e\n"
            "    _sol_cls = globals().get('Solution')\n"
            "    _has_sol = isinstance(_sol_cls, type)\n"
            "    for _tc in _cases:\n"
            "        _sol = _sol_cls() if _has_sol else None\n"
            f"        _fn = getattr(_sol, {fn_name!r}, globals().get({fn_name!r}))\n"
            "        assert _fn is not None\n"
            "        _args = [_json.loads(_l) for _l in _tc['input'].splitlines() if _l.strip()]\n"
            "        _exp = _json.loads(_tc['output'])\n"
            "        _got = _fn(*_args)\n"
            "        assert _eq(_got, _exp), f'{_got!r} != {_exp!r}'\n"
            "__lcb_main()\n"
        )
        runner, mark = with_end_marker(runner)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as cf:
            json.dump(tests, cf)
            cases_path = cf.name
        try:
            proc = run_untrusted([sys.executable, "-I", "-c", runner, cases_path], read=[cases_path],
                                 capture_output=True, text=True, timeout=timeout_s + start)
            return reached_end(proc, mark)
        except Exception:
            return False
        finally:
            Path(cases_path).unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(LCB_IMPORTS + code + "\n")
        script_path = tf.name
    try:
        per_case_to = min(3.0, timeout_s)
        deadline = time.perf_counter() + timeout_s
        for tc in tests:
            rem = deadline - time.perf_counter()
            if rem <= 0.1:
                return False
            deadline += start
            proc = run_untrusted([sys.executable, "-I", script_path], read=[script_path], input=tc["input"],
                                 capture_output=True, text=True, timeout=min(per_case_to, rem) + start)
            if proc.returncode != 0 or not _stdout_matches(proc.stdout, tc["output"]):
                return False
        return True
    except Exception:
        return False
    finally:
        Path(script_path).unlink(missing_ok=True)


def build_lcb_prompt(item: dict) -> str:
    starter = (item.get("starter_code") or "").strip()
    if starter:
        return ("Solve the following programming problem in Python 3. "
                "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
                f"### Problem\n{item['question_content']}\n\n" f"### Starter Code\n```python\n{starter}\n```")
    return ("Solve the following competitive programming problem in Python 3, reading from standard input "
            "and writing to standard output. Return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}")


# ---- subset, client, driver -------------------------------------------------------------------------------------------
def select_subset(items, n, seed, difficulties=("medium", "hard")):
    """n problems stratified by platform x difficulty (proportional, largest remainder), seeded; never by outcome."""
    pool = [it for it in items if it["difficulty"] in difficulties]
    strata = defaultdict(list)
    for it in sorted(pool, key=lambda x: x["question_id"]):
        strata[(it["platform"], it["difficulty"])].append(it)
    quota = {k: n * len(v) / len(pool) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[:n - sum(take.values())]:
        take[k] += 1
    rng = random.Random(seed)
    out = []
    for k in sorted(strata):
        out += rng.sample(strata[k], take[k])
    return sorted(it["question_id"] for it in out)


def _auth_headers(a):
    """Authorization from a key FILE (never a literal on the command line or in logs); nothing else identifies us."""
    h = {"Content-Type": "application/json"}
    if getattr(a, "api_key_file", None):
        h["Authorization"] = "Bearer " + Path(a.api_key_file).expanduser().read_text().strip()
    return h


def chat(server, model, prompt, a):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
               "temperature": a.temperature, "top_p": a.top_p, "seed": a.seed, "stream": False}
    if a.effort in ("off", "none"):
        payload["reasoning_effort"] = "none"
        payload["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
    elif a.effort:
        payload["reasoning_effort"] = a.effort
    req = urllib.request.Request(server.rstrip("/") + "/chat/completions" if a.api_base else
                                 server.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers=_auth_headers(a))
    with urllib.request.urlopen(req, timeout=a.request_timeout) as r:
        resp = json.loads(r.read())
    if not (isinstance(resp, dict) and resp.get("choices")):  # some gateways send their errors with HTTP 200
        raise RuntimeError(f"HTTP 200 without an answer: {json.dumps(resp)[:500]}")
    return resp


def model_id(a):
    """The name of the served model, from the place chat() uses. A hosted API lists many: the first of them would be an
    arbitrary model."""
    url = a.server.rstrip("/") + ("/models" if a.api_base else "/v1/models")
    with urllib.request.urlopen(urllib.request.Request(url, headers=_auth_headers(a)), timeout=30) as r:
        data = json.loads(r.read())["data"]
    if a.api_base and len(data) > 1:
        raise SystemExit(f"{url} lists {len(data)} models: name one with --model")
    return data[0]["id"]


def summarize(results):
    s = {"n": len(results), "pass": sum(r["passed"] for r in results), "cap_hits": sum(r["cap_hit"] for r in results),
         "mean_completion_tokens": (sum(r["completion_tokens"] or 0 for r in results) / max(1, len(results))),
         "wall_h": sum(r["wall_s"] for r in results) / 3600, "by": {}}
    s["pass_at_1"] = s["pass"] / max(1, s["n"])
    s["empty_answers"] = sum(1 for r in results if not (r.get("content") or "").strip())
    if any("passed_lenient" in r for r in results):
        s["pass_lenient"] = sum(bool(r.get("passed_lenient", r["passed"])) for r in results)
    for key in ("difficulty", "platform"):
        g = defaultdict(list)
        for r in results:
            g[r[key]].append(r["passed"])
        s["by"][key] = {k: {"n": len(v), "pass_at_1": sum(v) / len(v)} for k, v in sorted(g.items())}
    return s


RESUME_KEYS = ("model", "arm", "effort", "max_tokens", "temperature", "top_p", "seed")


def check_resume(out, now, rows):
    """Refuse to add to, or summarize, results made with other settings: `now` against the newest config.<time>.json
    and the rows' own arm labels. A key the old config lacks, or that is None now (the model, when nothing is left to
    ask), is not compared."""
    if not rows:
        return
    old = {}
    configs = sorted(Path(out).glob("config.*.json"))
    if configs:
        old = json.loads(configs[-1].read_text())
    diff = [f"{k}: {old[k]!r} there, {now[k]!r} now" for k in RESUME_KEYS
            if k in old and now.get(k) is not None and old[k] != now[k]]
    arms = sorted({r["arm"] for r in rows if r.get("arm") is not None} - {now["arm"]})
    if arms and not any(d.startswith("arm:") for d in diff):
        diff.append(f"arm: rows of {arms} there, {now['arm']!r} now")
    if diff:
        raise SystemExit(f"{out} holds {len(rows)} results made with other settings ({'; '.join(diff)}). Use a new "
                         "--out: they would be mixed into, or reported as, this run's score.")
    if old.get("server") not in (None, now["server"]):
        print(f"WARNING: {out} was started against {old['server']}, now {now['server']}: make sure it serves the same "
              "model and loop settings", file=sys.stderr, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default=None, help="LiveCodeBench jsonl (e.g. loopedqwen data/public_benchmarks/test6.jsonl)")
    ap.add_argument("--select", type=int, default=0, help="write a stratified subset of this size and exit")
    ap.add_argument("--select-out", default=None)
    ap.add_argument("--select-seed", type=int, default=20261127)
    ap.add_argument("--ids", default=None, help="file of question_ids to run (default: all)")
    ap.add_argument("--server", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default=None)
    ap.add_argument("--arm", required=False, default="arm", help="label stored with every result (base, ctl, loop_T2, ...)")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--request-timeout", type=float, default=7200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--api-base", action="store_true",
                    help="--server is an OpenAI-compatible API base that already ends in /v1 (e.g. a hosted provider)")
    ap.add_argument("--api-key-file", default=None, help="file holding a bearer token (hosted APIs)")
    ap.add_argument("--retries", type=int, default=4, help="per request, with backoff; a request that still fails is "
                    "written to errors.jsonl (not scored) and retried by the next resume")
    ap.add_argument("--regrade", action="store_true", help="re-grade results.jsonl from the stored answers, one at a "
                    "time, then rewrite the summary (no requests)")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="parallel requests (hosted APIs; a local sushi serves one request at a time)")
    ap.add_argument("--allow-unsandboxed", action="store_true", help="run the generated programs even where no sandbox "
                    f"works (same as {ALLOW_ENV}=1): they can then read your files and use the network")
    ap.add_argument("--check-sandbox", action="store_true", help="only report the sandbox and exit (non-zero when "
                    "grading would refuse to run): for scripts, before they load a model")
    a = ap.parse_args(argv)
    if a.check_sandbox:
        print(f"sandbox: {require_sandbox(a.allow_unsandboxed)}")
        return
    if not a.problems:
        ap.error("--problems is required")
    items = [json.loads(x) for x in Path(a.problems).read_text().splitlines() if x.strip()]
    if a.select:
        if not a.select_out:
            ap.error("--select-out is required with --select")
        ids = select_subset(items, a.select, a.select_seed)
        Path(a.select_out).write_text("".join(i + "\n" for i in ids))
        print(f"{len(ids)} ids -> {a.select_out}")
        return
    if not a.out:
        ap.error("--out is required")
    if a.ids:  # run in the ids file's order (a subset listed first is finished first), each id once
        order = list(dict.fromkeys(Path(a.ids).read_text().split()))
        by_id = {it["question_id"]: it for it in items}
        items = [by_id[q] for q in order if q in by_id]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_f = out / "results.jsonl"
    if a.regrade:  # sequential re-grade of the stored answers -> results.regraded.jsonl + summary.regraded.json
        require_sandbox(a.allow_unsandboxed)
        by_id = {it["question_id"]: it for it in items}
        old = [json.loads(x) for x in res_f.read_text().splitlines() if x.strip()]
        new = []
        for r in old:
            if r["question_id"] in by_id and not r.get("error"):
                r = dict(r, passed_before_regrade=r["passed"],
                         passed=bool(grade_livecodebench(by_id[r["question_id"]], extract_code(r["content"], thinking=False))))
                if "reasoning" in r:
                    r["passed_lenient"], r["lenient_source"] = lenient_pass(by_id[r["question_id"]], r["content"],
                                                                            r["reasoning"], r["passed"])
                new.append(r)
        (out / "results.regraded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
        changed = [r["question_id"] for r in new if r["passed"] != r["passed_before_regrade"]]
        summ = dict(summarize(new), regrade_changed=changed)
        (out / "summary.regraded.json").write_text(json.dumps(summ, indent=1) + "\n")
        print(json.dumps(summ))
        return
    # a row that recorded a request error is not a result: the resume requests it again
    have = ([r for r in map(json.loads, filter(str.strip, res_f.read_text().splitlines())) if not r.get("error")]
            if res_f.exists() else [])
    done = {r["question_id"] for r in have}
    pending = [it for it in items if it["question_id"] not in done]
    if pending:
        sandbox = require_sandbox(a.allow_unsandboxed)  # before the first request: they cost hours
        model = a.model or model_id(a)
        check_resume(out, dict(vars(a), model=model), have)
        (out / f"config.{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
            json.dumps({**vars(a), "model": model, "n_items": len(items), "n_pending": len(pending),
                        "sandbox": sandbox}, indent=1) + "\n")
    else:
        check_resume(out, vars(a), have)
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock, grade_lock = threading.Lock(), threading.Lock()

    def one(k_it):
        k, it = k_it
        t0 = time.perf_counter()
        resp, err = None, None
        max_attempts = max(1, a.retries + 1)
        for attempt in range(max_attempts):
            try:
                resp, err = chat(a.server, model, build_lcb_prompt(it), a), None
                break
            except Exception as e:  # noqa: BLE001 - retried with backoff; never scored as a wrong answer
                err = repr(e)
                if attempt + 1 < max_attempts:
                    time.sleep(min(120, 10 * 2 ** attempt))
        wall = time.perf_counter() - t0
        if err is not None:  # not a result: logged and left for the next resume
            with lock:
                with (out / "errors.jsonl").open("a") as f:
                    f.write(json.dumps({"question_id": it["question_id"], "arm": a.arm, "error": err,
                                        "t": time.strftime("%F %T")}) + "\n")
                print(json.dumps({"question_id": it["question_id"], "error": err[:200]}), flush=True)
            return
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        if not reasoning and "<think>" in content and "</think>" in content:
            m = INLINE_THINK_RE.match(content)
            if m:
                reasoning, content = m.group(1), m.group(2)
        code = extract_code(content, thinking=False)
        with grade_lock:  # one grader at a time: the per-problem wall-clock budget must not depend on --concurrency
            passed = grade_livecodebench(it, code)
            passed_lenient, lenient_src = lenient_pass(it, content, reasoning, passed)
        usage = resp.get("usage") or {}
        rec = {"question_id": it["question_id"], "arm": a.arm, "difficulty": it["difficulty"],
               "platform": it["platform"], "passed": bool(passed), "cap_hit": choice.get("finish_reason") == "length",
               "finish_reason": choice.get("finish_reason"), "completion_tokens": usage.get("completion_tokens"),
               "wall_s": round(wall, 1), "error": err, "content": content,
               "reasoning_chars": len(reasoning),
               # the reasoning's end: shows why a run stopped without an answer (an EOS inside the thinking) or looped
               "reasoning_tail": reasoning[-REASONING_TAIL:],
               # 2026-11-28: the FULL reasoning, and a secondary lenient score (the reasoning's last complete code block
               # when the answer is empty), separating "can't solve" from "can't emit"; `passed` stays strict
               "reasoning": reasoning, "passed_lenient": passed_lenient, "lenient_source": lenient_src,
               "empty_answer": not content.strip()}
        with lock:
            with res_f.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k2: rec[k2] for k2 in ("question_id", "passed", "cap_hit", "completion_tokens", "wall_s")}),
                  f"[{k + 1}/{len(items)}]", flush=True)

    todo = [(k, it) for k, it in enumerate(items) if it["question_id"] not in done]
    with ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
        list(ex.map(one, todo))
    want = {it["question_id"] for it in items}  # the summary covers exactly the --ids set
    results = [json.loads(x) for x in res_f.read_text().splitlines()] if res_f.exists() else []
    results = [r for r in results if r["question_id"] in want and not r.get("error")]
    if results:  # else no request was answered: that is no score of 0
        (out / "summary.json").write_text(json.dumps(summarize(results), indent=1) + "\n")
        print(json.dumps(summarize(results)))
    missing = sorted(want - {r["question_id"] for r in results})
    if missing:  # a run with unanswered problems must not look finished (a queue marks it failed; resume retries)
        print(json.dumps({"missing": missing}), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
