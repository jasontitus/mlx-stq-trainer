#!/usr/bin/env python3
"""Generate and subprocess-verify DeepSeek-V4.1-Flash-1017 traces via an OpenAI-compatible API.

Safety & quality invariants:
  - Sends only decontaminated public/synthetic coding prompts from prompts_*.jsonl.
  - Reads the API key from --api-key-file or $DEEPINFRA_API_KEY / $OPENAI_API_KEY; never prints or logs the key.
  - Executes candidate Python code in an isolated subprocess (`python -I`) without network, file writes
    outside temp dirs, or the environment (it holds the API key): tools/bench/lcb_eval.py, sandbox-exec on macOS and
    bubblewrap on Linux. Without a working sandbox it stops before the first request, unless --allow-unsandboxed.
  - Enforces unit-test pass (`stdin_stdout` with float tolerance, `py_assert`, `py_perf >= 2.0x`, or `exact_literals`),
    `finish_reason == "stop"`, and strict `<think>` mode fidelity (`Direct` vs `low`/`high`).
  - Resumable: skips prompt IDs already recorded without API transport errors in `--out`.

Example:
  python3 tools/loop_generate_verify.py \
      --prompts prompts_r5.jsonl \
      --out raw_verified_r5.jsonl \
      --api-key-file ~/.config/deepinfra.key \
      --concurrency 16
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from lcb_eval import reached_end, require_sandbox, run_untrusted, with_end_marker  # noqa: E402

_PERF_LOCK = threading.Lock()
CODE_BLOCK_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_TAG_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$|^[+-]?\d+[eE][+-]?\d+$")
LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)


def run_py_sandboxed(code: str, stdin_data: str = "", timeout_s: float = 6.0,
                     to_the_end: bool = False) -> tuple[bool, str, str]:
    """(exit 0, stdout, stderr). to_the_end: for code with tests after it, which an answer that exits skips."""
    mark = None
    if to_the_end:
        code, mark = with_end_marker(code)
    argv = [sys.executable, "-I", "-c", code]
    try:
        proc = run_untrusted(argv, input=stdin_data, capture_output=True, text=True, timeout=timeout_s)
        if mark and proc.returncode == 0 and not reached_end(proc, mark):
            return False, proc.stdout, "exited before the end of the tests"
        return proc.returncode == 0, proc.stdout, proc.stderr[-400:]
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as exc:
        return False, "", str(exc)[:200]


def norm_lines(s: str) -> list[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip()]


def stdout_matches(got: str, expected: str, tol: float = 1e-6) -> bool:
    got_lines = norm_lines(got)
    exp_lines = norm_lines(expected)
    if got_lines == exp_lines:
        return True
    if len(got_lines) != len(exp_lines):
        return False
    for gl, el in zip(got_lines, exp_lines):
        gtoks, etoks = gl.split(), el.split()
        if len(gtoks) != len(etoks):
            return False
        for gt, et in zip(gtoks, etoks):
            if gt == et:
                continue
            if not FLOAT_TOKEN_RE.match(et):
                return False
            try:
                gv, ev = float(gt), float(et)
            except ValueError:
                return False
            if not (math.isfinite(gv) and math.isfinite(ev) and math.isclose(gv, ev, rel_tol=tol, abs_tol=tol)):
                return False
    return True


def extract_code(body: str) -> str | None:
    blocks = CODE_BLOCK_RE.findall(body or "")
    if blocks:
        return blocks[-1].strip()
    s = (body or "").strip()
    if any(k in s for k in ("def ", "class ", "import ", "sys.stdin", "input(")):
        return s
    return None


def _literal_at(text: str) -> tuple[Any, int] | None:
    """(value, end) of the Python literal `text` starts with (number, string, list, tuple, dict, True/False/None)."""
    if text.startswith(("(", "[", "{")):
        depth = 0
        for i, ch in enumerate(text):
            depth += (ch in "([{") - (ch in ")]}")
            if depth == 0:
                end = i + 1
                break
        else:
            return None
    else:
        m = re.match(r"""-?(?:0[bxo][\da-fA-F]+|\d+(?:_\d+)*(?:\.\d+)?(?:[eE][+-]?\d+)?)(?!\w)|(?:True|False|None)\b"""
                     r"""|'[^'\n]*'|"[^"\n]*\"""", text)
        if not m:
            return None
        end = m.end()
    try:
        return ast.literal_eval(text[:end]), end
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


CALL_RE = re.compile(r"(?<![\w.])[A-Za-z_][\w.]*\([^()\n]*\)")  # min(23, 40)
ARROW_RE = re.compile(r"[ \t]*(?:→|⇒|->|=>)[ \t]*")
MORE_RE = re.compile(r"[ \t]*(?:[+*/%^&]+[ \t]*[\w(\[]|-[ \t]*[\d(\[])")  # `1 + 2`: the literal is not the whole value
# the left part of a calculation, up to its next `=`: `5 + 18 = `, `dp[2][2] = `
CALC_RE = re.compile(r"-?[\w\[\]().]+(?:[ \t]*[-+*/%&^<>][-+*/%&^<> \t]*[\w\[\]().]+)*[ \t]*=[ \t]*")


def _same(a: Any, b: Any) -> bool:
    """Equal, and of the same types (1, 1.0 and True are three values); the order of dict keys and sets is free."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a == b and sorted(map(repr, a.items())) == sorted(map(repr, b.items()))
    return repr(a) == repr(b) or (isinstance(a, set) and a == b)


def final_assignment_ok(lit: str, content: str) -> bool:
    """Does the LAST value the answer gives for the left side of `lhs = rhs` equal rhs? The value must be written as an
    assignment (`=`, `:`, `is`, an arrow or a table cell), with or without markdown around it; the same digits anywhere
    else in the answer do not count. `state: 1 → 2 → 3` gives 3; `state = 1 + 2` gives no value. A right side like
    `9 (0b001001)` also needs its binary form on the same line."""
    def plain(s: str) -> str:
        s = re.sub(r"\\(?:text|texttt|mathrm|mathtt)\{([^{}\n]*)\}", r"\1", s)
        return re.sub(r"`|\*\*|\$", "", s).replace("\\_", "_")
    lhs, _, rhs = (x.strip() for x in plain(lit).partition("="))
    text = plain(content)
    at = re.compile(r"(?<![\w.])" + re.escape(lhs) + r"[ \t]*(?:\([^()\n]*\)[ \t]*)?(?:==?|:|\||→|->|\bis\b)\s*")
    want = _literal_at(rhs)
    if want is None:  # not a literal: the text of the last `lhs =`, as a whole word
        ends = [m.end() for m in at.finditer(text) if "=" in m.group()[len(lhs):]]
        return bool(ends) and re.match(re.escape(rhs) + r"(?![\w.]*\w)", text[ends[-1]:]) is not None
    extra = re.findall(r"\b0b([01]+)\b", rhs[want[1]:])
    ok = False
    for m in at.finditer(text):
        tail = text[m.end():]
        line = tail.split("\n", 1)[0]
        if "'" not in line and '"' not in line:
            tail = CALL_RE.sub("f", line) + tail[len(line):]
        while step := CALC_RE.match(tail):  # `ans = 5 + 18 = 23` says 23
            tail = tail[step.end():]
        got = _literal_at(tail)
        while got and (arrow := ARROW_RE.match(tail, got[1])) and (new := _literal_at(tail[arrow.end():])):
            tail, got = tail[arrow.end():], new
        if got is None or MORE_RE.match(tail, got[1]):  # prose or an expression, not a value of lhs
            continue
        rest = tail[got[1]:].split("\n", 1)[0]
        ok = _same(got[0], want[0]) and all(re.search(rf"(?<!\w)(?:0b)?{b}\b", rest) for b in extra)
    return ok


def verify_item(item: dict[str, Any], content: str) -> tuple[bool, dict[str, Any]]:
    vtype = item["verify_type"]
    if vtype == "exact_literals":
        missing = [lit for lit in item.get("must_contain", []) if not final_assignment_ok(lit, content)]
        return len(missing) == 0, {"missing": missing}

    code = extract_code(content)
    if not code:
        return False, {"reason": "no_code_block"}

    if vtype == "stdin_stdout":
        for idx, tc in enumerate(item["io_cases"]):
            ok, got, err = run_py_sandboxed(LCB_IMPORTS + "\n" + code, stdin_data=tc["input"], timeout_s=6.0)
            if not ok:
                return False, {"reason": f"case_{idx}_runtime_err", "err": err}
            if not stdout_matches(got, tc["output"]):
                return False, {
                    "reason": f"case_{idx}_mismatch",
                    "got": norm_lines(got)[:3],
                    "exp": norm_lines(tc["output"])[:3],
                }
        return True, {"cases_passed": len(item["io_cases"])}

    if vtype == "py_assert":
        ok, _, err = run_py_sandboxed(LCB_IMPORTS + "\n" + code + "\n\n" + item["tests"], timeout_s=6.0,
                                      to_the_end=True)
        return ok, {"err": err} if not ok else {"asserts": "ok"}

    if vtype == "py_perf":
        ok, _, err = run_py_sandboxed(LCB_IMPORTS + "\n" + code + "\n\n" + item["tests"], timeout_s=6.0,
                                      to_the_end=True)
        if not ok:
            return False, {"reason": "unit_test_fail", "err": err}
        naive_bench = (
            "import time\n" + item["naive_code"] + "\n_t0=time.perf_counter()\n"
            + item["bench"] + "\nprint('T=', time.perf_counter()-_t0)\n"
        )
        fast_bench = (
            "import time\n" + LCB_IMPORTS + "\n" + code + "\n_t0=time.perf_counter()\n"
            + item["bench"] + "\nprint('T=', time.perf_counter()-_t0)\n"
        )
        with _PERF_LOCK:
            ok_n, out_n, _ = run_py_sandboxed(naive_bench, timeout_s=8.0, to_the_end=True)
            ok_f, out_f, err_f = run_py_sandboxed(fast_bench, timeout_s=8.0, to_the_end=True)
        if not ok_n or not ok_f or "T=" not in out_n or "T=" not in out_f:
            return False, {"reason": "bench_fail", "err": err_f}
        try:
            tn = float(out_n.split("T=")[-1].strip().splitlines()[0])
            tf = float(out_f.split("T=")[-1].strip().splitlines()[0])
        except (ValueError, IndexError):
            return False, {"reason": "bench_parse_fail"}
        if not (math.isfinite(tn) and math.isfinite(tf) and tn > 0.0 and tf >= 0.0):
            return False, {"reason": "bench_parse_fail"}
        speedup = tn / max(1e-6, tf)
        return speedup >= 2.0, {"speedup": round(speedup, 2)}

    return False, {"reason": f"unknown_verify_type:{vtype}"}


def call_teacher(
    item: dict[str, Any],
    *,
    api_base: str,
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout_s: float,
    retries: int = 3,
) -> dict[str, Any]:
    is_direct = item["mode"] == "direct"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": min(max_tokens, 4096) if is_direct else max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "stream": False,
    }
    if is_direct:
        payload["reasoning_effort"] = "none"
        payload["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
    else:
        payload["reasoning_effort"] = item["api_effort"]

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    url = api_base.rstrip("/") + "/chat/completions"

    last_err = ""
    t0 = time.perf_counter()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if not (isinstance(raw, dict) and raw.get("choices")):
                raise RuntimeError(f"HTTP 200 without choices: {json.dumps(raw)[:300]}")
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {exc.code}: {body}"
            if is_direct and exc.code in (400, 422) and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                continue
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
        except Exception as exc:
            last_err = str(exc)[:300]
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    else:
        return {"id": item["id"], "bucket": item["bucket"], "error": last_err, "passed": False}

    wall_s = time.perf_counter() - t0
    choice = (raw.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")
    reasoning = msg.get("reasoning_content")
    content = msg.get("content") or ""

    if reasoning is None and "<think>" in content:
        m = THINK_TAG_RE.match(content)
        if m:
            reasoning, content = m.group(1), m.group(2)

    if is_direct:
        had_think = bool(reasoning and reasoning.strip())
        reasoning_out = None
    else:
        had_think = bool(reasoning and reasoning.strip())
        reasoning_out = (reasoning or "").strip()

    usage = raw.get("usage") or {}
    passed_raw, vinfo = verify_item(item, content)
    mode_ok = (not had_think) if is_direct else (had_think and len(reasoning_out or "") > 20)
    passed = bool(passed_raw and finish_reason == "stop" and content.strip() and mode_ok)

    return {
        "id": item["id"],
        "src_id": item.get("src_id"),
        "bucket": item["bucket"],
        "mode": item["mode"],
        "api_effort": item["api_effort"],
        "effort": item["effort"],
        "prompt": item["prompt"],
        "reasoning": reasoning_out,
        "answer": content.strip(),
        "finish_reason": finish_reason,
        "had_think": had_think,
        "mode_ok": mode_ok,
        "passed_tests": passed_raw,
        "passed": passed,
        "verify_info": vinfo,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "estimated_cost": usage.get("estimated_cost"),
        "wall_s": round(wall_s, 2),
    }


def resolve_api_key(api_key_file: str | None) -> str:
    if api_key_file:
        key = Path(api_key_file).expanduser().read_text().strip()
        if key:
            return key
    for env_name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    raise SystemExit("Provide --api-key-file or set $DEEPINFRA_API_KEY / $OPENAI_API_KEY")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-base", default="https://api.deepinfra.com/v1/openai")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--max-tokens", type=int, default=28672)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--allow-unsandboxed", action="store_true", help="run the generated programs even where no sandbox "
                    "works: they can then read your files and use the network")
    a = ap.parse_args()
    require_sandbox(a.allow_unsandboxed)  # before any paid request

    api_key = resolve_api_key(a.api_key_file)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_records: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if not r.get("error"):
                        done_records[r["id"]] = r

    items = [json.loads(ln) for ln in Path(a.prompts).read_text().splitlines() if ln.strip()]
    if a.limit > 0:
        items = items[: a.limit]
    pending = [x for x in items if x["id"] not in done_records]
    print(f"[gen] {len(items)} total, {len(done_records)} already done, {len(pending)} pending (concurrency={a.concurrency})", flush=True)

    t_start = time.perf_counter()
    n_done = 0

    with out_path.open("a") as out_f, concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as pool:
        futs = [
            pool.submit(
                call_teacher,
                it,
                api_base=a.api_base,
                model=a.model,
                api_key=api_key,
                max_tokens=a.max_tokens,
                temperature=a.temperature,
                seed=a.seed,
                timeout_s=a.timeout,
            )
            for it in pending
        ]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            n_done += 1
            if not rec.get("error"):
                done_records[rec["id"]] = rec
            ct = int(rec.get("completion_tokens") or 0)
            print(
                f"[{n_done}/{len(pending)}] {rec['id']} bucket={rec['bucket']} "
                f"passed={rec.get('passed')} (tests={rec.get('passed_tests')}, mode_ok={rec.get('mode_ok')}) "
                f"tok={ct} wall={rec.get('wall_s')}s info={rec.get('verify_info') or rec.get('error')}",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start
    want_ids = {it["id"] for it in items}
    all_done = [r for rid, r in done_records.items() if rid in want_ids]
    tot_completed = len(all_done)
    tot_passed = sum(bool(r.get("passed")) for r in all_done)
    tot_toks = sum(int(r.get("completion_tokens") or 0) for r in all_done)
    tot_cost = sum(float(r.get("estimated_cost") or 0.0) for r in all_done)
    summary = {
        "completed": tot_completed,
        "passed": tot_passed,
        "pass_rate": round(tot_passed / max(1, tot_completed), 4),
        "completion_tokens": tot_toks,
        "reported_cost_usd": round(tot_cost, 5),
        "wall_s": round(elapsed, 2),
        "session_completed": n_done,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
