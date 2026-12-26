#!/usr/bin/env python3
"""Build decontaminated Round-5 (R5) prompt + unit-test pools for Looped DeepSeek-V4.1-Flash.

Constructs multi-effort candidate prompts across:
  1. Competitive coding (`effort="high"`=75, `effort="low"`=50, `Direct`), pre-verifying that the upstream reference
     solution passes all extracted Sample Input / Sample Output test cases in a sandboxed subprocess
     (tools/bench/lcb_eval.py: sandbox-exec on macOS, bubblewrap on Linux; without a working one the tool refuses to
     start, unless --allow-unsandboxed).
  2. Multi-invariant / multi-function bug localization & repair (`effort="high"`=75) and `O(N^2) -> O(N)` `TLE -> AC`
     optimization (`effort="high"`=75, >=2.0x speedup target), when `--loopedqwen-dir` generators are provided.
  3. Stateful execution tracing (`effort="low"`=50 and `Direct`), verified against exact literal assignments.

Pre-generation decontamination:
  - Excludes all `src_id`s from prior rounds and held-out `exclude_src_ids.txt`.
  - Drops any prompt sharing a word 13-gram (`[a-z0-9]+`) with `bench_texts.jsonl`, LiveCodeBench v5/v6, MBPP+,
    HumanEval+, AIME 2025, or GPQA Diamond.
  - Drops any prompt with word 8-gram Jaccard >= 0.5 against held-out eval prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from lcb_eval import require_sandbox, run_untrusted  # noqa: E402

WORD_RE = re.compile(r"[a-z0-9]+")
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JACKRONG_HEADER = (
    "You are a helpful and harmless assistant. You should think step-by-step before responding to the instruction "
    "below.\n\nPlease use python programming language only.\n\n"
    "You must use ```python for just the final solution code block with the following format:\n"
    "```python\n# Your code here\n```\n\n"
)
EXAMPLE_IO_PATTERNS = [
    re.compile(
        r"-----Sample Input-----\s*\n(.*?)\n+\s*-----Sample Output-----\s*\n(.*?)(?=\n+\s*-----|\Z)",
        re.DOTALL,
    ),
    re.compile(
        r"Input:?\s*\n(.*?)\n+\s*Output:?\s*\n(.*?)(?=\n+\s*(?:Input:?|-----|\Z))",
        re.DOTALL,
    ),
]


def strip_jr_header(text: str) -> str:
    s = str(text)
    if s.startswith(JACKRONG_HEADER):
        return s[len(JACKRONG_HEADER) :].strip()
    if "# Your code here\n```" in s[:400]:
        return s.split("# Your code here\n```", 1)[-1].strip()
    return s.strip()


def words(text: str) -> list[str]:
    return WORD_RE.findall(str(text).lower())


def word_ngrams(text: str, n: int) -> set[int]:
    w = words(text)
    if len(w) < n:
        return set()
    return {hash(" ".join(w[i : i + n])) for i in range(len(w) - n + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def run_py_sandboxed(code: str, stdin_data: str = "", timeout_s: float = 4.0) -> tuple[bool, str]:
    argv = [sys.executable, "-I", "-c", code]
    try:
        proc = run_untrusted(argv, input=stdin_data, capture_output=True, text=True, timeout=timeout_s)
        return proc.returncode == 0, proc.stdout
    except Exception:
        return False, ""


def norm_lines(s: str) -> list[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip()]


def extract_last_py(text: str) -> str | None:
    if "</think>" in text:
        _, _, text = text.rpartition("</think>")
    blocks = CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return None


def extract_sample_io(prompt: str) -> list[dict[str, str]]:
    body = strip_jr_header(prompt)
    idx = -1
    for tag in ("-----Examples", "-----Example", "-----Sample Input"):
        pos = body.find(tag)
        if pos >= 0 and (idx < 0 or pos < idx):
            idx = pos
    tail = body[idx:] if idx >= 0 else body[-3000:]
    pairs = []
    for rx in EXAMPLE_IO_PATTERNS:
        for m in rx.finditer(tail):
            inp = m.group(1).strip()
            out = m.group(2).strip()
            for marker in ("\n-----", "\nNote", "\nExplanation", "\nExample case"):
                if marker in out:
                    out = out.split(marker, 1)[0].strip()
            if inp and out and len(inp) < 4000 and len(out) < 4000:
                pairs.append({"input": inp + "\n", "output": out})
        if pairs:
            break
    return pairs


def load_benchmark_13grams(
    loop_dir: Path | None, loopsrc_dir: Path | None, pub_bench_dir: Path | None
) -> tuple[set[int], list[set[int]]]:
    g13: set[int] = set()
    eval_shingles8: list[set[int]] = []

    if loopsrc_dir:
        bench_jsonl = loopsrc_dir / "agentic/bench_texts.jsonl"
        if bench_jsonl.exists():
            with bench_jsonl.open() as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        txt = obj.get("text") or obj.get("prompt") or json.dumps(obj)
                        g13.update(word_ngrams(txt, 13))

    if pub_bench_dir:
        for jf in ("test6.jsonl", "test5.jsonl", "mbpp_plus.jsonl", "aime_2025.jsonl", "gpqa_diamond.jsonl"):
            p = pub_bench_dir / jf
            if p.exists():
                with p.open() as f:
                    for line in f:
                        if line.strip():
                            obj = json.loads(line)
                            for k in ("question_content", "prompt", "question", "Problem", "text"):
                                if obj.get(k):
                                    g13.update(word_ngrams(str(obj[k]), 13))

        for pq_path in sorted(pub_bench_dir.glob("*.parquet")):
            import pyarrow.parquet as pq

            for r in pq.read_table(pq_path).to_pylist():
                if r.get("prompt"):
                    g13.update(word_ngrams(str(r["prompt"]), 13))

    if loop_dir:
        for ef in ("nll_sources.jsonl", "think_prefix_sources.jsonl"):
            ep = loop_dir / "evalsrc-code" / ef
            if ep.exists():
                with ep.open() as f:
                    for line in f:
                        if line.strip():
                            obj = json.loads(line)
                            pr = strip_jr_header(str(obj.get("prompt") or ""))
                            if pr:
                                g13.update(word_ngrams(pr, 13))
                                eval_shingles8.append(word_ngrams(pr, 8))
    return g13, eval_shingles8


def load_excluded_src_ids(loop_dir: Path | None, extra_exclude_files: list[str]) -> set[str]:
    excl: set[str] = set()
    if loop_dir:
        ex_file = loop_dir / "evalsrc-code/exclude_src_ids.txt"
        if ex_file.exists():
            excl.update(x.strip() for x in ex_file.read_text().splitlines() if x.strip())
        for rel in (
            "pilot/rows.jsonl",
            "think16k/rows.jsonl",
            "r3/think/rows.clean.jsonl",
            "r4/long/rows.clean.jsonl",
            "r4/longval/rows.clean.jsonl",
        ):
            rp = loop_dir / rel
            if rp.exists():
                with rp.open() as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            for k in ("src_id", "id"):
                                if r.get(k) is not None:
                                    excl.add(str(r[k]))
    for ef in extra_exclude_files:
        p = Path(ef)
        if p.exists():
            excl.update(x.strip() for x in p.read_text().splitlines() if x.strip())
    return excl


def build_loopedqwen_items(
    lq_dir: Path, seed: int, n_bug: int = 45, n_opt: int = 35, n_trace: int = 50
) -> list[dict[str, Any]]:
    sys.path.insert(0, str(lq_dir / "scripts"))
    sys.path.insert(0, str(lq_dir))
    import build_v3_dataset as bv3  # type: ignore
    from data import coding_tasks as ct  # type: ignore

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    attempts = 0
    while sum(1 for x in items if x["bucket"] == "bug_repair_high") < n_bug and attempts < n_bug * 15:
        attempts += 1
        if attempts % 2 == 0:
            raw, (buggy, gold, tests) = bv3._gen_multifile_bugfix(rng)
            prompt = raw["prompt"]
        else:
            d = rng.choice([ct._gen_invariant_validator])(rng)
            buggy, gold, tests, prompt = d["buggy_code"], d["gold_code"], d["tests"], d["prompt"]
        h = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        if h in seen_prompts:
            continue
        ok_b, _ = run_py_sandboxed(buggy + "\n\n" + tests)
        ok_g, _ = run_py_sandboxed(gold + "\n\n" + tests)
        if ok_b or not ok_g:
            continue
        seen_prompts.add(h)
        items.append({
            "id": f"r5_bug_{h}",
            "bucket": "bug_repair_high",
            "mode": "think",
            "api_effort": "high",
            "effort": 75,
            "prompt": prompt,
            "verify_type": "py_assert",
            "tests": tests,
            "bench": None,
            "naive_code": buggy,
        })

    attempts = 0
    while sum(1 for x in items if x["bucket"] == "perf_opt_high") < n_opt and attempts < n_opt * 20:
        attempts += 1
        raw, (naive, fast, tests, bench) = bv3._gen_perf_opt(rng)
        salt_comment = f"# Problem variant #{attempts}: preserve exact return types and edge-case semantics.\n"
        prompt = raw["prompt"].replace("```python\n", "```python\n" + salt_comment, 1)
        h = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        if h in seen_prompts:
            continue
        ok_f, _ = run_py_sandboxed(fast + "\n\n" + tests)
        if not ok_f:
            continue
        seen_prompts.add(h)
        items.append({
            "id": f"r5_opt_{h}",
            "bucket": "perf_opt_high",
            "mode": "think",
            "api_effort": "high",
            "effort": 75,
            "prompt": prompt,
            "verify_type": "py_perf",
            "tests": tests,
            "bench": bench,
            "naive_code": naive,
        })

    attempts = 0
    while sum(1 for x in items if x["bucket"].startswith("exec_trace_")) < n_trace and attempts < n_trace * 10:
        attempts += 1
        is_direct = attempts % 2 == 0
        d = bv3._gen_exec_trace(rng, is_direct=is_direct)
        prompt = d["prompt"]
        if is_direct:
            prompt += "\n\nRespond concisely and end with the exact Python literals shown in the prompt."
        h = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        if h in seen_prompts:
            continue
        must_contain = [
            ln.strip().lstrip("- ").strip("`")
            for ln in d["answer"].splitlines()
            if ln.strip().startswith("- `") and "=" in ln
        ]
        if not must_contain:
            continue
        seen_prompts.add(h)
        items.append({
            "id": f"r5_trace_{'dir' if is_direct else 'low'}_{h}",
            "bucket": "exec_trace_direct" if is_direct else "exec_trace_low",
            "mode": "direct" if is_direct else "think",
            "api_effort": None if is_direct else "low",
            "effort": None if is_direct else 50,
            "prompt": prompt,
            "verify_type": "exact_literals",
            "must_contain": must_contain,
        })
    return items


def select_jackrong_prompts(
    jr_path: Path,
    seed: int,
    excl_ids: set[str],
    g13: set[int],
    eval_sh8: list[set[int]],
    n_high: int = 160,
    n_low: int = 25,
    n_direct: int = 25,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + 77)
    candidates_high = []
    candidates_short = []

    with jr_path.open() as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("id") or idx)
            sid = str((r.get("meta") or {}).get("source_id") or rid)
            if rid in excl_ids or sid in excl_ids or str(idx) in excl_ids:
                continue
            ctok = int((r.get("meta") or {}).get("completion_tokens") or 0)
            raw_prompt = str(r.get("input") or "").strip()
            body_prompt = strip_jr_header(raw_prompt)
            if not body_prompt or (word_ngrams(body_prompt, 13) & g13):
                continue
            sh8 = word_ngrams(body_prompt, 8)
            if any(jaccard(sh8, es) >= 0.5 for es in eval_sh8):
                continue
            io_cases = extract_sample_io(body_prompt)
            if not io_cases:
                continue
            if 4500 <= ctok <= 22000:
                candidates_high.append((rid, sid, ctok, body_prompt, r["output"], io_cases))
            elif 600 <= ctok <= 3000:
                candidates_short.append((rid, sid, ctok, body_prompt, r["output"], io_cases))

    rng.shuffle(candidates_high)
    rng.shuffle(candidates_short)
    out: list[dict[str, Any]] = []

    def verify_and_take(pool, target_n, bucket, mode, api_effort, effort_num):
        taken = 0
        for rid, sid, ctok, body_prompt, ref_out, io_cases in pool:
            if taken >= target_n:
                break
            ref_code = extract_last_py(ref_out)
            if not ref_code:
                continue
            all_ok = True
            for tc in io_cases:
                ok, got = run_py_sandboxed(ref_code, stdin_data=tc["input"], timeout_s=4.0)
                if not ok or norm_lines(got) != norm_lines(tc["output"]):
                    all_ok = False
                    break
            if not all_ok:
                continue
            p_final = (
                "Solve the following competitive programming problem in Python 3. "
                "Read input from standard input (`sys.stdin`) and write output to standard output.\n\n"
                + body_prompt
                + "\n\nProvide your complete solution inside a ```python``` code block."
            )
            out.append({
                "id": f"r5_jr_{bucket}_{rid[:16]}",
                "src_id": sid,
                "jr_id": rid,
                "ref_max_tokens": ctok,
                "bucket": bucket,
                "mode": mode,
                "api_effort": api_effort,
                "effort": effort_num,
                "prompt": p_final,
                "verify_type": "stdin_stdout",
                "io_cases": io_cases,
            })
            taken += 1

    print(f"[jackrong] Pre-filter pools: {len(candidates_high)} high-range, {len(candidates_short)} short-range", flush=True)
    verify_and_take(candidates_high, n_high, "comp_code_high", "think", "high", 75)
    verify_and_take(candidates_short[: len(candidates_short) // 2], n_low, "comp_code_low", "think", "low", 50)
    verify_and_take(candidates_short[len(candidates_short) // 2 :], n_direct, "comp_code_direct", "direct", None, None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--jackrong-jsonl", default=None, help="Path to Jackrong train.jsonl (optional if --loopsrc-dir set)")
    ap.add_argument("--loop-dir", default=None, help="Optional prior loop workspace root for eval/round exclusions")
    ap.add_argument("--loopsrc-dir", default=None, help="Optional loopsrc dir containing jackrong/ and agentic/")
    ap.add_argument("--loopedqwen-dir", default=None, help="Optional jasontitus/loopedqwen checkout for bug/opt/trace")
    ap.add_argument("--pub-bench-dir", default=None, help="Directory of public benchmark JSONL/Parquet files")
    ap.add_argument("--exclude-ids", action="append", default=[], help="Additional newline-delimited excluded ID files")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--n-jr-high", type=int, default=160)
    ap.add_argument("--n-jr-low", type=int, default=25)
    ap.add_argument("--n-jr-direct", type=int, default=25)
    ap.add_argument("--n-bug", type=int, default=45)
    ap.add_argument("--n-opt", type=int, default=35)
    ap.add_argument("--n-trace", type=int, default=50)
    ap.add_argument("--allow-unsandboxed", action="store_true", help="run the generated programs even where no sandbox "
                    "works: they can then read your files and use the network")
    a = ap.parse_args()
    require_sandbox(a.allow_unsandboxed)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loop_dir = Path(a.loop_dir) if a.loop_dir else None
    loopsrc_dir = Path(a.loopsrc_dir) if a.loopsrc_dir else None
    lq_dir = Path(a.loopedqwen_dir) if a.loopedqwen_dir else None
    pub_bench_dir = Path(a.pub_bench_dir) if a.pub_bench_dir else (lq_dir / "data/public_benchmarks" if lq_dir else None)

    g13, eval_sh8 = load_benchmark_13grams(loop_dir, loopsrc_dir, pub_bench_dir)
    excl_ids = load_excluded_src_ids(loop_dir, a.exclude_ids)
    print(f"[decontam] Loaded {len(g13):,} 13-grams, {len(eval_sh8)} eval 8-gram sets, {len(excl_ids)} excluded IDs", flush=True)

    lq_items: list[dict[str, Any]] = []
    if lq_dir and lq_dir.exists():
        lq_items = build_loopedqwen_items(lq_dir, a.seed, n_bug=a.n_bug, n_opt=a.n_opt, n_trace=a.n_trace)
        lq_items = [x for x in lq_items if not (word_ngrams(x["prompt"], 13) & g13)]

    jr_path = Path(a.jackrong_jsonl) if a.jackrong_jsonl else (loopsrc_dir / "jackrong/data/train.jsonl" if loopsrc_dir else None)
    jr_items: list[dict[str, Any]] = []
    if jr_path and jr_path.exists():
        jr_items = select_jackrong_prompts(
            jr_path, a.seed, excl_ids, g13, eval_sh8, n_high=a.n_jr_high, n_low=a.n_jr_low, n_direct=a.n_jr_direct
        )

    all_items = jr_items + lq_items
    rng = random.Random(a.seed + 999)
    rng.shuffle(all_items)

    (out_dir / "prompts_r5.jsonl").write_text("".join(json.dumps(x) + "\n" for x in all_items))
    smoke = []
    for want in ("comp_code_high", "perf_opt_high", "comp_code_low", "exec_trace_low", "comp_code_direct"):
        hit = next((x for x in all_items if x["bucket"] == want), None)
        if hit:
            smoke.append(hit)
    (out_dir / "prompts_smoke5.jsonl").write_text("".join(json.dumps(x) + "\n" for x in smoke))

    by_bucket: dict[str, int] = {}
    for x in all_items:
        by_bucket[x["bucket"]] = by_bucket.get(x["bucket"], 0) + 1
    manifest = {
        "seed": a.seed,
        "total_prompts": len(all_items),
        "smoke_prompts": len(smoke),
        "by_bucket": by_bucket,
        "excluded_ids_count": len(excl_ids),
        "benchmark_13grams_count": len(g13),
    }
    (out_dir / "prompts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
