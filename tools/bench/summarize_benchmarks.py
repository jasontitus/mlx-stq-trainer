#!/usr/bin/env python3
"""Summarize LiveCodeBench v6 evaluation runs with Host, Hardware, Engine, Concurrency,
Pass@1 (strict & lenient), Cap Hits, Completion Tokens, Wall-Clock Time, and Tok/s.

Usage:
    python tools/bench/summarize_benchmarks.py --bench-root bench --run Label::Host::Engine::/path/to/results.jsonl ...
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
from typing import Optional


def stats_for_rows(rows: list[dict], expected: int, batch_wall_s: Optional[float] = None,
                   batch_tokens: Optional[int] = None) -> Optional[dict]:
    """batch_tokens: those of batch_wall_s, where they are not all of the rows' (a resumed run)."""
    if not rows:
        return None
    n = len(rows)
    p = sum(bool(r.get("passed")) for r in rows)
    pl = sum(bool(r["passed_lenient"] if r.get("passed_lenient") is not None else r.get("passed")) for r in rows)
    caps = sum(bool(r.get("cap_hit")) for r in rows)
    toks = [int(r.get("completion_tokens") or 0) for r in rows]
    pass_toks = [int(r.get("completion_tokens") or 0) for r in rows if r.get("passed")]
    walls = [float(r.get("wall_s") or 0.0) for r in rows]
    sum_tok = sum(toks)
    sum_wall = sum(walls)
    return {
        "done": f"{n}/{expected}",
        "n": n,
        "expected": expected,
        "pass": p,
        "pass_lenient": pl,
        "pass_pct": round(100.0 * p / n, 1),
        "caps": caps,
        "mean_tok": round(sum_tok / n, 0),
        "median_tok": round(statistics.median(toks), 0),
        "mean_tok_passed": round(sum(pass_toks) / len(pass_toks), 0) if pass_toks else None,
        "total_tok": sum_tok,
        "sum_req_wall_min": round(sum_wall / 60.0, 1),
        "batch_wall_min": round(batch_wall_s / 60.0, 1) if batch_wall_s else None,
        "mean_wall_s": round(sum_wall / n, 1),
        "median_wall_s": round(statistics.median(walls), 1),
        "req_tok_per_s": round(sum_tok / max(0.1, sum_wall), 1),
        "batch_tok_per_s": round((sum_tok if batch_tokens is None else batch_tokens) / max(0.1, batch_wall_s), 1) if batch_wall_s else None,
    }


def load_jsonl(path: pathlib.Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if not r.get("error"):
            out[r["question_id"]] = r
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-root", default="bench", help="Directory holding lcb_*.txt subset ID lists")
    ap.add_argument(
        "--run",
        action="append",
        default=[],
        help="Spec 'Label::HostHardware::Engine::/path/to/results.jsonl' (repeatable)",
    )
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    a = ap.parse_args(argv)

    broot = pathlib.Path(a.bench_root)
    subsets = {}
    for name, fn in [
        ("smoke4", "lcb_smoke4.txt"),
        ("R13", "lcb_hard_R13.txt"),
        ("lcb_v6_20", "lcb_v6_20.txt"),
        ("all33", "lcb_all33.txt"),
    ]:
        f = broot / fn
        if f.exists():
            subsets[name] = list(dict.fromkeys(f.read_text().split()))

    # per arm: its rows, and the (seconds, tokens) of its batches, or None once the time of one of them is not known
    merged: dict[tuple[str, str, str], tuple[dict[str, dict], Optional[tuple[float, int]]]] = {}
    for spec in a.run:
        parts = spec.split("::", 3)
        if len(parts) != 4:
            raise SystemExit(f"Expected 'Label::HostHardware::Engine::Path', got: {spec!r}")
        label, host_hw, eng, rpath = parts
        rf = pathlib.Path(rpath)
        rows, metrics = load_jsonl(rf), {}
        sf = rf.parent / "subsets_summary.json"
        bm = rf.parent / "batch_meta.json"
        if sf.exists():
            metrics = json.loads(sf.read_text()).get("_batch_metrics") or {}
        elif bm.exists():
            metrics = json.loads(bm.read_text()) or {}
        wall, tokens = metrics.get("batch_wall_s"), metrics.get("batch_tokens")
        if tokens is None:  # before 2026-12-26: right for an arm that ran in one go
            tokens = sum(int(r.get("completion_tokens") or 0) for r in rows.values())
        key = (label, host_hw, eng)
        prev_rows, prev = merged.get(key, ({}, (0.0, 0)))
        overlap = bool(set(prev_rows) & set(rows))
        merged[key] = (
            {**prev_rows, **rows},
            (prev[0] + wall, prev[1] + tokens) if (wall and prev and not overlap) else None,
        )
    runs = [(k[0], k[1], k[2], v[0], v[1]) for k, v in merged.items()]

    board = {}
    print("| Subset | Arm | Host & Hardware | Engine | Pass (Lenient) | Caps | Mean Tok (Pass) | Mean Wall/Prob | Sum Wall | 1-Seq Tok/s |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for sub, ids in subsets.items():
        board[sub] = {}
        for label, host_hw, eng, rows_by_id, batch in runs:
            hit = [rows_by_id[q] for q in ids if q in rows_by_id]
            # the batch time is that of the whole run: it says nothing about a part of its problems
            st = stats_for_rows(hit, len(ids), *(batch if batch and len(hit) == len(rows_by_id) else ()))
            if not st:
                continue
            board[sub][label] = {"host_hardware": host_hw, "engine": eng, **st}
            pt = f"{st['mean_tok_passed']:.0f}" if st["mean_tok_passed"] is not None else "-"
            bw = f" (batch {st['batch_wall_min']:.1f}m)" if st["batch_wall_min"] else ""
            print(
                f"| `{sub}` | **{label}** | {host_hw} | {eng} | **{st['pass']}/{st['n']}** ({st['pass_pct']}%, len={st['pass_lenient']}) "
                f"| {st['caps']} | {st['mean_tok']:.0f} ({pt}) | {st['mean_wall_s']:.0f}s | {st['sum_req_wall_min']:.1f}m{bw} | {st['req_tok_per_s']:.1f} |"
            )

    if a.json_out:
        pathlib.Path(a.json_out).write_text(json.dumps(board, indent=2) + "\n")


if __name__ == "__main__":
    main()
