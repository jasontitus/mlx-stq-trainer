#!/usr/bin/env python3
"""Coding eval SOURCES for tools/loop_eval_build.py --nll (teacher-forced code NLL, docs/LOOP_SFT.md section 6):

  E1 jackrong_heldout  held-out Jackrong problems -> their final solution (chat mode), disjoint from every training
                       row's problem: the training rows' src_ids are excluded and so is any problem whose word 8-gram
                       Jaccard with a training prompt (or another E1 item) is >= --dup-jaccard (Jackrong shares a long
                       prompt template, so exact matching is not enough);
  E2 humaneval_plus / mbpp_plus   public reference solutions (paired across arms, so the off-policy style is shared).

Also writes <out>/exclude_src_ids.txt (E1's src_ids and their near-duplicates) for later training builds, and an
LCB-v6-vs-Jackrong n-gram contamination report.

  python tools/loop_code_evalsrc.py --tokenizer <pack> --jackrong train.jsonl --train-rows pilot/rows.jsonl \
      --humaneval he.parquet --mbpp mbpp_plus.jsonl --lcb test6.jsonl --out evalsrc-code
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "tools"))
from loop_data_build import items_from, load_table  # noqa: E402


def words(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def shingles(text, n=8):
    w = words(text)
    return {hash(" ".join(w[i:i + n])) for i in range(max(1, len(w) - n + 1))}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--jackrong", required=True)
    ap.add_argument("--train-rows", action="append", default=[], help="rows.jsonl of training sets (src_id, source)")
    ap.add_argument("--humaneval", default=None)
    ap.add_argument("--mbpp", default=None)
    ap.add_argument("--lcb", default=None, help="LiveCodeBench jsonl, for the contamination report only")
    ap.add_argument("--n-e1", type=int, default=150)
    ap.add_argument("--n-mbpp", type=int, default=200)
    ap.add_argument("--max-part-tokens", type=int, default=1536, help="E1: prompt and answer each at most this")
    ap.add_argument("--dup-jaccard", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    p = Path(a.tokenizer)
    tok = Tokenizer.from_file(str(p / "tokenizer.json" if p.is_dir() else p))
    if callable(getattr(tok, "no_truncation", None)):
        tok.no_truncation()
    if callable(getattr(tok, "no_padding", None)):
        tok.no_padding()
    fast_tok = tok.compile() if callable(getattr(tok, "compile", None)) else tok
    ntok = lambda s: len(fast_tok.encode(str(s), add_special_tokens=False).ids)  # noqa: E731
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(a.seed)

    jr = items_from("jackrong", load_table(a.jackrong))
    train_ids = set()
    for f in a.train_rows:
        for line in Path(f).read_text().split("\n"):
            if line.strip():
                r = json.loads(line)
                if r.get("source") == "jackrong":
                    train_ids.add(str(r["src_id"]))
    by_id = {x["src_id"]: x for x in jr}
    train_sh = [shingles(by_id[i]["prompt"]) for i in train_ids if i in by_id]
    pool = [x for x in jr if x["src_id"] not in train_ids]
    rng.shuffle(pool)
    e1, e1_sh, near = [], [], set()
    for x in pool:
        if len(e1) >= a.n_e1:
            break
        if ntok(x["prompt"]) > a.max_part_tokens or ntok(x["answer"]) > a.max_part_tokens:
            continue
        sh = shingles(x["prompt"])
        if any(jaccard(sh, t) >= a.dup_jaccard for t in train_sh + e1_sh):
            continue
        e1.append(x)
        e1_sh.append(sh)
    # every Jackrong problem that is a near-duplicate of an E1 problem must stay out of later training sets
    for x in jr:
        sh = shingles(x["prompt"])
        if any(jaccard(sh, t) >= a.dup_jaccard for t in e1_sh):
            near.add(x["src_id"])
    rows = [{"prompt": x["prompt"], "response": x["answer"], "task": "jackrong_heldout", "src_id": x["src_id"]}
            for x in e1]

    if a.humaneval:
        for r in load_table(a.humaneval):
            rows.append({"prompt": "Complete the following Python function.\n\n```python\n" + r["prompt"] + "```",
                         "response": "```python\n" + r["prompt"] + r["canonical_solution"].rstrip() + "\n```",
                         "task": "humaneval_plus", "src_id": r["task_id"]})
    if a.mbpp:
        mb = load_table(a.mbpp)
        rng.shuffle(mb)
        for r in mb[:a.n_mbpp]:
            test = (r.get("test_list") or [""])[0]
            rows.append({"prompt": r["prompt"].strip() + ("\n\nYour code should pass this test:\n" + test if test else ""),
                         "response": "```python\n" + r["code"].strip() + "\n```", "task": "mbpp_plus",
                         "src_id": str(r["task_id"])})
    (out / "nll_sources.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "exclude_src_ids.txt").write_text("".join(i + "\n" for i in sorted(near | {x["src_id"] for x in e1})))

    report = {"e1": len(e1), "e1_near_dup_ids": len(near), "train_jackrong_ids": len(train_ids),
              "by_task": {t: sum(r["task"] == t for r in rows) for t in sorted({r["task"] for r in rows})},
              "tokens": {t: sum(ntok(r["prompt"]) + ntok(r["response"]) for r in rows if r["task"] == t)
                         for t in sorted({r["task"] for r in rows})}}
    if a.lcb:
        jr_sh = [shingles(x["prompt"], 13) for x in jr]
        hits = []
        for q in load_table(a.lcb):
            sh = shingles(q["question_content"], 13)
            best = max((len(sh & t) / max(1, len(sh)) for t in jr_sh), default=0.0)
            if best >= 0.2:
                hits.append({"question_id": q["question_id"], "platform": q["platform"], "overlap": round(best, 3)})
        report["lcb_contamination"] = {"n": len(load_table(a.lcb)), "rule": "13-gram containment >= 0.2 vs any "
                                       "Jackrong prompt", "hits": hits}
    (out / "manifest.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
