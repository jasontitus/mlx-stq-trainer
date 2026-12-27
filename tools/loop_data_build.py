#!/usr/bin/env python3
"""Build the looped-DeepSeek SFT set (docs/LOOP_SFT.md): trace sources -> DeepSeek-V4.1 chat rows (exl3_mlx.dsv41_chat)
-> rows.jsonl for tools/loop_sft_train.py and rows.npz for the boundary-20 producer chain (sidecars -> entries).

Sources (repeat --source KIND:PATH[:N]); every item is {prompt, answer[, reasoning]} or a conversation:
  jackrong  Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill (input / output with <think>...</think>):
            the final solution is the answer; the reasoning is kept only when the whole row fits --max-tokens
  luvette   luvette/DeepSeek-V4.1-Flash-SFT (prompt / response [/ reasoning], verified flag honoured)
  traces    generic jsonl/parquet: {prompt, answer|response[, reasoning|reasoning_content][, effort]} or
            {messages: [...][, tools]}; a recorded effort is the header of the row; a messages row renders IN FULL (every turn, exl3_mlx.dsv41_turns), thinking per --think-frac
  ret       retention rows (KL-only in the trainer): same fields; the reasoning is dropped (messages: chat mode)
  agent     multi-turn tool-use trajectories in the normalized schema (one JSON object per line):
              {id, source, repo, task_id, effort, split: train|heldout, tools: [OpenAI function tools],
               messages: [{role: system|user|assistant|tool, content, reasoning_content, tool_calls, tool_call_id}]}
            only split == "train" rows are read (heldout rows are the eval set: tools/loop_eval_build.py --agent).
            Rendered exactly as sushi renders the request (dsv41_turns: tools block, DSML calls, tool results in
            call order, reasoning kept on every turn when tools are present); every assistant turn in its generation
            form is supervised (loss_mask), the rest is context. Thinking mode when any turn carries reasoning or
            `effort` is set; effort = the row's, else by the longest kept reasoning in TOKENS.
            Over --max-tokens a row is cut only at the end of an assistant turn (the earliest turns that fit, at
            least one supervised turn), never mid-turn.
Looped-Qwen lessons applied here:
  - drop over-long rows instead of truncating mid-answer (v3 --drop-truncated);
  - effort tag by reasoning TOKEN length (v3 Fix 2) for rows whose source records no effort, and --think-frac decides how many items keep their reasoning;
  - --verified-ids keeps only items whose id a test runner passed (v3: verify every coding item);
  - --exclude removes items whose normalized prompt matches an eval item (no benchmark contamination).

  python tools/loop_data_build.py --tokenizer <pack dir> --out loopdata \
      --source jackrong:jackrong.parquet:3000 --source luvette:luvette.parquet --source ret:retention.jsonl:400 \
      --max-tokens 2048 --think-frac 0.3 --exclude evalset/items.jsonl --seed 7
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import THINK_END, Encoder  # noqa: E402

KINDS = ("jackrong", "luvette", "traces", "ret", "agent")


def load_table(path):
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(p).to_pylist()
    return [json.loads(x) for x in p.read_text().split("\n") if x.strip()]  # split on LF only (v3: U+2028 in data)


def split_think(text):
    """'<think>r</think>a' or 'r</think>a' -> (r_or_None, a); truncated '<think>...' without </think> -> (None, '');
    no </think> -> (None, text)."""
    text = str(text or "")
    if THINK_END not in text:
        if "<think>" in text:
            return None, ""
        return None, text.strip()
    r, a = text.split(THINK_END, 1)
    r = r.replace("<think>", "", 1).strip()
    a = a.strip()
    if "<think>" in r or THINK_END in r or "<think>" in a or THINK_END in a:
        return None, ""
    return (r or None), a


def _clean_reasoning(val):
    if not val:
        return None, True
    s = str(val).strip()
    if s.startswith("<think>") and s.endswith(THINK_END):
        s = s[len("<think>") : -len(THINK_END)].strip()
    if "<think>" in s or THINK_END in s:
        return None, False
    return (s or None), True


def first_user(messages):
    return next((m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user"), None)


def all_user_texts(messages):
    return [str(m.get("content")) for m in messages if isinstance(m, dict) and m.get("role") == "user" and m.get("content")]


def conversation_item(r, i, **extra):
    msgs = r["messages"]
    return {"src_id": str(r.get("id", i)), "prompt": first_user(msgs), "user_prompts": all_user_texts(msgs),
            "messages": msgs, "tools": r.get("tools"),
            "effort": r.get("effort"), "has_reasoning": any(isinstance(m, dict) and m.get("role") == "assistant" and
                                                            (m.get("reasoning_content") or m.get("reasoning"))
                                                            for m in msgs), **extra}


def items_from(kind, rows, stats=None):
    """Source rows -> items: {src_id, prompt, answer, reasoning} or conversation items {src_id, prompt, messages,
    tools, effort, ...}. A messages row is never cut down to its last exchange (it renders in full or is refused)."""
    out = []
    for i, r in enumerate(rows):
        if kind == "jackrong":
            reasoning, answer = split_think(r.get("output"))
            out.append({"src_id": str(r.get("id", i)), "prompt": r.get("input"), "answer": answer,
                        "reasoning": reasoning})
        elif kind == "luvette":
            if r.get("verified") is False:
                continue
            ans = str(r.get("response") or "")
            if "<think>" in ans or THINK_END in ans:
                continue
            reas, ok = _clean_reasoning(r.get("reasoning"))
            if not ok:
                continue
            out.append({"src_id": str(r.get("id", i)), "prompt": r.get("prompt"), "answer": ans,
                        "reasoning": reas})
        elif kind == "agent":
            if r.get("split") != "train":  # heldout rows are the eval set; anything else is not training data
                if stats is not None:
                    stats["skipped_not_train"] = stats.get("skipped_not_train", 0) + 1
                continue
            if not isinstance(r.get("messages"), list):
                raise SystemExit(f"agent row {r.get('id', i)}: no messages list")
            out.append(conversation_item(r, i, task_id=r.get("task_id"), repo=r.get("repo"),
                                         origin=r.get("source")))
        elif isinstance(r.get("messages"), list):
            out.append(conversation_item(r, i))
        else:
            prompt = r.get("prompt")
            answer = r.get("answer", r.get("response"))
            reasoning = r.get("reasoning", r.get("reasoning_content"))
            if reasoning is not None:
                reasoning, ok = _clean_reasoning(reasoning)
                if not ok:
                    continue
            if reasoning is None and answer is not None and (THINK_END in str(answer) or "<think>" in str(answer)):
                reasoning, answer = split_think(answer)
            if answer is not None and ("<think>" in str(answer) or THINK_END in str(answer)):
                continue
            out.append({"src_id": str(r.get("id", i)), "prompt": prompt, "answer": answer,
                        "reasoning": None if kind == "ret" else (reasoning or None), "effort": r.get("effort")})
    return [x for x in out if "messages" in x or (x["prompt"] and x["answer"])]


def conversation_rows(tenc, it, kind, a, rng, stats):
    """A conversation item -> a row dict, or None (the reason is counted in stats['dropped_conversation'])."""
    if kind == "ret":
        thinking = False  # retention: chat mode, as the single-turn ret rows drop their reasoning
    elif kind == "agent":
        thinking = None  # the trajectory's own mode (reasoning present or effort set)
    else:
        thinking = it["has_reasoning"] and rng.random() < a.think_frac
    tries = [thinking] + ([False] if thinking else [])  # too long with its reasoning: the direct form
    why = None
    for th in tries:
        try:
            row = DT.conversation_row(tenc, it["messages"], it.get("tools"), thinking=th,
                                      effort=it.get("effort") if th is not False else None, max_tokens=a.max_tokens)
        except DT.Reject as e:
            why = e.reason
            if why != "too_long":
                break
            continue
        if row["sup_tokens"] < a.min_answer_tokens:
            why = "few_supervised_tokens"
            break
        return row
    d = stats["dropped_conversation"]
    d[why] = d.get(why, 0) + 1
    return None


def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


_EFFORT_HDR_RE = re.compile(r"^reasoning effort:\s*\d+\s*\([^)]*\)\s*", re.IGNORECASE)


def _excluded_prompt_norm(enc, it: dict) -> str:
    if it.get("prompt_text"):
        return norm(it["prompt_text"])
    ids = it["input_ids"]
    ls = it.get("loss_start")
    prefix_ids = ids[: int(ls)] if isinstance(ls, int) and 0 < ls <= len(ids) else ids
    txt = enc.decode(prefix_ids, skip_special_tokens=True)
    txt = _EFFORT_HDR_RE.sub("", txt.lstrip())
    return norm(txt)


def _is_prompt_banned(nprompt: str, banned: set[str], banned_long: list[str]) -> bool:
    if not nprompt:
        return False
    if nprompt in banned:
        return True
    return any((len(nprompt) > 40 and nprompt in b) or b in nprompt for b in banned_long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--source", action="append", required=True, help="KIND:PATH[:N], KIND in " + ",".join(KINDS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="entry tokens per row (len(input_ids) - 1; entries cost ~40 KiB/tok): longer single-turn rows "
                         "are dropped, conversations are cut at the end of an assistant turn")
    ap.add_argument("--min-answer-tokens", type=int, default=2)
    ap.add_argument("--think-frac", type=float, default=0.3,
                    help="share of supervised items that keep their reasoning (when it fits); the rest are direct")
    ap.add_argument("--verified-ids", default=None, help="file of src_ids (one per line) a test runner passed")
    ap.add_argument("--exclude", action="append", default=[], help="eval items.jsonl whose prompts are excluded")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    enc = Encoder(a.tokenizer)
    tenc = DT.TurnEncoder(enc)
    rng = random.Random(a.seed)
    verified = None if a.verified_ids is None else {x.strip() for x in Path(a.verified_ids).read_text().split("\n")
                                                    if x.strip()}
    banned, banned_tasks = set(), set()
    for f in a.exclude:
        for line in Path(f).read_text().split("\n"):
            if line.strip():
                it = json.loads(line)
                bp = _excluded_prompt_norm(enc, it)
                if bp:
                    banned.add(bp)
                if it.get("task_id"):
                    banned_tasks.add(str(it["task_id"]))
    banned_long = [b for b in banned if len(b) > 40]
    rows, stats = [], {"by_source": {}, "dropped_long": 0, "dropped_unverified": 0, "dropped_excluded": 0,
                       "dropped_conversation": {}, "skipped_not_train": 0}
    for spec in a.source:
        kind, _, rest = spec.partition(":")
        path, _, n = rest.rpartition(":") if rest.count(":") and rest.rsplit(":", 1)[1].isdigit() else (rest, "", "")
        if kind not in KINDS:
            raise SystemExit(f"--source {spec}: kind must be one of {KINDS}")
        items = items_from(kind, load_table(path), stats)
        rng.shuffle(items)
        kept = 0
        for it in items:
            if n and kept >= int(n):
                break
            if verified is not None and kind in ("jackrong", "traces") and it["src_id"] not in verified:
                stats["dropped_unverified"] += 1
                continue
            cand_prompts = [norm(u) for u in (it.get("user_prompts") or ([it["prompt"]] if it.get("prompt") else []))] if banned else []
            if (it.get("task_id") is not None and str(it["task_id"]) in banned_tasks) or any(
                _is_prompt_banned(nprompt, banned, banned_long) for nprompt in cand_prompts
            ):
                stats["dropped_excluded"] += 1
                continue
            if "messages" in it:
                row = conversation_rows(tenc, it, kind, a, rng, stats)
                if row is None:
                    continue
                stats.setdefault("_conv", []).append({k: row[k] for k in (
                    "turns_total", "turns_kept", "turns_supervised", "truncated", "sup_tokens", "tokens_full")} |
                    {"tokens": len(row["input_ids"]) - 1})
                row.pop("tokens_full")
                rows.append({"kind": "ret" if kind == "ret" else "sup", "source": kind, "src_id": it["src_id"],
                             **{k: it[k] for k in ("task_id", "repo", "origin") if it.get(k) is not None}, **row})
                kept += 1
                continue
            think = kind != "ret" and it["reasoning"] is not None and rng.random() < a.think_frac
            ids, ls, info = enc.row(it["prompt"], it["answer"], reasoning=it["reasoning"] if think else None,
                                    effort=it.get("effort") if think else None)
            if think and len(ids) - 1 > a.max_tokens:  # too long with its reasoning: fall back to the direct answer
                ids, ls, info = enc.row(it["prompt"], it["answer"])
            if len(ids) - 1 > a.max_tokens:
                stats["dropped_long"] += 1
                continue
            if len(ids) - ls < a.min_answer_tokens:  # supervised targets = ids[ls:] (answer + EOS)
                continue
            rows.append({"kind": "ret" if kind == "ret" else "sup", "source": kind, "src_id": it["src_id"],
                         "input_ids": ids, "loss_start": ls, **info})
            kept += 1
        stats["by_source"][f"{kind}:{Path(path).name}"] = kept
    rng.shuffle(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    npz, seen = {}, {}
    for i, r in enumerate(rows):
        r["id"] = f"lp{i:06d}"
        hx = np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()
        r["key"] = seen.setdefault(hx, r["id"])
        if r["key"] == r["id"]:
            npz[f"row_{r['id']}"] = np.asarray(r["input_ids"][:-1], np.int64)
    with (out / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.savez(out / "rows.npz", **npz)
    (out / "keys.txt").write_text("\n".join(k[4:] for k in npz) + "\n")
    lens = np.array([len(r["input_ids"]) - 1 for r in rows])
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    sup_tok = sum(sum(r["loss_mask"]) if "loss_mask" in r else len(r["input_ids"]) - r["loss_start"]
                  for r in rows if r["kind"] == "sup")
    conv = stats.pop("_conv", [])
    stats["conversation"] = {
        "rows": len(conv), "turns_total": sum(r["turns_total"] for r in conv),
        "turns_kept": sum(r["turns_kept"] for r in conv),
        "turns_dropped": sum(r["turns_total"] - r["turns_kept"] for r in conv),
        "turns_supervised": sum(r["turns_supervised"] for r in conv),
        "truncated_rows": sum(bool(r["truncated"]) for r in conv),
        "supervised_tokens": sum(r["sup_tokens"] for r in conv),
        "tokens": sum(r["tokens"] for r in conv), "tokens_before_truncation": sum(r["tokens_full"] - 1 for r in conv)}
    if conv:
        stats["conversation"]["supervised_frac"] = round(stats["conversation"]["supervised_tokens"] /
                                                         max(1, stats["conversation"]["tokens"]), 4)
    man = dict(stats, rows=len(rows), entries=len(npz), sup=sum(r["kind"] == "sup" for r in rows),
               ret=sum(r["kind"] == "ret" for r in rows), think=sum(r["mode"] == "think" for r in rows),
               tokens={"median": int(np.median(lens)), "p90": int(np.percentile(lens, 90)), "max": int(lens.max()),
                       "total": int(lens.sum())} if len(lens) else {},
               supervised_tokens=int(sup_tok), supervised_frac=round(sup_tok / max(1, int(lens.sum())), 4),
               entry_bytes_per_token=DT.ENTRY_BYTES_PER_TOKEN,
               est_entry_gb=round(float(lens.sum()) * DT.ENTRY_BYTES_PER_TOKEN / 1e9, 1),
               rows_sha256=sha(out / "rows.jsonl"), tokenizer_sha256=sha(enc.path), args=vars(a))
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("rows", "sup", "ret", "think", "tokens", "supervised_frac", "est_entry_gb",
                                          "by_source", "dropped_long", "dropped_excluded", "dropped_conversation",
                                          "conversation")}))


if __name__ == "__main__":
    main()
