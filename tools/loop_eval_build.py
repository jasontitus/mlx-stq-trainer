#!/usr/bin/env python3
"""Build the teacher-forced reasoning-read set for B20 + loop (docs/LOOP_B20.md section 5): thinking-OFF chat rows
whose boundary-20 entries the existing producer chain caches (rows.npz -> sidecars -> cpu_spec_produce_swap.py), then
tools/loop_eval.py scores every arm on them without generating.

Item kinds (all in DeepSeek-V4.1 chat mode, the release encoding sushi pins in src/fixtures/dsv41_chat_template.jinja:
  <bos><|User|>{prompt}<|Assistant|></think>{answer}<eos>):
  choice  MMLU-style: the answer letter's log-prob against A/B/C/D at the first assistant position (one token each).
  greedy  GSM8K direct answer: prompt + gold number + EOS; 'exact' = every gold token (and the EOS) is the argmax given
          the gold prefix, i.e. greedy decoding emits exactly the gold answer and stops (a conservative stand-in for
          greedy exact match: another tokenization of the same string is counted wrong).
  nll     held-out responses (jsonl {"prompt", "response"}): mean per-token NLL of the response.
  nll_mask  held-out agent trajectories (--agent, the normalized schema of tools/loop_data_build.py's `agent` kind,
          split == "heldout" rows only): the whole conversation rendered as sushi renders it (exl3_mlx.dsv41_turns,
          tools block, DSML calls, tool results, thinking per row), cut only at an assistant-turn end to fit
          --max-tokens; loss_mask marks the assistant tokens and `segments` labels every token, so tools/loop_eval.py
          reports NLL per group: reasoning (think blocks + </think>), toolcall (DSML call blocks), content, all.
          Items carry task_id and prompt_text (the first user message) for loop_data_build.py --exclude.

  python tools/loop_eval_build.py --tokenizer <pack dir or tokenizer.json> --mmlu mmlu_redux.parquet \
      --gsm8k gsm8k_test.parquet [--nll traces.jsonl] [--agent trajectories.jsonl --n-agent 100] \
      --n-mmlu 300 --n-gsm8k 300 --out evalset/
Outputs: items.jsonl (one item per line), rows.npz (row_<key> = int64 input_ids[:-1], the producer's input),
keys.txt, manifest.json (counts, sha256 of items/rows/tokenizer, prompts).
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from exl3_mlx import dsv41_turns as DT  # noqa: E402

BOS, USER, ASSISTANT, THINK_END, EOS = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>", \
    "<｜end▁of▁sentence｜>"
LETTERS = "ABCD"
MMLU_PROMPT = "{question}\n\n{options}\n\nAnswer with only the letter (A, B, C or D) of the correct option."
GSM8K_PROMPT = "{question}\n\nRespond with only the final numeric answer, with no words or working."


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_table(path):
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(p).to_pylist()
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


class Enc:
    def __init__(self, path):
        from tokenizers import Tokenizer
        p = Path(path)
        self.path = p / "tokenizer.json" if p.is_dir() else p
        self.tok = Tokenizer.from_file(str(self.path))
        if callable(getattr(self.tok, "no_truncation", None)):
            self.tok.no_truncation()
        if callable(getattr(self.tok, "no_padding", None)):
            self.tok.no_padding()
        self._fast = self.tok.compile() if callable(getattr(self.tok, "compile", None)) else self.tok
        self.eos = self.single(EOS)
        self.think_end = self.single(THINK_END)
        self._bos = self.single(BOS)
        self._user = self.single(USER)
        self._assistant = self.single(ASSISTANT)
        self._tenc = DT.TurnEncoder(self)

    def ids(self, text):
        return self._fast.encode(text, add_special_tokens=False).ids

    def text_ids(self, text, origin="input"):
        return self._tenc.encode_text(text, origin)

    def decode(self, ids, *, skip_special_tokens=False):
        runner = self._fast if hasattr(self._fast, "decode") else self.tok
        return runner.decode(ids, skip_special_tokens=skip_special_tokens)

    def single(self, text):
        ids = self.ids(text)
        if len(ids) != 1:
            raise SystemExit(f"{text!r} is not one token: {ids}")
        return ids[0]

    def prompt(self, content):
        """Chat-mode prompt through the opened assistant turn (the answer follows </think>)."""
        ids = [self._bos, self._user, *self.text_ids(content, "input"), self._assistant, self.think_end]
        if ids[-1] != self.think_end:
            raise SystemExit("chat prompt does not end in </think>")
        return ids


def mmlu_items(rows, enc, n, rng, ok_only):
    cands = [enc.single(c) for c in LETTERS]
    pool = []
    for r in rows:
        if ok_only and r.get("error_type", "ok") != "ok":
            continue
        ch = list(r["choices"])
        ans = r["answer"]
        gold = LETTERS.index(ans) if isinstance(ans, str) else int(ans)
        if len(ch) != 4 or not 0 <= gold < 4:
            continue
        opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(ch))
        p = enc.prompt(MMLU_PROMPT.format(question=str(r["question"]).strip(), options=opts))
        pool.append({"kind": "choice", "task": "mmlu", "subject": r.get("subject"), "input_ids": p + [cands[gold]],
                     "loss_start": len(p), "candidates": cands, "gold": gold})
    rng.shuffle(pool)
    return pool[:n]


def gsm8k_answer(text):
    m = re.search(r"####\s*([-+]?[\d,]*\.?\d+)", str(text))
    return None if m is None else m.group(1).replace(",", "")


def gsm8k_items(rows, enc, n, rng):
    pool = []
    for r in rows:
        gold = gsm8k_answer(r["answer"])
        if gold is None:
            continue
        p = enc.prompt(GSM8K_PROMPT.format(question=str(r["question"]).strip()))
        a = enc.text_ids(gold, "assistant")
        pool.append({"kind": "greedy", "task": "gsm8k_direct", "gold_text": gold, "input_ids": p + a + [enc.eos],
                     "loss_start": len(p), "answer_tokens": len(a)})
    rng.shuffle(pool)
    return pool[:n]


def nll_items(rows, enc, n, rng):
    pool = []
    for r in rows:
        p = enc.prompt(str(r["prompt"]))
        a = enc.text_ids(str(r["response"]), "assistant")
        if not a:
            continue
        pool.append({"kind": "nll", "task": r.get("task", "nll"), "input_ids": p + a + [enc.eos], "loss_start": len(p)})
    rng.shuffle(pool)
    return pool[:n]


def think_prefix_items(rows, enc, n, rng, prefix_tokens, skip):
    """E3 'stop' items: a thinking-mode prompt (effort max: the source reasoning is long) + the first prefix_tokens of a
    held-out reasoning trace that keeps going well past the cut. Scored from prompt + skip on: log P(</think>) at every
    position (the model should not want to stop there; a loop arm that raises it is learning to stop early) and the
    reasoning NLL."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from exl3_mlx.dsv41_chat import EFFORT, SYSTEM, THINK_START, effort_line
    head = enc.ids(BOS + SYSTEM + effort_line(EFFORT["max"]) + USER)
    tail = enc.ids(ASSISTANT + THINK_START)
    pool = []
    for r in rows:
        r_ids = enc.text_ids(str(r["reasoning"]), "assistant")
        if len(r_ids) < prefix_tokens + 1024:  # the trace must continue well beyond the cut
            continue
        p = head + enc.text_ids(str(r["prompt"]), "input") + tail
        pool.append({"kind": "stop", "task": r.get("task", "think_stop"), "input_ids": p + r_ids[:prefix_tokens],
                     "loss_start": len(p) + skip, "stop_id": enc.think_end, "src_id": r.get("src_id"),
                     "full_reasoning_tokens": len(r_ids)})
    rng.shuffle(pool)
    return pool[:n]


def agent_items(rows, tenc, n, rng, split, max_tokens):
    """Held-out trajectories -> nll_mask items ({reason: count} of the refused ones)."""
    rows = [r for r in rows if r.get("split") == split]
    rng.shuffle(rows)
    pool, dropped = [], {}
    for r in rows:
        if len(pool) >= n:
            break
        try:
            row = DT.conversation_row(tenc, r.get("messages"), r.get("tools"), effort=r.get("effort"),
                                      max_tokens=max_tokens)
        except DT.Reject as e:
            dropped[e.reason] = dropped.get(e.reason, 0) + 1
            continue
        first = next((m.get("content") for m in r["messages"] if m.get("role") == "user"), None)
        pool.append({"kind": "nll_mask", "task": f"agent:{r.get('source') or 'agent'}", "src_id": r.get("id"),
                     "task_id": r.get("task_id"), "repo": r.get("repo"), "prompt_text": first,
                     **{k: row[k] for k in ("input_ids", "loss_start", "loss_mask", "segments", "think_spans", "mode",
                                            "effort", "turns_total", "turns_kept", "turns_supervised", "truncated",
                                            "sup_tokens")}})
    return pool, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="pack dir (tokenizer.json) or the file")
    ap.add_argument("--mmlu", default=None, help="parquet/jsonl: question, choices[4], answer (index or letter)")
    ap.add_argument("--mmlu-ok-only", action="store_true", help="MMLU-redux: keep error_type == 'ok' rows only")
    ap.add_argument("--gsm8k", default=None, help="parquet/jsonl: question, answer ('... #### N')")
    ap.add_argument("--nll", default=None, help="jsonl: prompt, response[, task]")
    ap.add_argument("--think-prefix", default=None, help="jsonl: prompt, reasoning[, task, src_id] (E3 stop items)")
    ap.add_argument("--n-think-prefix", type=int, default=40)
    ap.add_argument("--prefix-tokens", type=int, default=3072)
    ap.add_argument("--stop-skip", type=int, default=256, help="E3: unscored reasoning tokens before the stop read")
    ap.add_argument("--n-mmlu", type=int, default=300)
    ap.add_argument("--n-gsm8k", type=int, default=300)
    ap.add_argument("--n-nll", type=int, default=100)
    ap.add_argument("--agent", action="append", default=[],
                    help="agent trajectory jsonl (normalized schema); its --agent-split rows become nll_mask items")
    ap.add_argument("--n-agent", type=int, default=100, help="items per --agent file")
    ap.add_argument("--agent-split", default="heldout")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    enc = Enc(a.tokenizer)
    items = []
    if a.mmlu:
        items += mmlu_items(load_table(a.mmlu), enc, a.n_mmlu, random.Random(a.seed), a.mmlu_ok_only)
    if a.gsm8k:
        items += gsm8k_items(load_table(a.gsm8k), enc, a.n_gsm8k, random.Random(a.seed + 1))
    if a.nll:
        items += nll_items(load_table(a.nll), enc, a.n_nll, random.Random(a.seed + 2))
    if a.think_prefix:
        items += think_prefix_items(load_table(a.think_prefix), enc, a.n_think_prefix, random.Random(a.seed + 3),
                                    a.prefix_tokens, a.stop_skip)
    agent_dropped = {}
    if a.agent:
        tenc = DT.TurnEncoder(enc)
        for k, f in enumerate(a.agent):
            got, dropped = agent_items(load_table(f), tenc, a.n_agent, random.Random(a.seed + 10 + k), a.agent_split,
                                       a.max_tokens)
            items += got
            agent_dropped[f] = dropped
    items = [it for it in items if len(it["input_ids"]) - 1 <= a.max_tokens]
    if not items:
        raise SystemExit("no items (give --mmlu / --gsm8k / --nll / --think-prefix / --agent)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    seen, rows = {}, {}
    for i, it in enumerate(items):
        it["id"] = f"ev{i:05d}"
        prefix = np.asarray(it["input_ids"][:-1], dtype=np.int64)
        hx = prefix.astype("<i8").tobytes().hex()
        if hx in seen:  # two items with one prefix share an entry (the producer refuses duplicate keys)
            it["key"] = seen[hx]
            continue
        seen[hx] = it["key"] = it["id"]
        rows[f"row_{it['id']}"] = prefix
    with (out / "items.jsonl").open("w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    np.savez(out / "rows.npz", **rows)
    (out / "keys.txt").write_text("\n".join(k[4:] for k in rows) + "\n")
    lens = [len(it["input_ids"]) - 1 for it in items]
    man = {"items": len(items), "entries": len(rows), "by_task": {}, "tokens": {"median": int(np.median(lens)),
                                                                                "max": int(max(lens)),
                                                                                "total": int(sum(lens))},
           "items_sha256": sha256_file(out / "items.jsonl"), "rows_sha256": sha256_file(out / "rows.npz"),
           "tokenizer_sha256": sha256_file(enc.path), "seed": a.seed,
           "mode": "chat (thinking off); nll_mask items: each trajectory's own mode (see agent.modes)",
           "prompts": {"mmlu": MMLU_PROMPT, "gsm8k_direct": GSM8K_PROMPT},
           "sources": {k: (None if v is None else {"path": v, "sha256": sha256_file(v)})
                       for k, v in (("mmlu", a.mmlu), ("gsm8k", a.gsm8k), ("nll", a.nll))}}
    if a.agent:
        ag = [it for it in items if it["kind"] == "nll_mask"]
        man["agent"] = {"files": [{"path": f, "sha256": sha256_file(f)} for f in a.agent], "split": a.agent_split,
                        "items": len(ag), "dropped": agent_dropped,
                        "modes": {m: sum(it["mode"] == m for it in ag) for m in ("think", "direct")},
                        "truncated": sum(bool(it["truncated"]) for it in ag),
                        "turns_total": sum(it["turns_total"] for it in ag),
                        "turns_kept": sum(it["turns_kept"] for it in ag),
                        "supervised_tokens": sum(it["sup_tokens"] for it in ag),
                        "tokens": sum(len(it["input_ids"]) - 1 for it in ag)}
    for it in items:
        man["by_task"][it["task"]] = man["by_task"].get(it["task"], 0) + 1
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("items", "entries", "by_task", "tokens")}))


if __name__ == "__main__":
    main()
