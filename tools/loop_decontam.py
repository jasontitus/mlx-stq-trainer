#!/usr/bin/env python3
"""Decontamination gate for loop SFT training rows: no benchmark task, statement or reference code may be trained on
(the benchmarks are how the loop is evaluated, docs/LOOP_SFT.md section 3).

Benchmark items come from --bench-jsonl files ({"bench", "id", "repo", "text"} per line, e.g. the agentic curator's
bench_texts.jsonl) and the built-in readers --lcb (LiveCodeBench jsonl), --humaneval (HumanEval(+) parquet/jsonl),
--mbpp (MBPP(+) jsonl). A training row is contaminated when
  - at least --threshold of some benchmark item's word 13-grams occur in the row's decoded text (statement and reference
    solution / patch / tests are all in the item text, so a copied problem or a copied solution both hit), or
  - the row's `repo` (agentic rows) is a benchmark repo, or the row text links a benchmark repo (github.com/owner/name).
Contaminated rows are dropped: --out-rows gets the clean rows (and --out-keys the matching keys, so the producer never
spends time on them) and <out-rows stem>.decontam.json the receipt (sha256 of the clean rows, benchmark set digests,
every hit). tools/loop_sft_train.py refuses a rows file without a passing receipt.

  python tools/loop_decontam.py --tokenizer <pack> --rows pilot/rows.jsonl --keys pilot/keys.txt \
      --lcb test6.jsonl --humaneval he.parquet --mbpp mbpp_plus.jsonl --bench-jsonl bench_texts.jsonl \
      --out-rows pilot/rows.clean.jsonl --out-keys pilot/keys.clean.txt
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

N = 13
_WORD_RE = re.compile(r"[a-z0-9_]+")
_REPO_LINK_RE = re.compile(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", re.IGNORECASE)


def words(text):
    return _WORD_RE.findall(str(text).lower())


def shingles(text, n=N):
    w = words(text)
    if len(w) < n:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def load_table(path):
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(p).to_pylist()
    return [json.loads(x) for x in p.read_text().split("\n") if x.strip()]


def repo_key(r):
    r = str(r or "").strip().lower()
    for pfx in ("https://github.com/", "http://github.com/", "github.com/"):
        if r.startswith(pfx):
            r = r[len(pfx):]
            break
    r = r.strip("/.,;:!?)>]}'\"")
    if r.endswith(".git"):
        r = r[:-4]
    return r.strip("/.,;:!?)>]}'\"")


def bench_items(a):
    items = []
    for f in a.bench_jsonl:
        for r in load_table(f):
            items.append({"bench": r["bench"], "id": str(r["id"]), "repo": r.get("repo"), "text": r["text"]})
    for f in a.lcb:
        for r in load_table(f):
            items.append({"bench": "livecodebench", "id": str(r["question_id"]), "repo": None,
                          "text": f"{r.get('question_title', '')}\n{r['question_content']}\n{r.get('starter_code', '')}"})
    for f in a.humaneval:
        for r in load_table(f):
            items.append({"bench": "humaneval", "id": str(r["task_id"]), "repo": None,
                          "text": r["prompt"] + (r.get("canonical_solution") or "")})
    for f in a.mbpp:
        for r in load_table(f):
            items.append({"bench": "mbpp", "id": str(r["task_id"]), "repo": None,
                          "text": f"{r.get('prompt', r.get('text', ''))}\n{r.get('code', '')}\n"
                                  + "\n".join(r.get("test_list") or [])})
    return items


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Index:
    """Inverted n-gram shingle index using interned integer word-ID tuples (zero string-join churn on scan)."""

    def __init__(self, items):
        self.items = items
        self.size = []
        self.by = defaultdict(list)
        self._vocab: dict[str, int] = {}
        for i, it in enumerate(items):
            sh = self._bench_shingles_intern(it["text"])
            self.size.append(len(sh))
            for s in sh:
                self.by[s].append(i)
        self.repos = {repo_key(it["repo"]): it["bench"] for it in items if it.get("repo")}
        self.repo_name_bench = {k.split("/")[-1]: b for k, b in self.repos.items() if k}
        self.repo_names = set(self.repo_name_bench)

    def _bench_shingles_intern(self, text, n=N):
        w = words(text)
        if not w:
            return set()
        vocab = self._vocab
        wids = [vocab.setdefault(tok, len(vocab) + 1) for tok in w]
        if len(wids) < n:
            return {tuple(wids)}
        return {tuple(wids[i:i + n]) for i in range(len(wids) - n + 1)}

    def _query_shingles(self, text, n=N):
        w = words(text)
        nw = len(w)
        if nw == 0:
            return ()
        wids = list(map(self._vocab.get, w))
        if nw < n:
            return (tuple(wids),) if all(wids) else ()
        # Fast skip when fewer than n words even exist in the benchmark vocabulary
        if nw - wids.count(None) < n:
            return ()
        out = set()
        bad_countdown = 0
        for i, wid in enumerate(wids):
            if wid is None:
                bad_countdown = n
            elif bad_countdown > 0:
                bad_countdown -= 1
            if i >= n - 1 and bad_countdown == 0:
                out.add(tuple(wids[i - n + 1:i + 1]))
        return out

    def hits(self, text, repo, threshold):
        out = []
        rk = repo_key(repo)
        rname = rk.split("/")[-1] if rk else ""
        if rk and (rk in self.repos or rname in self.repo_name_bench):
            out.append({"rule": "repo", "repo": rk, "bench": self.repos.get(rk) or self.repo_name_bench.get(rname)})
        s_text = str(text)
        if self.repos and "github.com/" in s_text.lower():
            for m in _REPO_LINK_RE.findall(s_text):
                k = repo_key(m)
                kn = k.split("/")[-1] if k else ""
                if k in self.repos or kn in self.repo_name_bench:
                    out.append({"rule": "repo_link", "repo": k, "bench": self.repos.get(k) or self.repo_name_bench[kn]})
        cnt = defaultdict(int)
        by_get = self.by.get
        for s in self._query_shingles(s_text):
            matches = by_get(s)
            if matches:
                for i in matches:
                    cnt[i] += 1
        for i, c in cnt.items():
            frac = c / max(1, self.size[i])
            if frac >= threshold:
                it = self.items[i]
                out.append({"rule": "ngram", "bench": it["bench"], "id": it["id"], "containment": round(frac, 4)})
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="pack dir (tokenizer.json) or the file")
    ap.add_argument("--rows", required=True, help="rows.jsonl from tools/loop_data_build.py")
    ap.add_argument("--keys", default=None, help="keys.txt to filter alongside (the producer's work list)")
    ap.add_argument("--bench-jsonl", action="append", default=[])
    ap.add_argument("--lcb", action="append", default=[])
    ap.add_argument("--humaneval", action="append", default=[])
    ap.add_argument("--mbpp", action="append", default=[])
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--out-rows", required=True)
    ap.add_argument("--out-keys", default=None)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer
    p = Path(a.tokenizer)
    tok = Tokenizer.from_file(str(p / "tokenizer.json" if p.is_dir() else p))
    fast_tok = tok.compile() if callable(getattr(tok, "compile", None)) else tok
    items = bench_items(a)
    if not items:
        raise SystemExit("no benchmark items given: nothing to check against")
    idx = Index(items)
    rows = [json.loads(x) for x in Path(a.rows).read_text().split("\n") if x.strip()]
    keep, dropped = [], []
    # Single-thread decode avoids PyO3+Rayon Vec<Vec<u32>> marshaling overhead (~13x faster than decode_batch)
    decode_fn = fast_tok.decode
    for r in rows:
        text = decode_fn(r["input_ids"], skip_special_tokens=False)
        h = idx.hits(text, r.get("repo"), a.threshold)
        if h:
            dropped.append({"id": r.get("id"), "key": r.get("key"), "source": r.get("source"), "hits": h[:5]})
        else:
            keep.append(r)
    out = Path(a.out_rows)
    if out.exists():
        raise SystemExit(f"{out} exists (never overwrite a rows file)")
    out.write_text("".join(json.dumps(r) + "\n" for r in keep))
    if a.keys and a.out_keys:
        kept = {str(r["key"]) for r in keep}
        Path(a.out_keys).write_text("".join(k + "\n" for k in Path(a.keys).read_text().split() if k in kept))
    benches = defaultdict(list)
    for it in items:
        benches[it["bench"]].append(it["id"])
    receipt = {"rows": str(out), "rows_sha256": sha256_file(out), "source_rows": a.rows,
               "source_rows_sha256": sha256_file(a.rows), "n_in": len(rows), "n_kept": len(keep),
               "n_dropped": len(dropped), "threshold": a.threshold, "ngram": N,
               "bench": {b: {"n": len(ids), "ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()}
                         for b, ids in sorted(benches.items())},
               "bench_repos": sorted(idx.repos), "dropped": dropped, "pass": True}
    out.with_suffix(".decontam.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt[k] for k in ("n_in", "n_kept", "n_dropped", "bench")}, indent=1))
    for d in dropped[:20]:
        print("dropped", json.dumps(d))


def check_receipt(rows_path):
    """None if rows_path has a passing decontamination receipt for exactly these bytes, else the reason."""
    p = Path(rows_path)
    rec = p.with_suffix(".decontam.json")
    if not rec.exists():
        return f"no decontamination receipt {rec} (run tools/loop_decontam.py)"
    r = json.loads(rec.read_text())
    if not r.get("pass"):
        return f"{rec}: not passing"
    if r.get("rows_sha256") != sha256_file(p):
        return f"{rec}: receipt is for other bytes than {p}"
    return None


if __name__ == "__main__":
    main()
