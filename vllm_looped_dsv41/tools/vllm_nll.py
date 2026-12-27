#!/usr/bin/env python3
"""Held-out NLL through a vLLM server (prompt_logprobs), scored at loop_eval's positions, and paired arm comparisons.

  score:   vllm_nll.py score --server http://127.0.0.1:8000 --model <served name> --items items.jsonl --arm stock \
               --spec "<what this arm is: weights, export, depth, omega, flags>" --out runs/vllm-nll [--concurrency 16]
  compare: vllm_nll.py compare --out runs/vllm-nll --base stock --arm loopB200 --items items.jsonl

Scored positions (tools/loop_eval.py head_scores / mask_scores): target ids[j] for j in [loss_start, len), predicted
from ids[:j]; kind nll_mask keeps only loss_mask[j]. Only kinds nll and nll_mask are scored (others are counted and
skipped up front). Items are keyed by POSITION in the items file (ids repeat in the pilot val, as in loop_eval).
Results: <out>/<arm>.<items sha12>.jsonl, appended as they finish; a <...>.meta.json sidecar records the arm spec, the
model name and the items sha256, and a resume under a different spec is refused (loop_eval's stale-reuse guard). A
failing item goes to <...>.errors.jsonl and the rest still run; the exit status is 1 if any item failed.
The comparison is loop_eval's: mean NLL per arm, the paired delta, wins/losses with an exact two-sided sign test, and a
paired sign-flip permutation p (10k, seeded). Splits by source come from the item's "task".
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

KINDS = ("nll", "nll_mask")


def read_jsonl(path):
    # split("\n"), not splitlines(): JSONL strings may hold U+2028 (loopedqwen ESTIMATION_POSTMORTEM, trap 5)
    p = Path(path)
    return [json.loads(x) for x in p.read_text().split("\n") if x.strip()] if p.exists() else []


def positions(item):
    ls, n = int(item["loss_start"]), len(item["input_ids"])
    if ls < 1:
        raise ValueError(f"{item['id']}: loss_start {ls} < 1 (position 0 has no prediction)")
    if item["kind"] == "nll":
        pos = list(range(ls, n))
    elif item["kind"] == "nll_mask":
        pos = [j for j in range(ls, n) if item["loss_mask"][j]]
    else:
        raise ValueError(f"{item['id']}: kind {item['kind']!r} is not scored here")
    if not pos:
        raise ValueError(f"{item.get('id')}: zero scored positions (loss_start={ls}, len={n})")
    return pos


def prompt_logprobs(server, model, ids, timeout=3600, retries=4):
    body = json.dumps({"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0,
                       "logprobs": 0}).encode()
    for k in range(retries + 1):
        try:
            req = urllib.request.Request(f"{server}/v1/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            return out["choices"][0]["prompt_logprobs"]
        except urllib.error.HTTPError as e:
            if e.code < 500 or k == retries:  # a 4xx (e.g. longer than max-model-len) will not get better
                raise
            print(f"retry {k + 1}: {e}", file=sys.stderr, flush=True)
            time.sleep(5 * (k + 1))
        except Exception as e:  # noqa: BLE001
            if k == retries:
                raise
            print(f"retry {k + 1}: {e}", file=sys.stderr, flush=True)
            time.sleep(5 * (k + 1))


def target_logprob(entry, tid):
    """vLLM's prompt_logprobs entry: {str(token id): {"logprob": x, ...}, ...}; the actual token is always present."""
    v = entry.get(str(tid))
    if v is None:
        raise ValueError(f"target token {tid} missing from prompt_logprobs entry")
    return float(v["logprob"] if isinstance(v, dict) else v)


def score_item(server, model, item):
    ids = [int(t) for t in item["input_ids"]]
    pos = positions(item)
    t0 = time.time()
    pl = prompt_logprobs(server, model, ids)
    if len(pl) != len(ids):
        raise ValueError(f"{item['id']}: {len(pl)} prompt logprobs for {len(ids)} tokens")
    lp = [target_logprob(pl[j], ids[j]) for j in pos]
    return {"id": item["id"], "task": item.get("task"), "kind": item["kind"], "nll": -sum(lp) / len(lp),
            "n_tokens": len(lp), "wall_s": round(time.time() - t0, 2)}


def items_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arm_paths(out, arm, sha):
    base = Path(out) / f"{arm}.{sha[:12]}"
    return Path(f"{base}.jsonl"), Path(f"{base}.meta.json"), Path(f"{base}.errors.jsonl")


def cmd_score(a):
    items = read_jsonl(a.items)
    sha = items_sha(a.items)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f, fm, fe = arm_paths(out, a.arm, sha)
    meta = {"arm": a.arm, "spec": a.spec, "model": a.model, "items": str(a.items), "items_sha256": sha}
    keys = ("spec", "model", "items_sha256")
    if fm.exists():
        old = json.loads(fm.read_text())
        if {k: old.get(k) for k in keys} != {k: meta[k] for k in keys}:
            sys.exit(f"{fm}: an earlier run of arm {a.arm!r} had another spec/model/items; use a new --arm name")
    else:
        fm.write_text(json.dumps(meta, indent=1) + "\n")
    done = {r["i"] for r in read_jsonl(f)}
    scored = [(i, it) for i, it in enumerate(items) if it["kind"] in KINDS]
    todo = [(i, it) for i, it in scored if i not in done]
    print(f"{a.arm}: {len(done)} done, {len(todo)} to score, {len(items) - len(scored)} of other kinds skipped -> {f}",
          flush=True)
    t0, fails = time.time(), 0
    with cf.ThreadPoolExecutor(a.concurrency) as ex, f.open("a") as fo, fe.open("a") as fer:
        futs = {ex.submit(score_item, a.server, a.model, it): (i, it["id"]) for i, it in todo}
        for k, fu in enumerate(cf.as_completed(futs), 1):
            i, iid = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001  (one bad item must not discard the rest)
                fails += 1
                fer.write(json.dumps({"i": i, "id": iid, "error": repr(e)[:500]}) + "\n")
                fer.flush()
                continue
            fo.write(json.dumps({"i": i, **r}) + "\n")
            fo.flush()
            if k % 25 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} {time.time() - t0:.0f}s failures {fails}", flush=True)
    if fails:
        print(f"{fails} items failed; see {fe}", flush=True)
        sys.exit(1)


def sign_test_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def perm_p(deltas, n=10000, seed=0):
    rng = random.Random(seed)
    obs = abs(sum(deltas))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in deltas)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def load_arm(out, arm, sha):
    f, fm, _ = arm_paths(out, arm, sha)
    if not fm.exists():
        sys.exit(f"no results for arm {arm!r} on these items ({fm})")
    return {r["i"]: r for r in read_jsonl(f)}, json.loads(fm.read_text())


def cmd_compare(a):
    sha = items_sha(a.items)
    (base, mb_), (arm, ma_) = load_arm(a.out, a.base, sha), load_arm(a.out, a.arm, sha)
    ids = sorted(set(base) & set(arm))
    if not ids:
        sys.exit("no common items")
    for i in ids:
        if base[i]["id"] != arm[i]["id"] or base[i]["n_tokens"] != arm[i]["n_tokens"]:
            sys.exit(f"item {i}: base and arm rows disagree on id / scored tokens")
    groups = {"all": ids}
    for i in ids:
        groups.setdefault(f"task={base[i].get('task')}", []).append(i)
    summary = {"base": a.base, "arm": a.arm, "base_spec": mb_["spec"], "arm_spec": ma_["spec"], "items": str(a.items),
               "items_sha256": sha, "missing_in_either": len(set(base) ^ set(arm)), "groups": {}}
    for g, gi in groups.items():
        d = [arm[i]["nll"] - base[i]["nll"] for i in gi]
        w, l = sum(x < 0 for x in d), sum(x > 0 for x in d)
        mb = sum(base[i]["nll"] for i in gi) / len(gi)
        ma = sum(arm[i]["nll"] for i in gi) / len(gi)
        summary["groups"][g] = {"n": len(gi), "nll_base": mb, "nll_arm": ma, "delta": ma - mb,
                                "rel": (ma - mb) / mb if mb else None, "wins": w, "losses": l,
                                "sign_p": sign_test_p(w, l), "perm_p": perm_p(d)}
    print(json.dumps(summary, indent=1))
    (Path(a.out) / f"compare.{a.arm}-vs-{a.base}.{sha[:12]}.json").write_text(json.dumps(summary, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--server", default="http://127.0.0.1:8000")
    s.add_argument("--model", required=True)
    s.add_argument("--items", required=True)
    s.add_argument("--arm", required=True)
    s.add_argument("--spec", required=True, help="what this arm is (weights, export, depth, omega, server flags)")
    s.add_argument("--out", required=True)
    s.add_argument("--concurrency", type=int, default=16)
    c = sub.add_parser("compare")
    c.add_argument("--out", required=True)
    c.add_argument("--base", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--items", required=True)
    a = ap.parse_args(argv)
    {"score": cmd_score, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
