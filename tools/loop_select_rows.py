#!/usr/bin/env python3
"""Select a further round of loop SFT source rows (docs/LOOP_SFT.md section 3), disjoint from earlier rounds and from
the held-out evals, for tools/loop_data_build.py. CPU only (tokenizer + dsv41_turns render, no model).

  agent     multi-turn trajectories from the agentic curator's normalized pools (<src>.pool.jsonl rows +
            <src>.meta.jsonl decontamination signals, written by agentic_build.py). A row is eligible when it passes
            the curator's rules (select_sets.py first_fail: struct, eval repos / bare names / SWE-bench orgs, eval ids,
            instruction and whole-row 13-grams, eval-repo touches, per-source cap; Terminus rows must claim
            task_complete and come from the source's own train split), shares no repo (owner/name or bare name) and
            no task group with the held-out eval, and is not an earlier round's row or task. Candidates are taken in a
            seeded uniform-random order per source (never by length or outcome) until the source's token budget is
            met, with at most --group-cap rows per repo / task group (earlier rounds' rows count) and one row per task.
            Each taken row is rendered exactly as loop_data_build renders it (dsv41_turns, cut only at the end of an
            assistant turn at --max-tokens), so the budget is in entry tokens and every selected row builds, and is
            re-checked against bench_texts with a fresh 13-gram scan under two tokenizations ([a-z0-9]+ words and
            whitespace tokens, any shared 13-gram drops it) on its raw text AND on the decoded render (plus its
            JSON-unescaped form): in the raw text multi-line tool-call arguments are JSON strings whose line breaks
            are backslash-n, which hides code the agent writes from word 13-grams. Then the loop_decontam gate.
  jackrong  Jackrong think-mode rows: the item's think render must fit --max-tokens (no direct fallbacks), its src_id
            is not an eval item's or an excluded id (E1 + near-dups), its prompt is not a word 8-gram near-duplicate
            (Jaccard >= --dup-jaccard, the rule of tools/loop_code_evalsrc.py) of an eval prompt, an earlier round's
            prompt or a prompt already selected, and the text passes the tools/loop_decontam.py gate. Seeded uniform
            order until --budget entry tokens.
  verify    independent checks of built rows files against all of the above (writes a JSON report; exit 1 on a
            violation).

  python tools/loop_select_rows.py agent --tokenizer tok.json --pools pools --bench-jsonl bench_texts.jsonl \
      --bench-index bench_index.json --heldout norm/heldout.jsonl --heldout evalset-agent/items.jsonl \
      --prior-rows agent-train/rows.clean.jsonl --budget scale-swe=1150000 --budget nemotron=400000 \
      --exclude evalset/items.jsonl --seed 20261128 --out r3/select/agent.src.jsonl
  python tools/loop_select_rows.py jackrong --tokenizer tok.json --jackrong jackrong-think/train.jsonl \
      --prompt-pool jackrong/train.jsonl --exclude-ids evalsrc-code/exclude_src_ids.txt \
      --eval-sources evalsrc-code/nll_sources.jsonl --prior-rows think16k/rows.clean.jsonl --budget 1300000 \
      --lcb test6.jsonl --bench-jsonl bench_texts.jsonl --out r3/select/think.src.jsonl
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools"))
from loop_code_evalsrc import jaccard, shingles  # noqa: E402
from loop_data_build import items_from, load_table, norm  # noqa: E402

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402

# the curator's per-source n_tokens_est caps (select_sets.py CAP) and its SWE-bench orgs (EVAL_ORGS)
CURATOR_CAPS = {"scale-swe": 24576, "pupno": 32768, "nemotron": 12288, "lautiss": 24576, "denovoswe": 24576}
SWE_ORG_BENCHES = ("swebench_verified", "swebench_lite", "swebench_verified_mini", "swebench_pro_public")
SOURCES = ("scale-swe", "pupno", "denovoswe", "nemotron", "lautiss")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def first_fail(m, src, eval_orgs, cap):
    """The curator's rule order (select_sets.py first_fail): the first rule a meta row fails, or None."""
    if m.get("struct_error"):
        return "struct"
    if m.get("repo_eval_flag") == "full":
        return "repo_eval_full"
    if m.get("repo_eval_flag") == "name":
        return "repo_eval_name"
    if m.get("repo") and m["repo"].split("/")[0] in eval_orgs:
        return "repo_eval_org"
    if m.get("id_eval_flag"):
        return "id_eval"
    if (m.get("instr_13g_raw") or 0) >= 1:
        return "instr_13g"
    if src == "lautiss" and m.get("language") != "en":
        return "source_excl"
    if src == "nemotron" and m.get("subset") == "dataset_adapters":
        return "source_excl"
    if m.get("row_13g") is None:
        return "too_long_pool"
    if m["row_13g_raw"] >= 1:
        return "row_13g"
    if m["args_evalrefs"]:
        return "evalrepo_touch_args"
    if m["out_evalrefs"]:
        return "evalrepo_touch_outputs"
    if m["n_tokens_est"] > cap:
        return "over_cap"
    if src == "nemotron" and not (m.get("task_complete_claimed") and m.get("native_split") == "train"):
        return "nemotron_not_train_complete"  # the curator's train / reserve rule (its holdout split backs heldout)
    return None


def group_of(repo, task_id, rid):
    """Repo for SWE rows, else the task group (Nemotron task_group_id) or the row id (lautiss): select_sets.py."""
    return f"repo:{repo}" if repo else f"task:{task_id or rid}"


# ---------------------------------------------------------------------------------------------- benchmark n-grams
WORD = re.compile(r"[a-z0-9]+")


def word13(text):
    w = WORD.findall(text.lower())
    return {hash(" ".join(w[i:i + 13])) for i in range(len(w) - 12)}


def ws13(text):
    w = text.lower().split()
    return {hash(" ".join(w[i:i + 13])) for i in range(len(w) - 12)}


class BenchGrams:
    """Every 13-gram of every bench_texts item under both tokenizations (no boilerplate exemption)."""

    def __init__(self, paths):
        self.words, self.ws = set(), set()
        for p in paths:
            for it in jsonl(p):
                self.words |= word13(it["text"])
                self.ws |= ws13(it["text"])

    def hit(self, text):
        if word13(text) & self.words:
            return "row_13g_recheck"
        if ws13(text) & self.ws:
            return "row_ws13"
        return None

    def hit_rendered(self, text):
        """The same rule on a rendered row and on its JSON-unescaped form. A row's raw text holds tool-call arguments
        (and Terminus keystrokes) as JSON strings, where every line break is the two characters backslash-n: that
        puts a word 'n' between lines and hides multi-line code from the word 13-grams. The render carries argument
        values decoded; unescaping covers code still escaped inside the text (Terminus JSON, run_flow programs)."""
        h = self.hit(text) or self.hit(unescape(text))
        return h and h + "_rendered"


def unescape(text):
    return text.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')


def row_text(r):
    """The curator's whole-row text: tools JSON, every content and reasoning, every call's arguments."""
    ms = r["messages"]
    return "\n".join([json.dumps(r["tools"], ensure_ascii=False)] + [m.get("content") or "" for m in ms] +
                     [m.get("reasoning_content") or "" for m in ms] +
                     [tc["function"]["arguments"] for m in ms for tc in (m.get("tool_calls") or [])])


def banned_prompts(enc, files):
    """loop_data_build --exclude: eval prompts (normalized) and task ids."""
    banned, tasks = set(), set()
    for f in files:
        for it in jsonl(f):
            banned.add(norm(it.get("prompt_text") or enc.decode(it["input_ids"], skip_special_tokens=True)))
            if it.get("task_id"):
                tasks.add(str(it["task_id"]))
    return banned, tasks


def is_banned(prompt, task_id, banned, tasks):
    """The exact loop_data_build exclusion test."""
    if task_id is not None and str(task_id) in tasks:
        return True
    if not prompt:
        return False
    p = norm(prompt)
    return p in banned or any(p in b or b in p for b in banned if len(b) > 40)


# ---------------------------------------------------------------------------------------------- agent
def heldout_sets(paths):
    repos, names, tasks = set(), set(), set()
    for p in paths:
        for r in jsonl(p):
            if r.get("repo"):
                repo = str(r["repo"]).lower()
                repos.add(repo)
                names.add(repo.split("/")[-1])
            if r.get("task_id"):
                tasks.add(str(r["task_id"]))
    return repos, names, tasks


def prior_agent(paths):
    """Earlier rounds' agent rows: src ids, task ids and the per-group counts (they count toward the cap)."""
    ids, tasks, groups = set(), set(), Counter()
    for p in paths:
        for r in jsonl(p):
            if r.get("source") != "agent":
                continue
            ids.add(str(r["src_id"]))
            if r.get("task_id"):
                tasks.add(str(r["task_id"]))
            groups[group_of((r.get("repo") or "").lower() or None, r.get("task_id"), r["src_id"])] += 1
    return ids, tasks, groups


def pool_offsets(path, want):
    """Byte offset of each wanted row id in a pool jsonl (rows start with {"id": ...})."""
    off, pat = {}, re.compile(rb'^\{"id": "((?:[^"\\]|\\.)*)"')
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            m = pat.match(line)
            if m:
                rid = json.loads(b'"' + m.group(1) + b'"')
                if rid in want:
                    off[rid] = pos
    return off


def read_at(path, pos):
    with open(path, "rb") as f:
        f.seek(pos)
        return json.loads(f.readline())


def select_agent(a, tenc, enc, budgets, caps, bench, gate, log=print):
    pools = Path(a.pools)
    bidx = json.loads(Path(a.bench_index).read_text())
    eval_orgs = sorted({r.split("/")[0].lower() for b in SWE_ORG_BENCHES for r in bidx["repos"][b]})
    h_repos, h_names, h_tasks = heldout_sets(a.heldout)
    p_ids, p_tasks, groups = prior_agent(a.prior_rows)
    banned, banned_tasks = banned_prompts(enc, a.exclude)
    used_tasks, out_rows, report = set(p_tasks), [], {"sources": {}}
    for src in SOURCES:
        if budgets.get(src, 0) <= 0:
            continue
        cap = caps[src]
        rules, cands = Counter(), []
        for m in jsonl(pools / f"{src}.meta.jsonl"):
            why = first_fail(m, src, eval_orgs, cap)
            repo = (m.get("repo") or "").lower() or None
            tid = str(m.get("task_id") or m.get("id"))
            if why is None and repo and (repo in h_repos or repo.split("/")[-1] in h_names):
                why = "heldout_repo"
            if why is None and tid in h_tasks:
                why = "heldout_task"
            if why is None and (m["id"] in p_ids or tid in p_tasks):
                why = "prior_round"
            rules[why or "eligible"] += 1
            if why is None:
                cands.append(m)
        cands.sort(key=lambda m: m["id"])
        rng = random.Random(f"{a.seed}:{src}")
        rng.shuffle(cands)
        log(f"{src}: {len(cands)} eligible of {sum(rules.values())}; indexing pool")
        offs = pool_offsets(pools / f"{src}.pool.jsonl", {m["id"] for m in cands})
        skipped, chosen, tok = Counter(), [], 0
        for m in cands:
            if tok >= budgets[src]:
                break
            repo = (m.get("repo") or "").lower() or None
            tid = str(m.get("task_id") or m["id"])
            g = group_of(repo, m.get("task_id"), m["id"])
            if groups[g] >= a.group_cap:
                skipped["group_cap"] += 1
                continue
            if tid in used_tasks:
                skipped["task_taken"] += 1
                continue
            r = read_at(pools / f"{src}.pool.jsonl", offs[m["id"]])
            assert r["id"] == m["id"]
            first_user = next((x.get("content") for x in r["messages"] if x["role"] == "user"), None)
            if is_banned(first_user, r.get("task_id"), banned, banned_tasks):
                skipped["eval_prompt"] += 1
                continue
            hit = bench.hit(row_text(r)) if bench is not None else None
            if hit:
                skipped[hit] += 1
                continue
            try:
                row = DT.conversation_row(tenc, r["messages"], r.get("tools"), thinking=None, effort=r.get("effort"),
                                          max_tokens=a.max_tokens)
            except DT.Reject as e:
                skipped["render_" + e.reason] += 1
                continue
            if row["sup_tokens"] < 2:
                skipped["few_supervised_tokens"] += 1
                continue
            text = enc.decode(row["input_ids"], skip_special_tokens=False)
            hit = bench.hit_rendered(text) if bench is not None else None
            if hit:
                skipped[hit] += 1
                continue
            if gate is not None and gate.hits(text, repo, a.threshold):
                skipped["decontam_gate"] += 1
                continue
            n = len(row["input_ids"]) - 1
            groups[g] += 1
            used_tasks.add(tid)
            tok += n
            chosen.append({"id": r["id"], "group": g, "tokens": n, "sup_tokens": row["sup_tokens"],
                           "truncated": row["truncated"], "n_tokens_est": m["n_tokens_est"]})
            out_rows.append({"id": r["id"], "source": r["source"], "repo": r["repo"], "task_id": r["task_id"],
                             "effort": r["effort"], "split": "train", "tools": r["tools"], "messages": r["messages"],
                             "n_tokens_est": r["n_tokens_est"]})
        report["sources"][src] = {
            "cap_n_tokens_est": cap, "budget_tokens": budgets[src], "rules_first_fail": dict(rules),
            "eligible": len(cands), "examined": len(chosen) + sum(skipped.values()), "skipped": dict(skipped),
            "rows": len(chosen), "tokens": tok, "sup_tokens": sum(c["sup_tokens"] for c in chosen),
            "truncated": sum(c["truncated"] for c in chosen), "groups": len({c["group"] for c in chosen}),
            "chosen": chosen}
        log(f"{src}: {len(chosen)} rows, {tok} tokens, skipped {dict(skipped)}")
    report["group_rows_max_incl_prior"] = max(groups.values(), default=0)
    report["eval_orgs"] = eval_orgs
    report["heldout"] = {"repos": sorted(h_repos), "tasks": len(h_tasks)}
    report["prior"] = {"ids": len(p_ids), "tasks": len(p_tasks)}
    return out_rows, report


# ---------------------------------------------------------------------------------------------- jackrong
def jackrong_items(paths):
    """Stream Jackrong files -> items_from('jackrong') items, one row at a time (the files are ~0.7 GB each)."""
    for p in paths:
        for i, r in enumerate(jsonl(p)):
            r.setdefault("id", i)
            yield from items_from("jackrong", [r])


def select_jackrong(a, enc, gate, log=print):
    raw = load_table(a.jackrong)
    items = items_from("jackrong", raw)
    pool_prompts = {x["src_id"]: x["prompt"] for x in items}
    for x in jackrong_items(a.prompt_pool):
        pool_prompts.setdefault(x["src_id"], x["prompt"])
    raw_by = {str(r.get("id", i)): r for i, r in enumerate(raw)}
    excl = {x.strip() for f in a.exclude_ids for x in Path(f).read_text().split() if x.strip()}
    ev = [r for f in a.eval_sources for r in jsonl(f)]
    ev_ids = {str(r["src_id"]) for r in ev}
    ev_sh = [shingles(r["prompt"]) for r in ev if r.get("task") in ("jackrong_heldout", "think_stop")]
    prior = {str(r["src_id"]) for f in a.prior_rows for r in jsonl(f) if r.get("source") == "jackrong"}
    missing = sorted(prior - set(pool_prompts))
    if missing:
        raise SystemExit(f"{len(missing)} earlier-round src_ids have no prompt in --jackrong/--prompt-pool")
    pr_sh = [shingles(pool_prompts[i]) for i in sorted(prior)]
    banned, banned_tasks = banned_prompts(enc, a.exclude)
    items.sort(key=lambda x: x["src_id"])
    random.Random(f"{a.seed}:jackrong").shuffle(items)
    skipped, chosen, tok, sel_sh = Counter(), [], 0, []
    for it in items:
        if tok >= a.budget:
            break
        sid = it["src_id"]
        if sid in excl or sid in ev_ids:
            skipped["eval_id"] += 1
            continue
        if sid in prior:
            skipped["prior_round_id"] += 1
            continue
        if it["reasoning"] is None:
            skipped["no_reasoning"] += 1
            continue
        if is_banned(it["prompt"], None, banned, banned_tasks):
            skipped["eval_prompt"] += 1
            continue
        ids, ls, info = enc.row(it["prompt"], it["answer"], reasoning=it["reasoning"])
        n = len(ids) - 1
        if n > a.max_tokens:
            skipped["think_too_long"] += 1
            continue
        sh = shingles(it["prompt"])
        if any(jaccard(sh, t) >= a.dup_jaccard for t in ev_sh):
            skipped["near_dup_eval"] += 1
            continue
        if any(jaccard(sh, t) >= a.dup_jaccard for t in pr_sh):
            skipped["near_dup_prior"] += 1
            continue
        if any(jaccard(sh, t) >= a.dup_jaccard for t in sel_sh):
            skipped["near_dup_selected"] += 1
            continue
        if gate is not None and gate.hits(enc.decode(ids, skip_special_tokens=False), None, a.threshold):
            skipped["decontam_gate"] += 1  # the tools/loop_decontam.py test on the row it will build
            continue
        sel_sh.append(sh)
        tok += n
        chosen.append({"id": sid, "tokens": n, "sup_tokens": n + 1 - ls, "think_tokens": info["think_tokens"],
                       "effort": info["effort"]})
    rows = [raw_by[c["id"]] for c in chosen]
    report = {"pool": len(items), "examined": len(chosen) + sum(skipped.values()), "skipped": dict(skipped),
              "rows": len(chosen), "tokens": tok, "sup_tokens": sum(c["sup_tokens"] for c in chosen),
              "excluded_ids": len(excl), "eval_items": len(ev), "eval_prompts_near_dup": len(ev_sh),
              "prior_ids": len(prior), "chosen": chosen}
    log(f"jackrong: {len(chosen)} rows, {tok} tokens, skipped {dict(skipped)}")
    return rows, report


# ---------------------------------------------------------------------------------------------- verify
def verify(a, enc):
    """Independent checks of built rows files (r3 vs earlier rounds and the evals). Returns (report, ok)."""
    import loop_decontam as D
    rep, ok = {"checks": {}}, True

    def check(name, bad, detail=None):
        nonlocal ok
        rep["checks"][name] = {"violations": bad, **({"detail": detail} if detail else {})}
        ok = ok and bad == 0

    new = {f: list(jsonl(f)) for f in a.rows}
    prior = [r for f in a.prior_rows for r in jsonl(f)]
    key = lambda r: tuple(r["input_ids"][:-1])  # noqa: E731 - the entry identity (rows.npz content)
    allnew = [r for rs in new.values() for r in rs]
    check("max_tokens", sum(len(r["input_ids"]) - 1 > a.max_tokens for r in allnew),
          {"max": max(len(r["input_ids"]) - 1 for r in allnew)})
    check("receipts", sum(D.check_receipt(f) is not None for f in a.rows),
          {f: D.check_receipt(f) or "pass" for f in a.rows})
    pk = {key(r) for r in prior}
    check("token_content_vs_prior", sum(key(r) in pk for r in allnew))
    nk = Counter(key(r) for r in allnew)
    check("token_content_dup_within", sum(c - 1 for c in nk.values() if c > 1))
    p_src = {(r.get("source"), str(r["src_id"])) for r in prior}
    check("src_id_vs_prior", sum((r.get("source"), str(r["src_id"])) in p_src for r in allnew))
    ns = Counter((r.get("source"), str(r["src_id"])) for r in allnew)
    check("src_id_dup_within", sum(c - 1 for c in ns.values() if c > 1))
    # Jackrong rows: think mode only, <= think max, never an eval id / near-dup of an eval or earlier prompt
    jr = [r for r in allnew if r.get("source") == "jackrong"]
    if jr:
        check("jackrong_think_only", sum(r.get("mode") != "think" for r in jr))
        check("jackrong_max_tokens", sum(len(r["input_ids"]) - 1 > a.think_max_tokens for r in jr))
        excl = {x.strip() for f in a.exclude_ids for x in Path(f).read_text().split() if x.strip()}
        ev = [r for f in a.eval_sources for r in jsonl(f)]
        ev_ids = {str(r["src_id"]) for r in ev} | excl
        check("jackrong_eval_ids", sum(str(r["src_id"]) in ev_ids for r in jr))
        src = {}  # src_id -> (prompt, the final answer's tail)
        for x in jackrong_items(a.prompt_pool):
            src.setdefault(x["src_id"], (x["prompt"], x["answer"].strip()[-200:]))
        prompts = {k: v[0] for k, v in src.items()}
        ev_sh = [shingles(r["prompt"]) for r in ev if r.get("task") in ("jackrong_heldout", "think_stop")]
        pr_ids = sorted({str(r["src_id"]) for r in prior if r.get("source") == "jackrong"})
        pr_sh = [shingles(prompts[i]) for i in pr_ids]
        nd_ev = nd_pr = 0
        for r in jr:
            sh = shingles(prompts[str(r["src_id"])])
            nd_ev += any(jaccard(sh, t) >= a.dup_jaccard for t in ev_sh)
            nd_pr += any(jaccard(sh, t) >= a.dup_jaccard for t in pr_sh)
        check("jackrong_near_dup_eval", nd_ev, {"eval_prompts": len(ev_sh), "jaccard": a.dup_jaccard})
        check("jackrong_near_dup_prior", nd_pr, {"prior_prompts": len(pr_sh)})
        # the rendered row carries the source item: prompt and final answer as text
        bad = 0
        for r in jr:
            text = enc.decode(r["input_ids"], skip_special_tokens=False)
            prompt, tail = src[str(r["src_id"])]
            bad += not (prompt.strip()[:200] in text and tail in text)
        check("jackrong_row_matches_src_id", bad)
    # agent rows: no held-out repo (full or bare name) / task group; <= group cap incl. earlier rounds; 1 per task
    ag = [r for r in allnew if r.get("source") == "agent"]
    if ag:
        h_repos, h_names, h_tasks = heldout_sets(a.heldout)
        bad = [r["src_id"] for r in ag if (r.get("repo") and (r["repo"].lower() in h_repos or
                                                               r["repo"].lower().split("/")[-1] in h_names))
               or str(r.get("task_id")) in h_tasks]
        check("agent_heldout_repo_or_task", len(bad), {"rows": bad[:20]})
        g = Counter(group_of((r.get("repo") or "").lower() or None, r.get("task_id"), r["src_id"])
                    for r in ag + [p for p in prior if p.get("source") == "agent"])
        check("agent_group_cap", sum(c > a.group_cap for c in g.values()), {"max_rows_per_group": max(g.values())})
        t = Counter(str(r.get("task_id") or r["src_id"]) for r in ag + [p for p in prior if p.get("source") == "agent"])
        check("agent_one_row_per_task", sum(c > 1 for c in t.values()))
        if a.bench_jsonl:  # the curator's any-shared-13-gram rule on what is trained: the rendered row
            bench = BenchGrams(a.bench_jsonl)
            bad = [r["src_id"] for r in ag
                   if bench.hit_rendered(enc.decode(r["input_ids"], skip_special_tokens=False))]
            check("agent_any_bench_13gram_rendered", len(bad), {"rows": bad[:20]})
    rep["rows"] = {f: len(rs) for f, rs in new.items()}
    rep["pass"] = ok
    return rep, ok


# ---------------------------------------------------------------------------------------------- main
def kv(specs, cast=int):
    out = {}
    for s in specs:
        k, _, v = s.partition("=")
        if k not in SOURCES:
            raise SystemExit(f"{s}: source must be one of {SOURCES}")
        out[k] = cast(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tokenizer", required=True)
    common.add_argument("--prior-rows", action="append", default=[], help="earlier rounds' training rows.jsonl")
    common.add_argument("--exclude", action="append", default=[], help="eval items.jsonl (loop_data_build --exclude)")
    common.add_argument("--seed", type=int, default=20261128)
    common.add_argument("--bench-jsonl", action="append", default=[], help="bench_texts.jsonl (gate + 13-gram recheck)")
    common.add_argument("--lcb", action="append", default=[], help="loop_decontam gate: LiveCodeBench jsonl")
    common.add_argument("--humaneval", action="append", default=[])
    common.add_argument("--mbpp", action="append", default=[])
    common.add_argument("--threshold", type=float, default=0.2)
    ag = sub.add_parser("agent", parents=[common])
    ag.add_argument("--pools", required=True, help="dir of <src>.pool.jsonl + <src>.meta.jsonl (agentic_build.py)")
    ag.add_argument("--bench-index", required=True, help="bench_index.json (SWE-bench orgs)")
    ag.add_argument("--heldout", action="append", default=[], help="held-out rows / eval items with repo, task_id")
    ag.add_argument("--budget", action="append", default=[], help="SRC=entry tokens")
    ag.add_argument("--cap", action="append", default=[], help="SRC=n_tokens_est cap (default: the curator's)")
    ag.add_argument("--group-cap", type=int, default=3)
    ag.add_argument("--max-tokens", type=int, default=24576)
    ag.add_argument("--out", required=True)
    jr = sub.add_parser("jackrong", parents=[common])
    jr.add_argument("--jackrong", required=True)
    jr.add_argument("--prompt-pool", action="append", default=[], help="more Jackrong files (prompts of prior ids)")
    jr.add_argument("--exclude-ids", action="append", default=[])
    jr.add_argument("--eval-sources", action="append", default=[], help="eval source jsonl (src_id, prompt, task)")
    jr.add_argument("--budget", type=int, required=True)
    jr.add_argument("--max-tokens", type=int, default=16384)
    jr.add_argument("--dup-jaccard", type=float, default=0.5)
    jr.add_argument("--out", required=True)
    ve = sub.add_parser("verify", parents=[common])
    ve.add_argument("--rows", action="append", required=True, help="built rows.clean.jsonl (with receipts)")
    ve.add_argument("--heldout", action="append", default=[])
    ve.add_argument("--exclude-ids", action="append", default=[])
    ve.add_argument("--eval-sources", action="append", default=[])
    ve.add_argument("--prompt-pool", action="append", default=[])
    ve.add_argument("--group-cap", type=int, default=3)
    ve.add_argument("--max-tokens", type=int, default=24576)
    ve.add_argument("--think-max-tokens", type=int, default=16384)
    ve.add_argument("--dup-jaccard", type=float, default=0.5)
    ve.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists (never overwrite)")
    enc = Encoder(a.tokenizer)
    if a.cmd == "verify":
        rep, ok = verify(a, enc)
        out.write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps(rep["checks"]))
        return 0 if ok else 1
    gate = None
    if a.bench_jsonl or a.lcb or a.humaneval or a.mbpp:
        import loop_decontam as D
        gate = D.Index(D.bench_items(a))
    if a.cmd == "agent":
        caps = dict(CURATOR_CAPS, **kv(a.cap))
        bench = BenchGrams(a.bench_jsonl) if a.bench_jsonl else None
        rows, rep = select_agent(a, DT.TurnEncoder(enc), enc, kv(a.budget), caps, bench, gate)
        rep["args"] = vars(a)
        rep["inputs_sha256"] = {str(p): sha256_file(p) for p in
                                [*(Path(a.pools) / f"{s}.{k}.jsonl" for s in SOURCES if kv(a.budget).get(s)
                                   for k in ("meta", "pool")), *map(Path, a.heldout + a.prior_rows + a.bench_jsonl)]}
    else:
        rows, rep = select_jackrong(a, enc, gate)
        rep["args"] = vars(a)
        rep["inputs_sha256"] = {p: sha256_file(p) for p in [a.jackrong, *a.prompt_pool, *a.exclude_ids,
                                                             *a.eval_sources, *a.prior_rows]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    rep["out"] = str(out)
    rep["out_sha256"] = sha256_file(out)
    rep_path = out.with_suffix(".selection.json")
    if rep_path.exists():
        raise SystemExit(f"{rep_path} exists (never overwrite)")
    rep_path.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("chosen", "sources", "args", "inputs_sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
