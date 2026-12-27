"""Round-0 training driver on a Mac (PLAN_ROUND0 section 2 + the round-0 agent's authoritative 14:20 edits; trainer core:
exl3_mlx.stqtrain).

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh r0 -- python tools/r0_train.py \
      --pack <pack-subset> --entries <entry root>[,<root>...] --data data/rft3-sft/round0.rows.jsonl \
      --val data/rft3-sft/round0-val.rows.jsonl --summary data/rft3-sft/round0.summary.json \
      --init <init.safetensors> --base-identity tools/base_identity_stq175.json --out <run dir> \
      [--neg-row-hinge 0.025 --pos-anchor 0.01 --pos-anchor-weight 1.0 --neg-code-span]   # round 0 sets all ON
  Smoke (cached entries, synthetic groups pos + 1 neg): --smoke-cache N --max-steps 2 --groups-per-step 2

Data (14:20): <rows>.jsonl + .meta.json, grouped per task as [pos, neg1(, neg2, neg3)]; meta: task, group, role, signed
weight, tokens, code_span ([a, b) offsets from loss_start, the final metal code block; null for positives). The legacy
round0.pairs.jsonl (even pos, odd neg) loads as groups of two. Step (D19): `--groups-per-step` groups (8), their rows
in data order, left fold, / groups in the step, clip 1.0, CPU Adam. Objective defaults = section 2 exactly (flags OFF).
Guards (abort only, never select): displacement (val positives' mean lbar < step-0 - 0.05, on all val tasks AND, with
--val-guard-tasks, again on that subset alone: either trips) and non-finite/divergence;
router/replay mismatch on recompute. Val = every solve x fail combination within each val task, mean-token lbar, no masks.
JUDGED CHECKPOINT = END OF EPOCH 1 (fixed in advance); epoch 2 optional, never judged.
Run layout: <out>/log.jsonl, <out>/ref/<row>.npy (per-token reference logpi, cached once), <out>/ckpt/step-NNNNNN/
{adapter/ (sushi-loadable), optimizer.safetensors, state.json}, <out>/JUDGED, <out>/export/ (the judged adapter)."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "tools"))
import benchlib  # noqa: E402
import power  # noqa: E402
import r0b_objective as OB  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402

DEFAULT_SITES = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w2", "w3")
ROUND0_DATA = __import__("re").compile(r"^round0(-val)?\.rows\.jsonl$")
# PLAN_ROUND0 section 2 + LOG (round-0 agent, 2026-10-31 14:5x): --round0 fills these and refuses any other value
ROUND0_PREREG = {"groups_per_step": 4, "neg_row_hinge": 0.025, "pos_anchor": 0.01, "pos_anchor_weight": 1.0,
                 "neg_code_span": True, "neg_mask_spans": True, "delivery_pos_min": 0.02, "delivery_neg_max": -0.015,
                 "undosed_max": 0.005, "displacement_every": 8}  # 8: PLAN_ROUND0 section 3 AMENDMENT (coordinator)
# PLAN_ROUND0B_v2 section 6.1 (6) + REVIEW_ROUND0B_v2 N4: --round0b fills these and refuses any other value
ROUND0B_PREREG = {"objective": "ipo_code", "ipo_tau": 0.05, "ipo_anchor_lambda": 1.0, "lr": 1e-4, "groups_per_step": 4,
                  "max_epochs": 2, "judged_epoch": 2, "rows_per_pass": 2, "displacement_every": 8,
                  "mlx_cache_limit_gb": 8, "data_seed": 1031, "seed": 1031}
ROUND0B_SHA = {"init": "b6fc5e65695c2bfeff289474ef4cce81f2f54274b81c06fd7456532c71bc8298",
               "perm": "e1e98c394eeb3ef34b9e0d5df0509231f159ce3070ebc99d4196f911b10318f7",
               "val_guard": "e6c527be2083900395ff3dfccd3dbb23605cef21d7b2a8068aecb02f3eedf1fd"}
# PLAN_C1_2026-11-01 sections 2-3 + 6 #6: --capacity (the c1 screen, arms A' / C') fills these, refuses any other value
CAPACITY_PREREG = {"objective": "ipo_code", "ipo_tau": 0.05, "ipo_anchor_lambda": 1.0, "lr": 1e-4, "groups_per_step": 4,
                   "max_epochs": 2, "judged_epoch": 2, "rows_per_pass": 2, "displacement_every": 8,
                   "mlx_cache_limit_gb": 8, "data_seed": 1031, "seed": 1031, "rank": 16, "alpha": 32.0}
CAPACITY_SITES = "xexp"
# PLAN_C1_DOSE GP1: the only allowed override of CAPACITY_PREREG is lr, and only to this logged calibrated value
# (None until the calibration is logged); --calibrate-dose runs may use any lr (that is the calibration)
CAPACITY_LR_CAL = 0.00045  # DOSE2 calibration (c1d2-calibration.json)
# select (S-off) and init are drawn/frozen later: None = not yet pre-registered -> --capacity refuses to run
CAPACITY_SHA = {"perm": "e1e98c394eeb3ef34b9e0d5df0509231f159ce3070ebc99d4196f911b10318f7",
                "val_guard": "e6c527be2083900395ff3dfccd3dbb23605cef21d7b2a8068aecb02f3eedf1fd",
                "offline_groups": "f589b189b6b5f57dca8b9dbe5343c43fbf2651c08b128f0906dfa10232353c21",
                "offline_heldout": "56c09bc22ce6064036eab0e57f4f45cfa28128f926df96f19a8923835699091c",
                "armc": "341afba27123b1f959a23212e1c34c91aa6875b460d4e31dea79db2a2cb2da5b",
                "select": "310866d494738b6258adceb4a52401dee5a4f449f576aff354406e308a45a373",
                "init": "98b3bb4d3a707a6bd3b1c3d304395fa34aa3b425bbb939fe3772c7eae64d3f8b"}
# PLAN_C1 v2 G8: the all-134 selections are suite-only / S-full candidates; the screen preset refuses them by sha
CAPACITY_REFUSED_SELECT = {
    "aa6b39529a1fb0343b66b3bb2f6b27b837b92331d7dae798c7e2d5fa3a76196e": "c1-experts-full-countbased.json (all 134)",
    "f05a397ac8fb60887a87b42177e502775c929a283340f6fe41c026e0f7b1318e": "select_experts topn 22, all 134 (the suite's)"}
# arm A's optimizer: stqtrain.clip_and_adam defaults, which the driver uses unchanged
CAPACITY_OPT = {"clip": 1.0, "b1": 0.9, "b2": 0.999, "eps": 1e-8}
CAPACITY_INIT_REC = {"seed": 1031, "rank": 16, "sites": ["xexp"], "drawn_by": "stqtrain.init_lora"}
ROUND0B_THRESHOLDS = {"d_min": 0.025, "d_incorrect_min": 0.0125, "p_min": -0.005, "dval_min": 0.0, "pval_min": -0.02,
                      "undosed_max": 0.005, "p_val_max": 0.10, "ub_max": 0.005}  # PLAN_ROUND0B_v3.1 section 3.5
EOS = 1


def log(out, rec):
    rec = dict(rec, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with (out / "log.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def _summary_sha(summary, path):
    """round0.summary.json "sha256": a string, or a dict keyed by the file-name suffix after 'round0'
    ('.rows.jsonl', '-val.rows.jsonl', ...)."""
    want = json.loads(Path(summary).read_text()).get("sha256")
    if isinstance(want, dict):
        name = Path(path).name
        hits = [v for k, v in want.items() if name.endswith(k) and name[:-len(k)].endswith("round0")]
        if len(hits) != 1:
            raise SystemExit(f"{summary}: no unique sha256 entry for {name} in {sorted(want)}")
        want = hits[0]
    return want


def load_groups(path, idx, row_cap, summary=None, val=False, missing_ok=False, pos_only_ok=False, pos_only=False):
    """Rows + meta -> groups [[pos, neg, ...], ...] with every 14:20 loader assert. Legacy pairs files (no 'group' in
    meta) load as consecutive (pos, neg) groups. val=True (round0-val.rows.jsonl): weights are 0 and a task holds up to
    3 solves and 5 fails, so groups are per task, need >= 1 pos and >= 1 neg, and weight sign / group shape / code_span
    are not checked (val is mean-token lbar only)."""
    path = Path(path)
    raw = path.read_bytes()
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    if len(meta) != len(rows):
        raise SystemExit(f"{path}: {len(rows)} rows / {len(meta)} meta entries")
    if summary is not None:
        want = _summary_sha(summary, path)
        got = hashlib.sha256(raw).hexdigest()
        if want != got:
            raise SystemExit(f"{path}: rows sha256 {got} != summary {want}")
    legacy = "group" not in meta[0]
    out, missing, groups = [], [], []
    for i, (r, m) in enumerate(zip(rows, meta)):
        role = ("pos" if i % 2 == 0 else "neg") if legacy else m.get("role")
        w = float(m["weight"])
        n = len(r["input_ids"]) - int(r["loss_start"])
        if m.get("role") != role or role not in ("pos", "neg") or (not val and ((w > 0) != (role == "pos") or w == 0)):
            raise SystemExit(f"{path} row {i}: role {m.get('role')} / weight {w} inconsistent")
        if len(r["input_ids"]) > row_cap:
            raise SystemExit(f"{path} row {i}: {len(r['input_ids'])} ids > row cap {row_cap}")
        if "tokens" in m and int(m["tokens"]) != n:
            raise SystemExit(f"{path} row {i}: meta tokens {m['tokens']} != len(input_ids) - loss_start = {n}")
        span = m.get("code_span")
        if not legacy and not val and role == "neg":
            if r["input_ids"][-1] == EOS:
                raise SystemExit(f"{path} row {i}: negative ends with EOS")
            if span is None or not (0 <= span[0] < span[1] <= n):
                raise SystemExit(f"{path} row {i}: negative code_span {span} not inside [0, {n})")
        key = T.tokens_hex(r["input_ids"][:-1])
        if span is not None and not (0 <= span[0] < span[1] <= n):
            raise SystemExit(f"{path} row {i}: code_span {span} not inside [0, {n})")
        mspans = m.get("neg_mask_spans")
        if mspans is not None and not val and role == "neg":
            if span is None or not mspans or any(not (span[0] <= x[0] < x[1] <= span[1]) for x in mspans):
                raise SystemExit(f"{path} row {i}: neg_mask_spans {mspans} not inside code_span {span}")
        row = {"i": i, "input_ids": r["input_ids"], "loss_start": int(r["loss_start"]), "weight": w, "role": role,
               "task": m.get("task"), "neg_class": m.get("neg_class"), "format_clean": m.get("format_clean"),
               "group": (i // 2) if legacy else (m.get("task") if val else int(m["group"])),
               "code_span": tuple(span) if span is not None else None,
               "mask_spans": [tuple(x) for x in mspans] if mspans else None, "entry": idx.get(key)}
        if row["entry"] is None:
            missing.append(i)
        out.append(row)
    for row in out:
        if not groups or groups[-1][0]["group"] != row["group"]:
            groups.append([row])
        else:
            groups[-1].append(row)
    if val:
        tasks = {}
        for row in out:
            tasks.setdefault(row["task"], []).append(row)
        groups = list(tasks.values())
        for g in groups:
            if not any(x["role"] == "pos" for x in g) or not any(x["role"] == "neg" for x in g):
                raise SystemExit(f"{path}: val task {g[0]['task']} needs >= 1 solve and >= 1 fail")
    if pos_only and (val or legacy):
        raise SystemExit(f"{path}: pos_only needs a grouped (non-legacy, non-val) rows file")
    for g in ([] if val else groups):
        if pos_only:  # repair-trajectory SFT (kforge PLAN_REPAIRTRAIN): exactly ONE positive per group, no negative
            if len(g) != 1 or g[0]["role"] != "pos":
                raise SystemExit(f"{path}: group {g[0]['group']} is not exactly one positive (pos_only)")
            continue
        lo = 0 if pos_only_ok else 1  # --objective sft trains positive-only groups
        if g[0]["role"] != "pos" or not lo <= len(g) - 1 <= 3 or any(x["role"] != "neg" for x in g[1:]):
            raise SystemExit(f"{path}: group {g[0]['group']} is not one pos followed by {lo}-3 negs")
    if missing and not missing_ok:  # missing_ok (B20 --stream): such rows carry entry None, resolved before use
        raise SystemExit(f"{path}: {len(missing)} rows have no prefix entry (first {missing[:10]})")
    return groups


def smoke_groups(roots, n):
    ents = []
    for root in roots:
        for d in sorted(Path(root).iterdir()):
            if (d / "entry.json").exists():
                k = json.loads((d / "entry.json").read_text())["key"]
                ents.append((k["shape"][1], d, k["tokens_hex"]))
    ents.sort(key=lambda e: e[0])
    rows = []
    for j, (s, d, hx) in enumerate(ents[:n]):
        ids = np.frombuffer(bytes.fromhex(hx), dtype="<i8").tolist()  # S tokens; the row uses the S-1 entry prefix
        w = 1.0 if j % 2 == 0 else -1.0
        n_sup = len(ids) - len(ids) // 2
        rows.append({"i": j, "input_ids": ids, "loss_start": len(ids) // 2, "weight": w,
                     "role": "pos" if w > 0 else "neg", "task": f"smoke{j // 2}", "group": j // 2,
                     "code_span": None if w > 0 else (n_sup // 4, n_sup // 2), "entry": d})
    return [rows[i:i + 2] for i in range(0, len(rows) - 1, 2)]


def row_id(row):
    return hashlib.sha256((T.tokens_hex(row["input_ids"]) + f":{row['loss_start']}").encode()).hexdigest()[:20]


def reference_cache(model, rows, lora, out, ref_dir=None, chip=None):
    """Per-token reference logpi at lora_scale 0, computed ONCE per row and cached on disk (never recomputed).
    ref_dir (tools/r0_reference.py output) is reused for a row only when its sidecar says the same chip class as this
    host and the same entry receipt sha; anything else is recomputed here (cross-chip references would put chip
    noise into every Delta)."""
    d = out / "ref"
    d.mkdir(exist_ok=True)
    ref, reused = {}, 0
    for r in rows:
        f = d / f"{row_id(r)}.npy"
        if not f.exists() and ref_dir is not None:
            pre, side = Path(ref_dir) / f"{row_id(r)}.npy", Path(ref_dir) / f"{row_id(r)}.json"
            try:  # any doubt -> recompute: unreadable/corrupt sidecar or array, chip, entry sha, length
                sc = json.loads(side.read_text())
                esha = json.loads((Path(r["entry"]) / "entry.json").read_text()).get("sha256")
                arr = np.load(pre)
                n = len(r["input_ids"]) - r["loss_start"]
                ok = (sc.get("chip") == chip and chip is not None and sc.get("entry_sha256") == esha
                      and arr.dtype == np.float32 and arr.shape == (n,) and bool(np.isfinite(arr).all()))
            except Exception:  # noqa: BLE001
                ok = False
            if ok:
                np.save(f, arr)
                (d / f"{row_id(r)}.json").write_text(side.read_text())
                reused += 1
        if not f.exists():
            np.save(f, model.logprob(r, lora, 0.0).astype(np.float32))
        ref[row_id(r)] = np.load(f)
    ref["__reused__"] = reused
    return ref


def load_val_guard(path, val_groups):
    """--val-guard-tasks: one val task name per line ('#' comments and blank lines ignored). Every name must be a val
    task, no duplicates, non-empty. Returns the record logged in run.json (path, sha256, tasks)."""
    raw = Path(path).read_bytes()
    tasks = [x.strip() for x in raw.decode().splitlines() if x.strip() and not x.strip().startswith("#")]
    val_tasks = {r["task"] for g in val_groups for r in g}
    unknown = sorted(set(tasks) - val_tasks)
    if not tasks or unknown or len(set(tasks)) != len(tasks):
        raise SystemExit(f"--val-guard-tasks {path}: {len(tasks)} names, unknown {unknown[:5]}, "
                         f"{len(tasks) - len(set(tasks))} duplicates (need a non-empty subset of the val tasks)")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "tasks": sorted(tasks),
            "n_tasks": len(tasks), "n_val_tasks": len(val_tasks)}


def _guard_groups(val_groups, guard):
    return [g for g in val_groups if g[0]["task"] in guard]


def val_eval(model, val_groups, lora, scale, guard=None, keep=None):
    """Every solve x fail combination within each val task: own-pair accuracy and mean margin of mean-token lbar.
    guard (a set of val task names, --val-guard-tasks): the same statistics again on those tasks only, as <key>_guard
    (each row's lbar is computed once and shared). keep (a dict): receives row_id -> per-token log-probs (round 0b's
    code-span val contrast reuses this forward)."""
    lbar = {}
    for g in val_groups:
        for r in g:
            lp = model.logprob(r, lora, scale)
            if keep is not None:
                keep[row_id(r)] = lp
            lbar[row_id(r)] = float(np.mean(lp, dtype=np.float64))
    res = _val_stats(val_groups, lbar)
    if guard is not None:
        res.update({f"{k}_guard": v for k, v in _val_stats(_guard_groups(val_groups, guard), lbar).items()})
    return res


def _val_stats(val_groups, lbar):
    by_task = {}
    for g in val_groups:
        for r in g:
            by_task.setdefault(r["task"], {"pos": [], "neg": []})[r["role"]].append(lbar[row_id(r)])
    pairs = [(p, q) for t in by_task.values() for p in t["pos"] for q in t["neg"]]
    pos = [x for t in by_task.values() for x in t["pos"]]
    allv = list(lbar.values())
    res = {"val_nll": float(-np.mean(allv)) if allv else float("nan"),  # mean over val rows of mean-token NLL
           "val_acc": float(np.mean([p > q for p, q in pairs])) if pairs else float("nan"),
           "val_margin": float(np.mean([p - q for p, q in pairs])) if pairs else float("nan"),
           "val_pos_lbar": float(np.mean(pos)) if pos else float("nan"), "val_pairs": len(pairs)}
    for tag, want in (("clean", True), ("dirty", False)):  # split by the negative's format_clean (REVIEW F6)
        sp = [(lbar[row_id(p)], lbar[row_id(q)]) for g in val_groups for p in g if p["role"] == "pos"
              for q in g if q["role"] == "neg" and bool(q.get("format_clean")) == want]
        res[f"val_acc_{tag}"] = float(np.mean([a > b for a, b in sp])) if sp else None
        res[f"val_margin_{tag}"] = float(np.mean([a - b for a, b in sp])) if sp else None
        res[f"val_pairs_{tag}"] = len(sp)
    return res


def val_pos_lbar(model, val_groups, lora, scale, guard=None):
    """The displacement guard alone: val positives' mean-token lbar (cheap, run every --displacement-every steps).
    Returns (all val tasks, guard tasks only or None)."""
    pos = {}
    for g in val_groups:
        for r in g:
            if r["role"] == "pos":
                pos[row_id(r)] = (g[0]["task"], float(np.mean(model.logprob(r, lora, scale), dtype=np.float64)))
    allv = [x for _, x in pos.values()]
    gv = None if guard is None else [x for t, x in pos.values() if t in guard]
    mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
    return mean(allv), (None if gv is None else mean(gv))


def displacement_stop(vp, vg, pos0, pos0_guard):
    """Abort-only displacement guard: all val tasks (as before) OR the --val-guard-tasks subset (strictly additive)."""
    if not math.isfinite(vp) or (vg is not None and not math.isfinite(vg)):
        return "divergence: non-finite val log-prob"
    if vp < pos0 - 0.05:
        return f"displacement: val positives' lbar {vp:.4f} < step-0 {pos0:.4f} - 0.05 (all val tasks)"
    if vg is not None and vg < pos0_guard - 0.05:
        return (f"displacement: val-guard-tasks positives' lbar {vg:.4f} < step-0 {pos0_guard:.4f} - 0.05 "
                f"(all val tasks {vp:.4f} vs {pos0:.4f})")
    return None


def trained_span(r, neg_code_span, neg_mask_spans):
    """The tokens the loss actually trained for this row: positives the full span; negatives the error-line mask spans
    (--neg-mask-spans), else the code span (--neg-code-span), else the full span."""
    n = len(r["input_ids"]) - r["loss_start"]
    if r["role"] == "neg" and neg_mask_spans and r.get("mask_spans"):
        return list(r["mask_spans"])
    if r["role"] == "neg" and neg_code_span and r.get("code_span"):
        return [tuple(r["code_span"])]
    return [(0, n)]


def delivery_pass(model, groups, lora, scale, ref, *, pos_min, neg_max, undosed_max, n_groups=0, decide="code",
                  neg_code_span=False, neg_mask_spans=False):
    """REVIEW F1: ONE forward pass at the judged weights over the training rows (the first n_groups groups when > 0,
    pre-registered), Delta-bar = mean_t(logpi - logpi_ref) on the SAME span definition for positives and negatives
    (code span; the full span is reported too). |w|-weighted class means. State:
      undosed     : max(|dbar_pos|, |dbar_neg|) < undosed_max (no capacity conclusion);
      delivered   : dbar_pos >= pos_min AND dbar_neg <= neg_max;
      undelivered : otherwise."""
    use = groups[:n_groups] if n_groups else groups
    per, sums = [], {"pos": [0.0, 0.0, 0.0, 0.0], "neg": [0.0, 0.0, 0.0, 0.0]}  # |w|-sums: code, full, w, trained
    for g in use:
        for r in g:
            lp = model.logprob(r, lora, scale).astype(np.float64)
            d = lp - ref[row_id(r)].astype(np.float64)
            full = float(d.mean())
            sp = r.get("code_span")
            code = float(d[sp[0]:sp[1]].mean()) if sp else None
            sel = np.zeros(d.size, bool)
            for a_, b_ in trained_span(r, neg_code_span, neg_mask_spans):
                sel[a_:b_] = True
            trained = float(d[sel].mean())
            per.append({"i": r["i"], "role": r["role"], "task": r["task"], "w": r["weight"], "neg_class": r.get("neg_class"),
                        "dbar_code": code, "dbar_trained": trained, "dbar_full": full})
            w = abs(r["weight"])
            acc = sums[r["role"]]
            acc[0] += w * (code if code is not None else float("nan"))
            acc[1] += w * full
            acc[2] += w
            acc[3] += w * trained
    mean = {k: (v[0] / v[2] if v[2] else None, v[1] / v[2] if v[2] else None, v[3] / v[2] if v[2] else None)
            for k, v in sums.items()}
    if decide not in ("code", "trained"):
        raise ValueError("delivery span must be 'code' or 'trained'")
    col = 0 if decide == "code" else 2
    dp, dn = mean["pos"][col], mean["neg"][col]
    if dp is None or dn is None or not (math.isfinite(dp) and math.isfinite(dn)):
        state = "unmeasurable (rows without a code span)"
    elif max(abs(dp), abs(dn)) < undosed_max:
        state = "undosed"
    elif dp >= pos_min and dn <= neg_max:
        state = "delivered"
    else:
        state = "undelivered"
    return {"state": state, "decided_on": decide, "dbar_pos_code": mean["pos"][0], "dbar_neg_code": mean["neg"][0],
            "dbar_pos_trained": mean["pos"][2], "dbar_neg_trained": mean["neg"][2], "dbar_pos_full": mean["pos"][1],
            "dbar_neg_full": mean["neg"][1], "thresholds": {"pos_min": pos_min, "neg_max": neg_max,
            "undosed_max": undosed_max}, "groups": len(use), "rows": per}


def capacity_preset(a):
    """--capacity (PLAN_C1 6 #6): fill CAPACITY_PREREG where unset, refuse any other value; sites == xexp only; required
    files present with their pre-registered shas; select / init shas must be pre-registered (non-None) first."""
    missing = [n for n, v in (("--summary", a.summary), ("--val-binding", a.val_binding),
                              ("--val-guard-tasks", a.val_guard_tasks), ("--init", a.init),
                              ("--expert-select", a.expert_select), ("--offline-groups", a.offline_groups),
                              ("--offline-heldout", a.offline_heldout)) if v is None]
    gaw_flags = [n for n, v in (("--neg-row-hinge", a.neg_row_hinge is not None), ("--pos-anchor", a.pos_anchor is not None),
                                ("--neg-code-span", a.neg_code_span), ("--neg-mask-spans", a.neg_mask_spans),
                                ("--delivery-span", a.delivery_span is not None)) if v]
    if missing or gaw_flags or a.producer != "dsv41-cpu" or a.smoke_cache:
        raise SystemExit(f"--capacity refuses: missing {missing}, GAW-only flags {gaw_flags}, producer {a.producer!r} "
                         f"(need dsv41-cpu), smoke {a.smoke_cache}")
    if a.sites != CAPACITY_SITES:
        raise SystemExit(f"--capacity refuses --sites {a.sites!r}: pre-registered {CAPACITY_SITES!r} only")
    for k, want in CAPACITY_PREREG.items():
        have = getattr(a, k)
        if have is None:
            setattr(a, k, want)
        elif k == "lr" and have != want:
            if getattr(a, "calibrate_dose", None) or getattr(a, "calibrate_train_only", None):
                continue  # a calibration run at a candidate lr
            if CAPACITY_LR_CAL is None or have != CAPACITY_LR_CAL:
                raise SystemExit(f"--capacity refuses lr={have!r}: only the logged calibrated lr "
                                 f"({CAPACITY_LR_CAL!r}) may override {want!r}")
        elif have != want:
            raise SystemExit(f"--capacity refuses {k}={have!r}: pre-registered value is {want!r}")
    if OB.DELIVERY_THRESHOLDS != ROUND0B_THRESHOLDS:
        raise SystemExit(f"--capacity refuses delivery thresholds {OB.DELIVERY_THRESHOLDS}: 0b's {ROUND0B_THRESHOLDS}")
    unset = [k for k in ("select", "init") if not CAPACITY_SHA.get(k)]
    if unset:
        raise SystemExit(f"--capacity refuses: CAPACITY_SHA {unset} not pre-registered yet (freeze S-off / draw the init, "
                         f"log their sha, set them in the pin)")
    if a.expert_select and Path(a.expert_select).exists():
        got = T.file_sha256(a.expert_select)
        if got in CAPACITY_REFUSED_SELECT:
            raise SystemExit(f"--capacity refuses the suite-only selection {CAPACITY_REFUSED_SELECT[got]} ({got})")
    import inspect
    opt = {k: v.default for k, v in inspect.signature(T.clip_and_adam).parameters.items() if k in CAPACITY_OPT}
    if opt != CAPACITY_OPT:
        raise SystemExit(f"--capacity refuses optimizer {opt}: arm A's {CAPACITY_OPT}")
    if a.init and Path(str(a.init) + ".json").exists():
        rec = json.loads(Path(str(a.init) + ".json").read_text())
        bad = {k: rec.get(k) for k, v in CAPACITY_INIT_REC.items() if rec.get(k) != v}
        if bad or rec.get("experts_select_sha256") != CAPACITY_SHA["select"]:
            raise SystemExit(f"--capacity refuses init record {bad or rec.get('experts_select_sha256')}: want "
                             f"{CAPACITY_INIT_REC} drawn for select {CAPACITY_SHA['select']}")
    elif a.init:
        raise SystemExit(f"--capacity refuses --init {a.init}: no .json record next to it")
    for key, path in (("select", a.expert_select), ("init", a.init), ("val_guard", a.val_guard_tasks),
                      ("offline_groups", a.offline_groups), ("offline_heldout", a.offline_heldout),
                      ("armc", a.offline_armc)):
        if path is None:
            continue
        if not Path(path).exists() or T.file_sha256(path) != CAPACITY_SHA[key]:
            raise SystemExit(f"--capacity refuses {key} file {path}: sha256 must be {CAPACITY_SHA[key]}")


def ipo_step_grads(model, chunk, lora, scale, ref, a, bind_of, first_step=False):
    """Round 0b, design (a) (PLAN_ROUND0B_v2 6.1(1), REVIEW_ROUND0B_v2 NS3):
      1. coefficient pass: forward-only Model.logprob of every row of the step -> c_r on its code span;
      2. per group: dL/dc (r0b_objective.group_terms; the step divides by its groups in clip_and_adam, D19);
      3. grad pass: Model.rows_grads (rows-per-pass sub-batches, the round-0 path) with the token cotangent
         -(dL/dc_r)/|C_r| on C_r; each row's c_r is recomputed from the grad pass's own NLL and must EQUAL the
         coefficient pass bitwise (free runtime coupling check; a mismatch is an infrastructure stop).
    On the run's first step, every c_r must be exactly 0.0 (LoRA B = 0 at init, refs reused from the dcdd272 pass:
    PLAN 6.4(ii), narrowed to the step-1 rows per REVIEW NS6). Returns (grads sum, tokens, info, stop)."""
    rows = [r for g in chunk for r in g]
    c = {}
    if getattr(a, "ipo_coef_pass", "single") == "batched":  # PLAN v3.1 6.1 fallback: the grad pass's own batching
        rpp0 = max(1, a.rows_per_pass)
        zero = lambda nll: np.zeros(nll.shape, np.float32)  # noqa: E731
        for b0 in range(0, len(rows), rpp0):
            sub = rows[b0:b0 + rpp0]
            res0 = ([model.row_grads(sub[0], lora, scale, zero)] if rpp0 == 1
                    else model.rows_grads(sub, lora, scale, [zero] * len(sub)))
            for r, (_, gi) in zip(sub, res0):
                c[row_id(r)] = OB.code_c(gi["logp"], ref[row_id(r)], r["code_span"])
    else:
        for r in rows:  # 1. coefficient pass (forward only)
            c[row_id(r)] = OB.code_c(model.logprob(r, lora, scale), ref[row_id(r)], r["code_span"])
    if first_step:
        bad = [r["i"] for r in rows if c[row_id(r)] != 0.0]
        if bad:
            return None, 0, None, (f"infra: reference provenance: c_r != 0.0 at step 1 for rows {bad[:8]} "
                                   f"(refs do not match this pin's scale-0 forward; recompute them)")
    dldc, info = {}, {"loss": 0.0, "ipo": 0.0, "anchor": 0.0, "anchor_on": 0, "hs": [], "coupled": 0, "mix": {}}
    swapped = getattr(a, "_armc_swap", None) or set()
    for g in chunk:  # 2. coefficients
        p, ns = g[0], g[1:]
        if p["task"] in swapped:  # offline arm C: (n_j > p) pairs, 1/k each, role-following anchor lambda/k
            k = len(ns)
            pt = OB.pair_terms([(row_id(n), row_id(p), 1.0 / k) for n in ns],
                               [(row_id(n), a.ipo_anchor_lambda / k) for n in ns], c, tau=a.ipo_tau)
            dldc.update({key: pt["dL_dc"].get(key, 0.0) for key in [row_id(r) for r in g]})
            gt = {"loss": pt["loss"], "ipo": pt["ipo"], "anchor": pt["anchor"], "anchor_on": pt["anchors_on"],
                  "h": pt["h"]}
        else:
            gt = OB.group_terms(c[row_id(p)], [c[row_id(n)] for n in ns], tau=a.ipo_tau, lam=a.ipo_anchor_lambda)
            dldc[row_id(p)] = gt["dL_dc_p"]
            for n, d in zip(ns, gt["dL_dc_n"]):
                dldc[row_id(n)] = d
        info["loss"] += gt["loss"]
        info["ipo"] += gt["ipo"]
        info["anchor"] += gt["anchor"]
        info["anchor_on"] += int(gt["anchor_on"])
        info["hs"] += gt["h"]
    fns = [OB.IPOTokenScale(dldc[row_id(r)], r["code_span"], ref[row_id(r)], c[row_id(r)]) for r in rows]
    acc, toks = None, 0
    rpp = max(1, a.rows_per_pass)
    for b0 in range(0, len(rows), rpp):  # 3. grad pass (same batching as round 0)
        sub, subf = rows[b0:b0 + rpp], fns[b0:b0 + rpp]
        res = ([model.row_grads(sub[0], lora, scale, subf[0])] if rpp == 1 else model.rows_grads(sub, lora, scale, subf))
        for r, fn, (grads, ginfo) in zip(sub, subf, res):
            if ginfo["route_flips_recompute"]:
                return None, 0, None, f"router/replay mismatch on recompute (row {r['i']}: {ginfo['route_flips_recompute']} flips)"
            if not fn.info.get("coupled"):
                return None, 0, None, (f"infra: coupling mismatch: row {r['i']} c_r coefficient pass {fn.info.get('c_coef')!r} "
                                       f"!= grad pass {fn.info.get('c_grad')!r}")
            info["coupled"] += 1
            bk = bind_of.get(str(r["entry"]), "unverified")
            info["mix"][bk] = info["mix"].get(bk, 0) + 1
            xexp_count(info, r, ginfo, getattr(a, "_xsel", None))
            gt_ = T.lora_to_tensors(grads)
            acc = gt_ if acc is None else {k: (acc[k] + gt_[k]).astype(np.float32) for k in acc}  # left fold
            toks += len(r["input_ids"]) - r["loss_start"]
    info["pairs"] = len(info["hs"])
    info["h_mean"] = float(np.mean(info.pop("hs"))) if info["pairs"] else None
    pc = [c[row_id(g[0])] for g in chunk]
    nc = [c[row_id(n)] for g in chunk for n in g[1:]]
    info["c_pos_mean"], info["c_neg_mean"] = float(np.mean(pc)), float(np.mean(nc))
    info["c"] = dict(c)  # the coefficient pass's c_r per row (GC1: calibrate-mode c_r must equal these bitwise)
    return acc, toks, info, None


def xexp_count(info, r, ginfo, xsel):
    """Per-expert routed CODE-token counts for the step (DESIGN v2 3.4 / REVIEW N5 dose): stream positions
    [loss_start - 1 + a, loss_start - 1 + b) of the row's code span, every top-k slot, selected experts only."""
    if not xsel or "route_idx" not in ginfo or not r.get("code_span"):
        return
    a0, b0 = r["code_span"]
    lo, hi = r["loss_start"] - 1 + int(a0), r["loss_start"] - 1 + int(b0)
    acc = info.setdefault("xexp_counts", {})
    for L, idx in ginfo["route_idx"].items():
        if L not in xsel:
            continue
        ids, cnt = np.unique(np.asarray(idx)[lo:hi].ravel(), return_counts=True)
        d = acc.setdefault(str(L), {})
        for e, c in zip(ids.tolist(), cnt.tolist()):
            if e in xsel[L]:
                d[str(e)] = d.get(str(e), 0) + int(c)


def xexp_dose(old, new, counts):
    """Per selected expert: |dB| (L2 over its w1/w3/w2 B deltas) this step, and its routed code-token count."""
    out = {}
    for k in old:
        p = k.split(".")
        if len(p) == 7 and p[3] == "experts" and k.endswith("lora_b"):
            L, e = p[1], p[4]
            d = new[k].astype(np.float64) - old[k].astype(np.float64)
            out.setdefault(L, {}).setdefault(e, {"dB": 0.0, "code_tokens": 0})["dB"] += float(np.sum(d * d))
    for L, d in out.items():
        for e, v in d.items():
            v["dB"] = float(np.sqrt(v["dB"]))
            v["code_tokens"] = int(((counts or {}).get(L) or {}).get(e, 0))
    return out


def rcal_rows(rc_rows, train_groups, heldout_groups, val_groups, gps, need=8):
    """PLAN_C1_DOSE GC1: R_cal = the given rows that are TRAIN rows of the offline groups. Any row of a held-out group or
    of val is refused (SystemExit); rows outside the offline train groups do not qualify. Fewer than `need` qualifying
    -> the first `need` rows of the steps 1-2 batches. Returns (rows, record)."""
    tr = {row_id(r) for g in train_groups for r in g}
    ho = {row_id(r) for g in heldout_groups for r in g}
    va = {row_id(r) for g in val_groups for r in g}
    refused = [row_id(r) for r in rc_rows if row_id(r) in ho or row_id(r) in va]  # never enter R_cal
    q = [r for r in rc_rows if row_id(r) in tr and row_id(r) not in ho and row_id(r) not in va]
    src = "given rows inside the offline train groups"
    if len(q) < need:
        nq = len(q)
        q = [r for g in train_groups[:2 * gps] for r in g][:need]
        src = f"fallback: first {need} rows of the steps 1-2 batches ({nq} given rows qualified < {need})"
    ids = {row_id(r) for r in q}
    if ids & ho or ids & va or not ids <= tr:  # the final set, asserted
        raise SystemExit("R_cal assertion failed: a held-out / val / non-train row in the final set")
    return q, {"rows": [row_id(r) for r in q], "n": len(q), "source": src, "refused_heldout_or_val": refused}


def dose_m(model, rows, lora, scale, ref):
    """M = mean over R_cal of |c_r| (code-span mean log-ratio vs the scale-0 reference)."""
    cs = [OB.code_c(model.logprob(r, lora, scale), ref[row_id(r)], r["code_span"]) for r in rows]
    return float(np.mean(np.abs(cs))), cs


def stab_stats(old, new):
    """PLAN_C1_DOSE S2/S3 inputs: max|B| per B tensor after the step, and per-site ||dB||_F (xexp: per projection)."""
    bmax, fro, bfro, numel = {}, {}, {}, {}
    for k in sorted(new):
        if not k.endswith("lora_b"):
            continue
        bmax[k] = float(np.abs(new[k]).max())
        bfro[k] = float(np.sqrt(np.sum(new[k].astype(np.float64) ** 2)))  # = ||B_t - B_0||_F (B_0 = 0, enforced)
        numel[k] = int(new[k].size)
        p_ = k.split(".")
        site = p_[5] if len(p_) == 7 and p_[3] == "experts" else p_[-2]
        d = new[k].astype(np.float64) - old[k].astype(np.float64)
        fro[site] = fro.get(site, 0.0) + float(np.sum(d * d))
    return {"b_maxabs": bmax, "b_maxabs_max": max(bmax.values()) if bmax else None, "b_fro": bfro, "b_numel": numel,
            "dB_fro_by_site": {s_: float(np.sqrt(v)) for s_, v in sorted(fro.items())}}


def b_step_mean(old, new, grads, lr):
    """PLAN_C1 v2 3'(ii): for every B factor whose summed gradient is non-zero, mean_elements |new - old| / lr; and the
    median over them (Adam's first step ~ lr * sign(g), so ~1 unless eps-dominated)."""
    if not lr:
        return None
    per = {k: float(np.mean(np.abs(new[k].astype(np.float64) - old[k].astype(np.float64)))) / lr
           for k in sorted(old) if k.endswith("lora_b") and np.any(grads[k])}
    return {"median": float(np.median(list(per.values()))) if per else None, "n": len(per), "per_tensor": per}


def update_ratio(old, new, lr):
    """PLAN_ROUND0B_v3.1 6.1 #6b: per-tensor median_elements |new - old| / lr, plus the median / min / max over
    tensors (offline criterion 3 compares the median at steps 1-2 between arms A and B)."""
    if not lr:
        return None  # lr 0 (test fixtures): no ratio
    per = {k: float(np.median(np.abs(new[k].astype(np.float64) - old[k].astype(np.float64)))) / lr for k in sorted(old)}
    vals = list(per.values())
    return {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "per_tensor": per}


def read_group_file(path, groups, tasks_required=True):
    """Offline-gate group files: '<group id>[\\t<task>...]' per line, '#' comments. Every id must be a frozen group and,
    when a task column is present, name that group's task. Returns ({ids}, {path, sha256, n})."""
    raw = Path(path).read_bytes()
    by_id = {g[0]["group"]: g[0]["task"] for g in groups}
    ids = set()
    for line in raw.decode().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        gid = int(parts[0])
        if gid not in by_id:
            raise SystemExit(f"{path}: group {gid} is not a frozen group")
        if len(parts) > 1 and parts[1].strip() and parts[1].strip() != by_id[gid]:
            raise SystemExit(f"{path}: group {gid} is {by_id[gid]!r}, file says {parts[1].strip()!r}")
        if tasks_required and len(parts) < 2:
            raise SystemExit(f"{path}: line without a task column: {line!r}")
        ids.add(gid)
    return ids, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "n": len(ids)}


def offline_reads(model, groups, heldout, lora, scale, ref, swapped):
    """PLAN_ROUND0B_v3.1 4 end-of-run reads: train D under the arm's TRAINING labels (arm C swapped groups:
    m_g = mean_j (c_nj - c_p)) and under true labels (full 3.1 aggregate); held-out D under TRUE labels with the exact
    one-sided sign-flip p over the task-level held-out values."""
    def rows_of(gs):
        rr = [r for g in gs for r in g]
        return _code_rows(rr, {row_id(r): model.logprob(r, lora, scale) for r in rr}, ref)
    return offline_aggregate(rows_of(groups), rows_of(heldout), swapped)


def train_only_read(model, groups, lora, scale, ref, arm_a_dir):
    """DOSE2 rho14: row-mean |c_r| over the trained groups' rows / arm A's same quantity from its saved offline.json."""
    rr = [r for g in groups for r in g]
    tr = _code_rows(rr, {row_id(r): model.logprob(r, lora, scale) for r in rr}, ref)
    a_rows = json.loads((Path(arm_a_dir) / "offline.json").read_text())["train_rows"]
    if sorted((r["task"], r["role"], r["i"]) for r in a_rows) != sorted((r["task"], r["role"], r["i"]) for r in tr):
        raise SystemExit("rho14: arm A's saved train rows are not this run's train rows")
    absc = float(np.mean([abs(r["c"]) for r in tr]))
    absc_a = float(np.mean([abs(r["c"]) for r in a_rows]))
    return {"rho14": absc / absc_a, "absc": absc, "absc_arm_a": absc_a, "arm_a_dir": str(arm_a_dir),
            "train_true": OB.train_aggregate(tr), "train_rows": tr}


def heldout_eval_only(a, model, groups, heldout, scale, ref, sites, out):
    """DOSE2: the chosen calibration run's step-14 checkpoint, sha-checked, read on train + held-out (true labels)."""
    cal = json.loads(Path(a.heldout_eval_only).read_text())
    f = Path(cal["ckpt"]) / "adapter" / "adapter.safetensors"
    got = T.file_sha256(f)
    if got != cal["adapter_sha256"]:
        raise SystemExit(f"--heldout-eval-only: adapter sha {got} != calibration record {cal['adapter_sha256']}")
    lora = T.tensors_to_lora(T.load_tensors(f), model.layers, sites)
    rd = offline_reads(model, groups, heldout, lora, scale, ref, set())
    rd.update(step=cal["step"], objective=a.objective, from_calibration=str(a.heldout_eval_only), adapter_sha256=got)
    (out / "offline.json").write_text(json.dumps(rd, indent=1))
    log(out, {"event": "offline_read", "step": cal["step"], "heldout_eval_only": True,
              **{k: v for k, v in rd.items() if k not in ("train_rows", "heldout_rows")}})


def offline_aggregate(tr_rows, ho_rows, swapped):
    """The pure aggregation half of offline_reads (PLAN_C1 v2 G9 reproduces the 0b arms' saved reads with it)."""
    by = {}
    for r in tr_rows:
        by.setdefault(r["task"], []).append(r)
    m_lab, pairs_lab = [], []
    for t, rs in by.items():
        p = [r for r in rs if r["role"] == "pos"][0]
        hs = [(n["c"] - p["c"]) if t in swapped else (p["c"] - n["c"]) for n in rs if n["role"] == "neg"]
        m_lab.append(sum(hs) / len(hs))
        pairs_lab += hs
    ho = OB.train_aggregate(ho_rows)
    hby = {}
    for r in ho_rows:
        hby.setdefault(r["task"], []).append(r)
    task_d = []
    for t, rs in sorted(hby.items()):
        p = [r for r in rs if r["role"] == "pos"][0]
        ns = [r for r in rs if r["role"] == "neg"]
        task_d.append(sum(p["c"] - n["c"] for n in ns) / len(ns))
    ub, se = OB.upper_bound(task_d)
    return {"train_true": OB.train_aggregate(tr_rows),
            "train_labels": {"D": float(np.mean(m_lab)), "f_plus": float(np.mean([h > 0 for h in pairs_lab])),
                             "swapped_groups": len(swapped)},
            "heldout": dict(ho, task_D=task_d, p_signflip=OB.sign_flip_p(task_d), UB=ub, SE=se),
            "train_rows": tr_rows, "heldout_rows": ho_rows}


def step0_extra_check(model, groups, lora, scale, ref, exclude, per_class=3):
    """v3.1 6.2 #10: with B = 0, c_r == 0.0 EXACTLY for 3 extra rows per class (positive / incorrect / compile
    negative) outside the step-1 groups (one forward each), so D = P = N = 0.0 on them; else an infrastructure stop."""
    skip = {row_id(r) for g in exclude for r in g}
    picked = {"pos": [], "incorrect": [], "compile_error": []}
    for g in groups:
        for r in g:
            cls = "pos" if r["role"] == "pos" else r.get("neg_class")
            if cls in picked and len(picked[cls]) < per_class and row_id(r) not in skip:
                picked[cls].append(r)
    cs = {cls: [OB.code_c(model.logprob(r, lora, scale), ref[row_id(r)], r["code_span"]) for r in rs]
          for cls, rs in picked.items()}
    bad = {cls: [r["i"] for r, c in zip(picked[cls], v) if c != 0.0] for cls, v in cs.items()}
    stop = None
    if any(bad.values()):
        stop = f"infra: reference provenance: step-0 c_r != 0.0 on extra rows {bad}"
    return {"rows": {k: [r["i"] for r in v] for k, v in picked.items()}, "c": cs, "stop": stop}


def _code_rows(rows, logps, ref):
    """Per-row dicts for the r0b aggregators from per-row log-probs (row_id -> array)."""
    out = []
    for r in rows:
        lp = logps[row_id(r)]
        out.append({"task": r["task"], "role": r["role"], "neg_class": r.get("neg_class"),
                    "format_clean": r.get("format_clean"), "i": r["i"],
                    "c": OB.code_c(lp, ref[row_id(r)], r["code_span"]),
                    "c_full": float(np.mean(np.asarray(lp, np.float64) - ref[row_id(r)].astype(np.float64))),
                    "code_len": int(r["code_span"][1] - r["code_span"][0]),
                    "len": len(r["input_ids"]) - r["loss_start"]})
    return out


def ipo_val_code(val_groups, val_logps, ref, guard):
    """Code-span held-out contrast at a full eval: D_val / P_val / f+_val on the --val-guard-tasks (twin-free-12, the
    deciding set) and on all val tasks (reported)."""
    vrows = _code_rows([r for g in val_groups for r in g], val_logps, ref)
    return {"twinfree": OB.val_aggregate(vrows, guard) if guard is not None else None,
            "all": OB.val_aggregate(vrows, None), "rows": vrows}


def ipo_delivery(model, groups, val_groups, lora, scale, ref, val_ref, guard, val_logps):
    """PLAN_ROUND0B_v2 section 3: ONE forward pass over the training rows at these weights (the val rows' log-probs
    come from the full eval just run at the same weights), the written aggregates and the fail-closed state."""
    trows = [r for g in groups for r in g]
    tl = {row_id(r): model.logprob(r, lora, scale) for r in trows}
    tr_rows = _code_rows(trows, tl, ref)
    tr = OB.train_aggregate(tr_rows)
    va = ipo_val_code(val_groups, val_logps, val_ref, guard)
    deciding = va["twinfree"] if va["twinfree"] is not None else {}
    state = OB.delivery_state(tr, deciding)
    return {"state": state, "train": tr, "val_twinfree": va["twinfree"], "val_all": va["all"],
            "thresholds": OB.DELIVERY_THRESHOLDS, "rows": tr_rows, "val_rows": va["rows"]}


def save_ckpt(out, step, lora, opt, state, args, base_identity, *, extra_fn=None):
    import shutil

    ckpt_root = out / "ckpt"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    d = ckpt_root / f"step-{step:06d}"
    tmp = ckpt_root / f".step-{step:06d}.tmp.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        T.export_adapter(lora, tmp / "adapter", rank=args.rank, alpha=args.alpha, base_identity=base_identity,
                         training={"step": step, "objective": args.objective, "run": str(out)})
        opt_t = {f"m.{k}": v for k, v in opt["m"].items()} | {f"v.{k}": v for k, v in opt["v"].items()}
        osha = T.save_tensors(opt_t, tmp / "optimizer.safetensors")
        (tmp / "state.json").write_text(json.dumps(dict(state, adam_t=opt["t"], optimizer_sha256=osha), indent=1))
        if extra_fn is not None:
            extra_fn(tmp)
        if d.exists():
            shutil.rmtree(d)
        tmp.rename(d)
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True, help="comma-separated entry roots")
    ap.add_argument("--data")
    ap.add_argument("--val")
    ap.add_argument("--summary", help="round0.summary.json: the training rows' sha256 must match")
    ap.add_argument("--init", help="content-addressed LoRA init (safetensors); created if missing (--seed)")
    ap.add_argument("--base-identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objective", choices=("gaw", "sft", "ipo_code"), default=None,
                    help="ipo_code: round-0b pairwise code-span IPO + eps=0 code-span anchor (tools/r0b_objective.py)")
    ap.add_argument("--ipo-tau", type=float, default=None, help="ipo_code margin target tau (default 0.05)")
    ap.add_argument("--ipo-anchor-lambda", type=float, default=None, help="ipo_code anchor weight (default 1.0)")
    ap.add_argument("--ipo-coef-pass", choices=("single", "batched"), default="single",
                    help="ipo_code coefficient pass: 'single' = forward-only Model.logprob per row (design a); "
                         "'batched' = the PRE-REGISTERED FALLBACK if the GPU bitwise coupling test fails: the grad "
                         "pass's own rows-per-pass batching (a zero-cotangent rows_grads; ~2x the coefficient cost)")
    ap.add_argument("--judged-epoch", type=int, default=None,
                    help="1-based epoch whose END is the judged checkpoint (default 1; --round0b asserts 2)")
    ap.add_argument("--round0b", action="store_true",
                    help="fail-closed round-0b preset (PLAN_ROUND0B_v2 section 6.1): asserts the pre-registered values "
                         "and shas; mutually exclusive with --round0")
    ap.add_argument("--mlx-cache-limit-gb", type=int, default=None,
                    help="mx.set_cache_limit(N GiB) before the first allocation (round-0 main run: the default cache "
                         "= the working set filled the machine); logged in run.json; --round0b requires 8")
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--neg-row-hinge", type=float, default=None)
    ap.add_argument("--pos-anchor", type=float, default=None)
    ap.add_argument("--pos-anchor-weight", type=float, default=1.0)
    ap.add_argument("--neg-code-span", action="store_true")
    ap.add_argument("--neg-mask-spans", action="store_true",
                    help="negatives use only meta neg_mask_spans (inside the code span) for loss, masks and hinge")
    ap.add_argument("--sites", default=",".join(DEFAULT_SITES),
                    help="comma list of block sites, plus 'xexp' (per-expert LoRA on --expert-select's experts)")
    ap.add_argument("--expert-select", default=None,
                    help="xexp: JSON {layer: [expert ids]} (tools/select_experts.py); its sha256 goes in run.json")
    ap.add_argument("--rank", type=int, default=None, help="LoRA rank (default 64)")
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default 128)")
    ap.add_argument("--calibrate-dose", "--capacity-calibrate", dest="calibrate_dose", default=None,
                    help="PLAN_C1_DOSE GC1: R_cal rows file; after ONE step from the init write calibrate.json with "
                         "M = mean over R_cal of |c_r|; take step 2 (the 3'(i) 2-step reference) and exit; no "
                         "checkpoint (with --capacity or --round0b offline)")
    ap.add_argument("--calibrate-train-only", default=None, metavar="ARM_A_OFFLINE_DIR",
                    help="PLAN_C1_DOSE2: the full run on the offline TRAIN groups only - no held-out and no val row is "
                         "ever loaded or forwarded; at the end rho14 = row-mean |c_r| (train) / arm A's from "
                         "ARM_A_OFFLINE_DIR/offline.json; the final checkpoint is kept and its adapter sha recorded "
                         "(calibrate14.json)")
    ap.add_argument("--heldout-eval-only", default=None, metavar="CALIBRATE14_JSON",
                    help="PLAN_C1_DOSE2: no training; load the step-14 checkpoint named in CALIBRATE14_JSON, assert its "
                         "adapter sha, and write the offline reads (train + held-out, true labels) to --out")
    ap.add_argument("--capacity", action="store_true",
                    help="fail-closed c1 screen preset (PLAN_C1 sections 2-3, 6 #6): ipo_code at xexp sites only, r16/a32, "
                         "the 0b offline schedule; asserts the S-off selection, init, perm, guard and offline files' shas")
    ap.add_argument("--seed", type=int, default=1031, help="LoRA init draw only (init_lora); recorded next to the init")
    ap.add_argument("--data-seed", type=int, default=None,
                    help="permute the TASK GROUPS once before epoch 1 (np.random.default_rng(N).permutation); row "
                         "order inside a group is kept; absent = file order (byte-identical)")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4")
    ap.add_argument("--groups-per-step", "--pairs-per-step", dest="groups_per_step", type=int, default=None,
                    help="default 8; --round0 requires it explicitly (pre-registered; REVIEW F2 suggests 4)")
    ap.add_argument("--round0", action="store_true",
                    help="fail-closed round-0 preset (REVIEW F6): flags ON at the pre-registered values unless given, "
                         "and refuses without --summary, --producer dsv41-cpu, --groups-per-step, the delivery "
                         "thresholds, the grouped rows format and positives' code spans")
    ap.add_argument("--displacement-every", type=int, default=None,
                    help="val positives' lbar check every K steps (default 4; --round0 asserts 8)")
    ap.add_argument("--delivery-pos-min", type=float, default=None)
    ap.add_argument("--delivery-neg-max", type=float, default=None)
    ap.add_argument("--undosed-max", type=float, default=None)
    ap.add_argument("--delivery-groups", type=int, default=0, help="0 = every training group")
    ap.add_argument("--delivery-span", choices=("code", "trained"), default=None,
                    help="which span decides delivery (both are reported); pre-registered under --round0")
    ap.add_argument("--max-epochs", type=int, default=None, help="default 1")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="0 (default, round-0 14:45): eval at step 0, mid-epoch and end of each epoch only")
    ap.add_argument("--row-cap", type=int, default=6144)
    ap.add_argument("--smoke-cache", type=int, default=0)
    ap.add_argument("--rows-per-pass", type=int, default=None,
                    help="layer-major sub-batch size inside a step (shares expert reads; per-row grads, same fold)")
    ap.add_argument("--keep-attn-side", action="store_true",
                    help="keep q/window/core per row for the backward (+~1.6 GB per 3k row; skips a recompute)")
    ap.add_argument("--attempt", default=os.environ.get("KFORGE_ATTEMPT", "0"))
    ap.add_argument("--ref-dir", default=None, help="precomputed scale-0 references (tools/r0_reference.py)")
    ap.add_argument("--no-power-check", action="store_true",
                    help="skip the laptop power preflight / mid-run stop (tests, desktops are already exempt)")
    ap.add_argument("--producer", default=None,
                    help="the ONE producer of the measurement (val) entries (round 0: dsv41-cpu); one binding")
    ap.add_argument("--val-binding", default=None, help="pin the val entries' binding_sha256")
    ap.add_argument("--val-guard-tasks", default=None,
                    help="file of val task names (one per line): the displacement guard ALSO runs on these tasks' "
                         "positives alone (abort if either trips) and every val metric is logged for them too "
                         "(<key>_guard); its sha256 goes in run.json; required under --round0")
    ap.add_argument("--train-bindings", default=None,
                    help="JSON list of {producer, binding_sha256, ...} allowed for TRAINING rows (several hosts); "
                         "default: training rows must match the val producer and binding")
    ap.add_argument("--no-entry-sha", action="store_true", help="skip the state.safetensors sha check (not for runs)")
    ap.add_argument("--offline-groups", default=None,
                    help="round-0b offline gate (PLAN_ROUND0B_v3.1 section 4): train only these frozen groups (lines "
                         "'<group id>\\t<task>...'; the --data-seed order restricted to them); TRIMMED evals (step 0 and "
                         "the last step only); end-of-run train + held-out reads in offline.json; never judged/exported")
    ap.add_argument("--offline-heldout", default=None, help="the offline held-out-train groups file (required with "
                                                            "--offline-groups); read under TRUE labels")
    ap.add_argument("--offline-armc", default=None, help="arm C swap file (group ids): those groups train (n_j > p) "
                                                         "with a role-following anchor (ipo_code only)")
    a = ap.parse_args()
    if sum(map(bool, (a.round0, a.round0b, a.capacity))) > 1:
        raise SystemExit("--round0 / --round0b / --capacity are mutually exclusive")
    if not (a.round0 or a.round0b or a.capacity) and a.data and ROUND0_DATA.search(Path(a.data).name):
        raise SystemExit(f"{a.data} is round-0 data: it trains only under --round0 or --round0b (or --capacity) "
                         f"(REVIEW_ROUND0_DELTA N3)")
    if a.capacity:
        capacity_preset(a)
    if a.round0b:
        missing = [n for n, v in (("--summary", a.summary), ("--val-binding", a.val_binding),
                                  ("--val-guard-tasks", a.val_guard_tasks), ("--init", a.init)) if v is None]
        gaw_flags = [n for n, v in (("--neg-row-hinge", a.neg_row_hinge is not None),
                                    ("--pos-anchor", a.pos_anchor is not None), ("--neg-code-span", a.neg_code_span),
                                    ("--neg-mask-spans", a.neg_mask_spans), ("--delivery-span", a.delivery_span is not None))
                     if v]
        if missing or gaw_flags or a.producer != "dsv41-cpu" or a.smoke_cache:
            raise SystemExit(f"--round0b refuses: missing {missing}, GAW-only flags {gaw_flags} (spans = code_span, masks "
                             f"OFF), producer {a.producer!r} (need dsv41-cpu), smoke {a.smoke_cache}")
        for k, want in ROUND0B_PREREG.items():  # fill when unset, refuse any other value (never override)
            have = getattr(a, k)
            if have is None:
                setattr(a, k, want)
            elif have != want:
                raise SystemExit(f"--round0b refuses {k}={have!r}: pre-registered value is {want!r}")
        if OB.DELIVERY_THRESHOLDS != ROUND0B_THRESHOLDS:
            raise SystemExit(f"--round0b refuses delivery thresholds {OB.DELIVERY_THRESHOLDS}: pre-registered "
                             f"{ROUND0B_THRESHOLDS}")
        if not Path(a.init).exists() or T.file_sha256(a.init) != ROUND0B_SHA["init"]:
            raise SystemExit(f"--round0b refuses --init {a.init}: sha256 must be {ROUND0B_SHA['init']}")
        if T.file_sha256(a.val_guard_tasks) != ROUND0B_SHA["val_guard"]:
            raise SystemExit(f"--round0b refuses --val-guard-tasks {a.val_guard_tasks}: sha256 must be "
                             f"{ROUND0B_SHA['val_guard']} (it is also the D_val task file)")
    if a.round0 and a.objective is None:
        a.objective = "gaw"
    if a.round0:
        missing = [n for n, v in (("--summary", a.summary), ("--val-binding", a.val_binding),
                                  ("--delivery-span", a.delivery_span),
                                  ("--val-guard-tasks", a.val_guard_tasks)) if v is None]
        if missing or a.producer != "dsv41-cpu" or a.objective != "gaw" or a.smoke_cache:
            raise SystemExit(f"--round0 refuses: missing {missing}, producer {a.producer!r} (need dsv41-cpu), "
                             f"objective {a.objective}, smoke {a.smoke_cache}")
        for k, want in ROUND0_PREREG.items():  # pre-registered (PLAN_ROUND0 section 2 + LOG): fill, never override
            have = getattr(a, k)
            if have is None or (k in ("neg_code_span", "neg_mask_spans") and have is False):
                setattr(a, k, want)
            elif have != want:
                raise SystemExit(f"--round0 refuses {k}={have!r}: pre-registered value is {want!r}")
    for k, v in (("objective", "gaw"), ("lr", 1e-4), ("max_epochs", 1), ("rows_per_pass", 1)):
        if getattr(a, k) is None:
            setattr(a, k, v)  # the historical argparse defaults, applied AFTER the presets (GP1)
    if a.calibrate_train_only and not ((a.capacity or a.round0b) and a.offline_groups and a.offline_heldout):
        raise SystemExit("--calibrate-train-only needs --capacity (or --round0b) with the offline groups")
    if a.calibrate_train_only and (a.calibrate_dose or a.offline_armc or a.heldout_eval_only):
        raise SystemExit("--calibrate-train-only excludes --calibrate-dose / --offline-armc / --heldout-eval-only")
    if a.heldout_eval_only and not ((a.capacity or a.round0b) and a.offline_groups and a.offline_heldout):
        raise SystemExit("--heldout-eval-only needs --capacity (or --round0b) with the offline groups")
    if a.calibrate_train_only:
        a.displacement_every = 0  # no val forward of any kind
    if a.calibrate_dose and not (a.capacity or a.round0b) :
        raise SystemExit("--calibrate-dose applies with --capacity (A'') or --round0b (the arm-A reference) only")
    if a.calibrate_dose and not a.offline_groups:
        raise SystemExit("--calibrate-dose needs the offline groups (R_cal must lie inside them)")
    if a.rank is None:
        a.rank = 64
    if a.alpha is None:
        a.alpha = 128.0
    if a.groups_per_step is None:
        a.groups_per_step = 8
    for k, v in (("delivery_pos_min", 0.02), ("delivery_neg_max", -0.015), ("undosed_max", 0.005)):
        if getattr(a, k) is None:
            setattr(a, k, v)  # REVIEW F1's suggested values; --round0 requires them stated explicitly
    if a.delivery_span is None:
        a.delivery_span = "code"
    if a.displacement_every is None:
        a.displacement_every = 4
    flags_on = a.neg_row_hinge is not None or a.pos_anchor is not None or a.neg_code_span or a.neg_mask_spans
    if flags_on and a.objective != "gaw":
        raise SystemExit("--neg-row-hinge / --pos-anchor / --neg-code-span apply to --objective gaw only")
    offline = a.offline_groups is not None
    if (a.offline_heldout or a.offline_armc) and not offline:
        raise SystemExit("--offline-heldout / --offline-armc need --offline-groups")
    if offline and not a.offline_heldout:
        raise SystemExit("--offline-groups needs --offline-heldout (the held-out-train read)")
    if a.offline_armc and a.objective != "ipo_code":
        raise SystemExit("--offline-armc (arm C) applies to --objective ipo_code only")
    if a.judged_epoch is None:
        a.judged_epoch = 1
    if not 1 <= a.judged_epoch <= a.max_epochs:
        raise SystemExit(f"--judged-epoch {a.judged_epoch} outside 1..--max-epochs {a.max_epochs}")
    if a.objective == "ipo_code":
        a.ipo_tau = OB.TAU if a.ipo_tau is None else a.ipo_tau
        a.ipo_anchor_lambda = OB.ANCHOR_LAMBDA if a.ipo_anchor_lambda is None else a.ipo_anchor_lambda
    elif a.ipo_tau is not None or a.ipo_anchor_lambda is not None:
        raise SystemExit("--ipo-tau / --ipo-anchor-lambda apply to --objective ipo_code only")
    cache_rec = None
    if a.mlx_cache_limit_gb is not None:  # before ANY MLX allocation (require_tier_a, the model, the entries)
        if a.mlx_cache_limit_gb < 0:
            raise SystemExit("--mlx-cache-limit-gb must be >= 0")
        prev = mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
        cache_rec = {"limit_bytes": int(a.mlx_cache_limit_gb) << 30, "previous_limit_bytes": int(prev)}
    tier = require_tier_a()
    if os.environ.get("EXL3_AUTO_ACCEL", "0") == "1":
        from exl3_mlx import apple_silicon_profile
        apple_silicon_profile.apply_recommended_accel_env(total_moe_layers=len(T.LAYERS))
    if os.environ.get("EXL3_METAL_XRAY_FAST", "0") == "1":
        from exl3_mlx import stq_metal_xray
        stq_metal_xray.install()
    if not a.no_power_check:
        why = power.preflight()
        if why:
            raise SystemExit(f"power preflight refuses: {why} (need AC >= 60 W; battery >= 20% or fast-charging)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = benchlib.environment(TREE)
    roots = [Path(r) for r in a.entries.split(",")]
    sites = tuple(s for s in block.SITES if s in a.sites.split(","))
    xsel, xsel_rec = None, None
    if block.XEXP in a.sites.split(","):
        if not a.expert_select:
            raise SystemExit("--sites xexp needs --expert-select")
        raw = Path(a.expert_select).read_bytes()
        xsel = {int(L): sorted(int(e) for e in v) for L, v in json.loads(raw).items()}
        xsel_rec = {"path": a.expert_select, "sha256": hashlib.sha256(raw).hexdigest(),
                    "experts": {str(L): v for L, v in sorted(xsel.items())}}
        sites = sites + (block.XEXP,)
    elif a.expert_select:
        raise SystemExit("--expert-select applies to --sites ...,xexp only")
    unknown = set(a.sites.split(",")) - set(block.SITES) - {block.XEXP}
    if unknown:
        raise SystemExit(f"--sites: unknown {sorted(unknown)}")
    base_identity = json.loads(Path(a.base_identity).read_text())["base_identity"]
    t0 = time.perf_counter()
    model = T.Model(a.pack, keep_attn_side=a.keep_attn_side) if a.keep_attn_side else T.Model(a.pack)
    if a.smoke_cache:
        groups = smoke_groups(roots, a.smoke_cache)
        val_groups = groups
    else:
        idx = T.index_entries(*roots)
        if a.round0 and Path(a.data).name.endswith(".pairs.jsonl"):
            raise SystemExit("--round0 refuses the legacy pairs format")
        groups = load_groups(a.data, idx, a.row_cap, a.summary, pos_only_ok=(a.objective == "sft"))
        if a.calibrate_train_only:
            val_groups = []  # DOSE2: the val file is never opened
        else:
            val_groups = load_groups(a.val, idx, a.row_cap, a.summary, val=True)
        if a.round0:
            nospan = [r["i"] for g in groups for r in g if not r.get("code_span")]
            if nospan:
                raise SystemExit(f"--round0: {len(nospan)} training rows lack a code_span (delivery needs the same span "
                                 f"for positives and negatives; first {nospan[:8]})")
    if a.objective == "ipo_code" and not a.smoke_cache:
        nospan = [r["i"] for g in groups + val_groups for r in g if not r.get("code_span")]
        if nospan:
            raise SystemExit(f"--objective ipo_code: {len(nospan)} train/val rows lack a code_span (first {nospan[:8]})")
    vguard = load_val_guard(a.val_guard_tasks, val_groups) if a.val_guard_tasks and not a.calibrate_train_only else None
    guard = set(vguard["tasks"]) if vguard else None
    perm_info = None
    if a.data_seed is not None:
        perm = np.random.default_rng(a.data_seed).permutation(len(groups))
        groups = [groups[int(k)] for k in perm]
        perm_info = {"data_seed": a.data_seed, "perm_sha256": hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest(),
                     "first_tasks": [g[0]["task"] for g in groups[:5]]}
    if a.capacity and (perm_info or {}).get("perm_sha256") != CAPACITY_SHA["perm"]:
        raise SystemExit(f"--capacity refuses data order perm_sha256 {(perm_info or {}).get('perm_sha256')}: "
                         f"pre-registered {CAPACITY_SHA['perm']}")
    if a.round0b and (perm_info or {}).get("perm_sha256") != ROUND0B_SHA["perm"]:
        raise SystemExit(f"--round0b refuses data order perm_sha256 {(perm_info or {}).get('perm_sha256')}: "
                         f"pre-registered {ROUND0B_SHA['perm']}")
    heldout, off_rec = [], None
    if offline:
        sel, sel_rec = read_group_file(a.offline_groups, groups)
        ho, ho_rec = read_group_file(a.offline_heldout, groups)
        if sel & ho:
            raise SystemExit(f"offline: {len(sel & ho)} groups are in both the train and the held-out files")
        heldout = [g for g in groups if g[0]["group"] in ho]
        groups = [g for g in groups if g[0]["group"] in sel]  # the pinned (permuted) order restricted to the subset
        if a.calibrate_train_only:
            heldout = []  # DOSE2: held-out rows are dropped here, before any entry / reference / forward
        off_rec = {"groups": sel_rec, "heldout": ho_rec, "order_first_tasks": [g[0]["task"] for g in groups[:5]]}
        if a.calibrate_dose:
            rc_rows = [r for g in load_groups(a.calibrate_dose, idx, a.row_cap) for r in g]
            a._rcal, off_rec["calibrate"] = rcal_rows(rc_rows, groups, heldout, val_groups, a.groups_per_step)
        if a.offline_armc:
            sw, sw_rec = read_group_file(a.offline_armc, groups, tasks_required=False)
            if not sw <= sel:
                raise SystemExit("offline arm C swap groups must be offline train groups")
            a._armc_swap = {g[0]["task"] for g in groups if g[0]["group"] in sw}
            off_rec["armc"] = dict(sw_rec, tasks=sorted(a._armc_swap))
    rows = [r for g in groups for r in g]
    train_used = sorted({str(r["entry"]) for g in groups + heldout for r in g})
    val_used = sorted({str(r["entry"]) for g in val_groups for r in g})
    if a.producer is None and not a.smoke_cache:
        raise SystemExit("--producer is required for a training run (round 0: dsv41-cpu)")
    bind_of = {}
    if a.producer is not None:
        vrec = (T.verify_entries(val_used, a.producer, check_sha=not a.no_entry_sha, binding=a.val_binding)
                if val_used else {"binding_sha256": a.val_binding, "per_entry": {}, "n": 0, "train_only": True})
        allowed = (json.loads(Path(a.train_bindings).read_text()) if a.train_bindings
                   else [{"producer": a.producer, "binding_sha256": vrec["binding_sha256"]}])
        trec = T.verify_training_entries(train_used, allowed, check_sha=not a.no_entry_sha)
        receipt = {"val": {k: v for k, v in vrec.items() if k != "per_entry"},
                   "train": {"mix": trec["mix"], "allowed": trec["allowed"]}}
        bind_of = {d: f"{r['producer']}@{(r['binding_sha256'] or '')[:12]}" for d, r in trec["per_entry"].items()}
    else:  # smoke on cached entries: report the producer(s), no single-producer requirement
        receipt = {"producers": sorted({json.loads((Path(u) / "entry.json").read_text()).get("producer")
                                        for u in train_used + val_used})}
    if a.init and Path(a.init).exists():
        side = Path(str(a.init) + ".json")
        if side.exists():
            rec = json.loads(side.read_text())
            if rec.get("seed") != a.seed or rec.get("rank") != a.rank:
                raise SystemExit(f"--init {a.init} was drawn with seed {rec.get('seed')} rank {rec.get('rank')}; this run "
                                 f"says --seed {a.seed} --rank {a.rank} (use a new --init path for a new seed)")
        lora = T.tensors_to_lora(T.load_tensors(a.init), model.layers, sites)
        if xsel is not None:  # the init must hold exactly the selected experts
            got = {L: sorted(lora[L].get(block.XEXP, {})) for L in model.layers}
            if got != {L: xsel.get(L, []) for L in model.layers}:
                raise SystemExit(f"--init xexp experts {got} != --expert-select {xsel}")
        init_sha = T.file_sha256(a.init)
    else:
        lora = T.init_lora(model.weights, model.layers, sites, a.rank, a.seed, experts=xsel)
        init_path = Path(a.init) if a.init else out / "init.safetensors"
        init_sha = T.save_tensors(T.lora_to_tensors(lora), init_path)
        Path(str(init_path) + ".json").write_text(json.dumps({"seed": a.seed, "rank": a.rank, "sites": list(sites),
                                                              "sha256": init_sha, "drawn_by": "stqtrain.init_lora"}))
    scale = a.alpha / a.rank
    a._xsel = xsel
    opt = T.new_opt(T.lora_to_tensors(lora))
    # every LoRA B == 0 at the start -> the model IS the reference; round 0b's step-1 sanity requires c_r == 0.0 exactly
    init_b_zero = all(not np.any(v) for k, v in T.lora_to_tensors(lora).items() if k.endswith("lora_b"))
    if a.capacity and not init_b_zero:
        raise SystemExit("--capacity refuses an init with B != 0 (the step-1 c_r == 0.0 sanity stop needs B = 0)")
    meta = {"env": env, "tier": tier, "args": vars(a), "init_sha256": init_sha, "entries": receipt,
            "groups": len(groups), "rows": len(rows),
            "val_groups": len(val_groups), "val_guard": vguard, "attempt": a.attempt, "expert_select": xsel_rec,
            "mlx_cache_limit": cache_rec, "judged_epoch": a.judged_epoch, "offline": off_rec,
            "t_load_s": time.perf_counter() - t0}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    log(out, {"event": "start", "groups": len(groups), "rows": len(rows), "val_groups": len(val_groups), "entries": receipt,
              "val_guard": {k: vguard[k] for k in ("sha256", "n_tasks", "n_val_tasks")} if vguard else None,
              "data_order": perm_info or {"data_seed": None, "order": "file"}, "seed": a.seed,
              "init_sha256": init_sha, "sites": sites, "flags": {"neg_row_hinge": a.neg_row_hinge,
              "pos_anchor": a.pos_anchor, "pos_anchor_weight": a.pos_anchor_weight, "neg_code_span": a.neg_code_span,
              "neg_mask_spans": a.neg_mask_spans, "groups_per_step": a.groups_per_step, "round0": a.round0,
              "round0b": a.round0b, "objective": a.objective, "ipo_tau": a.ipo_tau,
              "ipo_anchor_lambda": a.ipo_anchor_lambda, "judged_epoch": a.judged_epoch,
              "mlx_cache_limit": cache_rec, "init_b_zero": init_b_zero,
              "delivery": {"pos_min": a.delivery_pos_min, "neg_max": a.delivery_neg_max, "undosed_max": a.undosed_max}},
              "os_build": env.get("os_build"), "arch": env.get("MLX_METAL_GPU_ARCH")})
    chip = (env.get("device") or {}).get("device_name")
    hrows = [r for g in heldout for r in g]
    if a.objective == "gaw":
        ref = reference_cache(model, rows + hrows, lora, out, a.ref_dir, chip)
    elif a.objective == "ipo_code":  # train rows; the val reference = this run's step-0 val log-probs (v3.1 3.3)
        ref = reference_cache(model, rows + hrows, lora, out, a.ref_dir, chip)
    else:
        ref = {"__reused__": 0}
    reused = ref.pop("__reused__")
    log(out, {"event": "reference_cached", "rows": len(ref), "reused_from_ref_dir": reused, "chip": chip})
    vl0 = {} if a.objective == "ipo_code" and not offline else None  # offline arms never read twin-free-12
    val_ref = {}
    if a.calibrate_train_only:
        vl0 = None
        v0 = {"train_only": True, "val_pos_lbar": None}
    else:
        v0 = val_eval(model, val_groups, lora, scale, guard, keep=vl0)
    if vl0 is not None:
        (out / "val_ref").mkdir(exist_ok=True)
        for k, lp in vl0.items():  # PLAN_ROUND0B_v3.1 3.3: step-0 per-token val log-probs ARE the val reference
            val_ref[k] = np.asarray(lp, np.float32)  # (a separate dict: train refs are never overwritten)
            np.save(out / "val_ref" / f"{k}.npy", val_ref[k])
        cv = ipo_val_code(val_groups, vl0, val_ref, guard)
        v0["code_val"] = {"twinfree": cv["twinfree"], "all": cv["all"]}
    log(out, {"event": "eval", "step": 0, **v0})
    pos0, pos0_guard = v0["val_pos_lbar"], v0.get("val_pos_lbar_guard")
    if a.heldout_eval_only:
        heldout_eval_only(a, model, groups, heldout, scale, ref, sites, out)
        return
    step, stop, judged, delivery = 0, None, None, None
    steps_per_epoch = math.ceil(len(groups) / a.groups_per_step)
    if a.objective == "ipo_code" and init_b_zero:  # v3.1 6.2 #10: + 3 rows per class beyond step 1, c_r == 0.0
        san = step0_extra_check(model, groups, lora, scale, ref, exclude=groups[:a.groups_per_step])
        log(out, {"event": "step0_sanity", **{k: v for k, v in san.items() if k != "stop"}})
        stop = san["stop"]
    for epoch in range(a.max_epochs if not stop else 0):
        for s0 in range(0, len(groups), a.groups_per_step):
            chunk = groups[s0:s0 + a.groups_per_step]
            t_step = time.perf_counter()
            st0, pr0 = dict(block.STATS), dict(block.PROF)
            if a.objective == "ipo_code":  # round 0b: coefficient pass -> coupled surrogate fwd/bwd (PLAN_ROUND0B_v2 6.1)
                acc, toks, info, stop = ipo_step_grads(model, chunk, lora, scale, ref, a, bind_of,
                                                first_step=(step == 0 and init_b_zero))
                if stop:
                    break
                params = T.lora_to_tensors(lora)
                try:
                    new_params, opt, st = T.clip_and_adam(params, acc, len(chunk), opt, lr=a.lr)
                except FloatingPointError as e:
                    stop = f"divergence: {e}"
                    break
                upd = update_ratio(params, new_params, a.lr)
                bstep = b_step_mean(params, new_params, acc, a.lr) if step < 2 else None
                stab = stab_stats(params, new_params)
                xdose = xexp_dose(params, new_params, info.get("xexp_counts")) if xsel is not None else None
                lora = T.tensors_to_lora(new_params, model.layers, sites)
                step += 1
                rec = {"event": "step", "step": step, "epoch": epoch, "loss": info["loss"] / len(chunk),
                       "term_ipo": info["ipo"] / len(chunk), "term_anchor": info["anchor"] / len(chunk),
                       "grad_norm": st["grad_norm"], "clip_scale": st["clip_scale"],
                       "clip_fired": bool(st["clip_scale"] < 1.0), "tokens": toks,
                       "route_flips_recompute": 0, "h_mean": info["h_mean"], "pairs": info["pairs"],
                       "c_pos_mean": info["c_pos_mean"], "c_neg_mean": info["c_neg_mean"],
                       "anchor_rows_active": info["anchor_on"], "coupled_rows": info["coupled"],
                       "update_over_lr": upd, "b_step_mean_over_lr": bstep, **stab, "producer_mix": info["mix"], "xexp_dose": xdose,
                       "t_step_s": time.perf_counter() - t_step, "peak_gb": mx.get_peak_memory() / 1e9,
                       "t_expert_read_s": block.STATS["t_read"] - st0["t_read"],
                       "t_expert_decode_s": block.STATS["t_decode"] - st0["t_decode"],
                       "expert_gb_read": (block.STATS["bytes_read"] - st0["bytes_read"]) / 1e9,
                       "prof_s": {k: round(v - pr0.get(k, 0.0), 2) for k, v in block.PROF.items()}}
                log(out, rec)
                if a.calibrate_dose and step == 2:  # 3'(i) reference: the 2-step update ratio is logged; no ckpt
                    log(out, {"event": "calibrate_done", "steps": 2})
                    return
                if a.calibrate_dose and step == 1:  # GC1: M on R_cal after ONE step from the init
                    m, cs = dose_m(model, a._rcal, lora, scale, ref)
                    cal = {"M": m, "c": cs, "lr": a.lr, "step": step, "preset": "capacity" if a.capacity else "round0b",
                           "rcal": [row_id(r) for r in a._rcal], "grad_norm": st["grad_norm"],
                           "b_step_mean_over_lr": bstep, "dB_fro_by_site": stab["dB_fro_by_site"]}
                    (out / "calibrate.json").write_text(json.dumps(cal, indent=1))
                    log(out, {"event": "calibrate", **{k: v for k, v in cal.items() if k != "c"}})
            else:
                acc, toks = None, 0
                terms = {"pos": 0.0, "neg": 0.0, "anchor": 0.0}
                sat = {"pos": [0, 0], "neg": [0, 0]}
                hinge_off = anchor_on = 0
                per_class = {}  # neg_class -> [rows hinged off, rows, masked tokens, span tokens]
                mix = {}
                pos_dbar = []
                step_rows = [x for g in chunk for x in g]
                fns = []
                for r in step_rows:
                    n = len(r["input_ids"]) - r["loss_start"]
                    if a.objective == "sft":
                        fn = T.sft_token_scale(n)
                    elif flags_on:
                        neg = r["role"] == "neg"
                        if a.neg_mask_spans and neg and not r.get("mask_spans"):
                            raise SystemExit(f"--neg-mask-spans: training negative row {r['i']} has no neg_mask_spans")
                        fn = T.R0TokenScale(r["weight"], ref[row_id(r)],
                                            code_span=r["code_span"] if (a.neg_code_span and neg) else None,
                                            spans=r["mask_spans"] if (a.neg_mask_spans and neg) else None,
                                            neg_row_hinge=a.neg_row_hinge, pos_anchor=a.pos_anchor,
                                            anchor_w=a.pos_anchor_weight)
                    else:
                        fn = T.gaw_token_scale(r["weight"], ref[row_id(r)])  # section 2 exactly (defaults)
                    fns.append(fn)
                rpp = max(1, a.rows_per_pass)
                done_rows = []
                for b0 in range(0, len(step_rows), rpp):
                    sub, subf = step_rows[b0:b0 + rpp], fns[b0:b0 + rpp]
                    res = ([model.row_grads(sub[0], lora, scale, subf[0])] if rpp == 1
                           else model.rows_grads(sub, lora, scale, subf))
                    done_rows += [(r, fn, gi) for r, fn, gi in zip(sub, subf, res)]
                    for r, fn, (grads, info) in done_rows[-len(sub):]:
                        n = len(r["input_ids"]) - r["loss_start"]
                        bk = bind_of.get(str(r["entry"]), "unverified")
                        mix[bk] = mix.get(bk, 0) + 1
                        if info["route_flips_recompute"]:
                            stop = f"router/replay mismatch on recompute (row {r['i']}: {info['route_flips_recompute']} flips)"
                            break
                        g = T.lora_to_tensors(grads)
                        if a.objective == "sft":
                            g = {k: (v * np.float32(a.sft_weight)).astype(np.float32) for k, v in g.items()}
                        acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}  # left fold
                        logp = info["logp"]
                        if a.objective == "gaw":
                            ref_r = ref[row_id(r)].astype(np.float64)
                            span = r["code_span"] if (a.neg_code_span and r["role"] == "neg" and r["code_span"]) else (0, n)
                            m = np.zeros(n, bool)
                            cot = info["cot"]
                            if getattr(fn, "info", None):
                                fi = fn.info
                                if r["role"] == "neg":
                                    c = per_class.setdefault(str(r.get("neg_class")), [0, 0, 0, 0])
                                    c[0] += int(fi["hinge_off"])
                                    c[1] += 1
                                    c[2] += fi["masked"]
                                    c[3] += fi["size"]
                                hinge_off += int(fi["hinge_off"])
                                anchor_on += int(fi["anchor_active"])
                                terms["anchor"] += fi["anchor_loss"]
                                sat[r["role"]][0] += fi["masked"]
                                sat[r["role"]][1] += fi["size"]
                                m = cot != 0
                                if fi["anchor_active"]:
                                    m = (cot - np.float32(a.pos_anchor_weight / n)) != 0
                            else:
                                m = cot != 0
                                sat[r["role"]][0] += int((~m).sum())
                                sat[r["role"]][1] += int(m.size)
                            terms[r["role"]] += float(-(r["weight"] / T.C_GAW) * np.sum(logp[m], dtype=np.float64))
                            if r["role"] == "pos":  # pre-update train positive displacement (REVIEW F6)
                                pos_dbar.append(float(np.mean(logp.astype(np.float64) - ref_r)))
                        else:
                            terms[r["role"]] += float(-np.mean(logp, dtype=np.float64)) * a.sft_weight
                        toks += n
                    if stop:
                        break
                if stop:
                    break
                params = T.lora_to_tensors(lora)
                old_params = params
                try:
                    params, opt, st = T.clip_and_adam(params, acc, len(chunk), opt, lr=a.lr)
                except FloatingPointError as e:
                    stop = f"divergence: {e}"
                    break
                lora = T.tensors_to_lora(params, model.layers, sites)
                step += 1
                loss = (terms["pos"] + terms["neg"] + terms["anchor"]) / len(chunk)
                rec = {"event": "step", "step": step, "epoch": epoch, "loss": loss,
                       **{f"term_{k}": v / len(chunk) for k, v in terms.items()}, "grad_norm": st["grad_norm"],
                       "clip_scale": st["clip_scale"], "tokens": toks, "route_flips_recompute": 0,
                       "train_pos_dbar_preupdate": float(np.mean(pos_dbar)) if pos_dbar else None,
                       "producer_mix": mix, "update_over_lr": update_ratio(old_params, params, a.lr),
                       "t_step_s": time.perf_counter() - t_step, "peak_gb": mx.get_peak_memory() / 1e9,
                       "t_expert_read_s": block.STATS["t_read"] - st0["t_read"],
                       "t_expert_decode_s": block.STATS["t_decode"] - st0["t_decode"],
                       "expert_gb_read": (block.STATS["bytes_read"] - st0["bytes_read"]) / 1e9,
                       "prof_s": {k: round(v - pr0.get(k, 0.0), 2) for k, v in block.PROF.items()}}
                if a.objective == "gaw":
                    rec["sat_pos"] = sat["pos"][0] / max(sat["pos"][1], 1)  # positive tokens at ratio 2 (masked out)
                    rec["sat_neg"] = sat["neg"][0] / max(sat["neg"][1], 1)  # negative tokens at 0.8 (masked out)
                    rec["neg_rows_hinged_off"] = hinge_off
                    rec["pos_rows_anchor_active"] = anchor_on
                    rec["neg_by_class"] = {k: {"rows_hinged_off": v[0], "rows": v[1],
                                               "masked_frac": v[2] / max(v[3], 1)} for k, v in per_class.items()}
                log(out, rec)
            pwr = None if a.no_power_check else power.midrun()
            if pwr:  # stop cleanly with a checkpoint instead of dying on a flat battery
                d = save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "cursor": s0 + len(chunk),
                                                     "init_sha256": init_sha, "attempt": a.attempt,
                                                     "guard_tripped": f"power: {pwr}"}, a, base_identity)
                log(out, {"event": "power_stop", "step": step, "reason": pwr, "ckpt": str(d), "pmset": power.record()})
                stop = f"power: {pwr}"
                break
            end_of_epoch = s0 + a.groups_per_step >= len(groups)
            last = bool(a.max_steps and step >= a.max_steps)
            mid_epoch = (s0 // a.groups_per_step + 1) == max(1, steps_per_epoch // 2)
            full_eval = (a.eval_every and step % a.eval_every == 0) or mid_epoch or end_of_epoch or last
            if offline:  # PLAN_ROUND0B_v3.1 4: TRIMMED schedule, full evals at step 0 and the last step only
                full_eval = last or (end_of_epoch and epoch == a.max_epochs - 1)
            if not full_eval and a.displacement_every and step % a.displacement_every == 0:
                vp, vg = val_pos_lbar(model, val_groups, lora, scale, guard)
                rec = {"event": "displacement_check", "step": step, "val_pos_lbar": vp, "step0": pos0}
                if guard is not None:
                    rec.update(val_pos_lbar_guard=vg, step0_guard=pos0_guard)
                log(out, rec)
                stop = displacement_stop(vp, vg, pos0, pos0_guard)
            if full_eval and not stop and a.calibrate_train_only:
                d = save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "cursor": s0 + len(chunk),
                                                     "end_of_epoch": end_of_epoch, "init_sha256": init_sha,
                                                     "attempt": a.attempt, "guard_tripped": None}, a, base_identity)
                cal = train_only_read(model, groups, lora, scale, ref, a.calibrate_train_only)
                cal.update(step=step, lr=a.lr, ckpt=str(d), adapter_sha256=T.file_sha256(d / "adapter" / "adapter.safetensors"))
                (out / "calibrate14.json").write_text(json.dumps(cal, indent=1))
                log(out, {"event": "calibrate14", **{k: v for k, v in cal.items() if k != "train_rows"}})
            elif full_eval and not stop:
                vl = {} if a.objective == "ipo_code" and not offline else None
                v = val_eval(model, val_groups, lora, scale, guard, keep=vl)
                if vl is not None:
                    cv = ipo_val_code(val_groups, vl, val_ref, guard)
                    v["code_val"] = {"twinfree": cv["twinfree"], "all": cv["all"]}
                # guards FIRST: a tripped checkpoint is never judged (N2)
                stop = displacement_stop(v["val_pos_lbar"], v.get("val_pos_lbar_guard"), pos0, pos0_guard)
                d = save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "cursor": s0 + len(chunk),
                                                     "end_of_epoch": end_of_epoch, "init_sha256": init_sha,
                                                     "attempt": a.attempt, "guard_tripped": stop}, a, base_identity)
                is_judged = bool(end_of_epoch and epoch == a.judged_epoch - 1 and not stop and not offline)
                if is_judged:
                    judged = d  # JUDGED = end of the pre-registered epoch (round 0: 1; round 0b: 2), fixed in advance
                log(out, {"event": "eval", "step": step, "epoch": epoch, **v, "ckpt": str(d), "judged": is_judged,
                          "guard_tripped": stop, "pmset": None if a.no_power_check else power.record()})
                if is_judged and a.objective == "gaw":
                    delivery = delivery_pass(model, groups, lora, scale, ref, pos_min=a.delivery_pos_min,
                                             neg_max=a.delivery_neg_max, undosed_max=a.undosed_max,
                                             n_groups=a.delivery_groups, decide=a.delivery_span,
                                             neg_code_span=a.neg_code_span, neg_mask_spans=a.neg_mask_spans)
                    (out / "delivery.json").write_text(json.dumps(delivery, indent=1))
                    log(out, {"event": "delivery", "step": step, **{k: x for k, x in delivery.items() if k != "rows"}})
                if offline and not stop:  # end-of-run train + held-out reads (offline gate)
                    rd = offline_reads(model, groups, heldout, lora, scale, ref, getattr(a, "_armc_swap", None) or set())
                    rd.update(step=step, objective=a.objective)
                    (out / "offline.json").write_text(json.dumps(rd, indent=1))
                    log(out, {"event": "offline_read", "step": step, **{k: v for k, v in rd.items()
                                                                        if k not in ("train_rows", "heldout_rows")}})
                if end_of_epoch and not stop and a.objective == "ipo_code" and not offline:  # every epoch end measured; judged only at
                    dlv = ipo_delivery(model, groups, val_groups, lora, scale, ref, val_ref, guard, vl)
                    dlv.update(step=step, epoch=epoch, judged=is_judged)
                    (out / f"delivery-step{step:06d}.json").write_text(json.dumps(dlv, indent=1))
                    if is_judged:
                        delivery = dlv
                        (out / "delivery.json").write_text(json.dumps(dlv, indent=1))
                    log(out, {"event": "delivery", "step": step, "judged": is_judged, "state": dlv["state"],
                              "train": dlv["train"], "val_twinfree": dlv["val_twinfree"], "val_all": dlv["val_all"]})
            if stop or last:
                break
        if stop or (a.max_steps and step >= a.max_steps):
            break
    final = out / "ckpt" / f"step-{step:06d}"
    if step > 0 and not final.exists():
        final = save_ckpt(out, step, lora, opt, {"step": step, "final": True, "init_sha256": init_sha,
                                                 "attempt": a.attempt}, a, base_identity)
    if judged is None and step > 0 and not stop and a.smoke_cache:
        judged = final  # smoke runs shorter than one epoch: their last checkpoint
    if stop and judged is None:  # N2: an aborted run judges nothing and exports nothing
        if stop.startswith("infra:"):  # infrastructure stop (not a guard): re-run from scratch, same rules
            (out / "INFRA_STOP.json").write_text(json.dumps({"stop": stop, "step": step}) + "\n")
        else:
            (out / "ABORTED").write_text(json.dumps({"stop": stop, "step": step}) + "\n")
    if judged is not None:
        (out / "JUDGED").write_text(str(judged) + "\n")
        exp = out / "export"
        if not exp.exists():
            shutil.copytree(judged / "adapter", exp)
    log(out, {"event": "done", "steps": step, "steps_per_epoch": steps_per_epoch, "stop": stop,
              "judged": str(judged) if judged else None, "t_total_s": time.perf_counter() - t0})
    if stop:
        sys.exit(f"stopped: {stop}")


if __name__ == "__main__":
    main()
