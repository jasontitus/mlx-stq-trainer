#!/usr/bin/env python3
"""B20 arm trainer (kforge PLAN_B20_2026-11-04 v2, E1): LoRA on layers 21-39 of DeepSeek V4.1-Flash-1017 (STQ 1.75bpw),
trained from boundary-20 prefix-cache entries with the diff-masked code-span SFT objective `sft_diff`; layer 20 runs
frozen (the forward-only spec port: compressor -> shared kv, index keys, candidate blocks) in front of the core layers.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20-<arm> -- python tools/b20_r0_train.py \
      --pack <pack view (40 layers)> --entries <boundary-20 cache root[,root]> --data <b20 groups .rows.jsonl> \
      --arm B20-39-Q --data-sha <sha256 of the rows file> --train-bindings <json> --heldout-data <round0.rows.jsonl> \
      --heldout-groups <round0b-offline-heldout-groups.txt> [--s-ho <S_ho.json>] [--ref-dir <ref>] \
      --base-identity tools/base_identity_stq175.json --ddiff-probe <kforge>/tools/round1/ddiff_probe.py --lr 1e-4 \
      --out <run dir> [--pilot | --smoke --max-steps N] [--trim-tail] [--stream [--stream-max-wait-h 6]] [--offpath-reads]

The file name contains 'r0_train.py' on purpose: tools/run_guard.sh resolves the trainer by that pattern.
Data: round-0 GROUP format (r0_train.load_groups): one positive + exactly ONE negative per group; the positive's meta
carries code_spans_nocomment (answer-relative [a, b) list inside code_span) and stratum, the negative neg_class.
Objective sft_diff: per positive the cotangent of NLL_t is 1/|M| on M and 0 elsewhere, with
  M = (tokens of the positive's comment-free code spans) & (ddiff_probe.diff_masks(pos code ids, neg code ids, ctx=10)
      on the positive side, mapped back to supervised offsets);
negatives are never forwarded in a training step (they only define the mask); a row with empty M is refused at load.
The step is the D19 step: grads summed over the step's positives, divided by the number of groups, clip 1.0, Adam.
Pre-registered (fail closed): sites all 8 (attention + shexp) on layers 21-39, r64 / alpha 128, gps 4, rpp 2, data
seed 1031, 224 steps, ckpts 56/112/168/224, judged 112 (PLAN_B20 s14.1), lr in {1e-4, 3e-4}; init = a fresh seeded draw (B = 0, seed
1031, stqtrain.init_lora on layers 21-39) written to <out>/init.safetensors (sha in run.json), or --init with the same
layout (a second arm from the same draw). --pilot = 16 steps, ckpt + full reads at 16 (run marked PILOT).
Reads (step 0 and every ckpt -> <out>/heldout-step-NNNNNN.json): on the 40 held-out groups classic D (code_c,
task-equal, one-sided sign-flip p), D on S_ho, the style guard dP_prose / dP_code, and D_diff (ddiff_probe.pair_masks
ctx 5 + aggregate); on a fixed seeded 32-group training subset the masked-NLL mean (drop vs step 0), classic train D
and train D_diff. Log-probs come from ddiff_probe.logprobs_batched over Model.load_row (layer 20 per row, then the
core layers layer-major) after its parity check on the first batch (max abs diff vs Model.logprob <= 1e-4; else the
pass falls back to single-row Model.logprob). Step-0 reference check: B = 0 -> every held-out c == 0 and c_full == 0.

Full-run speedups (PLAN_B20 section 13; every flag defaults OFF = the section-10 behaviour):
  --trim-tail      training steps forward each positive cut at its last supervised token in M (trim_row); the entry is
                   read as a prefix; the cotangent keeps 1/|M|. Reads stay untrimmed. GPU check: tools/b20_trim_check.py.
  --stream         rows without entries at launch are accepted; epoch 1 = the permutation stably partitioned into the
                   groups fully cached at launch, then the rest (stream_order); epochs >= 2 = the permutation. Before
                   each step (and before the inline reads' references) every row of the chunk WAITS for a verified
                   entry (EntryWaiter: re-index, sha256 + allowed binding, poll 60 s; never skip or substitute; a
                   cumulative wait > --stream-max-wait-h stops the run).
  --offpath-reads  no reads and no step-0 check in the trainer: ckpt/step-000000 holds the exported INIT adapter, and
                   every saved read checkpoint gets a READ_REQUEST; tools/b20_offpath_read.py runs the same read
                   functions (prepare / compute_references / full_read / step0_check) on another host.
REPAIR-TRAJECTORY variant (kforge PLAN_REPAIRTRAIN_2026-11-07; `--objective sft_full`, default sft_diff = everything
above, byte-for-byte the B20 behaviour): data = POSITIVE-ONLY groups (r0_train.load_groups(pos_only=True); meta stratum
'repair_t2', anything else refused, incl. the builder's 'test_only'); M = EVERY supervised token (the whole Turn-2
response incl. EOS), cotangent 1/|M| (sft_diff_scale on an all-true mask); no negatives, no diff mask. PREREG_RT
(fail closed): same sites / layers / rank / alpha / gps / rpp / seeds as PREREG, variant RT1-Q (no comp_wkv) or RT1-KV
(--comp-wkv) [or RT1-P, the q+o pilot: wq_a/wq_b/wo_b, r16 / alpha 32, lr 5e-5 only, no comp_wkv; PREREG_RT variant_lora], lr in {5e-5, 1e-4}, 2 epochs = 2 * ceil(G / 4) steps, ckpts at 0.5/1/1.5/2 epochs, reads at epochs 1 and
2 (+ step 0), 60 <= G <= 400 groups; the judged checkpoint is chosen IN CODE by rt_judged (drift guard on the held-out
rows' mean c_full, threshold -0.015 nats/token: E2 if within, else E1) and written to JUDGED with the reason. Reads add
the measurement-only repair held-out set (--repair-heldout, strata ho_solve / ho_fail; tasks disjoint from training):
per-row mean delta log-prob over the Turn-2 tokens, the solve mean (one-sided sign-flip p) and the solve-minus-fail
contrast (label-permutation p). The train-subset read is masked NLL + dP (no train D / D_diff: no negatives).

Fast path (branch repair-rt-m5-fast; ported from b20-fast 5558c34; every flag defaults OFF = the code above op for op,
and run.json carries no trace of an OFF flag): --fast-rpp 4, --fast-prefetch N, --fast-lazy-decode, --fast-expert-f32,
--fast-expert-cache-gb G, --fast-spec-batch, --fast-compile. Each was byte-identical to OFF on the M5 GPU in the B20
config (kforge runs/r1-markers/B20_FASTPATH); the repair pilot config is re-checked by tools/rt_fastpath_check.py
(driver tools/rt_fastpath_driver.sh). Not ported: --fast-group-rows (routes differed), the fp16/bf16 GEMM variants.
MOVE B (2026-11-08; `--objective ipo_code --variant MB1`; PREREG_MB, fail closed): the round-0b pairwise code-span IPO
of tools/r0b_objective.py (imported unchanged: code_c, group_terms, IPOTokenScale, sign_flip_p, upper_bound) on grouped
rows [pos, neg1..negk] (r0_train group format; code_span on EVERY row; one task and one prompt per group; 1 <= k <= 3).
Step (ipo_step_grads, r0_train's design (a)): coefficient pass on the grad pass's own sub-batches (Model.logprobs_batched,
or --ipo-coef-pass grads = rows_grads with a zero cotangent) -> c_r = mean over the code span of (log pi - log pi_ref);
OB.group_terms(tau 0.05, lambda 1.0) -> dL/dc; rows_grads with cot_t = -(dL/dc_r)/|C_r| on C_r; per row the grad pass's
c_r must equal the coefficient pass's bitwise (else stop); step 1 (B = 0) must read every c_r == 0.0 exactly. Training
references: B = 0, scale 0, on the coefficient path and the same sub-batch, made lazily before a row's first step
(<out>/ref-train). MB1: wq_a/wq_b/wo_b r16 / alpha 32 (RT1-P's shape and seeded draw), lr in {5e-5, 1e-4}, gps 4, ONE
epoch = ceil(G / 4) steps, 32 <= G <= 800; the only checkpoint is the end of epoch 1 and it is the judged one; reads at
step 0 and the end: the round-0 held-out read (classic D, D_diff, style, drift) + on the fixed 32-group train subset the
masked NLL (positives' code spans) and pos-vs-neg c / per-group contrast / sign-flip p, + on --pair-heldout (roles
ho_solve / ho_fail grouped per prompt, tasks disjoint from training) mean c of solves and fails, the per-prompt contrast
(solve c - fail c) and its one-sided sign-flip p over prompts (+ the reported displacement flag solve c >= -0.05).
Wall time (2026-11-08): step 0 is NOT a full read - the init is B = 0, so it is computed from the references after a
2-row bitwise check (--full-step0-read restores the read); --r0-heldout-read off drops the round-0 held-out read (default
end: read at the end only, a diagnostic); --ref-from <run> reuses an earlier run's round-0 held-out references after
provenance checks and a 2-row bitwise spot check. The --fast-* flags are objective-agnostic and accepted;
--comp-wkv / --trim-tail / --stream / --offpath-reads / --pilot / --repair-heldout are refused.
LoRA rounding (--lora-round, default trainer = the spec LoRALinear rounded once): `sushi` makes every LoRA site's
forward value what sushi serves (block.set_lora_round; dsv41_model.zig loraAdd): bf16(base) + bf16(scale * z) in bf16.
A non-default mode is recorded in run.json (lora_round) and in every checkpoint's state.json; --resume refuses a mode
that differs from the original run's.

"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "tools"))
import benchlib  # noqa: E402
import power  # noqa: E402
import r0_train as R0  # noqa: E402
import r0b_objective as OB  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402

PREREG = {"objective": "sft_diff", "layers": [21, 39], "boundary": 20, "frozen_spec_layers": [20],
          "sites": "wq_a,wq_b,wkv,wo_a,wo_b,w1,w2,w3", "rank": 64, "alpha": 128.0, "lr_choices": (1e-4, 3e-4),
          "groups_per_step": 4, "rows_per_pass": 2, "seed": 1031, "data_seed": 1031, "steps": 224,
          "ckpt_steps": (56, 112, 168, 224), "judged": 112, "pilot_steps": 16, "ctx_train": 10, "ctx_read": 5,
          "train_subset_groups": 32, "train_subset_seed": 20261104, "heldout_groups": 40, "parity_tol": 1e-4}
PREREG_RT = {"objective": "sft_full", "layers": [21, 39], "boundary": 20, "frozen_spec_layers": [20],
             "sites": PREREG["sites"], "rank": 64, "alpha": 128.0, "variants": ("RT1-Q", "RT1-KV"),
             "lr_choices": (5e-5, 1e-4), "groups_per_step": 4, "rows_per_pass": 2, "seed": 1031, "data_seed": 1031,
             "epochs": 2, "ckpt_epochs": (0.5, 1.0, 1.5, 2.0), "read_epochs": (1.0, 2.0), "judged": "rt_judged",
             "drift_max": -0.015, "min_groups": 60, "max_groups": 400, "strata": ("repair_t2",),
             "heldout_strata": ("ho_solve", "ho_fail"), "train_subset_groups": PREREG["train_subset_groups"],
             "train_subset_seed": PREREG["train_subset_seed"], "heldout_groups": PREREG["heldout_groups"],
             "perm_n": 20000, "perm_seed": 20261107,
             # 2026-11-07 kforge plan Step 3 (Jason "Yes"): the q+o repair pilot. Its own sites / rank / alpha / lr; every
             # other PREREG_RT item (layers, gps, rpp, seeds, epochs, ckpts, reads, judge) is shared. RT1-Q / RT1-KV keep
             # the 8-site r64/a128 PREREG values (variant_lora has no entry for them).
             "variant_lora": {"RT1-P": {"sites": "wq_a,wq_b,wo_b", "rank": 16, "alpha": 32.0, "lr_choices": (5e-5,)}}}
PREREG_RT["variants"] = PREREG_RT["variants"] + tuple(PREREG_RT["variant_lora"])
# 2026-11-08 Move B (same-prompt contrastive pilot): the round-0b pairwise code-span IPO (tools/r0b_objective.py, imported,
# never forked) on boundary-20 grouped rows [pos, neg1..negk]. MB1 = RT1-P's adapter shape (wq_a/wq_b/wo_b, r16, a32),
# tau / lambda = ROUND0B_PREREG, lr in {5e-5, 1e-4}, gps 4, ONE judged epoch (the judged checkpoint is the end of
# epoch 1, fixed here), reads at step 0 and the end only. Layers / boundary / rpp / seeds / read sets = PREREG.
PREREG_MB = {"objective": "ipo_code", "layers": PREREG["layers"], "boundary": PREREG["boundary"],
             "frozen_spec_layers": PREREG["frozen_spec_layers"], "variants": ("MB1",),
             "variant_lora": {"MB1": {"sites": "wq_a,wq_b,wo_b", "rank": 16, "alpha": 32.0, "lr_choices": (5e-5, 1e-4)}},
             "ipo_tau": R0.ROUND0B_PREREG["ipo_tau"], "ipo_anchor_lambda": R0.ROUND0B_PREREG["ipo_anchor_lambda"],
             "groups_per_step": 4, "rows_per_pass": PREREG["rows_per_pass"], "seed": PREREG["seed"],
             "data_seed": PREREG["data_seed"], "epochs": 1, "judged": "end of epoch 1", "reads": "step 0 + end",
             "min_groups": 32, "max_groups": 800, "negs_per_group": (1, 3), "same_prompt": True,
             "pair_heldout_roles": ("ho_solve", "ho_fail"), "pair_heldout_min_prompts": 3,
             "coef_pass_choices": ("fwd", "grads"), "coef_pass_default": "fwd",
             "train_subset_groups": PREREG["train_subset_groups"], "train_subset_seed": PREREG["train_subset_seed"],
             "heldout_groups": PREREG["heldout_groups"], "pair_solve_c_min": -0.05,
             "step0": "from refs + 2-row bitwise check (B = 0)", "r0_heldout_read_choices": ("end", "off")}
# ipo-only flags: refused (when set) by the sft objectives; run.json args records them as null there, as it records the
# sft_full flags for a B20 run
IPO_ARGS = ("pair_heldout", "pair_heldout_sha", "ipo_tau", "ipo_anchor_lambda", "ipo_coef_pass", "ref_from",
            "r0_heldout_read", "full_step0_read")
EOS = 1
DDIFF_DEFAULT = Path.home() / "Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge/tools/round1/ddiff_probe.py"


def load_ddiff(path):
    """tools/round1/ddiff_probe.py imported BY PATH (never copied): diff_masks, pair_masks, aggregate, classic_D,
    logprobs_batched, subset_rows."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"--ddiff-probe {path}: not a file (the probe must be present on this host)")
    spec = importlib.util.spec_from_file_location("ddiff_probe", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("diff_masks", "pair_masks", "aggregate", "classic_D", "logprobs_batched", "subset_rows"):
        if not hasattr(mod, name):
            raise SystemExit(f"{path}: no {name}")
    return mod


# ------------------------------------------------------------------------------------------------ objective (CPU)
def code_mask(n, spans):
    m = np.zeros(n, bool)
    for a, b in spans:
        m[int(a):int(b)] = True
    return m


def diff_mask(dd, row_p, row_n, ctx):
    """The positive's diverging-code mask M over its supervised tokens: comment-free code spans & the diff mask of
    (pos code span ids vs neg code span ids) with `ctx` right-context tokens, mapped back to supervised offsets.
    Returns (mask bool [n], info)."""
    n = len(row_p["input_ids"]) - row_p["loss_start"]
    a, b = row_p["code_span"]
    c, d = row_n["code_span"]
    ids_p = row_p["input_ids"][row_p["loss_start"] + a:row_p["loss_start"] + b]
    ids_n = row_n["input_ids"][row_n["loss_start"] + c:row_n["loss_start"] + d]
    mp, mn, ops = dd.diff_masks(ids_p, ids_n, ctx)
    dm = np.zeros(n, bool)
    dm[a:b] = mp
    nc = code_mask(n, row_p["nc_spans"])
    m = nc & dm
    return m, {"m_size": int(m.sum()), "diff_tokens": int(mp.sum()), "code_tokens": int(b - a),
               "nc_tokens": int(nc.sum()), "ops": len(ops), "diff_frac": float(mp.mean()) if b > a else 0.0}


def sft_diff_scale(mask):
    """cotangent on NLL_t: 1/|M| on M, 0 elsewhere (descent lowers the diverging code tokens' NLL). The step's 1/groups
    is applied by clip_and_adam (D19); one supervised row per group, so no k_g factor."""
    mask = np.asarray(mask, bool)
    m = int(mask.sum())
    if m <= 0:
        raise ValueError("empty diff mask M")
    w = (mask.astype(np.float32) / np.float32(m)).astype(np.float32)
    return lambda nll: w


def trim_row(r):
    """--trim-tail (training steps only): the positive cut at its last supervised token in M. Supervised offset t is
    the target input_ids[loss_start + t]; with tmax = the last offset in M the trimmed row is
    input_ids[:loss_start + tmax + 1] (its entry is read as a prefix: Model loads len(input_ids) - 1 positions) and its
    mask is M[:tmax + 1], so |M| (the 1/|M| normalisation) is unchanged. Causal attention / causal index selection: the
    removed tokens cannot reach the loss or its gradient. Returns (trimmed copy, {tokens, tokens_untrimmed,
    tail_removed, ids, ids_untrimmed})."""
    m = np.asarray(r["mask"], bool)
    n = len(r["input_ids"]) - r["loss_start"]
    if m.shape != (n,) or not m.any():
        raise ValueError(f"row {r.get('i')}: mask {m.shape} / |M| {int(m.sum())} cannot be trimmed (n={n})")
    tmax = int(np.flatnonzero(m)[-1])
    keep = r["loss_start"] + tmax + 1
    t = dict(r, input_ids=list(r["input_ids"][:keep]), mask=m[:tmax + 1].copy(), trimmed_from=n)
    if int(t["mask"].sum()) != int(m.sum()):
        raise AssertionError("trim dropped a supervised token of M")
    return t, {"tokens": tmax + 1, "tokens_untrimmed": n, "tail_removed": n - tmax - 1, "ids": keep - 1,
               "ids_untrimmed": len(r["input_ids"]) - 1}


def step_grads(model, step_rows, fns, lora, scale, rpp, row_hook=None):
    """One training step's gradient computation (the trainer's loop; tools/rt_fastpath_check.py runs this very
    function): rows_grads over sub-batches of rpp rows, each row's grads folded into acc in ROW ORDER (D19), the masked
    loss summed. row_hook(i, row, per-row tensors, info) (instrumentation) sees every row's grads before the fold.
    Returns (acc {key: fp32}, loss sum, tokens, masked tokens)."""
    acc, loss, toks, masked = None, 0.0, 0, 0
    i = 0
    for b0 in range(0, len(step_rows), rpp):
        sub, subf = step_rows[b0:b0 + rpp], fns[b0:b0 + rpp]
        res = model.rows_grads(sub, lora, scale, subf)  # row_grads refuses comp_wkv; rows_grads carries it
        for r, fn, (grads, info) in zip(sub, subf, res):
            if info["route_flips_recompute"]:
                raise SystemExit(f"router/replay mismatch on recompute (row {r['i']})")
            gt = T.lora_to_tensors(grads)
            gt.update(info.get("loop_grads") or {})  # LoopModel (--loop-core): the entries / pass LoRA ride along
            if row_hook is not None:
                row_hook(i, r, gt, info)
            i += 1
            acc = gt if acc is None else {k: (acc[k] + gt[k]).astype(np.float32) for k in acc}
            lp = np.asarray(info["logp"], np.float64)
            w = fn(None).astype(np.float64)
            loss += float(-(lp * w).sum())
            toks += len(lp)
            masked += int(r["mask"].sum())
    return acc, loss, toks, masked


# Fast-path exact speedups (default OFF = the behaviour above). Adopting a set for a run is the coordinator's call after
# tools/rt_fastpath_check.py shows it byte-identical on the GPU for that run's config.
FAST_ARGS = ("fast_rpp", "fast_prefetch", "fast_lazy_decode", "fast_expert_f32", "fast_expert_cache_gb",
             "fast_spec_batch", "fast_compile")


def fast_config(a):
    """{flag: value} of the --fast-* flags that are ON (empty = the original behaviour)."""
    on = {k: getattr(a, k) for k in FAST_ARGS if getattr(a, k, None) not in (None, False, 0, 0.0)}
    if "fast_rpp" in on and on["fast_rpp"] not in (1, 2, 4):
        raise SystemExit(f"--fast-rpp {on['fast_rpp']}: 1, 2 or 4 (rows per pass within a 4-group step)")
    return on


def apply_fast(on, model):
    """Set the block / Model switches for the --fast-* flags in `on` (fast_config); returns rows per pass."""
    block.set_fast(prefetch=int(on.get("fast_prefetch", 0)), lazy_decode=bool(on.get("fast_lazy_decode", False)),
                   expert_f32=bool(on.get("fast_expert_f32", False)),
                   expert_cache_gb=float(on.get("fast_expert_cache_gb", 0.0)), compile=bool(on.get("fast_compile", False)))
    model.fast_spec_batch = bool(on.get("fast_spec_batch", False))
    return int(on.get("fast_rpp", PREREG["rows_per_pass"]))


def run_args_record(a):
    """vars(a) as run.json records it: an OFF --fast-* flag and the default --lora-round are left out, so a run without
    them writes the original run.json."""
    on = fast_config(a)
    return {k: v for k, v in vars(a).items()
            if (k not in FAST_ARGS or k in on) and not (k == "lora_round" and v == "trainer")}


# ------------------------------------------------------------------------------------------------ data (CPU)
def load_b20_groups(path, idx, row_cap, dd, ctx=PREREG["ctx_train"], missing_ok=False):
    """Round-0 group format through r0_train.load_groups (pos + negs, code_span on both, entries for every row), then
    the B20 requirements: exactly one negative per group, the positive ends in EOS, meta code_spans_nocomment on the
    positive (inside code_span, EOS excluded), stratum on the positive, neg_class on the negative; M computed here
    (ctx 10) and stored on the positive as row['mask']; empty M refused. missing_ok (--stream, the off-path reader):
    rows without an entry load with entry None. Returns (groups, rows-file sha256)."""
    path = Path(path)
    raw = path.read_bytes()
    groups = R0.load_groups(path, idx, row_cap, missing_ok=missing_ok)
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    empty, strata = [], {}
    for g in groups:
        p = g[0]
        if len(g) != 2:
            raise SystemExit(f"{path}: group {p['group']} has {len(g) - 1} negatives; B20 groups hold exactly one")
        n_row = g[1]
        m = meta[p["i"]]
        n = len(p["input_ids"]) - p["loss_start"]
        if p["input_ids"][-1] != EOS:
            raise SystemExit(f"{path} row {p['i']}: positive does not end in EOS")
        sp = [tuple(int(v) for v in x) for x in (m.get("code_spans_nocomment") or [])]
        cs = p["code_span"]
        if not sp or any(not (cs[0] <= a < b <= cs[1]) for a, b in sp) or not (0 <= cs[0] < cs[1] <= n - 1):
            raise SystemExit(f"{path} row {p['i']}: code_spans_nocomment {sp} / code_span {cs} invalid for n={n}")
        if m.get("stratum") is None:
            raise SystemExit(f"{path} row {p['i']}: positive without a stratum")
        if n_row.get("neg_class") is None:
            raise SystemExit(f"{path} row {n_row['i']}: negative without neg_class")
        p["nc_spans"], p["stratum"] = sp, str(m["stratum"])
        mask, info = diff_mask(dd, p, n_row, ctx)
        p["mask"], p["mask_info"] = mask, info
        if info["m_size"] == 0:
            empty.append((p["group"], p["task"]))
        strata[p["stratum"]] = strata.get(p["stratum"], 0) + 1
    if empty:
        raise SystemExit(f"{path}: {len(empty)} groups with an EMPTY diff mask M (refused): {empty[:8]}")
    return groups, hashlib.sha256(raw).hexdigest(), strata


def train_subset(groups, n=PREREG["train_subset_groups"], seed=PREREG["train_subset_seed"]):
    """A fixed, seeded 32-GROUP subset of the training groups (the dose readouts: masked NLL, train D, train D_diff)."""
    rng = np.random.default_rng(seed)
    return [groups[int(k)] for k in sorted(rng.choice(len(groups), size=min(n, len(groups)), replace=False))]


# ------------------------------------------------------------------------------------------------ repair trajectories (RT)
def sft_full_mask(row):
    """The whole supervised span (Turn-2 response + EOS): the sft_full objective's M."""
    return np.ones(len(row["input_ids"]) - row["loss_start"], bool)


def _load_pos_only(path, idx, row_cap, strata):
    """r0_train.load_groups(pos_only=True) + the RT row contract: positive ends in EOS, code_span inside the answer
    (EOS excluded; kept for the style reads only), meta stratum in `strata`. Returns (groups, sha256, strata counts)."""
    path = Path(path)
    raw = path.read_bytes()
    groups = R0.load_groups(path, idx, row_cap, pos_only=True)
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    counts = {}
    for g in groups:
        p = g[0]
        m = meta[p["i"]]
        n = len(p["input_ids"]) - p["loss_start"]
        if p["input_ids"][-1] != EOS:
            raise SystemExit(f"{path} row {p['i']}: positive does not end in EOS")
        cs = p["code_span"]
        if cs is None or not (0 <= cs[0] < cs[1] <= n - 1):
            raise SystemExit(f"{path} row {p['i']}: code_span {cs} invalid for n={n}")
        if m.get("stratum") not in strata:
            raise SystemExit(f"{path} row {p['i']}: stratum {m.get('stratum')!r} not in {strata} (refused)")
        p["stratum"] = str(m["stratum"])
        p["mask"] = sft_full_mask(p)
        p["mask_info"] = {"m_size": n, "diff_tokens": n, "code_tokens": int(cs[1] - cs[0]), "nc_tokens": None,
                          "ops": 0, "diff_frac": 1.0}
        counts[p["stratum"]] = counts.get(p["stratum"], 0) + 1
    return groups, hashlib.sha256(raw).hexdigest(), counts


def load_rt_groups(path, idx, row_cap):
    """Training rows of the repair-trajectory run (stratum repair_t2 only)."""
    return _load_pos_only(path, idx, row_cap, PREREG_RT["strata"])


def load_rt_heldout(path, idx, row_cap):
    """The measurement-only repair read set (strata ho_solve / ho_fail, each >= 3 rows)."""
    groups, sha, counts = _load_pos_only(path, idx, row_cap, PREREG_RT["heldout_strata"])
    if any(counts.get(s, 0) < 3 for s in PREREG_RT["heldout_strata"]):
        raise SystemExit(f"{path}: repair held-out set needs >= 3 rows per stratum, has {counts}")
    return groups, sha, counts


def rt_schedule(n_groups, gps=PREREG_RT["groups_per_step"]):
    """-> (steps_total, ckpt_steps, read_steps, e1_step) for G groups: 2 epochs of ceil(G / gps) steps (the last step
    of an epoch may hold fewer groups, as the loop's cursor does), ckpts at 0.5/1/1.5/2 epochs, reads at 1 and 2."""
    if not PREREG_RT["min_groups"] <= n_groups <= PREREG_RT["max_groups"]:
        raise SystemExit(f"{n_groups} groups outside the pre-registered [{PREREG_RT['min_groups']}, "
                         f"{PREREG_RT['max_groups']}] (UNDERPOWERED-DATA or a different data set)")
    spe = math.ceil(n_groups / gps)
    ck = tuple(sorted({max(1, int(round(f * spe))) for f in PREREG_RT["ckpt_epochs"]}))
    reads = tuple(int(round(f * spe)) for f in PREREG_RT["read_epochs"])
    return PREREG_RT["epochs"] * spe, ck, reads, spe


def label_perm_p(a, b, n=PREREG_RT["perm_n"], seed=PREREG_RT["perm_seed"]):
    """One-sided label-permutation p of mean(a) - mean(b) >= observed ((count + 1) / (n + 1), seeded)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) == 0 or len(b) == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    x = np.concatenate([a, b])
    obs = a.mean() - b.mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        q = rng.permutation(x)
        cnt += int(q[:len(a)].mean() - q[len(a):].mean() >= obs - 1e-12)
    return (cnt + 1) / (n + 1)


def _deltas(r, lps, ref):
    return np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64)


def train_read_rt(tr_sub, lps, ref):
    """RT dose readouts on the fixed training subset: masked NLL (= mean Turn-2 NLL incl. EOS) and dP full / code /
    prose (prose = answer tokens outside the code span, EOS excluded)."""
    nll, full, code, prose = [], [], [], []
    for g in tr_sub:
        p = g[0]
        lp = np.asarray(lps[R0.row_id(p)], np.float64)
        nll.append(float(-lp[p["mask"]].mean()))
        d = _deltas(p, lps, ref)
        a, b = p["code_span"]
        pm = np.ones(len(d), bool)
        pm[a:b] = False
        pm[-1] = False
        full.append(float(d.mean()))
        code.append(float(d[a:b].mean()))
        prose.append(float(d[pm].mean()) if pm.any() else 0.0)
    return {"masked_nll": {"mean": float(np.mean(nll)), "rows": nll}, "dP_full": float(np.mean(full)),
            "dP_code": float(np.mean(code)), "dP_prose": float(np.mean(prose))}


def repair_ho_read(rows, lps, ref):
    """Measurement-only repair read: per row the mean delta log-prob over the whole Turn-2 response (and its code span);
    solve mean with a one-sided sign-flip p (H1: verified held-out repairs got MORE likely), fail mean, and the
    solve-minus-fail contrast with a one-sided label-permutation p."""
    per = []
    for r in rows:
        d = _deltas(r, lps, ref)
        a, b = r["code_span"]
        per.append({"i": r["i"], "task": r["task"], "stratum": r["stratum"], "dP_full": float(d.mean()),
                    "dP_code": float(d[a:b].mean()), "n": int(len(d))})
    sol = [x["dP_full"] for x in per if x["stratum"] == "ho_solve"]
    fail = [x["dP_full"] for x in per if x["stratum"] == "ho_fail"]
    return {"n_solve": len(sol), "n_fail": len(fail),
            "dP_solve": float(np.mean(sol)) if sol else float("nan"), "p_solve_up": OB.sign_flip_p(sol) if sol else None,
            "dP_fail": float(np.mean(fail)) if fail else float("nan"),
            "contrast": float(np.mean(sol) - np.mean(fail)) if sol and fail else float("nan"),
            "p_contrast": label_perm_p(sol, fail), "rows": per}


def drift_of(rd):
    """The pre-registered drift meter: mean c_full (whole-answer mean delta log-prob) over every held-out row."""
    return float(np.mean([r["c_full"] for r in rd["rows"]]))


def rt_judged(drift_by_step, e1, e2, drift_max=PREREG_RT["drift_max"]):
    """Judged checkpoint (fail closed, every branch tested): E2 if its drift >= drift_max, else E1 if E1's is, else E1
    labelled DRIFTED; a missing / non-finite drift at E1 or E2 -> E1, UNDECIDABLE. Returns (step, label, reason)."""
    d1, d2 = drift_by_step.get(e1), drift_by_step.get(e2)
    fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)  # noqa: E731
    if not fin(d1) or not fin(d2):
        return e1, "UNDECIDABLE", f"drift E1 {d1} / E2 {d2} missing or non-finite; E1 judged"
    if d2 >= drift_max:
        return e2, "E2", f"E2 drift {d2:+.4f} >= {drift_max}"
    if d1 >= drift_max:
        return e1, "E1", f"E2 drift {d2:+.4f} < {drift_max}; E1 drift {d1:+.4f} within"
    return e1, "DRIFTED", f"E1 {d1:+.4f} and E2 {d2:+.4f} both < {drift_max}; E1 judged, labelled DRIFTED"


# ------------------------------------------------------------------------------------------------ Move B: pairwise IPO
def _span_ok(r):
    n = len(r["input_ids"]) - r["loss_start"]
    cs = r.get("code_span")
    return cs is not None and 0 <= int(cs[0]) < int(cs[1]) <= n


def _same_prompt(g):
    p = g[0]
    return all(r["loss_start"] == p["loss_start"] and r["input_ids"][:r["loss_start"]] == p["input_ids"][:p["loss_start"]]
               for r in g[1:])


def load_ipo_groups(path, idx, row_cap):
    """Move B training rows: r0_train.load_groups (grouped, NOT legacy: one positive followed by 1-3 negatives, weight
    signs, negatives with code_span and without EOS, an entry for every row), then the IPO contract (fail closed): every
    row (both roles) carries a code_span inside its supervised tokens, every group has exactly one positive and >= 1
    negative, one task and ONE prompt (input_ids[:loss_start] identical: same-prompt pairs). The positive's 'mask' is its
    code span (the masked-NLL dose read). Returns (groups, sha256, {negs_<k>: groups})."""
    path = Path(path)
    raw = path.read_bytes()
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    if not meta or "group" not in meta[0]:
        raise SystemExit(f"{path}: ipo_code needs the grouped format (meta 'group'); legacy pair files are refused")
    groups = R0.load_groups(path, idx, row_cap)
    counts = {}
    for g in groups:
        p, ns = g[0], g[1:]
        if p["role"] != "pos" or not ns or any(r["role"] != "neg" for r in ns):
            raise SystemExit(f"{path}: group {p['group']} is not exactly one positive + >= 1 negative")
        bad = [r["i"] for r in g if not _span_ok(r)]
        if bad:
            raise SystemExit(f"{path}: rows {bad} without a valid code_span (ipo_code needs one on every row)")
        if len({r["task"] for r in g}) != 1:
            raise SystemExit(f"{path}: group {p['group']} mixes tasks {sorted({str(r['task']) for r in g})}")
        if not _same_prompt(g):
            raise SystemExit(f"{path}: group {p['group']} rows do not share one prompt (input_ids[:loss_start])")
        n = len(p["input_ids"]) - p["loss_start"]
        p["mask"] = code_mask(n, [p["code_span"]])
        code = sum(int(r["code_span"][1] - r["code_span"][0]) for r in g)
        sup = sum(len(r["input_ids"]) - r["loss_start"] for r in g)
        p["mask_info"] = {"m_size": code, "diff_tokens": code, "code_tokens": int(p["code_span"][1] - p["code_span"][0]),
                          "nc_tokens": None, "ops": 0, "diff_frac": code / sup}
        counts[f"negs_{len(ns)}"] = counts.get(f"negs_{len(ns)}", 0) + 1
    return groups, hashlib.sha256(raw).hexdigest(), counts


def load_pair_heldout(path, idx, row_cap, roles=PREREG_MB["pair_heldout_roles"],
                      min_prompts=PREREG_MB["pair_heldout_min_prompts"]):
    """--pair-heldout (measurement only): rows + .meta.json, meta per row {group, role in roles, task, code_span};
    rows of one group = one prompt (identical input_ids[:loss_start], one task) with >= 1 ho_solve and >= 1 ho_fail;
    every row has an entry and a code_span; >= min_prompts groups. Returns (groups, sha256, {role: rows})."""
    path = Path(path)
    raw = path.read_bytes()
    rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    if len(meta) != len(rows):
        raise SystemExit(f"{path}: {len(rows)} rows / {len(meta)} meta entries")
    by, missing, counts = {}, [], {}
    for i, (r, m) in enumerate(zip(rows, meta)):
        if m.get("role") not in roles:
            raise SystemExit(f"{path} row {i}: role {m.get('role')!r} not in {roles}")
        if m.get("group") is None or m.get("task") is None:
            raise SystemExit(f"{path} row {i}: needs group and task")
        if len(r["input_ids"]) > row_cap:
            raise SystemExit(f"{path} row {i}: {len(r['input_ids'])} ids > row cap {row_cap}")
        span = m.get("code_span")
        row = {"i": i, "input_ids": r["input_ids"], "loss_start": int(r["loss_start"]), "role": m["role"],
               "task": m["task"], "group": m["group"], "code_span": tuple(int(v) for v in span) if span else None,
               "neg_class": m.get("neg_class"), "format_clean": m.get("format_clean"),
               "entry": idx.get(T.tokens_hex(r["input_ids"][:-1]))}
        if not _span_ok(row):
            raise SystemExit(f"{path} row {i}: code_span {span} missing or outside the supervised tokens")
        if row["entry"] is None:
            missing.append(i)
        by.setdefault(row["group"], []).append(row)
        counts[row["role"]] = counts.get(row["role"], 0) + 1
    if missing:
        raise SystemExit(f"{path}: {len(missing)} rows have no prefix entry (first {missing[:10]})")
    groups = list(by.values())
    for g in groups:
        rs = {r["role"] for r in g}
        if rs != set(roles):
            raise SystemExit(f"{path}: group {g[0]['group']} has roles {sorted(rs)}; needs >= 1 of each of {roles}")
        if len({r["task"] for r in g}) != 1 or not _same_prompt(g):
            raise SystemExit(f"{path}: group {g[0]['group']} is not one task / one prompt")
    if len(groups) < min_prompts:
        raise SystemExit(f"{path}: {len(groups)} prompts < {min_prompts}")
    return groups, hashlib.sha256(raw).hexdigest(), counts


def mb_schedule(n_groups, gps=PREREG_MB["groups_per_step"]):
    """-> (steps_total, ckpt_steps, judged) for G groups: ONE epoch of ceil(G / gps) steps; the end of epoch 1 is both
    the only checkpoint and the judged one (pre-registered); reads at step 0 and there."""
    if not PREREG_MB["min_groups"] <= n_groups <= PREREG_MB["max_groups"]:
        raise SystemExit(f"{n_groups} groups outside the pre-registered [{PREREG_MB['min_groups']}, "
                         f"{PREREG_MB['max_groups']}] (UNDERPOWERED-DATA or a different data set)")
    spe = math.ceil(n_groups / gps)
    return spe, (spe,), spe


def ipo_coef_logps(model, sub, lora, scale, mode):
    """Per-token log-probs of a sub-batch on the GRAD PASS's own batching (the coupling check compares them bitwise):
    'fwd' = Model.logprobs_batched (forward-only twin of rows_grads: same _load_rows, same layer-major forward, same
    head); 'grads' = rows_grads with a zero cotangent (r0_train's 'batched' fallback: the very function of the grad pass,
    at the cost of a backward)."""
    if mode == "fwd":
        return [np.asarray(x, np.float32) for x in model.logprobs_batched(sub, lora, scale)]
    if mode == "grads":
        zero = lambda nll: np.zeros(nll.shape, np.float32)  # noqa: E731
        return [np.asarray(gi["logp"], np.float32) for _, gi in model.rows_grads(sub, lora, scale, [zero] * len(sub))]
    raise ValueError(f"coefficient pass {mode!r}")


def ipo_step_grads(model, chunk, lora, scale, ref, rpp, tau, lam, coef="fwd", first_step=False, ref_fn=None,
                   row_hook=None):
    """One ipo_code step (the round-0b design (a), r0_train.ipo_step_grads, on the B20 rows_grads path):
      1. coefficient pass over the step's rows in the grad pass's sub-batches of rpp (ipo_coef_logps): c_r = OB.code_c;
         ref_fn(sub) (if given) first fills ref for the sub-batch's rows;
      2. per group OB.group_terms (tau, lambda) -> dL/dc_p, dL/dc_n (the step's 1/groups is clip_and_adam's, D19);
      3. grad pass: Model.rows_grads with OB.IPOTokenScale (cot_t = -(dL/dc_r)/|C_r| on C_r, 0 elsewhere); every row's
         c_r recomputed from the grad pass's NLL must EQUAL the coefficient pass's bitwise, else an infrastructure stop.
    first_step (B = 0 init): every c_r must be exactly 0.0. Grads folded in row order. Returns (acc, tokens, info)."""
    rid = R0.row_id
    rows = [r for g in chunk for r in g]
    c = {}
    for b0 in range(0, len(rows), rpp):
        sub = rows[b0:b0 + rpp]
        if ref_fn is not None:
            ref_fn(sub)
        for r, lp in zip(sub, ipo_coef_logps(model, sub, lora, scale, coef)):
            c[rid(r)] = OB.code_c(lp, ref[rid(r)], r["code_span"])
    if first_step:
        bad = [(r["i"], c[rid(r)]) for r in rows if c[rid(r)] != 0.0]
        if bad:
            raise SystemExit(f"infra: reference provenance: c_r != 0.0 at step 1 with B = 0 for rows {bad[:8]}")
    dldc = {}
    info = {"loss": 0.0, "ipo": 0.0, "anchor": 0.0, "anchor_on": 0, "hs": [], "coupled": 0, "code_tokens": 0}
    for g in chunk:
        p, ns = g[0], g[1:]
        gt = OB.group_terms(c[rid(p)], [c[rid(n)] for n in ns], tau=tau, lam=lam)
        dldc[rid(p)] = gt["dL_dc_p"]
        for n, d in zip(ns, gt["dL_dc_n"]):
            dldc[rid(n)] = d
        info["loss"] += gt["loss"]
        info["ipo"] += gt["ipo"]
        info["anchor"] += gt["anchor"]
        info["anchor_on"] += int(gt["anchor_on"])
        info["hs"] += gt["h"]
    fns = [OB.IPOTokenScale(dldc[rid(r)], r["code_span"], ref[rid(r)], c[rid(r)]) for r in rows]
    acc, toks, i = None, 0, 0
    for b0 in range(0, len(rows), rpp):
        sub, subf = rows[b0:b0 + rpp], fns[b0:b0 + rpp]
        res = model.rows_grads(sub, lora, scale, subf)
        for r, fn, (grads, ginfo) in zip(sub, subf, res):
            if ginfo["route_flips_recompute"]:
                raise SystemExit(f"router/replay mismatch on recompute (row {r['i']})")
            if not fn.info.get("coupled"):
                raise SystemExit(f"infra: coupling mismatch: row {r['i']} c_r coefficient pass "
                                 f"{fn.info.get('c_coef')!r} != grad pass {fn.info.get('c_grad')!r}")
            info["coupled"] += 1
            gt_ = T.lora_to_tensors(grads)
            if row_hook is not None:
                row_hook(i, r, gt_, dict(ginfo, dL_dc=dldc[rid(r)], c=c[rid(r)]))
            i += 1
            acc = gt_ if acc is None else {k: (acc[k] + gt_[k]).astype(np.float32) for k in acc}
            toks += len(r["input_ids"]) - r["loss_start"]
            info["code_tokens"] += int(r["code_span"][1] - r["code_span"][0])
    info["pairs"] = len(info["hs"])
    info["h_mean"] = float(np.mean(info.pop("hs"))) if info["pairs"] else None
    info["c_pos_mean"] = float(np.mean([c[rid(g[0])] for g in chunk]))
    info["c_neg_mean"] = float(np.mean([c[rid(n)] for g in chunk for n in g[1:]]))
    info["c"] = {r["i"]: c[rid(r)] for r in rows}
    return acc, toks, info


def pair_read(groups, lps, ref, roles):
    """Same-prompt contrast read. Per row c (OB.code_c over its code span) and c_full; per prompt (group)
    contrast = mean c of its roles[0] rows - mean c of its roles[1] rows. Reports the row means and prompt-equal means
    of c for each role, the mean contrast with a one-sided sign-flip p over prompts (OB.sign_flip_p; H1: contrast > 0),
    its UB90 / SE, the share of prompts with contrast > 0, and the per-prompt / per-row records."""
    win, lose = roles
    rows_out, per = [], []
    for g in groups:
        recs = []
        for r in g:
            k = R0.row_id(r)
            d = np.asarray(lps[k], np.float64) - ref[k].astype(np.float64)
            recs.append({"i": r["i"], "task": r["task"], "group": r["group"], "role": r["role"],
                         "c": OB.code_c(lps[k], ref[k], r["code_span"]), "c_full": float(d.mean()),
                         "code_len": int(r["code_span"][1] - r["code_span"][0]), "len": int(len(d))})
        rows_out += recs
        s = [x["c"] for x in recs if x["role"] == win]
        f = [x["c"] for x in recs if x["role"] == lose]
        if not s or not f:
            raise ValueError(f"group {g[0]['group']}: needs >= 1 {win} and >= 1 {lose}")
        per.append({"group": g[0]["group"], "task": g[0]["task"], "n_win": len(s), "n_lose": len(f),
                    "c_win": float(np.mean(s)), "c_lose": float(np.mean(f)), "contrast": float(np.mean(s) - np.mean(f))})
    con = [x["contrast"] for x in per]
    ub, se = OB.upper_bound(con)
    return {"roles": list(roles), "prompts": len(per),
            "c_win_rows": float(np.mean([x["c"] for x in rows_out if x["role"] == win])),
            "c_lose_rows": float(np.mean([x["c"] for x in rows_out if x["role"] == lose])),
            "c_win": float(np.mean([x["c_win"] for x in per])), "c_lose": float(np.mean([x["c_lose"] for x in per])),
            "contrast": float(np.mean(con)), "p_contrast": OB.sign_flip_p(con), "UB90": ub, "SE": se,
            "f_plus": float(np.mean([x > 0 for x in con])), "p_win_up": OB.sign_flip_p([x["c_win"] for x in per]),
            "per_prompt": per, "rows": rows_out}


def train_read_ipo(tr_sub, lps, ref):
    """ipo dose readouts on the fixed training subset: masked NLL (mean NLL over the positives' code spans; the drop
    baseline) and the pos-vs-neg pair_read over its groups."""
    nll = [float(-np.asarray(lps[R0.row_id(g[0])], np.float64)[g[0]["mask"]].mean()) for g in tr_sub]
    return {"masked_nll": {"mean": float(np.mean(nll)), "rows": nll}, "pair": pair_read(tr_sub, lps, ref, ("pos", "neg"))}



# ------------------------------------------------------------------------------------------------ --stream
def order_sha(idx):
    return hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()


def stream_order(cached, strata=None):
    """Epoch-1 order for --stream: positions (into the permutation-ordered group list) of the groups fully cached at
    launch, then the rest, each part in permutation order (a stable partition). With strata (PLAN_B20 s14.9, REVIEW2
    F13): each part is a proportional merge of its strata (each stratum in permutation order), so the cached part is
    not a single-stratum curriculum."""
    cached = [bool(c) for c in cached]

    def merge(idx):
        if strata is None:
            return idx
        by = {}
        for k in idx:
            by.setdefault(strata[k], []).append(k)
        tot = {s: len(v) for s, v in by.items()}
        used = {s: 0 for s in by}
        out = []
        for _ in range(len(idx)):  # next = the stratum furthest behind its share (ties: stratum name order)
            s = min((x for x in by if used[x] < tot[x]), key=lambda x: ((used[x] + 1) / tot[x], x))
            out.append(by[s][used[s]]); used[s] += 1
        return out
    return merge([k for k, c in enumerate(cached) if c]) + merge([k for k, c in enumerate(cached) if not c])


def row_key(r):
    return T.tokens_hex(r["input_ids"][:-1])


class EntryWaiter:
    """--stream: a row may be used only with a VERIFIED entry: found by its exact key (input_ids[:-1]) in a fresh index
    of the entry roots (index_entries' duplicate-key refusal stays; rsync --delay-updates staging dirs are skipped),
    entry_receipt(check_sha=True, boundary) passing, and (producer, binding_sha256) in the allowed list re-read from
    --train-bindings at every poll. ensure() blocks until every given row passes (poll every poll_s seconds, a 'wait'
    event with the missing row ids per poll); it never skips a row and never substitutes an entry. The cumulative wait
    over the run is capped: past max_wait_s it logs 'stop' and exits nonzero. A verified entry is re-verified (full
    sha) whenever its files' size / mtime change."""

    def __init__(self, roots, bindings_path, boundary, log, poll_s=60.0, max_wait_s=6 * 3600.0, sleep=None):
        self.roots, self.bindings_path, self.boundary, self.log = [Path(r) for r in roots], Path(bindings_path), boundary, log
        self.poll_s, self.max_wait_s = float(poll_s), float(max_wait_s)
        self.sleep = sleep if sleep is not None else time.sleep
        self.verified = {}  # key -> (dir, files signature, receipt)
        self.waited_s, self.polls = 0.0, 0

    @staticmethod
    def _sig(d):
        out = []
        for f in ("entry.json", "state.safetensors"):
            st = (Path(d) / f).stat()
            out.append((st.st_size, st.st_mtime_ns))
        return tuple(out)

    def _allowed(self):
        return {(x["producer"], x["binding_sha256"]) for x in json.loads(self.bindings_path.read_text())}

    def check(self, rows):
        """One poll: sets r['entry'] of every passing row (None for a failing one); returns {row i: reason} for the
        rows without a verified entry."""
        try:
            idx = T.index_entries(*self.roots, skip_rsync_tmp=True)
        except ValueError as e:  # two directories hold one key: refused, as at launch
            self.log({"event": "stop", "reason": f"entry index: {e}"})
            raise SystemExit(f"--stream entry index refused: {e}")
        allowed = self._allowed()
        bad = {}
        for r in rows:
            key = row_key(r)
            d = idx.get(key)
            if d is None:
                r["entry"], bad[r["i"]] = None, "absent"
                continue
            try:
                sig = self._sig(d)
                hit = self.verified.get(key)
                if hit is not None and hit[0] == d and hit[1] == sig:
                    rec = hit[2]
                else:
                    rec = T.entry_receipt(d, self.boundary, check_sha=True)
                    if self._sig(d) != sig:
                        raise ValueError(f"{d}: changed while it was verified")
            except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as e:
                self.verified.pop(key, None)
                r["entry"], bad[r["i"]] = None, f"unverified: {e}"
                continue
            if (rec["producer"], rec["binding_sha256"]) not in allowed:
                r["entry"], bad[r["i"]] = None, f"binding ({rec['producer']}, {rec['binding_sha256']}) not allowed"
                continue
            self.verified[key] = (d, sig, rec)
            r["entry"] = d
        return bad

    def ensure(self, rows, step, what):
        """Block until every row has a verified entry; returns the seconds waited in this call."""
        waited = 0.0
        while True:
            bad = self.check(rows)
            if not bad:
                if waited:
                    self.log({"event": "wait_done", "step": step, "what": what, "waited_s": waited,
                              "waited_total_s": self.waited_s})
                return waited
            self.log({"event": "wait", "step": step, "what": what, "missing": sorted(bad),
                      "reasons": {str(k): v for k, v in sorted(bad.items())[:8]}, "waited_s": waited,
                      "waited_total_s": self.waited_s})
            if self.waited_s >= self.max_wait_s:
                self.log({"event": "stop", "step": step, "reason": f"--stream: cumulative wait {self.waited_s:.0f} s "
                          f">= {self.max_wait_s:.0f} s", "missing": sorted(bad)})
                raise SystemExit(f"--stream: rows {sorted(bad)[:10]} still without verified entries after a cumulative "
                                 f"wait of {self.waited_s:.0f} s")
            self.sleep(self.poll_s)
            self.polls += 1
            waited += self.poll_s
            self.waited_s += self.poll_s

    def mix(self):
        out = {}
        for _d, _s, r in self.verified.values():
            k = f"{r['producer']}@{(r['binding_sha256'] or '')[:12]}"
            out[k] = out.get(k, 0) + 1
        return out


# ------------------------------------------------------------------------------------------------ reads
class Reader:
    """Per-token log-probs for an ORDERED row list: ddiff_probe.logprobs_batched over Model.load_row (layer 20 per row,
    core layers layer-major) in fixed batches, after the parity check of the pass's first batch against Model.logprob
    (max abs diff <= tol, else the whole pass falls back to single-row Model.logprob). Batching is fixed by (order,
    batch) so a reference pass and a read of the same list see the same batches."""

    def __init__(self, dd, model, batch, log, tol=PREREG["parity_tol"]):
        self.dd, self.model, self.batch, self.log, self.tol = dd, model, max(1, int(batch)), log, tol
        self.shim = SimpleNamespace(load_entry=model.load_row, Layer=T.Layer, row_head_tokens=T.row_head_tokens)
        self.mode = "batched" if self.batch > 1 else "single"
        self.checks = []

    def __call__(self, rows, lora, scale, tag):
        out, mode, t0 = {}, self.mode, time.perf_counter()
        comp = self.model._comp_for(lora, scale)  # a comp_wkv pair must reach layer 20 on the batched path too
        self.shim.load_entry = lambda e, n: self.model.load_row(e, n, comp)
        for b0 in range(0, len(rows), self.batch):
            chunk = rows[b0:b0 + self.batch]
            if mode == "batched":
                if isinstance(self.model, LP.LoopModel):  # ddiff_probe's own chain is not loop-aware
                    lps = self.model.logprobs_batched(chunk, lora, scale)
                else:
                    lps = self.dd.logprobs_batched(self.shim, self.model, chunk, lora, scale)
                if b0 == 0:
                    worst = 0.0
                    for r, lp in zip(chunk, lps):
                        single = np.asarray(self.model.logprob(r, lora, scale), np.float64)
                        worst = max(worst, float(np.abs(single - np.asarray(lp, np.float64)).max()))
                    rec = {"event": "batch_check", "pass": tag, "rows": [r["i"] for r in chunk],
                           "max_abs_diff_vs_single": worst, "ok": worst <= self.tol}
                    self.checks.append(rec)
                    self.log(rec)
                    if worst > self.tol:  # the whole pass falls back to the trainer's single-row path
                        mode = "single"
                        lps = [self.model.logprob(r, lora, scale) for r in chunk]
            else:
                lps = [self.model.logprob(r, lora, scale) for r in chunk]
            for r, lp in zip(chunk, lps):
                out[R0.row_id(r)] = np.asarray(lp, np.float32)
        self.log({"event": "read_pass", "pass": tag, "rows": len(rows), "mode": mode,
                  "s": round(time.perf_counter() - t0, 1), "peak_gb": mx.get_peak_memory() / 1e9})
        return out, mode


def reference_cache(reader, lists, lora, out, ref_dir, chip, entry_sha):
    """Scale-0 per-token references for each ordered row list, computed ONCE with the reader (zero LoRA structure:
    B = 0 and scale 0 -> exactly the base) and cached as <out>/ref/<row_id>.npy + .json (chip, entry sha, reader mode,
    batch, list sha). A --ref-dir is reused for a list only when EVERY row of it has a sidecar from the same chip, entry
    sha, reader mode, batch and list sha (all or nothing: the batches must be the ones the reads will see).
    Returns (ref {row_id: fp32}, {list tag: reused?})."""
    d = out / "ref"
    d.mkdir(exist_ok=True)
    ref, reused = {}, {}
    for tag, rows in lists.items():
        lsha = hashlib.sha256("\n".join(R0.row_id(r) for r in rows).encode()).hexdigest()
        want = {"chip": chip, "reader": reader.mode, "batch": reader.batch, "list_sha256": lsha}
        got = {}
        if ref_dir is not None:
            for r in rows:
                rid = R0.row_id(r)
                try:
                    sc = json.loads((Path(ref_dir) / f"{rid}.json").read_text())
                    arr = np.load(Path(ref_dir) / f"{rid}.npy")
                    n = len(r["input_ids"]) - r["loss_start"]
                    ok = (chip is not None and all(sc.get(k) == v for k, v in want.items())
                          and sc.get("entry_sha256") == entry_sha[str(r["entry"])] and arr.dtype == np.float32
                          and arr.shape == (n,) and bool(np.isfinite(arr).all()))
                except Exception:  # noqa: BLE001
                    ok = False
                if not ok:
                    got = {}
                    break
                got[rid] = (arr, sc)
        if got:
            for rid, (arr, sc) in got.items():
                np.save(d / f"{rid}.npy", arr)
                (d / f"{rid}.json").write_text(json.dumps(sc))
                ref[rid] = arr
            reused[tag] = True
            continue
        lps, mode = reader(rows, lora, 0.0, f"ref:{tag}")
        if mode != reader.mode:
            raise SystemExit(f"reference pass {tag}: reader fell back to {mode} (parity check failed); references "
                             f"must come from the reads' path - rerun with --read-batch 1")
        for r in rows:
            rid = R0.row_id(r)
            arr = lps[rid].astype(np.float32)
            np.save(d / f"{rid}.npy", arr)
            (d / f"{rid}.json").write_text(json.dumps(dict(want, entry_sha256=entry_sha[str(r["entry"])],
                                                           row=r["i"], entry=str(r["entry"]))))
            ref[rid] = arr
        reused[tag] = False
    return ref, reused


# PLAN_B20 s14.2 (REVIEW2 F2): held-out tasks whose negatives carry the mixed-width thread-attribute compile idiom;
# frozen in kforge data/round1/b20/idiom_tasks.json (sha256 1309009a42d1f991...). Secondary readout on the other 32.
IDIOM_TASKS = ("gdn_mixed_slots_f16", "gemv_q3_rowwise_7b_m2", "hc_norm4_inject_f32", "hc_post_mix_f16",
               "qmm_affine5_fewrow_bf16", "qmm_i4in_g32_rows_f32", "sort_rows_key_f16", "vmean_chunk_partials_f16")


def _tstats(v):
    v = [float(x) for x in v]
    if not v:
        return {"n_tasks": 0}
    ub, se = OB.upper_bound(v)
    m = float(np.mean(v))
    return {"mean": m, "p_signflip": OB.sign_flip_p(v), "SE": se, "t": (m / se) if se and se > 0 else float("nan"),
            "UB90": ub, "n_tasks": len(v)}


def idiom_split(task_d, task_dd):
    """D and D_diff on all tasks, on the 32 non-idiom tasks and on the 8 idiom tasks (+ the COMPILE-IDIOM ONLY flag
    inputs; the label itself is applied by the verdict at the judged step)."""
    out = {"idiom_tasks": list(IDIOM_TASKS)}
    for name, keep in (("all", lambda t: True), ("non_idiom_32", lambda t: t not in IDIOM_TASKS),
                       ("idiom_8", lambda t: t in IDIOM_TASKS)):
        out[name] = {"D": _tstats([v for t, v in sorted(task_d.items()) if keep(t)]),
                     "D_diff": _tstats([v for t, v in sorted(task_dd.items()) if keep(t)])}
    return out


def heldout_read(ho, lps, ref, masks, dd, s_ho=None):
    """Classic D (code_c, task-equal, one-sided sign-flip p, UB/SE), D on S_ho, the style guard on the positives
    (dP_prose over non-code answer tokens EOS excluded, dP_code over the code span), D_diff (ctx-5 masks), the
    task-level correlation of D_diff and D (PLAN_B20 S1), and the per-row records."""
    rows = [r for g in ho for r in g]
    cr = R0._code_rows(rows, lps, ref)
    by = {}
    for r in cr:
        by.setdefault(r["task"], []).append(r)
    task_d = {}
    for t, rs in sorted(by.items()):
        p = [x for x in rs if x["role"] == "pos"][0]
        ns = [x for x in rs if x["role"] == "neg"]
        task_d[t] = sum(p["c"] - x["c"] for x in ns) / len(ns)
    td = [task_d[t] for t in sorted(task_d)]
    prose, code = [], []
    for r in rows:
        if r["role"] != "pos":
            continue
        dlt = np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64)
        n = len(dlt)
        a, b = r["code_span"]
        pm = np.ones(n, bool)
        pm[a:b] = False
        pm[n - 1] = False  # EOS
        prose.append(float(dlt[pm].mean()) if pm.any() else 0.0)
        code.append(float(dlt[a:b].mean()))
    ub, se = OB.upper_bound(td)
    delta = {r["i"]: np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64) for r in rows}
    c_code = {x["i"]: x["c"] for x in cr}
    agg = dd.aggregate(ho, masks, delta, OB.sign_flip_p, code_c=c_code)
    out = {"heldout": dict(OB.train_aggregate(cr), task_D=task_d, D=float(np.mean(td)), p_signflip=OB.sign_flip_p(td),
                           UB=ub, SE=se, n_tasks=len(td)),
           "style": {"dP_prose": float(np.mean(prose)), "dP_code": float(np.mean(code)), "n_pos": len(prose)},
           "ddiff": {k: v for k, v in agg.items() if k != "pairs_detail"}, "ddiff_pairs": agg["pairs_detail"],
           "rows": cr}
    out["idiom_split"] = idiom_split(task_d, agg["task_D_diff"])
    common = [t for t in sorted(task_d) if t in agg["task_D_diff"]]
    if len(common) >= 3:
        x = np.asarray([task_d[t] for t in common]); y = np.asarray([agg["task_D_diff"][t] for t in common])
        cc = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        out["task_corr_Ddiff_D"] = {"pearson": cc, "n": len(common)}
    if s_ho is not None:
        sd = [task_d[t] for t in sorted(task_d) if t in s_ho]
        out["S_ho"] = {"D": float(np.mean(sd)) if sd else float("nan"), "p_signflip": OB.sign_flip_p(sd) if sd else None,
                       "n_tasks": len(sd)}
    return out


def train_read(tr_sub, lps, ref, masks, dd):
    """Dose readouts on the fixed training subset from one log-prob pass over its rows: masked-NLL mean over the
    positives (mean over rows of the mean NLL on M), classic train D (task-equal mean of c_p - c_n), train D_diff."""
    nll = []
    for g in tr_sub:
        p = g[0]
        lp = np.asarray(lps[R0.row_id(p)], np.float64)
        nll.append(float(-lp[p["mask"]].mean()))
    rows = [r for g in tr_sub for r in g]
    c = {r["i"]: OB.code_c(lps[R0.row_id(r)], ref[R0.row_id(r)], r["code_span"]) for r in rows}
    delta = {r["i"]: np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64) for r in rows}
    agg = dd.aggregate(tr_sub, masks, delta, OB.sign_flip_p, code_c=c)
    cls = dd.classic_D(tr_sub, c, OB.sign_flip_p)
    return {"masked_nll": {"mean": float(np.mean(nll)), "rows": nll}, "train_D": cls["D"], "train_D_detail": cls,
            "train_D_diff": agg["D_diff"], "train_D_diff_detail": {k: v for k, v in agg.items() if k != "pairs_detail"}}


def dose_zone(train_d_diff):
    """PLAN_CT 7 B2 zones on train D_diff: < 0.005 UNDOSED, 0.005-0.025 U-DOSE, >= 0.025 DOSED."""
    if not isinstance(train_d_diff, float) or not math.isfinite(train_d_diff):
        return "unmeasurable"
    return "UNDOSED" if train_d_diff < 0.005 else ("U-DOSE" if train_d_diff < 0.025 else "DOSED")


# The read path shared by the trainer (inline reads) and tools/b20_offpath_read.py (off-path reads): one definition.
def entry_shas(dirs):
    """entry dir -> the state.safetensors sha256 its (verified) receipt records (the reference sidecars' key)."""
    return {str(d): json.loads((Path(d) / "entry.json").read_text()).get("sha256") for d in sorted(set(map(str, dirs)))}


def zero_b(lora):
    """The same LoRA structure with every B = 0 (with scale 0: exactly the base) - the references' adapter."""
    out = {}
    for L, d in lora.items():
        out[L] = {}
        for site, pair in d.items():
            if not isinstance(pair, tuple):
                raise ValueError(f"zero_b: layer {L} site {site} is not an (A, B) pair")
            out[L][site] = (pair[0], mx.zeros_like(pair[1]))
    return out


def compute_references(reader, lora, out, ref_dir, chip, ds, entry_sha):
    """The scale-0 references of the held-out rows and the training subset (reference_cache over B = 0). A looped
    model computes them at one pass: the plain B20 chain bit for bit (tests/test_loop.py), so a B20 run's ref/ is
    reusable and the loop arm is read against the same base."""
    lists = {"heldout": ds.hrows, "train_subset": ds.trows}
    if not getattr(ds, "r0_read", True):  # MB1 --r0-heldout-read off: no round-0 held-out read, no reference
        del lists["heldout"]
    if getattr(ds, "rho_rows", None):
        lists["repair_ho"] = ds.rho_rows
    if getattr(ds, "pho_rows", None):
        lists["pair_ho"] = ds.pho_rows
    m = reader.model
    passes = getattr(m, "passes", None)
    if isinstance(m, LP.LoopModel):
        m.passes = 1
    try:
        return reference_cache(reader, lists, zero_b(lora), out, ref_dir, chip, entry_sha)
    finally:
        if isinstance(m, LP.LoopModel):
            m.passes = passes


def ipo_read(reader, lora, scale, ds, ref, dd, step):
    """Move B read: the round-0 held-out read (classic D, D_diff, style, drift) only when ds.r0_read (a reported
    diagnostic for MB1), the train subset (masked NLL + pos-vs-neg pair read) and --pair-heldout (solve-vs-fail pair
    read + the reported displacement flag: prompt-equal solve c >= PREREG_MB pair_solve_c_min)."""
    rd = {"objective": "ipo_code", "r0_heldout": bool(ds.r0_read)}
    if ds.r0_read:
        lps, _ = reader(ds.hrows, lora, scale, f"heldout:{step}")
        rd.update(heldout_read(ds.ho, lps, ref, ds.ho_masks, dd, ds.s_ho))
        rd["drift"] = drift_of(rd)
    tl, _ = reader(ds.trows, lora, scale, f"train_subset:{step}")
    rd["train"] = train_read_ipo(ds.tr_sub, tl, ref)
    if ds.pho_rows:
        pl, _ = reader(ds.pho_rows, lora, scale, f"pair_ho:{step}")
        rd["pair_ho"] = pair_read(ds.pho, pl, ref, PREREG_MB["pair_heldout_roles"])
        rd["pair_ho"]["displacement_ok"] = bool(rd["pair_ho"]["c_win"] >= PREREG_MB["pair_solve_c_min"])
    rd["step"] = step
    return rd


def ipo_step0_from_refs(reader, lora, scale, ds, ref, dd, log, n=2):
    """MB1 step 0 without the full read: the adapter is B = 0 exactly (checked here), so every read row's log pi IS its
    scale-0 reference. A 2-row bitwise check (the first reader batch of the pair held-out list, else the train subset:
    the same batch the reference pass ran) of the init adapter at the run scale against the references, then the
    step-0 read is computed FROM the references (no forward) and marked so. Mismatch -> stop."""
    if any(np.any(v) for k, v in T.lora_to_tensors(lora).items() if k.endswith("lora_b")):
        raise SystemExit("step 0 from references needs B == 0 exactly")
    rows = (ds.pho_rows or ds.trows)[:n]
    lps, mode = reader(rows, lora, scale, "step0_check")
    ok = all(np.array_equal(np.asarray(lps[R0.row_id(r)], np.float32), ref[R0.row_id(r)]) for r in rows)
    d = max(float(np.abs(np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)]).max()) for r in rows)
    rec = {"event": "step0_check", "rows": [r["i"] for r in rows], "mode": mode, "bitwise": ok, "max_abs_diff": d}
    log(rec)
    if not ok:
        raise SystemExit(f"step-0 check: B = 0 init at scale {scale} != the scale-0 references (max abs {d})")
    from_refs = lambda rs, lo, sc, tag: ({R0.row_id(r): ref[R0.row_id(r)] for r in rs}, "refs")  # noqa: E731
    rd0 = ipo_read(from_refs, lora, scale, ds, ref, dd, 0)
    rd0["step0"] = dict(rec, source="references (B = 0: log pi == the scale-0 reference)")
    return rd0


def ref_from_dir(run_dir, a, ds, base_identity, chip):
    """--ref-from <run dir>: the round-0 held-out references of an earlier run, accepted only when its run.json shows
    the same held-out rows file (sha), group list (sha, n), rows, reader batch, pack, chip, and every exported adapter
    of that run carries this run's base identity. Per row the reference_cache sidecar check (chip, reader mode, batch,
    list sha, entry state sha) still applies, and main() spot-checks 2 rows bitwise. Returns (ref dir, record)."""
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    h = run.get("heldout") or {}
    want = {"data_sha256": ds.ho_sha, "sha256": ds.ho_rec["sha256"], "n": ds.ho_rec["n"], "rows": len(ds.hrows),
            "groups_used": len(ds.ho)}
    bad = {k: [h.get(k), v] for k, v in want.items() if h.get(k) != v}
    got = {"chip": ((run.get("env") or {}).get("device") or {}).get("device_name"),
           "pack": (run.get("args") or {}).get("pack"), "read_batch": (run.get("args") or {}).get("read_batch")}
    for k, v in (("chip", chip), ("pack", a.pack), ("read_batch", a.read_batch)):
        if got[k] != v:
            bad[k] = [got[k], v]
    cfgs = sorted(run_dir.glob("ckpt/step-*/adapter/adapter_config.json"))
    ids = [json.loads(c.read_text()).get("base_identity") for c in cfgs]
    if not cfgs or any(x != base_identity for x in ids):
        bad["base_identity"] = f"{len(cfgs)} adapters, {sum(x == base_identity for x in ids)} with this base identity"
    if not (run_dir / "ref").is_dir():
        bad["ref"] = "no ref/ directory"
    if bad:
        raise SystemExit(f"--ref-from {run_dir}: not the same held-out reference setup: {bad}")
    return str(run_dir / "ref"), {"run": str(run_dir), "checked": sorted(want) + sorted(got) + ["base_identity"],
                                  "adapters_checked": len(cfgs)}


def full_read(reader, lora, scale, ds, ref, dd, step):
    """One read: held-out (classic D, S_ho, style, D_diff) and the training-subset dose readouts."""
    if getattr(ds, "ipo", False):  # Move B
        return ipo_read(reader, lora, scale, ds, ref, dd, step)
    lps, _ = reader(ds.hrows, lora, scale, f"heldout:{step}")
    rd = heldout_read(ds.ho, lps, ref, ds.ho_masks, dd, ds.s_ho)
    tl, _ = reader(ds.trows, lora, scale, f"train_subset:{step}")
    if getattr(ds, "rt", False):
        rd["train"] = train_read_rt(ds.tr_sub, tl, ref)
        rd["drift"] = drift_of(rd)
        if ds.rho_rows:
            rl, _ = reader(ds.rho_rows, lora, scale, f"repair_ho:{step}")
            rd["repair_ho"] = repair_ho_read(ds.rho_rows, rl, ref)
    else:
        rd["train"] = train_read(ds.tr_sub, tl, ref, ds.tr_masks, dd)
        rd["train"]["dose_zone"] = dose_zone(rd["train"]["train_D_diff"])
    rd["step"] = step
    return rd


def step0_check(rd0, n_hrows):
    """REVIEW_ROUND1 B3: with B == 0, c_r == 0 and c_full == 0 exactly on EVERY held-out row and the train subset's D /
    D_diff == 0 (fail closed)."""
    if rd0.get("objective") == "ipo_code":  # Move B: every read row (round-0 held-out if read, train subset, pair
        hr = rd0.get("rows", [])            # held-out) has c == c_full == 0
        if rd0.get("r0_heldout") and len(hr) != n_hrows:
            raise SystemExit(f"step-0 reference check: {len(hr)} held-out rows read, {n_hrows} expected")
        bad = [(x["i"], x["c"], x["c_full"]) for x in hr + rd0["train"]["pair"]["rows"] + rd0.get("pair_ho", {}).get("rows", [])
               if x["c"] != 0.0 or x["c_full"] != 0.0]
        if bad:
            raise SystemExit(f"step-0 reference check: {len(bad)} rows with c != 0 with B = 0 (first {bad[:5]})")
        return
    bad = [(r["i"], r["c"], r["c_full"]) for r in rd0["rows"] if r["c"] != 0.0 or r["c_full"] != 0.0]
    if bad or len(rd0["rows"]) != n_hrows:
        raise SystemExit(f"step-0 reference check: {len(bad)} of {n_hrows} held-out rows have c_r != 0 with B = 0 "
                         f"(first {bad[:5]})")
    if "dP_full" in rd0["train"]:  # RT: no train D; the train subset and the repair held-out rows must read 0 too
        if rd0["train"]["dP_full"] != 0.0 or any(x["dP_full"] != 0.0 for x in rd0.get("repair_ho", {}).get("rows", [])):
            raise SystemExit("step-0 reference check: train subset / repair held-out dP != 0 with B = 0")
    elif rd0["train"]["train_D"] != 0.0 or rd0["train"]["train_D_diff"] != 0.0:
        raise SystemExit("step-0 reference check: train subset D / D_diff != 0 with B = 0")


def add_nll_drop(rd, nll0):
    rd["train"]["masked_nll_drop"] = nll0 - rd["train"]["masked_nll"]["mean"]
    rd["train"]["masked_nll_step0"] = nll0
    return rd


def read_log_record(rd):
    """The one-line 'heldout_read' log summary of a read."""
    if rd.get("objective") == "ipo_code":  # Move B
        summ = lambda x: {k: v for k, v in x.items() if k not in ("rows", "per_prompt")}  # noqa: E731
        r0 = ({"D": rd["heldout"]["D"], "D_diff": rd["ddiff"]["D_diff"], "drift": rd["drift"], **rd["style"]}
              if rd.get("r0_heldout") else {})
        return {"event": "heldout_read", "step": rd["step"], **r0, "masked_nll": rd["train"]["masked_nll"]["mean"],
                "masked_nll_drop": rd["train"].get("masked_nll_drop"), "train_pair": summ(rd["train"]["pair"]),
                "pair_ho": summ(rd["pair_ho"]) if "pair_ho" in rd else None, "step0": rd.get("step0")}
    if "drift" in rd:  # RT
        return {"event": "heldout_read", "step": rd["step"], "D": rd["heldout"]["D"], "D_diff": rd["ddiff"]["D_diff"],
                "drift": rd["drift"], "masked_nll": rd["train"]["masked_nll"]["mean"],
                "masked_nll_drop": rd["train"].get("masked_nll_drop"),
                "repair_ho": {k: v for k, v in rd.get("repair_ho", {}).items() if k != "rows"}, **rd["style"]}
    if rd["step"] == 0:
        return {"event": "heldout_read", "step": 0, "D": rd["heldout"]["D"], "D_diff": rd["ddiff"]["D_diff"],
                "masked_nll": rd["train"]["masked_nll"]["mean"], **rd["style"]}
    return {"event": "heldout_read", "step": rd["step"], "D": rd["heldout"]["D"], "p": rd["heldout"]["p_signflip"],
            "D_diff": rd["ddiff"]["D_diff"], "p_diff": rd["ddiff"]["p_one_sided"], "train_D": rd["train"]["train_D"],
            "train_D_diff": rd["train"]["train_D_diff"], "dose_zone": rd["train"]["dose_zone"],
            "masked_nll_drop": rd["train"]["masked_nll_drop"], **rd["style"]}


# ------------------------------------------------------------------------------------------------ args / main
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--pack", "--entries", "--data", "--arm", "--data-sha", "--train-bindings", "--heldout-data",
              "--heldout-groups", "--base-identity", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("--heldout-summary", default=None)
    ap.add_argument("--s-ho", default=None, help="S_ho.json ({'S_ho': [tasks]}): D on the sensitivity subset")
    ap.add_argument("--ref-dir", default=None, help="scale-0 references (this trainer's sidecar format; all-or-nothing)")
    ap.add_argument("--init", default=None, help="init.safetensors of an earlier B20 run (same draw); default: fresh draw")
    ap.add_argument("--ddiff-probe", default=str(DDIFF_DEFAULT), help="kforge tools/round1/ddiff_probe.py (import by path)")
    ap.add_argument("--lr", type=float, required=True, help="1e-4 or 3e-4 (pre-registered pilot choice)")
    ap.add_argument("--producer", default="dsv41-cpu")
    ap.add_argument("--row-cap", type=int, default=8192)
    ap.add_argument("--read-batch", type=int, default=PREREG["rows_per_pass"], help="rows per forward in the reads")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    ap.add_argument("--comp-wkv", action="store_true",
                    help="also train a comp_wkv LoRA at the L20 compressor (the long-range KV layers 21-39 read)")
    ap.add_argument("--pilot", action="store_true", help="16 steps, ckpt + full reads at 16 (run marked PILOT)")
    ap.add_argument("--max-steps", type=int, default=None, help="SMOKE ONLY (refused unless --smoke)")
    ap.add_argument("--smoke", action="store_true", help="no pre-registration check on steps; marks the run SMOKE")
    ap.add_argument("--smoke-groups", type=int, default=None, help="SMOKE ONLY: train on the first N groups")
    ap.add_argument("--smoke-heldout", type=int, default=None, help="SMOKE ONLY: read the first N held-out groups")
    ap.add_argument("--no-power-check", action="store_true")
    # 2026-11-05 resume (b20-main power-stopped at step 80, battery 14%): continue a FULL run from its checkpoint with
    # the same data order, adapter and Adam state; references reused from the original run; step-0 read not redone.
    ap.add_argument("--resume", default=None, help="ckpt dir (ckpt/step-NNNNNN) of --resume-run to continue from")
    ap.add_argument("--resume-run", default=None, help="the original run dir (heldout-step-000000.json, ref/)")
    ap.add_argument("--resume-validate-steps", type=int, default=None,
                    help="VALIDATION ONLY: run this many steps after the resume point, then exit (no ckpt, no read)")
    ap.add_argument("--trim-tail", action="store_true",
                    help="section 13.1: training steps forward each positive only up to its last supervised token in M")
    ap.add_argument("--stream", action="store_true",
                    help="section 13.2: launch before every entry exists; steps wait for verified entries")
    ap.add_argument("--stream-max-wait-h", type=float, default=6.0, help="--stream: cumulative wait cap (hours)")
    ap.add_argument("--stream-poll-s", type=float, default=60.0, help="--stream: poll interval (seconds)")
    ap.add_argument("--offpath-reads", action="store_true",
                    help="section 13.3: no reads in the trainer; READ_REQUESTs for tools/b20_offpath_read.py")
    ap.add_argument("--objective", choices=("sft_diff", "sft_full", "ipo_code"), default="sft_diff",
                    help="sft_full = repair-trajectory SFT (PREREG_RT); ipo_code = Move B pairwise code-span IPO "
                         "(PREREG_MB); default = B20 exactly")
    ap.add_argument("--variant", default=None, help="sft_full: RT1-Q (no comp_wkv), RT1-KV (--comp-wkv) or RT1-P (q+o pilot: wq_a,wq_b,wo_b r16 a32, lr 5e-5); ipo_code: MB1 (wq_a,wq_b,wo_b r16 a32, lr 5e-5 or 1e-4)")
    ap.add_argument("--repair-heldout", default=None, help="sft_full only: rt-ho.rows.jsonl (measurement-only read)")
    ap.add_argument("--repair-heldout-sha", default=None, help="sha256 of --repair-heldout (pre-registered)")
    ap.add_argument("--pair-heldout", default=None,
                    help="ipo_code only: measurement-only same-prompt rows (roles ho_solve / ho_fail, grouped per prompt)")
    ap.add_argument("--pair-heldout-sha", default=None, help="sha256 of --pair-heldout (pre-registered)")
    ap.add_argument("--ipo-tau", type=float, default=None, help="ipo_code only: must equal PREREG_MB (0.05)")
    ap.add_argument("--ipo-anchor-lambda", type=float, default=None, help="ipo_code only: must equal PREREG_MB (1.0)")
    ap.add_argument("--ipo-coef-pass", choices=PREREG_MB["coef_pass_choices"], default=None,
                    help="ipo_code only: coefficient pass on the grad pass's sub-batches: fwd = Model.logprobs_batched "
                         "(default), grads = rows_grads with a zero cotangent (same function as the grad pass, +1 backward)")
    ap.add_argument("--ref-from", default=None,
                    help="ipo_code only: an earlier run dir whose round-0 held-out references are reused (provenance-"
                         "checked: rows / groups sha, pack, chip, reader batch, base identity; 2 rows re-checked bitwise)")
    ap.add_argument("--r0-heldout-read", choices=PREREG_MB["r0_heldout_read_choices"], default=None,
                    help="ipo_code only: end (default) = the round-0 held-out read as a reported diagnostic at the end "
                         "(step 0 from references); off = no round-0 held-out read and no reference for it")
    ap.add_argument("--full-step0-read", action="store_const", const=True, default=None,
                    help="ipo_code only: run the full step-0 read instead of the references + 2-row bitwise check")
    ap.add_argument("--lora-round", choices=block.LORA_ROUNDS, default="trainer",
                    help="LoRA rounding: trainer = (base_f32 + scale z) rounded once (default); sushi = what sushi "
                         "serves, bf16(base) + bf16(scale z) (block.set_lora_round)")
    fa = ap.add_argument_group("fast-path exact speedups (default off; see tools/rt_fastpath_check.py)")
    fa.add_argument("--fast-rpp", type=int, default=None, help="rows per pass in a training step (PREREG 2)")
    fa.add_argument("--fast-prefetch", type=int, default=0, help="read N experts ahead in a background thread")
    fa.add_argument("--fast-lazy-decode", action="store_true", help="no per-expert eval after the decode")
    fa.add_argument("--fast-expert-f32", action="store_true", help="decode experts to fp32 once per pass")
    fa.add_argument("--fast-expert-cache-gb", type=float, default=0.0, help="decoded expert-bank LRU budget (GB)")
    fa.add_argument("--fast-spec-batch", action="store_true", help="layer 20 (spec) over the sub-batch, not per row")
    fa.add_argument("--fast-compile", action="store_true", help="mx.compile the swiglu activation core")
    # B20 + loop (docs/LOOP_B20.md): the same pre-registered B20 run with a looped core span added on top
    lg = ap.add_argument_group("loop (B20 + looped core; absent = the B20 run unchanged)")
    lg.add_argument("--loop-core", default=None, help="inclusive core span, e.g. 28-35 (inside layers 21-39)")
    lg.add_argument("--loop-passes", type=int, default=2, help="trained passes T over the core (>= 2)")
    lg.add_argument("--loop-lora", choices=("tied", "separate"), default="tied",
                    help="tied: every pass uses the layer's own LoRA (B20's parameters + the entries); separate: "
                         "passes >= 1 get their own copy (looped-Qwen layout)")
    lg.add_argument("--loop-entry-rank", type=int, default=64)
    lg.add_argument("--loop-lr-mult", type=float, default=3.0,
                    help="lr of the loop parameters = this x --lr (looped Qwen: gates 1e-4 vs LoRA 3e-5)")
    lg.add_argument("--loop-seed", type=int, default=4242, help="the loop parameters' own PCG64 draw")
    lg.add_argument("--loop-init", default=None, help="a loop dir (loop_config.json + loop.safetensors) to start from")
    lg.add_argument("--loop-low-mem", action="store_true",
                    help="recompute the FFN side in the backward (keep_ffn_side=False): ~160 MB per visit per 3k-token "
                         "row less, slower")
    return ap.parse_args(argv)


def loop_spec_from_args(a):
    if not a.loop_core:
        return None
    try:
        lo, hi = (int(x) for x in a.loop_core.split("-"))
    except ValueError:
        raise SystemExit(f"--loop-core {a.loop_core!r}: expected START-END (inclusive), e.g. 28-35")
    lo_l, hi_l = PREREG["layers"]
    if not lo_l <= lo <= hi <= hi_l:
        raise SystemExit(f"--loop-core {lo}-{hi} must lie inside the trained layers {lo_l}-{hi_l}")
    return LP.LoopSpec(lo, hi + 1, passes=a.loop_passes, lora_mode=a.loop_lora, entry_rank=a.loop_entry_rank,
                       seed=a.loop_seed)


def all_params(lora, loop):
    t = T.lora_to_tensors(lora)
    if loop is not None:
        t.update(LP.loop_to_tensors(loop))
    return t


def split_params(params, model, sites):
    lora = T.tensors_to_lora({k: v for k, v in params.items() if not LP.is_loop_key(k)}, model.layers, sites)
    if not isinstance(model, LP.LoopModel):
        return lora, None
    return lora, LP.tensors_to_loop({k: v for k, v in params.items() if LP.is_loop_key(k)}, model.spec)


def loop_init(a, model, lora, out):
    """Fresh loop parameters (init_loop, own seed) or --loop-init, saved to <out>/loop-init (sha in run.json)."""
    if a.loop_init:
        spec, loop = LP.load_loop(a.loop_init, model_sites())
        if spec != model.spec:
            raise SystemExit(f"--loop-init {a.loop_init}: spec {spec} != {model.spec}")
        src = {"source": "dir", "path": a.loop_init}
    else:
        loop = LP.init_loop(model.spec, lora, model.cfg["hidden_size"], model.cfg["hc_mult"])
        src = {"source": "fresh", "seed": model.spec.seed, "drawn_by": "loop.init_loop"}
    d = out / "loop-init"
    if d.exists():  # --resume into the same out dir
        cfg = json.loads((d / "loop_config.json").read_text())
    else:
        cfg = LP.save_loop(d, model.spec, loop, training={"init": True})
    return loop, cfg["loop_sha256"], src



def _refuse_ipo_flags(a, what):
    on = [k for k in IPO_ARGS if getattr(a, k, None) is not None]
    if on:
        raise SystemExit(f"--{', --'.join(k.replace('_', '-') for k in on)}: ipo_code only; refused for {what}")


def check_prereg_ipo(a):
    """Fail-closed checks of the Move B variant (PREREG_MB). Fills --ipo-tau / --ipo-anchor-lambda / --ipo-coef-pass
    when unset and refuses any other tau / lambda; sites / rank / alpha come only from variant_lora (no flag can change
    them; check_rank refuses an --init of another rank). The B20 / RT-only modes are refused: --comp-wkv, --trim-tail
    (cuts at the sft mask), --stream, --offpath-reads (the off-path reader has no ipo reads), --pilot, --repair-heldout.
    The --fast-* flags are objective-agnostic (forward/backward kernels and batching only; the coefficient pass runs on
    the grad pass's own sub-batches, and the per-row bitwise coupling check guards them) and are accepted.
    Steps depend on the frozen data (mb_schedule): returns (None, None, None, mode)."""
    P = PREREG_MB
    if a.variant not in P["variants"]:
        raise SystemExit(f"--objective ipo_code needs --variant in {P['variants']}")
    lrs = P["variant_lora"][a.variant]["lr_choices"]
    if a.lr not in lrs:
        raise SystemExit(f"--lr must be one of {lrs} for --variant {a.variant} (pre-registered)")
    for k in ("ipo_tau", "ipo_anchor_lambda"):
        if getattr(a, k) is None:
            setattr(a, k, P[k])
        if getattr(a, k) != P[k]:
            raise SystemExit(f"--{k.replace('_', '-')} {getattr(a, k)} != pre-registered {P[k]}")
    if a.ipo_coef_pass is None:
        a.ipo_coef_pass = P["coef_pass_default"]
    if a.comp_wkv:
        raise SystemExit(f"--comp-wkv: --variant {a.variant} has no comp_wkv (pre-registered sites {P['variant_lora'][a.variant]['sites']})")
    if a.trim_tail or a.stream or a.offpath_reads:
        raise SystemExit("--trim-tail / --stream / --offpath-reads are B20 speedups; refused for ipo_code")
    if a.pilot:
        raise SystemExit("--pilot is a B20 mode; ipo_code has no pilot (use --smoke --max-steps for the gate)")
    if a.repair_heldout or a.repair_heldout_sha:
        raise SystemExit("--repair-heldout / --repair-heldout-sha belong to --objective sft_full")
    if (a.max_steps is not None or a.smoke_groups is not None or a.smoke_heldout is not None) and not a.smoke:
        raise SystemExit("--max-steps / --smoke-groups / --smoke-heldout are smoke-only flags")
    if not a.smoke and not a.pair_heldout:
        raise SystemExit("--pair-heldout is pre-registered for the full ipo_code run")
    if bool(a.pair_heldout) != bool(a.pair_heldout_sha):
        raise SystemExit("--pair-heldout and --pair-heldout-sha go together")
    if a.r0_heldout_read is None:
        a.r0_heldout_read = "end"
    if a.ref_from and (a.ref_dir or a.resume or a.r0_heldout_read == "off"):
        raise SystemExit("--ref-from excludes --ref-dir / --resume / --r0-heldout-read off")
    return None, None, None, ("SMOKE" if a.smoke else "FULL")


def check_prereg_rt(a):
    """Fail-closed checks of the repair-trajectory variant; steps depend on the frozen data (rt_schedule), so this
    returns (None, None, None, mode)."""
    _refuse_ipo_flags(a, "--objective sft_full")
    if a.variant not in PREREG_RT["variants"]:
        raise SystemExit(f"--objective sft_full needs --variant in {PREREG_RT['variants']}")
    if (a.variant == "RT1-KV") != bool(a.comp_wkv):
        raise SystemExit(f"--variant {a.variant} and --comp-wkv {a.comp_wkv} disagree (RT1-KV <=> --comp-wkv)")
    lrs = PREREG_RT["variant_lora"].get(a.variant, {}).get("lr_choices", PREREG_RT["lr_choices"])
    if a.lr not in lrs:
        raise SystemExit(f"--lr must be one of {lrs} for --variant {a.variant} (pre-registered)")
    if a.trim_tail or a.stream or a.offpath_reads:
        raise SystemExit("--trim-tail / --stream / --offpath-reads are B20 speedups; refused for the RT variant")
    if a.pilot:
        raise SystemExit("--pilot is a B20 mode; the RT variant has no pilot (use --smoke --max-steps for the gate)")
    if (a.max_steps is not None or a.smoke_groups is not None or a.smoke_heldout is not None) and not a.smoke:
        raise SystemExit("--max-steps / --smoke-groups / --smoke-heldout are smoke-only flags")
    if not a.smoke and not a.repair_heldout:
        raise SystemExit("--repair-heldout is pre-registered for the full RT run")
    if a.repair_heldout and not a.repair_heldout_sha:
        raise SystemExit("--repair-heldout needs --repair-heldout-sha")
    return None, None, None, ("SMOKE" if a.smoke else "FULL")


def check_prereg(a):
    """Fail-closed argument checks; returns (steps_total, ckpt_steps, judged, mode)."""
    if getattr(a, "objective", "sft_diff") == "ipo_code":
        return check_prereg_ipo(a)
    if getattr(a, "objective", "sft_diff") == "sft_full":
        return check_prereg_rt(a)
    if getattr(a, "variant", None) or getattr(a, "repair_heldout", None):
        raise SystemExit("--variant / --repair-heldout belong to --objective sft_full")
    _refuse_ipo_flags(a, "the B20 objective sft_diff")
    if a.lr not in PREREG["lr_choices"]:
        raise SystemExit(f"--lr must be one of {PREREG['lr_choices']} (pre-registered pilot choice)")
    if (a.max_steps is not None or a.smoke_groups is not None or a.smoke_heldout is not None) and not a.smoke:
        raise SystemExit("--max-steps / --smoke-groups / --smoke-heldout are smoke-only flags")
    if a.smoke and a.pilot:
        raise SystemExit("--smoke and --pilot are exclusive")
    if not (a.stream_max_wait_h > 0 and a.stream_poll_s > 0):
        raise SystemExit("--stream-max-wait-h and --stream-poll-s must be > 0")
    if a.pilot:
        return PREREG["pilot_steps"], (PREREG["pilot_steps"],), PREREG["pilot_steps"], "PILOT"
    if a.smoke:
        n = a.max_steps or PREREG["steps"]
        return n, tuple(s for s in PREREG["ckpt_steps"] if s <= n), n, "SMOKE"
    return PREREG["steps"], PREREG["ckpt_steps"], PREREG["judged"], "FULL"


def model_spec():
    lo, hi = PREREG["layers"]
    return {"layers": range(lo, hi + 1), "boundary": PREREG["boundary"],
            "frozen_spec_layers": tuple(PREREG["frozen_spec_layers"])}


def build_model(pack, spec=None, low_mem=False):
    if spec is None:
        return T.Model(pack, **model_spec())
    m = LP.LoopModel(pack, spec, **model_spec())
    m.keep_ffn_side = not low_mem
    return m


def lora_cfg(a=None):
    """(sites csv, rank, alpha) of the run: PREREG_RT variant_lora for an sft_full variant that has an entry (RT1-P),
    PREREG_MB variant_lora for an ipo_code variant (MB1), else the B20 PREREG values (B20, RT1-Q, RT1-KV)."""
    table = {"sft_full": PREREG_RT["variant_lora"], "ipo_code": PREREG_MB["variant_lora"]}
    v = table.get(getattr(a, "objective", "sft_diff"), {}).get(getattr(a, "variant", None), {})
    return v.get("sites", PREREG["sites"]), int(v.get("rank", PREREG["rank"])), float(v.get("alpha", PREREG["alpha"]))


def model_sites(a=None):
    want = lora_cfg(a)[0].split(",")
    sites = tuple(s for s in block.SITES if s in want)
    if len(sites) != len(want):
        raise SystemExit(f"sites {sites} != the {len(want)} pre-registered sites {want}")
    return sites


class _CkArgs:
    """rank / alpha / objective written into every exported adapter_config (R0.save_ckpt -> T.export_adapter)."""

    def __init__(self, a=None):
        _, self.rank, self.alpha = lora_cfg(a)
        self.objective = getattr(a, "objective", "sft_diff")


def lora_from_file(path, model, sites, comp_wkv, label="--init"):
    """A LoRA tensor file (init.safetensors or an exported adapter.safetensors) -> lora, exactly as the trainer's --init
    path: tensors_to_lora on the model's layers x sites (+ comp_layers), refusing any other tensor set and a comp_wkv
    presence that differs from comp_wkv."""
    tensors = T.load_tensors(path)
    lora = T.tensors_to_lora(tensors, model.layers, sites)
    if set(tensors) != set(T.lora_to_tensors(lora)):
        raise SystemExit(f"{label} {path}: tensors do not match layers {model.layers} x sites {sites}")
    if bool(T.comp_layers(tensors)) != bool(comp_wkv):
        raise SystemExit(f"{label} {path}: comp_wkv layers {T.comp_layers(tensors)} vs --comp-wkv {comp_wkv}")
    return lora


def check_rank(lora, b_zero, rank=None):
    rank = PREREG["rank"] if rank is None else rank
    tl = T.lora_to_tensors(lora)
    if b_zero and any(np.any(v) for k, v in tl.items() if k.endswith("lora_b")):
        raise SystemExit("init B != 0")
    for k, v in tl.items():
        r = v.shape[1] if k.endswith("lora_a") else v.shape[0]
        if r != rank:
            raise SystemExit(f"init {k}: rank {r} != {rank}")


def prepare(a, dd, idx, work, train_missing_ok=False):
    """Data for training and reads (the trainer and the off-path reader call this one function): the B20 groups (sha
    checked), the listed held-out groups of the round-0 file (+ S_ho), the leak check, the data-seed permutation (smoke
    truncation after it), the fixed training subset and the ctx-5 read masks. `a` needs data, data_sha, row_cap,
    heldout_data, heldout_summary, heldout_groups, s_ho, smoke, smoke_groups, smoke_heldout."""
    rt = getattr(a, "objective", "sft_diff") == "sft_full"
    ipo = getattr(a, "objective", "sft_diff") == "ipo_code"
    if ipo:
        groups, dsha, strata = load_ipo_groups(a.data, idx, a.row_cap)
    elif rt:
        groups, dsha, strata = load_rt_groups(a.data, idx, a.row_cap)
    else:
        groups, dsha, strata = load_b20_groups(a.data, idx, a.row_cap, dd, missing_ok=train_missing_ok)
    if dsha != a.data_sha:
        raise SystemExit(f"--data sha {dsha} != pre-registered --data-sha {a.data_sha}")
    # held-out: the listed groups of the round-0 file (this host holds entries for those rows only)
    ho_sha = hashlib.sha256(Path(a.heldout_data).read_bytes()).hexdigest()
    if a.heldout_summary is not None and R0._summary_sha(a.heldout_summary, a.heldout_data) != ho_sha:
        raise SystemExit(f"{a.heldout_data}: sha {ho_sha} != summary")
    sub = dd.subset_rows(a.heldout_data, a.heldout_groups, work)
    r0groups = R0.load_groups(sub, idx, a.row_cap, None)
    ho_ids, ho_rec = R0.read_group_file(a.heldout_groups, r0groups)
    ho = [g for g in r0groups if g[0]["group"] in ho_ids]
    if len(ho) != PREREG["heldout_groups"] and not (a.smoke and a.smoke_heldout):
        raise SystemExit(f"held-out groups: {len(ho)} != {PREREG['heldout_groups']}")
    if a.smoke and a.smoke_heldout:
        ho = ho[:a.smoke_heldout]
    if any(not r.get("code_span") for g in ho for r in g):
        raise SystemExit("held-out rows without code_span")
    ho_tasks = {g[0]["task"] for g in ho}
    leak = sorted({r["task"] for g in groups for r in g} & ho_tasks)
    if leak:
        raise SystemExit(f"training rows on held-out tasks: {leak}")
    rho_rows, rho_rec = [], None
    if rt and getattr(a, "repair_heldout", None):
        rho, rho_sha, rho_counts = load_rt_heldout(a.repair_heldout, idx, a.row_cap)
        if rho_sha != a.repair_heldout_sha:
            raise SystemExit(f"--repair-heldout sha {rho_sha} != pre-registered {a.repair_heldout_sha}")
        rleak = sorted({r["task"] for g in groups for r in g} & {g[0]["task"] for g in rho})
        if rleak:
            raise SystemExit(f"training rows on repair held-out tasks: {rleak}")
        rho_rows = [g[0] for g in rho]
        rho_rec = {"path": a.repair_heldout, "sha256": rho_sha, "strata": rho_counts, "rows": len(rho_rows)}
    pho, pho_rows, pho_rec = [], [], None
    if ipo and getattr(a, "pair_heldout", None):
        pho, pho_sha, pho_counts = load_pair_heldout(a.pair_heldout, idx, a.row_cap)
        if pho_sha != a.pair_heldout_sha:
            raise SystemExit(f"--pair-heldout sha {pho_sha} != pre-registered {a.pair_heldout_sha}")
        pleak = sorted({r["task"] for g in groups for r in g} & {g[0]["task"] for g in pho})
        if pleak:
            raise SystemExit(f"training rows on pair held-out tasks: {pleak}")
        pho_rows = [r for g in pho for r in g]
        seen = {R0.row_id(r) for g in groups for r in g} | {R0.row_id(r) for g in ho for r in g}
        dup = [r["i"] for r in pho_rows if R0.row_id(r) in seen]
        if dup:
            raise SystemExit(f"--pair-heldout rows {dup[:8]} duplicate training / held-out rows")
        pho_rec = {"path": a.pair_heldout, "sha256": pho_sha, "roles": pho_counts, "prompts": len(pho),
                   "rows": len(pho_rows)}
    s_ho = None
    if a.s_ho is not None:
        s_ho = set(json.loads(Path(a.s_ho).read_text())["S_ho"])
        if not s_ho <= {g[0]["task"] for g in r0groups if g[0]["group"] in ho_ids}:
            raise SystemExit("S_ho tasks are not all held-out tasks")
    rng = np.random.default_rng(PREREG["data_seed"])
    perm = rng.permutation(len(groups))
    groups = [groups[int(k)] for k in perm]
    perm_sha = hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest()
    if a.smoke and a.smoke_groups:
        groups = groups[:a.smoke_groups]
        perm = perm[:a.smoke_groups]
    tr_sub = train_subset(groups)
    return SimpleNamespace(groups=groups, perm=perm, perm_sha=perm_sha, dsha=dsha, strata=strata, ho=ho,
                           hrows=[r for g in ho for r in g], ho_rec=ho_rec, ho_sha=ho_sha, s_ho=s_ho, tr_sub=tr_sub,
                           trows=[r for g in tr_sub for r in g], ho_masks=dd.pair_masks(ho, PREREG["ctx_read"]),
                           tr_masks=None if (rt or ipo) else dd.pair_masks(tr_sub, PREREG["ctx_read"]), rt=rt,
                           rho_rows=rho_rows, rho_rec=rho_rec, ipo=ipo, pho=pho, pho_rows=pho_rows, pho_rec=pho_rec,
                           r0_read=not (ipo and getattr(a, "r0_heldout_read", None) == "off"))


READ_ARGS = ("pack", "entries", "data", "data_sha", "heldout_data", "heldout_groups", "heldout_summary", "s_ho",
             "ddiff_probe", "read_batch", "row_cap", "comp_wkv", "smoke", "smoke_groups", "smoke_heldout", "arm")


def write_read_request(d, step, a, out, ds, init_sha, allowed, chip):
    """--offpath-reads: <ckpt>/READ_REQUEST (atomic rename) - what tools/b20_offpath_read.py needs for this step."""
    cfg = json.loads((d / "adapter" / "adapter_config.json").read_text())
    req = {"step": step, "run_dir": str(out), "adapter": str(d / "adapter"), "adapter_sha256": cfg["adapter_sha256"],
           "rank": cfg["rank"], "alpha": cfg["alpha"], "init_sha256": init_sha, "data_sha256": ds.dsha,
           "heldout_data_sha256": ds.ho_sha, "perm_sha256": ds.perm_sha,
           "train_subset_group_ids": [g[0]["group"] for g in ds.tr_sub], "heldout_rows": len(ds.hrows),
           "train_bindings": allowed, "trainer_chip": chip, "args": {k: getattr(a, k) for k in READ_ARGS},
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = d / "READ_REQUEST.tmp"
    tmp.write_text(json.dumps(req, indent=1, default=str))
    os.replace(tmp, d / "READ_REQUEST")
    return req


def draw_or_load_init(a, model, sites, out):
    """A fresh seeded init (B = 0) written to <out>/init.safetensors, or --init re-read (same layers x sites, B = 0)."""
    rank = lora_cfg(a)[1]
    if a.init is None:
        lora = T.init_lora(model.weights, model.layers, sites, rank, PREREG["seed"])
        if a.comp_wkv:  # PLAN_B20 section 12: comp_wkv at L20 (own PCG64 stream: the 8-site draws are unchanged)
            lora = T.init_comp_lora(lora, model.spec_weights[model.spec_kv_source], model.spec_kv_source,
                                    rank, PREREG["seed"])
        path = out / "init.safetensors"
        sha = T.save_tensors(T.lora_to_tensors(lora), path)
        src = {"source": "fresh", "seed": PREREG["seed"], "rank": rank, "drawn_by": "stqtrain.init_lora",
               "comp_wkv": ([model.spec_kv_source] if a.comp_wkv else []),
               "comp_drawn_by": ("stqtrain.init_comp_lora (own PCG64(seed) stream)" if a.comp_wkv else None)}
    else:
        lora = lora_from_file(a.init, model, sites, a.comp_wkv)
        path, sha = Path(a.init), T.file_sha256(a.init)
        src = {"source": "file", "path": str(path)}
    check_rank(lora, b_zero=True, rank=rank)
    return lora, sha, dict(src, path=str(path))


def main(argv=None):
    """The trainer; the process-wide block switches (--fast-*, --lora-round) are restored to their defaults on exit."""
    try:
        return _main(argv)
    finally:
        block.set_fast()
        block.set_lora_round()


def _main(argv=None):
    a = parse_args(argv)
    steps_total, ckpt_steps, judged, mode = check_prereg(a)
    fast_on = fast_config(a)  # refuse a bad --fast-rpp before any work
    block.set_lora_round(a.lora_round)  # before any forward (references, reads, steps)
    dd = load_ddiff(a.ddiff_probe)
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = require_tier_a()
    if not a.no_power_check:
        why = power.preflight()
        if why:
            raise SystemExit(f"power preflight refuses: {why}")
    out = Path(a.out)
    if bool(a.resume) != bool(a.resume_run):
        raise SystemExit("--resume and --resume-run go together")
    if a.resume_validate_steps is not None and not a.resume:
        raise SystemExit("--resume-validate-steps needs --resume")
    if a.resume and a.offpath_reads:
        raise SystemExit("--resume supports the inline-read run only")
    lspec = loop_spec_from_args(a)
    if lspec is not None and a.offpath_reads:
        raise SystemExit("--loop-core: the off-path reader is not loop-aware (use the inline reads)")
    if lspec is not None and a.objective != "sft_diff":
        raise SystemExit("--loop-core runs on the B20 objective (sft_diff) only")
    if a.resume:
        orig = json.loads((Path(a.resume_run) / "run.json").read_text()).get("lora_round", "trainer")
        if orig != a.lora_round:
            raise SystemExit(f"--resume: --lora-round {a.lora_round} != the original run's {orig}")
    if a.resume and a.ref_dir is None:
        a.ref_dir = str(Path(a.resume_run) / "ref")
    out.mkdir(parents=True, exist_ok=bool(a.resume))
    log = lambda rec: R0.log(out, rec)  # noqa: E731
    env = benchlib.environment(TREE)
    sites = model_sites(a)
    base_identity = json.loads(Path(a.base_identity).read_text())["base_identity"]
    t0 = time.perf_counter()
    model = build_model(a.pack, lspec, a.loop_low_mem)
    roots = [Path(r) for r in a.entries.split(",")]
    idx = T.index_entries(*roots, skip_rsync_tmp=a.stream)
    work = out / "work"
    work.mkdir(exist_ok=bool(a.resume))
    ds = prepare(a, dd, idx, work, train_missing_ok=a.stream)
    groups, hrows, tr_sub, trows = ds.groups, ds.hrows, ds.tr_sub, ds.trows
    rows = [r for g in groups for r in g]
    rt, read_steps = ds.rt, None
    if rt:  # the schedule follows the frozen data size (PREREG_RT); smoke = --max-steps, read at the end only
        if a.smoke:
            steps_total = a.max_steps or 1
            ckpt_steps, read_steps, e1, e2 = (), (), steps_total, steps_total
        else:
            steps_total, ckpt_steps, read_steps, e1 = rt_schedule(len(groups))
            e2 = steps_total
        judged = "rt_judged"
    ipo = ds.ipo
    if ipo:  # Move B: one epoch, judged = its end (fixed); smoke = --max-steps, read at the end only
        if a.smoke:
            steps_total = a.max_steps or 1
            ckpt_steps, judged = (), steps_total
        else:
            steps_total, ckpt_steps, judged = mb_schedule(len(groups))
    allowed = json.loads(Path(a.train_bindings).read_text())
    waiter, stream_rec = None, None
    order_e1 = list(range(len(groups)))
    if a.stream:
        # held-out rows are measurement rows: verified strictly now; training rows: whatever is verified at launch
        trec = T.verify_training_entries(sorted({str(r["entry"]) for r in hrows}), allowed, boundary=model.boundary)
        waiter = EntryWaiter(roots, a.train_bindings, model.boundary, log, poll_s=a.stream_poll_s,
                             max_wait_s=a.stream_max_wait_h * 3600.0)
        launch_bad = waiter.check(rows)
        # REVIEW2 code F6: training forwards only the positive; a negative's entry is never read by a training step
        cached = [g[0]["i"] not in launch_bad for g in groups]
        order_e1 = stream_order(cached, [g[0].get("stratum") for g in groups])
        stream_rec = {"cached_groups_at_launch": int(sum(cached)), "groups": len(groups),
                      "rows_unverified_at_launch": sorted(launch_bad),
                      "order_epoch1_groups": [groups[k][0]["group"] for k in order_e1],
                      "order_epoch1_sha256": order_sha([int(ds.perm[k]) for k in order_e1]),
                      "order_epochs2plus_sha256": order_sha([int(k) for k in ds.perm]),
                      "max_wait_h": a.stream_max_wait_h, "poll_s": a.stream_poll_s,
                      "entries_mix_at_launch": waiter.mix()}
    else:
        trec = T.verify_training_entries(sorted({str(r["entry"]) for r in rows + hrows + ds.rho_rows + ds.pho_rows}), allowed,
                                         boundary=model.boundary)
    lora, init_sha, init_src = draw_or_load_init(a, model, sites, out)
    _, rank_, alpha_ = lora_cfg(a)
    scale = alpha_ / rank_
    loop, loop_sha, loop_src = None, None, None
    if lspec is not None:
        loop, loop_sha, loop_src = loop_init(a, model, lora, out)
        model.set_loop(loop)
    lr_of = lambda k: a.lr * a.loop_lr_mult if LP.is_loop_key(k) else a.lr  # noqa: E731
    opt = T.new_opt(all_params(lora, loop))
    resume_step = 0
    if a.resume:
        rdir = Path(a.resume)
        rst = json.loads((rdir / "state.json").read_text())
        resume_step = int(rst["step"])
        if int(rst["adam_t"]) != resume_step:
            raise SystemExit(f"resume: adam_t {rst['adam_t']} != step {resume_step}")
        if T.file_sha256(rdir / "optimizer.safetensors") != rst["optimizer_sha256"]:
            raise SystemExit("resume: optimizer.safetensors sha256 mismatch")
        if rst.get("init_sha256") not in (None, init_sha):
            raise SystemExit("resume: checkpoint init_sha256 differs from --init")
        lora = lora_from_file(rdir / "adapter" / "adapter.safetensors", model, sites, a.comp_wkv, label="--resume")
        check_rank(lora, b_zero=False, rank=rank_)
        if lspec is not None:
            rspec, loop = LP.load_loop(rdir / "loop", sites)
            if rspec != lspec:
                raise SystemExit(f"resume: checkpoint loop spec {rspec} != {lspec}")
            model.set_loop(loop)
        ot = T.load_tensors(rdir / "optimizer.safetensors")
        keys = set(all_params(lora, loop))
        if set(ot) != {f"m.{k}" for k in keys} | {f"v.{k}" for k in keys}:
            raise SystemExit("resume: optimizer tensors do not match the adapter")
        opt = {"t": resume_step, "m": {k: ot[f"m.{k}"] for k in keys}, "v": {k: ot[f"v.{k}"] for k in keys}}
    chip = (env.get("device") or {}).get("device_name")
    reader, ref, reused = None, None, None
    if not a.offpath_reads:
        if a.stream:  # the inline reads need the training subset's entries (references now, reads at every ckpt)
            waiter.ensure(trows, step=0, what="train_subset")
        entry_sha = entry_shas(r["entry"] for r in hrows + trows + ds.rho_rows + ds.pho_rows)
        reader = Reader(dd, model, a.read_batch, log)
        ref_from_rec = None
        if getattr(a, "ref_from", None):  # MB1: the round-0 held-out references of an earlier run (provenance-checked)
            a.ref_dir, ref_from_rec = ref_from_dir(a.ref_from, a, ds, base_identity, chip)
        ref, reused = compute_references(reader, lora, out, a.ref_dir, chip, ds, entry_sha)
        if ref_from_rec is not None:
            if not reused.get("heldout"):
                raise SystemExit(f"--ref-from {a.ref_from}: the held-out references were not reusable (sidecars)")
            spot = ds.hrows[:2]  # the reference pass's first batch, recomputed now at B = 0 / scale 0
            sl, smode = reader(spot, zero_b(lora), 0.0, "ref_from_spot")
            same = all(np.array_equal(np.asarray(sl[R0.row_id(r)], np.float32), ref[R0.row_id(r)]) for r in spot)
            ref_from_rec.update(spot_rows=[r["i"] for r in spot], spot_mode=smode, spot_bitwise=same)
            log(dict(ref_from_rec, event="ref_from"))
            if not same:
                raise SystemExit(f"--ref-from {a.ref_from}: spot-check rows {[r['i'] for r in spot]} differ bitwise")
    masked_per_epoch = int(sum(g[0]["mask_info"]["m_size"] for g in groups))
    meta = {"env": env, "tier": tier, "args": run_args_record(a), "prereg": {k: (list(v) if isinstance(v, tuple) else v)
                                                                  for k, v in (PREREG_MB if ipo else PREREG_RT if rt else PREREG).items()},
            "mode": mode, "steps_total": steps_total, "ckpt_steps": list(ckpt_steps), "judged": judged,
            "data_sha256": ds.dsha, "perm_sha256": ds.perm_sha, "groups": len(groups), "rows": len(rows),
            "positives_forwarded_per_epoch": len(groups), "masked_tokens_per_epoch": masked_per_epoch,
            "underpowered_data": masked_per_epoch < 1000, "strata": ds.strata,
            "mask_frac": {"mean": float(np.mean([g[0]["mask_info"]["diff_frac"] for g in groups])),
                          "min_m": int(min(g[0]["mask_info"]["m_size"] for g in groups)),
                          "max_m": int(max(g[0]["mask_info"]["m_size"] for g in groups))},
            "heldout": dict(ds.ho_rec, groups_used=len(ds.ho), rows=len(hrows), data_sha256=ds.ho_sha),
            "s_ho": None if ds.s_ho is None else {"path": a.s_ho, "n": len(ds.s_ho)},
            "train_subset": {"groups": len(tr_sub), "seed": PREREG["train_subset_seed"], "group_ids": [g[0]["group"] for g in tr_sub]},
            "init_sha256": init_sha, "init": init_src, "sites": list(sites), "entries_mix": trec["mix"],
            "ref_reused": reused,
            "reader": None if reader is None else {"batch": reader.batch, "mode": reader.mode, "checks": reader.checks},
            "model": {"layers": list(model.layers), "boundary": model.boundary, "frozen_spec_layers": list(model.spec_layers),
                      "kv_ratio": model.kv_ratio, "spec_kv_source": model.spec_kv_source},
            "ddiff_probe": {"path": str(Path(a.ddiff_probe).resolve()), "sha256": T.file_sha256(a.ddiff_probe)},
            "t_load_s": time.perf_counter() - t0}
    if lspec is not None:
        meta["loop"] = {"spec": lspec.to_json(), "lr_mult": a.loop_lr_mult, "low_mem": a.loop_low_mem,
                        "init_sha256": loop_sha, "init": loop_src, "prelude": list(model.prelude),
                        "core": list(model.core), "coda": list(model.coda),
                        "params": int(sum(v.size for v in LP.loop_to_tensors(loop).values())),
                        "references": "one pass (the plain B20 chain)"}
    if rt:
        meta["rt"] = {"variant": a.variant, "rank": rank_, "alpha": alpha_, "read_steps": list(read_steps), "e1": e1, "e2": e2,
                      "drift_max": PREREG_RT["drift_max"], "repair_heldout": ds.rho_rec}
    if ipo:
        meta["ipo"] = {"variant": a.variant, "rank": rank_, "alpha": alpha_, "tau": a.ipo_tau,
                       "anchor_lambda": a.ipo_anchor_lambda, "coef_pass": a.ipo_coef_pass, "epochs": 1,
                       "judged_step": judged, "rows_forwarded_per_epoch": len(rows), "pair_heldout": ds.pho_rec,
                       "r0_heldout_read": a.r0_heldout_read, "step0": "full read" if a.full_step0_read else "from refs",
                       "ref_from": ref_from_rec if not a.offpath_reads else None}
    if fast_on:  # fast path (absent = the original run.json)
        meta["fast"] = dict(fast_on)
    if a.lora_round != "trainer":  # absent = the trainer rounding
        meta["lora_round"] = a.lora_round
    if a.trim_tail or a.stream or a.offpath_reads:  # PLAN_B20 section 13 (absent = the section-10 run)
        meta["speedups"] = {"trim_tail": a.trim_tail, "stream": stream_rec, "offpath_reads": a.offpath_reads,
                            "train_bindings": allowed}
    if a.resume:
        meta["resume"] = {"ckpt": a.resume, "run": a.resume_run, "step": resume_step,
                          "validate_steps": a.resume_validate_steps}
        (out / f"run.resume-step-{resume_step:06d}.json").write_text(json.dumps(meta, indent=1, default=str))
    else:
        (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    log({"event": "start", "arm": a.arm, "mode": mode, "groups": len(groups), "rows": len(rows), "data_sha256": ds.dsha,
         "perm_sha256": ds.perm_sha, "init_sha256": init_sha, "ref_reused": reused, "masked_tokens_per_epoch": masked_per_epoch})

    ck_state = {"init_sha256": init_sha, "arm": a.arm, "data_sha256": ds.dsha, "mode": mode}
    if lspec is not None:
        ck_state["loop"] = {"spec": lspec.to_json(), "init_sha256": loop_sha}
    ck_args = _CkArgs(a)
    if rt or ipo:
        ck_state["variant"] = a.variant
    if a.lora_round != "trainer":
        ck_state["lora_round"] = a.lora_round
    drift = {}
    if rt and a.resume:  # the reads before the resume point live in the original run dir
        for s_ in read_steps:
            f = Path(a.resume_run) / f"heldout-step-{s_:06d}.json"
            if s_ <= resume_step and f.exists():
                drift[s_] = json.loads(f.read_text())["drift"]
    if a.offpath_reads:  # the reader runs the step-0 read and its exact-zero check on the exported init
        d0 = R0.save_ckpt(out, 0, lora, opt, dict(step=0, epoch=0, **ck_state, init_export=True), ck_args, base_identity)
        write_read_request(d0, 0, a, out, ds, init_sha, allowed, chip)
        log({"event": "read_request", "step": 0, "ckpt": str(d0)})
    elif a.resume:  # the original run did the step-0 read; its train masked NLL is the drop baseline
        nll0 = json.loads((Path(a.resume_run) / "heldout-step-000000.json").read_text())["train"]["masked_nll"]["mean"]
    else:
        rd0 = (ipo_step0_from_refs(reader, lora, scale, ds, ref, dd, log) if ipo and not a.full_step0_read
               else full_read(reader, lora, scale, ds, ref, dd, 0))
        step0_check(rd0, len(hrows))
        nll0 = rd0["train"]["masked_nll"]["mean"]
        (out / "heldout-step-000000.json").write_text(json.dumps(rd0, indent=1, default=float))
        log(read_log_record(rd0))
    step, cursor, epoch = 0, 0, 0
    gps, rpp = PREREG["groups_per_step"], PREREG["rows_per_pass"]
    if fast_on:
        rpp = apply_fast(fast_on, model)
    groups_e1 = [groups[k] for k in order_e1]
    ref_tr, ref_tr_fill = {}, None
    if ipo:  # training-row references: B = 0 at scale 0 on the coefficient pass's own path and sub-batch, made lazily
        zl = zero_b(lora)  # just before a row's first step (after apply_fast), cached in <out>/ref-train
        (out / "ref-train").mkdir(exist_ok=True)

        def ref_tr_fill(sub):
            if all(R0.row_id(r) in ref_tr for r in sub):
                return
            for r, lp in zip(sub, ipo_coef_logps(model, sub, zl, 0.0, a.ipo_coef_pass)):
                k = R0.row_id(r)
                if k not in ref_tr:
                    ref_tr[k] = lp.astype(np.float32)
                    np.save(out / "ref-train" / f"{k}.npy", ref_tr[k])
    for _ in range(resume_step):  # replay the data cursor exactly as the loop below advances it
        if cursor >= len(groups):
            cursor, epoch = 0, epoch + 1
        seq = groups_e1 if epoch == 0 else groups
        cursor += len(seq[cursor:cursor + gps])
        step += 1
    if a.resume:
        log({"event": "resume", "step": step, "cursor": cursor, "epoch": epoch, "ckpt": a.resume,
             "validate_steps": a.resume_validate_steps})
    stop_at = None if a.resume_validate_steps is None else step + a.resume_validate_steps
    while step < steps_total:
        if cursor >= len(groups):
            cursor, epoch = 0, epoch + 1
        seq = groups_e1 if epoch == 0 else groups  # --stream: epoch 1 cached-first; otherwise both are the permutation
        chunk = seq[cursor:cursor + gps]
        cursor += len(chunk)
        wait_s = waiter.ensure([g[0] for g in chunk], step=step + 1, what="train") if a.stream else 0.0  # positives only (F6)
        t_step = time.perf_counter()
        if ipo:  # Move B: every row of the group is forwarded (coefficient pass + coupled grad pass)
            step_rows = [r for g in chunk for r in g]
            try:
                acc, toks, ipo_info = ipo_step_grads(model, chunk, lora, scale, ref_tr, rpp, a.ipo_tau,
                                                     a.ipo_anchor_lambda, a.ipo_coef_pass,
                                                     first_step=(step == 0 and not a.resume), ref_fn=ref_tr_fill)
            except SystemExit as e:
                log({"event": "stop", "step": step, "reason": str(e)})
                raise
            loss, masked = ipo_info["loss"], ipo_info["code_tokens"]
        else:
            step_rows = [g[0] for g in chunk]  # positives only: negatives are never forwarded
            trim = {"tokens_untrimmed": 0, "tail_removed": 0, "ids": 0, "ids_untrimmed": 0}
            if a.trim_tail:
                cut = [trim_row(r) for r in step_rows]
                step_rows = [t for t, _ in cut]
                for _, info in cut:
                    for k in trim:
                        trim[k] += info[k]
            fns = [sft_diff_scale(r["mask"]) for r in step_rows]
            acc, loss, toks, masked = step_grads(model, step_rows, fns, lora, scale, rpp)
        params = all_params(lora, loop)
        try:
            if loop is None:  # the B20 step, unchanged
                params, opt, st = T.clip_and_adam(params, acc, len(chunk), opt, lr=a.lr)
            else:
                params, opt, st = LP.clip_and_adam_groups(params, acc, len(chunk), opt, lr_of=lr_of,
                                                          group_of=LP.is_loop_key)  # LoRA clipped as in B20
        except FloatingPointError as e:
            log({"event": "stop", "step": step, "reason": f"divergence: {e}"})
            raise SystemExit(f"divergence at step {step + 1}: {e}")
        lora, loop = split_params(params, model, sites)
        if loop is not None:
            model.set_loop(loop)
        step += 1
        rec = {"event": "step", "step": step, "epoch": epoch, "loss": loss / len(chunk), "grad_norm": st["grad_norm"],
               "clip_scale": st["clip_scale"], "tokens": toks, "masked_tokens": masked, "rows": len(step_rows),
               "groups": len(chunk), "t_step_s": time.perf_counter() - t_step, "peak_gb": mx.get_peak_memory() / 1e9,
               "bytes_read": block.STATS["bytes_read"], "t_read": block.STATS["t_read"]}
        if loop is not None:
            rec.update(grad_norm_lora=st["grad_norm_lora"], grad_norm_loop=st["grad_norm_loop"],
                       clip_scale_loop=st["clip_scale_loop"],
                       loop_entry=LP.entry_stats(loop))
        if a.trim_tail:
            rec.update(trim)
        if ipo:
            rec.update(term_ipo=ipo_info["ipo"] / len(chunk), term_anchor=ipo_info["anchor"] / len(chunk),
                       h_mean=ipo_info["h_mean"], pairs=ipo_info["pairs"], c_pos_mean=ipo_info["c_pos_mean"],
                       c_neg_mean=ipo_info["c_neg_mean"], anchor_rows_active=ipo_info["anchor_on"],
                       coupled_rows=ipo_info["coupled"], clip_fired=bool(st["clip_scale"] < 1.0))
        if a.stream:
            rec.update(wait_s=wait_s, group_ids=[g[0]["group"] for g in chunk])
        log(rec)
        if stop_at is not None and step >= stop_at:
            log({"event": "resume_validate_end", "step": step})
            return
        if not a.no_power_check:
            power.recharge_pause(log)  # on AC with a low battery: wait for the charger to catch up (GPU idle)
        pwr = None if a.no_power_check else power.midrun()
        if pwr:
            d = R0.save_ckpt(
                out,
                step,
                lora,
                opt,
                dict({"step": step, "power_stop": pwr},
                     **({} if a.lora_round == "trainer" else {"lora_round": a.lora_round})),
                ck_args,
                base_identity,
                extra_fn=(None if loop is None else lambda td: LP.save_loop(td / "loop", lspec, loop,
                                                                            training={"step": step, "run": str(out)})),
            )
            log({"event": "power_stop", "step": step, "reason": pwr, "ckpt": str(d)})
            raise SystemExit(f"power stop: {pwr}")
        if step in ckpt_steps or step == steps_total:
            d = R0.save_ckpt(
                out,
                step,
                lora,
                opt,
                dict(step=step, epoch=epoch, **ck_state),
                ck_args,
                base_identity,
                extra_fn=(None if loop is None else lambda td: LP.save_loop(td / "loop", lspec, loop,
                                                                            training={"step": step, "run": str(out)})),
            )
            if rt and not (step in read_steps or step == steps_total):
                continue  # RT: half-epoch ckpts are saved, not read
            if a.offpath_reads:
                write_read_request(d, step, a, out, ds, init_sha, allowed, chip)
                log({"event": "read_request", "step": step, "ckpt": str(d)})
                continue
            rd = add_nll_drop(full_read(reader, lora, scale, ds, ref, dd, step), nll0)
            if rt:
                drift[step] = rd["drift"]
            (out / f"heldout-step-{step:06d}.json").write_text(json.dumps(rd, indent=1, default=float))
            log(dict(read_log_record(rd), ckpt=str(d)))
    js_b20 = judged if (not rt and mode == "FULL" and judged is not None) else step
    base_b20 = out if ((out / "ckpt" / f"step-{js_b20:06d}").exists() or not a.resume) else Path(a.resume_run)
    jd = base_b20 / "ckpt" / f"step-{js_b20:06d}"
    if rt and mode == "FULL":
        js, label, why = rt_judged(drift, e1, e2)
        base = out if ((out / "ckpt" / f"step-{js:06d}").exists() or not a.resume) else Path(a.resume_run)
        jd = base / "ckpt" / f"step-{js:06d}"
        (out / "RT_JUDGED.json").write_text(json.dumps({"step": js, "label": label, "reason": why, "drift": drift,
                                                       "e1": e1, "e2": e2, "drift_max": PREREG_RT["drift_max"],
                                                       "ckpt": str(jd)}, indent=1))
        log({"event": "rt_judged", "step": js, "label": label, "reason": why})
    (out / "JUDGED").write_text(str(jd) + "\n")
    (out / mode).write_text(f"{mode} run: {step} steps\n")
    end = {"event": "end", "step": step, "judged": str(jd), "mode": mode, "t_total_s": time.perf_counter() - t0}
    if a.stream:
        end.update(stream_waited_s=waiter.waited_s, entries_mix_final=waiter.mix())
    log(end)


class _Args:
    rank = PREREG["rank"]
    alpha = PREREG["alpha"]
    objective = "sft_diff"


class _ArgsRT:
    rank = PREREG_RT["rank"]
    alpha = PREREG_RT["alpha"]
    objective = "sft_full"


if __name__ == "__main__":
    main()
