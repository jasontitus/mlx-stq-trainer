#!/usr/bin/env python3
"""Looped DeepSeek SFT (looped-Qwen layout) on cached boundary-20 entries: docs/LOOP_SFT.md.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-sft -- python tools/loop_sft_train.py \
      --pack <pack view> --entries <roots> --rows loopdata/rows.jsonl --core 24-31 --max-train-passes 3 \
      --steps 600 --out runs/loop-sft [--time-steps 10] [--resume runs/loop-sft/ckpt/step-000100]

The file name ends in ..._train.py; tools/run_guard.sh matches 'r0_train.py', so wrap it with your own guard or rename.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "tools"))
from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

THINK_END_ID = 128822  # '</think>' in the DeepSeek-V4.1 tokenizer (loop_data_build checks it)
EOS_ID = 1  # '<｜end▁of▁sentence｜>' in the DeepSeek-V4.1 tokenizer

_TARGET_ALIASES = {"shexp_w1": "w1", "shexp_w3": "w3", "shexp_w2": "w2"}


def parse_targets(spec: str | None) -> tuple[str, ...]:
    """Parse --targets ('all' or comma-separated site names) in canonical block.SITES order."""
    if not spec or spec.strip().lower() in ("all", "*"):
        return tuple(block.SITES)
    raw = [_TARGET_ALIASES.get(x.strip(), x.strip()) for x in spec.split(",") if x.strip()]
    bad = sorted(set(raw) - set(block.SITES))
    if bad:
        raise ValueError(f"unknown --targets {bad}; valid sites: {block.SITES} (plus shexp_w1/w3/w2)")
    if not {"wq_a", "wo_b"} <= set(raw):
        raise ValueError(f"--targets must include wq_a and wo_b (sushi wide1 contract), got {raw}")
    return tuple(s for s in block.SITES if s in raw)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True, help="boundary-20 entry root(s), comma-separated")
    ap.add_argument("--rows", action="append", required=True, help="rows.jsonl from tools/loop_data_build.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--core", default="24-31", help="inclusive core span inside 21-39")
    ap.add_argument("--max-train-passes", type=int, default=3)
    ap.add_argument("--t2-prob", type=float, default=0.65)
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=600, help="total cosine-schedule horizon steps")
    ap.add_argument("--until-step", type=int, default=0,
                    help="> 0: stop cleanly after reaching this optimizer step (keeps --steps schedule intact for --resume)")
    ap.add_argument("--rows-per-step", type=int, default=2)
    ap.add_argument("--rows-per-pass", type=int, default=2)
    ap.add_argument("--pass-tokens", type=int, default=0,
                    help="> 0: micro-batch rows by this token budget instead of --rows-per-pass (one pass has a large "
                         "fixed cost; activation memory grows ~3 MB/token at T = 3)")
    ap.add_argument("--pack-bfd", action="store_true",
                    help="use O(1) 3-level bitset Best-Fit-Decreasing micro-batch packing with --pass-tokens > 0")
    ap.add_argument("--span-shares", default="",
                    help="vNext fixed-share span CE 'think,stop,code' summing to >0 (e.g. '0.45,0.05,0.50')")
    ap.add_argument("--deterministic-ret", action="store_true",
                    help="vNext balanced deterministic retention slot scheduling (eliminates short-trial kl=0 streaks)")
    ap.add_argument("--lora-round", default="", choices=["", "trainer", "sushi"],
                    help="optional LoRA rounding alignment ('sushi' matches dsv41_model.zig bf16 boundary rounding)")
    ap.add_argument("--router-warn-jaccard", type=float, default=0.25,
                    help="warn when recurrent pass MoE Jaccard vs pass-0 drops below this threshold (0 disables)")
    ap.add_argument("--router-warn-load-entropy", type=float, default=0.35,
                    help="warn when recurrent pass cross-token marginal expert-load normalized entropy drops below this")
    ap.add_argument("--router-warn-weight-entropy", type=float, default=0.20,
                    help="warn when recurrent pass within-token top-k combine-weight normalized entropy drops below this")
    ap.add_argument("--lr", type=float, default=1e-4, help="entry mixers A/B and gm (gs uses lr * --gate-lr-mult)")
    ap.add_argument("--gate-lr-mult", type=float, default=20.0,
                    help="entry gs gate trains at lr * this")
    ap.add_argument("--gm-lr-mult", type=float, default=1.0,
                    help="entry gm gate trains at lr * this (1.0 for delta_rms_match; 10-15 for sushi-compat mHC)")
    ap.add_argument("--b-lr-mult", type=float, default=1.0,
                    help="entry.p*.b trains in its own clip/AdamW group at lr * this when != 1.0 (e.g. 40.0)")
    ap.add_argument("--lora-lr", type=float, default=3e-5, help="core / coda LoRA")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lam-kl", type=float, default=0.2)
    ap.add_argument("--no-kl-on-all", action="store_true", help="KL only on retention rows (looped-Qwen v2 default)")
    ap.add_argument("--kl-window", type=int, default=256)
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--lam-stop", type=float, default=0.0, help="one-sided </think> guard on thinking rows (v3 Fix 1)")
    ap.add_argument("--stop-ce-mask-below", type=int, default=0,
                    help="no CE on </think> of a thinking row with fewer reasoning tokens than this")
    ap.add_argument("--stop-id", type=int, default=THINK_END_ID)
    ap.add_argument("--eos-id", type=int, default=EOS_ID)
    ap.add_argument("--guard-eos", action="store_true",
                    help="B': guard EOS as well as </think> inside thinking spans (needs --lam-stop > 0)")
    ap.add_argument("--kl-stride", type=int, default=0,
                    help="B': > 0 adds every N-th supervised position to the KL anchor")
    ap.add_argument("--long-row-tokens", type=int, default=0,
                    help="B': > 0 caps depth of micro-batches exceeding this token count at --long-row-max-passes")
    ap.add_argument("--long-row-max-passes", type=int, default=2)
    ap.add_argument("--long-val-rows", action="append", default=[],
                    help="B': held-out long rows files (never trained) scored by absolute position bucket")
    ap.add_argument("--long-val-edges", default="8192,16384,24576")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--entry-rank", type=int, default=64)
    ap.add_argument("--coda-lora-layers", type=int, default=None,
                    help="v4: adapt only the first N coda layers (e.g. 2 -> L36..37, leaving L38..39 frozen base)")
    ap.add_argument("--sushi-compat", action="store_true",
                    help="v4 default: stream-matched entry.b init (8.0 / sqrt(entry_rank)) keeping sushi C++ formula")
    ap.add_argument("--b-init-scale", type=float, default=0.0,
                    help="explicit entry.b init numerator (std = b_init_scale / sqrt(entry_rank)); --sushi-compat=8.0")
    ap.add_argument("--delta-rms-match", action="store_true",
                    help="v4 optional: rms_match(delta, stop_grad(af)) gated by tanh(gm)")
    ap.add_argument("--freeze-lora-steps", type=int, default=0,
                    help="v4 Phase A: freeze core_lora & coda_lora for steps 1..N while opening entry channel")
    ap.add_argument("--anchor-dropout", type=float, default=0.0,
                    help="v4 Phase B: probability per supervised T>=2 micro-batch of forcing gs_eff=1.0 (force_carry)")
    ap.add_argument("--tie-stream-gates", action="store_true",
                    help="v4 mHC: tie gs and gm across hidden dim per mHC stream [hc, 1] -> [hc, D] and clamp gs >= 0")
    ap.add_argument("--warmstart-loop", default="",
                    help="v4 surgical tune: load core_lora + active coda_lora from existing ckpt/export, fresh entry")
    ap.add_argument("--warmstart-entry", default="",
                    help="v4.1: load entry (a,b,gs,gm) from existing ckpt/export (e.g. Phase-A pre-aligned entry)")
    ap.add_argument("--warmstart-entry-min-gs", type=float, default=0.0,
                    help="v4.1: if > 0, clamp warmstarted entry gs >= atanh(this) (e.g. 0.05 -> 5%% state carry)")
    ap.add_argument("--partial-anchor-dropout", action="store_true",
                    help="v4.1: on anchor_dropout steps, force gs_eff=1 on 50%% token spans so gs keeps direct grad")
    ap.add_argument("--cot-elision-prob", type=float, default=0.0,
                    help="v4.1: probability on T >= 3 sup steps of eliding <think> clauses in anchor/entry")
    ap.add_argument("--cot-elision-frac", type=float, default=0.20,
                    help="v4.1: fraction of <think> tokens elided when CoT elision triggers")
    ap.add_argument("--prog-margin-w", type=float, default=0.0,
                    help="v4.1: Dual Progressive Margin weight (0 = disabled)")
    ap.add_argument("--prog-margin-d1", type=float, default=0.05,
                    help="v4.1: target NLL margin below T=1 reference on uncertain tokens")
    ap.add_argument("--prog-margin-prev", type=float, default=0.025,
                    help="v4.1: target NLL margin below pass T-1 on T >= 3 steps")
    ap.add_argument("--train-cd-omega", type=float, default=0.0,
                    help="differentiable LoopCD-Hidden omega during training on T >= 2 supervised steps (e.g. 0.20)")
    ap.add_argument("--train-cd-prob", type=float, default=1.0,
                    help="probability per T >= 2 supervised micro-batch of applying --train-cd-omega (default 1.0)")
    ap.add_argument("--train-cd-ref", default="prev", choices=["prev", "first"],
                    help="reference pass for differentiable train-time LoopCD-Hidden")
    ap.add_argument("--targets", default="all",
                    help="'all' (8 sites) or comma-separated subset (e.g. wq_a,wkv,wq_b,wo_b,w2)")
    ap.add_argument("--indep-cursors", action="store_true",
                    help="use independent sup/ret cursors so retention draws never skip supervised rows")
    ap.add_argument("--scale", type=float, default=2.0, help="LoRA alpha / rank")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control", action="store_true",
                    help="the matched no-loop control: the same core + coda LoRA and data, trained and used at T = 1")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--val-rows", type=int, default=32, help="supervised rows held out for val NLL by depth")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--probe-val-every", type=int, default=0,
                    help="> 0: also log a cheap 'probe_val' (loop gain on --probe-val-rows of the val rows) every N steps "
                         "between full vals - an early read; the full val stays the pre-registered measurement")
    ap.add_argument("--probe-val-rows", type=int, default=8)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--time-steps", type=int, default=0, help="run N real steps, write timing.json and the projection")
    ap.add_argument("--low-mem", action="store_true", help="keep_ffn_side=False (recompute the FFN side)")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    ap.add_argument("--no-power-check", action="store_true")
    ap.add_argument("--allow-undecontaminated", action="store_true",
                    help="train on rows files without a passing tools/loop_decontam.py receipt (recorded in run.json; "
                         "never for runs whose benchmark scores are reported)")
    return ap.parse_args(argv)


def probe_rows(val, n):
    """n val rows spread evenly over the val list (the val file is stratified by source, in order), never by outcome."""
    if n <= 0 or not val:
        return []
    step = max(1, len(val) // n)
    return val[::step][:n]


def load_rows(paths, idx):
    rows, missing = [], 0
    for p in paths:
        for line in Path(p).read_text().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            key = T.tokens_hex(r["input_ids"][:-1])
            if key not in idx:
                missing += 1
                continue
            r["entry"] = idx[key]
            rows.append(r)
    return rows, missing


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=bool(a.resume))
    logf = (out / "log.jsonl").open("a")

    def log(rec):
        rec = dict(rec, t=time.strftime("%Y-%m-%d %H:%M:%S"))
        logf.write(json.dumps(rec, default=float) + "\n")
        logf.flush()
        print(json.dumps(rec, default=float), flush=True)

    power = None
    if not a.no_power_check:
        import power as power  # noqa: PLW0127
        why = power.preflight()
        if why:
            raise SystemExit(f"power preflight refuses: {why}")
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    if os.environ.get("EXL3_AUTO_ACCEL", "0") == "1":
        from exl3_mlx import apple_silicon_profile
        apple_silicon_profile.apply_recommended_accel_env(total_moe_layers=20)
    _tcg = float(os.environ.get("EXL3_TRAIN_CACHE_GB", "0"))
    if _tcg > 0:
        block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=_tcg, compile=True)
    if os.environ.get("EXL3_METAL_XRAY_FAST", "0") == "1":
        from exl3_mlx import stq_metal_xray
        stq_metal_xray.install()
    lo, hi = (int(x) for x in a.core.split("-"))
    b_init_scale = float(a.b_init_scale) if float(a.b_init_scale) > 0 else (8.0 if a.sushi_compat else 0.0)
    spec = LP.LoopSpec(lo, hi + 1, passes=a.max_train_passes, lora_mode="stem", entry_rank=a.entry_rank,
                       seed=a.seed + 4242, lora_rank=a.lora_rank, coda_lora_layers=a.coda_lora_layers,
                       b_init_scale=b_init_scale, delta_rms_match=bool(a.delta_rms_match))
    t0 = time.perf_counter()
    import loop_decontam
    unclean = [why for why in (loop_decontam.check_receipt(p) for p in a.rows + a.long_val_rows) if why]
    if unclean and not a.allow_undecontaminated:
        raise SystemExit("refusing to train on rows without a passing decontamination receipt (the benchmarks are "
                         "how this run is evaluated):\n  " + "\n  ".join(unclean))
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    rows, missing = load_rows(a.rows, idx)
    long_val, lmiss = load_rows(a.long_val_rows, idx) if a.long_val_rows else ([], 0)
    if missing or lmiss:
        raise SystemExit(f"{missing + lmiss} rows have no cached boundary-20 entry: run the producer on rows.npz first")
    sup = [r for r in rows if r.get("kind", "sup") == "sup"]
    ret = [r for r in rows if r.get("kind") == "ret"]
    val, sup = sup[:a.val_rows], sup[a.val_rows:]
    for r in val + long_val:
        S.check_row(r)
    sites = parse_targets(a.targets)
    targets_cfg = "" if sites == tuple(block.SITES) else ",".join(sites)
    model = S_model(a, spec, sites=sites)
    cfg = S.SFTConfig(steps=a.steps, rows_per_step=a.rows_per_step, rows_per_pass=a.rows_per_pass,
                      pass_tokens=a.pass_tokens,
                      max_train_passes=a.max_train_passes, t2_prob=a.t2_prob, ret_frac=a.ret_frac, lr=a.lr,
                      gate_lr_mult=a.gate_lr_mult, gm_lr_mult=a.gm_lr_mult, b_lr_mult=a.b_lr_mult,
                      lora_lr=a.lora_lr, wd=a.wd, warmup_frac=a.warmup_frac, min_lr_ratio=a.min_lr_ratio,
                      lam_kl=a.lam_kl, kl_on_all=not a.no_kl_on_all,
                      kl_window=a.kl_window, kl_topk=a.kl_topk, lam_stop=a.lam_stop,
                      stop_ce_mask_below=a.stop_ce_mask_below, guard_eos=a.guard_eos, kl_stride=a.kl_stride,
                      long_row_tokens=a.long_row_tokens, long_row_max_passes=a.long_row_max_passes,
                      scale=a.scale, seed=a.seed, control=a.control,
                      targets=targets_cfg, indep_cursors=a.indep_cursors,
                      freeze_lora_steps=a.freeze_lora_steps, anchor_dropout=a.anchor_dropout,
                      tie_stream_gates=bool(a.tie_stream_gates),
                      warmstart_loop=a.warmstart_loop,
                      warmstart_entry=a.warmstart_entry,
                      warmstart_entry_min_gs=a.warmstart_entry_min_gs,
                      partial_anchor_dropout=bool(a.partial_anchor_dropout),
                      cot_elision_prob=a.cot_elision_prob,
                      cot_elision_frac=a.cot_elision_frac,
                      prog_margin_w=a.prog_margin_w,
                      prog_margin_d1=a.prog_margin_d1,
                      prog_margin_prev=a.prog_margin_prev,
                      pack_bfd=bool(a.pack_bfd),
                      span_shares=(tuple(float(x) for x in a.span_shares.split(",")) if a.span_shares.strip() else None),
                      deterministic_ret=bool(a.deterministic_ret),
                      lora_round=a.lora_round,
                      router_warn_jaccard=a.router_warn_jaccard,
                      router_warn_load_entropy=a.router_warn_load_entropy,
                      router_warn_weight_entropy=a.router_warn_weight_entropy,
                      train_cd_omega=a.train_cd_omega,
                      train_cd_prob=a.train_cd_prob,
                      train_cd_ref=a.train_cd_ref)
    tr = S.LoopSFT(model, sup, ret, cfg, out, log=log, resuming=bool(a.resume))
    if tr.warmstart_info and not a.resume:
        log({"event": "warmstart", **tr.warmstart_info})
    if a.resume:
        tr.load(a.resume)
        log({"event": "resume", "step": tr.step, "from": a.resume,
             "note": "step lines after this marker supersede earlier lines with the same step"})
    meta = {"args": vars(a), "spec": spec.to_json(), "cfg": S.asdict(cfg), "rows": {"sup": len(sup), "ret": len(ret),
            "val": len(val), "long_val": len(long_val), "think": sum(r.get("mode") == "think" for r in sup)},
            "rows_sha256": [T.file_sha256(p) for p in a.rows], "decontam_unclean": unclean,
            "long_val_rows_sha256": [T.file_sha256(p) for p in a.long_val_rows],
            "prelude": list(model.prelude),
            "core": list(model.core), "coda": list(model.coda),
            "coda_adapted": sorted(model.loop["coda_lora"]),
            "warmstart": tr.warmstart_info,
            "trainable": int(sum(v.size for v in LP.loop_to_tensors(model.loop).values())),
            "t_load_s": time.perf_counter() - t0}
    try:
        import benchlib
        meta["env"] = benchlib.environment(TREE)
    except Exception as e:  # noqa: BLE001
        meta["env"] = {"error": str(e)}
    (out / ("run.json" if not a.resume else f"run.resume-{tr.step:06d}.json")).write_text(
        json.dumps(meta, indent=1, default=str))
    log({"event": "start", "step": tr.step, **meta["rows"], "trainable": meta["trainable"],
         "coda_adapted": meta["coda_adapted"]})
    depths = [1] if a.control else list(range(1, a.max_train_passes + 1))
    if a.time_steps:
        times = []
        for _ in range(a.time_steps):
            rec = tr.train_step()
            log(rec)
            times.append(rec["t_step_s"])
        est = S.estimate(times[1:] or times, a.steps)  # the first step carries the compile / cache warm-up
        est.update(steps=a.steps, rows_per_step=a.rows_per_step, peak_gb=mx.get_peak_memory() / 1e9)
        (out / "timing.json").write_text(json.dumps(est, indent=1) + "\n")
        log({"event": "timing", **est})
        return
    probe = probe_rows(val, a.probe_val_rows) if a.probe_val_every > 0 else []
    long_edges = [int(x) for x in a.long_val_edges.split(",") if x.strip()]
    stock_t1_cache = {}

    def val_rec(step, rows=None, event="val"):
        return val_record(model, val if rows is None else rows, depths, a.scale, a.pass_tokens, a.control, step, event,
                          warmstarted=bool(a.warmstart_loop or a.warmstart_entry),
                          long_rows=long_val if event == "val" else None, long_edges=long_edges,
                          stock_t1_cache=stock_t1_cache, pack_bfd=bool(a.pack_bfd),
                          router_warn_jaccard=a.router_warn_jaccard,
                          router_warn_load_entropy=a.router_warn_load_entropy,
                          router_warn_weight_entropy=a.router_warn_weight_entropy)

    if val and tr.step == 0:
        log(val_rec(0))

    def on_step(rec):
        if power is not None:
            power.recharge_pause(log)
            why = power.midrun()
            if why:
                d = out / "ckpt" / f"step-{tr.step:06d}"
                if not (d / "state.json").exists():  # a checkpoint step already saved it before on_step
                    d = tr.save({"power_stop": why})
                log({"event": "power_stop", "step": tr.step, "reason": why, "ckpt": str(d)})
                raise SystemExit(f"power stop: {why}")
        if val and (tr.step % a.val_every == 0 or tr.step == until):
            log(val_rec(tr.step))
        elif probe and tr.step % a.probe_val_every == 0:
            log(val_rec(tr.step, probe, "probe_val"))

    until = int(a.until_step) if int(a.until_step) > 0 else int(a.steps)
    if until > int(a.steps):
        raise SystemExit(f"--until-step {until} > --steps {a.steps}")
    tr.run(until, ckpt_every=a.ckpt_every, on_step=on_step)
    log({"event": "end", "step": tr.step, "until": until, "total_steps": a.steps})


def val_record(model, rows, depths, scale, pass_tokens, control, step, event="val", *, warmstarted=False,
               long_rows=None, long_edges=(), stock_t1_cache=None, pack_bfd=False,
               router_warn_jaccard=0.25, router_warn_load_entropy=0.35, router_warn_weight_entropy=0.20):
    """One val / probe-val log record, including v4 Open-Channel diagnostics:
    nll_t1_control (1-pass same-LoRA), nll_by_T_anchor, state_gain_t2 = NLL(anchor_only) - NLL(T=2),
    loop_vs_t1_control_t2 = NLL(T=1 control) - NLL(T=2), and entry gate tanh stats (mean|tanh(gs)|, p95, max).
    Uses bit-exact shared-chain val_nll_multi (~2x faster) and caches invariant Stock T=1 NLL across steps."""
    if os.environ.get("EXL3_SKIP_VAL", "0") == "1":
        return {"event": f"{event}_offloaded", "step": int(step), "rows": len(rows), "t_val_s": 0.0}
    t0 = time.perf_counter()
    init = step == 0 and event == "val" and not warmstarted
    run = [1] if init else list(depths)
    estats = LP.entry_stats(model.loop)
    loop_ts = [t for t in run if t >= 2]
    can_cache_t1 = bool(model.stem and (not control) and (not model.control) and stock_t1_cache is not None)
    cache_key = (event, len(rows), tuple(r.get("entry") or (len(r.get("input_ids", ())), int(r.get("loss_start", 0))) for r in rows))
    cached_t1 = stock_t1_cache.get(cache_key) if can_cache_t1 else None
    run_eff = [t for t in run if not (t == 1 and cached_t1 is not None)]
    want_abl = bool((not control) and loop_ts)
    router_val = {}
    if want_abl:
        multi = S.val_nll_multi(model, rows, run_eff, scale, batch_tokens=pass_tokens,
                                include_control_t1=True, include_anchor_t2=(2 in run), pack_bfd=pack_bfd,
                                router_out=router_val)
        nll_by_T = {t: (cached_t1 if (t == 1 and cached_t1 is not None) else multi[t]) for t in run}
        t1_ctl = multi["control_t1"]
        anc = {2: multi["anchor_t2"]} if 2 in run else {}
    else:
        nll_raw = S.val_nll(model, rows, run_eff, scale, batch_tokens=pass_tokens, pack_bfd=pack_bfd) if run_eff else {}
        nll_by_T = {t: (cached_t1 if (t == 1 and cached_t1 is not None) else nll_raw[t]) for t in run}
        t1_ctl = anc = None
    if can_cache_t1 and 1 in nll_by_T and cache_key not in stock_t1_cache:
        stock_t1_cache[cache_key] = nll_by_T[1]
    rec = {"event": event, "step": step, "rows": len(rows),
           "nll_by_T": nll_by_T,
           "entry": estats}
    if want_abl:
        rec["nll_t1_control"] = t1_ctl
        rec["nll_by_T_gates0"] = {t: t1_ctl for t in loop_ts}
        rec["loop_gain_by_T"] = {t: t1_ctl - rec["nll_by_T"][t] for t in loop_ts}
        if 2 in rec["nll_by_T"] and 2 in anc:
            rec["nll_by_T_anchor"] = anc
            rec["loop_state_gain_by_T"] = {2: anc[2] - rec["nll_by_T"][2]}
            rec["state_gain_t2"] = anc[2] - rec["nll_by_T"][2]
            rec["loop_vs_t1_control_t2"] = t1_ctl - rec["nll_by_T"][2]
        if "p1" in estats:
            rec["gs1_tanh_mean_abs"] = estats["p1"]["gs_tanh_mean_abs"]
            rec["gs1_tanh_p95"] = estats["p1"]["gs_tanh_p95"]
        if "p2" in estats:
            rec["gs2_tanh_mean_abs"] = estats["p2"]["gs_tanh_mean_abs"]
        if router_val:
            rec["router"] = router_val
            r_warns = LP.router_drift_warnings(
                router_val,
                min_jaccard_vs_p0=router_warn_jaccard,
                min_load_entropy_norm=router_warn_load_entropy,
                min_weight_entropy_norm=router_warn_weight_entropy,
            )
            if r_warns:
                rec["router_warnings"] = r_warns
        val_rt = getattr(model, "_last_val_router_telemetry", None)
        if val_rt is not None:
            rec["router_telemetry"] = val_rt
    if long_rows:
        lt = [1] if (init or control) else [2]
        by = {}
        rec["long_nll_by_T"] = S.val_nll(model, long_rows, lt, scale, batch_tokens=pass_tokens, pos_edges=long_edges,
                                         by_pos=by, pack_bfd=pack_bfd)
        rec["long_nll_by_pos"] = by
    rec["t_val_s"] = time.perf_counter() - t0
    return rec


def S_model(a, spec, *, sites=block.SITES):
    m = LP.LoopModel(a.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    m.keep_ffn_side = not a.low_mem
    m.keep_attn_side = (not a.low_mem) and (os.environ.get("EXL3_KEEP_ATTN_SIDE", "0") == "1")
    if os.environ.get("EXL3_FAST_SPEC_BATCH", "0") == "1":
        m.fast_spec_batch = True
    m.stop_id = a.stop_id
    m.eos_id = a.eos_id
    m.set_loop(m.new_loop(sites=sites))
    return m


if __name__ == "__main__":
    main()
