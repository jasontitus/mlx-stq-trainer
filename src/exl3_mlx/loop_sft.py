"""SFT of the looped DeepSeek core in the looped-Qwen layout (LoopModel, lora_mode='stem'): the port of looped Qwen's
train_loop.py onto the boundary-20 STQ trainer. Rows come from tools/loop_data_build.py (cached boundary-20 entries).

Per optimizer step (looped-Qwen v2/v3 recipe, the defaults of SFTConfig):
  - rows_per_step rows (grad accumulation); each row is a retention row with probability ret_frac;
  - rows go through the model in layer-major micro-batches of rows_per_pass, each micro-batch at ONE depth
    T ~ sample_depth (T in {2..max_train_passes}, P(T=2) = t2_prob; v3 trained {2,3,4} and found T=3/4 gains);
    pass_tokens > 0 forms the micro-batches by a token budget instead (consecutive picks while their tokens sum to
    at most pass_tokens; a longer row goes alone): a pass costs a large fixed amount (every touched expert of layers
    21-39 is decoded once per pass, ~90 s on an M5 Max) plus ~25 ms/token, so short rows share a pass and the
    activation memory (~3 MB/token at T = 3) stays bounded by the budget;
  - supervised row: token-mean CE of the final pass on ids[loss_start:] (deep supervision off: v2/v3 default)
    + 0.5 * lam_kl * sparse top-k KL to the T=1 teacher on the last kl_window targets (v3 --kl-on-all: anchoring every
    supervised row kept looped Qwen's style and stopping calibration);
  - retention row: lam_kl * the same KL over its last kl_window positions, no CE;
  - optional lam_stop * the one-sided </think> guard on thinking rows (v3 Fix 1) and stop_ce_mask_below: no CE on the
    </think> target of a thinking row whose reasoning is shorter than that many tokens (v3: short traces taught early
    stopping);
  - a multi-turn row (tools/loop_data_build.py --source agent:...) carries loss_mask (1 on the assistant tokens) and
    think_spans: CE = the token mean over its supervised tokens (loss_mask / sum), the KL anchor on its last kl_window
    SUPERVISED positions (never on tool results or user text), and the </think> guard and stop_ce_mask_below per think
    span. Rows without loss_mask train exactly as before (row_objective);
  - the T=1 teacher is free: s_0 through the frozen coda (LoopModel.teacher_states);
  - AdamW: entry gates gs/gm at lr * gate_lr_mult without decay, entry mixer A/B at lr with wd, core/coda LoRA at
    lora_lr with wd; linear warmup + cosine to min_lr_ratio; clip 1.0 per group (LoRA vs loop never rescale each other).
    Adam moves a parameter by about its lr per step, so a zero-init gate can reach at most sum_t lr_t: at lr 1e-4 that
    is ~0.017 after 300 steps (tanh blends < 2 % of the looped state in) and the loop arm stays the control in all
    but name. gate_lr_mult (default 20) lifts that ceiling to ~0.33 / ~0.66 at 300 / 600 steps (review 2026-11-27).
Data order and depth draws derive from (seed, step), so a resumed run replays exactly; a resume with another config
or other training rows is refused.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import ane_teacher as AT
from . import loop as LP
from . import stqtrain as T
from .packing import pack_bfd_bitset


@dataclass
class SFTConfig:
    steps: int = 600
    rows_per_step: int = 2
    rows_per_pass: int = 2
    pass_tokens: int = 0  # > 0: micro-batches by token budget instead of rows_per_pass (module doc)
    max_train_passes: int = 3
    t2_prob: float = 0.65
    ret_frac: float = 0.25
    lr: float = 1e-4
    gate_lr_mult: float = 20.0  # entry gs gate trains at lr * gate_lr_mult
    gm_lr_mult: float = 1.0  # entry gm gate trains at lr * gm_lr_mult
    b_lr_mult: float = 1.0  # > 1.0 separates entry.p*.b into its own clip/AdamW group at lr * b_lr_mult
    lora_lr: float = 3e-5
    wd: float = 0.01
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.1
    clip: float = 1.0
    lam_kl: float = 0.2
    kl_on_all: bool = True
    kl_window: int = 256
    kl_topk: int = 128
    lam_stop: float = 0.0
    stop_ce_mask_below: int = 0
    guard_eos: bool = False  # B': guard EOS as well as </think> inside thinking spans
    kl_stride: int = 0  # B': > 0 adds every kl_stride-th supervised position to the KL anchor
    long_row_tokens: int = 0  # B': > 0 caps depth of micro-batches exceeding this token count
    long_row_max_passes: int = 2
    scale: float = 2.0
    seed: int = 0
    control: bool = False  # the matched no-loop control: same core + coda LoRA, same data, trained at T = 1
    targets: str = ""  # empty = all block.SITES; else canonical comma-separated site subset
    indep_cursors: bool = False  # True = independent sup/ret cursors so ret draws never skip sup rows
    freeze_lora_steps: int = 0  # v4 Phase A: keep core/coda LoRAs frozen for steps 1..freeze_lora_steps
    anchor_dropout: float = 0.0  # v4 Phase B: probability of force_carry=True on supervised T >= 2 micro-batches
    tie_stream_gates: bool = False  # v4 mHC: tie gs/gm per mHC stream [hc, 1] broadcast to [hc, D] + clamp gs >= 0
    warmstart_loop: str = ""  # optional existing checkpoint/export to warm-start core + active coda LoRAs from
    warmstart_entry: str = ""  # v4.1: optional checkpoint/export to warm-start entry (a, b, gs, gm) from
    warmstart_entry_min_gs: float = 0.0  # v4.1: clamp warm-started entry gs >= atanh(min_gs)
    partial_anchor_dropout: bool = False  # v4.1: 50% span carry_mask on anchor_dropout so gs keeps direct VJP
    cot_elision_prob: float = 0.0  # v4.1: probability on T >= 3 sup steps of eliding <think> clauses
    cot_elision_frac: float = 0.20  # v4.1: fraction of <think> span tokens elided
    prog_margin_w: float = 0.0  # v4.1: Dual Progressive Margin loss weight
    prog_margin_d1: float = 0.05  # v4.1: margin below T=1 reference NLL
    prog_margin_prev: float = 0.025  # v4.1: margin below pass T-1 NLL on T >= 3 steps
    pack_bfd: bool = False  # O(1) 3-level bitset Best-Fit-Decreasing micro-batch packing when pass_tokens > 0
    span_shares: tuple[float, float, float] | None = None  # optional (think_share, stop_share, code_share) fixed-share CE
    deterministic_ret: bool = False  # balanced deterministic retention slot scheduling (eliminates short-trial kl=0 droughts)
    lora_round: str = ""  # optional "trainer" or "sushi" rounding alignment via block.set_lora_round
    router_warn_jaccard: float = 0.25  # warn when recurrent pass mean Jaccard vs pass-0 drops below threshold
    router_warn_load_entropy: float = 0.35  # warn when cross-token marginal expert-load normalized entropy collapses
    router_warn_weight_entropy: float = 0.20  # warn when within-token combine-weight normalized entropy collapses
    train_cd_omega: float = 0.0  # > 0.0 enables differentiable LoopCD-Hidden during training on T >= 2 sup steps
    train_cd_prob: float = 1.0  # probability per T >= 2 sup micro-batch of applying train_cd_omega
    train_cd_ref: str = "prev"  # "prev" or "first" reference pass for train-time LoopCD-Hidden


def pass_groups(picks, rows_per_pass, pass_tokens=0, *, bfd=False):
    """The step's micro-batches, in pick order: rows_per_pass rows each, or (pass_tokens > 0) consecutive rows while
    their tokens sum to at most pass_tokens (or O(1) 3-level bitset BFD when bfd=True; a row over budget goes alone)."""
    if pass_tokens <= 0:
        return [picks[i:i + rows_per_pass] for i in range(0, len(picks), rows_per_pass)]
    if bfd and len(picks) > 2:
        return pack_bfd_bitset(picks, lambda r: len(r["input_ids"]) - 1, pass_tokens)
    groups, cur, n = [], [], 0
    for r in picks:
        t = len(r["input_ids"]) - 1
        if cur and n + t > pass_tokens:
            groups.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += t
    return groups + [cur] if cur else groups


def sample_depth(rng, max_train_passes, t2_prob):
    """looped-Qwen v3 train_loop.sample_depth."""
    if max_train_passes <= 2:
        return 2
    r = rng.random()
    p2 = max(0.20, min(0.90, float(t2_prob)))
    if max_train_passes == 3:
        return 2 if r < p2 else 3
    p3 = p2 + 0.70 * (1.0 - p2)
    if max_train_passes == 4:
        return 2 if r < p2 else (3 if r < p3 else 4)
    return 2 if r < p2 else (3 if r < p3 else rng.randint(4, max_train_passes))


def param_group_of(k: str, b_lr_mult: float = 1.0) -> str:
    """Independent clip/LR groups: 'gate_gs' (.gs), 'gate_gm' (.gm), 'entry_proj' (a, b) or ('entry_proj', 'entry_b')
    when b_lr_mult != 1.0, and 'lora' (core/coda)."""
    if k.startswith("loop.entry.") and k.endswith(".gs"):
        return "gate_gs"
    if k.startswith("loop.entry.") and k.endswith(".gm"):
        return "gate_gm"
    if b_lr_mult != 1.0 and k.startswith("loop.entry.") and k.endswith(".b"):
        return "entry_b"
    if k.startswith("loop.entry."):
        return "entry_proj"
    return "lora"


def _entry_pass_of(k: str) -> int | None:
    """Return pass index q for 'loop.entry.p<q>.*' keys, else None."""
    if not k.startswith("loop.entry.p"):
        return None
    parts = k.split(".")
    if len(parts) >= 4 and parts[2].startswith("p") and parts[2][1:].isdigit():
        return int(parts[2][1:])
    return None


def lr_groups(cfg, entry_mult, lora_mult=None):
    if lora_mult is None:
        lora_mult = entry_mult
    b_mult = float(getattr(cfg, "b_lr_mult", 1.0))

    def lr_of(k):
        grp = param_group_of(k, b_mult)
        if grp == "gate_gs":
            return cfg.lr * cfg.gate_lr_mult * entry_mult
        if grp == "gate_gm":
            return cfg.lr * cfg.gm_lr_mult * entry_mult
        if grp == "entry_b":
            return cfg.lr * b_mult * entry_mult
        if grp == "entry_proj":
            return cfg.lr * entry_mult
        return cfg.lora_lr * lora_mult

    wd_of = lambda k: 0.0 if LP.is_gate_key(k) else cfg.wd  # noqa: E731
    return lr_of, wd_of


def load_warmstart_loop(model, path):
    """Load core_lora and active coda_lora layers from an existing trainer ckpt (`ckpt/step-N[/loop]`) or sushi export
    (`loop.json` + `core/` + `coda/`), intentionally skipping frozen trailing coda layers (e.g. L38..39 when
    coda_lora_layers=2) and keeping `model.loop['entry']` freshly initialized for v4 channel opening."""
    p = Path(path)
    if (p / "loop_config.json").is_file() or (p / "loop" / "loop_config.json").is_file():
        ldir = p if (p / "loop_config.json").is_file() else p / "loop"
        _, src_loop = LP.load_loop(ldir)
        src_core, src_coda = src_loop.get("core_lora") or {}, src_loop.get("coda_lora") or {}
    elif (p / "loop.json").is_file():
        src_core, src_coda = {}, {}
        for part, dst in (("core", src_core), ("coda", src_coda)):
            ad = p / part
            if (ad / "adapter_config.json").is_file():
                acfg = json.loads((ad / "adapter_config.json").read_text())
                if T.file_sha256(ad / "adapter.safetensors") != acfg["adapter_sha256"]:
                    raise ValueError(f"{ad}: adapter.safetensors sha256 mismatch")
                flat = T.load_tensors(ad / "adapter.safetensors")
                dst.update(LP.lora_from_flat(flat, [int(x) for x in acfg["adapter_layers"]]))
    else:
        raise FileNotFoundError(f"{p}: expected loop_config.json, loop/loop_config.json, or loop.json")

    def copy_lora(dst_layers, src_layers, label):
        out = {}
        for L, target_sites in dst_layers.items():
            if L not in src_layers:
                raise ValueError(f"warmstart {p}: missing {label} layer {L} (available {sorted(src_layers)})")
            sd = src_layers[L]
            d = {}
            for s, (ta, tb) in target_sites.items():
                if s not in sd:
                    raise ValueError(f"warmstart {p}: layer {L} missing site {s!r}")
                sa, sb = sd[s]
                if tuple(sa.shape) != tuple(ta.shape) or tuple(sb.shape) != tuple(tb.shape):
                    raise ValueError(f"warmstart {p}: layer {L} site {s!r} shape {sa.shape}/{sb.shape} != {ta.shape}/{tb.shape}")
                d[s] = (mx.array(np.array(sa, np.float32)), mx.array(np.array(sb, np.float32)))
            out[L] = d
        return out

    new_loop = {
        "entry": model.loop["entry"],
        "core_lora": copy_lora(model.loop["core_lora"], src_core, "core"),
        "coda_lora": copy_lora(model.loop["coda_lora"], src_coda, "coda"),
    }
    model.set_loop(new_loop)
    return {
        "warmstart_from": str(p),
        "loaded_core_layers": sorted(new_loop["core_lora"]),
        "loaded_coda_layers": sorted(new_loop["coda_lora"]),
        "skipped_coda_layers": sorted(set(src_coda) - set(new_loop["coda_lora"])),
        "entry_reinitialized": True,
    }


def load_warmstart_entry(model, path, min_gs=0.0):
    """Load `entry` (`gs`, `gm`, `a`, `b`) from a trainer ckpt (`ckpt/step-N[/loop]`) or sushi export (`entry.safetensors`)."""
    p = Path(path)
    if (p / "loop_config.json").is_file() or (p / "loop" / "loop_config.json").is_file():
        ldir = p if (p / "loop_config.json").is_file() else p / "loop"
        _, src_loop = LP.load_loop(ldir)
        src_entry = src_loop["entry"]
    elif (p / "entry.safetensors").is_file():
        flat = T.load_tensors(p / "entry.safetensors")
        src_entry = {}
        q_found = set()
        for fk in flat:
            for pfx in ("entry.p", "loop.entry.p", "p"):
                if fk.startswith(pfx):
                    rest = fk[len(pfx):]
                    dot = rest.find(".")
                    if dot > 0 and rest[:dot].isdigit():
                        q_found.add(int(rest[:dot]))
                    break
        if not q_found:
            raise KeyError(f"{p}/entry.safetensors: no entry pass keys found")
        for q in sorted(q_found):
            d = {}
            for k in LP.ENTRY_NAMES:
                key = next(
                    (cand for cand in (f"entry.p{q}.{k}", f"loop.entry.p{q}.{k}", f"p{q}.{k}") if cand in flat),
                    None,
                )
                if key is None:
                    raise KeyError(f"{p}/entry.safetensors: missing entry.p{q}.{k}")
                d[k] = flat[key]
            src_entry[q] = d
    else:
        raise FileNotFoundError(f"{p}: expected loop_config.json, loop/loop_config.json, or entry.safetensors")

    floor_gs = float(np.arctanh(min(0.99, float(min_gs)))) if float(min_gs) > 0.0 else None
    new_entry = {}
    for q, target_e in model.loop["entry"].items():
        sq = q if q in src_entry else max(src_entry)
        se = src_entry[sq]
        de = {}
        for k, tv in target_e.items():
            arr = np.array(se[k], np.float32)
            if tuple(arr.shape) != tuple(tv.shape):
                raise ValueError(f"warmstart_entry {p}: p{q}.{k} shape {arr.shape} != {tv.shape}")
            if k == "gs" and floor_gs is not None:
                arr = np.maximum(arr, np.float32(floor_gs))
            de[k] = mx.array(arr)
        new_entry[q] = de
    new_loop = dict(model.loop)
    new_loop["entry"] = new_entry
    model.set_loop(new_loop)
    return {
        "warmstart_entry_from": str(p),
        "warmstart_entry_min_gs": float(min_gs),
        "entry_stats": LP.entry_stats(model.loop),
    }


def _sample_span_mask(seq_len, start, end, frac, block_len, rng):
    """Sample contiguous blocks of ~`block_len` inside `[start, end)` covering `~frac` of that span."""
    mask = np.zeros(seq_len, np.float32)
    span = max(0, int(end) - int(start))
    target = int(round(span * float(frac)))
    if span < 16 or target <= 0:
        return mask
    bl = max(8, min(int(block_len), span // 2))
    n_blocks = max(1, int(round(target / bl)))
    for _ in range(n_blocks):
        b0 = rng.randint(int(start), max(int(start), int(end) - bl))
        mask[b0:min(int(end), b0 + bl)] = 1.0
    return mask


def gate_budget(cfg, steps_done):
    """sum of the gate lr over the first `steps_done` optimizer steps: the most an Adam-trained zero-init gate can have
    moved. gs_mean_abs / gate_budget near 1 = the gate pushed one way every step; near 0 = it is not being used."""
    return sum(LP.cosine_lr(s, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio) for s in range(steps_done)) \
        * cfg.lr * cfg.gate_lr_mult


def rows_digest(sup, ret):
    """sha256 of the training rows (ids, loss start, kind, </think> position, and a multi-turn row's loss mask and
    think spans) in order: a resume must see the same. A row without loss_mask hashes as it always did."""
    h = hashlib.sha256()
    for tag, rows in (("sup", sup), ("ret", ret)):
        for r in rows:
            rec = [tag, [int(x) for x in r["input_ids"]], int(r["loss_start"]), r.get("kind", "sup"),
                   r.get("think_end")]
            if r.get("loss_mask") is not None:
                rec += [[int(x) for x in r["loss_mask"]], [[int(a), int(b)] for a, b in r.get("think_spans") or []]]
            h.update(json.dumps(rec).encode())
    return h.hexdigest()


def check_row(r):
    """A row's loss_start, think_end/think_spans and optional loss_mask must fit its ids: mask zero before loss_start,
    some supervised token after, every think span inside the supervised span with its </think> before the end."""
    ids, ls = r["input_ids"], int(r["loss_start"])
    if not 1 <= ls < len(ids):
        raise ValueError(f"row {r.get('id')}: loss_start {ls} outside [1, {len(ids)})")
    m = r.get("loss_mask")
    if m is None:
        te = r.get("think_end")
        if te is not None and not (ls <= int(te) < len(ids)):
            raise ValueError(f"row {r.get('id')}: think_end {te} outside [{ls}, {len(ids)})")
        if int(r.get("think_tokens", 0)) < 0:
            raise ValueError(f"row {r.get('id')}: think_tokens {r.get('think_tokens')} < 0")
        return
    if len(m) != len(ids) or any(m[:ls]) or not any(m[ls:]):
        raise ValueError(f"row {r.get('id')}: loss_mask does not fit input_ids / loss_start")
    for a, b in r.get("think_spans") or []:
        if not ls <= int(a) <= int(b) < len(ids):
            raise ValueError(f"row {r.get('id')}: think span {[a, b]} outside [{ls}, {len(ids)})")


def row_objective(r, cfg):
    """One row's head objective over the targets ids[loss_start:] (relative positions 0..n-1): CE weights, the KL
    positions (the last kl_window of all of them, or of the supervised ones for a masked row), the think spans
    (start, </think> index, reasoning tokens) and the </think>-guard mask (targets inside a think block)."""
    ids, ls = r["input_ids"], int(r["loss_start"])
    n = len(ids) - ls
    sup = r.get("kind", "sup") == "sup"
    mask = r.get("loss_mask")
    if mask is None:
        ce_w = np.full(n, (1.0 / n) if sup else 0.0, np.float32)
        te = r.get("think_end")
        spans = [] if te is None else [(ls, int(te), int(r.get("think_tokens", 0)))]
        rel = np.arange(max(0, n - cfg.kl_window), n)
        if cfg.kl_stride > 0:
            rel = np.union1d(np.arange(0, n, cfg.kl_stride), rel)
        n_sup = n
    else:
        m = np.asarray(mask[ls:], np.float64)
        n_sup = int(m.sum())
        ce_w = (m / n_sup).astype(np.float32) if sup else np.zeros(n, np.float32)
        spans = [(int(a), int(b), int(b) - int(a)) for a, b in r.get("think_spans") or []]
        cand = np.flatnonzero(m)
        rel = cand[max(0, len(cand) - cfg.kl_window):]
        if cfg.kl_stride > 0:
            rel = np.union1d(cand[::cfg.kl_stride], rel)
    if sup and cfg.stop_ce_mask_below:
        for _, e, k in spans:
            if k < cfg.stop_ce_mask_below and 0 <= e - ls < n:
                ce_w[e - ls] = 0.0
    if sup and cfg.span_shares is not None and spans:
        if len(cfg.span_shares) != 3 or any(float(x) < 0.0 for x in cfg.span_shares) or sum(cfg.span_shares) <= 0.0:
            raise ValueError(f"span_shares must be 3 non-negative numbers with positive sum, got {cfg.span_shares}")
        active = ce_w > 0.0
        if np.any(active):
            is_stop = np.zeros(n, bool)
            is_think = np.zeros(n, bool)
            for a, e, _ in spans:
                r_a, r_e = max(0, a - ls), e - ls
                if 0 <= r_e < n:
                    is_stop[r_e] = True
                if r_a < min(n, r_e):
                    is_think[r_a:min(n, r_e)] = True
            is_think &= ~is_stop
            b_think = active & is_think
            b_stop = active & is_stop
            b_code = active & (~is_think) & (~is_stop)
            buckets = [(b_think, float(cfg.span_shares[0])),
                       (b_stop, float(cfg.span_shares[1])),
                       (b_code, float(cfg.span_shares[2]))]
            non_empty = [(bm, sh) for bm, sh in buckets if np.any(bm) and sh > 0.0]
            if non_empty:
                tot_sh = sum(sh for _, sh in non_empty)
                new_w = np.zeros(n, np.float64)
                for bm, sh in non_empty:
                    cnt = int(np.count_nonzero(bm))
                    new_w[bm] = (sh / tot_sh) / cnt
                ce_w = new_w.astype(np.float32)
    stop_mask = np.zeros(n, bool)
    for a, e, _ in spans:
        r_a, r_e = max(0, a - ls), max(0, min(n, e - ls))
        if r_a < r_e:
            stop_mask[r_a:r_e] = True
    return {"ls": ls, "n": n, "sup": sup, "ce_w": ce_w, "rel": rel, "spans": spans, "stop_mask": stop_mask,
            "n_sup": n_sup}


def supervised_router_mask(r: dict, cfg: SFTConfig | None = None, *, obj: dict | None = None) -> np.ndarray:
    """Boolean mask [S] (S = len(input_ids) - 1) selecting causal hidden/router positions that predict supervised
    assistant tokens (`ce_w > 0` on `sup` rows) or KL-anchored positions (`rel` on `ret` rows).
    Prevents long user/tool prompt prefixes from diluting recurrent MoE router-drift & collapse telemetry."""
    if obj is None:
        obj = row_objective(r, cfg or SFTConfig())
    return LP.supervised_router_mask_from_objective(r["input_ids"], obj)


def _pool_step_router_stats(traces: list, n_experts: int) -> dict:
    return LP.pool_router_traces(traces, n_experts)


class LoopSFT:
    """The training loop over an in-memory LoopModel (stem mode) and row lists (dicts with entry, input_ids,
    loss_start, kind, mode, think_end, think_tokens)."""

    def __init__(self, model, sup_rows, ret_rows, cfg, out, *, log=print, resuming=False):
        if not model.stem:
            raise ValueError("loop SFT trains the stem layout (lora_mode='stem')")
        if not sup_rows:
            raise ValueError("no supervised rows")
        self.m, self.sup, self.ret, self.cfg, self.out, self.log = model, list(sup_rows), list(ret_rows), cfg, \
            Path(out), log
        for r in self.sup + self.ret:
            check_row(r)
        self.none = {L: {} for L in model.layers}
        model.control = bool(cfg.control)
        if model.loop is None:
            sites = tuple(s.strip() for s in cfg.targets.split(",") if s.strip()) if cfg.targets else LP.block.SITES
            model.set_loop(model.new_loop(sites=sites))
        self.warmstart_info = None
        if not resuming:
            if cfg.warmstart_loop:
                self.warmstart_info = load_warmstart_loop(model, cfg.warmstart_loop)
            if cfg.warmstart_entry:
                einfo = load_warmstart_entry(model, cfg.warmstart_entry, min_gs=cfg.warmstart_entry_min_gs)
                self.warmstart_info = {**(self.warmstart_info or {}), **einfo}
        if cfg.tie_stream_gates and not resuming:
            tied = LP.loop_to_tensors(model.loop)
            for k in list(tied):
                if LP.is_gate_key(k):
                    v = np.broadcast_to(tied[k].mean(axis=-1, keepdims=True), tied[k].shape).copy().astype(np.float32)
                    if k.endswith(".gs"):
                        v = np.maximum(v, np.float32(0.0))
                    tied[k] = v
            model.set_loop(LP.tensors_to_loop(tied, model.spec))
        self.opt = T.new_opt(LP.loop_to_tensors(model.loop))
        self.entry_steps = {int(q): 0 for q in model.loop["entry"]}
        self.step = 0
        self.stop_id = getattr(model, "stop_id", None)
        self.eos_id = getattr(model, "eos_id", None)
        if cfg.long_row_tokens > 0 and not cfg.control and cfg.long_row_max_passes < 2:
            raise ValueError("long_row_max_passes must be >= 2 (T = 1 trains nothing in stem mode)")
        if cfg.guard_eos and (self.eos_id is None or self.stop_id is None or cfg.lam_stop <= 0):
            raise ValueError("guard_eos needs lam_stop > 0 and the model's stop_id and eos_id")
        if not (0.0 <= float(cfg.anchor_dropout) <= 1.0):
            raise ValueError(f"anchor_dropout {cfg.anchor_dropout} must be in [0, 1]")
        if int(cfg.freeze_lora_steps) < 0:
            raise ValueError(f"freeze_lora_steps {cfg.freeze_lora_steps} must be >= 0")
        LP.block.set_lora_round(cfg.lora_round or "trainer")
        if cfg.span_shares is not None:
            cfg.span_shares = tuple(float(x) for x in cfg.span_shares)
            if len(cfg.span_shares) != 3 or any(x < 0.0 for x in cfg.span_shares) or sum(cfg.span_shares) <= 0.0:
                raise ValueError(f"span_shares must be 3 non-negative numbers with positive sum, got {cfg.span_shares}")
        self.rows_digest = rows_digest(self.sup, self.ret)
        self._cursors = {0: (0, 0)}
        self._ane_teacher = AT.AsyncANETeacherManager(self.out)

    def _is_ret_slot(self, rng, gslot: int) -> bool:
        if not self.ret or self.cfg.ret_frac <= 0.0:
            return False
        if self.cfg.ret_frac >= 1.0:
            return True
        if self.cfg.deterministic_ret:
            rf = float(self.cfg.ret_frac)
            return math.floor((gslot + 1) * rf + 1e-12) > math.floor(gslot * rf + 1e-12)
        return rng.random() < self.cfg.ret_frac

    # ---- data order (deterministic in (seed, step))
    def _perm(self, n, epoch, salt):
        return np.random.default_rng([self.cfg.seed, salt, epoch]).permutation(n)

    def _indep_counts_before(self, step):
        """Exact (sup_seen, ret_seen) strictly before optimizer step `step` (deterministic in seed, memoized)."""
        if step in self._cursors:
            return self._cursors[step]
        s0 = max((s for s in self._cursors if s < step), default=0)
        n_sup, n_ret = self._cursors[s0]
        for s in range(s0, step):
            rng = random.Random(self.cfg.seed * 1_000_003 + s)
            for j in range(self.cfg.rows_per_step):
                if self._is_ret_slot(rng, s * self.cfg.rows_per_step + j):
                    n_ret += 1
                else:
                    n_sup += 1
            self._cursors[s + 1] = (n_sup, n_ret)
        return n_sup, n_ret

    def plan(self, step):
        """[(row, depth)] for optimizer step `step`: replayable from the seed alone."""
        rng = random.Random(self.cfg.seed * 1_000_003 + step)
        picks = []
        if self.cfg.indep_cursors:
            k_sup, k_ret = self._indep_counts_before(step)
            for j in range(self.cfg.rows_per_step):
                use_ret = self._is_ret_slot(rng, step * self.cfg.rows_per_step + j)
                if use_ret:
                    pool, salt, k = self.ret, 2, k_ret
                    k_ret += 1
                else:
                    pool, salt, k = self.sup, 1, k_sup
                    k_sup += 1
                perm = self._perm(len(pool), k // len(pool), salt)
                picks.append(pool[int(perm[k % len(pool)])])
        else:
            for j in range(self.cfg.rows_per_step):
                use_ret = self._is_ret_slot(rng, step * self.cfg.rows_per_step + j)
                pool, salt = (self.ret, 2) if use_ret else (self.sup, 1)
                k = step * self.cfg.rows_per_step + j
                perm = self._perm(len(pool), k // len(pool), salt)
                picks.append(pool[int(perm[k % len(pool)])])
        groups = pass_groups(picks, self.cfg.rows_per_pass, self.cfg.pass_tokens, bfd=self.cfg.pack_bfd)
        out = []
        for g in groups:
            d = 1 if self.cfg.control else sample_depth(rng, self.cfg.max_train_passes, self.cfg.t2_prob)
            if (self.cfg.long_row_tokens > 0 and not self.cfg.control
                    and sum(len(r["input_ids"]) - 1 for r in g) > self.cfg.long_row_tokens):
                d = min(d, self.cfg.long_row_max_passes)
            out.append((g, d))
        return out

    # ---- objective
    def _head(self, rows, metrics, elide_masks=None):
        cfg, m = self.cfg, self.m

        def head_fn(i, h, pre, teacher):
            r = rows[i]
            o = row_objective(r, cfg)
            ids, ls, n, sup = r["input_ids"], o["ls"], o["n"], o["sup"]
            w_kl = cfg.lam_kl * (0.5 if sup else 1.0)
            want_kl = w_kl > 0 and (not sup or cfg.kl_on_all) and (len(o["rel"]) > 0)
            thinks = bool(o["spans"])
            am = (o["ce_w"] > 0.0) if r.get("loss_mask") is not None else None
            ane_res = (
                self._ane_teacher.consume_row(
                    i,
                    model=m,
                    teacher=teacher,
                    ids=ids,
                    kl_topk=cfg.kl_topk,
                    mlx_teacher_topk_fn=LP.teacher_topk,
                    mlx_token_nll_fn=LP.token_nll,
                    active_mask=am,
                )
                if teacher is not None
                else None
            )
            kl = stop = prog = None
            if want_kl or (cfg.lam_stop > 0 and thinks):
                rel = o["rel"]
                guard = cfg.lam_stop > 0 and thinks and self.stop_id is not None
                gids = (self.stop_id, self.eos_id) if cfg.guard_eos else (self.stop_id,)
                pos = np.arange(n) if guard else rel
                if ane_res is not None and (want_kl or guard):
                    idx, lp, ex = ane_res["idx"], ane_res["lp"], ane_res["ex"]
                else:
                    idx, lp, ex = LP.teacher_topk(m, teacher[0], teacher[1], pos + ls - 1, k=cfg.kl_topk,
                                                  extra_ids=gids if guard else ())
                if want_kl:
                    sel = mx.array(np.searchsorted(pos, rel).astype(np.int32))
                    kl = {"rel": rel, "idx": idx[sel], "lp": lp[sel], "w": w_kl}
                if guard and cfg.guard_eos:
                    stop = {"ids": list(gids), "mask": o["stop_mask"], "ref": ex, "w": cfg.lam_stop}
                elif guard:
                    stop = {"id": self.stop_id, "mask": o["stop_mask"], "ref": ex[:, 0], "w": cfg.lam_stop}
            if sup and not cfg.control and cfg.prog_margin_w > 0.0 and teacher is not None:
                if ane_res is not None and ane_res.get("ref_nll") is not None:
                    ref_nll = ane_res["ref_nll"].copy()
                else:
                    ref_nll = LP.token_nll(m, teacher[0], teacher[1], ids, ls, active_mask=am)
                if elide_masks is not None and elide_masks[i] is not None:
                    # Pass 0 saw un-elided anchor; don't force elided span tokens to beat un-elided d=1 token-by-token
                    em_sup = np.asarray(elide_masks[i][ls - 1:len(ids) - 1], np.float32)
                    ref_nll = np.where(em_sup > 0.0, 0.0, ref_nll)
                ph, pp = getattr(m, "_last_prev_states", (None, None))
                prev_nll = LP.token_nll(m, ph[i], pp[i], ids, ls, active_mask=am) if (ph is not None and pp is not None) else None
                prog = {"w": cfg.prog_margin_w, "ref_nll": ref_nll, "m_d1": cfg.prog_margin_d1,
                        "prev_nll": prev_nll, "m_prev": cfg.prog_margin_prev}
            head_kw = {"ce_w": o["ce_w"], "kl": kl, "stop": stop}
            if prog is not None:
                head_kw["prog"] = prog
            dh, dpre, info = LP.head_ce_kl(m, h, pre, ids, ls, **head_kw)
            mrec = {"kind": r.get("kind", "sup"), "ce": info["ce_sum"], "kl": info["kl_mean"],
                    "stop": info["stop_mean"], "tokens": len(ids) - 1, "sup_tokens": o["n_sup"]}
            if prog is not None:
                mrec["prog"] = info.get("prog_sum", 0.0)
            metrics.append(mrec)
            return dh, dpre, {"_router_mask": supervised_router_mask(r, cfg, obj=o)}
        return head_fn

    def need_teacher(self):
        return self.cfg.lam_kl > 0 or self.cfg.lam_stop > 0 or self.cfg.prog_margin_w > 0

    def need_teacher_for_rows(self, rows) -> bool:
        """Exact per-micro-batch check: skips 16-layer teacher_states recomputation on sup-only batches when
        kl_on_all=False, lam_stop=0 (or no think spans), and prog_margin_w=0 (or control=True)."""
        if not self.need_teacher():
            return False
        cfg = self.cfg
        for r in rows:
            sup = r.get("kind", "sup") == "sup"
            o = row_objective(r, cfg)
            if not sup and cfg.lam_kl > 0 and len(o["rel"]) > 0:
                return True
            if sup and cfg.lam_kl > 0 and cfg.kl_on_all and len(o["rel"]) > 0:
                return True
            if cfg.lam_stop > 0 and bool(o["spans"]):
                return True
            if sup and (not cfg.control) and cfg.prog_margin_w > 0.0:
                return True
        return False

    # ---- one optimizer step
    def train_step(self):
        cfg, m = self.cfg, self.m
        t0 = time.perf_counter()
        ane_on = self._ane_teacher.begin_step(self.step, cfg, m)
        lora_frozen = bool(cfg.freeze_lora_steps > 0 and self.step < cfg.freeze_lora_steps and not cfg.control)
        drop_rng = random.Random(cfg.seed * 2_000_033 + self.step + 0x9E3779B9)
        acc, metrics, depths, carries, elides, train_cds, r_traces, r_telems = None, [], [], [], [], [], [], []
        for rows, depth in self.plan(self.step):
            m.passes = depth
            depths.append(depth)
            has_sup = any(r.get("kind", "sup") == "sup" for r in rows)
            do_train_cd = bool((not cfg.control) and depth >= 2 and has_sup
                               and cfg.train_cd_omega > 0.0
                               and (cfg.train_cd_prob >= 1.0 or drop_rng.random() < cfg.train_cd_prob))
            train_cds.append(do_train_cd)
            m.train_cd_omega = float(cfg.train_cd_omega) if do_train_cd else 0.0
            m.train_cd_ref = str(cfg.train_cd_ref)
            do_drop = bool((not lora_frozen) and (not cfg.control) and depth >= 2 and has_sup
                           and cfg.anchor_dropout > 0.0 and drop_rng.random() < cfg.anchor_dropout)
            do_elide = bool((not lora_frozen) and (not cfg.control) and depth >= 3 and has_sup
                            and cfg.cot_elision_prob > 0.0 and drop_rng.random() < cfg.cot_elision_prob)
            fc = bool(do_drop and not cfg.partial_anchor_dropout)
            cms = None
            if do_drop and cfg.partial_anchor_dropout:
                cms = []
                for r in rows:
                    sl = len(r["input_ids"]) - 1
                    ls0 = max(0, int(r["loss_start"]) - 1)
                    cms.append(_sample_span_mask(sl, ls0, sl, 0.50, 64, drop_rng)
                               if r.get("kind", "sup") == "sup" else np.zeros(sl, np.float32))
            ems = None
            if do_elide:
                ems = []
                for r in rows:
                    sl = len(r["input_ids"]) - 1
                    em = np.zeros(sl, np.float32)
                    if r.get("kind", "sup") == "sup":
                        for a_sp, e_sp, k_sp in row_objective(r, cfg)["spans"]:
                            if k_sp >= 24:
                                tail_guard = min(16, k_sp // 4)
                                em = np.maximum(em, _sample_span_mask(sl, max(0, a_sp - 1), max(0, e_sp - tail_guard),
                                                                      cfg.cot_elision_frac, 48, drop_rng))
                    ems.append(em)
            carries.append(do_drop)
            elides.append(do_elide)
            need_prev = bool((not cfg.control) and depth >= 3 and has_sup and cfg.prog_margin_w > 0.0)
            want_t = self.need_teacher_for_rows(rows)
            t_hook = (
                self._ane_teacher.prepare_microbatch(
                    step=self.step,
                    model=m,
                    rows=rows,
                    cfg=cfg,
                    row_objective_fn=row_objective,
                    head_chunk=LP._head_chunk_default(None),
                    stop_id=self.stop_id,
                    eos_id=self.eos_id,
                )
                if (ane_on and want_t)
                else None
            )
            extra_kw = {"on_teacher_ready": t_hook} if t_hook is not None else {}
            try:
                res = m.rows_grads_fn(rows, self.none, cfg.scale, self._head(rows, metrics, elide_masks=ems),
                                      teacher=want_t,
                                      force_carry=fc, carry_masks=cms, elide_masks=ems, prev_pass=need_prev,
                                      collect_router_traces=r_traces,
                                      **extra_kw)
            finally:
                m.train_cd_omega = 0.0
            for _, info in res:
                if info["route_flips_recompute"]:
                    raise RuntimeError("router replay mismatch on recompute")
                if info.get("router_telemetry_raw") is not None:
                    r_telems.append(info["router_telemetry_raw"])
                g = info["loop_grads"]
                acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}
        entry_mult = LP.cosine_lr(self.step, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        if lora_frozen:
            lora_mult = 0.0
        elif cfg.freeze_lora_steps > 0 and not cfg.control:
            lora_mult = LP.cosine_lr(self.step - cfg.freeze_lora_steps, max(1, cfg.steps - cfg.freeze_lora_steps),
                                     cfg.warmup_frac, cfg.min_lr_ratio)
        else:
            lora_mult = entry_mult
        lr_of, wd_of = lr_groups(cfg, entry_mult, lora_mult)
        params = LP.loop_to_tensors(m.loop)
        max_depth = 0 if cfg.control else max(depths, default=0)
        untouched_passes = {q for q in self.entry_steps if q >= max_depth}

        def frozen_of(k):
            if lora_frozen and param_group_of(k) == "lora":
                return True
            q = _entry_pass_of(k)
            return q is not None and q in untouched_passes

        def step_of(k, t):
            if cfg.freeze_lora_steps > 0 and not cfg.control and param_group_of(k) == "lora":
                return max(1, t - cfg.freeze_lora_steps)
            q = _entry_pass_of(k)
            if q is not None:
                return self.entry_steps[q] + 1
            return t

        if cfg.tie_stream_gates:
            acc = {
                k: (np.broadcast_to(v.mean(axis=-1, keepdims=True), v.shape).copy().astype(np.float32)
                    if LP.is_gate_key(k) else v)
                for k, v in acc.items()
            }
        b_mult = float(getattr(cfg, "b_lr_mult", 1.0))
        grp_fn = lambda k: param_group_of(k, b_mult)  # noqa: E731
        sq = {"gate_gs": 0.0, "gate_gm": 0.0, "entry_proj": 0.0, "entry_b": 0.0, "lora": 0.0}
        for k, v in acc.items():
            if frozen_of(k):
                continue
            grp = grp_fn(k)
            sq[grp] += float(np.sum((v / cfg.rows_per_step) ** 2))
        try:
            new, self.opt, st = LP.clip_and_adam_groups(
                params, acc, cfg.rows_per_step, self.opt, lr_of=lr_of, group_of=grp_fn, wd_of=wd_of,
                frozen_of=frozen_of, step_of=step_of, clip=cfg.clip,
            )
        except FloatingPointError:
            if self.step > 0 and not (self.out / "ckpt" / f"step-{self.step:06d}" / "state.json").is_file():
                self.save({"emergency": "nonfinite_grad", "failed_step": self.step + 1})
            raise
        if cfg.tie_stream_gates:
            for k in list(new):
                if k.startswith("loop.entry.") and k.endswith(".gs") and not frozen_of(k):
                    new[k] = np.maximum(new[k], np.float32(0.0))
        for q in self.entry_steps:
            if q not in untouched_passes:
                self.entry_steps[q] += 1
        m.set_loop(LP.tensors_to_loop(new, m.spec))
        m.passes = 1 if cfg.control else m.spec.passes
        self.step += 1
        sup = [x for x in metrics if x["kind"] == "sup"]
        rec = {"event": "step", "step": self.step, "depths": depths, "force_carry": any(carries),
               "cot_elide": any(elides), "train_cd": any(train_cds),
               "lora_frozen": lora_frozen, "lr_mult": entry_mult, "lora_lr_mult": lora_mult,
               "ce": float(np.mean([x["ce"] for x in sup])) if sup else None,
               "prog": float(np.mean([x.get("prog", 0.0) for x in sup])) if sup else 0.0,
               "kl": float(np.mean([x["kl"] for x in metrics])), "stop": float(np.mean([x["stop"] for x in metrics])),
               "rows": len(metrics), "ret_rows": len(metrics) - len(sup), "tokens": sum(x["tokens"] for x in metrics),
               "grad_norm": st["grad_norm"],
               "grad_norm_gate_gs": math.sqrt(sq["gate_gs"]),
               "grad_norm_gate_gm": math.sqrt(sq["gate_gm"]),
               "grad_norm_gate_scalar": math.sqrt(sq["gate_gs"] + sq["gate_gm"]),
               "grad_norm_entry_proj": math.sqrt(sq["entry_proj"] + sq["entry_b"]),
               "grad_norm_entry_b": math.sqrt(sq["entry_b"]),
               "grad_norm_entry": math.sqrt(sq["gate_gs"] + sq["gate_gm"] + sq["entry_proj"] + sq["entry_b"]),
               "grad_norm_lora": math.sqrt(sq["lora"]),
               "clip_scales": st.get("group_clip_scales"),
               "t_step_s": time.perf_counter() - t0,
               "peak_gb": mx.get_peak_memory() / 1e9, "entry": LP.entry_stats(m.loop)}
        budget = gate_budget(cfg, self.step)
        rec["gate_budget"] = budget
        for e in rec["entry"].values():
            e["gs_budget_frac"] = e["gs_mean_abs"] / budget if budget > 0 else None
        sc = m.stem_cache_stats() if hasattr(m, "stem_cache_stats") else None
        if sc and sc.get("budget_gb", 0.0) > 0.0:
            rec["stem_cache"] = sc
        if r_traces and not cfg.control:
            n_exp = int(m.cfg.get("n_routed_experts", m.cfg.get("num_experts", 256)))
            r_stats = _pool_step_router_stats(r_traces, n_exp)
            if r_stats:
                rec["router"] = r_stats
                r_warns = LP.router_drift_warnings(
                    r_stats,
                    min_jaccard_vs_p0=cfg.router_warn_jaccard,
                    min_load_entropy_norm=cfg.router_warn_load_entropy,
                    min_weight_entropy_norm=cfg.router_warn_weight_entropy,
                )
                if r_warns:
                    rec["router_warnings"] = r_warns
        rt_summary = LP.summarize_router_telemetry(r_telems)
        if rt_summary is not None:
            rec["router_telemetry"] = rt_summary
        return rec

    # ---- checkpoints
    def save(self, extra=None):
        import os
        import shutil

        ckpt_root = self.out / "ckpt"
        ckpt_root.mkdir(parents=True, exist_ok=True)
        d = ckpt_root / f"step-{self.step:06d}"
        tmp = ckpt_root / f".step-{self.step:06d}.tmp.{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=False)
        try:
            LP.save_loop(tmp / "loop", self.m.spec, self.m.loop, training={"step": self.step, "cfg": asdict(self.cfg)})
            opt_t = {f"m.{k}": v for k, v in self.opt["m"].items()} | {f"v.{k}": v for k, v in self.opt["v"].items()}
            osha = T.save_tensors(opt_t, tmp / "optimizer.safetensors")
            (tmp / "state.json").write_text(json.dumps({"step": self.step, "adam_t": self.opt["t"],
                                                        "entry_steps": {str(q): int(v) for q, v in self.entry_steps.items()},
                                                        "optimizer_sha256": osha, "cfg": asdict(self.cfg),
                                                        "rows_digest": self.rows_digest, **(extra or {})}, indent=1) + "\n")
            if d.exists():
                shutil.rmtree(d)
            tmp.rename(d)
        except Exception:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            raise
        return d

    def load(self, ckpt):
        d = Path(ckpt)
        st = json.loads((d / "state.json").read_text())
        if T.file_sha256(d / "optimizer.safetensors") != st["optimizer_sha256"]:
            raise ValueError(f"{d}: optimizer sha256 mismatch")
        spec, loop = LP.load_loop(d / "loop")
        if spec != self.m.spec:
            raise ValueError(f"{d}: loop spec {spec} != {self.m.spec}")
        saved, now = st.get("cfg") or {}, asdict(self.cfg)
        if saved.get("span_shares") is not None:
            saved["span_shares"] = tuple(float(x) for x in saved["span_shares"])
        saved = {**{k: v for k, v in asdict(SFTConfig()).items() if k not in saved}, **saved}  # fields added later
        init_only = {"warmstart_loop", "warmstart_entry", "warmstart_entry_min_gs"}
        diff = {k: (saved.get(k), now.get(k)) for k in sorted((set(saved) | set(now)) - init_only)
                if saved.get(k) != now.get(k)}
        if diff:  # e.g. the control resumed without --control would silently train a hybrid
            raise ValueError(f"{d}: resume config differs from the checkpoint's (saved, now): {diff}")
        if st.get("rows_digest") != self.rows_digest:
            raise ValueError(f"{d}: resume rows differ from the checkpoint's (rows_digest {st.get('rows_digest')} != "
                             f"{self.rows_digest}): same rows files, --val-rows and order are required")
        self.m.set_loop(loop)
        ot = T.load_tensors(d / "optimizer.safetensors")
        keys = set(LP.loop_to_tensors(loop))
        self.opt = {"t": int(st["adam_t"]), "m": {k: ot[f"m.{k}"] for k in keys}, "v": {k: ot[f"v.{k}"] for k in keys}}
        raw_es = st.get("entry_steps")
        self.entry_steps = ({int(q): int(raw_es.get(str(q), st["adam_t"])) for q in self.m.loop["entry"]}
                            if isinstance(raw_es, dict)
                            else {int(q): int(st["adam_t"]) for q in self.m.loop["entry"]})
        self.step = int(st["step"])
        return st

    def run(self, until, *, ckpt_every=100, on_step=None):
        try:
            while self.step < until:
                rec = self.train_step()
                self.log(rec)
                # checkpoint BEFORE on_step (val / probe val, up to ~45 min): benchmarks can start on it at once, and a crash
                # or stop during the val never loses the step's weights (the val does not change them)
                if self.step % ckpt_every == 0 or self.step == until:
                    self.log({"event": "ckpt", "step": self.step, "dir": str(self.save())})
                if on_step:
                    on_step(rec)
        finally:
            self._ane_teacher.close()


def val_nll(model, rows, depths, scale=2.0, batch=2, *, zero_gates=False, batch_tokens=0, ablate=None,
            control_t1=False, pos_edges=None, by_pos=None, pack_bfd=False):
    """Mean supervised NLL (a masked row: over its loss_mask tokens) of held-out rows at each depth (T = 1 is the stock
    model in stem mode unless control_t1=True, which runs the 1-pass same-LoRA control [core+coda LoRAs ON, entry
    bypassed, depth=1])."""
    out, none = {}, {L: {} for L in model.layers}
    edges = [0, *sorted(int(e) for e in (pos_edges or ())), 1 << 30]
    keep, keep_loop, keep_ctl = model.passes, model.loop, model.control
    if zero_gates:
        ablate = LP.zero_loop
    if ablate is not None:
        model.set_loop(ablate(keep_loop))
    if control_t1:
        model.control = True
        depths = [1]
    try:
        for t in depths:
            model.passes = t
            vals, bsum, bcnt = [], np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
            for grp in pass_groups(rows, batch, batch_tokens, bfd=pack_bfd):
                for r, lp in zip(grp, model.logprobs_batched(grp, none, scale)):
                    lp = np.asarray(lp, np.float64)
                    ls = int(r["loss_start"])
                    pos = np.arange(ls, ls + len(lp))
                    if r.get("loss_mask") is not None:  # multi-turn: the supervised (assistant) tokens only
                        sel = np.asarray(r["loss_mask"][ls:], bool)
                        lp, pos = lp[sel], pos[sel]
                    if lp.size == 0:
                        continue
                    vals.append(float(-np.mean(lp)))
                    if by_pos is not None:
                        b = np.searchsorted(edges, pos, side="right") - 1
                        np.add.at(bsum, b, -lp)
                        np.add.at(bcnt, b, 1)
            out[int(t)] = float(np.mean(vals)) if vals else None
            if by_pos is not None:
                by_pos[int(t)] = {f"{edges[i]}-{edges[i + 1] - 1 if i + 2 < len(edges) else 'end'}":
                                  (float(bsum[i] / bcnt[i]) if bcnt[i] else None) for i in range(len(edges) - 1)}
    finally:
        model.passes = keep
        model.control = keep_ctl
        if ablate is not None:
            model.set_loop(keep_loop)
    return out


def val_nll_multi(model, rows, depths, scale=2.0, batch=2, *, batch_tokens=0,
                  include_control_t1=False, include_anchor_t2=False, pack_bfd=False,
                  router_out: dict | None = None):
    """Bit-exact shared-chain version of calling val_nll separately across `depths`, control_t1, and anchor_t2.
    Returns {key: mean_nll} for each int in `depths` plus optional 'control_t1' and 'anchor_t2'.
    When `router_out` (a dict) is supplied and max(depths) >= 2 in stem mode, populates validation-set
    recurrent MoE router-drift & expert-load collapse diagnostics over supervised token positions."""
    depths = list(dict.fromkeys(int(d) for d in depths))
    if (not model.stem) or model.control or float(model.loop_cd_omega) != 0.0:
        out = val_nll(model, rows, depths, scale, batch, batch_tokens=batch_tokens, pack_bfd=pack_bfd) if depths else {}
        prev_ctl, prev_omega = model.control, model.loop_cd_omega
        try:
            if include_control_t1:
                model.loop_cd_omega = 0.0
                out["control_t1"] = val_nll(model, rows, [1], scale, batch, batch_tokens=batch_tokens,
                                            control_t1=True, pack_bfd=pack_bfd)[1]
            if include_anchor_t2:
                model.control = False
                model.loop_cd_omega = 0.0
                drm = bool(getattr(model.spec, "delta_rms_match", False))
                out["anchor_t2"] = val_nll(model, rows, [2], scale, batch, batch_tokens=batch_tokens,
                                           ablate=lambda lp: LP.anchor_only_loop(lp, delta_rms_match=drm),
                                           pack_bfd=pack_bfd)[2]
        finally:
            model.control = prev_ctl
            model.loop_cd_omega = prev_omega
        return out
    none = {L: {} for L in model.layers}
    keys = list(depths) + (["control_t1"] if include_control_t1 else []) + (["anchor_t2"] if include_anchor_t2 else [])
    vals = {k: [] for k in keys}
    want_router = router_out is not None and any(d >= 2 for d in depths)
    val_traces = []
    model._val_router_telemetry_raw = []
    try:
        for grp in pass_groups(rows, batch, batch_tokens, bfd=pack_bfd):
            rcap = {} if want_router else None
            res = model.logprobs_multi(grp, none, scale, depths,
                                       include_control_t1=include_control_t1,
                                       include_anchor_t2=include_anchor_t2,
                                       router_capture=rcap)
            if want_router and rcap and rcap.get("p0_routes") and rcap.get("pass_routes"):
                p0_b, pr_b, pw_b = rcap["p0_routes"], rcap["pass_routes"], rcap.get("pass_weights") or {}
                for i_r, r_row in enumerate(grp):
                    p0_i = {L: v[i_r] for L, v in p0_b.items()}
                    pr_i = {p: {L: lv[i_r] for L, lv in pmap.items()} for p, pmap in pr_b.items()}
                    pw_i = {p: {L: lv[i_r] for L, lv in pmap.items()} for p, pmap in pw_b.items()}
                    val_traces.append((p0_i, pr_i, pw_i, supervised_router_mask(r_row)))
            for k in keys:
                for r, lp in zip(grp, res[k]):
                    lp = np.asarray(lp, np.float64)
                    ls = int(r["loss_start"])
                    if r.get("loss_mask") is not None:
                        sel = np.asarray(r["loss_mask"][ls:], bool)
                        lp = lp[sel]
                    if lp.size == 0:
                        continue
                    vals[k].append(float(-np.mean(lp)))
        model._last_val_router_telemetry = LP.summarize_router_telemetry(model._val_router_telemetry_raw)
    finally:
        model._val_router_telemetry_raw = None
    if want_router and val_traces:
        n_exp = int(model.cfg.get("n_routed_experts", model.cfg.get("num_experts", 256)))
        router_out.clear()
        router_out.update(_pool_step_router_stats(val_traces, n_exp))
    return {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}


def val_nll_split(model, rows, depths=(1,), scale=2.0, batch=2, *, batch_tokens=0, control_t1=False, pack_bfd=False):
    """Per-depth validation NLL split into overall `nll`, `think_nll`, `stop_nll` (on `</think>` targets),
    and `code_nll` (post-`</think>` assistant output), preventing 90%+ `<think>` tokens from masking code/stop gains."""
    out, none = {}, {L: {} for L in model.layers}
    keep, keep_ctl = model.passes, model.control
    if control_t1:
        model.control = True
        depths = [1]
    try:
        for t in depths:
            model.passes = int(t)
            all_vals, think_vals, stop_vals, code_vals = [], [], [], []
            code_toks, total_toks = 0, 0
            for grp in pass_groups(rows, batch, batch_tokens, bfd=pack_bfd):
                for r, lp in zip(grp, model.logprobs_batched(grp, none, scale)):
                    lp = np.asarray(lp, np.float64)
                    ls = int(r["loss_start"])
                    n = len(lp)
                    active = np.ones(n, bool) if r.get("loss_mask") is None else np.asarray(r["loss_mask"][ls:], bool)
                    if not np.any(active):
                        continue
                    spans = (
                        [(int(a), int(b)) for a, b in (r.get("think_spans") or [])]
                        if r.get("loss_mask") is not None
                        else ([] if r.get("think_end") is None else [(ls, int(r["think_end"]))])
                    )
                    is_stop = np.zeros(n, bool)
                    is_think = np.zeros(n, bool)
                    for a, e in spans:
                        ra, re = max(0, a - ls), e - ls
                        if 0 <= re < n:
                            is_stop[re] = True
                        if ra < min(n, re):
                            is_think[ra:min(n, re)] = True
                    is_think &= ~is_stop
                    m_think = active & is_think
                    m_stop = active & is_stop
                    m_code = active & (~is_think) & (~is_stop)
                    all_vals.append(float(-np.mean(lp[active])))
                    if np.any(m_think):
                        think_vals.append(float(-np.mean(lp[m_think])))
                    if np.any(m_stop):
                        stop_vals.append(float(-np.mean(lp[m_stop])))
                    if np.any(m_code):
                        code_vals.append(float(-np.mean(lp[m_code])))
                    code_toks += int(np.count_nonzero(m_code))
                    total_toks += int(np.count_nonzero(active))
            out[int(t)] = {
                "nll": float(np.mean(all_vals)) if all_vals else None,
                "think_nll": float(np.mean(think_vals)) if think_vals else None,
                "stop_nll": float(np.mean(stop_vals)) if stop_vals else None,
                "code_nll": float(np.mean(code_vals)) if code_vals else None,
                "code_token_frac": (code_toks / total_toks) if total_toks > 0 else 0.0,
            }
    finally:
        model.passes = keep
        model.control = keep_ctl
    return out


def estimate(times, steps):
    """The estimation-postmortem rule: project from the p90 of real step times, plus 15 %."""
    t = np.asarray(times, np.float64)
    p50, p90 = float(np.percentile(t, 50)), float(np.percentile(t, 90))
    return {"p50_s": p50, "p90_s": p90, "projected_h": math.ceil(steps * p90 * 1.15 / 360) / 10}
