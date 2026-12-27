"""Looped core for the boundary-20 trainer: a span of the ratio-1 consumer layers 21-39 runs T times.

Why this span loops cleanly: every layer >= 21 reads the ONE compressed KV that the frozen layers <= 20 wrote (plus its
own 128-row window and the top-512 selection of the latest index source). Re-running a core span changes no KV: a pass
only re-reads it, and an index source inside the core (24, 28, 32, 36) re-selects from the refined state.

Chain for T passes over core [c, e) inside the trained layers (prelude = layers < c, coda = layers >= e):

    h_c = prelude(load_row(entry))                     anchor = (h_c, pre_c)        pass 0: s_0 = core(anchor)
    pass p >= 1:  x_p = Entry_p(anchor_h, s_{p-1})     pre_lag = anchor's pre       s_p = core_p(x_p, pre_c)
    head(coda(s_{T-1}))

Entry_p is the looped-Qwen v2 WorkspaceEntry applied per hyper-connection stream (fp32 inside, rounded once):
    s_hat = rms_match(rms_norm(s), a);  delta = (concat[rms_norm(s), rms_norm(a)] @ A) @ B
    x = a + tanh(gs) * (s_hat - a) + gm * delta              gs, gm: [hc, D] zero-init; A [2D, r], B [r, D] small
With gs = gm = 0 the entry returns the anchor bit for bit (the forward short-circuits to it), so pass p >= 1 repeats pass
0's computation exactly and the loop at init is the model it wraps, bitwise (tests/test_loop.py). dL/dgs != 0 at step 0.

Adapter layouts (spec.lora_mode):
  tied      every visit uses the layer's own (B20) LoRA; the gradient sums over passes (B20 + loop arm)
  separate  passes >= 1 of the core use their own copy of the core LoRA
  stem      the looped-Qwen layout: prelude and pass 0 carry NO adapter and are not trained (T = 1 is the stock model
            bit for bit; the stem is detached, so the backward stops at the entries), passes >= 1 share one core LoRA,
            and the coda LoRA is active only when T > 1. The T = 1 teacher (stock logits) comes free from s_0 through
            the frozen coda (teacher_states).
Pass p >= T_trained reuses the last trained pass's entry (looped-Qwen _clamp_slot: depth extrapolation at eval).

The backward is the manual layer-major chain of block.Layer (per-visit stores keep each visit's routes and selection),
with back-propagation through passes: d s_{p-1} comes from Entry_p's VJP, d anchor sums pass 0's and every entry's
(not in stem mode, where anchor and s_0 are detached).
"""
from __future__ import annotations

import json
import math
import os
import struct
import warnings
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import block, cpu_fastpath
from . import stqtrain as T
from .block import Layer
from .hc import final_collapse
from .router_telemetry import (
    _set_jaccard_rows as _set_jaccard_rows,
)
from .router_telemetry import (
    _sorted_route_i16,
    router_pass_stats,
)
from .router_telemetry import (
    pool_router_traces as pool_router_traces,
)
from .router_telemetry import (
    router_drift_warnings as router_drift_warnings,
)
from .router_telemetry import (
    supervised_router_mask_from_objective as supervised_router_mask_from_objective,
)
from .suffix import row_head_tokens

ENTRY_EPS = 1e-6
ENTRY_NAMES = ("gs", "gm", "a", "b")
LOOP_FORMAT = "exl3-mlx-dsv41-loop-v1"
ENTRY_TOKEN_CHUNK = 512
MODES = ("tied", "separate", "stem")


# ---------------------------------------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class LoopSpec:
    core_start: int
    core_end: int  # exclusive
    passes: int = 2  # trained passes (T >= 2)
    lora_mode: str = "tied"  # tied | separate | stem
    entry_rank: int = 64
    seed: int = 4242
    lora_rank: int = 16  # stem mode: rank of the core / coda LoRA
    coda_lora_layers: int | None = None  # None = all coda layers; >= 0 = first N coda layers (rest stay frozen base)
    b_init_scale: float = 0.0  # 0 = legacy 1e-3; > 0 (e.g. 8.0 for --sushi-compat) -> b std = b_init_scale / sqrt(r)
    delta_rms_match: bool = False  # True = rms_match(delta, stop_gradient(af)) gated by tanh(gm)
    horizon_cond: bool = False  # True = horizon-conditioned entry.horizon.p{q}_r{rem}.{gs,gm} gates

    @property
    def core(self):
        return tuple(range(int(self.core_start), int(self.core_end)))

    def check(self, layers):
        layers = tuple(int(L) for L in layers)
        if self.lora_mode not in MODES:
            raise ValueError(f"lora_mode {self.lora_mode!r}: one of {MODES}")
        if int(self.passes) < 2:
            raise ValueError("a loop trains at least 2 passes")
        if int(self.entry_rank) < 1 or int(self.lora_rank) < 1:
            raise ValueError("entry_rank and lora_rank >= 1")
        if not self.core or any(L not in layers for L in self.core):
            raise ValueError(f"core {self.core_start}..{self.core_end - 1} must lie inside the trained layers {layers}")
        coda = tuple(L for L in layers if L >= self.core_end)
        if self.coda_lora_layers is not None and not (0 <= int(self.coda_lora_layers) <= len(coda)):
            raise ValueError(f"coda_lora_layers {self.coda_lora_layers} outside 0..{len(coda)}")
        if float(self.b_init_scale) < 0.0:
            raise ValueError(f"b_init_scale {self.b_init_scale} must be >= 0")
        return self

    def split(self, layers):
        layers = tuple(int(L) for L in layers)
        return (tuple(L for L in layers if L < self.core_start), self.core,
                tuple(L for L in layers if L >= self.core_end))

    def coda_adapted(self, coda):
        coda = tuple(int(L) for L in coda)
        return coda if self.coda_lora_layers is None else coda[:int(self.coda_lora_layers)]

    def to_json(self):
        d = asdict(self)
        if d.get("coda_lora_layers") is None:
            d.pop("coda_lora_layers", None)
        if not d.get("b_init_scale"):
            d.pop("b_init_scale", None)
        if not d.get("delta_rms_match"):
            d.pop("delta_rms_match", None)
        if not d.get("horizon_cond"):
            d.pop("horizon_cond", None)
        return d

    @classmethod
    def from_json(cls, d):
        keys = ("core_start", "core_end", "passes", "lora_mode", "entry_rank", "seed", "lora_rank",
                "coda_lora_layers", "b_init_scale", "delta_rms_match", "horizon_cond")
        return cls(**{k: d[k] for k in keys if k in d})


# ---------------------------------------------------------------------------------------------------------------- entry
def _rms(x):
    return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + ENTRY_EPS)


def rms_match(src, ref):
    """src with its RMS over the last axis matched to ref's per row (fp32 in, as the caller casts)."""
    return src * (_rms(ref) / _rms(src))


def entry_apply(anchor, s, gs, gm, a, b, *, force_carry=False, delta_rms_match=False,
                carry_mask=None, elide_mask=None):
    """Workspace entry per stream: anchor, s [S, hc, D] (bf16) -> [S, hc, D] in anchor's dtype (fp32 inside).
    force_carry=True (Anchor-Carry Dropout): overrides gs_eff = 1.0 (x = s_hat + gm_term) while keeping na in [ns, na].
    carry_mask: optional [S] float32 in [0, 1] for partial-span forced state carry (gs remains differentiable elsewhere).
    elide_mask: optional [S] float32 in [0, 1] for CoT <think> span elision (forces gs_eff = 1.0 and zeros na on span).
    delta_rms_match=True: scales delta to ref_af = stop_gradient(af) RMS and bounds gm via tanh(gm)."""
    af, sf = anchor.astype(mx.float32), s.astype(mx.float32)
    ref_af = mx.stop_gradient(af) if delta_rms_match else af
    ns, na = sf / _rms(sf), af / _rms(af)
    if elide_mask is not None:
        em = elide_mask.astype(mx.float32).reshape(-1, 1, 1)
        na = (1.0 - em) * na
    s_hat = ns * (_rms(ref_af) / _rms(ns))
    delta = (mx.concatenate([ns, na], axis=-1) @ a) @ b
    gs_eff = mx.ones_like(mx.tanh(gs)) if force_carry else mx.tanh(gs)
    if carry_mask is not None:
        cm = carry_mask.astype(mx.float32).reshape(-1, 1, 1)
        gs_eff = cm + (1.0 - cm) * gs_eff
    if elide_mask is not None:
        gs_eff = em + (1.0 - em) * gs_eff
    gm_term = mx.tanh(gm) * rms_match(delta, ref_af) if delta_rms_match else gm * delta
    out = af + gs_eff * (s_hat - af) + gm_term
    return out.astype(anchor.dtype)


def loop_cd(final, ref, omega):
    """LoopCD-Hidden (looped-Qwen _apply_loop_cd, arXiv:2610.02185): the last pass's output pushed omega
    further from a reference pass's, final + omega * (final - ref) in fp32, its RMS matched to final's per (token,
    stream) over the hidden axis, rounded once to final's dtype. sushi's --loopcd-omega (dsv41_model.loopCd) op for op."""
    mf, rf = final.astype(mx.float32), ref.astype(mx.float32)
    return rms_match(mf + float(omega) * (mf - rf), mf).astype(final.dtype)


def loop_cd_vjp(final, ref, omega, d_out, *, chunk=ENTRY_TOKEN_CHUNK):
    """Exact token-chunked (d final, d ref) VJP of loop_cd(final, ref, omega) given upstream cotangent d_out."""
    w = float(omega)
    if w == 0.0:
        return d_out, mx.zeros_like(ref)
    df_parts, dr_parts = [], []
    for c0 in range(0, final.shape[0], chunk):
        prim = [final[c0:c0 + chunk], ref[c0:c0 + chunk]]
        _, g = mx.vjp(lambda f_, r_, w=w: loop_cd(f_, r_, w), prim, [d_out[c0:c0 + chunk]])
        mx.eval(*g)
        df_parts.append(g[0])
        dr_parts.append(g[1])
    return mx.concatenate(df_parts, axis=0), mx.concatenate(dr_parts, axis=0)


def _f32_to_bf16_words(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 words."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def save_halt_head_safetensors(
    out_path: Path,
    stream_w: np.ndarray,
    w_halt: np.ndarray,
    b_halt: np.ndarray,
    *,
    dtype: str = "BF16",
    metadata: dict[str, str] | None = None,
) -> dict:
    """Write L35 Per-Token Adaptive Halting Head `halt_head.safetensors` in BF16 (~10.5 KB, 5,125 params) or F32."""
    out_p = Path(out_path)
    sw = np.asarray(stream_w, dtype=np.float32).reshape(4)
    wh = np.asarray(w_halt, dtype=np.float32).reshape(-1)
    bh = np.asarray(b_halt, dtype=np.float32).reshape(1)
    if not (np.all(np.isfinite(sw)) and np.all(np.isfinite(wh)) and np.all(np.isfinite(bh))):
        raise ValueError("Non-finite weights in halt_head")
    tensors = [("b_halt", bh), ("stream_w", sw), ("w_halt", wh)]
    hdr: dict = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}} if metadata else {}
    body = bytearray()
    for name, arr in tensors:
        lo = len(body)
        if dtype == "BF16":
            body.extend(_f32_to_bf16_words(arr).tobytes())
            dt_tag = "BF16"
        elif dtype == "F32":
            body.extend(arr.astype("<f4").tobytes())
            dt_tag = "F32"
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")
        hi = len(body)
        hdr[name] = {"dtype": dt_tag, "shape": list(arr.shape), "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(body)
    return {
        "path": str(out_p),
        "bytes": out_p.stat().st_size,
        "dtype": dtype,
        "params": int(sw.size + wh.size + bh.size),
    }


def loop_cd_pass(omega, ref, passes):
    """The pass (from 0) whose output LoopCD extrapolates from: 0 (ref "first") or passes - 2 ("prev"); None when it is
    off (omega 0 or one pass)."""
    if ref not in ("first", "prev"):
        raise ValueError(f"loop_cd_ref {ref!r}: first | prev")
    if float(omega) == 0.0 or int(passes) < 2:
        return None
    return 0 if ref == "first" else int(passes) - 2


def entry_is_zero(e):
    return not (bool(mx.any(e["gs"] != 0).item()) or bool(mx.any(e["gm"] != 0).item()))


def entry_forward(anchor, s, e, *, zero=None, chunk=ENTRY_TOKEN_CHUNK, force_carry=False, delta_rms_match=False,
                  carry_mask=None, elide_mask=None):
    """Token-chunked entry (every op is per token). zero=True returns the anchor itself unless force_carry or masks set."""
    has_mask = (carry_mask is not None) or (elide_mask is not None)
    if not force_carry and not has_mask and (zero if zero is not None else entry_is_zero(e)):
        return anchor
    cm_mx = None if carry_mask is None else mx.array(np.asarray(carry_mask, np.float32))
    em_mx = None if elide_mask is None else mx.array(np.asarray(elide_mask, np.float32))
    parts = [entry_apply(anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], e["gm"], e["a"], e["b"],
                         force_carry=force_carry, delta_rms_match=delta_rms_match,
                         carry_mask=None if cm_mx is None else cm_mx[c0:c0 + chunk],
                         elide_mask=None if em_mx is None else em_mx[c0:c0 + chunk])
             for c0 in range(0, anchor.shape[0], chunk)]
    out = mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out


def entry_vjp(anchor, s, e, d_out, *, chunk=ENTRY_TOKEN_CHUNK, force_carry=False, delta_rms_match=False,
              carry_mask=None, elide_mask=None):
    """(d anchor, d s, {name: d param fp32}) of entry_apply given d_out (anchor's dtype), token-chunked; the parameter
    grads are summed over chunks in fp32."""
    cm_mx = None if carry_mask is None else mx.array(np.asarray(carry_mask, np.float32))
    em_mx = None if elide_mask is None else mx.array(np.asarray(elide_mask, np.float32))
    da_parts, ds_parts, acc = [], [], None
    for c0 in range(0, anchor.shape[0], chunk):
        prim = [anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], e["gm"], e["a"], e["b"]]
        cm_c = None if cm_mx is None else cm_mx[c0:c0 + chunk]
        em_c = None if em_mx is None else em_mx[c0:c0 + chunk]
        _, g = mx.vjp(lambda a_, s_, gs, gm, A, B, cm_c=cm_c, em_c=em_c:
                      entry_apply(a_, s_, gs, gm, A, B, force_carry=force_carry,
                                  delta_rms_match=delta_rms_match, carry_mask=cm_c, elide_mask=em_c),
                      prim, [d_out[c0:c0 + chunk]])
        mx.eval(*g)
        da_parts.append(g[0])
        ds_parts.append(g[1])
        pg = [x.astype(mx.float32) for x in g[2:]]
        acc = pg if acc is None else [x + y for x, y in zip(acc, pg)]
    mx.eval(*acc)
    return mx.concatenate(da_parts, axis=0), mx.concatenate(ds_parts, axis=0), dict(zip(ENTRY_NAMES, acc))


# ---------------------------------------------------------------------------------------------------------------- params
def init_lora_any(weights, layers, sites, rank, seed):
    """stqtrain.init_lora's contract (A ~ U(+-1/sqrt(in)), B = 0, numpy PCG64(seed) in (layer, site, group) order) with
    the wo_a group count read from the weights (stqtrain assumes the release's 8)."""
    g = np.random.default_rng(int(seed))
    out = {}
    for L in layers:
        W, d = weights[L], {}
        for s in block.SITES:
            if s not in sites:
                continue
            if s == "wo_a":
                din, dout = W.wo_a[0].m.shape
                a = np.stack([g.uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
                              for _ in range(len(W.wo_a))])
                d[s] = (mx.array(a), mx.zeros((len(W.wo_a), rank, dout), dtype=mx.float32))
            else:
                din, dout = getattr(W, s).m.shape
                a = g.uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
                d[s] = (mx.array(a), mx.zeros((rank, dout), dtype=mx.float32))
        out[L] = d
    return out


def _entry_b_std(spec):
    r = int(spec.entry_rank)
    scale = float(spec.b_init_scale)
    if spec.delta_rms_match:
        return (scale if scale > 0.0 else 1.0) / math.sqrt(r)
    if scale > 0.0:
        return scale / math.sqrt(r)
    return 1e-3


def init_loop(spec, lora, hidden, hc_mult=4, *, weights=None, coda=(), sites=block.SITES):
    """Fresh loop parameters from numpy PCG64(spec.seed) (B20's own init draw is untouched): per extra pass q, gs = gm =
    0 [hc, D], A ~ N(0, 1/(2D)) [2D, r], B ~ N(0, _entry_b_std(spec)^2) [r, D].
    separate: each pass q starts as an exact copy of the core layers' LoRA (pass q repeats pass 0 until the gates open).
    stem: a core LoRA (shared by passes >= 1) and a coda LoRA over spec.coda_adapted(coda), B = 0."""
    g = np.random.default_rng(int(spec.seed))
    r = int(spec.entry_rank)
    b_std = _entry_b_std(spec)
    entry = {}
    for q in range(1, int(spec.passes)):
        a = (g.standard_normal((2 * hidden, r)) / math.sqrt(2 * hidden)).astype(np.float32)
        b = (g.standard_normal((r, hidden)) * b_std).astype(np.float32)
        entry[q] = {"gs": mx.zeros((hc_mult, hidden), dtype=mx.float32),
                    "gm": mx.zeros((hc_mult, hidden), dtype=mx.float32), "a": mx.array(a), "b": mx.array(b)}
    loop = {"entry": entry}
    if spec.lora_mode == "separate":
        loop["lora"] = {q: {L: {s: tuple(mx.array(np.array(x)) for x in ab) for s, ab in lora[L].items()}
                            for L in spec.core} for q in range(1, int(spec.passes))}
    if spec.lora_mode == "stem":
        if weights is None:
            raise ValueError("stem mode needs the layer weights to size its LoRA")
        loop["core_lora"] = init_lora_any(weights, spec.core, sites, int(spec.lora_rank), int(spec.seed) + 1)
        loop["coda_lora"] = init_lora_any(weights, spec.coda_adapted(coda), sites, int(spec.lora_rank),
                                          int(spec.seed) + 2)
    return loop


def loop_to_tensors(loop):
    """{flat key: fp32 numpy}: loop.entry.p<q>.<gs|gm|a|b>, optional loop.entry.horizon.p<q>_r<rem>.<gs|gm>,
    (separate) loop.p<q>.<adapter key>, (stem) loop.core.<adapter key> / loop.coda.<adapter key>."""
    out = {}
    for q, e in loop["entry"].items():
        for k in ENTRY_NAMES:
            out[f"loop.entry.p{int(q)}.{k}"] = np.array(e[k], np.float32)
    for key, h in (loop.get("entry_horizon") or {}).items():
        tag = f"p{int(key[0])}_r{int(key[1])}" if isinstance(key, tuple) else str(key)
        for k in ("gs", "gm"):
            out[f"loop.entry.horizon.{tag}.{k}"] = np.array(h[k], np.float32)
    for q, d in (loop.get("lora") or {}).items():
        for k, v in T.lora_to_tensors(d).items():
            out[f"loop.p{int(q)}.{k}"] = v
    for part in ("core", "coda"):
        for k, v in T.lora_to_tensors(loop.get(f"{part}_lora") or {}).items():
            out[f"loop.{part}.{k}"] = v
    return out


def lora_from_flat(tensors, layers):
    """{adapter key: array} -> {L: {site: (a, b)}} for the attention + shared-expert sites present among the keys
    (wo_a groups counted from the keys, not assumed); the inverse of stqtrain.lora_to_tensors on those sites."""
    out = {}
    for L in layers:
        d = {}
        for s in block.SITES:
            if s == "wo_a":
                pre = f"blocks.{L}.attn.linears.wo_a.g"
                gs = sorted({int(k[len(pre):].split(".")[0]) for k in tensors if k.startswith(pre)})
                if gs:
                    d[s] = (mx.array(np.stack([tensors[T.adapter_key(L, s, "a", g)] for g in gs])),
                            mx.array(np.stack([tensors[T.adapter_key(L, s, "b", g)] for g in gs])))
            elif T.adapter_key(L, s, "a") in tensors:
                d[s] = (mx.array(tensors[T.adapter_key(L, s, "a")]), mx.array(tensors[T.adapter_key(L, s, "b")]))
        out[L] = d
    return out


def _layers_of(keys):
    return sorted({int(k.split(".")[1]) for k in keys if k.startswith("blocks.")})


def tensors_to_loop(tensors, spec, sites=None):
    """Inverse of loop_to_tensors for `spec`; refuses a missing or extra tensor."""
    entry = {}
    for q in range(1, int(spec.passes)):
        entry[q] = {k: mx.array(tensors[f"loop.entry.p{q}.{k}"]) for k in ENTRY_NAMES}
    loop = {"entry": entry}
    h_pre = "loop.entry.horizon."
    h_keys = [k for k in tensors if k.startswith(h_pre)]
    if h_keys or getattr(spec, "horizon_cond", False):
        if not h_keys:
            raise ValueError(f"spec.horizon_cond=True without {h_pre}* tensors")
        hc, hidden = entry[1]["gs"].shape
        horizon = {}
        for k in sorted(h_keys):
            rest = k[len(h_pre):].split(".")
            if len(rest) != 2 or rest[1] not in ("gs", "gm") or not rest[0].startswith("p") or "_r" not in rest[0]:
                raise ValueError(f"invalid horizon tensor key {k!r}")
            qs, rs = rest[0][1:].split("_r", 1)
            if not (qs.isdigit() and rs.isdigit() and 1 <= int(qs) < int(spec.passes)):
                raise ValueError(f"invalid horizon pass/remaining key {k!r}")
            arr = tensors[k]
            if tuple(arr.shape) not in ((hc, 1), (hc, hidden)):
                raise ValueError(f"invalid horizon tensor shape {arr.shape} for {k!r}")
            pair = (int(qs), int(rs))
            horizon.setdefault(pair, {})[rest[1]] = mx.array(arr)
        if any(set(v) != {"gs", "gm"} for v in horizon.values()):
            raise ValueError("incomplete horizon (gs, gm) pair in loop tensors")
        loop["entry_horizon"] = horizon
    if spec.lora_mode == "separate":
        loop["lora"] = {}
        for q in range(1, int(spec.passes)):
            pre = f"loop.p{q}."
            sub = {k[len(pre):]: v for k, v in tensors.items() if k.startswith(pre)}
            loop["lora"][q] = lora_from_flat(sub, spec.core)
    if spec.lora_mode == "stem":
        for part in ("core", "coda"):
            pre = f"loop.{part}."
            sub = {k[len(pre):]: v for k, v in tensors.items() if k.startswith(pre)}
            loop[f"{part}_lora"] = lora_from_flat(sub, spec.core if part == "core" else _layers_of(sub))
    if set(loop_to_tensors(loop)) != set(tensors):
        raise ValueError(f"loop tensors do not match spec {spec}: extra/missing "
                         f"{sorted(set(tensors) ^ set(loop_to_tensors(loop)))[:6]}")
    return loop


def is_loop_key(k):
    return k.startswith("loop.")


def is_gate_key(k):
    """The 1-D-like gate parameters (no weight decay, gate lr): the entries' gs / gm."""
    return k.startswith("loop.entry.") and k.rsplit(".", 1)[-1] in ("gs", "gm")


def entry_stats(loop):
    out = {}
    for q, e in loop["entry"].items():
        gs, gm = np.array(e["gs"], np.float32), np.array(e["gm"], np.float32)
        th = np.tanh(gs)
        ath = np.abs(th)
        out[f"p{q}"] = {
            "gs_absmax": float(np.abs(gs).max()),
            "gs_mean_abs": float(np.abs(gs).mean()),
            "gs_tanh_mean_abs": float(ath.mean()),
            "gs_tanh_p95": float(np.percentile(ath, 95)),
            "gs_tanh_max": float(ath.max()),
            "gs_tanh_signed_mean": float(th.mean()),
            "gm_absmax": float(np.abs(gm).max()),
            "gm_mean_abs": float(np.abs(gm).mean()),
            "b_norm": float(np.linalg.norm(np.array(e["b"], np.float32))),
        }
    return out


def save_loop(directory, spec, loop, *, training=None):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=False)
    tensors = loop_to_tensors(loop)
    for k, t in tensors.items():
        if not np.isfinite(t).all():
            raise ValueError(f"{k}: loop tensors must be finite")
    sha = T.save_tensors(tensors, d / "loop.safetensors")
    entry_desc = (
        "per hc stream: x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + tanh(gm) * rms_match(concat[rms_norm(s), "
        "rms_norm(a)] @ A @ B, stop_grad(a)); pre_lag of every pass = the anchor's"
        if spec.delta_rms_match else
        "per hc stream: x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), "
        "rms_norm(a)] @ A @ B); pre_lag of every pass = the anchor's"
    )
    cfg = {"format": LOOP_FORMAT, "loop_sha256": sha, "spec": spec.to_json(), "training": training or {},
           "entry": entry_desc, "pass_lora": spec.lora_mode}
    (d / "loop_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def load_loop(directory, sites=None):
    d = Path(directory)
    cfg = json.loads((d / "loop_config.json").read_text())
    if cfg.get("format") != LOOP_FORMAT:
        raise ValueError(f"{d}: format {cfg.get('format')} != {LOOP_FORMAT}")
    if T.file_sha256(d / "loop.safetensors") != cfg["loop_sha256"]:
        raise ValueError(f"{d}: loop.safetensors sha256 mismatch")
    spec = LoopSpec.from_json(cfg["spec"])
    return spec, tensors_to_loop(T.load_tensors(d / "loop.safetensors"), spec, sites)


def zero_loop(loop):
    """The same structure with the entry gates at zero (references / ablations)."""
    out = dict(loop)
    out["entry"] = {q: dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32),
                            gm=mx.zeros(e["gm"].shape, dtype=mx.float32)) for q, e in loop["entry"].items()}
    return out


def anchor_only_loop(loop, *, delta_rms_match=False):
    """The entries with the looped state cut out: gs = 0 and the state half of the mixer (a[:D], the rows that read the
    normalized s) = 0, keeping gm, the anchor half a[D:] and b (or zeroing gm too when delta_rms_match=True, because
    rms_match() is scale-invariant above ~3*sqrt(eps) and would otherwise re-inflate the anchor-only delta to full
    |tanh(gm)| * RMS(anchor)). Pass p >= 1 then recomputes the core from anchor + gm * (na @ a[D:]) @ b (or bare anchor
    under delta_rms_match=True), an input adapter that sees no earlier pass."""
    if delta_rms_match:
        return zero_loop(loop)
    out = dict(loop)
    ent = {}
    for q, e in loop["entry"].items():
        a = e["a"]
        d = a.shape[0] // 2
        ent[q] = dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32),
                      a=mx.concatenate([mx.zeros((d, a.shape[1]), dtype=a.dtype), a[d:]], axis=0))
    out["entry"] = ent
    return out


# ---------------------------------------------------------------------------------------------------------------- optimizer
def cosine_lr(step, steps, warmup_frac=0.05, min_ratio=0.1):
    """looped-Qwen train_loop.lr_at: linear warmup over warmup_frac of the steps, then cosine to min_ratio."""
    w = max(1, int(steps * warmup_frac))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def clip_and_adam_groups(params, grads_sum, n_div, opt, *, lr_of, group_of=None, wd_of=None, frozen_of=None,
                         step_of=None, clip=1.0, b1=0.9, b2=0.999, eps=1e-8):
    """T.clip_and_adam with a per-key learning rate (lr_of(key)), optional per-group clipping (group_of(key) ->
    hashable; None = one global norm), optional decoupled weight decay (wd_of(key), AdamW), and optional frozen_of(key)
    (keys returning True are skipped completely: excluded from norm clipping, m/v untouched, params bit-identical)."""
    keys = sorted(params)
    is_froz = (lambda _k: False) if frozen_of is None else frozen_of
    active_keys = [k for k in keys if not is_froz(k)]
    g = {k: (grads_sum[k] / np.float32(n_div)).astype(np.float32) for k in keys}
    if not all(np.isfinite(g[k]).all() for k in active_keys):
        raise FloatingPointError("non-finite gradient; optimizer not updated")
    raw = dict(g)
    total = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in active_keys))
    if not math.isfinite(total):
        raise FloatingPointError("non-finite gradient norm; optimizer not updated")
    grp = (lambda k: None) if group_of is None else group_of
    scales, group_norms, active_groups = {}, {}, set()
    for gk in sorted({grp(k) for k in keys}, key=str):
        ks = [k for k in active_keys if grp(k) == gk]
        if ks:
            active_groups.add(gk)
        norm = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in ks)) if ks else 0.0
        group_norms[str(gk)] = norm
        scales[gk] = min(clip / (norm + 1e-6), 1.0) if ks else 1.0
        if scales[gk] < 1.0:
            for k in ks:
                g[k] = (g[k] * np.float32(scales[gk])).astype(np.float32)
    scale = scales.get(False, scales.get("lora", scales.get(None, 1.0)))
    loop_scales = [v for gk, v in scales.items() if gk in active_groups and gk not in (False, None, "lora")]
    clip_scale_loop = scales.get(True) if True in active_groups else (min(loop_scales) if loop_scales else None)
    t = opt["t"] + 1
    new = {}
    new_m = dict(opt["m"])
    new_v = dict(opt["v"])
    for k in keys:
        if is_froz(k):
            new[k] = params[k].copy()
            continue
        tk = int(step_of(k, t)) if step_of is not None else t
        c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(b2) ** np.float32(tk))
        c1 = np.float32(lr_of(k)) / (np.float32(1) - np.float32(b1) ** np.float32(tk))
        m = opt["m"][k] * np.float32(b1) + np.float32(1 - b1) * g[k]
        v = opt["v"][k] * np.float32(b2) + np.float32(1 - b2) * (g[k] * g[k])
        new_m[k], new_v[k] = m.astype(np.float32), v.astype(np.float32)
        new[k] = (params[k] - (c1 * m) / (np.sqrt(v) * c2 + np.float32(eps))).astype(np.float32)
        wd = 0.0 if wd_of is None else float(wd_of(k))
        if wd > 0:
            new[k] = (new[k] - np.float32(lr_of(k) * wd) * params[k]).astype(np.float32)
        if not np.isfinite(new[k]).all():
            raise FloatingPointError(f"non-finite updated parameter {k}")
    opt["m"], opt["v"], opt["t"] = new_m, new_v, t
    sq = {is_l: math.sqrt(sum(float(np.sum(raw[k] * raw[k], dtype=np.float32)) for k in active_keys
                              if is_loop_key(k) == is_l))
          for is_l in (False, True)}
    return new, opt, {"grad_norm": total, "clip_scale": scale, "clip_scale_loop": clip_scale_loop,
                      "grad_norm_lora": sq[False], "grad_norm_loop": sq[True],
                      "group_grad_norms": group_norms,
                      "group_clip_scales": {str(k): v for k, v in scales.items()}}


# ---------------------------------------------------------------------------------------------------------------- head
def _logits(x, head):
    return (x.astype(mx.bfloat16) @ head.T).astype(mx.float32)  # suffix._chunk_logits arithmetic


def _head_chunk_default(chunk: int | None) -> int:
    if chunk is None:
        raw = os.environ.get("EXL3_HEAD_CHUNK")
        val = int(raw) if (raw is not None and raw.strip()) else 32
    else:
        val = int(chunk)
    if val < 1:
        raise ValueError(f"EXL3_HEAD_CHUNK must be >= 1, got {val}")
    return val


def teacher_topk(model, h, pre, positions, k=128, extra_ids=(), chunk=None):
    """Teacher top-k token ids / log-probs at the hidden positions `positions` (numpy int), plus the log-probs of
    `extra_ids` (e.g. </think>) there: the frozen-reference half of the looped-Qwen sparse KL anchor."""
    chunk = _head_chunk_default(chunk)
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[mx.array(np.asarray(positions, np.int32))]
    idx, lp, ex = [], [], []
    for c0 in range(0, rows.shape[0], chunk):
        lg = _logits(rows[c0:c0 + chunk], model.head)
        lse = mx.logsumexp(lg, axis=-1, keepdims=True)
        top = mx.argpartition(-lg, kth=k - 1, axis=-1)[:, :k].astype(mx.int32)
        idx.append(top)
        lp.append(mx.take_along_axis(lg, top, axis=-1) - lse)
        if extra_ids:
            ex.append(lg[:, mx.array(list(extra_ids))] - lse)
        mx.eval(idx[-1], lp[-1], *ex[-1:])
    cat = lambda xs: mx.concatenate(xs, axis=0) if xs else None  # noqa: E731
    return cat(idx), cat(lp), cat(ex)


def token_nll(model, h, pre, ids, loss_start, chunk=None, active_mask=None):
    """Detached per-token NLL (numpy float32 [n]) over ids[loss_start:] for Dual Progressive Margin references.
    When `active_mask` (bool/float [n]) is supplied, chunks with zero active positions skip head projection."""
    chunk = _head_chunk_default(chunk)
    ids = [int(t) for t in ids]
    s = len(ids) - 1
    ls = int(loss_start)
    n = s - ls + 1
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1:s]
    tgt = np.asarray(ids[ls:], np.int32)
    am = np.asarray(active_mask, bool) if active_mask is not None else None
    out = np.zeros(n, np.float32)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        if am is not None and not np.any(am[c0:c1]):
            continue
        lg = _logits(rows[c0:c1], model.head)
        lse = mx.logsumexp(lg, axis=-1)
        lp = mx.take_along_axis(lg, mx.array(tgt[c0:c1])[:, None], axis=-1)[:, 0] - lse
        mx.eval(lp)
        out[c0:c1] = np.array(-lp, np.float32)
    return out


def head_ce_kl(model, h, pre, ids, loss_start, *, ce_w, kl=None, stop=None, prog=None, chunk=None):
    """Loss and (d h, d pre) of one row's head: sum_t ce_w[t] * NLL_t over the supervised span (ids[loss_start:]) +
    kl['w'] * mean over kl['rel'] positions of the looped-Qwen sparse KL(teacher top-k || student) (with the tail mass)
    + stop['w'] * mean over stop['mask'] positions of relu(logp(stop_id) - teacher logp(stop_id))^2 (the v3 one-sided
    </think> guard). Positions are supervised-span relative. Gradients by autodiff per row chunk (the head and the KL
    are cheap next to the layers), then the VJP of the final collapse."""
    chunk = _head_chunk_default(chunk)
    ids = [int(t) for t in ids]
    s = len(ids) - 1
    ls = int(loss_start)
    n = s - ls + 1
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1:s]
    tgt = np.asarray(ids[ls:], np.int32)
    ce_w = np.asarray(ce_w, np.float32)
    kl_rel = np.asarray(kl["rel"], np.int64) if kl else np.zeros(0, np.int64)
    kl_pos = {int(p): j for j, p in enumerate(kl_rel)}
    st_mask = np.asarray(stop["mask"], bool) if stop else np.zeros(n, bool)
    n_kl, n_st = max(1, len(kl_rel)), max(1, int(st_mask.sum()))
    prog_w = float(prog["w"]) if prog and float(prog.get("w", 0.0)) > 0 else 0.0
    ref_nll = np.asarray(prog["ref_nll"], np.float32) if (prog_w > 0 and prog.get("ref_nll") is not None) else None
    prev_nll = np.asarray(prog["prev_nll"], np.float32) if (prog_w > 0 and prog.get("prev_nll") is not None) else None
    m_d1 = float(prog.get("m_d1", 0.05)) if prog_w > 0 else 0.0
    m_prev = float(prog.get("m_prev", 0.025)) if prog_w > 0 else 0.0
    min_ref1 = max(0.10, m_d1 + 0.05)
    min_ref2 = max(0.08, m_prev + 0.04)
    parts, tot = [], {"ce": 0.0, "kl": 0.0, "stop": 0.0, "prog": 0.0, "nll": np.zeros(n, np.float32)}
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = rows[c0:c1]
        t_c = mx.array(tgt[c0:c1])
        w_c = mx.array(ce_w[c0:c1])
        jj = [kl_pos[p] for p in range(c0, c1) if p in kl_pos]
        rr = mx.array([p - c0 for p in range(c0, c1) if p in kl_pos], dtype=mx.int32) if jj else None
        sm = mx.array(st_mask[c0:c1].astype(np.float32)) if stop is not None else None
        ref_c = mx.array(ref_nll[c0:c1]) if ref_nll is not None else None
        prev_c = mx.array(prev_nll[c0:c1]) if prev_nll is not None else None

        def f(xx, rr=rr, jj=jj, t_c=t_c, w_c=w_c, sm=sm, ref_c=ref_c, prev_c=prev_c, c0=c0, c1=c1):
            lg = _logits(xx, model.head)
            lse = mx.logsumexp(lg, axis=-1)
            lp_t = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse
            ce = -mx.sum(lp_t * w_c)
            klv = mx.array(0.0)
            if rr is not None:
                idx = kl["idx"][mx.array(jj)]
                rlp = kl["lp"][mx.array(jj)]
                s_top = mx.take_along_axis(lg[rr], idx, axis=-1) - lse[rr][:, None]
                p_top = mx.exp(rlp)
                kl_top = mx.sum(p_top * (rlp - s_top), axis=-1)
                p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
                q_tail = mx.maximum(1.0 - mx.minimum(mx.sum(mx.exp(s_top), axis=-1), 1.0 - 1e-7), 1e-7)
                klv = mx.sum(mx.maximum(kl_top + p_tail * (mx.log(p_tail) - mx.log(q_tail)), 0.0))
            stv = mx.array(0.0)
            if sm is not None and "ids" in stop:
                lp_s = lg[:, mx.array([int(t) for t in stop["ids"]])] - lse[:, None]
                gap = mx.maximum(lp_s - stop["ref"][c0:c1], 0.0)
                stv = mx.sum(gap * gap * sm[:, None])
            elif sm is not None:
                lp_s = lg[:, stop["id"]] - lse
                gap = mx.maximum(lp_s - stop["ref"][c0:c1], 0.0)
                stv = mx.sum(gap * gap * sm)
            prgv = mx.array(0.0)
            if ref_c is not None:
                h1 = mx.where(ref_c > min_ref1, mx.maximum(-lp_t - ref_c + m_d1, 0.0), 0.0)
                prgv = mx.sum(w_c * h1)
            if prev_c is not None:
                h2 = mx.where(prev_c > min_ref2, mx.maximum(-lp_t - prev_c + m_prev, 0.0), 0.0)
                prgv = prgv + mx.sum(w_c * h2)
            loss = (ce + (kl["w"] / n_kl if kl else 0.0) * klv
                    + (stop["w"] / n_st if stop else 0.0) * stv + prog_w * prgv)
            return loss, ce, klv, stv, prgv, -lp_t

        outs, (dx,) = mx.vjp(
            lambda xx: list(f(xx)), [x],
            [mx.array(1.0), mx.array(0.0), mx.array(0.0), mx.array(0.0), mx.array(0.0), mx.zeros((c1 - c0,))],
        )
        loss, ce, klv, stv, prgv, nll = outs
        mx.eval(dx, loss, ce, klv, stv, prgv, nll)
        parts.append(dx)
        tot["ce"] += float(ce.item())
        tot["kl"] += float(klv.item())
        tot["stop"] += float(stv.item())
        tot["prog"] += float(prgv.item())
        tot["nll"][c0:c1] = np.array(nll, np.float32)
    drows = mx.concatenate(parts, axis=0).astype(hidden.dtype)
    dhidden = mx.concatenate([mx.zeros((ls - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: final_collapse(a, b, model.norm, model.cfg["rms_norm_eps"]), [h, pre],
                           [dhidden])
    mx.eval(dh, dpre)
    info = {"ce_sum": tot["ce"], "kl_mean": tot["kl"] / n_kl if kl else 0.0,
            "stop_mean": tot["stop"] / n_st if stop else 0.0, "prog_sum": tot["prog"], "nll": tot["nll"], "n": n}
    return dh, dpre, info


def _sparse_kl_vec(lg, lse, idx, rlp):
    """Per-position (K+1)-bucket sparse KL(p_teacher || q_student) with non-negative sum clamp."""
    s_top = mx.take_along_axis(lg, idx, axis=-1) - lse[:, None]
    p_top = mx.exp(rlp)
    kl_top = mx.sum(p_top * (rlp - s_top), axis=-1)
    p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
    q_tail = mx.maximum(1.0 - mx.minimum(mx.sum(mx.exp(s_top), axis=-1), 1.0 - 1e-7), 1e-7)
    return mx.maximum(kl_top + p_tail * (mx.log(p_tail) - mx.log(q_tail)), 0.0)


def token_kl_to_teacher(model, h, pre, positions, idx, lp, *, chunk=None, active_mask=None):
    """Detached per-position sparse (K+1)-bucket KL(p_priv || q_student) (numpy float32 [n]) at `positions`
    for OPSD + Dual Progressive Margin reference terms (`d=1` and `T-1`)."""
    chunk = _head_chunk_default(chunk)
    pos = np.asarray(positions, np.int32)
    if pos.ndim != 1:
        raise ValueError(f"positions must be 1-D, got shape {pos.shape}")
    n = int(pos.shape[0])
    if idx.ndim != 2 or lp.ndim != 2 or tuple(idx.shape) != tuple(lp.shape) or idx.shape[0] != n:
        raise ValueError(f"idx {tuple(idx.shape)} and lp {tuple(lp.shape)} must be 2-D with leading dim {n}")
    am = np.asarray(active_mask, bool) if active_mask is not None else None
    if am is not None and am.shape != (n,):
        raise ValueError(f"active_mask shape {am.shape} != ({n},)")
    out = np.zeros(n, np.float32)
    if n == 0:
        return out
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    if np.any(pos < 0) or np.any(pos >= hidden.shape[0]):
        raise IndexError(f"positions out of bounds for sequence length {hidden.shape[0]}")
    rows = hidden[mx.array(pos)]
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        if am is not None and not np.any(am[c0:c1]):
            continue
        lg = _logits(rows[c0:c1], model.head)
        lse = mx.logsumexp(lg, axis=-1)
        kl_c = _sparse_kl_vec(lg, lse, idx[c0:c1], lp[c0:c1])
        mx.eval(kl_c)
        out[c0:c1] = np.array(kl_c, np.float32)
    return out


def head_opsd_kl(model, h, pre, positions, idx, lp, *, weights=None, prog=None, chunk=None):
    """Chunked-head On-Policy Self-Distillation (OPSD) + Dual Progressive Margin objective:
        L = sum_t w_t * ( D_T(t)
                        + w_d1   * 1[D_ref(t) > min_ref1] * max(0, D_T(t) - sg(D_ref(t))  + m_d1)
                        + w_prev * 1[D_prv(t) > min_ref2] * max(0, D_T(t) - sg(D_prv(t)) + m_prev) )
    where D_T(t) = KL(p_priv(. | x, y*, y_<t) || q_T(. | x, y_<t)) is computed via sparse top-K + tail mass
    on student-sampled rollout `positions`. Returns (dh, dpre, info) with zero full-vocab materialization."""
    chunk = _head_chunk_default(chunk)
    pos = np.asarray(positions, np.int32)
    if pos.ndim != 1:
        raise ValueError(f"positions must be 1-D, got shape {pos.shape}")
    n = int(pos.shape[0])
    if idx.ndim != 2 or lp.ndim != 2 or tuple(idx.shape) != tuple(lp.shape) or idx.shape[0] != n:
        raise ValueError(f"idx {tuple(idx.shape)} and lp {tuple(lp.shape)} must be 2-D with leading dim {n}")
    if n == 0:
        return mx.zeros_like(h), mx.zeros_like(pre), {"kl_sum": 0.0, "kl_mean": 0.0, "prog_sum": 0.0, "kl": np.zeros(0, np.float32), "n": 0}
    w_arr = np.full(n, 1.0 / n, np.float32) if weights is None else np.asarray(weights, np.float32)
    if w_arr.shape != (n,):
        raise ValueError(f"weights shape {w_arr.shape} != ({n},)")
    if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
        raise ValueError("weights must be finite and non-negative")
    prog_w1 = float(prog.get("w_d1", prog.get("w", 0.0))) if prog else 0.0
    prog_w2 = float(prog.get("w_prev", prog.get("w", 0.0))) if prog else 0.0
    ref_kl = np.asarray(prog["ref_kl"], np.float32) if (prog and prog_w1 > 0.0 and prog.get("ref_kl") is not None) else None
    prev_kl = np.asarray(prog["prev_kl"], np.float32) if (prog and prog_w2 > 0.0 and prog.get("prev_kl") is not None) else None
    if ref_kl is not None and ref_kl.shape != (n,):
        raise ValueError(f"prog['ref_kl'] shape {ref_kl.shape} != ({n},)")
    if prev_kl is not None and prev_kl.shape != (n,):
        raise ValueError(f"prog['prev_kl'] shape {prev_kl.shape} != ({n},)")
    m_d1 = float(prog.get("m_d1", 0.05)) if prog else 0.0
    m_prev = float(prog.get("m_prev", 0.025)) if prog else 0.0
    min_ref1 = float(prog.get("min_ref1", max(0.05, m_d1 + 0.02))) if prog else 0.0
    min_ref2 = float(prog.get("min_ref2", max(0.04, m_prev + 0.02))) if prog else 0.0

    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    if np.any(pos < 0) or np.any(pos >= hidden.shape[0]):
        raise IndexError(f"positions out of bounds for sequence length {hidden.shape[0]}")
    rows = hidden[mx.array(pos)]
    parts = []
    tot_kl, tot_prog = 0.0, 0.0
    kl_out = np.zeros(n, np.float32)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = rows[c0:c1]
        w_c = mx.array(w_arr[c0:c1])
        idx_c = idx[c0:c1]
        lp_c = lp[c0:c1]
        ref_c = mx.array(ref_kl[c0:c1]) if ref_kl is not None else None
        prev_c = mx.array(prev_kl[c0:c1]) if prev_kl is not None else None

        def f(xx, w_c=w_c, idx_c=idx_c, lp_c=lp_c, ref_c=ref_c, prev_c=prev_c):
            lg = _logits(xx, model.head)
            lse = mx.logsumexp(lg, axis=-1)
            kl_v = _sparse_kl_vec(lg, lse, idx_c, lp_c)
            base = mx.sum(w_c * kl_v)
            prgv = mx.array(0.0)
            if ref_c is not None:
                h1 = mx.where(ref_c > min_ref1, mx.maximum(kl_v - ref_c + m_d1, 0.0), 0.0)
                prgv = prgv + prog_w1 * mx.sum(w_c * h1)
            if prev_c is not None:
                h2 = mx.where(prev_c > min_ref2, mx.maximum(kl_v - prev_c + m_prev, 0.0), 0.0)
                prgv = prgv + prog_w2 * mx.sum(w_c * h2)
            return base + prgv, base, prgv, kl_v

        outs, (dx,) = mx.vjp(
            lambda xx: list(f(xx)), [x],
            [mx.array(1.0), mx.array(0.0), mx.array(0.0), mx.zeros((c1 - c0,))],
        )
        _, base_v, prg_v, kl_v = outs
        mx.eval(dx, base_v, prg_v, kl_v)
        parts.append(dx)
        tot_kl += float(base_v.item())
        tot_prog += float(prg_v.item())
        kl_out[c0:c1] = np.array(kl_v, np.float32)

    drows = mx.concatenate(parts, axis=0).astype(mx.float32)
    dhidden = mx.zeros(hidden.shape, dtype=mx.float32).at[mx.array(pos)].add(drows).astype(hidden.dtype)
    _, (dh, dpre) = mx.vjp(lambda a, b: final_collapse(a, b, model.norm, model.cfg["rms_norm_eps"]), [h, pre], [dhidden])
    mx.eval(dh, dpre)
    info = {
        "kl_sum": tot_kl,
        "kl_mean": float(np.mean(kl_out)),
        "prog_sum": tot_prog,
        "kl": kl_out,
        "n": n,
    }
    return dh, dpre, info


# ---------------------------------------------------------------------------------------------------------------- grads
def _add(a, b):
    if a is None:
        return b
    if isinstance(b, dict):
        return {k: _add(a.get(k), v) for k, v in b.items()} | {k: v for k, v in a.items() if k not in b}
    if isinstance(b, (tuple, list)):
        return tuple(_add(x, y) for x, y in zip(a, b))
    return a + b


# ---------------------------------------------------------------------------------------------------------------- stem cache
def _stem_cache_gb_default() -> float:
    raw = os.environ.get("EXL3_STEM_CACHE_GB")
    if raw is None or not raw.strip():
        return 0.0
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"EXL3_STEM_CACHE_GB must be finite and >= 0, got {val}")
    if val > 96.0:
        warnings.warn(
            f"EXL3_STEM_CACHE_GB={val:.1f} GB exceeds the 96 GB safe guideline on macOS Unified Memory "
            "(budgets >=160 GB have triggered jetsam on 512 GB Macs; 64–96 GB is recommended).",
            RuntimeWarning,
            stacklevel=2,
        )
    return val


def _mx_to_host(x: mx.array):
    """Copy an mx.array into a bit-exact CPU numpy buffer (retains zero Metal GPU memory)."""
    if x.dtype == mx.bfloat16:
        return ("bf16", np.array(x.view(mx.uint16), dtype=np.uint16, copy=True))
    return (x.dtype, np.array(x, copy=True))


def _host_to_mx(item) -> mx.array:
    tag, arr = item
    if tag == "bf16":
        return mx.array(arr).view(mx.bfloat16)
    return mx.array(arr, dtype=tag)


def _host_nbytes(item) -> int:
    if item is None:
        return 0
    tag, payload = item
    if tag in ("p0_routes", "p0_routes_ent"):
        return sum(int(idx.nbytes + ef.nbytes + et.nbytes) for idx, ef, et in payload.values())
    return int(payload.nbytes)


def _stem_rec_bytes(rec: dict) -> int:
    return sum(_host_nbytes(v) for v in rec.values())


def top_k_jaccard(idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Per-token Jaccard overlap |A cap B| / |A cup B| = I / (2K - I) for top-K expert index arrays [S, K]."""
    a = np.asarray(idx_a)
    b = np.asarray(idx_b)
    if a.shape != b.shape:
        raise ValueError(f"top_k_jaccard shape mismatch: {a.shape} != {b.shape}")
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        return np.zeros((a.shape[0] if a.ndim >= 1 else 0,), dtype=np.float32)
    inter = np.sum(a[:, :, None] == b[:, None, :], axis=(1, 2), dtype=np.float32)
    k = float(a.shape[1])
    return inter / np.maximum(2.0 * k - inter, 1e-12)


def _telemetry_token_mask(row: dict | None, seq_len: int) -> np.ndarray:
    """Select supervised assistant positions [loss_start - 1 : seq_len) (respecting multi-turn loss_mask when present)
    so prompt tokens do not dilute <think>/code routing drift; falls back to all tokens on retention/unmasked rows."""
    if seq_len <= 0:
        return np.zeros((0,), dtype=bool)
    if not isinstance(row, dict) or row.get("kind", "sup") != "sup" or "loss_start" not in row:
        return np.ones((seq_len,), dtype=bool)
    ls0 = max(0, min(seq_len, int(row.get("loss_start", 1)) - 1))
    mask = np.zeros((seq_len,), dtype=bool)
    if row.get("loss_mask") is not None:
        lm = np.asarray(row["loss_mask"][1:seq_len + 1], dtype=bool)
        mask[:len(lm)] = lm
        mask[:ls0] = False
    else:
        mask[ls0:] = True
    return mask if bool(np.any(mask)) else np.ones((seq_len,), dtype=bool)


def _per_token_stream_cosine(a: mx.array, b: mx.array, chunk: int = 2048) -> np.ndarray:
    """Detached per-token mean cosine across mHC streams between [S, hc, D] (or [S, D]) activations as fp16 [S]."""
    s = int(a.shape[0])
    if s == 0:
        return np.zeros((0,), dtype=np.float16)
    parts = []
    for c0 in range(0, s, chunk):
        ac = mx.stop_gradient(a[c0:c0 + chunk]).astype(mx.float32)
        bc = mx.stop_gradient(b[c0:c0 + chunk]).astype(mx.float32)
        dot = mx.sum(ac * bc, axis=-1)
        na = mx.sqrt(mx.sum(ac * ac, axis=-1))
        nb = mx.sqrt(mx.sum(bc * bc, axis=-1))
        cos = dot / (na * nb + 1e-12)
        if cos.ndim == 2:
            cos = mx.mean(cos, axis=-1)
        parts.append(cos.astype(mx.float16))
    out = mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    mx.eval(out)
    return np.asarray(out, dtype=np.float16)


def build_row_router_telemetry(core_layers, pass_routes, pass_cos, row: dict | None, row_idx: int) -> dict | None:
    """Build token-summed MoE router Jaccard, router entropy, and hidden-state angular cosine raw counts for one row."""
    core_list = list(core_layers)
    if not core_list or not pass_routes or 0 not in pass_routes:
        return None
    p0_map = pass_routes[0]
    first_l = core_list[0]
    if first_l not in p0_map or row_idx >= len(p0_map[first_l]):
        return None
    seq_len = int(p0_map[first_l][row_idx][0].shape[0])
    mask = _telemetry_token_mask(row, seq_len)
    n_tok = int(np.count_nonzero(mask))
    if n_tok <= 0:
        return None

    ef0_sum, et0_sum, n_l0 = 0.0, 0.0, 0
    for L in core_list:
        if L not in p0_map:
            continue
        _, ef0, et0 = p0_map[L][row_idx]
        ef0_sum += float(np.sum(ef0[mask], dtype=np.float64))
        et0_sum += float(np.sum(et0[mask], dtype=np.float64))
        n_l0 += n_tok
    if n_l0 == 0:
        return None

    raw: dict = {"p0": {"ef_sum": ef0_sum, "et_sum": et0_sum, "ltok": n_l0, "tok": n_tok}}
    l_first, l_last = core_list[0], core_list[-1]
    for p in sorted(k for k in pass_routes if k >= 1):
        pmap = pass_routes[p]
        prev_map = pass_routes.get(p - 1) if p >= 2 else None
        jac_sum = top1_sum = ef_sum = et_sum = 0.0
        jac_first_sum = jac_last_sum = 0.0
        n_first = n_last = ltok = 0
        jac_prev_sum, ltok_prev = 0.0, 0
        for L in core_list:
            if L not in pmap or L not in p0_map:
                continue
            idx0, _, _ = p0_map[L][row_idx]
            idxp, efp, etp = pmap[L][row_idx]
            i0_m, ip_m = idx0[mask], idxp[mask]
            j_tok = top_k_jaccard(i0_m, ip_m)
            js = float(np.sum(j_tok, dtype=np.float64))
            jac_sum += js
            top1_sum += float(np.count_nonzero(i0_m[:, 0] == ip_m[:, 0]))
            ef_sum += float(np.sum(efp[mask], dtype=np.float64))
            et_sum += float(np.sum(etp[mask], dtype=np.float64))
            ltok += n_tok
            if L == l_first:
                jac_first_sum += js
                n_first += n_tok
            if L == l_last:
                jac_last_sum += js
                n_last += n_tok
            if prev_map is not None and L in prev_map:
                iprev_m = prev_map[L][row_idx][0][mask]
                jac_prev_sum += float(np.sum(top_k_jaccard(iprev_m, ip_m), dtype=np.float64))
                ltok_prev += n_tok
        if ltok == 0:
            continue
        p_rec: dict = {
            "jac_p0_sum": jac_sum,
            "top1_p0_sum": top1_sum,
            "ef_sum": ef_sum,
            "et_sum": et_sum,
            "ltok": ltok,
            "jac_first_sum": jac_first_sum,
            "n_first": n_first,
            "jac_last_sum": jac_last_sum,
            "n_last": n_last,
            "jac_prev_sum": jac_prev_sum,
            "ltok_prev": ltok_prev,
        }
        cos_p = (pass_cos or {}).get(p) or {}
        for ck in ("cos_anchor_xp", "cos_s0_sp", "cos_sprev_sp"):
            arr_list = cos_p.get(ck)
            if arr_list is not None and row_idx < len(arr_list) and arr_list[row_idx] is not None:
                p_rec[f"{ck}_sum"] = float(np.sum(arr_list[row_idx][mask], dtype=np.float64))
                p_rec[f"{ck}_tok"] = n_tok
        raw[f"p{p}"] = p_rec
    return raw


def summarize_router_telemetry(raw_list: list[dict]) -> dict | None:
    """Aggregate per-row `router_telemetry_raw` dicts into token-weighted step/val router telemetry."""
    valid = [r for r in raw_list if isinstance(r, dict) and "p0" in r]
    if not valid:
        return None
    ltok0 = sum(int(r["p0"]["ltok"]) for r in valid)
    if ltok0 <= 0:
        return None
    ef0 = sum(float(r["p0"]["ef_sum"]) for r in valid) / ltok0
    et0 = sum(float(r["p0"]["et_sum"]) for r in valid) / ltok0
    out: dict = {
        "p0": {
            "ent_full": round(ef0, 5),
            "ent_top6": round(et0, 5),
            "sup_tokens": sum(int(r["p0"]["tok"]) for r in valid),
        }
    }
    p_keys = sorted({k for r in valid for k in r if k.startswith("p") and k != "p0"}, key=lambda s: int(s[1:]))
    for pk in p_keys:
        sub = [r[pk] for r in valid if pk in r and int(r[pk].get("ltok", 0)) > 0]
        if not sub:
            continue
        lt = sum(int(x["ltok"]) for x in sub)
        ef = sum(float(x["ef_sum"]) for x in sub) / lt
        et = sum(float(x["et_sum"]) for x in sub) / lt
        nf = sum(int(x["n_first"]) for x in sub)
        nl = sum(int(x["n_last"]) for x in sub)
        lp = sum(int(x["ltok_prev"]) for x in sub)
        d: dict = {
            "jaccard_p0": round(sum(float(x["jac_p0_sum"]) for x in sub) / lt, 5),
            "jaccard_p0_first": round(sum(float(x["jac_first_sum"]) for x in sub) / nf, 5) if nf > 0 else None,
            "jaccard_p0_last": round(sum(float(x["jac_last_sum"]) for x in sub) / nl, 5) if nl > 0 else None,
            "top1_agree_p0": round(sum(float(x["top1_p0_sum"]) for x in sub) / lt, 5),
            "ent_full": round(ef, 5),
            "ent_full_delta_p0": round(ef - ef0, 5),
            "ent_top6": round(et, 5),
            "ent_top6_delta_p0": round(et - et0, 5),
        }
        if lp > 0:
            d["jaccard_prev"] = round(sum(float(x["jac_prev_sum"]) for x in sub) / lp, 5)
        for ck in ("cos_anchor_xp", "cos_s0_sp", "cos_sprev_sp"):
            ct = sum(int(x.get(f"{ck}_tok", 0)) for x in sub)
            if ct > 0:
                d[ck] = round(sum(float(x.get(f"{ck}_sum", 0.0)) for x in sub) / ct, 5)
        out[pk] = d
    return out


class StemHostCache:
    """Bit-exact host-RAM LRU cache for invariant stem-mode frozen outputs per row:
    post-spec state (shared_kv, index_keys, candidates), prelude output (anchor_h, anchor_pre, sel0),
    pass-0 frozen core output (s0_h, s0_pre, sel_p0), and optional frozen teacher coda (teacher_h, teacher_pre).
    Stores plain CPU numpy arrays (uint16 bit-views for bf16) so cached rows consume zero MLX/Metal GPU budget."""

    def __init__(self, budget_gb: float = 0.0):
        gb = float(budget_gb)
        if not math.isfinite(gb) or gb < 0.0:
            raise ValueError(f"stem cache budget_gb must be finite and >= 0, got {budget_gb}")
        self.budget_bytes = max(0, int(gb * 1e9))
        self._od: OrderedDict = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.teacher_hits = 0
        self.teacher_misses = 0
        self.evictions = 0

    @property
    def enabled(self) -> bool:
        return self.budget_bytes > 0

    def clear(self):
        self._od.clear()
        self._bytes = 0

    def set_budget_gb(self, budget_gb: float):
        gb = float(budget_gb)
        if not math.isfinite(gb) or gb < 0.0:
            raise ValueError(f"stem cache budget_gb must be finite and >= 0, got {budget_gb}")
        self.budget_bytes = int(gb * 1e9)
        if self.budget_bytes <= 0:
            self.clear()
        else:
            self._evict()

    def _evict(self, protect=None):
        while self._bytes > self.budget_bytes and self._od:
            k = next((key for key in self._od if key != protect), None)
            if k is None:
                break
            rec = self._od.pop(k)
            self._bytes -= _stem_rec_bytes(rec)
            self.evictions += 1

    def get(self, key):
        rec = self._od.get(key)
        if rec is not None:
            self._od.move_to_end(key)
        return rec

    def put(self, key, rec: dict) -> bool:
        if self.budget_bytes <= 0:
            return False
        nb = _stem_rec_bytes(rec)
        if nb > self.budget_bytes:
            return False
        old = self._od.pop(key, None)
        if old is not None:
            self._bytes -= _stem_rec_bytes(old)
        self._od[key] = rec
        self._bytes += nb
        self._evict(protect=key)
        return True

    def attach_s0(self, key, s0_h, s0_pre, sel_p0, p0_routes: dict | None = None, p0_routes_ent=None) -> bool:
        rec = self._od.get(key)
        if rec is None:
            return False
        extra_new = {f"p0_route_{int(L)}": (mx.int16, np.asarray(arr, dtype=np.int16))
                     for L, arr in (p0_routes or {}).items()}
        add = (_host_nbytes(s0_h) + _host_nbytes(s0_pre) + _host_nbytes(sel_p0)
               + sum(_host_nbytes(v) for v in extra_new.values()) + _host_nbytes(p0_routes_ent))
        cur = _stem_rec_bytes(rec)
        old_route_keys = [rk for rk in rec if rk.startswith("p0_route_")]
        old_add = (_host_nbytes(rec.get("s0_h")) + _host_nbytes(rec.get("s0_pre")) + _host_nbytes(rec.get("sel_p0"))
                   + sum(_host_nbytes(rec.get(rk)) for rk in old_route_keys) + _host_nbytes(rec.get("p0_routes_ent")))
        if cur - old_add + add > self.budget_bytes:
            return False
        for rk in old_route_keys:
            rec.pop(rk, None)
        rec["s0_h"] = s0_h
        rec["s0_pre"] = s0_pre
        rec["sel_p0"] = sel_p0
        rec.update(extra_new)
        if p0_routes_ent is not None:
            rec["p0_routes_ent"] = p0_routes_ent
        self._bytes += add - old_add
        self._od.move_to_end(key)
        self._evict(protect=key)
        return True

    def attach_teacher(self, key, teacher_h, teacher_pre) -> bool:
        rec = self._od.get(key)
        if rec is None:
            return False
        add = _host_nbytes(teacher_h) + _host_nbytes(teacher_pre)
        cur = _stem_rec_bytes(rec)
        old_add = _host_nbytes(rec.get("teacher_h")) + _host_nbytes(rec.get("teacher_pre"))
        if cur - old_add + add > self.budget_bytes:
            return False
        rec["teacher_h"] = teacher_h
        rec["teacher_pre"] = teacher_pre
        self._bytes += add - old_add
        self._od.move_to_end(key)
        self._evict(protect=key)
        return True

    def stats(self) -> dict:
        return {
            "budget_gb": self.budget_bytes / 1e9,
            "used_gb": self._bytes / 1e9,
            "entries": len(self._od),
            "hits": self.hits,
            "misses": self.misses,
            "teacher_hits": self.teacher_hits,
            "teacher_misses": self.teacher_misses,
            "evictions": self.evictions,
        }


def _stem_row_key(row):
    ent = row["entry"]
    ek = str(ent) if isinstance(ent, Path) else ent
    return (ek, len(row["input_ids"]) - 1)


# ---------------------------------------------------------------------------------------------------------------- model
class LoopModel(T.Model):
    """stqtrain.Model with the looped core. self.loop holds the loop parameters; self.passes is the forward depth (the
    trained spec.passes by default; 1 = the plain model: B20's chain in tied/separate mode, the stock model in stem
    mode). The methods the B20 trainer and its reader call (rows_grads, logprob, logprobs_batched, forward, load_row)
    keep their signatures; rows_grads_fn takes an arbitrary head objective (the SFT trainer's CE + KL)."""

    def __init__(self, pack, spec, **kw):
        super().__init__(pack, **kw)
        self._init_loop(spec)

    def _init_loop(self, spec):
        spec.check(self.layers)
        self.spec = spec
        self.prelude, self.core, self.coda = spec.split(self.layers)
        self.loop = None
        self.passes = int(spec.passes)
        self.keep_ffn_side = True
        self.control = False  # stem: the matched no-loop control (core + coda LoRA trained and used at T = 1)
        self._zero = {}
        # eval-only LoopCD-Hidden (loop_cd): forward-only chains (keep=False) at passes >= 2; omega 0 = the plain loop
        self.loop_cd_omega = 0.0
        self.loop_cd_ref = "prev"
        # differentiable train-time LoopCD-Hidden (keep=True at passes >= 2 when > 0.0 and not control)
        self.train_cd_omega = 0.0
        self.train_cd_ref = "prev"
        self._stem_cache = StemHostCache(_stem_cache_gb_default())

    def set_stem_cache_gb(self, gb: float):
        """Enable/resize/disable the bit-exact host-RAM LRU cache for invariant stem-mode frozen layers."""
        self._stem_cache.set_budget_gb(gb)
        return self

    def clear_stem_cache(self):
        self._stem_cache.clear()
        return self

    def stem_cache_stats(self) -> dict:
        return self._stem_cache.stats()

    def _can_use_stem_cache(self, comp) -> bool:
        return bool(self.stem and comp is None and self._stem_cache.enabled)

    @classmethod
    def from_parts(cls, spec, *, cfg, layers, weights, head, norm, load_row, boundary=20, spec_layers=(),
                   spec_kv_source=None, kv_ratio=1, spec_weights=None):
        """A LoopModel over in-memory weights (tests: synthetic block.Layer weights; no pack)."""
        m = cls.__new__(cls)
        m.cfg, m.layers, m.weights, m.head, m.norm = cfg, tuple(int(L) for L in layers), weights, head, norm
        m.boundary, m.kv_ratio, m.spec_layers = int(boundary), kv_ratio, tuple(spec_layers)
        m.spec_kv_source, m.spec_weights = spec_kv_source, spec_weights or {}
        m.load_row = load_row
        m.keep_attn_side = False
        m._init_loop(spec)
        return m

    # ---- parameters
    def set_loop(self, loop):
        self.loop = loop
        self._zero = {q: entry_is_zero(e) for q, e in loop["entry"].items()}
        return self

    def new_loop(self, lora=None, sites=block.SITES):
        """init_loop for this model (stem mode sizes its LoRA from the weights)."""
        return init_loop(self.spec, lora or {}, self.cfg["hidden_size"], self.cfg["hc_mult"], weights=self.weights,
                         coda=self.coda, sites=sites)

    def _q(self, p):
        return min(int(p), int(self.spec.passes) - 1)

    @property
    def stem(self):
        return self.spec.lora_mode == "stem"

    def _role_lora(self, lora, L, p, role):
        mode = self.spec.lora_mode
        if mode == "stem":
            if role == "core" and (p > 0 or self.control):
                return self.loop["core_lora"][L]
            if role == "coda" and (self.passes > 1 or self.control):
                return self.loop["coda_lora"].get(L, {})
            return {}
        if role == "core" and p > 0 and mode == "separate":
            return self.loop["lora"][self._q(p)][L]
        return lora[L]

    def _trainable(self, role, p):
        if not self.stem:
            return True
        if self.control:
            return role in ("core", "coda")
        return (role == "core" and p > 0) or (role == "coda" and self.passes > 1)

    def _need_loop(self):
        if (self.passes > 1 or self.control) and self.loop is None:  # else one pass reads no loop parameter
            raise ValueError("passes > 1 needs set_loop(params)")

    # ---- stem host-RAM cache resolution
    def _run_frozen_stack(self, layers, hs, pres, state, scale, *, capture_routes: dict | None = None,
                          capture_routes_ent: list | None = None):
        layer_list = list(layers)
        for idx_l, L in enumerate(layer_list):
            nxt_l = layer_list[idx_l + 1] if idx_l + 1 < len(layer_list) else None
            cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_l)
            layer = Layer(self.weights[L], scale, keep_ffn_side=False, keep_attn_side=False)
            hs, pres, store = layer.forward(hs, pres, {}, state)
            if capture_routes is not None:
                capture_routes[int(L)] = [
                    _sorted_route_i16(store["idx"][r], store["w"][r]) for r in range(len(hs))
                ]
            if capture_routes_ent is not None:
                ents = store.get("router_ent")
                for j in range(len(hs)):
                    ef_j, et_j = ents[j]
                    capture_routes_ent[j][L] = (np.asarray(store["idx"][j], dtype=np.uint16), ef_j, et_j)
        return hs, pres

    def _resolve_stem_batch(self, rows, scale, *, need_teacher=False, need_s0=True, include_p0_routes=False):
        """Resolve invariant stem-mode frozen prefix (state, anchor, sel0, optional s0/sel_p0, optional teacher)
        for `rows` using self._stem_cache. Handles full hits, partial hit/miss batches, duplicate rows,
        control-mode anchor-only caching (skipping L21..23 with 0.0 bit error), lazy s0/teacher upgrades,
        and rows exceeding the cache budget. When `include_p0_routes=True`, appends per-layer pass-0 core
        routes (`{L: [np.int16[S_r, K] ...]}` or None if legacy disk cache lacked them) as the 7th element."""
        cache = self._stem_cache
        keys = [_stem_row_key(r) for r in rows]
        resolved = {}
        want_s0 = bool(need_s0 or need_teacher)

        stem_miss_keys, stem_miss_rows = [], []
        s0_miss_keys = []
        teacher_miss_keys = []
        seen_stem_miss, seen_s0_miss, seen_teacher_miss = set(), set(), set()

        for r, k in zip(rows, keys):
            rec = cache.get(k)
            if rec is None:
                cache.misses += 1
                if need_teacher:
                    cache.teacher_misses += 1
                if k not in seen_stem_miss:
                    seen_stem_miss.add(k)
                    stem_miss_keys.append(k)
                    stem_miss_rows.append(r)
            else:
                cache.hits += 1
                if k not in resolved:
                    p0_r = {}
                    for L in self.core:
                        rk = f"p0_route_{int(L)}"
                        if rec.get(rk) is not None:
                            p0_r[int(L)] = np.asarray(rec[rk][1], dtype=np.int16)
                    resolved[k] = {
                        "shared_kv": _host_to_mx(rec["shared_kv"]),
                        "index_keys": _host_to_mx(rec["index_keys"]),
                        "candidates": _host_to_mx(rec["candidates"]),
                        "anchor_h": _host_to_mx(rec["anchor_h"]),
                        "anchor_pre": _host_to_mx(rec["anchor_pre"]),
                        "sel0": _host_to_mx(rec["sel0"]),
                        "s0_h": _host_to_mx(rec["s0_h"]) if rec.get("s0_h") is not None else None,
                        "s0_pre": _host_to_mx(rec["s0_pre"]) if rec.get("s0_pre") is not None else None,
                        "sel_p0": _host_to_mx(rec["sel_p0"]) if rec.get("sel_p0") is not None else None,
                        "p0_routes": p0_r if (p0_r and len(p0_r) == len(self.core)) else None,
                        "p0_routes_ent": rec["p0_routes_ent"][1] if rec.get("p0_routes_ent") is not None else None,
                        "teacher_h": _host_to_mx(rec["teacher_h"]) if rec.get("teacher_h") is not None else None,
                        "teacher_pre": _host_to_mx(rec["teacher_pre"]) if rec.get("teacher_pre") is not None else None,
                    }
                if (want_s0
                        and (resolved[k]["s0_h"] is None or resolved[k]["p0_routes_ent"] is None)
                        and k not in seen_s0_miss):
                    seen_s0_miss.add(k)
                    s0_miss_keys.append(k)
                if need_teacher:
                    if resolved[k]["teacher_h"] is not None:
                        cache.teacher_hits += 1
                    else:
                        cache.teacher_misses += 1
                        if k not in seen_teacher_miss:
                            seen_teacher_miss.add(k)
                            teacher_miss_keys.append(k)

        if stem_miss_rows:
            hs, pres, st = self._load_rows(stem_miss_rows, None)
            hs, pres = self._run_frozen_stack(self.prelude, hs, pres, st, scale)
            anc_h, anc_p, sel0 = hs, pres, list(st["selected"])
            p0_cap = {} if want_s0 else None
            p0_ent_cap = [dict() for _ in range(len(anc_h))] if want_s0 else None
            if want_s0:
                st["selected"] = list(sel0)
                s0_h, s0_p = self._run_frozen_stack(
                    self.core, anc_h, anc_p, st, scale, capture_routes=p0_cap, capture_routes_ent=p0_ent_cap
                )
                sel_p0 = list(st["selected"])
            else:
                s0_h = s0_p = sel_p0 = None
            if need_teacher:
                st["selected"] = list(sel_p0)
                th, tp = self._run_frozen_stack(self.coda, s0_h, s0_p, st, scale)
                mx.eval(*st["shared_kv"], *st["index_keys"], *st["candidates"],
                        *anc_h, *anc_p, *sel0, *s0_h, *s0_p, *sel_p0, *th, *tp)
            elif want_s0:
                th = tp = None
                mx.eval(*st["shared_kv"], *st["index_keys"], *st["candidates"],
                        *anc_h, *anc_p, *sel0, *s0_h, *s0_p, *sel_p0)
            else:
                th = tp = None
                mx.eval(*st["shared_kv"], *st["index_keys"], *st["candidates"],
                        *anc_h, *anc_p, *sel0)
            for j, k in enumerate(stem_miss_keys):
                p0_row = {int(L): p0_cap[int(L)][j] for L in self.core} if p0_cap is not None else None
                live = {
                    "shared_kv": st["shared_kv"][j],
                    "index_keys": st["index_keys"][j],
                    "candidates": st["candidates"][j],
                    "anchor_h": anc_h[j],
                    "anchor_pre": anc_p[j],
                    "sel0": sel0[j],
                    "s0_h": s0_h[j] if s0_h is not None else None,
                    "s0_pre": s0_p[j] if s0_p is not None else None,
                    "sel_p0": sel_p0[j] if sel_p0 is not None else None,
                    "p0_routes": p0_row,
                    "p0_routes_ent": p0_ent_cap[j] if p0_ent_cap is not None else None,
                    "teacher_h": th[j] if th is not None else None,
                    "teacher_pre": tp[j] if tp is not None else None,
                }
                resolved[k] = live
                rec = {
                    "shared_kv": _mx_to_host(live["shared_kv"]),
                    "index_keys": _mx_to_host(live["index_keys"]),
                    "candidates": _mx_to_host(live["candidates"]),
                    "anchor_h": _mx_to_host(live["anchor_h"]),
                    "anchor_pre": _mx_to_host(live["anchor_pre"]),
                    "sel0": _mx_to_host(live["sel0"]),
                    "s0_h": _mx_to_host(live["s0_h"]) if live["s0_h"] is not None else None,
                    "s0_pre": _mx_to_host(live["s0_pre"]) if live["s0_pre"] is not None else None,
                    "sel_p0": _mx_to_host(live["sel_p0"]) if live["sel_p0"] is not None else None,
                    "p0_routes_ent": ("p0_routes_ent", live["p0_routes_ent"]) if live["p0_routes_ent"] is not None else None,
                    "teacher_h": _mx_to_host(live["teacher_h"]) if live["teacher_h"] is not None else None,
                    "teacher_pre": _mx_to_host(live["teacher_pre"]) if live["teacher_pre"] is not None else None,
                }
                if p0_row is not None:
                    for L, arr in p0_row.items():
                        rec[f"p0_route_{int(L)}"] = (mx.int16, np.array(arr, dtype=np.int16, copy=True))
                cache.put(k, rec)

        if s0_miss_keys:
            st_s0 = {
                "shared_kv": [resolved[k]["shared_kv"] for k in s0_miss_keys],
                "index_keys": [resolved[k]["index_keys"] for k in s0_miss_keys],
                "candidates": [resolved[k]["candidates"] for k in s0_miss_keys],
                "selected": [resolved[k]["sel0"] for k in s0_miss_keys],
            }
            p0_lazy_cap = {}
            p0_lazy_ent = [dict() for _ in range(len(s0_miss_keys))]
            s0_h, s0_p = self._run_frozen_stack(
                self.core,
                [resolved[k]["anchor_h"] for k in s0_miss_keys],
                [resolved[k]["anchor_pre"] for k in s0_miss_keys],
                st_s0,
                scale,
                capture_routes=p0_lazy_cap,
                capture_routes_ent=p0_lazy_ent,
            )
            sel_p0_lazy = list(st_s0["selected"])
            mx.eval(*s0_h, *s0_p, *sel_p0_lazy)
            for j, k in enumerate(s0_miss_keys):
                p0_row = {int(L): p0_lazy_cap[int(L)][j] for L in self.core}
                resolved[k]["s0_h"] = s0_h[j]
                resolved[k]["s0_pre"] = s0_p[j]
                resolved[k]["sel_p0"] = sel_p0_lazy[j]
                resolved[k]["p0_routes"] = p0_row
                resolved[k]["p0_routes_ent"] = p0_lazy_ent[j]
                cache.attach_s0(
                    k,
                    _mx_to_host(s0_h[j]),
                    _mx_to_host(s0_p[j]),
                    _mx_to_host(sel_p0_lazy[j]),
                    p0_routes=p0_row,
                    p0_routes_ent=("p0_routes_ent", p0_lazy_ent[j]),
                )

        if teacher_miss_keys:
            st_t = {
                "shared_kv": [resolved[k]["shared_kv"] for k in teacher_miss_keys],
                "index_keys": [resolved[k]["index_keys"] for k in teacher_miss_keys],
                "candidates": [resolved[k]["candidates"] for k in teacher_miss_keys],
                "selected": [resolved[k]["sel_p0"] for k in teacher_miss_keys],
            }
            th, tp = self._run_frozen_stack(
                self.coda,
                [resolved[k]["s0_h"] for k in teacher_miss_keys],
                [resolved[k]["s0_pre"] for k in teacher_miss_keys],
                st_t,
                scale,
            )
            mx.eval(*th, *tp)
            for j, k in enumerate(teacher_miss_keys):
                resolved[k]["teacher_h"] = th[j]
                resolved[k]["teacher_pre"] = tp[j]
                cache.attach_teacher(k, _mx_to_host(th[j]), _mx_to_host(tp[j]))

        state = {
            "shared_kv": [resolved[k]["shared_kv"] for k in keys],
            "index_keys": [resolved[k]["index_keys"] for k in keys],
            "candidates": [resolved[k]["candidates"] for k in keys],
            "selected": [resolved[k]["sel0"] for k in keys],
            "p0_routes_ent": [resolved[k]["p0_routes_ent"] for k in keys] if want_s0 else None,
        }
        anchor = ([resolved[k]["anchor_h"] for k in keys], [resolved[k]["anchor_pre"] for k in keys])
        sel0_out = [resolved[k]["sel0"] for k in keys]
        s0 = (
            ([resolved[k]["s0_h"] for k in keys], [resolved[k]["s0_pre"] for k in keys])
            if want_s0
            else None
        )
        sel_p0_out = [resolved[k]["sel_p0"] for k in keys] if want_s0 else None
        teacher = (
            ([resolved[k]["teacher_h"] for k in keys], [resolved[k]["teacher_pre"] for k in keys])
            if need_teacher
            else None
        )
        if not include_p0_routes:
            return state, anchor, sel0_out, s0, sel_p0_out, teacher
        p0_routes_out = None
        if want_s0 and all(resolved[k].get("p0_routes") is not None for k in keys):
            p0_routes_out = {int(L): [resolved[k]["p0_routes"][int(L)] for k in keys] for L in self.core}
        return state, anchor, sel0_out, s0, sel_p0_out, teacher, p0_routes_out

    # ---- chain
    def _forward_rows(self, hs, pres, state, lora, scale, keep, *, force_carry=False,
                      carry_masks=None, elide_masks=None, stem_precomputed=None, anchor_precomputed=None,
                      p0_routes_precomputed=None):
        """Layer-major looped chain over a sub-batch. Returns (h_last, pre_last, ctx); ctx holds the stores of the
        trainable visits (keep=True), the anchor, every pass's input s_{p-1}, s_0 with its selection state (the T = 1
        teacher's start), and CPU pass-0 / per-pass core MoE router snapshots for router-drift telemetry."""
        self._need_loop()
        visits, m_prev = [], {}
        p0_routes = dict(p0_routes_precomputed) if p0_routes_precomputed else {}
        pass_routes, pass_weights = {}, {}
        track_routes = bool(keep and not self.control and self.passes >= 2)
        track_telem = bool(keep and (not self.control) and self.passes >= 2 and len(self.core) > 0)
        pass_routes_ent: dict = {}
        pass_cos: dict = {}
        fc = bool(force_carry and keep and not self.control)
        cms = carry_masks if (keep and not self.control) else None
        ems = elide_masks if (keep and not self.control) else None
        drm = bool(self.spec.delta_rms_match)

        def run(L, p, role, hs, pres):
            train = keep and self._trainable(role, p)
            layer = Layer(self.weights[L], scale, keep_ffn_side=self.keep_ffn_side if train else False,
                          keep_attn_side=train and getattr(self, "keep_attn_side", False))
            outs, nxt, store = layer.forward(hs, pres, self._role_lora(lora, L, p, role), state)
            if track_routes and role == "core":
                if p == 0:
                    p0_routes[int(L)] = [_sorted_route_i16(store["idx"][r], store["w"][r]) for r in range(len(hs))]
                else:
                    pass_routes.setdefault(int(p), {})[int(L)] = [
                        np.asarray(store["idx"][r], dtype=np.int16) for r in range(len(hs))
                    ]
                    pass_weights.setdefault(int(p), {})[int(L)] = [
                        np.asarray(store["w"][r], dtype=np.float32) for r in range(len(hs))
                    ]
            if track_telem and role == "core":
                ents = store.get("router_ent")
                pass_routes_ent.setdefault(p, {})[L] = [
                    (np.asarray(store["idx"][r], dtype=np.uint16), ents[r][0], ents[r][1])
                    for r in range(len(hs))
                ]
            if train:
                visits.append((L, p, role, hs, pres, store, layer))
            return outs, nxt

        s_prev = sel_prev = None
        eff_cd_omega = float(getattr(self, "train_cd_omega", 0.0)) if keep else float(self.loop_cd_omega)
        eff_cd_ref = getattr(self, "train_cd_ref", self.loop_cd_ref) if keep else self.loop_cd_ref
        cd_at = None if self.control else loop_cd_pass(eff_cd_omega, eff_cd_ref, self.passes)
        cd_ref = None
        h_pre_cd = None
        if stem_precomputed is not None:
            anchor, sel0, s0, sel_p0 = stem_precomputed
            hs, pres = s0
            state["selected"] = list(sel_p0)
            start_p = 1
            if track_telem and state.get("p0_routes_ent") is not None:
                p0_rows = state["p0_routes_ent"]
                if all(x is not None for x in p0_rows):
                    pass_routes_ent[0] = {
                        L: [p0_rows[r][L] for r in range(len(p0_rows))] for L in self.core if L in p0_rows[0]
                    }
            if cd_at == 0:
                cd_ref = hs
        elif anchor_precomputed is not None:
            anchor, sel0 = anchor_precomputed
            hs, pres = anchor
            state["selected"] = list(sel0)
            s0 = sel_p0 = None
            start_p = 0
        else:
            for idx_l, L in enumerate(self.prelude):
                nxt_l = self.prelude[idx_l + 1] if idx_l + 1 < len(self.prelude) else (self.core[0] if self.core else None)
                cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_l)
                hs, pres = run(L, 0, "prelude", hs, pres)
            anchor = (hs, pres)
            sel0 = list(state["selected"])  # the selection the core's first layer read on pass 0
            s0 = sel_p0 = None
            start_p = 0
        prev_core_hs = s0[0] if (track_telem and s0 is not None) else None
        for p in range(start_p, self.passes):
            if p:
                q = self._q(p)
                if keep:
                    m_prev[p] = hs
                e = self.loop["entry"][q]
                hs = [entry_forward(anchor[0][r], hs[r], e, zero=self._zero[q], force_carry=fc, delta_rms_match=drm,
                                    carry_mask=None if cms is None else cms[r],
                                    elide_mask=None if ems is None else ems[r])
                      for r in range(len(hs))]
                if track_telem:
                    pass_cos.setdefault(p, {})["cos_anchor_xp"] = [
                        _per_token_stream_cosine(anchor[0][r], hs[r]) for r in range(len(hs))
                    ]
                pres = anchor[1]
                state["selected"] = list(sel0)
            for idx_c, L in enumerate(self.core):
                if idx_c + 1 < len(self.core):
                    nxt_c = self.core[idx_c + 1]
                elif p == self.passes - 1 and self.coda:
                    nxt_c = self.coda[0]
                else:
                    nxt_c = self.core[0] if (p + 1 < self.passes and self.core) else None
                cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_c)
                hs, pres = run(L, p, "core", hs, pres)
            if p == 0:
                s0, sel_p0 = (hs, pres), list(state["selected"])
                if track_telem:
                    prev_core_hs = hs
            elif track_telem:
                pc = pass_cos.setdefault(p, {})
                if s0 is not None:
                    pc["cos_s0_sp"] = [_per_token_stream_cosine(s0[0][r], hs[r]) for r in range(len(hs))]
                if p >= 2 and prev_core_hs is not None:
                    pc["cos_sprev_sp"] = [_per_token_stream_cosine(prev_core_hs[r], hs[r]) for r in range(len(hs))]
                prev_core_hs = hs
            if keep and self.passes >= 3 and p == self.passes - 2:
                s_prev, sel_prev = (hs, pres), list(state["selected"])
            if p == cd_at:
                cd_ref = hs
        if cd_ref is not None:  # the coda reads the extrapolated streams; its collapse weights stay the last pass's
            if keep:
                h_pre_cd = hs
            hs = [loop_cd(h, r, eff_cd_omega) for h, r in zip(hs, cd_ref)]
        for idx_l, L in enumerate(self.coda):
            nxt_l = self.coda[idx_l + 1] if idx_l + 1 < len(self.coda) else None
            cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_l)
            hs, pres = run(L, 0, "coda", hs, pres)
        return hs, pres, {"visits": visits, "anchor": anchor, "m_prev": m_prev, "s0": s0, "sel_p0": sel_p0,
                          "s_prev": s_prev, "sel_prev": sel_prev, "sel0": sel0, "passes": self.passes,
                          "force_carry": fc, "carry_masks": cms, "elide_masks": ems,
                          "cd_at": (cd_at if (keep and cd_ref is not None) else None),
                          "cd_ref": (cd_ref if keep else None),
                          "h_pre_cd": h_pre_cd,
                          "cd_omega": (eff_cd_omega if (keep and cd_ref is not None) else 0.0),
                          "p0_routes": p0_routes, "pass_routes": pass_routes, "pass_weights": pass_weights,
                          "pass_routes_ent": pass_routes_ent if track_telem else None,
                          "pass_cos": pass_cos if track_telem else None}

    def teacher_states(self, ctx, lora, scale, state):
        """(h, pre) per row of the ONE-pass chain continued from s_0 through the coda: in stem mode the coda carries no
        adapter, so this is the stock model's final state (looped-Qwen's free T = 1 reference); otherwise the current
        adapters' T = 1."""
        if self.control:  # the control's pass 0 carries adapters: recompute the stock core from the anchor
            hs, pres = ctx["anchor"]
            state["selected"] = list(ctx["sel0"])
            for idx_c, L in enumerate(self.core):
                nxt_c = self.core[idx_c + 1] if idx_c + 1 < len(self.core) else (self.coda[0] if self.coda else None)
                cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_c)
                hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False).forward(hs, pres, {}, state)
        else:
            hs, pres = ctx["s0"]
            state["selected"] = list(ctx["sel_p0"])
        for idx_l, L in enumerate(self.coda):
            nxt_l = self.coda[idx_l + 1] if idx_l + 1 < len(self.coda) else None
            cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_l)
            layer = Layer(self.weights[L], scale, keep_ffn_side=False)
            hs, pres, _ = layer.forward(hs, pres, {} if self.stem else lora[L], state)
        return hs, pres

    def prev_pass_states(self, ctx, lora, scale, state):
        """(h, pre) per row of pass T-1 continued through the coda (with coda_lora active): detached T-1 reference."""
        if ctx.get("s_prev") is None:
            return None, None
        hs, pres = ctx["s_prev"]
        state["selected"] = list(ctx["sel_prev"])
        for idx_l, L in enumerate(self.coda):
            nxt_l = self.coda[idx_l + 1] if idx_l + 1 < len(self.coda) else None
            cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_l)
            layer = Layer(self.weights[L], scale, keep_ffn_side=False)
            hs, pres, _ = layer.forward(hs, pres, self._role_lora(lora, L, 0, "coda"), state)
        return hs, pres

    def _acc_grad(self, per_r, lg_r, L, p, role, g):
        if self.stem:
            part = "core" if role == "core" else "coda"
            lg_r[part][L] = _add(lg_r[part].get(L), g)
        elif role == "core" and p > 0 and self.spec.lora_mode == "separate":
            d = lg_r["lora"].setdefault(self._q(p), {})
            d[L] = _add(d.get(L), g)
        else:
            per_r[L] = _add(per_r.get(L), g)

    def _backward_rows(self, ctx, lora, scale, state, d_out, d_pre):
        """Reverse of _forward_rows over the trainable visits. Returns (per-row LoRA grads {L: {site: (da, db)}},
        per-row loop grads (nested))."""
        n = len(d_out)
        stem = self.stem
        per = [dict() for _ in range(n)]
        lg = [{"entry": {}, "lora": {}, "core": {}, "coda": {}} for _ in range(n)]
        visits = ctx["visits"]
        anchor_h = ctx["anchor"][0]
        passes = ctx["passes"]
        idx = [len(visits)]

        def back(role, p, d_out, d_pre):
            idx[0] -= 1
            L, p_, role_, hs, pres, store, layer = visits[idx[0]]
            if (role_, p_) != (role, p):
                raise AssertionError(f"backward visit order: got {role_}/{p_}, expected {role}/{p}")
            nxt_visit_l = visits[idx[0] - 1][0] if idx[0] - 1 >= 0 and visits[idx[0] - 1] is not None else None
            cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_visit_l)
            visits[idx[0]] = None
            d_h, d_p, rg = layer.backward(hs, pres, self._role_lora(lora, L, p, role), state, store, d_out, d_pre,
                                          per_row=True)
            for r, g in enumerate(rg):
                self._acc_grad(per[r], lg[r], L, p, role, g)
            return d_h, d_p

        with cpu_fastpath.cpu_lora_dw_session() as dw_sess:
            if self._trainable("coda", 0):
                for _ in self.coda:
                    d_out, d_pre = back("coda", 0, d_out, d_pre)
            cd_ref_grad = None
            cd_at = ctx.get("cd_at")
            if ctx.get("cd_ref") is not None and ctx.get("h_pre_cd") is not None and float(ctx.get("cd_omega", 0.0)) != 0.0:
                h_pre_cd = ctx.pop("h_pre_cd")
                cd_ref = ctx.pop("cd_ref")
                w_cd = float(ctx["cd_omega"])
                new_dout, ref_grads = [], []
                for r in range(n):
                    df, dr = loop_cd_vjp(h_pre_cd[r], cd_ref[r], w_cd, d_out[r])
                    new_dout.append(df)
                    ref_grads.append(dr)
                d_out = new_dout
                cd_ref_grad = ref_grads
            da_h, da_pre = [None] * n, [None] * n
            for p in reversed(range(passes)):
                if stem and p == 0 and not self.control:
                    break
                if cd_ref_grad is not None and cd_at == p:
                    d_out = [d_out[r] + cd_ref_grad[r] for r in range(n)]
                    cd_ref_grad = None
                for _ in self.core:
                    d_out, d_pre = back("core", p, d_out, d_pre)
                if not stem:
                    for r in range(n):  # pass p's input pre_lag is the anchor's
                        da_pre[r] = d_pre[r] if da_pre[r] is None else da_pre[r] + d_pre[r]
                if p == 0:
                    for r in range(n):
                        da_h[r] = d_out[r] if da_h[r] is None else da_h[r] + d_out[r]
                    break
                q = self._q(p)
                e = self.loop["entry"][q]
                fc = bool(ctx.get("force_carry", False))
                cms = ctx.get("carry_masks")
                ems = ctx.get("elide_masks")
                drm = bool(self.spec.delta_rms_match)
                m_prev_p = ctx["m_prev"].pop(p)
                d_prev = []
                for r in range(n):
                    dah, dsr, gp = entry_vjp(anchor_h[r], m_prev_p[r], e, d_out[r],
                                             force_carry=fc, delta_rms_match=drm,
                                             carry_mask=None if cms is None else cms[r],
                                             elide_mask=None if ems is None else ems[r])
                    if not stem:
                        da_h[r] = dah if da_h[r] is None else da_h[r] + dah
                    lg[r]["entry"][q] = _add(lg[r]["entry"].get(q), gp)
                    d_prev.append(dsr)
                del m_prev_p
                if stem and p == 1:
                    break  # s_0 and the anchor are detached
                d_out, d_pre = d_prev, None  # pass p-1's last ffn_pre feeds nothing (every pass reads the anchor's pre)
            if not stem:
                d_out, d_pre = da_h, da_pre
                mx.eval(*d_out, *d_pre)
                for _ in self.prelude:
                    d_out, d_pre = back("prelude", 0, d_out, d_pre)
        if dw_sess is not None:
            dw_sess.join()
            per = cpu_fastpath.materialize_deferred_tree(per)
            lg = cpu_fastpath.materialize_deferred_tree(lg)
        if idx[0] != 0:
            raise AssertionError(f"backward left {idx[0]} visits")
        return per, lg

    def _loop_grads_np(self, lgr):
        """A row's nested loop grads -> {flat key: fp32 numpy} with every loop key present (zeros where untouched)."""
        full = {k: np.zeros_like(v) for k, v in loop_to_tensors(self.loop).items()}
        for q, d in lgr["entry"].items():
            for k in ENTRY_NAMES:
                full[f"loop.entry.p{q}.{k}"] = np.array(d[k], np.float32)
        for q, d in lgr["lora"].items():
            for k, v in T.lora_to_tensors(d).items():
                full[f"loop.p{q}.{k}"] = v
        for part in ("core", "coda"):
            for k, v in T.lora_to_tensors(lgr[part]).items():
                full[f"loop.{part}.{k}"] = v
        return full

    # ---- the Model interface the trainers / reader use
    def forward(self, row, lora, scale, *, keep=True):
        h, pre, state = self.load_row(row["entry"], len(row["input_ids"]) - 1, self._comp_for(lora, scale))
        hs, pres, ctx = self._forward_rows([h], [pre], state, lora, scale, keep)
        return hs[0], pres[0], ctx, state

    def final_states(self, rows, lora, scale):
        """Forward-only (h_last, pre_last) per row, layer-major (the eval scorer's entry point)."""
        comp = self._comp_for(lora, scale)
        if self._can_use_stem_cache(comp):
            if self.control:
                state, anchor, sel0, _, _, _ = self._resolve_stem_batch(
                    rows, scale, need_teacher=False, need_s0=False
                )
                hs, pres, _ = self._forward_rows(
                    None, None, state, lora, scale, keep=False, anchor_precomputed=(anchor, sel0)
                )
                return hs, pres
            need_t = self.passes == 1
            state, anchor, sel0, s0, sel_p0, t_pair = self._resolve_stem_batch(rows, scale, need_teacher=need_t)
            if need_t:
                return t_pair
            hs, pres, _ = self._forward_rows(
                None, None, state, lora, scale, keep=False, stem_precomputed=(anchor, sel0, s0, sel_p0)
            )
            return hs, pres
        hs, pres, state = self._load_rows(rows, comp)
        hs, pres, _ = self._forward_rows(hs, pres, state, lora, scale, keep=False)
        return hs, pres

    def logprobs_batched(self, rows, lora, scale):
        hs, pres = self.final_states(rows, lora, scale)
        out = []
        for i, r in enumerate(rows):
            nll, _, _, _, _ = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"], r["input_ids"],
                                              r["loss_start"], self.head, lambda x: np.zeros_like(x))
            out.append(-nll)
        return out

    def final_states_multi(self, rows, lora, scale, depths, *, include_control_t1=False, include_anchor_t2=False,
                           router_capture: dict | None = None):
        """Bit-exact shared-chain multi-depth forward in stem mode (keep=False, loop_cd_omega=0):
        runs _load_rows, prelude, and core pass 0..max(depths)-1 ONCE, branching through the coda at each requested
        depth and reusing (anchor, s_0) directly for T=1 control and T=2 anchor-only ablations (~2x fewer layer ops).
        Returns {key: (hs, pres)} where keys are ints in `depths`, plus optional 'control_t1' and 'anchor_t2'.
        When `router_capture` (a dict) is provided and max(depths) >= 2, populates `p0_routes`, `pass_routes`, and
        `pass_weights` for core layers across passes 1..max(depths)-1."""
        depths = sorted({int(d) for d in depths})
        if any(d < 1 for d in depths):
            raise ValueError(f"depths must be >= 1, got {depths}")
        if (not self.stem) or self.control or float(self.loop_cd_omega) != 0.0:
            raise ValueError("final_states_multi requires stem mode with control=False and loop_cd_omega=0")
        if not depths and not include_control_t1 and not include_anchor_t2:
            return {}
        need_loop = any(d > 1 for d in depths) or include_control_t1 or include_anchor_t2
        if need_loop and self.loop is None:
            raise ValueError("depths > 1 / ablations need set_loop(params)")
        drm = bool(self.spec.delta_rms_match)
        comp = self._comp_for(lora, scale)
        max_d = max(depths) if depths else 0
        want_rcap = router_capture is not None and max_d >= 2
        telem_sink = getattr(self, "_val_router_telemetry_raw", None)
        want_telem = isinstance(telem_sink, list) and max_d >= 2 and len(self.core) > 0
        pass_routes_ent: dict = {}
        pass_cos: dict = {}

        def run_stack(layers, hs_in, pres_in, lora_map, *, route_dst=None, weight_dst=None, sort_by_w=False, rec_pass=None):
            h_cur, p_cur = hs_in, pres_in
            layer_list = list(layers)
            for idx_l, L in enumerate(layer_list):
                nxt_l = layer_list[idx_l + 1] if idx_l + 1 < len(layer_list) else None
                cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_l)
                layer = Layer(self.weights[L], scale, keep_ffn_side=False, keep_attn_side=False)
                h_cur, p_cur, store = layer.forward(h_cur, p_cur, lora_map.get(L, {}), state)
                if route_dst is not None:
                    if sort_by_w:
                        route_dst[int(L)] = [
                            _sorted_route_i16(store["idx"][r], store["w"][r]) for r in range(len(h_cur))
                        ]
                    else:
                        route_dst[int(L)] = [np.asarray(store["idx"][r], dtype=np.int16) for r in range(len(h_cur))]
                if weight_dst is not None:
                    weight_dst[int(L)] = [np.asarray(store["w"][r], dtype=np.float32) for r in range(len(h_cur))]
                if rec_pass is not None:
                    ents = store.get("router_ent")
                    rec_pass[L] = [
                        (np.asarray(store["idx"][r], dtype=np.uint16), ents[r][0], ents[r][1])
                        for r in range(len(h_cur))
                    ]
            return h_cur, p_cur

        def run_coda(hs_in, pres_in, sel_in, adapted):
            state["selected"] = list(sel_in)
            cmap = self.loop["coda_lora"] if adapted else {}
            return run_stack(self.coda, hs_in, pres_in, cmap)

        # 1. Shared prelude (and pass-0 / teacher when stem host-RAM cache is enabled)
        p0_routes = None
        if self._can_use_stem_cache(comp):
            state, anchor, sel0, s0, sel_p0, t_pair, p0_routes = self._resolve_stem_batch(
                rows, scale, need_teacher=(1 in depths), include_p0_routes=True
            )
        else:
            hs, pres, state = self._load_rows(rows, comp)
            hs, pres = run_stack(self.prelude, hs, pres, {})
            anchor = (hs, pres)
            sel0 = list(state["selected"])
            s0 = sel_p0 = t_pair = None

        out = {}
        need_s0 = max_d >= 1 or include_anchor_t2
        if need_s0:
            # Pass 0 (stock core, shared by T=1, T=2..max_d, and anchor_t2)
            if s0 is None:
                state["selected"] = list(sel0)
                p0_dst = {} if want_rcap else None
                p0_rec = pass_routes_ent.setdefault(0, {}) if want_telem else None
                hs, pres = run_stack(
                    self.core, anchor[0], anchor[1], {}, route_dst=p0_dst, sort_by_w=True, rec_pass=p0_rec
                )
                s0 = (hs, pres)
                sel_p0 = list(state["selected"])
                p0_routes = p0_dst
            else:
                hs, pres = s0
                if want_telem and state.get("p0_routes_ent") is not None:
                    p0_rows = state["p0_routes_ent"]
                    if all(x is not None for x in p0_rows):
                        pass_routes_ent[0] = {
                            L: [p0_rows[r][L] for r in range(len(p0_rows))] for L in self.core if L in p0_rows[0]
                        }
            prev_core_hs = s0[0] if want_telem else None
            if 1 in depths:
                out[1] = t_pair if t_pair is not None else run_coda(hs, pres, sel_p0, adapted=False)
            pass_routes, pass_weights = {}, {}
            # Passes 1..max_d-1 (shared core_lora chain)
            for p in range(1, max_d):
                q = self._q(p)
                e = self.loop["entry"][q]
                hs = [entry_forward(anchor[0][r], hs[r], e, zero=self._zero[q], delta_rms_match=drm)
                      for r in range(len(hs))]
                if want_telem:
                    pass_cos.setdefault(p, {})["cos_anchor_xp"] = [
                        _per_token_stream_cosine(anchor[0][r], hs[r]) for r in range(len(hs))
                    ]
                pres = anchor[1]
                state["selected"] = list(sel0)
                pr_p = {} if want_rcap else None
                pw_p = {} if want_rcap else None
                pp_rec = pass_routes_ent.setdefault(p, {}) if want_telem else None
                hs, pres = run_stack(
                    self.core, hs, pres, self.loop["core_lora"], route_dst=pr_p, weight_dst=pw_p, rec_pass=pp_rec
                )
                if want_rcap:
                    pass_routes[int(p)] = pr_p
                    pass_weights[int(p)] = pw_p
                if want_telem:
                    pc = pass_cos.setdefault(p, {})
                    pc["cos_s0_sp"] = [_per_token_stream_cosine(s0[0][r], hs[r]) for r in range(len(hs))]
                    if p >= 2 and prev_core_hs is not None:
                        pc["cos_sprev_sp"] = [_per_token_stream_cosine(prev_core_hs[r], hs[r]) for r in range(len(hs))]
                    prev_core_hs = hs
                sel_p = list(state["selected"])
                if (p + 1) in depths:
                    out[p + 1] = run_coda(hs, pres, sel_p, adapted=True)
            if want_rcap and p0_routes:
                router_capture["p0_routes"] = p0_routes
                router_capture["pass_routes"] = pass_routes
                router_capture["pass_weights"] = pass_weights
            if want_telem and 0 in pass_routes_ent:
                for r_idx in range(len(rows)):
                    tr_raw = build_row_router_telemetry(self.core, pass_routes_ent, pass_cos, rows[r_idx], r_idx)
                    if tr_raw is not None:
                        telem_sink.append(tr_raw)

        if include_control_t1:
            state["selected"] = list(sel0)
            ch, cp = run_stack(self.core, anchor[0], anchor[1], self.loop["core_lora"])
            sel_c = list(state["selected"])
            out["control_t1"] = run_coda(ch, cp, sel_c, adapted=True)

        if include_anchor_t2:
            e1 = anchor_only_loop(self.loop, delta_rms_match=drm)["entry"][self._q(1)]
            z1 = entry_is_zero(e1)
            ah = [entry_forward(anchor[0][r], s0[0][r], e1, zero=z1, delta_rms_match=drm)
                  for r in range(len(anchor[0]))]
            state["selected"] = list(sel0)
            ah, ap = run_stack(self.core, ah, anchor[1], self.loop["core_lora"])
            sel_a = list(state["selected"])
            out["anchor_t2"] = run_coda(ah, ap, sel_a, adapted=True)

        return out

    def logprobs_multi(self, rows, lora, scale, depths, *, include_control_t1=False, include_anchor_t2=False,
                       router_capture: dict | None = None):
        states = self.final_states_multi(rows, lora, scale, depths,
                                         include_control_t1=include_control_t1,
                                         include_anchor_t2=include_anchor_t2,
                                         router_capture=router_capture)
        res = {}
        for k, (hs, pres) in states.items():
            lps = []
            for i, r in enumerate(rows):
                nll, _, _, _, _ = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"],
                                                  r["input_ids"], r["loss_start"], self.head,
                                                  lambda x: np.zeros_like(x))
                lps.append(-nll)
            res[k] = lps
        return res

    def rows_grads_fn(self, rows, lora, scale, head_fn, *, teacher=False, force_carry=False,
                      carry_masks=None, elide_masks=None, prev_pass=False, on_teacher_ready=None,
                      collect_router_traces: list | None = None):
        """Generic looped rows_grads: head_fn(i, h, pre, teacher_state_or_None) -> (d h, d pre, info) per row.
        Returns [(LoRA grads, info)] in row order with info['loop_grads'] = {flat key: fp32}."""
        comp = self._comp_for(lora, scale)
        if self._can_use_stem_cache(comp):
            if self.control:
                state, anchor, sel0, _, _, t_pair = self._resolve_stem_batch(
                    rows, scale, need_teacher=teacher, need_s0=teacher
                )
                if teacher and t_pair is not None and on_teacher_ready is not None:
                    on_teacher_ready(t_pair)
                hs, pres, ctx = self._forward_rows(
                    None, None, state, lora, scale, keep=True, force_carry=force_carry,
                    carry_masks=carry_masks, elide_masks=elide_masks,
                    anchor_precomputed=(anchor, sel0),
                )
            else:
                state, anchor, sel0, s0, sel_p0, t_pair, p0_routes_pre = self._resolve_stem_batch(
                    rows, scale, need_teacher=teacher, include_p0_routes=True
                )
                if teacher and t_pair is not None and on_teacher_ready is not None:
                    on_teacher_ready(t_pair)
                hs, pres, ctx = self._forward_rows(
                    None, None, state, lora, scale, keep=True, force_carry=force_carry,
                    carry_masks=carry_masks, elide_masks=elide_masks,
                    stem_precomputed=(anchor, sel0, s0, sel_p0),
                    p0_routes_precomputed=p0_routes_pre,
                )
            if not ctx["visits"]:
                raise ValueError("nothing to train at this depth (stem mode at T = 1)")
            th, tp = t_pair if teacher else (None, None)
        else:
            hs, pres, state = self._load_rows(rows, comp)
            if comp is not None:
                state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
            hs, pres, ctx = self._forward_rows(hs, pres, state, lora, scale, keep=True, force_carry=force_carry,
                                               carry_masks=carry_masks, elide_masks=elide_masks)
            if not ctx["visits"]:
                raise ValueError("nothing to train at this depth (stem mode at T = 1)")
            th, tp = self.teacher_states(ctx, lora, scale, state) if teacher else (None, None)
        routes = {}
        for L, p, role, _, _, store, _ in ctx["visits"]:  # the last visit of a layer (the final pass) names its routes
            routes[L] = store["idx"]
        ph, pp = self.prev_pass_states(ctx, lora, scale, state) if prev_pass else (None, None)
        self._last_prev_states = (ph, pp)
        d_out, d_pre, infos = [], [], []
        try:
            for i in range(len(rows)):
                t_pair = None if th is None else (th[i], tp[i])
                dh, dpre, info = head_fn(i, hs[i], pres[i], t_pair)
                mx.eval(dh, dpre)
                hs[i] = pres[i] = None
                if th is not None:
                    th[i] = tp[i] = None
                if ph is not None:
                    ph[i] = pp[i] = None
                d_out.append(dh)
                d_pre.append(dpre)
                infos.append(info)
        finally:
            self._last_prev_states = (None, None)
        del hs, pres, th, tp, ph, pp
        p0_routes_ctx = ctx.pop("p0_routes", None) or {}
        pass_routes_ctx = ctx.pop("pass_routes", None) or {}
        pass_weights_ctx = ctx.pop("pass_weights", None) or {}
        row_telem = [
            build_row_router_telemetry(self.core, ctx.get("pass_routes_ent"), ctx.get("pass_cos"), rows[i], i)
            for i in range(len(rows))
        ] if ctx.get("pass_routes_ent") else [None] * len(rows)
        for _k in ("s0", "sel_p0", "s_prev", "sel_prev", "pass_routes_ent", "pass_cos"):
            ctx.pop(_k, None)
        mx.clear_cache()
        flips0 = block.STATS["route_flips_recompute"]
        per, lg = self._backward_rows(ctx, lora, scale, state, d_out, d_pre)
        if comp is not None:
            for i in range(len(rows)):
                per[i].setdefault(self.spec_kv_source, {})[T.COMP] = self._comp_grads(comp, state["comp_x"][i],
                                                                                       state["d_shared_kv"][i])
            self.last_d_shared_kv = state.pop("d_shared_kv")
        flips = block.STATS["route_flips_recompute"] - flips0
        n_exp = int(self.cfg.get("n_routed_experts", self.cfg.get("num_experts", 256)))
        out = []
        for i in range(len(rows)):
            rmask_i = infos[i].pop("_router_mask", None)
            r_drift_i = {}
            if p0_routes_ctx and pass_routes_ctx:
                p0_i = {L: v[i] for L, v in p0_routes_ctx.items()}
                pr_i = {p: {L: lv[i] for L, lv in pmap.items()} for p, pmap in pass_routes_ctx.items()}
                pw_i = {p: {L: lv[i] for L, lv in pmap.items()} for p, pmap in pass_weights_ctx.items()}
                r_drift_i = router_pass_stats(
                    p0_i, pr_i, pw_i, token_masks=[rmask_i], n_experts=n_exp
                )
                if collect_router_traces is not None:
                    collect_router_traces.append((p0_i, pr_i, pw_i, rmask_i))
            infos[i].update(route_flips_recompute=flips, loop_grads=self._loop_grads_np(lg[i]) if self.loop else {},
                            route_idx={L: np.array(v[i]).astype(np.int16) for L, v in routes.items()},
                            router_drift=r_drift_i,
                            router_telemetry_raw=row_telem[i])
            out.append((per[i], infos[i]))
        return out

    def rows_grads(self, rows, lora, scale, token_scale_fns):
        """Looped twin of Model.rows_grads (per-token NLL cotangents): [(LoRA grads, info)] per row."""
        def head_fn(i, h, pre, _teacher):
            r = rows[i]
            nll, nll_sum, dh, dpre, cot = row_head_tokens(h, pre, self.norm, self.cfg["rms_norm_eps"],
                                                          r["input_ids"], r["loss_start"], self.head,
                                                          token_scale_fns[i])
            return dh, dpre, {"logp": -nll, "nll_sum": nll_sum, "cot": cot}
        return self.rows_grads_fn(rows, lora, scale, head_fn)

    def row_grads(self, row, lora, scale, token_scale_fn):
        return self.rows_grads([row], lora, scale, [token_scale_fn])[0]

    def probe_router_telemetry(self, rows, lora=None, scale=2.0, *, max_passes=None) -> dict | None:
        """Forward-only per-pass MoE top-6 Jaccard overlap, router entropy, and angular cosine summary over `rows`."""
        if not rows or self.control or not self.stem:
            return None
        d_max = int(self.spec.passes if max_passes is None else max_passes)
        if d_max < 2:
            return None
        none = {L: {} for L in self.layers} if lora is None else lora
        keep_omega = self.loop_cd_omega
        self.loop_cd_omega = 0.0
        self._val_router_telemetry_raw = []
        try:
            self.final_states_multi(rows, none, scale, [d_max])
            return summarize_router_telemetry(self._val_router_telemetry_raw)
        finally:
            self._val_router_telemetry_raw = None
            self.loop_cd_omega = keep_omega

    def routing(self, row, lora, scale):
        raise NotImplementedError("the routing dump is not loop-aware")
