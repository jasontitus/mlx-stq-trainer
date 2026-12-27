"""Torch ports of the looped core's per-token ops, op for op with exl3_mlx/loop.py (the trainer is the reference):

    entry_apply   the workspace entry of pass p >= 1, per hyper-connection stream, fp32 inside, rounded once
    loop_cd       LoopCD-Hidden (inference only): final + omega * (final - ref), RMS-matched to final, rounded once
    lora_delta    a LoRA site's addend, scale * (x @ a) @ b in fp32 (the caller adds it to the base output in fp32 and
                  rounds once, as block.lora_apply does)

Every matmul here runs in true fp32: TF32 is turned off around it, because a TF32 matmul is not the trainer's math.
"""
from __future__ import annotations

import contextlib
import math

import torch

ENTRY_EPS = 1e-6
ENTRY_TOKEN_CHUNK = 512


@contextlib.contextmanager
def true_fp32():
    """Disable TF32 for the matmuls inside (CUDA); a no-op on CPU."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply(anchor, s, gs, gm, a, b, *, delta_rms_match: bool = False):
    """anchor, s [S, hc, D] -> [S, hc, D] in anchor's dtype. gs, gm [hc, D]; a [2D, r]; b [r, D] (all fp32)."""
    af, sf = anchor.float(), s.float()
    ns, na = sf / _rms(sf), af / _rms(af)
    s_hat = ns * (_rms(af) / _rms(ns))
    with true_fp32():
        delta = (torch.cat([ns, na], dim=-1) @ a) @ b
    gm_term = torch.tanh(gm) * rms_match(delta, af) if delta_rms_match else gm * delta
    out = af + torch.tanh(gs) * (s_hat - af) + gm_term
    return out.to(anchor.dtype)


def entry_forward(anchor, s, e, *, zero: bool, chunk: int = ENTRY_TOKEN_CHUNK, delta_rms_match: bool = False):
    """Token-chunked entry. zero=True (gs == gm == 0) returns the anchor itself, exactly as the trainer does."""
    if zero:
        return anchor
    if anchor.shape[0] <= chunk:
        return entry_apply(anchor, s, e["gs"], e["gm"], e["a"], e["b"], delta_rms_match=delta_rms_match)
    return torch.cat([entry_apply(anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], e["gm"], e["a"], e["b"],
                                  delta_rms_match=delta_rms_match)
                      for c0 in range(0, anchor.shape[0], chunk)], dim=0)


def rms_match(src, ref):
    return src * (_rms(ref) / _rms(src))


def loop_cd(final, ref, omega: float):
    mf, rf = final.float(), ref.float()
    return rms_match(mf + float(omega) * (mf - rf), mf).to(final.dtype)


def loop_cd_pass(omega: float, ref: str, passes: int):
    """The pass (from 0) LoopCD extrapolates from: 0 ("first") or passes - 2 ("prev"); None when off."""
    if ref not in ("first", "prev"):
        raise ValueError(f"loop_cd_ref {ref!r}: first | prev")
    w = float(omega)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(f"loop_cd_omega must be finite and >= 0, got {omega!r}")
    if w == 0.0 or int(passes) < 2:
        return None
    return 0 if ref == "first" else int(passes) - 2


def lora_delta(x, a, b, scale: float):
    """scale * (x @ a) @ b in fp32, x in any dtype; a [in, r], b [r, out] fp32."""
    with true_fp32():
        return float(scale) * ((x.float() @ a) @ b)


# ---- the trainer's fp8 activation round trip (exl3_mlx/act_quant.py, kind "fp8": e4m3, groups of 32, UE8M0 scale),
# bit-exact: exponents from the IEEE bits, round-half-even, saturating at 448. The wo_a LoRA reads this, not bf16.
def _pow2(e):
    return ((e.to(torch.int32) + 127) << 23).view(torch.float32)


def round_e4m3(x):
    a = torch.clamp(x.abs(), max=448.0)
    e = ((a.view(torch.int32) >> 23) & 255) - 127
    e = torch.clamp(e - 3, min=-9)
    return torch.sign(x) * torch.round(a * _pow2(-e)) * _pow2(e)


def _ceil_log2(v):
    bits = v.to(torch.float32).view(torch.int32)
    e = ((bits >> 23) & 255) - 127
    return e + ((bits & 0x7FFFFF) != 0).to(torch.int32)


def fake_fp8_g32(x):
    """x [..., D] (D % 32 == 0) -> the fp8 e4m3 g32 UE8M0 round trip, in x's dtype."""
    if x.shape[-1] % 32:
        raise ValueError(f"fp8 g32 round trip needs the last dim divisible by 32, got {x.shape[-1]}")
    v = x.to(torch.float32).reshape(-1, 32)
    amax = v.abs().amax(dim=-1, keepdim=True)
    scale = _pow2(_ceil_log2(torch.clamp(amax, min=1e-4) / 448.0))
    return (round_e4m3(v / scale) * scale).reshape(x.shape).to(x.dtype)
