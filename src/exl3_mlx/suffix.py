"""Head + supervised-span NLL of the trainable suffix, ported from the spec (dsv41/suffix.py, dsv41/stq_pack.py
head_rows, dsv41/train_dpo.py sft_step at docs/SPEC_PIN; plan D12/D18/D19).

Head (D18): the STQ head (one bank, trunk codec) decoded per 128-aligned vocab chunk to the dense weight
  W^T [in, c] = hadamard128 over the input axis, then over the output axis, of M (fp32 matmul Hadamard: the spec's
  exact=False), times (suh[:, None] * svh[None, :]) (the product formed first), transposed and rounded ONCE to bf16
  -> [vocab, hidden] bf16 resident (~1.32 GB).
NLL (D12): rows loss_start-1 .. S-1 of the collapsed hidden (bf16) predict input_ids[loss_start:]; per row chunk
  (spec default 32): logits = bf16 GEMM with fp32 accumulation, rounded to bf16, widened to fp32; CE = logsumexp -
  logit[target] in fp32; chunk sums in fp32, added across chunks in float64.
Backward: p = softmax(logits) - onehot (fp32), dlogits = (p * scale) cast to bf16 (the astype VJP), dhidden =
  dlogits @ W (fp32 accumulation over the whole vocab, rounded once to bf16). D19: the spec differentiates each row's
  per-token MEAN, so scale = fp32(1/n) here; sft_weight and the 1/R mean over rows are applied by the caller to the
  fp32 adapter grads (never folded into this cotangent: a non-power-of-two factor changes the bf16 rounding).
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import stq
from .hc import final_collapse


def head_dense(path: str, trunk_dec, *, base: str = "head", rows=None, chunk: int = 8192) -> mx.array:
    """Dense bf16 head rows [a, b) (default all) of [vocab, hidden] from the STQ head in `path` (spec
    StqArchive.head_rows: 128-aligned vocab chunks; output columns are independent, so chunking is exact)."""
    g, k, nout, _ = stq.stq_banks(path, base)
    if g != 1:
        raise ValueError("head trellis must be one bank")
    a, b = (0, nout) if rows is None else (int(rows[0]), int(rows[1]))
    if not 0 <= a <= b <= nout:
        raise ValueError("invalid row range")
    tr, su, sv = stq.read_stq_linear(path, base, 0)
    packed = mx.array(tr)
    suh, svh = mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32))
    parts = []
    lo = a - a % 128
    while lo < b:
        hi = min(lo + chunk, nout)
        m = stq.decode(packed[:, lo // 16:hi // 16], trunk_dec).astype(mx.float32)  # [k, c]
        w = stq.hadamard128(m.T).T  # Hadamard over the input axis
        w = stq.hadamard128(w)  # then over the output axis
        w = (w * (suh[:, None] * svh[None, lo:hi])).T.astype(mx.bfloat16)  # [c, k]
        parts.append(w[max(a, lo) - lo:min(b, hi) - lo])
        mx.eval(parts[-1])
        del m, w
        lo = hi
    return mx.concatenate(parts, axis=0)


def _chunk_logits(x_bf16, head):
    return (x_bf16 @ head.T).astype(mx.float32)  # bf16 GEMM, fp32 accumulation, bf16 result widened


def chunked_nll(hidden, head, targets, *, chunk: int = 32) -> float:
    """Sum over rows of -log softmax(hidden @ head^T)[target] (float64 Python float). hidden [n, D] bf16."""
    total = 0.0
    t_all = mx.array(np.asarray(targets, np.int32))
    for r0 in range(0, hidden.shape[0], chunk):
        logits = _chunk_logits(hidden[r0:r0 + chunk], head)
        t = t_all[r0:r0 + chunk]
        nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, t[:, None], axis=-1)[:, 0]
        total += float(nll.sum().item())
    return total


def chunked_nll_tokens(hidden, head, targets, *, chunk: int = 32):
    """Per-token NLL (fp32 [n]) and their sum (float64 of fp32 chunk sums, as chunked_nll)."""
    t_all = mx.array(np.asarray(targets, np.int32))
    parts, total = [], 0.0
    for r0 in range(0, hidden.shape[0], chunk):
        logits = _chunk_logits(hidden[r0:r0 + chunk], head)
        t = t_all[r0:r0 + chunk]
        nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, t[:, None], axis=-1)[:, 0]
        mx.eval(nll)
        parts.append(nll)
        total += float(nll.sum().item())
    return mx.concatenate(parts), total


def chunked_nll_backward(hidden, head, targets, scale, *, chunk: int = 32):
    """d(sum_t scale_t * nll_t)/d hidden in hidden.dtype (recomputes each chunk's logits). scale: a scalar (the spec's
    d(mean)/d(sum) = fp32(1/n)) or a per-token fp32 vector [n] (token-weighted objectives, e.g. round-0 GAW)."""
    t_all = mx.array(np.asarray(targets, np.int32))
    vec = np.ndim(scale) > 0
    s_all = mx.array(np.asarray(scale, np.float32)) if vec else mx.array(scale, dtype=mx.float32)
    parts = []
    for r0 in range(0, hidden.shape[0], chunk):
        logits = _chunk_logits(hidden[r0:r0 + chunk], head)
        t = t_all[r0:r0 + chunk]
        p = mx.softmax(logits, axis=-1, precise=True)
        p = p - (mx.arange(logits.shape[-1])[None, :] == t[:, None]).astype(mx.float32)
        s = s_all[r0:r0 + chunk, None] if vec else s_all
        dlogits = (p * s).astype(hidden.dtype)
        parts.append((dlogits @ head).astype(hidden.dtype))
        mx.eval(parts[-1])
    return mx.concatenate(parts, axis=0)


def row_head(h, pre, norm_weight, eps, input_ids, loss_start, head, *, chunk: int = 32, grad_scale=None):
    """One row's head pass. h [S, hc, D] / pre: the layer-39 streams (S = len(input_ids) - 1). Returns
    (nll_sum float64, n, d h, d pre) where the grads are of the row's per-token MEAN NLL (scale fp32(1/n)), or of
    grad_scale * nll_sum when given (the parity refs differentiate the sum: grad_scale=1.0)."""
    ids = [int(t) for t in input_ids]
    s_len = len(ids) - 1
    if not 1 <= loss_start <= s_len or h.shape[0] != s_len:
        raise ValueError("invalid supervised span or stream length")
    n = len(ids) - loss_start
    targets = ids[loss_start:]
    hidden = final_collapse(h, pre, norm_weight, eps)
    rows = hidden[loss_start - 1:s_len]
    nll = chunked_nll(rows, head, targets, chunk=chunk)
    scale = float(np.float32(1.0 / n)) if grad_scale is None else float(grad_scale)
    drows = chunked_nll_backward(rows, head, targets, scale, chunk=chunk)
    dhidden = mx.concatenate([mx.zeros((loss_start - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: final_collapse(a, b, norm_weight, eps), [h, pre], [dhidden])
    return nll, n, dh, dpre


def row_head_tokens(h, pre, norm_weight, eps, input_ids, loss_start, head, token_scale_fn, *, chunk: int = 128):
    """Token-weighted head pass: forward the per-token NLL over the supervised span, ask token_scale_fn(nll fp32 numpy
    [n]) for the per-token cotangent of each NLL_t (fp32 [n], no gradient through it), then backward. Returns
    (nll per token numpy fp32, nll_sum float64, d h, d pre, scale)."""
    ids = [int(t) for t in input_ids]
    s_len = len(ids) - 1
    if not 1 <= loss_start <= s_len or h.shape[0] != s_len:
        raise ValueError("invalid supervised span or stream length")
    targets = ids[loss_start:]
    hidden = final_collapse(h, pre, norm_weight, eps)
    rows = hidden[loss_start - 1:s_len]
    nll, total = chunked_nll_tokens(rows, head, targets, chunk=chunk)
    nll_np = np.array(nll, np.float32)
    scale = np.asarray(token_scale_fn(nll_np), np.float32)
    if scale.shape != nll_np.shape:
        raise ValueError("token scale must be one fp32 value per supervised token")
    if not np.any(scale):
        return nll_np, total, mx.zeros_like(h), mx.zeros_like(pre), scale
    drows = chunked_nll_backward(rows, head, targets, scale, chunk=chunk)
    dhidden = mx.concatenate([mx.zeros((loss_start - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: final_collapse(a, b, norm_weight, eps), [h, pre], [dhidden])
    return nll_np, total, dh, dpre, scale
