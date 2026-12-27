"""Bit-exact PyTorch math and weight loading for DeepSeek-V4.1 stem loop adapters.

Matches `exl3_mlx/loop.py` (`entry_apply`, `loop_cd`, `anchor_only_loop`, `LoopSpec`)
and `tools/loop_export_sushi.py` (`sushi-dsv41-loop-v1` & `exl3-mlx-dsv41-loop-v1`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

ENTRY_EPS: float = 1e-6


def _rms(x: torch.Tensor) -> torch.Tensor:
    """RMS along last dimension in fp32 with epsilon=1e-6."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
    delta_rms_match: bool = False,
) -> torch.Tensor:
    """WorkspaceEntry per hyper-connection stream.

    Args:
        anchor: `[T, hc, D]` (typically bf16)
        s: `[T, hc, D]` (previous pass core output)
        gs, gm: `[hc, D]` fp32
        a: `[2*D, r]` fp32
        b: `[r, D]` fp32
        zero_short_circuit: When True (offline/test only), check `count_nonzero` on
            `gs`/`gm`. Hot runtime callers should check precomputed `ew.is_zero`
            instead to avoid GPU->CPU syncs.
        delta_rms_match: When True, scales `delta` to `anchor` stream RMS and gates by `tanh(gm)`.

    Returns:
        `[T, hc, D]` in `anchor.dtype` (fp32 internally, rounded once).
    """
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor.shape}")
    if zero_short_circuit and torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0:
        return anchor

    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = _rms(af)
    rms_sf = _rms(sf)
    ns = sf / rms_sf
    na = af / rms_af
    s_hat = ns * (rms_af / _rms(ns))
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, a), b)
    if delta_rms_match:
        gm_term = torch.tanh(gm) * (delta * (rms_af / _rms(delta)))
    else:
        gm_term = gm * delta
    out = af + torch.tanh(gs) * (s_hat - af) + gm_term
    return out.to(anchor.dtype)


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
) -> torch.Tensor:
    """LoopCD-Hidden (arXiv:2610.02185), exact match to `exl3_mlx.loop.loop_cd`.

    Pushes `final` further from `ref` in fp32 and matches per-(token, stream) RMS
    back to `final`, rounding once to `final.dtype`.
    """
    if omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_rms(mf) / _rms(pushed))
    return out.to(final.dtype)


def loop_cd_per_token(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: torch.Tensor | float,
) -> torch.Tensor:
    """Per-token LoopCD-Hidden supporting mixed batches & dynamic depth/omega.

    Args:
        final: `[T, hc, D]` final selected core output per token.
        ref: `[T, hc, D]` reference pass output per token (`s_prev` or `s_first`).
        omega: Scalar float or `[T]` / `[T, 1, 1]` per-token contrast weight.

    Tokens with `omega == 0.0` return `final` bitwise-identically (via `torch.where`,
    zero host-device syncs, 100% CUDA-graph capture safe).
    """
    if isinstance(omega, (int, float)):
        return loop_cd(final, ref, float(omega))
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    if final.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {final.shape}")
    if omega.ndim == 1:
        if omega.shape[0] != final.shape[0]:
            raise ValueError(f"omega len {omega.shape[0]} != T {final.shape[0]}")
        w = omega.to(device=final.device, dtype=torch.float32).view(-1, 1, 1)
    elif omega.ndim == 3 and omega.shape[0] == final.shape[0]:
        w = omega.to(device=final.device, dtype=torch.float32)
    else:
        raise ValueError(f"unsupported omega shape {tuple(omega.shape)} for T={final.shape[0]}")

    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    pushed = mf + w * (mf - rf)
    out = (pushed * (_rms(mf) / _rms(pushed))).to(final.dtype)
    return torch.where(w == 0.0, final, out)


def dequant_block32_fp8_ue8m0(
    weight: torch.Tensor,
    scale_ue8m0: torch.Tensor,
    *,
    block_size: int = 32,
) -> torch.Tensor:
    """Dequantize a 2D block-32 FP8 weight with UE8M0 uint8 exponents to FP32.

    Matches `vllm.models.deepseek_v4_1.tilelang.gemm.fp8w_bf16_gemm_cast` (lines 1176-1182):
    `scale = reinterpret((uint32(exp) << 23), float32)` = `2**(exp - 127)` (`0.0` if `exp == 0`).
    """
    if weight.ndim != 2 or scale_ue8m0.ndim != 2:
        raise ValueError(
            f"expected 2D weight & scale, got weight={tuple(weight.shape)}, scale={tuple(scale_ue8m0.shape)}"
        )
    rows, cols = weight.shape
    if rows % block_size != 0 or cols % block_size != 0:
        raise ValueError(
            f"weight shape {tuple(weight.shape)} must be divisible by block_size={block_size}"
        )
    exp_shape = (rows // block_size, cols // block_size)
    if tuple(scale_ue8m0.shape) != exp_shape:
        raise ValueError(
            f"scale shape {tuple(scale_ue8m0.shape)} != expected {exp_shape} for weight {tuple(weight.shape)}"
        )
    w_f32 = weight.to(torch.float32).view(rows // block_size, block_size, cols // block_size, block_size)
    # Exact IEEE-754 power-of-two scale from UE8M0 byte (exp << 23 -> float32)
    sf_f32 = torch.bitwise_left_shift(scale_ue8m0.to(torch.int32), 23).view(torch.float32)
    return (w_f32 * sf_f32[:, None, :, None]).reshape(rows, cols)


def fold_wo_a_into_wo_b_lora(
    wo_a_weight: torch.Tensor,
    wo_a_scale_ue8m0: torch.Tensor | None,
    wo_b_lora_a: torch.Tensor,
    *,
    groups: int,
    rank_width: int,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Algebraically fold frozen grouped `WO-A` into `wo_b` LoRA-A when `lora.wo_a is None`.

    For local attention output `o: [T, groups, group_width]` and frozen grouped `WO-A`:
        `z_g = o_g @ W_wo_a[g]^T` (`[T, rank_width]`), `z = concat_g(z_g)` (`[T, groups * rank_width]`)
        `z @ A_wo_b = sum_g o_g @ (W_wo_a[g]^T @ A_wo_b[g]) = o.view(T, -1) @ M`
    where `M = concat_g(W_wo_a[g]^T @ A_wo_b[g])` has shape `[groups * group_width, r]`
    (e.g. `[8192, 16]` = 256 KB in BF16 on TP4).

    This allows `_LoopedWOProjection` to route 100% through stock fused `TileLangWOProjection`
    (`self.inner(o, out)`) with ZERO MXFP8->FP32->BF16 dequant, ZERO UE8M0 shifts, and ZERO
    `pdl.per_token_cast` recast while applying `lora.wo_b` directly on `o.view(rows, -1)`.
    """
    if groups <= 0 or rank_width <= 0:
        raise ValueError(f"groups ({groups}) and rank_width ({rank_width}) must be > 0")
    cols = groups * rank_width
    if wo_a_weight.ndim != 2 or wo_a_weight.shape[0] != cols:
        raise ValueError(
            f"wo_a_weight shape {tuple(wo_a_weight.shape)} inconsistent with groups*rank_width={cols}"
        )
    if wo_b_lora_a.ndim != 2 or wo_b_lora_a.shape[0] != cols:
        raise ValueError(
            f"wo_b_lora_a shape {tuple(wo_b_lora_a.shape)} inconsistent with groups*rank_width={cols}"
        )
    group_width = wo_a_weight.shape[1]
    lora_rank = wo_b_lora_a.shape[1]
    if wo_a_scale_ue8m0 is not None:
        w_f32 = dequant_block32_fp8_ue8m0(wo_a_weight, wo_a_scale_ue8m0)
    else:
        w_f32 = wo_a_weight.to(torch.float32)

    w_g = w_f32.view(groups, rank_width, group_width)  # [G, rank_width, group_width]
    a_g = wo_b_lora_a.to(device=w_f32.device, dtype=torch.float32).view(groups, rank_width, lora_rank)
    # M_g = W_g^T @ A_g : [G, group_width, lora_rank]
    m_g = torch.bmm(w_g.transpose(1, 2), a_g)
    target_dtype = wo_b_lora_a.dtype if out_dtype is None else out_dtype
    return m_g.reshape(groups * group_width, lora_rank).to(device=wo_b_lora_a.device, dtype=target_dtype).contiguous()


SWA_RECORD_BYTES: int = 528


def copy_swa_cache_slots(
    src_cache: torch.Tensor,
    dst_cache: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    *,
    page_size: int,
    record_bytes: int = SWA_RECORD_BYTES,
) -> None:
    """Copy already-quantized SWA KV records from `src_cache[src_slots]` to `dst_cache[dst_slots]`.

    Matches `vllm/models/deepseek_v4_1/tilelang/cache_writer.py:242-252`:
      - Handles 2D byte-packed pages `[num_pages, page_bytes]` (`page_bytes >= page_size * record_bytes`)
        and 3D paged caches `[num_pages, page_size, record_bytes]` (any element dtype).
      - Skips negative or out-of-range padding slots (`slot < 0` or `slot >= num_pages * page_size`).
      - In eager mode (including `halt_early_exit`), uses exact filtered `index_copy_` (zero slot-0
        aliasing even if slot 0 is valid). During CUDA graph capture, uses branchless `torch.where`
        redirecting invalid padding slots to reserved null slot 0 (zero GPU->CPU sync).
    """
    if src_slots.numel() == 0 or src_cache.numel() == 0 or dst_cache.numel() == 0:
        return
    if src_slots.shape[0] != dst_slots.shape[0]:
        raise ValueError(f"src_slots len {src_slots.shape[0]} != dst_slots len {dst_slots.shape[0]}")

    if (
        src_cache.ndim >= 4
        and dst_cache.ndim == src_cache.ndim
        and src_cache.shape[0] == 2
        and dst_cache.shape[0] == 2
        and src_cache.shape[2] == page_size
        and (src_cache.ndim >= 5 or src_cache.shape[1] != page_size)
    ):
        for plane in range(2):
            copy_swa_cache_slots(
                src_cache[plane],
                dst_cache[plane],
                src_slots,
                dst_slots,
                page_size=page_size,
                record_bytes=record_bytes,
            )
        return

    def _as_records(buf: torch.Tensor) -> torch.Tensor:
        if buf.ndim == 2:
            u8 = buf.view(torch.uint8)
            needed = page_size * record_bytes
            if u8.shape[1] < needed:
                raise ValueError(
                    f"SWA cache page_bytes={u8.shape[1]} < page_size*record_bytes={needed}"
                )
            # Zero-copy strided 3D view [num_pages, page_size, record_bytes] even when
            # page_bytes > needed or stride(0) > needed (hybrid KV pool alignment padding).
            return u8[:, :needed].unflatten(1, (page_size, record_bytes))
        if buf.ndim >= 3:
            if buf.shape[1] != page_size:
                raise ValueError(f"SWA cache dim 1 ({buf.shape[1]}) != page_size ({page_size})")
            return buf
        raise ValueError(f"unsupported SWA cache shape {tuple(buf.shape)}")

    src_rec = _as_records(src_cache)
    dst_rec = _as_records(dst_cache)
    if src_rec.shape[2:] != dst_rec.shape[2:]:
        raise ValueError(
            f"SWA cache record shape mismatch: {tuple(src_rec.shape[2:])} vs {tuple(dst_rec.shape[2:])}"
        )
    n_src = src_rec.shape[0] * page_size
    n_dst = dst_rec.shape[0] * page_size

    s_idx = src_slots.to(dtype=torch.int64, device=src_rec.device)
    d_idx = dst_slots.to(dtype=torch.int64, device=dst_rec.device)
    valid = (s_idx >= 0) & (s_idx < n_src) & (d_idx >= 0) & (d_idx < n_dst)

    is_capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if not is_capturing:
        v_s = s_idx[valid]
        if v_s.numel() == 0:
            return
        v_d = d_idx[valid]
        # Direct strided index_put_ guarantees in-place mutation of `dst_cache` for any inner strides!
        dst_rec[v_d // page_size, v_d % page_size] = src_rec[v_s // page_size, v_s % page_size]
        return

    # CUDA graph capture: branchless, zero host sync (block 0 / slot 0 is vLLM's reserved null block).
    zeros = torch.zeros_like(s_idx)
    s_safe = torch.where(valid, s_idx, zeros)
    d_safe = torch.where(valid, d_idx, zeros)
    s_p, s_o = s_safe // page_size, s_safe % page_size
    d_p, d_o = d_safe // page_size, d_safe % page_size
    gathered_src = src_rec[s_p, s_o]
    gathered_dst = dst_rec[d_p, d_o]
    valid_mask = valid.view(-1, *([1] * (dst_rec.ndim - 2)))
    blended = torch.where(valid_mask, gathered_src, gathered_dst)
    dst_rec[d_p, d_o] = blended


def lora_delta(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute `(scale * ((x_f32 @ a) @ b)).to(out_dtype)` with fp32 intermediates.

    `a`: `[in_dim, r]` fp32, `b`: `[r, out_dim]` fp32.
    """
    z = torch.matmul(torch.matmul(x.to(torch.float32), a), b)
    return (z * float(scale)).to(out_dtype)


def grouped_wo_a_lora_delta(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Grouped `wo_a` LoRA delta over local attention head groups (fp32 reference).

    Args:
        x_groups: `[T, G_local, group_in]` (bf16 inverse-rotated attention outputs)
        a_groups: `[G_local, group_in, r]` fp32
        b_groups: `[G_local, r, group_out]` fp32
    Returns:
        `[T, G_local, group_out]` in `out_dtype`.
    """
    xf = x_groups.to(torch.float32)
    xt = xf.transpose(0, 1)                 # [G_local, T, group_in]
    mid = torch.bmm(xt, a_groups)           # [G_local, T, r]
    out = torch.bmm(mid, b_groups)          # [G_local, T, group_out]
    return (out.transpose(0, 1) * float(scale)).to(out_dtype)


def lora_addmm(
    base: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b_scaled: torch.Tensor,
    *,
    lora_round: str = "trainer",
) -> torch.Tensor:
    """Fast Tensor-Core `base + (x @ a) @ b_scaled` with pre-folded scale, zero `.clone()`, and zero fp32 casts.

    When `base`, `x`, and `(a, b_scaled)` share `bfloat16` on GPU (the default serving path), executes in just 2
    cuBLASLt BF16 Tensor-Core GEMMs (`mm` + `addmm` with FP32 internal accumulation) instead of 6–13 FP32/cast/copy kernels.
    """
    out_dim = b_scaled.shape[1]
    if base.shape[-1] != out_dim or base.shape[:-1] != x.shape[:-1]:
        raise ValueError(
            f"lora_addmm shape mismatch: base={tuple(base.shape)}, x={tuple(x.shape)}, out_dim={out_dim}"
        )
    if base.numel() == 0 or a.shape[1] == 0:
        return base
    x_in = x if x.dtype == a.dtype else x.to(a.dtype)
    x_2d = x_in.reshape(-1, a.shape[0])
    if not (
        x_2d.is_contiguous()
        or (x_2d.stride(-1) == 1 and (x_2d.shape[0] <= 1 or x_2d.stride(0) >= x_2d.shape[1]))
    ):
        x_2d = x_2d.contiguous()
    mid = torch.mm(x_2d, a)
    if base.device.type != "cpu" and base.dtype == a.dtype and base.is_contiguous():
        return torch.addmm(base.view(-1, out_dim), mid, b_scaled).view(base.shape)
    delta = torch.mm(mid, b_scaled).view(base.shape)
    if delta.dtype == base.dtype:
        return base + delta
    if lora_round == "sushi":
        return base + delta.to(base.dtype)
    return (base.to(torch.float32) + delta.to(torch.float32)).to(base.dtype)


def lora_mm_pair(
    x: torch.Tensor,
    a: torch.Tensor,
    b_scaled: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast Tensor-Core `(x @ a) @ b_scaled` for RowParallel sites requiring TP all-reduce before residual add."""
    if x.numel() == 0:
        return x.new_zeros((*x.shape[:-1], b_scaled.shape[1]), dtype=out_dtype)
    x_in = x if x.dtype == a.dtype else x.to(a.dtype)
    d = torch.mm(torch.mm(x_in.reshape(-1, a.shape[0]), a), b_scaled).view(*x.shape[:-1], b_scaled.shape[1])
    return d if d.dtype == out_dtype else d.to(out_dtype)


def lora_addmm_masked(
    base: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b_scaled: torch.Tensor,
    row_mask: torch.Tensor | None,
    *,
    lora_round: str = "trainer",
) -> torch.Tensor:
    """`lora_addmm` with optional per-token `[T]` float/bool mask for mixed-batch coda gating.

    When `row_mask is None`, dispatches straight to `lora_addmm` with zero overhead.
    When `row_mask` is provided, tokens with `row_mask[t] == 0` receive exact zero delta
    (`base[t]` preserved bitwise without host branches, CUDA-graph safe).
    """
    if row_mask is None:
        return lora_addmm(base, x, a, b_scaled, lora_round=lora_round)
    if base.numel() == 0 or a.shape[1] == 0:
        return base
    rows = base.shape[0]
    if a.dtype != base.dtype and lora_round == "trainer":
        m = row_mask[:rows].to(device=base.device, dtype=torch.float32).view(rows, *([1] * (base.ndim - 1)))
        delta_f32 = lora_mm_pair(x, a, b_scaled, torch.float32) * m
        return torch.where(m == 0.0, base, (base.to(torch.float32) + delta_f32).to(base.dtype))
    m = row_mask[:rows].to(device=base.device, dtype=base.dtype).view(rows, *([1] * (base.ndim - 1)))
    delta = lora_mm_pair(x, a, b_scaled, base.dtype) * m
    return base + delta


def grouped_wo_a_lora_add(
    z: torch.Tensor,
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_scaled_groups: torch.Tensor,
    *,
    lora_round: str = "trainer",
) -> torch.Tensor:
    """Fast Tensor-Core `z + bmm(bmm(x_groups^T, a_groups), b_scaled_groups)^T` with pre-folded scale."""
    if z.numel() == 0:
        return z
    xg = x_groups if x_groups.dtype == a_groups.dtype else x_groups.to(a_groups.dtype)
    mid = torch.bmm(xg.transpose(0, 1), a_groups)
    d = torch.bmm(mid, b_scaled_groups).transpose(0, 1)
    if d.dtype == z.dtype or lora_round == "sushi":
        return z + (d if d.dtype == z.dtype else d.to(z.dtype))
    return (z.to(torch.float32) + d.to(torch.float32)).to(z.dtype)


def pad_and_slice_column(
    b: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
    partition_sizes: list[int] | tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Zero-pad `b: [r, out_total]` to total partition width then slice rank's shard."""
    sizes = [int(s) for s in partition_sizes] if partition_sizes is not None else [int(partition_size)] * tp_size
    if len(sizes) != tp_size:
        raise ValueError(f"partition_sizes len {len(sizes)} != tp_size {tp_size}")
    total_padded = sum(sizes)
    if b.shape[1] > total_padded:
        raise ValueError(
            f"column LoRA B out_dim={b.shape[1]} exceeds sum(partition_sizes)={total_padded}"
        )
    if b.shape[1] < total_padded:
        pad = b.new_zeros((b.shape[0], total_padded - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    start = sum(sizes[:tp_rank])
    width = sizes[tp_rank]
    return b[:, start : start + width].contiguous()


def pad_and_slice_row(
    a: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
    partition_sizes: list[int] | tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Zero-pad `a: [in_total, r]` to total partition width then slice rank's shard."""
    sizes = [int(s) for s in partition_sizes] if partition_sizes is not None else [int(partition_size)] * tp_size
    if len(sizes) != tp_size:
        raise ValueError(f"partition_sizes len {len(sizes)} != tp_size {tp_size}")
    total_padded = sum(sizes)
    if a.shape[0] > total_padded:
        raise ValueError(
            f"row LoRA A in_dim={a.shape[0]} exceeds sum(partition_sizes)={total_padded}"
        )
    if a.shape[0] < total_padded:
        pad = a.new_zeros((total_padded - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    start = sum(sizes[:tp_rank])
    width = sizes[tp_rank]
    return a[start : start + width, :].contiguous()


@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor  # [hc, D] fp32
    gm: torch.Tensor  # [hc, D] fp32
    a: torch.Tensor   # [2*D, r] fp32
    b: torch.Tensor   # [r, D] fp32
    is_zero: bool
    horizon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    _resolved: dict[int, tuple[torch.Tensor, torch.Tensor, bool]] = field(
        default_factory=dict, init=False, repr=False
    )
    _gs_by_rem: torch.Tensor | None = field(default=None, init=False, repr=False)
    _gm_by_rem: torch.Tensor | None = field(default=None, init=False, repr=False)
    _all_zero: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        resolved: dict[int, tuple[torch.Tensor, torch.Tensor, bool]] = {}
        for rem, (h_gs, h_gm) in self.horizon.items():
            gs_tot = (self.gs + h_gs).contiguous()
            gm_tot = (self.gm + h_gm).contiguous()
            z = bool(torch.count_nonzero(gs_tot) == 0 and torch.count_nonzero(gm_tot) == 0)
            resolved[int(rem)] = (gs_tot, gm_tot, z)
        self._resolved = resolved
        if resolved:
            max_rem = max(resolved)
            fallback = resolved.get(0, (self.gs, self.gm, self.is_zero))
            gs_stack = [resolved.get(r, fallback)[0] for r in range(max_rem + 1)]
            gm_stack = [resolved.get(r, fallback)[1] for r in range(max_rem + 1)]
            self._gs_by_rem = torch.stack(gs_stack, dim=0).contiguous()
            self._gm_by_rem = torch.stack(gm_stack, dim=0).contiguous()
            self._all_zero = bool(all(resolved.get(r, fallback)[2] for r in range(max_rem + 1)))
        else:
            self._gs_by_rem = None
            self._gm_by_rem = None
            self._all_zero = bool(self.is_zero)

    def gates_for_rem(self, rem: int | None = None) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return `(gs, gm, is_zero)` with pre-folded horizon conditioning for remaining passes `rem`."""
        if rem is not None and self._resolved:
            hit = self._resolved.get(int(rem))
            if hit is None:
                hit = self._resolved.get(0)
            if hit is not None:
                return hit
        return (self.gs, self.gm, self.is_zero)

    def gates_for_rem_tensor(
        self,
        rem_per_token: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Gather per-token `[T, hc, D]` horizon-conditioned `(gs, gm, is_zero)` without host branches."""
        if self._gs_by_rem is None or self._gm_by_rem is None:
            return (self.gs, self.gm, self.is_zero)
        max_rem = self._gs_by_rem.shape[0] - 1
        idx = torch.clamp(rem_per_token.to(device=self._gs_by_rem.device, dtype=torch.int64), 0, max_rem)
        return (
            self._gs_by_rem.index_select(0, idx),
            self._gm_by_rem.index_select(0, idx),
            self._all_zero,
        )

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        def _mv(t: torch.Tensor) -> torch.Tensor:
            # Copy out of file-backed safetensors mmap into anonymous RAM before H2D
            # (prevents GB10 64K-page unified-memory cudaMemcpyHtoD stall on mmap slices).
            return t.to(dtype=torch.float32).clone().contiguous().to(device=device)

        h_mv = {int(rem): (_mv(h_gs), _mv(h_gm)) for rem, (h_gs, h_gm) in self.horizon.items()}
        return WorkspaceEntryWeights(
            gs=_mv(self.gs),
            gm=_mv(self.gm),
            a=_mv(self.a),
            b=_mv(self.b),
            is_zero=self.is_zero,
            horizon=h_mv,
        )

    def anchor_only(self, *, delta_rms_match: bool = False) -> WorkspaceEntryWeights:
        """Exact match to `exl3_mlx.loop.anchor_only_loop`: zero `gs` and state-reading `a[:D]`
        (and zero `gm` when `delta_rms_match=True` to avoid scale-invariant RMS re-inflation)."""
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        gs_zero = torch.zeros_like(self.gs)
        gm_anc = torch.zeros_like(self.gm) if delta_rms_match else self.gm.clone()
        h_anc = {
            int(rem): (
                torch.zeros_like(h_gs),
                torch.zeros_like(h_gm) if delta_rms_match else h_gm.clone(),
            )
            for rem, (h_gs, h_gm) in self.horizon.items()
        }
        is_zero = True if delta_rms_match else bool(
            torch.count_nonzero(gm_anc) == 0
            and all(torch.count_nonzero(h_gm) == 0 for _, h_gm in h_anc.values())
        )
        return WorkspaceEntryWeights(
            gs=gs_zero,
            gm=gm_anc,
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
            horizon=h_anc,
        )


def resolve_entry_gates(
    entries: dict[int, WorkspaceEntryWeights],
    pass_idx: int,
    total_depth: int,
    trained_passes: int,
) -> tuple[WorkspaceEntryWeights, torch.Tensor, torch.Tensor, bool]:
    """Select pass `q` entry weights and pre-folded horizon gates `(gs, gm, is_zero)`."""
    q = min(int(pass_idx), max(1, int(trained_passes) - 1))
    ew = entries.get(q)
    if ew is None:
        ew = entries[max(entries)]
    rem = min(max(0, int(total_depth) - 1 - int(pass_idx)), max(0, int(trained_passes) - 1 - q))
    gs_eff, gm_eff, is_zero = ew.gates_for_rem(rem)
    return (ew, gs_eff, gm_eff, is_zero)


def resolve_entry_gates_per_token(
    entries: dict[int, WorkspaceEntryWeights],
    pass_idx: int,
    row_target_depth: torch.Tensor,
    trained_passes: int,
    n_tok: int,
) -> tuple[WorkspaceEntryWeights, torch.Tensor, torch.Tensor, bool]:
    """Select pass `q` entry weights and per-token `[n_tok, hc, D]` horizon gates for mixed-depth batches."""
    q = min(int(pass_idx), max(1, int(trained_passes) - 1))
    ew = entries.get(q)
    if ew is None:
        ew = entries[max(entries)]
    if ew._gs_by_rem is None:
        return (ew, ew.gs, ew.gm, ew.is_zero)
    max_cap = max(0, int(trained_passes) - 1 - q)
    rem_t = torch.clamp(row_target_depth[:n_tok] - 1 - int(pass_idx), min=0, max=max_cap)
    gs_eff, gm_eff, is_zero = ew.gates_for_rem_tensor(rem_t)
    return (ew, gs_eff, gm_eff, is_zero)


@dataclass
class LayerLoRA:
    """Per-layer LoRA tensors in trainer layout (`A: [in, r]`, `B: [r, out]`, fp32).

    `wo_a` stores stacked `[n_groups, 4096, r]` and `[n_groups, r, 1024]`.
    """

    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))

    def to(self, device: torch.device) -> LayerLoRA:
        def mv(pair: tuple[torch.Tensor, torch.Tensor] | None):
            if pair is None:
                return None
            return (
                pair[0].to(dtype=torch.float32).clone().contiguous().to(device=device),
                pair[1].to(dtype=torch.float32).clone().contiguous().to(device=device),
            )

        return LayerLoRA(
            wq_a=mv(self.wq_a),
            wq_b=mv(self.wq_b),
            wkv=mv(self.wkv),
            wo_a=mv(self.wo_a),
            wo_b=mv(self.wo_b),
            w1=mv(self.w1),
            w3=mv(self.w3),
            w2=mv(self.w2),
        )


@dataclass
class HaltHeadWeights:
    """Optional L35 per-token adaptive halting gate (`halt_head.safetensors`, ~10 KB).

    Evaluates `p_halt = sigmoid(gate(collapse(s_next)))` at the exit of recurrent core
    layer `core_end - 1` (L35) after each pass `p`. Designed to be 100% branchless and
    CUDA-graph-capture-safe (zero GPU->CPU syncs inside `halt_probs`).

    Supported tensor layouts in `halt_head.safetensors`:
      1. Linear gate (~10 KB BF16 / ~20 KB FP32):
         - `halt.weight`: `[D]` or `[P, D]` (per-pass projection)
         - `halt.bias`: `[1]` or `[P]`
      2. Tiny 2-layer MLP gate (optional future capacity):
         - `halt.w1`: `[D, r_h]` or `[P, D, r_h]`, `halt.b1`: `[r_h]` or `[P, r_h]`
         - `halt.w2`: `[r_h]` or `[r_h, 1]` or `[P, r_h]`, `halt.b2`: `[1]` or `[P]`
      Optional shared tensors (both layouts):
         - `halt.stream_weight`: `[hc]` (learned softmax stream weights when `collapse="learned"`)
         - `halt.norm_weight`: `[D]` (optional RMSNorm weight before gate projection)
    """

    kind: str  # "linear" or "mlp"
    hidden_size: int
    weight: torch.Tensor | None = None        # [D] or [P, D] fp32
    bias: torch.Tensor | None = None          # [1] or [P] fp32
    w1: torch.Tensor | None = None            # [D, r_h] or [P, D, r_h] fp32
    b1: torch.Tensor | None = None            # [r_h] or [P, r_h] fp32
    w2: torch.Tensor | None = None            # [r_h] or [P, r_h] fp32
    b2: torch.Tensor | None = None            # [1] or [P] fp32
    stream_weight: torch.Tensor | None = None  # [hc] fp32
    norm_weight: torch.Tensor | None = None    # [D] fp32
    collapse: str = "pre_mix"  # "pre_mix", "mean", or "learned"
    stream_softmax: bool = True
    unit_rms: bool = True
    default_threshold: float = 0.5
    min_depth: int = 1

    def to(self, device: torch.device) -> HaltHeadWeights:
        def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            return t.to(dtype=torch.float32).clone().contiguous().to(device=device)

        return HaltHeadWeights(
            kind=self.kind,
            hidden_size=self.hidden_size,
            weight=_mv(self.weight),
            bias=_mv(self.bias),
            w1=_mv(self.w1),
            b1=_mv(self.b1),
            w2=_mv(self.w2),
            b2=_mv(self.b2),
            stream_weight=_mv(self.stream_weight),
            norm_weight=_mv(self.norm_weight),
            collapse=self.collapse,
            stream_softmax=self.stream_softmax,
            unit_rms=self.unit_rms,
            default_threshold=self.default_threshold,
            min_depth=self.min_depth,
        )

    def _collapse_streams(
        self,
        s: torch.Tensor,
        pre_mix: torch.Tensor | None,
    ) -> torch.Tensor:
        sf = s.to(torch.float32)  # [T, hc, D]
        if self.collapse == "learned" and self.stream_weight is not None:
            w = self.stream_weight.to(device=sf.device, dtype=torch.float32)
            if self.stream_softmax:
                w = torch.softmax(w, dim=0)
            return torch.einsum("thd,h->td", sf, w)
        if self.collapse == "pre_mix" and pre_mix is not None:
            pm = pre_mix.to(device=sf.device, dtype=torch.float32)
            return (sf * pm.unsqueeze(-1)).sum(dim=1)
        return sf.mean(dim=1)

    def halt_logits(
        self,
        s: torch.Tensor,
        pre_mix: torch.Tensor | None = None,
        *,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        """Return per-token FP32 halt logits `[T]` for core output `s: [T, hc, D]`."""
        if s.ndim != 3 or s.shape[-1] != self.hidden_size:
            raise ValueError(
                f"HaltHead expected [T, hc, {self.hidden_size}], got {tuple(s.shape)}"
            )
        h = self._collapse_streams(s, pre_mix)  # [T, D] fp32
        if self.unit_rms:
            h = h / _rms(h)
        if self.norm_weight is not None:
            h = h * self.norm_weight.to(device=h.device, dtype=torch.float32)

        if self.kind == "linear":
            assert self.weight is not None and self.bias is not None
            if self.weight.ndim == 2:
                slot = min(max(pass_idx, 0), self.weight.shape[0] - 1)
                w = self.weight[slot]
                b = self.bias[min(slot, self.bias.numel() - 1)]
            else:
                w = self.weight
                b = self.bias.reshape(-1)[0]
            return torch.matmul(h, w) + b

        if self.kind == "mlp":
            assert self.w1 is not None and self.b1 is not None and self.w2 is not None and self.b2 is not None
            if self.w1.ndim == 3:
                slot = min(max(pass_idx, 0), self.w1.shape[0] - 1)
                w1, b1 = self.w1[slot], self.b1[slot]
                w2 = self.w2[min(slot, self.w2.shape[0] - 1)]
                b2 = self.b2[min(slot, self.b2.numel() - 1)]
            else:
                w1, b1, w2 = self.w1, self.b1, self.w2
                b2 = self.b2.reshape(-1)[0]
            hid = torch.nn.functional.silu(torch.matmul(h, w1) + b1)
            return torch.matmul(hid, w2.reshape(-1)) + b2

        raise ValueError(f"unsupported halt head kind {self.kind!r}")

    def halt_probs(
        self,
        s: torch.Tensor,
        pre_mix: torch.Tensor | None = None,
        *,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        """Return per-token FP32 halt probabilities `[T]` in `(0, 1)`."""
        return torch.sigmoid(self.halt_logits(s, pre_mix, pass_idx=pass_idx))


def _file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_finite(name: str, t: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name}: non-finite values in loaded tensor")
    return t


def load_halt_head(path: str | Path) -> HaltHeadWeights:
    """Load `halt_head.safetensors` (file or directory containing it + optional `halt_head.json`)."""
    p = Path(path)
    if p.is_dir():
        st_path = p / "halt_head.safetensors"
        meta_path = p / "halt_head.json"
    else:
        st_path = p
        meta_path = p.with_suffix(".json")
    if not st_path.is_file():
        raise FileNotFoundError(f"halt head safetensors not found: {st_path}")

    meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if "halt_sha256" in meta and _file_sha256(st_path) != meta["halt_sha256"]:
        raise ValueError(f"{st_path}: sha256 mismatch vs {meta_path}")
    tensors = load_safetensors(str(st_path))
    consumed: set[str] = set()

    def _pick(*names: str) -> torch.Tensor | None:
        for n in names:
            if n in tensors:
                consumed.add(n)
                return _require_finite(f"{st_path}:{n}", tensors[n].to(torch.float32))
        return None

    def _check_all_consumed() -> None:
        extra = sorted(set(tensors) - consumed)
        if extra:
            raise ValueError(f"{st_path}: unexpected unconsumed halt head tensor keys: {extra}")

    stream_w = _pick("halt.stream_weight", "halt.stream_w", "stream_w", "stream_weight")
    norm_w = _pick("halt.norm_weight", "norm_weight")
    collapse = str(meta.get("collapse", "learned" if stream_w is not None else "pre_mix"))
    if collapse not in ("pre_mix", "mean", "learned"):
        raise ValueError(f"invalid halt head collapse mode: {collapse!r}")
    if collapse == "learned" and stream_w is None:
        raise ValueError(f"{st_path}: halt head collapse='learned' requires stream_weight tensor")
    stream_softmax = bool(meta.get("stream_softmax", True))
    unit_rms = bool(meta.get("unit_rms", True))
    default_threshold = float(meta.get("threshold", meta.get("tau", 0.5)))
    min_depth = int(meta.get("min_depth", 1))

    w_lin = _pick("halt.weight", "halt.w_halt", "w_halt", "weight")
    w1 = _pick("halt.w1", "w1")
    if w_lin is not None and w1 is not None:
        raise ValueError(f"{st_path}: halt head cannot contain both linear and MLP weights")
    if w_lin is not None:
        if w_lin.ndim == 2 and w_lin.shape[0] == 1:
            w_lin = w_lin.squeeze(0)
        b_lin = _pick("halt.bias", "halt.b_halt", "b_halt", "bias")
        _check_all_consumed()
        if b_lin is None:
            b_lin = torch.zeros(
                (w_lin.shape[0],) if w_lin.ndim == 2 else (1,), dtype=torch.float32
            )
        hidden_size = int(w_lin.shape[-1])
        return HaltHeadWeights(
            kind="linear",
            hidden_size=hidden_size,
            weight=w_lin,
            bias=b_lin.reshape(-1),
            stream_weight=stream_w,
            norm_weight=norm_w,
            collapse=collapse,
            stream_softmax=stream_softmax,
            unit_rms=unit_rms,
            default_threshold=default_threshold,
            min_depth=min_depth,
        )
    if w1 is not None:
        w2 = _pick("halt.w2", "w2")
        if w2 is None:
            raise ValueError(f"{st_path}: MLP halt head has w1 but missing w2")
        b1 = _pick("halt.b1", "b1")
        b2 = _pick("halt.b2", "b2")
        _check_all_consumed()
        if w2.ndim >= 2 and w2.shape[-1] == 1:
            w2 = w2.squeeze(-1)
        if b1 is None:
            b1 = torch.zeros(w1.shape[:-2] + (w1.shape[-1],), dtype=torch.float32)
        if b2 is None:
            b2 = torch.zeros((w1.shape[0],) if w1.ndim == 3 else (1,), dtype=torch.float32)
        hidden_size = int(w1.shape[-2])
        return HaltHeadWeights(
            kind="mlp",
            hidden_size=hidden_size,
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2.reshape(-1),
            stream_weight=stream_w,
            norm_weight=norm_w,
            collapse=collapse,
            stream_softmax=stream_softmax,
            unit_rms=unit_rms,
            default_threshold=default_threshold,
            min_depth=min_depth,
        )
    raise ValueError(
        f"{st_path}: expected linear ('halt.weight') or MLP ('halt.w1'/'halt.w2') keys, "
        f"found {sorted(tensors.keys())}"
    )


@dataclass
class LoopAdapterBundle:
    core_start: int
    core_end: int  # exclusive
    passes: int    # trained pass count (entries 1..passes-1)
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, WorkspaceEntryWeights]  # keys: 1 .. passes-1
    core_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
    coda_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
    delta_rms_match: bool = False
    halt_head: HaltHeadWeights | None = None
    horizon_cond: bool = False
    lora_round: str = "trainer"

    def has_any_wo_a_lora(self) -> bool:
        """Return True iff any core or coda layer carries `wo_a` LoRA weights."""
        return any(
            ll.wo_a is not None
            for ll in (*self.core_lora.values(), *self.coda_lora.values())
        )

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        """Clamp `pass_idx >= passes` to `passes - 1` (depth extrapolation)."""
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.passes - 1)
        return self.entries[slot]

    def zeroed(self) -> LoopAdapterBundle:
        """Return a bitwise-identity zero-gate + zero-LoRA-B copy for verification."""
        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
            )
            for q, e in self.entries.items()
        }

        def z_layer(ll: LayerLoRA) -> LayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            return LayerLoRA(
                wq_a=zp(ll.wq_a),
                wq_b=zp(ll.wq_b),
                wkv=zp(ll.wkv),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w1=zp(ll.w1),
                w3=zp(ll.w3),
                w2=zp(ll.w2),
            )

        return LoopAdapterBundle(
            core_start=self.core_start,
            core_end=self.core_end,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            control=self.control,
            entries=z_entries,
            core_lora={L: z_layer(v) for L, v in self.core_lora.items()},
            coda_lora={L: z_layer(v) for L, v in self.coda_lora.items()},
            delta_rms_match=self.delta_rms_match,
            halt_head=None,
            horizon_cond=False,
            lora_round=self.lora_round,
        )


def _extract_layer_lora_from_loop_tensors(
    tensors: dict[str, torch.Tensor],
    part: str,
    layer_ids: list[int],
    consumed: set[str] | None = None,
) -> dict[int, LayerLoRA]:
    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = LayerLoRA()
        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
        ):
            ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
            if (ka in tensors) != (kb in tensors):
                raise ValueError(f"incomplete LoRA pair ({ka}, {kb}) in loop.safetensors")
            if ka in tensors and kb in tensors:
                setattr(
                    ll,
                    site,
                    (
                        _require_finite(ka, tensors[ka].to(torch.float32)),
                        _require_finite(kb, tensors[kb].to(torch.float32)),
                    ),
                )
                if consumed is not None:
                    consumed.update((ka, kb))
        wo_a_pre = f"{pfx}attn.linears.wo_a.g"
        group_ids = sorted(
            {
                int(k[len(wo_a_pre) :].split(".", 1)[0])
                for k in tensors
                if k.startswith(wo_a_pre) and k[len(wo_a_pre) :].split(".", 1)[0].isdigit()
            }
        )
        if group_ids:
            if group_ids != list(range(len(group_ids))):
                raise ValueError(f"non-contiguous wo_a group IDs {group_ids} at layer {layer_id}")
            a_list, b_list = [], []
            for g in group_ids:
                ka = f"{wo_a_pre}{g}.lora_a"
                kb = f"{wo_a_pre}{g}.lora_b"
                if ka not in tensors or kb not in tensors:
                    raise ValueError(f"incomplete wo_a group {g} pair at layer {layer_id}")
                a_list.append(_require_finite(ka, tensors[ka].to(torch.float32)))
                b_list.append(_require_finite(kb, tensors[kb].to(torch.float32)))
                if consumed is not None:
                    consumed.update((ka, kb))
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
        out[layer_id] = ll
    return out


_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a",
    "wq_b": "wq_b",
    "wkv": "wkv",
    "wo_a": "wo_a",
    "wo_b": "wo_b",
    "shexp_w1": "w1",
    "shexp_w3": "w3",
    "shexp_w2": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
}


def _extract_layer_lora_from_sushi_adapter(
    adapter_dir: Path,
    expected_sha: str | None = None,
) -> dict[int, LayerLoRA]:
    """Load `stqtrain.export_adapter` safetensors (`blocks.{L}.*`) and strictly validate targets."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    st_file = adapter_dir / "adapter.safetensors"
    want_sha = expected_sha or cfg.get("adapter_sha256")
    if want_sha:
        if cfg.get("adapter_sha256") and cfg["adapter_sha256"] != want_sha:
            raise ValueError(f"{adapter_dir}: adapter_config.json sha256 disagrees with loop.json")
        if _file_sha256(st_file) != want_sha:
            raise ValueError(f"{st_file}: sha256 mismatch")
    tensors = load_safetensors(str(st_file))
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    expected_targets = list(cfg.get("targets", ["wq_a", "wo_b"]))
    consumed_all: set[str] = set()

    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        ll = LayerLoRA()
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {
            k: v for k, v in tensors.items() if any(k.startswith(p) for p in prefix_candidates)
        }
        if not layer_keys:
            raise ValueError(
                f"no LoRA tensors found for layer {layer_id} in {adapter_dir} "
                f"(checked prefixes {prefix_candidates})"
            )

        def find_pair(patterns: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_A.weight") or k.endswith(f"{pat}.lora_a")
                    ),
                    None,
                )
                kb = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_B.weight") or k.endswith(f"{pat}.lora_b")
                    ),
                    None,
                )
                if (ka is not None) != (kb is not None):
                    raise ValueError(f"{adapter_dir}: incomplete LoRA pair for {pat} at layer {layer_id}")
                if ka is not None and kb is not None:
                    consumed_all.update((ka, kb))
                    a = _require_finite(ka, layer_keys[ka].to(torch.float32))
                    b = _require_finite(kb, layer_keys[kb].to(torch.float32))
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1"))
        ll.w3 = find_pair(("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3"))
        ll.w2 = find_pair(("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2"))

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [g0[0]], [g0[1]]
            if "wo_a_groups" in cfg:
                n_groups = int(cfg["wo_a_groups"])
                for g in range(1, n_groups):
                    gp = find_pair((f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}"))
                    if gp is None:
                        raise ValueError(
                            f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}"
                        )
                    a_list.append(gp[0])
                    b_list.append(gp[1])
            else:
                g = 1
                while True:
                    gp = find_pair((f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}"))
                    if gp is None:
                        break
                    a_list.append(gp[0])
                    b_list.append(gp[1])
                    g += 1
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        # Strict validation: never silently drop expected targets!
        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            if getattr(ll, attr) is None:
                raise ValueError(
                    f"expected LoRA target {tgt!r} (attr={attr}) missing for layer {layer_id} "
                    f"in {adapter_dir}"
                )
        out[layer_id] = ll

    unconsumed = set(tensors) - consumed_all
    if unconsumed:
        raise ValueError(
            f"{st_file}: unconsumed LoRA tensors (unsupported target or layer?): {sorted(unconsumed)[:5]}"
        )
    return out


def load_loop_bundle(
    path: str | Path,
    *,
    zero: bool = False,
    halt_head_path: str | Path | None = None,
) -> LoopAdapterBundle:
    """Load either a raw trainer checkpoint (`ckpt/step-N` or `.../loop`) or a sushi export dir."""
    p = Path(path)
    if (p / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p)
    elif (p / "loop" / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p / "loop")
    elif (p / "loop.json").is_file():
        bundle = _load_from_sushi_export_dir(p)
    else:
        raise FileNotFoundError(
            f"{p}: expected loop_config.json, loop/loop_config.json, or loop.json"
        )
    if halt_head_path:
        hh = load_halt_head(halt_head_path)
    elif (p / "halt_head.safetensors").is_file():
        hh = load_halt_head(p / "halt_head.safetensors")
    elif (p / "loop" / "halt_head.safetensors").is_file():
        hh = load_halt_head(p / "loop" / "halt_head.safetensors")
    else:
        hh = None
    if hh is not None:
        if hh.hidden_size != bundle.hidden_size:
            raise ValueError(
                f"halt_head hidden_size={hh.hidden_size} != bundle hidden_size={bundle.hidden_size}"
            )
        bundle.halt_head = hh
    return bundle.zeroed() if zero else bundle


def _extract_horizon_map(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    q: int,
    consumed: set[str] | None = None,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Extract `{prefix}p{q}_r{rem}.{gs,gm}` tensors into `{rem: (gs, gm)}` fp32."""
    head = f"{prefix}p{q}_r"
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for k in sorted(tensors):
        if k.startswith(head) and k.endswith(".gs"):
            rem_str = k[len(head) : -len(".gs")]
            if rem_str.isdigit():
                rem = int(rem_str)
                k_gm = f"{head}{rem}.gm"
                if k_gm not in tensors:
                    raise ValueError(f"horizon entry {k} missing matching {k_gm}")
                out[rem] = (
                    _require_finite(k, tensors[k].to(torch.float32)),
                    _require_finite(k_gm, tensors[k_gm].to(torch.float32)),
                )
                if consumed is not None:
                    consumed.update((k, k_gm))
    return out


def _validate_lora_round(lora_round: str) -> str:
    if lora_round not in ("trainer", "sushi"):
        raise ValueError(f"unsupported lora_round {lora_round!r}; expected 'trainer' or 'sushi'")
    return lora_round


def _load_from_trainer_loop_dir(loop_dir: Path) -> LoopAdapterBundle:
    cfg: dict[str, Any] = json.loads((loop_dir / "loop_config.json").read_text())
    if "format" in cfg and cfg["format"] != "exl3-mlx-dsv41-loop-v1":
        raise ValueError(
            f"{loop_dir}: unsupported loop_config format {cfg['format']!r}, expected 'exl3-mlx-dsv41-loop-v1'"
        )
    st_path = loop_dir / "loop.safetensors"
    if "loop_sha256" in cfg and _file_sha256(st_path) != cfg["loop_sha256"]:
        raise ValueError(f"{st_path}: sha256 mismatch vs loop_config.json")
    spec = cfg["spec"]
    if spec.get("lora_mode") != "stem":
        raise ValueError(f"only stem lora_mode is supported, got {spec.get('lora_mode')!r}")
    tensors = load_safetensors(str(st_path))

    core_start = int(spec["core_start"])
    core_end = int(spec["core_end"])
    passes = int(spec["passes"])
    tr = cfg.get("training") or {}
    tcfg = tr.get("cfg") or {}
    lora_scale = float(tcfg.get("scale", 2.0))
    control = bool(tcfg.get("control", False))
    raw_round = tcfg.get("lora_round") or tr.get("lora_round") or "trainer"
    lora_round = _validate_lora_round(str(raw_round))

    consumed: set[str] = set()
    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        k_gs, k_gm = f"loop.entry.p{q}.gs", f"loop.entry.p{q}.gm"
        k_a, k_b = f"loop.entry.p{q}.a", f"loop.entry.p{q}.b"
        gs = _require_finite(k_gs, tensors[k_gs].to(torch.float32))
        gm = _require_finite(k_gm, tensors[k_gm].to(torch.float32))
        a = _require_finite(k_a, tensors[k_a].to(torch.float32))
        b = _require_finite(k_b, tensors[k_b].to(torch.float32))
        consumed.update((k_gs, k_gm, k_a, k_b))
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        hmap = _extract_horizon_map(tensors, "loop.entry.horizon.", q, consumed=consumed)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero, horizon=hmap)

    hc_mult, hidden_size = entries[1].gs.shape
    entry_rank = int(entries[1].a.shape[1])

    core_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")}
    )
    coda_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")}
    )

    core_lora = _extract_layer_lora_from_loop_tensors(tensors, "core", core_layers, consumed=consumed)
    coda_lora = _extract_layer_lora_from_loop_tensors(tensors, "coda", coda_layers, consumed=consumed)
    unconsumed = set(tensors) - consumed
    if unconsumed:
        raise ValueError(
            f"{st_path}: unconsumed tensors in loop.safetensors: {sorted(unconsumed)[:5]}"
        )
    has_horizon = bool(spec.get("horizon_cond", False)) or any(bool(e.horizon) for e in entries.values())

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(hidden_size),
        hc_mult=int(hc_mult),
        entry_rank=entry_rank,
        lora_rank=int(spec["lora_rank"]),
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        delta_rms_match=bool(spec.get("delta_rms_match", False)),
        horizon_cond=has_horizon,
        lora_round=lora_round,
    )


def _load_export_part(export_dir: Path, meta: dict[str, Any], part: str) -> dict[int, LayerLoRA]:
    """The LoRA of `core` or `coda`; {} when the export has none. An incomplete copy must not run without it."""
    part_info = (meta.get("adapters") or {}).get(part)
    if (export_dir / part / "adapter_config.json").is_file():
        exp_sha = part_info.get("adapter_sha256") if isinstance(part_info, dict) else None
        return _extract_layer_lora_from_sushi_adapter(export_dir / part, expected_sha=exp_sha)
    if part_info is not None:
        raise FileNotFoundError(
            f"{export_dir}: loop.json lists a {part} adapter, but {part}/adapter_config.json is missing "
            "(incomplete copy of the export?)"
        )
    return {}


def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    if "format" in meta and meta["format"] != "sushi-dsv41-loop-v1":
        raise ValueError(
            f"{export_dir}: unsupported loop.json format {meta['format']!r}, expected 'sushi-dsv41-loop-v1'"
        )
    lora_round = _validate_lora_round(str(meta.get("lora_round") or "trainer"))
    entry_file = export_dir / "entry.safetensors"
    if "entry_sha256" in meta and _file_sha256(entry_file) != meta["entry_sha256"]:
        raise ValueError(f"{entry_file}: sha256 mismatch vs loop.json")
    et = load_safetensors(str(entry_file))
    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    passes = int(meta["passes"])

    consumed_entry: set[str] = set()
    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        k_gs, k_gm = f"entry.p{q}.gs", f"entry.p{q}.gm"
        k_a, k_b = f"entry.p{q}.a", f"entry.p{q}.b"
        gs = _require_finite(k_gs, et[k_gs].to(torch.float32))
        gm = _require_finite(k_gm, et[k_gm].to(torch.float32))
        a = _require_finite(k_a, et[k_a].to(torch.float32))
        b = _require_finite(k_b, et[k_b].to(torch.float32))
        consumed_entry.update((k_gs, k_gm, k_a, k_b))
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        hmap = _extract_horizon_map(et, "entry.horizon.", q, consumed=consumed_entry)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero, horizon=hmap)

    unconsumed_entry = set(et) - consumed_entry
    if unconsumed_entry:
        raise ValueError(
            f"{entry_file}: unconsumed entry tensors: {sorted(unconsumed_entry)[:5]}"
        )

    core_lora = _load_export_part(export_dir, meta, "core")
    coda_lora = _load_export_part(export_dir, meta, "coda")
    has_horizon = bool(meta.get("horizon_cond", False)) or any(bool(e.horizon) for e in entries.values())

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(meta["hidden"]),
        hc_mult=int(meta["hc_mult"]),
        entry_rank=int(meta["entry_rank"]),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        delta_rms_match=bool(meta.get("delta_rms_match", False)),
        horizon_cond=has_horizon,
        lora_round=lora_round,
    )
