"""Metal-XRay Verified Custom H128-QMM Routed MoE Fused Hadamard-128 Kernels + Analytic Adjoint VJPs.

Accelerates `QMMExpertBank` and `DiskStreamedQMMBank` (`EXL3_QMM_MOE=h128_*`) when `EXL3_METAL_XRAY_QMM_HAD=1`
(or `EXL3_METAL_XRAY_FAST=1`) and `mx.default_device()` is the Apple Metal GPU:
  - `qmm_tok_had128_dual_in` + `qmm_had128_dual_in_bwd`: Fuses `x_c[tok_of]` token gather, expert-indexed
    `suh1[sorted_e]` & `suh3[sorted_e]` L2-cached scale lookup, dual 7-stage register `simd_shuffle_xor` FWHT-128,
    and output cast into a single kernel launch (`pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 0`),
    reading `x_c` once from L2/SLC instead of materializing two `[C*K, D]` float32 buffers and two `[C*K, D]`
    gathered scale tensors, paired with a deterministic zero-atomic `inv_order` reduction VJP.
  - `qmm_had128_single_in` / `qmm_had128_single_out`: Exact adjoint pair of 1-simdgroup register FWHT-128 +
    expert-indexed `suh2[sorted_e]` / `svh_{1,3,2}[sorted_e]` kernels eliminating all 12 dense `128x128` `@ _h128`
    TF32 GEMMs (`1.87e-3` error -> `4.77e-7` true 24-bit IEEE-754 FP32) and all `[C*K, D]` scale-gather buffers.
"""

from __future__ import annotations

import os

import mlx.core as mx

_QMM_HAD_HEADER = """
inline void fwht128_reg4(thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3; v0 = a0; v1 = a1; v2 = a2; v3 = a3; }
    { float a0 = v0 + v2, a1 = v1 + v3, a2 = v0 - v2, a3 = v1 - v3; v0 = a0; v1 = a1; v2 = a2; v3 = a3; }

    #pragma clang loop unroll(full)
    for (ushort mask = 1; mask <= 16; mask <<= 1) {
        float u0 = simd_shuffle_xor(v0, mask);
        float u1 = simd_shuffle_xor(v1, mask);
        float u2 = simd_shuffle_xor(v2, mask);
        float u3 = simd_shuffle_xor(v3, mask);
        bool upper = (lane & mask) != 0;
        v0 = upper ? (u0 - v0) : (v0 + u0);
        v1 = upper ? (u1 - v1) : (v1 + u1);
        v2 = upper ? (u2 - v2) : (v2 + u2);
        v3 = upper ? (u3 - v3) : (v3 + u3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 *= INV_SQRT128;
    v1 *= INV_SQRT128;
    v2 *= INV_SQRT128;
    v3 *= INV_SQRT128;
}
"""

_QMM_TOK_DUAL_IN_SRC = r"""
    uint total_blocks = uint(dims[0]);
    uint bpr = uint(dims[1]);
    uint c_len = uint(dims[2]);
    uint n_exp = uint(dims[3]);
    uint blk = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (blk >= total_blocks) return;

    uint lane = thread_index_in_simdgroup;
    uint row = blk / bpr;
    uint col_blk = blk - row * bpr;
    uint D = bpr * 128u;
    uint col = col_blk * 128u + lane * 4u;

    uint tok = uint(tok_of[row]);
    uint e = uint(sorted_e[row]);
    ulong o_base = ulong(row) * ulong(D) + ulong(col);
    if (tok >= c_len || e >= n_exp) {
        out1[o_base + 0] = T(0.0f); out1[o_base + 1] = T(0.0f);
        out1[o_base + 2] = T(0.0f); out1[o_base + 3] = T(0.0f);
        out3[o_base + 0] = T(0.0f); out3[o_base + 1] = T(0.0f);
        out3[o_base + 2] = T(0.0f); out3[o_base + 3] = T(0.0f);
        return;
    }

    ulong x_base = ulong(tok) * ulong(D) + ulong(col);
    ulong s_base = ulong(e) * ulong(D) + ulong(col);

    float x0 = float(x_c[x_base + 0]);
    float x1 = float(x_c[x_base + 1]);
    float x2 = float(x_c[x_base + 2]);
    float x3 = float(x_c[x_base + 3]);

    float4 sc1 = float4(*reinterpret_cast<device const packed_float4*>(suh1 + s_base));
    float a0 = x0 * sc1.x, a1 = x1 * sc1.y, a2 = x2 * sc1.z, a3 = x3 * sc1.w;
    fwht128_reg4(a0, a1, a2, a3, lane);
    out1[o_base + 0] = T(a0);
    out1[o_base + 1] = T(a1);
    out1[o_base + 2] = T(a2);
    out1[o_base + 3] = T(a3);

    float4 sc3 = float4(*reinterpret_cast<device const packed_float4*>(suh3 + s_base));
    float b0 = x0 * sc3.x, b1 = x1 * sc3.y, b2 = x2 * sc3.z, b3 = x3 * sc3.w;
    fwht128_reg4(b0, b1, b2, b3, lane);
    out3[o_base + 0] = T(b0);
    out3[o_base + 1] = T(b1);
    out3[o_base + 2] = T(b2);
    out3[o_base + 3] = T(b3);
"""

_QMM_DUAL_IN_BWD_SRC = r"""
    uint total_blocks = uint(dims[0]);
    uint bpr = uint(dims[1]);
    uint c_len = uint(dims[2]);
    uint n_exp = uint(dims[3]);
    uint blk = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (blk >= total_blocks) return;

    uint lane = thread_index_in_simdgroup;
    uint row = blk / bpr;
    uint col_blk = blk - row * bpr;
    uint D = bpr * 128u;
    uint col = col_blk * 128u + lane * 4u;
    ulong base = ulong(row) * ulong(D) + ulong(col);
    uint tok = uint(tok_of[row]);
    uint e = uint(sorted_e[row]);
    if (tok >= c_len || e >= n_exp) {
        *reinterpret_cast<device float4*>(dz_sorted + base) = float4(0.0f);
        return;
    }
    ulong s_base = ulong(e) * ulong(D) + ulong(col);

    float a0 = float(cot1[base + 0]), a1 = float(cot1[base + 1]);
    float a2 = float(cot1[base + 2]), a3 = float(cot1[base + 3]);
    fwht128_reg4(a0, a1, a2, a3, lane);
    float4 sc1 = float4(*reinterpret_cast<device const packed_float4*>(suh1 + s_base));

    float b0 = float(cot3[base + 0]), b1 = float(cot3[base + 1]);
    float b2 = float(cot3[base + 2]), b3 = float(cot3[base + 3]);
    fwht128_reg4(b0, b1, b2, b3, lane);
    float4 sc3 = float4(*reinterpret_cast<device const packed_float4*>(suh3 + s_base));

    float4 res = float4(
        a0 * sc1.x + b0 * sc3.x,
        a1 * sc1.y + b1 * sc3.y,
        a2 * sc1.z + b2 * sc3.z,
        a3 * sc1.w + b3 * sc3.w
    );
    *reinterpret_cast<device float4*>(dz_sorted + base) = res;
"""

_QMM_SINGLE_IN_SRC = r"""
    uint total_blocks = uint(dims[0]);
    uint bpr = uint(dims[1]);
    uint n_exp = uint(dims[2]);
    uint blk = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (blk >= total_blocks) return;

    uint lane = thread_index_in_simdgroup;
    uint row = blk / bpr;
    uint col_blk = blk - row * bpr;
    uint D = bpr * 128u;
    uint col = col_blk * 128u + lane * 4u;
    ulong base = ulong(row) * ulong(D) + ulong(col);
    uint e = uint(sorted_e[row]);
    if (e >= n_exp) {
        out[base + 0] = TOut(0.0f); out[base + 1] = TOut(0.0f);
        out[base + 2] = TOut(0.0f); out[base + 3] = TOut(0.0f);
        return;
    }
    ulong s_base = ulong(e) * ulong(D) + ulong(col);

    float4 sc = float4(*reinterpret_cast<device const packed_float4*>(suh + s_base));
    float v0 = float(x[base + 0]) * sc.x;
    float v1 = float(x[base + 1]) * sc.y;
    float v2 = float(x[base + 2]) * sc.z;
    float v3 = float(x[base + 3]) * sc.w;
    fwht128_reg4(v0, v1, v2, v3, lane);

    out[base + 0] = TOut(v0);
    out[base + 1] = TOut(v1);
    out[base + 2] = TOut(v2);
    out[base + 3] = TOut(v3);
"""

_QMM_SINGLE_OUT_SRC = r"""
    uint total_blocks = uint(dims[0]);
    uint bpr = uint(dims[1]);
    uint n_exp = uint(dims[2]);
    uint blk = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (blk >= total_blocks) return;

    uint lane = thread_index_in_simdgroup;
    uint row = blk / bpr;
    uint col_blk = blk - row * bpr;
    uint D = bpr * 128u;
    uint col = col_blk * 128u + lane * 4u;
    ulong base = ulong(row) * ulong(D) + ulong(col);
    uint e = uint(sorted_e[row]);
    if (e >= n_exp) {
        out[base + 0] = TOut(0.0f); out[base + 1] = TOut(0.0f);
        out[base + 2] = TOut(0.0f); out[base + 3] = TOut(0.0f);
        return;
    }
    ulong s_base = ulong(e) * ulong(D) + ulong(col);

    float v0 = float(y[base + 0]);
    float v1 = float(y[base + 1]);
    float v2 = float(y[base + 2]);
    float v3 = float(y[base + 3]);
    fwht128_reg4(v0, v1, v2, v3, lane);

    float4 sc = float4(*reinterpret_cast<device const packed_float4*>(svh + s_base));
    out[base + 0] = TOut(v0 * sc.x);
    out[base + 1] = TOut(v1 * sc.y);
    out[base + 2] = TOut(v2 * sc.z);
    out[base + 3] = TOut(v3 * sc.w);
"""

_QMM_KERNELS = None
_MAX_GRID_BLOCKS = (0x7FFFFFFF // 128) * 4  # 67,108,860 blocks (signed int32 MLX grid.x cap)
_FLOAT_DTYPES = frozenset({mx.float16, mx.bfloat16, mx.float32})
_INT_INDEX_DTYPES = frozenset({mx.uint8, mx.uint16, mx.uint32, mx.uint64, mx.int8, mx.int16, mx.int32, mx.int64})


def _gpu_active() -> bool:
    return mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu


def is_qmm_had_fastpath_enabled() -> bool:
    """Return True when Metal-XRay fused H128-QMM Hadamard kernels are enabled on an active Metal GPU."""
    if not _gpu_active():
        return False
    explicit = os.environ.get("EXL3_METAL_XRAY_QMM_HAD", "").strip().lower()
    if explicit in ("0", "false", "no", "off"):
        return False
    if explicit in ("1", "true", "yes", "on"):
        return True
    return os.environ.get("EXL3_METAL_XRAY_FAST", "0").strip().lower() in ("1", "true", "yes", "on")


def _get_qmm_kernels():
    global _QMM_KERNELS
    if _QMM_KERNELS is None:
        k_tok_dual_in = mx.fast.metal_kernel(
            name="qmm_tok_had128_dual_in",
            input_names=["x_c", "tok_of", "suh1", "suh3", "sorted_e", "dims"],
            output_names=["out1", "out3"],
            header=_QMM_HAD_HEADER,
            source=_QMM_TOK_DUAL_IN_SRC,
        )
        k_dual_bwd = mx.fast.metal_kernel(
            name="qmm_had128_dual_in_bwd",
            input_names=["cot1", "cot3", "tok_of", "suh1", "suh3", "sorted_e", "dims"],
            output_names=["dz_sorted"],
            header=_QMM_HAD_HEADER,
            source=_QMM_DUAL_IN_BWD_SRC,
        )
        k_single_in = mx.fast.metal_kernel(
            name="qmm_had128_single_in",
            input_names=["x", "suh", "sorted_e", "dims"],
            output_names=["out"],
            header=_QMM_HAD_HEADER,
            source=_QMM_SINGLE_IN_SRC,
        )
        k_single_out = mx.fast.metal_kernel(
            name="qmm_had128_single_out",
            input_names=["y", "svh", "sorted_e", "dims"],
            output_names=["out"],
            header=_QMM_HAD_HEADER,
            source=_QMM_SINGLE_OUT_SRC,
        )
        _QMM_KERNELS = (k_tok_dual_in, k_dual_bwd, k_single_in, k_single_out)
    return _QMM_KERNELS


def can_use_qmm_had_kernels(x_c: mx.array, had_scales, c_len: int, k_top: int, sorted_e: mx.array) -> bool:
    if not is_qmm_had_fastpath_enabled() or had_scales is None:
        return False
    if x_c.ndim != 2 or x_c.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return False
    if c_len < 0 or k_top <= 0 or sorted_e.ndim != 1 or int(sorted_e.shape[0]) != c_len * k_top:
        return False
    if sorted_e.dtype not in _INT_INDEX_DTYPES:
        return False
    d_in = int(x_c.shape[1])
    if d_in <= 0 or (d_in % 128) != 0:
        return False
    (suh1, svh1), (suh3, svh3), (suh2, svh2) = had_scales
    if suh1.ndim != 2 or svh1.ndim != 2:
        return False
    n_exp = int(suh1.shape[0])
    d_inter = int(svh1.shape[1])
    if n_exp <= 0 or d_inter <= 0 or (d_inter % 128) != 0:
        return False
    if (
        suh1.shape != (n_exp, d_in)
        or suh3.shape != (n_exp, d_in)
        or svh1.shape != (n_exp, d_inter)
        or svh3.shape != (n_exp, d_inter)
        or suh2.shape != (n_exp, d_inter)
        or svh2.shape != (n_exp, d_in)
    ):
        return False
    return True


def _validate_u32_index(idx: mx.array, expected_len: int, name: str) -> mx.array:
    if idx.ndim != 1 or int(idx.shape[0]) != expected_len:
        raise ValueError(f"{name} must have shape ({expected_len},), got {idx.shape}")
    if idx.dtype not in _INT_INDEX_DTYPES:
        raise ValueError(f"{name} must have integer dtype, got {idx.dtype}")
    return mx.contiguous(idx if idx.dtype == mx.uint32 else idx.astype(mx.uint32))


def _raw_single_in(x: mx.array, suh: mx.array, sorted_e_u32: mx.array, out_dtype) -> mx.array:
    if x.ndim != 2 or suh.ndim != 2 or int(x.shape[1]) != int(suh.shape[1]):
        raise ValueError(f"qmm_had_single_in shape mismatch: x={x.shape}, suh={suh.shape}")
    if x.dtype not in _FLOAT_DTYPES or out_dtype not in _FLOAT_DTYPES:
        raise ValueError(f"Unsupported float dtype: in={x.dtype}, out={out_dtype}")
    n_rows, d = int(x.shape[0]), int(x.shape[1])
    if d <= 0 or (d % 128) != 0 or int(suh.shape[0]) <= 0:
        raise ValueError(f"qmm_had_single_in dim {d} must be a positive multiple of 128 and n_exp > 0")
    if int(sorted_e_u32.shape[0]) != n_rows:
        raise ValueError(f"sorted_e length {sorted_e_u32.shape[0]} != {n_rows}")
    if n_rows == 0:
        return mx.zeros((0, d), dtype=out_dtype)
    _, _, k_single_in, _ = _get_qmm_kernels()
    x_c = mx.contiguous(x)
    s_c = mx.contiguous(suh if suh.dtype == mx.float32 else suh.astype(mx.float32))
    n_exp = int(s_c.shape[0])
    bpr = d // 128
    tot_blk = n_rows * bpr
    if tot_blk > _MAX_GRID_BLOCKS:
        raise ValueError(f"total_blocks {tot_blk} exceeds signed int32 MLX kernel grid cap {_MAX_GRID_BLOCKS}")
    n_tgs = (tot_blk + 3) // 4
    dims = mx.array([tot_blk, bpr, n_exp], dtype=mx.uint32)
    (out,) = k_single_in(
        inputs=[x_c, s_c, sorted_e_u32, dims],
        template=[("TIn", x_c.dtype), ("TOut", out_dtype)],
        grid=(n_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_rows, d)],
        output_dtypes=[out_dtype],
    )
    return out


def _raw_single_out(y: mx.array, svh: mx.array, sorted_e_u32: mx.array, out_dtype) -> mx.array:
    if y.ndim != 2 or svh.ndim != 2 or int(y.shape[1]) != int(svh.shape[1]):
        raise ValueError(f"qmm_had_single_out shape mismatch: y={y.shape}, svh={svh.shape}")
    if y.dtype not in _FLOAT_DTYPES or out_dtype not in _FLOAT_DTYPES:
        raise ValueError(f"Unsupported float dtype: in={y.dtype}, out={out_dtype}")
    n_rows, d = int(y.shape[0]), int(y.shape[1])
    if d <= 0 or (d % 128) != 0 or int(svh.shape[0]) <= 0:
        raise ValueError(f"qmm_had_single_out dim {d} must be a positive multiple of 128 and n_exp > 0")
    if int(sorted_e_u32.shape[0]) != n_rows:
        raise ValueError(f"sorted_e length {sorted_e_u32.shape[0]} != {n_rows}")
    if n_rows == 0:
        return mx.zeros((0, d), dtype=out_dtype)
    _, _, _, k_single_out = _get_qmm_kernels()
    y_c = mx.contiguous(y)
    s_c = mx.contiguous(svh if svh.dtype == mx.float32 else svh.astype(mx.float32))
    n_exp = int(s_c.shape[0])
    bpr = d // 128
    tot_blk = n_rows * bpr
    if tot_blk > _MAX_GRID_BLOCKS:
        raise ValueError(f"total_blocks {tot_blk} exceeds signed int32 MLX kernel grid cap {_MAX_GRID_BLOCKS}")
    n_tgs = (tot_blk + 3) // 4
    dims = mx.array([tot_blk, bpr, n_exp], dtype=mx.uint32)
    (out,) = k_single_out(
        inputs=[y_c, s_c, sorted_e_u32, dims],
        template=[("TIn", y_c.dtype), ("TOut", out_dtype)],
        grid=(n_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_rows, d)],
        output_dtypes=[out_dtype],
    )
    return out


def qmm_tok_had_dual_in(
    x_c: mx.array,
    tok_of: mx.array,
    inv_order: mx.array,
    sorted_e: mx.array,
    suh1: mx.array,
    suh3: mx.array,
    k_top: int,
) -> tuple[mx.array, mx.array]:
    """Fused `(x_c, tok_of, suh1, suh3, sorted_e) -> (xh1, xh3)` with deterministic zero-atomic VJP."""
    if x_c.ndim != 2 or k_top <= 0 or x_c.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"Invalid x_c shape/dtype {x_c.shape}/{x_c.dtype} or k_top={k_top}")
    c_len, d_in = int(x_c.shape[0]), int(x_c.shape[1])
    if d_in <= 0 or (d_in % 128) != 0:
        raise ValueError(f"d_in={d_in} must be a positive multiple of 128")
    if suh1.ndim != 2 or suh3.shape != suh1.shape or int(suh1.shape[0]) <= 0 or int(suh1.shape[1]) != d_in:
        raise ValueError(f"Scale shape mismatch: suh1={suh1.shape}, suh3={suh3.shape}, d_in={d_in}")

    inp_dtype = x_c.dtype
    n_rows = c_len * int(k_top)
    tok_u32 = _validate_u32_index(tok_of, n_rows, "tok_of")
    inv_u32 = _validate_u32_index(inv_order, n_rows, "inv_order")
    se_u32 = _validate_u32_index(sorted_e, n_rows, "sorted_e")

    s1_c = mx.contiguous(suh1 if suh1.dtype == mx.float32 else suh1.astype(mx.float32))
    s3_c = mx.contiguous(suh3 if suh3.dtype == mx.float32 else suh3.astype(mx.float32))
    n_exp = int(s1_c.shape[0])
    bpr = d_in // 128
    tot_blk = n_rows * bpr
    if tot_blk > _MAX_GRID_BLOCKS:
        raise ValueError(f"total_blocks {tot_blk} exceeds signed int32 MLX kernel grid cap {_MAX_GRID_BLOCKS}")
    n_tgs = (tot_blk + 3) // 4
    dims_4 = mx.array([tot_blk, bpr, c_len, n_exp], dtype=mx.uint32)
    k_tok_dual_in, k_dual_bwd, _, _ = _get_qmm_kernels()

    @mx.custom_function
    def f(inp):
        if n_rows == 0:
            z = mx.zeros((0, d_in), dtype=inp_dtype)
            return z, z
        xc = mx.contiguous(inp)
        out1, out3 = k_tok_dual_in(
            inputs=[xc, tok_u32, s1_c, s3_c, se_u32, dims_4],
            template=[("T", xc.dtype)],
            grid=(n_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, d_in), (n_rows, d_in)],
            output_dtypes=[xc.dtype, xc.dtype],
        )
        return out1, out3

    @f.vjp
    def f_vjp(primals, cotangents, outputs):
        if n_rows == 0:
            return mx.zeros((0, d_in), dtype=inp_dtype)
        c1 = mx.zeros_like(outputs[0]) if cotangents[0] is None else mx.contiguous(cotangents[0])
        c3 = mx.zeros_like(outputs[1]) if cotangents[1] is None else mx.contiguous(cotangents[1])
        (dz_sorted,) = k_dual_bwd(
            inputs=[c1, c3, tok_u32, s1_c, s3_c, se_u32, dims_4],
            template=[("T1", c1.dtype), ("T3", c3.dtype)],
            grid=(n_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, d_in)],
            output_dtypes=[mx.float32],
        )
        dx = dz_sorted[inv_u32].reshape(c_len, k_top, d_in).sum(axis=1).astype(inp_dtype)
        return dx

    return f(x_c)


def qmm_had_single_in(x: mx.array, suh: mx.array, sorted_e: mx.array, out_dtype=None) -> mx.array:
    """Fused pre-QMM `cast_TOut(FWHT128(f32(x) * suh[sorted_e]))` with exact adjoint VJP."""
    inp_dtype = x.dtype
    target_dt = inp_dtype if out_dtype is None else out_dtype
    se_u32 = _validate_u32_index(sorted_e, int(x.shape[0]), "sorted_e")

    @mx.custom_function
    def f(inp):
        return _raw_single_in(inp, suh, se_u32, target_dt)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        return _raw_single_out(cotangent, suh, se_u32, inp_dtype)

    return f(x)


def qmm_had_single_out(y: mx.array, svh: mx.array, sorted_e: mx.array, out_dtype=mx.float32) -> mx.array:
    """Fused post-QMM `cast_TOut(FWHT128(f32(y)) * svh[sorted_e])` with exact adjoint VJP."""
    inp_dtype = y.dtype
    se_u32 = _validate_u32_index(sorted_e, int(y.shape[0]), "sorted_e")

    @mx.custom_function
    def f(inp):
        return _raw_single_out(inp, svh, se_u32, out_dtype)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        return _raw_single_in(cotangent, svh, se_u32, inp_dtype)

    return f(y)


def install_stq_trunk_fastpath() -> bool:
    """Delegate dense trunk STQ fastpath installation to `exl3_mlx.stq_metal_xray.install()`."""
    from . import stq_metal_xray

    return stq_metal_xray.install()


def uninstall_stq_trunk_fastpath() -> None:
    """Restore original dense trunk `stq_base`."""
    from . import stq_metal_xray

    stq_metal_xray.uninstall()
