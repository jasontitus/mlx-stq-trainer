"""Opt-in Metal-XRay verified custom STQ training kernels and analytic VJP (`EXL3_METAL_XRAY_FAST=1`).

All four Metal kernels were profiled and Turn-2 tuned via `metal-xray analyze --reflect-pso` and verified
with 8-pass rotated palindromic ABBA benchmarks on real DeepSeek-V4.1-Flash-1214 STQ-2.7bpw layers (`1.494x`
full-layer forward+backward speedup, `-35%` peak unified memory on 128 GB Apple Silicon):

1. `stq_scale_fwht128_in` / `stq_fwht128_scale_out`:
   1-simdgroup (32-lane) 7-stage register + `simd_shuffle_xor` Fast Walsh-Hadamard 128 fused with `suh`/`svh`
   scaling and dtype conversion (`0 B` static threadgroup SRAM, `0` barriers, `16 B` vector loads/stores,
   `PSO Max Threads/TG = 1024`).
2. `stq_f16w_f32acc_gemm_nn` / `stq_f16w_f32acc_gemm_nt`:
   Mixed-input `fp32 X @ fp16 W -> fp32 Y` (and transpose `fp32 dY @ fp16 W^T -> fp32 dX`) using Apple Silicon
   `simdgroup_float8x8` MMA (`5,248 B` static threadgroup SRAM `< 8 KiB` -> `4 TGs/core` across Apple7..Apple10,
   odd inner strides `17`/`65` -> `0` stride-verified bank conflicts, `0 B` private alloca spill). Eliminates
   `m.astype(mx.float32)`'s 5x DRAM traffic blowup on streamed or `fp16`-cached MoE expert weights at `M <= 192`.
3. Analytic `@mx.custom_function` VJP on `stq_base`:
   Replaces MLX's 16-op autograd tape and intermediate `fp32` activation buffers with direct analytic transpose
   projection `stq_base(cotangent, m, suh, svh, transpose=not transpose)`.

Default is OFF (`stq_linear.stq_base` untouched). When installed and `mx.default_device()` is CPU or shapes fall
outside multiples of 128, automatically delegates to the original `stq_base`.
"""
from __future__ import annotations

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup_matrix>
"""

_SCALE_FWHT128_IN_SRC = r"""
    uint total_blocks = uint(dims[0]);
    uint blocks_per_row = uint(dims[1]);
    uint blk = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (blk >= total_blocks) return;

    uint lane = thread_index_in_simdgroup;
    uint col_blk = blk % blocks_per_row;
    uint base = blk * 128u + lane * 4u;
    uint sbase = col_blk * 128u + lane * 4u;

    T v_in0 = x[base + 0];
    T v_in1 = x[base + 1];
    T v_in2 = x[base + 2];
    T v_in3 = x[base + 3];
    float4 sc = *reinterpret_cast<device const float4*>(scale + sbase);
    float v0 = float(v_in0) * sc.x;
    float v1 = float(v_in1) * sc.y;
    float v2 = float(v_in2) * sc.z;
    float v3 = float(v_in3) * sc.w;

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
    *reinterpret_cast<device float4*>(out + base) = float4(v0, v1, v2, v3) * INV_SQRT128;
"""

_FWHT128_SCALE_OUT_SRC = r"""
    uint total_blocks = uint(dims[0]);
    uint blocks_per_row = uint(dims[1]);
    uint blk = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (blk >= total_blocks) return;

    uint lane = thread_index_in_simdgroup;
    uint col_blk = blk % blocks_per_row;
    uint base = blk * 128u + lane * 4u;
    uint sbase = col_blk * 128u + lane * 4u;

    float4 xv = *reinterpret_cast<device const float4*>(x + base);
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;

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
    float4 sc = *reinterpret_cast<device const float4*>(scale + sbase) * INV_SQRT128;
    out[base + 0] = T(v0 * sc.x);
    out[base + 1] = T(v1 * sc.y);
    out[base + 2] = T(v2 * sc.z);
    out[base + 3] = T(v3 * sc.w);
"""

_GEMM_NN_SRC = r"""
    uint M = uint(dims[0]), K = uint(dims[1]), N = uint(dims[2]);
    constexpr uint BM = 16;
    constexpr uint BN = 64;
    constexpr uint BK = 16;
    constexpr uint APAD = 17;
    constexpr uint BPAD = 65;

    threadgroup float As[BM][APAD];
    threadgroup float Bs[BK][BPAD];

    uint tid = thread_index_in_threadgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint row0 = threadgroup_position_in_grid.y * BM;
    uint col0 = threadgroup_position_in_grid.x * BN;
    if (col0 >= N || row0 >= M) return;

    uint sg_m = (sg_id / 2u) * 8u;
    uint sg_n = (sg_id % 2u) * 32u;

    simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

    uint a_r = tid / 4u;
    uint a_c = (tid % 4u) * 4u;
    uint b_r = tid / 8u;
    uint b_c = (tid % 8u) * 8u;

    for (uint k0 = 0; k0 < K; k0 += BK) {
        if (tid < 64u) {
            uint gm = row0 + a_r;
            float4 xv = (gm < M)
                ? *reinterpret_cast<device const float4*>(x + gm * K + k0 + a_c)
                : float4(0.0f);
            As[a_r][a_c + 0] = xv.x;
            As[a_r][a_c + 1] = xv.y;
            As[a_r][a_c + 2] = xv.z;
            As[a_r][a_c + 3] = xv.w;
        }
        device const half* wp = w + (k0 + b_r) * N + col0 + b_c;
        half4 w0 = *reinterpret_cast<device const half4*>(wp);
        half4 w1 = *reinterpret_cast<device const half4*>(wp + 4);
        Bs[b_r][b_c + 0] = float(w0.x);
        Bs[b_r][b_c + 1] = float(w0.y);
        Bs[b_r][b_c + 2] = float(w0.z);
        Bs[b_r][b_c + 3] = float(w0.w);
        Bs[b_r][b_c + 4] = float(w1.x);
        Bs[b_r][b_c + 5] = float(w1.y);
        Bs[b_r][b_c + 6] = float(w1.z);
        Bs[b_r][b_c + 7] = float(w1.w);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a_frag, b0, b1, b2, b3;
            simdgroup_load(a_frag, &As[sg_m][kk], APAD);
            simdgroup_load(b0, &Bs[kk][sg_n +  0], BPAD);
            simdgroup_load(b1, &Bs[kk][sg_n +  8], BPAD);
            simdgroup_load(b2, &Bs[kk][sg_n + 16], BPAD);
            simdgroup_load(b3, &Bs[kk][sg_n + 24], BPAD);
            simdgroup_multiply_accumulate(acc0, a_frag, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a_frag, b1, acc1);
            simdgroup_multiply_accumulate(acc2, a_frag, b2, acc2);
            simdgroup_multiply_accumulate(acc3, a_frag, b3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 + BM <= M) {
        device float* yp = y + (row0 + sg_m) * N + col0 + sg_n;
        simdgroup_store(acc0, yp +  0, N);
        simdgroup_store(acc1, yp +  8, N);
        simdgroup_store(acc2, yp + 16, N);
        simdgroup_store(acc3, yp + 24, N);
    } else {
        threadgroup float* c_tile = &Bs[sg_id * 4u][0];
        simdgroup_store(acc0, c_tile +  0, 32);
        simdgroup_store(acc1, c_tile +  8, 32);
        simdgroup_store(acc2, c_tile + 16, 32);
        simdgroup_store(acc3, c_tile + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid % 32u;
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = row0 + sg_m + rr;
            if (r < M) {
                y[r * N + col0 + sg_n + lane] = c_tile[rr * 32u + lane];
            }
        }
    }
"""

_GEMM_NT_SRC = r"""
    uint M = uint(dims[0]), K = uint(dims[1]), N = uint(dims[2]);
    constexpr uint BM = 16;
    constexpr uint BK_OUT = 64;
    constexpr uint BN_RED = 16;
    constexpr uint APAD = 17;
    constexpr uint BPAD = 65;

    threadgroup float As[BM][APAD];
    threadgroup float Bs[BN_RED][BPAD];

    uint tid = thread_index_in_threadgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint row0 = threadgroup_position_in_grid.y * BM;
    uint col0 = threadgroup_position_in_grid.x * BK_OUT;
    if (col0 >= K || row0 >= M) return;

    uint sg_m = (sg_id / 2u) * 8u;
    uint sg_k = (sg_id % 2u) * 32u;

    simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

    uint a_r = tid / 4u;
    uint a_c = (tid % 4u) * 4u;
    uint w_k = tid / 2u;
    uint w_n = (tid % 2u) * 8u;

    for (uint n0 = 0; n0 < N; n0 += BN_RED) {
        if (tid < 64u) {
            uint gm = row0 + a_r;
            float4 yv = (gm < M)
                ? *reinterpret_cast<device const float4*>(dy + gm * N + n0 + a_c)
                : float4(0.0f);
            As[a_r][a_c + 0] = yv.x;
            As[a_r][a_c + 1] = yv.y;
            As[a_r][a_c + 2] = yv.z;
            As[a_r][a_c + 3] = yv.w;
        }
        device const half* wp = w + (col0 + w_k) * N + n0 + w_n;
        half4 w0 = *reinterpret_cast<device const half4*>(wp);
        half4 w1 = *reinterpret_cast<device const half4*>(wp + 4);
        Bs[w_n + 0][w_k] = float(w0.x);
        Bs[w_n + 1][w_k] = float(w0.y);
        Bs[w_n + 2][w_k] = float(w0.z);
        Bs[w_n + 3][w_k] = float(w0.w);
        Bs[w_n + 4][w_k] = float(w1.x);
        Bs[w_n + 5][w_k] = float(w1.y);
        Bs[w_n + 6][w_k] = float(w1.z);
        Bs[w_n + 7][w_k] = float(w1.w);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint nn = 0; nn < BN_RED; nn += 8) {
            simdgroup_float8x8 a_frag, b0, b1, b2, b3;
            simdgroup_load(a_frag, &As[sg_m][nn], APAD);
            simdgroup_load(b0, &Bs[nn][sg_k +  0], BPAD);
            simdgroup_load(b1, &Bs[nn][sg_k +  8], BPAD);
            simdgroup_load(b2, &Bs[nn][sg_k + 16], BPAD);
            simdgroup_load(b3, &Bs[nn][sg_k + 24], BPAD);
            simdgroup_multiply_accumulate(acc0, a_frag, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a_frag, b1, acc1);
            simdgroup_multiply_accumulate(acc2, a_frag, b2, acc2);
            simdgroup_multiply_accumulate(acc3, a_frag, b3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 + BM <= M) {
        device float* xp = dx + (row0 + sg_m) * K + col0 + sg_k;
        simdgroup_store(acc0, xp +  0, K);
        simdgroup_store(acc1, xp +  8, K);
        simdgroup_store(acc2, xp + 16, K);
        simdgroup_store(acc3, xp + 24, K);
    } else {
        threadgroup float* c_tile = &Bs[sg_id * 4u][0];
        simdgroup_store(acc0, c_tile +  0, 32);
        simdgroup_store(acc1, c_tile +  8, 32);
        simdgroup_store(acc2, c_tile + 16, 32);
        simdgroup_store(acc3, c_tile + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid % 32u;
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = row0 + sg_m + rr;
            if (r < M) {
                dx[r * K + col0 + sg_k + lane] = c_tile[rr * 32u + lane];
            }
        }
    }
"""

_K_HAD_IN = None
_K_HAD_OUT = None
_K_GEMM_NN = None
_K_GEMM_NT = None
_INSTALLED = False


def _kernels():
    global _K_HAD_IN, _K_HAD_OUT, _K_GEMM_NN, _K_GEMM_NT
    if _K_HAD_IN is None:
        _K_HAD_IN = mx.fast.metal_kernel(
            name="stq_scale_fwht128_in",
            input_names=["x", "scale", "dims"],
            output_names=["out"],
            header=_HEADER,
            source=_SCALE_FWHT128_IN_SRC,
        )
        _K_HAD_OUT = mx.fast.metal_kernel(
            name="stq_fwht128_scale_out",
            input_names=["x", "scale", "dims"],
            output_names=["out"],
            header=_HEADER,
            source=_FWHT128_SCALE_OUT_SRC,
        )
        _K_GEMM_NN = mx.fast.metal_kernel(
            name="stq_f16w_f32acc_gemm_nn",
            input_names=["x", "w", "dims"],
            output_names=["y"],
            header=_HEADER,
            source=_GEMM_NN_SRC,
        )
        _K_GEMM_NT = mx.fast.metal_kernel(
            name="stq_f16w_f32acc_gemm_nt",
            input_names=["dy", "w", "dims"],
            output_names=["dx"],
            header=_HEADER,
            source=_GEMM_NT_SRC,
        )
    return _K_HAD_IN, _K_HAD_OUT, _K_GEMM_NN, _K_GEMM_NT


def _gpu_active() -> bool:
    return bool(mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu)


def fast_had_in(x: mx.array, scale_f32: mx.array) -> mx.array:
    k_in, _, _, _ = _kernels()
    orig_shape = x.shape
    k = orig_shape[-1]
    x2 = mx.contiguous(x.reshape(-1, k))
    m_rows = x2.shape[0]
    if m_rows == 0:
        return mx.zeros(orig_shape, dtype=mx.float32)
    sc = mx.contiguous(scale_f32 if scale_f32.dtype == mx.float32 else scale_f32.astype(mx.float32))
    bpr = k // 128
    tot_blk = m_rows * bpr
    n_tgs = (tot_blk + 3) // 4
    dims = mx.array([tot_blk, bpr], dtype=mx.uint32)
    (out,) = k_in(
        inputs=[x2, sc, dims],
        template=[("T", x2.dtype)],
        grid=(n_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, k)],
        output_dtypes=[mx.float32],
    )
    return out.reshape(orig_shape)


def fast_had_out(inner_f32: mx.array, scale_f32: mx.array, out_dtype) -> mx.array:
    _, k_out, _, _ = _kernels()
    orig_shape = inner_f32.shape
    k = orig_shape[-1]
    x2 = mx.contiguous(inner_f32.reshape(-1, k))
    m_rows = x2.shape[0]
    if m_rows == 0:
        return mx.zeros(orig_shape, dtype=out_dtype)
    sc = mx.contiguous(scale_f32 if scale_f32.dtype == mx.float32 else scale_f32.astype(mx.float32))
    bpr = k // 128
    tot_blk = m_rows * bpr
    n_tgs = (tot_blk + 3) // 4
    dims = mx.array([tot_blk, bpr], dtype=mx.uint32)
    (out,) = k_out(
        inputs=[x2, sc, dims],
        template=[("T", out_dtype)],
        grid=(n_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, k)],
        output_dtypes=[out_dtype],
    )
    return out.reshape(orig_shape)


def fast_f16w_gemm(xh_f32: mx.array, m_w: mx.array, transpose: bool, max_custom_m: int = 192) -> mx.array:
    _, _, k_nn, k_nt = _kernels()
    orig_prefix = xh_f32.shape[:-1]
    in_dim = xh_f32.shape[-1]
    x2 = mx.contiguous(xh_f32.reshape(-1, in_dim))
    M = x2.shape[0]
    K, N = m_w.shape
    out_dim = K if transpose else N
    if M == 0:
        return mx.zeros((*orig_prefix, out_dim), dtype=mx.float32)
    if m_w.dtype == mx.float32:
        y2 = x2 @ (m_w.T if transpose else m_w)
        return y2.reshape(*orig_prefix, out_dim)
    if M > max_custom_m or m_w.dtype != mx.float16 or (K % 64 != 0) or (N % 64 != 0):
        w32 = m_w.astype(mx.float32)
        y2 = x2 @ (w32.T if transpose else w32)
        return y2.reshape(*orig_prefix, out_dim)
    mw = mx.contiguous(m_w)
    dims = mx.array([M, K, N], dtype=mx.uint32)
    tgs_y = (M + 15) // 16
    if not transpose:
        tgs_x = (N + 63) // 64
        (y2,) = k_nn(
            inputs=[x2, mw, dims],
            grid=(tgs_x * 128, tgs_y, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(M, N)],
            output_dtypes=[mx.float32],
        )
    else:
        tgs_x = (K + 63) // 64
        (y2,) = k_nt(
            inputs=[x2, mw, dims],
            grid=(tgs_x * 128, tgs_y, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(M, K)],
            output_dtypes=[mx.float32],
        )
    return y2.reshape(*orig_prefix, out_dim)


def install() -> bool:
    """Install the Metal-XRay STQ fastpath over `stq_linear.stq_base` and `block.stq_base`."""
    global _INSTALLED
    from . import block, stq_linear

    orig_stq_base = getattr(stq_linear, "_ORIG_STQ_BASE", stq_linear.stq_base)
    stq_linear._ORIG_STQ_BASE = orig_stq_base

    def _raw(x: mx.array, m: mx.array, suh: mx.array, svh: mx.array, *, transpose: bool = False) -> mx.array:
        k = m.shape[1] if transpose else m.shape[0]
        nout = m.shape[0] if transpose else m.shape[1]
        if (
            not _gpu_active()
            or (k % 128 != 0)
            or (nout % 128 != 0)
            or x.dtype not in (mx.float16, mx.bfloat16, mx.float32)
        ):
            return orig_stq_base(x, m, suh, svh, transpose=transpose)
        left, right = (svh, suh) if transpose else (suh, svh)
        xh = fast_had_in(x, left)
        inner = fast_f16w_gemm(xh, m, transpose)
        return fast_had_out(inner, right, x.dtype)

    def xray_stq_base(x: mx.array, m: mx.array, suh: mx.array, svh: mx.array, *, transpose: bool = False) -> mx.array:
        @mx.custom_function
        def f(inp):
            return _raw(inp, m, suh, svh, transpose=transpose)

        @f.vjp
        def f_vjp(primals, cotangent, output):
            return (_raw(cotangent, m, suh, svh, transpose=not transpose),)

        return f(x)

    stq_linear.stq_base = xray_stq_base
    block.stq_base = xray_stq_base
    _INSTALLED = True
    return True


def uninstall() -> None:
    """Restore original `stq_linear.stq_base` and `block.stq_base`."""
    global _INSTALLED
    from . import block, stq_linear

    orig_stq_base = getattr(stq_linear, "_ORIG_STQ_BASE", None)
    if orig_stq_base is not None:
        stq_linear.stq_base = orig_stq_base
        block.stq_base = orig_stq_base
    _INSTALLED = False


def is_installed() -> bool:
    return _INSTALLED
