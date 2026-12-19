"""Parity and edge-case tests for Metal-XRay fused H128-QMM MoE & dense STQ kernels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import mlx.core as mx  # noqa: E402

from exl3_mlx import metal_xray_kernels as mxk  # noqa: E402
from exl3_mlx import qmm_moe, stq_linear  # noqa: E402


@pytest.mark.skipif(not mx.metal.is_available(), reason="Apple Metal GPU required")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("fast_routing", ["0", "1"])
def test_qmm_had_fused_fwd_bwd_parity(monkeypatch, tmp_path, dtype, fast_routing):
    monkeypatch.setenv("EXL3_FAST_ROUTING", fast_routing)
    mx.random.seed(2026)
    rng = np.random.default_rng(1214)

    n_exp, d_in, d_inter, t_len, k_top = 16, 256, 384, 37, 4
    limit = 3.5
    mode_name = "h128_affine2_128"
    kw = qmm_moe.QMM_MODES[mode_name]

    def _pack(shape):
        w = mx.array((rng.standard_normal(shape) * 0.08).astype(np.float32))
        q = mx.quantize(w, **kw)
        return (q[0], q[1], q[2] if len(q) > 2 else None)

    q1 = _pack((n_exp, d_inter, d_in))
    q3 = _pack((n_exp, d_inter, d_in))
    q2 = _pack((n_exp, d_in, d_inter))
    had_scales = (
        (
            mx.array(rng.uniform(0.6, 1.4, size=(n_exp, d_in)).astype(np.float32)),
            mx.array(rng.uniform(0.6, 1.4, size=(n_exp, d_inter)).astype(np.float32)),
        ),
        (
            mx.array(rng.uniform(0.6, 1.4, size=(n_exp, d_in)).astype(np.float32)),
            mx.array(rng.uniform(0.6, 1.4, size=(n_exp, d_inter)).astype(np.float32)),
        ),
        (
            mx.array(rng.uniform(0.6, 1.4, size=(n_exp, d_inter)).astype(np.float32)),
            mx.array(rng.uniform(0.6, 1.4, size=(n_exp, d_in)).astype(np.float32)),
        ),
    )
    bank = qmm_moe.QMMExpertBank(
        q1, q3, q2, mode_name, pin_gpu=True, token_chunk=16, had_scales=had_scales
    )

    x = mx.array((rng.standard_normal((t_len, d_in)) * 0.5).astype(np.float32)).astype(dtype)
    idx_np = rng.integers(0, n_exp, size=(t_len, k_top)).astype(np.int32)
    idx_np[0, 1] = -1
    idx_np[5, :] = np.array([3, 3, 3, 3], dtype=np.int32)  # all-duplicate expert row
    idx_np[11, :] = np.array([-1, -1, -1, -1], dtype=np.int32)  # all-masked row
    idx_np[19, 3] = -1
    idx = mx.array(idx_np)
    rw = mx.softmax(mx.array(rng.standard_normal((t_len, k_top)).astype(np.float32)), axis=-1)
    cot = mx.array((rng.standard_normal((t_len, d_in)) * 0.4).astype(np.float32))
    mx.eval(x, idx, rw, cot)

    monkeypatch.setenv("EXL3_METAL_XRAY_QMM_HAD", "0")
    monkeypatch.setenv("EXL3_METAL_XRAY_FAST", "0")
    y_ref = bank.forward([x], [idx], [rw], limit)[0]
    dxs_ref, dws_ref = bank.backward([x], [idx], [rw], [cot], limit)
    mx.eval(y_ref, dxs_ref[0], dws_ref[0])

    monkeypatch.setenv("EXL3_METAL_XRAY_QMM_HAD", "1")
    y_fast = bank.forward([x], [idx], [rw], limit)[0]
    dxs_fast, dws_fast = bank.backward([x], [idx], [rw], [cot], limit)
    mx.eval(y_fast, dxs_fast[0], dws_fast[0])

    # Verify single FWHT-128 kernel matches IEEE-754 float64 Sylvester oracle to < 2e-6 (true 24-bit FP32,
    # whereas stq.hadamard128 uses MLX Metal TF32 matmul with ~1.9e-3 error).
    if dtype == mx.float32:
        import math

        h64 = np.ones((1, 1), dtype=np.float64)
        for _ in range(7):
            h64 = np.block([[h64, h64], [h64, -h64]])
        h64 /= math.sqrt(128.0)
        x_np = np.asarray(x, dtype=np.float64)
        s0_np = np.asarray(had_scales[0][0][0], dtype=np.float64)
        ora = ((x_np * s0_np).reshape(t_len, d_in // 128, 128) @ h64).reshape(t_len, d_in).astype(np.float32)
        got = np.asarray(
            mxk.qmm_had_single_in(x, had_scales[0][0], mx.zeros((t_len,), dtype=mx.uint32), out_dtype=mx.float32)
        )
        assert float(np.max(np.abs(got - ora))) < 2e-6

    # Compare against MLX CPU-stream IEEE-754 FP32 stq.hadamard128 (or GPU TF32 within 5e-3)
    tol = 5e-3 if dtype in (mx.float32, mx.float16) else 1.6e-2
    y_rel = float(mx.max(mx.abs(y_ref - y_fast))) / max(1e-6, float(mx.max(mx.abs(y_ref))))
    dx_rel = float(mx.max(mx.abs(dxs_ref[0] - dxs_fast[0]))) / max(1e-6, float(mx.max(mx.abs(dxs_ref[0]))))
    dw_rel = float(mx.max(mx.abs(dws_ref[0] - dws_fast[0]))) / max(1e-6, float(mx.max(mx.abs(dws_ref[0]))))
    assert y_rel <= tol, f"forward rel diff {y_rel} > {tol}"
    assert dx_rel <= tol, f"dx rel diff {dx_rel} > {tol}"
    assert dw_rel <= tol, f"dw rel diff {dw_rel} > {tol}"

    # Also verify DiskStreamedQMMBank inherits the exact fused path bit-for-bit
    disk_path = tmp_path / "layer_test.safetensors"
    disk_bank = qmm_moe.DiskStreamedQMMBank.from_bank(bank, disk_path)
    y_disk = disk_bank.forward([x], [idx], [rw], limit)[0]
    dxs_disk, dws_disk = disk_bank.backward([x], [idx], [rw], [cot], limit)
    mx.eval(y_disk, dxs_disk[0], dws_disk[0])
    assert np.array_equal(np.asarray(y_fast), np.asarray(y_disk))
    assert np.array_equal(np.asarray(dxs_fast[0]), np.asarray(dxs_disk[0]))
    assert np.array_equal(np.asarray(dws_fast[0]), np.asarray(dws_disk[0]))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Apple Metal GPU required")
def test_qmm_had_edge_cases_and_single_output_vjp(monkeypatch):
    monkeypatch.setenv("EXL3_METAL_XRAY_QMM_HAD", "1")
    rng = np.random.default_rng(77)
    x_empty = mx.zeros((0, 128), dtype=mx.bfloat16)
    tok_empty = mx.zeros((0,), dtype=mx.uint32)
    s = mx.ones((4, 128), dtype=mx.float32)
    o1, o3 = mxk.qmm_tok_had_dual_in(x_empty, tok_empty, tok_empty, tok_empty, s, s, 2)
    assert o1.shape == (0, 128) and o3.shape == (0, 128)
    g_empty = mx.grad(
        lambda z: mx.sum(mxk.qmm_tok_had_dual_in(z, tok_empty, tok_empty, tok_empty, s, s, 2)[0])
    )(x_empty)
    g_single_empty = mx.grad(lambda z: mx.sum(mxk.qmm_had_single_in(z, s, tok_empty)))(x_empty)
    mx.eval(g_empty, g_single_empty)
    assert g_empty.shape == (0, 128) and g_single_empty.shape == (0, 128)

    # 4-byte-offset sliced scale views (non-16B-aligned packed_float4 check) + shape mismatch guard
    raw_flat = mx.array(rng.uniform(0.5, 1.5, size=(1 + 4 * 128,)).astype(np.float32))
    s1_unaligned = raw_flat[1 : 1 + 4 * 128].reshape(4, 128)
    with pytest.raises(ValueError):
        mxk.qmm_tok_had_dual_in(
            mx.ones((2, 128)), mx.zeros((4,), dtype=mx.uint32), mx.zeros((4,), dtype=mx.uint32),
            mx.zeros((4,), dtype=mx.uint32), mx.ones((4, 128)), mx.ones((3, 128)), 2,
        )

    # Differentiate only wrt first output and verify Parseval analytic gradient: 2*x*(s1[e0]^2 + s1[e1]^2)
    x = mx.array(rng.standard_normal((4, 128)).astype(np.float32))
    tok = mx.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=mx.uint32)
    inv = mx.arange(8, dtype=mx.uint32)
    se = mx.array([1, 2, 0, 3, 1, 0, 2, 3], dtype=mx.uint32)
    s3 = mx.array(rng.uniform(0.5, 1.5, size=(4, 128)).astype(np.float32))

    def loss_only_first(inp):
        a, _ = mxk.qmm_tok_had_dual_in(inp, tok, inv, se, s1_unaligned, s3, 2)
        return mx.sum(a * a)

    g = mx.grad(loss_only_first)(x)
    mx.eval(g)
    s1_np = np.asarray(s1_unaligned)
    se_np = np.asarray(se)
    expected_g = 2.0 * np.asarray(x) * (s1_np[se_np[0::2]] ** 2 + s1_np[se_np[1::2]] ** 2)
    assert g.shape == (4, 128) and np.allclose(np.asarray(g), expected_g, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Apple Metal GPU required")
def test_stq_trunk_fastpath_install_parity():
    from exl3_mlx import stq_metal_xray

    rng = np.random.default_rng(91)
    m = mx.array((rng.standard_normal((256, 128)) * 0.05).astype(np.float16))
    suh = mx.array(rng.uniform(0.7, 1.3, size=(256,)).astype(np.float32))
    svh = mx.array(rng.uniform(0.7, 1.3, size=(128,)).astype(np.float32))
    x = mx.array((rng.standard_normal((24, 256)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    cot = mx.array((rng.standard_normal((24, 128)) * 0.5).astype(np.float32)).astype(mx.bfloat16)

    orig_fn = getattr(stq_linear, "_ORIG_STQ_BASE", stq_linear.stq_base)
    [y_ref], [dx_ref] = mx.vjp(lambda z: orig_fn(z, m, suh, svh), [x], [cot])
    mx.eval(y_ref, dx_ref)

    try:
        assert mxk.install_stq_trunk_fastpath() is True
        [y_fast], [dx_fast] = mx.vjp(lambda z: stq_linear.stq_base(z, m, suh, svh), [x], [cot])
        mx.eval(y_fast, dx_fast)
        assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_fast.astype(mx.float32)))) < 2e-2
        assert float(mx.max(mx.abs(dx_ref.astype(mx.float32) - dx_fast.astype(mx.float32)))) < 2e-2
    finally:
        stq_metal_xray.uninstall()
