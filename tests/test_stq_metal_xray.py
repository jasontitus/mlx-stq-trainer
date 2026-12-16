"""CPU-safe unit tests for `exl3_mlx.stq_metal_xray` and `EXL3_SKIP_VAL` validation offload."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools"))

from exl3_mlx import block, stq_linear, stq_metal_xray  # noqa: E402
import loop_sft_train as lst  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_device_and_clean_xray():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    stq_metal_xray.uninstall()
    try:
        yield
    finally:
        stq_metal_xray.uninstall()
        mx.set_default_device(prev)


def test_install_uninstall_idempotent_and_cpu_exact():
    rng = np.random.default_rng(42)
    x = mx.array(rng.standard_normal((7, 256)).astype(np.float32)).astype(mx.bfloat16)
    m = mx.array(rng.standard_normal((256, 128)).astype(np.float16))
    suh = mx.array(rng.uniform(0.5, 1.5, (256,)).astype(np.float32))
    svh = mx.array(rng.uniform(0.5, 1.5, (128,)).astype(np.float32))
    cot = mx.array(rng.standard_normal((7, 128)).astype(np.float32)).astype(mx.bfloat16)

    (ref_y,), (ref_dx,) = mx.vjp(lambda z: stq_linear.stq_base(z, m, suh, svh), [x], [cot])
    mx.eval(ref_y, ref_dx)

    assert not stq_metal_xray.is_installed()
    assert stq_metal_xray.install() is True
    assert stq_metal_xray.is_installed()
    assert block.stq_base is stq_linear.stq_base

    (cand_y,), (cand_dx,) = mx.vjp(lambda z: stq_linear.stq_base(z, m, suh, svh), [x], [cot])
    mx.eval(cand_y, cand_dx)

    np.testing.assert_array_equal(np.array(ref_y.astype(mx.float32)), np.array(cand_y.astype(mx.float32)))
    np.testing.assert_array_equal(np.array(ref_dx.astype(mx.float32)), np.array(cand_dx.astype(mx.float32)))

    stq_metal_xray.uninstall()
    assert not stq_metal_xray.is_installed()


def test_skip_val_env_preserves_zero_latency_record(monkeypatch):
    monkeypatch.setenv("EXL3_SKIP_VAL", "1")
    fake_rows = [{"input_ids": [1, 2, 3], "loss_start": 1}] * 8
    rec = lst.val_record(None, fake_rows, [1, 2, 3], 2.0, 24576, False, 60, "val")
    assert rec == {"event": "val_offloaded", "step": 60, "rows": 8, "t_val_s": 0.0}
