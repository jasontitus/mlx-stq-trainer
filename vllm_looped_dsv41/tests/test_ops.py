"""The torch ops against the trainer's MLX ops (reference arrays written by exl3_mlx/loop.py on CPU).

    OPS_REF=<npz> python -m pytest vllm_looped_dsv41/tests/test_ops.py

The npz holds bf16-rounded inputs (as fp32), the fp32 parameters and MLX's bf16 outputs. fp32 summation order differs
between MLX and torch, so a few elements may round to the neighbouring bf16 value; everything else must be identical.
"""
import os

import numpy as np
import pytest
import torch

from vllm_looped_dsv41 import ops

REF = os.environ.get("OPS_REF")


@pytest.fixture(scope="module")
def ref():
    if not REF or not os.path.exists(REF):
        pytest.skip("OPS_REF not set")
    return {k: torch.from_numpy(v) for k, v in np.load(REF).items()}


def _close_bf16(got, want, max_frac=0.002):
    got, want = got.float(), want.float()
    diff = (got != want)
    frac = diff.float().mean().item()
    # a mismatch may only be one bf16 ulp (2^-7 relative)
    rel = ((got - want).abs() / want.abs().clamp_min(1e-30))[diff]
    assert frac <= max_frac, f"{frac:.4%} of elements differ"
    if rel.numel():
        assert rel.max().item() <= 2 ** -7 + 1e-6, f"max rel diff {rel.max().item()}"


def test_entry_matches_mlx(ref):
    out = ops.entry_apply(ref["anchor"].bfloat16(), ref["s"].bfloat16(), ref["gs"], ref["gm"], ref["a"], ref["b"])
    assert out.dtype == torch.bfloat16
    _close_bf16(out, ref["out"])


def test_entry_forward_chunks_match_one_shot(ref):
    e = {k: ref[k] for k in ("gs", "gm", "a", "b")}
    one = ops.entry_forward(ref["anchor"].bfloat16(), ref["s"].bfloat16(), e, zero=False, chunk=10 ** 6)
    chunked = ops.entry_forward(ref["anchor"].bfloat16(), ref["s"].bfloat16(), e, zero=False, chunk=8)
    assert torch.equal(one, chunked)


def test_zero_entry_returns_the_anchor_itself():
    a = torch.randn(5, 4, 16).bfloat16()
    e = {"gs": torch.zeros(4, 16), "gm": torch.zeros(4, 16), "a": torch.zeros(32, 2), "b": torch.zeros(2, 16)}
    assert ops.entry_forward(a, torch.randn(5, 4, 16).bfloat16(), e, zero=True) is a


def test_zero_gates_are_an_exact_identity_through_entry_apply():
    # gs = gm = 0: x = a + 0 * (...) + 0 * delta == a exactly (a is bf16, so fp32 math round-trips)
    a = torch.randn(5, 4, 16).bfloat16()
    out = ops.entry_apply(a, torch.randn(5, 4, 16).bfloat16(), torch.zeros(4, 16), torch.zeros(4, 16),
                          torch.randn(32, 2), torch.randn(2, 16))
    assert torch.equal(out, a)


def test_loop_cd_matches_mlx(ref):
    out = ops.loop_cd(ref["s"].bfloat16(), ref["anchor"].bfloat16(), 0.25)
    _close_bf16(out, ref["cd"])


def test_loop_cd_pass():
    assert ops.loop_cd_pass(0.25, "first", 2) == 0
    assert ops.loop_cd_pass(0.25, "prev", 3) == 1
    assert ops.loop_cd_pass(0.0, "first", 2) is None
    assert ops.loop_cd_pass(0.25, "first", 1) is None
    with pytest.raises(ValueError):
        ops.loop_cd_pass(0.25, "last", 2)


def test_lora_delta_is_true_fp32():
    x = torch.randn(7, 64).bfloat16()
    a, b = torch.randn(64, 4), torch.randn(4, 32)
    want = 2.0 * ((x.double() @ a.double()) @ b.double())
    got = ops.lora_delta(x, a, b, 2.0)
    assert got.dtype == torch.float32
    rel = ((got.double() - want).abs().max() / want.abs().max()).item()
    assert rel < 1e-6, rel  # fp32 (TF32 would be ~1e-3)


FP8_REF = os.environ.get("FP8_REF")


def test_fake_fp8_g32_bit_exact_vs_trainer():
    if not FP8_REF or not os.path.exists(FP8_REF):
        pytest.skip("FP8_REF not set")
    d = np.load(FP8_REF)
    got = ops.fake_fp8_g32(torch.from_numpy(d["x"]).bfloat16())
    assert torch.equal(got.float(), torch.from_numpy(d["q"]))


def test_delta_rms_match_and_omega_validation():
    torch.manual_seed(12)
    anchor = torch.randn(5, 4, 16).bfloat16()
    s = torch.randn(5, 4, 16).bfloat16()
    e = {
        "gs": torch.randn(4, 16) * 0.2,
        "gm": torch.randn(4, 16) * 1.5,
        "a": torch.randn(32, 4) * 0.1,
        "b": torch.randn(4, 16) * 0.1,
    }
    one = ops.entry_forward(anchor, s, e, zero=False, chunk=64, delta_rms_match=True)
    chunked = ops.entry_forward(anchor, s, e, zero=False, chunk=2, delta_rms_match=True)
    plain = ops.entry_forward(anchor, s, e, zero=False, chunk=64, delta_rms_match=False)
    assert torch.equal(one, chunked) and not torch.equal(one, plain)
    with pytest.raises(ValueError, match="loop_cd_omega"):
        ops.loop_cd_pass(-0.1, "prev", 2)
    with pytest.raises(ValueError, match="loop_cd_omega"):
        ops.loop_cd_pass(float("nan"), "prev", 2)
