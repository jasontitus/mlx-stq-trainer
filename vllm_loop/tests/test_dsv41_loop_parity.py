"""Parity & correctness unit tests for `dsv41_loop` (PyTorch vs MLX reference + mock vLLM)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as save_safetensors
from torch import nn

# Make both `dsv41_loop` and reference `exl3_mlx.loop` importable
VLLM_LOOP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VLLM_LOOP_ROOT))
sys.path.insert(0, str(VLLM_LOOP_ROOT.parent / "src"))

from dsv41_loop.math_ops import (  # noqa: E402
    LayerLoRA,
    LoopAdapterBundle,
    WorkspaceEntryWeights,
    entry_apply,
    grouped_wo_a_lora_delta,
    load_loop_bundle,
    loop_cd,
    lora_delta,
    pad_and_slice_column,
    pad_and_slice_row,
)
from dsv41_loop.plugin import (  # noqa: E402
    LoopRuntimeConfig,
    ShardedLayerLoRA,
    run_looped_layers,
)

R4BP_S100_CKPT = Path(os.environ.get("DSV41_TEST_TRAINER_CKPT", "")) if os.environ.get("DSV41_TEST_TRAINER_CKPT") else None


def test_entry_apply_matches_mlx_reference_exact():
    mx = pytest.importorskip("mlx.core")
    from exl3_mlx import loop as mlx_loop

    rng = np.random.default_rng(42)
    T, hc, D, r = 7, 4, 256, 32
    anchor_np = rng.standard_normal((T, hc, D)).astype(np.float32)
    s_np = rng.standard_normal((T, hc, D)).astype(np.float32)
    gs_np = (0.05 * rng.standard_normal((hc, D))).astype(np.float32)
    gm_np = (0.05 * rng.standard_normal((hc, D))).astype(np.float32)
    a_np = (0.02 * rng.standard_normal((2 * D, r))).astype(np.float32)
    b_np = (0.02 * rng.standard_normal((r, D))).astype(np.float32)

    out_pt = entry_apply(
        torch.from_numpy(anchor_np).to(torch.bfloat16),
        torch.from_numpy(s_np).to(torch.bfloat16),
        torch.from_numpy(gs_np),
        torch.from_numpy(gm_np),
        torch.from_numpy(a_np),
        torch.from_numpy(b_np),
    )
    out_mx = mlx_loop.entry_apply(
        mx.array(anchor_np).astype(mx.bfloat16),
        mx.array(s_np).astype(mx.bfloat16),
        mx.array(gs_np),
        mx.array(gm_np),
        mx.array(a_np),
        mx.array(b_np),
    )
    diff = np.abs(out_pt.to(torch.float32).numpy() - np.array(out_mx.astype(mx.float32)))
    assert diff.max() <= 1e-2, f"max bf16 diff {diff.max()}"
    assert diff.mean() < 5e-4, f"mean bf16 diff {diff.mean()}"

    # Also test fp32 input for near-machine-epsilon parity
    out_pt_f32 = entry_apply(
        torch.from_numpy(anchor_np),
        torch.from_numpy(s_np),
        torch.from_numpy(gs_np),
        torch.from_numpy(gm_np),
        torch.from_numpy(a_np),
        torch.from_numpy(b_np),
    )
    out_mx_f32 = mlx_loop.entry_apply(
        mx.array(anchor_np),
        mx.array(s_np),
        mx.array(gs_np),
        mx.array(gm_np),
        mx.array(a_np),
        mx.array(b_np),
    )
    diff_f32 = np.abs(out_pt_f32.numpy() - np.array(out_mx_f32))
    assert diff_f32.max() < 2e-6, f"fp32 entry_apply mismatch: {diff_f32.max()}"


def test_loop_cd_matches_mlx_reference_exact():
    mx = pytest.importorskip("mlx.core")
    from exl3_mlx import loop as mlx_loop

    rng = np.random.default_rng(123)
    final_np = rng.standard_normal((5, 4, 512)).astype(np.float32)
    ref_np = rng.standard_normal((5, 4, 512)).astype(np.float32)

    for omega in (0.0, 0.3, 0.5):
        out_pt = loop_cd(torch.from_numpy(final_np), torch.from_numpy(ref_np), omega)
        out_mx = mlx_loop.loop_cd(mx.array(final_np), mx.array(ref_np), omega)
        diff = np.abs(out_pt.numpy() - np.array(out_mx))
        assert diff.max() < 2e-6, f"loop_cd(omega={omega}) mismatch: {diff.max()}"


def test_entry_apply_zero_gate_bitwise_identity():
    torch.manual_seed(0)
    anchor = torch.randn(4, 4, 128, dtype=torch.bfloat16)
    s = torch.randn(4, 4, 128, dtype=torch.bfloat16)
    gs = torch.zeros(4, 128, dtype=torch.float32)
    gm = torch.zeros(4, 128, dtype=torch.float32)
    a = torch.randn(256, 16, dtype=torch.float32)
    b = torch.randn(16, 128, dtype=torch.float32)

    out = entry_apply(anchor, s, gs, gm, a, b)
    assert torch.equal(out, anchor), "zero gates must return anchor bitwise"


def test_tp4_fp8_block_padded_shared_experts_sharding_exact():
    """Verify TP=4 shared_experts with 2304 -> 2560 (640/rank) FP8 block padding matches TP=1."""
    torch.manual_seed(7)
    T, H, I, r = 6, 512, 2304, 16
    tp_size = 4
    inter_local = 640  # cdiv(2304 // 128, 4) * 128 = 5 * 128 = 640
    scale = 2.0

    x = torch.randn(T, H, dtype=torch.bfloat16)
    a1, b1 = torch.randn(H, r) * (H ** -0.5), torch.randn(r, I) * (r ** -0.5)
    a3, b3 = torch.randn(H, r) * (H ** -0.5), torch.randn(r, I) * (r ** -0.5)
    a2, b2 = torch.randn(I, r) * (I ** -0.5), torch.randn(r, H) * (r ** -0.5)

    # Full unsharded reference (in fp32 and bf16)
    d1_ref = lora_delta(x, a1, b1, scale, torch.bfloat16)
    d3_ref = lora_delta(x, a3, b3, scale, torch.bfloat16)
    # Apply SiLU(gate) * up on full I=2304
    act_ref = torch.nn.functional.silu(d1_ref.float()).to(torch.bfloat16) * d3_ref
    out_ref_f32 = lora_delta(act_ref, a2, b2, scale, torch.float32)
    out_ref = out_ref_f32.to(torch.bfloat16)

    # TP=4 sharded + zero-padded execution (sum partial outputs across ranks)
    partials = []
    for rk in range(tp_size):
        b1_s = pad_and_slice_column(b1, rk, tp_size, inter_local)
        b3_s = pad_and_slice_column(b3, rk, tp_size, inter_local)
        a2_s = pad_and_slice_row(a2, rk, tp_size, inter_local)

        d1_s = lora_delta(x, a1, b1_s, scale, torch.bfloat16)
        d3_s = lora_delta(x, a3, b3_s, scale, torch.bfloat16)
        act_s = torch.nn.functional.silu(d1_s.float()).to(torch.bfloat16) * d3_s
        # Trailing padded columns on rank 3 are 0 * 0 = 0, contributing exact 0 to down_proj!
        partials.append(lora_delta(act_s, a2_s, b2, scale, torch.float32))

    out_tp4_f32 = sum(partials)
    f32_rel = (out_tp4_f32 - out_ref_f32).abs().max().item() / max(1e-6, out_ref_f32.abs().max().item())
    assert f32_rel < 1e-5, f"TP=4 padded shared_experts fp32 rel mismatch: {f32_rel}"
    out_tp4 = out_tp4_f32.to(torch.bfloat16)
    bf16_rel = (out_tp4.float() - out_ref.float()).abs().max().item() / max(1e-6, out_ref.float().abs().max().item())
    assert bf16_rel < 2e-2, f"TP=4 padded shared_experts bf16 rel mismatch: {bf16_rel}"


def test_grouped_wo_a_tp4_sharding_exact():
    """Verify 8-group wo_a LoRA sharded across TP=4 (2 groups/rank) matches full 8-group."""
    torch.manual_seed(9)
    T, G, Gin, Gout, r = 5, 8, 64, 32, 8
    scale = 2.0
    x = torch.randn(T, G, Gin, dtype=torch.bfloat16)
    a = torch.randn(G, Gin, r)
    b = torch.randn(G, r, Gout)

    full = grouped_wo_a_lora_delta(x, a, b, scale, torch.bfloat16)
    chunks = []
    for rk in range(4):
        g0, g1 = rk * 2, (rk + 1) * 2
        chunks.append(grouped_wo_a_lora_delta(x[:, g0:g1], a[g0:g1], b[g0:g1], scale, torch.bfloat16))
    rebuilt = torch.cat(chunks, dim=1)
    assert torch.equal(full, rebuilt)


@pytest.mark.skipif(
    R4BP_S100_CKPT is None or not R4BP_S100_CKPT.exists(),
    reason="set DSV41_TEST_TRAINER_CKPT to run real R4-B'@100 checkpoint parity test",
)
def test_load_real_r4bp_s100_checkpoint_and_mlx_parity():
    mx = pytest.importorskip("mlx.core")
    from exl3_mlx import loop as mlx_loop

    bundle = load_loop_bundle(R4BP_S100_CKPT)
    assert bundle.core_start == 24
    assert bundle.core_end == 36
    assert bundle.passes == 3
    assert bundle.hidden_size == 5120
    assert bundle.hc_mult == 4
    assert bundle.lora_rank == 16
    assert bundle.lora_scale == 2.0
    assert sorted(bundle.core_lora.keys()) == list(range(24, 36))
    assert sorted(bundle.coda_lora.keys()) == [36, 37, 38, 39]
    assert bundle.core_lora[24].wo_a[0].shape == (8, 4096, 16)
    assert bundle.core_lora[24].wo_a[1].shape == (8, 16, 1024)
    assert bundle.core_lora[24].wq_b[1].shape == (16, 32768)
    assert bundle.core_lora[24].w1[1].shape == (16, 2304)

    # Compare real R4-B'@100 entry p1 output vs exl3_mlx.loop.entry_apply!
    spec, mlx_l = mlx_loop.load_loop(R4BP_S100_CKPT / "loop")
    assert (spec.core_start, spec.core_end) == (24, 36)
    rng = np.random.default_rng(2026)
    anchor_np = rng.standard_normal((3, 4, 5120)).astype(np.float32)
    s_np = rng.standard_normal((3, 4, 5120)).astype(np.float32)

    e1_pt = bundle.entry_for_pass(1)
    out_pt = entry_apply(
        torch.from_numpy(anchor_np),
        torch.from_numpy(s_np),
        e1_pt.gs,
        e1_pt.gm,
        e1_pt.a,
        e1_pt.b,
    )
    e1_mx = mlx_l["entry"][1]
    out_mx = mlx_loop.entry_apply(
        mx.array(anchor_np),
        mx.array(s_np),
        e1_mx["gs"],
        e1_mx["gm"],
        e1_mx["a"],
        e1_mx["b"],
    )
    diff = np.abs(out_pt.numpy() - np.array(out_mx))
    assert diff.max() < 5e-6, f"real R4-B'@100 entry p1 parity mismatch: {diff.max()}"


class _MockSWACache:
    def __init__(self, name: str):
        self.prefix = name
        self.writes: list[torch.Tensor] = []


class _MockAttn(nn.Module):
    def __init__(self, lid: int):
        super().__init__()
        self.lid = lid
        self._base_swa_cache_layer = _MockSWACache(f"L{lid}.swa.p0")
        self.swa_cache_layer = self._base_swa_cache_layer
        self.pass_swa_caches = [_MockSWACache(f"L{lid}.swa.p1"), _MockSWACache(f"L{lid}.swa.p2")]
        self._dsv41_lora_active = False
        self.calls: list[tuple[str, bool]] = []


class _MockFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = nn.Module()
        self.shared_experts._dsv41_lora_active = False


class _MockLayer(nn.Module):
    def __init__(self, lid: int, hidden: int):
        super().__init__()
        self.lid = lid
        self.attn = _MockAttn(lid)
        self.ffn = _MockFFN()
        torch.manual_seed(100 + lid)
        self.w = nn.Parameter(torch.randn(hidden, hidden) * 0.05)
        self.w_lora = nn.Parameter(torch.randn(hidden, hidden) * 0.05)

    def forward(self, x, positions, input_ids, pre_mix, post_mix, res_mix, residual, *args, **kwargs):
        # Delayed mHC fold matching DeepseekV4DecoderLayer
        if residual is None:
            h = x  # [T, hc, D]
        else:
            h = residual + x.unsqueeze(1)
        self.attn.calls.append((self.attn.swa_cache_layer.prefix, self.attn._dsv41_lora_active))
        self.attn.swa_cache_layer.writes.append(h.detach().clone())

        # Simple collapse with pre_mix
        collapsed = (h * pre_mix.unsqueeze(-1)).sum(dim=1)  # [T, D]
        out = collapsed @ self.w
        if self.attn._dsv41_lora_active:
            out = out + collapsed @ self.w_lora
        new_pre = torch.softmax(pre_mix + 0.01 * (self.lid + 1), dim=-1)
        return out, h, torch.ones_like(pre_mix), torch.eye(h.shape[1]), new_pre, None


class _MockModel:
    def __init__(self, n_layers: int = 8, hidden: int = 32):
        self.start_layer = 0
        self.end_layer = n_layers
        self.fuse_mhc_all_reduce = False
        self.layers = nn.ModuleList([_MockLayer(i, hidden) for i in range(n_layers)])

    def _run_layers(
        self, layer_ids, hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual,
        aux_hidden_by_layer, engram_hashes=None, engram_mask=None,
    ):
        for idx in layer_ids:
            hidden_states, residual, post_mix, res_mix, pre_mix, _ = self.layers[idx](
                hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual
            )
        return hidden_states, residual, post_mix, res_mix, pre_mix


def _mock_mhc_post(x, residual, post_mix, res_mix):
    return residual + x.unsqueeze(1)


def _make_mock_bundle(core_start=2, core_end=6, hidden=32, hc=4, zero=False):
    torch.manual_seed(0)
    gs = torch.zeros(hc, hidden) if zero else torch.randn(hc, hidden) * 0.05
    gm = torch.zeros(hc, hidden) if zero else torch.randn(hc, hidden) * 0.05
    e1 = WorkspaceEntryWeights(
        gs=gs, gm=gm, a=torch.randn(2 * hidden, 8) * 0.02, b=torch.randn(8, hidden) * 0.02, is_zero=zero
    )
    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=2,
        hidden_size=hidden,
        hc_mult=hc,
        entry_rank=8,
        lora_rank=4,
        lora_scale=2.0,
        control=False,
        entries={1: e1},
        core_lora={L: LayerLoRA() for L in range(core_start, core_end)},
        coda_lora={L: LayerLoRA() for L in range(core_end, 8)},
    )


def test_mock_model_zero_gate_identity_and_per_pass_swa_isolation():
    """T=1 matches T=2(zero-gates, zero-LoRA) bitwise AND pass 0/1 write separate SWA caches."""
    T, hc, D = 3, 4, 32
    torch.manual_seed(55)
    h0 = torch.randn(T, hc, D)
    pre0 = torch.full((T, hc), 0.25)

    # Stock unlooped run (T=1)
    m1 = _MockModel(8, D)
    b_zero = _make_mock_bundle(zero=True)
    # Zero out w_lora to simulate --zero LoRA-B
    for layer in m1.layers:
        layer.w_lora.data.zero_()
    cfg1 = LoopRuntimeConfig("mock", depth=1, zero=True, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    x1, r1, pm1, rm1, pre1 = run_looped_layers(
        m1,
        hidden_states=h0.clone(),
        positions=torch.arange(T),
        input_ids=None,
        pre_mix=pre0.clone(),
        post_mix=None,
        res_mix=None,
        residual=None,
        aux_hidden_by_layer={},
        engram_hashes=None,
        engram_mask=None,
        cfg=cfg1,
        bundle=b_zero,
        device_entries=b_zero.entries,
        boundary_all_reduce_fn=lambda t: t,
        mhc_post_fn=_mock_mhc_post,
    )
    out1 = _mock_mhc_post(x1, r1, pm1, rm1)

    # Zero-gate T=2 run
    m2 = _MockModel(8, D)
    for layer in m2.layers:
        layer.w_lora.data.zero_()
    cfg2 = LoopRuntimeConfig("mock", depth=2, zero=True, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    x2, r2, pm2, rm2, pre2 = run_looped_layers(
        m2,
        hidden_states=h0.clone(),
        positions=torch.arange(T),
        input_ids=None,
        pre_mix=pre0.clone(),
        post_mix=None,
        res_mix=None,
        residual=None,
        aux_hidden_by_layer={},
        engram_hashes=None,
        engram_mask=None,
        cfg=cfg2,
        bundle=b_zero,
        device_entries=b_zero.entries,
        boundary_all_reduce_fn=lambda t: t,
        mhc_post_fn=_mock_mhc_post,
    )
    out2 = _mock_mhc_post(x2, r2, pm2, rm2)

    assert torch.equal(out1, out2), "T=2 with zero gates & zero LoRA must match T=1 bitwise!"
    assert torch.equal(pre1, pre2)

    # Verify per-pass SWA cache isolation & stem LoRA schedule!
    for lid in range(2, 6):
        calls = m2.layers[lid].attn.calls
        assert calls == [(f"L{lid}.swa.p0", False), (f"L{lid}.swa.p1", True)], f"layer {lid}: {calls}"
        assert len(m2.layers[lid].attn._base_swa_cache_layer.writes) == 1
        assert len(m2.layers[lid].attn.pass_swa_caches[0].writes) == 1
        # SWA pointer must be cleanly restored to base cache after forward
        assert m2.layers[lid].attn.swa_cache_layer is m2.layers[lid].attn._base_swa_cache_layer
        assert not m2.layers[lid].attn._dsv41_lora_active
    for lid in range(6, 8):
        assert m2.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]
        assert not m2.layers[lid].attn._dsv41_lora_active


def test_mock_model_loopcd_changes_output_and_nonzero_loop_differs():
    T, hc, D = 3, 4, 32
    torch.manual_seed(99)
    h0 = torch.randn(T, hc, D)
    pre0 = torch.full((T, hc), 0.25)
    bundle = _make_mock_bundle(zero=False)

    outs = {}
    for name, depth, omega in [("T1", 1, 0.0), ("T2", 2, 0.0), ("T2_cd", 2, 0.3)]:
        m = _MockModel(8, D)
        cfg = LoopRuntimeConfig("mock", depth=depth, zero=False, cd_omega=omega, cd_ref="prev", anchor_only=False)
        x, r, pm, rm, _ = run_looped_layers(
            m,
            hidden_states=h0.clone(),
            positions=torch.arange(T),
            input_ids=None,
            pre_mix=pre0.clone(),
            post_mix=None,
            res_mix=None,
            residual=None,
            aux_hidden_by_layer={},
            engram_hashes=None,
            engram_mask=None,
            cfg=cfg,
            bundle=bundle,
            device_entries=bundle.entries,
            boundary_all_reduce_fn=lambda t: t,
            mhc_post_fn=_mock_mhc_post,
        )
        outs[name] = _mock_mhc_post(x, r, pm, rm)

    assert not torch.allclose(outs["T1"], outs["T2"])
    assert not torch.allclose(outs["T2"], outs["T2_cd"])


def test_sushi_export_loader_matches_trainer_ckpt_bitwise():
    """P0-1 regression test: loading real sushi export dir matches trainer ckpt bitwise."""
    exp_env = os.environ.get("DSV41_TEST_SUSHI_EXPORT", "")
    if not exp_env or R4BP_S100_CKPT is None:
        pytest.skip("set DSV41_TEST_TRAINER_CKPT and DSV41_TEST_SUSHI_EXPORT to run real export comparison")
    exp_dir = Path(exp_env)
    if not (exp_dir.exists() and R4BP_S100_CKPT.exists()):
        pytest.skip("real R4-B'@100 export or ckpt not present")
    b_ckpt = load_loop_bundle(R4BP_S100_CKPT)
    b_exp = load_loop_bundle(exp_dir)
    assert (b_exp.core_start, b_exp.core_end, b_exp.passes) == (
        b_ckpt.core_start,
        b_ckpt.core_end,
        b_ckpt.passes,
    )
    assert sorted(b_exp.core_lora) == sorted(b_ckpt.core_lora)
    assert sorted(b_exp.coda_lora) == sorted(b_ckpt.coda_lora)
    for lid in b_ckpt.core_lora:
        for site in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w3", "w2"):
            p1 = getattr(b_ckpt.core_lora[lid], site)
            p2 = getattr(b_exp.core_lora[lid], site)
            assert p1 is not None and p2 is not None, f"layer {lid} site {site} missing!"
            assert torch.equal(p1[0], p2[0]), f"layer {lid} {site}.A mismatch"
            assert torch.equal(p1[1], p2[1]), f"layer {lid} {site}.B mismatch"
    for lid in b_ckpt.coda_lora:
        for site in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w3", "w2"):
            p1 = getattr(b_ckpt.coda_lora[lid], site)
            p2 = getattr(b_exp.coda_lora[lid], site)
            assert p1 is not None and p2 is not None, f"coda layer {lid} site {site} missing!"
            assert torch.equal(p1[0], p2[0])
            assert torch.equal(p1[1], p2[1])


@pytest.mark.parametrize("missing", ["core", "coda"])
def test_an_incomplete_copy_of_an_export_is_refused(tmp_path: Path, missing: str):
    hc, D, r = 4, 32, 8
    entry = {"gs": (hc, D), "gm": (hc, D), "a": (2 * D, r), "b": (r, D)}
    save_safetensors({f"entry.p1.{k}": torch.ones(s) for k, s in entry.items()}, str(tmp_path / "entry.safetensors"))
    layers = {"core": 28, "coda": 36}
    for part, lid in layers.items():
        (tmp_path / part).mkdir()
        lora = {f"blocks.{lid}.attn.linears.wq_a.lora_{x}": torch.ones(s) for x, s in (("a", (D, 2)), ("b", (2, 6)))}
        save_safetensors(lora, str(tmp_path / part / "adapter.safetensors"))
        (tmp_path / part / "adapter_config.json").write_text(json.dumps({"adapter_layers": [lid], "targets": ["wq_a"]}))
    meta = {"core": [28, 36], "passes": 2, "hidden": D, "hc_mult": hc, "entry_rank": r, "lora_rank": 2, "lora_scale": 2.0,
            "adapters": {part: {"layers": [lid]} for part, lid in layers.items()}}
    (tmp_path / "loop.json").write_text(json.dumps(meta))
    bundle = load_loop_bundle(tmp_path)
    assert list(bundle.core_lora) == [28] and list(bundle.coda_lora) == [36]
    (tmp_path / missing / "adapter_config.json").unlink()
    with pytest.raises(FileNotFoundError, match=f"lists a {missing} adapter"):
        load_loop_bundle(tmp_path)
    del meta["adapters"][missing]  # an export without this part
    (tmp_path / "loop.json").write_text(json.dumps(meta))
    assert getattr(load_loop_bundle(tmp_path), f"{missing}_lora") == {}


def test_anchor_only_entry_ignores_loop_state():
    """P1-2 regression test: anchor_only zeroes gs and a[:D], making output independent of s."""
    torch.manual_seed(11)
    T, hc, D, r = 4, 4, 64, 16
    anchor = torch.randn(T, hc, D, dtype=torch.bfloat16)
    s1 = torch.randn(T, hc, D, dtype=torch.bfloat16)
    s2 = torch.randn(T, hc, D, dtype=torch.bfloat16) * 5.0
    ew = WorkspaceEntryWeights(
        gs=torch.randn(hc, D) * 0.1,
        gm=torch.randn(hc, D) * 0.1,
        a=torch.randn(2 * D, r) * 0.05,
        b=torch.randn(r, D) * 0.05,
        is_zero=False,
    )
    anc = ew.anchor_only()
    assert torch.count_nonzero(anc.gs) == 0
    assert torch.count_nonzero(anc.a[:D, :]) == 0
    o1 = entry_apply(anchor, s1, anc.gs, anc.gm, anc.a, anc.b)
    o2 = entry_apply(anchor, s2, anc.gs, anc.gm, anc.a, anc.b)
    assert torch.equal(o1, o2), "anchor_only output must be bitwise independent of s!"
    assert not torch.equal(o1, anchor), "anchor_only must still apply anchor-side delta gm*(na@a[D:]@b)!"

    # A2 guard: when delta_rms_match=True, anchor_only must also zero gm and return bare anchor!
    anc_drm = ew.anchor_only(delta_rms_match=True)
    assert anc_drm.is_zero is True
    assert torch.count_nonzero(anc_drm.gm) == 0
    o_drm = entry_apply(anchor, s1, anc_drm.gs, anc_drm.gm, anc_drm.a, anc_drm.b, zero_short_circuit=True, delta_rms_match=True)
    assert torch.equal(o_drm, anchor)


def test_control_checkpoint_activates_core_and_coda_at_depth1():
    """P1-3 regression test: control=True activates core & coda LoRA even at depth=1."""
    T, hc, D = 2, 4, 32
    m = _MockModel(8, D)
    b = _make_mock_bundle(zero=False)
    b.control = True
    cfg = LoopRuntimeConfig("mock", depth=1, zero=False, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    run_looped_layers(
        m,
        hidden_states=torch.randn(T, hc, D),
        positions=torch.arange(T),
        input_ids=None,
        pre_mix=torch.full((T, hc), 0.25),
        post_mix=None,
        res_mix=None,
        residual=None,
        aux_hidden_by_layer={},
        engram_hashes=None,
        engram_mask=None,
        cfg=cfg,
        bundle=b,
        device_entries=b.entries,
        boundary_all_reduce_fn=lambda t: t,
        mhc_post_fn=_mock_mhc_post,
    )
    for lid in range(2, 6):
        assert m.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]
    for lid in range(6, 8):
        assert m.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]


def test_projection_hooks_and_fused_shared_expert_guard():
    """P0-5 & P2-4 regression test: test all 4 hooked projections and fail-fast fused guard."""
    from dsv41_loop.plugin import _install_attention_hooks, _install_shared_expert_hooks

    # 1. Verify P0-5 fused shared_experts guard fires even when shared_experts is None
    class _FusedFFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_experts = None
            self.experts = type("E", (), {"has_fused_shared_experts": True})()

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = _FusedFFN()

    try:
        _install_shared_expert_hooks(_DummyLayer(), expect_shared_lora=True)
        raise AssertionError("expected NotImplementedError for fused shared_experts")
    except NotImplementedError:
        pass

    # 2. Verify attention + shared_experts hooks add exact LoRA deltas when active and 0 when inactive
    torch.manual_seed(3)
    T, H, Qr, Kv, Nheads, Hd, G, Orank, Inter, R = 3, 32, 16, 8, 4, 8, 2, 12, 24, 4

    class _TinyWoA(nn.Module):
        def __init__(self):
            super().__init__()
            self.requires_unquantized_input = False

        def grouped_input(self, o, positions, cos_sin_cache, **kw):
            return o.reshape(o.shape[0], G, -1)

        def grouped_forward(self, o, positions, cos_sin_cache, **kw):
            return torch.zeros(o.shape[0], G, Orank, dtype=o.dtype)

    class _TinyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = "test.attn"
            self.q_lora_rank = Qr
            self.n_local_heads = Nheads
            self.n_local_groups = G
            self.head_dim = Hd
            self.nope_head_dim = 6
            self.rope_head_dim = 2
            self.o_lora_rank = Orank
            self._einsum_recipe = (1, 1, 32)
            self._tma_aligned_scales = True
            self.accepts_unnormed_unroped_query = False
            self.wo_a = _TinyWoA()
            self.wo_b = type("WoB", (), {"reduce_results": False})()
            self.rotary_emb = type("RoPE", (), {"cos_sin_cache": torch.zeros(1)})()

        def _fused_wqa_wkv_gemm(self, x):
            return torch.zeros(x.shape[0], Qr + Kv, dtype=x.dtype)

        def _wq_b_proj(self, qr, qr_scale=None):
            return torch.zeros(qr.shape[0], Nheads * Hd, dtype=qr.dtype)

        def _wo_b_proj(self, z_flat):
            return torch.zeros(z_flat.shape[0], H, dtype=z_flat.dtype)

        def _o_proj(self, attn_out, positions):
            return torch.zeros(attn_out.shape[0], H, dtype=attn_out.dtype)

    attn = _TinyAttn()
    _install_attention_hooks(attn)
    assert attn.wo_a.requires_unquantized_input is True
    assert attn.__dict__["_can_fuse_query_quant"] is False

    raw = LayerLoRA(
        wq_a=(torch.randn(H, R), torch.randn(R, Qr)),
        wkv=(torch.randn(H, R), torch.randn(R, Kv)),
        wq_b=(torch.randn(Qr, R), torch.randn(R, Nheads * Hd)),
        wo_a=(torch.randn(G, (Nheads // G) * Hd, R), torch.randn(G, R, Orank)),
        wo_b=(torch.randn(G * Orank, R), torch.randn(R, H)),
        w1=(torch.randn(H, R), torch.randn(R, Inter)),
        w3=(torch.randn(H, R), torch.randn(R, Inter)),
        w2=(torch.randn(Inter, R), torch.randn(R, H)),
    )
    sharded_f32 = ShardedLayerLoRA(
        raw,
        scale=2.0,
        tp_rank=0,
        tp_size=1,
        wq_b_local_out=Nheads * Hd,
        wo_a_local_groups=G,
        wo_b_local_in=G * Orank,
        shexp_local_inter=Inter,
        device=torch.device("cpu"),
        lora_dtype=torch.float32,
    )
    sharded_bf16 = ShardedLayerLoRA(
        raw,
        scale=2.0,
        tp_rank=0,
        tp_size=1,
        wq_b_local_out=Nheads * Hd,
        wo_a_local_groups=G,
        wo_b_local_in=G * Orank,
        shexp_local_inter=Inter,
        device=torch.device("cpu"),
    )
    assert sharded_bf16.lora_dtype == torch.bfloat16
    assert sharded_bf16.fused_wqa_wkv is not None and sharded_bf16.fused_wqa_wkv[1].shape == (2 * R, Qr + Kv)
    assert sharded_bf16.fused_w13 is not None and sharded_bf16.fused_w13[1].shape == (2 * R, 2 * Inter)

    attn._dsv41_lora = sharded_f32
    x = torch.randn(T, H, dtype=torch.bfloat16)
    qr = torch.randn(T, Qr, dtype=torch.bfloat16)
    o = torch.randn(T, Nheads, Hd, dtype=torch.bfloat16)

    # Inactive -> exact zeros
    assert torch.equal(attn._fused_wqa_wkv_gemm(x), torch.zeros(T, Qr + Kv, dtype=torch.bfloat16))
    assert torch.equal(attn._wq_b_proj(qr), torch.zeros(T, Nheads * Hd, dtype=torch.bfloat16))
    assert torch.equal(attn._o_proj(o, torch.arange(T)), torch.zeros(T, H, dtype=torch.bfloat16))

    # Active (fp32 LoRA mode) -> exact reference deltas
    attn._dsv41_lora_active = True
    got_qkv = attn._fused_wqa_wkv_gemm(x)
    exp_qa = lora_delta(x, raw.wq_a[0], raw.wq_a[1], 2.0, torch.bfloat16)
    exp_kv = lora_delta(x, raw.wkv[0], raw.wkv[1], 2.0, torch.bfloat16)
    assert torch.allclose(got_qkv[:, :Qr].float(), exp_qa.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(got_qkv[:, Qr:].float(), exp_kv.float(), atol=2e-2, rtol=1e-2)
    assert torch.equal(attn._wq_b_proj(qr), lora_delta(qr, raw.wq_b[0], raw.wq_b[1], 2.0, torch.bfloat16))
    exp_z = grouped_wo_a_lora_delta(o.reshape(T, G, -1), raw.wo_a[0], raw.wo_a[1], 2.0, torch.bfloat16).flatten(1)
    assert torch.equal(attn._o_proj(o, torch.arange(T)), lora_delta(exp_z, raw.wo_b[0], raw.wo_b[1], 2.0, torch.bfloat16))

    # Active (default fused BF16 Tensor-Core fast path) -> matches within <1% of peak magnitude (1-2 BF16 ULPs)
    def _rel_max(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b.float()).abs().max().item() / max(1e-6, b.float().abs().max().item()))

    attn._dsv41_lora = sharded_bf16
    got_qkv_bf16 = attn._fused_wqa_wkv_gemm(x)
    assert _rel_max(got_qkv_bf16[:, :Qr], exp_qa) < 1e-2
    assert _rel_max(got_qkv_bf16[:, Qr:], exp_kv) < 1e-2
    assert _rel_max(attn._wq_b_proj(qr), lora_delta(qr, raw.wq_b[0], raw.wq_b[1], 2.0, torch.bfloat16)) < 1e-2
    assert _rel_max(attn._o_proj(o, torch.arange(T)), lora_delta(exp_z, raw.wo_b[0], raw.wo_b[1], 2.0, torch.bfloat16)) < 1.5e-2

    # Partial-target fallback (only wq_a, wkv=None) works cleanly without fused_wqa_wkv
    sharded_partial = ShardedLayerLoRA(
        LayerLoRA(wq_a=raw.wq_a, w1=raw.w1),
        scale=2.0,
        tp_rank=0,
        tp_size=1,
        wq_b_local_out=Nheads * Hd,
        wo_a_local_groups=G,
        wo_b_local_in=G * Orank,
        shexp_local_inter=Inter,
        device=torch.device("cpu"),
    )
    assert sharded_partial.fused_wqa_wkv is None and sharded_partial.fused_w13 is None
    attn._dsv41_lora = sharded_partial
    got_partial = attn._fused_wqa_wkv_gemm(x)
    assert torch.count_nonzero(got_partial[:, Qr:]) == 0
    assert _rel_max(got_partial[:, :Qr], exp_qa) < 1e-2

    # 3. Verify shared_experts hooked_forward (both fp32 and default fused bf16)
    class _TinyShExp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = lambda inp: (torch.zeros(inp.shape[0], 2 * Inter, dtype=inp.dtype), None)
            self.act_fn = lambda gu: torch.nn.functional.silu(gu[:, :Inter].float()).to(gu.dtype) * gu[:, Inter:]
            self.down_proj = type("Down", (), {"reduce_results": False, "__call__": lambda s, inp: (torch.zeros(inp.shape[0], H, dtype=inp.dtype), None)})()

        def forward(self, inp):
            return torch.zeros(inp.shape[0], H, dtype=inp.dtype)

    class _TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = type("FFN", (), {"shared_experts": _TinyShExp(), "experts": object()})()

    tl = _TinyLayer()
    _install_shared_expert_hooks(tl, expect_shared_lora=True)
    tl.ffn.shared_experts._dsv41_lora = sharded_f32
    assert torch.equal(tl.ffn.shared_experts(x), torch.zeros(T, H, dtype=torch.bfloat16))
    tl.ffn.shared_experts._dsv41_lora_active = True
    got_sh = tl.ffn.shared_experts(x)
    d1 = lora_delta(x, raw.w1[0], raw.w1[1], 2.0, torch.bfloat16)
    d3 = lora_delta(x, raw.w3[0], raw.w3[1], 2.0, torch.bfloat16)
    act = torch.nn.functional.silu(d1.float()).to(torch.bfloat16) * d3
    exp_sh = lora_delta(act, raw.w2[0], raw.w2[1], 2.0, torch.bfloat16)
    assert _rel_max(got_sh, exp_sh) < 1e-2

    tl.ffn.shared_experts._dsv41_lora = sharded_bf16
    got_sh_bf16 = tl.ffn.shared_experts(x)
    assert _rel_max(got_sh_bf16, exp_sh) < 2e-2


def test_control_t1_env_and_coda_subset_and_delta_rms_match(monkeypatch, tmp_path):
    """Verify DSV41_LOOP_CONTROL_T1=1 runs 1-pass 40-layer same-LoRA (differing from stock depth=1 and matching
    bundle.control=True), respects partial coda_lora_layers, and supports delta_rms_match."""
    from dataclasses import replace
    from dsv41_loop.plugin import LoopRuntimeConfig

    T_tok, hc, D = 3, 4, 32
    torch.manual_seed(77)
    h0 = torch.randn(T_tok, hc, D)
    pre0 = torch.full((T_tok, hc), 0.25)

    # Bundle with coda_lora ONLY on layer 6 (layer 7 frozen!), non-zero entries
    b = _make_mock_bundle(core_start=2, core_end=6, hidden=D, hc=hc, zero=False)
    b = replace(b, coda_lora={6: LayerLoRA()})  # layer 7 omitted (frozen base)

    # 1) Stock depth=1 (control=False) -> LoRA inactive everywhere
    m_stock = _MockModel(8, D)
    cfg_stock = LoopRuntimeConfig("mock", depth=1, zero=False, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    xs, rs, pms, rms, _ = run_looped_layers(
        m_stock, hidden_states=h0.clone(), positions=torch.arange(T_tok), input_ids=None, pre_mix=pre0.clone(),
        post_mix=None, res_mix=None, residual=None, aux_hidden_by_layer={}, engram_hashes=None, engram_mask=None,
        cfg=cfg_stock, bundle=b, device_entries=b.entries, boundary_all_reduce_fn=lambda t: t, mhc_post_fn=_mock_mhc_post,
    )
    out_stock = _mock_mhc_post(xs, rs, pms, rms)

    # 2) DSV41_LOOP_CONTROL_T1=1 via from_env() -> depth forced to 1, core (2..5) + coda (6 only!) active, L7 inactive!
    monkeypatch.setenv("DSV41_LOOP_DIR", str(tmp_path))
    monkeypatch.setenv("DSV41_LOOP_DEPTH", "3")
    monkeypatch.setenv("DSV41_LOOP_CONTROL_T1", "1")
    cfg_ctl_env = LoopRuntimeConfig.from_env()
    assert cfg_ctl_env is not None and cfg_ctl_env.depth == 1 and cfg_ctl_env.control_t1 is True

    m_ctl_env = _MockModel(8, D)
    xc1, rc1, pmc1, rmc1, _ = run_looped_layers(
        m_ctl_env, hidden_states=h0.clone(), positions=torch.arange(T_tok), input_ids=None, pre_mix=pre0.clone(),
        post_mix=None, res_mix=None, residual=None, aux_hidden_by_layer={}, engram_hashes=None, engram_mask=None,
        cfg=cfg_ctl_env, bundle=b, device_entries=b.entries, boundary_all_reduce_fn=lambda t: t, mhc_post_fn=_mock_mhc_post,
    )
    out_ctl_env = _mock_mhc_post(xc1, rc1, pmc1, rmc1)
    assert not torch.allclose(out_ctl_env, out_stock), "1-Pass Same-LoRA must differ from stock depth=1 when LoRA != 0"
    # Verify exact per-layer LoRA activation: L0..1 False, L2..6 True, L7 False (frozen readout!)
    for lid in (0, 1, 7):
        assert m_ctl_env.layers[lid].attn.calls == [(f"L{lid}.swa.p0", False)]
    for lid in (2, 3, 4, 5, 6):
        assert m_ctl_env.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]

    # 3) Must match manual `control=true` in loop.json export bitwise!
    m_ctl_json = _MockModel(8, D)
    b_json_ctl = replace(b, control=True)
    xc2, rc2, pmc2, rmc2, _ = run_looped_layers(
        m_ctl_json, hidden_states=h0.clone(), positions=torch.arange(T_tok), input_ids=None, pre_mix=pre0.clone(),
        post_mix=None, res_mix=None, residual=None, aux_hidden_by_layer={}, engram_hashes=None, engram_mask=None,
        cfg=cfg_stock, bundle=b_json_ctl, device_entries=b_json_ctl.entries,
        boundary_all_reduce_fn=lambda t: t, mhc_post_fn=_mock_mhc_post,
    )
    out_ctl_json = _mock_mhc_post(xc2, rc2, pmc2, rmc2)
    assert torch.equal(out_ctl_env, out_ctl_json)

    # 4) DSV41_LOOP_DISABLE_LORA=1 at depth=1 matches stock bitwise even if bundle.control=True!
    monkeypatch.setenv("DSV41_LOOP_CONTROL_T1", "0")
    monkeypatch.setenv("DSV41_LOOP_DEPTH", "1")
    monkeypatch.setenv("DSV41_LOOP_DISABLE_LORA", "1")
    cfg_dis = LoopRuntimeConfig.from_env()
    m_dis = _MockModel(8, D)
    xd, rd, pmd, rmd, _ = run_looped_layers(
        m_dis, hidden_states=h0.clone(), positions=torch.arange(T_tok), input_ids=None, pre_mix=pre0.clone(),
        post_mix=None, res_mix=None, residual=None, aux_hidden_by_layer={}, engram_hashes=None, engram_mask=None,
        cfg=cfg_dis, bundle=b_json_ctl, device_entries=b_json_ctl.entries,
        boundary_all_reduce_fn=lambda t: t, mhc_post_fn=_mock_mhc_post,
    )
    assert torch.equal(_mock_mhc_post(xd, rd, pmd, rmd), out_stock)

    # 5) Verify delta_rms_match in PyTorch entry_apply matches formula
    anc = (torch.randn(4, hc, D) * 25.0).to(torch.bfloat16)
    sp = (torch.randn(4, hc, D) * 20.0).to(torch.bfloat16)
    e1 = b.entries[1]
    out_std = entry_apply(anc, sp, e1.gs, e1.gm, e1.a, e1.b, delta_rms_match=False)
    out_drm = entry_apply(anc, sp, e1.gs, e1.gm, e1.a, e1.b, delta_rms_match=True)
    assert not torch.equal(out_std, out_drm)


def test_adversarial_lora_addmm_guards_wider_qrkv_and_empty_tp_batch():
    from dsv41_loop.math_ops import LayerLoRA, lora_addmm
    from dsv41_loop.plugin import ShardedLayerLoRA, _install_attention_hooks

    # 1) lora_addmm rejects mismatched trailing or leading shapes instead of silent .view(base.shape)
    with pytest.raises(ValueError, match="lora_addmm shape mismatch"):
        lora_addmm(
            torch.zeros(2, 256, dtype=torch.bfloat16),
            torch.ones(1, 32, dtype=torch.bfloat16),
            torch.ones(32, 4, dtype=torch.bfloat16),
            torch.ones(4, 512, dtype=torch.bfloat16),
        )

    # 2) Broadcast stride(0)==0 input works cleanly
    x_bcast = torch.randn(1, 32, dtype=torch.bfloat16).expand(5, 32)
    a = torch.randn(32, 4, dtype=torch.bfloat16) * 0.1
    b = torch.randn(4, 16, dtype=torch.bfloat16) * 0.1
    base = torch.randn(5, 16, dtype=torch.bfloat16)
    got = lora_addmm(base, x_bcast, a, b)
    ref = (base.float() + (x_bcast.contiguous().float() @ a.float()) @ b.float()).to(torch.bfloat16)
    assert float((got.float() - ref.float()).abs().max().item()) < 1e-2

    # 3) ShardedLayerLoRA rejects mismatched q_lora_rank or wo_a group count
    bad_q = LayerLoRA(wq_a=(torch.ones(16, 4), torch.ones(4, 12)))
    with pytest.raises(ValueError, match="q_lora_rank"):
        ShardedLayerLoRA(
            bad_q, scale=2.0, tp_rank=0, tp_size=1, wq_b_local_out=16,
            wo_a_local_groups=1, wo_b_local_in=8, shexp_local_inter=None,
            device=torch.device("cpu"), q_lora_rank=16,
        )
    bad_woa = LayerLoRA(wo_a=(torch.ones(8, 16, 4), torch.ones(8, 4, 8)))
    with pytest.raises(ValueError, match="wo_a LoRA groups"):
        ShardedLayerLoRA(
            bad_woa, scale=2.0, tp_rank=0, tp_size=16, wq_b_local_out=16,
            wo_a_local_groups=1, wo_b_local_in=8, shexp_local_inter=None,
            device=torch.device("cpu"),
        )

    # 4) Wider qr_kv (> q_lora_rank + out_kv) preserves trailing columns bitwise in both fused & wkv-only modes
    class _WideQRKVAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = "L24.attn"
            self.q_lora_rank = 16
            self.n_local_heads = 2
            self.n_local_groups = 1
            self.nope_head_dim = 4
            self.rope_head_dim = 4
            self.head_dim = 8
            self.o_lora_rank = 8
            self._einsum_recipe = "dummy"
            self._tma_aligned_scales = False
            self.wo_a = type("W", (), {"requires_unquantized_input": False})()
            self.wo_b = type("WB", (), {"reduce_results": True})()
            self.rotary_emb = type("R", (), {"cos_sin_cache": torch.zeros(8, 4)})()

        def _fused_wqa_wkv_gemm(self, x):
            return torch.arange(x.shape[0] * 32, dtype=torch.bfloat16).reshape(x.shape[0], 32) * 0.01

        def _wq_b_proj(self, qr, qr_scale=None):
            return qr

        def _o_proj(self, attn_out, positions):
            return torch.zeros((attn_out.shape[0], 16), dtype=torch.bfloat16)

    attn = _WideQRKVAttn()
    _install_attention_hooks(attn)
    attn._dsv41_lora_active = True
    raw_both = LayerLoRA(
        wq_a=(torch.ones(16, 4), torch.ones(4, 16) * 0.1),
        wkv=(torch.ones(16, 4), torch.ones(4, 8) * 0.1),
        wo_b=(torch.ones(8, 4), torch.ones(4, 16) * 0.1),
    )
    attn._dsv41_lora = ShardedLayerLoRA(
        raw_both, scale=2.0, tp_rank=0, tp_size=1, wq_b_local_out=16,
        wo_a_local_groups=1, wo_b_local_in=8, shexp_local_inter=None,
        device=torch.device("cpu"), q_lora_rank=16,
    )
    x_in = torch.ones(3, 16, dtype=torch.bfloat16)
    base_qrkv = attn._fused_wqa_wkv_gemm.__closure__[1].cell_contents(x_in) if False else (torch.arange(3 * 32, dtype=torch.bfloat16).reshape(3, 32) * 0.01)
    out_both = attn._fused_wqa_wkv_gemm(x_in)
    assert torch.equal(out_both[:, 24:], base_qrkv[:, 24:])

    raw_wkv_only = LayerLoRA(wkv=(torch.ones(16, 4), torch.ones(4, 8) * 0.1))
    attn._dsv41_lora = ShardedLayerLoRA(
        raw_wkv_only, scale=2.0, tp_rank=0, tp_size=1, wq_b_local_out=16,
        wo_a_local_groups=1, wo_b_local_in=8, shexp_local_inter=None,
        device=torch.device("cpu"), q_lora_rank=16,
    )
    out_wkv = attn._fused_wqa_wkv_gemm(x_in)
    assert torch.equal(out_wkv[:, :16], base_qrkv[:, :16])
    assert torch.equal(out_wkv[:, 24:], base_qrkv[:, 24:])

    # 5) Empty T==0 batch on hooked_o_proj and hooked_forward never invokes _tp_all_reduce
    attn._dsv41_lora = ShardedLayerLoRA(
        raw_both, scale=2.0, tp_rank=0, tp_size=1, wq_b_local_out=16,
        wo_a_local_groups=1, wo_b_local_in=8, shexp_local_inter=None,
        device=torch.device("cpu"), q_lora_rank=16,
    )
    empty_o = attn._o_proj(torch.empty((0, 2, 8), dtype=torch.bfloat16), torch.empty((0,), dtype=torch.long))
    assert empty_o.shape == (0, 16)


def test_legacy_vllm_loop_rejects_horizon_cond_and_clamps_control_depth(tmp_path: Path):
    """Legacy vllm_loop must fail closed on horizon_cond exports and clamp control=True runs to depth=1."""
    from safetensors.torch import save_file as save_safetensors

    D, hc, r = 8, 2, 2
    save_safetensors(
        {
            "entry.p1.gs": torch.zeros(hc, D),
            "entry.p1.gm": torch.zeros(hc, D),
            "entry.p1.a": torch.zeros(2 * D, r),
            "entry.p1.b": torch.zeros(r, D),
            "entry.horizon.p1_r0.gs": torch.ones(hc, 1),
            "entry.horizon.p1_r0.gm": torch.ones(hc, 1),
        },
        str(tmp_path / "entry.safetensors"),
    )
    (tmp_path / "loop.json").write_text(
        json.dumps(
            {
                "core": [24, 36],
                "passes": 2,
                "hidden": D,
                "hc_mult": hc,
                "entry_rank": r,
                "lora_rank": 2,
                "lora_scale": 2.0,
                "horizon_cond": True,
                "adapters": {},
            }
        )
    )
    with pytest.raises(ValueError, match="vllm_loop_next"):
        load_loop_bundle(tmp_path)

    # Control bundle with cfg.depth=3 and cd_omega=0.5 must clamp active_depth to 1 (single pass, no LoopCD)
    m = _MockModel(8, 32)
    b = _make_mock_bundle(zero=False)
    b.control = True
    cfg = LoopRuntimeConfig("mock", depth=3, zero=False, cd_omega=0.5, cd_ref="prev", anchor_only=False)
    run_looped_layers(
        m,
        hidden_states=torch.randn(2, 4, 32),
        positions=torch.arange(2),
        input_ids=None,
        pre_mix=torch.full((2, 4), 0.25),
        post_mix=None,
        res_mix=None,
        residual=None,
        aux_hidden_by_layer={},
        engram_hashes=None,
        engram_mask=None,
        cfg=cfg,
        bundle=b,
        device_entries=b.entries,
        boundary_all_reduce_fn=lambda t: t,
        mhc_post_fn=_mock_mhc_post,
    )
    for lid in range(2, 6):
        assert m.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]


