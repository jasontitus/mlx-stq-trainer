"""Zero-GPU unit tests for `vllm_loop_next` Upgrades A, B, and C.

Covers:
  - Upgrade B (`wo_a`-free fused MXFP8 fast path in `_LoopedWOProjection`):
    * Exact block-32 UE8M0 FP8 dequantization & algebraic `M = W_wo_a^T @ A_wo_b` folding
      across TP=1 and TP=4 (2 groups/rank) with mixed UE8M0 exponents (`0`, `126`, `127`, `128`).
    * Verification that `_LoopedWOProjection` with `lora.wo_a is None, lora.wo_b is not None`
      routes 100% directly through `self.inner(o, out)` (zero dequant/recast/scratch calls),
      matches unfolded `wo_b(wo_a(o))` numerically & shape-wise, and honors mixed-batch `row_mask`.
    * Verification of `DSV41_LOOP_SKIP_WO_A=1` dropping `wo_a` cleanly in `ShardedLayerLoRA`.
  - Upgrade A (Zero-retrain phase-gated `<think>`-only looping):
    * Exact `DeepSeek-V4.1-Flash-1214` token IDs (`<think>=128821`, `</think>=128822`,
      `<｜User｜>=128803`, `<eos>=1`) across single-turn think, chat (`</think>` suffix),
      chunked prefill, multi-turn tool trajectories, and `DSpark` rejected draft `</think>`.
    * Mixed-batch parity: `in_think=False` rows match unlooped `T=1` bitwise (both core exit
      and zero coda LoRA!), `in_think=True` rows match full `T=3 + LoopCD` bitwise, AND all
      per-pass SWA caches receive complete populated writes with zero holes.
    * Homogeneous post-`</think>` fast `T=1` bypass (`all_t1_bypass=True`): executes only
      pass `p=0` AND mirrors `p=0` SWA KV writes into `pass_swa_caches[0..T-2]` (prefix-cache
      safe across Turn 2 `<think>` re-entry).
    * `DualDepthCudaGraphDispatcher` capture (`graph_capture_resources` preserved per depth!)
      and host-only replay selection without re-capture.
  - Upgrade C (L35 halting head & per-request dynamic depth/omega):
    * `halt_head.safetensors` save/load round-trip (linear ~10 KB BF16, per-pass linear, MLP,
      `pre_mix`/`mean`/`learned` stream collapse) + `load_loop_bundle` auto-discovery.
    * Mixed-batch per-token halting (`depth=1`, `depth=2`, `depth=3` simultaneously in one batch)
      and eager early-exit break when all tokens halt at `p=0`.
    * `parse_request_loop_control` validation of `SamplingParams.extra_args` overrides +
      end-to-end mixed-depth (`loop_depth={1,2,3}`, heterogeneous `loop_cd_omega`) parity.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as save_safetensors
from torch import nn

VLLM_LOOP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VLLM_LOOP_ROOT))

from dsv41_loop.math_ops import (  # noqa: E402
    SWA_RECORD_BYTES,
    HaltHeadWeights,
    LayerLoRA,
    LoopAdapterBundle,
    WorkspaceEntryWeights,
    copy_swa_cache_slots,
    dequant_block32_fp8_ue8m0,
    entry_apply,
    fold_wo_a_into_wo_b_lora,
    load_halt_head,
    load_loop_bundle,
    loop_cd,
    loop_cd_per_token,
    resolve_entry_gates,
)
from dsv41_loop.phase_gate import (  # noqa: E402
    DSV41_EOS_TOKEN_ID,
    DSV41_THINK_END_TOKEN_ID,
    DSV41_THINK_START_TOKEN_ID,
    DSV41_USER_TOKEN_ID,
    PhaseGateTracker,
    advance_think_phase,
    get_host_token_table,
    parse_request_loop_control,
)
from dsv41_loop.plugin import (  # noqa: E402
    LoopRuntimeConfig,
    ShardedLayerLoRA,
    mirror_swa_pass_kv,
    run_looped_layers,
)
from dsv41_loop.sm121_tilelang import (  # noqa: E402
    DualDepthCudaGraphDispatcher,
    _LoopedWOProjection,
    prepare_phase_gate_step_from_vllm,
)


# ---------------------------------------------------------------------------
# Helpers & Mocks
# ---------------------------------------------------------------------------


class _MockSWACache:
    def __init__(self, name: str):
        self.prefix = name
        self.writes: list[torch.Tensor] = []


class _MockAttnNext(nn.Module):
    def __init__(self, lid: int, depth: int = 3):
        super().__init__()
        self.lid = lid
        self._base_swa_cache_layer = _MockSWACache(f"L{lid}.swa.p0")
        self.swa_cache_layer = self._base_swa_cache_layer
        self.pass_swa_caches = [_MockSWACache(f"L{lid}.swa.p{p}") for p in range(1, depth)]
        self._dsv41_lora_active = False
        self._dsv41_row_mask: torch.Tensor | None = None
        self._dsv41_swa_mirror_passes: tuple[int, ...] = ()
        self.calls: list[tuple[str, bool, bool]] = []

    def insert_context_kv(self, kv: torch.Tensor, positions: torch.Tensor, slot_mapping: torch.Tensor):
        self.swa_cache_layer.writes.append(kv.detach().clone())


class _MockFFNNext(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = nn.Module()
        self.shared_experts._dsv41_lora_active = False
        self.shared_experts._dsv41_row_mask = None


class _MockLayerNext(nn.Module):
    def __init__(self, lid: int, hidden: int, depth: int = 3):
        super().__init__()
        self.lid = lid
        self.attn = _MockAttnNext(lid, depth=depth)
        self.ffn = _MockFFNNext()
        torch.manual_seed(200 + lid)
        self.w = nn.Parameter(torch.randn(hidden, hidden) * 0.05)
        self.w_lora = nn.Parameter(torch.randn(hidden, hidden) * 0.05)

    def forward(self, x, positions, input_ids, pre_mix, post_mix, res_mix, residual, *args, **kwargs):
        h = x if residual is None else residual + x.unsqueeze(1)
        has_mask = self.attn._dsv41_row_mask is not None
        self.attn.calls.append((self.attn.swa_cache_layer.prefix, self.attn._dsv41_lora_active, has_mask))
        # Simulate SWA KV write through hooked `insert_context_kv`
        self.attn.insert_context_kv(h, positions, positions)

        collapsed = (h * pre_mix.unsqueeze(-1)).sum(dim=1)  # [T, D]
        out = collapsed @ self.w
        if self.attn._dsv41_lora_active:
            delta = collapsed @ self.w_lora
            if self.attn._dsv41_row_mask is not None:
                m = self.attn._dsv41_row_mask[: out.shape[0]].to(out.dtype).view(-1, 1)
                delta = delta * m
            out = out + delta
        new_pre = torch.softmax(pre_mix + 0.01 * (self.lid + 1), dim=-1)
        return out, h, torch.ones_like(pre_mix), torch.eye(h.shape[1]), new_pre, None


class _MockModelNext:
    def __init__(self, n_layers: int = 8, hidden: int = 32, depth: int = 3):
        self.start_layer = 0
        self.end_layer = n_layers
        self.fuse_mhc_all_reduce = False
        self.layers = nn.ModuleList([_MockLayerNext(i, hidden, depth=depth) for i in range(n_layers)])

    def _run_layers(
        self,
        layer_ids,
        hidden_states,
        positions,
        input_ids,
        pre_mix,
        post_mix,
        res_mix,
        residual,
        aux_hidden_by_layer,
        engram_hashes=None,
        engram_mask=None,
    ):
        for idx in layer_ids:
            hidden_states, residual, post_mix, res_mix, pre_mix, _ = self.layers[idx](
                hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual
            )
        return hidden_states, residual, post_mix, res_mix, pre_mix


def _mock_mhc_post(x, residual, post_mix, res_mix):
    return residual + x.unsqueeze(1)


def _make_mock_bundle_next(core_start=2, core_end=6, hidden=32, hc=4, passes=3):
    torch.manual_seed(17)
    entries = {}
    for p in range(1, passes):
        entries[p] = WorkspaceEntryWeights(
            gs=torch.randn(hc, hidden) * 0.06,
            gm=torch.randn(hc, hidden) * 0.06,
            a=torch.randn(2 * hidden, 8) * 0.03,
            b=torch.randn(8, hidden) * 0.03,
            is_zero=False,
        )
    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden,
        hc_mult=hc,
        entry_rank=8,
        lora_rank=4,
        lora_scale=2.0,
        control=False,
        entries=entries,
        core_lora={L: LayerLoRA() for L in range(core_start, core_end)},
        coda_lora={L: LayerLoRA() for L in range(core_end, 8)},
    )


def _run_mock(
    model: _MockModelNext,
    h0: torch.Tensor,
    pre0: torch.Tensor,
    cfg: LoopRuntimeConfig,
    bundle: LoopAdapterBundle,
    *,
    tracker: PhaseGateTracker | None = None,
    halt_head: HaltHeadWeights | None = None,
) -> torch.Tensor:
    T = h0.shape[0]
    x, r, pm, rm, _ = run_looped_layers(
        model,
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
        tracker=tracker,
        halt_head=halt_head,
    )
    return _mock_mhc_post(x, r, pm, rm)


# ===========================================================================
# UPGRADE B TESTS: `wo_a`-Free Fused MXFP8 Fast Path (`_LoopedWOProjection`)
# ===========================================================================


class _MockInnerWOA:
    def __init__(self, w_fp8: torch.Tensor, sf_u8: torch.Tensor, groups: int):
        self.weight = w_fp8
        self.tilelang_weight_sf = sf_u8
        self.groups = groups
        self.columns = w_fp8.shape[0]
        self.direct_calls = 0

    def __call__(self, *args, **kwargs):
        self.direct_calls += 1
        raise AssertionError("direct inner.a bypass should NOT be called on folded wo_a=None fast path")


class _MockInnerWOProjection:
    """Simulates `TileLangWOProjection` (native fused MXFP8 `WO-A -> WO-B`) on CPU."""

    def __init__(self, w_a_fp8, sf_a_u8, w_b_f32, *, groups: int, rank_width: int):
        self.a = _MockInnerWOA(w_a_fp8, sf_a_u8, groups)
        self.b = types.SimpleNamespace(weight=w_b_f32, tilelang_decode_rows=128)
        self.rank_width = rank_width
        self.w_a_deq = dequant_block32_fp8_ue8m0(w_a_fp8, sf_a_u8).view(groups, rank_width, -1)
        self.w_b_f32 = w_b_f32
        self.call_count = 0

    def __call__(self, o: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        rows = o.shape[0]
        o_g = o.to(torch.float32).view(rows, self.a.groups, -1)  # [T, G, K]
        # Grouped WO-A -> z: [T, G, rank_width]
        z_g = torch.einsum("tgk,grk->tgr", o_g, self.w_a_deq)
        z_flat = z_g.reshape(rows, self.a.columns)
        base_out = torch.matmul(z_flat, self.w_b_f32.t())
        out[:rows].copy_(base_out.to(out.dtype))
        return out


def test_upgrade_b_dequant_and_fold_wo_a_into_wo_b_exact_tp4():
    """Verify exact block-32 UE8M0 FP8 dequant & algebraic M = W_wo_a^T @ A_wo_b across TP=4."""
    torch.manual_seed(42)
    T, total_groups, tp_size = 7, 8, 4
    local_groups = total_groups // tp_size  # 2 groups/rank (matches DeepSeek-V4.1 TP4)
    rank_width, group_width, hidden, lora_r = 64, 128, 96, 16

    # Build FP8 block-32 WO-A weights with diverse UE8M0 exponents (including 0, 125..129)
    w_raw = (torch.randn(total_groups * rank_width, group_width) * 0.5).to(torch.float8_e4m3fn)
    exps = torch.tensor([0, 125, 126, 127, 128, 129], dtype=torch.uint8)
    sf_idx = torch.randint(0, len(exps), (total_groups * (rank_width // 32), group_width // 32))
    sf_u8 = exps[sf_idx]

    o_full = torch.randn(T, total_groups, group_width, dtype=torch.float32)
    a_full = torch.randn(total_groups * rank_width, lora_r, dtype=torch.float32) * 0.1
    b_full = torch.randn(lora_r, hidden, dtype=torch.float32) * 0.1

    # Unsharded reference: z = WO_A(o), delta = (z @ A) @ B
    w_deq_full = dequant_block32_fp8_ue8m0(w_raw, sf_u8).view(total_groups, rank_width, group_width)
    z_full = torch.einsum("tgk,grk->tgr", o_full, w_deq_full).reshape(T, total_groups * rank_width)
    ref_delta = (z_full @ a_full) @ b_full

    # TP=4 sharded algebraic fold: each rank folds its 2 local groups and all-reduces partials
    partials = []
    for rk in range(tp_size):
        g0, g1 = rk * local_groups, (rk + 1) * local_groups
        w_rk = w_raw[g0 * rank_width : g1 * rank_width]
        sf_rk = sf_u8[g0 * (rank_width // 32) : g1 * (rank_width // 32)]
        a_rk = a_full[g0 * rank_width : g1 * rank_width]
        m_rk = fold_wo_a_into_wo_b_lora(
            w_rk, sf_rk, a_rk, groups=local_groups, rank_width=rank_width, out_dtype=torch.float32
        )
        assert m_rk.shape == (local_groups * group_width, lora_r)
        o_rk_flat = o_full[:, g0:g1, :].reshape(T, -1)
        partials.append((o_rk_flat @ m_rk) @ b_full)

    folded_tp4 = sum(partials)
    rel_err = (folded_tp4 - ref_delta).abs().max().item() / max(1e-6, ref_delta.abs().max().item())
    assert rel_err < 1e-5, f"TP4 folded wo_a->wo_b FP32 relative mismatch: {rel_err}"


def test_upgrade_b_looped_wo_projection_routes_through_inner_when_wo_a_is_none():
    """`_LoopedWOProjection` with `lora.wo_a is None` MUST call `self.inner(o, out)` directly
    (zero scratch/recast) and match unfolded `inner(o) + (wo_a(o) @ A) @ B` in BF16 & FP32."""
    torch.manual_seed(77)
    T, groups, rank_width, group_width, hidden, lora_r = 6, 2, 64, 128, 96, 16

    w_a_fp8 = (torch.randn(groups * rank_width, group_width) * 0.4).to(torch.float8_e4m3fn)
    sf_a_u8 = torch.full((groups * (rank_width // 32), group_width // 32), 127, dtype=torch.uint8)
    w_b_f32 = torch.randn(hidden, groups * rank_width, dtype=torch.float32) * 0.05

    inner = _MockInnerWOProjection(w_a_fp8, sf_a_u8, w_b_f32, groups=groups, rank_width=rank_width)
    a_wob = (torch.randn(groups * rank_width, lora_r) * 0.08).to(torch.bfloat16)
    b_wob = (torch.randn(lora_r, hidden) * 0.08).to(torch.bfloat16)

    attn = nn.Module()
    attn._dsv41_lora_active = True
    attn._dsv41_row_mask = None
    attn._dsv41_lora = types.SimpleNamespace(wo_a=None, wo_b=(a_wob, b_wob))

    wrapper = _LoopedWOProjection(inner, attn, zero=False, wo_b_fold=True)
    # Precomputed eagerly at init (before CUDA graph capture!)
    assert wrapper._folded_wo_b_a is not None
    assert wrapper._folded_wo_b_a.shape == (groups * group_width, lora_r)

    o = torch.randn(T, groups, group_width, dtype=torch.bfloat16)
    out = torch.empty((T, hidden), dtype=torch.bfloat16)
    got = wrapper(o, out)

    assert inner.call_count == 1, "Must route directly through stock fused `self.inner(o, out)`!"
    assert inner.a.direct_calls == 0, "Must NOT invoke unfused `self.inner.a` / scratch / recast!"
    assert got.shape == (T, hidden) and got.dtype == torch.bfloat16

    # Numerical check against explicit unfolded `base(o) + (wo_a(o) @ A) @ B`
    base_only = torch.empty((T, hidden), dtype=torch.bfloat16)
    inner(o, base_only)
    z_ref = torch.einsum("tgk,grk->tgr", o.float(), inner.w_a_deq).reshape(T, groups * rank_width)
    delta_ref = (z_ref @ a_wob.float()) @ b_wob.float()
    expected = (base_only.float() + delta_ref).to(torch.bfloat16)
    rel_err = (got.float() - expected.float()).abs().max().item() / max(1e-4, expected.float().abs().max().item())
    assert rel_err < 2.5e-2, f"BF16 wo_a=None fast path mismatch vs unfolded reference: {rel_err}"

    # Verify mixed-batch row_mask: rows with mask=0 MUST match `base_only` bitwise!
    row_mask = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    attn._dsv41_row_mask = row_mask
    out_masked = torch.empty((T, hidden), dtype=torch.bfloat16)
    got_masked = wrapper(o, out_masked)
    for row_i in (1, 3, 4):
        assert torch.equal(got_masked[row_i], base_only[row_i]), f"masked-out row {row_i} must equal base bitwise!"
    for row_i in (0, 2, 5):
        assert not torch.equal(got_masked[row_i], base_only[row_i]), f"active row {row_i} must carry wo_b LoRA!"


def test_upgrade_b_skip_wo_a_sharded_lora_and_bundle_detection():
    """`skip_wo_a=True` drops `wo_a` while keeping `wo_b` intact; `has_any_wo_a_lora` tracks presence."""
    torch.manual_seed(5)
    raw_with = LayerLoRA(
        wo_a=(torch.randn(8, 32, 4), torch.randn(8, 4, 16)),
        wo_b=(torch.randn(128, 4), torch.randn(4, 64)),
    )
    raw_without = LayerLoRA(wo_a=None, wo_b=(torch.randn(128, 4), torch.randn(4, 64)))

    sh_keep = ShardedLayerLoRA(
        raw_with, scale=2.0, tp_rank=0, tp_size=4, wq_b_local_out=32,
        wo_a_local_groups=2, wo_b_local_in=32, shexp_local_inter=None,
        device=torch.device("cpu"), skip_wo_a=False,
    )
    sh_skip = ShardedLayerLoRA(
        raw_with, scale=2.0, tp_rank=0, tp_size=4, wq_b_local_out=32,
        wo_a_local_groups=2, wo_b_local_in=32, shexp_local_inter=None,
        device=torch.device("cpu"), skip_wo_a=True,
    )
    assert sh_keep.wo_a is not None and sh_keep.wo_b is not None
    assert sh_skip.wo_a is None and sh_skip.wo_b is not None
    assert torch.equal(sh_keep.wo_b[0], sh_skip.wo_b[0])

    b_with = _make_mock_bundle_next()
    b_with.core_lora[2] = raw_with
    b_without = _make_mock_bundle_next()
    b_without.core_lora[2] = raw_without
    assert b_with.has_any_wo_a_lora() is True
    assert b_without.has_any_wo_a_lora() is False


# ===========================================================================
# UPGRADE A TESTS: Phase-Gated `<think>`-Only Looping & SWA Cache Safety
# ===========================================================================


def test_upgrade_a_think_automaton_and_dspark_rejected_draft_safety():
    """Verify exact V4.1 token IDs (128821/128822), multi-turn, chat mode, and rejected DSpark draft safety."""
    assert DSV41_THINK_START_TOKEN_ID == 128821
    assert DSV41_THINK_END_TOKEN_ID == 128822

    # 1. Thinking prompt ends with <think> -> enters decode INSIDE <think>
    prompt_think = [10, 20, 128804, DSV41_THINK_START_TOKEN_ID]
    final_t, seq_t = advance_think_phase(prompt_think)
    assert final_t is True and seq_t == [False, False, False, True]

    # 2. Chat prompt ends with </think> -> enters decode OUTSIDE <think> (instant T=1!)
    prompt_chat = [10, 20, 128804, DSV41_THINK_END_TOKEN_ID]
    final_c, seq_c = advance_think_phase(prompt_chat)
    assert final_c is False and seq_c == [False, False, False, False]

    # 3. Multi-turn trajectory with prior <think>...</think> + <User> + new <think>
    multi_turn = [
        128804, DSV41_THINK_START_TOKEN_ID, 50, 51, DSV41_THINK_END_TOKEN_ID, 60,
        DSV41_EOS_TOKEN_ID, DSV41_USER_TOKEN_ID, 70, 128804, DSV41_THINK_START_TOKEN_ID,
    ]
    final_m, _ = advance_think_phase(multi_turn)
    assert final_m is True

    # 4. DSpark speculative verification: draft token d2 is </think>, then gets REJECTED!
    tracker = PhaseGateTracker(
        max_num_tokens=64, server_max_depth=3, default_cd_omega=0.3, default_phase_gate=True
    )
    tracker.add_request("req_a", 0, prefill_token_ids=prompt_think, num_computed_tokens=len(prompt_think))
    # Verify step with 1 accepted token + 4 DSpark drafts where draft[2] == </think>
    verify_ids = [500, 501, DSV41_THINK_END_TOKEN_ID, 503, 504]
    plan = tracker.prepare_step(
        req_ids=["req_a"],
        query_start_loc=[0, 5],
        step_token_ids=verify_ids,
        is_prefilling=[False],
    )
    assert plan.step_max_depth == 3 and plan.is_mixed_batch is True
    assert tracker.row_in_think[:5].tolist() == [True, True, False, False, False]
    assert tracker.row_target_depth[:5].tolist() == [3, 3, 1, 1, 1]
    assert tracker.row_cd_omega[:5].tolist() == pytest.approx([0.3, 0.3, 0.0, 0.0, 0.0])

    # Suppose target REJECTED draft[2] (</think>), accepting only [500, 501, 999]:
    tracker.commit_tokens("req_a", [500, 501, 999])
    in_think, comp_len, _ = tracker.get_request_state("req_a")
    assert in_think is True, "Rejected DSpark </think> draft must NEVER corrupt committed phase!"
    assert comp_len == len(prompt_think) + 3

    # Now target actually commits </think> (128822) + first answer token:
    tracker.commit_tokens("req_a", [DSV41_THINK_END_TOKEN_ID, 777])
    plan_post = tracker.prepare_step(
        req_ids=["req_a"],
        query_start_loc=[0, 4],
        step_token_ids=[778, 779, 780, 781],
        is_prefilling=[False],
    )
    assert plan_post.all_t1_bypass is True
    assert plan_post.step_max_depth == 1
    assert plan_post.needs_swa_mirror is True
    assert tracker.row_target_depth[:4].tolist() == [1, 1, 1, 1]


def test_upgrade_a_mixed_batch_exact_parity_and_swa_integrity():
    """Mixed batch (Req 0 in `<think>`, Req 1 post-`</think>`) gives exact T=3+CD for Req 0,
    exact T=1 (core AND zero coda LoRA) for Req 1, AND full SWA writes across all 3 pass caches!"""
    torch.manual_seed(123)
    T_tot, hc, D = 4, 4, 32
    h0 = torch.randn(T_tot, hc, D)
    pre0 = torch.full((T_tot, hc), 0.25)
    bundle = _make_mock_bundle_next(hidden=D, hc=hc, passes=3)

    # Reference 1: pure unlooped T=1 (all 4 tokens)
    m_t1 = _MockModelNext(8, D, depth=3)
    cfg_t1 = LoopRuntimeConfig("mock", depth=1, zero=False, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    out_t1 = _run_mock(m_t1, h0, pre0, cfg_t1, bundle)

    # Reference 2: pure looped T=3 + LoopCD omega=0.3 (all 4 tokens)
    m_t3 = _MockModelNext(8, D, depth=3)
    cfg_t3 = LoopRuntimeConfig("mock", depth=3, zero=False, cd_omega=0.3, cd_ref="prev", anchor_only=False)
    out_t3 = _run_mock(m_t3, h0, pre0, cfg_t3, bundle)

    # Mixed batch: Req 0 (rows 0..1) in `<think>`, Req 1 (rows 2..3) after `</think>`
    tracker = PhaseGateTracker(
        max_num_tokens=16, server_max_depth=3, default_cd_omega=0.3, default_phase_gate=True
    )
    tracker.add_request("r_think", 0, prefill_token_ids=[10, DSV41_THINK_START_TOKEN_ID], num_computed_tokens=2)
    tracker.add_request("r_ans", 1, prefill_token_ids=[10, DSV41_THINK_END_TOKEN_ID], num_computed_tokens=2)
    plan = tracker.prepare_step(
        req_ids=["r_think", "r_ans"],
        query_start_loc=[0, 2, 4],
        step_token_ids=[100, 101, 200, 201],
        is_prefilling=[False, False],
    )
    assert plan.step_max_depth == 3 and plan.is_mixed_batch is True and plan.all_t1_bypass is False

    m_mix = _MockModelNext(8, D, depth=3)
    cfg_pg = LoopRuntimeConfig(
        "mock", depth=3, zero=False, cd_omega=0.3, cd_ref="prev", anchor_only=False, phase_gate=True
    )
    out_mix = _run_mock(m_mix, h0, pre0, cfg_pg, bundle, tracker=tracker)

    # Exact per-row parity!
    assert torch.allclose(out_mix[:2], out_t3[:2], atol=1e-6), "in-<think> rows must match full T=3+CD!"
    assert torch.allclose(out_mix[2:], out_t1[2:], atol=1e-6), "post-</think> rows must match unlooped T=1!"
    assert not torch.allclose(out_mix[:2], out_t1[:2])

    # SWA cache safety: ALL 3 pass caches on every core layer have populated writes (zero holes!)
    for lid in range(2, 6):
        attn = m_mix.layers[lid].attn
        assert len(attn._base_swa_cache_layer.writes) == 1
        assert len(attn.pass_swa_caches[0].writes) == 1
        assert len(attn.pass_swa_caches[1].writes) == 1
        assert attn.swa_cache_layer is attn._base_swa_cache_layer
        assert attn._dsv41_swa_mirror_passes == ()
        assert not attn._dsv41_lora_active


def test_upgrade_a_fast_t1_bypass_skips_passes_and_mirrors_swa_kv():
    """Homogeneous post-`</think>` step executes ONLY pass 0 (3x less core work) AND mirrors
    p=0 SWA KV into pass1 & pass2 caches so multi-turn prefix-cache re-entry stays 100% safe!"""
    torch.manual_seed(321)
    T, hc, D = 3, 4, 32
    h0 = torch.randn(T, hc, D)
    pre0 = torch.full((T, hc), 0.25)
    bundle = _make_mock_bundle_next(hidden=D, hc=hc, passes=3)

    # Pure unlooped T=1 reference
    m_t1 = _MockModelNext(8, D, depth=3)
    cfg_t1 = LoopRuntimeConfig("mock", depth=1, zero=False, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    out_t1 = _run_mock(m_t1, h0, pre0, cfg_t1, bundle)

    # Homogeneous post-</think> step on T=3 server with phase_gate=True
    tracker = PhaseGateTracker(
        max_num_tokens=16, server_max_depth=3, default_cd_omega=0.3,
        default_phase_gate=True, swa_mirror=True,
    )
    tracker.add_request("r_ans", 0, prefill_token_ids=[10, DSV41_THINK_END_TOKEN_ID], num_computed_tokens=2)
    plan = tracker.prepare_step(
        req_ids=["r_ans"],
        query_start_loc=[0, T],
        step_token_ids=[300, 301, 302],
        is_prefilling=[False],
    )
    assert plan.all_t1_bypass is True and plan.step_max_depth == 1 and plan.needs_swa_mirror is True

    m_fast = _MockModelNext(8, D, depth=3)
    cfg_pg = LoopRuntimeConfig(
        "mock", depth=3, zero=False, cd_omega=0.3, cd_ref="prev", anchor_only=False,
        phase_gate=True, phase_gate_swa_mirror=True,
    )
    out_fast = _run_mock(m_fast, h0, pre0, cfg_pg, bundle, tracker=tracker)

    # 1. Bit-identical to unlooped T=1!
    assert torch.equal(out_fast, out_t1), "FAST_T1 bypass must be bitwise identical to unlooped T=1!"

    # 2. Core layers executed ONLY ONCE (pass 0) with LoRA OFF, yet pass1 & pass2 SWA caches
    #    received exact mirrored p=0 KV writes (zero uninitialized SWA slots!).
    for lid in range(2, 6):
        attn = m_fast.layers[lid].attn
        assert len(attn.calls) == 1, f"layer {lid} ran {len(attn.calls)} passes instead of 1!"
        assert attn.calls[0] == (f"L{lid}.swa.p0", False, False)
        assert len(attn._base_swa_cache_layer.writes) == 1
        assert len(attn.pass_swa_caches[0].writes) == 1
        assert len(attn.pass_swa_caches[1].writes) == 1
        assert torch.equal(attn.pass_swa_caches[0].writes[0], attn._base_swa_cache_layer.writes[0])
        assert torch.equal(attn.pass_swa_caches[1].writes[0], attn._base_swa_cache_layer.writes[0])
        assert attn._dsv41_swa_mirror_passes == ()
    for lid in range(6, 8):
        assert m_fast.layers[lid].attn.calls == [(f"L{lid}.swa.p0", False, False)]


def test_upgrade_a_dual_depth_cudagraph_dispatcher_preserves_resources():
    """Verify DualDepthCudaGraphDispatcher captures alternate depths, preserves per-depth
    `graph_capture_resources`, and dispatches on host `step_max_depth` without re-capture."""

    class _FakeGraph:
        def __init__(self, tag: str):
            self.tag = tag

    class _FakeCGManager:
        def __init__(self):
            self.graphs = {}
            self.graph_capture_resources = {}

    model = types.SimpleNamespace(_dsv41_graph_depth_override=None)
    mgr = _FakeCGManager()
    descs = ["bs1", "bs4", "bs16"]

    def fake_capture(self_mgr):
        d = model._dsv41_graph_depth_override or 3
        for desc in descs:
            assert desc not in self_mgr.graphs
            self_mgr.graphs[desc] = _FakeGraph(f"{desc}:d{d}")
            self_mgr.graph_capture_resources[desc] = [f"res:{desc}:d{d}"]

    # Primary T=3 capture
    fake_capture(mgr)
    disp = DualDepthCudaGraphDispatcher(server_max_depth=3, capture_depths=(1, 2))
    disp.capture_extra_depths(mgr, fake_capture, [model])

    assert model._dsv41_graph_depth_override is None
    assert mgr.graphs["bs4"].tag == "bs4:d3"
    assert mgr.graph_capture_resources["bs4"] == ["res:bs4:d3"]
    assert disp.resources_by_depth[1]["bs4"] == ["res:bs4:d1"]
    assert disp.resources_by_depth[2]["bs4"] == ["res:bs4:d2"]

    assert disp.select_graph(mgr, "bs4", 1).tag == "bs4:d1"
    assert disp.select_graph(mgr, "bs4", 2).tag == "bs4:d2"
    assert disp.select_graph(mgr, "bs4", 3).tag == "bs4:d3"
    assert disp.select_graph(mgr, "bs4", None).tag == "bs4:d3"


# ===========================================================================
# UPGRADE C TESTS: L35 Halting Head & Per-Request Dynamic Depth / Omega
# ===========================================================================


def test_upgrade_c_halt_head_safetensors_roundtrip_and_auto_discovery(tmp_path: Path):
    """Verify linear (~10 KB BF16), per-pass linear, and MLP `halt_head.safetensors` loading."""
    D = 5120
    torch.manual_seed(11)
    # 1. Linear BF16 ~10 KB halt head (5120 * 2 + 2 = 10,242 B payload)
    lin_path = tmp_path / "halt_head.safetensors"
    w_bf16 = torch.randn(D, dtype=torch.bfloat16) * 0.05
    b_bf16 = torch.tensor([0.25], dtype=torch.bfloat16)
    save_safetensors({"halt.weight": w_bf16, "halt.bias": b_bf16}, str(lin_path))
    assert lin_path.stat().st_size < 12_000, f"Expected ~10 KB file, got {lin_path.stat().st_size} B"
    (tmp_path / "halt_head.json").write_text(
        json.dumps({"format": "dsv41-halt-head-v1", "collapse": "pre_mix", "threshold": 0.6})
    )

    hh = load_halt_head(tmp_path)
    assert hh.kind == "linear" and hh.hidden_size == D and hh.default_threshold == pytest.approx(0.6)
    s = torch.randn(3, 4, D, dtype=torch.bfloat16)
    pm = torch.full((3, 4), 0.25)
    probs = hh.halt_probs(s, pm, pass_idx=0)
    assert probs.shape == (3,) and probs.dtype == torch.float32
    assert bool(((probs > 0.0) & (probs < 1.0)).all())

    # 1b. Exact Track 3 trainer 5,125-param contract (`w_halt`, `b_halt`, `stream_w`)
    spec_dir = tmp_path / "spec_5125"
    spec_dir.mkdir()
    save_safetensors(
        {
            "w_halt": torch.randn(D, dtype=torch.bfloat16) * 0.05,
            "b_halt": torch.tensor([0.1], dtype=torch.bfloat16),
            "stream_w": torch.full((4,), 0.25, dtype=torch.bfloat16),
        },
        str(spec_dir / "halt_head.safetensors"),
    )
    assert (spec_dir / "halt_head.safetensors").stat().st_size < 12_000
    hh_spec = load_halt_head(spec_dir)
    assert hh_spec.kind == "linear" and hh_spec.collapse == "learned" and hh_spec.hidden_size == D
    probs_spec = hh_spec.halt_probs(s, pm, pass_idx=0)
    assert probs_spec.shape == (3,) and bool(((probs_spec > 0.0) & (probs_spec < 1.0)).all())

    # 2. MLP halt head with learned stream collapse
    mlp_dir = tmp_path / "mlp_hh"
    mlp_dir.mkdir()
    save_safetensors(
        {
            "halt.w1": torch.randn(64, 8, dtype=torch.float32),
            "halt.b1": torch.zeros(8, dtype=torch.float32),
            "halt.w2": torch.randn(8, 1, dtype=torch.float32),
            "halt.b2": torch.tensor([0.1], dtype=torch.float32),
            "halt.stream_weight": torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32),
        },
        str(mlp_dir / "halt_head.safetensors"),
    )
    hh_mlp = load_halt_head(mlp_dir)
    assert hh_mlp.kind == "mlp" and hh_mlp.collapse == "learned"
    p_mlp = hh_mlp.halt_probs(torch.randn(2, 4, 64), pass_idx=1)
    assert p_mlp.shape == (2,) and bool(((p_mlp > 0.0) & (p_mlp < 1.0)).all())

    # 3. Auto-discovery via `load_loop_bundle` on minimal sushi export dir
    exp_dir = tmp_path / "sushi_exp"
    exp_dir.mkdir()
    (exp_dir / "loop.json").write_text(
        json.dumps({
            "core": [24, 36], "passes": 2, "hidden": 64, "hc_mult": 4,
            "entry_rank": 8, "lora_rank": 4, "lora_scale": 2.0,
        })
    )
    save_safetensors(
        {
            "entry.p1.gs": torch.zeros(4, 64),
            "entry.p1.gm": torch.zeros(4, 64),
            "entry.p1.a": torch.zeros(128, 8),
            "entry.p1.b": torch.zeros(8, 64),
        },
        str(exp_dir / "entry.safetensors"),
    )
    save_safetensors(
        {"halt.weight": torch.zeros(64, dtype=torch.bfloat16), "halt.bias": torch.zeros(1, dtype=torch.bfloat16)},
        str(exp_dir / "halt_head.safetensors"),
    )
    bundle = load_loop_bundle(exp_dir)
    assert bundle.halt_head is not None and bundle.halt_head.hidden_size == 64


def test_upgrade_c_per_token_halting_and_eager_early_exit():
    """Verify per-token L35 halting (token 0 halts at p=0 -> T=1, token 1 halts at p=1 -> T=2,
    token 2 runs full T=3) AND eager early-exit break when all tokens halt at p=0."""
    torch.manual_seed(55)
    D, hc = 32, 4
    # Build 3 distinct tokens so we can steer a linear halt head cleanly per token
    h0 = torch.randn(3, hc, D)
    pre0 = torch.full((3, hc), 0.25)
    bundle = _make_mock_bundle_next(hidden=D, hc=hc, passes=3)

    # References at T=1, T=2+CD, T=3+CD
    outs_ref = {}
    for d in (1, 2, 3):
        m_ref = _MockModelNext(8, D, depth=3)
        cfg_ref = LoopRuntimeConfig(
            "mock", depth=d, zero=False, cd_omega=0.3 if d >= 2 else 0.0, cd_ref="prev", anchor_only=False
        )
        outs_ref[d] = _run_mock(m_ref, h0, pre0, cfg_ref, bundle)

    # Custom deterministic halt head that halts tok0 at pass 0, tok1 at pass 1, never halts tok2
    class _ScriptedHaltHead(HaltHeadWeights):
        def halt_probs(self, s, pre_mix=None, *, pass_idx=0):
            if pass_idx == 0:
                return torch.tensor([0.95, 0.10, 0.05], device=s.device)
            return torch.tensor([0.95, 0.90, 0.10], device=s.device)

    hh = _ScriptedHaltHead(kind="linear", hidden_size=D, default_threshold=0.5, min_depth=1)
    m_adp = _MockModelNext(8, D, depth=3)
    cfg_adp = LoopRuntimeConfig(
        "mock", depth=3, zero=False, cd_omega=0.3, cd_ref="prev", anchor_only=False,
        halt_threshold=0.5, halt_early_exit=True,
    )
    out_adp = _run_mock(m_adp, h0, pre0, cfg_adp, bundle, halt_head=hh)

    assert torch.allclose(out_adp[0], outs_ref[1][0], atol=1e-6), "tok0 halted at p=0 must match T=1!"
    assert torch.allclose(out_adp[1], outs_ref[2][1], atol=1e-6), "tok1 halted at p=1 must match T=2+CD!"
    assert torch.allclose(out_adp[2], outs_ref[3][2], atol=1e-6), "tok2 ran full T=3 must match T=3+CD!"

    # Now test eager early-exit break: ALL tokens halt at p=0 -> core runs ONLY 1 pass
    # AND mirrors pass-0 SWA KV into pass1 & pass2 (ZERO unwritten SWA holes!).
    class _AlwaysHaltHead(HaltHeadWeights):
        def halt_probs(self, s, pre_mix=None, *, pass_idx=0):
            return torch.full((s.shape[0],), 0.99, device=s.device)

    m_early = _MockModelNext(8, D, depth=3)
    out_early = _run_mock(
        m_early, h0, pre0, cfg_adp, bundle,
        halt_head=_AlwaysHaltHead(kind="linear", hidden_size=D, default_threshold=0.5),
    )
    assert torch.allclose(out_early, outs_ref[1], atol=1e-6)
    for lid in range(2, 6):
        attn = m_early.layers[lid].attn
        assert len(attn.calls) == 1, "Eager early-exit must skip passes p=1,2!"
        assert len(attn._base_swa_cache_layer.writes) == 1
        assert len(attn.pass_swa_caches[0].writes) == 1, "halt_early_exit p=0 must mirror SWA into pass1!"
        assert len(attn.pass_swa_caches[1].writes) == 1, "halt_early_exit p=0 must mirror SWA into pass2!"
        assert torch.equal(attn.pass_swa_caches[0].writes[0], attn._base_swa_cache_layer.writes[0])
        assert torch.equal(attn.pass_swa_caches[1].writes[0], attn._base_swa_cache_layer.writes[0])

    # Also test eager early-exit break at p=1 (runs p=0 and p=1, skips p=2, mirrors p=1 -> pass2!)
    class _HaltAtP1Head(HaltHeadWeights):
        def halt_probs(self, s, pre_mix=None, *, pass_idx=0):
            return torch.full((s.shape[0],), 0.10 if pass_idx == 0 else 0.95, device=s.device)

    m_p1 = _MockModelNext(8, D, depth=3)
    out_p1 = _run_mock(
        m_p1, h0, pre0, cfg_adp, bundle,
        halt_head=_HaltAtP1Head(kind="linear", hidden_size=D, default_threshold=0.5),
    )
    assert torch.allclose(out_p1, outs_ref[2], atol=1e-6)
    for lid in range(2, 6):
        attn = m_p1.layers[lid].attn
        assert len(attn.calls) == 2, "halt_early_exit at p=1 must skip pass p=2!"
        assert len(attn._base_swa_cache_layer.writes) == 1
        assert len(attn.pass_swa_caches[0].writes) == 1
        assert len(attn.pass_swa_caches[1].writes) == 1, "halt_early_exit p=1 must mirror SWA into pass2!"
        assert torch.equal(attn.pass_swa_caches[1].writes[0], attn.pass_swa_caches[0].writes[0])


def test_defect1_realistic_vllm_staged_write_tensor_input_batch_and_rewind():
    """Regression test for Defect 1 (#400): realistic vLLM v2 `StagedWriteTensor` (`_uva_buf.np`,
    NO `.np`), `InputBatch` (GPU-only `input_ids`, NO `input_ids_cpu`), fresh thinking prefill ->
    decode, stale reused-slot protection, DSpark optimistic overshoot, rejection rewind, and
    clean transition to `FAST_T1` once `</think>` is safely committed."""

    class _RealisticStagedWriteTensor:
        """Exact mirror of `vllm/v1/worker/gpu/buffer_utils.py:131-162`: has `_uva_buf.np`, NO `.np`!"""

        def __init__(self, shape):
            self._uva_buf = types.SimpleNamespace(np=np.zeros(shape, dtype=np.int32))
            self.gpu = torch.zeros(shape, dtype=torch.int32)

    class _RealisticInputBatch:
        """Exact mirror of `vllm/v1/worker/gpu/input_batch.py:62-115`: GPU `input_ids`, NO `input_ids_cpu`!"""

        def __init__(
            self,
            *,
            req_ids,
            idx_mapping_np,
            query_start_loc_np,
            is_prefilling_np,
            num_computed_prefill_tokens_np,
            num_draft_tokens_per_req,
            num_tokens,
            num_tokens_after_padding=None,
        ):
            self.req_ids = list(req_ids)
            self.idx_mapping_np = np.asarray(idx_mapping_np, dtype=np.int64)
            self.query_start_loc_np = np.asarray(query_start_loc_np, dtype=np.int32)
            self.is_prefilling_np = np.asarray(is_prefilling_np, dtype=np.bool_)
            self.num_computed_prefill_tokens_np = np.asarray(num_computed_prefill_tokens_np, dtype=np.int32)
            self.num_draft_tokens_per_req = (
                None if num_draft_tokens_per_req is None else np.asarray(num_draft_tokens_per_req, dtype=np.int32)
            )
            self.num_tokens = int(num_tokens)
            self.num_tokens_after_padding = int(num_tokens_after_padding or num_tokens)
            self.input_ids = torch.zeros(self.num_tokens_after_padding, dtype=torch.int32)

    all_toks = _RealisticStagedWriteTensor((4, 64))
    assert not hasattr(all_toks, "np")
    assert get_host_token_table(all_toks) is all_toks._uva_buf.np

    # Simulate a STALE `</think>` left over in reused slot 1 from a prior finished request!
    all_toks._uva_buf.np[1, 5] = DSV41_THINK_END_TOKEN_ID
    req_states = types.SimpleNamespace(
        all_token_ids=all_toks,
        num_computed_tokens_np=np.zeros(4, dtype=np.int32),
    )

    tracker = PhaseGateTracker(
        max_num_tokens=64, server_max_depth=3, default_cd_omega=0.3,
        default_phase_gate=True, prefill_mode="token",
    )

    # 1. Fresh thinking request (num_computed_tokens=0, prompt ends in <think>=128821)
    prompt_think = [10, 20, 128804, DSV41_THINK_START_TOKEN_ID]  # len=4
    all_toks._uva_buf.np[1, :4] = prompt_think
    tracker.add_request("req_think", 1, prefill_token_ids=prompt_think, num_computed_tokens=0)

    # Chunked prefill: chunk 1 = [10, 20], chunk 2 = [128804, <think>]
    ib_p1 = _RealisticInputBatch(
        req_ids=["req_think"], idx_mapping_np=[1], query_start_loc_np=[0, 2],
        is_prefilling_np=[True], num_computed_prefill_tokens_np=[0],
        num_draft_tokens_per_req=[0], num_tokens=2,
    )
    assert not hasattr(ib_p1, "input_ids_cpu")
    plan_p1 = prepare_phase_gate_step_from_vllm(tracker, ib_p1, req_states)
    assert plan_p1.all_t1_bypass is True  # tokens [10, 20] are before <think>

    req_states.num_computed_tokens_np[1] = 2
    ib_p2 = _RealisticInputBatch(
        req_ids=["req_think"], idx_mapping_np=[1], query_start_loc_np=[0, 2],
        is_prefilling_np=[True], num_computed_prefill_tokens_np=[2],
        num_draft_tokens_per_req=[0], num_tokens=2,
    )
    plan_p2 = prepare_phase_gate_step_from_vllm(tracker, ib_p2, req_states)
    assert plan_p2.step_max_depth == 3
    assert tracker.row_in_think[:2].tolist() == [False, True]
    assert tracker.get_request_state("req_think")[0] is True  # committed_in_think == True!

    # 2. Decode step 1 with DSpark (5 drafts): optimistic num_computed_tokens_np=9 overshoots
    #    past stale `all_toks[1, 5] == </think>` (index 5 NOT yet written by GPU post_update!).
    #    Conservative lag (5 + 1 = 6) clamps safe_target to max(4, 9-6) = 4, avoiding stale slot 5!
    req_states.num_computed_tokens_np[1] = 9
    ib_d1 = _RealisticInputBatch(
        req_ids=["req_think"], idx_mapping_np=[1], query_start_loc_np=[0, 6],
        is_prefilling_np=[False], num_computed_prefill_tokens_np=[4],
        num_draft_tokens_per_req=[5], num_tokens=6,
    )
    plan_d1 = prepare_phase_gate_step_from_vllm(tracker, ib_d1, req_states)
    assert plan_d1.step_max_depth == 3 and not plan_d1.all_t1_bypass
    assert tracker.row_in_think[:6].tolist() == [True] * 6

    # 3. Draft rejection & retraction: GPU overwrote slots 4..5 with real thinking tokens [500, 501],
    #    and suppose a direct sync without lag had seen a retracted `</think>` at slot 6 then retracted
    #    to num_computed=6 (`safe_target` drops from 10 back to 6): rewind rescan restores `True`!
    all_toks._uva_buf.np[1, 4:7] = [500, 501, DSV41_THINK_END_TOKEN_ID]
    tracker.sync_committed_from_history("req_think", all_toks._uva_buf.np[1], 7, optimistic_lag=0)
    assert tracker.get_request_state("req_think")[0] is False  # temporarily saw slot 6 </think>
    # Retract: slot 6 was rejected and replaced with thinking token 502, len retracts to 6!
    all_toks._uva_buf.np[1, 6] = 502
    tracker.sync_committed_from_history("req_think", all_toks._uva_buf.np[1], 6, optimistic_lag=0)
    assert tracker.get_request_state("req_think")[0] is True, "Rewind rescan MUST restore in_think=True!"

    # 4. Now model truly commits `</think>` at slot 7 + answer tokens 8..14 -> safe_target >= 8 -> FAST_T1!
    all_toks._uva_buf.np[1, 6:15] = [502, DSV41_THINK_END_TOKEN_ID, 700, 701, 702, 703, 704, 705, 706]
    req_states.num_computed_tokens_np[1] = 15  # safe_target = 15 - 6 = 9 > 7!
    ib_d2 = _RealisticInputBatch(
        req_ids=["req_think"], idx_mapping_np=[1], query_start_loc_np=[0, 6],
        is_prefilling_np=[False], num_computed_prefill_tokens_np=[4],
        num_draft_tokens_per_req=[5], num_tokens=6,
    )
    plan_d2 = prepare_phase_gate_step_from_vllm(tracker, ib_d2, req_states)
    assert plan_d2.all_t1_bypass is True and plan_d2.step_max_depth == 1 and plan_d2.needs_swa_mirror is True

    # 5. Fresh chat request (prompt ends in </think>=128822) enters decode immediately in FAST_T1!
    prompt_chat = [10, 20, 128804, DSV41_THINK_END_TOKEN_ID]
    all_toks._uva_buf.np[2, :4] = prompt_chat
    tracker.add_request("req_chat", 2, prefill_token_ids=prompt_chat, num_computed_tokens=0)
    req_states.num_computed_tokens_np[2] = 4
    ib_chat_d = _RealisticInputBatch(
        req_ids=["req_chat"], idx_mapping_np=[2], query_start_loc_np=[0, 1],
        is_prefilling_np=[False], num_computed_prefill_tokens_np=[4],
        num_draft_tokens_per_req=[0], num_tokens=1,
    )
    plan_chat = prepare_phase_gate_step_from_vllm(tracker, ib_chat_d, req_states)
    assert plan_chat.all_t1_bypass is True and plan_chat.step_max_depth == 1


def test_defect2_paged_swa_cache_slot_mirror_exact_and_padding_safe():
    """Regression test for Defect 2 (#400): real 2D byte-packed `[num_pages, page_size * 528]`
    SWA `kv_cache` mirroring via `mirror_swa_pass_kv` / `copy_swa_cache_slots` copies exact
    528-byte records across distinct per-pass slot mappings while ignoring negative padding slots."""
    torch.manual_seed(404)
    num_pages, page_size = 4, 8
    page_bytes = page_size * SWA_RECORD_BYTES

    # Realistic vLLM `_Cache` objects with distinct pass0/pass1/pass2 byte-packed pages
    p0_kv = torch.zeros((num_pages, page_bytes), dtype=torch.uint8)
    p1_kv = torch.full((num_pages, page_bytes), 0xAA, dtype=torch.uint8)
    p2_kv = torch.full((num_pages, page_bytes), 0xBB, dtype=torch.uint8)

    # Write distinct non-zero 528-byte records into p0 slots 9 (page 1, off 1) and 19 (page 2, off 3)
    rec_a = torch.randint(1, 200, (SWA_RECORD_BYTES,), dtype=torch.uint8)
    rec_b = torch.randint(1, 200, (SWA_RECORD_BYTES,), dtype=torch.uint8)
    p0_kv[1, 1 * SWA_RECORD_BYTES : 2 * SWA_RECORD_BYTES] = rec_a
    p0_kv[2, 3 * SWA_RECORD_BYTES : 4 * SWA_RECORD_BYTES] = rec_b

    base_cache = types.SimpleNamespace(prefix="L24.swa", kv_cache=p0_kv, block_size=page_size)
    pass1_cache = types.SimpleNamespace(prefix="L24.swa.pass1", kv_cache=p1_kv, block_size=page_size)
    pass2_cache = types.SimpleNamespace(prefix="L24.swa.pass2", kv_cache=p2_kv, block_size=page_size)
    layer = types.SimpleNamespace(
        attn=types.SimpleNamespace(
            _base_swa_cache_layer=base_cache,
            pass_swa_caches=[pass1_cache, pass2_cache],
        )
    )

    # Distinct per-pass slot mappings + negative padding slot (-1)!
    meta = {
        "L24.swa": types.SimpleNamespace(slot_mapping=torch.tensor([9, 19, -1], dtype=torch.int64)),
        "L24.swa.pass1": types.SimpleNamespace(slot_mapping=torch.tensor([10, 22, -1], dtype=torch.int64)),
        "L24.swa.pass2": types.SimpleNamespace(slot_mapping=torch.tensor([12, 25, -1], dtype=torch.int64)),
    }
    mirror_swa_pass_kv(layer, src_pass_idx=0, dst_pass_indices=(1, 2), num_tokens=3, attn_metadata=meta)

    # Verify exact 528-byte copies landed at pass1 slots (10 -> p1 off 2, 22 -> p2 off 6)
    # and pass2 slots (12 -> p1 off 4, 25 -> p3 off 1), while untouched slots (incl. slot 0!) kept sentinel bytes!
    assert torch.equal(p1_kv[1, 2 * SWA_RECORD_BYTES : 3 * SWA_RECORD_BYTES], rec_a)
    assert torch.equal(p1_kv[2, 6 * SWA_RECORD_BYTES : 7 * SWA_RECORD_BYTES], rec_b)
    assert torch.equal(p2_kv[1, 4 * SWA_RECORD_BYTES : 5 * SWA_RECORD_BYTES], rec_a)
    assert torch.equal(p2_kv[3, 1 * SWA_RECORD_BYTES : 2 * SWA_RECORD_BYTES], rec_b)
    # Sentinel untouched on slot 0 (padding -1 must NEVER touch slot 0 in eager mode!)
    assert bool((p1_kv[0, :SWA_RECORD_BYTES] == 0xAA).all())
    assert bool((p2_kv[0, :SWA_RECORD_BYTES] == 0xBB).all())

    # Direct `copy_swa_cache_slots` sanity check on 3D cache layout with valid slot 0 + padding -1
    s3 = torch.arange(2 * 4 * 16, dtype=torch.uint8).view(2, 4, 16)
    d3 = torch.full((2, 4, 16), 99, dtype=torch.uint8)
    copy_swa_cache_slots(
        s3, d3,
        torch.tensor([0, -1, 5], dtype=torch.int64),
        torch.tensor([0, -1, 6], dtype=torch.int64),
        page_size=4, record_bytes=16,
    )
    assert torch.equal(d3[0, 0], s3[0, 0]), "Valid slot 0 must NOT be overwritten by trailing padding -1!"
    assert torch.equal(d3[1, 2], s3[1, 1])
    assert bool((d3[0, 1] == 99).all())

    # Padded/strided hybrid KV pool regression (`page_bytes = page_size * 528 + 64`, stride(0) > needed)!
    ps_pad = 16
    padded_bytes = ps_pad * SWA_RECORD_BYTES + 64
    src_pad = torch.zeros((4, padded_bytes), dtype=torch.uint8)
    dst_pad = torch.zeros((4, padded_bytes), dtype=torch.uint8)
    # Also test a non-contiguous strided slice where stride(0) > shape[1]
    src_backing = torch.zeros((4, padded_bytes + 128), dtype=torch.uint8)
    dst_backing = torch.zeros((4, padded_bytes + 128), dtype=torch.uint8)
    src_strided = src_backing[:, :padded_bytes]
    dst_strided = dst_backing[:, :padded_bytes]
    for src_t, dst_t in ((src_pad, dst_pad), (src_strided, dst_strided)):
        src_t[0, 5 * SWA_RECORD_BYTES : 6 * SWA_RECORD_BYTES] = 77
        src_t[1, 3 * SWA_RECORD_BYTES : 4 * SWA_RECORD_BYTES] = 99
        copy_swa_cache_slots(
            src_t,
            dst_t,
            torch.tensor([5, 19, -1], dtype=torch.int64),
            torch.tensor([5, 19, -1], dtype=torch.int64),
            page_size=ps_pad,
            record_bytes=SWA_RECORD_BYTES,
        )
        assert bool((dst_t[0, 5 * SWA_RECORD_BYTES : 6 * SWA_RECORD_BYTES] == 77).all()), (
            "Padded/strided SWA slot 5 MUST be mutated in-place!"
        )
        assert bool((dst_t[1, 3 * SWA_RECORD_BYTES : 4 * SWA_RECORD_BYTES] == 99).all()), (
            "Padded/strided SWA slot 19 MUST be mutated in-place!"
        )
        assert bool((dst_t[0, 0:SWA_RECORD_BYTES] == 0).all())
        assert bool((dst_t[:, ps_pad * SWA_RECORD_BYTES :] == 0).all())


def test_upgrade_c_per_request_dynamic_depth_and_omega_validation_and_parity():
    """Verify `parse_request_loop_control` bounds + mixed-depth/omega batch exact parity."""
    # Validation checks
    ctrl = parse_request_loop_control(
        {"loop_depth": 2, "loop_cd_omega": 0.25, "loop_cd_ref": "first", "loop_phase_gate": True, "loop_halt_threshold": 0.6},
        server_max_depth=3, default_depth=3, default_cd_omega=0.3,
    )
    assert (ctrl.depth, ctrl.cd_omega, ctrl.cd_ref, ctrl.phase_gate, ctrl.halt_threshold) == (2, 0.25, "first", True, 0.6)

    with pytest.raises(ValueError, match="out of valid range"):
        parse_request_loop_control({"loop_depth": 4}, server_max_depth=3, default_depth=3, default_cd_omega=0.3)
    with pytest.raises(ValueError, match="out of valid range"):
        parse_request_loop_control({"loop_depth": 0}, server_max_depth=3, default_depth=3, default_cd_omega=0.3)
    with pytest.raises(ValueError, match="out of valid range"):
        parse_request_loop_control({"loop_cd_omega": -0.1}, server_max_depth=3, default_depth=3, default_cd_omega=0.3)
    with pytest.raises(ValueError, match="loop_cd_ref"):
        parse_request_loop_control({"loop_cd_ref": "invalid"}, server_max_depth=3, default_depth=3, default_cd_omega=0.3)

    # End-to-end mixed batch: Req A (depth=1), Req B (depth=2, omega=0.25), Req C (depth=3, omega=0.3)
    torch.manual_seed(88)
    D, hc = 32, 4
    h0 = torch.randn(3, hc, D)
    pre0 = torch.full((3, hc), 0.25)
    bundle = _make_mock_bundle_next(hidden=D, hc=hc, passes=3)

    ref_a = _run_mock(
        _MockModelNext(8, D, 3), h0, pre0,
        LoopRuntimeConfig("mock", depth=1, zero=False, cd_omega=0.0, cd_ref="prev", anchor_only=False),
        bundle,
    )
    ref_b = _run_mock(
        _MockModelNext(8, D, 3), h0, pre0,
        LoopRuntimeConfig("mock", depth=2, zero=False, cd_omega=0.25, cd_ref="prev", anchor_only=False),
        bundle,
    )
    ref_c = _run_mock(
        _MockModelNext(8, D, 3), h0, pre0,
        LoopRuntimeConfig("mock", depth=3, zero=False, cd_omega=0.30, cd_ref="prev", anchor_only=False),
        bundle,
    )

    tracker = PhaseGateTracker(
        max_num_tokens=16, server_max_depth=3, default_cd_omega=0.30,
        default_phase_gate=False, allow_dynamic_override=True,
    )
    tracker.add_request("req_a", 0, extra_args={"loop_depth": 1})
    tracker.add_request("req_b", 1, extra_args={"loop_depth": 2, "loop_cd_omega": 0.25})
    tracker.add_request("req_c", 2, extra_args={"loop_depth": 3, "loop_cd_omega": 0.30})
    plan = tracker.prepare_step(
        req_ids=["req_a", "req_b", "req_c"],
        query_start_loc=[0, 1, 2, 3],
        step_token_ids=[11, 22, 33],
    )
    assert plan.step_max_depth == 3 and plan.is_mixed_batch is True

    m_dyn = _MockModelNext(8, D, 3)
    cfg_dyn = LoopRuntimeConfig(
        "mock", depth=3, zero=False, cd_omega=0.30, cd_ref="prev", anchor_only=False, dynamic_depth=True
    )
    out_dyn = _run_mock(m_dyn, h0, pre0, cfg_dyn, bundle, tracker=tracker)

    assert torch.allclose(out_dyn[0], ref_a[0], atol=1e-6), "Req A (depth=1) mismatch in mixed batch!"
    assert torch.allclose(out_dyn[1], ref_b[1], atol=1e-6), "Req B (depth=2, omega=0.25) mismatch in mixed batch!"
    assert torch.allclose(out_dyn[2], ref_c[2], atol=1e-6), "Req C (depth=3, omega=0.30) mismatch in mixed batch!"


def test_loop_cd_per_token_matches_scalar_bitwise():
    """Verify `loop_cd_per_token` matches scalar `loop_cd` row-by-row including omega=0 bitwise identity."""
    torch.manual_seed(19)
    final = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    ref = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    omegas = torch.tensor([0.0, 0.25, 0.3, 0.5], dtype=torch.float32)

    got = loop_cd_per_token(final, ref, omegas)
    assert torch.equal(got[0], final[0]), "omega=0 row must be bitwise identical to final!"
    for i, w in enumerate(omegas.tolist()):
        exp = loop_cd(final[i : i + 1], ref[i : i + 1], w)[0]
        assert torch.equal(got[i], exp), f"row {i} (omega={w}) differs from scalar loop_cd!"


def _write_synthetic_sushi_export(
    out_dir: Path, *, with_horizon: bool, D: int = 32, hc: int = 4, r: int = 8
) -> dict[str, torch.Tensor]:
    torch.manual_seed(2026)
    et: dict[str, torch.Tensor] = {}
    for q in (1, 2):
        et[f"entry.p{q}.gs"] = torch.randn(hc, D, dtype=torch.float32) * 0.05
        et[f"entry.p{q}.gm"] = torch.randn(hc, D, dtype=torch.float32) * 0.05
        et[f"entry.p{q}.a"] = torch.randn(2 * D, r, dtype=torch.float32) * 0.1
        et[f"entry.p{q}.b"] = torch.randn(r, D, dtype=torch.float32) * 0.1
    if with_horizon:
        for key in ("p1_r0", "p1_r1", "p2_r0"):
            et[f"entry.horizon.{key}.gs"] = torch.randn(hc, 1, dtype=torch.float32) * 0.03
            et[f"entry.horizon.{key}.gm"] = torch.randn(hc, 1, dtype=torch.float32) * 0.03
    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(et, str(out_dir / "entry.safetensors"))
    (out_dir / "loop.json").write_text(
        json.dumps(
            {
                "format": "sushi-dsv41-loop-v1",
                "core": [24, 36],
                "coda": [36, 37, 38, 39],
                "passes": 3,
                "entry_rank": r,
                "hidden": D,
                "hc_mult": hc,
                "lora_rank": 24,
                "lora_scale": 2.0,
                "horizon_cond": with_horizon,
            }
        )
    )
    return et


def test_horizon_cond_parity_and_extrapolation(tmp_path: Path):
    """Verify `resolve_entry_gates` + `entry_apply` matches explicit `(gs + h_gs, gm + h_gm)` for T=2, T=3, T=4."""
    et = _write_synthetic_sushi_export(tmp_path / "exp_h", with_horizon=True)
    bundle = load_loop_bundle(tmp_path / "exp_h")
    assert bundle.horizon_cond is True
    assert set(bundle.entries.keys()) == {1, 2}

    torch.manual_seed(77)
    anchor = torch.randn(3, 4, 32, dtype=torch.bfloat16)
    s_curr = torch.randn(3, 4, 32, dtype=torch.bfloat16)

    cases = [
        # (total_depth, pass_idx, q, h_key)
        (2, 1, 1, "p1_r0"),
        (3, 1, 1, "p1_r1"),
        (3, 2, 2, "p2_r0"),
        (4, 1, 1, "p1_r1"),
        (4, 2, 2, "p2_r0"),
        (4, 3, 2, "p2_r0"),
    ]
    for total_depth, p, q, h_key in cases:
        ew, gs_eff, gm_eff, is_zero = resolve_entry_gates(bundle.entries, p, total_depth, bundle.passes)
        assert is_zero is False
        got = entry_apply(anchor, s_curr, gs_eff, gm_eff, ew.a, ew.b)
        exp = entry_apply(
            anchor,
            s_curr,
            et[f"entry.p{q}.gs"] + et[f"entry.horizon.{h_key}.gs"],
            et[f"entry.p{q}.gm"] + et[f"entry.horizon.{h_key}.gm"],
            et[f"entry.p{q}.a"],
            et[f"entry.p{q}.b"],
        )
        max_diff = (got.float() - exp.float()).abs().max().item()
        assert max_diff < 1e-6, f"horizon mismatch for {(total_depth, p, h_key)}: {max_diff}"

    # Verify T=2 and T=3 pick distinct gates at p=1
    _, gs_t2, _, _ = resolve_entry_gates(bundle.entries, 1, 2, 3)
    _, gs_t3, _, _ = resolve_entry_gates(bundle.entries, 1, 3, 3)
    assert not torch.equal(gs_t2, gs_t3)


def test_horizon_cond_zeroed_and_legacy_fallback(tmp_path: Path):
    """Verify `bundle.zeroed()` clears horizon gates cleanly and legacy bundles keep `horizon_cond=False`."""
    _write_synthetic_sushi_export(tmp_path / "exp_h", with_horizon=True)
    b_h = load_loop_bundle(tmp_path / "exp_h")
    z = b_h.zeroed()
    assert z.horizon_cond is False
    anchor = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    s_curr = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    for depth in (2, 3, 4):
        for p in range(1, depth):
            ew, gs_eff, gm_eff, is_zero = resolve_entry_gates(z.entries, p, depth, z.passes)
            assert is_zero is True
            assert torch.equal(entry_apply(anchor, s_curr, gs_eff, gm_eff, ew.a, ew.b), anchor)

    et_leg = _write_synthetic_sushi_export(tmp_path / "exp_legacy", with_horizon=False)
    b_leg = load_loop_bundle(tmp_path / "exp_legacy")
    assert b_leg.horizon_cond is False
    ew, gs_eff, gm_eff, is_zero = resolve_entry_gates(b_leg.entries, 1, 3, b_leg.passes)
    assert is_zero is False
    assert torch.equal(gs_eff, et_leg["entry.p1.gs"])
    assert torch.equal(gm_eff, et_leg["entry.p1.gm"])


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


def test_native_1214_v1_real_export_contract():
    """Verify exported `native_1214_v1` bundle contract when mounted or present on host."""
    cand = Path("/loop")
    if not (cand / "loop.json").is_file():
        env_dir = os.environ.get("DSV41_LOOP_TEST_DIR", "").strip()
        if env_dir:
            cand = Path(env_dir)
    if not (cand / "loop.json").is_file():
        pytest.skip("native_1214_v1 export directory not present")
    bundle = load_loop_bundle(cand)
    assert bundle.horizon_cond is True
    assert bundle.has_any_wo_a_lora() is False
    assert bundle.halt_head is not None
    assert len(bundle.core_lora) == 12
    assert len(bundle.coda_lora) == 4
    assert bundle.lora_rank == 24
    assert bundle.lora_scale == 2.0
    assert bundle.passes == 3
    _, gs_t2, _, _ = resolve_entry_gates(bundle.entries, 1, 2, 3)
    _, gs_t3, _, _ = resolve_entry_gates(bundle.entries, 1, 3, 3)
    assert not torch.equal(gs_t2, gs_t3)


def test_mixed_batch_per_token_horizon_gates_and_runtime_guards(tmp_path: Path):
    """Verify per-token horizon gates, non-speculative async opt_lag, post-capture lock, 5D SWA copy, and SwiGLU limit=0.0."""
    from dsv41_loop.math_ops import resolve_entry_gates_per_token
    from dsv41_loop.sm121_tilelang import _swiglu_clamp_bf16

    # 1. Mixed-batch per-token horizon conditioning (token 0 -> T=2 rem=0, token 1 -> T=3 rem=1 on pass p=1)
    _write_synthetic_sushi_export(tmp_path / "exp_hmix", with_horizon=True, D=32, hc=4, r=8)
    bundle = load_loop_bundle(tmp_path / "exp_hmix")
    anchor = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    s_curr = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    row_td = torch.tensor([2, 3], dtype=torch.int32)
    ew, gs_pt, gm_pt, z_pt = resolve_entry_gates_per_token(bundle.entries, 1, row_td, bundle.passes, 2)
    assert z_pt is False and gs_pt.shape == (2, 4, 32) and gm_pt.shape == (2, 4, 32)
    out_mixed = entry_apply(anchor, s_curr, gs_pt, gm_pt, ew.a, ew.b, zero_short_circuit=False)

    _, gs_d2, gm_d2, _ = resolve_entry_gates(bundle.entries, 1, 2, bundle.passes)
    _, gs_d3, gm_d3, _ = resolve_entry_gates(bundle.entries, 1, 3, bundle.passes)
    out_d2 = entry_apply(anchor[:1], s_curr[:1], gs_d2, gm_d2, ew.a, ew.b, zero_short_circuit=False)
    out_d3 = entry_apply(anchor[1:], s_curr[1:], gs_d3, gm_d3, ew.a, ew.b, zero_short_circuit=False)
    assert torch.equal(out_mixed[0], out_d2[0])
    assert torch.equal(out_mixed[1], out_d3[0])
    assert not torch.equal(gs_pt[0], gs_pt[1])

    # 2. Non-speculative --async-scheduling optimistic +1 lag must NOT read stale recycled think_end_id slot!
    tr = PhaseGateTracker(
        max_num_tokens=8,
        server_max_depth=3,
        default_phase_gate=True,
        think_start_id=128821,
        think_end_id=128822,
        device=torch.device("cpu"),
    )
    tr.add_request("r1", 0, prefill_token_ids=[10, 128821])
    # Prefill prompt [10, <think>] -> enters think phase (scanned=2)
    tr.prepare_step(
        req_ids=["r1"],
        query_start_loc=[0, 2],
        step_token_ids=None,
        is_prefilling=[True],
        committed_history_by_req={"r1": ([10, 128821, 55, 128822], 2)},
        num_computed_prefill_tokens=[0],
        num_draft_tokens_per_req=[0],
    )
    # Decode step under --async-scheduling: n_comp was optimistically bumped to 4 while slot [3] still holds
    # stale `128822` (</think>) from a recycled request! `n_draft=0`, `q_len=1` -> opt_lag=1 -> safe_target=3!
    plan = tr.prepare_step(
        req_ids=["r1"],
        query_start_loc=[0, 1],
        step_token_ids=None,
        is_prefilling=[False],
        committed_history_by_req={"r1": ([10, 128821, 55, 128822], 4)},
        num_draft_tokens_per_req=[0],
    )
    assert plan.step_max_depth == 3 and tr.row_target_depth[0].item() == 3

    # 3. Post-CUDA-graph-capture buffer reallocation guard
    tr.mark_graphs_captured()
    with pytest.raises(RuntimeError, match="captured buffer capacity"):
        tr.prepare_dummy_step(16)

    # 4. 5D [2, num_blocks, page_size, heads, head_dim] KV-plane SWA slot copy (including num_blocks == page_size + non-contiguous inner strides)
    src_5d = torch.arange(2 * 4 * 4 * 3 * 4, dtype=torch.bfloat16).reshape(2, 4, 4, 3, 4)[:, :, :, :2, :]
    dst_5d = torch.zeros(2, 4, 4, 3, 4, dtype=torch.bfloat16)[:, :, :, :2, :]
    assert not dst_5d.is_contiguous()
    slots = torch.tensor([1, 9, 14, -1], dtype=torch.int64)
    copy_swa_cache_slots(src_5d, dst_5d, slots, slots, page_size=4)
    for s in (1, 9, 14):
        blk, off = divmod(s, 4)
        assert torch.equal(dst_5d[:, blk, off], src_5d[:, blk, off])
    assert torch.count_nonzero(dst_5d[:, 0, 0]) == 0

    # 5. _swiglu_clamp_bf16 with limit=0.0 must NOT zero out positive activations
    gu = torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16)
    out_lim0 = _swiglu_clamp_bf16(gu, 0.0)
    out_none = _swiglu_clamp_bf16(gu, None)
    assert torch.equal(out_lim0, out_none) and float(out_lim0.item()) > 1.0

    # 6. is_prefilling=None infers prefill from prompt_len > committed_len when step_token_ids is None
    tr2 = PhaseGateTracker(
        max_num_tokens=16,
        server_max_depth=3,
        default_phase_gate=True,
        prefill_mode="token",
        allow_dynamic_override=True,
        think_start_id=128821,
        think_end_id=128822,
        device=torch.device("cpu"),
    )
    assert tr2.prepare_dummy_step(4).any_halt_active is True
    tr2.add_request("rp", 0, prefill_token_ids=[10, 128821, 55])
    p_pre = tr2.prepare_step(
        req_ids=["rp"],
        query_start_loc=[0, 3],
        step_token_ids=None,
        is_prefilling=None,
        num_computed_prefill_tokens=[0],
    )
    assert p_pre.step_max_depth == 3 and tr2.row_target_depth[0].item() == 1 and tr2.row_target_depth[1].item() == 3

    # 7. load_halt_head rejects unconsumed tensor keys and collapse='learned' without stream_weight
    from safetensors.torch import save_file

    hh_dir = tmp_path / "bad_hh"
    hh_dir.mkdir()
    save_file({"halt.weight": torch.ones(8), "halt.typo_bias": torch.zeros(1)}, str(hh_dir / "halt_head.safetensors"))
    (hh_dir / "halt_head.json").write_text(json.dumps({"collapse": "pre_mix"}))
    with pytest.raises(ValueError, match="unconsumed halt head tensor keys"):
        load_halt_head(hh_dir)
    save_file({"halt.weight": torch.ones(8)}, str(hh_dir / "halt_head.safetensors"))
    (hh_dir / "halt_head.json").write_text(json.dumps({"collapse": "learned"}))
    with pytest.raises(ValueError, match="requires stream_weight"):
        load_halt_head(hh_dir)
