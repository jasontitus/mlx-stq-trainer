"""SM121 (DGX Spark GB10) TileLang adapter for `dsv41_loop`.

Hooks `vllm.models.deepseek_v4_1.nvidia.model` (the TileLang SM121 backend used by
`christopherowen/spark-ds41f`) with:
  1. Per-pass isolated 128-token SWA `_Cache` layers across recurrent core `[24, 36)`.
  2. Sequence-parallel prefill disabled so all TP ranks carry full hidden state
     into/out of `WorkspaceEntry` and `LoopCD`.
  3. Unfused BF16 Tensor-Core LoRAs (`fused_wqa_wkv`, `wq_b`, `wo_a` + MXFP8 recast,
     `wo_b`, and `shared_experts` `fused_w13`/`w2`) across passes `p >= 1` and coda.
  4. Zero-short-circuit / `DSV41_LOOP_ZERO=1` identity path (bypasses LoRA and
     dequant/recast wrappers completely on Gate 0).
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .math_ops import (
    HaltHeadWeights,
    LayerLoRA,
    WorkspaceEntryWeights,
    entry_apply,
    fold_wo_a_into_wo_b_lora,
    grouped_wo_a_lora_add,
    loop_cd,
    lora_addmm_masked,
    lora_mm_pair,
    resolve_entry_gates,
    resolve_entry_gates_per_token,
)
from .phase_gate import (
    HALT_DISABLED_THRESHOLD,
    PhaseGateTracker,
    StepLoopPlan,
    finalize_core_exit,
    get_host_token_table,
    resolve_tracker_max_tokens,
    track_new_request,
    update_core_exit_state,
)
from .plugin import mirror_swa_pass_kv

logger = logging.getLogger("dsv41_loop.sm121")


def _swiglu_clamp_bf16(gate_up: torch.Tensor, limit: float | None) -> torch.Tensor:
    """Compute DeepSeek reference clamped SwiGLU in FP32 -> BF16 for shared expert w2 LoRA."""
    inter = gate_up.shape[-1] // 2
    g = gate_up[..., :inter].to(torch.float32)
    u = gate_up[..., inter:].to(torch.float32)
    if limit is not None and float(limit) > 0.0:
        lim = float(limit)
        g = torch.clamp(g, max=lim)
        u = torch.clamp(u, min=-lim, max=lim)
    return (F.silu(g) * u).to(gate_up.dtype)


class _LoopedWOProjection:
    """Wraps `TileLangWOProjection` to inject `wo_a` and `wo_b` LoRAs when active.

    Upgrade B (`wo_a`-free fused MXFP8 fast path):
      When `lora.wo_a is None` and `lora.wo_b is not None`:
        1. Preferred folded path (`wo_b_fold=True`, default): precomputes
           `M = concat_g(W_wo_a[g]^T @ A_wo_b[g])` (`[groups * 4096, r]`, 256 KB BF16/layer)
           once at weight-bind time, then routes 100% through stock fused `self.inner(o, out)`
           (native TileLang MXFP8 `WO-A -> WO-B`, zero FP8->FP32->BF16 dequant, zero UE8M0
           bit-shifts, zero `pdl.per_token_cast` recast!) and applies `lora_addmm_masked` on
           `o.view(rows, -1)` directly into `out[:rows]`.
        2. Unfolded fallback (`wo_b_fold=False` or custom inner without `a.weight`): still
           executes `self.inner.a` -> `_block32_gemm(self.inner.b)` back-to-back (preserving
           L2 residency and eliminating `grouped_wo_a_lora_add` + `pdl.per_token_cast` recast),
           then dequantizes `(xq, sf)` solely for `lora.wo_b`.
    """

    def __init__(
        self,
        inner: Any,
        attn: nn.Module,
        *,
        zero: bool,
        wo_b_fold: bool = True,
    ) -> None:
        self.inner = inner
        self.attn = attn
        self.zero = zero
        self.wo_b_fold = bool(wo_b_fold)
        self._folded_wo_b_a_src_id: int | None = None
        self._folded_wo_b_a: torch.Tensor | None = None
        self.precompute_folded_wo_b()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def precompute_folded_wo_b(self) -> torch.Tensor | None:
        """Precompute `M = W_wo_a^T @ A_wo_b` once outside CUDA graph capture."""
        lora = getattr(self.attn, "_dsv41_lora", None)
        if (
            self.zero
            or not self.wo_b_fold
            or lora is None
            or lora.wo_a is not None
            or lora.wo_b is None
        ):
            self._folded_wo_b_a_src_id = None
            self._folded_wo_b_a = None
            return None
        return self._get_folded_wo_b_a(lora.wo_b[0])

    def _get_folded_wo_b_a(self, wo_b_a: torch.Tensor) -> torch.Tensor | None:
        if not self.wo_b_fold:
            return None
        src_id = id(wo_b_a)
        if self._folded_wo_b_a_src_id == src_id and self._folded_wo_b_a is not None:
            return self._folded_wo_b_a
        inner_a = getattr(self.inner, "a", None)
        if inner_a is None:
            return None
        w = getattr(inner_a, "weight", None)
        groups = int(getattr(inner_a, "groups", 0))
        cols = int(getattr(inner_a, "columns", 0))
        if w is None or groups <= 0 or cols <= 0:
            return None
        sf = getattr(inner_a, "tilelang_weight_sf", None)
        if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and sf is None:
            return None
        rank_width = int(getattr(self.inner, "rank_width", cols // groups))
        folded = fold_wo_a_into_wo_b_lora(
            w,
            sf,
            wo_b_a,
            groups=groups,
            rank_width=rank_width,
            out_dtype=wo_b_a.dtype,
        )
        self._folded_wo_b_a_src_id = src_id
        self._folded_wo_b_a = folded
        return folded

    def __call__(self, o: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        lora = getattr(self.attn, "_dsv41_lora", None)
        if (
            self.zero
            or not getattr(self.attn, "_dsv41_lora_active", False)
            or lora is None
            or (lora.wo_a is None and lora.wo_b is None)
        ):
            return self.inner(o, out)

        rows = o.shape[0]
        if not rows or self.inner.a.columns == 0:
            return self.inner(o, out)

        row_mask = getattr(self.attn, "_dsv41_row_mask", None)
        lr = getattr(lora, "lora_round", "trainer")

        # Upgrade B fast path: `lora.wo_a is None` -> keep stock fused MXFP8 `self.inner(o, out)`!
        if lora.wo_a is None:
            assert lora.wo_b is not None
            folded_a = self._get_folded_wo_b_a(lora.wo_b[0])
            if folded_a is not None:
                self.inner(o, out)
                out[:rows] = lora_addmm_masked(
                    out[:rows], o.view(rows, -1), folded_a, lora.wo_b[1], row_mask, lora_round=lr
                )
                return out

            # Unfolded `wo_a is None` fallback: keep WO-A -> WO-B back-to-back with ZERO recast!
            from vllm.models.deepseek_v4_1.tilelang.linear import (
                _activation_specs,
                _block32_gemm,
                _scratch,
            )
            from vllm.v1.worker.workspace import current_preallocated_workspace

            scratch = current_preallocated_workspace()
            partial_specs = self.inner.a.partial_specs(rows)
            views = _scratch(
                (
                    *partial_specs,
                    *_activation_specs(rows, self.inner.a.columns, self.inner.b.tilelang_decode_rows),
                ),
                scratch,
            )
            partials = views[0] if partial_specs else None
            xq, sf = views[-2], views[-1]
            self.inner.a(o.view(rows, -1), xq[:rows], sf[:rows], partials)
            _block32_gemm(self.inner.b, xq, sf, out, rows)

            cols = self.inner.a.columns
            vals = xq[:rows].to(torch.float32).view(rows, cols // 32, 32)
            exps = sf[:rows, : (cols // 32)].to(torch.int32)
            scales = torch.bitwise_left_shift(exps, 23).view(torch.float32).unsqueeze(-1)
            z = (vals * scales).view(rows, cols).to(torch.bfloat16)
            out[:rows] = lora_addmm_masked(
                out[:rows], z, lora.wo_b[0], lora.wo_b[1], row_mask, lora_round=lr
            )
            return out

        from vllm.models.deepseek_v4_1.tilelang import pdl
        from vllm.models.deepseek_v4_1.tilelang.gemm import SF_BLOCK
        from vllm.models.deepseek_v4_1.tilelang.linear import (
            _activation_specs,
            _block32_gemm,
            _scratch,
        )
        from vllm.v1.worker.workspace import current_preallocated_workspace

        scratch = current_preallocated_workspace()
        partial_specs = self.inner.a.partial_specs(rows)
        views = _scratch(
            (
                *partial_specs,
                *_activation_specs(rows, self.inner.a.columns, self.inner.b.tilelang_decode_rows),
            ),
            scratch,
        )
        partials = views[0] if partial_specs else None
        xq, sf = views[-2], views[-1]
        self.inner.a(o.view(rows, -1), xq[:rows], sf[:rows], partials)

        cols = self.inner.a.columns
        # Dequantize WO-A MXFP8 output -> BF16 (exact exponent 2**(ue8m0 - 127))
        vals = xq[:rows].to(torch.float32).view(rows, cols // 32, 32)
        exps = sf[:rows, : (cols // 32)].to(torch.int32)
        scales = torch.bitwise_left_shift(exps, 23).view(torch.float32).unsqueeze(-1)
        z = (vals * scales).view(rows, cols).to(torch.bfloat16)

        groups = self.inner.a.groups
        rank = self.inner.rank_width
        z_updated = grouped_wo_a_lora_add(
            z.view(rows, groups, rank),
            o.view(rows, groups, -1),
            lora.wo_a[0],
            lora.wo_a[1],
            lora_round=lr,
        ).reshape(rows, cols)
        if row_mask is not None:
            m = row_mask[:rows].to(device=z.device, dtype=z.dtype).view(rows, 1)
            z = torch.where(m > 0, z_updated, z)
        else:
            z = z_updated
        pdl.per_token_cast(
            z.contiguous(),
            "e4m3",
            SF_BLOCK,
            round_sf=True,
            use_packed_ue8m0=True,
            out=(xq[:rows], sf[:rows]),
        )

        _block32_gemm(self.inner.b, xq, sf, out, rows)
        if lora.wo_b is not None:
            out[:rows] = lora_addmm_masked(
                out[:rows], z, lora.wo_b[0], lora.wo_b[1], row_mask, lora_round=lr
            )
        return out


def _install_sm121_attn_hooks(attn: nn.Module, *, zero: bool) -> None:
    if getattr(attn, "_dsv41_loop_sm121_attn_hooks", False):
        return
    attn._dsv41_loop_sm121_attn_hooks = True
    attn._dsv41_lora_active = False
    attn._dsv41_lora = None
    attn._dsv41_row_mask = None

    if zero:
        return

    orig_fused_fwd = attn.fused_wqa_wkv.forward
    orig_wq_b_fwd = attn.wq_b.forward

    def hooked_fused_wqa_wkv(input_: Any) -> Any:
        res = orig_fused_fwd(input_)
        if not attn._dsv41_lora_active or attn._dsv41_lora is None:
            return res
        lora = attn._dsv41_lora
        if lora.wq_a is None and lora.wkv is None:
            return res
        x = input_[0] if isinstance(input_, tuple) else input_
        qr_kv, bias = res if isinstance(res, tuple) else (res, None)
        row_mask = attn._dsv41_row_mask
        lr = getattr(lora, "lora_round", "trainer")
        if lora.fused_wqa_wkv is not None and qr_kv.shape[-1] == lora.fused_wqa_wkv_out:
            out = lora_addmm_masked(
                qr_kv, x, lora.fused_wqa_wkv[0], lora.fused_wqa_wkv[1], row_mask, lora_round=lr
            )
        else:
            out = qr_kv.clone()
            if lora.fused_wqa_wkv is not None and qr_kv.shape[-1] > lora.fused_wqa_wkv_out:
                w = lora.fused_wqa_wkv_out
                out[..., :w] = lora_addmm_masked(
                    out[..., :w], x, lora.fused_wqa_wkv[0], lora.fused_wqa_wkv[1], row_mask, lora_round=lr
                )
            else:
                if lora.wq_a is not None:
                    out[..., : attn.q_lora_rank] = lora_addmm_masked(
                        out[..., : attn.q_lora_rank], x, lora.wq_a[0], lora.wq_a[1], row_mask, lora_round=lr
                    )
                if lora.wkv is not None:
                    kv_end = attn.q_lora_rank + lora.wkv[1].shape[1]
                    out[..., attn.q_lora_rank : kv_end] = lora_addmm_masked(
                        out[..., attn.q_lora_rank : kv_end], x, lora.wkv[0], lora.wkv[1], row_mask, lora_round=lr
                    )
        return (out, bias) if isinstance(res, tuple) else out

    def hooked_wq_b(input_: Any) -> Any:
        res = orig_wq_b_fwd(input_)
        if not attn._dsv41_lora_active or attn._dsv41_lora is None or attn._dsv41_lora.wq_b is None:
            return res
        x = input_[0] if isinstance(input_, tuple) else input_
        row_mask = attn._dsv41_row_mask
        lr = getattr(attn._dsv41_lora, "lora_round", "trainer")
        if isinstance(res, tuple):
            q, bias = res
            return (
                lora_addmm_masked(q, x, attn._dsv41_lora.wq_b[0], attn._dsv41_lora.wq_b[1], row_mask, lora_round=lr),
                bias,
            )
        return lora_addmm_masked(res, x, attn._dsv41_lora.wq_b[0], attn._dsv41_lora.wq_b[1], row_mask, lora_round=lr)

    attn.fused_wqa_wkv.forward = hooked_fused_wqa_wkv
    attn.wq_b.forward = hooked_wq_b


def _install_sm121_shared_expert_hooks(layer: nn.Module, *, expect_shared_lora: bool, zero: bool) -> None:
    from .plugin import _tp_all_reduce

    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is None:
        if expect_shared_lora:
            raise RuntimeError(
                f"dsv41_loop SM121 adapter has shared_experts LoRA weights, but {layer} has shared_experts=None."
            )
        return
    if getattr(shexp, "_dsv41_loop_sm121_shexp_hooks", False):
        return
    shexp._dsv41_loop_sm121_shexp_hooks = True
    shexp._dsv41_lora_active = False
    shexp._dsv41_lora = None
    shexp._dsv41_row_mask = None

    if zero:
        return

    from vllm.models.deepseek_v4_1.tilelang.linear import provide_mxfp8

    orig_fwd = shexp.forward

    def hooked_forward(x: torch.Tensor) -> torch.Tensor:
        if not shexp._dsv41_lora_active or shexp._dsv41_lora is None or x.shape[0] == 0:
            return orig_fwd(x)
        lora = shexp._dsv41_lora
        if lora.w1 is None and lora.w3 is None and lora.w2 is None:
            return orig_fwd(x)

        row_mask = shexp._dsv41_row_mask
        lr = getattr(lora, "lora_round", "trainer")
        gate_up, _ = shexp.gate_up_proj(x)
        if lora.fused_w13 is not None:
            gate_up = lora_addmm_masked(
                gate_up, x, lora.fused_w13[0], lora.fused_w13[1], row_mask, lora_round=lr
            )
        elif lora.w1 is not None or lora.w3 is not None:
            inter_local = gate_up.shape[-1] // 2
            gate_up = gate_up.clone()
            if lora.w1 is not None:
                gate_up[..., :inter_local] = lora_addmm_masked(
                    gate_up[..., :inter_local], x, lora.w1[0], lora.w1[1], row_mask, lora_round=lr
                )
            if lora.w3 is not None:
                gate_up[..., inter_local:] = lora_addmm_masked(
                    gate_up[..., inter_local:], x, lora.w3[0], lora.w3[1], row_mask, lora_round=lr
                )

        forward_mxfp8 = getattr(shexp.act_fn, "forward_mxfp8", None)
        if forward_mxfp8 is not None and getattr(shexp.down_proj, "tilelang_mxfp8_input", False):
            act_q = forward_mxfp8(gate_up)
            with provide_mxfp8(act_q):
                out, _ = shexp.down_proj(act_q.rows)
            act_bf16 = (
                _swiglu_clamp_bf16(gate_up, getattr(shexp.act_fn, "limit", None))
                if lora.w2 is not None
                else None
            )
        else:
            act_bf16 = shexp.act_fn(gate_up)
            out, _ = shexp.down_proj(act_bf16)

        if lora.w2 is not None:
            assert act_bf16 is not None
            if getattr(shexp.down_proj, "reduce_results", False):
                mm_dt = torch.float32 if lora.w2[0].dtype != out.dtype else out.dtype
                d_local = lora_mm_pair(act_bf16, lora.w2[0], lora.w2[1], mm_dt)
                if row_mask is not None:
                    rows = out.shape[0]
                    d_local = d_local * row_mask[:rows].to(device=out.device, dtype=d_local.dtype).view(
                        rows, *([1] * (d_local.ndim - 1))
                    )
                d = _tp_all_reduce(d_local)
                if d.dtype == out.dtype or lr == "sushi":
                    out = out + (d if d.dtype == out.dtype else d.to(out.dtype))
                else:
                    out = (out.to(torch.float32) + d).to(out.dtype)
            else:
                out = lora_addmm_masked(out, act_bf16, lora.w2[0], lora.w2[1], row_mask, lora_round=lr)
        return out.view(*gate_up.shape[:-1], out.shape[-1])

    shexp.forward = hooked_forward


def _set_sm121_layer_swa_pass(layer: nn.Module, pass_idx: int) -> None:
    attn = layer.attn
    if pass_idx == 0:
        attn.swa_cache_layer = attn._base_swa_cache_layer
    else:
        attn.swa_cache_layer = attn.pass_swa_caches[pass_idx - 1]


def _set_sm121_layer_lora_active(
    layer: nn.Module,
    active: bool,
    row_mask: torch.Tensor | None = None,
) -> None:
    if hasattr(layer.attn, "_dsv41_lora_active"):
        layer.attn._dsv41_lora_active = active
        layer.attn._dsv41_row_mask = row_mask if active else None
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is not None and hasattr(shexp, "_dsv41_lora_active"):
        shexp._dsv41_lora_active = active
        shexp._dsv41_row_mask = row_mask if active else None


class DualDepthCudaGraphDispatcher:
    """CUDA-graph-compatible multi-depth dispatcher for `FULL_DECODE_ONLY` graphs.

    Captures an additional lightweight `depth=1` (`FAST_T1`) graph set sharing the
    existing global CUDA graph pool (`cg_manager.pool`) — plus optional `depth=2` when
    `dynamic_depth=True` and `server_max_depth >= 3` — and selects which graph set to
    replay on each step using a single host integer (`step_max_depth`), with ZERO GPU
    synchronization and ZERO graph re-capture.
    """

    def __init__(
        self,
        *,
        server_max_depth: int,
        capture_depths: tuple[int, ...] = (1,),
    ) -> None:
        self.server_max_depth = int(server_max_depth)
        self.capture_depths = tuple(sorted({d for d in capture_depths if 1 <= d < self.server_max_depth}))
        self.graphs_by_depth: dict[int, dict[Any, Any]] = {}
        self.resources_by_depth: dict[int, dict[Any, Any]] = {}

    def capture_extra_depths(
        self,
        cg_manager: Any,
        capture_fn: Any,
        models: Sequence[Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Capture lightweight alternate-depth graph sets reusing `cg_manager.pool`.

        Preserves `cg_manager.graph_capture_resources` separately per depth so tensors
        captured by either primary or alternate graphs are never garbage-collected.
        """
        primary_graphs = cg_manager.graphs
        has_resources = hasattr(cg_manager, "graph_capture_resources")
        primary_resources = getattr(cg_manager, "graph_capture_resources", None)
        for d in self.capture_depths:
            alt_graphs: dict[Any, Any] = {}
            alt_resources: dict[Any, Any] = {}
            cg_manager.graphs = alt_graphs
            if has_resources:
                cg_manager.graph_capture_resources = alt_resources
            for m in models:
                m._dsv41_graph_depth_override = d
            try:
                capture_fn(cg_manager, *args, **kwargs)
            finally:
                for m in models:
                    m._dsv41_graph_depth_override = None
                    if hasattr(m, "_dsv41_step_plan"):
                        m._dsv41_step_plan = None
                    tr = getattr(m, "_dsv41_phase_tracker", None)
                    if tr is not None:
                        if tr.max_num_tokens > 0:
                            tr.prepare_dummy_step(tr.max_num_tokens, depth_override=self.server_max_depth)
                        tr.last_plan = None
                cg_manager.graphs = primary_graphs
                if has_resources:
                    cg_manager.graph_capture_resources = primary_resources
            self.graphs_by_depth[d] = alt_graphs
            if has_resources:
                self.resources_by_depth[d] = alt_resources

    def select_graph(self, cg_manager: Any, batch_desc: Any, step_max_depth: int | None) -> Any:
        """Select the fastest captured graph whose depth covers `step_max_depth`."""
        if step_max_depth is not None and step_max_depth < self.server_max_depth:
            alt = self.graphs_by_depth.get(int(step_max_depth))
            if alt is not None and batch_desc in alt:
                return alt[batch_desc]
        return cg_manager.graphs[batch_desc]


def register_sm121(cfg: Any, bundle: Any) -> None:
    """Install `dsv41_loop` hooks onto `vllm.models.deepseek_v4_1` (SM121 TileLang)."""
    from itertools import islice
    from vllm.distributed import get_pp_group
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.models.deepseek_v4_1 import kernels, l2_prefetch, sp_prefill
    from vllm.models.deepseek_v4_1 import attention as attn_mod
    from vllm.models.deepseek_v4_1.ced import gather_rows, scatter_rows
    from vllm.models.deepseek_v4_1.nvidia import model as sm121_mod
    from vllm.models.deepseek_v4_1.tilelang import prepare
    from vllm.models.deepseek_v4_1.tilelang.linear import _warm_casts
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id

    from .plugin import ShardedLayerLoRA, _tp_gather_int, _tp_info

    # Disable sequence-parallel prefill so full tokens reach WorkspaceEntry / LoopCD.
    sp_prefill.resolve_min_rows = lambda *_a, **_kw: 0
    sp_prefill.plan_rows = lambda *_a, **_kw: None

    orig_model_init = sm121_mod.DeepseekV4Model.__init__
    orig_declare_kernels = sm121_mod.DeepseekV4Model.declare_kernels
    orig_load_weights = sm121_mod.DeepseekV4Model.load_weights
    orig_process_weights = sm121_mod.DeepseekV41LLMForCausalLM.process_weights_after_loading

    def patched_model_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        comp_cfg = getattr(vllm_config, "compilation_config", None)
        comp_mode = getattr(comp_cfg, "mode", None) if comp_cfg is not None else 0
        comp_mode_val = 0 if comp_mode in (None, 0, "0", "NONE") else int(comp_mode)
        cg_mode = (
            str(getattr(comp_cfg, "cudagraph_mode", "NONE")).split(".")[-1].upper()
            if comp_cfg is not None
            else "NONE"
        )
        if not vllm_config.model_config.enforce_eager:
            if comp_mode_val != 0 or cg_mode not in ("NONE", "0", "FULL_DECODE_ONLY", "FULL", "FULL_AND_PIECEWISE"):
                raise RuntimeError(
                    f"dsv41_loop SM121 incompatible compilation config: mode={comp_mode!r}, cudagraph_mode={cg_mode!r}"
                )

        orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
        self.prefill_sp_min_rows = 0
        self.prefill_sp_unreduced = False

        if self.start_layer > bundle.core_start or self.end_layer < bundle.core_end:
            raise NotImplementedError(
                f"dsv41_loop does not support pipeline parallelism splitting loop core "
                f"[{bundle.core_start}, {bundle.core_end}) across [{self.start_layer}, {self.end_layer})."
            )

        model_cfg = getattr(self, "config", getattr(vllm_config.model_config, "hf_config", None))
        if model_cfg is not None:
            m_hidden = getattr(model_cfg, "hidden_size", None)
            if m_hidden is not None and int(m_hidden) != bundle.hidden_size:
                raise ValueError(
                    f"dsv41_loop SM121 bundle hidden_size={bundle.hidden_size} != model hidden_size={m_hidden}"
                )
            m_hc = getattr(model_cfg, "hc_mult", None)
            if m_hc is not None and int(m_hc) != bundle.hc_mult:
                raise ValueError(
                    f"dsv41_loop SM121 bundle hc_mult={bundle.hc_mult} != model hc_mult={m_hc}"
                )
        total_layers = int(getattr(model_cfg, "num_hidden_layers", self.end_layer))

        ced_start = getattr(self, "ced_decoder_start", None)
        if ced_start is not None and int(ced_start) >= bundle.core_start:
            raise NotImplementedError(
                f"dsv41_loop SM121 requires ced_decoder_start ({ced_start}) < core_start ({bundle.core_start})."
            )

        bad_core = [lid for lid in bundle.core_lora if not (bundle.core_start <= lid < bundle.core_end)]
        if bad_core:
            raise ValueError(
                f"dsv41_loop SM121 core_lora has layer IDs {bad_core} outside [{bundle.core_start}, {bundle.core_end})"
            )
        bad_coda = [lid for lid in bundle.coda_lora if not (bundle.core_end <= lid < total_layers)]
        if bad_coda:
            raise ValueError(
                f"dsv41_loop SM121 coda_lora has layer IDs {bad_coda} outside [{bundle.core_end}, {total_layers})"
            )

        aux_conflict = set(getattr(self, "aux_hidden_state_layers", ())) & set(
            range(bundle.core_start, bundle.core_end + 1)
        )
        if aux_conflict:
            raise NotImplementedError(
                f"dsv41_loop does not support aux_hidden_state_layers inside/at boundary of core: {sorted(aux_conflict)}"
            )

        cand_src = getattr(self.layers[bundle.core_start].attn, "candidate_source_layer", -1)
        if cand_src >= bundle.core_start:
            raise NotImplementedError(
                f"dsv41_loop requires candidate_source_layer ({cand_src}) < core_start ({bundle.core_start})."
            )

        for lid in range(bundle.core_start, bundle.core_end):
            layer = self.layers[lid]
            attn = layer.attn
            attn._base_swa_cache_layer = attn.swa_cache_layer
            attn.pass_swa_caches = nn.ModuleList(
                [
                    attn_mod._Cache(
                        vllm_config,
                        f"{attn.prefix}.swa_cache.pass{p}",
                        kind="swa",
                        window=attn.window_size,
                        draft=False,
                    )
                    for p in range(1, cfg.depth)
                ]
            )
            raw_core = None if cfg.disable_lora else bundle.core_lora.get(lid)
            _install_sm121_attn_hooks(attn, zero=cfg.zero)
            _install_sm121_shared_expert_hooks(
                layer,
                expect_shared_lora=bool(raw_core and raw_core.has_shared_expert_lora()),
                zero=cfg.zero,
            )

        if not cfg.disable_lora:
            for lid in range(max(bundle.core_end, self.start_layer), self.end_layer):
                if lid in bundle.coda_lora:
                    layer = self.layers[lid]
                    raw_coda = bundle.coda_lora[lid]
                    _install_sm121_attn_hooks(layer.attn, zero=cfg.zero)
                    _install_sm121_shared_expert_hooks(
                        layer,
                        expect_shared_lora=raw_coda.has_shared_expert_lora(),
                        zero=cfg.zero,
                    )

        self._dsv41_loop_cfg = cfg
        self._dsv41_loop_bundle = bundle
        self._dsv41_loop_entries: dict[int, WorkspaceEntryWeights] = {}
        self._dsv41_halt_head: HaltHeadWeights | None = None
        self._dsv41_phase_tracker: PhaseGateTracker | None = None
        self._dsv41_step_plan: StepLoopPlan | None = None
        self._dsv41_graph_depth_override: int | None = None
        self._dsv41_loop_weights_bound = False

    def _needs_wo_a_recast() -> bool:
        # Upgrade B: only warm MXFP8 per-token recast kernels if any adapted layer actually uses `wo_a` LoRA.
        return (
            not cfg.zero
            and not cfg.disable_lora
            and not cfg.skip_wo_a
            and bundle.has_any_wo_a_lora()
        )

    def patched_declare_kernels(self: Any) -> None:
        orig_declare_kernels(self)
        if _needs_wo_a_recast():
            sample_attn = self.layers[bundle.core_start].attn
            wo_b_in = sample_attn.n_local_groups * sample_attn.o_lora_rank
            if wo_b_in > 0:
                prepare.declare(lambda: [], warm=lambda: _warm_casts(wo_b_in))

    def _bind_loop_weights(self: Any) -> None:
        if self._dsv41_loop_weights_bound:
            return
        tp_rank, tp_size = _tp_info()
        sample_layer = self.layers[bundle.core_start]
        device = sample_layer.attn_norm.weight.device

        self._dsv41_loop_entries = {
            q: (ew.anchor_only(delta_rms_match=bundle.delta_rms_match) if cfg.anchor_only else ew).to(device)
            for q, ew in bundle.entries.items()
        }
        halt_enabled = (
            not cfg.zero
            and bundle.halt_head is not None
            and (cfg.halt_threshold > 0.0 or cfg.dynamic_depth)
        )
        self._dsv41_halt_head = bundle.halt_head.to(device) if halt_enabled and bundle.halt_head is not None else None

        norm_dt = sample_layer.attn_norm.weight.dtype
        lora_dtype = torch.float32 if (cfg.fp32_lora or norm_dt == torch.float16) else torch.bfloat16

        sample_attn = sample_layer.attn
        sample_shexp = getattr(sample_layer.ffn, "shared_experts", None)
        wq_b_parts = _tp_gather_int(sample_attn.n_local_heads * sample_attn.head_dim, tp_size)
        wo_a_parts = _tp_gather_int(sample_attn.n_local_groups, tp_size)
        wo_b_parts = _tp_gather_int(sample_attn.n_local_groups * sample_attn.o_lora_rank, tp_size)
        shexp_parts = (
            _tp_gather_int(sample_shexp.gate_up_proj.output_size_per_partition // 2, tp_size)
            if sample_shexp is not None
            else None
        )

        def bind_layer(lid: int, raw: LayerLoRA) -> None:
            layer = self.layers[lid]
            attn = layer.attn
            wq_b_local_out = attn.n_local_heads * attn.head_dim
            wo_a_local_groups = attn.n_local_groups
            wo_b_local_in = attn.n_local_groups * attn.o_lora_rank
            shexp = getattr(layer.ffn, "shared_experts", None)
            shexp_local_inter = (
                shexp.gate_up_proj.output_size_per_partition // 2
                if shexp is not None
                else None
            )
            sharded = ShardedLayerLoRA(
                raw,
                scale=bundle.lora_scale,
                tp_rank=tp_rank,
                tp_size=tp_size,
                wq_b_local_out=wq_b_local_out,
                wo_a_local_groups=wo_a_local_groups,
                wo_b_local_in=wo_b_local_in,
                shexp_local_inter=shexp_local_inter,
                device=device,
                lora_dtype=lora_dtype,
                q_lora_rank=int(attn.q_lora_rank),
                skip_wo_a=cfg.skip_wo_a,
                lora_round=bundle.lora_round,
                wq_b_part_sizes=wq_b_parts,
                wo_a_part_groups=wo_a_parts,
                wo_b_part_sizes=wo_b_parts,
                shexp_part_sizes=shexp_parts,
            )
            attn._dsv41_lora = sharded
            if shexp is not None:
                shexp._dsv41_lora = sharded

        if not cfg.disable_lora and not cfg.zero:
            for lid, raw in bundle.core_lora.items():
                if self.start_layer <= lid < self.end_layer:
                    bind_layer(lid, raw)
            for lid, raw in bundle.coda_lora.items():
                if self.start_layer <= lid < self.end_layer:
                    bind_layer(lid, raw)

        self._dsv41_loop_weights_bound = True
        msg = (
            f"dsv41_loop SM121: bound weights on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={cfg.depth} zero={cfg.zero} cd_omega={cfg.cd_omega:.3f} cd_ref={cfg.cd_ref} "
            f"phase_gate={cfg.phase_gate} dynamic_depth={cfg.dynamic_depth} "
            f"skip_wo_a={cfg.skip_wo_a} wo_b_fold={cfg.wo_b_fold} halt_head={self._dsv41_halt_head is not None} "
            f"horizon_cond={bundle.horizon_cond} wo_a_recast={_needs_wo_a_recast()} "
            f"entries={len(self._dsv41_loop_entries)} core={len(bundle.core_lora)} coda={len(bundle.coda_lora)})"
        )
        logger.info("%s", msg)
        print(f"[{msg}]", flush=True)

    def patched_load_weights(self: Any, weights: Any) -> set[str]:
        loaded = orig_load_weights(self, weights)
        _bind_loop_weights(self)
        return loaded

    def patched_process_weights(self: Any) -> None:
        orig_process_weights(self)
        _bind_loop_weights(self.model)
        if not cfg.zero and not cfg.disable_lora:
            adapted = set(bundle.core_lora) | set(bundle.coda_lora)
            for lid in adapted:
                if self.model.start_layer <= lid < self.model.end_layer:
                    attn = self.model.layers[lid].attn
                    wo_proj = getattr(attn, "_wo_projection_weights", None)
                    if wo_proj is not None and not isinstance(wo_proj, _LoopedWOProjection):
                        attn._wo_projection_weights = _LoopedWOProjection(
                            wo_proj, attn, zero=cfg.zero, wo_b_fold=cfg.wo_b_fold
                        )
                    elif isinstance(wo_proj, _LoopedWOProjection):
                        wo_proj.precompute_folded_wo_b()

    def _run_layer_range(
        model: Any,
        indices: range,
        *,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        pre_mix: torch.Tensor | None,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        engram_hashes: torch.Tensor | None,
        engram_mask: torch.Tensor | None,
        ced_indices: torch.Tensor | None,
        full_num_tokens: int,
        decoder_compacted: bool,
        steer_rows: torch.Tensor | None,
        encoder_only: bool,
        aux_hidden_states: list[torch.Tensor],
        pending_aux_out: torch.Tensor | None,
        final_aux_recon: torch.Tensor | None,
    ) -> dict[str, Any]:
        for idx in indices:
            layer = model.layers[idx]
            boundary_indices = ced_indices if idx == model.ced_decoder_start else None
            boundary_encoder_only = boundary_indices is not None and encoder_only
            ced_positions = (
                gather_rows(positions, boundary_indices)
                if boundary_indices is not None and not boundary_encoder_only
                else None
            )
            ced_input_ids = (
                gather_rows(input_ids, boundary_indices)
                if boundary_indices is not None and not boundary_encoder_only and input_ids is not None
                else None
            )
            if boundary_indices is not None and steer_rows is not None:
                steer_rows = gather_rows(model.glp.step_rows(full_num_tokens), boundary_indices)

            carry = [residual, res_mix, post_mix, pre_mix, hidden_states]
            hidden_states = pre_mix = post_mix = res_mix = residual = None
            hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                carry,
                positions,
                input_ids,
                None,
                None,
                None,
                None,
                engram_hashes,
                engram_mask,
                ced_indices=boundary_indices,
                sp_rows=None,
                ced_positions=ced_positions,
                ced_input_ids=ced_input_ids,
                aux_out=pending_aux_out,
                glp=model.glp,
                layer_idx=idx,
                steer_rows=steer_rows,
                encoder_only=boundary_encoder_only,
            )

            if getattr(layer, "engram", None) is not None:
                if model._pending_engram_stage is not None:
                    stage_fn = model._pending_engram_stage
                    model._pending_engram_stage = None
                    stage_fn()
                elif (
                    getattr(layer.engram, "layer_hash_index", 0) == 1
                    and model._pending_engram_prefetch is not None
                ):
                    prefetch_fn = model._pending_engram_prefetch
                    model._pending_engram_prefetch = None
                    prefetch_fn()

            if pending_aux_out is not None:
                aux_hidden_state = pending_aux_out
                pending_aux_out = None
                if decoder_compacted:
                    aux_hidden_state = scatter_rows(aux_hidden_state, ced_indices, full_num_tokens)
                aux_hidden_states.append(aux_hidden_state)

            if boundary_encoder_only:
                l2_prefetch.join()
                if model._sink_columns is not None:
                    from vllm.models.deepseek_v4_1.tilelang import columns as columns_mod
                    columns_mod.zero_(model._sink_columns[:full_num_tokens])
                zeros = getattr(model, "_encoder_only_zeros", None)
                if zeros is None or zeros.shape[0] < full_num_tokens or zeros.device != positions.device:
                    cap = max(full_num_tokens, getattr(model, "_max_num_batched_tokens", full_num_tokens))
                    zeros = torch.zeros(
                        (cap, model.config.hidden_size),
                        dtype=layer.attn_norm.weight.dtype,
                        device=positions.device,
                    )
                    model._encoder_only_zeros = zeros
                out_hidden = zeros[:full_num_tokens]
                model._pending_engram_stage = None
                model._pending_engram_prefetch = None
                return {
                    "early_return": (
                        (out_hidden, [out_hidden for _ in model.aux_hidden_state_layers])
                        if len(model.aux_hidden_state_layers) > 0
                        else out_hidden
                    )
                }

            if boundary_indices is not None:
                assert ced_positions is not None
                positions = ced_positions
                input_ids = ced_input_ids
                decoder_compacted = True

            if model.glp is not None:
                if residual is not None and residual.is_cuda:
                    kernels.wait_sinkhorn(residual.device)
                model.glp.steer(idx, hidden_states, residual, post_mix, res_mix, steer_rows)

            if idx + 1 in model.aux_hidden_state_layers:
                aux_out = (
                    model._graph_out(
                        getattr(model, "_aux_slot_base_cached", 0) + len(aux_hidden_states),
                        full_num_tokens,
                    )
                    if not decoder_compacted
                    else None
                )
                next_layer = model.layers[idx + 1] if idx + 1 < model.end_layer else None
                can_fuse_into_next_pre = (
                    next_layer is not None
                    and getattr(next_layer.mhc, "supports_fused_aux", False)
                    and (getattr(next_layer, "engram", None) is None or engram_hashes is None)
                    and (ced_indices is None or idx + 1 != model.ced_decoder_start)
                )
                if can_fuse_into_next_pre:
                    if aux_out is None:
                        aux_out = torch.empty(
                            (residual.shape[0], model.config.hidden_size),
                            dtype=residual.dtype,
                            device=residual.device,
                        )
                    pending_aux_out = aux_out
                else:
                    if idx + 1 != model.end_layer and callable(getattr(layer.mhc, "post_collapse", None)):
                        aux_hidden_state = layer.mhc.post_collapse(
                            hidden_states, residual, post_mix, res_mix, out=aux_out
                        )
                    else:
                        aux_recon = layer.mhc.post(hidden_states, residual, post_mix, res_mix)
                        aux_hidden_state = (
                            layer.mhc.collapse(aux_recon)
                            if aux_out is None
                            else layer.mhc.collapse(aux_recon, out=aux_out)
                        )
                        if idx + 1 == model.end_layer:
                            final_aux_recon = aux_recon
                        del aux_recon
                    if decoder_compacted:
                        aux_hidden_state = scatter_rows(aux_hidden_state, ced_indices, full_num_tokens)
                    aux_hidden_states.append(aux_hidden_state)

        return {
            "early_return": None,
            "hidden_states": hidden_states,
            "residual": residual,
            "post_mix": post_mix,
            "res_mix": res_mix,
            "pre_mix": pre_mix,
            "positions": positions,
            "input_ids": input_ids,
            "decoder_compacted": decoder_compacted,
            "steer_rows": steer_rows,
            "pending_aux_out": pending_aux_out,
            "final_aux_recon": final_aux_recon,
        }

    def patched_model_forward(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        ced_indices: torch.Tensor | None = None,
    ) -> Any:
        if not self._dsv41_loop_weights_bound:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("dsv41_loop SM121: loop weights not bound before CUDA Graph capture")
            _bind_loop_weights(self)

        if get_pp_group().is_first_rank:
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if self.disk_engram and input_ids is not None:
            engram_hashes = self.prepared_engram_hashes[: input_ids.shape[0]]
            engram_mask = input_ids
        elif self.engram_hash is not None and input_ids is not None:
            attn_metadata = (
                get_forward_context().attn_metadata
                if is_forward_context_available()
                else None
            )
            if isinstance(attn_metadata, list):
                attn_metadata = attn_metadata[dbo_current_ubatch_id()]
            if isinstance(attn_metadata, dict):
                swa_metadata = attn_metadata[self.engram_swa_prefix]
                query_start_loc = swa_metadata.query_start_loc
                if lookback_token_ids is None:
                    raise ValueError("V4.1 Engram requires accepted-only lookback_token_ids")
            else:
                query_start_loc = torch.zeros(2, dtype=torch.int32, device=input_ids.device)
                query_start_loc[1] = input_ids.shape[0]
                lookback_token_ids = input_ids.new_full((1, 3), -1)
            engram_mask = input_ids
            engram_hashes = self.prepared_engram_hashes[: input_ids.shape[0]]
            self.engram_hash.run_native(input_ids, query_start_loc, lookback_token_ids, engram_hashes)
            for layer in islice(self.layers, self.start_layer, self.end_layer):
                engram = getattr(layer, "engram", None)
                if engram is not None:
                    engram.prepare_embeddings(engram_hashes[:, engram.layer_hash_index])

        full_num_tokens = positions.shape[0]
        steer_rows: torch.Tensor | None = self.glp.step_rows(full_num_tokens) if self.glp is not None else None

        residual = post_mix = res_mix = pre_mix = None
        if not get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            pre_mix = intermediate_tensors["pre_mix"]
        decoder_compacted = False
        if (
            ced_indices is not None
            and self.ced_decoder_start is not None
            and self.start_layer > self.ced_decoder_start
        ):
            hidden_states = gather_rows(hidden_states, ced_indices)
            pre_mix = gather_rows(pre_mix, ced_indices)
            positions = gather_rows(positions, ced_indices)
            if input_ids is not None:
                input_ids = gather_rows(input_ids, ced_indices)
            if steer_rows is not None:
                steer_rows = gather_rows(self.glp.step_rows(full_num_tokens), ced_indices)
            decoder_compacted = True

        aux_hidden_states: list[torch.Tensor] = []
        final_aux_recon: torch.Tensor | None = None
        pending_aux_out: torch.Tensor | None = None
        if l2_prefetch.ENABLED and not self._l2pf_ready:
            self._build_l2_prefetch()
        encoder_only = (
            getattr(self, "_ced_encoder_only", False)
            and get_pp_group().is_last_rank
            and not torch.cuda.is_current_stream_capturing()
        )
        first_layer = self.layers[self.start_layer] if self.start_layer < self.end_layer else None
        use_async_sinkhorn = bool(
            first_layer is not None and getattr(getattr(first_layer, "mhc", None), "supports_async_sinkhorn", False)
        )

        effective_control = (bundle.control or cfg.control_t1) and not cfg.disable_lora
        last_layer = self.layers[self.end_layer - 1] if self.start_layer < self.end_layer else None

        with kernels.async_sinkhorn(use_async_sinkhorn):
            # 1. Stem: layers [start_layer, core_start)
            if self.start_layer < bundle.core_start:
                st = _run_layer_range(
                    self,
                    range(self.start_layer, bundle.core_start),
                    hidden_states=hidden_states,
                    residual=residual,
                    post_mix=post_mix,
                    res_mix=res_mix,
                    pre_mix=pre_mix,
                    positions=positions,
                    input_ids=input_ids,
                    engram_hashes=engram_hashes,
                    engram_mask=engram_mask,
                    ced_indices=ced_indices,
                    full_num_tokens=full_num_tokens,
                    decoder_compacted=decoder_compacted,
                    steer_rows=steer_rows,
                    encoder_only=encoder_only,
                    aux_hidden_states=aux_hidden_states,
                    pending_aux_out=pending_aux_out,
                    final_aux_recon=final_aux_recon,
                )
                if st["early_return"] is not None:
                    return st["early_return"]
                hidden_states = st["hidden_states"]
                residual = st["residual"]
                post_mix = st["post_mix"]
                res_mix = st["res_mix"]
                pre_mix = st["pre_mix"]
                positions = st["positions"]
                input_ids = st["input_ids"]
                decoder_compacted = st["decoder_compacted"]
                steer_rows = st["steer_rows"]
                pending_aux_out = st["pending_aux_out"]
                final_aux_recon = st["final_aux_recon"]

                stem_exit = self.layers[bundle.core_start - 1]
                if residual is not None:
                    if residual.is_cuda:
                        kernels.wait_sinkhorn(residual.device)
                    anchor_h = stem_exit.mhc.post(hidden_states, residual, post_mix, res_mix)
                else:
                    anchor_h = hidden_states
                anchor_pre = pre_mix
            else:
                anchor_h = hidden_states
                anchor_pre = pre_mix

            # 2. Recurrent Core: layers [core_start, core_end) x active_depth passes
            tracker: PhaseGateTracker | None = getattr(self, "_dsv41_phase_tracker", None)
            step_plan: StepLoopPlan | None = getattr(self, "_dsv41_step_plan", None) or (
                tracker.last_plan if tracker is not None else None
            )
            graph_depth_override: int | None = getattr(self, "_dsv41_graph_depth_override", None)
            halt_head: HaltHeadWeights | None = getattr(self, "_dsv41_halt_head", None)

            if effective_control:
                active_depth = 1
            elif graph_depth_override is not None:
                active_depth = graph_depth_override
            elif step_plan is not None:
                active_depth = step_plan.step_max_depth
            else:
                active_depth = cfg.depth

            saved_topk: torch.Tensor | None = None
            core_start_attn = self.layers[bundle.core_start].attn
            topk_buf = getattr(self, "topk_indices_buffer", None)
            if (
                active_depth > 1
                and topk_buf is not None
                and not getattr(core_start_attn, "is_index_source", True)
            ):
                saved_topk = topk_buf[: positions.shape[0]].clone()

            is_capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            step_halt_head = halt_head
            if step_halt_head is not None:
                if tracker is not None:
                    can_halt_under_graph = tracker.allow_dynamic_override or (
                        tracker.default_halt_threshold is not None and float(tracker.default_halt_threshold) > 0.0
                    )
                    if is_capturing:
                        if not can_halt_under_graph:
                            step_halt_head = None
                    elif step_plan is not None and not step_plan.any_halt_active:
                        step_halt_head = None
                elif cfg.halt_threshold <= 0.0:
                    step_halt_head = None
            use_per_token_ctrl = (
                active_depth > 1
                and not cfg.zero
                and not effective_control
                and (
                    (tracker is not None and not (step_plan is not None and step_plan.all_t1_bypass))
                    or step_halt_head is not None
                )
            )
            n_core_tok = anchor_h.shape[0]
            if use_per_token_ctrl:
                if tracker is not None:
                    if decoder_compacted and ced_indices is not None:
                        row_target_depth = gather_rows(tracker.row_target_depth[:full_num_tokens], ced_indices)
                        row_cd_omega = gather_rows(tracker.row_cd_omega[:full_num_tokens], ced_indices)
                        row_cd_use_first = gather_rows(tracker.row_cd_use_first[:full_num_tokens], ced_indices)
                        row_halt_thr = gather_rows(tracker.row_halt_threshold[:full_num_tokens], ced_indices)
                    else:
                        row_target_depth = tracker.row_target_depth
                        row_cd_omega = tracker.row_cd_omega
                        row_cd_use_first = tracker.row_cd_use_first
                        row_halt_thr = tracker.row_halt_threshold
                else:
                    row_target_depth = torch.full(
                        (n_core_tok,), active_depth, dtype=torch.int32, device=anchor_h.device
                    )
                    row_cd_omega = torch.full(
                        (n_core_tok,), cfg.cd_omega, dtype=torch.float32, device=anchor_h.device
                    )
                    row_cd_use_first = torch.full(
                        (n_core_tok,), cfg.cd_ref == "first", dtype=torch.bool, device=anchor_h.device
                    )
                    row_halt_thr = torch.full(
                        (n_core_tok,),
                        cfg.halt_threshold
                        if (step_halt_head is not None and cfg.halt_threshold > 0.0)
                        else HALT_DISABLED_THRESHOLD,
                        dtype=torch.float32,
                        device=anchor_h.device,
                    )
            else:
                row_target_depth = row_cd_omega = row_cd_use_first = row_halt_thr = None

            s_first: torch.Tensor | None = None
            s_prev: torch.Tensor | None = None
            s_curr: torch.Tensor | None = None
            s_pre_curr: torch.Tensor | None = None
            exit_state = None
            coda_row_mask: torch.Tensor | None = None
            core_exit = self.layers[bundle.core_end - 1]
            try:
                for p in range(active_depth):
                    if p > 0 and saved_topk is not None and topk_buf is not None:
                        topk_buf[: positions.shape[0]].copy_(saved_topk)

                    if p == 0:
                        pass_in = anchor_h.clone() if active_depth > 1 else anchor_h
                    else:
                        if use_per_token_ctrl and bundle.horizon_cond and row_target_depth is not None:
                            ew, gs_eff, gm_eff, is_zero = resolve_entry_gates_per_token(
                                self._dsv41_loop_entries, p, row_target_depth, bundle.passes, n_core_tok
                            )
                        else:
                            ew, gs_eff, gm_eff, is_zero = resolve_entry_gates(
                                self._dsv41_loop_entries, p, active_depth, bundle.passes
                            )
                        if is_zero:
                            pass_in = anchor_h.clone() if p + 1 < active_depth else anchor_h
                        else:
                            assert s_curr is not None
                            pass_in = entry_apply(
                                anchor_h,
                                s_curr,
                                gs_eff,
                                gm_eff,
                                ew.a,
                                ew.b,
                                zero_short_circuit=False,
                                delta_rms_match=bundle.delta_rms_match,
                            )

                    lora_on = (not cfg.disable_lora) and (not cfg.zero) and ((p >= 1) or effective_control)
                    for lid in range(bundle.core_start, bundle.core_end):
                        _set_sm121_layer_swa_pass(self.layers[lid], p)
                        _set_sm121_layer_lora_active(self.layers[lid], lora_on and (lid in bundle.core_lora))

                    st = _run_layer_range(
                        self,
                        range(bundle.core_start, bundle.core_end),
                        hidden_states=pass_in,
                        residual=None,
                        post_mix=None,
                        res_mix=None,
                        pre_mix=anchor_pre,
                        positions=positions,
                        input_ids=input_ids,
                        engram_hashes=engram_hashes,
                        engram_mask=engram_mask,
                        ced_indices=ced_indices,
                        full_num_tokens=full_num_tokens,
                        decoder_compacted=decoder_compacted,
                        steer_rows=steer_rows,
                        encoder_only=False,
                        aux_hidden_states=aux_hidden_states,
                        pending_aux_out=pending_aux_out,
                        final_aux_recon=final_aux_recon,
                    )
                    p_x = st["hidden_states"]
                    p_res = st["residual"]
                    p_post = st["post_mix"]
                    p_rmix = st["res_mix"]
                    if p_res.is_cuda:
                        kernels.wait_sinkhorn(p_res.device)
                    s_next = core_exit.mhc.post(p_x, p_res, p_post, p_rmix)
                    if p == 0:
                        s_first = s_next
                    s_prev = s_curr
                    s_curr = s_next
                    s_pre_curr = st["pre_mix"]
                    pending_aux_out = st["pending_aux_out"]
                    final_aux_recon = st["final_aux_recon"]

                    early_break = False
                    if use_per_token_ctrl:
                        assert row_target_depth is not None and s_pre_curr is not None
                        exit_state = update_core_exit_state(
                            exit_state,
                            pass_idx=p,
                            s_next=s_next,
                            s_pre_next=s_pre_curr,
                            row_target_depth=row_target_depth,
                            halt_head=step_halt_head,
                            row_halt_threshold=row_halt_thr,
                        )
                        if (
                            step_halt_head is not None
                            and cfg.halt_early_exit
                            and not is_capturing
                            and (p + 1) < active_depth
                            and bool(exit_state.halted.all().item())
                        ):
                            early_break = True

                    # Post-pass paged SWA KV mirror: guarantees ZERO unwritten SWA slots across BOTH
                    # FAST_T1 / depth<cfg.depth (covering fused `attention_front` & `insert_context_kv`)
                    # AND eager `halt_early_exit` breaks at p=0 or p=1!
                    max_swa_depth = 1 if effective_control else cfg.depth
                    if cfg.phase_gate_swa_mirror and (p + 1) < max_swa_depth and (early_break or p == active_depth - 1):
                        skipped_passes = tuple(range(p + 1, max_swa_depth))
                        for lid in range(bundle.core_start, bundle.core_end):
                            mirror_swa_pass_kv(self.layers[lid], p, skipped_passes, n_core_tok)

                    if early_break:
                        break
            finally:
                for lid in range(bundle.core_start, bundle.core_end):
                    _set_sm121_layer_swa_pass(self.layers[lid], 0)
                    _set_sm121_layer_lora_active(self.layers[lid], False)

            assert s_curr is not None and s_pre_curr is not None

            # 3. Optional LoopCD-Hidden + Per-Token Exit Selection + Coda [core_end, end_layer)
            if use_per_token_ctrl and exit_state is not None:
                assert row_cd_omega is not None and row_cd_use_first is not None
                coda_in, coda_pre, coda_row_mask = finalize_core_exit(
                    exit_state,
                    row_cd_omega=row_cd_omega,
                    row_cd_use_first=row_cd_use_first,
                )
                if tracker is not None and not decoder_compacted:
                    tracker.row_coda_lora_mask[:n_core_tok].copy_(coda_row_mask)
                    coda_row_mask = tracker.row_coda_lora_mask
            else:
                coda_in = s_curr
                coda_pre = s_pre_curr
                if active_depth >= 2 and cfg.cd_omega != 0.0 and not effective_control:
                    ref = s_prev if cfg.cd_ref == "prev" else s_first
                    assert ref is not None
                    coda_in = loop_cd(s_curr, ref, cfg.cd_omega)

            coda_lora_on = (not cfg.disable_lora) and (not cfg.zero) and (active_depth > 1 or effective_control)
            try:
                for lid in range(bundle.core_end, self.end_layer):
                    _set_sm121_layer_lora_active(
                        self.layers[lid],
                        coda_lora_on and (lid in bundle.coda_lora),
                        row_mask=coda_row_mask if not effective_control else None,
                    )
                st = _run_layer_range(
                    self,
                    range(bundle.core_end, self.end_layer),
                    hidden_states=coda_in,
                    residual=None,
                    post_mix=None,
                    res_mix=None,
                    pre_mix=coda_pre,
                    positions=positions,
                    input_ids=input_ids,
                    engram_hashes=engram_hashes,
                    engram_mask=engram_mask,
                    ced_indices=ced_indices,
                    full_num_tokens=full_num_tokens,
                    decoder_compacted=decoder_compacted,
                    steer_rows=steer_rows,
                    encoder_only=False,
                    aux_hidden_states=aux_hidden_states,
                    pending_aux_out=pending_aux_out,
                    final_aux_recon=final_aux_recon,
                )
                hidden_states = st["hidden_states"]
                residual = st["residual"]
                post_mix = st["post_mix"]
                res_mix = st["res_mix"]
                pre_mix = st["pre_mix"]
                pending_aux_out = st["pending_aux_out"]
                final_aux_recon = st["final_aux_recon"]
            finally:
                for lid in range(bundle.core_end, self.end_layer):
                    _set_sm121_layer_lora_active(self.layers[lid], False)

        # Final collapse & norm (identical to vllm/models/deepseek_v4_1/nvidia/model.py:1280-1394)
        self._pending_engram_stage = None
        self._pending_engram_prefetch = None
        l2_prefetch.join()
        last_rank = get_pp_group().is_last_rank
        rows_here = not decoder_compacted
        columns: torch.Tensor | None = None
        if last_rank and self._sink_columns is not None:
            local_tokens = residual.shape[0] if residual is not None else hidden_states.shape[0]
            columns = (
                self._sink_columns[:full_num_tokens]
                if rows_here
                else torch.empty(
                    (local_tokens, self.hc_mult),
                    dtype=torch.float32,
                    device=residual.device if residual is not None else hidden_states.device,
                )
            )
        fused_final_collapse_norm = (
            last_layer is not None
            and last_rank
            and self.end_layer not in self.aux_hidden_state_layers
            and callable(getattr(last_layer.mhc, "post_collapse_norm", None))
        )
        fused_final_collapse = (
            not fused_final_collapse_norm
            and last_layer is not None
            and last_rank
            and self.end_layer not in self.aux_hidden_state_layers
            and self._sink_columns is None
            and callable(getattr(last_layer.mhc, "post_collapse", None))
        )
        out = self._graph_out(None, full_num_tokens) if last_rank and rows_here else None
        if fused_final_collapse_norm:
            hidden_states = last_layer.mhc.post_collapse_norm(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self.norm.weight,
                self.rms_norm_eps,
                columns=columns,
                column=self._sink_column,
                out=out,
            )
            del final_aux_recon, residual, post_mix, res_mix, pre_mix
        elif fused_final_collapse:
            hidden_states = last_layer.mhc.post_collapse(
                hidden_states, residual, post_mix, res_mix, pre_mix
            )
            del final_aux_recon, residual, post_mix, res_mix, pre_mix
        elif last_layer is not None:
            if self.end_layer in self.aux_hidden_state_layers:
                hidden_states = final_aux_recon
            else:
                hidden_states = last_layer.mhc.post(hidden_states, residual, post_mix, res_mix)
            del final_aux_recon, residual, post_mix, res_mix

        if not last_rank:
            if decoder_compacted:
                hidden_states = scatter_rows(hidden_states, ced_indices, full_num_tokens)
                pre_mix = scatter_rows(pre_mix, ced_indices, full_num_tokens)
            tensors = {"hidden_states": hidden_states, "pre_mix": pre_mix}
            tensors.update(self.pack_local_aux_hidden_states(aux_hidden_states))
            return IntermediateTensors(tensors)

        if not fused_final_collapse_norm and not fused_final_collapse:
            hidden_states = (
                last_layer.mhc.collapse(hidden_states, pre_mix)
                if columns is None
                else last_layer.mhc.collapse(hidden_states, pre_mix, columns=columns, column=self._sink_column)
            )
        if columns is not None and not rows_here:
            if decoder_compacted:
                columns = scatter_rows(columns, ced_indices, full_num_tokens)
            self._sink_columns[:full_num_tokens].copy_(columns)
        if not fused_final_collapse_norm:
            hidden_states = self.norm(hidden_states) if out is None else self.norm(hidden_states, out)
        if decoder_compacted:
            hidden_states = scatter_rows(hidden_states, ced_indices, full_num_tokens)
        if not get_pp_group().is_first_rank:
            remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
            if remote_aux:
                aux_hidden_states = remote_aux + aux_hidden_states
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    sm121_mod.DeepseekV4Model.__init__ = patched_model_init
    sm121_mod.DeepseekV4Model.declare_kernels = patched_declare_kernels
    sm121_mod.DeepseekV4Model.load_weights = patched_load_weights
    sm121_mod.DeepseekV4Model.forward = patched_model_forward
    sm121_mod.DeepseekV41LLMForCausalLM.process_weights_after_loading = patched_process_weights

    # Upgrade A & C runtime hooks: DeepseekV41ModelState phase/override tracking + Dual-Depth CUDA Graphs
    halt_runtime_active = bundle.halt_head is not None and (cfg.halt_threshold > 0.0 or cfg.dynamic_depth)
    effective_ctrl_init = (bundle.control or cfg.control_t1) and not cfg.disable_lora
    if (cfg.phase_gate or cfg.dynamic_depth or halt_runtime_active) and not cfg.zero and not effective_ctrl_init:
        _install_sm121_state_and_graph_hooks(cfg, bundle, sm121_mod)

    logger.info("dsv41_loop SM121 TileLang hooks installed successfully.")


def prepare_phase_gate_step_from_vllm(
    tracker: PhaseGateTracker,
    input_batch: Any,
    req_states: Any,
) -> StepLoopPlan:
    """Bridge live vLLM v2 `InputBatch` + `RequestState` into `PhaseGateTracker.prepare_step`.

    Extracted as a top-level helper so unit tests exercise the exact production integration
    against real `StagedWriteTensor` (`_uva_buf.np`, no `.np`) and `InputBatch` (GPU-only
    `input_ids`, no `input_ids_cpu`, optimistic `num_computed_tokens_np` + DSpark drafts).
    """
    all_ids_np = get_host_token_table(getattr(req_states, "all_token_ids", None))
    n_comp_np = getattr(req_states, "num_computed_tokens_np", None)
    idx_np = getattr(input_batch, "idx_mapping_np", None)
    committed_hist: dict[str, tuple[Any, int]] = {}
    if all_ids_np is not None and n_comp_np is not None and idx_np is not None:
        for i, req_id in enumerate(input_batch.req_ids):
            slot = int(idx_np[i])
            committed_hist[req_id] = (all_ids_np[slot], int(n_comp_np[slot]))
    return tracker.prepare_step(
        req_ids=input_batch.req_ids,
        query_start_loc=input_batch.query_start_loc_np,
        step_token_ids=None,
        is_prefilling=getattr(input_batch, "is_prefilling_np", None),
        num_tokens_padded=int(
            getattr(input_batch, "num_tokens_after_padding", input_batch.num_tokens)
        ),
        committed_history_by_req=committed_hist,
        num_computed_prefill_tokens=getattr(input_batch, "num_computed_prefill_tokens_np", None),
        num_draft_tokens_per_req=getattr(input_batch, "num_draft_tokens_per_req", None),
    )


def _install_sm121_state_and_graph_hooks(cfg: Any, bundle: Any, sm121_mod: Any) -> None:
    """Install `DeepseekV41ModelState` phase/override hooks and dual-depth `CudaGraphManager` dispatch."""
    from vllm.models.deepseek_v4_1.nvidia import model_state as state_mod
    from vllm.v1.worker.gpu import cudagraph_utils as cg_mod

    state_cls = state_mod.DeepseekV41ModelState
    if not getattr(state_cls, "_dsv41_loop_next_hooks", False):
        state_cls._dsv41_loop_next_hooks = True
        orig_state_init = state_cls.__init__
        orig_add_req = state_cls.add_request
        orig_remove_req = state_cls.remove_request
        orig_prepare_inputs = state_cls.prepare_inputs
        orig_prepare_dummy = state_cls.prepare_dummy_inputs

        def patched_state_init(self: Any, vllm_config: Any, model: nn.Module, encoder_cache: Any, device: torch.device) -> None:
            orig_state_init(self, vllm_config, model, encoder_cache, device)
            loop_models = tuple(
                m for m in model.modules() if isinstance(m, sm121_mod.DeepseekV4Model)
            )
            self._dsv41_loop_models = loop_models
            default_ht = (
                cfg.halt_threshold
                if (bundle.halt_head is not None and cfg.halt_threshold > 0.0)
                else None
            )
            tracker = PhaseGateTracker(
                max_num_tokens=resolve_tracker_max_tokens(self, vllm_config),
                server_max_depth=cfg.depth,
                default_cd_omega=cfg.cd_omega,
                default_cd_ref=cfg.cd_ref,
                default_phase_gate=cfg.phase_gate,
                default_halt_threshold=default_ht,
                prefill_mode=cfg.phase_gate_prefill,
                swa_mirror=cfg.phase_gate_swa_mirror,
                allow_dynamic_override=cfg.dynamic_depth,
                think_start_id=cfg.think_start_id,
                think_end_id=cfg.think_end_id,
                device=device,
            )
            self._dsv41_phase_tracker = tracker
            for m in loop_models:
                m._dsv41_phase_tracker = tracker

        def patched_add_request(self: Any, req_index: int, new_req_data: Any) -> None:
            orig_add_req(self, req_index, new_req_data)
            tracker: PhaseGateTracker | None = getattr(self, "_dsv41_phase_tracker", None)
            if tracker is not None:
                track_new_request(tracker, req_index, new_req_data)

        def patched_remove_request(self: Any, req_id: str) -> None:
            orig_remove_req(self, req_id)
            tracker: PhaseGateTracker | None = getattr(self, "_dsv41_phase_tracker", None)
            if tracker is not None:
                tracker.remove_request(req_id)

        def patched_prepare_inputs(self: Any, input_batch: Any, req_states: Any) -> dict[str, Any]:
            model_inputs = orig_prepare_inputs(self, input_batch, req_states)
            tracker: PhaseGateTracker | None = getattr(self, "_dsv41_phase_tracker", None)
            if tracker is not None:
                plan = prepare_phase_gate_step_from_vllm(tracker, input_batch, req_states)
                for m in getattr(self, "_dsv41_loop_models", ()):
                    m._dsv41_step_plan = plan
            return model_inputs

        def patched_prepare_dummy(self: Any, num_reqs: int, num_tokens: int) -> dict[str, Any]:
            model_inputs = orig_prepare_dummy(self, num_reqs, num_tokens)
            tracker: PhaseGateTracker | None = getattr(self, "_dsv41_phase_tracker", None)
            if tracker is not None:
                models = getattr(self, "_dsv41_loop_models", ())
                d_ov = next(
                    (
                        m._dsv41_graph_depth_override
                        for m in models
                        if getattr(m, "_dsv41_graph_depth_override", None) is not None
                    ),
                    None,
                )
                plan = tracker.prepare_dummy_step(num_tokens, depth_override=d_ov)
                for m in models:
                    m._dsv41_step_plan = plan
            return model_inputs

        state_cls.__init__ = patched_state_init
        state_cls.add_request = patched_add_request
        state_cls.remove_request = patched_remove_request
        state_cls.prepare_inputs = patched_prepare_inputs
        state_cls.prepare_dummy_inputs = patched_prepare_dummy

    cg_cls = getattr(cg_mod, "ModelCudaGraphManager", None) or getattr(cg_mod, "CudaGraphManager", None)
    if cg_cls is not None and not getattr(cg_cls, "_dsv41_loop_next_hooks", False):
        cg_cls._dsv41_loop_next_hooks = True
        orig_capture = cg_cls.capture
        orig_run_fullgraph = cg_cls.run_fullgraph
        capture_depths = (1, 2) if (cfg.dynamic_depth and cfg.depth >= 3) else (1,)

        def patched_capture(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = orig_capture(self, *args, **kwargs)
            model = next((a for a in args if isinstance(a, nn.Module)), getattr(self, "model", None))
            loop_models = (
                tuple(m for m in model.modules() if isinstance(m, sm121_mod.DeepseekV4Model))
                if model is not None
                else ()
            )
            if loop_models and self.graphs:
                disp = DualDepthCudaGraphDispatcher(
                    server_max_depth=cfg.depth,
                    capture_depths=capture_depths,
                )
                disp.capture_extra_depths(self, orig_capture, loop_models, *args, **kwargs)
                self._dsv41_graph_dispatcher = disp
                self._dsv41_loop_models = loop_models
                for m in loop_models:
                    tr: PhaseGateTracker | None = getattr(m, "_dsv41_phase_tracker", None)
                    if tr is not None:
                        tr.mark_graphs_captured()
            return res

        def patched_run_fullgraph(self: Any, batch_desc: Any, *args: Any, **kwargs: Any) -> Any:
            disp: DualDepthCudaGraphDispatcher | None = getattr(self, "_dsv41_graph_dispatcher", None)
            if disp is not None:
                models = getattr(self, "_dsv41_loop_models", ())
                step_depth = next(
                    (
                        m._dsv41_step_plan.step_max_depth
                        for m in models
                        if getattr(m, "_dsv41_step_plan", None) is not None
                    ),
                    None,
                )
                graph = disp.select_graph(self, batch_desc, step_depth)
                if graph is not self.graphs.get(batch_desc):
                    saved = self.graphs[batch_desc]
                    self.graphs[batch_desc] = graph
                    try:
                        return orig_run_fullgraph(self, batch_desc, *args, **kwargs)
                    finally:
                        self.graphs[batch_desc] = saved
            return orig_run_fullgraph(self, batch_desc, *args, **kwargs)

        cg_cls.capture = patched_capture
        cg_cls.run_fullgraph = patched_run_fullgraph
