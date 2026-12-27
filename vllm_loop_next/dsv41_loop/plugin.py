"""vLLM general plugin adding DeepSeek-V4.1 recurrent-depth looping & LoopCD-Hidden.

Activated automatically by vLLM in every engine & TP worker process via the
`vllm.general_plugins` entry point when `DSV41_LOOP_DIR` is set in the environment.

Required vLLM CLI flags when active (`DSV41_LOOP_DEPTH > 1` or `control=True`):
    --no-swa-bounded-replay
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
    (or `--enforce-eager` as an optional debug fallback)

Environment variables:
    DSV41_LOOP_DIR          Path to trainer ckpt (`ckpt/step-N` or `.../loop`)
                            or sushi export dir (`export-N`). Empty = disabled.
    DSV41_LOOP_DEPTH        Total core passes T >= 1 (1 = stock base bitwise).
    DSV41_LOOP_ZERO         "1" to zero all entry gates and LoRA-B weights
                            (for bitwise T=2(zero) == T=1 identity verification).
    DSV41_LOOP_CD_OMEGA     LoopCD-Hidden strength omega (default 0.0; 0.3 = on).
    DSV41_LOOP_CD_REF       LoopCD reference pass: "prev" (default) or "first".
    DSV41_LOOP_ANCHOR_ONLY  "1" to run `anchor_only_loop` (zero `gs` and `a[:D]`,
                            matching `exl3_mlx.loop.anchor_only_loop` op-for-op).
    DSV41_LOOP_CONTROL_T1   "1" to force `depth=1` and `control=True` (1-pass 40-layer
                            same-LoRA ablation: `core_lora` + `coda_lora` ON, `entry`
                            bypassed, without editing `loop.json`).
    DSV41_LOOP_DISABLE_LORA "1" to keep `core_lora` and `coda_lora` inactive (e.g.
                            pure stock `depth=1` or entry-only ablation at `depth>1`).
    DSV41_LOOP_FP32_LORA    "1" to evaluate LoRA projections in FP32 instead of the
                            default fused BF16 Tensor-Core `addmm` fast path.
    DSV41_LOOP_PHASE_GATE   "1" to enable Upgrade A: zero-retrain `<think>`-only
                            phase-gated looping (tokens inside `<think>` run T=2/3,
                            tokens after `</think>` run fast T=1 with SWA mirroring).
    DSV41_LOOP_PHASE_GATE_PREFILL
                            Prefill policy when phase-gating: "loop" (default, keeps
                            exact prompt-tail pass1/pass2 SWA parity), "t1" (fast T=1
                            prefill with SWA mirror), or "token" (per-token gating).
    DSV41_LOOP_PHASE_GATE_SWA_MIRROR
                            "1" (default) to mirror pass-0 SWA KV writes into skipped
                            pass caches on fast T=1 steps (100% prefix-cache safe).
    DSV41_LOOP_THINK_START_ID
                            Token ID opening `<think>` (default 128821 for V4.1-Flash).
    DSV41_LOOP_THINK_END_ID Token ID closing `</think>` (default 128822 for V4.1-Flash).
    DSV41_LOOP_SKIP_WO_A    "1" to drop `wo_a` LoRA at bind time and exercise Upgrade B
                            (`wo_a`-free fused MXFP8 fast path) even on legacy bundles.
    DSV41_LOOP_WO_B_FOLD    "1" (default) to algebraically fold frozen `WO-A` into
                            `wo_b.lora_a` when `lora.wo_a is None` so `self.inner(o, out)`
                            runs completely unmodified.
    DSV41_LOOP_DYNAMIC_DEPTH
                            "1" to enable Upgrade C per-request `extra_args` overrides
                            (`loop_depth`, `loop_cd_omega`, `loop_cd_ref`,
                            `loop_phase_gate`, `loop_halt_threshold`) without restart.
    DSV41_LOOP_HALT_HEAD    Optional path to L35 `halt_head.safetensors` (~10 KB);
                            auto-loaded from `DSV41_LOOP_DIR/halt_head.safetensors`
                            if present.
    DSV41_LOOP_HALT_TAU     (alias: DSV41_LOOP_HALT_THRESHOLD) Default halting
                            probability threshold tau in (0.0, 1.0], or 0.0 to disable
                            (opt-in disabled by default when unset unless set > 0).
    DSV41_LOOP_HALT_EARLY_EXIT
                            "1" (default) to break out of core passes early in eager
                            mode once all tokens in a batch have halted.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Sequence

import torch
from torch import nn

from .math_ops import (
    SWA_RECORD_BYTES,
    HaltHeadWeights,
    LayerLoRA,
    LoopAdapterBundle,
    WorkspaceEntryWeights,
    copy_swa_cache_slots,
    entry_apply,
    grouped_wo_a_lora_add,
    grouped_wo_a_lora_delta,
    load_loop_bundle,
    loop_cd,
    lora_addmm,
    lora_addmm_masked,
    lora_delta,
    lora_mm_pair,
    pad_and_slice_column,
    pad_and_slice_row,
    resolve_entry_gates,
    resolve_entry_gates_per_token,
)
from .phase_gate import (
    DSV41_THINK_END_TOKEN_ID,
    DSV41_THINK_START_TOKEN_ID,
    HALT_DISABLED_THRESHOLD,
    PhaseGateTracker,
    StepLoopPlan,
    finalize_core_exit,
    parse_request_loop_control,
    resolve_tracker_max_tokens,
    track_new_request,
    update_core_exit_state,
)

logger = logging.getLogger("dsv41_loop")

_REGISTERED = False


@dataclass(frozen=True)
class LoopRuntimeConfig:
    loop_dir: str
    depth: int
    zero: bool
    cd_omega: float
    cd_ref: str
    anchor_only: bool
    control_t1: bool = False
    disable_lora: bool = False
    fp32_lora: bool = False
    phase_gate: bool = False
    phase_gate_prefill: str = "loop"
    phase_gate_swa_mirror: bool = True
    think_start_id: int = DSV41_THINK_START_TOKEN_ID
    think_end_id: int = DSV41_THINK_END_TOKEN_ID
    skip_wo_a: bool = False
    wo_b_fold: bool = True
    dynamic_depth: bool = False
    halt_head_path: str = ""
    halt_threshold: float = 0.0
    halt_early_exit: bool = True

    @classmethod
    def from_env(cls) -> LoopRuntimeConfig | None:
        loop_dir = os.environ.get("DSV41_LOOP_DIR", "").strip()
        if not loop_dir:
            return None

        def _env_bool(name: str, default: str = "0") -> bool:
            return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")

        control_t1 = _env_bool("DSV41_LOOP_CONTROL_T1", "0")
        disable_lora = _env_bool("DSV41_LOOP_DISABLE_LORA", "0")
        if control_t1 and disable_lora:
            raise ValueError(
                "DSV41_LOOP_CONTROL_T1=1 and DSV41_LOOP_DISABLE_LORA=1 are mutually exclusive"
            )
        depth = 1 if control_t1 else int(os.environ.get("DSV41_LOOP_DEPTH", "1"))
        if depth < 1:
            raise ValueError(f"DSV41_LOOP_DEPTH must be >= 1, got {depth}")
        zero = _env_bool("DSV41_LOOP_ZERO", "0")
        cd_omega = float(os.environ.get("DSV41_LOOP_CD_OMEGA", "0.0"))
        if not math.isfinite(cd_omega) or cd_omega < 0.0:
            raise ValueError(f"DSV41_LOOP_CD_OMEGA must be finite and >= 0.0, got {cd_omega}")
        if control_t1:
            cd_omega = 0.0
        cd_ref = os.environ.get("DSV41_LOOP_CD_REF", "prev").strip().lower()
        if cd_ref not in ("prev", "first"):
            raise ValueError(f"DSV41_LOOP_CD_REF must be 'prev' or 'first', got {cd_ref!r}")
        anchor_only = _env_bool("DSV41_LOOP_ANCHOR_ONLY", "0")
        fp32_lora = _env_bool("DSV41_LOOP_FP32_LORA", "0")
        phase_gate = _env_bool("DSV41_LOOP_PHASE_GATE", "0")
        phase_gate_prefill = os.environ.get("DSV41_LOOP_PHASE_GATE_PREFILL", "loop").strip().lower()
        if phase_gate_prefill not in ("loop", "t1", "token"):
            raise ValueError(
                f"DSV41_LOOP_PHASE_GATE_PREFILL must be 'loop', 't1', or 'token', got {phase_gate_prefill!r}"
            )
        phase_gate_swa_mirror = _env_bool("DSV41_LOOP_PHASE_GATE_SWA_MIRROR", "1")
        think_start_id = int(os.environ.get("DSV41_LOOP_THINK_START_ID", str(DSV41_THINK_START_TOKEN_ID)))
        think_end_id = int(os.environ.get("DSV41_LOOP_THINK_END_ID", str(DSV41_THINK_END_TOKEN_ID)))
        skip_wo_a = _env_bool("DSV41_LOOP_SKIP_WO_A", "0")
        wo_b_fold = _env_bool("DSV41_LOOP_WO_B_FOLD", "1")
        dynamic_depth = _env_bool("DSV41_LOOP_DYNAMIC_DEPTH", "0")
        halt_head_path = os.environ.get("DSV41_LOOP_HALT_HEAD", "").strip()
        raw_tau = os.environ.get("DSV41_LOOP_HALT_TAU", "").strip()
        if not raw_tau:
            raw_tau = os.environ.get("DSV41_LOOP_HALT_THRESHOLD", "0.0").strip()
        halt_threshold = float(raw_tau) if raw_tau else 0.0
        if not (0.0 <= halt_threshold <= 1.0):
            raise ValueError(
                f"DSV41_LOOP_HALT_TAU / DSV41_LOOP_HALT_THRESHOLD must be in [0, 1], got {halt_threshold}"
            )
        halt_early_exit = _env_bool("DSV41_LOOP_HALT_EARLY_EXIT", "1")
        return cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            anchor_only=anchor_only,
            control_t1=control_t1,
            disable_lora=disable_lora,
            fp32_lora=fp32_lora,
            phase_gate=phase_gate,
            phase_gate_prefill=phase_gate_prefill,
            phase_gate_swa_mirror=phase_gate_swa_mirror,
            think_start_id=think_start_id,
            think_end_id=think_end_id,
            skip_wo_a=skip_wo_a,
            wo_b_fold=wo_b_fold,
            dynamic_depth=dynamic_depth,
            halt_head_path=halt_head_path,
            halt_threshold=halt_threshold,
            halt_early_exit=halt_early_exit,
        )


def _tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(x)


def _tp_info() -> tuple[int, int]:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()


def _tp_gather_int(local_val: int, tp_size: int) -> list[int] | None:
    if tp_size <= 1:
        return [int(local_val)]
    try:
        import torch.distributed as dist
        from vllm.distributed import get_tp_group

        grp = getattr(get_tp_group(), "cpu_group", None)
        if grp is None or not dist.is_initialized():
            return None
        out: list[int] = [0] * tp_size
        dist.all_gather_object(out, int(local_val), group=grp)
        return out
    except Exception:
        return None


class ShardedLayerLoRA:
    """TP-sharded, pre-scaled, fused Tensor-Core LoRA weights for one adapted DeepSeek-V4.1 layer.

    Pre-folds `scale` into `B` in FP32 at bind time, casts `(A, B_scaled)` to `lora_dtype` (`torch.bfloat16`
    by default for native Tensor-Core `mm`/`addmm` execution without FP32 casts), and fuses dual-output
    `(wq_a, wkv)` and `(w1, w3)` pairs to eliminate `.clone()` copies and cut LoRA kernel launches ~4x.
    """

    def __init__(
        self,
        raw: LayerLoRA,
        *,
        scale: float,
        tp_rank: int,
        tp_size: int,
        wq_b_local_out: int,
        wo_a_local_groups: int,
        wo_b_local_in: int,
        shexp_local_inter: int | None,
        device: torch.device,
        lora_dtype: torch.dtype = torch.bfloat16,
        q_lora_rank: int | None = None,
        skip_wo_a: bool = False,
        lora_round: str = "trainer",
        wq_b_part_sizes: Sequence[int] | None = None,
        wo_a_part_groups: Sequence[int] | None = None,
        wo_b_part_sizes: Sequence[int] | None = None,
        shexp_part_sizes: Sequence[int] | None = None,
    ) -> None:
        self.scale = float(scale)
        self.lora_dtype = lora_dtype
        self.lora_round = lora_round

        def mv_a(t: torch.Tensor) -> torch.Tensor:
            # Copy out of file-backed safetensors mmap into anonymous RAM before H2D
            # (prevents GB10 64K-page unified-memory cudaMemcpyHtoD stall on mmap slices).
            return t.to(dtype=lora_dtype).clone().contiguous().to(device=device)

        def mv_b(t: torch.Tensor) -> torch.Tensor:
            return (t.to(dtype=torch.float32) * self.scale).to(dtype=lora_dtype).clone().contiguous().to(device=device)

        if raw.wq_a is not None and q_lora_rank is not None and raw.wq_a[1].shape[1] != q_lora_rank:
            raise ValueError(
                f"wq_a LoRA out_dim={raw.wq_a[1].shape[1]} != q_lora_rank={q_lora_rank}"
            )
        self.wq_a = None if raw.wq_a is None else (mv_a(raw.wq_a[0]), mv_b(raw.wq_a[1]))
        self.wkv = None if raw.wkv is None else (mv_a(raw.wkv[0]), mv_b(raw.wkv[1]))
        self.fused_wqa_wkv: tuple[torch.Tensor, torch.Tensor] | None = None
        self.fused_wqa_wkv_out: int = 0
        if raw.wq_a is not None and raw.wkv is not None:
            r_qa, out_qa = raw.wq_a[1].shape
            r_kv, out_kv = raw.wkv[1].shape
            a_cat = torch.cat((raw.wq_a[0].to(torch.float32), raw.wkv[0].to(torch.float32)), dim=1)
            b_blk = torch.zeros((r_qa + r_kv, out_qa + out_kv), dtype=torch.float32)
            b_blk[:r_qa, :out_qa] = raw.wq_a[1].to(torch.float32) * self.scale
            b_blk[r_qa:, out_qa:] = raw.wkv[1].to(torch.float32) * self.scale
            self.fused_wqa_wkv = (
                a_cat.to(device=device, dtype=lora_dtype).contiguous(),
                b_blk.to(device=device, dtype=lora_dtype).contiguous(),
            )
            self.fused_wqa_wkv_out = int(out_qa + out_kv)

        if raw.wq_b is not None:
            b_shard = pad_and_slice_column(
                raw.wq_b[1], tp_rank, tp_size, wq_b_local_out, partition_sizes=wq_b_part_sizes
            )
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(raw.wq_b[0]),
                mv_b(b_shard),
            )
        else:
            self.wq_b = None

        if raw.wo_a is not None and not skip_wo_a:
            total_groups = raw.wo_a[0].shape[0]
            grp_sizes = [int(g) for g in wo_a_part_groups] if wo_a_part_groups is not None else [wo_a_local_groups] * tp_size
            if sum(grp_sizes) != total_groups:
                raise ValueError(
                    f"wo_a LoRA groups={total_groups} != sum(wo_a_local_groups)={sum(grp_sizes)}"
                )
            g0 = sum(grp_sizes[:tp_rank])
            g1 = g0 + grp_sizes[tp_rank]
            self.wo_a: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(raw.wo_a[0][g0:g1]),
                mv_b(raw.wo_a[1][g0:g1]),
            )
        else:
            self.wo_a = None

        if raw.wo_b is not None:
            a_shard = pad_and_slice_row(
                raw.wo_b[0], tp_rank, tp_size, wo_b_local_in, partition_sizes=wo_b_part_sizes
            )
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(a_shard),
                mv_b(raw.wo_b[1]),
            )
        else:
            self.wo_b = None

        self.w1 = None
        self.w3 = None
        self.fused_w13: tuple[torch.Tensor, torch.Tensor] | None = None
        self.w2 = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA contains shared_experts weights (w1/w3/w2), but "
                "shared_experts module is absent/fused (shexp_local_inter=None)."
            )
        if shexp_local_inter is not None:
            b1_s = (
                pad_and_slice_column(
                    raw.w1[1], tp_rank, tp_size, shexp_local_inter, partition_sizes=shexp_part_sizes
                )
                if raw.w1 is not None
                else None
            )
            b3_s = (
                pad_and_slice_column(
                    raw.w3[1], tp_rank, tp_size, shexp_local_inter, partition_sizes=shexp_part_sizes
                )
                if raw.w3 is not None
                else None
            )
            if raw.w1 is not None and b1_s is not None:
                self.w1 = (mv_a(raw.w1[0]), mv_b(b1_s))
            if raw.w3 is not None and b3_s is not None:
                self.w3 = (mv_a(raw.w3[0]), mv_b(b3_s))
            if raw.w1 is not None and raw.w3 is not None and b1_s is not None and b3_s is not None:
                r1, r3 = b1_s.shape[0], b3_s.shape[0]
                a_w13 = torch.cat((raw.w1[0].to(torch.float32), raw.w3[0].to(torch.float32)), dim=1)
                b_w13 = torch.zeros((r1 + r3, 2 * shexp_local_inter), dtype=torch.float32)
                b_w13[:r1, :shexp_local_inter] = b1_s.to(torch.float32) * self.scale
                b_w13[r1:, shexp_local_inter:] = b3_s.to(torch.float32) * self.scale
                self.fused_w13 = (
                    a_w13.to(device=device, dtype=lora_dtype).contiguous(),
                    b_w13.to(device=device, dtype=lora_dtype).contiguous(),
                )
            if raw.w2 is not None:
                self.w2 = (
                    mv_a(
                        pad_and_slice_row(
                            raw.w2[0], tp_rank, tp_size, shexp_local_inter, partition_sizes=shexp_part_sizes
                        )
                    ),
                    mv_b(raw.w2[1]),
                )


def _install_attention_hooks(attn: nn.Module) -> None:
    """Wrap attention projections on an adapted layer to inject stem LoRA when active."""
    if getattr(attn, "_dsv41_loop_hooks_installed", False):
        return
    attn._dsv41_loop_hooks_installed = True
    attn._dsv41_lora_active = False
    attn._dsv41_lora: ShardedLayerLoRA | None = None

    # Force BF16 qr before wq_b and BF16 inverse-rotated input before wo_a.
    attn.__dict__["_can_fuse_query_quant"] = False
    attn.wo_a.requires_unquantized_input = True
    if getattr(attn, "accepts_unnormed_unroped_query", False):
        raise NotImplementedError(
            f"{attn.prefix}: accepts_unnormed_unroped_query=True (chunk-interleaved Q) "
            "is not supported with dsv41_loop wq_b LoRA."
        )
    # P0-4 fix: fail fast at init if attention subclass lacks dsv41_o_proj attributes (e.g. SM80 Ampere).
    if not (hasattr(attn, "_einsum_recipe") and hasattr(attn, "_tma_aligned_scales")):
        raise NotImplementedError(
            f"{attn.prefix} ({type(attn).__name__}): missing _einsum_recipe/_tma_aligned_scales; "
            "dsv41_loop requires FlashMLA or FlashInfer SM120 attention."
        )

    orig_fused_wqa_wkv = attn._fused_wqa_wkv_gemm
    orig_wq_b_proj = attn._wq_b_proj
    orig_o_proj = attn._o_proj

    def hooked_fused_wqa_wkv(hidden_states: torch.Tensor) -> torch.Tensor:
        qr_kv = orig_fused_wqa_wkv(hidden_states)
        if not attn._dsv41_lora_active or attn._dsv41_lora is None:
            return qr_kv
        lora = attn._dsv41_lora
        if lora.wq_a is None and lora.wkv is None:
            return qr_kv
        row_mask = getattr(attn, "_dsv41_row_mask", None)
        lr = lora.lora_round
        if lora.fused_wqa_wkv is not None and qr_kv.shape[-1] == lora.fused_wqa_wkv_out:
            return lora_addmm_masked(
                qr_kv, hidden_states, lora.fused_wqa_wkv[0], lora.fused_wqa_wkv[1], row_mask, lora_round=lr
            )
        out = qr_kv.clone()
        if lora.fused_wqa_wkv is not None and qr_kv.shape[-1] > lora.fused_wqa_wkv_out:
            w = lora.fused_wqa_wkv_out
            out[..., :w] = lora_addmm_masked(
                out[..., :w], hidden_states, lora.fused_wqa_wkv[0], lora.fused_wqa_wkv[1], row_mask, lora_round=lr
            )
            return out
        if lora.wq_a is not None:
            out[..., : attn.q_lora_rank] = lora_addmm_masked(
                out[..., : attn.q_lora_rank], hidden_states, lora.wq_a[0], lora.wq_a[1], row_mask, lora_round=lr
            )
        if lora.wkv is not None:
            kv_end = attn.q_lora_rank + lora.wkv[1].shape[1]
            out[..., attn.q_lora_rank : kv_end] = lora_addmm_masked(
                out[..., attn.q_lora_rank : kv_end], hidden_states, lora.wkv[0], lora.wkv[1], row_mask, lora_round=lr
            )
        return out

    def hooked_wq_b_proj(
        qr: Any,
        qr_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = orig_wq_b_proj(qr, qr_scale)
        if not attn._dsv41_lora_active or attn._dsv41_lora is None:
            return q
        lora = attn._dsv41_lora
        if lora.wq_b is None:
            return q
        if not isinstance(qr, torch.Tensor):
            raise TypeError(
                f"{attn.prefix}: expected BF16 tensor qr for wq_b LoRA, got {type(qr)}"
            )
        row_mask = getattr(attn, "_dsv41_row_mask", None)
        return lora_addmm_masked(q, qr, lora.wq_b[0], lora.wq_b[1], row_mask, lora_round=lora.lora_round)

    def hooked_o_proj(attn_out: Any, positions: torch.Tensor) -> torch.Tensor:
        if not attn._dsv41_lora_active or attn._dsv41_lora is None:
            return orig_o_proj(attn_out, positions)
        lora = attn._dsv41_lora
        if lora.wo_a is None and lora.wo_b is None:
            return orig_o_proj(attn_out, positions)
        if not isinstance(attn_out, torch.Tensor):
            raise TypeError(
                f"{attn.prefix}: expected unquantized tensor attn_out for wo_a/wo_b LoRA, "
                f"got {type(attn_out)}"
            )
        if attn_out.shape[0] == 0:
            return orig_o_proj(attn_out, positions)
        row_mask = getattr(attn, "_dsv41_row_mask", None)
        lr = lora.lora_round
        o = attn_out[:, : attn.n_local_heads, :]
        cos_sin_cache = attn.rotary_emb.cos_sin_cache
        heads_per_group = attn.n_local_heads // attn.n_local_groups
        z = attn.wo_a.grouped_forward(
            o,
            positions,
            cos_sin_cache,
            n_groups=attn.n_local_groups,
            heads_per_group=heads_per_group,
            nope_dim=attn.nope_head_dim,
            rope_dim=attn.rope_head_dim,
            o_lora_rank=attn.o_lora_rank,
            einsum_recipe=attn._einsum_recipe,
            tma_aligned_scales=attn._tma_aligned_scales,
        )
        if lora.wo_a is not None:
            x_groups = attn.wo_a.grouped_input(
                o,
                positions,
                cos_sin_cache,
                n_groups=attn.n_local_groups,
                heads_per_group=heads_per_group,
                nope_dim=attn.nope_head_dim,
                rope_dim=attn.rope_head_dim,
            )
            z_upd = grouped_wo_a_lora_add(z, x_groups, lora.wo_a[0], lora.wo_a[1], lora_round=lr)
            if row_mask is not None:
                m = row_mask[: z.shape[0]].to(device=z.device, dtype=z.dtype).view(-1, 1, 1)
                z = torch.where(m > 0, z_upd, z)
            else:
                z = z_upd
        z_flat = z.flatten(1)
        out = attn._wo_b_proj(z_flat)
        if lora.wo_b is not None:
            if getattr(attn.wo_b, "reduce_results", True):
                mm_dt = torch.float32 if lora.wo_b[0].dtype != out.dtype else out.dtype
                mm = lora_mm_pair(z_flat, lora.wo_b[0], lora.wo_b[1], mm_dt)
                if row_mask is not None:
                    mm = mm * row_mask[: mm.shape[0]].to(device=mm.device, dtype=mm.dtype).view(-1, 1)
                d = _tp_all_reduce(mm)
                if d.dtype == out.dtype or lr == "sushi":
                    out = out + (d if d.dtype == out.dtype else d.to(out.dtype))
                else:
                    out = (out.to(torch.float32) + d).to(out.dtype)
            else:
                out = lora_addmm_masked(out, z_flat, lora.wo_b[0], lora.wo_b[1], row_mask, lora_round=lr)
        return out

    attn._fused_wqa_wkv_gemm = hooked_fused_wqa_wkv
    attn._wq_b_proj = hooked_wq_b_proj
    attn._o_proj = hooked_o_proj


def _install_shared_expert_hooks(layer: nn.Module, *, expect_shared_lora: bool = False) -> None:
    """Wrap `layer.ffn.shared_experts` (DeepseekV4MLP) for w1/w3/w2 LoRA."""
    # P0-5 fix: check `has_fused_shared_experts` BEFORE checking `shexp is None`!
    experts = getattr(layer.ffn, "experts", None)
    if getattr(experts, "has_fused_shared_experts", False):
        raise NotImplementedError(
            "dsv41_loop requires unfused shared_experts (has_fused_shared_experts=False) "
            "on adapted layers."
        )
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is None:
        if expect_shared_lora:
            raise RuntimeError(
                "dsv41_loop adapter has shared_experts LoRA weights, but layer.ffn.shared_experts is None."
            )
        return
    if getattr(shexp, "_dsv41_loop_hooks_installed", False):
        return
    shexp._dsv41_loop_hooks_installed = True
    shexp._dsv41_lora_active = False
    shexp._dsv41_lora: ShardedLayerLoRA | None = None

    orig_forward = shexp.forward

    def hooked_forward(x: torch.Tensor) -> torch.Tensor:
        if not shexp._dsv41_lora_active or shexp._dsv41_lora is None or x.shape[0] == 0:
            return orig_forward(x)
        lora = shexp._dsv41_lora
        if lora.w1 is None and lora.w3 is None and lora.w2 is None:
            return orig_forward(x)
        row_mask = getattr(shexp, "_dsv41_row_mask", None)
        lr = lora.lora_round
        gate_up, _ = shexp.gate_up_proj(x)
        if lora.fused_w13 is not None:
            gate_up = lora_addmm_masked(gate_up, x, lora.fused_w13[0], lora.fused_w13[1], row_mask, lora_round=lr)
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
        act = shexp.act_fn(gate_up)
        out, _ = shexp.down_proj(act)
        if lora.w2 is not None:
            if getattr(shexp.down_proj, "reduce_results", False):
                mm_dt = torch.float32 if lora.w2[0].dtype != out.dtype else out.dtype
                mm = lora_mm_pair(act, lora.w2[0], lora.w2[1], mm_dt)
                if row_mask is not None:
                    mm = mm * row_mask[: mm.shape[0]].to(device=mm.device, dtype=mm.dtype).view(-1, 1)
                d = _tp_all_reduce(mm)
                if d.dtype == out.dtype or lr == "sushi":
                    out = out + (d if d.dtype == out.dtype else d.to(out.dtype))
                else:
                    out = (out.to(torch.float32) + d).to(out.dtype)
            else:
                out = lora_addmm_masked(out, act, lora.w2[0], lora.w2[1], row_mask, lora_round=lr)
        return out

    shexp.forward = hooked_forward


def _register_pass_swa_caches(
    attn: nn.Module,
    cache_config: Any,
    num_passes: int,
) -> None:
    """Register per-pass 128-token `DeepseekV4SWACache` modules (Inkling 2 pattern)."""
    from vllm.models.deepseek_v41.attention import DeepseekV4SWACache

    attn._base_swa_cache_layer = attn.swa_cache_layer
    if num_passes <= 1:
        attn.pass_swa_caches = nn.ModuleList()
        return
    packed_stride_align = (
        math.lcm(attn.swa_bytes_per_token, attn.compressed_bytes_per_token)
        if attn.kv_mxfp8
        else None
    )
    attn.pass_swa_caches = nn.ModuleList(
        [
            DeepseekV4SWACache(
                head_dim=attn.head_dim,
                window_size=attn.window_size,
                dtype=attn.kv_cache_torch_dtype,
                prefix=f"{attn.prefix}.swa_cache.pass{p}",
                cache_config=cache_config,
                backend_cls=attn.swa_backend_cls,
                block_size=attn.swa_cache_layer.block_size,
                packed_bytes_per_token=attn.swa_bytes_per_token,
                packed_page_alignment=attn.kv_page_alignment,
                packed_block_stride_alignment=packed_stride_align,
                bounded_replay=False,
            )
            for p in range(1, num_passes)
        ]
    )


def _set_layer_lora_active(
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


def _set_layer_swa_mirror(layer: nn.Module, mirror_passes: tuple[int, ...]) -> None:
    layer.attn._dsv41_swa_mirror_passes = mirror_passes


def mirror_swa_pass_kv(
    layer: nn.Module,
    src_pass_idx: int,
    dst_pass_indices: tuple[int, ...] | range,
    num_tokens: int,
    *,
    attn_metadata: dict[str, Any] | None = None,
    slot_mapping_fallback: torch.Tensor | None = None,
) -> None:
    """Copy pass `src_pass_idx`'s written SWA KV records into every skipped `dst_pass_indices`.

    Unified post-pass SWA cache mirror that guarantees zero unwritten/stale SWA slots across:
      1. Upgrade A homogeneous `FAST_T1` / `active_depth < cfg.depth` bypasses (covers BOTH
         fused SM121 `attention_front` decode writes AND `insert_context_kv` prefill writes).
      2. Upgrade C eager `DSV41_LOOP_HALT_EARLY_EXIT=1` breaks at `p = 0` or `p = 1`.
    """
    dst_list = tuple(dst_pass_indices)
    if not dst_list or num_tokens <= 0:
        return
    attn = layer.attn
    src_cache = (
        attn._base_swa_cache_layer
        if src_pass_idx == 0
        else attn.pass_swa_caches[src_pass_idx - 1]
    )

    meta = attn_metadata
    if meta is None:
        try:
            from vllm.forward_context import get_forward_context, is_forward_context_available

            if is_forward_context_available():
                raw_meta = get_forward_context().attn_metadata
                if isinstance(raw_meta, list):
                    from vllm.v1.worker.ubatching import dbo_current_ubatch_id

                    raw_meta = raw_meta[dbo_current_ubatch_id()]
                if isinstance(raw_meta, dict):
                    meta = raw_meta
        except Exception:
            meta = None

    def _slots_for(cache_obj: Any, fallback: torch.Tensor | None) -> torch.Tensor | None:
        if isinstance(meta, dict):
            pfx = getattr(cache_obj, "prefix", None)
            if pfx in meta:
                entry = meta[pfx]
                q_fn = getattr(attn, "_query_metadata", None)
                if callable(q_fn):
                    entry = q_fn(entry)
                sm = getattr(entry, "slot_mapping", None)
                if sm is not None:
                    return sm[:num_tokens]
        cache_sm = getattr(cache_obj, "slot_mapping", None)
        if cache_sm is not None:
            return cache_sm[:num_tokens]
        return None if fallback is None else fallback[:num_tokens]

    src_kv = getattr(src_cache, "kv_cache", None)
    if isinstance(src_kv, torch.Tensor) and src_kv.numel() > 0:
        page_size = int(getattr(src_cache, "block_size", 16))
        rec_bytes = int(
            getattr(src_cache, "packed_bytes_per_token", None)
            or getattr(attn, "swa_bytes_per_token", None)
            or SWA_RECORD_BYTES
        )
        src_slots = _slots_for(src_cache, slot_mapping_fallback)
        if src_slots is None:
            return
        for p_dst in dst_list:
            dst_cache = attn.pass_swa_caches[p_dst - 1]
            dst_kv = getattr(dst_cache, "kv_cache", None)
            if not isinstance(dst_kv, torch.Tensor) or dst_kv.numel() == 0:
                continue
            dst_slots = _slots_for(dst_cache, src_slots)
            if dst_slots is None:
                continue
            copy_swa_cache_slots(
                src_kv,
                dst_kv,
                src_slots,
                dst_slots,
                page_size=page_size,
                record_bytes=rec_bytes,
            )
    elif hasattr(src_cache, "writes") and src_cache.writes:
        last_w = src_cache.writes[-1]
        for p_dst in dst_list:
            dst_cache = attn.pass_swa_caches[p_dst - 1]
            if hasattr(dst_cache, "writes"):
                dst_cache.writes.append(last_w.clone())


def _set_layer_swa_pass(layer: nn.Module, pass_idx: int) -> None:
    attn = layer.attn
    if pass_idx == 0:
        attn.swa_cache_layer = attn._base_swa_cache_layer
    else:
        attn.swa_cache_layer = attn.pass_swa_caches[pass_idx - 1]


def _materialize_mhc_post(
    hidden_states: Any,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    *,
    fuse_mhc_all_reduce: bool,
    boundary_all_reduce_fn: Any,
    mhc_post_fn: Any,
) -> torch.Tensor:
    """Fold delayed FFN output into the 4-stream hyper-connection state `[T, hc, D]`."""
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError(
            f"boundary layer produced unfinalized MoEOutput ({type(hidden_states)}); "
            "defer_finalize must be disabled on loop boundary layers."
        )
    if fuse_mhc_all_reduce:
        hidden_states = boundary_all_reduce_fn(hidden_states)
    return mhc_post_fn(hidden_states, residual, post_mix, res_mix)


def run_looped_layers(
    model: Any,
    *,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
    post_mix: torch.Tensor | None,
    res_mix: torch.Tensor | None,
    residual: torch.Tensor | None,
    aux_hidden_by_layer: dict[int, torch.Tensor],
    engram_hashes: torch.Tensor | None,
    engram_mask: torch.Tensor | None,
    cfg: LoopRuntimeConfig,
    bundle: LoopAdapterBundle,
    device_entries: dict[int, WorkspaceEntryWeights],
    boundary_all_reduce_fn: Any,
    mhc_post_fn: Any,
    tracker: PhaseGateTracker | None = None,
    halt_head: HaltHeadWeights | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute prelude -> T core passes (with WorkspaceEntry & per-pass SWA) -> LoopCD -> coda.

    Separated from vLLM's `DeepseekV4Model.forward` so it can be unit-tested directly
    without requiring CUDA kernels.
    """
    core_start = bundle.core_start
    core_end = bundle.core_end
    start_layer = model.start_layer
    end_layer = model.end_layer

    if start_layer > core_start or end_layer < core_end:
        raise NotImplementedError(
            f"Pipeline parallelism splitting the loop core [{core_start}, {core_end}) "
            f"across ranks [{start_layer}, {end_layer}) is not supported."
        )

    # 1. Prelude: layers [start_layer, core_start), never adapted.
    hidden_states, residual, post_mix, res_mix, pre_mix = model._run_layers(
        range(start_layer, core_start),
        hidden_states,
        positions,
        input_ids,
        pre_mix,
        post_mix,
        res_mix,
        residual,
        aux_hidden_by_layer,
        engram_hashes,
        engram_mask,
    )

    # Materialize anchor 4-stream state [T, hc, D] and save anchor pre_mix (pre_lag).
    anchor_h = _materialize_mhc_post(
        hidden_states,
        residual,
        post_mix,
        res_mix,
        fuse_mhc_all_reduce=getattr(model, "fuse_mhc_all_reduce", False),
        boundary_all_reduce_fn=boundary_all_reduce_fn,
        mhc_post_fn=mhc_post_fn,
    )
    anchor_pre = pre_mix

    # 2. Core passes p = 0 .. active_depth - 1 over layers [core_start, core_end).
    effective_control = (bundle.control or cfg.control_t1) and not cfg.disable_lora
    graph_depth_override: int | None = getattr(model, "_dsv41_graph_depth_override", None)
    step_plan: StepLoopPlan | None = getattr(model, "_dsv41_step_plan", None) or (
        tracker.last_plan if tracker is not None else None
    )
    if effective_control:
        active_depth = 1
    elif graph_depth_override is not None:
        active_depth = graph_depth_override
    elif step_plan is not None:
        active_depth = step_plan.step_max_depth
    else:
        active_depth = cfg.depth

    # P1-4 fix: preserve topk_indices_buffer across passes if core_start is not an index source.
    saved_topk: torch.Tensor | None = None
    core_start_attn = model.layers[core_start].attn
    topk_buf = getattr(model, "topk_indices_buffer", None)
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

    s_first: torch.Tensor | None = None
    s_prev: torch.Tensor | None = None
    s_curr: torch.Tensor | None = None
    s_pre_curr: torch.Tensor | None = None
    exit_state = None
    coda_row_mask: torch.Tensor | None = None
    n_tok = anchor_h.shape[0]
    if use_per_token_ctrl:
        row_target_depth = (
            tracker.row_target_depth
            if tracker is not None
            else torch.full((n_tok,), active_depth, dtype=torch.int32, device=anchor_h.device)
        )
        row_cd_omega = (
            tracker.row_cd_omega
            if tracker is not None
            else torch.full((n_tok,), cfg.cd_omega, dtype=torch.float32, device=anchor_h.device)
        )
        row_cd_use_first = (
            tracker.row_cd_use_first
            if tracker is not None
            else torch.full((n_tok,), cfg.cd_ref == "first", dtype=torch.bool, device=anchor_h.device)
        )
        row_halt_thr = (
            tracker.row_halt_threshold
            if tracker is not None
            else torch.full(
                (n_tok,),
                cfg.halt_threshold if (step_halt_head is not None and cfg.halt_threshold > 0.0) else HALT_DISABLED_THRESHOLD,
                dtype=torch.float32,
                device=anchor_h.device,
            )
        )
    else:
        row_target_depth = row_cd_omega = row_cd_use_first = row_halt_thr = None

    try:
        for p in range(active_depth):
            if p > 0 and saved_topk is not None and topk_buf is not None:
                topk_buf[: positions.shape[0]].copy_(saved_topk)

            if p == 0:
                # P1-5 fix: clone anchor_h on pass 0 when looping so in-place mHC ops cannot corrupt it.
                pass_in = anchor_h.clone() if active_depth > 1 else anchor_h
            else:
                if use_per_token_ctrl and bundle.horizon_cond and row_target_depth is not None:
                    ew, gs_eff, gm_eff, is_zero = resolve_entry_gates_per_token(
                        device_entries, p, row_target_depth, bundle.passes, n_tok
                    )
                else:
                    ew, gs_eff, gm_eff, is_zero = resolve_entry_gates(
                        device_entries, p, active_depth, bundle.passes
                    )
                # P1-1 fix: use precomputed host bool `is_zero` (zero GPU->CPU syncs!).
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

            # P1-3 fix: honor bundle.control and cfg.control_t1 at depth=1 (p=0) too!
            lora_on = (not cfg.disable_lora) and (not cfg.zero) and ((p >= 1) or effective_control)
            for lid in range(core_start, core_end):
                _set_layer_swa_pass(model.layers[lid], p)
                _set_layer_lora_active(model.layers[lid], lora_on and (lid in bundle.core_lora))

            p_x, p_res, p_post, p_rmix, p_pre = model._run_layers(
                range(core_start, core_end),
                pass_in,
                positions,
                input_ids,
                anchor_pre,
                None,
                None,
                None,
                aux_hidden_by_layer,
                engram_hashes,
                engram_mask,
            )
            s_next = _materialize_mhc_post(
                p_x,
                p_res,
                p_post,
                p_rmix,
                fuse_mhc_all_reduce=getattr(model, "fuse_mhc_all_reduce", False),
                boundary_all_reduce_fn=boundary_all_reduce_fn,
                mhc_post_fn=mhc_post_fn,
            )
            if p == 0:
                s_first = s_next
            s_prev = s_curr
            s_curr = s_next
            s_pre_curr = p_pre

            early_break = False
            if use_per_token_ctrl:
                assert row_target_depth is not None
                exit_state = update_core_exit_state(
                    exit_state,
                    pass_idx=p,
                    s_next=s_next,
                    s_pre_next=p_pre,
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

            # Mirror pass-p SWA KV into any skipped passes (covers BOTH FAST_T1 bypass AND halt_early_exit break!).
            max_swa_depth = 1 if effective_control else cfg.depth
            if cfg.phase_gate_swa_mirror and (p + 1) < max_swa_depth and (early_break or p == active_depth - 1):
                skipped_passes = tuple(range(p + 1, max_swa_depth))
                for lid in range(core_start, core_end):
                    mirror_swa_pass_kv(model.layers[lid], p, skipped_passes, n_tok)

            if early_break:
                break
    finally:
        for lid in range(core_start, core_end):
            _set_layer_swa_pass(model.layers[lid], 0)
            _set_layer_swa_mirror(model.layers[lid], ())
            _set_layer_lora_active(model.layers[lid], False)

    assert s_curr is not None and s_pre_curr is not None

    # 3. Optional LoopCD-Hidden contrast & per-token core exit selection before coda layer `core_end` (36).
    if use_per_token_ctrl and exit_state is not None:
        assert row_cd_omega is not None and row_cd_use_first is not None
        coda_in, coda_pre, coda_row_mask = finalize_core_exit(
            exit_state,
            row_cd_omega=row_cd_omega,
            row_cd_use_first=row_cd_use_first,
        )
        if tracker is not None:
            tracker.row_coda_lora_mask[:n_tok].copy_(coda_row_mask)
            coda_row_mask = tracker.row_coda_lora_mask
        coda_lora_on = (not cfg.disable_lora) and (not cfg.zero) and (active_depth > 1 or effective_control)
    else:
        coda_in = s_curr
        coda_pre = s_pre_curr
        if not effective_control and active_depth >= 2 and cfg.cd_omega != 0.0:
            ref = s_prev if cfg.cd_ref == "prev" else s_first
            assert ref is not None
            coda_in = loop_cd(s_curr, ref, cfg.cd_omega)
        coda_lora_on = (not cfg.disable_lora) and (not cfg.zero) and (active_depth > 1 or effective_control)

    # 4. Coda: layers [core_end, end_layer), LoRA active iff (active_depth > 1 or control) and not disable_lora.
    try:
        for lid in range(core_end, end_layer):
            _set_layer_lora_active(
                model.layers[lid],
                coda_lora_on and (lid in bundle.coda_lora),
                row_mask=coda_row_mask if not effective_control else None,
            )
        return model._run_layers(
            range(core_end, end_layer),
            coda_in,
            positions,
            input_ids,
            coda_pre,
            None,
            None,
            None,
            aux_hidden_by_layer,
            engram_hashes,
            engram_mask,
        )
    finally:
        for lid in range(core_end, end_layer):
            _set_layer_lora_active(model.layers[lid], False)


def _install_admission_check(cfg: LoopRuntimeConfig) -> None:
    """Reject invalid per-request loop overrides (`vllm_xargs`) while the engine core takes the request in.

    `EngineCore.preprocess_add_request` sees every request, from the Python and the Rust front end, before it is
    scheduled, and turns a `VLLMValidationError` into an error for that client only. (`SamplingParams` validation would
    not do: the Rust front end skips it, and the engine core reruns it where an exception ends its input thread.)
    """
    try:
        from vllm.v1.engine.core import EngineCore

        orig_preprocess = EngineCore.preprocess_add_request
    except (ImportError, AttributeError) as e:
        logger.warning("dsv41_loop: cannot check loop overrides on admission (%s); invalid ones run as defaults", e)
        return
    if getattr(orig_preprocess, "_dsv41_loop_check", False):
        return
    try:
        from vllm.exceptions import VLLMValidationError as error_cls
    except ImportError:
        error_cls = ValueError

    def preprocess_add_request(self: Any, request: Any) -> Any:
        out = orig_preprocess(self, request)  # first: it keeps the multimodal cache in step with the front end's
        try:
            parse_request_loop_control(
                getattr(getattr(request, "sampling_params", None), "extra_args", None),
                server_max_depth=cfg.depth,
                default_depth=cfg.depth,
                default_cd_omega=cfg.cd_omega,
            )
        except Exception as e:  # whatever the client's value does to the parser, it is that request's error
            raise error_cls(f"invalid loop override: {e}") from e
        return out

    preprocess_add_request._dsv41_loop_check = True
    EngineCore.preprocess_add_request = preprocess_add_request


def _has_sm121_model() -> bool:
    """Whether this vLLM ships the `spark-ds41f` fork's `deepseek_v4_1` package (standard builds have `deepseek_v41`)."""
    name = "vllm.models.deepseek_v4_1.nvidia.model"
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError as e:  # find_spec imports the parent packages, and raises when one is missing
        if e.name and name.startswith(e.name):
            return False
        raise


def register() -> None:
    """vLLM general plugin entry point."""
    global _REGISTERED
    if _REGISTERED:
        return
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None:
        return

    # P2-2 fix: guard NVIDIA CUDA import for non-CUDA/CPU discovery processes.
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        logger.warning("dsv41_loop: non-CUDA platform detected; skipping NVIDIA model patch.")
        return

    _REGISTERED = True
    bundle = load_loop_bundle(
        cfg.loop_dir,
        zero=cfg.zero,
        halt_head_path=cfg.halt_head_path or None,
    )
    effective_control = (bundle.control or cfg.control_t1) and not cfg.disable_lora
    if effective_control and (cfg.depth != 1 or cfg.cd_omega != 0.0 or cfg.phase_gate or cfg.dynamic_depth):
        logger.warning(
            "dsv41_loop: control checkpoint active; clamping runtime to depth=1, cd_omega=0.0, "
            "phase_gate=False, dynamic_depth=False."
        )
        cfg = replace(cfg, depth=1, cd_omega=0.0, phase_gate=False, dynamic_depth=False)
    logger.info(
        "dsv41_loop enabled: dir=%s depth=%d zero=%s cd_omega=%.3f cd_ref=%s "
        "anchor_only=%s control_t1=%s disable_lora=%s phase_gate=%s dynamic_depth=%s "
        "skip_wo_a=%s wo_b_fold=%s halt_head=%s core=[%d,%d) trained_passes=%d scale=%.3f control=%s",
        cfg.loop_dir,
        cfg.depth,
        cfg.zero,
        cfg.cd_omega,
        cfg.cd_ref,
        cfg.anchor_only,
        cfg.control_t1,
        cfg.disable_lora,
        cfg.phase_gate,
        cfg.dynamic_depth,
        cfg.skip_wo_a,
        cfg.wo_b_fold,
        bundle.halt_head is not None,
        bundle.core_start,
        bundle.core_end,
        bundle.passes,
        bundle.lora_scale,
        effective_control,
    )

    # If depth == 1 and not effective_control, model runs bitwise stock; no hooks needed.
    if cfg.depth == 1 and not effective_control:
        logger.info("dsv41_loop depth=1 (stock mode): skipping model patching for bitwise identity.")
        return

    if cfg.dynamic_depth and not cfg.zero and not effective_control:  # as for the PhaseGateTracker hooks
        _install_admission_check(cfg)

    if current_platform.is_device_capability_family(120):
        if _has_sm121_model():
            try:
                from .sm121_tilelang import register_sm121
                register_sm121(cfg, bundle)
                return
            except Exception:
                logger.exception("dsv41_loop: failed while installing SM121 TileLang hooks")
                raise
        logger.info("dsv41_loop: this vLLM has no deepseek_v4_1 (SM121 TileLang) model; using the generic hooks.")

    # P0-5 fix: prevent MegaMoE from fusing shared_experts away before model init.
    import vllm.envs as vllm_envs

    vllm_envs.VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION = True

    import vllm.models.deepseek_v41.nvidia.model as dsv41_mod
    from vllm.model_executor.models.utils import extract_layer_index

    orig_model_init = dsv41_mod.DeepseekV4Model.__init__
    orig_model_forward = dsv41_mod.DeepseekV4Model.forward
    orig_model_load_weights = dsv41_mod.DeepseekV4Model.load_weights
    orig_causal_init = dsv41_mod.DeepseekV41LLMForCausalLM.__init__
    orig_defer_finalize = dsv41_mod.DeepseekV4MoE.defer_finalize
    orig_select_attn_cls = dsv41_mod._select_dsv4_attn_cls

    # Disable sequence parallel for looped execution (matches Inkling2LoopModel).
    dsv41_mod._use_sequence_parallel = lambda _vllm_config: False

    # P0-3 fix: disable specialized_decode at module level BEFORE lazy build!
    if hasattr(dsv41_mod, "specialized_decode_config"):
        dsv41_mod.specialized_decode_config = lambda _vllm_config: None
    if hasattr(dsv41_mod, "records_decode_metadata"):
        dsv41_mod.records_decode_metadata = lambda _vllm_config: False

    # P0-2 fix: prevent `defer_finalize()` from mutating `moe_config` on loop boundary layers!
    boundary_layers = {bundle.core_start - 1, bundle.core_end - 1}

    def patched_defer_finalize(self: Any) -> None:
        if extract_layer_index(self.prefix) in boundary_layers:
            return
        orig_defer_finalize(self)

    dsv41_mod.DeepseekV4MoE.defer_finalize = patched_defer_finalize

    # P0-4 fix: ensure attention subclass uses standard un-interleaved Q and dsv41_o_proj,
    # including GB10 DGX Spark (SM121 compute capability 12.1 -> DeepseekV4FlashInferSM120Attention)!
    def patched_select_attn_cls(vllm_config: Any) -> Any:
        cls = orig_select_attn_cls(vllm_config)
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12:
            sm120_cls = getattr(dsv41_mod, "DeepseekV4FlashInferSM120Attention", None)
            if sm120_cls is not None and cls is not sm120_cls:
                logger.info(
                    "dsv41_loop: SM12x Blackwell detected; selecting %s instead of %s.",
                    sm120_cls.__name__,
                    cls.__name__,
                )
                return sm120_cls
        if cls.__name__ in ("DeepseekV4MegaAttnAttention", "DeepseekV41HopperAttention"):
            logger.info(
                "dsv41_loop: overriding %s -> DeepseekV4FlashMLAAttention for LoRA/loop compatibility.",
                cls.__name__,
            )
            return dsv41_mod.DeepseekV4FlashMLAAttention
        return cls

    dsv41_mod._select_dsv4_attn_cls = patched_select_attn_cls

    def patched_causal_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_causal_init(self, *args, **kwargs)
        self.specialized_decode_config = None
        self.specialized_decode = None
        self.records_decode_metadata = False

    def patched_model_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        require_eager = os.environ.get("DSV41_LOOP_REQUIRE_EAGER", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        comp_cfg = getattr(vllm_config, "compilation_config", None)
        comp_mode = getattr(comp_cfg, "mode", getattr(comp_cfg, "level", 0)) if comp_cfg is not None else 0
        cg_mode = (
            str(getattr(comp_cfg, "cudagraph_mode", "NONE")).split(".")[-1].upper()
            if comp_cfg is not None
            else "NONE"
        )
        if not vllm_config.model_config.enforce_eager:
            if require_eager:
                raise RuntimeError(
                    "dsv41_loop requires --enforce-eager when DSV41_LOOP_REQUIRE_EAGER=1 is set."
                )
            if int(comp_mode) != 0 or cg_mode not in ("NONE", "0", "FULL_DECODE_ONLY", "FULL"):
                raise RuntimeError(
                    f"dsv41_loop requires either --enforce-eager or "
                    f"--compilation-config '{{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}}' "
                    f"(got mode={comp_mode!r}, cudagraph_mode={cg_mode!r}; TorchDynamo/PIECEWISE "
                    f"cannot trace mid-forward per-pass SWA/LoRA state swaps)."
                )
        # P0-6 fix: fail fast instead of silently mutating Worker-only cache_config!
        if getattr(vllm_config.cache_config, "swa_bounded_replay", False):
            raise RuntimeError(
                "dsv41_loop requires --no-swa-bounded-replay on the CLI so EngineCore, "
                "Scheduler, and all Workers agree on SWA KV cache layout."
            )

        orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
        assert self.decoder_replay_layers is None, "decoder_replay_layers must be None for dsv41_loop"

        orig_run_layers = self._run_layers
        self._dsv41_orig_run_layers = orig_run_layers

        def looped_run_layers(
            layer_ids: range,
            hidden_states: Any,
            pos: torch.Tensor,
            in_ids: torch.Tensor | None,
            pre_mix: torch.Tensor | None,
            post_mix: torch.Tensor | None,
            res_mix: torch.Tensor | None,
            residual: torch.Tensor | None,
            aux_hidden_by_layer: dict[int, torch.Tensor],
            engram_hashes: torch.Tensor | None = None,
            engram_mask: torch.Tensor | None = None,
        ) -> Any:
            if (
                not getattr(self, "_dsv41_in_loop_dispatch", False)
                and layer_ids.start == self.start_layer
                and layer_ids.stop == self.end_layer
            ):
                self._dsv41_in_loop_dispatch = True
                try:
                    return run_looped_layers(
                        self,
                        hidden_states=hidden_states,
                        positions=pos,
                        input_ids=in_ids,
                        pre_mix=pre_mix,
                        post_mix=post_mix,
                        res_mix=res_mix,
                        residual=residual,
                        aux_hidden_by_layer=aux_hidden_by_layer,
                        engram_hashes=engram_hashes,
                        engram_mask=engram_mask,
                        cfg=self._dsv41_loop_cfg,
                        bundle=self._dsv41_loop_bundle,
                        device_entries=self._dsv41_loop_entries,
                        boundary_all_reduce_fn=dsv41_mod.boundary_all_reduce,
                        mhc_post_fn=dsv41_mod.mhc_post_tilelang,
                        tracker=getattr(self, "_dsv41_phase_tracker", None),
                        halt_head=getattr(self, "_dsv41_halt_head", None),
                    )
                finally:
                    self._dsv41_in_loop_dispatch = False
            return orig_run_layers(
                layer_ids,
                hidden_states,
                pos,
                in_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                aux_hidden_by_layer,
                engram_hashes,
                engram_mask,
            )

        self._dsv41_in_loop_dispatch = False
        self._run_layers = looped_run_layers

        # P2-1 fix: fail fast before loading 300+ GB weights if PP splits the loop core.
        if self.start_layer > bundle.core_start or self.end_layer < bundle.core_end:
            raise NotImplementedError(
                f"dsv41_loop does not support pipeline parallelism splitting loop core "
                f"[{bundle.core_start}, {bundle.core_end}) across rank layers "
                f"[{self.start_layer}, {self.end_layer})."
            )

        # P2-5 fix: guard EAGLE3 aux capture on boundaries.
        aux_conflict = set(getattr(self, "aux_hidden_state_layers", ())) & {
            bundle.core_start,
            bundle.core_end,
        }
        if aux_conflict:
            raise NotImplementedError(
                f"dsv41_loop does not support aux_hidden_state_layers on loop boundaries: {aux_conflict}"
            )

        # P0-5 fix: fail fast if native MegaMoE is enabled with TP > 1 (needs sequence parallel).
        _, tp_size = _tp_info()
        sample_ffn = self.layers[bundle.core_start].ffn
        if getattr(sample_ffn, "use_native_mega_moe", False) and tp_size > 1:
            raise NotImplementedError(
                "dsv41_loop disables sequence parallel, which is incompatible with native MegaMoE at TP > 1."
            )

        # P1-4 fix: assert candidate_source_layer < core_start so candidate blocks stay immutable across passes.
        cand_src = getattr(self.layers[bundle.core_start].attn, "candidate_source_layer", -1)
        if cand_src >= bundle.core_start:
            raise NotImplementedError(
                f"dsv41_loop requires candidate_source_layer ({cand_src}) < core_start ({bundle.core_start})."
            )

        # Backup guard on boundary layers' defers_finalize
        for b_lid in boundary_layers:
            if self.start_layer <= b_lid < self.end_layer:
                moe = self.layers[b_lid].ffn
                moe.defers_finalize = lambda _n: False  # type: ignore[method-assign]

        model_cfg = getattr(self, "config", getattr(vllm_config.model_config, "hf_config", None))
        if model_cfg is not None:
            m_hidden = getattr(model_cfg, "hidden_size", None)
            if m_hidden is not None and int(m_hidden) != bundle.hidden_size:
                raise ValueError(
                    f"dsv41_loop bundle hidden_size={bundle.hidden_size} != model hidden_size={m_hidden}"
                )
            m_hc = getattr(model_cfg, "hc_mult", None)
            if m_hc is not None and int(m_hc) != bundle.hc_mult:
                raise ValueError(
                    f"dsv41_loop bundle hc_mult={bundle.hc_mult} != model hc_mult={m_hc}"
                )
        total_layers = int(getattr(model_cfg, "num_hidden_layers", self.end_layer))

        bad_core = [lid for lid in bundle.core_lora if not (bundle.core_start <= lid < bundle.core_end)]
        if bad_core:
            raise ValueError(
                f"dsv41_loop core_lora has layer IDs {bad_core} outside [{bundle.core_start}, {bundle.core_end})"
            )
        bad_coda = [lid for lid in bundle.coda_lora if not (bundle.core_end <= lid < total_layers)]
        if bad_coda:
            raise ValueError(
                f"dsv41_loop coda_lora has layer IDs {bad_coda} outside [{bundle.core_end}, {total_layers})"
            )

        # Register per-pass SWA caches on core layers and install LoRA hooks only where LoRA is active.
        for lid in range(bundle.core_start, bundle.core_end):
            _register_pass_swa_caches(
                self.layers[lid].attn, vllm_config.cache_config, cfg.depth
            )
            raw_core = None if (cfg.disable_lora or cfg.zero) else bundle.core_lora.get(lid)
            if raw_core is not None:
                _install_attention_hooks(self.layers[lid].attn)
                _install_shared_expert_hooks(
                    self.layers[lid],
                    expect_shared_lora=raw_core.has_shared_expert_lora(),
                )

        if not cfg.disable_lora and not cfg.zero:
            for lid in range(max(bundle.core_end, self.start_layer), self.end_layer):
                if lid in bundle.coda_lora:
                    _install_attention_hooks(self.layers[lid].attn)
                    raw_coda = bundle.coda_lora[lid]
                    _install_shared_expert_hooks(
                        self.layers[lid],
                        expect_shared_lora=raw_coda.has_shared_expert_lora(),
                    )

        self._dsv41_loop_cfg = cfg
        self._dsv41_loop_bundle = bundle
        self._dsv41_loop_entries: dict[int, WorkspaceEntryWeights] = {}
        self._dsv41_halt_head: HaltHeadWeights | None = None
        self._dsv41_phase_tracker: PhaseGateTracker | None = None
        self._dsv41_step_plan: StepLoopPlan | None = None
        self._dsv41_graph_depth_override: int | None = None
        self._dsv41_loop_weights_bound = False

    def _bind_loop_weights(self: Any) -> None:
        if self._dsv41_loop_weights_bound:
            return
        tp_rank, tp_size = _tp_info()
        sample_layer = self.layers[bundle.core_start]
        device = sample_layer.attn_norm.weight.device

        # P1-2 fix: apply exact `anchor_only_loop` transform (gs=0, a[:D]=0) at bind time!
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
        lora_dtype = (
            torch.float32
            if (cfg.fp32_lora or norm_dt == torch.float16)
            else torch.bfloat16
        )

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
            f"dsv41_loop: bound weights on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={cfg.depth} zero={cfg.zero} cd_omega={cfg.cd_omega:.3f} entries={len(self._dsv41_loop_entries)} "
            f"core={len(bundle.core_lora)} coda={len(bundle.coda_lora)} anchor_only={cfg.anchor_only})"
        )
        logger.info("%s", msg)
        print(f"[{msg}]", flush=True)

    def patched_load_weights(self: Any, weights: Any) -> set[str]:
        loaded = orig_model_load_weights(self, weights)
        _bind_loop_weights(self)
        return loaded

    def patched_model_forward(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        decode_step: Any = None,
    ) -> Any:
        if decode_step is not None:
            raise RuntimeError("dsv41_loop: decode_step must be None (specialized_decode disabled)")
        if not self._dsv41_loop_weights_bound:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "dsv41_loop: loop weights were not bound before CUDA Graph capture; "
                    "ensure load_weights() or eager warmup runs prior to graph capture."
                )
            _bind_loop_weights(self)

        return orig_model_forward(
            self,
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            decode_step=None,
        )

    dsv41_mod.DeepseekV41LLMForCausalLM.__init__ = patched_causal_init
    dsv41_mod.DeepseekV4Model.__init__ = patched_model_init
    dsv41_mod.DeepseekV4Model.load_weights = patched_load_weights
    dsv41_mod.DeepseekV4Model.forward = patched_model_forward

    halt_runtime_active = bundle.halt_head is not None and cfg.halt_threshold > 0.0
    if (cfg.phase_gate or cfg.dynamic_depth or halt_runtime_active) and not cfg.zero and not effective_control:
        _install_hopper_state_and_graph_hooks(cfg, bundle, dsv41_mod)


def _install_hopper_state_and_graph_hooks(cfg: LoopRuntimeConfig, bundle: LoopAdapterBundle, dsv41_mod: Any) -> None:
    """Install `DeepseekV41ModelState` phase/override hooks and dual-depth `ModelCudaGraphManager` dispatch on SM90/SM100."""
    from vllm.models.deepseek_v41.nvidia import model_state as state_mod
    from vllm.v1.worker.gpu import cudagraph_utils as cg_mod
    from .sm121_tilelang import DualDepthCudaGraphDispatcher, prepare_phase_gate_step_from_vllm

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
                m for m in model.modules() if isinstance(m, dsv41_mod.DeepseekV4Model)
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
                tuple(m for m in model.modules() if isinstance(m, dsv41_mod.DeepseekV4Model))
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
                    tr = getattr(m, "_dsv41_phase_tracker", None)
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
    logger.info("dsv41_loop Hopper/Blackwell SM90/SM100 PhaseGate + HaltHead + DualDepthCudaGraph hooks installed.")
