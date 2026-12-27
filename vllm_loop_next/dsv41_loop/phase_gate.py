"""Phase-gated `<think>`-only looping, per-request dynamic depth, and L35 halting support.

Provides zero-GPU-testable, CUDA-graph-compatible runtime state tracking and core-exit
blending for `vllm_loop_next` Upgrades A & C:

  - Upgrade A (Phase-Gated `<think>`-Only Looping):
    Exact `DeepSeek-V4.1-Flash-1214` special token IDs verified from
    `/data/models/DeepSeek-V4.1-Flash-1214/tokenizer.json`:
      * `<think>` = 128821
      * `</think>` = 128822
      * `<｜User｜>` = 128803
      * `<｜end▁of▁sentence｜>` = 1
    Tracks committed per-request phase from accepted-only tokens (immune to rejected
    `DSpark` speculative drafts!) and expands per-row masks into persistent buffers so
    `FULL_DECODE_ONLY` CUDA graphs replay cleanly without re-capture.

  - Upgrade C (Per-Request Dynamic Depth & L35 Halting Head):
    Parses validated per-request overrides from `SamplingParams.extra_args`
    (`loop_depth`, `loop_cd_omega`, `loop_cd_ref`, `loop_phase_gate`,
    `loop_halt_threshold`) and blends per-token core exits / LoopCD / coda LoRA masks
    branchlessly via `torch.where`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .math_ops import HaltHeadWeights, loop_cd_per_token

logger = logging.getLogger("dsv41_loop")

# Verified against `/data/models/DeepSeek-V4.1-Flash-1214/tokenizer.json`
# and `/data/models/DeepSeek-V4.1-Flash-1214-UNCENSORED-FP8/tokenizer.json`.
DSV41_THINK_START_TOKEN_ID: int = 128821  # <think>
DSV41_THINK_END_TOKEN_ID: int = 128822    # </think>
DSV41_USER_TOKEN_ID: int = 128803         # <｜User｜>
DSV41_ASSISTANT_TOKEN_ID: int = 128804    # <｜Assistant｜>
DSV41_EOS_TOKEN_ID: int = 1               # <｜end▁of▁sentence｜>

# Sentinel > 1.0 so `p_halt >= threshold` is always False without host branches.
HALT_DISABLED_THRESHOLD: float = 2.0


@dataclass(frozen=True)
class RequestLoopControl:
    """Validated per-request loop parameters (no server restart required)."""

    depth: int
    cd_omega: float
    cd_ref: str = "prev"
    phase_gate: bool = False
    halt_threshold: float | None = None


def parse_request_loop_control(
    extra_args: Mapping[str, Any] | None,
    *,
    server_max_depth: int,
    default_depth: int,
    default_cd_omega: float,
    default_cd_ref: str = "prev",
    default_phase_gate: bool = False,
    default_halt_threshold: float | None = None,
    allow_dynamic_override: bool = True,
) -> RequestLoopControl:
    """Parse and strictly validate per-request loop overrides from `SamplingParams.extra_args`.

    Recognizes keys either directly in `extra_args` or nested under `extra_args["dsv41_loop"]`:
      - `loop_depth` (int in `[1, server_max_depth]`)
      - `loop_cd_omega` (float in `[0.0, 2.0]`)
      - `loop_cd_ref` (`"prev"` or `"first"`)
      - `loop_phase_gate` (bool)
      - `loop_halt_threshold` (float in `(0.0, 1.0]` or `None` / `<= 0` to disable)
    """
    base = RequestLoopControl(
        depth=default_depth,
        cd_omega=default_cd_omega,
        cd_ref=default_cd_ref,
        phase_gate=default_phase_gate,
        halt_threshold=default_halt_threshold,
    )
    if not allow_dynamic_override or not extra_args:
        return base

    nested = extra_args.get("dsv41_loop")
    src: Mapping[str, Any] = nested if isinstance(nested, Mapping) else extra_args

    depth = base.depth
    if "loop_depth" in src and src["loop_depth"] is not None:
        raw_d = src["loop_depth"]
        if isinstance(raw_d, bool) or not isinstance(raw_d, int):
            raise ValueError(f"loop_depth must be an integer, got {raw_d!r}")
        if raw_d < 1 or raw_d > server_max_depth:
            raise ValueError(
                f"loop_depth={raw_d} out of valid range [1, {server_max_depth}] "
                f"(server started with DSV41_LOOP_DEPTH={server_max_depth})"
            )
        depth = raw_d

    cd_omega = base.cd_omega
    if "loop_cd_omega" in src and src["loop_cd_omega"] is not None:
        raw_w = src["loop_cd_omega"]
        if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
            raise ValueError(f"loop_cd_omega must be numeric, got {raw_w!r}")
        cd_omega = float(raw_w)
        if not (0.0 <= cd_omega <= 2.0):
            raise ValueError(f"loop_cd_omega={cd_omega} out of valid range [0.0, 2.0]")

    cd_ref = base.cd_ref
    if "loop_cd_ref" in src and src["loop_cd_ref"] is not None:
        cd_ref = str(src["loop_cd_ref"]).strip().lower()
        if cd_ref not in ("prev", "first"):
            raise ValueError(f"loop_cd_ref must be 'prev' or 'first', got {cd_ref!r}")

    phase_gate = base.phase_gate
    if "loop_phase_gate" in src and src["loop_phase_gate"] is not None:
        raw_pg = src["loop_phase_gate"]
        if isinstance(raw_pg, bool):
            phase_gate = raw_pg
        elif isinstance(raw_pg, int) and raw_pg in (0, 1):
            phase_gate = bool(raw_pg)
        elif isinstance(raw_pg, str) and raw_pg.strip().lower() in ("0", "1", "true", "false"):
            phase_gate = raw_pg.strip().lower() in ("1", "true")
        else:
            raise ValueError(f"loop_phase_gate must be bool, got {raw_pg!r}")

    halt_threshold = base.halt_threshold
    if "loop_halt_threshold" in src:
        raw_ht = src["loop_halt_threshold"]
        if raw_ht is None:
            halt_threshold = None
        elif isinstance(raw_ht, bool) or not isinstance(raw_ht, (int, float)):
            raise ValueError(f"loop_halt_threshold must be float or None, got {raw_ht!r}")
        else:
            ht = float(raw_ht)
            if ht <= 0.0:
                halt_threshold = None
            elif not ht <= 1.0:  # also NaN
                raise ValueError(f"loop_halt_threshold={ht} must be in (0.0, 1.0] or <=0/None")
            else:
                halt_threshold = ht

    return RequestLoopControl(
        depth=depth,
        cd_omega=cd_omega,
        cd_ref=cd_ref,
        phase_gate=phase_gate,
        halt_threshold=halt_threshold,
    )


def advance_think_phase(
    token_ids: Sequence[int] | np.ndarray,
    initial_in_think: bool = False,
    *,
    think_start_id: int = DSV41_THINK_START_TOKEN_ID,
    think_end_id: int = DSV41_THINK_END_TOKEN_ID,
    reset_ids: tuple[int, ...] = (DSV41_USER_TOKEN_ID, DSV41_EOS_TOKEN_ID),
) -> tuple[bool, list[bool]]:
    """Advance the 2-state `<think>` automaton left-to-right over `token_ids`.

    Semantics are inclusive of `token_ids[i]` because row `i` predicts token `i + 1`:
      - When `token_ids[i] == <think>` (128821), row `i` predicts the FIRST reasoning
        token -> `row_in_think[i] = True`.
      - When `token_ids[i] == </think>` (128822), row `i` predicts the FIRST post-think
        answer/code/tool token -> `row_in_think[i] = False`.
      - `<｜User｜>` (128803) and `<｜end▁of▁sentence｜>` (1) also reset to `False`.

    Returns `(final_in_think, per_token_in_think)`.
    """
    state = bool(initial_in_think)
    per_token: list[bool] = []
    for raw_tid in token_ids:
        tid = int(raw_tid)
        if tid == think_start_id:
            state = True
        elif tid == think_end_id or tid in reset_ids:
            state = False
        per_token.append(state)
    return state, per_token


@dataclass(frozen=True)
class StepLoopPlan:
    """Host-computed step dispatch plan (computed over `<= max_num_seqs` requests, zero GPU sync)."""

    step_max_depth: int
    all_t1_bypass: bool
    is_mixed_batch: bool
    needs_swa_mirror: bool
    num_tokens: int
    num_tokens_padded: int
    any_halt_active: bool = False


def resolve_tracker_max_tokens(state_obj: Any, vllm_config: Any) -> int:
    """Compute a safe upper-bound token capacity before CUDA graph capture so persistent
    `PhaseGateTracker.row_*` tensors never reallocate after graph capture."""
    cands = [
        8192,
        int(getattr(state_obj, "max_num_tokens", 0) or 0),
        int(getattr(getattr(vllm_config, "scheduler_config", None), "max_num_batched_tokens", 0) or 0),
        int(getattr(getattr(vllm_config, "model_config", None), "max_model_len", 0) or 0),
    ]
    return max(cands) + 1024


@dataclass
class _ReqPhaseRecord:
    req_id: str
    req_idx: int
    control: RequestLoopControl
    committed_in_think: bool = False
    committed_len: int = 0
    prefill_tokens: np.ndarray | None = None
    prompt_len: int = 0
    prompt_end_in_think: bool = False
    # Safe checkpoint strictly behind any speculative/async overshoot window.
    safe_ckpt_len: int = 0
    safe_ckpt_in_think: bool = False


def get_host_token_table(all_token_ids: Any) -> np.ndarray | None:
    """Resolve the host-readable 2D numpy token history from vLLM's `RequestState.all_token_ids`.

    In `spark-ds41f` (`vllm/v1/worker/gpu/states.py:36`, `buffer_utils.py:131-162`),
    `all_token_ids` is a `StagedWriteTensor(..., uva_instead_of_gpu=True)` whose pinned
    host numpy view lives at `._uva_buf.np` (NOT `.np`). Falls back cleanly to `.np`
    (`UvaBackedTensor`) or `.cpu` for unit tests and alternate builds.
    """
    if all_token_ids is None:
        return None
    uva_buf = getattr(all_token_ids, "_uva_buf", None)
    if uva_buf is not None:
        arr = getattr(uva_buf, "np", None)
        if arr is not None:
            return arr
    arr = getattr(all_token_ids, "np", None)
    if arr is not None:
        return arr
    cpu_t = getattr(all_token_ids, "cpu", None)
    if isinstance(cpu_t, torch.Tensor):
        return cpu_t.numpy()
    if isinstance(all_token_ids, np.ndarray):
        return all_token_ids
    return None


def _scan_phase_fast(
    tokens: Sequence[int] | np.ndarray,
    initial_in_think: bool,
    *,
    think_start_id: int,
    think_end_id: int,
    reset_ids: tuple[int, ...] = (DSV41_USER_TOKEN_ID, DSV41_EOS_TOKEN_ID),
) -> bool:
    """Fast vectorized O(N) final-state scan for the reset-to-constant `<think>` automaton."""
    if len(tokens) == 0:
        return bool(initial_in_think)
    if isinstance(tokens, np.ndarray):
        mask = (tokens == think_start_id) | (tokens == think_end_id)
        for rid in reset_ids:
            mask |= tokens == rid
        hits = np.flatnonzero(mask)
        if hits.size == 0:
            return bool(initial_in_think)
        return int(tokens[hits[-1]]) == think_start_id
    state, _ = advance_think_phase(
        tokens,
        initial_in_think=initial_in_think,
        think_start_id=think_start_id,
        think_end_id=think_end_id,
        reset_ids=reset_ids,
    )
    return state


class PhaseGateTracker:
    """CUDA-graph-safe per-request & per-token phase + dynamic depth tracker.

    Mirrors `DeepseekV41ModelState`'s `steering.rows` design (`model_state.py:473-507`):
    persistent `[max_num_tokens]` buffers are allocated once on `device` and overwritten
    in place in `prepare_step(...)` before every eager step or `FULL_DECODE_ONLY` CUDA
    graph replay.

    SWA cache safety invariant:
      * On mixed batches (`all_t1_bypass=False`), all passes `0 .. step_max_depth - 1`
        execute across the full batch so every SWA pass cache slot receives valid writes,
        while `compute_core_exit_state` + `row_coda_lora_mask` keep `T=1` (post-`</think>`
        or `loop_depth=1`) tokens bit-identical to unlooped `T=1`.
      * On homogeneous `step_max_depth < server_max_depth` steps (especially `all_t1_bypass=True`
        post-`</think>` coding/tool generation!), `needs_swa_mirror=True` instructs core layers
        to mirror their `p=0` SWA KV write into `pass_swa_caches[step_max_depth - 1 ..]` so
        no uninitialized SWA holes ever exist even across multi-turn prefix-cache hits.
    """

    def __init__(
        self,
        *,
        max_num_tokens: int,
        server_max_depth: int,
        default_cd_omega: float = 0.0,
        default_cd_ref: str = "prev",
        default_phase_gate: bool = False,
        default_halt_threshold: float | None = None,
        prefill_mode: str = "loop",
        swa_mirror: bool = True,
        allow_dynamic_override: bool = False,
        think_start_id: int = DSV41_THINK_START_TOKEN_ID,
        think_end_id: int = DSV41_THINK_END_TOKEN_ID,
        device: torch.device | str = "cpu",
    ) -> None:
        if prefill_mode not in ("loop", "t1", "token"):
            raise ValueError(f"prefill_mode must be 'loop', 't1', or 'token', got {prefill_mode!r}")
        if server_max_depth < 1:
            raise ValueError(f"server_max_depth must be >= 1, got {server_max_depth}")

        self.max_num_tokens = int(max_num_tokens)
        self.server_max_depth = int(server_max_depth)
        self.default_cd_omega = float(default_cd_omega)
        self.default_cd_ref = default_cd_ref
        self.default_phase_gate = bool(default_phase_gate)
        self.default_halt_threshold = default_halt_threshold
        self.prefill_mode = prefill_mode
        self.swa_mirror = bool(swa_mirror)
        self.allow_dynamic_override = bool(allow_dynamic_override)
        self.think_start_id = int(think_start_id)
        self.think_end_id = int(think_end_id)
        self.device = torch.device(device)

        self._reqs: dict[str, _ReqPhaseRecord] = {}
        self.last_plan: StepLoopPlan | None = None
        self._graphs_captured: bool = False

        # Persistent buffers captured once by CUDA graphs and refilled in place on replay.
        self.row_in_think = torch.ones(self.max_num_tokens, dtype=torch.bool, device=self.device)
        self.row_target_depth = torch.full(
            (self.max_num_tokens,), self.server_max_depth, dtype=torch.int32, device=self.device
        )
        self.row_cd_omega = torch.full(
            (self.max_num_tokens,), self.default_cd_omega, dtype=torch.float32, device=self.device
        )
        self.row_cd_use_first = torch.full(
            (self.max_num_tokens,),
            self.default_cd_ref == "first",
            dtype=torch.bool,
            device=self.device,
        )
        init_ht = (
            HALT_DISABLED_THRESHOLD
            if self.default_halt_threshold is None
            else float(self.default_halt_threshold)
        )
        self.row_halt_threshold = torch.full(
            (self.max_num_tokens,), init_ht, dtype=torch.float32, device=self.device
        )
        self.row_coda_lora_mask = torch.ones(
            self.max_num_tokens, dtype=torch.float32, device=self.device
        )

    def mark_graphs_captured(self) -> None:
        """Freeze persistent buffer addresses once CUDA graphs have captured pointers to `row_*`."""
        self._graphs_captured = True

    def _ensure_capacity(self, num_tokens: int) -> None:
        if num_tokens <= self.max_num_tokens:
            return
        if self._graphs_captured:
            raise RuntimeError(
                f"dsv41_loop PhaseGateTracker received num_tokens={num_tokens} > captured buffer "
                f"capacity max_num_tokens={self.max_num_tokens} after CUDA graph capture; "
                f"reallocating would invalidate captured graph pointers."
            )
        self.max_num_tokens = max(num_tokens, self.max_num_tokens * 2)
        self.row_in_think = torch.ones(self.max_num_tokens, dtype=torch.bool, device=self.device)
        self.row_target_depth = torch.full(
            (self.max_num_tokens,), self.server_max_depth, dtype=torch.int32, device=self.device
        )
        self.row_cd_omega = torch.full(
            (self.max_num_tokens,), self.default_cd_omega, dtype=torch.float32, device=self.device
        )
        self.row_cd_use_first = torch.full(
            (self.max_num_tokens,),
            self.default_cd_ref == "first",
            dtype=torch.bool,
            device=self.device,
        )
        init_ht = (
            HALT_DISABLED_THRESHOLD
            if self.default_halt_threshold is None
            else float(self.default_halt_threshold)
        )
        self.row_halt_threshold = torch.full(
            (self.max_num_tokens,), init_ht, dtype=torch.float32, device=self.device
        )
        self.row_coda_lora_mask = torch.ones(
            self.max_num_tokens, dtype=torch.float32, device=self.device
        )

    def add_request(
        self,
        req_id: str,
        req_idx: int,
        *,
        prefill_token_ids: Sequence[int] | np.ndarray | None = None,
        num_computed_tokens: int = 0,
        extra_args: Mapping[str, Any] | None = None,
    ) -> RequestLoopControl:
        """Register a new request and initialize committed `<think>` phase up to `num_computed_tokens`."""
        ctrl = parse_request_loop_control(
            extra_args,
            server_max_depth=self.server_max_depth,
            default_depth=self.server_max_depth,
            default_cd_omega=self.default_cd_omega,
            default_cd_ref=self.default_cd_ref,
            default_phase_gate=self.default_phase_gate,
            default_halt_threshold=self.default_halt_threshold,
            allow_dynamic_override=self.allow_dynamic_override,
        )
        tokens_arr = (
            np.asarray(prefill_token_ids, dtype=np.int32)
            if prefill_token_ids is not None
            else None
        )
        committed_in_think = False
        committed_len = 0
        prompt_end_in_think = False
        if tokens_arr is not None:
            prompt_end_in_think = _scan_phase_fast(
                tokens_arr,
                initial_in_think=False,
                think_start_id=self.think_start_id,
                think_end_id=self.think_end_id,
            )
            if num_computed_tokens > 0:
                prefix_end = min(int(num_computed_tokens), len(tokens_arr))
                committed_in_think = _scan_phase_fast(
                    tokens_arr[:prefix_end],
                    initial_in_think=False,
                    think_start_id=self.think_start_id,
                    think_end_id=self.think_end_id,
                )
                committed_len = prefix_end

        self._reqs[req_id] = _ReqPhaseRecord(
            req_id=req_id,
            req_idx=int(req_idx),
            control=ctrl,
            committed_in_think=committed_in_think,
            committed_len=committed_len,
            prefill_tokens=tokens_arr,
            prompt_len=0 if tokens_arr is None else len(tokens_arr),
            prompt_end_in_think=prompt_end_in_think,
            safe_ckpt_len=committed_len,
            safe_ckpt_in_think=committed_in_think,
        )
        return ctrl

    def remove_request(self, req_id: str) -> None:
        self._reqs.pop(req_id, None)

    def get_request_state(self, req_id: str) -> tuple[bool, int, RequestLoopControl] | None:
        rec = self._reqs.get(req_id)
        if rec is None:
            return None
        return rec.committed_in_think, rec.committed_len, rec.control

    def commit_tokens(self, req_id: str, accepted_token_ids: Sequence[int] | np.ndarray) -> bool:
        """Advance committed `<think>` phase strictly from accepted-only tokens.

        Calling this only on verified/accepted tokens guarantees that a rejected
        `DSpark` draft `</think>` (128822) NEVER corrupts `committed_in_think`.
        """
        rec = self._reqs.get(req_id)
        if rec is None:
            return False
        if len(accepted_token_ids) == 0:
            return rec.committed_in_think
        rec.committed_in_think, _ = advance_think_phase(
            accepted_token_ids,
            initial_in_think=rec.committed_in_think,
            think_start_id=self.think_start_id,
            think_end_id=self.think_end_id,
        )
        rec.committed_len += len(accepted_token_ids)
        return rec.committed_in_think

    def sync_committed_from_history(
        self,
        req_id: str,
        all_token_ids_row: Sequence[int] | np.ndarray | torch.Tensor,
        num_computed_tokens: int,
        *,
        optimistic_lag: int = 0,
        rewind_window: int = 16,
    ) -> bool:
        """Rewind-safe sync of `committed_in_think` from host UVA `all_token_ids[req_idx]`.

        Handles two real vLLM v2 `--async-scheduling` + `DSpark` hazards (`states.py:63-64`,
        `mamba_hybrid.py:256`):
          1. **Optimistic overshoot / reused slot guard:** `num_computed_tokens_np` can lead
             actual GPU `post_update` by up to `optimistic_lag` tokens (`1 + num_drafts`),
             so decode reads are clamped to `safe_target = max(prompt_len, target - optimistic_lag)`
             when `target >= prompt_len` (preventing reads of unwritten zeros or stale tokens
             from a prior request that freed `req_idx`).
          2. **Non-monotonic retraction / rewind:** If `safe_target < rec.committed_len` (e.g.
             after rejected `DSpark` drafts or preemption) OR within `rewind_window` of recent
             speculative writes, rescans cleanly from a guaranteed-safe checkpoint (or
             `prompt_len` / `0`) in O(N) C-speed numpy (`< 5 us`) so a retracted draft
             `</think>` can NEVER leave `committed_in_think` stuck!
        """
        rec = self._reqs.get(req_id)
        if rec is None:
            return False

        raw_target = max(0, int(num_computed_tokens))
        lag = max(0, int(optimistic_lag))
        if raw_target >= rec.prompt_len:
            safe_target = max(rec.prompt_len, raw_target - lag)
        else:
            safe_target = raw_target

        # Prefill region is immutable: if still within prompt, use `rec.prefill_tokens` directly.
        if rec.prefill_tokens is not None and safe_target <= rec.prompt_len:
            if safe_target == rec.prompt_len:
                rec.committed_in_think = rec.prompt_end_in_think
            else:
                rec.committed_in_think = _scan_phase_fast(
                    rec.prefill_tokens[:safe_target],
                    initial_in_think=False,
                    think_start_id=self.think_start_id,
                    think_end_id=self.think_end_id,
                )
            rec.committed_len = safe_target
            rec.safe_ckpt_len = safe_target
            rec.safe_ckpt_in_think = rec.committed_in_think
            return rec.committed_in_think

        row_arr: np.ndarray | Sequence[int]
        if isinstance(all_token_ids_row, torch.Tensor):
            row_arr = all_token_ids_row[:safe_target].detach().cpu().numpy()
        else:
            row_arr = all_token_ids_row

        # Choose a guaranteed-valid rescan base <= safe_target.
        # On retraction (`safe_target < rec.committed_len`) or when decode tokens may have
        # shifted after draft rejection, rescan from `safe_ckpt_len` (if <= safe_target)
        # or `prompt_len` (using exact `prompt_end_in_think`), else from 0.
        if (
            safe_target >= rec.committed_len
            and rec.committed_len >= rec.prompt_len
            and lag == 0
            and rewind_window <= 0
        ):
            base_len = rec.committed_len
            base_state = rec.committed_in_think
        elif rec.safe_ckpt_len <= safe_target and rec.safe_ckpt_len >= rec.prompt_len:
            base_len = rec.safe_ckpt_len
            base_state = rec.safe_ckpt_in_think
        elif rec.prefill_tokens is not None and safe_target >= rec.prompt_len:
            base_len = rec.prompt_len
            base_state = rec.prompt_end_in_think
        else:
            base_len = 0
            base_state = False

        rec.committed_in_think = _scan_phase_fast(
            row_arr[base_len:safe_target],
            initial_in_think=base_state,
            think_start_id=self.think_start_id,
            think_end_id=self.think_end_id,
        )
        rec.committed_len = safe_target

        # Advance safe checkpoint strictly behind `safe_target - rewind_window` so future
        # retractions never lose a valid checkpoint and scans stay tiny.
        new_ckpt = max(rec.prompt_len, safe_target - max(0, int(rewind_window)))
        if new_ckpt > rec.safe_ckpt_len and new_ckpt <= safe_target:
            ckpt_base = rec.safe_ckpt_len if rec.safe_ckpt_len >= rec.prompt_len else rec.prompt_len
            ckpt_state = (
                rec.safe_ckpt_in_think if rec.safe_ckpt_len >= rec.prompt_len else rec.prompt_end_in_think
            )
            rec.safe_ckpt_in_think = _scan_phase_fast(
                row_arr[ckpt_base:new_ckpt],
                initial_in_think=ckpt_state,
                think_start_id=self.think_start_id,
                think_end_id=self.think_end_id,
            )
            rec.safe_ckpt_len = new_ckpt
        elif safe_target < rec.safe_ckpt_len:
            rec.safe_ckpt_len = rec.prompt_len if safe_target >= rec.prompt_len else 0
            rec.safe_ckpt_in_think = rec.prompt_end_in_think if safe_target >= rec.prompt_len else False

        return rec.committed_in_think

    def prepare_dummy_step(self, num_tokens: int, *, depth_override: int | None = None) -> StepLoopPlan:
        """Populate persistent buffers cleanly for CUDA graph warmup/capture."""
        self._ensure_capacity(num_tokens)
        d = self.server_max_depth if depth_override is None else int(depth_override)
        self.row_in_think[:num_tokens].fill_(d > 1)
        self.row_target_depth[:num_tokens].fill_(d)
        self.row_cd_omega[:num_tokens].fill_(0.0 if d <= 1 else self.default_cd_omega)
        self.row_cd_use_first[:num_tokens].fill_(self.default_cd_ref == "first")
        init_ht = (
            HALT_DISABLED_THRESHOLD
            if self.default_halt_threshold is None
            else float(self.default_halt_threshold)
        )
        self.row_halt_threshold[:num_tokens].fill_(init_ht)
        self.row_coda_lora_mask[:num_tokens].fill_(1.0 if d > 1 else 0.0)
        any_halt = bool(
            d >= 2
            and (
                self.allow_dynamic_override
                or (
                    self.default_halt_threshold is not None
                    and float(self.default_halt_threshold) > 0.0
                )
            )
        )
        plan = StepLoopPlan(
            step_max_depth=d,
            all_t1_bypass=(d <= 1),
            is_mixed_batch=False,
            needs_swa_mirror=(self.swa_mirror and d < self.server_max_depth),
            num_tokens=num_tokens,
            num_tokens_padded=num_tokens,
            any_halt_active=any_halt,
        )
        self.last_plan = plan
        return plan

    def prepare_step(
        self,
        *,
        req_ids: Sequence[str],
        query_start_loc: Sequence[int] | np.ndarray,
        step_token_ids: Sequence[int] | np.ndarray | torch.Tensor | None,
        is_prefilling: Sequence[bool] | np.ndarray | None = None,
        num_tokens_padded: int | None = None,
        committed_history_by_req: Mapping[str, tuple[Any, int]] | None = None,
        num_computed_prefill_tokens: Sequence[int] | np.ndarray | None = None,
        num_draft_tokens_per_req: Sequence[int] | np.ndarray | None = None,
        async_spec_lag_extra: int = 1,
    ) -> StepLoopPlan:
        """Compute `StepLoopPlan` and update persistent per-token buffers in place."""
        num_reqs = len(req_ids)
        num_tokens = int(query_start_loc[num_reqs]) if num_reqs > 0 else 0
        padded = max(num_tokens, int(num_tokens_padded or num_tokens))
        self._ensure_capacity(padded)

        if step_token_ids is None:
            step_ids_list: list[int] | None = None
        elif isinstance(step_token_ids, torch.Tensor):
            step_ids_list = step_token_ids[:num_tokens].detach().cpu().tolist()
        else:
            step_ids_list = [int(x) for x in step_token_ids[:num_tokens]]

        in_think_host = [False] * padded
        depth_host = [1] * padded
        omega_host = [0.0] * padded
        use_first_host = [self.default_cd_ref == "first"] * padded
        halt_thr_host = [HALT_DISABLED_THRESHOLD] * padded

        step_max_depth = 1
        step_min_depth = self.server_max_depth
        any_phase_gated = False
        any_halt_active = False

        for r, req_id in enumerate(req_ids):
            q0 = int(query_start_loc[r])
            q1 = int(query_start_loc[r + 1])
            q_len = q1 - q0
            rec = self._reqs.get(req_id)
            if is_prefilling is not None:
                req_prefill = bool(is_prefilling[r])
            elif step_ids_list is None and rec is not None and rec.prompt_len > 0:
                if num_computed_prefill_tokens is not None:
                    comp_pre = int(num_computed_prefill_tokens[r])
                elif committed_history_by_req is not None and req_id in committed_history_by_req:
                    comp_pre = int(committed_history_by_req[req_id][1])
                else:
                    comp_pre = rec.committed_len
                req_prefill = comp_pre < rec.prompt_len
            else:
                req_prefill = False
            if num_draft_tokens_per_req is not None:
                n_draft = max(0, int(num_draft_tokens_per_req[r]))
            elif not req_prefill:
                n_draft = max(0, q_len - 1)
            else:
                n_draft = 0
            # Apply conservative 1-step async lag on ALL decode steps (even when n_draft == 0)
            # so `--async-scheduling` optimistic `num_computed_tokens_np` never reads stale/unwritten UVA slots!
            opt_lag = (n_draft + max(0, int(async_spec_lag_extra))) if not req_prefill else 0

            if rec is None:
                ctrl = RequestLoopControl(
                    depth=self.server_max_depth,
                    cd_omega=self.default_cd_omega,
                    cd_ref=self.default_cd_ref,
                    phase_gate=self.default_phase_gate,
                    halt_threshold=self.default_halt_threshold,
                )
                committed_think = False
            else:
                if committed_history_by_req is not None and req_id in committed_history_by_req:
                    hist_row, n_comp = committed_history_by_req[req_id]
                    self.sync_committed_from_history(
                        req_id,
                        hist_row,
                        n_comp,
                        optimistic_lag=opt_lag,
                        rewind_window=max(16, opt_lag * 2),
                    )
                elif (
                    not req_prefill
                    and rec.prefill_tokens is not None
                    and rec.committed_len < rec.prompt_len
                ):
                    # Prefill finished before decode step 1: ensure prompt end phase is committed!
                    rec.committed_in_think = rec.prompt_end_in_think
                    rec.committed_len = rec.prompt_len
                    rec.safe_ckpt_len = rec.prompt_len
                    rec.safe_ckpt_in_think = rec.prompt_end_in_think
                ctrl = rec.control
                committed_think = rec.committed_in_think

            if ctrl.phase_gate:
                any_phase_gated = True

            if step_ids_list is not None:
                _, row_phases = advance_think_phase(
                    step_ids_list[q0:q1],
                    initial_in_think=committed_think,
                    think_start_id=self.think_start_id,
                    think_end_id=self.think_end_id,
                )
            elif req_prefill and rec is not None and rec.prefill_tokens is not None:
                # Live vLLM v2 InputBatch has GPU-only `input_ids`: slice exact chunk from CPU `rec.prefill_tokens`!
                p_start = (
                    int(num_computed_prefill_tokens[r])
                    if num_computed_prefill_tokens is not None
                    else rec.committed_len
                )
                p_start = max(0, min(p_start, rec.prompt_len))
                p_stop = min(p_start + q_len, rec.prompt_len)
                pre_chunk_state = _scan_phase_fast(
                    rec.prefill_tokens[:p_start],
                    initial_in_think=False,
                    think_start_id=self.think_start_id,
                    think_end_id=self.think_end_id,
                )
                chunk_end_state, chunk_phases = advance_think_phase(
                    rec.prefill_tokens[p_start:p_stop],
                    initial_in_think=pre_chunk_state,
                    think_start_id=self.think_start_id,
                    think_end_id=self.think_end_id,
                )
                if len(chunk_phases) < q_len:
                    chunk_phases.extend([chunk_end_state] * (q_len - len(chunk_phases)))
                row_phases = chunk_phases
                # Advance committed prefill progress so next chunk / decode step 1 starts exact.
                rec.committed_in_think = chunk_end_state
                rec.committed_len = p_stop
                rec.safe_ckpt_len = p_stop
                rec.safe_ckpt_in_think = chunk_end_state
            else:
                row_phases = [committed_think] * q_len

            req_ht = (
                HALT_DISABLED_THRESHOLD
                if ctrl.halt_threshold is None
                else float(ctrl.halt_threshold)
            )
            req_has_halt = ctrl.halt_threshold is not None and float(ctrl.halt_threshold) > 0.0
            req_use_first = ctrl.cd_ref == "first"

            for local_i, row_idx in enumerate(range(q0, q1)):
                in_t = row_phases[local_i]
                if not ctrl.phase_gate:
                    eff_depth = ctrl.depth
                elif req_prefill and self.prefill_mode == "loop":
                    # Preserve full prompt-tail pass1/pass2 SWA parity during prefill.
                    eff_depth = ctrl.depth
                elif req_prefill and self.prefill_mode == "t1":
                    eff_depth = 1
                else:
                    eff_depth = ctrl.depth if in_t else 1

                in_think_host[row_idx] = in_t
                depth_host[row_idx] = eff_depth
                omega_host[row_idx] = ctrl.cd_omega if eff_depth >= 2 else 0.0
                use_first_host[row_idx] = req_use_first
                halt_thr_host[row_idx] = req_ht if eff_depth >= 2 else HALT_DISABLED_THRESHOLD
                if eff_depth >= 2 and req_has_halt:
                    any_halt_active = True
                if eff_depth > step_max_depth:
                    step_max_depth = eff_depth
                if eff_depth < step_min_depth:
                    step_min_depth = eff_depth

        if num_tokens == 0:
            step_min_depth = 1

        all_t1 = step_max_depth <= 1

        # Update persistent buffers in place (zero reallocation, CUDA-graph replay safe).
        if padded > 0:
            if all_t1:
                # Homogeneous T=1 fast path: avoid 6 host tensor allocations & H2D copies!
                if any(in_think_host):
                    self.row_in_think[:padded].copy_(
                        torch.tensor(in_think_host, dtype=torch.bool, device=self.device)
                    )
                else:
                    self.row_in_think[:padded].fill_(False)
                self.row_target_depth[:padded].fill_(1)
                self.row_cd_omega[:padded].fill_(0.0)
                first0 = use_first_host[0]
                if all(x == first0 for x in use_first_host):
                    self.row_cd_use_first[:padded].fill_(first0)
                else:
                    self.row_cd_use_first[:padded].copy_(
                        torch.tensor(use_first_host, dtype=torch.bool, device=self.device)
                    )
                self.row_halt_threshold[:padded].fill_(HALT_DISABLED_THRESHOLD)
                self.row_coda_lora_mask[:padded].fill_(0.0)
            else:
                self.row_in_think[:padded].copy_(
                    torch.tensor(in_think_host, dtype=torch.bool, device=self.device)
                )
                self.row_target_depth[:padded].copy_(
                    torch.tensor(depth_host, dtype=torch.int32, device=self.device)
                )
                self.row_cd_omega[:padded].copy_(
                    torch.tensor(omega_host, dtype=torch.float32, device=self.device)
                )
                self.row_cd_use_first[:padded].copy_(
                    torch.tensor(use_first_host, dtype=torch.bool, device=self.device)
                )
                self.row_halt_threshold[:padded].copy_(
                    torch.tensor(halt_thr_host, dtype=torch.float32, device=self.device)
                )
                self.row_coda_lora_mask[:padded].copy_(
                    (self.row_target_depth[:padded] > 1).to(torch.float32)
                )

        is_mixed = (not all_t1) and (
            step_min_depth < step_max_depth
            or any_phase_gated
            or self.allow_dynamic_override
        )
        plan = StepLoopPlan(
            step_max_depth=step_max_depth,
            all_t1_bypass=all_t1,
            is_mixed_batch=is_mixed,
            needs_swa_mirror=(self.swa_mirror and step_max_depth < self.server_max_depth),
            num_tokens=num_tokens,
            num_tokens_padded=padded,
            any_halt_active=any_halt_active,
        )
        self.last_plan = plan
        return plan


def track_new_request(tracker: PhaseGateTracker, req_index: int, new_req_data: Any) -> None:
    """Register a scheduled request with the tracker inside the GPU worker; never raises on bad overrides.

    `plugin._install_admission_check` rejects bad overrides before they are scheduled. A worker exception is fatal for
    the whole engine, so whatever still gets here (a vLLM build without that hook) runs with the server defaults.
    """
    sampling = getattr(new_req_data, "sampling_params", None)
    prefill_ids = getattr(new_req_data, "prefill_token_ids", None)
    if prefill_ids is None:
        prefill_ids = getattr(new_req_data, "prompt_token_ids", None)
    kwargs: dict[str, Any] = {
        "prefill_token_ids": prefill_ids,
        "num_computed_tokens": int(getattr(new_req_data, "num_computed_tokens", 0)),
    }
    try:
        tracker.add_request(
            new_req_data.req_id, req_index, extra_args=getattr(sampling, "extra_args", None), **kwargs
        )
    except Exception as e:  # not only ValueError: a number no float holds, a value too deep to print, ...
        logger.error(
            "dsv41_loop: request %s has an invalid loop override (%s); using the server defaults",
            new_req_data.req_id,
            e,
        )
        tracker.add_request(new_req_data.req_id, req_index, **kwargs)


@dataclass
class CoreExitState:
    """Running per-token selection state across recurrent core passes `p = 0 .. active_depth - 1`."""

    out_s: torch.Tensor        # [T, hc, D] selected core exit hidden state
    out_pre: torch.Tensor      # [T, hc] selected core exit pre_mix
    out_ref_prev: torch.Tensor # [T, hc, D] s_{d-2} for LoopCD cd_ref="prev"
    s_first: torch.Tensor      # [T, hc, D] s_0 for LoopCD cd_ref="first"
    out_depth: torch.Tensor    # [T] int32 actual passes completed per token (1..active_depth)
    halted: torch.Tensor       # [T] bool tokens frozen (by target_depth or halt_head)


def update_core_exit_state(
    state: CoreExitState | None,
    *,
    pass_idx: int,
    s_next: torch.Tensor,
    s_pre_next: torch.Tensor,
    row_target_depth: torch.Tensor,
    halt_head: HaltHeadWeights | None = None,
    row_halt_threshold: torch.Tensor | None = None,
) -> CoreExitState:
    """Branchlessly update per-token core exit state after core pass `pass_idx`.

    100% CUDA-graph-capture-safe (zero `.item()`, zero data-dependent control flow):
      - Pass 0 initializes every token with `(s_0, pre_0, depth=1)`.
      - Pass `p >= 1` updates ONLY non-halted tokens (`~state.halted`) and records
        their previous pass `state.out_s` into `out_ref_prev`.
      - After pass `p`, a token becomes halted iff:
          `pass_idx + 1 >= row_target_depth[t]` OR
          (`halt_head` is present AND `pass_idx + 1 >= halt_head.min_depth` AND
           `halt_head.halt_probs(s_next, s_pre_next, pass_idx=p) >= row_halt_threshold[t]`).
    """
    n_tok = s_next.shape[0]
    target_d = row_target_depth[:n_tok].to(device=s_next.device)

    if state is None or pass_idx == 0:
        out_s = s_next
        out_pre = s_pre_next
        out_ref_prev = s_next
        s_first = s_next
        out_depth = torch.ones((n_tok,), dtype=torch.int32, device=s_next.device)
        halted = target_d <= 1
    else:
        active = ~state.halted  # [T] bool
        active_3d = active.view(-1, 1, 1)
        active_2d = active.view(-1, 1)
        out_ref_prev = torch.where(active_3d, state.out_s, state.out_ref_prev)
        out_s = torch.where(active_3d, s_next, state.out_s)
        out_pre = torch.where(active_2d, s_pre_next, state.out_pre)
        s_first = state.s_first
        out_depth = torch.where(
            active,
            torch.full_like(state.out_depth, pass_idx + 1),
            state.out_depth,
        )
        halted = state.halted | (target_d <= (pass_idx + 1))

    if halt_head is not None and row_halt_threshold is not None and (pass_idx + 1) >= halt_head.min_depth:
        thr = row_halt_threshold[:n_tok].to(device=s_next.device, dtype=torch.float32)
        probs = halt_head.halt_probs(s_next, s_pre_next, pass_idx=pass_idx)
        halted = halted | (probs >= thr)

    return CoreExitState(
        out_s=out_s,
        out_pre=out_pre,
        out_ref_prev=out_ref_prev,
        s_first=s_first,
        out_depth=out_depth,
        halted=halted,
    )


def finalize_core_exit(
    state: CoreExitState,
    *,
    row_cd_omega: torch.Tensor,
    row_cd_use_first: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply per-token LoopCD and compute per-token coda LoRA mask (`1.0` iff `depth >= 2`).

    Returns `(coda_in, coda_pre, coda_lora_mask)` where tokens that exited at `depth == 1`
    receive bitwise-identical `s_first` (zero LoopCD) and `coda_lora_mask == 0.0`.
    """
    n_tok = state.out_s.shape[0]
    took_loop = state.out_depth >= 2  # [T] bool
    omega = torch.where(
        took_loop,
        row_cd_omega[:n_tok].to(device=state.out_s.device, dtype=torch.float32),
        torch.zeros((n_tok,), dtype=torch.float32, device=state.out_s.device),
    )
    use_first = row_cd_use_first[:n_tok].to(device=state.out_s.device).view(-1, 1, 1)
    ref = torch.where(use_first, state.s_first, state.out_ref_prev)
    coda_in = loop_cd_per_token(state.out_s, ref, omega)
    coda_mask = took_loop.to(torch.float32)
    return coda_in, state.out_pre, coda_mask
