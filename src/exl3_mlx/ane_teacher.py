"""Asynchronous Apple Neural Engine (ANE) `T=1` Teacher Offload for `exl3_mlx` Looped SFT.

Dispatches frozen `T=1` teacher (`teacher_h, teacher_pre`) vocabulary head projections (`teacher_topk`,
`</think>` stop guard logprobs, and `prog_margin_d1` `token_nll`) to isolated zero-Metal ANE worker
subprocesses immediately after `StemHostCache` resolution—running on the ANE concurrently while the
Metal GPU executes Student Passes `1..T` (`L24..35` core + adapted coda).
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from . import hc


def _import_layerstream_ane():
    try:
        from layerstream import host_lock
        from layerstream.ane import ANERolloutController, ANEVocabHeadPool, compute_aligned_topk_kld

        return ANERolloutController, ANEVocabHeadPool, compute_aligned_topk_kld, host_lock
    except ImportError:
        sibling = Path(__file__).resolve().parents[3] / "layerstream" / "src"
        if sibling.is_dir() and str(sibling) not in sys.path:
            sys.path.insert(0, str(sibling))
            from layerstream import host_lock
            from layerstream.ane import (
                ANERolloutController,
                ANEVocabHeadPool,
                compute_aligned_topk_kld,
            )

            return ANERolloutController, ANEVocabHeadPool, compute_aligned_topk_kld, host_lock
        raise


@dataclass
class _RowTeacherPlan:
    row_idx: int
    ls: int
    n: int
    want_kl: bool
    guard: bool
    extra_ids: tuple[int, ...]
    kl_rel: np.ndarray          # supervised KL positions [0..n-1]
    topk_pos: np.ndarray        # positions expected by LoopSFT._head (`arange(n)` if guard else `kl_rel`)
    stop_mask: np.ndarray       # bool [n] where stop-guard loss is evaluated
    want_prog_ref: bool
    nll_active_pos: np.ndarray  # supervised positions [0..n-1] where ce_w > 0 (or all 0..n-1 if unmasked)
    union_rel: np.ndarray       # sorted unique union of topk_pos and nll_active_pos
    kl_in_union: np.ndarray     # index map: union_rel[kl_in_union] == kl_rel
    topk_in_union: np.ndarray   # index map: union_rel[topk_in_union] == topk_pos
    nll_in_union: np.ndarray    # index map: union_rel[nll_in_union] == nll_active_pos
    gather_ids: np.ndarray | None  # [len(union_rel), G] int32


@dataclass
class _DispatchedBatch:
    step: int
    is_canary: bool
    lam_kl: float
    plans: dict[int, _RowTeacherPlan]
    x_slices: dict[int, np.ndarray]
    futures: dict[int, Future[Any]]


class AsyncANETeacherManager:
    """Manages hot-rollout state, lazy streamed pool init, main-thread slicing, and canary verification."""

    def __init__(self, out_dir: Path | None = None):
        self._out_dir = Path(out_dir) if out_dir is not None else None
        self._controller: Any = None
        self._pool: Any = None
        self._head_ref: Any = None
        self._pool_mode: str | None = None
        self._pool_workers: int | None = None
        self._reservation_active = False
        self._import_failed = False
        self._current_batch: _DispatchedBatch | None = None

    def _ensure_controller(self) -> Any:
        if self._import_failed:
            return None
        if self._controller is not None:
            return self._controller
        try:
            ANERolloutController, _, _, _ = _import_layerstream_ane()
        except Exception:
            self._import_failed = True
            return None
        default_rf = (self._out_dir / "ane_rollout.json") if self._out_dir is not None else None
        status_f = (self._out_dir / "ane_status.json") if self._out_dir is not None else None
        rf = None if os.environ.get("EXL3_ANE_ROLLOUT_FILE", "").strip() else default_rf
        self._controller = ANERolloutController(
            env_var="EXL3_ANE_ASYNC_TEACHER",
            rollout_file=rf,
            status_file=status_f,
        )
        return self._controller

    def begin_step(self, step: int, cfg: Any, model: Any) -> bool:
        """Sample rollout config once per optimizer step, recheck RAM/stem-cache, and lazily initialize pool."""
        self._current_batch = None
        ctrl = self._ensure_controller()
        if ctrl is None:
            return False
        pol = ctrl.sample_step(step)
        if not pol.enabled or ctrl.tripped:
            self.close()
            return False

        # Async pre-forward teacher dispatch requires `StemHostCache` (`_can_use_stem_cache == True`, fixes H2.1)
        none_lora = {L: {} for L in model.layers}
        comp = model._comp_for(none_lora, float(getattr(cfg, "scale", 2.0)))
        if not model._can_use_stem_cache(comp):
            self.close()
            return False

        if int(step) < int(pol.min_step) and not pol.force_enable:
            return False

        # Skip short `--no-kl-on-all` sprints where teacher runs < 4 times unless explicitly forced
        if (
            not pol.force_enable
            and not bool(getattr(cfg, "kl_on_all", True))
            and float(getattr(cfg, "lam_stop", 0.0)) <= 0.0
            and float(getattr(cfg, "prog_margin_w", 0.0)) <= 0.0
            and int(getattr(cfg, "steps", 0)) <= 32
        ):
            self.close()
            return False

        try:
            _, ANEVocabHeadPool, _, host_lock = _import_layerstream_ane()
            # Re-verify physical RAM & compressor pressure on EVERY step (sheds workers if pressure spikes, fixes H2.2)
            if not pol.force_enable:
                snap = host_lock.probe_host_memory()
                if snap.available_gb < pol.min_free_ram_gb or snap.compressor_gb > pol.max_compressor_gb:
                    self.close()
                    return False

            if (
                self._pool is not None
                and self._head_ref is model.head
                and self._pool_mode == pol.mode
                and self._pool_workers == pol.num_workers
            ):
                return True

            self.close()
            ctrl.reset_canary()
            self._pool = ANEVocabHeadPool.from_weights(
                model.head,
                mode=pol.mode,
                include_backward=False,
                num_workers=pol.num_workers,
            )
            self._head_ref = model.head
            self._pool_mode = pol.mode
            self._pool_workers = pol.num_workers

            vocab, width = int(model.head.shape[0]), int(model.head.shape[1])
            bpw = 1 if pol.mode == "w8" else 2
            est_gb = round((vocab * width * bpw) / 1e9 + 0.25, 2)
            try:
                host_lock.publish_memory_reservation(
                    f"ane:exl3_teacher:{os.getpid()}",
                    role="exl3_ane_teacher",
                    reserved_ram_gb=est_gb,
                    uses_gpu=False,
                    uses_ane=True,
                    status="active",
                )
                self._reservation_active = True
            except Exception:
                pass
            return True
        except Exception as exc:
            ctrl.trip(f"pool_init_failed: {type(exc).__name__}: {exc}")
            self.close()
            return False

    def prepare_microbatch(
        self,
        *,
        step: int,
        model: Any,
        rows: list[dict[str, Any]],
        cfg: Any,
        row_objective_fn: Any,
        head_chunk: int,
        stop_id: int | None,
        eos_id: int | None,
    ):
        """Build per-row teacher query plan and return main-thread `on_teacher_ready(t_pair)` hook (or None)."""
        self._current_batch = None
        ctrl = self._controller
        if ctrl is None or self._pool is None or ctrl.tripped or not ctrl.policy.enabled:
            return None

        plans: dict[int, _RowTeacherPlan] = {}
        for i, r in enumerate(rows):
            o = row_objective_fn(r, cfg)
            ids, ls, n, sup = r["input_ids"], int(o["ls"]), int(o["n"]), bool(o["sup"])
            rel = np.asarray(o["rel"], dtype=np.int32)
            w_kl = float(cfg.lam_kl) * (0.5 if sup else 1.0)
            # Require len(rel) > 0 so kl_window=0 never requests empty Top-K (fixes H6.1)
            want_kl = w_kl > 0.0 and ((not sup) or bool(cfg.kl_on_all)) and (rel.size > 0)
            thinks = bool(o["spans"])
            guard = float(cfg.lam_stop) > 0.0 and thinks and (stop_id is not None)
            extra_ids: tuple[int, ...] = ()
            if guard:
                extra_ids = (int(stop_id), int(eos_id)) if (cfg.guard_eos and eos_id is not None) else (int(stop_id),)
            kl_rel = rel if want_kl else np.zeros(0, dtype=np.int32)
            topk_pos = (
                np.arange(n, dtype=np.int32)
                if guard
                else (kl_rel if want_kl else np.zeros(0, dtype=np.int32))
            )
            stop_mask = np.asarray(o["stop_mask"], dtype=bool)
            want_prog_ref = bool(sup and (not cfg.control) and float(cfg.prog_margin_w) > 0.0)
            am = (o["ce_w"] > 0.0) if r.get("loss_mask") is not None else None
            # Only evaluate truly supervised positions when `loss_mask` is present (fixes H6.3)
            nll_pos = (
                (np.arange(n, dtype=np.int32) if am is None else np.flatnonzero(am).astype(np.int32))
                if want_prog_ref
                else np.zeros(0, dtype=np.int32)
            )

            if topk_pos.size == 0 and nll_pos.size == 0:
                continue

            union_rel = np.unique(np.concatenate([topk_pos, nll_pos])).astype(np.int32)
            kl_in_u = np.searchsorted(union_rel, kl_rel).astype(np.int32)
            topk_in_u = np.searchsorted(union_rel, topk_pos).astype(np.int32)
            nll_in_u = np.searchsorted(union_rel, nll_pos).astype(np.int32)

            cols: list[np.ndarray] = []
            if want_prog_ref:
                ids_np = np.asarray(ids, dtype=np.int32)
                cols.append(ids_np[ls + union_rel][:, None])
            if extra_ids:
                ex_arr = np.broadcast_to(
                    np.asarray(extra_ids, dtype=np.int32)[None, :], (len(union_rel), len(extra_ids))
                )
                cols.append(ex_arr)
            gather_ids = np.concatenate(cols, axis=1).astype(np.int32) if cols else None

            plans[i] = _RowTeacherPlan(
                row_idx=i,
                ls=ls,
                n=n,
                want_kl=want_kl,
                guard=guard,
                extra_ids=extra_ids,
                kl_rel=kl_rel,
                topk_pos=topk_pos,
                stop_mask=stop_mask,
                want_prog_ref=want_prog_ref,
                nll_active_pos=nll_pos,
                union_rel=union_rel,
                kl_in_union=kl_in_u,
                topk_in_union=topk_in_u,
                nll_in_union=nll_in_u,
                gather_ids=gather_ids,
            )

        if not plans:
            return None

        is_canary = ctrl.state == "canary"
        pool = self._pool
        k_req = int(cfg.kl_topk)
        lam_kl_val = float(cfg.lam_kl)

        def _on_teacher_ready(t_pair: tuple[list[Any], list[Any]]) -> None:
            # Executed synchronously on the MAIN thread right before `_forward_rows` launches GPU Passes 1..T!
            try:
                th_list, tp_list = t_pair
                mx_slices: dict[int, Any] = {}
                eps = model.cfg["rms_norm_eps"]
                for idx_r, plan in plans.items():
                    hidden = hc.final_collapse(th_list[idx_r], tp_list[idx_r], model.norm, eps)
                    h_pos = mx.array((plan.union_rel + plan.ls - 1).astype(np.int32))
                    mx_slices[idx_r] = hidden[h_pos].astype(mx.float32)
                mx.eval(*mx_slices.values())

                x_np_map: dict[int, np.ndarray] = {}
                futs: dict[int, Future[Any]] = {}
                for idx_r, plan in plans.items():
                    x_np = np.ascontiguousarray(np.array(mx_slices[idx_r], dtype=np.float32, copy=True))
                    x_np_map[idx_r] = x_np
                    futs[idx_r] = pool.submit_teacher(
                        x_np,
                        k=(k_req if plan.want_kl else 0),
                        scale=1.0,
                        gather_ids=plan.gather_ids,
                    )
                self._current_batch = _DispatchedBatch(
                    step=int(step),
                    is_canary=is_canary,
                    lam_kl=lam_kl_val,
                    plans=plans,
                    x_slices=x_np_map,
                    futures=futs,
                )
            except Exception as exc:
                self._current_batch = None
                ctrl.trip(f"on_teacher_ready_failed: {type(exc).__name__}: {exc}")
                self.close()

        return _on_teacher_ready

    def consume_row(
        self,
        row_idx: int,
        *,
        model: Any,
        teacher: tuple[Any, Any] | None,
        ids: list[int],
        kl_topk: int,
        mlx_teacher_topk_fn: Any,
        mlx_token_nll_fn: Any,
        active_mask: np.ndarray | None,
    ) -> dict[str, Any] | None:
        """Pop and consume pre-dispatched ANE result for `row_idx`, freeing host arrays immediately (fixes L2)."""
        batch = self._current_batch
        ctrl = self._controller
        if batch is None or ctrl is None or ctrl.tripped or teacher is None:
            return None
        plan = batch.plans.pop(row_idx, None)
        fut = batch.futures.pop(row_idx, None)
        x_np = batch.x_slices.pop(row_idx, None)
        if not batch.plans:
            self._current_batch = None
        if plan is None or fut is None or x_np is None:
            return None

        try:
            ane_out = fut.result(timeout=60.0)
        except Exception as exc:
            self._current_batch = None
            ctrl.trip(f"ane_future_failed: {type(exc).__name__}: {exc}")
            self.close()
            return None

        col_cursor = 0
        ane_ref_nll: np.ndarray | None = None
        if plan.want_prog_ref and plan.nll_active_pos.size > 0:
            assert ane_out.gathered_logprobs is not None
            nll_vals = -ane_out.gathered_logprobs[plan.nll_in_union, 0].astype(np.float32)
            ane_ref_nll = np.zeros(plan.n, dtype=np.float32)
            ane_ref_nll[plan.nll_active_pos] = nll_vals
            col_cursor += 1
        elif plan.want_prog_ref:
            ane_ref_nll = np.zeros(plan.n, dtype=np.float32)
            col_cursor += 1

        ane_extra_lp: np.ndarray | None = None
        if plan.extra_ids:
            assert ane_out.gathered_logprobs is not None
            n_ex = len(plan.extra_ids)
            ane_extra_lp = ane_out.gathered_logprobs[plan.topk_in_union, col_cursor : col_cursor + n_ex].astype(
                np.float32
            )

        ane_top_ids = ane_out.top_ids[plan.topk_in_union] if plan.want_kl else None
        ane_top_lp = ane_out.top_logprobs[plan.topk_in_union] if plan.want_kl else None

        if batch.is_canary:
            idx_mlx = lp_mlx = ex_mlx = ref_mlx = None
            try:
                _, _, compute_aligned_topk_kld, _ = _import_layerstream_ane()
                mean_kld = 0.0
                max_kld = 0.0
                max_extra_err = 0.0
                max_nll_err = 0.0

                if plan.want_kl or plan.guard:
                    idx_mlx, lp_mlx, ex_mlx = mlx_teacher_topk_fn(
                        model,
                        teacher[0],
                        teacher[1],
                        plan.topk_pos + plan.ls - 1,
                        k=kl_topk,
                        extra_ids=plan.extra_ids,
                    )
                    if plan.want_kl:
                        # Evaluate aligned KLD strictly on supervised `kl_rel` positions (fixes H6.3)
                        sel_kl = np.searchsorted(plan.topk_pos, plan.kl_rel)
                        idx_ref_np = np.asarray(idx_mlx, dtype=np.int32)[sel_kl]
                        lp_ref_np = np.asarray(lp_mlx, dtype=np.float32)[sel_kl]
                        probe = self._pool.eval_teacher(
                            x_np[plan.kl_in_union],
                            k=0,
                            scale=1.0,
                            gather_ids=idx_ref_np,
                        )
                        assert probe.gathered_logprobs is not None
                        mean_kld, max_kld = compute_aligned_topk_kld(lp_ref_np, probe.gathered_logprobs)
                    if plan.guard and ex_mlx is not None and ane_extra_lp is not None and np.any(plan.stop_mask):
                        ex_ref_np = np.asarray(ex_mlx, dtype=np.float32)[plan.stop_mask]
                        max_extra_err = float(np.max(np.abs(ex_ref_np - ane_extra_lp[plan.stop_mask])))

                if plan.want_prog_ref and ane_ref_nll is not None:
                    ref_mlx = mlx_token_nll_fn(
                        model, teacher[0], teacher[1], ids, plan.ls, active_mask=active_mask
                    )
                    if plan.nll_active_pos.size > 0:
                        max_nll_err = float(
                            np.max(np.abs(ref_mlx[plan.nll_active_pos] - ane_ref_nll[plan.nll_active_pos]))
                        )

                # Only count toward KL promotion when Top-K KLD was actually probed or KL is disabled (fixes H6.2)
                promote = bool(plan.want_kl or batch.lam_kl <= 0.0)
                ok = ctrl.record_canary(
                    step=batch.step,
                    mean_kld=mean_kld,
                    max_kld=max_kld,
                    max_nll_err=max_nll_err,
                    max_extra_err=max_extra_err,
                    hw_tiles=ane_out.hw_tiles,
                    amx_tiles=ane_out.amx_tiles,
                    count_toward_promotion=promote,
                )
                if not ok:
                    self.close()
                return {
                    "idx": idx_mlx,
                    "lp": lp_mlx,
                    "ex": ex_mlx,
                    "ref_nll": ref_mlx,
                }
            except Exception as exc:
                ctrl.trip(f"canary_verify_failed: {type(exc).__name__}: {exc}")
                self.close()
                return None

        ctrl.record_active(step=batch.step, hw_tiles=ane_out.hw_tiles, amx_tiles=ane_out.amx_tiles)
        return {
            "idx": mx.array(ane_top_ids) if ane_top_ids is not None else None,
            "lp": mx.array(ane_top_lp) if ane_top_lp is not None else None,
            "ex": mx.array(ane_extra_lp) if ane_extra_lp is not None else None,
            "ref_nll": ane_ref_nll,
        }

    def close(self) -> None:
        self._current_batch = None
        if self._pool is not None:
            try:
                self._pool.close()
            except Exception:
                pass
            self._pool = None
            self._head_ref = None
            self._pool_mode = None
            self._pool_workers = None
        if self._reservation_active:
            self._reservation_active = False
            try:
                _, _, _, host_lock = _import_layerstream_ane()
                host_lock.publish_memory_reservation(
                    f"ane:exl3_teacher:{os.getpid()}",
                    role="exl3_ane_teacher",
                    reserved_ram_gb=0.0,
                    uses_gpu=False,
                    uses_ane=False,
                    status="released",
                )
            except Exception:
                pass
