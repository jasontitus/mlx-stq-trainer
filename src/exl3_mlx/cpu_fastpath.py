"""Zero-Disruption Apple Silicon CPU Acceleration Hooks for `exl3_mlx` (NEON / C Router, SME2/AMX LoRA `dW`, QMM Prefetch).

All fastpaths are 100% opt-in (default OFF) so active runs keep bit-identical baseline behavior until enabled:
  - `EXL3_FAST_ROUTING=1`: C O(N + E) stable counting-sort router for `QMMExpertBank._prep_indices` (eliminating
    2 GPU `mx.argsort` launches and lazy `Slice` primitives per 1024-token chunk) and `block.expert_slots`.
  - `EXL3_QMM_PREFETCH=1`: Zero-wired-VRAM clean OS page-cache lookahead warmer for `DiskStreamedQMMBank`
    (`.safetensors` shards on `L+1` in forward / `L-1` in backward), gated on `< 1 us` Mach VM `available_gb >= 14.0`
    evaluated inside the background I/O thread (`0` main-thread syscalls or subprocesses).
  - `EXL3_CPU_LORA_DW=1`: Asynchronous Arm SME2 / AMX (`Accelerate` single-threaded `cblas_sgemm` across 2 sharded
    FIFO worker threads) outer-product accumulation for LoRA `(dA, dB)` during `Layer.backward`, extracting zero-copy
    NumPy views on the main thread after `_chunked_vjp`'s `ev(...)` barrier while pinning `mx.array` lifetimes on the
    main thread until session join (`0` background MLX C++ `ArrayDesc` access, `0` UAF, `0`-bit-diff Metal `dx`).
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

_IMPORT_LOCK = threading.Lock()
_LAYERSTREAM_MODS: tuple[Any, Any] | None = None


def _import_layerstream_cpu():
    """Thread-safe, worktree-aware cached import of `(layerstream.cpu_accel, layerstream.host_lock)` (Fixes HIGH-2)."""
    global _LAYERSTREAM_MODS
    if _LAYERSTREAM_MODS is not None:
        return _LAYERSTREAM_MODS
    with _IMPORT_LOCK:
        if _LAYERSTREAM_MODS is not None:
            return _LAYERSTREAM_MODS
        try:
            from layerstream import cpu_accel, host_lock

            _LAYERSTREAM_MODS = (cpu_accel, host_lock)
            return _LAYERSTREAM_MODS
        except ImportError:
            env_src = os.environ.get("LAYERSTREAM_SRC", "").strip()
            cands: list[Path] = []
            if env_src:
                cands.append(Path(env_src))
            for parent in Path(__file__).resolve().parents:
                cands.append(parent / "layerstream" / "src")
            for cand in cands:
                if (cand / "layerstream" / "cpu_accel").is_dir():
                    s_str = str(cand)
                    if s_str not in sys.path:
                        sys.path.insert(0, s_str)
                    from layerstream import cpu_accel, host_lock

                    _LAYERSTREAM_MODS = (cpu_accel, host_lock)
                    return _LAYERSTREAM_MODS
            raise


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def is_fast_routing_enabled() -> bool:
    return _env_on("EXL3_FAST_ROUTING", "0")


def is_qmm_prefetch_enabled() -> bool:
    return _env_on("EXL3_QMM_PREFETCH", "0")


def is_cpu_lora_dw_enabled() -> bool:
    return _env_on("EXL3_CPU_LORA_DW", "0")


# ---------------------------------------------------------------------------
# 1. C O(N + E) Stable Counting-Sort MoE Routers
# ---------------------------------------------------------------------------
def fast_expert_slots(idx_np: np.ndarray, n_exp: int) -> list[tuple[np.ndarray, np.ndarray]]:
    cpu_accel, _ = _import_layerstream_cpu()
    return cpu_accel.moe_expert_slots_np(idx_np, n_exp)


def fast_qmm_prep_indices_np(
    idx_np_slice: np.ndarray, n_exp: int
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Zero-MLX-Slice C counting-sort router from a pre-extracted row NumPy view (Fixes LOW-2)."""
    cpu_accel, _ = _import_layerstream_cpu()
    sorted_e, tok_of, order, inv_order, valid = cpu_accel.moe_counting_sort_prep_np(idx_np_slice, n_exp)
    return (
        mx.array(sorted_e),
        mx.array(tok_of),
        mx.array(order),
        mx.array(inv_order),
        mx.array(valid),
    )


def fast_qmm_prep_indices(
    idx_c: mx.array | np.ndarray, n_exp: int
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    arr = idx_c if isinstance(idx_c, np.ndarray) else np.asarray(idx_c)
    return fast_qmm_prep_indices_np(arr, n_exp)


# ---------------------------------------------------------------------------
# 2. Zero-Wired-VRAM Clean Page-Cache Warmer for DiskStreamedQMMBank
# ---------------------------------------------------------------------------
class _QMMPagePrefetcher:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._inflight_path: str | None = None
        self._inflight_fut: Future[Any] | None = None
        self._last_ram_check_t = -1e9
        self._ram_ok = False

    def _check_ram_headroom_bg(self, min_free_gb: float = 14.0) -> bool:
        """Evaluated on background I/O thread via `< 1 us` Mach `host_statistics64` (`0` posix_spawn, Fixes HIGH-3)."""
        now = time.monotonic()
        if now - self._last_ram_check_t < 1.0:
            return self._ram_ok
        self._last_ram_check_t = now
        try:
            cpu_accel, host_lock = _import_layerstream_cpu()
            fast_probe = cpu_accel.fast_host_memory_gb()
            if fast_probe is not None:
                avail_gb, comp_gb = fast_probe
            else:
                snap = host_lock.probe_host_memory()
                avail_gb, comp_gb = snap.available_gb, snap.compressor_gb
            self._ram_ok = (avail_gb >= min_free_gb) and (comp_gb <= 20.0)
        except Exception:
            self._ram_ok = False
        return self._ram_ok

    def _warm_task(self, p_str: str) -> int:
        if not self._check_ram_headroom_bg():
            return 0
        cpu_accel, _ = _import_layerstream_cpu()
        return cpu_accel.warm_file_pagecache(p_str, 0)

    def prefetch_layer(self, weights_map: dict[int, Any], target_layer: int | None) -> None:
        if target_layer is None or not is_qmm_prefetch_enabled():
            return
        w_obj = weights_map.get(int(target_layer))
        if w_obj is None:
            return
        bank = getattr(w_obj, "qmm_bank", None)
        if bank is None:
            from . import qmm_moe

            mode = qmm_moe.qmm_moe_mode()
            if not mode:
                return
            key_prefix = getattr(w_obj, "banks_path", None) or id(w_obj)
            for (bp, m_name, _pin, _dc), cand in list(qmm_moe._QMM_BANKS.items()):
                if bp == key_prefix and m_name == mode:
                    bank = cand
                    break
        st_path = getattr(bank, "st_path", None) if bank is not None else None
        if st_path is None:
            return
        p_str = str(st_path)

        with self._lock:
            if self._inflight_path == p_str and self._inflight_fut is not None and not self._inflight_fut.done():
                return
            if self._inflight_fut is not None and not self._inflight_fut.done():
                return
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exl3-qmm-pagewarm")
            self._inflight_path = p_str
            self._inflight_fut = self._pool.submit(self._warm_task, p_str)


_QMM_PREFETCHER = _QMMPagePrefetcher()


def maybe_prefetch_qmm_layer(weights_map: dict[int, Any], next_layer: int | None) -> None:
    _QMM_PREFETCHER.prefetch_layer(weights_map, next_layer)


# ---------------------------------------------------------------------------
# 3. Sharded Deterministic SME2 / AMX (`cblas_sgemm`) LoRA `(dA, dB)` Engine
# ---------------------------------------------------------------------------
class _ShardedSME2Pool:
    """Two persistent single-FIFO worker threads sharded by accumulator ID.

    Receives 100% pure NumPy `float32` views extracted on the main thread (Fixes HIGH-4:
    zero MLX C++ `ArrayDesc` methods or `~array()` destructors execute on worker threads).
    """

    def __init__(self, num_shards: int = 2) -> None:
        self.num_shards = max(1, int(num_shards))
        self._queues: list[queue.Queue[Any]] = [queue.Queue() for _ in range(self.num_shards)]
        self._threads: list[threading.Thread] = []
        for idx in range(self.num_shards):
            t = threading.Thread(
                target=self._worker_loop,
                args=(self._queues[idx],),
                name=f"exl3-sme2-dw-{idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    @staticmethod
    def _worker_loop(q: queue.Queue[Any]) -> None:
        cpu_accel = None
        while True:
            item = q.get()
            err_box: list[BaseException] | None = None
            try:
                if item is None:
                    return
                (
                    da_acc,
                    db_acc,
                    x_np,
                    u_np,
                    dz_np,
                    dyb_np,
                    err_box,
                ) = item
                if err_box:
                    continue
                if cpu_accel is None:
                    cpu_accel, _ = _import_layerstream_cpu()
                cpu_accel.cblas_lora_dw_accum_np(x_np, u_np, dz_np, dyb_np, 1.0, da_acc, db_acc)
            except BaseException as exc:
                if err_box is not None:
                    err_box.append(exc)
            finally:
                item = None
                q.task_done()

    def submit_chunk(
        self,
        shard_key: int,
        da_acc: np.ndarray,
        db_acc: np.ndarray,
        x_np: np.ndarray,
        u_np: np.ndarray,
        dz_np: np.ndarray,
        dyb_np: np.ndarray,
        err_box: list[BaseException],
    ) -> None:
        q = self._queues[int(shard_key) % self.num_shards]
        q.put((da_acc, db_acc, x_np, u_np, dz_np, dyb_np, err_box))

    def join_all(self) -> None:
        for q in self._queues:
            q.join()


_SME2_POOL_LOCK = threading.Lock()
_SME2_POOL: _ShardedSME2Pool | None = None


def _get_sme2_pool() -> _ShardedSME2Pool:
    global _SME2_POOL
    if _SME2_POOL is not None:
        return _SME2_POOL
    with _SME2_POOL_LOCK:
        if _SME2_POOL is None:
            try:
                _import_layerstream_cpu()[0].compile_cpu_accel()
            except (OSError, subprocess.SubprocessError):
                pass
            _SME2_POOL = _ShardedSME2Pool(num_shards=2)
        return _SME2_POOL


class DeferredLoRAGrad:
    """Deferred FP32 accumulator handle that enforces `session.join()` before any buffer read (Fixes CRITICAL-1)."""

    __slots__ = ("_bufs", "_sessions")

    def __init__(self, bufs: list[np.ndarray], sessions: tuple[CPULoRADWSession, ...]) -> None:
        self._bufs = bufs
        self._sessions = sessions

    def __add__(self, other: Any) -> DeferredLoRAGrad:
        if isinstance(other, DeferredLoRAGrad):
            merged_sess = tuple(dict.fromkeys(self._sessions + other._sessions))
            return DeferredLoRAGrad(self._bufs + other._bufs, merged_sess)
        raise TypeError(f"Cannot add DeferredLoRAGrad and {type(other)!r}")

    def to_numpy_f32(self) -> np.ndarray:
        for s in self._sessions:
            s.join()
        if len(self._bufs) == 1:
            return self._bufs[0]
        acc = self._bufs[0].copy()
        for b in self._bufs[1:]:
            acc += b
        return acc

    def to_mx(self) -> mx.array:
        return mx.array(self.to_numpy_f32())


class _DeferredStackedLoRAGrad:
    """Deferred `[G, ...]` stacked group accumulator (for `wo_a`) enforcing `session.join()` before read."""

    __slots__ = ("_group_lists", "_sessions")

    def __init__(self, group_bufs: list[np.ndarray], sessions: tuple[CPULoRADWSession, ...]) -> None:
        self._group_lists = [group_bufs]
        self._sessions = sessions

    def __add__(self, other: Any) -> _DeferredStackedLoRAGrad:
        if isinstance(other, _DeferredStackedLoRAGrad):
            res = _DeferredStackedLoRAGrad.__new__(_DeferredStackedLoRAGrad)
            res._group_lists = self._group_lists + other._group_lists
            res._sessions = tuple(dict.fromkeys(self._sessions + other._sessions))
            return res
        raise TypeError(f"Cannot add _DeferredStackedLoRAGrad and {type(other)!r}")

    def to_numpy_f32(self) -> np.ndarray:
        for s in self._sessions:
            s.join()
        stacked = np.stack(self._group_lists[0], axis=0)
        for gl in self._group_lists[1:]:
            stacked += np.stack(gl, axis=0)
        return stacked

    def to_mx(self) -> mx.array:
        return mx.array(self.to_numpy_f32())


def materialize_deferred_tree(tree: Any) -> Any:
    if isinstance(tree, (DeferredLoRAGrad, _DeferredStackedLoRAGrad)):
        return tree.to_mx()
    if isinstance(tree, dict):
        return {k: materialize_deferred_tree(v) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(materialize_deferred_tree(v) for v in tree)
    if isinstance(tree, list):
        return [materialize_deferred_tree(v) for v in tree]
    return tree


class _ActiveSegmentTrace:
    """Holds per-site FP32 accumulators and current chunk's lazy `(x, u, dz, dy_b)` tensors."""

    def __init__(
        self,
        session: CPULoRADWSession,
        lora_dict: dict[str, Any],
        site_names: tuple[str, ...],
    ) -> None:
        self.session = session
        self.active_sites = frozenset(s for s in site_names if s in lora_dict)
        self.accumulators: dict[tuple[str, int], tuple[int, np.ndarray, np.ndarray]] = {}
        self.pending_records: list[tuple[tuple[str, int], mx.array, mx.array, mx.array, mx.array]] = []

        for s in site_names:
            if s not in lora_dict:
                continue
            a, b = lora_dict[s]
            if s == "wo_a":
                n_grp = int(a.shape[0])
                d_in, rank = int(a.shape[1]), int(a.shape[2])
                d_out = int(b.shape[2])
                for g in range(n_grp):
                    slot_id = session.next_slot_id()
                    self.accumulators[(s, g)] = (
                        slot_id,
                        np.zeros((d_in, rank), dtype=np.float32),
                        np.zeros((rank, d_out), dtype=np.float32),
                    )
            else:
                d_in, rank = int(a.shape[0]), int(a.shape[1])
                d_out = int(b.shape[1])
                slot_id = session.next_slot_id()
                self.accumulators[(s, -1)] = (
                    slot_id,
                    np.zeros((d_in, rank), dtype=np.float32),
                    np.zeros((rank, d_out), dtype=np.float32),
                )

    def pending_eval_tensors(self) -> list[mx.array]:
        out: list[mx.array] = []
        for _key, x_c, u_c, dz_c, dyb_c in self.pending_records:
            out.extend((x_c, u_c, dz_c, dyb_c))
        return out

    def flush_evaluated_chunk_to_sme2(self) -> None:
        """Runs on main thread immediately after `ev(...)`: builds NumPy views & pins `mx.array`s on main thread."""
        if not self.pending_records:
            return
        recs = self.pending_records
        self.pending_records = []
        pool = self.session.pool
        err_box = self.session.errors
        pinned = self.session._pinned_mx_refs
        for key, x_c, u_c, dz_c, dyb_c in recs:
            # Pin `mx.array` objects on main thread until `session.join()` so MLX allocator never recycles pages
            # and `~array()` destructors run strictly on the main thread (Fixes HIGH-4).
            pinned.append((x_c, u_c, dz_c, dyb_c))
            x_np = np.asarray(x_c)
            u_np = np.asarray(u_c)
            dz_np = np.asarray(dz_c)
            dyb_np = np.asarray(dyb_c)
            slot_id, da_acc, db_acc = self.accumulators[key]
            pool.submit_chunk(slot_id, da_acc, db_acc, x_np, u_np, dz_np, dyb_np, err_box)

    def build_site_grads(self, lora_dict: dict[str, Any], site_names: tuple[str, ...]) -> dict[str, tuple[Any, Any]]:
        out: dict[str, tuple[Any, Any]] = {}
        sess_tuple = (self.session,)
        for s in site_names:
            if s not in lora_dict:
                continue
            if s == "wo_a":
                a, _b = lora_dict[s]
                n_grp = int(a.shape[0])
                out[s] = (
                    _DeferredStackedLoRAGrad([self.accumulators[(s, g)][1] for g in range(n_grp)], sess_tuple),
                    _DeferredStackedLoRAGrad([self.accumulators[(s, g)][2] for g in range(n_grp)], sess_tuple),
                )
            else:
                _, da_acc, db_acc = self.accumulators[(s, -1)]
                out[s] = (DeferredLoRAGrad([da_acc], sess_tuple), DeferredLoRAGrad([db_acc], sess_tuple))
        return out


class CPULoRADWSession:
    """Coordinates SME2/AMX background LoRA `(dA, dB)` outer-product tasks across one layer or backward chain."""

    def __init__(self) -> None:
        self.pool = _get_sme2_pool()
        self.errors: list[BaseException] = []
        self._slot_counter = 0
        self.active_trace: _ActiveSegmentTrace | None = None
        self._pinned_mx_refs: list[Any] = []

    def next_slot_id(self) -> int:
        s = self._slot_counter
        self._slot_counter += 1
        return s

    @contextmanager
    def trace_segment(self, lora_dict: dict[str, Any], site_names: tuple[str, ...]) -> Iterator[_ActiveSegmentTrace]:
        prev = self.active_trace
        trace = _ActiveSegmentTrace(self, lora_dict, site_names)
        self.active_trace = trace
        try:
            yield trace
        finally:
            trace.pending_records.clear()
            self.active_trace = prev

    def join(self) -> None:
        try:
            self.pool.join_all()
        finally:
            # Release pinned `mx.array` buffers on the main thread after all C workers finished reading
            self._pinned_mx_refs.clear()
        if self.errors:
            err = self.errors[0]
            self.errors.clear()
            raise RuntimeError(f"Background SME2/AMX LoRA dW worker failed: {err}") from err


_TLS = threading.local()


def current_lora_dw_session() -> CPULoRADWSession | None:
    return getattr(_TLS, "session", None)


def current_segment_trace() -> _ActiveSegmentTrace | None:
    sess = getattr(_TLS, "session", None)
    return sess.active_trace if sess is not None else None


@contextmanager
def cpu_lora_dw_session(*, enabled: bool | None = None) -> Iterator[CPULoRADWSession | None]:
    """Open or reuse a thread-local `CPULoRADWSession` when `EXL3_CPU_LORA_DW=1`; outermost owner joins on exit."""
    use = is_cpu_lora_dw_enabled() if enabled is None else bool(enabled)
    if not use:
        yield None
        return
    existing = current_lora_dw_session()
    if existing is not None:
        yield existing
        return
    sess = CPULoRADWSession()
    _TLS.session = sess
    try:
        yield sess
    finally:
        _TLS.session = None
        sess.join()


def lora_bilinear_with_cpu_dw(
    x_f32: mx.array,
    a: mx.array,
    b: mx.array,
    tag: tuple[str, int] | None,
) -> mx.array:
    """Compute `(x_f32 @ a) @ b` while routing backward `(dA, dB)` outer products to Arm SME2 / AMX."""
    trace = current_segment_trace()
    if trace is None or tag is None or tag[0] not in trace.active_sites or tag not in trace.accumulators:
        return (x_f32 @ a) @ b

    orig_shape = x_f32.shape
    d_in = int(orig_shape[-1])
    a_f32 = a if a.dtype == mx.float32 else a.astype(mx.float32)
    b_f32 = b if b.dtype == mx.float32 else b.astype(mx.float32)
    d_out = int(b_f32.shape[-1])
    x_2d = (x_f32 if x_f32.dtype == mx.float32 else x_f32.astype(mx.float32)).reshape(-1, d_in)

    @mx.custom_function
    def _bilinear(inp_2d: mx.array):
        u = inp_2d @ a_f32
        z = u @ b_f32
        return z, u

    @_bilinear.vjp
    def _bilinear_vjp(inp_2d: mx.array, cotangents, outputs):
        dz = cotangents[0] if isinstance(cotangents, (tuple, list)) else cotangents
        _z_out, u = outputs
        dz_f32 = mx.contiguous(dz.astype(mx.float32))
        dy_b = mx.contiguous(dz_f32 @ b_f32.T)
        dx_2d = dy_b @ a_f32.T
        trace.pending_records.append(
            (
                tag,
                mx.contiguous(inp_2d.astype(mx.float32)),
                mx.contiguous(u.astype(mx.float32)),
                dz_f32,
                dy_b,
            )
        )
        return dx_2d

    z_2d, _u_2d = _bilinear(x_2d)
    return z_2d.reshape(*orig_shape[:-1], d_out)
