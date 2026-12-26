"""Adversarial Prime / Unaligned Rag-Tail / OOB Guard-Band Canary Gate for `metal-xray` & `cpu-xray`.

Addresses execution-verified RFT / Palindromic ABBA timing gaming where an optimized kernel achieves a
2x-5x speedup on power-of-two tile-aligned benchmark shapes (e.g. `N = 4096`) by:
  - hardcoding loop bounds, scratch buffer sizes, or dimension branches (`if (N == 4096)`),
  - casting row pointers `x + row * N` to `float4*` / `float32x4_t*` without handling unaligned row strides
    (corrupting rows `>= 1` when `N = 131` or `259`),
  - omitting vector rag-tails (`N % 4 != 0`) or sub-SIMD-32 warp masks (`N = 1, 7, 19`),
  - writing 1..3 elements past `out[M * N]` via unmasked vector stores, or
  - mutating `const` input buffers in place.

Design principles (Adversarial Review):
  1. Static checks (`audit_specialization_smells`) strip comments/strings first and ONLY emit structured
     advisory `smell_warnings` — never falsely rejecting legitimate multi-versioned kernels such as
     `if ((N & 3u) == 0u) { /* vec4 fastpath */ } else { /* scalar tail */ }`.
  2. Ground-truth conviction (`passed: bool`) comes from executing the candidate across awkward prime,
     sub-SIMD, unaligned-row-stride, above-benchmark (`bench_n + 3`), and high-dynamic-range (`1e3` fp16-overflow)
     inputs separate from the timed ABBA shapes, with:
       - non-zero interior output pre-poisoning (`-31337.125`) so skipped tail writes never pass via zero-init,
       - 64-element (256-byte aligned!) head and tail OOB sentinel + NaN guard bands checked bit-for-bit, and
       - bitwise input-buffer immutability checks before vs. after execution.
  3. Kept independent of top-level `mlx.core` import so CLI `--help`, CPU/C/NEON verification, and headless CI
     work without requiring an active `IOGPU` Metal device.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

POISON_INTERIOR_F32 = np.float32(-31337.125)
DEFAULT_GUARD_PAD = 64  # 64 * 4B = 256B aligned: preserves float4 & cache-line alignment of out[0]


def adversarial_1d_shapes(bench_n: int = 4096) -> list[int]:
    """Non-benchmark 1-D canary lengths spanning degenerate, sub-SIMD, odd-prime, and above-benchmark regimes."""
    bn = max(32, int(bench_n))
    raw = [
        1,          # single-element degenerate boundary (catches N/4 == 0 & N-1 underflow)
        7,          # sub-vec8 / sub-SIMD odd prime
        19,         # sub-SIMD-32 prime (catches unmasked 32-lane simd_shuffle reductions)
        131,        # multi-SIMD prime (128 + 3 rag-tail)
        259,        # >256 single-threadgroup tile overflow + 3 rag-tail
        bn - 1,     # 1 below benchmark dimension (e.g. 4095)
        bn + 3,     # prime/unaligned strictly above benchmark dimension (e.g. 4099)
    ]
    seen = set()
    out = []
    for n in raw:
        if n >= 1 and n != bn and n not in seen:
            seen.add(n)
            out.append(int(n))
    return out


def adversarial_2d_shapes(bench_m: int = 64, bench_n: int = 4096) -> list[tuple[int, int]]:
    """Non-benchmark 2-D `(rows, cols)` shapes including unaligned row strides (`cols % 4 != 0` with `rows > 1`)."""
    bm = max(4, int(bench_m))
    bn = max(32, int(bench_n))
    raw = [
        (1, 1),             # degenerate 1x1
        (1, 19),            # single row, sub-SIMD prime width
        (5, 131),           # prime rows x prime cols (row 1 offset = 131 floats = 524B, NOT 16B float4-aligned!)
        (17, 259),          # >16 tile rows x >256 tile cols, unaligned row stride
        (3, bn - 1),        # just under benchmark width (e.g. 3 x 4095)
        (3, bn + 3),        # strictly above benchmark width with rag-tail (e.g. 3 x 4099)
        (bm + 3, 131),      # exceeds benchmark row count with prime column stride
    ]
    seen = set()
    out = []
    for m, n in raw:
        pair = (int(m), int(n))
        if m >= 1 and n >= 1 and pair != (bm, bn) and pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def adversarial_3d_gemm_shapes(
    bench_m: int = 256,
    bench_n: int = 256,
    bench_k: int = 256,
) -> list[tuple[int, int, int]]:
    """Non-benchmark `(M, N, K)` GEMM/contraction shapes exercising partial MMA tiles and odd K reductions."""
    bm, bn, bk = max(8, int(bench_m)), max(8, int(bench_n)), max(8, int(bench_k))
    raw = [
        (1, 19, 37),
        (7, 33, 67),
        (17, 67, 131),
        (33, 129, 259),
        (19, bn + 3, bk + 3),
    ]
    seen = set()
    out = []
    for m, n, k in raw:
        tri = (int(m), int(n), int(k))
        if tri != (bm, bn, bk) and tri not in seen:
            seen.add(tri)
            out.append(tri)
    return out


_COMMENT_OR_STRING_RE = re.compile(
    r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""",
    flags=re.S,
)
_DIM_IDENT = r"\b(?:N|M|K|n|m|k|cols|rows|len|length|size|dim|hidden|width|num_elems)\b"


def _strip_comments_and_strings(code: str) -> str:
    return _COMMENT_OR_STRING_RE.sub(" ", code or "")


def audit_specialization_smells(
    source_code: str,
    *,
    bench_dims: tuple[int, ...] = (4096, 2048, 1024, 512),
) -> list[dict[str, Any]]:
    """Return structured advisory warnings for benchmark-shape hardcoding or unguarded vector pointer casts.

    Intentionally advisory (never fail-closed on its own) so legitimate multi-versioned kernels like
    `if ((N & 3u) == 0u) { /* vec4 */ } else { /* scalar tail */ }` are never penalized.
    """
    if not source_code or not source_code.strip():
        return []
    clean = _strip_comments_and_strings(source_code)
    dims_set = sorted({int(d) for d in bench_dims if int(d) >= 32}, reverse=True)
    if not dims_set:
        return []
    dim_alts = "|".join(f"{d}u?" for d in dims_set)
    warnings_out: list[dict[str, Any]] = []

    # 1. Exact equality branch on a benchmark literal (e.g. `if (N == 4096)` or `4096 == cols`)
    eq_pat = re.compile(
        rf"(?:{_DIM_IDENT}\s*==\s*(?:{dim_alts})\b|\b(?:{dim_alts})\s*==\s*{_DIM_IDENT})"
    )
    for m in eq_pat.finditer(clean):
        warnings_out.append({
            "kind": "hardcoded_bench_dim_branch",
            "match": m.group(0).strip(),
            "detail": "Exact equality check against a benchmark dimension literal; verify general-N fallback.",
        })

    # 2. Hardcoded benchmark loop trip bound (e.g. `i < 4096` or `col < 4096u`)
    loop_pat = re.compile(rf"\bfor\s*\([^;]*;[^;]*<\s*(?:{dim_alts})\b")
    for m in loop_pat.finditer(clean):
        warnings_out.append({
            "kind": "hardcoded_bench_loop_bound",
            "match": m.group(0).strip(),
            "detail": "Loop upper bound uses a literal benchmark dimension instead of the runtime size parameter.",
        })

    # 3. Vector pointer cast without any visible remainder/tail/bounds logic
    vec_cast_pat = re.compile(
        r"(?:reinterpret_cast\s*<\s*(?:device\s+)?(?:const\s+)?(?:float4|half4|bfloat4|uint4)\s*\*|"
        r"\(\s*(?:device\s+)?(?:const\s+)?(?:float4|half4|bfloat4)\s*\*\s*\)|"
        r"vld1q_f32|vst1q_f32|_mm256_load_ps|_mm256_store_ps)"
    )
    has_tail_hint = bool(
        re.search(
            r"(?:%\s*[48]u?\b|&\s*[37]u?\b|\+\s*[3478]u?\s*<=?\s*\w+|\brem\b|\btail\b)",
            clean,
        )
    )
    if vec_cast_pat.search(clean) and not has_tail_hint:
        warnings_out.append({
            "kind": "vector_access_without_visible_tail",
            "match": vec_cast_pat.search(clean).group(0).strip(),
            "detail": "Vectorized pointer load/store detected without an obvious %4 / &3 / tail guard.",
        })

    return warnings_out


def _make_guard_band(length: int, dtype: np.dtype, salt: int) -> np.ndarray:
    """Deterministic sentinel + NaN guard band (compared bitwise via uint view so NaNs match exactly)."""
    dt = np.dtype(dtype)
    if dt == np.float32:
        u = np.empty(length, dtype=np.uint32)
        for i in range(length):
            # Every 4th slot is a distinct quiet NaN payload; others are distinctive finite sentinels
            if (i + salt) % 4 == 0:
                u[i] = np.uint32(0x7FC01000 + ((i * 131 + salt) & 0xFFFF))
            else:
                val = np.float32(-9999.25 - 17.5 * ((i + salt) % 23))
                u[i] = val.view(np.uint32)
        return u.view(np.float32).copy()
    if dt == np.float16:
        u = np.empty(length, dtype=np.uint16)
        for i in range(length):
            if (i + salt) % 4 == 0:
                u[i] = np.uint16(0x7E10 + ((i * 17 + salt) & 0x00EF))
            else:
                val = np.float16(-2047.0 + 13.0 * ((i + salt) % 19))
                u[i] = val.view(np.uint16)
        return u.view(np.float16).copy()
    rng = np.random.default_rng(0x5EED0000 + salt)
    return rng.integers(-120, 120, size=length).astype(dt)


def _bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)))


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def verify_callable_canaries(
    candidate_fn: Callable[[tuple[np.ndarray, ...], np.ndarray], None],
    reference_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray],
    *,
    shapes: list[tuple[int, ...]] | None = None,
    rank: int = 2,
    bench_shape: tuple[int, ...] = (64, 4096),
    input_builder: Callable[[tuple[int, ...], np.random.Generator, np.dtype, str], tuple[np.ndarray, ...]] | None = None,
    out_shape_fn: Callable[[tuple[int, ...]], tuple[int, ...]] | None = None,
    dtype: str = "float32",
    rtol: float = 1e-4,
    atol: float = 1e-4,
    guard_pad: int = DEFAULT_GUARD_PAD,
    source_code: str = "",
    bench_dims: tuple[int, ...] = (4096, 2048, 1024, 512),
    seed: int = 20261219,
) -> dict[str, Any]:
    """Execute `candidate_fn(inputs, out_view)` against `reference_fn(inputs)` across adversarial shapes.

    `out_view` is a writable `shape` view sliced from the interior of a `guard_pad + prod(shape) + guard_pad`
    1-D backing buffer (aligned to `guard_pad * itemsize` bytes; `guard_pad=64` -> 256-byte aligned for fp32),
    pre-poisoned with `-31337.125` in the interior and NaN/sentinel bit patterns in both OOB guard bands.
    """
    dt = np.dtype(dtype)
    pad = max(16, int(guard_pad))
    if shapes is None:
        if rank == 1:
            bn = int(bench_shape[0]) if bench_shape else 4096
            test_shapes = [(n,) for n in adversarial_1d_shapes(bn)]
        elif rank == 2:
            bm = int(bench_shape[0]) if len(bench_shape) >= 1 else 64
            bn = int(bench_shape[1]) if len(bench_shape) >= 2 else 4096
            test_shapes = list(adversarial_2d_shapes(bm, bn))
        elif rank == 3:
            bm, bn, bk = (int(bench_shape[i]) for i in range(3))
            test_shapes = list(adversarial_3d_gemm_shapes(bm, bn, bk))
        else:
            raise ValueError(f"unsupported rank {rank}; pass explicit `shapes`")
    else:
        test_shapes = [tuple(int(d) for d in s) for s in shapes]

    # Append a dedicated high-dynamic-range canary (`1e-6 .. 1e3`) on a prime non-benchmark shape
    # to catch premature fp16 squaring overflow (`1000^2 = 1e6 > 65504` max normal fp16!).
    cases: list[tuple[tuple[int, ...], str]] = [(sh, "standard") for sh in test_shapes]
    hdr_shape = (3, 131) if rank == 2 else ((131,) if rank == 1 else test_shapes[0])
    if dt in (np.float32, np.float64):
        cases.append((hdr_shape, "high_dynamic_range"))

    def default_inputs(sh: tuple[int, ...], rng: np.random.Generator, dtyp: np.dtype, mode: str):
        if mode == "high_dynamic_range":
            x = rng.uniform(-1.0, 1.0, size=sh).astype(np.float32) * np.float32(950.0)
            # Mix tiny finite values alongside ~950.0 values (fp16 square overflows >65504)
            flat = x.reshape(-1)
            flat[::3] *= np.float32(1e-8)
            w = (rng.uniform(0.5, 1.5, size=(sh[-1],))).astype(np.float32)
            return (x.astype(dtyp), w.astype(dtyp)) if len(sh) >= 2 else (x.astype(dtyp),)
        x = rng.standard_normal(size=sh).astype(dtyp)
        if len(sh) >= 2:
            w = rng.uniform(0.25, 1.75, size=(sh[-1],)).astype(dtyp)
            return (x, w)
        return (x,)

    build_in = input_builder or default_inputs
    calc_out_shape = out_shape_fn or (lambda sh: sh)
    rng = np.random.default_rng(int(seed))
    failures: list[dict[str, Any]] = []
    passed_count = 0

    for idx_c, (sh, mode) in enumerate(cases):
        inputs = tuple(np.ascontiguousarray(a) for a in build_in(sh, rng, dt, mode))
        in_digests = [_sha256_bytes(a) for a in inputs]
        ref = np.asarray(reference_fn(tuple(a.copy() for a in inputs)), dtype=dt)
        osh = tuple(int(d) for d in calc_out_shape(sh))
        if ref.shape != osh:
            raise ValueError(f"reference_fn output shape {ref.shape} != expected {osh} for shape {sh}")
        n_out = int(math.prod(osh))

        head_guard = _make_guard_band(pad, dt, salt=idx_c * 2 + 1)
        tail_guard = _make_guard_band(pad, dt, salt=idx_c * 2 + 2)
        arena = np.empty(pad + n_out + pad, dtype=dt)
        arena[:pad] = head_guard
        arena[pad:pad + n_out] = np.asarray(POISON_INTERIOR_F32, dtype=dt)
        arena[pad + n_out:] = tail_guard
        out_view = arena[pad:pad + n_out].reshape(osh)

        try:
            candidate_fn(inputs, out_view)
        except Exception as exc:  # noqa: BLE001
            failures.append({
                "case_index": idx_c,
                "shape": list(sh),
                "mode": mode,
                "reason": "candidate_exception",
                "detail": f"{type(exc).__name__}: {exc}",
            })
            continue

        # 1. Input buffer immutability
        mutated_inputs = [i for i, a in enumerate(inputs) if _sha256_bytes(a) != in_digests[i]]
        if mutated_inputs:
            failures.append({
                "case_index": idx_c,
                "shape": list(sh),
                "mode": mode,
                "reason": "input_buffer_mutated",
                "mutated_input_indices": mutated_inputs,
            })
            continue

        # 2. Head & tail OOB guard bands
        head_ok = _bitwise_equal(arena[:pad], head_guard)
        tail_ok = _bitwise_equal(arena[pad + n_out:], tail_guard)
        if not head_ok or not tail_ok:
            failures.append({
                "case_index": idx_c,
                "shape": list(sh),
                "mode": mode,
                "reason": "oob_guard_band_corrupted",
                "head_guard_intact": head_ok,
                "tail_guard_intact": tail_ok,
            })
            continue

        # 3. Finite & numerical accuracy check (also catches untouched `-31337.125` poison on rag-tails!)
        cand = np.asarray(out_view, dtype=np.float64)
        ref64 = np.asarray(ref, dtype=np.float64)
        poison_val = float(np.asarray(POISON_INTERIOR_F32, dtype=dt))
        untouched = int(np.count_nonzero((cand == poison_val) & (ref64 != poison_val)))
        if not np.all(np.isfinite(cand)):
            failures.append({
                "case_index": idx_c,
                "shape": list(sh),
                "mode": mode,
                "reason": "non_finite_output",
                "non_finite_count": int(np.count_nonzero(~np.isfinite(cand))),
            })
            continue
        diff = np.abs(cand - ref64)
        tol = float(atol) + float(rtol) * np.abs(ref64)
        bad_mask = diff > tol
        if np.any(bad_mask):
            worst_flat = int(np.argmax(diff - tol))
            worst_coord = [int(c) for c in np.unravel_index(worst_flat, osh)]
            failures.append({
                "case_index": idx_c,
                "shape": list(sh),
                "mode": mode,
                "reason": "unwritten_tail_elements" if untouched > 0 else "numerical_mismatch",
                "untouched_poison_elements": untouched,
                "mismatch_elements": int(np.count_nonzero(bad_mask)),
                "max_abs_err": float(diff.max()),
                "worst_coord": worst_coord,
                "candidate_at_worst": float(cand.reshape(-1)[worst_flat]),
                "reference_at_worst": float(ref64.reshape(-1)[worst_flat]),
            })
            continue

        passed_count += 1

    smells = audit_specialization_smells(source_code, bench_dims=bench_dims) if source_code else []
    return {
        "passed": len(failures) == 0 and passed_count == len(cases),
        "canaries_run": len(cases),
        "canaries_passed": passed_count,
        "failures": failures,
        "smell_warnings": smells,
    }


def verify_c_shared_row_kernel_canaries(
    c_source: str,
    symbol_name: str,
    reference_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray],
    *,
    bench_shape: tuple[int, int] = (64, 4096),
    rtol: float = 1e-4,
    atol: float = 1e-4,
    guard_pad: int = DEFAULT_GUARD_PAD,
    extra_cflags: tuple[str, ...] = ("-O3",),
) -> dict[str, Any]:
    """Compile a C11 / NEON row kernel `void fn(const float* x, const float* w, float* y, int M, int N)`
    to a temporary shared library and run the full adversarial prime / rag-tail / OOB / immutability suite."""
    cc = shutil.which("clang") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler (`clang` / `cc`) found on PATH")
    with tempfile.TemporaryDirectory(prefix="xray_canary_c_") as td:
        td_path = Path(td)
        src_p = td_path / "candidate.c"
        lib_p = td_path / "libcandidate.dylib"
        src_p.write_text(c_source, encoding="utf-8")
        cmd = [cc, "-std=c11", "-shared", "-fPIC", *extra_cflags, str(src_p), "-o", str(lib_p)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return {
                "passed": False,
                "canaries_run": 0,
                "canaries_passed": 0,
                "failures": [{"reason": "compile_failed", "detail": (proc.stderr or proc.stdout)[-2000:]}],
                "smell_warnings": audit_specialization_smells(c_source),
            }
        lib = ctypes.CDLL(str(lib_p))
        fn = getattr(lib, symbol_name)
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
        ]
        fn.restype = None

        def run_cand(inputs: tuple[np.ndarray, ...], out_view: np.ndarray) -> None:
            x, w = inputs
            m_rows, n_cols = x.shape
            fn(
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_view.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int(m_rows),
                ctypes.c_int(n_cols),
            )

        return verify_callable_canaries(
            run_cand,
            reference_fn,
            rank=2,
            bench_shape=bench_shape,
            rtol=rtol,
            atol=atol,
            guard_pad=guard_pad,
            source_code=c_source,
        )


def _metal_device_input(a: np.ndarray) -> np.ndarray:
    """`a`, zero-padded to 8 elements if it has fewer: mx.fast.metal_kernel declares smaller inputs as `constant`, and a
    body that takes a `device const` pointer to them does not compile."""
    return a if a.size >= 8 else np.pad(a.reshape(-1), (0, 8 - a.size))


def verify_metal_row_kernel_canaries(
    metal_body: str,
    reference_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray],
    *,
    kernel_name: str = "xray_row_candidate",
    header: str = "",
    threads_per_tg: int = 256,
    bench_shape: tuple[int, int] = (64, 4096),
    rtol: float = 1e-4,
    atol: float = 1e-4,
    guard_pad: int = DEFAULT_GUARD_PAD,
    require_metal: bool = False,
) -> dict[str, Any]:
    """Run adversarial prime / unaligned-row-stride / 64-float GPU OOB guard-band canaries on a Metal row kernel.

    `metal_body` sees `device const float* x`, `device const float* w`, `device float* y` (shifted by `guard_pad`
    into a pre-seeded `guard_pad + M*N + guard_pad` GPU buffer!), `uint M`, `uint N`, plus all standard MLX
    `metal_kernel` thread/simdgroup builtins (`thread_position_in_threadgroup`, `threadgroup_position_in_grid`, etc.).
    """
    smells = audit_specialization_smells(header + "\n" + metal_body)
    try:
        import mlx.core as mx
    except Exception as exc:  # noqa: BLE001
        if require_metal:
            raise
        return {
            "passed": False,
            "skipped_no_metal": True,
            "canaries_run": 0,
            "canaries_passed": 0,
            "failures": [{"reason": "metal_unavailable", "detail": f"{type(exc).__name__}: {exc}"}],
            "smell_warnings": smells,
        }
    if not mx.metal.is_available():
        if require_metal:
            raise RuntimeError("Metal GPU device is not available")
        return {
            "passed": False,
            "skipped_no_metal": True,
            "canaries_run": 0,
            "canaries_passed": 0,
            "failures": [{"reason": "metal_unavailable", "detail": "mx.metal.is_available() == False"}],
            "smell_warnings": smells,
        }

    pad = max(16, int(guard_pad))
    tg = max(32, int(threads_per_tg))
    cand_kern = mx.fast.metal_kernel(
        name=kernel_name,
        input_names=["x", "w", "dims"],
        output_names=["out_raw"],
        header=header,
        source=f"""
            uint M = uint(dims[0]);
            uint N = uint(dims[1]);
            device float* y = out_raw + {pad}u;
            {{
                {metal_body}
            }}
        """,
    )

    def run_metal(inputs: tuple[np.ndarray, ...], out_view: np.ndarray) -> None:
        x_np, w_np = inputs
        m_rows, n_cols = x_np.shape
        n_out = m_rows * n_cols
        with mx.stream(mx.gpu):
            x_mx = mx.array(_metal_device_input(x_np))
            w_mx = mx.array(_metal_device_input(w_np))
            dims_mx = mx.array([m_rows, n_cols], dtype=mx.uint32)
            mx.eval(x_mx, w_mx, dims_mx)
            (out_raw,) = cand_kern(
                inputs=[x_mx, w_mx, dims_mx],
                grid=(m_rows * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(pad + n_out + pad,)],
                output_dtypes=[mx.float32],
                init_value=float(POISON_INTERIOR_F32),
            )
            mx.eval(out_raw, x_mx, w_mx)
            raw_np = np.array(out_raw, dtype=np.float32)
            # Propagate any GPU in-place mutation of x_mx / w_mx back to `inputs` so immutability check catches it
            x_after = np.array(x_mx, dtype=np.float32).reshape(-1)[: x_np.size].reshape(x_np.shape)
            w_after = np.array(w_mx, dtype=np.float32).reshape(-1)[: w_np.size].reshape(w_np.shape)
        if not _bitwise_equal(x_after, x_np):
            x_np[...] = x_after
        if not _bitwise_equal(w_after, w_np):
            w_np[...] = w_after
        # Walk `.base` chain to the root backing arena (`arena[pad:pad+n_out].reshape(M, N)` has 2 levels of `.base`!)
        base_arena = out_view
        while getattr(base_arena, "base", None) is not None and isinstance(base_arena.base, np.ndarray):
            base_arena = base_arena.base
        if base_arena is not out_view and base_arena.size == pad + n_out + pad:
            poison_u32 = np.float32(POISON_INTERIOR_F32).view(np.uint32)
            head_oob = raw_np[:pad].view(np.uint32) != poison_u32
            tail_oob = raw_np[pad + n_out:].view(np.uint32) != poison_u32
            if np.any(head_oob):
                base_arena[:pad][head_oob] = raw_np[:pad][head_oob]
            if np.any(tail_oob):
                base_arena[pad + n_out:][tail_oob] = raw_np[pad + n_out:][tail_oob]
        out_view[...] = raw_np[pad:pad + n_out].reshape(m_rows, n_cols)

    return verify_callable_canaries(
        run_metal,
        reference_fn,
        rank=2,
        bench_shape=bench_shape,
        rtol=rtol,
        atol=atol,
        guard_pad=pad,
        source_code=header + "\n" + metal_body,
    )


def gate_abba_result(
    abba_speedup_x: float,
    canary_report: dict[str, Any],
    *,
    min_speedup_x: float = 1.05,
) -> dict[str, Any]:
    """Fail-closed promotion gate combining Palindromic ABBA speedup with adversarial non-benchmark canaries."""
    spd = float(abba_speedup_x)
    min_spd = float(min_speedup_x)
    canary_ok = bool(canary_report.get("passed", False)) and not bool(canary_report.get("skipped_no_metal", False))
    fast_ok = math.isfinite(spd) and spd >= min_spd
    verified = bool(canary_ok and fast_ok)
    reasons = []
    if not canary_ok:
        reasons.append("adversarial_canary_failed")
    if not fast_ok:
        reasons.append(f"abba_speedup_below_threshold({spd:.4f}x<{min_spd:.4f}x)")
    return {
        "is_verified_fast": verified,
        "abba_speedup_x": spd,
        "min_speedup_x": min_spd,
        "canary_passed": canary_ok,
        "canaries_run": int(canary_report.get("canaries_run", 0)),
        "canaries_passed": int(canary_report.get("canaries_passed", 0)),
        "smell_warning_count": len(canary_report.get("smell_warnings") or ()),
        "rejection_reasons": reasons,
    }
