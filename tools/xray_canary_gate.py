#!/usr/bin/env python3
"""CLI gate for `xray_canary`: audits source code for benchmark-shape specialization smells and optionally
compiles & verifies a C11/NEON or Metal row-wise RMSNorm candidate across prime/unaligned/OOB canaries.

Kept independent of top-level `mlx.core` import so `--help` and C/static checks work on headless hosts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import xray_canary as XC  # noqa: E402


def _rmsnorm_ref(inputs: tuple[np.ndarray, ...], eps: float = 1e-6) -> np.ndarray:
    x, w = inputs
    xf = x.astype(np.float64)
    wf = w.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv_rms * wf).astype(x.dtype)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="Path to candidate .metal / .c / .cc kernel source")
    ap.add_argument("--mode", choices=["audit", "c-rmsnorm", "metal-rmsnorm"], default="audit",
                    help="'audit' runs static specialization smell checks; 'c-rmsnorm' / 'metal-rmsnorm' also execute "
                         "7+ prime/unaligned/OOB/HDR execution canaries against fp64 RMSNorm")
    ap.add_argument("--symbol", default="rmsnorm_row", help="C function or Metal kernel name")
    ap.add_argument("--bench-m", type=int, default=64)
    ap.add_argument("--bench-n", type=int, default=4096)
    ap.add_argument("--abba-speedup", type=float, default=None,
                    help="Optional measured ABBA speedup to evaluate fail-closed `is_verified_fast` verdict")
    ap.add_argument("--min-speedup", type=float, default=1.05)
    ap.add_argument("--eps", type=float, default=1e-6)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    code = a.source.read_text(encoding="utf-8")
    bench_dims = (a.bench_n, a.bench_m, 4096, 2048, 1024, 512)
    if a.mode == "audit":
        smells = XC.audit_specialization_smells(code, bench_dims=bench_dims)
        rep = {
            "mode": "audit",
            "source": str(a.source),
            "smell_warnings": smells,
            "recommended_2d_canaries": [list(s) for s in XC.adversarial_2d_shapes(a.bench_m, a.bench_n)],
        }
        print(json.dumps(rep, indent=2))
        return 0

    ref_fn = lambda ins: _rmsnorm_ref(ins, eps=a.eps)  # noqa: E731
    if a.mode == "c-rmsnorm":
        rep = XC.verify_c_shared_row_kernel_canaries(
            code,
            a.symbol,
            ref_fn,
            bench_shape=(a.bench_m, a.bench_n),
        )
    else:
        rep = XC.verify_metal_row_kernel_canaries(
            code,
            ref_fn,
            kernel_name=a.symbol,
            bench_shape=(a.bench_m, a.bench_n),
        )
    if a.abba_speedup is not None:
        rep["abba_gate"] = XC.gate_abba_result(a.abba_speedup, rep, min_speedup_x=a.min_speedup)
        ok = bool(rep["abba_gate"]["is_verified_fast"])
    else:
        ok = bool(rep["passed"])
    print(json.dumps(rep, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
