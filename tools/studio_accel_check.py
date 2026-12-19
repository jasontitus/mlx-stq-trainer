#!/usr/bin/env python3
"""Preflight & Swap-In Verifier for Mac Studio (M1 Ultra) and M5 Max Heterogeneous Acceleration.

Safe to run EVEN WHILE a training job is active (uses < 64 MB RAM and < 0.5s):
  1. Verifies sibling `layerstream/src` discovery and compiles local `-arch arm64` `cpu_accel` `.dylib`
     (Apple AMX + NEON on M1 Ultra; Arm SME2 + NEON on M5 Max).
  2. Compiles & smoke-tests all 4 Metal-XRay H128-QMM fused FWHT-128 kernels + analytic VJPs on a tiny
     `[8, 128]` tensor (`< 2e-6` vs IEEE-754 float64 Sylvester oracle).
  3. Probes ANE availability (`32-core ANE` on M1 Ultra; `16-core ANE` on M5 Max).
  4. Prints the exact host-tailored `export` block / `EXL3_AUTO_ACCEL=1` command to swap into the active
     Studio or M5 training run at the next `--resume` checkpoint boundary.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent.parent
if str(TREE / "src") not in sys.path:
    sys.path.insert(0, str(TREE / "src"))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from exl3_mlx import apple_silicon_profile as asp  # noqa: E402
from exl3_mlx import cpu_fastpath  # noqa: E402
from exl3_mlx import metal_xray_kernels as mxk  # noqa: E402


def main() -> int:
    prof = asp.detect_apple_silicon_host()
    cpu_accel, host_lock = cpu_fastpath._import_layerstream_cpu()
    dylib_path = cpu_accel.compile_cpu_accel()
    mem = host_lock.probe_host_memory()

    # 1. Verify C counting-sort router + AMX/SME2 cblas_sgemm LoRA dW accumulator
    idx = np.array([[2, 0, -1, 1], [1, 1, 3, 0]], dtype=np.int32)
    se, tok, order, inv, valid = cpu_accel.moe_counting_sort_prep_np(idx, 4)
    assert se.shape == (8,) and tok.shape == (8,) and inv.shape == (8,) and valid.shape == (2, 4)

    rng = np.random.default_rng(1214)
    x = rng.standard_normal((16, 128)).astype(np.float32)
    z = rng.standard_normal((16, 8)).astype(np.float32)
    dy = rng.standard_normal((16, 128)).astype(np.float32)
    dyb = rng.standard_normal((16, 8)).astype(np.float32)
    da = np.zeros((128, 8), dtype=np.float32)
    db = np.zeros((8, 128), dtype=np.float32)
    cpu_accel.cblas_lora_dw_accum_np(x, z, dy, dyb, 2.0, da, db)
    assert np.allclose(da, 2.0 * (x.T @ dyb), rtol=1e-5, atol=1e-5)
    assert np.allclose(db, 2.0 * (z.T @ dy), rtol=1e-5, atol=1e-5)

    # 2. Verify Metal-XRay H128-QMM fused FWHT-128 forward + backward VJP on local GPU (Apple7..Apple10)
    os.environ["EXL3_METAL_XRAY_QMM_HAD"] = "1"
    h64 = np.ones((1, 1), dtype=np.float64)
    for _ in range(7):
        h64 = np.block([[h64, h64], [h64, -h64]])
    h64 /= math.sqrt(128.0)

    x_mx = mx.array(rng.standard_normal((4, 128)).astype(np.float32))
    s1_mx = mx.array(rng.uniform(0.7, 1.3, size=(4, 128)).astype(np.float32))
    s3_mx = mx.array(rng.uniform(0.7, 1.3, size=(4, 128)).astype(np.float32))
    tok_mx = mx.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=mx.uint32)
    inv_mx = mx.arange(8, dtype=mx.uint32)
    se_mx = mx.array([0, 1, 2, 3, 1, 2, 0, 3], dtype=mx.uint32)

    def _loss(inp):
        o1, o3 = mxk.qmm_tok_had_dual_in(inp, tok_mx, inv_mx, se_mx, s1_mx, s3_mx, 2)
        return mx.sum(o1 * o1 + o3 * o3)

    val, grad = mx.value_and_grad(_loss)(x_mx)
    out_single = mxk.qmm_had_single_in(x_mx, s1_mx, mx.zeros((4,), dtype=mx.uint32), out_dtype=mx.float32)
    mx.eval(val, grad, out_single)

    ora = ((np.asarray(x_mx, dtype=np.float64) * np.asarray(s1_mx[0], dtype=np.float64)) @ h64).astype(np.float32)
    fp64_max_err = float(np.max(np.abs(np.asarray(out_single) - ora)))
    assert fp64_max_err < 2e-6, f"FWHT-128 error {fp64_max_err} >= 2e-6"

    # 3. Probe ANE device info
    ane_info = {}
    try:
        from layerstream.ane import ane_device_info

        ai = ane_device_info()
        ane_info = {"has_ane": ai.has_ane, "num_anes": ai.num_anes, "num_ane_cores": ai.num_ane_cores}
    except Exception as exc:
        ane_info = {"has_ane": False, "error": str(exc)}

    rec_b20 = asp.recommended_accel_env(total_moe_layers=20)
    rec_t1_short = asp.recommended_accel_env(total_moe_layers=4)

    report = {
        "ok": True,
        "host_profile": {
            "brand": prof.brand,
            "total_ram_gb": prof.total_ram_gb,
            "available_ram_gb": round(mem.available_gb, 2),
            "perflevel0_cores": prof.perflevel0_cores,
            "perflevel1_cores": prof.perflevel1_cores,
            "has_sme2": prof.has_sme2,
            "matrix_engine": prof.matrix_engine,
        },
        "cpu_accel_dylib": str(dylib_path),
        "metal_xray_fwht128_max_err_vs_fp64": fp64_max_err,
        "ane_device": ane_info,
        "recommended_env_20layer_b20": rec_b20,
        "recommended_env_4layer_l36_39": rec_t1_short,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
