"""Hardware-aware Apple Silicon acceleration profile selector (M5 Max Apple10 vs Mac Studio M1 Ultra Apple7).

Auto-detects Unified Memory capacity, CPU matrix architecture (Arm SME2 on M4/M5 vs Apple AMX on M1-M3),
P-core cluster count, and GPU family via `sysctl`, configuring `EXL3_*` heterogeneous acceleration flags
without hardcoding hostnames or emitting `FEAT_SME2` instructions on `Apple7` M1 Ultra hosts.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


# Default for EXL3_QMM_DISK_CACHE_DIR: 8 converted layers of about 5.3 GB each (h128_affine3)
DISK_CACHE_DIR = "~/Library/Caches/exl3_mlx/qmm"
DISK_CACHE_GB = 43.0
DISK_FLOOR_GB = 25.0  # what stays free on that disk: tools/run_guard.sh stops a run below 20 GiB (21.5 GB)


@dataclass(frozen=True)
class AppleSiliconHostProfile:
    brand: str
    arch: str
    total_ram_gb: float
    perflevel0_cores: int
    perflevel1_cores: int
    has_sme2: bool
    is_ultra: bool
    matrix_engine: str
    recommended_lora_dw_workers: int


def _sysctl_str(name: str, default: str = "") -> str:
    try:
        r = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=2.0)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return default


def _sysctl_int(name: str, default: int = 0) -> int:
    raw = _sysctl_str(name, "")
    try:
        return int(raw)
    except ValueError:
        return default


def detect_apple_silicon_host() -> AppleSiliconHostProfile:
    brand = _sysctl_str("machdep.cpu.brand_string", platform.processor() or "Apple Silicon")
    arch = platform.machine() or "arm64"
    mem_bytes = _sysctl_int("hw.memsize", 0)
    total_ram_gb = round(mem_bytes / (1024.0**3), 2) if mem_bytes > 0 else 0.0
    p0 = _sysctl_int("hw.perflevel0.physicalcpu", 0)
    p1 = _sysctl_int("hw.perflevel1.physicalcpu", 0)
    has_sme2 = _sysctl_int("hw.optional.arm.FEAT_SME2", 0) == 1
    is_ultra = "ultra" in brand.lower() or p0 >= 16

    if has_sme2:
        matrix_engine = "Arm SME2 (Accelerate cblas_sgemm FMOPA)"
        # M4/M5 Max have 3 CPU clusters (1 Super + 2 Perf); M4/M5 Ultra have 6 clusters.
        dw_workers = 3 if is_ultra else 2
    else:
        matrix_engine = "Apple AMX (Accelerate cblas_sgemm)"
        # M1/M2/M3 Ultra have 4 P-clusters (16+ P-cores, 4 AMX units); Max has 2 P-clusters.
        dw_workers = 3 if is_ultra else 2

    return AppleSiliconHostProfile(
        brand=brand,
        arch=arch,
        total_ram_gb=total_ram_gb,
        perflevel0_cores=p0,
        perflevel1_cores=p1,
        has_sme2=has_sme2,
        is_ultra=is_ultra,
        matrix_engine=matrix_engine,
        recommended_lora_dw_workers=dw_workers,
    )


def default_disk_cache_dir() -> Path | None:
    """The per-user cache directory for streamed expert banks, or None (with a note) if the disk has no room for them."""
    qdir = Path(DISK_CACHE_DIR).expanduser()
    parent = next(p for p in (qdir, *qdir.parents) if p.exists())
    free = shutil.disk_usage(parent).free
    done = sum(f.stat().st_size for f in qdir.glob("layer_*.safetensors"))  # another pack's, perhaps: from_bank looks again
    if done + max(0.0, free - DISK_FLOOR_GB * 1e9) >= DISK_CACHE_GB * 1e9:
        return qdir
    print(f"[accel] expert streaming is off: {qdir} needs about {DISK_CACHE_GB:.0f} GB and {DISK_FLOOR_GB:.0f} GB more "
          f"must stay free; {free / 1e9:.0f} GB are. The 8 non-core layers stay in host RAM. Set EXL3_QMM_DISK_CACHE_DIR "
          "to a directory on another disk.", file=sys.stderr)
    return None


def recommended_accel_env(
    *,
    total_moe_layers: int = 20,
    disk_cache_dir: str | Path | None = None,
    available_ram_gb: float | None = None,
    full_kl_teacher: bool = False,
) -> dict[str, str]:
    """Compute recommended `EXL3_*` acceleration env vars for the local Apple Silicon host."""
    prof = detect_apple_silicon_host()
    eff_ram = prof.total_ram_gb if available_ram_gb is None else float(available_ram_gb)

    # Only enable fastpaths verified faster end-to-end on real DeepSeek-1214 Layer 24 ABBA:
    # - EXL3_METAL_XRAY_FAST=1 (1.494x dense trunk) + EXL3_METAL_XRAY_QMM_HAD=1 (-49.1 ms/layer, 4.77e-7 FP32 FWHT)
    # - EXL3_FAST_ROUTING=1 (-5.3 ms/layer, 52.54x C counting-sort router, 0-bit-diff)
    # Note: EXL3_CPU_LORA_DW (SME2/AMX rank-16 outer products) measured 0.997x (+4.3 ms/layer) vs Metal GPU at rank 16,
    # and ANE async teacher saves <50 ms/step vs Metal BF16 head, so both stay opt-in (default OFF).
    env: dict[str, str] = {
        "EXL3_METAL_XRAY_FAST": "1",
        "EXL3_METAL_XRAY_QMM_HAD": "1",
        "EXL3_FAST_ROUTING": "1",
    }

    # Memory & MoE residency policy:
    # - 192 GB / 512 GB Mac Studio (M1/M2/M3 Ultra), OR short suffix runs (<= 8 MoE layers, e.g. L36..39 T=1):
    #   Pin all QMM banks directly in Unified Memory (0 NVMe streaming, 0 page-cache prefetch needed).
    # - 128 GB M5 Max (or 128 GB M1 Ultra) running 20-layer B20 (L20..39):
    #   Pin 12 core layers in VRAM + stream 8 non-core layers via DiskStreamedQMMBank + zero-wired prefetch.
    if prof.total_ram_gb >= 180.0 or total_moe_layers <= 8:
        qmm_mode = "h128_affine3" if (prof.total_ram_gb >= 180.0 or eff_ram >= 64.0) else "h128_affine2_128"
        env["EXL3_QMM_MOE"] = qmm_mode
        env["EXL3_QMM_ALL_LAYERS"] = "1"
        env["EXL3_QMM_OFFLOAD_NONCORE"] = "0"
        env["EXL3_QMM_PREFETCH"] = "0"
    else:
        qmm_mode = "h128_affine3" if eff_ram >= 122.0 else "h128_affine2_128"
        env["EXL3_QMM_MOE"] = qmm_mode
        env["EXL3_QMM_ALL_LAYERS"] = "0"
        env["EXL3_QMM_OFFLOAD_NONCORE"] = "1"
        env["EXL3_QMM_PREFETCH"] = "1"
        if disk_cache_dir is not None:
            qdir = Path(disk_cache_dir)
            qdir.mkdir(parents=True, exist_ok=True)
            (qdir / ".metadata_never_index").touch()
            env["EXL3_QMM_DISK_CACHE_DIR"] = str(qdir)
        elif "EXL3_QMM_DISK_CACHE_DIR" in os.environ:  # the user's choice; empty = keep these layers in host RAM
            env["EXL3_QMM_DISK_CACHE_DIR"] = os.environ["EXL3_QMM_DISK_CACHE_DIR"]
        elif prof.total_ram_gb > 0 and (default_dir := default_disk_cache_dir()) is not None:
            env["EXL3_QMM_DISK_CACHE_DIR"] = str(default_dir)

    if full_kl_teacher:
        env["EXL3_ANE_ASYNC_TEACHER"] = "w8"
        if prof.is_ultra:
            env["EXL3_ANE_WORKERS"] = "4"

    return env


def apply_recommended_accel_env(
    *,
    total_moe_layers: int = 20,
    disk_cache_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, str]:
    """Apply `recommended_accel_env` into `os.environ` (using `setdefault` unless `overwrite=True`)."""
    rec = recommended_accel_env(total_moe_layers=total_moe_layers, disk_cache_dir=disk_cache_dir)
    applied: dict[str, str] = {}
    for k, v in rec.items():
        if overwrite or k not in os.environ:
            os.environ[k] = v
        applied[k] = os.environ[k]
    # Guard against accidental M4/M5 MLX_METAL_GPU_ARCH=applegpu_g16s copied onto M1/M2/M3 Studio hosts:
    prof = detect_apple_silicon_host()
    arch_override = os.environ.get("MLX_METAL_GPU_ARCH", "")
    if not prof.has_sme2 and arch_override.startswith(("applegpu_g16", "applegpu_g17")):
        del os.environ["MLX_METAL_GPU_ARCH"]
    return {**asdict(prof), "env": applied}
