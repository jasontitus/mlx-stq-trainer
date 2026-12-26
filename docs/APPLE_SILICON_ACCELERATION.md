# Apple Silicon Heterogeneous Acceleration (`Metal-XRay` + `CPU-XRay` + `ANE`)

Hardware-verified acceleration stack for `exl3_mlx` (`loop_sft_train.py` and `r0_train.py`) across **M5 Max (`Apple10`)** and **Mac Studio M1 Ultra (`Apple7`)**.

## Quick Start (`EXL3_AUTO_ACCEL=1`)

1. Run the non-disruptive (`< 64 MB`, `< 0.5 s`) host verifier (compiles the local `-arch arm64` `cpu_accel` `.dylib` from sibling `layerstream/src`, verifies `Apple7..Apple10` fused Metal-XRay FWHT-128 `< 2e-6` vs IEEE-754 `float64`, probes ANE cores, and prints host-tailored `EXL3_*` flags):
   ```bash
   python tools/studio_accel_check.py
   ```
2. Launch or `--resume` `tools/loop_sft_train.py` or `tools/r0_train.py` with `EXL3_AUTO_ACCEL=1`:
   ```bash
   EXL3_AUTO_ACCEL=1 tools/with_gpu_lock.sh train-job -- python tools/loop_sft_train.py ...
   ```
   *(Note for M1/M2/M3 Ultra Mac Studio: do not set `MLX_METAL_GPU_ARCH=applegpu_g16s`; `apple_silicon_profile.apply_recommended_accel_env()` automatically strips accidental `g16/g17` overrides on non-SME2 hosts so MLX targets `applegpu_g13d` natively.)*

## Empirically Enabled vs. Opt-In Flags (`M5 Max` Quiet-Lock Palindromic ABBA)

| Flag | Default under `EXL3_AUTO_ACCEL=1` | Measured Effect on M5 Max |
| --- | --- | --- |
| `EXL3_METAL_XRAY_FAST=1` | **ON** (`M5 Max` & `Studio`) | `1.494x` dense STQ trunk fwd+bwd (`stq_metal_xray.py`, `< 8 KiB` TG SRAM). |
| `EXL3_METAL_XRAY_QMM_HAD=1` | **ON** (`M5 Max` & `Studio`) | **`1.0367x` (`-49.14 ms/layer`)** on real DeepSeek-1214 Layer 24 (`2x1536`, `h128_affine2_128`, `0` route flips); `pso_max_threads_per_tg = 1024`, `0 B` static TG SRAM; upgrades Hadamard precision from `1.87e-3` (MLX TF32 `@ _h128`) to **`4.77e-7` true FP32**. |
| `EXL3_FAST_ROUTING=1` | **ON** (`M5 Max` & `Studio`) | **`52.54x`** faster C zero-`udiv` counting-sort MoE router (`cpu-xray` `VERIFIED_FASTER`, `54.13x` fewer CPU cycles, **`-5.34 ms/layer`**, `0`-bit-diff exact). |
| `EXL3_QMM_PREFETCH=1` | **ON** (`128 GB` 20-layer) / **OFF** (`>=180 GB` Studio) | Zero-wired-VRAM `POSIX_MADV_WILLNEED` page-cache lookahead on `DiskStreamedQMMBank` shards when `available_gb >= 14.0` (`< 1 us` Mach VM probe). `>=180 GB` Studio pins all 20 layers (`EXL3_QMM_ALL_LAYERS=1`). |
| `EXL3_QMM_DISK_CACHE_DIR` | `~/Library/Caches/exl3_mlx/qmm` (`128 GB` 20-layer, if `68 GB` are free) | Where the 8 non-core layers are stored after conversion (`~5.3 GB/layer` in `h128_affine3`, one file per pack and layer; nothing is deleted automatically). A layer that no longer fits stays in host RAM, and the default directory leaves `25 GB` of the disk free. Set it to use another disk; set it empty to keep these layers in host RAM. |
| `EXL3_CPU_LORA_DW=1` | **OFF** (opt-in) | `17.33x` faster than NEON in C (`Accelerate` `cblas_sgemm` -> SME2 on M4/M5, AMX on M1–M3), but `0.997x` (`+4.3 ms/layer`) vs Metal GPU on tiny `rank=16` adapters; retain opt-in for `rank >= 64`. |
| `EXL3_ANE_ASYNC_TEACHER=w8` | **OFF** (opt-in / `ane_rollout.json`) | `126.25 ms` FP16 on 16c ANE (`0.000000` nats Canary KLD), but M5 Max 40c GPU evaluates the BF16 teacher top-128 head in `< 15–50 ms`; hot-toggleable per step via `<out>/ane_rollout.json`. |
