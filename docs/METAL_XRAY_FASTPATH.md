# Metal-XRay Custom STQ Training Kernels & Multi-Mac Offload (`EXL3_METAL_XRAY_FAST=1`)

This document records the hotspot forensics, `metal-xray` AIR/PSO compiler verification, rotated palindromic ABBA benchmarks, and production M5 Max validation for `exl3_mlx.stq_metal_xray` (`EXL3_METAL_XRAY_FAST=1`) and zero-pause async multi-Mac validation offload (`EXL3_SKIP_VAL=1`).

---

## 1. Real `DeepSeek-V4.1-Flash-1214` (`STQ-2.7bpw`) Layer 24 Hotspot Breakdown

Profiling a full `block.Layer` (`L24`, `rows=[2048, 1536]` tokens, all 8 LoRA sites active) via `block.PROF` and `block.STATS` revealed that `stq_decode_dense` (`t_decode`) accounts for `< 1–7%` of step time, while **`93.4%`** of layer wall-clock time concentrates in three segments:

| Segment (`block.PROF`) | Share | Root Cause |
| --- | :---: | --- |
| `bwd_recompute_attn_A2vjp` | **`53.4%`** | Recomputing `A1` + sparse `core_forward` (`query_chunk=16` -> hundreds of serial `mx.eval` syncs) during backward when `EXL3_KEEP_ATTN_SIDE=0`, plus MLX's 16-op autograd tape over `stq_base`. |
| `fwd_moe_routed` + `bwd_moe_routed` | **`31.2%`** | `stq_base` calling `w = m.astype(mx.float32)` on every decoded `[5120, 2304]` `fp16` routed expert bank (`5×` DRAM bandwidth amplification: read `23.6 MB` `fp16` -> write `47.2 MB` `fp32` -> read `47.2 MB` `fp32` = `118.0 MB` vs `23.6 MB`), plus two dense `[..., 128] @ H128` `fp32` matmuls per projection and MLX autograd tracing inside `_moe_backward_fast`. |
| `fwd_shared_F2` + `bwd_shared_gate_F1` | **`8.8%`** | Same `m.astype(mx.float32)` + dense `H128` + autograd tape overhead on shared-expert projections. |

---

## 2. Custom Metal Kernels & `metal-xray` AIR / PSO Forensics

`src/exl3_mlx/stq_metal_xray.py` replaces the multi-launch `stq_base` chain and its autograd tape with four custom Metal kernels plus an analytic `@mx.custom_function` VJP (`stq_base(cotangent, m, suh, svh, transpose=not transpose)`):

| Kernel | Role | `PSO Max Threads/TG` | `PSO Static TG SRAM` | `Private Alloca` | Bank Conflicts | Max Vec Load |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `stq_scale_fwht128_in` | Fused `T -> fp32 * left` + 1-simdgroup 7-stage register/`simd_shuffle_xor` Walsh-Hadamard 128 | **`1024`** | **`0 B`** (`0` barriers) | **`0 B`** | **`0`** | `16 B` (`float4`) |
| `stq_fwht128_scale_out` | Fused 7-stage register/`simd_shuffle_xor` Walsh-Hadamard 128 `* right -> T` | **`1024`** | **`0 B`** (`0` barriers) | **`0 B`** | **`0`** | `16 B` (`float4`) |
| `stq_f16w_f32acc_gemm_nn` | Mixed-input `fp32 X [M,K] @ fp16 W [K,N] -> fp32 Y [M,N]` (`BM=16, BN=64, BK=16`, `simdgroup_float8x8` MMA, `M <= 192`) | **`1024`** | **`5,248 B`** (`< 8 KiB` -> `4 TGs/core` on `Apple7..10`) | **`0 B`** | **`0`** (`APAD=17`, `BPAD=65`, disjoint M-tail TG aliasing) | `16 B` (`float4` / `2×half4`) |
| `stq_f16w_f32acc_gemm_nt` | Coalesced transpose `fp32 dY [M,N] @ fp16 W^T -> fp32 dX [M,K]` (`W` read contiguous along `N` and transposed into `Bs[16][65]`) | **`1024`** | **`5,248 B`** (`< 8 KiB` -> `4 TGs/core` on `Apple7..10`) | **`0 B`** | **`0`** (`APAD=17`, `BPAD=65`) | `16 B` (`float4` / `2×half4`) |

---

## 3. Palindromic ABBA Benchmarks (`Apple9` M4 Pro & `Apple10` M5 Max)

### Isolated Real `1214` STQ Projection (`5120 × 2304`, 4-Round Rotated Palindromic ABBA on `Apple9` M4 Pro)
- `M = 7` (`transpose=True`): `0.780 ms -> 0.299 ms` (**`2.61×`**, `gemm_err = 0.00e+00`, `cos = 1.00000000`)
- `M = 24` (`transpose=False / True`): `0.717 ms -> 0.442 ms` (**`1.62×`**) / `0.760 ms -> 0.348 ms` (**`2.18×`**)
- `M = 96` (`transpose=False / True`): `0.999 ms -> 0.780 ms` (**`1.28×`**) / `1.107 ms -> 0.734 ms` (**`1.51×`**)

### Full Real `1214` Layer 24 Forward + Backward (2-Round, 8-Pass `A D D A D A A D` on `Apple9` M4 Pro)
- **Baseline (`Arm A`)**: median **`6.911 s`** (`peak = 3.35 GB`)
- **`EXL3_METAL_XRAY_FAST=1` + `EXL3_KEEP_ATTN_SIDE=1` + `EXL3_QUERY_CHUNK=64` (`Arm D`)**: median **`4.626 s`** (**`1.494×` speedup, `8/8` pass wins**, `peak = 3.11 GB`, `grad_cos = 0.999985`, `route_flips = 0`).

### Live Production Validation on `128 GB` `Apple10` M5 Max (`DeepSeek-V4.1-Flash-1214` Open-Channel Looped SFT)
Hot-swapping at `ckpt/step-000060` replayed `Step 61` (`depths=[2], tokens=4057`, unfrozen `L24–35` core + `L36–37` coda LoRAs) identically:
- **Peak MLX GPU Memory**: **`78.89 GB -> 51.14 GB` (`-27.75 GB` / `-35%`)**, even with `EXL3_KEEP_ATTN_SIDE=1` enabled, leaving `>75 GB` of unified RAM available for APFS page caching of the `L20–39` safetensors shards.
- **Numerical Parity**: `ce = 0.40290 -> 0.40254`, `kl = 0.01173 -> 0.01175`, `grad_norm = 0.2346 -> 0.2320`, `grad_norm_lora = 0.0983 -> 0.0975`.
- **Throughput**: `Step 61` dropped from `117.68 s -> 98.02 s` on the cold-cache JIT step, and subsequent **`depth=3` unfrozen-LoRA steps completed in `98.2 s – 100.6 s`** (`~3.5×` faster than external-SSD baseline steps).

---

## 4. Recommended `128 GB` Apple Silicon Launch Environment

1. **Point `--pack` symlinks directly to internal Apple NVMe** (avoid external USB/TB SSD page-ins when total `L20–39` shards + cache exceed physical RAM).
2. **Right-size `EXL3_TRAIN_CACHE_GB=24`** on `128 GB` unified memory (avoids the `144 GB` compressor/swap cliff seen at `EXL3_TRAIN_CACHE_GB=48..56` while preserving ~75 GB for OS page cache).
3. **Enable the opt-in Metal-XRay fastpath**:
   ```bash
   EXL3_TRAIN_CACHE_GB=24 \
   EXL3_STEM_CACHE_GB=4 \
   EXL3_KEEP_ATTN_SIDE=1 \
   EXL3_QUERY_CHUNK=64 \
   EXL3_FAST_SPEC_BATCH=1 \
   EXL3_METAL_XRAY_FAST=1 \
   tools/with_gpu_lock.sh loop-sft -- python tools/loop_sft_train.py ...
   ```
4. **Optional Two-Mac Zero-Pause Eval Offload (`EXL3_SKIP_VAL=1`)**:
   Set `EXL3_SKIP_VAL=1` on the training Mac while keeping `--val-rows` unchanged (preserving `rows_digest` and `--resume` compatibility) and evaluate relayed `ckpt/step-XXXXXX/loop` directories asynchronously on a second Mac.
