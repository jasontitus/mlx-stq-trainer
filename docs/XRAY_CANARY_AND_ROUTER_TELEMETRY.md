# Recurrent MoE Router Telemetry & Adversarial X-Ray Canary Gate

This document covers two production guardrails in `mlx-stq-trainer` (paired with `layerstream/deepseek_loops.py`) and records the hardware-verified benchmark results for the dedicated non-looped (`T=1`, `--control`) `DeepSeek-V4.1-Flash-1214` 12-language X-Ray adapter (`step-000048`).

---

## 1. Recurrent MoE Router-Drift & Expert-Collapse Telemetry (`T >= 2`)

### Failure Mode
In boundary-20 (`b20`) looped MoE training (`L00–20` cached, `L21–23` frozen prelude, `L24–35` looped core, `L36–37` adapted coda, `L38–39` frozen readout guard), pass `0` enters `L24` from the frozen `L21–23` anchor. On recurrent passes `p >= 1`, `Entry_p` feeds `L35`'s output back into `L24`. Even with `Entry_p` per-stream RMS matching, directional rotation across passes `p = 1, 2, ...` can shift top-$K$ expert selection on frozen MoE router gates away from pass `0` (drifting from the `T=1` teacher anchor) or collapse routing onto a tiny subset of experts.

### Metrics Logged (`log.jsonl` `step`, `val`, and `probe_val` Events)
Implemented in `src/exl3_mlx/router_telemetry.py` and wired into `LoopModel` (`src/exl3_mlx/loop.py`), `LoopSFT` (`src/exl3_mlx/loop_sft.py`), `tools/loop_sft_train.py`, and `layerstream/deepseek_loops.py`:

- `rec["router"]["p<q>"]` per recurrent pass (`p1`, `p2`, ...):
  - `jaccard_vs_p0`, `min_layer_jaccard_vs_p0`, `min_jaccard_layer`: exact set Jaccard $|A_t \cap B_t| / |A_t \cup B_t|$ across core layers `L24..35` vs. pass `0`.
  - `jaccard_vs_prev` (for `p >= 2`): pass-to-pass routing overlap between pass `p` and pass `p - 1`.
  - `top1_vs_p0`: fraction of supervised tokens whose highest-weighted expert matches pass `0`.
  - `weight_entropy_norm`: within-token normalized Shannon entropy over top-$K$ combine weights ($\in [0, 1]$, normalized by $\sum_k w_{t,k}$ so `routed_scaling_factor != 1.0` never distorts entropy).
  - `load_entropy_norm`, `min_layer_load_entropy_norm`, `min_load_entropy_layer`: cross-token marginal expert-load normalized entropy across the step/val batch.
  - `top_k_expert_share`, `max_expert_share`, `mean_active_experts`, `min_active_experts`: batch-wide marginal concentration diagnostics (if every token collapses onto the same $K=6$ experts with uniform `1/6` weight, `weight_entropy_norm` stays `1.0`, while `load_entropy_norm` drops to $\ln 6 / \ln 256 \approx 0.323$ and `top_k_expert_share` hits `1.000`).
- `rec["router_warnings"]`: emitted whenever a pass breaches `--router-warn-jaccard` (default `0.25`), `--router-warn-load-entropy` (default `0.35`), or `--router-warn-weight-entropy` (default `0.20`).

### Adversarial Design Invariants
1. **`StemHostCache` & `PersistentStems` Parity (`100%` Hit Support):** Pass-0 core routes are stored inside `StemHostCache` (`p0_route_<L>`, `int16[S, K]`, `~589 KB` total, `0 B` GPU memory, `safetensors`-compatible with `LayerStream`'s `PersistentStems`), so `jaccard_vs_p0` remains active on cached training/validation steps where pass `0` is skipped (`start_p = 1`).
2. **Argpartition Top-1 Invariance:** `_sorted_route_i16` orders pass-0 expert IDs per token by descending combine weight `w_0` so column `0` is always pass `0`'s true argmax expert without storing an extra tensor.
3. **Zero Prompt-Prefix Dilution (`ls - 1` Causal Masking):** `supervised_router_mask` restricts router telemetry strictly to causal hidden positions `(loss_start - 1) + rel_active` (`ce_w > 0` on `sup` rows, `rel` on `ret` rows) so long user/tool prompt prefixes cannot mask assistant-span collapse.
4. **Bitwise Training Equivalence & `--resume` Compatibility:** Capturing evaluated `store["idx"]` / `store["w"]` consumes `0` RNG draws and `0` extra GPU dispatches, `pool_router_traces` safely pools steps mixing `T=2` and `T=3` micro-batches, and `SFTConfig` defaults match CLI defaults identically so existing checkpoints `--resume` with zero config diff.

---

## 2. Adversarial Prime / Rag-Tail / OOB / Immutability Canary Gate (`xray_canary.py`)

### Failure Mode
Palindromic ABBA timing under an exclusive hardware lock eliminates thermal drift on Apple Silicon, but execution-verified RFT / kernel search can still over-specialize to power-of-two tile-aligned benchmark shapes (e.g. `N = 4096`) by hardcoding loop bounds, casting unaligned row pointers `x + row * N` to `float4*`, omitting rag-tails (`N % 4 != 0`), writing 1..3 elements past `out[M * N]`, or squaring activations in `fp16` (`> 65504` overflow).

### Usage (`src/exl3_mlx/xray_canary.py` & `tools/xray_canary_gate.py`)

```bash
# Static specialization smell audit (headless-safe, strips comments/strings first)
python tools/xray_canary_gate.py --source candidate.metal --mode audit

# Compile & execute C11 / ARM64 NEON candidate across 8 prime/unaligned/OOB/HDR canaries + ABBA gate
python tools/xray_canary_gate.py --source candidate.c --mode c-rmsnorm --symbol rmsnorm_row --abba-speedup 2.35

# Compile & execute Apple Silicon Metal candidate via mx.fast.metal_kernel + 64-float GPU OOB guard bands
python tools/xray_canary_gate.py --source candidate.metal --mode metal-rmsnorm --symbol rmsnorm_row --abba-speedup 1.85
```

### Verification Regimes & Safeguards
- **Non-Benchmark Canary Shapes:**
  - 1-D (`adversarial_1d_shapes`): `1`, `7`, `19` (sub-SIMD-32), `131` (`128 + 3`), `259` (`>256` tile + `3` tail), `bench_n - 1` (`4095`), `bench_n + 3` (`4099`).
  - 2-D (`adversarial_2d_shapes`): `(1, 1)`, `(1, 19)`, **`(5, 131)`** (row `1` starts at `524 B`, convicting unguarded `float4*` row-pointer casts!), `(17, 259)`, `(3, 4095)`, `(3, 4099)`, `(bench_m + 3, 131)`.
  - High-Dynamic-Range (`high_dynamic_range` on `(3, 131)`): mixes `~950.0` and `~1e-5` values to catch premature `fp16` squaring overflow (`950^2 = 902,500 > 65,504`).
- **Pre-Poisoned Interior + 256-Byte-Aligned OOB Guard Bands:** Output backing buffers allocate `64 + M*N + 64` elements (`64 * 4 B = 256 B` offset preserves `float4` and cache-line alignment of `y[0]`), pre-fill the interior with `-31337.125` (convicting skipped tail writes that zero-init would mask), and check both 64-element NaN/sentinel head and tail guard bands bitwise after execution.
- **Input Immutability & Advisory Smell Warnings:** Input SHA-256 byte digests are verified before vs. after kernel execution, while `audit_specialization_smells` remains strictly advisory so legitimate multi-versioned kernels (`if ((N & 3u) == 0u) vec4_fastpath else scalar_tail`) never suffer false-positive rejections.

---

## 3. Dedicated `T=1` (`--control`) `DeepSeek-V4.1-Flash-1214` 12-Language X-Ray Adapter Results

Trained on Mac Studio (`M1 Ultra`, `STQ-2.7bpw`, boundary-20 pre-caching + `H128-QMM`, warm-started from `step-000240`, `core` `L24–35` + `coda` `L36–37` rank-16 LoRAs, `"control": true` verified, `0%` overlap by `task_id` and `function`/`function_name` against all sealed holdouts). Following a 3-arm boundary-20 Dev-Probe tournament (`arm_a_balanced` pruned at `val_probe` NLL `3.5177`; `arm_b_concise_repair_antistall` selected at `2.9841` and trained to `step-000048`, reaching `0.4662` full `val_32` NLL), `step-000048` (`sushi --serve ... --loop exports/step-000048 --loop-depth 1`) was benchmarked head-to-head against Stock `DeepSeek-V4.1-Flash-1214` (`T=1`) with `0` GPU co-residency during all hardware timing:

| Sealed Holdout | Metric | Stock `1214` (`T=1`) | `xray_1214_step000048_t1` (`T=1`) | Delta |
|---|---|---:|---:|---:|
| **`val_m3_36`** (`36` Metal-3 tasks, 3-turn `metal-xray` AIR repair, scored on idle `Apple9` M4 Pro GPU) | Turn-1 `is_verified_fast` (`>= 1.1093x`) | `2 / 36` (`5.56%`) | **`11 / 36` (`30.56%`)** | **`+25.0 pp` (`5.50×`)** |
| | Turn-2 `is_verified_fast` (`>= 1.1093x`) | — | **`17 / 36` (`47.22%`)** | **`+6` AIR repairs on T2** |
| | Turn-3 `is_verified_fast` (`>= 1.1093x`) | `4 / 36` (`11.11%`) | **`18 / 36` (`50.00%`)** | **`+38.9 pp` (`4.50×`)** |
| | Turn-1 -> Turn-3 Functionally Correct | `3 / 36` -> `6 / 36` (`16.7%`) | **`15 / 36` -> `22 / 36` (`61.1%`, `2.22×` geomean)** | **`+44.4 pp` (`3.67×`)** |
| **`cpu-xray` Multi-Language** (`12` tasks: C11, Safe Rust, C++20, Zig `0.17.1`, Python; ABBA cycle timing) | Turn-1 Verified Fast | `4 / 12` (`33.33%`) | **`7 / 12` (`58.33%`)** | **`+25.0 pp` (`1.75×`)** |
| | Turn-2 Verified Fast (`cpu-xray` repair) | `6 / 12` (`50.00%`) | **`9 / 12` (`75.00%`, `13.15×` geomean)** | **`+25.0 pp` (`1.50×`)** |
| **`panel11` General Retention** (`11` general coding & anti-stall tasks) | Pass Rate / Incomplete / Tokens | `8 / 11` (`72.7%`) / `1` inc / `32,045` tok | **`9 / 11` (`81.8%`) / `0` inc / `27,351` tok** | **`+1` net (`0` losses, `-14.6%` tok)** |

> **M1 Ultra (`Apple7`) `Sushi` Serving Note:** On `128 GiB` M1 Ultra (`vm.user_wire_limit = 101,926 MB`), `--memory-budget-gb 101 --ssd-prefetch 0` locks `101,390 MB` (`167/256` wired expert slots/layer) with `0.0 MB` unwired and `0.000 GB` bounce while keeping `DeepSeek-V4.1` `CED` compressed KV active (`946 B/tok`, `108.0 tok/s` Turn-2 prefill, `10.81 tok/s` decode). Do **not** pass `--prefix-cache-mem` on `DeepSeek-V4.1` streamed runs, as enabling RAM prefix snapshotting disables `CED` (`946 B/tok -> 4,730 B/tok` full 40-layer KV) and cuts 2-turn throughput to `0.74×` (`6.92 tok/s`).
