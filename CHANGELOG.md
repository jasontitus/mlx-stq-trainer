# Changelog & Re-Training Impact Log

This file tracks cross-repository fixes, optimizations, evaluation harness updates, and model-card revisions across the looped-reasoning stack (`jasontitus/mlx-stq-trainer`, `jasontitus/dsv41-loop-eval`, `jasontitus/loopedqwen-next`, `jasontitus/loopedqwen`, and `sliderforthewin/*` on Hugging Face), explicitly separating **weight-affecting training changes** from **inference/serving fixes** and **benchmark harness fixes** so it is always clear when a model is worth re-training versus re-evaluating.

---

## Re-Training Decision Matrix (As of 2026-12-06)

| Model | Current Published Checkpoint | Need to Re-Train? | Need to Re-Evaluate Existing Weights? | Why |
|---|---|---|---|---|
| **`Qwen4-35B-A3B`** | `v1.0` (`ckpt_best_alesha_v3`, Phase A Step 40) | **YES** *(in progress: `v2.2`)* | Done (`454`-prob LCB, `1,066`-prob paired audit, `5`-seed re-audit) | `v1.0` early-stopped at Step 40 with `~1.5%` mean / `3.55%` max `\|tanh(gs)\|` and zero LoRA (`0–2 pp` over Stock `T=1`). `v2` uses full gate travel, `40`-layer readout guards (`L12..27` core, frozen `L36..39`), and progressive margin / `d=1` focal SFT. |
| **`DeepSeek-V4.1-Flash`** | `v41-000060` (`v4.1` Open-Channel) & `r5a-000300` | **No urgent bug-fix re-train; YES when ready for `v4.2` OPSD run** | **YES — re-run `Agentic19` (`dsv41-loop-eval#6`) & multi-seed `lcb53`** | Today's PRs did **not** invalidate `v41-000060` (`v41-000060` already clears the `#3` low-bit stall `0/37`). However, a future `v4.2` run gains three real training upgrades now on `main`: (1) **OPSD progressive-margin head loss** (`4c3c2b4`), (2) **multi-turn `active_mask` `token_nll` fix** (`c075a24`), and (3) **decoupled `seed=0` dropout/CoT RNG** (`add27e3`). |
| **`Qwen3.8-Flash-Next`** | `Merged v3.1` (`ckpt_final.safetensors`) | **NO** *(for `<think>` + `Direct -> T=1` routing)* | **Only if previously benchmarked at `TP >= 2` (`loopedqwen-next#10`)** | Paired same-engine 3-bit DGX Spark evals (`loopedqwen-next#3`) already confirm `+13.3 pp` greedy (`p=0.0025`) and `37/40` (`92.5%`) `LCB v6` at `T=2, ω=0`. `PR #10` fixed a `TP >= 2` serving bug (`2×` shared-expert LoRA), not training. Only re-train (`v4`) if you want single-adapter `Direct` parity without `T=1` routing. |
| **`Qwen3.8-27B` (Dense)** | `Looped-Qwen3.8-27B` | **NO** | **NO** | Mature dense checkpoint; unaffected by MoE `shared_expert` TP bugs (`loopedqwen` already gated `_RowParallelLoRALinear` on `base.reduce_results`). |

---

## [2026-12-22] `Looped-DeepSeek-V4.1-Flash-1214`: Differentiable Train-Time `LoopCD`, Dedicated `entry_b` Group, Router/Angular Telemetry & `vllm_loop_next`

### 1. Training Upgrades (`src/exl3_mlx/loop.py`, `loop_sft.py`, `block.py`, `tools/loop_sft_train.py`)
- **Differentiable Train-Time `LoopCD-Hidden` (`loop_cd_vjp`, `--train-cd-omega`, `--train-cd-prob`, `--train-cd-ref`):**
  - Added token-chunked exact VJP `LP.loop_cd_vjp` through RMS-matched `LoopCD-Hidden` extrapolation before the coda (`L36–39`) on `T >= 2` supervised micro-batches (`0` extra RNG draws when `--train-cd-omega 0`), routing exact cotangents to both `s_{T-1}` and reference pass `s_{\text{ref}}` so coda LoRAs and recurrent passes co-adapt directly under contrast extrapolation (`tests/test_train_loopcd_and_entry_b.py`).
- **Dedicated `"entry_b"` Clip & AdamW Parameter Group (`--b-lr-mult`):**
  - Separating `loop.entry.p*.b` into its own gradient-clipping and AdamW group (`param_group_of(k, b_lr_mult)`, `grad_norm_entry_b`, e.g. `--b-lr-mult 40.0`) prevents large `entry.a` norm spikes in `entry_proj` from clipping `entry.b` updates to near-zero during channel opening.
- **Per-Pass MoE Top-6 Jaccard, Full-256 / Top-6 Router Entropy & mHC Angular Cosine Telemetry (`tests/test_router_telemetry.py`):**
  - Detached per-token 256-expert and top-6 router entropies (`router_ent` in `block.Layer.forward`), `LP.top_k_jaccard`, mHC stream angular cosines (`cos_anchor_xp`, `cos_s0_sp`, `cos_sprev_sp`), `LoopModel.probe_router_telemetry`, `StemHostCache` `p0_routes_ent` bit-exact caching, and `save_halt_head_safetensors` (`5,125`-param BF16 `L35` halting head export).

### 2. `vllm_loop_next` Hopper/Blackwell (`SM90`/`SM100`) & `SM121` Runtime ([`vllm_loop_next/`](vllm_loop_next/))
- Published **[`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214)** (`7-site r=24` `wo_a`-free `L24–35` core + `L36–39` coda + `L35` `halt_head.safetensors`) alongside [`vllm_loop_next/`](vllm_loop_next/README.md):
  - **`<think>`-only Phase-Gating (`DSV41_LOOP_PHASE_GATE=1`)** with `528`-byte paged SWA KV slot mirroring and **Hopper/Blackwell + `SM121` `DualDepthCudaGraphDispatcher`** (`FAST_T1` CUDA graph replay outside `<think>`).
  - **Algebraic `WO-A -> WO-B` LoRA folding (`DSV41_LOOP_WO_B_FOLD=1`)** eliminating `~208–234` MXFP8 dequant/recast kernel launches per `T=3` step.
  - **`L35` Halting Head (`DSV41_LOOP_HALT_TAU=0.50`)** & **zero-reboot per-request dynamic depth (`DSV41_LOOP_DYNAMIC_DEPTH=1`)** via `vllm_xargs`.

---

## [2026-12-19] Recurrent MoE Router-Drift Telemetry, Adversarial X-Ray Canary Gate & `1214` `T=1` X-Ray Adapter Benchmarks

### 1. Training Diagnostics & Benchmark Integrity Guardrails *(Bit-Exact — Zero Weight or `--resume` Drift)*
- **Recurrent MoE Router-Drift & Collapse Telemetry (`src/exl3_mlx/router_telemetry.py`, `loop.py`, `loop_sft.py`, `tools/loop_sft_train.py`):**
  - Added per-pass (`p1`, `p2`, ...) MoE router diagnostics (`jaccard_vs_p0`, `min_layer_jaccard_vs_p0`, `jaccard_vs_prev`, `top1_vs_p0`, `weight_entropy_norm`, `load_entropy_norm`, `top_k_expert_share`, `max_expert_share`, `mean_active_experts`, `min_active_experts`) and configurable warnings (`--router-warn-jaccard 0.25`, `--router-warn-load-entropy 0.35`, `--router-warn-weight-entropy 0.20`) on both training `step` and multi-depth `val` / `probe_val` records (`0` extra GPU dispatches, `0` RNG draws).
  - Persists weight-sorted `int16` pass-0 core routes (`p0_route_<L>`) inside `StemHostCache` (and `LayerStream` `PersistentStems` `first.safetensors`) so cached steps retain exact pass-0 baselines, masks strictly to causal supervised/KL hidden indices `(loss_start - 1) + rel_active` to prevent prompt-prefix dilution, pools mixed-depth (`T=2` + `T=3`) micro-batches cleanly, and preserves `100%` `--resume` backward compatibility with existing checkpoints.
- **Adversarial Prime / Unaligned-Stride / OOB / Immutability Canary Gate (`src/exl3_mlx/xray_canary.py`, `tools/xray_canary_gate.py`):**
  - Added non-benchmark 1D/2D/3D execution canaries (`1`, `7`, `19` sub-SIMD, `131` prime, `(5, 131)` unaligned `float4` row stride, `259`, `bench_n - 1`, `bench_n + 3` = `4099`, plus high-dynamic-range `950.0` `fp16`-overflow detection) with `-31337.125` output pre-poisoning, 256-byte-aligned (`64`-float) NaN/sentinel head & tail OOB guard bands, bitwise input immutability checks, C11/ARM64-NEON `.dylib` + `mx.fast.metal_kernel` GPU runners, advisory-only specialization smell auditing, and fail-closed `gate_abba_result` promotion (`tests/test_router_drift_and_canary.py`).
  - Isolated `tests/conftest.py` `_power_ok` to inspect `sys.modules.get("test_r0_gaw")` rather than eagerly importing `mlx.core` in headless/CPU-only test runs.

### 2. Dedicated `T=1` (`--control`) `DeepSeek-V4.1-Flash-1214` 12-Language X-Ray Adapter (`step-000048`)
- Trained and exported non-looped `T=1` (`--control`, `L24–35` core + `L36–37` coda rank-16 LoRAs, warm-started from `step-000240`) across `901` decontaminated 12-language `1214` X-Ray traces using boundary-20 pre-caching + `H128-QMM` (`val_32` NLL `3.4760 -> 0.4662`).
- Hardware-verified sealed holdouts vs. Stock `DeepSeek-V4.1-Flash-1214` (`T=1`, `0` GPU co-residency): **`val_m3_36` Metal-3 = `11/36` (`30.6%`) Turn-1 -> `17/36` (`47.2%`) Turn-2 -> `18/36` (`50.0%`) Turn-3** (`22/36` [`61.1%`] correct at `2.22×` geomean vs. Stock `2/36` Turn-1 / `4/36` [`11.1%`] Turn-3); **`cpu-xray` 12-task multi-language = `7/12` (`58.3%`) Turn-1 -> `9/12` (`75.0%`, `13.15×` geomean) Turn-2** (vs. Stock `4/12` -> `6/12` [`50.0%`]); **`panel11` general retention = `9/11` (`81.8%`, `0` incomplete, `-14.6%` tokens)** (vs. Stock `8/11`). Full dossier: [`docs/XRAY_CANARY_AND_ROUTER_TELEMETRY.md`](docs/XRAY_CANARY_AND_ROUTER_TELEMETRY.md).

---

## [2026-12-16] Metal-XRay Custom STQ Kernels (`1.494×`) & Zero-Pause Async Eval Offload

### Training & Evaluation Speedups *(Opt-In via Env Vars — Defaults Unchanged)*
- **`src/exl3_mlx/stq_metal_xray.py` (`EXL3_METAL_XRAY_FAST=1` in `loop_sft_train.py` & `loop_eval.py`):**
  - Added four `metal-xray` AIR/PSO-verified custom Metal kernels (`stq_scale_fwht128_in`, `stq_fwht128_scale_out`, `stq_f16w_f32acc_gemm_nn`, `stq_f16w_f32acc_gemm_nt`, all `PSO Max Threads/TG = 1024`, `0 B` private alloca spill, `0` stride-verified bank conflicts, `<= 5,248 B` static TG SRAM) plus an analytic `@mx.custom_function` VJP on `stq_base`.
  - Eliminates `m.astype(mx.float32)`'s `5×` DRAM traffic amplification on `fp16` streamed/cached MoE expert banks (`M <= 192`) and removes MLX's 16-op `stq_base` autograd tape.
  - Verified **`1.494×` (`6.911s -> 4.626s`)** full-layer forward+backward speedup across an 8-pass rotated palindromic ABBA benchmark on real `DeepSeek-V4.1-Flash-1214` (`STQ-2.7bpw`) Layer 24 (`Apple9` M4 Pro), and **`-27.75 GB` (`78.89 GB -> 51.14 GB`)** lower peak MLX unified memory on `128 GB` `Apple10` M5 Max (`depth=3` unfrozen-LoRA steps in `~98–101s` when paired with `EXL3_KEEP_ATTN_SIDE=1`, `EXL3_QUERY_CHUNK=64`, `EXL3_FAST_SPEC_BATCH=1`, and internal-NVMe `EXL3_TRAIN_CACHE_GB=24`). Full dossier: [`docs/METAL_XRAY_FASTPATH.md`](docs/METAL_XRAY_FASTPATH.md).
- **Zero-Pause Async Multi-Mac Validation Offload (`EXL3_SKIP_VAL=1` & `EXL3_FAST_SPEC_BATCH=1` in `tools/loop_sft_train.py`):**
  - Allows offloading teacher-forced `probe_val`/`val` and `Sushi` generation evaluations to a second Mac (`0.0s` validation pause on the training GPU) without passing `--val-rows 0` or `--val-every 0`, preserving `rows_digest` and exact `--resume` compatibility.
- **`O(1)` 3-Level Bitset BFD Micro-Batch Packing (`--pack-bfd` in `tools/loop_sft_train.py`, `src/exl3_mlx/packing.py`) & `tokenizers >= 1.0` Support:**
  - Added clean-room `64 × 64 × 64` (`262,144` token capacity) hierarchical bitset Best-Fit-Decreasing micro-batch packing (`--pack-bfd` with `--pass-tokens > 0` across both `LoopSFT.plan` and `val_nll` / `val_nll_multi`), raising pass utilization from `~74%` (Next-Fit) to `99.8%` (`~20–30%` fewer streamed STQ passes, opt-in so existing `--resume` checkpoints remain untouched).
  - Unpinned `tokenizers>=0.22` with transparent `CompiledTokenizer` (`.compile()`) compatibility, pre-cached `Reasoning Effort` framing splicing + multi-core `Encoder.rows_batch` in `dsv41_chat.py` (`3.26×` faster, 100% bit-exact IDs), and interned word-ID 13-gram shingle indexing in `tools/loop_decontam.py`.

---

## [2026-12-06] Cross-Repo Audit, PR Hardening & Model-Card Updates

### 1. Training-Math & Objective Fixes *(Affect Future Checkpoints Only)*
- **`mlx-stq-trainer` (`4c3c2b4`):** Added **OPSD progressive-margin head loss** (`test_opsd_progressive_margin.py`) to push recurrent passes (`T >= 2`) strictly below `T = 1` per supervised token rather than relying purely on CE + `T=1` KL anchoring.
- **`mlx-stq-trainer` (`c075a24`, PR #9 by `@JordiPosthumus`):** Fixed multi-turn masked trajectories (`loss_mask`) so `loss_start` preserves unmasked context and `token_nll` weights strictly by `active_mask` assistant tokens.
- **`mlx-stq-trainer` (`add27e3`):** Decoupled `seed=0` anchor-dropout RNG stream from CoT-elision RNG so `seed=0` runs no longer correlate dropout masks with CoT elision.
- **`loopedqwen-next` (`769c372`, `b9d48bd`, `192d24c`, `ecb6d22`, Issue #3 by `@tedinoue`):**
  - **`A1`:** Fixed negative LoRA learning rate during steps `1..N-1` when combining `--control-t1` with `--freeze-lora-steps N`.
  - **`A3`:** Preserved `depth_bonus` signal against per-group z-score normalization in RLVR (`train_fp8_rlvr.py`).
  - **`A11`:** Added `clamp(min=1e-6)` to prevent float32 catastrophic cancellation in the KL tail bucket (`loop_math.py`).
  - **Progressive think margin, scaffold warmstart & `d=1` focal SFT (`855121b`, `3f968e7`, `192d24c`):** Added `--lora-rank 0` pure zero-LoRA bridge mode, progressive think margin, and `d=1` focal SFT for `Qwen4-35B` `v2`.

### 2. Training Speedups, Diagnostics & Preflight Guards *(Bit-Exact — Zero Weight Change)*
- **`mlx-stq-trainer` (`4c3c2b4`, `7d9c435`, `284169a`, PRs #6/#7/#8/#10 by `@JordiPosthumus`, `@SpaceshipCreative`, `@jasontitus`):**
  - **`StemHostCache` (`EXL3_STEM_CACHE_GB` + `loop_eval.py --stem-cache-gb`):** Host-RAM LRU cache of frozen boundary-20 -> pass-0 stem states with a `>96 GB` macOS Unified Memory safety warning; cuts multi-epoch training and multi-arm `loop_eval` row loads by `5–8×` with `0.000e+00` NLL drift.
  - **`LoopModel.final_states_multi` & `stock_t1_cache`:** Shares the entire adapted pass chain `p = 1..max(depths)-1` across validation depths (`T=2, 3, ...`) and caches stock `T=1` validation NLL across checkpoints.
  - **Accurate `loopanc` / `state_gain` under `delta_rms_match` (`add27e3`, `284169a`):** Passed `delta_rms_match=bool(getattr(spec, "delta_rms_match", False))` to `LP.anchor_only_loop` in `loop_eval.py` and `loop_sft.py` so `state_gain_t2` is not artificially deflated by RMS re-inflation (`loopedqwen-next` `A2` fixed equivalently).
  - **Atomic checkpoint saves & final-step validation (`add27e3`, `c075a24`):** Checkpoints write atomically via temp dirs and always run validation on the final step.
- **`loopedqwen-next` (`b9d48bd`, PR #8):**
  - `train_fp8_sft.py` now refuses `core_end + coda_lora_layers > n_layers` (preventing the `40`-layer zero-frozen-readout trap on `Qwen4-35B`), warns if Coda LoRA reaches `L_{N-1}`, verifies structural `loop_config` parity on `--resume`, logs skipped donor tensors on `--warmstart-lora`, and rejects non-local `--model-path` strings early (`A8`/`A9` guards).

### 3. Inference & Serving Engine Fixes *(Runtime-Only — Re-Test `TP >= 2`, Do Not Re-Train)*
- **`loopedqwen-next` (`PR #10` by `@mercant1982`):**
  - **Fixed `TP >= 2` `shared_expert.down_proj` LoRA double-reduction** in `vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py`. When vLLM's MoE layer sets `shared_expert.down_proj.reduce_results = False` (deferring reduction to the outer MoE `all_reduce`), `SlicedLoRALinear` previously all-reduced the LoRA delta early, multiplying shared-expert LoRA by `tp_size` (`2×` on TP=2). Verified `dsv41_loop` and `jasontitus/loopedqwen` (`_RowParallelLoRALinear`) were already safe.
- **`loopedqwen-next` (`e3c3dff`, `855121b`):**
  - Fixed double-`tanh` application on `--sushi-compat` sidecar bundles (`mlx_sidecar.py`), aligned default `loop_cd_ref="first"`, preserved `delta_rms_match` on exports (`A4`/`A7`), and added `transformers < 5.26` / `block_topk` fallback (`#7`).
- **`dsv41-loop-eval` (`03c516c`, `ac71a8e`, PR #7) & `mlx-stq-trainer` (`7d9c435`):**
  - Cloned `safetensors` mmap slices before H2D copy in `dsv41_loop` (fixing GB10 `64K`-page stalls on DGX Spark), defaulted Mac `sushi` installer to stall-free `v41-000060`, fixed bash JSON quoting for `--engram-config` / `--compilation-config`, added preflight `TP in {1,2,4,8}` checks, and made `dsv41_loop` weight-binding log checks fail-closed (`grep -c ... || bound_cnt=0`).

### 4. Benchmark & Evaluation Harness Fixes *(Re-Run Affected Evals on Existing Checkpoints)*
- **`dsv41-loop-eval` (`03c516c`, PR #6 by `@JordiPosthumus` + adversarial hardening):**
  - **Repaired `Agentic19` (`bench_data/agentic_tool_eval.py`, `3/19 -> 16/19` on Stock `T=1`):** Replaced broken `chat_template_kwargs: {"thinking": True}` + fenced-JSON prompting with native `enable_thinking: True, reasoning_effort: effort`, OpenAI `tools` (`--enable-auto-tool-choice --tool-call-parser deepseek_v41` across all vLLM launchers) + spaced V4.1 `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` fallback regexes, `drop_thinking=False` (`reasoning_content` preserved across tool turns), standalone + inline `# BUG` spoiler stripping (`4/4`), malformed tool-argument JSON history sanitization, and canonical `resolve()` + SHA-256 `test_public.py` immutability checks (`test_agentic_tool_eval.py`).
  - **Impact:** Prior `Agentic19` numbers (`3/19` Stock vs `10/19` `R5-A@300`) measured format recovery under a broken non-thinking prompt rather than agentic coding capability; **existing DeepSeek checkpoints should be re-evaluated on the fixed `Agentic19` harness.**
- **`dsv41-loop-eval` (`5bee697` PR #5 by `@JordiPosthumus`, `d760a1c` PR #7):**
  - Added AtCoder constructive special judges (`test_special_judges.py`) and case-insensitive ```` ```python3 ```` / ```` ```py ```` fence extraction (`test_code_fence.py`) in `bench_data/lcb_eval.py`.

### 5. Documentation, Reviews & Hugging Face Model Cards
- **Checked in [`docs/REVIEW_2026-12-05.md`](docs/REVIEW_2026-12-05.md)** across `mlx-stq-trainer` (`#10`), `dsv41-loop-eval` (`#7`), and `loopedqwen-next` (`#8`), plus fixed CLI flag documentation in [`docs/TRACE_GENERATION_AND_VERIFICATION.md`](docs/TRACE_GENERATION_AND_VERIFICATION.md), [`docs/LOOP_SFT.md`](docs/LOOP_SFT.md), [`README.md`](README.md), [`RECIPE.md`](RECIPE.md), and [`SIMPLE_FLOW.md`](SIMPLE_FLOW.md).
- **`sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`31bcd60`) & `dsv41-loop-eval` (`#8` by `@Mikehutu`):**
  - Landed HF PR #3 (`@aiordanescu`'s AMD Strix Halo `libosmos` quickstart + `0/37` `v41-000060` stall-repro table) and documented `@Mikehutu`'s external `2× DGX Spark` `TensorFold` `EXL3 2.9-bpw` port (recommending `v41_t2`/`v41_t3` over `r5a` on low-bit packs).
- **`sliderforthewin/Looped-Qwen4-35B-A3B` (`f751767`):**
  - Landed HF PR #3 (`@aiordanescu`'s AMD `Talus` / `Strata` & RTX 5080 `16 GB` ports + `LiveCodeBench v6` / `AIME 2025` re-runs), added Quickstart 4 links for pure-CPU `llama-modchip` (`@Synchopate`), MLX/GGUF (`@Paris99`), `2× RTX 3080` Strata+MTP (`@BernardCribbins`), and `B2+` pullback (`@HanaLLM`), and added a prominent **`[!IMPORTANT]` `v1.0` Multi-Seed & Full-Dataset Audit** banner citing `@chenjiel`'s `454`-problem LiveCodeBench reproduction (`71.67%` vs `70.87%`, 95% CI `[-0.2, +1.8]`), `@LiRunGuo`'s `1,066`-problem audit (`jasontitus/loopedqwen#7`), and our `5`-seed (`220`-run) re-audit (`62.73%` vs `60.45%`).
