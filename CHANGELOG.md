# Changelog & Re-Training Impact Log

This file tracks cross-repository fixes, optimizations, evaluation harness updates, and model-card revisions across the looped-reasoning stack (`jasontitus/mlx-stq-trainer`, `jasontitus/dsv41-loop-eval`, `jasontitus/loopedqwen-next`, `jasontitus/loopedqwen`, and `sliderforthewin/*` on Hugging Face), explicitly separating **weight-affecting training changes** from **inference/serving fixes** and **benchmark harness fixes** so it is always clear when a model is worth re-training versus re-evaluating.

---

## Re-Training Decision Matrix (As of 2026-12-26)

| Model | Current Published Checkpoint | Need to Re-Train? | Need to Re-Evaluate Existing Weights? | Why |
|---|---|---|---|---|
| **`DeepSeek-V4.1-Flash-1214`** | `sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214` & `T=1` X-Ray `step-000048` | **NO** *(for current checkpoints; future runs gain kept-turn effort & decontamination fixes)* | **Only if evaluated with `--async-scheduling`, per-request `loop_halt_threshold` under CUDA graphs, uneven TP, or 5D/strided SWA KV caches** | `2026-12-26` (`eb94276`) training fixes (`0`-ULP fast skips, kept-turn `Reasoning Effort`, special-token spoofing guards, `<think>`/decontam hardening) apply to future dataset builds & runs without invalidating published `1214` weights; `vllm_loop_next` fixes runtime edge cases on async scheduling, dynamic halt-head CUDA graphs, and mixed-depth horizon batches. |
| **`DeepSeek-V4.1-Flash-1017`** | `v41-000060` (`v4.1` Open-Channel) & `r5a-000300` | **No urgent bug-fix re-train; YES when ready for `v4.2` OPSD run** | **Re-run `Agentic19` (`dsv41-loop-eval#6`), multi-seed `lcb53`, or any `TP=8` `vllm_looped_dsv41` / `sushi`-rounded `DSV41_LOOP_FP32_LORA=1` runs** | `v41-000060` clears the `#3` low-bit stall (`0/37`). Future runs gain OPSD progressive-margin head loss (`4c3c2b4`), `active_mask` `token_nll` (`c075a24`), decoupled `seed=0` RNG (`add27e3`), and `2026-12-26` turn-encoding/decontamination hardening (`eb94276`). |
| **`Qwen4-35B-A3B`** | `v1.0` (`ckpt_best_alesha_v3`, Phase A Step 40) | **YES** *(in progress: `v2.2`)* | Done (`454`-prob LCB, `1,066`-prob paired audit, `5`-seed re-audit) | `v1.0` early-stopped at Step 40 with `~1.5%` mean / `3.55%` max `\|tanh(gs)\|` and zero LoRA (`0–2 pp` over Stock `T=1`). `v2` uses full gate travel, `40`-layer readout guards (`L12..27` core, frozen `L36..39`), and progressive margin / `d=1` focal SFT. |
| **`Qwen3.8-Flash-Next`** | `Merged v3.1` (`ckpt_final.safetensors`) | **NO** *(for `<think>` + `Direct -> T=1` routing)* | **Only if previously benchmarked at `TP >= 2` (`loopedqwen-next#10`)** | Paired same-engine 3-bit DGX Spark evals (`loopedqwen-next#3`) already confirm `+13.3 pp` greedy (`p=0.0025`) and `37/40` (`92.5%`) `LCB v6` at `T=2, ω=0`. `PR #10` fixed a `TP >= 2` serving bug (`2×` shared-expert LoRA), not training. Only re-train (`v4`) if you want single-adapter `Direct` parity without `T=1` routing. |
| **`Qwen3.8-27B` (Dense)** | `Looped-Qwen3.8-27B` | **NO** | **NO** | Mature dense checkpoint; unaffected by MoE `shared_expert` TP bugs (`loopedqwen` already gated `_RowParallelLoRALinear` on `base.reduce_results`). |

---

## [2026-12-26] Deep Repository Review & Adversarial Hardening (`eb94276`)

### 1. Training Effectiveness, Turn Encoding & Decontamination Fixes *(Affect Future Training Runs & Dataset Builds Only)*
- **Tokenizer Truncation Removal, Kept-Turn Effort & Added-Token Spoofing Protection (`src/exl3_mlx/dsv41_turns.py`, `dsv41_chat.py`, `tools/loop_eval_build.py`, `tools/loop_code_evalsrc.py`):**
  - Stripped inherited `truncation` and `padding` directives across all `DeepSeek-V4.1-Flash-1017` / `DeepSeek-V4.1-Flash-1214` tokenizer invocations and recompiled `_fast` so `tokenizer_config.json` caps never silently truncate long contexts.
  - Updated `conversation_row` (`mode_and_eff`) to determine `thinking` mode and `Reasoning Effort` strictly from kept reasoning turns (ignoring historical turns stripped before the final user message) and accounted for dynamic system/effort header token slack when pruning candidate prefixes under `max_tokens`.
  - Routed `Encoder.row` / `Encoder.rows_batch` (and `loop_eval_build.py` spans) through origin-aware `TurnEncoder` whenever any added-token literal (`<｜User｜>`, `<｜Assistant｜>`, `<think>`, `</think>`, DSML tags) appears in text, preventing literal substrings from forging structural token IDs.
- **Looped SFT Objectives, State Hygiene & Horizon Serialization (`src/exl3_mlx/loop_sft.py`, `loop.py`, `tools/loop_sft_train.py`, `tools/b20_r0_train.py`, `tools/loop_eval.py`):**
  - Enforced unmasked `think_end` (`loss_start <= think_end < len(ids)`), `think_tokens >= 0`, and `row_objective` span bounds; gated `want_kl` / `need_teacher_for_rows` on non-empty `rel`; skipped zero-length scored spans in `val_nll`; saved/restored `model.control` + `model.loop_cd_omega` in `val_nll_multi`; reset `set_lora_round(cfg.lora_round or "trainer")` in `LoopSFT.__init__`; and ignored one-shot `warmstart_*` keys on `--resume`.
  - Aligned `loop_sft_train.py` `--gate-lr-mult` default to `20.0`, validated `val + long_val` rows via `check_row`, and fixed `--control` validation depth records; recorded the pre-registered `judged` step (`112`) rather than final `step` (`224`) in `b20_r0_train.py` `JUDGED`; restored `model._orig_spec` and deduplicated `refs` across multi-arm runs in `loop_eval.py`.
  - Added `horizon_cond` to `LoopSpec` and full `loop.entry.horizon.p{q}_r{rem}.{gs,gm}` <-> `entry_horizon` tensor round-tripping in `loop.py` and `tools/loop_export_sushi.py` (including bidirectional `check()` validation and clean `--zero` exports).
- **Trace `<think>` Sanitization & Prompt-Only Decontamination (`tools/loop_data_build.py`, `tools/loop_decontam.py`):**
  - Hardened `split_think` and empty-string `reasoning=""` handling so unclosed or stray `<think>` / `</think>` tags never leak into supervised answers, scanned all user turns on multi-turn rows, decoded prompt-only prefixes (`input_ids[:loss_start]`) for `--exclude` matching across short and long eval prompts, and added case-insensitive + fork-aware (`owner/repo` -> bare benchmark repo name) GitHub decontamination.

### 2. Zero-ULP Training Fast Paths, Checkpoint Atomicity & Host Guards *(Bit-Exact — Zero Weight Drift)*
- **`0`-ULP Vocab-Head & Host-Cache Skips (`src/exl3_mlx/suffix.py`, `block.py`):**
  - Short-circuited `row_head_tokens` when `not np.any(scale)` (skipping `[S, 129280] × 5120` backward GEMMs, FP32 softmax, and `mx.vjp(final_collapse)` on zero-cotangent rows) and pre-checked `_HOST_ECACHE` byte budget before `astype(mx.float16)` + synchronous `mx.eval` + `np.array` when full (subtracting overwritten entry bytes in `_cache_put`).
- **Atomic Optimizer Moments, Emergency Recovery & Checkpoint Saves (`src/exl3_mlx/loop.py`, `loop_sft.py`, `tools/r0_train.py`, `tools/b20_r0_train.py`):**
  - Caught FP32 total gradient norm overflow and staged Adam `(m, v, t)` updates atomically in `clip_and_adam_groups` so `LoopSFT.train_step`'s emergency recovery checkpoint on `FloatingPointError` never persists partially updated moments; staged `save_ckpt` via `.tmp.{pid}` directories before rename.
- **Power & GPU-Lock Process Guards (`tools/power.py`, `tools/with_gpu_lock.sh`, `tools/run_guard.sh`, `tools/launch_guarded.sh`):**
  - Failed closed (`"no AC power"`) when `pmset` fails or reports non-AC power without a battery on macOS; replaced `others_in_group()` in `with_gpu_lock.sh` with a Bash-3.2-safe `perl` `pgrep` pipe (eliminating 5s exit stalls from pipeline self-matches) and bound `caffeinate -w` to the job PID; extended `run_guard.sh` to `loop_sft_train.py` with remote `~/` expansion and mid-flush JSONL resilience.

### 3. vLLM Serving Plugins (`vllm_loop_next`, `vllm_loop`, `vllm_looped_dsv41`) *(Runtime-Only — Re-Evaluate Affected Configs, Do Not Re-Train)*
- **`PhaseGateTracker`, Async Scheduling & CUDA Graph Safety (`vllm_loop_next/dsv41_loop/phase_gate.py`, `plugin.py`, `sm121_tilelang.py`):**
  - Locked `PhaseGateTracker` buffer capacity after CUDA graph capture (`mark_graphs_captured()`, preventing post-capture `row_*` pointer invalidation), preserved `halt_head` inside captured `FULL_DECODE_ONLY` graphs when `allow_dynamic_override` or `default_halt_threshold > 0` is active while skipping eager non-halting `.item()` GPU syncs, restored full tracker capacity after `DualDepthCudaGraphDispatcher.capture_extra_depths`, fixed non-speculative `--async-scheduling` `opt_lag` (`n_draft == 0`), and inferred `req_prefill` when `is_prefilling is None`.
  - Fixed `_swiglu_clamp_bf16` (`limit > 0.0`), `ced_decoder_start < core_start` & `aux_hidden_state_layers` boundary checks, `ced_indices` `gather_rows` without clobbering `row_coda_lora_mask`, `topk_indices_buffer` snapshotting, `anchor_h.clone()`, and `effective_control` (`depth=1, cd_omega=0.0`).
- **5D/Strided KV Copy, Mixed-Depth Horizon Gates & TP Sharding (`vllm_loop_next`, `vllm_loop`, `vllm_looped_dsv41`):**
  - Supported 5D `[2, num_blocks, page_size, H, D]` KV planes (including `num_blocks == page_size` and non-contiguous inner strides in-place), `lora_round` (`"trainer"` vs `"sushi"`, all-reducing FP32 RowParallel partials before single BF16 rounding), uneven TP `partition_sizes`, `TP=4` (`640×4`) and `TP=8` (`384×8`) Hopper FP8-padded `shared_experts` in `vllm_looped_dsv41`, per-token horizon gates (`resolve_entry_gates_per_token`), MLP `stream_softmax`, `delta_rms_match`, `WeakKeyDictionary` device caching, and strict SHA-256 / `isfinite` / unconsumed-key validation across all bundle and halt-head loaders.

### 4. Benchmark Sandboxes, Studio/CLI & Multi-Node Cluster Hardening
- **Untrusted Code Sandboxes (`tools/bench/lcb_eval.py`, `agentic_tool_eval.py`, `swe_mini.py`, `summarize_benchmarks.py`, `tools/loop_generate_verify.py`):**
  - Dropped `HOME` / `PYTHONPATH` from `ENV_KEEP`, added `(deny signal (target others))` to macOS `sandbox-exec` profiles, enforced `python -I`, process-group `SIGKILL` with bounded pipe close on timeout and `0o700`-resilient temp cleanup, hid functional test cases inside a popped local frame while preserving `__main__` `unittest.main()` discovery, instantiated fresh `Solution()` per test case, rejected `bool == int`, blocked per-segment symlinks and catastrophic regex backtracking (ReDoS) in `agentic_tool_eval.py`, and serialized `py_perf` under `_PERF_LOCK`.
- **Studio, CLI, Remote HTTP Loader & Cluster Scripts (`src/exl3_mlx/studio.py`, `sft.py`, `sft_cli.py`, `ktune_cli.py`, `remote.py`, `tools/friend_eval/*`, `vllm_loop/scripts/run_vllm_fullres_eval.sh`, `vllm_looped_dsv41/run/run_main.sh`):**
  - Enforced `0o700` permissions + shutdown cleanup on `StudioState.directory`, pre-validated `prepare` target directories before writing configs, guarded CLI arguments against leading-dash option injection, fixed coarse-clock `stop.request` `st_mtime_ns` races, hardened `remote.fetch_linear` against path/query traversal and `bool`/non-dict headers, defaulted unauthenticated `vllm serve` and Ray dashboard binds to `127.0.0.1`, replaced `--inplace` shard `rsync` with `--partial-dir`, single-quote-escaped remote SSH paths, and scrubbed `.safetensors` `__metadata__` headers with 8-byte alignment padding + refreshed SHA-256 manifest digests.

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
