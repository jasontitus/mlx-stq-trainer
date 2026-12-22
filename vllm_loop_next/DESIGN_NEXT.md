# `vllm_loop_next` — SM121 TileLang Systems Architecture & Upgrades A/B/C

## 1. Context & Measured Performance Baseline (4× DGX Spark GB10, TP=4)

On `DeepSeek-V4.1-Flash-1214-UNCENSORED-FP8` (`cand5`, `40` layers `L0–39`, `kv_source_layer_ids=[2,8,14,20]`, `candidate_source_layer_id=20`, `sliding_window=128`, `dspark_target_layer_ids=[37,38,39]`, `o_groups=8`, `o_lora_rank=1024`, `hidden_size=5120`, `hc_mult=4`):

| Serving Mode | Direct Code ITL / e2e (`103` tok, `T=0`) | Think `effort=high` ITL (`16` tok) | `Agentic19` Single-Turn / Eff Batch | `LCB53 @ 64K` (`c=4`) |
| --- | --- | --- | --- | --- |
| **Unlooped `cand5` `1214` (`T=1`, `FULL_AND_PIECEWISE` + DSpark MTP 5)** | **`5.30 ms` (`188.8` ITL / `159.4` e2e tok/s)** | **`9.89 ms` (`101.1` ITL tok/s)** | **`83.1` / `160.0` tok/s** (`18/19`) | *(Track 1C pending)* |
| **Zero-Shot Looped `v41-000060` (`T=3 + LoopCD ω=0.3`, `FULL_DECODE_ONLY`)** | `9.28 ms` (`107.8` ITL / `92.0` e2e tok/s) | `12.11 ms` (`82.6` ITL tok/s) | `57.5` / `114.2` tok/s (`17/19`) | `27.2` / `101.3` tok/s (`48/53`) |
| **Observed Gap (`T=1` vs `T=3`)** | **`1.75×` slower (`+3.98 ms/tok`)** | `1.22×` slower | `1.45×` slower | — |

The `+3.98 ms/tok` looped latency penalty decomposes into three orthogonal systems bottlenecks:
1. **Unconditional post-`</think>` looping:** Final code blocks, JSON/DSML tool calls, and non-thinking chat responses execute all `T=3` passes (`64` effective layers vs `40`) + coda LoRA even after reasoning has finished.
2. **`wo_a` BF16↔MXFP8 dequant/recast round-trip (`sm121_tilelang.py:93–123`):** Every adapted layer (`12` core × `(T-1)` passes + `2–4` coda = `26–28` invocations/step at `T=3`, `14–16` at `T=2`) intercepts `TileLangWOProjection`, dequantizes `WO-A` MXFP8 `(xq, sf)` to FP32→BF16 via 5 eager elementwise kernels, adds grouped `wo_a` LoRA (`8` groups = `9.18M` params = `33.40%` of all LoRA weights), recasts back to MXFP8 via `pdl.per_token_cast`, and breaks L2 residency of `(xq, sf)` between `WO-A` and `WO-B`.
3. **Uniform static depth across all requests & tokens:** Every request in the server is locked to a single restart-time `(DSV41_LOOP_DEPTH, DSV41_LOOP_CD_OMEGA)` and every token inside `<think>` runs identical depth regardless of difficulty.

`vllm_loop_next` eliminates all three bottlenecks while preserving 100% backward compatibility when all new flags default to off.

---

## 2. Upgrade A — Zero-Retrain Phase-Gated `<think>`-Only Looping (`DSV41_LOOP_PHASE_GATE=1`)

### 2.1 Verified DeepSeek-V4.1-Flash-1214 Tokenizer & Template Contract

Verified directly against `/data/models/DeepSeek-V4.1-Flash-1214/tokenizer.json`, `/data/models/DeepSeek-V4.1-Flash-1214-UNCENSORED-FP8/tokenizer.json`, and `vllm/tokenizers/deepseek_v41_encoding.py:18,576–584`:

- `<think>` = **`128821`** (`DSV41_THINK_START_TOKEN_ID`)
- `</think>` = **`128822`** (`DSV41_THINK_END_TOKEN_ID`)
- `<｜User｜>` = **`128803`** (`DSV41_USER_TOKEN_ID`), `<｜Assistant｜>` = **`128804`**, `<｜end▁of▁sentence｜>` = **`1`** (`DSV41_EOS_TOKEN_ID`).
- In thinking mode (`effort=low|medium|high`), `deepseek_v41_encoding.py` terminates the generation prompt with `<｜Assistant｜><think>` (`128821`), so decode begins with `in_think = True`.
- In chat / non-thinking mode (`thinking=False`), the prompt terminates with `<｜Assistant｜></think>` (`128822`), so decode begins with `in_think = False` and immediately executes at `T=1` fast speed.
- `advance_think_phase()` (`dsv41_loop/phase_gate.py:154`) updates state **inclusive** of `input_ids[i]` because row `i` predicts token `i + 1`: `<think>` flips `True` (predicting the 1st reasoning token at `T=2/3`), while `</think>` flips `False` (predicting the 1st code/tool token at `T=1`).

### 2.2 Engine Hook Seams (`DeepseekV41ModelState` + `ModelCudaGraphManager`)

Mirrors `spark-ds41f`'s own `DeepseekV41ModelState.steering` pattern (`vllm/models/deepseek_v4_1/nvidia/model_state.py:156–173, 473–507, 710–715`):

1. **Request Lifecycle (`add_request` / `remove_request`):** `PhaseGateTracker` (`dsv41_loop/phase_gate.py:267`) registers each request's committed `<think>` phase up to `num_computed_tokens` and its validated `RequestLoopControl`.
2. **Host UVA Token Sync, Chunked Prefill & Async/DSpark Rewind Safety (`prepare_phase_gate_step_from_vllm`, `sm121_tilelang.py:1334`):**
   - Resolves `RequestState.all_token_ids`'s real host UVA view via `get_host_token_table()` (`dsv41_loop/phase_gate.py:212`, reading `StagedWriteTensor._uva_buf.np` per `vllm/v1/worker/gpu/buffer_utils.py:131–162`, with `.np`/`.cpu` fallback — **zero GPU→CPU synchronization**).
   - Because live vLLM v2 `InputBatch` (`input_batch.py:62–115`) carries GPU-only `input_ids`, prefill chunks are scanned directly from CPU `rec.prefill_tokens[start:stop]` using `input_batch.num_computed_prefill_tokens_np` so fresh thinking prompts (`num_computed_tokens=0`) enter decode with `committed_in_think=True` and chat prompts (`</think>` suffix) enter immediately in `FAST_T1`.
   - Under `--async-scheduling` + `DSpark` (`states.py:63–64`, `mamba_hybrid.py:256`), `req_states.num_computed_tokens_np` is an optimistic upper bound that can lead GPU `post_update` or retract after rejected drafts. `sync_committed_from_history()` clamps decode reads by `optimistic_lag = num_draft_tokens + 1` (preventing stale reused-slot reads!) AND maintains a safe checkpoint for O(N) vectorized numpy rewind rescans whenever `safe_target` retracts.
3. **Dual-Depth `FULL_DECODE_ONLY` CUDA Graph Dispatch (`DualDepthCudaGraphDispatcher`, `sm121_tilelang.py:423`, installed via `_install_sm121_state_and_graph_hooks`, `sm121_tilelang.py:1367`):**
   - Hooks `ModelCudaGraphManager.capture` (`vllm/v1/worker/gpu/cudagraph_utils.py:1068–1286`) to capture primary graphs (`self.graphs` at `server_max_depth`) plus lightweight alternate-depth graphs (`depth=1` `FAST_T1`, and optional `depth=2` when `DSV41_LOOP_DYNAMIC_DEPTH=1` and `depth >= 3`) reusing `self.pool` (~15–30 MB for 20 sizes) and preserving `graph_capture_resources` separately per depth so no captured tensor is prematurely freed.
   - Both primary and alternate captures share the exact same persistent `ModelCudaGraphManager.hidden_states` / `aux_hidden_states` output buffers (`cudagraph_utils.py:1116–1129`).
   - On `run_fullgraph(batch_desc)`, a single host integer check (`step_max_depth`) selects the `FAST_T1` graph whenever all requests in the batch are outside `<think>` — delivering full unlooped `T=1` decode latency (`~5.3 ms/tok`, `188.8 tok/s` ITL, full `DSpark` unlooped acceptance on `dspark_target_layer_ids=[37,38,39]`)!

### 2.3 SWA Cache Integrity Proof (Mixed Batches & Prefix Caching)

All 4 global MLA KV sources (`kv_source_layer_ids=[2,8,14,20]`) and `candidate_source_layer_id=20` lie strictly below `core_start=24`. Only the 128-token per-pass SWA caches (`attn._base_swa_cache_layer`, `attn.pass_swa_caches[0..T-2]`) and `indexer.k_cache` (`[24,28,32]`) are written inside `L24–35`:

- **Mixed Batch (`Req A` in `<think>`, `Req B` post-`</think>`):**
  - Core passes `0..step_max_depth-1` execute on the full batch tensor so `attn_metadata` (`query_start_loc`, `slot_mapping`) and all per-pass SWA writes stay 100% populated with zero holes.
  - At `L35` exit, branchless `update_core_exit_state()` (`dsv41_loop/phase_gate.py:823`) + `finalize_core_exit()` (`dsv41_loop/phase_gate.py:884`) selects `(s_first, pre_first)` with `omega=0` (`loop_cd_per_token`, `dsv41_loop/math_ops.py:97`) for `in_think=False` rows, and sets `row_coda_lora_mask[t] = 0.0` so `L36–37` coda LoRA hooks (`lora_addmm_masked`, `dsv41_loop/math_ops.py:377`) apply exact zero delta. Result: post-`</think>` rows are **bit-identical to unlooped `T=1`** inside mixed batches.
- **Unified Post-Pass Paged SWA KV Mirror (`mirror_swa_pass_kv`, `plugin.py:568` + `copy_swa_cache_slots`, `math_ops.py:215`):**
  - Suppose Turn 1 emits post-`</think>` tokens filling a 256-token KV block, and Turn 2 hits prefix cache right up to that block boundary before opening `<think>` within `< 128` tokens (`sliding_window=128`), OR Upgrade C's `DSV41_LOOP_HALT_EARLY_EXIT=1` breaks out of the core loop early at `p = 0` or `p = 1`. Leaving `pass_swa_caches[p..T-2]` unwritten would expose stale SWA slots to subsequent tokens!
  - Immediately after the final executed core pass `p` (both on `FAST_T1` / `active_depth < cfg.depth` AND right before `break` on eager `halt_early_exit`), `mirror_swa_pass_kv()` copies the already-quantized `528`-byte SWA records (`cache_writer.py:242–252`) directly from `src_cache.kv_cache[src_slots]` into every skipped `pass_swa_caches[p_skip - 1].kv_cache[dst_slots]` via `copy_swa_cache_slots()` — covering **all** SM121 write paths (`attention_front` fused decode, `insert_context_kv`, `insert_raw_context_kv`, `sp_attention_front`) while safely ignoring negative padding slots (`slot < 0`) with zero redundant RoPE/RMSNorm/FP8 quantization!
  - **Cost of SWA KV mirror:** `12 layers × 2 caches × 528 B ≈ 12.7 KB/tok` (`< 0.02 ms/step` at 273 GB/s GB10 bandwidth — `< 0.2%` of step time) while skipping `12–24` full MoE/MLA decoder layers (`~2.0–4.0 ms/tok` saved).
- **Prefill Policy (`DSV41_LOOP_PHASE_GATE_PREFILL`):**
  - `"loop"` *(default)*: prefill runs full `T` passes so the first 128 `<think>` tokens attend to exact `pass1`/`pass2` prompt SWA states (100% training parity).
  - `"t1"`: prefill runs `T=1` with SWA KV mirroring (maximum TTFT/prefill throughput).
  - `"token"`: per-token `<think>` gating during prefill chunks.

---

## 3. Upgrade B — `wo_a`-Free Fused MXFP8 Fast Path (`_LoopedWOProjection`)

### 3.1 Exact Algebraic Fold (`M = W_wo_a^T @ A_wo_b`)

From `vllm/models/deepseek_v4_1/tilelang/wo.py:6–22, 168–178, 540–566`, `attention.py:2666–2678`, and `tilelang/gemm.py:1176–1182`:
- `o` arrives at `TileLangWOProjection.__call__(o, out)` already inverse-RoPE'd and `act_quant`'d in BF16, logically shaped `[T, G_local, 4096]` (`G_local = 2` on TP=4).
- Frozen grouped `WO-A` stores `weight: [G_local * 1024, 4096]` (`float8_e4m3fn`) and `tilelang_weight_sf: [G_local * 32, 128]` (`uint8` UE8M0 exponents, `scale = (exp << 23).view(float32)`).
- When `lora.wo_a is None` and `lora.wo_b = (A_wo_b: [G_local * 1024, r], B_wo_b: [r, 5120])`:
  $$\Delta_{\text{wo\_b}}(o) = \Big(\operatorname{concat}_{g=0}^{G_{\text{local}}-1}\big(o_g W_{\text{wo\_a}, g}^\top\big)\, A_{\text{wo\_b}}\Big) B_{\text{wo\_b}} = \Bigg(o_{\text{flat}}\,\underbrace{\operatorname{concat}_g\!\big(W_{\text{wo\_a}, g}^\top A_{\text{wo\_b}, g}\big)}_{M \in \mathbb{R}^{(G_{\text{local}}\cdot 4096) \times r}}\Bigg) B_{\text{wo\_b}}$$
- `fold_wo_a_into_wo_b_lora()` (`dsv41_loop/math_ops.py:165`) and `dequant_block32_fp8_ue8m0()` (`dsv41_loop/math_ops.py:134`) precompute `M` once in FP32 during `process_weights_after_loading` (via `_LoopedWOProjection`, `dsv41_loop/sm121_tilelang.py:60`, before CUDA graph capture!), storing `[8192, r]` in BF16 (`256 KB`/layer @ `r=16`, `384 KB` @ `r=24`, `512 KB` @ `r=32`; `3.5–7.0 MB` total across `14` layers per TP4 rank).
- Because `WO-B` is RowParallel and `attention.py:2732` performs `get_tp_group().all_reduce(local)` immediately after `self._wo_projection_weights(o, local)`, the local folded partial sums seamlessly across TP=4 ranks in the single existing all-reduce!

### 3.2 Kernel, Memory, and Latency Savings Analysis

| Metric (per adapted layer invocation) | Legacy (`wo_a` + `wo_b` LoRA) | Upgrade B (`wo_a=None`, folded `M`) | Savings |
| --- | --- | --- | --- |
| `TileLangWOProjection` base path | Hijacked (`_scratch` + split calls) | **Stock `self.inner(o, out)` unmodified** | Keeps `(xq, sf)` hot in L2 |
| MXFP8→FP32→BF16 dequant ops (`vals/exps/lshift/mul/cast`) | 5 PyTorch ops + 4 temp tensors | **0** | **-100%** |
| Grouped `wo_a` LoRA (`bmm`, `bmm`, transpose, add) | 4 ops (`1.6M` params/layer) | **0** (`-9.18M` params across 14L = `-33.40%`) | **-100%** |
| `z.contiguous()` + `pdl.per_token_cast` MXFP8 recast | 2 kernels + `_warm_casts` JIT | **0** (also skips `_warm_casts` declaration!) | **-100%** |
| `wo_b` LoRA projection | 2 cuBLASLt BF16 GEMMs (`[T,2048]@[2048,r]`) | 2 cuBLASLt BF16 GEMMs (`[T,8192]@[8192,r]`, `256 KB` `M`) | Same launch count |
| **Total extra kernels eliminated per step** | — | **`-8 to -9` kernels/layer × `26` invocations (`T=3`)** | **`~208–234` fewer launches/step (`T=3`); `~112–126` (`T=2`)** |

Fallback (`DSV41_LOOP_WO_B_FOLD=0` or mock inner without `a.weight`): still runs `self.inner.a` → `_block32_gemm(self.inner.b)` back-to-back first (preserving L2 residency and eliminating `grouped_wo_a_lora_add` + `pdl.per_token_cast`), then dequantizes `(xq, sf)` solely for `lora.wo_b`.

---

## 4. Upgrade C — Per-Request Dynamic Depth & L35 Halting-Head Interface

### 4.1 `halt_head.safetensors` Contract (`~10 KB`, `5,125` params BF16)

Aligned 1:1 with `NATIVE_1214_TRAINING_SPEC.md` Section C.3:
- Auto-discovered from `<DSV41_LOOP_DIR>/halt_head.safetensors` (or explicit `DSV41_LOOP_HALT_HEAD`) via `load_halt_head()` (`dsv41_loop/math_ops.py:664`) -> `HaltHeadWeights` (`dsv41_loop/math_ops.py:534`), opt-in activated via `DSV41_LOOP_HALT_TAU > 0` (alias `DSV41_LOOP_HALT_THRESHOLD`; `0.0` disabled by default, parsed in `LoopRuntimeConfig.from_env`, `dsv41_loop/plugin.py:104`).
- Accepts both trainer export key schemas (`w_halt`/`b_halt`/`stream_w` AND `halt.weight`/`halt.bias`/`halt.stream_weight`, plus optional 2-layer MLP `halt.w1`/`halt.w2` and per-pass `[P, D]` projections).
- Hook seam at `L35` (`core_end - 1`) in `sm121_tilelang.py` (and `plugin.py:684`) immediately after `s_next = core_exit.mhc.post(...)`:
  1. `update_core_exit_state()` computes `p_halt = halt_head.halt_probs(s_next, s_pre_curr, pass_idx=p)` and updates `halted |= (p_halt >= row_halt_threshold)` branchlessly via `torch.where` (CUDA-graph safe).
  2. In eager mode (`not is_capturing` and `DSV41_LOOP_HALT_EARLY_EXIT=1`), when `halted.all()` triggers early exit at pass `p`, `mirror_swa_pass_kv()` mirrors pass-`p` SWA KV into `pass_swa_caches[p..T-2]` **before** breaking out of the core loop (zero unwritten SWA holes!).
  3. **Future 2-Stage Split-Graph Roadmap (True `p=0` Early-Exit Speedup Under CUDA Graphs):** Split each `FULL` capture at `L35(p=0)` into Stage 1 (`L0..L35(p=0) + halt_head -> 1-bit all_halted flag`) → Stage 2a (`L36..L39` unlooped + SWA mirror) vs Stage 2b (`L24..L35(p=1..T-1) + LoopCD + L36..L39(coda_lora)`). When 75–85% of tokens halt at `p=0`, single-request decode approaches `~155–175 tok/s` while retaining `T=3` depth on the hard 15–25% tokens!

### 4.2 Per-Request Dynamic Depth & Omega (`DSV41_LOOP_DYNAMIC_DEPTH=1`)

Server boots once at ceiling `DSV41_LOOP_DEPTH=3`. Individual OpenAI API requests override depth, LoopCD, phase-gating, and halting threshold with zero server restart via `extra_body={"vllm_xargs": {...}}` (mapped to `SamplingParams.extra_args`, `vllm/sampling_params.py:347`):

```json
{
  "extra_body": {
    "vllm_xargs": {
      "loop_depth": 2,
      "loop_cd_omega": 0.25,
      "loop_cd_ref": "prev",
      "loop_phase_gate": true,
      "loop_halt_threshold": 0.55
    }
  }
}
```

- Strictly validated in `parse_request_loop_control()` (`1 <= loop_depth <= server_max_depth`, `0.0 <= loop_cd_omega <= 2.0`, `loop_cd_ref in ("prev", "first")`).
- Homogeneous `depth=1` or `depth=2` batches replay their dedicated captured graph (`DualDepthCudaGraphDispatcher`); mixed `{1, 2, 3}` batches replay the `depth=3` graph with exact per-token exit selection, per-token `loop_cd_per_token`, and per-token coda LoRA masking.

---

## 5. Combined End-to-End Speedup Projection (4× DGX Spark GB10)

| Workload | Baseline `v41` `T=3` | Upgrade A (Phase-Gate) | Upgrade A + B (`skip_wo_a`) | Upgrade A + B + C (`halt_head`, 75% `p=0` halt) |
| --- | --- | --- | --- | --- |
| **Non-thinking chat / direct code** (`0%` `<think>`) | `107.8` ITL / `92.0` e2e | **`~188` ITL / `~159` e2e (`1.75×`)** | **`~188` ITL (`1.75×`)** | **`~188` ITL (`1.75×`)** |
| **`Agentic19` coding/tool turns** (~55% think / 45% code+tool) | `57.5` single-turn | `~71–76` (`~1.28×`) | `~78–83` (`~1.40×`) | **`~80–85` (`~1.45×`, matching `T=1`)** |
| **Olympiad Math / `LCB53`** (~85% think / 15% answer) | `~82` ITL (`T=3`) | `~90` ITL (`~1.10×`) | `~100–110` ITL (`~1.25–1.35×`, `T=2` ~`130+`) | **`~140–160` ITL (`~1.7–1.9×`)** |

*(Projections combine our verified Group A `T=1` vs `T=3` measurements `#370`/`#371` with exact kernel counts from `sm121_tilelang.py`; live SM121 GPU benchmarks will be measured on Group B once Track 1 baselines complete.)*
