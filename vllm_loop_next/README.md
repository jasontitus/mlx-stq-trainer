# `vllm_loop_next`: Phase-Gated, `wo_a`-Free & Dynamic-Depth `vLLM` Runtime for `Looped-DeepSeek-V4.1-Flash-1214`

Zero-fork `vLLM` general plugin (`vllm.general_plugins` -> `dsv41_loop:register`) serving **[`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214)** across:
- **Hopper (`SM90`):** `4× H200` (`141 GB × 4`, `TP=4`) / `4× H100 NVL` / `8× H100` (`TP=8`)
- **Blackwell Server (`SM100` / `SM120`):** `4× B200` (`180 GB × 4`) / `4× RTX PRO 6000 Blackwell` (`96 GB × 4`)
- **NVIDIA DGX Spark (`SM121` GB10):** `4×` / `8× 128 GB` unified LPDDR5x nodes (`TileLang` MXFP8/MXFP4)

See [`DESIGN_NEXT.md`](DESIGN_NEXT.md) for the full kernel-level architecture, SWA KV-cache proofs, and latency breakdown.

---

## Key Upgrades Over Legacy `vllm_loop`

1. **`<think>`-Only Phase-Gating (`DSV41_LOOP_PHASE_GATE=1`):**
   - Tracks `DeepSeek-V4.1-Flash-1214` `<think>` (`128821`) and `</think>` (`128822`) transitions directly from vLLM's host UVA token table (`zero` GPU->CPU syncs, chunked-prefill aware, and `DSpark` / `--async-scheduling` draft-rewind safe).
   - Runs full recurrent depth (`T=2/3` + `LoopCD`) strictly inside `<think>...</think>`, then drops post-`</think>` code, tool calls, and non-thinking chat responses to unlooped `FAST_T1` (`T=1`, zero coda LoRA) while mirroring `528`-byte paged SWA KV records across skipped pass caches (`DSV41_LOOP_PHASE_GATE_SWA_MIRROR=1`) so multi-turn prefix caching remains 100% intact.
2. **`wo_a`-Free `7-Site r=24` + `L36–39` Coda Folding (`DSV41_LOOP_WO_B_FOLD=1`):**
   - Designed for the `wo_a`-free `7-site` (`wq_a,wkv,wq_b,wo_b,w1,w2,w3`, `r=24`) core (`L24–35`) + 4-layer coda (`L36–39`) adapter layout (or `DSV41_LOOP_SKIP_WO_A=1` on legacy 8-site exports).
   - Algebraically pre-folds frozen block-32 UE8M0 FP8 `WO-A` into `wo_b.lora_a` ($M = W_{\text{wo\_a}}^\top A_{\text{wo\_b}} \in \mathbb{R}^{(G_{\text{local}}\cdot 4096)\times r}$) once at weight load before CUDA Graph capture, letting stock `WO` projections execute unmodified with `(xq, sf)` hot in L2 and eliminating `~208–234` MXFP8 dequant/recast kernel launches per `T=3` decode step.
3. **`L35` Per-Token Adaptive Halting Head (`DSV41_LOOP_HALT_TAU=0.50`):**
   - Auto-discovers `<DSV41_LOOP_DIR>/halt_head.safetensors` (`5,125` BF16 parameters, `~10.5 KB`: `stream_w [4]`, `w_halt [5120]`, `b_halt [1]`; also supports horizon-conditioned `entry.horizon.*` gates).
   - Evaluates `p_halt = sigmoid((collapse(x_L35) @ w_halt) / rms(collapse(x_L35)) + b_halt)` at each core exit pass, halting settled tokens branchlessly under CUDA graphs and breaking out early with SWA KV mirroring in eager mode (`DSV41_LOOP_HALT_EARLY_EXIT=1`).
4. **Hopper/Blackwell & `SM121` `DualDepthCudaGraphDispatcher`:**
   - Hooks `DeepseekV41ModelState` and `ModelCudaGraphManager` on **both** Hopper/Blackwell (`SM90`/`SM100`, `_install_hopper_state_and_graph_hooks`) and DGX Spark (`SM121`, `_install_sm121_state_and_graph_hooks`) under `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
   - Captures dedicated `FAST_T1` (`depth=1`, plus `depth=2` when `DSV41_LOOP_DYNAMIC_DEPTH=1` at `depth >= 3`) CUDA graphs sharing the primary memory pool and persistent output buffers, switching to unlooped `T=1` graph replay via a single host integer check whenever all active batch rows are outside `<think>`.
5. **Per-Request Dynamic Depth & `LoopCD` (`DSV41_LOOP_DYNAMIC_DEPTH=1`):**
   - Boot `vllm serve` once at ceiling `DSV41_LOOP_DEPTH=3` and override depth, `LoopCD`, phase-gating, or halting threshold per request with zero server reboot via OpenAI `extra_body.vllm_xargs`:
     ```json
     {
       "extra_body": {
         "vllm_xargs": {
           "loop_depth": 2,
           "loop_cd_omega": 0.20,
           "loop_cd_ref": "prev",
           "loop_phase_gate": true,
           "loop_halt_threshold": 0.50
         }
       }
     }
     ```

---

## Install & `vllm serve` Quickstart

> [!NOTE]
> Install only one `dsv41_loop` plugin package (`vllm_loop_next` **or** legacy `vllm_loop`) per Python environment, as both register the `vllm.general_plugins` entry point `dsv41_loop = "dsv41_loop:register"`.

```bash
# 1. Download Looped-DeepSeek-V4.1-Flash-1214 adapter & install vllm_loop_next:
python3 -m pip install -U huggingface_hub
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214 \
  --local-dir ~/.dsv41-loop/Looped-DeepSeek-V4.1-Flash-1214
pip install --no-deps ~/.dsv41-loop/Looped-DeepSeek-V4.1-Flash-1214/vllm_loop_next
python3 -c "import importlib.metadata as m; assert any(e.name == 'dsv41_loop' for e in m.entry_points())"

# 2. Launch vLLM with Phase-Gating, WO-B folding, L35 Halting Head, and Dynamic Depth:
unset PYTORCH_CUDA_ALLOC_CONF
DSV41_LOOP_DIR=~/.dsv41-loop/Looped-DeepSeek-V4.1-Flash-1214 \
DSV41_LOOP_DEPTH=3 \
DSV41_LOOP_CD_OMEGA=0.20 \
DSV41_LOOP_CD_REF=prev \
DSV41_LOOP_PHASE_GATE=1 \
DSV41_LOOP_WO_B_FOLD=1 \
DSV41_LOOP_HALT_TAU=0.50 \
DSV41_LOOP_DYNAMIC_DEPTH=1 \
vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tensor-parallel-size 4 \
  --language-model-only \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --kv-cache-dtype fp8_ds_mla \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 69632 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-swa-bounded-replay \
  --trust-remote-code
```

---

## Zero-GPU Unit Tests

```bash
pytest vllm_loop_next/tests/test_vllm_loop_next.py
```
