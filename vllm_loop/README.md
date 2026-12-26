# `dsv41-loop`: Native `vLLM` Plugin for Looped `DeepSeek-V4.1-Flash-1017`

Zero-fork `vLLM` general plugin (`vllm.general_plugins`) enabling recurrent depth (`T = 1..8+` over 12 core layers `L24–35`, coda `L36–39`) and `LoopCD-Hidden` contrast decoding on full-precision `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`MXFP4` MoE + `FP8` MLA KV cache) across:
- **Blackwell Server (`SM100` / `SM120`):** `4× RTX PRO 6000 Blackwell` (`96 GB × 4`) / `4× B200` (`180 GB × 4`) via `FlashInfer SM120`
- **Hopper (`SM90`):** `4× H100 NVL` (`94 GB × 4`), `4× H200` (`141 GB × 4`), or `8× H100` (`80 GB × 8`, `TP=8`) via `FlashMLA` *(note: `4× 80 GB H100` OOMs by ~`240 MiB` at `TP=4` because `SM90` dequantizes `MXFP8` attention weights to `BF16` at load)*
- **Merged NVIDIA DGX Sparks (`SM121` `aarch64` GB10):** `4×` or `8× 128 GB` unified LPDDR5x nodes over `200 GbE` QSFP + Ray

---

## Quickest Way: 1-Command CUDA Installer & Launcher

Inside an active Python `venv` with **`vLLM >= 0.34.1rc1`** (`uv pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_cuda.sh | bash
```

This downloads the lightweight `v41-000060` + `r5a-000300` adapters + `vllm_loop` bundle (`~250 MB`, zero macOS binaries), registers `dsv41_loop` via `--no-deps` without touching your `torch`/`vllm` wheels, reuses any cached `deepseek-ai/DeepSeek-V4.1-Flash-1017` Hugging Face snapshot (`0 GB` re-downloaded), configures `CUDA_HOME` / `libcudart.so` for `FlashInfer` / `DeepGEMM` JIT, and writes `~/.local/bin/dsv41-vllm-serve`.

---

## Manual Install & `vllm serve` Command

```bash
# 1. Download v4.1 Open-Channel adapter from Hugging Face & register plugin:
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash --local-dir ~/.dsv41-loop/Looped-DeepSeek-V4.1-Flash
pip install --no-build-isolation --no-deps -e ./vllm_loop

# 2. Serve v4.1 (T=3 + LoopCD omega=0.3 -> 90.6% Pass@1 on lcb53 @ 64k, 84.9% @ 32k) with Full Decode CUDA Graphs:
unset PYTORCH_CUDA_ALLOC_CONF
DSV41_LOOP_DIR=~/.dsv41-loop/Looped-DeepSeek-V4.1-Flash \
DSV41_LOOP_DEPTH=3 \
DSV41_LOOP_CD_OMEGA=0.3 \
DSV41_LOOP_CD_REF=prev \
vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --tensor-parallel-size 4 \
  --language-model-only \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --kv-cache-dtype fp8_ds_mla \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 69632 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-swa-bounded-replay \
  --trust-remote-code
```

---

## Same-Engine Full-Precision `LiveCodeBench v6` (`lcb53` = `45` Hard + `8` Medium) Scoreboard

| Arm (`vLLM` + `FULL_DECODE_ONLY` CUDA Graphs) | `lcb53` (`32k` Cap) | `hard45` (`32k` Cap) | **`lcb53` (`64k` Uncapped)** | **`hard45` (`64k` Uncapped)** | **`hard20_disjoint` (`64k`)** | **Mean / Median Tokens (`64k`)** |
|---|---:|---:|---:|---:|---:|---:|
| **Stock Base (`T=1`, no LoRA)** | `79.2%` (`42/53`) | `75.6%` (`34/45`) | `88.7%` (`47/53`) | `86.7%` (`39/45`) | `80.0%` (`16/20`) | `18,121` / `16,413` |
| **`1-Pass Same-LoRA` (`T=1`, `DSV41_LOOP_CONTROL_T1=1`)** | `75.5%` (`40/53`) | `71.1%` (`32/45`) | `84.9%` (`45/53`) | `82.2%` (`37/45`) | `80.0%` (`16/20`) | `14,852` / `10,752` |
| **`Anchor-Only` (`T=2`, `DSV41_LOOP_ANCHOR_ONLY=1`)** | `77.4%` (`41/53`) | `73.3%` (`33/45`) | `83.0%` (`44/53`) | `80.0%` (`36/45`) | `80.0%` (`16/20`) | `15,416` / `12,030` |
| **Published `R5-A@300` (`T=2`)** | `79.2%` (`42/53`) | `75.6%` (`34/45`) | `81.1%` (`43/53`) | `77.8%` (`35/45`) | `80.0%` (`16/20`) | `14,086` / `11,434` |
| **`v4.1` Looped (`T=2`, `ω=0.0`)** | `81.1%` (`43/53`) | `77.8%` (`35/45`) | `86.8%` (`46/53`) | `84.4%` (`38/45`) | `85.0%` (`17/20`) | `14,350` / `12,195` |
| **`v4.1` Looped (`T=3 + LoopCD ω=0.3`)** | **`84.9%` (`45/53`)** | **`82.2%` (`37/45`)** | **`90.6%` (`48/53`)** | **`88.9%` (`40/45`)** | **`90.0%` (`18/20`)** | **`14,014` / `10,282` (`-37.4%`)** |

### Mandatory Flag & Multi-Node Ray Notes
1. **`--no-swa-bounded-replay` & `FULL_DECODE_ONLY` CUDA Graphs:** `--no-swa-bounded-replay` is required whenever `DSV41_LOOP_DEPTH > 1` so per-pass `128`-token sliding-window KV caches (`L24–35`) stay isolated across recurrent passes, and `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'` captures full decode CUDA graphs (~`10×–25×` faster than `--enforce-eager` while skipping TorchDynamo bytecode tracing; `dsv41_loop` fails fast at worker init if `--no-swa-bounded-replay` is omitted or if TorchDynamo `mode != 0` is left active).
2. **Host RAM vs. Disk Offload for Engram Tables:** `DeepSeek-V4.1` has two Engram lookup layers (`1` & `14`) totaling **`47.2 GiB/rank` (`188.8 GiB` total across `TP=4`)** when `--engram-config '{"cpu_offload":true}'`. On nodes with `< 230 GiB` host RAM (including `128 GB` unified-memory DGX Sparks at `TP=4` or `TP=8`), pass `--engram-config '{"disk_offload":true}' --gpu-memory-utilization 0.80` instead (automatic in `install_cuda.sh` and [`run_friend_eval`](https://github.com/jasontitus/dsv41-loop-eval/blob/main/run_friend_eval)).
3. **Multi-Node Ray Env Propagation:** Always `unset PYTORCH_CUDA_ALLOC_CONF` (`expandable_segments` is incompatible with CUDA Graph pools) and set `VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="DSV41_LOOP_,CUDA_,NCCL_,GLOO_,TP_,TORCH_,FLASHINFER_"` so every remote Ray worker receives `DSV41_LOOP_*` and binds the adapter (verify `dsv41_loop: bound weights on tp_rank=` appears `TP` times in server logs).
4. **Fused BF16 Tensor-Core `addmm` LoRA Hooks (`52 -> 13` Kernels/Layer):** `ShardedLayerLoRA` pre-folds `scale` in `FP32` at bind time, stores `(A, B_scaled)` in `BF16` (`98.9%` bitwise `BF16` parity; set `DSV41_LOOP_FP32_LORA=1` for `FP32` debug mode), fuses `(wq_a, wkv)` and `(w1, w3)` into single rank-concatenated pairs, and accumulates via out-of-place `torch.addmm` (`0` `.clone()` copies, `0` `FP32` casts, `2.6×–2.9×` faster hook execution).
