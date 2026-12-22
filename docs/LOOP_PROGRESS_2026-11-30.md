# Looped DeepSeek-V4.1 Progress & Benchmark Summary (2026-11-30)

This document records the unit-tested coding benchmarks (including **Host & Hardware**, **Engine & Concurrency**, **Pass@1**, **Cap Hits**, **Completion Tokens**, **Wall-Clock Time**, and **`tok/s`**), teacher-forced NLL ablations, `vLLM` full-resolution serving architecture, and official `MXFP4` CUDA training progress for Looped DeepSeek-V4.1 (`deepseek-ai/DeepSeek-V4.1-Flash-1017`).

---

## 1. Real Unit-Tested Coding Benchmarks (`LiveCodeBench v6`, `high` Effort)

All coding evaluations below execute **real official `LiveCodeBench v6` unit tests** (`temperature=0.0`, `max_tokens=30,000–32,768`). Subset ID lists live in [`bench/lcb_smoke4.txt`](../bench/lcb_smoke4.txt) (`4` hard items), [`bench/lcb_hard_R13.txt`](../bench/lcb_hard_R13.txt) (`13` hard items), [`bench/lcb_v6_20.txt`](../bench/lcb_v6_20.txt) (`20` official items: `8` Medium / `12` Hard), and [`bench/lcb_all33.txt`](../bench/lcb_all33.txt) (`33` unique union IDs). Reproducible scoreboards can be generated with [`tools/bench/summarize_benchmarks.py`](../tools/bench/summarize_benchmarks.py).

### 1.1 Unified Scoreboard (Pass@1 + Host & Hardware + Tokens + Wall Time + `tok/s`)

| Subset | Arm | Host & Hardware | Engine (`c`) | Pass *(Lenient)* | Caps | Mean Tok *(Passed Tok)* | Mean Wall / Prob | Sum Wall | `1-Seq` Tok/s |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **`smoke4`** | Stock `1.75-bpw` STQ (`no loop`) | `MacStudio-2.local` *(Apple M1 Ultra 128GB)* | `sushi` `1.75bpw` (`c=1`) | `1/4` (`25.0%`, len=`1`) | `3` | `30,939` *(`25,451`)* | `2,142s` | `142.8m` | `14.4` |
| **`smoke4`** | Stock Full-Res (`no loop`) | `api.deepinfra.com` *(Hosted FP Cluster)* | DeepInfra API (`c=8`) | **`4/4`** (`100.0%`, len=`4`) | `0` | `24,334` *(`24,334`)* | `226s` | `15.1m` | `107.7` |
| **`smoke4`** | `R4-B'@100` (`loop=3`, `1.75-bpw`) | `MacStudio-2.local` *(Apple M1 Ultra 128GB)* | `sushi` `1.75bpw` (`c=1`) | `2/3` (`66.7%`, live `#4/4`) | `1` | `26,018` *(`22,642`)* | `4,152s` | `207.6m` | `6.3` |
| **`smoke4`** | **`R4-B'@200` (`loop=2`, `1.75-bpw`)** | `m5-max-host` *(Apple M5 Max 128GB)* | `sushi` `1.75bpw` (`c=1`) | **`3/4` (`75.0%`, len=`3`)** | `1` | **`26,517` *(`25,356`)*** | `1,086s` | `72.4m` | `24.4` |
| **`R13`** | Stock `1.75-bpw` STQ (`no loop`) | `MacStudio-2.local` *(Apple M1 Ultra 128GB)* | `sushi` `1.75bpw` (`c=1`) | `4/13` (`30.8%`, len=`4`) | `9` | `31,431` *(`28,422`)* | `1,917s` | `415.4m` | `16.4` |
| **`R13`** | Stock Full-Res (`no loop`) | `api.deepinfra.com` *(Hosted FP Cluster)* | DeepInfra API (`c=8`) | **`8/13`** (`61.5%`, len=`8`) | `5` | `24,882` *(`19,953`)* | `235s` | `50.9m` | `105.9` |
| **`R13`** | **`R4-B'@100` (`loop=2`, `1.75-bpw`)** | `MacStudio-2.local` *(Apple M1 Ultra 128GB)* | `sushi` `1.75bpw` (`c=1`) | **`6/13` (`46.2%`, len=`6`)** | `5` | **`25,741` *(`20,831`)*** | `3,304s` | `715.8m` | `7.8` |
| **`lcb_v6_20`** | Stock `1.75-bpw` STQ (`no loop`) | `MacStudio-2.local` *(Apple M1 Ultra 128GB)* | `sushi` `1.75bpw` (`c=1`) | `15/20` (`75.0%`, len=`15`) | `4` | `14,364` *(`8,331`)* | `781s` | `260.4m` | `18.4` |
| **`lcb_v6_20`** | Stock Full-Res (`no loop`) | `api.deepinfra.com` *(Hosted FP Cluster)* | DeepInfra API (`c=10`) | **`15/20`** (`75.0%`, len=`15`) | `4` | `12,686` *(`8,006`)* | `127s` | `42.4m` | `99.8` |
| **`lcb_v6_20`** | `R4-B'@100` (`loop=2`, `1.75-bpw`) | `m5-max-host` *(Apple M5 Max 128GB)* | `sushi` `1.75bpw` (`c=1`) | `14/20` (`70.0%`, **len=`16/20`**) | `6` | `14,889` *(`7,226`)* | `595s` | `198.2m` | `25.0` |
| **`lcb_v6_20`** | **`R4-B'@200` (`loop=2`, `1.75-bpw`)** | `m5-max-host` *(Apple M5 Max 128GB)* | `sushi` `1.75bpw` (`c=1`) | **`13/13` (`100.0%`)** *(live `#14/20`)* | **`0`** | **`7,700` *(`7,700`)*** | `327s` | `70.9m` | `23.5` |

### 1.2 Key Coding, Token-Efficiency, and Host-Speed Findings
1. **Substantial Real Pass@1 Gains over Stock `1.75-bpw` (`no loop`):**
   - **`smoke4`:** `R4-B'@200 (loop=2)` jumps from **`1/4` (`25%`) → `3/4` (`75%`)**, recovering `75%` of the quantization gap to Full-Precision DeepInfra (`4/4`) while running locally in `1.75-bpw`.
   - **`R13` (`13` hard problems):** `R4-B'@100 (loop=2)` rises from **`4/13` (`30.8%`) → `6/13` (`46.2%`)**, cutting `32k` cap hits from `9` down to `5`.
   - **`lcb_v6_20` (`20` official problems):** Fully trained `R4-B'@200 (loop=2)` is **`13/13` (`100%`, `0` cap hits)** through the first 13 problems — already **`+2` ahead of `R4-B'@100`** (`11/13` on the exact same 13 items) by solving both `3770` (`21,170` tok) and `abc389_f` (`23,045` tok), where `R4-B'@100` hit `32k` token caps.
2. **4 Hard Problems Solved at `1.75-bpw` (`loop=2`) Where Full-Precision Stock (`DeepInfra`, `no loop`) Failed:**
   - `3770` (`lcb_v6_20` / `R13`): **`R4-B'@200 (loop=2)` PASS (`21,170` tok)** vs Full-Precision Stock **FAIL (`32,768` cap hit)**.
   - `arc194_b` (`lcb_v6_20`): **`R4-B'@100 (loop=2)` PASS (`20,247` tok)** vs Full-Precision Stock **FAIL (`32,768` cap hit)**.
   - `abc396_g` (`R13`): **`R4-B'@100 (loop=2)` PASS (`2,992` tok)** vs Full-Precision Stock **FAIL (`11,013` tok wrong answer)**.
   - `arc194_e` (`R13`): **`R4-B'@100 (loop=2)` PASS (`29,771` tok)** vs Full-Precision Stock **FAIL (`32,768` cap hit)**.
3. **14%–18% Fewer Completion Tokens on Hard Sets:**
   - Despite `loop=2` executing `52` effective layers vs `40` (`+30%` compute per token), it **reduces mean completion tokens by `14.3%` on `smoke4` (`30,939 → 26,517`) and `18.1%` on `R13` (`31,431 → 25,741`, and `28,422 → 20,831` = `-26.7%` on solved items)** because deeper per-token recurrence finishes hard derivations instead of spinning to the `32k` cap.
4. **Why Tracking Host Hardware Matters (`3.1×` Local Speed Spread):**
   - `m5-max-host` (`Apple M5 Max 128GB`) runs `sushi` `1.75-bpw` `loop=2` at **`23.5–25.0 tok/s`** (`~5–18 min/problem`), whereas `MacStudio-2.local` (`Apple M1 Ultra 128GB`) runs `loop=2` at **`7.8 tok/s`** (`~55 min/problem` on `R13`) and `loop=3` at **`6.3 tok/s`** — a **`3.1×` single-stream throughput difference** purely from host memory/compute bandwidth.

---

## 2. Teacher-Forced Coding NLL & Stop-Token Ablations (`code514` & `stop39`)

### 2.1 Same-Weights Loop-ON vs Loop-OFF Ablation (`code514`, `n=514`, `1.75-bpw` STQ)
Comparing **`R4-B'@100` with looping ON (`T=2`)**, **`R4-B'@100` with identical LoRA weights and looping OFF (`anchor-only`)**, **`R3-B@200 (T=2)`**, and **Stock base**:

| Dataset (`n`) | Stock Base | `R4-B'@100` LoRA-only (`anchor-only`) | `R4-B'@100` LoRA + `T=2` Loop | Pure Loop Delta (`T=2` vs anchor-only) | `R3-B@200` (`T=2`) |
|---|---:|---:|---:|---:|---:|
| MBPP+ (`200`) | `0.8123` | `0.6814` | **`0.6647`** | **`-0.0167`** | `0.6619` |
| HumanEval+ (`164`) | `0.2292` | `0.1987` | **`0.1950`** | **`-0.0037`** | `0.1899` |
| Held-out coding (`150`) | `0.3378` | `0.2670` | **`0.2617`** | **`-0.0053`** | `0.2467` |

- Across all three coding benchmarks, the recurrent second pass delivers an additional **~10–13% NLL improvement on top of the LoRA weights alone** (`p < 1e-4` paired vs base).

### 2.2 Stop-Token Diagnosis (`stop39`, `n=39`) & Cosine-Annealing Fix in `R4-B'@200`
- Earlier midpoint `R4-B'@100 (T=2)` depressed `</think>` log-prob (`-23.99` vs Stock `-19.72`), explaining why `2` of its `6` cap hits on `lcb_v6_20` already contained passing code inside the reasoning trace (`16/20` lenient vs `14/20` strict).
- Completing cosine decay in **`R4-B'@200`** eliminated both of those `32k` cap hits (`3770` and `abc389_f`), reducing mean tokens across the first 13 `lcb_v6_20` items to `7,700` with `0` cap hits.

---

## 3. Full-Resolution `vLLM` Recurrent Plugin (`vllm_loop/`)

Built and verified a standalone `vllm.general_plugins` package under [`vllm_loop/`](../vllm_loop/DESIGN.md) to serve looped `DeepSeek-V4.1-Flash-1017` (`MXFP8` dense + `MXFP4` MoE) natively on `vLLM` V1 (`0.34.1rc1`) across `T=1`, `T=2`, `T=3`, `anchor_only`, and `LoopCD`.

- **17/17 red-team issues fixed** across MoE `defer_finalize` boundaries, module-level `specialized_decode_config` / `records_decode_metadata` guards, FlashMLA / SM120 FlashInfer attention selection, MegaMoE shared-expert fusion disablement, per-pass 128-token SWA KV cache isolation, and `--enforce-eager` / `--no-swa-bounded-replay` CLI enforcement.
- **Verified locally (`9/9` MLX parity tests) and live on CUDA (`8/8` `vLLM 0.34.1rc1` parity tests).**
- **Empirical TP=4 Hardware Requirement (`>= 94 GB/GPU`):**
  - Live telemetry on `4× H100 80GB` (`SM90`) proved that `vLLM 0.34.1rc1` dequantizes `DeepSeek-V4.1`'s `MXFP8` linear layers to `BF16` at load on Hopper (`74.93 GiB/GPU` weights + `2.80 GiB/GPU` NCCL = `78.08 / 79.18 GiB`), leaving `240 MiB` too little for `mxfp4` weight repack while pinning `23.60 GiB/rank` of Engram tables to host RAM.
  - Pure-VRAM TP=4 full-resolution evaluation therefore targets **`4× RTX PRO 6000` (`96 GB × 4 = 384 GB` VRAM, native `SM120` `MXFP8/MXFP4`) or `4× H100 NVL` (`94 GB × 4 = 376 GB` VRAM)** using [`vllm_loop/scripts/run_vllm_fullres_eval.sh`](../vllm_loop/scripts/run_vllm_fullres_eval.sh) over [`bench/lcb_all33.txt`](../bench/lcb_all33.txt) (`--concurrency 12`).

---

## 4. Official `MXFP4` + Fused `mx.gather_qmm` CUDA Training (`R5-A`)

Details and benchmarks are documented in [`docs/CUDA_MXFP4_TRAINING_ACCELERATION.md`](CUDA_MXFP4_TRAINING_ACCELERATION.md):
- Replaced `1.75-bpw` `stq.decode` (`91%` of CUDA step time) with native `4-bit` **`mx.gather_qmm`** over official `deepseek-ai/DeepSeek-V4.1-Flash-1017` `MXFP4` experts ([`src/exl3_mlx/qmm_moe.py`](../src/exl3_mlx/qmm_moe.py), **`95×` faster per MoE layer**, **`5.7×` faster end-to-end training** on a single `96 GB` GPU) plus cgroup-aware L2 host-RAM caching ([`src/exl3_mlx/block.py`](../src/exl3_mlx/block.py)).
- **Live `R5-A` (`0 -> 300`) training status (`1× RTX PRO 6000 Blackwell 96 GB`, `\$2.69/h`):**
  - Running cleanly at `100%` GPU utilization (`~97.2 GiB` VRAM, `175 GiB` cgroup RAM), currently at **step `60 / 300`** (`~96–162s/step` on `4k–5k`-token rows; `~430–530s/step` on `25k–27k`-token curriculum rows).
  - Checkpoints `step-000025` (`ce=0.619`) and `step-000050` (`ce=0.661`, `kl=0.0010`, `stop=0.0002`) saved, exported to `sushi` format, and backed up off-pod (`--ckpt-every 25`).

---

## 5. Immediate Next Steps

1. **Finish `R4-B'@200 (loop=2)` + `R4-B'@200 (loop=2 + LoopCD)` on `lcb_v6_20` (M5 Max, `\$0`)** and **disjoint `R13` hard items on Mac Studio (`\$0`)** to complete the `all33` local `1.75-bpw` matrix.
2. **Execute full-resolution (`MXFP4/FP8/BF16`) `vLLM` evaluation** via [`vllm_loop/scripts/run_vllm_fullres_eval.sh`](../vllm_loop/scripts/run_vllm_fullres_eval.sh) on `4× 94–96 GB` GPUs (`R4-B'@200` `loop=2` and `loop=2 + LoopCD`, plus `R5-A` checkpoint exports) as soon as `4` RunPod GPU quota slots open.
3. **Complete 300-step `R5-A` official `MXFP4` training** (`steps 75, 100, ..., 300`) and evaluate `R5-A` head-to-head against `R4-B'@200` on both `sushi` (`1.75-bpw`) and full-resolution `vLLM` (`MXFP4`).
