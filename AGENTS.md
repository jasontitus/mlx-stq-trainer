# Agent Engineering & Optimization Guardrails (`mlx-stq-trainer`)

## Hard Zero-Spend Rule (NEVER Spend `$0.01+` Without Asking First)

- **Hard Ban on Unapproved Paid Cloud / API Spend (`$0.00` Default):** NEVER spend a single cent (`$0.01+`) on **any** paid API, serverless LLM endpoint (`DeepInfra`, `OpenAI`, `Anthropic`, `Together`, `Fireworks`, etc.), cloud VM (`GCP`, `AWS`), or GPU pod (`RunPod`) without **asking the user first**, quoting the projected dollar cost, and receiving explicit user approval.
- **Local-First Mandate:** Default all generation, trace synthesis, and evaluation to **100% local Apple Silicon** (`128 GB M5 Max`, `128 GB Mac Studio M1 Ultra`, `64 GB M2 Max`) at `$0.00` cloud spend.

## Mandatory Pre-Optimization Gate (Never Waste Rounds on Ineffective Optimizations)

Before writing or benchmarking **any** Metal kernel, MLX op fusion, CPU/AMX helper, or runtime/streaming optimization, verify **all five gates up front**. Reject any candidate that fails a gate before writing code:

1. **Gate 1 — Verify the Live Execution Path First (Zero Dead/Bypassed Code):**
   - Confirm via live profiler trace (`metal-xray`, `cpu-xray`, or runtime counters) that the target function/kernel is actually executed in the active configuration (e.g., Cooler `.mlx` stream vs. legacy fallback, `QMM` vs. `STQ` path). Never optimize a bypassed path.
2. **Gate 2 — Amdahl's Law End-to-End Share (`>= 2%` Wall-Clock Floor):**
   - Measure `t_target / t_step_or_token` before coding. Never spend an optimization round on a sub-`1%` micro-kernel (`0.025%` end-to-end) or on GPU micro-optimizations when end-to-end latency is physically clamped by sustained SSD/memory bandwidth churn.
3. **Gate 3 — Full Production Shape Matrix & Wire-Settled Multi-Pass ABBA:**
   - Benchmark across the full production shape matrix (short prefill, single-token decode, long-context `4k–32k`, and prime/unaligned canary tails) and multi-pass steady-state working-set churn under `tools/with_gpu_lock.sh` Palindromic ABBA — never a single small shape or cold 1-pass run.
4. **Gate 4 — `0`-ULP Bit-Exactness for Speculative / Looped Execution:**
   - Non-associative FP32 split-reduction changes (`~1 ULP`) shift speculative decoding (`DSpark` / MTP) KLD acceptance and `T>1` MoE routing trajectories. Require `0`-ULP bit-exactness (or verify `route_flips == 0` and zero draft-acceptance loss on fixed-token forward passes).
5. **Gate 5 — Upstream Open-PR Check First:**
   - Check `gh pr list --state open` on target upstream repos before starting optimization rounds to avoid duplicating in-flight PRs.

## Mandatory Cloud GPU / RunPod Evaluation Guardrails (Zero Wasted Multi-GPU Pod Time)

1. **Never Point `vllm serve` at a RunPod `GlobalVolume` (`FUSE.GEESEFS`):**
   - `NetworkVolume` (`US-CA-2` `<network-volume-id>`) is VAST NFS (`10+ GB/s`), whereas `GlobalVolume` (`<global-volume-id>`) is S3-backed `FUSE.GEESEFS` where `vLLM`'s multi-rank `mmap` loader stalls on 4 KB page faults across `94.56 GiB` Engram shards. Outside `US-CA-2`, allocate `disk: 530` GB pod-local NVMe and pull directly to local NVMe with **authenticated `HF_TOKEN` + `HF_HUB_ENABLE_HF_TRANSFER=1`** (`~3 min` pull, `2m35s` `vLLM` load).
2. **Test Storage/Plugin Setup on a `$0.24/hr` CPU Pod, Never a `$21/hr` GPU Pod:**
   - Verify all `model.safetensors.index.json` shards (`48/48` regular files, exact sizes, `os.sync()` before teardown), `wo_a_groups % tp_size == 0` (`TP` in `{1, 2, 4, 8}`, never `TP=6`), and `dsv41_loop` unit tests before spawning GPU pods.
3. **Direct SSH + Explicit PID Files Only (No `/exec` Beyond SSH Key Drop, No `pgrep -f` / `pkill -f`):**
   - RunPod REST `/v2/pods/{id}/exec` caps commands at 4 KB, returns `exitCode: None` near 24s, and causes `pgrep -f` / `pkill -f` to self-match `/bin/bash -c`. Use direct SSH and explicit PID files.
4. **Match `reasoning_effort` Between `TurnEncoder` Training (`"medium"`) and `vLLM` Eval:**
   - Evaluate concise-CoT adapters with matched `reasoning_effort="medium"` (or `max_tokens >= 32768` if specifically testing `"high"`) so `max_tokens=16384` never truncates `<think>`, and always set server-side `stopAt` + `finally:` pod termination.

## Mandatory Benchmark & Publication Reporting Guardrails

1. **Always State Exact Model Version & Checkpoint Identifiers Everywhere:**
   - Never write unversioned or ambiguous model names (such as bare `DeepSeek`, `DeepSeek-V4.1-Flash`, `"Stock Cloud"`, or `"Raw Frontier Model"`). Always state the exact version tag and parameter/memory tier across prose, headings, tables, footnotes, chart axes/legends, and social cards (e.g., **`DeepSeek-V4.1-Flash-1214`** vs. `1017`, **`Mistral 5 Nano (95B-A7B)`**, **`Inkling-2-Mini (26.4B-A3.4B, ~18.6 GB on 32 GB+ Macs)`**).
2. **Report Wall-Clock Time With Exact Timing Hardware:**
   - Report pure wall-clock runtime (`wall_ms` / `gpu_us`) together with the exact hardware where timing or token/s throughput was measured, using PMU cycle counters only as an internal anti-turbo-drift check.
