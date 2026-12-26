# Trace Generation, Verification & Decontamination Pipeline (`R5-A`)

This document describes how the training and validation trajectories for **Looped `DeepSeek-V4.1-Flash-1017` (`R5-A`)** were generated, execution-verified, decontaminated against public benchmarks, rendered into `DeepSeek-V4.1` chat tokens, cached at Layer 20, and parity-tested before training.

All scripts referenced below live in [`tools/`](../tools/) and [`src/exl3_mlx/`](../src/exl3_mlx/).

---

## 1. Dataset Overview (`R5-A`)

`R5-A` was trained on **`418` unique on-policy sequences** (`421` row entries before sequence-prefix deduplication: `392` supervised + `29` KL-only retention rows) plus **`40` held-out validation sequences** (`32` standard `val` + `8` `16k–31k` `longval`), totaling **`458` content-addressed Layer-20 prefix entries** (`2,673,221` tokens, `109.5 GB` on disk):

| Subset | Rows | Effort / Mode | Origin & Filtering | Verification |
| :--- | ---: | :--- | :--- | :--- |
| **Fresh `1017` Competitive Coding** | `197` | `high` (`75`), `low` (`50`), `Direct` | Sampled from full-precision `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`T=0.8`) on decontaminated prompts | Sandboxed `stdin/stdout` test execution + `finish_reason == "stop"` |
| **Fresh `1017` Multi-Function Bug Repair** | `43` | `high` (`75`) | Multi-invariant / multi-function buggy Python modules | Sandboxed `py_assert` deterministic unit tests (`buggy` fails, candidate passes) |
| **Fresh `1017` `TLE → AC` Optimization** | `26` | `high` (`75`) | Algorithmic `O(N^2) → O(N)` / `O(N log N)` optimization tasks | Unit tests **and** `>= 2.0×` measured wall-clock speedup over naive baseline |
| **Fresh `1017` Execution Tracing** | `48` | `low` (`50`), `Direct` | Stateful `bitmask_fsm`, `monotonic_stack`, `dp_grid`, `sliding_window` step traces | Exact final register/variable state verification (`exact_literals`) |
| **Curated Long `1017` Reasoning** | `25` | `max` (`100`) | `16k–30.7k`-token `1017` competitive-coding traces (`r4/long`) | Intact `<think>...</think>` span + valid Python `ast.parse(...)` |
| **Multi-Turn DSML Tool / Agent** | `50` | Trajectory-native | Native `v4.1flash` agent trajectories (`denovoswe`, `pupno`, `nemotron`); **0% off-policy `0731` (`scale-swe`)** | Full-turn `dsv41_turns` schema, valid JSON tool args, assistant-boundary cuts |
| **KL-Only Retention (`ret`)** | `29` | `Direct` (chat) | General instruction/chat pairs (`kind="ret"`, no CE loss — top-128 teacher KL only) | Decontaminated + non-empty response |
| **Held-Out Validation (`val` + `longval`)** | `40` | `50 / 75 / 100 / Direct` | `32` standard + `8` long (`16k+`) held-out evaluation sequences | Strictly disjoint from training (`excluded_ids` + 13-gram receipt) |

### Why Fresh Multi-Effort On-Policy Traces Were Necessary
Auditing Rounds 1–4 (`B-200` and `R4-B'`) uncovered three data-distribution artifacts that `R5-A` eliminated:
1. **Effort-Header Conditioning Cliff:** Public `1017` coding distillations were generated exclusively at `max` effort (`100`) and retroactively relabeled (`<2k → 50`, `2k–8k → 75`, `>=8k → 100`), teaching the adapter that `Reasoning Effort: 75` (`high`) *never* exceeds `8,000` tokens. Sampling `DeepSeek-V4.1-Flash-1017` natively with `reasoning_effort="high"` (`75`), `"low"` (`50`), and `"none"` (`Direct`) restored the true `2k–28k` token length distribution under `Effort: 75`.
2. **Zero Stripped Direct Fallbacks:** Earlier builds stripped `<think>...</think>` off `>16k` traces and kept the bare code as `Direct` mode, creating ungrounded answers. In `R5-A`, every `Direct` trace was genuinely generated with `thinking=False` (never stripped from truncated `<think>` traces).
3. **100% On-Policy `1017` Token Distribution:** All older `deepseek-v4-flash-0731` (`scale-swe`) trajectories were removed so neither CE nor the `T=1` KL anchor fought a cross-checkpoint distribution shift.

---

## 2. Stage-by-Stage Pipeline & Verification Gates

```mermaid
flowchart TD
    A["1. Prompt Pool & Pre-Decontam\n(tools/loop_build_r5_prompts.py)"] --> B["2. On-Policy 1017 Sampling +\nSandboxed Execution Gate\n(tools/loop_generate_verify.py)"]
    B --> C["3. Chat Rendering & Loss Masks\n(tools/loop_data_build.py)"]
    C --> D["4. Token-Level 13-Gram Decontam\n+ SHA-256 Receipt\n(tools/loop_decontam.py)"]
    D --> E["5. Layer-20 Prefix Caching +\nSHA-256 Entry Receipts\n(tools/prefix/mxfp4_b20_produce.py)"]
    E --> F["6. Real-Row S1/S2/S3 Parity Gate\n(tools/loop_sft_gate.py)"]
    F --> G["7. Recurrent Loop SFT\n(tools/loop_sft_train.py)"]
```

### Gate 1 — Prompt Construction & Pre-Generation Decontamination ([`tools/loop_build_r5_prompts.py`](../tools/loop_build_r5_prompts.py))
Before calling the teacher model, `loop_build_r5_prompts.py` builds a candidate pool (`334` prompts in `R5-A`: `160` `comp_code_high`, `45` `bug_repair_high`, `29` `perf_opt_high`, `25` `comp_code_low`, `25` `exec_trace_low`, `25` `comp_code_direct`, `25` `exec_trace_direct`) and enforces three pre-filters:
- **Reference-Solution Pre-Check:** For competitive-coding prompts with extracted `Sample Input` / `Sample Output` blocks, the upstream reference solution is executed inside a sandbox first; prompts with broken or ambiguous sample I/O are discarded before generation. Similarly, every synthetic bug-repair task verifies that `buggy_code` **fails** `tests` and `gold_code` **passes** `tests`.
- **Source-ID Exclusion:** Excludes `1,867` source/row IDs used across held-out `evalsrc-code` splits and prior rounds.
- **Pre-Generation N-Gram Filter:** Drops any candidate prompt sharing a word 13-gram with **`6,894,676` indexed benchmark 13-grams** (`LiveCodeBench v5/v6`, `HumanEval+`, `MBPP+`, `SWE-bench`, `DeepSWE`, `Terminal-Bench`, `AIME 2025`, `GPQA Diamond`) or exceeding `0.5` word 8-gram Jaccard similarity against any held-out evaluation prompt.

### Gate 2 — On-Policy Sampling & Sandboxed Execution Verification ([`tools/loop_generate_verify.py`](../tools/loop_generate_verify.py))
`loop_generate_verify.py` queries `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`temperature=0.8`, `top_p=1.0`, `max_tokens=28672`) and immediately grades every completion inside an isolated subprocess (`python3 -I`, wrapped in macOS `sandbox-exec` with `(deny network*)(deny file-write*)` outside `/tmp`, or in `bubblewrap` on Linux; the tool refuses to start without one unless `--allow-unsandboxed` is given; `6–8 s` wall-clock timeout):

1. **`stdin_stdout` (Competitive Coding):** Runs extracted Python code against every sample test case; requires exit code `0` and exact line/token match (`1e-6` relative/absolute tolerance on float-formatted outputs, exact match on integers and strings).
2. **`py_assert` (Bug Localization & Repair):** Appends deterministic unit-test assertions covering edge cases and invariants; requires exit code `0`.
3. **`py_perf` (`TLE → AC` Optimization):** Requires `100%` unit-test pass **and** times both `naive_code` and candidate code (`time.perf_counter()`), keeping only completions with **`speedup >= 2.0×`**.
4. **`exact_literals` (Stateful Execution Tracing):** Verifies that every required final register/state assignment (`lhs = rhs`) matches ground truth. The last value the answer assigns to each `lhs` is compared as a Python literal. (Until 2026-12, `rhs` found anywhere in the answer also passed, so the `exec_trace_*` rows of `R5-A` were checked more weakly than this.)
5. **Completeness & Mode-Fidelity Gate:** Even when unit tests pass, a completion is **rejected** unless:
   - `finish_reason == "stop"` (zero length-truncated or cap-hit traces),
   - `Direct` (`thinking=False`) completions contain **no** `<think>` reasoning leakage, and
   - `high` / `low` completions contain a non-empty `<think>...</think>` chain (`> 20` chars) followed by a non-empty final answer.

In `R5-A`, **`314 / 334` (`94.01%`)** candidates passed all checks (`1,752,171` completion tokens generated in `763.9 s` at `concurrency=16`, total API cost `\$0.53`); the `20` failing or mode-mismatched completions were discarded.

### Gate 3 — Exact `DeepSeek-V4.1` Chat Encoding & Loss Masking ([`tools/loop_data_build.py`](../tools/loop_data_build.py))
`loop_data_build.py` converts verified traces into `rows.jsonl` + `rows.npz` using `exl3_mlx.dsv41_chat` and `exl3_mlx.dsv41_turns` (tested against `sushi`'s pinned Jinja template in [`tests/test_dsv41_turns.py`](../tests/test_dsv41_turns.py)):
- **Origin-Aware Special Tokens:** Added-token strings appearing inside user prompts, code blocks, or tool outputs remain literal text tokens rather than forging control tokens.
- **No Mid-Answer Truncation:** Single-turn rows exceeding `--max-tokens` are dropped, never truncated (a row that is too long only with its reasoning is first re-rendered in its direct form; this tool has no flag to turn that off); multi-turn agent trajectories are cut strictly at the end of a complete assistant turn (`<eos>`), never mid-turn, and require `>= 1` supervised turn.
- **Stop-Guard Indexing:** Records exact `think_end` (`</think>`) and `<eos>` token positions so `LoopSFT` can apply the one-sided stopping penalty (`--lam-stop`, `--guard-eos`) that prevents recurrent passes from prematurely terminating `<think>` chains.

### Gate 4 — Post-Generation Token-Level Decontamination & Trainer Receipt ([`tools/loop_decontam.py`](../tools/loop_decontam.py))
Because a clean prompt could still elicit a memorized benchmark reference solution or repository URL inside `<think>` or the answer, `loop_decontam.py` runs **after** tokenization on the full decoded `input_ids` of every row:
- Checks word **13-gram containment** (`--threshold 0.2`) against problem statements, starter code, canonical solutions, patches, and unit tests across **`16` benchmark splits** (`LiveCodeBench` + `LiveCodeBench v6`, `HumanEval` + `HumanEval+`, `MBPP` / `MBPP+` / `MBPP-full`, `SWE-bench Lite` / `Verified` / `Verified-mini` / `Pro`, `DeepSWE v1.1`, and `Terminal-Bench 2.0–4.1`).
- Checks both `row["repo"]` metadata and regex-extracted `github.com/<owner>/<repo>` links in the text against benchmark repositories.
- Emits `<rows>.decontam.json` binding `rows_sha256` to the exact byte digest of the cleaned `rows.jsonl` plus SHA-256 digests of every checked benchmark ID list (`pass: true`).
- **Hard Trainer Gate:** [`tools/loop_sft_train.py`](../tools/loop_sft_train.py) calls `loop_decontam.check_receipt(rows_path)` on every training file at startup and **aborts immediately** if a `.decontam.json` receipt is missing, non-passing, or mismatched by even 1 byte.

### Gate 5 — Content-Addressed Layer-20 Prefix Caching & Parity Gates ([`src/exl3_mlx/stqtrain.py`](../src/exl3_mlx/stqtrain.py) & [`tools/loop_sft_gate.py`](../tools/loop_sft_gate.py))
Because Layers `0–20` (including `Engram` and MLA compressed KV sources) are frozen in `lora_mode="stem"`, each verified row's boundary-20 state (`h [1, S, 4, 2560]` BF16, `pre [1, S, 4]` FP32, and compressed KV tensors — `~40 KiB/token`) is precomputed once via [`tools/prefix/mxfp4_b20_produce.py`](../tools/prefix/mxfp4_b20_produce.py) (official `MXFP4`) or [`tools/prefix/b20/mlx_b20_produce.py`](../tools/prefix/b20/mlx_b20_produce.py) (`STQ`):
1. **Atomic Durable Receipts (`MlxPrefixWriter`):** Each entry writes `state.safetensors` + `entry.json` via temporary staging + `fsync`, recording `tokens_hex` (exact `input_ids[:-1]` int64 bytes), `binding_sha256` (base-model manifest hash), and `sha256` of `state.safetensors` (verified by `stqtrain.entry_receipt()`).
2. **Real-Row Pre-Training Gate (`tools/loop_sft_gate.py`):** Before launching the 300-step SFT run, `loop_sft_gate.py` verifies three invariants on real cached rows:
   - **`S1` (`T = 1, 2, 3` Init Identity):** Zero-initialized entry gates (`gs = gm = 0`) and zero-initialized LoRA `B` matrices produce **bit-identical** logprobs to the unmodified base model across `T = 1, 2, 3`.
   - **`S2` (`T = 1` Teacher Isolation):** Even after opening entry gates and perturbing `core_lora`/`coda_lora`, `teacher_states` computes the exact stock `T = 1` final hidden states **bit-for-bit** from `s_0`.
   - **`S3` (Step-1 Gradient Sanity):** Running one real CE + sparse-KL step produces finite loss/gradients, leaves frozen weights untouched, and moves only the active final-pass entry gate (`p{T-1}`).

---

## 3. Reproducible End-to-End Commands

```bash
# 1. Build decontaminated prompt + unit-test pool
python tools/loop_build_r5_prompts.py \
  --loop-dir /path/to/loop_work \
  --loopsrc-dir /path/to/loopsrc \
  --pub-bench-dir /path/to/public_benchmarks \
  --out-dir /path/to/r5

# 2. Sample DeepSeek-V4.1-Flash-1017 & verify every candidate in a sandboxed subprocess
python tools/loop_generate_verify.py \
  --prompts /path/to/r5/prompts_r5.jsonl \
  --out /path/to/r5/raw_verified_r5.jsonl \
  --api-key-file ~/.config/deepinfra.key \
  --concurrency 16 --max-tokens 28672

# Keep strictly passing rows (passed == True)
python -c '
import json, pathlib
src = pathlib.Path("/path/to/r5/raw_verified_r5.jsonl")
keep = [l for l in src.read_text().splitlines() if l.strip() and json.loads(l).get("passed")]
pathlib.Path("/path/to/r5/verified_only_r5.jsonl").write_text("\n".join(keep) + "\n")
'

# 3. Render DeepSeek-V4.1 chat tokens (explicit Effort 50/75/100 preserved). A row longer than --max-tokens with
#    its reasoning is re-rendered in its direct form, and dropped if it is still too long.
python tools/loop_data_build.py \
  --tokenizer /path/to/DeepSeek-V4.1-Flash-1017 \
  --out /path/to/r5/sup \
  --source traces:/path/to/r5/verified_only_r5.jsonl \
  --max-tokens 28672 --think-frac 1.0 \
  --exclude /path/to/evalset-code/items.jsonl

# 4. Run post-tokenization 13-gram benchmark decontamination (writes .decontam.json receipt)
python tools/loop_decontam.py \
  --tokenizer /path/to/DeepSeek-V4.1-Flash-1017/tokenizer.json \
  --rows /path/to/r5/sup/rows.jsonl \
  --keys /path/to/r5/sup/keys.txt \
  --lcb /path/to/public_benchmarks/test6.jsonl \
  --humaneval /path/to/public_benchmarks/humaneval.parquet \
  --mbpp /path/to/public_benchmarks/mbpp_plus.jsonl \
  --out-rows /path/to/r5/sup/rows.clean.jsonl \
  --out-keys /path/to/r5/sup/keys.clean.txt

# 5. Precompute Layer-20 prefix states from official MXFP4 weights
#    --token-map is a DIRECTORY holding engram-token-map.u32, engram-token-map.u32.json and tokenizer.json.
# 5a. Engram inputs: the row IDs these rows need (plan.json), then the module weights and the row blob
#     (engram_L{1,14}.bin + table_identity.json) read from the stock model shards
python tools/prefix/build_engram_plan.py \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --token-map /path/to/engram_token_map \
  --rows /path/to/r5/sup/rows.npz \
  --keys /path/to/r5/sup/keys.clean.txt \
  --out /path/to/r5/engram/plan.json
python tools/prefix/extract_engram_remote.py \
  --snapshot /path/to/DeepSeek-V4.1-Flash-1017 \
  --out-modules /path/to/r5/engram/engram_modules.safetensors \
  --plan /path/to/r5/engram/plan.json \
  --out-rows-dir /path/to/r5/engram/blob
# 5b. The entries. Engram rows come from --engram-blob + --engram-plan (as here) or from --sidecars <dir>
python tools/prefix/mxfp4_b20_produce.py \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --engram-modules /path/to/r5/engram/engram_modules.safetensors \
  --token-map /path/to/engram_token_map \
  --engram-blob /path/to/r5/engram/blob \
  --engram-plan /path/to/r5/engram/plan.json \
  --rows /path/to/r5/sup/rows.npz \
  --keys /path/to/r5/sup/keys.clean.txt \
  --out /path/to/r5/entries-mxfp4

# 6. Verify S1/S2/S3 parity gates on cached entries, then launch recurrent SFT
python tools/loop_sft_gate.py \
  --pack /path/to/DeepSeek-V4.1-Flash-1017 \
  --entries /path/to/r5/entries-mxfp4 \
  --rows /path/to/r5/sup/rows.clean.jsonl \
  --core 24-35 --out /path/to/r5/gate_receipt

# An official MXFP4 checkpoint is detected from --pack (there is no --mxfp4 flag). --val-rows is a COUNT: the first N
# supervised rows of --rows are held out for validation (there is no separate validation file). --guard-eos needs
# --lam-stop > 0; 0.2 is the value used in docs/LOOP_SFT_PILOT_2026-11-27.md, not a recorded R5-A setting.
python tools/loop_sft_train.py \
  --pack /path/to/DeepSeek-V4.1-Flash-1017 \
  --entries /path/to/r5/entries-mxfp4 \
  --rows /path/to/r5/sup/rows.clean.jsonl \
  --val-rows 32 \
  --core 24-35 --steps 300 --indep-cursors --lam-stop 0.2 --guard-eos \
  --out /path/to/r5/runs/r5a
```
