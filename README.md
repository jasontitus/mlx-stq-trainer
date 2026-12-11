# mlx-stq-trainer: fine-tune DeepSeek-V4.1-Flash on a Mac

**mlx-stq-trainer trains LoRA adapters for `deepseek-ai/DeepSeek-V4.1-Flash-1017` on hardware that cannot hold the
model in memory.** It reads quantized weights straight from disk and streams the mixture-of-experts layers in and out
as it needs them. That makes it possible to fine-tune this very large model on a single Apple Silicon Mac, with
strict memory limits, instead of a GPU cluster. The same code also runs on a single large NVIDIA GPU.

It is the training half of the **Looped DeepSeek-V4.1-Flash** project. The looped-reasoning adapters published at
[`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash)
were trained here. To *run* those adapters or reproduce the benchmarks, you want
[`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval), not this repo.

> **Status: experimental research code.** The training workflow, the memory limits and the exactness checks are
> verified (see the reference sections below). The tool makes no claim that an adapter you train will improve
> answer quality: measure that on your own task.

## Why you would use it

- **To fine-tune DeepSeek-V4.1-Flash on your own data, on a Mac.** Supply CSV, JSON, JSONL or chat data, run a short
  pilot, compare the adapter against the base model, then keep training. A browser interface (`exl3-mlx studio`)
  walks you through it.
- **To train looped-reasoning ("recurrent-depth") adapters.** These run a block of middle layers (24–35) more than
  once per token, giving the model extra computation on hard problems. They add about 33M trainable parameters. With
  one pass, the model is bit-for-bit the stock model.
- **To reproduce or extend the published looped adapters**, for example a new data mix or a new training objective.
  The exact settings behind `v41-000060` are in [docs/V41_RECIPE.md](docs/V41_RECIPE.md).

**You probably don't want it** if you only want to *use* the looped model: run the one-line installer in
[`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval). The same applies if you want to fine-tune a
different model family; only DeepSeek-V4.1-Flash is supported.

## Two ways to use it

| | **Standard fine-tuning** | **Looped-reasoning training** |
|---|---|---|
| You get | A LoRA adapter trained on your own examples | A recurrent-depth adapter in the same format as `v41-000060` |
| Start with | `exl3-mlx studio` or `exl3-mlx finetune` | `tools/loop_sft_train.py` |
| Base weights | Local EXL3 3.0-bpw streaming repack | sushi STQ 1.75-bpw pack (Mac), or the official MXFP4 checkpoint (CUDA) |
| Hardware | Apple Silicon Mac. The default profile caps the trainer at 16 GiB and keeps 32 GiB free for the system | Large-memory hardware. Runs so far used an M5 Max, an M3 Ultra (512 GB), and 96–141 GB NVIDIA GPUs (RTX PRO 6000, H200) |
| Training data | Your CSV / JSON / JSONL / chat file | Verified, decontaminated reasoning traces that you build (the published adapters' data is not released) |
| Using the result | Inside this tool (`chat`, `compare`, `generate`). The adapter format is private to this tool | Export once with `tools/loop_export_sushi.py`. Serve with sushi on a Mac, or with vLLM through [`vllm_loop/`](vllm_loop/) |
| Guide | [SIMPLE_FLOW.md](SIMPLE_FLOW.md) | [docs/LOOP_SFT.md](docs/LOOP_SFT.md) |

## Quick start: standard fine-tuning (Mac)

```bash
git clone https://github.com/jasontitus/mlx-stq-trainer && cd mlx-stq-trainer
uv sync                      # creates .venv (there is no committed uv.lock)
uv run exl3-mlx studio       # local browser UI: check data, train, compare, export
```

Or do the same from the command line:

```bash
export EXL3_MODEL="$HOME/models/DeepSeek-V4.1-Flash-streaming-repack-exl3-3.0bpw"

# 1. Import the data and look at the exact prompt/answer split before training
uv run exl3-mlx finetune --model "$EXL3_MODEL" --data my-examples.jsonl \
  --output artifacts/my-pilot --steps 2 --prepare-only

# 2. Train a 2-step pilot, then try it
uv run exl3-mlx resume artifacts/my-pilot --steps 2
uv run exl3-mlx chat artifacts/my-pilot --prompt 'Your test prompt'

# 3. Continue to 10 total updates, compare against the base model, export
uv run exl3-mlx resume artifacts/my-pilot --steps 10 --no-compare
uv run exl3-mlx compare artifacts/my-pilot
uv run exl3-mlx export-adapter artifacts/my-pilot --output artifacts/my-adapter
```

Add `--profile development` for a larger 80 GiB budget on a machine with at least 112 GiB free; see
[RESOURCE_PROFILES.md](RESOURCE_PROFILES.md). Every command accepts `--help`.

## Quick start: looped-reasoning training

This is a multi-stage pipeline. Each stage has its own tool and a doc with full commands.

1. **Build training data.** Sample traces from the stock model and keep only those that pass their tests. Then render
   them in DeepSeek's chat format and remove anything that overlaps the benchmarks:
   `loop_build_r5_prompts.py` → `loop_generate_verify.py` → `loop_data_build.py` → `loop_decontam.py`.
   See [docs/TRACE_GENERATION_AND_VERIFICATION.md](docs/TRACE_GENERATION_AND_VERIFICATION.md).
2. **Cache the frozen layers.** Layers 0–19 never train. Run them once per row and store their layer-20 output
   (`tools/prefix/`); training then starts every row from that cache. Same doc, step 5.
3. **Check the setup and measure speed.** `tools/loop_sft_gate.py` checks that the untrained loop reproduces the
   stock model exactly. `loop_sft_train.py --time-steps 10` projects the run time and peak memory.
4. **Train.**
   ```bash
   python tools/loop_sft_train.py --pack <weights> --entries <layer-20 cache> --rows <rows.jsonl> \
     --core 24-35 --coda-lora-layers 2 --max-train-passes 3 --steps 600 --out runs/my-loop
   ```
   Also train a `--control` run: the same adapter and data with no loop, so you can tell the loop's effect from
   ordinary fine-tuning. The `v41-000060` settings are in [docs/V41_RECIPE.md](docs/V41_RECIPE.md).
5. **Score offline.** `tools/loop_eval.py` compares base, control and loop at each depth on held-out rows.
6. **Export and serve.** Run `tools/loop_export_sushi.py <ckpt/step-N> --out <dir>`. The output directory loads in
   sushi on a Mac, or in vLLM through [`vllm_loop/`](vllm_loop/). Benchmark it with
   [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval).

Before you start a long run, read [CHANGELOG.md](CHANGELOG.md). It lists which recent fixes change trained weights.

## Where to read more

| If you want to… | Read |
|---|---|
| Fine-tune on your own data, step by step | [SIMPLE_FLOW.md](SIMPLE_FLOW.md), then [RECIPE.md](RECIPE.md) for engine controls |
| Set memory and cache limits | [RESOURCE_PROFILES.md](RESOURCE_PROFILES.md) |
| Understand the looped design and its checks | [docs/LOOP_SFT.md](docs/LOOP_SFT.md), [docs/LOOP_B20.md](docs/LOOP_B20.md) |
| Reproduce `v41-000060` | [docs/V41_RECIPE.md](docs/V41_RECIPE.md) |
| Build and verify training data | [docs/TRACE_GENERATION_AND_VERIFICATION.md](docs/TRACE_GENERATION_AND_VERIFICATION.md) |
| Train on NVIDIA GPUs | [docs/CUDA_MXFP4_TRAINING_ACCELERATION.md](docs/CUDA_MXFP4_TRAINING_ACCELERATION.md) |
| Serve with vLLM | [vllm_loop/README.md](vllm_loop/README.md) (`vllm_looped_dsv41/` is a deprecated prototype) |
| Know whether a fix means re-training or re-evaluating | [CHANGELOG.md](CHANGELOG.md) |
| Find which tool, branch or past run is which | [REPO_GUIDE.md](REPO_GUIDE.md) |
| Fine-tune on Metal kernel edits (ktune) | [KERNEL_TUNING.md](KERNEL_TUNING.md), [docs/UPSTREAM_INTAKE.md](docs/UPSTREAM_INTAKE.md) |
| Know what is borrowed from MLX-LM and why | [SOURCES.md](SOURCES.md), [PORTING.md](PORTING.md) |
| Know what the quality gates mean | [QUALITY.md](QUALITY.md) |

---

## Reference

The rest of this file records what has been measured, how the engine works, and where it came from. You don't need
it to get started.

### Credits and upstream

- **Training engine:** evolved from [`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora)
  (commit `068f586c`). That project is built on Turboderp's [`ExLlamaV3`](https://github.com/turboderp-org/exllamav3)
  trellis quantization and Hadamard QLoRA math (`EXL3LoRAHadFunction`). This repo ports it to Apple Silicon MLX
  (`exl3_mlx`), adds sushi STQ packs, and adds a fused 4-bit CUDA `mx.gather_qmm` MXFP4 path for boundary-20 loop
  training.
- **Mac inference:** [`beamivalice/sushi`](https://github.com/beamivalice/sushi) with `beamster`'s STQ-1.75bpw and
  STQ-2.7bpw packs; its loop decoder is in [`beamivalice/sushi#280`](https://github.com/beamivalice/sushi/pull/280).
  LoopCD decoding is from [`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185).
- **CUDA inference:** [`vLLM`](https://github.com/vllm-project/vllm), through the `dsv41_loop` plugin in
  [`vllm_loop/`](vllm_loop/).
- **Published adapters:** `v41-000060` (recommended), plus the legacy `R5-A@300`, `R5-A@250` and `R4-B'@200`, at
  [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash).

### Current kernel-tuning extension

The [ktune flow](KERNEL_TUNING.md) imports complete archived edits, checks their
source/evidence identities, prepares standard SFT projects, and audits fitting
separately from kernel quality. Full-prefill attention now implements the model's
sparse index selection beyond 512 tokens, with a 32,768-token implementation
ceiling and explicit memory guards. The ceiling is not a tested operating limit.

A later final-block experiment fitted the complete 5,809-token Metal edit: NLL
fell from 0.5012578592 to 0.4735794807 over eight updates, with exact same-process
uncached final-logit parity. It trained one distinct change; most gain came from
comments/headers and added-code accuracy stayed 112/114. The separate BF16-mode
one-step experiment descended against its own baseline. A completed same-runtime
checkpoint-mode control regressed, but did not reproduce the historical update
exactly; a unique cause remains unproven. See the [current measured results](reports/metal-tuning-result.md).
The normal [three-change flow](reports/standard-three-change-run.md) completed
12 updates on three complete examples (3,606 / 5,809 / 5,822 tokens), four passes
per example. Fresh uncached NLL fell **0.35555322 → 0.32627658 (8.23%)**, and all
three rows improved. The saved adapter exactly reproduced the warm training
logits. Training took 30.14 minutes including the final probe and peaked at
53.08 GiB MLX. The [result and saved-adapter recipe](reports/metal-tuning-result.md)
include all category regressions: comments/headers account for 92.1% of the
loss decrease, and added-code top-1 improved by one teacher-forced token. All three share one lineage,
with no held-out quality claim. The first failed all40-layer trial below remains
preserved as historical evidence.

The new [upstream-history flow](docs/UPSTREAM_INTAKE.md) adds `ktune prepare-upstream`,
`finetune-upstream`, and the separate `compile-metal` gate. Structured examples
include baseline source, source-grounded task/hardware/bottleneck fields, rationale,
complete optimized source, and explicit verification status. Reviewed source units
retain complete original files and prove every changed byte is covered. The
[100-commit audit](reports/upstream-corpus-inventory.md) reconstructed 93 changes,
but only five whole-file examples fit; they include non-kernel changes. A reviewed
llama.cpp example fits 3,394 tokens and has passed actual standard-project
preparation with bound provenance. Scoped GPU parity tests also pass for that
convolution pair (16 cases plus a CPU oracle) and TensorFold's EXLR8 projection
(162 cases and all 65,536 codebook states). These are source-kernel parity
checks; the convolution also has an independent CPU oracle. Neither establishes
speed or model-generation quality. The integrated revision passed
1,040 tests plus 27 subtests. These new records have not been trained or proven
faster. See the
[one-command recipe](KERNEL_TUNING.md#structured-upstream-history-flow).

The earlier all40-layer **5,809-token historical kernel-edit example** completed one update
in **31.0 minutes**, peaking at **73.95 GiB MLX memory**, under an 80 GiB process
cap and explicit 12 GiB reserve. The checkpoint contains 3,153,920 finite adapter
parameters; all 80 LoRA B tensors changed from zero, and optimizer/checksum checks
passed. **Fresh fitting failed:** answer NLL increased from **0.5012578592 to
0.5053724668**, despite changed logits. The original trial is preserved. The
+0.1, -0.1 and adaptive +10 inference-only strength probes also worsened NLL.
The bounded series is complete, with no adapter promoted as an improvement.
This historical operational pass does not establish improved fitting,
32,768-token feasibility or kernel quality. See the [checkpoint audit](reports/ktune-full-parent-checkpoint-audit.json),
[failed fit receipt](reports/ktune-full-parent-first-update-fit.json),
[complete strength diagnostics](reports/ktune-strength-diagnostics.json), and
[exact pilot settings](KERNEL_TUNING.md#command-line-recipe).

That revision passed **518 tests plus 27 subtests**, and the new native
projection/head and sparse-attention VJP checks pass within their stated scope.
These component passes did not resolve that first-step failure. The latest
[pre-launch test receipt](reports/loss-fix-v3-pytest.xml) belongs to the standard
three-change runtime. See the
[diagnosis update](reports/first-step-diagnosis-update.md) and [JUnit receipt](reports/kernel-sft-pytest.xml).

This extension also fixes negative FP8 scale exponents in the earlier engine.
That changes forward arithmetic even on short inputs. Old adapters and numerical
receipts below belong to their recorded source revision; exact optimizer resume
across this arithmetic change is rejected. Independent full-model parity and
new-kernel speedups remain unverified. See the [long-context design review](reports/long-context-design-review.md)
and [ktune adversarial review](reports/ktune-adversarial-review.md).

### Previous revision's operational evidence

The following results were recorded before the scale fix, including standard
workflow revision `4352b83e`. They establish what those implementations did and
do not validate the changed engine's numerical behavior.

The new standard flow completed **two full-model updates plus a Studio resume to
step 3**, then comparison and adapter export. Observed memory peaked at **10.04
GiB** (8.61 GiB MLX). Answer loss on one synthetic held-out row fell from **9.34 to
3.70**, but both four-token previews remained `I can help,` and neither reached
EOS. This validates the workflow and demonstrates why likelihood improvement
alone must not be called answer quality. [Full evidence](reports/standard-sft-verification.json).
Actual-tokenizer preparation also passed for Alpaca, ShareGPT and multi-turn
system chat through the Python API: [format report](reports/standard-sft-api-formats.json).


A controlled language-model fine-tune now changes `Code?` from the four-token
base prefix `I'd be happy` to **`violet` plus EOS**. The successful adapter uses
one initial update plus four lower-rate updates, with exact adapter-off/reload
checks and fresh-process public-CLI confirmation. It peaks at 9.16 GiB MLX /
10.61 GiB observed process memory. An earlier high-rate trial failed and is
preserved. This demonstrates causal fitting, not broad task quality. See the
[quality gates and adversarial reviews](QUALITY.md),
[successful run](reports/behavior-lowrate-passed.json) and
[failed trial](reports/behavior-highrate-failed.json).

A real 40-layer model completed an Adam update with **18,681,856 trainable adapter
parameters**, including attention adapters in all layers and EXL3 expert adapters
in layer 0. Gradients and saved adapters were finite; 60 expert B tensors changed.
The system-reserve watchdog interrupted the next step when another workload
consumed memory. The complete step checkpoint survived, resumed to optimizer
step 2 in a new process, and passed **exact full-model prediction reload**.

The resumed run peaked at **8.78 GiB of MLX allocations** and **10.26 GiB observed
process/MLX memory**, under a 12 GiB process guard and 32 GiB system reserve.
These are four-target-token operational checks on an M1 Ultra with 128 GiB RAM,
not a throughput, quality or larger-context memory benchmark. Reports:
[initial update](reports/workflow-full-model-update.json),
[successful recovery and reload](reports/workflow-resumed.json), and
[complete workflow](reports/workflow-verification.json). The repeatable workflow
also verified **bit-exact adapter and Adam state versus uninterrupted training**,
base/adapter evaluation, and greedy generation. The four-token training fixture
loss fell from 5.074 to 4.983 after two updates; this is not held-out quality.
That revision's test suite passed **263 tests and 27 subtests**.

**Supported full-model checkpoint:** the local **3.0-bpw mtplx streaming repack**,
with native MXFP8/BF16 trunk and Engram banks. The requested
[2.8-bpw original checkpoint](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-EXL3-2.8bpw)
is a different layout: its real matrices and a complete expert are verified, but
full-model loading of that original layout is not implemented. Qwen is not yet
supported. No existing model was deleted.

Independent native full-model logit parity and useful trained text quality remain
unverified. Activation FP8/FP4 rounding uses an explicit identity straight-through
gradient. This is experimental code, not a production quality claim.

### Setup and commands

Run these from the root of your clone. The repository has no committed `uv.lock`, so use plain `uv sync`: it resolves
the dependencies in `pyproject.toml`, creates `.venv` and writes a local `uv.lock`.

```bash
uv sync
uv run pytest
uv run exl3-mlx doctor \
  --model ~/models/DeepSeek-V4.1-Flash-streaming-repack-exl3-3.0bpw \
  --memory-gib 2 --verify-records
```

On Linux the `mlx` wheel also needs a backend package, which `uv sync` does not install: after syncing, run
`uv pip install 'mlx[cpu]==0.32.4'` (or `'mlx[cuda12]==0.32.4'` on an NVIDIA GPU). A later `uv sync` removes it again.

| Command | Purpose |
| --- | --- |
| `exl3-mlx studio` | Guided local browser: check data, train/resume, compare, preview and export |
| `exl3-mlx finetune` | One project from CSV/JSON/JSONL; optional `--prepare-only` |
| `exl3-mlx ktune snapshot / prepare / finetune` | Read ktune archives, preserve complete edits and train a standard project |
| `exl3-mlx ktune prepare-upstream / finetune-upstream` | Structured Git history intake and a standard project with bound provenance |
| `exl3-mlx ktune compile-metal` | Compile a reviewed standalone before/after Metal source pair; no runtime claim |
| `exl3-mlx ktune verify / audit-evidence / export-edit` | Check training fit, audit receipts, and convert patches to ktune edits |
| `exl3-mlx resume / compare / chat / export-adapter` | Continue or use a saved standard project |
| `exl3-mlx status / stop` | Check progress or checkpoint after the current update |
| `exl3-mlx prepare` | Local JSONL text/chat tokenization, answer masks, deduplication and splits |
| `exl3-mlx train` | Streamed, eager adapter training with Adam, accumulation and validation |
| `exl3-mlx train --resume STEP` | Restore optimizer, RNG and sample cursor |
| `exl3-mlx evaluate` | Held-out token-weighted NLL/perplexity, base or adapter |
| `exl3-mlx generate` | Greedy generation using the saved adapter; recomputes the full prefix per token |
| `exl3-mlx doctor` | Header, bank-size, token-map and optional sampled-record checks |
| `exl3-mlx inspect / validate-linear / fetch-linear` | Inspect and validate original EXL3 matrices |
| `exl3-mlx train-smoke` | Small synthetic matrix test; not language-model training |

Every command accepts `--help`. `exl3-mlx-train` remains an alias for the full
trainer. [examples/sft.json](examples/sft.json) supplies editable JSON defaults;
CLI flags override them. Choose new directories for each run. See the recipe for
commands, input schemas and the exact continuation versus warm-start distinction.

For the repeatable, substantial real-model workflow check:

```bash
uv run python scripts/verify_workflow.py \
  --model ~/models/DeepSeek-V4.1-Flash-streaming-repack-exl3-3.0bpw \
  --output artifacts/workflow-check
```

This sequentially checks two updates, exact optimizer continuation, adapter reload,
base/adapter evaluation and generation. All child processes retain the usual
memory guards; it downloads nothing. If an evaluation/generation phase is blocked
by memory pressure, rerun with `--continue-run --wait-for-memory 120` to reuse
completed phases. An interrupted training phase needs the trainer's `--resume`
or a new verification directory. Individual primitive checks are much smaller:

```bash
uv run exl3-mlx train-smoke --output artifacts/small-adapter
uv run python scripts/validate_target.py
uv run python scripts/validate_expert.py
```

The target validators fetch only four pinned matrices (under 12 MiB payload),
enforce byte limits, and record hashes. Weights and generated adapters stay ignored.

### How memory stays bounded

Selected EXL3 matrices are read through a bounded packed-weight LRU, and Engram
reads fetch only needed rows. The full expert/Engram banks never become resident.
The roughly 8 GiB frozen text trunk stays in RAM. Block recomputation rebuilds
one block's backward graph at a time and preserves gradients through shared KV.
This is end-to-end training, not independent layer-by-layer fitting.

Python MLX custom VJPs with `eval`/`stop_gradient` alone retained dense decode
graphs. The current implementation materializes activation boundaries through
small host buffers, preserving BF16 bytes, to release those graphs. Decode and
matrix math run on Metal. Synchronization and SSD traffic currently cost speed;
see [remaining porting work](PORTING.md).

Training defaults to a 16 GiB fail-fast process budget, 64 MiB allocator cache,
128 MiB packed-weight cache and 32 GiB system reserve. A 100 ms watchdog checks
MLX/RSS use; system headroom is checked every five seconds. MLX's allocator limit
is advisory: this is **not an OS hard quota**, and one allocation may overshoot.
Completed checkpoint directories are published atomically and remain recoverable.
The last two checkpoints created in each run are retained by default.

The implementation accepts up to 32,768 tokens with learned sparse index selection,
candidate-block filtering and query-tiled attention. Complete examples are never
silently truncated. This ceiling is not a claim that the longest run fits the
default budget or is fast; use the measured lengths and memory in the kernel-tuning
verification report. The frozen vocabulary head projects only supervised rows in
32-token chunks during training/evaluation. Text only, first-order eager reverse-mode gradients;
no vision, MTP, higher derivatives or `mx.compile`. Generation recomputes the
whole prefix and has no KV decode cache. Adapters use a private format loaded by
this tool; external serving/PEFT mapping and fusion are not implemented.

### EXL3 and architecture verification

The Metal decoder implements tail-biting ring windows, tensor-core fragment
permutation, all three procedural codebooks, integer 1–8 bpw, and mul1
1.5/2.5/3.5 bpw. The checkpoint's 2.8 bpw is an aggregate of matrix bitrates.
The base algebra is:

```text
W_effective = diag(suh) H128 W_inner H128 diag(svh)
y_base      = H128(H128(x * suh) @ W_inner) * svh
dx_base     = H128(H128(dy * svh) @ W_inner.T) * suh
y           = y_base + alpha/rank * (x @ A) @ B + bias
```

H128 is a normalized transform per 128-element block. Codebooks round to fp16;
transforms and accumulation use fp32, then cast to the activation dtype. This is
not bitwise parity with CUDA fp16/bf16 inference. NumPy is used for reference
checks, I/O, route planning and activation materialization, not weight computation.

Tests cover exhaustive codebooks, layout, gradients, frozen bases, selected-expert
routing, SwiGLU, hyper-connections, sparse-attention masks/sinks, quantization
rounding and its explicit identity straight-through gradient, shared-KV block
recomputation, checkpoint integrity, memory retention, and adapter serialization.
Source math follows the pinned official DeepSeek V4.1 inference implementation.

| Real 2.8-bpw fixture | Bits | Max forward error | Max dX error |
| --- | --- | --- | --- |
| `layers.0.attn.wkv` | 5 | 1.86e-6 | 1.37e-6 |
| `layers.0.ffn.experts.0.w1` | 2 | 1.78e-6 | 2.06e-6 |
| `layers.0.ffn.experts.0.w2` | 3 | 1.11e-6 | 2.75e-6 |
| Complete expert `w1/w2/w3` | 2 / 3 / 2 | 2.42e-6 | 4.31e-6 |

These compare against independent float64 NumPy math. The complete expert test
includes routing weights before the down projection and the exact SwiGLU clamps.
A separate 60-step matrix adapter fit decreased synthetic loss from 0.0696842 to
0.00278163, kept base weights unchanged, and reloaded exactly. Evidence lives in
[`reports/`](reports/), including the full-model probe and its measurement scope.

### Sources and license

Upstream baseline: `068f586c00724e3eabbf4165fb66c355da9af4df`. Format references:
[`tests/testlib/trellis.py`](../tests/testlib/trellis.py),
[`quant/codebook.cuh`](../exllamav3/exllamav3_ext/quant/codebook.cuh),
[`LinearEXL3`](../exllamav3/modules/quant/exl3.py), and
[`EXL3LoRAHadFunction`](../exllamav3/training/qlora_linear.py).
Architecture source:
[official DeepSeek V4.1 model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/5254448103b6254fc646dacbca1cbbf20e9216c1/inference/model.py).
The port and adapted math retain MIT licenses; see [`LICENSE`](LICENSE) and
[`configs/DEEPSEEK_LICENSE`](configs/DEEPSEEK_LICENSE). Model weights stay untracked.
