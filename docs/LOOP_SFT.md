# Looped DeepSeek SFT: the looped-Qwen recipe on DeepSeek-V4.1-Flash-1017 (STQ 1.75bpw)

This is a port of the looped Qwen3.8-27B work (`jasontitus/loopedqwen`, v1 → v2 → v3 → v4 gate 0) onto the
boundary-20 STQ trainer. It complements [LOOP_B20.md](LOOP_B20.md), which adds a loop to the pre-registered B20 run.
This file is the Qwen-layout SFT run.

**Status:** CPU-tested on the real `block.Layer` with synthetic weights (51 tests; the multi-turn renderer and builders add 13 more). It has not yet run on the pack.
Section 4 is the first thing to run.

## 1. What carried over from looped Qwen

| Looped-Qwen lesson (where) | Here |
|---|---|
| Adapters inert at T = 1, so T = 1 is the stock model bit for bit. This enables T routing and an exact base comparison (v1-v3) | `lora_mode="stem"`. Prelude and pass 0 carry no adapter. The coda LoRA is used only when T > 1. Tests and gate S1 check that T = 1, 2 and 3 at init are stock bit for bit |
| Detached frozen stem, with the T = 1 teacher free from s_0 (v2 memory fix) | The stem is detached: the backward stops at the entries. `teacher_states` runs s_0 through the frozen coda, which is stock bit for bit (test and gate S2) |
| Gated workspace entry, RMS-matched, zero-init gates (v2) | Same entry, per hyper-connection stream: `x = a + tanh(gs)(rms_match(s) - a) + gm·B(A[s, a])` |
| Train several depths, T ∈ {2, 3, 4}, with P(T=2) ≈ 0.65 (v3 Stage 1B). T = 3/4 gave the hard-task gains | `sample_depth`, `--max-train-passes 3` (4 if time allows), `--t2-prob 0.65` |
| Pass-slot clamp for depth extrapolation (v4 gate 0: T = 5 stable) | Pass p ≥ trained T reuses the last trained entry |
| KL anchor on **all** supervised rows (`--kl-on-all`, λ 0.2), plus retention rows (ret-frac 0.25) (v3) | Defaults: `--lam-kl 0.2`, KL on all rows, `--ret-frac 0.25`, top-128 over the last 256 targets |
| Short traces compressed `<think>` and caused early `</think>` (v3: GPQA -4.6 pp, HumanEvalFix -6.1 pp) | Effort tag set by reasoning **token** count (`dsv41_chat`). `--stop-ce-mask-below` drops CE on `</think>` for short traces. `--lam-stop` adds the one-sided `</think>` guard |
| Drop over-long rows; don't truncate mid-answer (v3) | `loop_data_build.py` drops them, and falls back to the direct answer when the reasoning doesn't fit |
| Verify data; don't trust in-distribution evals (v2's 100/100 came from the training generator) | `--verified-ids`, `--exclude <eval items>`, public-task reads, and **`--control`**: the same LoRA and data trained at T = 1 with no loop. Looped Qwen never ran this control, so this is the first run that separates "loop" from "adapter fit" |
| Gate/mixer lr 1e-4, LoRA lr 3e-5, AdamW wd 0.01 except gates, 5% warmup then cosine to 0.1 (v2) | Mixers 1e-4, LoRA 3e-5, but the gates train at `--lr × --gate-lr-mult` (default 15 in `loop_sft_train.py`, 20 in `SFTConfig`). Adam moves a zero-init gate by at most Σ lr_t, about 0.017 after 300 steps at 1e-4; Qwen v2's gates sat at that ceiling (absmax 0.0225 at step 600 of a 0.033 budget). At 1× the loop arm is the control in all but name. Clipping is per group (LoRA vs loop) |
| Estimate from 10 real steps, p90 × 1.15 (v3 estimation postmortem: 2.3× overrun) | `--time-steps 10` writes `timing.json` with the projection |
| Exact resume (v3 auto-resume) | Checkpoints hold the loop params, Adam state and step. Data order and depth draws come from (seed, step). The resume test checks bit-exactness |

**Not ported yet, and why:**
- **LoopMTP / DFlash2 tap alignment.** DeepSeek's drafter is DSpark: three stages reading layers 37-39. It only matters for serving speed, and sushi has no loop yet.
- **v2's per-layer CrossPassMixer and (pass, remaining) conditioning, and v4's smooth τ basis.** The entry alone gives the recurrence. Add these if the gates stay small.
- **Deep supervision.** It was off in v2/v3 as well.
- **v3 RLVR.** It needs a looped DeepSeek *generator*, which doesn't exist.
- **Per-step thinking mix.** Entries are cached per row, so think vs. direct is chosen once at build time with `--think-frac`.

## 2. Layout, size and cost

- **Core 24-31** (`--core 24-31`) is the closest feasible match to Qwen's proportions: core at 37-62% of depth, a long coda. The loop must stay inside consumer layers 21-39, which all read the single KV from layers ≤ 20.
  - The core starts on index source 24 and spans two index groups.
  - The prelude (21-23) and pass 0 are frozen.
  - The coda (32-39) carries the coda LoRA.
- **Trainable parameters:** rank-16 LoRA on the 8 attention and shared-expert sites in 16 layers is about 31M. Two entries add about 2M, for roughly **33M** (looped Qwen v2: 62.9M).
- **Per row:**
  - 11 frozen layer forwards (prelude and pass 0), plus 8 more for the coda teacher.
  - (T - 1) × 8 core layers and 8 coda layers forward and backward.
  - That is about 22 B20-layer-equivalents at T = 2 and 30 at T = 3, or about 1.3× a B20 row per token.
  - On the M5 Max at B20's measured rate, expect roughly **25-45 s per ~1k-token row**. 1,200 rows (Qwen's 600 steps × 2) would take about 8-15 h. This is unmeasured: step 4 measures it.
- **Entries:** about 45 KB per token. 1,500 rows at about 700 tokens is about 47 GB.

## 3. Data

Build the eval set first (LOOP_B20.md section 6) so training can exclude its prompts. Then:

```sh
# public on-policy traces from DeepSeek-V4.1-Flash-1017 (see the trace survey in the session notes)
#   Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill  (6,095; final solutions median 263 tok)
#   luvette/DeepSeek-V4.1-Flash-SFT                                    (880 verified short pairs)
python tools/loop_data_build.py --tokenizer ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
  --out loopdata --source jackrong:jackrong-0.parquet:2000 --source jackrong:jackrong-1.parquet:1000 \
  --source luvette:luvette.parquet --source ret:retention.jsonl:400 \
  --max-tokens 2048 --think-frac 0.3 --exclude evalset/items.jsonl [--verified-ids jackrong-passed.txt]
```

- **`manifest.json`** reports row counts, think vs direct split, token stats, the supervised-token fraction and the
  estimated entry GB (40,960 bytes per entry token).
- **`--verified-ids`:** run the Jackrong solutions against the upstream `nvidia/Nemotron-RL-coding-competitive_coding` tests and keep the passing ids. This is v3's rule: verify every coding item.
- **Retention rows** (`ret`, KL only) can be any general chat in `{prompt, answer}` form, for example luvette's conversation and knowledge rows, or your own sushi generations.
- **Caching:** cache `loopdata/rows.npz` exactly as the eval set is cached: `sidecars_for_rows.py`, then `produce_loop.sh` with `cpu_spec_produce_swap.py` (LOOP_B20.md section 6, step 2). The Studio and M5 Max can split `keys.txt`.

### Agent trajectories (multi-turn, tool use)

```sh
# eval first: held-out trajectories -> nll_mask items (their tasks are then excluded from training)
python tools/loop_eval_build.py --tokenizer $PACK --agent trajectories.jsonl --n-agent 100 --max-tokens 8192 \
  --out evalset-agent
python tools/loop_data_build.py --tokenizer $PACK --out loopdata-agent --source agent:trajectories.jsonl:2000 \
  --max-tokens 8192 --exclude evalset-agent/items.jsonl
```

- **`--source agent:PATH[:N]`** reads the normalized schema, one JSON object per line:
  `{id, source, repo, task_id, effort, split: train|heldout, tools: [OpenAI function tools], messages: [{role:
  system|user|assistant|tool, content, reasoning_content, tool_calls: [{id, type, function: {name, arguments (JSON
  text)}}], tool_call_id, name}]}`. Only `split == "train"` rows are read. The `heldout` rows are for
  `loop_eval_build.py --agent` (`--agent-split heldout` by default, `--n-agent` items per file).
- **Rendering** (`exl3_mlx/dsv41_turns.py`) matches sushi token for token. It uses sushi's pinned template
  (`tests/fixtures/dsv41_chat_template.jinja`) and sushi's request preprocessing: tool results are put in call order,
  `arguments` is read as a JSON object (anything else becomes `{}`), and empty reasoning is treated as absent. It also
  uses sushi's origin-aware tokenization: added-token text inside system, user or tool strings and in tool schemas
  stays text. `tests/test_dsv41_turns.py` checks this against jinja2 and against the release-encoder renders that
  sushi pins.
  - Tools go in the system turn, after the effort line and any system prompt. An assistant turn is
    `<|Assistant|><think>{reasoning}</think>{content}`. With calls it continues
    `\n\n<|DSML| calls>\n<|DSML| invoke name="N">\n<|DSML| parameter name="K" string="true|false">V</|DSML| parameter>
    ...\n</|DSML| invoke>\n</|DSML| calls>`. The turn ends with `<eos>`. Tool results are
    `<|User|><tool_result>...</tool_result>`, joined by `\n\n` within a turn.
  - **Reasoning is kept on every assistant turn when the row has tools.** Without tools (thinking mode), only the
    turns after the last user or tool message keep it. Earlier turns render as `<|Assistant|></think>{content}<eos>`.
  - A row is in thinking mode when any turn carries reasoning or the row sets `effort`. The effort is the row's own;
    if unset, it comes from the longest kept reasoning in tokens (`effort_for_think_tokens`). `--think-frac` does not
    apply to agent rows.
- **Rows** carry four extra fields:
  - `loss_mask`: 1 on every assistant token in its generation form (reasoning, `</think>`, content, the DSML call
    block and `<eos>`). 0 on system, user, tool results, the template and history turns whose reasoning was dropped.
  - `segments`: run-length `[start, end, label]`.
  - `think_spans`: `[first reasoning token, </think> index]` per kept think block.
  - Turn counts.
- **`--max-tokens`** applies to entry tokens (`len(input_ids) - 1`). An over-long trajectory is cut only at the end of
  an assistant turn. The builder keeps the earliest turns that fit, re-renders them, and requires at least one
  supervised turn; otherwise the row is dropped.
- **`manifest.json`** counts refusals by reason in `dropped_conversation`: `too_long`, `bad_tool_arguments` (arguments
  that are not a JSON object), `think_tag_in_reasoning`, and so on. `conversation` reports rows, assistant turns
  (total, kept, dropped, supervised), truncated rows and the supervised-token fraction.
- **`--exclude`** also drops training rows whose `task_id` appears on an eval item.
- **Training:** a row with `loss_mask` gets:
  - CE as the token mean over its mask;
  - the KL anchor on its last `--kl-window` supervised positions;
  - the `</think>` guard and `--stop-ce-mask-below` per think span.

  Rows without a mask train exactly as before.
- **Eval:** `val` NLL and `loop_eval.py` average over the mask. `nll_mask` items also report NLL per group:
  `reasoning` (think blocks with their `</think>`), `toolcall`, `content` and `all`.
- **Old `messages` rows** (`traces` or `ret` rows with `{messages: [...]}`) now render every turn the same way. They
  used to keep only the last user and assistant message.
- **Cost:** agent rows are long. At 40,960 B/token an 8k-token row is about 0.34 GB of entries, so check the
  manifest's `est_entry_gb` before producing.

## 4. First: the gate and a timing run

```sh
VIEW=~/experiments/mlx-stq-trainer-cache/prefix-work/view
MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-sft-gate -- .venv/bin/python tools/loop_sft_gate.py \
  --pack $VIEW --entries loopdata/entries --rows loopdata/rows.jsonl --core 24-31 --out runs/loop-sft-gate
MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-sft-time -- .venv/bin/python tools/loop_sft_train.py \
  --pack $VIEW --entries loopdata/entries --rows loopdata/rows.jsonl --core 24-31 --steps 600 --time-steps 10 \
  --out runs/loop-sft-time
```

- The gate must PASS:
  - S1: stem T = 1, 2 and 3 at init are stock bit for bit.
  - S2: the teacher is stock.
  - S3: one real step is finite, with a non-zero gate gradient.
- `runs/loop-sft-time/timing.json` gives the p50/p90 step time, the projected hours and peak GB. If memory is tight, use `--low-mem` and/or `--rows-per-pass 1`.

## 5. Train the loop arm and its control (one Mac each)

```sh
# M5 Max: the loop
tools/with_gpu_lock.sh loop-sft -- python tools/loop_sft_train.py --pack $VIEW --entries loopdata/entries \
  --rows loopdata/rows.jsonl --core 24-31 --max-train-passes 3 --steps 600 --out runs/loop-sft
# Studio: the matched no-loop control (same LoRA, data, steps; T = 1)
tools/with_gpu_lock.sh loop-sft-ctl -- python tools/loop_sft_train.py --pack $VIEW --entries loopdata/entries \
  --rows loopdata/rows.jsonl --core 24-31 --max-train-passes 3 --steps 600 --control --out runs/loop-sft-ctl
```

- **Logs** (`log.jsonl`): each step records the sampled depths, CE, KL, the stop penalty, grad norm and the entry gate magnitudes. Every `--val-every` steps, and at the last step, a `val` line records held-out NLL at T = 1..max. T = 1 must stay constant: it is the stock model.
- **Watch what the loop contributes, not the gate size.** Adam noise alone moves `gs_absmax` by a few 1e-3, so it cannot
  tell "unused" from "budget-limited". Each loop-arm `val` line also records `nll_by_T_gates0` (the same model with the gates
  at 0: the trained LoRA without the looped state) and `loop_gain_by_T` = gates0 − trained. **Pre-registered rule:**
  `loop_gain_by_T["2"]` ≥ 0.01 nats/token by step 100, else stop: the control is not needed. Step lines also carry
  `gate_budget` (Σ gate lr so far) and `entry.pN.gs_budget_frac` (≈1: pushed one way every step; ≈0: unused), plus
  `grad_norm_entry` / `grad_norm_lora`. On recurrent runs (`T >= 2`), both `step` and `val`/`probe_val` lines also record
  `router` (`jaccard_vs_p0`, `min_layer_jaccard_vs_p0`, `jaccard_vs_prev`, `top1_vs_p0`, `weight_entropy_norm`,
  `load_entropy_norm`, `top_k_expert_share`, `min_active_experts`) over supervised/KL-anchored positions, plus
  `router_warnings` if routing drifts below `--router-warn-jaccard` (`0.25`), `--router-warn-load-entropy` (`0.35`), or
  `--router-warn-weight-entropy` (`0.20`); see [XRAY_CANARY_AND_ROUTER_TELEMETRY.md](XRAY_CANARY_AND_ROUTER_TELEMETRY.md).
- **Resume** refuses a checkpoint whose config (e.g. `--control`, `--steps`, `--seed`, lrs) or training rows differ.
- **Resume:** `--resume runs/loop-sft/ckpt/step-NNNNNN`.
- **Checkpoints:** saves are atomic (written to a temporary directory and renamed), so a crash never leaves a
  half-written `ckpt/step-NNNNNN`. A save replaces an existing step directory of the same number, so resuming from
  step 100 into a directory that still holds step 200 overwrites step 200 when the run reaches it.
- **Stem cache (optional, off by default):** `EXL3_STEM_CACHE_GB=<GB>` keeps each row's frozen stem outputs (and the
  T = 1 teacher's) in host RAM, so a repeat visit of a row skips the frozen layers. It is bit-exact. Size it with care:
  - The budget is host RAM **on top of** the trainer's own peak, and it is not clamped. Reported on a 512 GB M3 Ultra:
    `EXL3_STEM_CACHE_GB=64`–`96` (e.g. `80`) ran cleanly; `180` was killed by macOS jetsam (exit 137) once the cache
    had grown to 143 GB next to a 228 GB MLX peak. Scale that to your machine (roughly 15% of RAM).
  - The trainer prints a `RuntimeWarning` for a budget above 96 GB. It does not lower the budget.
  - Step lines carry `stem_cache` (used GB, entries, hits, evictions) when it is on.
  - Training steps, `final_states` (e.g. `tools/loop_eval.py`) and the trainer's validation (`final_states_multi`) all
    read the cache.

## 6. Read it

```sh
python tools/loop_eval.py --pack $VIEW --entries evalset/entries --items evalset/items.jsonl --out runs/loop-sft-eval \
  --control ctl --arm base=base --arm ctl=loop:runs/loop-sft-ctl/ckpt/step-000600 \
  --arm loop_T1=loop:runs/loop-sft/ckpt/step-000600@1 --arm loop_T2=loop:runs/loop-sft/ckpt/step-000600@2 \
  --arm loop_T3=loop:runs/loop-sft/ckpt/step-000600@3 --arm loop_T4=loop:runs/loop-sft/ckpt/step-000600@4
```

- **`loop_T1`** must equal `base` exactly. Anything else is a bug (in stem mode this is structural: T = 1 reads no trained tensor).
- **`loop0:<ckpt>@T`** scores the same checkpoint with its gates at 0. `loop_T2` vs `loop0_T2` (pass `--control loop0_T2`, or
  read `loop_T2_vs_loop0_T2`) isolates the loop from the adapters on the same items: the cleanest read.
- Results are cached per arm with a provenance sidecar and recomputed when the checkpoint, depth or items change.
- **The loop helps** if `loop_T2`/`loop_T3` beat **`ctl`**, not just base, with a paired p. The control absorbs the "adapters fit the data" effect that inflated looped Qwen v2's in-distribution scores.
- **Depth:** `loop_T3`/`loop_T4` vs `loop_T2` shows whether depth pays here, as it did on AIME/LCB for Qwen v3.

## 7. Caveats

- **Pack revision 2.0.** The trainer (`exl3_mlx/pair_major.py` via `stq.st_header`/`st_read`) and the producer
  (`tools/prefix/pair_major_swap.py`, a runtime patch of the pinned spec) read pair-major `trellis_pm` experts in pack order.
  All 492 routed trellis tensors of 2.0 un-permute byte-identical to 1.0's; 2.0 re-fits routed suh/svh, attn_sink, q_norm
  and the final norm, so outputs differ and 1.0 entries must not be mixed with 2.0 (the entry binding hashes every shard
  header, so they cannot be).
- **Teacher-forced reads only.** Looped Qwen's real verdicts came from generation on public benchmarks. A DeepSeek equivalent needs a looped decoder. Qwen got one by patching mlx-serve (`patches/mlx-serve-looped-qwen38/looped.zig`), and sushi is an mlx-serve fork, so the same route through its MLX path (`for (0..layers) passLayer`) is the likely next step.
- **Short rows.** Rows are at most about 2k tokens because entries cost about 45 KB per token. That favours direct and low-effort rows, which is where looped Qwen v3 turned direct-mode regressions into wins once KL-on-all was on. Its long-reasoning failure mode (early `</think>` at xhigh) is the risk to watch when thinking rows are added.
- **Metal-XRay STQ fastpath & two-Mac async eval offload (`EXL3_METAL_XRAY_FAST=1`, `EXL3_SKIP_VAL=1`).** On `128 GB` Apple Silicon Macs training `STQ-2.7bpw` (`DeepSeek-V4.1-Flash-1214`), see [METAL_XRAY_FASTPATH.md](METAL_XRAY_FASTPATH.md) for the `1.494×` custom Metal FWHT-128 + mixed-input `fp16 -> fp32` MMA kernel fastpath (`-35%` peak GPU memory), internal-NVMe `EXL3_TRAIN_CACHE_GB=24` page-cache sizing, and zero-pause async validation offload.
- **Recurrent MoE router telemetry & adversarial X-Ray canary gate.** See [XRAY_CANARY_AND_ROUTER_TELEMETRY.md](XRAY_CANARY_AND_ROUTER_TELEMETRY.md) for `StemHostCache`-persistent router-drift/collapse monitoring above `L20`, `tools/xray_canary_gate.py` prime/unaligned/OOB kernel verification, and the sealed holdout results for the dedicated `T=1` (`--control`) `DeepSeek-V4.1-Flash-1214` 12-language X-Ray adapter.
