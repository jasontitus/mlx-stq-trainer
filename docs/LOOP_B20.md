# B20 + loop: a looped core on DeepSeek-V4.1-Flash-1017 (STQ 1.75bpw)

> The looped-Qwen-layout SFT run (frozen stem, exact T = 1, KL anchor, matched control) is in
> [LOOP_SFT.md](LOOP_SFT.md); this file is the B20 + loop arm on B20's pre-registered data.

Question: does re-running a middle span of layers (the looped-Qwen idea) help DeepSeek V4.1, measured against the B20
LoRA run on identical data? This branch adds the loop to the B20 trainer, a real-pack gate, and a teacher-forced
reasoning read. Nothing here has run on a GPU yet: section 4 is the first thing to run.

## 1. Design

- **Where the loop goes.** Every layer from 21 to 39 reads the one compressed KV that layers 0-20 wrote, plus its own
  128-row window and the latest index source's top-512 selection. Re-running a span inside 21-39 adds no KV. A pass
  only re-reads it, and an index source inside the core (24, 28, 32, 36) re-selects from the refined state. Default
  core: **28-35** (two index groups), coda 36-39, prelude 21-27 (B20's trained layers, run once).
- **Chain** (`src/exl3_mlx/loop.py`):

  ```
  anchor = prelude(load_row(b20 entry))
  pass 0: core(anchor)
  pass p >= 1: core(Entry_p(anchor_h, s_{p-1}), pre = anchor's)
  head(coda(s_{T-1}))
  ```

- **Entry_p** is looped-Qwen v2's `WorkspaceEntry`, applied to each of the 4 hyper-connection streams:
  `x = a + tanh(gs) * (rms_match(norm s, a) - a) + gm * (concat[norm s, norm a] @ A @ B)`.
  - `gs` and `gm` are `[4, 5120]`, zero-initialised. A is `[10240, r]` and B is `[r, 5120]`.
  - With the gates at 0 the entry returns the anchor exactly, so **T = 2 at init is the B20 model bit for bit**, and
    the gate gradient is non-zero from step 0.
- **Pass LoRA.**
  - `tied` (default): every pass uses the layer's own B20 LoRA, and its gradient sums over passes. The parameter count
    is B20's plus the entries: about 1.02 M at rank 64 and T = 2.
  - `separate`: passes >= 1 get their own copy, which is the looped-Qwen layout. In this mode pass 0's core LoRA only
    learns through the gate.
- **Backward.** The same manual layer-major `block.Layer` chain, with back-propagation through passes. Each visit keeps
  its own store (routes, selection). d s_{p-1} comes from Entry_p's VJP. The anchor gradient sums pass 0's share and
  every entry's share. comp_wkv's d shared_kv accumulates over every visit.
- **Optimizer.** The loop parameters use lr × `--loop-lr-mult`. LoRA and loop keys are clipped as separate groups,
  so the LoRA keys get exactly B20's clipped Adam update while the gates are still 0 (tests). Divergence from B20
  comes from the loop alone.
- **Depth at eval.** `@T` sets the depth. A pass beyond the trained T reuses the last trained pass's parameters.
- **References** (the held-out reads' base log-probs) run at T = 1, which is the plain B20 chain. The step-0 read of a
  loop arm therefore checks the identity on real rows: the trainer's existing step-0 check (`c_r == 0` on every
  held-out row) fails closed if the loop at init is not exactly B20.

## 2. Files

| File | What |
|---|---|
| `src/exl3_mlx/loop.py` | `LoopSpec`, entry, `LoopModel` (the `stqtrain.Model` interface: `rows_grads`, `logprob`, `logprobs_batched`, `final_states`), param flatten, grouped-lr Adam, save/load |
| `tools/b20_r0_train.py` | `--loop-*` flags. Absent = the B20 run byte for byte (same code path, `T.clip_and_adam`) |
| `tools/loop_gate.py` | real-pack identity, gradient and timing gate |
| `tools/loop_eval_build.py` | builds the thinking-off MMLU / GSM8K-direct / NLL item set and `rows.npz` for the producer |
| `tools/prefix/b20/sidecars_for_rows.py` | Engram sidecars for any `rows.npz` (`m5_b20_sidecars.py` with arguments) |
| `tools/loop_eval.py` | scores arms on the cached eval entries; paired stats |
| `tests/test_loop.py`, `tests/test_loop_eval.py` | CPU: identities, BPTT vs finite differences, optimizer, IO, scorer |

CPU tests: `PYTHONPATH=src python -m pytest -q tests/test_loop.py tests/test_loop_eval.py tests/test_block_synthetic.py
tests/test_comp_wkv.py`. That was 28 passed, 2 skipped (the real-pack comp_wkv cases) on the commit that adds this file,
on MLX 0.32.4 CPU. The suite covers:
- T = 1 is the plain chain, forward and grads;
- T = 2 and T = 3 at init are bitwise the plain model;
- tied grads at init equal B20's bitwise;
- BPTT agrees with finite differences to <= 1e-3 for every parameter group at T = 2 and 3, tied and separate;
- a planted no-BPTT defect fails that check.

## 3. Checkpoint layout

`ckpt/step-N/` holds:
- `adapter/`: the B20 export, unchanged, which sushi and loop_eval read.
- `optimizer.safetensors`: Adam for every key, including the `loop.*` keys.
- `state.json`.
- `loop/`: `loop_config.json` (spec, sha) and `loop.safetensors`.

`--resume` restores all of it. `<out>/loop-init/` is the loop's initial draw (its sha is in `run.json`).

## 4. First: the gate (any 128 GB Mac with the pack and the B20 cache)

```sh
H=~/kforge-mlxtrainer; MV=/Volumes/Mover/model-work
VIEW=~/experiments/mlx-stq-trainer-cache/prefix-work/view
MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-gate -- $H/.venv/bin/python tools/loop_gate.py \
  --pack $VIEW --entries $MV/kforge-prefix-b20/out_studio,$MV/kforge-prefix-b20/out_m5 \
  --core 28-35 --passes 2 --comp-wkv --rows 2 --tokens 2048 --out runs/loop-gate
```

(Drop `MLX_METAL_GPU_ARCH` on the Studio.)
- **Pass condition:** G1-G4 all PASS.
- **Record:** `timing.ratio` (looped / B20 `rows_grads` on the same 2 rows) and `loop_peak_gib`.
- **Expected:** ratio about 1.4 (19 + 8 trained visits vs 19). Peak about B20's 25-35 GB plus about 160 MB per extra
  visit per 3k-token row. Use `--loop-low-mem` if memory is tight.
- **On a G2/G3 failure, do not train.** The loop is then not an exact superset of B20 on this host.

## 5. Train the loop arm (matched to B20 main)

This is B20 main's command plus the loop flags, with a new `--out` and the same `--init`, data, lr and comp_wkv:

```sh
tools/with_gpu_lock.sh b20-loop -- $H/.venv/bin/python tools/b20_r0_train.py --pack $VIEW \
  --entries $MV/kforge-prefix-b20/out_studio,$MV/kforge-prefix-b20/out_m5 --arm B20L-28-35-T2 \
  --train-bindings $MV/kforge-prefix-b20/train_bindings_b20.json \
  --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt \
  --s-ho $H/b20data/S_ho.json --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py \
  --read-batch 2 --data $H/b20data/b20.rows.jsonl --data-sha fd65e34c947137cb396af7ed4a8f7a76f64d5dff5a449aa73f15162b1a7e3b2c \
  --lr 1e-4 --comp-wkv --init $H/runs/b20-pilot/init.safetensors --ref-dir $H/runs/b20-main/ref \
  --loop-core 28-35 --loop-passes 2 --loop-lora tied --loop-lr-mult 3 --out $H/runs/b20-loop
```

- **`--ref-dir`.** B20 main's references are reused when chip class and entry sha match, because loop references are
  the plain chain. Otherwise they are recomputed.
- **`--pilot` first.** Run 16 steps (about 1.5-2 h on the M5 Max). Check that `loop_entry.p1.gs_absmax` grows from 0,
  that `grad_norm_loop` is finite, and that the step-0 check passed.
- **The full run** is pre-registered at 224 steps. **The judged step is 112**, as for B20, and its read is the first
  answer.
- **Time estimate:** B20 median 272 s/step × about 1.4 ≈ 6-7 min/step on the M5 Max, so about 12 h to step 112.
- **Step log:** each `step` line carries `grad_norm_lora`, `grad_norm_loop` and `loop_entry` (gate magnitudes).
- **`--loop-lr-mult 3`** puts the loop parameters at 3e-4 against LoRA at 1e-4. That matches looped Qwen's gate:LoRA
  ratio. If the gates stay near 0 by step 56, the loop cannot matter. Try 10 in a second pilot rather than in the
  judged run.

## 6. The reasoning read (teacher-forced, no generation)

The B20 reads measure code-preference D/D_diff. Looped Qwen's gains were on thinking-off reasoning, so read that too.

1. Build the items (Studio CPU). This needs `pip install tokenizers pyarrow`. MMLU-redux and GSM8K are public on
   Hugging Face.

   ```sh
   python tools/loop_eval_build.py --tokenizer ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
     --mmlu mmlu_redux.parquet --mmlu-ok-only --gsm8k gsm8k_test.parquet --n-mmlu 300 --n-gsm8k 300 --out evalset
   ```

   The prompts are short: median about 100-150 tokens.
2. Make the sidecars, then the boundary-20 entries. Use the same producer as the B20 cache, so all arms read identical
   entries.

   ```sh
   python tools/prefix/b20/sidecars_for_rows.py --rows evalset/rows.npz --out evalset/sidecars \
     --release $MV/deepseek-v41-1017.noindex/model --pack ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
     --token-map ~/kforge-prefix/work/tok
   W=~/experiments/mlx-stq-trainer-cache/prefix-work
   PY=$W/venv-mlx/bin/python DRIVER=$W/b20/cpu_spec_produce_swap.py LOCK=tools/with_gpu_lock.sh NICE=0 \
     tools/prefix/produce_loop.sh eval-studio -- --spec $W/spec --prefix-src $W/merged --root $W/view \
     --rows evalset/rows.npz --boundary 20 --decode mlx --sidecars evalset/sidecars --keys evalset/keys.txt \
     --out evalset/entries --group 12 --threads 18 --run-id loop-eval --host-id jasons-studio --allow-studio \
     --start-floor-gb 30 --stop-floor-gb 20
   ```

   This can run on the Studio while the M5 Max trains. B20 rows took about 115 s/row on the Studio. These rows are
   about 20× shorter, so expect minutes per group of 12, not hours, but measure it.
3. Score the arms:

   ```sh
   MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-eval -- $H/.venv/bin/python tools/loop_eval.py \
     --pack $VIEW --entries evalset/entries --items evalset/items.jsonl --out runs/loop-eval --control b20 \
     --arm base=base --arm b20=adapter:$H/runs/b20-main/ckpt/step-000112 \
     --arm loop=loop:$H/runs/b20-loop/ckpt/step-000112 \
     --arm loop_T1=loop:$H/runs/b20-loop/ckpt/step-000112@1 --arm loop_T3=loop:$H/runs/b20-loop/ckpt/step-000112@3
   ```

   Output is `summary.json` with:
   - per-arm MMLU accuracy, GSM8K-direct exact and answer_exact, and NLL;
   - paired wins/losses against base and against `b20`, with exact sign-test p and sign-flip p on NLL.

## 7. Reading the result

- **The loop helps** if `loop` beats `b20` on the judged held-out reads (D_diff) and/or the reasoning read (paired p),
  and `loop_T1` falls back toward `b20`. The second condition shows the gain needs the extra pass, not just different
  adapters.
- **`loop_T3` vs `loop`** shows whether depth extrapolates. Looped Qwen saw T = 2 ≈ T = 3.
- **A null result:** `loop` ≈ `b20` with the gates grown, and the extra pass is not paying off on this base. With the
  gates still near 0, the run did not test the loop: raise `--loop-lr-mult`.

## 8. Caveats

- **Pack revision 1.0.** The B20 cache, references and adapters are revision 1.0. sushi's current pack is revision
  2.0, re-quantized with pair-major experts. Porting needs the trainer's expert reader to read `trellis_pm` and a
  rebuilt cache. The codebook tables are unchanged.
- **Capacity.** Tied adds about 1 M parameters on top of B20's. Separate mode adds a full extra copy of the core
  adapters, which makes it a weaker control.
- **Teacher-forced reads are a proxy.** GSM8K "exact" means greedy would emit the gold tokens and stop. It does not
  measure the model's own longer reasoning. Generation evals need a looped decoder, which sushi does not have.
- **No data-parallel step.** One arm runs on one host. To use two Macs, run the gate, eval entries and pilot on one
  while the other trains.
