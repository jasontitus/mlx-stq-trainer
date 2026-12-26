# REPO_GUIDE: what is here and how it was used

> **2026-11-27 — one tree: `main`.** Every live line is merged into `main`: main's prefix tooling, r0-pin → r0b →
> c1-xexp → b20-compwkv → b20-full, repair-rt-m5 / repair-rt-m5-fast / moveb-ipo, ptest, and the loop work
> (docs/LOOP_B20.md, docs/LOOP_SFT.md). Run everything from a fresh checkout of `main`. The branch tables below are
> history. Branches whose content is NOT on main are kept only as tags:
> - `archive/b20-fast`: its exact speedups reached main through moveb-ipo (`--fast-*`, `block.set_fast`); the rest
>   (fp16/bf16 GEMM, group_rows: not exact) was never adopted.
> - `archive/round1`: the round-1 D / D_val read code; no run used it, and merging it would change r0b_objective under
>   later runs.
> - `archive/b20-main-s1-80`, `archive/r1sft-nov2`, `archive/repair-rt`: exact trees of past runs, superseded by
>   later versions on main (b20-full resume patch, the Nov 4 r1sft trainer, repair-rt-m5).
> Every other branch is fully contained in main (`git merge-base --is-ancestor <branch> main`).

Written 2026-11-07. It covers the kforge rounds R0, C1, R1, B20 and the repair-train prep.
The same file is committed on `b20-full` and `b20-fast`.
It is an inventory and a usage map. For how the trainer works, read the existing docs listed in section 1.

## 1. Purpose and architecture

`mlx-stq-trainer` LoRA-trains **DeepSeek V4.1-Flash-1017** in the sushi **STQ 1.75 bpw** quantization on Apple
Silicon with MLX. Most of the work ran on the M5 Max. The Studio (M1 Ultra) produced prefix-cache entries,
ran the held-out reads and acted as coordinator. Adapters export in a format sushi can load.

| Piece | What it is | Code | Read more |
|---|---|---|---|
| Quantized base | STQ trellis weights, decoded on the fly by a bit-exact Metal kernel. Routed experts are streamed per pass. | `src/exl3_mlx/stq.py`, `stq_linear.py`, `decode.metal`, `moe.py`, `streaming.py` | README.md, RECIPE.md, RESOURCE_PROFILES.md |
| Trainer core | Model, rows/row_grads, LoRA init/export, adapter_config | `src/exl3_mlx/stqtrain.py`, `block.py` | docs/API.md |
| LoRA sites | 8 sites per layer: `wq_a, wq_b, wkv, wo_a, wo_b` (attention) and `w1, w2, w3` (shared expert). Optional `xexp` (per-expert, C1) and `comp_wkv`. `stqtrain.KNOWN_TARGETS` lists them. | `stqtrain.py` | docs/PLAN.md |
| Frozen prefix | Layers 0..B-1 never train. Their output state is precomputed once per row as a **prefix-cache entry**: hidden state plus compressed KV, in format `exl3-frozen-prefix-disk-v1`, producer `dsv41-cpu`. The trainer starts each row from its entry. | `src/exl3_mlx/prefix/`, `prefix_cache.py`, `prefix_disk.py`, `tools/prefix/` | docs/API.md |
| Boundary 20 (B20) | Entries are cut at layer 20. Layer 20 runs live but frozen as a forward-only spec port (compressor -> shared KV, index keys, candidate blocks) in front of the trained layers 21-39. | `stqtrain.Model(frozen_spec_layers=...)`, `spec_chain`, `load_entry(kv_ratio)` | header of `tools/b20_r0_train.py` |
| comp_wkv at L20 | A LoRA on L20's ratio-1 compressor projection (`attn.compressor.wkv`), the compressed KV that layers 21-39 read. It is stored separately (`adapter_config.json: comp_wkv_layers`). Enabled with `--comp-wkv`. It does NOT invalidate the cache, because L20 runs live. | `stqtrain.init_comp_lora`, `comp_layers` | tests/test_comp_wkv.py |
| Rows / groups | A `.rows.jsonl` file plus `.meta.json`. Each group is one positive plus 1-3 negatives (round 0) or exactly one negative (B20). A step takes `--groups-per-step` groups (B20: 4) in `--rows-per-pass` sub-batches (2). Gradients are folded, divided by the group count, clipped at 1.0, then Adam. | `tools/r0_train.py load_groups` | header of r0_train.py |
| Objectives | `gaw` (R0), `ipo_code` (R0b/C1), code-span SFT (R1), `sft_diff` diff-masked SFT (B20), `sft_full` (repair-train, plain copies only) | `tools/r0b_objective.py`, each trainer | |
| Held-out reads | **D** is the classic code-span preference read on the 40 round-0b held-out groups. **D_diff** is the diff-masked version from `ddiff_probe.pair_masks`. Both are reported with a one-sided sign-flip p. Also: the train-subset masked-NLL drop, and the style guard dP_prose/dP_code. Each read is written to `<run>/heldout-step-NNNNNN.json`. | `b20_r0_train.py` (Reader, full_read), `kforge/tools/round1/ddiff_probe.py` (imported **by path**) | |
| Pre-registration | Each round trainer refuses parameters outside its `PREREG` (fail closed). B20: r64 / alpha 128, gps 4, rpp 2, seed 1031, 224 steps, checkpoints 56/112/168/224, **judged step 112**, lr in {1e-4, 3e-4}. | `PREREG` in each trainer | kforge PLAN_* docs |

Other docs in the repo: SIMPLE_FLOW.md (standard SFT), KERNEL_TUNING.md (ktune flow), QUALITY.md (quality gates),
PORTING.md, SOURCES.md, docs/UPSTREAM_INTAKE.md. The plans, verdicts and learnings for each round are in the kforge
workspace (`~/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge`, see PLAN_*.md and LEARNINGS.md).

## 2. Branches (remote `private` = github.com/jasontitus/mlx-stq-trainer)

| Branch | Tip | Derived from | What it holds | Runs that used it |
|---|---|---|---|---|
| `main` | 99844dc | (root) | Base trainer plus all prefix-cache production tooling: producer, sync/move/verify, `r0_cachelimit.py`, `delete_verified_entries.py`. It has 20 prefix commits that no B20 branch has. | Prefix-cache production (R0 cache); tree-ref |
| `r0-pin` | dcdd272 | main @2a5f112 +4 | Round 0 trainer: `--round0`, val guard, `tools/power.py` preflight | r0-main, r0-main-2, r0-diag-2e4 |
| `ptest` | 3780fa7 | r0-pin @5638193 +1 | Prefix-producer quality test: `row_grads_dump.py`, `--objective sft` | producer quality test |
| `r0b` | 5c1c998 | r0-pin +3 | Round 0b: `ipo_code`, `--round0b`, offline gate, calibration | r0b-off-A/B/C |
| `round1` | a1e754b | r0b +2 | Round-1 D / D_val by pair_kind and neg_class, weights | Round-1 read code. No M5 run.json names it. |
| `c1-xexp` | 272ddb6 | r0b +18 | C1: per-expert LoRA `xexp`, expert selection, routing dump, dose calibration and verdict tools, run_guard RSS trigger | c1-* and c1d2-* runs (run.json git 650dd09, df1af82, f913eb0, a79fb17, 6c972a3, all in this history) |
| `round1-sft` | 272ddb6 | = c1-xexp | **Same commit as c1-xexp.** The R1 SFT trainer was never committed here; see section 4. | none directly |
| `b20-compwkv` | d70b9f7 | c1-xexp +2 | B20 arm: frozen spec L20, comp_wkv, `b20_r0_train.py`, smoke, `tools/prefix/b20/` producer driver, plus r1sft_r0_train.py (Nov 4 version) | **B20 pilot** (script sha 8f6a91d1 = this branch), b20-smoke |
| `b20-full` | da540b7 + guide + 51a9281 + 664d827 | b20-compwkv +1 | Section-13 speedups (`--trim-tail/--stream/--offpath-reads`, default off, **all three FAILED their Nov 5 tests and were never used**), `--resume*`, `power.recharge_pause`, `b20_adapter_variants.py`. Also `tools/adoption/` (the M5 launch helpers, 51a9281) and the B20 chain drivers from prefix-work in `tools/prefix/` and `tools/prefix/b20/` (664d827). | **B20 main steps 81-224** (resume, script sha 38fef977), b20-resume-val(2) |
| `b20-fast` | 5558c34 + guide | b20-compwkv +1 | Section-13 tree plus the exact **fastpath** speedups (`--fast-*`), `b20_fastpath_check.py`, `b20_profile_step.py`, `tests/test_b20fast.py`. **Lacks** --resume and recharge_pause. | Fastpath and profile measurements only. Never used for a training run. |
| `repair-rt-m5` | db2bb76 | b20-full +1 | b20-full + the repair-trajectory SFT (`--objective sft_full`, PREREG_RT, `tests/test_rt_sft_full.py`; = the plain copy `mlx-stq-trainer-repair-m5`) | none yet |
| `repair-rt-m5-fast` | repair-rt-m5 +1 | repair-rt-m5 | The repair-pilot trainer: b20-fast's exact `--fast-*` items (no group_rows, no fp16/bf16 GEMM, no probe), `--lora-round {trainer,sushi}`, `tools/rt_fastpath_check.py` + `tools/rt_fastpath_driver.sh`, `tests/test_rt_fast.py`. See section 9. | none yet (M5 exactness check not run) |

| `b20-main-s1-80` | cc3f5fa | b20-compwkv +1 | The exact tree that ran **B20 main steps 1-80**: Studio `mlx-stq-trainer-b20full`, before the resume patch | **B20 main steps 1-80** (script sha c4ee5e4a) |
| `r1sft-nov2` | 83bb7d2 | 272ddb6 (round1-sft) +1 | The Nov 2 `r1sft_r0_train.py` and `test_r1sft.py` from M5 `tree-r1sft` | **r1-pilot, r1-A, r1-B, r1-C** (script sha 4643a458) |
| `repair-rt` | b238711 | b20-compwkv +1 | Repair-trajectory SFT (`--objective sft_full`, pos_only loader) plus `REPAIRTRAIN_2026-11-07.patch`, from Studio `mlx-stq-trainer-repair` | prep only, not launched |
| `repair-rt-m5` | db2bb76 | b20-full (c536eaa) +1 | The same features on the resume-capable tree, plus `REPAIRTRAIN_M5_2026-11-07.patch`, from Studio `mlx-stq-trainer-repair-m5` | prep only, not launched |

Lineage: `main` and `r0-pin` split at 2a5f112. The chain is r0-pin -> r0b -> {round1, c1-xexp (= round1-sft) -> {r1sft-nov2, b20-compwkv -> {b20-full -> repair-rt-m5, b20-fast, b20-main-s1-80, repair-rt}}}.
All branches above are on `private` (pushed 2026-11-07).

## 3. Worktrees (all on the Studio, `git worktree list`)

| Path | Branch | Notes |
|---|---|---|
| `~/experiments/mlx-stq-trainer` | main | Main checkout. The `.venv` here is the Studio test venv. |
| `~/experiments/mlx-stq-trainer-r0pin` | r0-pin | clean |
| `~/experiments/mlx-stq-trainer-ptest` | ptest | clean |
| `~/experiments/mlx-stq-trainer-r0b` | r0b | clean |
| `~/experiments/mlx-stq-trainer-r1` | round1 | clean |
| `~/experiments/mlx-stq-trainer-c1` | c1-xexp | clean |
| `~/experiments/mlx-stq-trainer-r1sft` | round1-sft | Has 2 untracked files: `tools/r1sft_r0_train.py` and `tests/test_r1sft.py` (Nov 4 versions). They are byte-identical to the copies in b20-compwkv and b20-full. |
| `~/experiments/mlx-stq-trainer-b20-git` | b20-compwkv | clean |
| `~/experiments/mlx-stq-trainer-b20full-git` | b20-full | clean |
| `~/experiments/mlx-stq-trainer-b20fast-git` | b20-fast | Created 2026-11-07 from the M5 tree-b20fast |
| `~/experiments/mlx-stq-trainer-b20main-s1-80-git` | b20-main-s1-80 | Created 2026-11-07 |
| `~/experiments/mlx-stq-trainer-r1sft-nov2-git` | r1sft-nov2 | Created 2026-11-07 |
| `~/experiments/mlx-stq-trainer-repair-rt-git` | repair-rt | Created 2026-11-07 |
| `~/experiments/mlx-stq-trainer-repair-rt-m5-git` | repair-rt-m5 | Created 2026-11-07 |
| scratchpad `wt-c1v`, `wt-r0b` (/private/tmp) | detached | Stale and prunable. Their commits are on branches. |

## 4. Plain copies (no .git) and where their code now lives in git

The comparison was run on 2026-11-07. Each tree was hashed and compared against every branch tip, and every
remaining file against all reachable git objects. It excluded runs/, .venv, `__pycache__`, .DS_Store, *.bak*, *.pyc
and BUILD_STAMP.json. All code found only in plain copies was committed on 2026-11-07; the last column names the branch. **Caution:** in the b20* trees, BUILD_STAMP.json `git: 272ddb6` names the base the tree was
rsynced from, not the code it holds. Identify the code a run used by `env.script_sha256` in its run.json.

### Studio (`~/experiments/`)

| Copy | What it is | Used by | Code status |
|---|---|---|---|
| `mlx-stq-trainer-b20` | B20 pilot tree, after the comp_wkv patch | B20 pilot launch (synced to M5 tree-b20) | in git (= b20-compwkv) |
| `mlx-stq-trainer-compwkv` | Pilot tree **before** the comp_wkv patch (backup) | none | **Not versioned on purpose.** It differs from git in `tools/b20_r0_train.py` (sha f0e37fae), `tools/b20_smoke.sh` and `tests/test_b20_sft_diff.py`. It is superseded by b20-compwkv. |
| `mlx-stq-trainer-b20full` | Section-13 tree, Nov 4 17:54, **before the resume patches**. `launch_guarded.sh` ran from here. | **B20 main steps 1-80** (script sha c4ee5e4a) | branch **`b20-main-s1-80`** (cc3f5fa). Its `tools/b20_r0_train.py` (c4ee5e4a) is b20-full minus the --resume patch. |
| `mlx-stq-trainer-b20fast` | Same code as b20-fast. Also holds `runs/fastpath/` results. | fastpath check | in git (b20-fast) |
| `mlx-stq-trainer-repair` | b20-compwkv + `REPAIRTRAIN_2026-11-07.patch` applied (`--objective sft_full`, `--repair-heldout(-sha)`, `--variant`, pos_only loader) | repair-train prep (not launched) | branch **`repair-rt`** (b238711), including the patch file |
| `mlx-stq-trainer-repair-m5` | b20-full + `REPAIRTRAIN_M5_2026-11-07.patch` applied (same features, on the resume-capable tree) | repair-train prep for the M5 (not launched) | branch **`repair-rt-m5`** (db2bb76), including the patch file |
| `mlx-stq-trainer-cache` (131 GB) | Work dir, not a tree. `prefix-work/` holds the pack `view/`, `venv-mlx/`, `out_studio` entries, and `b20/` drivers and logs. Also `b20reader/`, `ddiff/`, `r0-smoke-*`. | B20 cache production, all B20 chain drivers | Scripts and small lists are on **`b20-full`** (664d827): `prefix-work/*` is in `tools/prefix/` and `prefix-work/b20/*` is in `tools/prefix/b20/`. That covers 68 files: all `*.sh`, `*.py`, `*.txt` and `b20_args.txt`, with `done_keys.py`, `b20_eta_watch.sh`, `cpu_spec_produce_swap.py` and the key lists refreshed. Not versioned: files > 1 MB (`moved_hex.txt`, `rows_b20.npz`, `sweep_engram_sample_records.npz`), logs/`*.out`, backups, output json, and all subdirectories (entries, sidecars, view, venvs). |

### M5 Max (`ssh m5-max-host.local`, `~/kforge-mlxtrainer/`)

| Copy | What it is | Used by | Code status |
|---|---|---|---|
| `tree-ref` | main @a256a5f (Oct 31) | r0 reference pass (`r0-ref/`) | Older versions of `tools/prefix/{mini_move,cpu_spec_produce}.py`, in git history. `fixtures/big/*.npz` are gitignored and can be regenerated (`make_stq_fixtures.py --big`). |
| `tree-r0pin` | = r0-pin | r0-main, r0-main-2, r0-diag-2e4 | in git |
| `tree-r0b` | = r0b | r0b-off-A/B/C | in git |
| `tree-c1`, `tree-c1b` | c1 @e1c3526 / @e7793a2 (Nov 1 morning) | early C1 x-exp work (c1-select, c1-init, routing dumps) | in git history (not at the tip) |
| `tree-c1v` | = c1-xexp tip (re-synced as C1 progressed) | c1-cal, c1d-*, c1d2-* | in git |
| `tree-r1sft` | 272ddb6 + **Nov 2** `r1sft_r0_train.py` (sha 4643a458) and `test_r1sft.py` | **R1 arms: r1-pilot, r1-A, r1-B, r1-C** | branch **`r1sft-nov2`** (83bb7d2). The Nov 4 versions in b20-compwkv differ. |
| `tree-b20` | = b20-compwkv content | b20-pilot, b20-smoke | in git |
| `tree-b20full` | = b20-full | B20 main resume (steps 81-224), b20-resume-val(2), trimcheck, streamsmoke | in git |
| `tree-b20fast` | = b20-fast. Its BUILD_STAMP has no fastpath section (copied from b20full). | fastpath / profile runs | in git (since 2026-11-07) |
| `adoption/` | Launch infrastructure: `r0_launch.sh`, `memwatch_log.sh`, `lowfree_watch.sh`, M5 gate scripts | every guarded M5 launch | **`b20-full` `tools/adoption/`** (51a9281): all `*.sh`/`*.py` plus `guard_stub/`. Logs, result json and output dirs were not versioned. The M5 runs still call `$H/adoption/`, not the git copy. |
| `r1chain-tools/merge_m5.py`, `optB/`, `ref-view/`, `pack-subset/`, `entries/` | helpers, pack subset, refs | | data / helpers, not trainer code |

**Where the formerly unversioned code lives now:**

| Plain copy | Git location |
|---|---|
| Studio `mlx-stq-trainer-b20full` | branch `b20-main-s1-80` |
| M5 `tree-r1sft` | branch `r1sft-nov2` |
| Studio `mlx-stq-trainer-repair` | branch `repair-rt` |
| Studio `mlx-stq-trainer-repair-m5` | branch `repair-rt-m5` |
| M5 `adoption/` | `b20-full:tools/adoption/` |
| Studio `prefix-work` scripts | `b20-full:tools/prefix/` |

Not versioned on purpose: `mlx-stq-trainer-compwkv`, which is superseded.
The plain copies themselves were left unchanged.

## 5. Entry points and key flags

All GPU entry points run as `MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh <job> -- <python> <tool>`, on
the M5 under `adoption/r0_launch.sh`, and are launched from the Studio by `tools/launch_guarded.sh`.

| Tool | Role | Key flags |
|---|---|---|
| `tools/r0_train.py` | Generic round trainer (R0 / R0b / C1) | `--pack --entries --data --val --summary --init --out`, `--objective {gaw,ipo_code,sft}`, `--round0`/`--round0b` presets, `--sites`, `--rank --alpha --lr --seed --data-seed`, `--groups-per-step --rows-per-pass`, `--ref-dir` (reuse step-0 refs only on the same chip class and entry sha), `--train-bindings --val-binding --producer`, `--capacity --expert-select` (C1), `--mlx-cache-limit-gb`, `--no-power-check` |
| `tools/r1sft_r0_train.py` | R1 code-span SFT arms | `--arm --data-sha --heldout-data --heldout-groups --row-cap` |
| `tools/b20_r0_train.py` | B20 trainer (boundary 20, sft_diff) | `--arm --data --data-sha --s-ho --ddiff-probe --read-batch 2 --comp-wkv --init`, `--pilot` (16 steps) / `--smoke --max-steps N`. On b20-full: `--resume <ckpt/step-N> --resume-run <run dir> [--resume-validate-steps K]`. Off and failed: `--trim-tail --stream --offpath-reads`. On b20-fast: `--fast-prefetch --fast-lazy-decode --fast-expert-f32 --fast-rpp 4 --fast-spec-batch --fast-compile` (exact), `--fast-group-rows` (FAILED), `--fast-expert-cache-gb` (slower). On repair-rt-m5-fast: the exact `--fast-*` set (with resume / recharge_pause) and `--lora-round {trainer,sushi}` (section 9) |
| `tools/b20_smoke.sh`, `b20_smoke_check.py` | B20 GPU smoke: L20 state, one step, batched-read parity | env paths |
| `tools/b20_offpath_read.py`, `b20_compare_reads.py`, `b20_trim_check.py` | Section-13 test tools (all FAILED, see section 6) | |
| `tools/b20_adapter_variants.py` | Ablation adapters from a trained B20 adapter | `--mode site8/comp/zero21_35/nocomp/scale16`, `--strip-comp-init` |
| `tools/b20_fastpath_check.py`, `b20_profile_step.py` (b20-fast) | One real step per speedup variant, byte-equality vs OFF; per-segment profile | `run --variant <v> --ref-dir`, `compare` |
| `tools/r0_reference.py` | Incremental scale-0 reference pass (`<ref-dir>/<row>.npy`) | `--pack --entries --data --val --ref-dir` |
| `tools/prefix/cpu_spec_produce.py`, `tools/prefix/b20/cpu_spec_produce_swap.py` (+ `mlx_decode_swap.py`) | Prefix-entry producer (`dsv41-cpu`; spec on CPU, MLX decode swap proven bit-identical) | driven by `produce_loop.sh` (one group per process; `GROUP.<job>`, `STOP.<job>`) |
| `tools/prefix/b20/b20_prefix.sh`, `b20_train.sh`, `eq_gate.py`, `done_keys.py`, `m5_b20_sidecars.py` | B20 cache chain (Studio, detached) and producer equality gate | |
| `tools/prefix/sync_entries.sh`, (main) `mini_move.py`, `check_frozen_coverage.py`, `delete_verified_entries.py` | Relay entries and verify sha against MANIFEST.sha256; coverage check | |
| `tools/power.py` | `preflight` (refuse on battery, adapter < 60 W, battery < 20% unless fast-charging), `midrun` (stop at next checkpoint below 15% or on battery), `recharge_pause` (b20-full only: pause below 25% on AC, resume at 60% or after 6 h) | |
| `tools/with_gpu_lock.sh` | Runs one job under the host gpu-lock (`~/experiments/sushi/scripts/gpu-lock.sh`). Owner is `train:mlxtrainer-<job>:<attempt>:<PID>`. The wrapper is the process-group leader. Breaks only dead `mlxtrainer-` holders. | `<job> -- <cmd>` |
| `tools/launch_guarded.sh` | Studio side: holds a foreground ssh, runs r0_launch -> with_gpu_lock -> trainer, attaches `run_guard.sh` to the trainer pid and a remote memwatch. Exit 3 means the guard stopped it; 5 means it tried and could not confirm the stop (the run may still be going, unguarded). | `<name> <guard-ref.json on M5> "<remote cmd>"`; set `LAUNCH_LOGDIR` |
| `tools/run_guard.sh` | Finds the trainer pid by **`r0_train.py` in the command line**, samples RSS, swap, pressure, free disk and step time, and fails closed. A stop is repeated until the run is gone (`GUARD_STOP_S`, 30 min) | `GUARD_*` env, ref json `step_time_limit_s` |
| `tools/sync_to_host.sh` | rsync a tree to a Mac and write BUILD_STAMP.json | `user@host [dir]` |
| `tools/gpu_test.sh` | `pytest -m gpu` under the gpu-lock | pytest args |

### Real command lines (from `runs/*.log.launch` on the M5 and `prefix-work/b20/b20_args.txt`)

The real lines use absolute paths with `~`. They are shortened here: `$H = ~/kforge-mlxtrainer`, `$MV = /Volumes/Mover/model-work`, `$VIEW = ~/experiments/mlx-stq-trainer-cache/prefix-work/view`.

```sh
# B20 main, as resumed at step 80 (cwd $H/tree-b20full, M5)
tools/with_gpu_lock.sh b20-main-r80 -- $H/.venv/bin/python tools/b20_r0_train.py --pack $VIEW \
  --entries $MV/kforge-prefix-b20/out_studio,$MV/kforge-prefix-b20/out_m5 --arm B20 \
  --train-bindings $MV/kforge-prefix-b20/train_bindings_b20.json \
  --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt \
  --s-ho $H/b20data/S_ho.json --base-identity tools/base_identity_stq175.json --ddiff-probe $H/b20data/ddiff_probe.py \
  --read-batch 2 --data $H/b20data/b20.rows.jsonl --data-sha fd65e34c...7e3b2c --lr 1e-4 --comp-wkv \
  --init $H/runs/b20-pilot/init.safetensors --out $H/runs/b20-main \
  --resume $H/runs/b20-main/ckpt/step-000080 --resume-run $H/runs/b20-main
# B20 pilot: same COMMON args with --data $H/b20data/b20-pilot.rows.jsonl --data-sha 2a191462...cc3b --lr 3e-4 --comp-wkv --pilot --out $H/runs/b20-pilot

# Studio wrapper around either (from prefix-work/b20/b20_full_v4.sh / b20_resume_main.sh)
LAUNCH_LOGDIR=<dir> /bin/bash ~/experiments/mlx-stq-trainer-b20full/tools/launch_guarded.sh b20-main-r80 \
  $H/runs/b20-guard-ref.json \
  "cd $H/tree-b20full && export MLX_METAL_GPU_ARCH=applegpu_g16s && /bin/bash $H/adoption/r0_launch.sh $H/runs/b20-main-r80.log -- tools/with_gpu_lock.sh b20-main-r80 -- $H/.venv/bin/python tools/b20_r0_train.py ..."

# Round 0 main (cwd $H/tree-r0pin)
tools/with_gpu_lock.sh r0-main -- $H/.venv/bin/python tools/r0_train.py --round0 --pack $H/pack-subset \
  --entries $MV/kforge-prefix-cache/round0 --data $H/r0data-frozen/round0.rows.jsonl --val $H/r0data-frozen/round0-val.rows.jsonl \
  --summary $H/r0data-frozen/round0.summary.json --producer dsv41-cpu --val-binding d7b4a235...1640 \
  --train-bindings $MV/kforge-prefix-cache/round0/train_bindings.json --val-guard-tasks $H/r0data-frozen/round0-val-twinfree-tasks.txt \
  --delivery-span trained --base-identity tools/base_identity_stq175.json --init $H/runs/r0-main-init.safetensors \
  --seed 1031 --data-seed 1031 --rank 64 --alpha 128 --lr 1e-4 --max-epochs 1 --ref-dir $H/r0-ref --rows-per-pass 2 --out $H/runs/r0-main

# C1 dose-2 arm C3 (cwd $H/tree-c1v): r0_train.py with the round-0 data args above plus
#   --offline-groups/--offline-heldout/--offline-armc ... --init $H/runs/c1-init/c1-xexp-init.safetensors
#   --expert-select $H/runs/c1-select/c1-experts-offline.trainer.json --sites xexp --capacity --lr 0.00045 --out $H/runs/c1d2-C3

# Round 1 arm A (cwd $H/tree-r1sft)
tools/with_gpu_lock.sh r1-A -- $H/.venv/bin/python tools/r1sft_r0_train.py --pack $H/pack-subset \
  --entries $MV/kforge-prefix-r1/out_studio,$MV/kforge-prefix-r1/out_m5,$MV/kforge-prefix-cache/round0 \
  --data $H/r1data-frozen/round1-A.rows.jsonl --arm A --data-sha 15eab656...cc6b --train-bindings $MV/kforge-prefix-r1/train_bindings_r1.json \
  --heldout-data $H/r0data-frozen/round0.rows.jsonl --heldout-summary $H/r0data-frozen/round0.summary.json \
  --heldout-groups $H/r0data-frozen/round0b-offline-heldout-groups.txt --ref-dir $H/r0-ref \
  --base-identity tools/base_identity_stq175.json --init $H/runs/r0-main-init.safetensors --row-cap 8192 --lr 0.0001 --out $H/runs/r1-A
```

## 6. Where outputs live and measured performance

| What | Where |
|---|---|
| Run dirs (M5) | `~/kforge-mlxtrainer/runs/<name>/`: `run.json` (env, script_sha256, src_sha256, args, prereg), `log.jsonl`, `ref/`, `ckpt/step-NNNNNN/{adapter/, optimizer.safetensors, state.json}`, `heldout-step-*.json`, `JUDGED`, `FULL`/`PILOT`. Next to each: `<name>.log`, `.log.launch`, `.memwatch`. |
| Runs | r0-main(-2), r0-diag-2e4, r0b-off-A/B/C, c1-*/c1d-*/c1d2-*, r1-pilot, r1-A/B/C, b20-smoke, b20-pilot, b20-main (+ b20-main-r80 log), b20-resume-val(2), b20-streamsmoke-*, b20-trimcheck.json, b20fast-abort |
| Studio copies of B20 | `kforge/runs/b20/`: b20-main, b20-pilot, `adapters/{pilot-s16, main-s56, s80, s112, s224, s112-nocomp, s112-zero21_35, x0.4, ...}`, layergate-*, ablate112 summary |
| B20 data (M5) | `~/kforge-mlxtrainer/b20data/` (b20.rows.jsonl sha fd65e34c, b20-pilot.rows.jsonl, S_ho.json, ddiff_probe.py); `r0data-frozen/`, `r1data-frozen/` |
| Prefix entries | M5 Mover: `/Volumes/Mover/model-work/kforge-prefix-b20/{out_m5, out_studio, sidecars, train_bindings_b20.json}`, `kforge-prefix-cache/round0`, `kforge-prefix-r1/`. Studio: `~/experiments/mlx-stq-trainer-cache/prefix-work/b20/out_studio`. B20 cache: 724 rows / 540 entries (B20_CACHE_DONE). |
| Fastpath results | M5 `/Volumes/Mover/model-work/b20fast/run-20261104-234024`; Studio `~/experiments/mlx-stq-trainer-b20fast/runs/fastpath/run-20261104-234024/res` |
| Markers | `kforge/runs/r1-markers/B20_*` (each is one line with a timestamp; `.void-*` files are voided attempts) |
| Venvs | M5 `~/kforge-mlxtrainer/.venv` (MLX 0.32.4, Python 3.12.14); Studio `~/experiments/mlx-stq-trainer/.venv`; producer `prefix-work/venv-mlx` |

| Measurement (M5 Max, applegpu_g16s) | s/step | Peak GB | Source |
|---|---|---|---|
| B20 smoke, 1 step, 2 groups | 111 | 22.8 | B20_SMOKE_OK |
| B20 pilot, 16 steps, lr 3e-4 | median 268 (222-300) | 35.5 | B20_PILOT_READ, runs/b20-pilot/log.jsonl |
| B20 main, 224 steps, lr 1e-4, comp_wkv | median 272 (162-330) | 35.4 | runs/b20-main/log.jsonl; started 11-05 08:59, power stop at step 80, resumed 20:05, done 11-06 11:15 |
| Profile, 1 step, 4 rows, flags off | 227 | 25.7 | B20_PROFILE: routed-MoE GEMMs 35%, bwd recompute 13%, bwd sparse attention 11%, expert decode 10%, expert read 7% (205 GB read per step) |
| Fastpath combined (prefetch + lazy_decode + expert_f32 + rpp4 + spec_batch + compile) | 183 (x1.226), byte-identical | 59.7 | B20_FASTPATH. Per item: prefetch x1.108, group_rows x1.117 **FAIL (routes differ)**, rpp4 x1.087, lazy_decode x1.073, expert_f32 x1.052, spec_batch x1.024, compile x1.017, expert_cache x0.893. fp16/bf16 GEMM x1.21/x1.15 not exact, not adopted. |
| `--trim-tail` / `--stream` / `--offpath-reads` | FAIL | | B20_TRIM_TEST (rc 1), B20_STREAM_TEST, B20_OFFPATH_TEST (\|dc\| > 2e-3 on 3 rows, \|dc_diff\| on 22 pairs) -> B20_SPEEDUPS_BLOCKED |

B20 outcome: the judged step 112 was **NULL**: D_diff40 +0.0028, p 0.243 (B20_VERDICT_112). Train D_diff was
+0.0875 (dosed). Steps 168 and 224 were reported but not judged (B20_HELDOUT).

## 7. Tests

```sh
cd <worktree>
PYTHONPATH=src ~/experiments/mlx-stq-trainer/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_b20_sft_diff.py tests/test_comp_wkv.py tests/test_b20_speedups.py   # + tests/test_b20fast.py on b20-fast
```

| Set | Needs | Last result |
|---|---|---|
| test_b20_sft_diff, test_comp_wkv, test_b20_speedups (b20-full) | CPU only (FakeB20 harness, `mx.set_default_device(mx.cpu)`) | 38 passed, 2 skipped (da540b7) |
| test_b20fast + test_b20_sft_diff + test_comp_wkv (b20-fast) | CPU only (stand-in for the Metal decode). Needs `PYTHONPATH=src`, because it imports test_block_synthetic. | 48 passed, 2 skipped; test_b20_speedups 20 passed (2026-11-07, Studio) |
| 2 tests in test_comp_wkv | `SV_REAL=1 SV_MLXVIEW=<mlx view of the STQ pack>` | skipped on CPU |
| `-m gpu` tests (test_stq, test_backward_chain, test_block_chain_fd, test_hc_gate_vs_refs, test_suffix_vs_spec, prefix/test_rope_r0_spec, test_engram_hash_spec, ...) | Metal plus the real pack (`KFORGE_PACK`, `STQ_PACK`, `KFORGE_REFS`, `DSV41_SPEC`). Run only through `tools/gpu_test.sh` (gpu-lock). | not run here |
| test_power, test_run_guard, test_r0_*, test_c1_*, test_r1sft, test_xexp* | CPU | |
| `tools/test_with_gpu_lock.sh` | private lock dir, safe | |
| `test_rt_sft_full.py` | CPU (FakeB20); in git on repair-rt-m5 and repair-rt-m5-fast | |
| `test_rt_fast.py` (repair-rt-m5-fast) | CPU only (`PYTHONPATH=src`; imports test_block_synthetic, test_b20_sft_diff, test_rt_sft_full) | 43 passed (2026-11-07, Studio); with the CPU set above + power/run_guard/r0_*/c1_*/r1sft/xexp*: 266 passed, 2 skipped (db2bb76: 223 passed, 2 skipped) |

The fastpath exactness claims rest on the M5 GPU run (B20_FASTPATH), not on the CPU tests. `--resume` and
`recharge_pause` were validated by a real resume (re-run steps matched bit-for-bit), but no unit test covers them.

## 8. Gotchas

- **Shells.** Jason's interactive shell is zsh: quote globs and remote paths. Scripts run under `/bin/bash` 3.2: no
  `mapfile`, `declare -A` or `${v,,}`. Most scripts use `set -euo pipefail`. `launch_guarded.sh`, `run_guard.sh`
  and `r0_launch.sh` deliberately use `set -uo pipefail`, because they must survive expected non-zero exits.
- **gpu-lock.** The M5 and Studio GPUs are shared with sushi generation and scoring. Every GPU job, including GPU
  tests, goes through `with_gpu_lock.sh` / `gpu_test.sh`. Never break a live holder. The wrapper only reaps dead
  `mlxtrainer-` holders.
- **Trainer filename.** `run_guard.sh` finds the trainer by `r0_train.py` in the command line. A new trainer must
  keep that substring in its filename (b20_r0_train.py and r1sft_r0_train.py do this on purpose).
- **memwatch.** `launch_guarded.sh` starts `adoption/memwatch_log.sh` on the trainer pid, writing
  `runs/<name>.memwatch`. Run memwatch beside any big MLX job. The guard ref json (`runs/b20-guard-ref.json`) sets the
  step-time limit.
- **launch_guarded.sh LOGDIR.** The default log dir is a session-specific `/private/tmp/claude-501/...` path. Always
  set `LAUNCH_LOGDIR`.
- **M5 power (94 W charger).** Under training load the M5 can drain its battery even on AC. B20 main stopped at step 80 when the battery hit
  14% (`midrun` < 15%). On b20-full, `recharge_pause` idles between steps below 25% until 60%. **b20-fast has neither
  recharge_pause nor --resume.** Port those before using it for a long run. `preflight` refuses adapters below 60 W.
- **GPU arch env.** Set `MLX_METAL_GPU_ARCH=applegpu_g16s` on the M5.
- **Prefix-cache invalidation.** An entry is the frozen base state at the boundary. It is keyed by token ids and the
  binding (pack identity, producer `dsv41-cpu`, boundary 20) and is sha-verified against MANIFEST/bindings. Any change
  at or below the boundary invalidates **every** entry and needs a fresh cache: a LoRA site on layers <= 19, a
  different pack or quant, a producer change, or moving the boundary. A comp_wkv or other change on the live L20 does
  not invalidate entries. Training any other L20 projection would need code in `spec_chain`, because L20 is
  forward-only. Step-0 references (`--ref-dir`) are reused only on the same chip class and entry sha.
- **ddiff_probe.py** is imported by path from the kforge repo (`tools/round1/ddiff_probe.py`). The M5 has a copy in
  `b20data/`. Changing it changes D_diff.
- **PREREG fail-closed.** B20 refuses other rank, sites, steps or lr. The judged step is 112. `--pilot` and `--smoke`
  are separate modes.
- **Provenance.** Prefer `run.json env.script_sha256` / `src_sha256` over BUILD_STAMP.json in the b20* trees (see
  section 4). `tools/sync_to_host.sh` writes BUILD_STAMP.json only from a git tree.
- **Branch staleness.** The B20 branches do not contain main's last 20 prefix commits (r0_cachelimit,
  delete_verified_entries, check_frozen_coverage, moved_elsewhere). Producer work belongs on main.

## 9. repair-rt-m5-fast: the repair-pilot trainer (2026-11-07)

**Fast path.** b20-fast's exact items, ported onto the resume-capable repair tree: `--fast-rpp 4`, `--fast-prefetch N`,
`--fast-lazy-decode`, `--fast-expert-f32`, `--fast-expert-cache-gb G`, `--fast-spec-batch`, `--fast-compile`. All default
OFF; an all-off run is op for op the repair-rt-m5 code and writes the same run.json (OFF flags and the default rounding are
left out of `args`; `fast` / `lora_round` appear only when set). Not ported: `--fast-group-rows` (routes differed on the
GPU), the fp16/bf16 GEMM variants (not exact), the GEMM probe and `b20_profile_step.py`. Section-13 trim/stream/offpath
stay refused for the RT variant. spec_batch is tested with and without comp_wkv (the pilot has none). The exactness in the
B20 config is B20_FASTPATH (M5 GPU); for the pilot config it is **not yet measured**.

**LoRA rounding.** `--lora-round trainer` (default) is the spec LoRALinear, `(base_f32 + scale z).astype(x.dtype)`.
`--lora-round sushi` makes every LoRA site's forward value what sushi serves (`dsv41_model.zig` loraAdd / loraAddZ):
`base_f32.astype(x.dtype) + (scale z).astype(x.dtype)`, so for bf16 x a delta below half a bf16 ulp of the base is
dropped. The switch is `block.set_lora_round` inside `block.lora_apply`, the one place every trainer LoRA product lives
(site(), grouped wo_a, the comp_wkv hook and comp_tail; a test scans the trainer's modules for any other `(x @ a) @ b`).
The backward is unchanged (astype passes the cotangent through), so sushi-mode grads equal the trainer-mode VJP for the
same cotangent. B = 0 gives the same bits in both modes, so scale-0 references (`--ref-dir`) stay valid. A sushi run
records `lora_round` in run.json and every ckpt state.json; `--resume` refuses a mode that differs from the original run.

**Pilot variant RT1-P (2026-11-07).** PREREG_RT `variant_lora` registers the q+o pilot: `--objective sft_full --variant
RT1-P --lr 5e-5` = wq_a, wq_b, wo_b of layers 21-39, rank 16, alpha 32 (scale 2), no shexp, no comp_wkv (--comp-wkv is
refused), every other PREREG_RT item shared (gps 4, rpp 2, seeds 1031, 2 epochs, ckpts 0.5/1/1.5/2, reads at epochs 1/2,
rt_judged). `lora_cfg(a)` is the one place sites / rank / alpha are chosen (init, scale, check_rank, exported
adapter_config via `_CkArgs`); B20, RT1-Q and RT1-KV keep the 8-site r64/a128 values. run.json `rt` records rank/alpha.
A resume from a checkpoint of another variant is refused (init_sha256). Tests: tests/test_rt_sft_full.py `rt1p`.

**Exactness check (M5, not run).** `tools/rt_fastpath_check.py` runs one step's `step_grads` on the first ROWS (4) groups
of the RT data permutation, pilot config, synthetic adapter (init_lora A, B ~ N(0, 2e-3); or `ADAPTER=<dir>`), and
compares OFF vs OFF, then the B20 combined set (`rpp 4, prefetch 4, lazy_decode, expert_f32, spec_batch, compile,
expert_cache 24 GB`) vs OFF, byte for byte (per-row loss, log-probs, every grad tensor, routes, folded grads), plus an
INFO run in trainer rounding; if combined fails it bisects item by item. Needs RT_DATA_FROZEN and RT cache entries for
those rows. Deploy, dry-run, then run:

```sh
rsync -a --exclude .git --exclude .venv --exclude runs ~/experiments/mlx-stq-trainer-repair-rt-m5-git/ \
  m5-max-host.local:kforge-mlxtrainer/tree-rtfast/
# on the M5:
cd ~/kforge-mlxtrainer/tree-rtfast && export H=$HOME/kforge-mlxtrainer MVR=/Volumes/Mover/model-work/kforge-prefix-rt1
PACK=$HOME/experiments/mlx-stq-trainer-cache/prefix-work/view ENTRIES=$MVR/out_m5,$MVR/out_studio \
DATA=$H/rtdata/rt.rows.jsonl DATA_SHA=<sha from RT_DATA_FROZEN> BIND=$MVR/train_bindings_rt1.json \
  /bin/bash tools/rt_fastpath_driver.sh                      # DRY_RUN=1 default: prints the 4 jobs
# then the same line with DRY_RUN=0 nohup ... > $H/runs/rtfast-driver.out 2>&1 < /dev/null &
```

Estimate (scaled from B20_FASTPATH: OFF 227 s, combined 183 s for 4 rows of ~2.7k ids; repair rows ~5k ids): OFF ~6-8
min per job, combined ~5-7 min, ~20 s job overhead; 4 jobs ~25-35 min plus gpu-lock waits (+ ~45 min if it bisects).
Peak memory: OFF ~30-40 GB; combined ~70-85 GB (rpp 4 on ~5k-id rows + the 24 GB expert cache; B20 combined was 59.7
GB on shorter rows). The driver starts a job only when the gpu-lock is free with an empty queue and >= 60 GB (OFF) /
100 GB (combined) is available, and makes a job yield (abort file) below 6 GB available or when another gpu-lock user
queues. Result: `$OUT/RT_FASTPATH` (default `OUT=/Volumes/Mover/model-work/rtfast/run-<stamp>`), exit 0 = PASS.
