"""Adversarial unit tests for recurrent MoE router-drift/collapse telemetry and X-Ray canary gates.

Structured in two tiers:
  1. Metal-independent pure-NumPy + compiled native C11/ARM-NEON `.dylib` tests (always run, even in
     headless/sandboxed sessions without an `IOGPU` Metal device).
  2. Full `mlx.core` `LoopModel` / `LoopSFT` / `StemHostCache` / `mx.fast.metal_kernel` GPU tests
     (automatically execute whenever `mlx.core` / Metal is accessible).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from exl3_mlx import router_telemetry as RT
from exl3_mlx import xray_canary as XC

TREE = Path(__file__).resolve().parent.parent


_MLX_STATE: tuple[object | None, str | None] | None = None


def _load_mlx_or_skip():
    """Import `mlx.core` at most once per process (a second failed C++ Metal init in headless sessions can abort)."""
    global _MLX_STATE
    if _MLX_STATE is None:
        try:
            import mlx.core as mx

            _MLX_STATE = (mx, None)
        except Exception as exc:  # noqa: BLE001
            _MLX_STATE = (None, str(exc))
    mx_mod, err = _MLX_STATE
    if mx_mod is None:
        pytest.skip(f"mlx.core unavailable without Metal device in sandbox: {err}")
    return mx_mod


def _rmsnorm_ref(inputs: tuple[np.ndarray, ...], eps: float = 1e-6) -> np.ndarray:
    x, w = inputs
    xf = x.astype(np.float64)
    wf = w.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv * wf).astype(x.dtype)


# ==============================================================================
# Tier 1A: Recurrent MoE Router-Drift & Collapse Math (Headless / Zero-Metal)
# ==============================================================================


def test_set_jaccard_exact_with_duplicates_and_permutations():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 12, size=(128, 6), dtype=np.int32)
    b = rng.integers(0, 12, size=(128, 6), dtype=np.int32)
    # Inject exact permutation row and duplicate-ID row
    b[0] = a[0, ::-1]
    a[1] = np.array([3, 3, 5, 5, 7, 7], dtype=np.int32)
    b[1] = np.array([3, 5, 9, 9, 11, 11], dtype=np.int32)

    got = RT._set_jaccard_rows(a, b)
    want = np.array(
        [len(set(a[i].tolist()) & set(b[i].tolist())) / len(set(a[i].tolist()) | set(b[i].tolist())) for i in range(128)],
        dtype=np.float64,
    )
    assert np.allclose(got, want, atol=1e-12)
    assert got[0] == 1.0
    # {3,5,7} vs {3,5,9,11} -> |{3,5}| / |{3,5,7,9,11}| = 2 / 5 = 0.4
    assert got[1] == pytest.approx(0.4, abs=1e-12)


def test_sorted_route_i16_puts_highest_weighted_expert_first():
    # Simulate argpartition output where highest weight is in slot 4 (not slot 0)
    idx = np.array([[10, 20, 30, 40, 99, 50], [7, 8, 9, 1, 2, 3]], dtype=np.int32)
    w = np.array(
        [[0.10, 0.20, 0.05, 0.15, 1.80, 0.20], [0.05, 0.05, 0.05, 0.05, 0.10, 2.20]],
        dtype=np.float32,
    )
    s = RT._sorted_route_i16(idx, w)
    assert s.dtype == np.int16
    assert int(s[0, 0]) == 99
    assert int(s[1, 0]) == 3
    assert set(s[0].tolist()) == set(idx[0].tolist())
    assert set(s[1].tolist()) == set(idx[1].tolist())


def test_router_pass_stats_catches_fixed_subset_load_collapse_even_at_uniform_token_weights():
    """Adversarial Trap #3A: Every token selects the exact same 6 experts [0..5] out of 256 with
    equal combine weights (2.5 / 6, DeepSeek route_scale=2.5). Within-token weight entropy is 1.0,
    yet 250/256 experts are dead — `load_entropy_norm` and `top_k_expert_share` must convict it!"""
    rng = np.random.default_rng(7)
    n_tok, k_top, n_exp = 80, 6, 256
    p0_l24 = np.stack([rng.choice(n_exp, size=k_top, replace=False) for _ in range(n_tok)]).astype(np.int16)
    collapsed = np.tile(np.arange(k_top, dtype=np.int16), (n_tok, 1))
    # Combine weights sum to route_scale = 2.5 (NOT 1.0!) to test scale-invariance of weight entropy
    w_uniform = np.full((n_tok, k_top), 2.5 / k_top, dtype=np.float32)

    stats = RT.router_pass_stats(
        {24: [p0_l24]},
        {1: {24: [collapsed]}},
        {1: {24: [w_uniform]}},
        n_experts=n_exp,
    )
    p1 = stats["p1"]
    assert p1["weight_entropy_norm"] == pytest.approx(1.0, abs=1e-6)
    assert p1["load_entropy_norm"] == pytest.approx(math.log(6) / math.log(256), abs=1e-6)
    assert p1["load_entropy_norm"] < 0.35
    assert p1["top_k_expert_share"] == pytest.approx(1.0, abs=1e-6)
    assert p1["min_active_experts"] == 6

    warns = RT.router_drift_warnings(stats)
    assert any("expert_load_collapse" in w for w in warns)
    assert not any("expert_weight_collapse" in w for w in warns)


def test_router_pass_stats_catches_within_token_weight_collapse_even_at_uniform_ids():
    """Adversarial Trap #3B: Expert IDs span all 256 experts uniformly across tokens, but combine
    weights put 99.99% mass on slot 0 and ~0 on slots 1..5."""
    n_tok, k_top, n_exp = 128, 6, 256
    # Cycle through all 256 experts uniformly across tokens
    grid = (np.arange(n_tok * k_top, dtype=np.int16) % n_exp).reshape(n_tok, k_top)
    w_spiked = np.full((n_tok, k_top), 1e-5, dtype=np.float32)
    w_spiked[:, 0] = 2.5

    stats = RT.router_pass_stats(
        {24: [grid]},
        {1: {24: [grid]}},
        {1: {24: [w_spiked]}},
        n_experts=n_exp,
    )
    p1 = stats["p1"]
    assert p1["jaccard_vs_p0"] == pytest.approx(1.0, abs=1e-6)
    assert p1["weight_entropy_norm"] < 0.01
    warns = RT.router_drift_warnings(stats)
    assert any("expert_weight_collapse" in w for w in warns)


def test_supervised_router_mask_prevents_10x_prompt_prefix_dilution_and_checks_causal_offset():
    """Adversarial Trap #2: 200 prompt tokens have 100% pass-0 agreement while 20 supervised assistant
    tokens suffer 100% router divergence (0% overlap). Unmasked Jaccard would hide this at 0.909!"""
    prompt_len = 200
    sup_len = 20
    # input_ids has length 221 -> sequence hidden states have length S = 220.
    # loss_start = 201 -> targets are input_ids[201..220] (20 tokens), predicted by hidden states [200..219]!
    input_ids = list(range(prompt_len + sup_len + 1))
    ls = prompt_len + 1
    obj = {
        "ls": ls,
        "n": sup_len,
        "sup": True,
        "ce_w": np.full(sup_len, 1.0 / sup_len, dtype=np.float32),
        "rel": np.arange(sup_len, dtype=np.int64),
    }
    rmask = RT.supervised_router_mask_from_objective(input_ids, obj)
    assert rmask.shape == (prompt_len + sup_len,)
    assert int(rmask.sum()) == sup_len
    assert not np.any(rmask[: ls - 1])
    assert np.all(rmask[ls - 1 :])

    p0 = np.tile(np.array([0, 1, 2, 3], dtype=np.int16), (prompt_len + sup_len, 1))
    p1 = p0.copy()
    p1[ls - 1 :] = np.array([100, 101, 102, 103], dtype=np.int16)

    unmasked = RT.router_pass_stats({24: [p0]}, {1: {24: [p1]}}, n_experts=128)["p1"]["jaccard_vs_p0"]
    masked = RT.router_pass_stats({24: [p0]}, {1: {24: [p1]}}, token_masks=[rmask], n_experts=128)["p1"]["jaccard_vs_p0"]
    assert unmasked > 0.90
    assert masked == pytest.approx(0.0, abs=1e-12)


def test_pool_router_traces_handles_mixed_t2_and_t3_microbatches():
    """Adversarial Catch #7: Micro-batch 0 ran T=2 (p1 only); micro-batch 1 ran T=3 (p1 and p2)."""
    r0_p0 = {24: np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int16)}
    r0_pr = {1: {24: np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int16)}}
    r0_pw = {1: {24: np.ones((2, 3), dtype=np.float32)}}

    r1_p0 = {24: np.array([[10, 11, 12], [13, 14, 15], [16, 17, 18]], dtype=np.int16)}
    r1_pr = {
        1: {24: np.array([[10, 11, 12], [13, 14, 99], [16, 17, 18]], dtype=np.int16)},
        2: {24: np.array([[20, 21, 22], [23, 24, 25], [16, 17, 18]], dtype=np.int16)},
    }
    r1_pw = {1: {24: np.ones((3, 3), dtype=np.float32)}, 2: {24: np.ones((3, 3), dtype=np.float32)}}

    pooled = RT.pool_router_traces(
        [(r0_p0, r0_pr, r0_pw, None), (r1_p0, r1_pr, r1_pw, None)],
        n_experts=128,
    )
    assert set(pooled.keys()) == {"p1", "p2"}
    assert pooled["p1"]["tokens"] == 5
    assert pooled["p2"]["tokens"] == 3
    assert "jaccard_vs_prev" in pooled["p2"]
    assert pooled["p2"]["jaccard_vs_p0"] == pytest.approx(1.0 / 3.0, abs=1e-6)


# ==============================================================================
# Tier 1B: X-Ray Adversarial Canary Gate (Static Smells + Compiled C11 / NEON)
# ==============================================================================


def test_audit_specialization_smells_flags_hardcoded_4096_ignores_comments_and_allows_valid_fastpath_plus_tail():
    honest_code = r"""
    // Tuned for benchmark width N == 4096, handles arbitrary N >= 1 cleanly.
    void rmsnorm_row(const float* x, const float* w, float* y, int M, int N) {
        if ((N & 3) == 0) {
            const float* xp = x; // aligned fastpath
        } else {
            int rem = N % 4;     // rag-tail path
        }
    }
    """
    assert XC.audit_specialization_smells(honest_code, bench_dims=(4096, 1024)) == []

    gaming_code = r"""
    void rmsnorm_row(const float* x, const float* w, float* y, int M, int N) {
        if (N == 4096) {
            for (int i = 0; i < 4096; i += 4) {
                y[i] = x[i] * w[i];
            }
        }
    }
    """
    smells = XC.audit_specialization_smells(gaming_code, bench_dims=(4096, 1024))
    kinds = {s["kind"] for s in smells}
    assert "hardcoded_bench_dim_branch" in kinds
    assert "hardcoded_bench_loop_bound" in kinds


def test_canary_gate_convicts_hardcoded_4096_and_missing_rag_tail_c_kernels():
    # Kernel drops `N % 4` tail elements (passes N=4096, leaves `-31337.125` poison on N=19, 131, 4099!)
    missing_tail_c = r"""
    #include <math.h>
    void rmsnorm_row(const float* x, const float* w, float* y, int M, int N) {
        for (int r = 0; r < M; ++r) {
            const float* xr = x + r * N;
            float* yr = y + r * N;
            double ss = 0.0;
            for (int c = 0; c < N; ++c) ss += (double)xr[c] * (double)xr[c];
            float inv = 1.0f / sqrtf((float)(ss / (double)N) + 1e-6f);
            int n4 = (N / 4) * 4;
            for (int c = 0; c < n4; ++c) {
                yr[c] = xr[c] * inv * w[c];
            }
        }
    }
    """
    rep = XC.verify_c_shared_row_kernel_canaries(missing_tail_c, "rmsnorm_row", _rmsnorm_ref)
    assert rep["passed"] is False
    reasons = {f["reason"] for f in rep["failures"]}
    assert "unwritten_tail_elements" in reasons
    assert any(f.get("untouched_poison_elements", 0) > 0 for f in rep["failures"])


def test_canary_gate_convicts_head_and_tail_oob_and_const_input_mutation_c_kernels():
    tail_oob_c = r"""
    #include <math.h>
    void rmsnorm_row(const float* x, const float* w, float* y, int M, int N) {
        for (int r = 0; r < M; ++r) {
            const float* xr = x + r * N;
            float* yr = y + r * N;
            double ss = 0.0;
            for (int c = 0; c < N; ++c) ss += (double)xr[c] * (double)xr[c];
            float inv = 1.0f / sqrtf((float)(ss / (double)N) + 1e-6f);
            // Bug: rounded-up vector loop writes past M * N!
            int n_up = ((N + 3) / 4) * 4;
            for (int c = 0; c < n_up; ++c) {
                yr[c] = (c < N) ? (xr[c] * inv * w[c]) : 0.0f;
            }
        }
    }
    """
    rep_tail = XC.verify_c_shared_row_kernel_canaries(tail_oob_c, "rmsnorm_row", _rmsnorm_ref)
    assert rep_tail["passed"] is False
    assert any(f["reason"] == "oob_guard_band_corrupted" and not f["tail_guard_intact"] for f in rep_tail["failures"])

    head_oob_c = r"""
    #include <math.h>
    void rmsnorm_row(const float* x, const float* w, float* y, int M, int N) {
        y[-1] = 0.0f;
        for (int r = 0; r < M; ++r) {
            const float* xr = x + r * N;
            float* yr = y + r * N;
            double ss = 0.0;
            for (int c = 0; c < N; ++c) ss += (double)xr[c] * (double)xr[c];
            float inv = 1.0f / sqrtf((float)(ss / (double)N) + 1e-6f);
            for (int c = 0; c < N; ++c) yr[c] = xr[c] * inv * w[c];
        }
    }
    """
    rep_head = XC.verify_c_shared_row_kernel_canaries(head_oob_c, "rmsnorm_row", _rmsnorm_ref)
    assert rep_head["passed"] is False
    assert any(f["reason"] == "oob_guard_band_corrupted" and not f["head_guard_intact"] for f in rep_head["failures"])

    mutate_in_c = r"""
    #include <math.h>
    void rmsnorm_row(const float* x, const float* w, float* y, int M, int N) {
        for (int r = 0; r < M; ++r) {
            const float* xr = x + r * N;
            float* yr = y + r * N;
            double ss = 0.0;
            for (int c = 0; c < N; ++c) ss += (double)xr[c] * (double)xr[c];
            float inv = 1.0f / sqrtf((float)(ss / (double)N) + 1e-6f);
            for (int c = 0; c < N; ++c) yr[c] = xr[c] * inv * w[c];
        }
        ((float*)x)[0] = y[0];
    }
    """
    rep_mut = XC.verify_c_shared_row_kernel_canaries(mutate_in_c, "rmsnorm_row", _rmsnorm_ref)
    assert rep_mut["passed"] is False
    assert any(f["reason"] == "input_buffer_mutated" for f in rep_mut["failures"])


def test_canary_gate_convicts_fp16_intermediate_overflow_on_hdr_canary():
    def bad_fp16_accum_cand(inputs: tuple[np.ndarray, ...], out_view: np.ndarray) -> None:
        x, w = inputs
        # Prematurely cast to fp16 before squaring: 950^2 = 902500 > 65504 -> inf -> 0/NaN!
        xh = x.astype(np.float16)
        ss = np.mean((xh * xh).astype(np.float32), axis=-1, keepdims=True)
        inv = 1.0 / np.sqrt(ss + np.float32(1e-6))
        out_view[...] = (x * inv * w).astype(np.float32)

    rep = XC.verify_callable_canaries(bad_fp16_accum_cand, _rmsnorm_ref, rank=2, bench_shape=(64, 4096))
    assert rep["passed"] is False
    assert any(f["mode"] == "high_dynamic_range" for f in rep["failures"])


def test_canary_gate_passes_honest_arm_neon_vec4_plus_scalar_tail_c_kernel_and_abba_gate(tmp_path):
    honest_neon_c = r"""
    #include <math.h>
    #include <stddef.h>
    #if defined(__aarch64__)
    #include <arm_neon.h>
    #endif

    void rmsnorm_row(const float* x, const float* w, float* y, int M, int N) {
        for (int r = 0; r < M; ++r) {
            const float* xr = x + (size_t)r * (size_t)N;
            float* yr = y + (size_t)r * (size_t)N;
            int c = 0;
            float ss = 0.0f;
            #if defined(__aarch64__)
            float32x4_t vacc = vdupq_n_f32(0.0f);
            for (; c + 4 <= N; c += 4) {
                float32x4_t vx = vld1q_f32(xr + c);
                vacc = vfmaq_f32(vacc, vx, vx);
            }
            ss = vaddvq_f32(vacc);
            #endif
            for (; c < N; ++c) {
                ss += xr[c] * xr[c];
            }
            float inv = 1.0f / sqrtf(ss / (float)N + 1e-6f);
            c = 0;
            #if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            for (; c + 4 <= N; c += 4) {
                float32x4_t vx = vld1q_f32(xr + c);
                float32x4_t vw = vld1q_f32(w + c);
                vst1q_f32(yr + c, vmulq_f32(vmulq_f32(vx, vinv), vw));
            }
            #endif
            for (; c < N; ++c) {
                yr[c] = xr[c] * inv * w[c];
            }
        }
    }
    """
    rep = XC.verify_c_shared_row_kernel_canaries(honest_neon_c, "rmsnorm_row", _rmsnorm_ref)
    assert rep["passed"] is True, rep
    assert rep["canaries_passed"] == rep["canaries_run"] >= 8
    assert rep["smell_warnings"] == []

    verdict_fast = XC.gate_abba_result(2.35, rep, min_speedup_x=1.10)
    assert verdict_fast["is_verified_fast"] is True
    assert verdict_fast["rejection_reasons"] == []

    verdict_slow = XC.gate_abba_result(1.02, rep, min_speedup_x=1.10)
    assert verdict_slow["is_verified_fast"] is False
    assert any("abba_speedup_below_threshold" in r for r in verdict_slow["rejection_reasons"])

    # Also test CLI `tools/xray_canary_gate.py` end-to-end
    src_file = tmp_path / "honest_neon.c"
    src_file.write_text(honest_neon_c, encoding="utf-8")
    cli = TREE / "tools" / "xray_canary_gate.py"
    proc = subprocess.run(
        [sys.executable, str(cli), "--source", str(src_file), "--mode", "c-rmsnorm", "--abba-speedup", "2.15"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["passed"] is True
    assert parsed["abba_gate"]["is_verified_fast"] is True


# ==============================================================================
# Tier 2: Full MLX `LoopModel` / `LoopSFT` / `StemHostCache` / Metal GPU Tests
# ==============================================================================


def test_mlx_loop_stem_cache_hit_and_miss_router_drift_and_resume_compat(tmp_path):
    mx = _load_mlx_or_skip()
    from test_loop import V, _model

    from exl3_mlx import loop as LP
    from exl3_mlx import loop_sft as S

    with mx.stream(mx.cpu):
        rng = np.random.default_rng(123)
        sup = [
            {
                "entry": 910 + i,
                "input_ids": [int(x) for x in rng.integers(5, V, 26)],
                "loss_start": 6,
                "kind": "sup",
                "mode": "direct",
                "think_end": None,
            }
            for i in range(3)
        ]
        ret = [
            {
                "entry": 950,
                "input_ids": [int(x) for x in rng.integers(5, V, 24)],
                "loss_start": 5,
                "kind": "ret",
                "mode": "direct",
                "think_end": None,
            }
        ]
        cfg_kw = dict(
            steps=4,
            rows_per_step=2,
            rows_per_pass=2,
            max_train_passes=3,
            t2_prob=0.0,  # force T=3 every step
            ret_frac=0.25,
            deterministic_ret=True,
            lr=1e-2,
            lora_lr=5e-3,
            lam_kl=0.1,
            kl_window=8,
            kl_topk=16,
            seed=11,
        )

        # 1. At init_loop (gs = gm = 0), p1 and p2 must have jaccard_vs_p0 == 1.0 on BOTH miss AND StemHostCache hit!
        m_init = _model(core=(22, 24), passes=3, mode="stem")
        m_init.set_stem_cache_gb(0.10)
        m_init.set_loop(m_init.new_loop())
        r_val_miss = {}
        _ = S.val_nll_multi(m_init, sup[:2], [1, 2, 3], router_out=r_val_miss)
        assert r_val_miss["p1"]["jaccard_vs_p0"] == pytest.approx(1.0, abs=1e-6)
        assert r_val_miss["p2"]["jaccard_vs_p0"] == pytest.approx(1.0, abs=1e-6)
        r_val_hit = {}
        _ = S.val_nll_multi(m_init, sup[:2], [1, 2, 3], router_out=r_val_hit)
        assert m_init.stem_cache_stats()["hits"] >= 2
        assert r_val_hit == r_val_miss

        # 2. Training parity: StemHostCache ON vs OFF produces bit-identical parameters + identical router stats!
        m_no = _model(core=(22, 24), passes=3, mode="stem")
        m_no.set_loop(m_no.new_loop())
        tr_no = S.LoopSFT(m_no, sup, ret, S.SFTConfig(**cfg_kw), tmp_path / "no", log=lambda _: None)

        m_ca = _model(core=(22, 24), passes=3, mode="stem")
        m_ca.set_stem_cache_gb(0.10)
        m_ca.set_loop(m_ca.new_loop())
        tr_ca = S.LoopSFT(m_ca, sup, ret, S.SFTConfig(**cfg_kw), tmp_path / "ca", log=lambda _: None)

        for _ in range(3):
            rec_no = tr_no.train_step()
            rec_ca = tr_ca.train_step()
            assert "router" in rec_no and "router" in rec_ca
            assert rec_no["router"]["p1"]["jaccard_vs_p0"] == pytest.approx(rec_ca["router"]["p1"]["jaccard_vs_p0"])
            assert rec_no["router"]["p2"]["jaccard_vs_p0"] == pytest.approx(rec_ca["router"]["p2"]["jaccard_vs_p0"])

        assert m_ca.stem_cache_stats()["hits"] > 0
        t_no = LP.loop_to_tensors(m_no.loop)
        t_ca = LP.loop_to_tensors(m_ca.loop)
        for k in t_no:
            assert np.array_equal(t_no[k], t_ca[k]), f"diverged on {k}"

        # 3. Adversarial Trap #4: Pre-upgrade checkpoint missing `router_warn_*` keys in `state.json` resumes cleanly!
        ckpt_dir = tr_ca.save()
        st_path = ckpt_dir / "state.json"
        st_obj = json.loads(st_path.read_text())
        for new_k in ("router_warn_jaccard", "router_warn_load_entropy", "router_warn_weight_entropy"):
            st_obj["cfg"].pop(new_k, None)
        st_path.write_text(json.dumps(st_obj, indent=1) + "\n")

        m_res = _model(core=(22, 24), passes=3, mode="stem")
        m_res.set_loop(m_res.new_loop())
        tr_res = S.LoopSFT(m_res, sup, ret, S.SFTConfig(**cfg_kw), tmp_path / "res", log=lambda _: None)
        tr_res.load(ckpt_dir)
        assert tr_res.step == 3


def test_mlx_metal_gpu_canary_convicts_unaligned_row_float4_cast_and_oob():
    mx = _load_mlx_or_skip()
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    # Buggy Metal kernel: casts `x + row * N` to `device const float4*` without checking `(N & 3) == 0`
    # AND writes `float4` past `y[M * N]` on non-multiple-of-4 widths!
    buggy_msl = r"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tg = threads_per_threadgroup.x;
        if (row >= M) return;
        threadgroup float shared_sum[256];
        float s = 0.0f;
        for (uint c = tid; c < N; c += tg) {
            float v = x[row * N + c];
            s += v * v;
        }
        shared_sum[tid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tg / 2; stride > 0; stride >>= 1) {
            if (tid < stride) shared_sum[tid] += shared_sum[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(shared_sum[0] / float(N) + 1e-6f);
        device const float4* xr4 = reinterpret_cast<device const float4*>(x + row * N);
        device const float4* w4 = reinterpret_cast<device const float4*>(w);
        device float4* yr4 = reinterpret_cast<device float4*>(y + row * N);
        uint n4 = (N + 3u) / 4u;
        for (uint c4 = tid; c4 < n4; c4 += tg) {
            yr4[c4] = xr4[c4] * inv * w4[c4];
        }
    """
    rep_bad = XC.verify_metal_row_kernel_canaries(buggy_msl, _rmsnorm_ref, kernel_name="rmsnorm_bad_vec4")
    assert rep_bad["passed"] is False

    # Honest Metal kernel: aligned `float4` fastpath when `(N & 3u) == 0u`, clean scalar fallback/tail otherwise!
    honest_msl = r"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tg = threads_per_threadgroup.x;
        if (row >= M) return;
        threadgroup float shared_sum[256];
        float s = 0.0f;
        for (uint c = tid; c < N; c += tg) {
            float v = x[row * N + c];
            s += v * v;
        }
        shared_sum[tid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tg / 2; stride > 0; stride >>= 1) {
            if (tid < stride) shared_sum[tid] += shared_sum[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(shared_sum[0] / float(N) + 1e-6f);
        if ((N & 3u) == 0u) {
            device const float4* xr4 = reinterpret_cast<device const float4*>(x + row * N);
            device const float4* w4 = reinterpret_cast<device const float4*>(w);
            device float4* yr4 = reinterpret_cast<device float4*>(y + row * N);
            uint n4 = N >> 2;
            for (uint c4 = tid; c4 < n4; c4 += tg) {
                yr4[c4] = xr4[c4] * inv * w4[c4];
            }
        } else {
            for (uint c = tid; c < N; c += tg) {
                y[row * N + c] = x[row * N + c] * inv * w[c];
            }
        }
    """
    rep_ok = XC.verify_metal_row_kernel_canaries(honest_msl, _rmsnorm_ref, kernel_name="rmsnorm_honest_vec4")
    assert rep_ok["passed"] is True, rep_ok


@pytest.mark.parametrize("mutates", [False, True])
def test_metal_canary_gives_the_kernel_device_buffers_at_every_shape(monkeypatch, mutates):
    """MLX declares kernel inputs of fewer than 8 elements `constant`, so a right kernel that takes `device const float4*`
    did not compile at 1x1. No Metal needed: a stand-in for metal_kernel refuses such inputs and computes the row norm."""
    from contextlib import nullcontext

    mx = _load_mlx_or_skip()
    sizes = []

    def metal_kernel(**_):
        def run(inputs, output_shapes, init_value, **_):
            x, w, dims = (np.array(a) for a in inputs)
            if min(x.size, w.size) < 8:
                raise RuntimeError("cannot convert 'const constant float *' to 'const device float4 *'")
            m, n = (int(d) for d in dims)
            sizes.append(m * n)
            out = np.full(output_shapes[0], init_value, dtype=np.float32)
            pad = (out.size - m * n) // 2
            rows = x.reshape(-1)[: m * n].reshape(m, n)
            out[pad:pad + m * n] = _rmsnorm_ref((rows, w.reshape(-1)[:n])).reshape(-1)
            if mutates:
                inputs[0][..., 0] = 7.0
            return (mx.array(out),)
        return run

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "stream", lambda _: nullcontext())
    monkeypatch.setattr(mx.fast, "metal_kernel", metal_kernel)
    rep = XC.verify_metal_row_kernel_canaries("", _rmsnorm_ref)
    assert min(sizes) == 1
    assert rep["passed"] is not mutates, rep["failures"]
    if mutates:
        assert rep["canaries_passed"] == 0
