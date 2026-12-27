"""Bit-exact parity, call-count reduction, mixed hit/miss, lazy teacher upgrade, LRU eviction,
and multi-step LoopSFT tests for LoopModel's host-RAM frozen-stem cache (EXL3_STEM_CACHE_GB)."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx import loop as LP
from exl3_mlx import loop_sft as S
from test_v4_open_channel import _rows, _stem_model


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _open_loop(loop, seed=7):
    rng = np.random.default_rng(seed)
    for e in loop["entry"].values():
        e["gs"] = mx.array((0.15 * np.abs(rng.standard_normal(e["gs"].shape))).astype(np.float32))
        e["gm"] = mx.array((0.12 * rng.standard_normal(e["gm"].shape)).astype(np.float32))
        e["b"] = mx.array((0.05 * rng.standard_normal(e["b"].shape)).astype(np.float32))
    for part in ("core_lora", "coda_lora"):
        for L, d in loop[part].items():
            loop[part][L] = {
                s: (a, mx.array((0.04 * rng.standard_normal(b.shape)).astype(np.float32)))
                for s, (a, b) in d.items()
            }
    return loop


@pytest.mark.parametrize("delta_rms_match", [False, True])
def test_stem_cache_multistep_loop_sft_bitwise_parity(tmp_path, delta_rms_match):
    """Multi-epoch LoopSFT (with T=2/3, prog_margin, partial_anchor_dropout, cot_elision, KL, val)
    must produce bitwise-identical step metrics, val NLLs, and final parameters with cache ON vs OFF."""
    rows = _rows(n=4, s=(24, 20, 18, 22))
    rows[3]["kind"] = "ret"
    sup, ret = rows[:3], rows[3:]

    def run_sft(cache_gb):
        m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=8.0,
                        delta_rms_match=delta_rms_match)
        m.set_stem_cache_gb(cache_gb)
        m.set_loop(_open_loop(m.new_loop(), seed=13))
        load_calls = [0]
        orig_load = m.load_row

        def counted_load(entry, n, comp=None):
            load_calls[0] += 1
            return orig_load(entry, n, comp)

        m.load_row = counted_load
        cfg = S.SFTConfig(
            steps=6, rows_per_step=2, rows_per_pass=2, max_train_passes=3, t2_prob=0.5,
            ret_frac=0.25, lr=1e-4, gate_lr_mult=8.0, gm_lr_mult=4.0, lora_lr=3e-5,
            warmup_frac=0.2, lam_kl=0.2, kl_window=16, kl_stride=4, kl_topk=16,
            tie_stream_gates=True, anchor_dropout=0.4, partial_anchor_dropout=True,
            cot_elision_prob=0.4, prog_margin_w=0.25, prog_margin_d1=0.03, prog_margin_prev=0.015,
            indep_cursors=True, seed=0,
        )
        tr = S.LoopSFT(m, sup, ret, cfg, tmp_path / f"run_{cache_gb}_{delta_rms_match}")
        recs = [tr.train_step() for _ in range(cfg.steps)]
        val_nll1 = S.val_nll(m, sup, [1, 2, 3], cfg.scale)
        # Second val call must be 100% cache hit
        val_nll2 = S.val_nll(m, sup, [1, 2, 3], cfg.scale)
        return recs, LP.loop_to_tensors(m.loop), val_nll1, val_nll2, load_calls[0], m.stem_cache_stats()

    recs0, p0, v0, _, loads0, st0 = run_sft(0.0)
    recs1, p1, v1, v1b, loads1, st1 = run_sft(1.0)

    assert st0["entries"] == 0 and st0["hits"] == 0
    assert st1["entries"] == 4
    assert st1["hits"] > 0 and st1["teacher_hits"] > 0
    # Uncached loads every row on every step + 2 multi-depth vals; cached loads each of the 4 unique rows ONCE!
    assert loads1 == 4
    assert loads0 > loads1 * 3

    for r0, r1 in zip(recs0, recs1):
        for k in ("ce", "prog", "kl", "grad_norm", "grad_norm_lora", "grad_norm_entry"):
            assert r0[k] == r1[k], f"step {r0['step']} {k}: {r0[k]} != {r1[k]}"
    for k in p0:
        assert np.array_equal(p0[k], p1[k]), f"param mismatch on {k}: max={np.max(np.abs(p0[k]-p1[k]))}"
    for d in (1, 2, 3):
        assert v0[d] == v1[d] == v1b[d], f"val depth {d}: {v0[d]} vs {v1[d]} vs {v1b[d]}"


def test_stem_cache_final_states_loopcd_and_lazy_teacher_upgrade():
    """Verify final_states (T=1, T=2, T=3, LoopCD first/prev) and lazy teacher upgrade (populate
    without teacher first via final_states(T=2), then upgrade via rows_grads_fn(teacher=True))."""
    rows = _rows(n=3, s=(22, 18, 20))
    m_ref = _stem_model(core=(22, 23), passes=3)
    m_c = _stem_model(core=(22, 23), passes=3)
    loop = _open_loop(m_ref.new_loop(), seed=19)
    m_ref.set_loop(loop)
    m_c.set_loop(loop)
    m_c.set_stem_cache_gb(1.0)
    none = {L: {} for L in m_ref.layers}

    loads = [0]
    orig = m_c.load_row

    def counted(e, n, comp=None):
        loads[0] += 1
        return orig(e, n, comp)

    m_c.load_row = counted

    # 1. Populate rows[0], rows[1] WITHOUT teacher via T=2 final_states
    for depth, omega, ref in [(2, 0.0, "prev"), (2, 0.25, "prev"), (3, 0.3, "prev"), (3, 0.2, "first")]:
        m_ref.passes = m_c.passes = depth
        m_ref.loop_cd_omega = m_c.loop_cd_omega = omega
        m_ref.loop_cd_ref = m_c.loop_cd_ref = ref
        sub = rows[:2] if (depth == 2 and omega == 0.0) else rows
        h0, p0 = m_ref.final_states(sub, none, 2.0)
        h1, p1 = m_c.final_states(sub, none, 2.0)
        for a, b, c, d in zip(h0, h1, p0, p1):
            assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()

    # All 3 unique rows loaded exactly ONCE so far (rows[0..1] first, then only rows[2] on mixed batch!)
    assert loads[0] == 3

    # 2. Now request T=1 (lazy teacher upgrade!) — zero new load_row calls!
    m_ref.passes = m_c.passes = 1
    m_ref.loop_cd_omega = m_c.loop_cd_omega = 0.0
    th0, tp0 = m_ref.final_states(rows, none, 2.0)
    th1, tp1 = m_c.final_states(rows, none, 2.0)
    for a, b, c, d in zip(th0, th1, tp0, tp1):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert loads[0] == 3
    assert m_c.stem_cache_stats()["teacher_misses"] == 3

    # 3. Second T=1 call hits teacher cache directly (zero extra layer calls!)
    th2, tp2 = m_c.final_states(rows, none, 2.0)
    for a, b, c, d in zip(th0, th2, tp0, tp2):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert m_c.stem_cache_stats()["teacher_hits"] == 3


def test_stem_cache_duplicates_eviction_oversized_and_bypass():
    """Verify duplicate rows in one batch, tight-budget LRU eviction, oversized row fallback,
    and automatic bypass in control mode."""
    rows = _rows(n=3, s=(20, 20, 20))
    m_ref = _stem_model(core=(22, 23), passes=2)
    m_c = _stem_model(core=(22, 23), passes=2)
    loop = _open_loop(m_ref.new_loop(), seed=23)
    m_ref.set_loop(loop)
    m_c.set_loop(loop)
    none = {L: {} for L in m_ref.layers}

    # Duplicate row in one batch
    m_c.set_stem_cache_gb(1.0)
    dup_batch = [rows[0], rows[0], rows[1]]
    h0, p0 = m_ref.final_states(dup_batch, none, 2.0)
    h1, p1 = m_c.final_states(dup_batch, none, 2.0)
    for a, b, c, d in zip(h0, h1, p0, p1):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert m_c.stem_cache_stats()["entries"] == 2

    # Tight budget: fit only ~1 entry (evicts oldest cleanly without losing exactness)
    one_row_bytes = m_c._stem_cache._bytes // 2
    m_c.clear_stem_cache()
    m_c._stem_cache.budget_bytes = int(one_row_bytes * 1.5)
    h0, p0 = m_ref.final_states(rows, none, 2.0)
    h1, p1 = m_c.final_states(rows, none, 2.0)
    for a, b, c, d in zip(h0, h1, p0, p1):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert m_c.stem_cache_stats()["entries"] == 1
    assert m_c.stem_cache_stats()["evictions"] >= 2

    # Oversized budget (smaller than 1 row): zero crashes, exact output, 0 cached entries
    m_c.clear_stem_cache()
    m_c._stem_cache.budget_bytes = 64
    h1, p1 = m_c.final_states(rows[:1], none, 2.0)
    assert mx.array_equal(h0[0], h1[0]).item() and mx.array_equal(p0[0], p1[0]).item()
    assert m_c.stem_cache_stats()["entries"] == 0

    # Control mode caches anchor-only entries (s0_h elided), hits on repeat control forwards,
    # and lazily upgrades s0_h on subsequent non-control forwards while remaining bit-exact.
    m_c.set_stem_cache_gb(1.0)
    m_ref.control = m_c.control = True
    m_ref.passes = m_c.passes = 1
    hc0, pc0 = m_ref.final_states(rows[:2], none, 2.0)
    hc1, pc1 = m_c.final_states(rows[:2], none, 2.0)
    for a, b, c, d in zip(hc0, hc1, pc0, pc1):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert m_c.stem_cache_stats()["entries"] == 2
    assert all(e["s0_h"] is None for e in m_c._stem_cache._od.values())
    hc2, pc2 = m_c.final_states(rows[:2], none, 2.0)
    for a, b, c, d in zip(hc0, hc2, pc0, pc2):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert m_c.stem_cache_stats()["hits"] >= 2
    m_ref.control = m_c.control = False
    m_ref.passes = m_c.passes = 2
    hu0, pu0 = m_ref.final_states(rows[:2], none, 2.0)
    hu1, pu1 = m_c.final_states(rows[:2], none, 2.0)
    for a, b, c, d in zip(hu0, hu1, pu0, pu1):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert all(e["s0_h"] is not None for e in m_c._stem_cache._od.values())

    # Non-stem (lora_mode="tied") bypasses stem cache completely
    m_c.clear_stem_cache()
    m_c.spec = LP.LoopSpec(m_c.spec.core_start, m_c.spec.core_end, passes=2, lora_mode="tied")
    m_ref.spec = LP.LoopSpec(m_ref.spec.core_start, m_ref.spec.core_end, passes=2, lora_mode="tied")
    ht0, pt0 = m_ref.final_states(rows[:2], none, 2.0)
    ht1, pt1 = m_c.final_states(rows[:2], none, 2.0)
    for a, b, c, d in zip(ht0, ht1, pt0, pt1):
        assert mx.array_equal(a, b).item() and mx.array_equal(c, d).item()
    assert m_c.stem_cache_stats()["entries"] == 0


def test_stem_cache_skips_frozen_layers_on_hit(monkeypatch):
    """On a full cache hit during training (rows_grads_fn teacher=True), Layer.forward must NOT be
    called for prelude, pass-0 core, or frozen teacher coda."""
    rows = _rows(n=2, s=(20, 18))
    m = _stem_model(core=(22, 23), passes=2)
    m.set_loop(_open_loop(m.new_loop(), seed=31))
    m.set_stem_cache_gb(1.0)
    none = {L: {} for L in m.layers}

    fwd_calls = [0]
    orig_fwd = block.Layer.forward

    def counted_fwd(self, hs, pres, lora, state):
        fwd_calls[0] += 1
        return orig_fwd(self, hs, pres, lora, state)

    monkeypatch.setattr(block.Layer, "forward", counted_fwd)

    def head_fn(i, h, pre, teacher):
        assert teacher is not None
        return mx.ones_like(h), mx.ones_like(pre), {}

    # Call 1 (cold miss): prelude(21)=1 + pass0_core(22)=1 + teacher_coda(23,24)=2 + pass1_core(22)=1 + coda(23,24)=2 => 7
    m.rows_grads_fn(rows, none, 2.0, head_fn, teacher=True)
    cold_calls = fwd_calls[0]
    assert cold_calls == 7

    # Call 2 (warm hit): ONLY pass1_core(22)=1 + coda(23,24)=2 => 3!
    fwd_calls[0] = 0
    m.rows_grads_fn(rows, none, 2.0, head_fn, teacher=True)
    warm_calls = fwd_calls[0]
    assert warm_calls == 3
    assert m.stem_cache_stats()["hits"] == 2
    assert m.stem_cache_stats()["teacher_hits"] == 2


def test_stem_cache_wired_to_final_states_multi_and_val_nll_multi():
    """Shared-chain final_states_multi / val_nll_multi must reuse _stem_cache bit-identically with zero extra loads."""
    rows = _rows(n=3, s=(20, 18, 22))
    m_ref = _stem_model(core=(22, 23), passes=3)
    m_c = _stem_model(core=(22, 23), passes=3)
    loop = _open_loop(m_ref.new_loop(), seed=41)
    m_ref.set_loop(loop)
    m_c.set_loop(loop)
    m_c.set_stem_cache_gb(1.0)

    loads = [0]
    orig = m_c.load_row

    def counted(e, n, comp=None):
        loads[0] += 1
        return orig(e, n, comp)

    m_c.load_row = counted

    ref = S.val_nll_multi(m_ref, rows, [1, 2, 3], 2.0, include_control_t1=True, include_anchor_t2=True)
    fast1 = S.val_nll_multi(m_c, rows, [1, 2, 3], 2.0, include_control_t1=True, include_anchor_t2=True)
    assert loads[0] == 3
    fast2 = S.val_nll_multi(m_c, rows, [1, 2, 3], 2.0, include_control_t1=True, include_anchor_t2=True)
    assert loads[0] == 3
    assert m_c.stem_cache_stats()["hits"] >= 3 and m_c.stem_cache_stats()["teacher_hits"] >= 3
    for k in (1, 2, 3, "control_t1", "anchor_t2"):
        assert fast1[k] == ref[k] and fast2[k] == ref[k]
