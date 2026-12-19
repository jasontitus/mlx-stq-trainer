"""CPU unit tests for LayerStream vNext upgrades in mlx-stq-trainer:
- Control-mode StemHostCache (AnchorHostCache) bit-exact forward, backward, val_nll, and lazy s0/teacher upgrade
- Fixed-share span loss (span_shares) invariance to <think> length
- Deterministic retention slot scheduling (deterministic_ret) eliminating short-trial kl=0 streaks
- Smart per-micro-batch teacher skip (need_teacher_for_rows)
- Split validation diagnostics (val_nll_split: think_nll / stop_nll / code_nll)
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx import loop as LP
from exl3_mlx import loop_sft as S
from test_loop import V, _model

STOP = 7


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield
    block.set_lora_round("trainer")


def _rows_with_long_and_short_think():
    g = np.random.default_rng(19)
    sup = []
    # Row 0: short <think> (3 tokens: 8..10, </think> at 11, code: 12..24)
    ids0 = [int(x) for x in g.integers(10, V, 25)]
    ids0[11] = STOP
    sup.append({
        "entry": 701,
        "input_ids": ids0,
        "loss_start": 8,
        "kind": "sup",
        "mode": "think",
        "think_end": 11,
        "think_tokens": 3,
    })
    # Row 1: long <think> (20 tokens: 8..27, </think> at 28, code: 29..34)
    ids1 = [int(x) for x in g.integers(10, V, 35)]
    ids1[28] = STOP
    sup.append({
        "entry": 702,
        "input_ids": ids1,
        "loss_start": 8,
        "kind": "sup",
        "mode": "think",
        "think_end": 28,
        "think_tokens": 20,
    })
    # Row 2: multi-turn X-Ray repair row with explicit loss_mask and 2 think_spans
    ids2 = [int(x) for x in g.integers(10, V, 32)]
    ids2[10] = STOP
    ids2[23] = STOP
    mask2 = [0] * 6 + [1] * 10 + [0] * 4 + [1] * 12
    sup.append({
        "entry": 703,
        "input_ids": ids2,
        "loss_start": 6,
        "loss_mask": mask2,
        "think_spans": [[6, 10], [20, 23]],
        "kind": "sup",
        "mode": "think",
        "think_end": 23,
        "think_tokens": 7,
    })
    ret = [{
        "entry": 801,
        "input_ids": [int(x) for x in g.integers(10, V, 26)],
        "loss_start": 4,
        "kind": "ret",
        "mode": "direct",
        "think_end": None,
    }]
    return sup, ret


def test_fixed_share_span_loss_is_invariant_to_think_length():
    sup, _ = _rows_with_long_and_short_think()
    cfg = S.SFTConfig(span_shares=(0.45, 0.05, 0.50), stop_ce_mask_below=0)

    for r in sup:
        obj = S.row_objective(r, cfg)
        w = obj["ce_w"]
        assert float(w.sum()) == pytest.approx(1.0, abs=1e-6)
        ls = obj["ls"]
        is_stop = np.zeros(obj["n"], bool)
        is_think = np.zeros(obj["n"], bool)
        for a, e, _ in obj["spans"]:
            is_stop[e - ls] = True
            is_think[a - ls : e - ls] = True
        is_think &= ~is_stop
        is_code = (w > 0) & (~is_think) & (~is_stop)
        assert float(w[is_think].sum()) == pytest.approx(0.45, abs=1e-6)
        assert float(w[is_stop].sum()) == pytest.approx(0.05, abs=1e-6)
        assert float(w[is_code].sum()) == pytest.approx(0.50, abs=1e-6)


def test_deterministic_ret_eliminates_short_trial_kl_droughts(tmp_path):
    sup, ret = _rows_with_long_and_short_think()
    for seed in range(8):
        m = _model(core=(22, 24), passes=2, mode="stem")
        m.set_loop(m.new_loop())
        cfg = S.SFTConfig(
            steps=8,
            rows_per_step=2,
            rows_per_pass=1,
            ret_frac=0.15,
            control=True,
            deterministic_ret=True,
            indep_cursors=True,
            seed=seed,
        )
        tr = S.LoopSFT(m, sup, ret, cfg, tmp_path / f"s{seed}", log=lambda _: None)
        ret_draws = sum(
            1
            for step in range(8)
            for grp, _ in tr.plan(step)
            for r in grp
            if r.get("kind") == "ret"
        )
        # floor(16 * 0.15) == 2 guaranteed on EVERY seed!
        assert ret_draws == 2


def test_need_teacher_for_rows_skips_sup_only_when_safe(tmp_path):
    sup, ret = _rows_with_long_and_short_think()
    m = _model(core=(22, 24), passes=2, mode="stem")
    m.stop_id = STOP
    m.set_loop(m.new_loop())
    cfg = S.SFTConfig(
        steps=4,
        rows_per_step=2,
        rows_per_pass=1,
        control=True,
        lam_kl=0.10,
        kl_on_all=False,
        lam_stop=0.0,
    )
    tr = S.LoopSFT(m, sup, ret, cfg, tmp_path / "nt", log=lambda _: None)
    assert tr.need_teacher() is True
    assert tr.need_teacher_for_rows([sup[0]]) is False
    assert tr.need_teacher_for_rows([ret[0]]) is True


def test_control_stem_anchor_cache_is_bit_exact_and_supports_lazy_teacher_upgrade(tmp_path):
    sup, ret = _rows_with_long_and_short_think()
    base_cfg = dict(
        steps=4,
        rows_per_step=2,
        rows_per_pass=1,
        ret_frac=0.25,
        control=True,
        deterministic_ret=True,
        lam_kl=0.15,
        kl_window=8,
        kl_topk=16,
        kl_on_all=False,
        lam_stop=0.0,
        lora_lr=2e-2,
        span_shares=(0.45, 0.05, 0.50),
        seed=7,
    )

    m_nocache = _model(core=(22, 24), passes=2, mode="stem")
    m_nocache.stop_id = STOP
    m_nocache.set_loop(m_nocache.new_loop())
    tr_nocache = S.LoopSFT(m_nocache, sup, ret, S.SFTConfig(**base_cfg), tmp_path / "nocache", log=lambda _: None)

    m_cached = _model(core=(22, 24), passes=2, mode="stem")
    m_cached.stop_id = STOP
    m_cached.set_stem_cache_gb(0.25)
    m_cached.set_loop(m_cached.new_loop())
    tr_cached = S.LoopSFT(m_cached, sup, ret, S.SFTConfig(**base_cfg), tmp_path / "cached", log=lambda _: None)

    for _ in range(4):
        r0 = tr_nocache.train_step()
        r1 = tr_cached.train_step()
        assert r0["ce"] == pytest.approx(r1["ce"], abs=1e-7)
        assert r0["kl"] == pytest.approx(r1["kl"], abs=1e-7)

    st = m_cached.stem_cache_stats()
    assert st["hits"] > 0 and st["entries"] > 0

    p0 = LP.loop_to_tensors(m_nocache.loop)
    p1 = LP.loop_to_tensors(m_cached.loop)
    for k in p0:
        assert np.array_equal(p0[k], p1[k]), f"control StemHostCache diverged on {k}"

    # Also test lazy upgrade when a cached control anchor-only row is later queried with need_teacher=True!
    shared_row = dict(sup[0], kind="ret")
    _ = m_cached._resolve_stem_batch([shared_row], scale=2.0, need_teacher=True, need_s0=True)
    assert m_cached.stem_cache_stats()["teacher_misses"] >= 1
    _ = m_cached._resolve_stem_batch([shared_row], scale=2.0, need_teacher=True, need_s0=True)
    assert m_cached.stem_cache_stats()["teacher_hits"] >= 1

    # Check val_nll_split parity and structure
    sp0 = S.val_nll_split(m_nocache, sup, [1], control_t1=True)[1]
    sp1 = S.val_nll_split(m_cached, sup, [1], control_t1=True)[1]
    assert sp0 == sp1
    assert all(sp1[k] is not None and np.isfinite(sp1[k]) for k in ("nll", "think_nll", "stop_nll", "code_nll"))
    assert 0.0 < sp1["code_token_frac"] < 1.0
