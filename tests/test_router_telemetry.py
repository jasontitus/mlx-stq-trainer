"""Unit and integration tests for per-pass MoE top-k expert Jaccard overlap, router entropy,
and hidden-state angular cosine telemetry across passes p=0, 1, 2 (T=1, 2, 3)."""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest
from test_v4_open_channel import _rows, _stem_model

from exl3_mlx import loop as LP
from exl3_mlx import loop_sft as S


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _open_loop(loop, seed=23, scale=0.35):
    rng = np.random.default_rng(seed)
    for e in loop["entry"].values():
        e["gs"] = mx.array((scale * np.abs(rng.standard_normal(e["gs"].shape))).astype(np.float32))
        e["gm"] = mx.array((scale * rng.standard_normal(e["gm"].shape)).astype(np.float32))
        e["b"] = mx.array((scale * rng.standard_normal(e["b"].shape)).astype(np.float32))
    for part in ("core_lora", "coda_lora"):
        for L, d in loop[part].items():
            loop[part][L] = {
                s: (a, mx.array((scale * rng.standard_normal(b.shape)).astype(np.float32)))
                for s, (a, b) in d.items()
            }
    return loop


def test_top_k_jaccard_exact_values():
    a = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [10, 20, 30, 40, 50, 60],
        ],
        dtype=np.uint16,
    )
    b = np.array(
        [
            [5, 4, 3, 2, 1, 0],        # 6/6 -> 6/6 = 1.0
            [0, 1, 2, 3, 4, 99],       # 5/6 -> 5/7
            [0, 1, 2, 97, 98, 99],     # 3/6 -> 3/9 = 1/3
            [11, 21, 31, 41, 51, 61],  # 0/6 -> 0.0
        ],
        dtype=np.uint16,
    )
    got = LP.top_k_jaccard(a, b)
    expected = np.array([1.0, 5.0 / 7.0, 3.0 / 9.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


def test_zero_gate_zero_lora_identity_telemetry():
    """At fresh stem init (gs=gm=0, LoRA B=0), Pass 1 and Pass 2 see identical states to Pass 0:
    Jaccard must be 1.0, entropy deltas 0.0, and angular cosines ~1.0."""
    rows = _rows(n=2, s=(18, 22))
    m = _stem_model(core=(22, 23), passes=3)
    m.set_loop(m.new_loop())
    rt = m.probe_router_telemetry(rows, scale=2.0, max_passes=3)
    assert rt is not None
    assert set(rt.keys()) == {"p0", "p1", "p2"}
    for pk in ("p1", "p2"):
        assert rt[pk]["jaccard_p0"] == pytest.approx(1.0, abs=1e-5)
        assert rt[pk]["jaccard_p0_first"] == pytest.approx(1.0, abs=1e-5)
        assert rt[pk]["jaccard_p0_last"] == pytest.approx(1.0, abs=1e-5)
        assert rt[pk]["top1_agree_p0"] == pytest.approx(1.0, abs=1e-5)
        assert rt[pk]["ent_full_delta_p0"] == pytest.approx(0.0, abs=1e-5)
        assert rt[pk]["ent_top6_delta_p0"] == pytest.approx(0.0, abs=1e-5)
        assert rt[pk]["cos_anchor_xp"] == pytest.approx(1.0, abs=2e-3)
        assert rt[pk]["cos_s0_sp"] == pytest.approx(1.0, abs=2e-3)
    assert rt["p2"]["jaccard_prev"] == pytest.approx(1.0, abs=1e-5)
    assert rt["p2"]["cos_sprev_sp"] == pytest.approx(1.0, abs=2e-3)


def test_angular_rotation_router_drift_and_stem_cache_bitwise_parity(tmp_path):
    """When gates & LoRAs are open (even with delta_rms_match=True locking radial norm), angular drift
    is reflected in cos_anchor_xp < 1 and jaccard_p0 <= 1, and StemHostCache ON vs OFF must match bit-for-bit."""
    rows = _rows(n=4, s=(24, 20, 18, 22))
    rows[3]["kind"] = "ret"
    sup, ret = rows[:3], rows[3:]

    def run_sft(cache_gb):
        m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=8.0, delta_rms_match=True)
        m.set_stem_cache_gb(cache_gb)
        m.set_loop(_open_loop(m.new_loop(), seed=31, scale=0.45))
        cfg = S.SFTConfig(
            steps=4,
            rows_per_step=2,
            rows_per_pass=2,
            max_train_passes=3,
            t2_prob=0.35,
            ret_frac=0.25,
            lr=1e-4,
            lora_lr=3e-5,
            lam_kl=0.2,
            kl_window=12,
            kl_topk=16,
            indep_cursors=True,
            seed=7,
        )
        tr = S.LoopSFT(m, sup, ret, cfg, tmp_path / f"rt_{cache_gb}")
        recs = [tr.train_step() for _ in range(cfg.steps)]
        _ = S.val_nll_multi(m, sup, [1, 2, 3], cfg.scale, include_control_t1=True, include_anchor_t2=True)
        val_rt = m._last_val_router_telemetry
        return recs, val_rt, m.cfg

    recs_off, val_off, mcfg = run_sft(0.0)
    recs_on, val_on, _ = run_sft(1.0)

    max_ef = math.log(int(mcfg["n_routed_experts"])) + 1e-3
    max_et = math.log(int(mcfg.get("num_experts_per_tok", 6))) + 1e-3

    assert val_off == val_on
    assert val_on is not None and "p1" in val_on and "p2" in val_on
    assert 0.0 <= val_on["p0"]["ent_full"] <= max_ef
    assert 0.0 <= val_on["p0"]["ent_top6"] <= max_et
    assert val_on["p1"]["cos_anchor_xp"] < 0.999
    assert 0.0 <= val_on["p1"]["jaccard_p0"] <= 1.0
    assert 0.0 <= val_on["p2"]["jaccard_prev"] <= 1.0

    saw_t3 = False
    for r0, r1 in zip(recs_off, recs_on):
        assert r0["router_telemetry"] == r1["router_telemetry"]
        rt = r1["router_telemetry"]
        assert "p0" in rt and "p1" in rt
        if 3 in r1["depths"]:
            saw_t3 = True
            assert "p2" in rt and "jaccard_prev" in rt["p2"]
    assert saw_t3
