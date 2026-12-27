"""CPU-stream (`0` Metal GPU) parity tests for `exl3_mlx.cpu_fastpath` (C MoE Router, QMM Prefetch, SME2 LoRA `dW`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

mx = pytest.importorskip("mlx.core", exc_type=ImportError)

from exl3_mlx import block, cpu_fastpath  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import qmm_moe as QM  # noqa: E402
from exl3_mlx.gate import DeepSeekGate  # noqa: E402
from exl3_mlx.hc import HyperConnection  # noqa: E402

try:
    cpu_fastpath._import_layerstream_cpu()
except ImportError:
    pytest.skip("requires Apple Silicon layerstream.cpu_accel package", allow_module_level=True)


@pytest.fixture(autouse=True)
def _force_cpu_stream():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _build_synthetic_layer_weights(layer_id: int = 24, hidden: int = 128, n_exp: int = 8):
    rng = np.random.default_rng(1000 + layer_id)
    cfg = {
        "hidden_size": hidden,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 4,
        "hc_eps": 1e-6,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 2,
        "head_dim": 128,
        "qk_rope_head_dim": 64,
        "o_groups": 2,
        "n_routed_experts": n_exp,
        "num_experts_per_tok": 2,
        "routed_scaling_factor": 1.0,
        "sliding_window": 16,
        "swiglu_limit": 7.0,
        "index_source_layer_ids": [],
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 40.0,
        },
    }

    def _mk_stq(din: int, dout: int):
        m = mx.array((rng.standard_normal((din, dout)) * 0.08).astype(np.float16))
        su = mx.array(np.ones((din,), dtype=np.float32))
        sv = mx.array(np.ones((dout,), dtype=np.float32))
        return block.STQ(m, su, sv)

    class _SynthW:
        pass

    W = _SynthW()
    W.layer = layer_id
    W.config = cfg
    W.index_source = False
    W.limit = 7.0
    W.wq_a = _mk_stq(hidden, 128)
    W.wq_b = _mk_stq(128, 2 * 128)
    W.wkv = _mk_stq(hidden, 128)
    W.wo_a = [_mk_stq(128, 128) for _ in range(2)]
    W.wo_b = _mk_stq(256, hidden)
    W.w1 = _mk_stq(hidden, 128)
    W.w3 = _mk_stq(hidden, 128)
    W.w2 = _mk_stq(128, hidden)
    W.q_norm = mx.ones((128,), dtype=mx.float32)
    W.kv_norm = mx.ones((128,), dtype=mx.float32)
    W.attn_norm = mx.ones((hidden,), dtype=mx.float32)
    W.ffn_norm = mx.ones((hidden,), dtype=mx.float32)
    W.sink = mx.zeros((2,), dtype=mx.float32)
    W.gate = DeepSeekGate(
        mx.array((rng.standard_normal((n_exp, hidden)) * 0.1).astype(np.float32)).astype(mx.bfloat16),
        mx.zeros((n_exp,), dtype=mx.float32),
        top_k=2,
        route_scale=1.0,
    )
    W.hc_attn = HyperConnection(
        mx.zeros((24, 4 * hidden), dtype=mx.float32),
        mx.ones((3,), dtype=mx.float32) * 0.01,
        mx.zeros((24,), dtype=mx.float32),
        hc_mult=4,
        sinkhorn_iters=4,
        eps=1e-6,
    )
    W.hc_ffn = W.hc_attn
    experts = [(_mk_stq(hidden, 128), _mk_stq(hidden, 128), _mk_stq(128, hidden)) for _ in range(n_exp)]
    W.expert = lambda e: experts[int(e)]
    return W, cfg


@pytest.mark.parametrize("lora_round", ["trainer", "sushi"])
def test_sme2_cpu_lora_dw_and_fast_routing_full_layer_parity(monkeypatch, tmp_path: Path, lora_round: str):
    """Verify `EXL3_CPU_LORA_DW=1` + `EXL3_FAST_ROUTING=1` + `EXL3_QMM_PREFETCH=1` match baseline bit-exact on `dx`
    and `< 1e-5` relative error across all LoRA sites (`wq_a, wq_b, wkv, wo_a[0..G-1], wo_b, w1, w3, w2`)."""
    W, cfg = _build_synthetic_layer_weights(hidden=128, n_exp=6)
    bank_ram = QM.QMMExpertBank.from_stq_layer(W, mode_name="h128_affine4", pin_gpu=False, token_chunk=7)
    W.qmm_bank = QM.DiskStreamedQMMBank.from_bank(bank_ram, tmp_path / "layer_24_h128_affine4.safetensors")

    lora = LP.init_lora_any({24: W}, [24], block.SITES, rank=8, seed=42)[24]
    rng = np.random.default_rng(77)
    # Non-zero B weights so `dx` exercises `dy_b = dz @ B.T` and `dx = dy_b @ A.T` on every site!
    lora_nz = {}
    for k, (a, b) in lora.items():
        b_nz = mx.array((rng.standard_normal(b.shape) * 0.05).astype(np.float32))
        lora_nz[k] = (a, b_nz)

    hs = [
        mx.array((rng.standard_normal((19, 4, 128)) * 0.4).astype(np.float32)).astype(mx.bfloat16),
        mx.array((rng.standard_normal((11, 4, 128)) * 0.4).astype(np.float32)).astype(mx.bfloat16),
    ]
    pres = [
        mx.array((rng.standard_normal((19, 4)) * 0.3).astype(np.float32)),
        mx.array((rng.standard_normal((11, 4)) * 0.3).astype(np.float32)),
    ]
    d_out = [
        mx.array((rng.standard_normal((19, 4, 128)) * 0.2).astype(np.float32)).astype(mx.bfloat16),
        mx.array((rng.standard_normal((11, 4, 128)) * 0.2).astype(np.float32)).astype(mx.bfloat16),
    ]
    d_pre = [
        mx.array((rng.standard_normal((19, 4)) * 0.2).astype(np.float32)),
        mx.array((rng.standard_normal((11, 4)) * 0.2).astype(np.float32)),
    ]

    def _mk_state():
        return {
            "shared_kv": [mx.zeros((19, 128), dtype=mx.bfloat16), mx.zeros((11, 128), dtype=mx.bfloat16)],
            "index_keys": [mx.zeros((19, 128), dtype=mx.bfloat16), mx.zeros((11, 128), dtype=mx.bfloat16)],
            "candidates": [mx.zeros((19, 4), dtype=mx.int32), mx.zeros((11, 4), dtype=mx.int32)],
            "selected": [mx.full((19, 2), -1, dtype=mx.int32), mx.full((11, 2), -1, dtype=mx.int32)],
        }

    prev_round = block.LORA_ROUND[0]
    block.set_lora_round(lora_round)
    try:
        # 1. Baseline (all fastpaths OFF, token_chunk=8 -> multi-chunk accumulation!)
        monkeypatch.setenv("EXL3_CPU_LORA_DW", "0")
        monkeypatch.setenv("EXL3_FAST_ROUTING", "0")
        monkeypatch.setenv("EXL3_QMM_PREFETCH", "0")
        st0 = _mk_state()
        lay0 = block.Layer(W, scale=2.0, query_chunk=8, token_chunk=8, keep_ffn_side=False)
        y0, p0, store0 = lay0.forward(hs, pres, lora_nz, st0)
        flips_before = block.STATS["route_flips_recompute"]
        dh0, dp0, rg0 = lay0.backward(hs, pres, lora_nz, st0, store0, d_out, d_pre, per_row=True)
        assert block.STATS["route_flips_recompute"] == flips_before

        # 2. All CPU fastpaths ON (`EXL3_CPU_LORA_DW=1`, `EXL3_FAST_ROUTING=1`, `EXL3_QMM_PREFETCH=1`)
        monkeypatch.setenv("EXL3_CPU_LORA_DW", "1")
        monkeypatch.setenv("EXL3_FAST_ROUTING", "1")
        monkeypatch.setenv("EXL3_QMM_PREFETCH", "1")
        st1 = _mk_state()
        lay1 = block.Layer(W, scale=2.0, query_chunk=8, token_chunk=8, keep_ffn_side=False)
        y1, p1, store1 = lay1.forward(hs, pres, lora_nz, st1)
        flips_before1 = block.STATS["route_flips_recompute"]
        dh1, dp1, rg1 = lay1.backward(hs, pres, lora_nz, st1, store1, d_out, d_pre, per_row=True)
        assert block.STATS["route_flips_recompute"] == flips_before1

        for r in range(2):
            # Forward and activation backward `dx` must be 0-bit-diff identical!
            assert np.array_equal(np.asarray(y0[r].view(mx.uint16)), np.asarray(y1[r].view(mx.uint16)))
            assert np.array_equal(np.asarray(p0[r].view(mx.uint16)), np.asarray(p1[r].view(mx.uint16)))
            assert np.array_equal(np.asarray(dh0[r].view(mx.uint16)), np.asarray(dh1[r].view(mx.uint16)))
            assert np.array_equal(np.asarray(dp0[r].view(mx.uint32)), np.asarray(dp1[r].view(mx.uint32)))

            for sk in block.SITES:
                da0, db0 = np.asarray(rg0[r][sk][0]), np.asarray(rg0[r][sk][1])
                da1, db1 = np.asarray(rg1[r][sk][0]), np.asarray(rg1[r][sk][1])
                rel_a = float(np.max(np.abs(da0 - da1))) / max(1e-6, float(np.max(np.abs(da0))))
                rel_b = float(np.max(np.abs(db0 - db1))) / max(1e-6, float(np.max(np.abs(db0))))
                assert rel_a < 1e-5, f"Row {r} site {sk} dA rel err {rel_a}"
                assert rel_b < 1e-5, f"Row {r} site {sk} dB rel err {rel_b}"
    finally:
        block.set_lora_round(prev_round)


def test_multivisit_loop_model_rows_grads_fn_deferred_sme2_fold_parity(monkeypatch):
    """Verify multi-pass (`T=3`) `LoopModel.rows_grads_fn` folds deferred SME2 `core_lora` (`wo_a` stacked + regular sites)
    across visits `p=2` and `p=1` identically to baseline (`0` bit diff on entry grads, `< 1e-5` on LoRA grads)."""
    w21, cfg = _build_synthetic_layer_weights(layer_id=21, hidden=128, n_exp=6)
    w24, _ = _build_synthetic_layer_weights(layer_id=24, hidden=128, n_exp=6)
    w36, _ = _build_synthetic_layer_weights(layer_id=36, hidden=128, n_exp=6)
    cfg = {**cfg, "vocab_size": 65}
    weights = {21: w21, 24: w24, 36: w36}

    rng = np.random.default_rng(303)
    head = mx.array((rng.standard_normal((65, 128)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    norm = mx.ones((128,), dtype=mx.float32).astype(mx.bfloat16)
    cache_rows: dict[str, tuple[mx.array, mx.array, dict]] = {}

    def load_row(entry, n, comp=None):
        key = str(entry)
        if key not in cache_rows:
            rl = np.random.default_rng(abs(hash(key)) % (2**31))
            h = mx.array((rl.standard_normal((n, 4, 128)) * 0.35).astype(np.float32)).astype(mx.bfloat16)
            pre = mx.array((rl.standard_normal((n, 4)) * 0.35).astype(np.float32))
            st = {
                "shared_kv": mx.zeros((n, 128), dtype=mx.bfloat16),
                "index_keys": mx.zeros((n, 128), dtype=mx.bfloat16),
                "candidates": mx.zeros((n, 4), dtype=mx.int32),
                "selected": mx.full((n, 2), -1, dtype=mx.int32),
            }
            cache_rows[key] = (h, pre, st)
        h0, p0, st0 = cache_rows[key]
        return h0, p0, {k: [v] for k, v in st0.items()}

    spec = LP.LoopSpec(core_start=24, core_end=25, passes=3, lora_mode="stem", entry_rank=8, lora_rank=4)

    def _run_once(cpu_on: bool):
        monkeypatch.setenv("EXL3_CPU_LORA_DW", "1" if cpu_on else "0")
        monkeypatch.setenv("EXL3_FAST_ROUTING", "1" if cpu_on else "0")
        m = LP.LoopModel.from_parts(
            spec, cfg=cfg, layers=(21, 24, 36), weights=weights, head=head, norm=norm, load_row=load_row, boundary=20
        )
        m.set_loop(LP.init_loop(spec, None, 128, weights=weights, coda=m.coda))
        # Open gates slightly so both pass 1 and pass 2 propagate non-zero cotangents through core_lora & entry!
        lp_t = LP.loop_to_tensors(m.loop)
        for k in list(lp_t):
            if k.endswith(".gs") or k.endswith(".gm"):
                lp_t[k] = np.full_like(lp_t[k], 0.25)
            elif k.endswith(".lora_b"):
                lp_t[k] = (np.random.default_rng(19).standard_normal(lp_t[k].shape) * 0.03).astype(np.float32)
        m.set_loop(LP.tensors_to_loop(lp_t, spec))
        rows = [{"entry": "r0", "input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9], "loss_start": 2}]
        none = {L: {} for L in m.layers}

        def head_fn(i, h, pre, t_pair):
            dh, dpre, info = LP.head_ce_kl(m, h, pre, rows[i]["input_ids"], 2, ce_w=np.full(7, 1.0 / 7.0, np.float32))
            return dh, dpre, dict(info)

        res = m.rows_grads_fn(rows, none, 2.0, head_fn, teacher=False)
        return res[0][1]["loop_grads"]

    g_base = _run_once(False)
    g_cpu = _run_once(True)
    for k in g_base:
        b_arr, c_arr = g_base[k], g_cpu[k]
        if k.startswith("loop.entry."):
            assert np.array_equal(b_arr.view(np.uint32), c_arr.view(np.uint32)), f"Entry grad {k} differed!"
        else:
            rel = float(np.max(np.abs(b_arr - c_arr))) / max(1e-6, float(np.max(np.abs(b_arr))))
            assert rel < 1e-5, f"LoRA grad {k} drifted by rel={rel}"


def test_nested_session_per_row_false_and_legacy_tuple_safety(monkeypatch):
    """Fixes CRITICAL-1 & LOW-4: Nested `cpu_lora_dw_session`, `per_row=False`, and legacy 4-tuple LoRA must join safely."""
    from exl3_mlx import cpu_fastpath

    W, _ = _build_synthetic_layer_weights(hidden=128, n_exp=6)
    lora_dict = LP.init_lora_any({24: W}, [24], ("wq_a", "wo_b"), rank=4, seed=11)[24]
    rng = np.random.default_rng(12)
    aq, _ = lora_dict["wq_a"]
    ao, _ = lora_dict["wo_b"]
    bq = mx.array((rng.standard_normal((4, 128)) * 0.04).astype(np.float32))
    bo = mx.array((rng.standard_normal((4, 128)) * 0.04).astype(np.float32))
    legacy_lora = (aq, bq, ao, bo)
    dict_lora = {"wq_a": (aq, bq), "wo_b": (ao, bo)}

    hs = [mx.array((rng.standard_normal((15, 4, 128)) * 0.3).astype(np.float32)).astype(mx.bfloat16)]
    pres = [mx.array((rng.standard_normal((15, 4)) * 0.3).astype(np.float32))]
    d_out = [mx.array((rng.standard_normal((15, 4, 128)) * 0.2).astype(np.float32)).astype(mx.bfloat16)]
    d_pre = [mx.array((rng.standard_normal((15, 4)) * 0.2).astype(np.float32))]

    def _st():
        return {
            "shared_kv": [mx.zeros((15, 128), dtype=mx.bfloat16)],
            "index_keys": [mx.zeros((15, 128), dtype=mx.bfloat16)],
            "candidates": [mx.zeros((15, 4), dtype=mx.int32)],
            "selected": [mx.full((15, 2), -1, dtype=mx.int32)],
        }

    monkeypatch.setenv("EXL3_CPU_LORA_DW", "0")
    lay_ref = block.Layer(W, scale=1.5, query_chunk=8, token_chunk=6, keep_ffn_side=False)
    st_r = _st()
    _, _, store_r = lay_ref.forward(hs, pres, dict_lora, st_r)
    _, _, g_dict_ref = lay_ref.backward(hs, pres, dict_lora, st_r, store_r, d_out, d_pre, per_row=False)
    _, _, g_leg_ref = lay_ref.backward(hs, pres, legacy_lora, st_r, store_r, d_out, d_pre, per_row=False)

    monkeypatch.setenv("EXL3_CPU_LORA_DW", "1")
    # Nest inside an outer session to prove `per_row=False` and `legacy=True` still materialize genuine `mx.array`s!
    with cpu_fastpath.cpu_lora_dw_session() as outer:
        assert outer is not None
        lay_cpu = block.Layer(W, scale=1.5, query_chunk=8, token_chunk=6, keep_ffn_side=False)
        st_c = _st()
        _, _, store_c = lay_cpu.forward(hs, pres, dict_lora, st_c)
        _, _, g_dict_cpu = lay_cpu.backward(hs, pres, dict_lora, st_c, store_c, d_out, d_pre, per_row=False)
        _, _, g_leg_cpu = lay_cpu.backward(hs, pres, legacy_lora, st_c, store_c, d_out, d_pre, per_row=False)

        for sk in ("wq_a", "wo_b"):
            assert isinstance(g_dict_cpu[sk][0], mx.array) and isinstance(g_dict_cpu[sk][1], mx.array)
            for idx_ab in (0, 1):
                r0 = np.asarray(g_dict_ref[sk][idx_ab])
                r1 = np.asarray(g_dict_cpu[sk][idx_ab])
                assert float(np.max(np.abs(r0 - r1))) / max(1e-6, float(np.max(np.abs(r0)))) < 1e-5

        assert isinstance(g_leg_cpu, list) and len(g_leg_cpu) == 4
        for t_ref, t_cpu in zip(g_leg_ref, g_leg_cpu):
            assert isinstance(t_cpu, mx.array)
            r0, r1 = np.asarray(t_ref), np.asarray(t_cpu)
            assert float(np.max(np.abs(r0 - r1))) / max(1e-6, float(np.max(np.abs(r0)))) < 1e-5


