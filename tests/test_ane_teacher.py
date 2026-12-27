"""CPU-only (`0` Metal GPU) end-to-end tests for `exl3_mlx.ane_teacher` + `LoopSFT` hot-rollout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

mx = pytest.importorskip("mlx.core", exc_type=ImportError)

from exl3_mlx import ane_teacher, block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as LS  # noqa: E402

try:
    ane_teacher._import_layerstream_ane()
except ImportError:
    pytest.skip("requires Apple Silicon layerstream.ane package", allow_module_level=True)


@pytest.fixture(autouse=True)
def _force_cpu_stream():
    """Force CPU stream during tests so running this suite uses 0 Metal GPU compute, then restore device."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_tiny_synthetic_loop_model(hidden: int = 32, vocab: int = 97):
    rng = np.random.default_rng(1234)
    cfg = {
        "hidden_size": hidden,
        "hc_mult": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
    }

    class _FakeLinear:
        def __init__(self, din: int, dout: int):
            self.m = np.zeros((din, dout), dtype=np.float16)

    class _FakeLayerWeights:
        def __init__(self):
            for s in block.SITES:
                if s == "wo_a":
                    setattr(self, s, [_FakeLinear(hidden, hidden // 2) for _ in range(2)])
                else:
                    setattr(self, s, _FakeLinear(hidden, hidden))

    weights = {21: _FakeLayerWeights(), 24: _FakeLayerWeights(), 36: _FakeLayerWeights()}
    head = mx.array((rng.standard_normal((vocab, hidden)) * 0.15).astype(np.float32)).astype(mx.bfloat16)
    norm = mx.array(np.ones((hidden,), dtype=np.float32)).astype(mx.bfloat16)

    store_rows: dict[str, tuple[mx.array, mx.array, dict]] = {}

    def load_row(entry, n, comp=None):
        key = str(entry)
        if key not in store_rows:
            r_local = np.random.default_rng(abs(hash(key)) % (2**31))
            h = mx.array((r_local.standard_normal((n, 4, hidden)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
            pre = mx.array((r_local.standard_normal((n, 4)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
            st = {
                "shared_kv": mx.zeros((n, 8), dtype=mx.bfloat16),
                "index_keys": mx.zeros((n, 8), dtype=mx.bfloat16),
                "candidates": mx.zeros((n, 4), dtype=mx.int32),
                "selected": mx.zeros((n, 4), dtype=mx.int32),
            }
            store_rows[key] = (h, pre, st)
        h0, p0, st0 = store_rows[key]
        return h0, p0, {k: [v] for k, v in st0.items()}

    spec = LP.LoopSpec(core_start=24, core_end=25, passes=2, lora_mode="stem", entry_rank=8, lora_rank=4)
    m = LP.LoopModel.from_parts(
        spec,
        cfg=cfg,
        layers=(21, 24, 36),
        weights=weights,
        head=head,
        norm=norm,
        load_row=load_row,
        boundary=20,
    )
    m.stop_id = 11
    m.eos_id = 12
    m.set_stem_cache_gb(0.05)
    return m


def _patch_identity_layer(monkeypatch):
    """Replace heavy STQ block.Layer with a fast differentiable CPU linear residual stub for unit testing."""

    class _StubLayer:
        def __init__(self, w, scale, keep_ffn_side=False, keep_attn_side=False):
            self.scale = scale

        def forward(self, hs, pres, lora, state):
            outs, nxt = [], []
            for h, p in zip(hs, pres):
                hf = h.astype(mx.float32)
                if lora and "wq_a" in lora:
                    a, b = lora["wq_a"]
                    delta = ((hf @ a) @ b) * float(self.scale)
                    hf = hf + delta
                outs.append((hf * 0.98).astype(mx.bfloat16))
                nxt.append((p.astype(mx.float32) * 0.98).astype(mx.bfloat16))
            store = {"idx": [mx.zeros((h.shape[0], 2), dtype=mx.int32) for h in hs]}
            return outs, nxt, store

        def backward(self, hs, pres, lora, state, store, d_out, d_pre, per_row=True):
            dh_out, dp_out, rgs = [], [], []
            for h, dh, dp in zip(hs, d_out, d_pre):
                dh_f = dh.astype(mx.float32)
                rg = {}
                if lora and "wq_a" in lora:
                    a, b = lora["wq_a"]
                    hf = h.astype(mx.float32).reshape(-1, h.shape[-1])
                    df = dh_f.reshape(-1, dh_f.shape[-1])
                    da = (hf.T @ (df @ b.T)) * float(self.scale)
                    db = ((hf @ a).T @ df) * float(self.scale)
                    rg["wq_a"] = (da, db)
                    dh_f = dh_f + ((dh_f @ b.T) @ a.T) * float(self.scale)
                dh_out.append((dh_f * 0.98).astype(mx.bfloat16))
                dp_out.append(
                    mx.zeros_like(pres[0]) if dp is None else (dp.astype(mx.float32) * 0.98).astype(mx.bfloat16)
                )
                rgs.append(rg)
            mx.eval(*dh_out, *dp_out)
            return dh_out, dp_out, rgs

    monkeypatch.setattr(LP, "Layer", _StubLayer)


def test_async_ane_teacher_canary_to_active_and_parity(monkeypatch, tmp_path: Path):
    _patch_identity_layer(monkeypatch)

    sup_rows = [
        {
            "id": "s0",
            "entry": "ent_s0",
            "input_ids": [1, 2, 3, 4, 5, 11, 7, 8, 9, 12],
            "loss_start": 3,
            "kind": "sup",
            "think_end": 5,
            "think_tokens": 2,
        },
        {
            "id": "s1",
            "entry": "ent_s1",
            "input_ids": [1, 4, 6, 8, 10, 11, 13, 14, 15, 12],
            "loss_start": 2,
            "kind": "sup",
            "think_end": 5,
            "think_tokens": 3,
        },
    ]
    ret_rows = [
        {
            "id": "r0",
            "entry": "ent_r0",
            "input_ids": [2, 3, 5, 7, 9, 11, 16, 17, 18],
            "loss_start": 2,
            "kind": "ret",
        }
    ]

    cfg = LS.SFTConfig(
        steps=4,
        rows_per_step=2,
        rows_per_pass=2,
        max_train_passes=2,
        ret_frac=0.5,
        deterministic_ret=True,
        lam_kl=0.25,
        kl_on_all=True,
        kl_window=6,
        kl_topk=16,
        lam_stop=0.1,
        prog_margin_w=0.5,
        targets="wq_a",
        seed=77,
    )

    # 1. Baseline trainer (ANE disabled by default)
    m_base = _make_tiny_synthetic_loop_model()
    out_base = tmp_path / "run_base"
    out_base.mkdir()
    tr_base = LS.LoopSFT(m_base, sup_rows, ret_rows, cfg, out_base)
    losses_base = [tr_base.train_step() for _ in range(3)]
    params_base = LP.loop_to_tensors(m_base.loop)

    # 2. ANE-enabled trainer via hot-rollout `ane_rollout.json` (1 canary eval -> active on step 1/2!)
    m_ane = _make_tiny_synthetic_loop_model()
    out_ane = tmp_path / "run_ane"
    out_ane.mkdir()
    (out_ane / "ane_rollout.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "force_enable": True,
                "mode": "fp16",
                "num_workers": 2,
                "min_step": 0,
                "canary_evals": 1,
                "max_canary_mean_kld": 0.01,
                "max_canary_nll_abs_err": 0.05,
            }
        ),
        encoding="utf-8",
    )
    tr_ane = LS.LoopSFT(m_ane, sup_rows, ret_rows, cfg, out_ane)
    try:
        losses_ane = [tr_ane.train_step() for _ in range(3)]
        params_ane = LP.loop_to_tensors(m_ane.loop)

        status = json.loads((out_ane / "ane_status.json").read_text(encoding="utf-8"))
        assert status["state"] == "active"
        assert status["tripped"] is False
        assert status["canary_evals"] >= 1
        assert status["active_evals"] >= 3

        for sb, sa in zip(losses_base, losses_ane):
            assert abs(sb["ce"] - sa["ce"]) < 1e-4
            assert abs(sb["kl"] - sa["kl"]) < 2e-3
            assert abs(sb["prog"] - sa["prog"]) < 2e-3

        for k in params_base:
            diff = float(np.max(np.abs(params_base[k] - params_ane[k])))
            assert diff < 1e-4, f"Parameter {k} drifted by {diff}"

        # 3. Hot-disable via `ane_rollout.json` on step 3 must immediately shed worker pool (fixes H2.2)
        assert tr_ane._ane_teacher._pool is not None
        (out_ane / "ane_rollout.json").write_text(json.dumps({"enabled": False}), encoding="utf-8")
        tr_ane.train_step()
        assert tr_ane._ane_teacher._pool is None
        status_disabled = json.loads((out_ane / "ane_status.json").read_text(encoding="utf-8"))
        assert status_disabled["state"] == "disabled"
    finally:
        tr_ane._ane_teacher.close()

    # 4. When `StemHostCache` is disabled (`0.0 GB`), `begin_step` must auto-skip with 0 workers (fixes H2.1)
    m_nostem = _make_tiny_synthetic_loop_model()
    m_nostem.set_stem_cache_gb(0.0)
    out_nostem = tmp_path / "run_nostem"
    out_nostem.mkdir()
    (out_nostem / "ane_rollout.json").write_text(
        json.dumps({"enabled": True, "force_enable": True, "mode": "fp16", "num_workers": 1}),
        encoding="utf-8",
    )
    tr_nostem = LS.LoopSFT(m_nostem, sup_rows, ret_rows, cfg, out_nostem)
    try:
        assert tr_nostem._ane_teacher.begin_step(0, cfg, m_nostem) is False
        assert tr_nostem._ane_teacher._pool is None
    finally:
        tr_nostem._ane_teacher.close()
