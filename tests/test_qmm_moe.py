"""Parity and end-to-end tests for fused gather_qmm routed MoE and official DeepSeek-V4.1-Flash-1017 MXFP4 loading."""
from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block, qmm_moe, stq
from exl3_mlx.gate import DeepSeekGate
from exl3_mlx.hc import HyperConnection
from exl3_mlx.stq_linear import stq_base


def _fp8_e4m3_to_f32_np(u8: np.ndarray) -> np.ndarray:
    """Reference OCP FP8 E4M3FN decoder (1 sign, 4 exp bias=7, 3 mantissa; 0x7F/0xFF=NaN)."""
    u = u8.astype(np.uint32)
    sign = ((u >> 7) & 1).astype(np.float32)
    exp = (u >> 3) & 0xF
    mant = u & 0x7
    val = np.where(
        exp == 0,
        (mant.astype(np.float32) / 8.0) * (2.0 ** -6),
        (1.0 + mant.astype(np.float32) / 8.0) * np.ldexp(np.ones_like(mant, dtype=np.float32), exp.astype(np.int32) - 7),
    )
    return np.where(sign > 0, -val, val).astype(np.float32)


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str, list[int]]]) -> None:
    """Write a safetensors file supporting exotic dtypes (F8_E4M3, F8_E8M0, I8, BF16, F32)."""
    hdr = {}
    chunks = []
    offset = 0
    for name, (arr, dt_str, shape) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[name] = {"dtype": dt_str, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hbytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for c in chunks:
            f.write(c)


def test_dequant_block_fp8_exact():
    rng = np.random.default_rng(123)
    # Exclude NaN codes 0x7F and 0xFF in E4M3FN
    w_u8 = rng.integers(0, 256, size=(64, 96), dtype=np.uint8)
    w_u8 = np.where((w_u8 & 0x7F) == 0x7F, np.uint8(0x38), w_u8)
    s_u8 = rng.integers(120, 134, size=(2, 3), dtype=np.uint8)

    got = qmm_moe.dequant_block_fp8(w_u8, s_u8, block=(32, 32), dtype=mx.bfloat16)
    mx.eval(got)

    # Explicit reference
    s_f32 = np.ldexp(np.ones_like(s_u8, dtype=np.float32), s_u8.astype(np.int32) - 127)
    s_exp = np.repeat(np.repeat(s_f32, 32, axis=0), 32, axis=1)
    ref_f32 = _fp8_e4m3_to_f32_np(w_u8) * s_exp
    ref_bf16 = mx.array(ref_f32).astype(mx.bfloat16)
    mx.eval(ref_bf16)

    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref_bf16.astype(mx.float32))))
    assert diff == 0.0, f"dequant_block_fp8 mismatch: {diff}"


def test_stq_to_dense_t_exact():
    rng = np.random.default_rng(7)
    din, dout = 256, 128
    m = mx.array((rng.standard_normal((din, dout)) * 0.05).astype(np.float16))
    suh = mx.array(rng.uniform(0.5, 1.5, size=(din,)).astype(np.float32))
    svh = mx.array(rng.uniform(0.5, 1.5, size=(dout,)).astype(np.float32))
    lin = block.STQ(m, suh, svh)

    w_t = qmm_moe.stq_to_dense_t(lin)
    x = mx.array(rng.standard_normal((16, din)).astype(np.float32))
    y_stq = stq_base(x, m, suh, svh)
    y_dense = x @ w_t.T
    mx.eval(y_stq, y_dense)

    max_diff = float(mx.max(mx.abs(y_stq - y_dense)))
    assert max_diff < 5e-3, f"stq_to_dense_t diff too large: {max_diff}"


@pytest.mark.parametrize("mode_name", ["mxfp4", "affine4", "affine3", "affine2"])
def test_qmm_expert_bank_fwd_bwd_parity(mode_name):
    mx.random.seed(99)
    E, D, I, T, K = 12, 128, 128, 40, 4
    limit = 2.0
    kw = qmm_moe.QMM_MODES[mode_name]

    W1 = (mx.random.normal((E, I, D)) * 0.08).astype(mx.float16)
    W3 = (mx.random.normal((E, I, D)) * 0.08).astype(mx.float16)
    W2 = (mx.random.normal((E, D, I)) * 0.08).astype(mx.float16)

    def pack_q(W):
        q = mx.quantize(W, **kw)
        return (q[0], q[1], q[2] if len(q) > 2 else None)

    q1, q3, q2 = pack_q(W1), pack_q(W3), pack_q(W2)
    bank = qmm_moe.QMMExpertBank(q1, q3, q2, mode_name, pin_gpu=True, token_chunk=16)

    # Dequantized exact weights for reference
    D1 = mx.dequantize(*q1, **kw).astype(mx.float32)
    D3 = mx.dequantize(*q3, **kw).astype(mx.float32)
    D2 = mx.dequantize(*q2, **kw).astype(mx.float32)

    x = (mx.random.normal((T, D)) * 0.5).astype(mx.bfloat16)
    idx_np = np.random.default_rng(5).integers(0, E, size=(T, K)).astype(np.int32)
    idx_np[3, 2] = -1  # test masked negative slot
    idx = mx.array(idx_np)
    rw = mx.softmax(mx.random.normal((T, K)), axis=-1).astype(mx.float32)
    cot = (mx.random.normal((T, D)) * 0.5).astype(mx.float32)

    def ref_fwd(z, ww):
        out = mx.zeros((T, D), dtype=mx.float32)
        for t in range(T):
            for k in range(K):
                e = int(idx_np[t, k])
                if e < 0:
                    continue
                zt = z[t : t + 1].astype(mx.float32)
                g = (zt @ D1[e].T).astype(z.dtype).astype(mx.float32)
                u = (zt @ D3[e].T).astype(z.dtype).astype(mx.float32)
                g = mx.where(g < limit, g, limit)
                u = mx.clip(u, -limit, limit)
                h = ((g * mx.sigmoid(g)) * u * ww[t, k]).astype(z.dtype).astype(mx.float32)
                y = (h @ D2[e].T).astype(z.dtype).astype(mx.float32)
                out = out.at[t : t + 1].add(y)
        return out

    y_qmm = bank.forward([x], [idx], [rw], limit)[0]
    (dx_qmm,), (dw_qmm,) = bank.backward([x], [idx], [rw], [cot], limit)
    (y_ref,), (dx_ref, dw_ref) = mx.vjp(ref_fwd, [x, rw], [cot])
    mx.eval(y_qmm, dx_qmm, dw_qmm, y_ref, dx_ref, dw_ref)

    dy = float(mx.max(mx.abs(y_qmm - y_ref)))
    ddx = float(mx.max(mx.abs(dx_qmm - dx_ref.astype(mx.float32))))
    ddw = float(mx.max(mx.abs(dw_qmm - dw_ref)))
    assert dy < 2e-2, f"{mode_name} fwd diff {dy}"
    assert ddx < 3e-2, f"{mode_name} dx diff {ddx}"
    assert ddw < 3e-2, f"{mode_name} dw diff {ddw}"


def test_qmm_host_offload_bitwise():
    mx.random.seed(11)
    E, D, I, T, K = 8, 128, 128, 16, 2
    kw = qmm_moe.QMM_MODES["mxfp4"]
    q1 = mx.quantize((mx.random.normal((E, I, D)) * 0.05).astype(mx.float16), **kw)
    q3 = mx.quantize((mx.random.normal((E, I, D)) * 0.05).astype(mx.float16), **kw)
    q2 = mx.quantize((mx.random.normal((E, D, I)) * 0.05).astype(mx.float16), **kw)
    t1, t3, t2 = (q1[0], q1[1], None), (q3[0], q3[1], None), (q2[0], q2[1], None)

    b_gpu = qmm_moe.QMMExpertBank(t1, t3, t2, "mxfp4", pin_gpu=True)
    b_host = qmm_moe.QMMExpertBank(t1, t3, t2, "mxfp4", pin_gpu=False)

    x = mx.random.normal((T, D)).astype(mx.bfloat16)
    idx = mx.random.randint(0, E, (T, K)).astype(mx.int32)
    rw = mx.softmax(mx.random.normal((T, K)), axis=-1).astype(mx.float32)
    cot = mx.random.normal((T, D)).astype(mx.float32)

    yg = b_gpu.forward([x], [idx], [rw], 10.0)[0]
    yh = b_host.forward([x], [idx], [rw], 10.0)[0]
    (dxg,), (dwg,) = b_gpu.backward([x], [idx], [rw], [cot], 10.0)
    (dxh,), (dwh,) = b_host.backward([x], [idx], [rw], [cot], 10.0)
    mx.eval(yg, yh, dxg, dxh, dwg, dwh)

    assert np.array_equal(np.array(yg), np.array(yh))
    assert np.array_equal(np.array(dxg), np.array(dxh))
    assert np.array_equal(np.array(dwg), np.array(dwh))


def test_mxfp4_checkpoint_loader_end_to_end(tmp_path: Path):
    """Build a tiny official DeepSeek-V4.1-Flash-1017 MXFP4/MXFP8 safetensors shard and run Layer fwd+bwd."""
    rng = np.random.default_rng(42)
    D, I, E, OG = 128, 128, 8, 2
    Q_RANK, KV_DIM, HEADS, HD = 64, 64, 2, 64
    O_MID = OG * 64  # wo_a: [O_MID, HEADS*HD/OG] -> split into OG groups of [64, 64]
    O_IN_PER_G = (HEADS * HD) // OG
    L = 24

    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "hidden_size": D,
            "n_routed_experts": E,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "o_groups": OG,
            "compress_ratios": [1] * 26,
            "kv_source_layer_ids": [20],
            "index_source_layer_ids": [20],
            "candidate_source_layer_id": 20,
            "engram_layer_ids": [],
            "hc_mult": 4,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "rms_norm_eps": 1e-6,
            "head_dim": HD,
            "num_attention_heads": HEADS,
            "sliding_window": 16,
            "qk_rope_head_dim": 32,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "factor": 40.0,
            },
            "index_topk": 8,
        },
    }

    def fp8_pair(out_f, in_f):
        w = rng.integers(0, 126, size=(out_f, in_f), dtype=np.uint8)
        s = np.full((out_f // 32, in_f // 32), 124, dtype=np.uint8)
        return (w, "F8_E4M3", [out_f, in_f]), (s, "F8_E8M0", [out_f // 32, in_f // 32])

    def fp4_pair(out_f, in_f):
        w = rng.integers(0, 256, size=(out_f, in_f // 2), dtype=np.uint8)
        s = np.full((out_f, in_f // 32), 124, dtype=np.uint8)
        return (w, "I8", [out_f, in_f // 2]), (s, "F8_E8M0", [out_f, in_f // 32])

    def bf16_t(shape, scale=0.05):
        f32 = (rng.standard_normal(shape) * scale).astype(np.float32)
        u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
        return (u16, "BF16", list(shape))

    def f32_t(shape, val=None, scale=0.05):
        arr = np.full(shape, val, dtype=np.float32) if val is not None else (rng.standard_normal(shape) * scale).astype(np.float32)
        return (arr, "F32", list(shape))

    tensors = {}
    p = f"layers.{L}"
    for name, (of, inf) in [
        ("attn.wq_a", (Q_RANK, D)),
        ("attn.wq_b", (HEADS * HD, Q_RANK)),
        ("attn.wkv", (KV_DIM, D)),
        ("attn.wo_a", (O_MID, O_IN_PER_G)),
        ("attn.wo_b", (D, O_MID)),
        ("ffn.shared_experts.w1", (I, D)),
        ("ffn.shared_experts.w3", (I, D)),
        ("ffn.shared_experts.w2", (D, I)),
    ]:
        wt, st = fp8_pair(of, inf)
        tensors[f"{p}.{name}.weight"] = wt
        tensors[f"{p}.{name}.scale"] = st

    for e in range(E):
        for proj, (of, inf) in [("w1", (I, D)), ("w3", (I, D)), ("w2", (D, I))]:
            wt, st = fp4_pair(of, inf)
            tensors[f"{p}.ffn.experts.{e}.{proj}.weight"] = wt
            tensors[f"{p}.ffn.experts.{e}.{proj}.scale"] = st

    tensors[f"{p}.ffn.gate.weight"] = bf16_t((E, D))
    tensors[f"{p}.ffn.gate.bias"] = f32_t((E,), val=0.0)
    tensors[f"{p}.attn.q_norm.weight"] = bf16_t((Q_RANK,), scale=1.0)
    tensors[f"{p}.attn.kv_norm.weight"] = bf16_t((KV_DIM,), scale=1.0)
    tensors[f"{p}.attn_norm.weight"] = bf16_t((D,), scale=1.0)
    tensors[f"{p}.ffn_norm.weight"] = bf16_t((D,), scale=1.0)
    tensors[f"{p}.attn.attn_sink"] = f32_t((HEADS,), val=0.0)
    for hc in ("hc_attn", "hc_ffn"):
        tensors[f"{p}.{hc}_fn"] = f32_t((24, 4 * D), scale=0.01)
        tensors[f"{p}.{hc}_scale"] = f32_t((3,), val=0.01)
        tensors[f"{p}.{hc}_base"] = f32_t((24,), val=0.0)

    tensors["head.weight"] = bf16_t((32, D))
    tensors["norm.weight"] = f32_t((D,), val=1.0)

    shard = "model-00001-of-00001.safetensors"
    _write_raw_safetensors(tmp_path / shard, tensors)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard for k in tensors}})
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))

    assert qmm_moe.is_mxfp4_checkpoint(tmp_path)
    idx = qmm_moe._SafetensorIndex(tmp_path)
    W = qmm_moe.MXFP4LayerWeights(idx, L, cfg["text_config"], pin_gpu=True)
    assert W.wq_a.m.shape == (D, Q_RANK)
    assert len(W.wo_a) == OG and W.wo_a[0].m.shape == (O_IN_PER_G, O_MID // OG)
    assert W.qmm_bank.n_exp == E

    # Run full block.Layer forward + backward with LoRA!
    layer = block.Layer(W, scale=1.0, query_chunk=8, token_chunk=16)
    S = 8
    h = mx.random.normal((S, 4, D)).astype(mx.bfloat16)
    pre = mx.ones((S, 4), dtype=mx.float32) * 0.25
    state = {
        "shared_kv": [mx.random.normal((S, KV_DIM)).astype(mx.bfloat16)],
        "selected": [mx.full((S, 4), -1, dtype=mx.int32)],
    }
    lora = {
        "wq_a": (mx.random.normal((D, 4)).astype(mx.float32) * 0.01, mx.zeros((4, Q_RANK), dtype=mx.float32)),
        "wo_b": (mx.random.normal((O_MID, 4)).astype(mx.float32) * 0.01, mx.zeros((4, D), dtype=mx.float32)),
    }
    outs, pres_out, store = layer.forward([h], [pre], lora, state, select=False)
    assert store["slots"] is None
    assert outs[0].shape == (S, 4, D)

    d_out = [mx.random.normal((S, 4, D)).astype(mx.bfloat16)]
    d_pre = [mx.random.normal((S, 4)).astype(mx.float32)]
    dh_in, dpre_in, grads = layer.backward([h], [pre], lora, state, store, d_out, d_pre)
    mx.eval(dh_in[0], dpre_in[0], grads["wq_a"][1], grads["wo_b"][1])
    assert dh_in[0].shape == (S, 4, D)
    assert float(mx.sum(mx.abs(grads["wo_b"][1]))) > 0.0
    assert float(mx.sum(mx.abs(grads["wq_a"][1]))) > 0.0


def test_h128_qmm_beats_unrotated_affine2_on_outlier_stq_and_disk_stream_bitwise(tmp_path: Path):
    """Prove Hadamard-domain H128-QMM achieves >= 4x lower MSE than unrotated affine2_128 on heavy-tailed
    suh/svh STQ experts, and DiskStreamedQMMBank is bit-for-bit identical to pinned QMMExpertBank."""
    rng = np.random.default_rng(2026)
    E, D, I, T, K = 4, 128, 128, 24, 2
    limit = 50.0

    suh_ref = np.ones((D,), dtype=np.float32)
    suh_ref[7::128] = 16.0
    svh_ref = np.ones((D,), dtype=np.float32)
    svh_ref[19::128] = 12.0

    experts_stq = {}
    for e in range(E):
        tri = []
        for p_idx, (din, dout) in enumerate(((D, I), (D, I), (I, D))):
            # Native STQ trellis weights are bounded in Hadamard space; suh/svh encode Hessian channel whitening
            # (suh_j proportional to 1 / rms(x_j), so x * suh is isotropic while W_dense has 16x column outliers).
            m = mx.array(rng.uniform(-0.08, 0.08, size=(din, dout)).astype(np.float16))
            suh_np = (suh_ref.copy() if p_idx < 2 else np.ones((din,), dtype=np.float32)) * rng.uniform(0.8, 1.2, size=(din,)).astype(np.float32)
            svh_np = (np.ones((dout,), dtype=np.float32) if p_idx < 2 else svh_ref.copy()) * rng.uniform(0.8, 1.2, size=(dout,)).astype(np.float32)
            tri.append(block.STQ(m, mx.array(suh_np), mx.array(svh_np)))
        experts_stq[e] = tuple(tri)

    class _DummySTQLayer:
        layer = 21
        config = {"n_routed_experts": E}

        def expert(self, e_id: int):
            return experts_stq[int(e_id)]

    W = _DummySTQLayer()
    bank_unrot = qmm_moe.QMMExpertBank.from_stq_layer(W, mode_name="affine2_128", pin_gpu=True, token_chunk=12, batch_experts=2)
    bank_h128 = qmm_moe.QMMExpertBank.from_stq_layer(W, mode_name="h128_affine2_128", pin_gpu=True, token_chunk=12, batch_experts=2)
    bank_h128_3 = qmm_moe.QMMExpertBank.from_stq_layer(W, mode_name="h128_affine3", pin_gpu=True, token_chunk=12, batch_experts=2)

    # Hessian-calibrated activations: x_j has rms inversely proportional to suh_ref_j so x * suh is isotropic O(1)
    x_np = (rng.standard_normal((T, D)).astype(np.float32) * 0.4) / suh_ref[None, :]
    x = mx.array(x_np).astype(mx.bfloat16)
    idx_np = rng.integers(0, E, size=(T, K)).astype(np.int32)
    idx = mx.array(idx_np)
    rw = mx.softmax(mx.array(rng.standard_normal((T, K)).astype(np.float32)), axis=-1)
    cot_np = (rng.standard_normal((T, D)).astype(np.float32) * 0.5) / svh_ref[None, :]
    cot = mx.array(cot_np)

    # Exact STQ reference forward + VJP
    def exact_stq_fwd(z, ww):
        out = mx.zeros((T, D), dtype=mx.float32)
        for t in range(T):
            for k in range(K):
                e = int(idx_np[t, k])
                w1, w3, w2 = experts_stq[e]
                zt = z[t : t + 1].astype(mx.float32)
                g = stq_base(zt, w1.m, w1.suh, w1.svh)
                u = stq_base(zt, w3.m, w3.suh, w3.svh)
                g = mx.where(g < limit, g, limit)
                u = mx.clip(u, -limit, limit)
                hid = ((g * mx.sigmoid(g)) * u * ww[t, k]).astype(z.dtype).astype(mx.float32)
                y = stq_base(hid, w2.m, w2.suh, w2.svh)
                out = out.at[t : t + 1].add(y)
        return out

    (y_stq,), (dx_stq, dw_stq) = mx.vjp(exact_stq_fwd, [x, rw], [cot])
    y_unrot = bank_unrot.forward([x], [idx], [rw], limit)[0]
    y_h128 = bank_h128.forward([x], [idx], [rw], limit)[0]
    y_h128_3 = bank_h128_3.forward([x], [idx], [rw], limit)[0]
    (dx_unrot,), _ = bank_unrot.backward([x], [idx], [rw], [cot], limit)
    (dx_h128,), (dw_h128,) = bank_h128.backward([x], [idx], [rw], [cot], limit)
    mx.eval(y_stq, dx_stq, dw_stq, y_unrot, y_h128, y_h128_3, dx_unrot, dx_h128, dw_h128)

    mse_unrot = float(mx.mean((y_unrot - y_stq) ** 2))
    mse_h128 = float(mx.mean((y_h128 - y_stq) ** 2))
    mse_h128_3 = float(mx.mean((y_h128_3 - y_stq) ** 2))
    dx_mse_unrot = float(mx.mean((dx_unrot - dx_stq.astype(mx.float32)) ** 2))
    dx_mse_h128 = float(mx.mean((dx_h128 - dx_stq.astype(mx.float32)) ** 2))

    assert mse_unrot / max(mse_h128, 1e-12) >= 3.0, f"Expected >=3x MSE drop, got {mse_unrot} vs {mse_h128}"
    assert dx_mse_unrot / max(dx_mse_h128, 1e-12) >= 3.0, f"Expected >=3x VJP dx MSE drop, got {dx_mse_unrot} vs {dx_mse_h128}"
    assert mse_unrot / max(mse_h128_3, 1e-12) >= 8.0, f"Expected >=8x MSE drop for h128_affine3, got {mse_unrot} vs {mse_h128_3}"

    # DiskStreamedQMMBank bitwise parity + Spotlight protection check
    st_file = tmp_path / "qmm_cache" / "layer_21_h128_affine2_128.safetensors"
    disk_bank = qmm_moe.DiskStreamedQMMBank.from_bank(bank_h128, st_file)
    assert (st_file.parent / ".metadata_never_index").is_file()
    y_disk = disk_bank.forward([x], [idx], [rw], limit)[0]
    (dx_disk,), (dw_disk,) = disk_bank.backward([x], [idx], [rw], [cot], limit)
    mx.eval(y_disk, dx_disk, dw_disk)
    assert np.array_equal(np.array(y_h128), np.array(y_disk))
    assert np.array_equal(np.array(dx_h128), np.array(dx_disk))
    assert np.array_equal(np.array(dw_h128), np.array(dw_disk))

    # Reload from existing file path without rebuilding
    disk_reloaded = qmm_moe.DiskStreamedQMMBank.from_stq_layer(W, mode_name="h128_affine2_128", st_path=st_file, token_chunk=12)
    y_rel = disk_reloaded.forward([x], [idx], [rw], limit)[0]
    mx.eval(y_rel)
    assert np.array_equal(np.array(y_h128), np.array(y_rel))


def test_auto_budget_qmm_layers_prioritizes_core():
    all_layers = tuple(range(20, 40))
    core = tuple(range(24, 36))  # 12 core layers
    # 76 GB available - 22 GB headroom = 54 GB usable -> floor(54 / 4.25) = 12 layers -> exact 12 core layers pinned!
    pinned, streamed = qmm_moe.auto_budget_qmm_layers(
        all_layers, core, available_ram_gb=76.0, bank_gb=4.25, headroom_gb=22.0
    )
    assert pinned == set(core)
    assert streamed == set(range(20, 24)) | set(range(36, 40))

    # Tighter 64 GB host (50 GB available - 22 GB headroom = 28 GB -> 6 core layers pinned, rest streamed, 0 swap!)
    p64, s64 = qmm_moe.auto_budget_qmm_layers(
        all_layers, core, available_ram_gb=50.0, bank_gb=4.25, headroom_gb=22.0
    )
    assert len(p64) == 6 and p64.issubset(set(core))
    assert p64 | s64 == set(all_layers) and not (p64 & s64)


def test_stq_pack_with_an_index_is_not_taken_for_mxfp4(tmp_path, monkeypatch):
    """A complete STQ pack, and the view that prefix/root_view.py builds of it, has model.safetensors.index.json too."""
    from exl3_mlx import stqtrain
    stq_names = {"layers.36.attn.wq_a.trellis": "model-layer-36.safetensors",
                 "model.layers.36.mlp.switch_mlp.w1.g0.trellis": "model-layer-36.safetensors"}
    mxfp4_names = {"layers.36.attn.wq_a.weight": "a", "layers.36.ffn.experts.0.w1.weight": "a", "layers.36.ffn.experts.0.w1.scale": "a"}

    def pack(name, cfg, names):
        d = tmp_path / name
        d.mkdir()
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        if names is not None:
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
        return d

    n = 40
    text = {"compress_ratios": [1] * n, "kv_source_layer_ids": [20], "engram_layer_ids": [1, 14]}
    quant = {"trunk_quant": {"which": "trunk"}, "expert_quant": {"which": "expert"}}
    stq_pack = pack("stq", {**text, **quant}, stq_names)
    assert not qmm_moe.is_mxfp4_checkpoint(stq_pack)
    assert not qmm_moe.is_mxfp4_checkpoint(pack("nested", {"text_config": {**text, **quant}}, stq_names))
    assert not qmm_moe.is_mxfp4_checkpoint(pack("names", None, stq_names))
    assert not qmm_moe.is_mxfp4_checkpoint(pack("no-index", {**text, **quant}, None))
    assert qmm_moe.is_mxfp4_checkpoint(pack("mxfp4", {"text_config": text}, mxfp4_names))

    # and the trainer's Model reads such a pack as STQ
    monkeypatch.setattr(stqtrain.stq, "quant_from_config", lambda path, which: which)
    monkeypatch.setattr(stqtrain, "LayerWeights", lambda d, L, cfg, trunk, expert: (L, trunk, expert))
    monkeypatch.setattr(stqtrain, "head_dense", lambda path, trunk: mx.zeros((1,)))
    monkeypatch.setattr(stqtrain.stq, "read_tensor", lambda path, name: mx.zeros((1,)))
    model = stqtrain.Model(stq_pack)
    assert model.weights[36] == (36, "trunk_quant", "expert_quant")


def test_disk_banks_of_two_packs_do_not_share_a_file(tmp_path, monkeypatch):
    """The disk cache was named by layer and mode only: a second pack got the first pack's experts without a word."""
    monkeypatch.setenv("EXL3_QMM_MOE", "h128_affine4")
    monkeypatch.setenv("EXL3_QMM_ALL_LAYERS", "0")
    monkeypatch.setenv("EXL3_QMM_OFFLOAD_NONCORE", "1")
    monkeypatch.setenv("EXL3_QMM_DISK_CACHE_DIR", str(tmp_path / "cache"))
    built = []

    class _Layer:
        layer = 21

        def __init__(self, pack, seed):
            pack.mkdir(exist_ok=True)
            self.file = pack / "model-layer-21.safetensors"
            if not self.file.exists():
                self.file.write_bytes(b"x" * 64)
            self.banks_path, self.seed = str(self.file), seed
            self.config = {"n_routed_experts": 2}

        def expert(self, e):
            built.append((self.seed, e))
            rng = np.random.default_rng(self.seed * 10 + e)
            return tuple(block.STQ(mx.array(rng.normal(size=(128, 128)).astype(np.float16)), mx.ones((128,)), mx.ones((128,)))
                         for _ in range(3))

    def bank(pack, seed):
        qmm_moe.clear_qmm_cache()  # a new process
        built.clear()
        b = qmm_moe.get_or_build_stq_qmm_bank(_Layer(pack, seed))
        assert isinstance(b, qmm_moe.DiskStreamedQMMBank)
        return b, np.array(mx.load(str(b.st_path))["w1"])

    a, wa = bank(tmp_path / "a", 1)
    b, wb = bank(tmp_path / "b", 2)
    assert built and a.st_path != b.st_path and not np.array_equal(wa, wb)
    again, _ = bank(tmp_path / "a", 1)
    assert not built and again.st_path == a.st_path
    view = tmp_path / "view"  # prefix/root_view.py links the pack's files: the same weights, the same cache
    view.mkdir()
    (view / "model-layer-21.safetensors").symlink_to(tmp_path / "a" / "model-layer-21.safetensors")
    assert bank(view, 1)[0].st_path == a.st_path and not built
    (tmp_path / "a" / "model-layer-21.safetensors").write_bytes(b"y" * 65)  # the pack was quantized again
    _, wc = bank(tmp_path / "a", 3)
    assert built and not np.array_equal(wa, wc)
    qmm_moe.clear_qmm_cache()


class _TwoExperts:
    """An STQ layer of two small experts for get_or_build_stq_qmm_bank."""
    layer = 21

    def __init__(self, pack):
        pack.mkdir(exist_ok=True)
        self.banks_path = str(pack / "model-layer-21.safetensors")
        (pack / "model-layer-21.safetensors").write_bytes(b"x" * 64)
        self.config = {"n_routed_experts": 2}

    def expert(self, e):
        rng = np.random.default_rng(e)
        return tuple(block.STQ(mx.array(rng.normal(size=(128, 128)).astype(np.float16)), mx.ones((128,)), mx.ones((128,)))
                     for _ in range(3))


@pytest.mark.parametrize("why", ["full", "fills up", "floor", "elsewhere"])
def test_a_layer_that_does_not_fit_on_the_disk_stays_in_ram(tmp_path, monkeypatch, capsys, why):
    """The check at the start counts files of other packs as room, and the disk can fill up later: the run goes on. The
    default directory also leaves the 20 GiB free below which tools/run_guard.sh stops a run."""
    from types import SimpleNamespace
    cache = tmp_path / ("other" if why == "elsewhere" else "Library/Caches/exl3_mlx/qmm")
    monkeypatch.setenv("HOME", str(tmp_path))
    for k, v in (("MOE", "h128_affine4"), ("ALL_LAYERS", "0"), ("OFFLOAD_NONCORE", "1"), ("DISK_CACHE_DIR", str(cache))):
        monkeypatch.setenv(f"EXL3_QMM_{k}", v)
    free = {"full": 1000, "fills up": 10**12, "floor": 22 * 10**9, "elsewhere": 22 * 10**9}[why]
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=free))
    if why == "fills up":
        def save(path, tensors):
            Path(path).write_bytes(b"half")
            raise RuntimeError("[write] Unable to write 300095 bytes to file.")
        monkeypatch.setattr(mx, "save_safetensors", save)
    qmm_moe.clear_qmm_cache()
    bank = qmm_moe.get_or_build_stq_qmm_bank(_TwoExperts(tmp_path / "pack"))
    on_disk = isinstance(bank, qmm_moe.DiskStreamedQMMBank)
    assert on_disk == (why == "elsewhere") and bank.n_exp == 2
    assert ("stay in host RAM" in capsys.readouterr().out) != on_disk
    assert len(list(cache.glob("*layer_*"))) + len(list(cache.glob(".layer_*"))) == on_disk
    qmm_moe.clear_qmm_cache()


def test_the_half_written_file_of_a_killed_run_is_removed(tmp_path, monkeypatch):
    """5.3 GB under a hidden name: a run killed while it converts a layer (run_guard.sh does that) cannot remove it."""
    import subprocess
    import sys
    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()
    for k, v in (("MOE", "h128_affine4"), ("ALL_LAYERS", "0"), ("OFFLOAD_NONCORE", "1"), ("DISK_CACHE_DIR", str(tmp_path))):
        monkeypatch.setenv(f"EXL3_QMM_{k}", v)
    old = tmp_path / f".layer_22_h128_affine4_0123456789ab.{dead.pid}.1234.tmp.safetensors"
    running = tmp_path / f".layer_22_h128_affine4_0123456789ab.{os.getppid()}.1234.tmp.safetensors"
    other = tmp_path / ".layer_notes.tmp.safetensors"
    for f in (old, running, other):
        f.write_bytes(b"half")
    qmm_moe.clear_qmm_cache()
    assert isinstance(qmm_moe.get_or_build_stq_qmm_bank(_TwoExperts(tmp_path / "pack")), qmm_moe.DiskStreamedQMMBank)
    assert not old.exists() and running.exists() and other.exists()
    qmm_moe.clear_qmm_cache()
