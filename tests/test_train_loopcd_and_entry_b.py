"""CPU unit tests for differentiable train-time LoopCD VJP, dedicated entry_b LR/clip group,
7-site target parsing (dropping wo_a), and 5,125-param BF16 halt_head.safetensors serialization."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ["MLX_DEFAULT_DEVICE"] = "cpu"

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)

TRAINER_ROOT = Path(__file__).resolve().parent.parent
if str(TRAINER_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT / "src"))
if str(TRAINER_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT / "tools"))
if str(TRAINER_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT / "tests"))

import loop_sft_train as LST  # noqa: E402
from test_v4_open_channel import _rows, _stem_model  # noqa: E402

from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as LS  # noqa: E402


def test_loop_cd_vjp_matches_central_finite_differences():
    rng = np.random.default_rng(1214)
    final_np = rng.standard_normal((5, 4, 32)).astype(np.float32)
    ref_np = rng.standard_normal((5, 4, 32)).astype(np.float32)
    cot_np = rng.standard_normal((5, 4, 32)).astype(np.float32)
    omega = 0.25

    df, dr = LP.loop_cd_vjp(mx.array(final_np), mx.array(ref_np), omega, mx.array(cot_np), chunk=2)
    mx.eval(df, dr)
    df_got = np.asarray(df, dtype=np.float64)
    dr_got = np.asarray(dr, dtype=np.float64)

    def scalar_obj(f_arr: np.ndarray, r_arr: np.ndarray) -> float:
        out = LP.loop_cd(mx.array(f_arr.astype(np.float32)), mx.array(r_arr.astype(np.float32)), omega)
        mx.eval(out)
        return float(np.sum(np.asarray(out, dtype=np.float64) * cot_np.astype(np.float64)))

    eps = 2e-3
    for idx in ((0, 1, 3), (2, 3, 17), (4, 0, 31)):
        fp, fm = final_np.copy(), final_np.copy()
        fp[idx] += eps
        fm[idx] -= eps
        fd_f = (scalar_obj(fp, ref_np) - scalar_obj(fm, ref_np)) / (2.0 * eps)
        assert np.isclose(df_got[idx], fd_f, rtol=1e-3, atol=1e-3), f"df mismatch at {idx}: {df_got[idx]} vs {fd_f}"

        rp, rm = ref_np.copy(), ref_np.copy()
        rp[idx] += eps
        rm[idx] -= eps
        fd_r = (scalar_obj(final_np, rp) - scalar_obj(final_np, rm)) / (2.0 * eps)
        assert np.isclose(dr_got[idx], fd_r, rtol=1e-3, atol=1e-3), f"dr mismatch at {idx}: {dr_got[idx]} vs {fd_r}"


def test_entry_b_lr_and_clip_group_separation():
    # Default b_lr_mult=1.0 keeps legacy 'entry_proj' group
    assert LS.param_group_of("loop.entry.p1.a") == "entry_proj"
    assert LS.param_group_of("loop.entry.p1.b") == "entry_proj"

    # b_lr_mult=40.0 separates entry.b into its own clip & AdamW LR group
    assert LS.param_group_of("loop.entry.p1.a", 40.0) == "entry_proj"
    assert LS.param_group_of("loop.entry.p1.b", 40.0) == "entry_b"

    cfg = LS.SFTConfig(lr=1e-4, gate_lr_mult=20.0, gm_lr_mult=5.0, b_lr_mult=40.0, lora_lr=2e-5)
    lr_of, wd_of = LS.lr_groups(cfg, entry_mult=1.0, lora_mult=1.0)
    assert np.isclose(lr_of("loop.entry.p1.a"), 1e-4)
    assert np.isclose(lr_of("loop.entry.p1.b"), 4e-3)
    assert np.isclose(lr_of("loop.entry.p1.gs"), 2e-3)
    assert np.isclose(lr_of("loop.entry.p1.gm"), 5e-4)
    assert np.isclose(lr_of("loop.core.24.wq_a.a"), 2e-5)
    assert wd_of("loop.entry.p1.b") == cfg.wd
    assert wd_of("loop.entry.p1.gs") == 0.0

    # Verify clip_and_adam_groups does NOT starve entry.b when entry.a has huge gradient norm
    params = {
        "loop.entry.p1.a": np.zeros((16, 4), dtype=np.float32),
        "loop.entry.p1.b": np.zeros((4, 8), dtype=np.float32),
    }
    grads = {
        "loop.entry.p1.a": np.full((16, 4), 100.0, dtype=np.float32),  # huge norm -> clipped in entry_proj
        "loop.entry.p1.b": np.full((4, 8), 0.1, dtype=np.float32),     # small norm -> unclipped in entry_b!
    }
    opt = {"t": 0, "m": {k: np.zeros_like(v) for k, v in params.items()}, "v": {k: np.zeros_like(v) for k, v in params.items()}}
    new_p, _, st = LP.clip_and_adam_groups(
        params,
        grads,
        1,
        opt,
        lr_of=lr_of,
        group_of=lambda k: LS.param_group_of(k, 40.0),
        wd_of=wd_of,
        clip=1.0,
    )
    assert st["group_clip_scales"]["entry_proj"] < 0.01
    assert st["group_clip_scales"]["entry_b"] == 1.0
    # Adam step 1 moves each unclipped coordinate by ~lr (4e-3)
    assert np.allclose(np.abs(new_p["loop.entry.p1.b"]), 4e-3, rtol=1e-2)


def test_seven_site_targets_drop_wo_a():
    sites = LST.parse_targets("wq_a,wkv,wq_b,wo_b,w1,w2,w3")
    assert len(sites) == 7
    assert "wo_a" not in sites
    assert set(sites) == {"wq_a", "wkv", "wq_b", "wo_b", "w1", "w2", "w3"}


def test_halt_head_safetensors_5125_params(tmp_path: Path):
    out_p = tmp_path / "halt_head.safetensors"
    sw = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    wh = np.linspace(-0.1, 0.1, 5120, dtype=np.float32)
    bh = np.array([0.125], dtype=np.float32)
    info = LP.save_halt_head_safetensors(out_p, sw, wh, bh, dtype="BF16")
    assert info["params"] == 5125
    assert 10250 < info["bytes"] < 11000
    raw = out_p.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    assert len(raw) == 8 + hlen + 5125 * 2


def test_end_to_end_loop_sft_train_cd_and_entry_b_step(tmp_path: Path):
    rows = _rows(n=3, s=(18, 20, 16))
    rows[2]["kind"] = "ret"
    m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=8.0, delta_rms_match=True)
    m.set_loop(m.new_loop())
    cfg = LS.SFTConfig(
        steps=2,
        rows_per_step=2,
        rows_per_pass=2,
        max_train_passes=3,
        t2_prob=0.0,
        ret_frac=0.25,
        lr=1e-4,
        b_lr_mult=40.0,
        lora_lr=3e-5,
        kl_window=12,
        kl_topk=16,
        train_cd_omega=0.20,
        train_cd_prob=1.0,
        train_cd_ref="prev",
        seed=5,
    )
    tr = LS.LoopSFT(m, rows[:2], rows[2:], cfg, tmp_path / "e2e_cd")
    rec = tr.train_step()
    assert rec["train_cd"] is True
    assert "grad_norm_entry_b" in rec
    assert "entry_b" in rec["clip_scales"]
    assert m.train_cd_omega == 0.0
