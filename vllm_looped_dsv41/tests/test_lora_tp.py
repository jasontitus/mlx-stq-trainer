"""The row-parallel LoRA delta under simulated tensor parallelism equals the full-input LoRA (CPU, no vLLM)."""
import torch

from vllm_looped_dsv41 import lora as LR
from vllm_looped_dsv41.ops import lora_delta


def test_row_parallel_delta_matches_full(monkeypatch):
    torch.manual_seed(0)
    ws, k, r, out = 4, 24, 3, 10
    x = torch.randn(5, ws * k).bfloat16()
    a, b = torch.randn(ws * k, r), torch.randn(r, out)
    full = lora_delta(x, a, b, 2.0)
    # u summed over ranks = the all-reduce
    u_sum = sum(x[:, q * k:(q + 1) * k].float() @ a[q * k:(q + 1) * k] for q in range(ws))
    monkeypatch.setattr(LR, "_all_reduce", lambda u: u_sum)
    for reduces in (True, False):
        parts = []
        for q in range(ws):
            monkeypatch.setattr(LR, "_tp", lambda q=q: (q, ws))
            parts.append(LR._row_parallel_delta(x[:, q * k:(q + 1) * k], a, b, 2.0, reduces))
        if reduces:  # every rank adds the full delta to its (already reduced) output
            for p in parts:
                assert torch.allclose(p, full, rtol=1e-5, atol=1e-4)
        else:  # partials: rank 0 carries the delta, the later all-reduce sums it once
            assert torch.allclose(sum(parts), full, rtol=1e-5, atol=1e-4)
            assert all(torch.count_nonzero(p) == 0 for p in parts[1:])


def test_row_parallel_delta_rejects_a_wrong_shard(monkeypatch):
    monkeypatch.setattr(LR, "_tp", lambda: (0, 4))
    try:
        LR._row_parallel_delta(torch.randn(2, 5), torch.randn(24, 2), torch.randn(2, 3), 1.0, True)
    except ValueError:
        pass
    else:
        raise AssertionError("a shard mismatch must raise")
    try:
        LR._row_parallel_delta(torch.randn(2, 20), torch.randn(24, 2), torch.randn(2, 3), 1.0, True)
    except ValueError:
        return
    raise AssertionError("an over-wide padded shard mismatch must raise")


def test_tp4_and_tp8_padded_shared_experts_2304_matches_full(monkeypatch):
    """Hopper FP8-pads shared_experts intermediate_size 2304 -> 640*4 (TP=4) or 384*8 (TP=8)."""
    torch.manual_seed(7)
    inter_full, r, h = 2304, 4, 32
    x_in = torch.randn(3, h).bfloat16()
    a1, b1 = torch.randn(h, r) * (h ** -0.5), torch.randn(r, inter_full) * (r ** -0.5)
    a2, b2 = torch.randn(inter_full, r) * (inter_full ** -0.5), torch.randn(r, h) * (r ** -0.5)
    d1_full = lora_delta(x_in, a1, b1, 2.0).bfloat16()
    want_w2 = lora_delta(d1_full, a2, b2, 2.0)

    for ws, inter_local in ((4, 640), (8, 384)):
        d1_padded = torch.cat(
            [d1_full, torch.zeros(3, ws * inter_local - inter_full, dtype=torch.bfloat16)], dim=-1
        )
        for rk in range(ws):
            b1_s = LR._col_shard(b1, rk, ws, inter_local)
            got_col = lora_delta(x_in, a1, b1_s, 2.0).bfloat16()
            assert torch.allclose(
                got_col.float(), d1_padded[:, rk * inter_local : (rk + 1) * inter_local].float(), atol=1e-2
            )

        u_parts = []
        for rk in range(ws):
            s0, s1 = rk * inter_local, min((rk + 1) * inter_local, inter_full)
            if s0 >= inter_full:
                u_parts.append(torch.zeros(3, r, dtype=torch.float32))
            else:
                u_parts.append(d1_padded[:, rk * inter_local : rk * inter_local + (s1 - s0)].float() @ a2[s0:s1])
        u_sum = sum(u_parts)
        monkeypatch.setattr(LR, "_all_reduce", lambda u: u_sum)
        for test_rk in (0, ws - 1):
            monkeypatch.setattr(LR, "_tp", lambda rk=test_rk, w=ws: (rk, w))
            got_w2 = LR._row_parallel_delta(
                d1_padded[:, test_rk * inter_local : (test_rk + 1) * inter_local], a2, b2, 2.0, True
            )
            assert torch.allclose(got_w2, want_w2, rtol=1e-5, atol=1e-4)
