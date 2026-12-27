"""CPU tests for the B20 arm (tools/b20_r0_train.py + the stqtrain Model/load_entry changes, kforge PLAN_B20 v2):
the sft_diff cotangent, the diff mask vs comment-free spans, empty-M refusal, PREREG/argument checks, the loader on a
tiny synthetic group file with a fake entry index, load_entry on boundary-20-shaped entries (empty kv2/kv3, ratio-2
kv), spec_chain validation, the Model's per-row frozen-spec-layer path (stubbed prefix_layer_group), the reads'
aggregation and the batched-reader parity fallback. No pack, no GPU."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import b20_r0_train as B  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

if not Path(B.DDIFF_DEFAULT).is_file():
    pytest.skip(f"requires external {B.DDIFF_DEFAULT}", allow_module_level=True)
DD = B.load_ddiff(B.DDIFF_DEFAULT)


# ------------------------------------------------------------------------------------------------ cotangent / mask
def test_sft_diff_scale_is_one_over_m_on_m_and_zero_elsewhere():
    mask = np.zeros(12, bool)
    mask[[2, 3, 7]] = True
    w = B.sft_diff_scale(mask)(None)
    assert w.dtype == np.float32 and w.shape == (12,)
    assert np.all(w[mask] == np.float32(1.0 / 3)) and np.all(w[~mask] == 0.0)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    with pytest.raises(ValueError):
        B.sft_diff_scale(np.zeros(5, bool))


def _pair(pos_code, neg_code, prompt=6, pre=3, post=2):
    """pos / neg rows whose answers are [pre prose] + code + [post prose] (+ EOS on the positive); code_span in
    supervised offsets."""
    def row(code, eos):
        ans = list(range(900, 900 + pre)) + list(code) + list(range(950, 950 + post)) + ([B.EOS] if eos else [])
        ids = list(range(100, 100 + prompt)) + ans
        return {"input_ids": ids, "loss_start": prompt, "code_span": (pre, pre + len(code))}
    return row(pos_code, True), row(neg_code, False)


def test_diff_mask_respects_comment_free_spans_and_context():
    base = list(range(200, 220))  # 20 code tokens
    neg = list(base)
    neg[4], neg[15] = 1, 2  # two substitutions: positive tokens 4 and 15 diverge
    p, n = _pair(base, neg)
    a, b = p["code_span"]
    # comment-free spans exclude code tokens [12, 20) (a trailing comment) -> the second edit and its context are out
    p["nc_spans"] = [(a, a + 12)]
    m, info = B.diff_mask(DD, p, n, ctx=2)
    assert m.shape == (len(p["input_ids"]) - p["loss_start"],)
    assert set(np.flatnonzero(m)) == {a + 4, a + 5, a + 6}, np.flatnonzero(m)  # edit + 2 right context, inside nc
    assert info["m_size"] == 3 and info["diff_tokens"] == 6 and info["ops"] == 2
    assert not m[:a].any() and not m[b:].any()  # never prose or EOS
    # with both spans comment-free the second edit counts too
    p["nc_spans"] = [(a, b)]
    m2, info2 = B.diff_mask(DD, p, n, ctx=2)
    assert set(np.flatnonzero(m2)) == {a + 4, a + 5, a + 6, a + 15, a + 16, a + 17} and info2["m_size"] == 6


def test_empty_mask_refused_identical_or_comment_only_diff():
    base = list(range(300, 320))
    p, n = _pair(base, base)
    p["nc_spans"] = [p["code_span"]]
    m, info = B.diff_mask(DD, p, n, ctx=10)
    assert info["m_size"] == 0
    with pytest.raises(ValueError):
        B.sft_diff_scale(m)
    neg = list(base)
    neg[18] = 7  # a diff only inside the comment region [16, 20)
    p, n = _pair(base, neg)
    a, b = p["code_span"]
    p["nc_spans"] = [(a, a + 16)]
    m, info = B.diff_mask(DD, p, n, ctx=10)
    assert info["m_size"] == 0 and info["diff_tokens"] == 2


# ------------------------------------------------------------------------------------------------ PREREG / args
def _argv(**over):
    base = {"--pack": "p", "--entries": "e", "--data": "d", "--arm": "B20-39-Q", "--data-sha": "x",
            "--train-bindings": "b", "--heldout-data": "h", "--heldout-groups": "g", "--base-identity": "i",
            "--out": "o", "--lr": "1e-4"}
    base.update(over)
    return [t for k, v in base.items() for t in (k, v) if v is not None]


def test_prereg_constants_and_argument_checks():
    assert B.PREREG["rank"] == 64 and B.PREREG["alpha"] == 128.0 and B.PREREG["groups_per_step"] == 4
    assert B.PREREG["rows_per_pass"] == 2 and B.PREREG["data_seed"] == 1031 and B.PREREG["seed"] == 1031
    assert B.PREREG["steps"] == 224 and B.PREREG["ckpt_steps"] == (56, 112, 168, 224) and B.PREREG["judged"] == 112  # PLAN_B20 s14.1 (REVIEW2 F1): this test had frozen the stale 224
    assert B.PREREG["layers"] == [21, 39] and B.PREREG["boundary"] == 20 and B.PREREG["frozen_spec_layers"] == [20]
    assert B.PREREG["sites"].split(",") == ["wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w2", "w3"]
    assert B.PREREG["ctx_train"] == 10 and B.PREREG["ctx_read"] == 5 and B.PREREG["pilot_steps"] == 16
    spec = B.model_spec()
    assert list(spec["layers"]) == list(range(21, 40)) and spec["boundary"] == 20 and spec["frozen_spec_layers"] == (20,)
    assert B.check_prereg(B.parse_args(_argv())) == (224, (56, 112, 168, 224), 112, "FULL")  # s14.1: judged 112
    assert B.check_prereg(B.parse_args(_argv(**{"--lr": "3e-4"})))[0] == 224
    assert B.check_prereg(B.parse_args(_argv() + ["--pilot"])) == (16, (16,), 16, "PILOT")
    assert B.check_prereg(B.parse_args(_argv() + ["--smoke", "--max-steps", "1"])) == (1, (), 1, "SMOKE")
    with pytest.raises(SystemExit):
        B.check_prereg(B.parse_args(_argv(**{"--lr": "2e-4"})))
    with pytest.raises(SystemExit):
        B.check_prereg(B.parse_args(_argv() + ["--max-steps", "1"]))
    with pytest.raises(SystemExit):
        B.check_prereg(B.parse_args(_argv() + ["--smoke-groups", "2"]))
    with pytest.raises(SystemExit):
        B.check_prereg(B.parse_args(_argv() + ["--smoke", "--pilot"]))
    with pytest.raises(SystemExit):
        B.parse_args(_argv(**{"--lr": None}))
    with pytest.raises(SystemExit):
        B.load_ddiff("/nonexistent/ddiff_probe.py")
    assert B._Args.objective == "sft_diff" and B._Args.rank == 64


# ------------------------------------------------------------------------------------------------ loader
def _write_groups(tmp, pairs, meta_over=None, drop=(), second_neg=False):
    rows, meta = [], []
    for k, (p, n, strat) in enumerate(pairs):
        a, b = p["code_span"]
        rows.append({"input_ids": p["input_ids"], "loss_start": p["loss_start"]})
        mp = {"task": f"t{k}", "group": k, "role": "pos", "weight": 1.0, "tokens": len(p["input_ids"]) - p["loss_start"],
              "code_span": [a, b], "code_spans_nocomment": [[a, b]], "stratum": strat, "format_clean": True}
        rows.append({"input_ids": n["input_ids"], "loss_start": n["loss_start"]})
        mn = {"task": f"t{k}", "group": k, "role": "neg", "weight": -1.0, "tokens": len(n["input_ids"]) - n["loss_start"],
              "code_span": list(n["code_span"]), "neg_class": "compile_error" if k % 2 else "incorrect", "format_clean": True}
        meta += [mp, mn]
        if second_neg and k == 0:  # a second negative in group 0 (round-0 format allows 1-3; B20 wants exactly one)
            ids = list(n["input_ids"])
            ids[-1] = 8
            rows.append({"input_ids": ids, "loss_start": n["loss_start"]})
            meta.append(dict(mn))
    for i, over in (meta_over or {}).items():
        meta[i].update(over)
        for key in [k for k, v in over.items() if v is None]:
            del meta[i][key]
    path = tmp / "b20.rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(path) + ".meta.json").write_text(json.dumps(meta))
    idx = {T.tokens_hex(r["input_ids"][:-1]): Path(f"/entries/{i}") for i, r in enumerate(rows) if i not in drop}
    return path, idx


def _pairs(n=3):
    out = []
    for k in range(n):
        base = list(range(400 + 40 * k, 420 + 40 * k))
        neg = list(base)
        neg[5 + k] = 9
        p, q = _pair(base, neg)
        out.append((p, q, "compile" if k % 2 else "numeric"))
    return out


def test_loader_tiny_group_file_with_fake_entry_index(tmp_path):
    path, idx = _write_groups(tmp_path, _pairs())
    groups, sha, strata = B.load_b20_groups(path, idx, 8192, DD)
    assert len(groups) == 3 and all(len(g) == 2 for g in groups) and len(sha) == 64
    assert strata == {"numeric": 2, "compile": 1}
    for k, g in enumerate(groups):
        p, n = g
        assert p["role"] == "pos" and n["role"] == "neg" and p["entry"] == Path(f"/entries/{2 * k}")
        assert p["stratum"] in ("numeric", "compile") and n["neg_class"] in ("incorrect", "compile_error")
        assert p["mask"].dtype == bool and p["mask"].shape == (len(p["input_ids"]) - p["loss_start"],)
        a = p["code_span"][0]
        assert set(np.flatnonzero(p["mask"])) == set(range(a + 5 + k, a + 5 + k + 11))  # edit + 10 right context
        assert p["mask_info"]["m_size"] == 11
        w = B.sft_diff_scale(p["mask"])(None)
        assert np.all(w[p["mask"]] == np.float32(1 / 11)) and np.all(w[~p["mask"]] == 0)
    # a training subset of a tiny set is the whole set, in a fixed order
    assert [g[0]["group"] for g in B.train_subset(groups)] == [0, 1, 2]


def test_loader_refusals(tmp_path):
    pairs = _pairs()
    # missing prefix entry
    path, idx = _write_groups(tmp_path, pairs, drop=(1,))
    with pytest.raises(SystemExit):
        B.load_b20_groups(path, idx, 8192, DD)
    # missing stratum / missing code_spans_nocomment / missing neg_class
    for over in ({0: {"stratum": None}}, {0: {"code_spans_nocomment": None}}, {1: {"neg_class": None}}):
        path, idx = _write_groups(tmp_path, pairs, meta_over=over)
        with pytest.raises(SystemExit):
            B.load_b20_groups(path, idx, 8192, DD)
    # comment-free span outside code_span
    path, idx = _write_groups(tmp_path, pairs, meta_over={0: {"code_spans_nocomment": [[0, 4]]}})
    with pytest.raises(SystemExit):
        B.load_b20_groups(path, idx, 8192, DD)
    # empty M: the diff falls in the comment region
    a, b = pairs[0][0]["code_span"]
    path, idx = _write_groups(tmp_path, pairs, meta_over={0: {"code_spans_nocomment": [[a + 16, b]]}})
    with pytest.raises(SystemExit, match="EMPTY diff mask"):
        B.load_b20_groups(path, idx, 8192, DD)
    # two negatives in one group (round-0 format allows it; B20 does not)
    path, idx = _write_groups(tmp_path, pairs, second_neg=True)
    with pytest.raises(SystemExit, match="exactly one"):
        B.load_b20_groups(path, idx, 8192, DD)
    # row cap
    path, idx = _write_groups(tmp_path, pairs)
    with pytest.raises(SystemExit):
        B.load_b20_groups(path, idx, 10, DD)


# ------------------------------------------------------------------------------------------------ entries / Model
def _entry(tmp, s, ratio=2, hd=16, idd=8, cand_cols=0):
    g = np.random.default_rng(s)
    c = s // ratio
    arrs = {"h": mx.array(g.standard_normal((1, s, 4, 8)).astype(np.float32)).astype(mx.bfloat16),
            "pre": mx.array(g.standard_normal((1, s, 4)).astype(np.float32)),
            "kv0": mx.array(g.standard_normal((1, c, hd)).astype(np.float32)).astype(mx.bfloat16),
            "kv1": mx.array(g.standard_normal((1, c, idd)).astype(np.float32)).astype(mx.bfloat16),
            "kv2": mx.zeros((1, s, 0), dtype=mx.int32),
            "kv3": mx.zeros((1, 0, 0), dtype=mx.uint8) if cand_cols == 0 else mx.zeros((1, s, cand_cols), dtype=mx.uint8)}
    d = tmp / f"entry{s}"
    d.mkdir()
    mx.save_safetensors(str(d / "state.safetensors"), arrs)
    return d


def test_load_entry_boundary20_shapes(tmp_path):
    d = _entry(tmp_path, 10)
    h, pre, st = T.load_entry(d, 7, kv_ratio=2)  # a 7-position prefix sees 3 ratio-2 rows
    assert h.shape == (7, 4, 8) and pre.shape == (7, 4) and pre.dtype == mx.float32
    assert st["shared_kv"][0].shape == (3, 16) and st["index_keys"][0].shape == (3, 8)
    assert st["candidates"][0].shape == (7, 0) and st["selected"][0].shape == (7, 0)
    h, pre, st = T.load_entry(d, kv_ratio=2)  # full entry
    assert h.shape[0] == 10 and st["shared_kv"][0].shape == (5, 16)
    h, pre, st = T.load_entry(d, 10)  # the round-1 default (ratio 1) still reads kv0 as-is
    assert st["shared_kv"][0].shape == (5, 16)
    d2 = _entry(tmp_path, 8, cand_cols=3)
    _, _, st = T.load_entry(d2, 6, kv_ratio=2)
    assert st["candidates"][0].shape == (6, 3)
    with pytest.raises(ValueError):
        T.load_entry(d, 11, kv_ratio=2)
    with pytest.raises(ValueError):
        T.load_entry(d, 4, kv_ratio=0)


CFG = {"compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0], "kv_source_layer_ids": [2, 8, 14, 20],
       "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36], "candidate_source_layer_id": 20,
       "engram_layer_ids": [1, 14], "head_dim": 16, "index_head_dim": 8}


def test_spec_chain_validation():
    assert T.spec_chain(CFG, T.LAYERS, 36, ()) == {"kv_ratio": 1, "spec_kv_ratio": 1, "spec_kv_source": None}
    assert T.spec_chain(CFG, range(21, 40), 20, (20,)) == {"kv_ratio": 2, "spec_kv_ratio": 1, "spec_kv_source": 20}
    for args in ((range(20, 40), 20, ()), (range(21, 40), 20, ()), (range(21, 40), 21, (20,)),
                 (range(15, 40), 14, (14,)), (range(36, 40), 20, (20,)), (range(16, 40), 15, (15,)), ((39, 38), 36, ())):
        with pytest.raises(ValueError):
            T.spec_chain(CFG, *args)


def _bare_model(spec_layers=(20,)):
    m = T.Model.__new__(T.Model)
    m.cfg, m.layers, m.boundary, m.kv_ratio = CFG, tuple(range(21, 40)), 20, 2
    m.spec_layers, m.spec_weights, m.spec_kv_source = tuple(spec_layers), {L: f"W{L}" for L in spec_layers}, 20
    return m


def test_model_load_row_runs_spec_layer_per_row_and_overwrites_state(tmp_path, monkeypatch):
    import exl3_mlx.prefix.layers as PL
    calls = []

    def stub(W, hs, pres, states, engram_rows=None):
        assert engram_rows is None and len(hs) == len(pres) == len(states) == 1
        st, n = states[0], hs[0].shape[0]
        calls.append((W, n, st["shared_kv"].shape, st["selected"].shape, st["candidates"].shape))
        st["shared_kv"] = mx.ones((n, CFG["head_dim"]), dtype=mx.bfloat16)  # layer 20 writes ratio-1 kv
        st["index_keys"] = mx.ones((n, CFG["index_head_dim"]), dtype=mx.bfloat16)
        st["selected"] = mx.zeros((n, 4), dtype=mx.int32)
        st["candidates"] = mx.ones((n, 2), dtype=mx.uint8)
        return [hs[0] + 1], [pres[0] * 2], [mx.zeros((n, 2), dtype=mx.int32)]
    monkeypatch.setattr(PL, "prefix_layer_group", stub)
    with mx.stream(mx.cpu):
        m = _bare_model()
        d = _entry(tmp_path, 10)
        h0, pre0, st0 = T.load_entry(d, 9, kv_ratio=2)
        h, pre, st = m.load_row(d, 9)
        assert calls == [("W20", 9, (4, 16), (9, 0), (9, 0))]  # the entry's ratio-2 kv passed in as the initial state
        assert mx.array_equal(h, h0 + 1) and mx.array_equal(pre, pre0 * 2)
        assert st["shared_kv"][0].shape == (9, 16) and st["selected"][0].shape == (9, 4) and st["candidates"][0].shape == (9, 2)
        assert all(isinstance(v, list) and len(v) == 1 for v in st.values())
        rows = [{"entry": d, "input_ids": list(range(10))}, {"entry": d, "input_ids": list(range(8))}]
        hs, pres, state = m._load_rows(rows)
        assert [c[1] for c in calls[1:]] == [9, 7]  # per row, in order
        assert len(hs) == 2 and state["shared_kv"][1].shape == (7, 16) and state["selected"][0].shape == (9, 4)
        # the default model (no spec layers) is the round-1 loader
        m0 = _bare_model(())
        m0.kv_ratio = 1
        h, pre, st = m0.load_row(d, 9)
        assert len(calls) == 3 and st["shared_kv"][0].shape == (5, 16) and st["selected"][0].shape == (9, 0)


def test_model_refuses_a_spec_layer_that_does_not_write_the_state(tmp_path, monkeypatch):
    import exl3_mlx.prefix.layers as PL
    monkeypatch.setattr(PL, "prefix_layer_group", lambda W, hs, pres, states, engram_rows=None: (hs, pres, [None]))
    with mx.stream(mx.cpu):
        m = _bare_model()
        d = _entry(tmp_path, 10)
        with pytest.raises(ValueError, match="shared_kv"):
            m.load_row(d, 9)


# ------------------------------------------------------------------------------------------------ reads
def _ho_groups(n_tasks=4):
    groups = []
    for t in range(n_tasks):
        base = list(range(500 + 50 * t, 520 + 50 * t))
        neg = list(base)
        neg[6] = 3
        p, q = _pair(base, neg)
        p.update(i=2 * t, task=f"t{t}", role="pos", group=t)
        q.update(i=2 * t + 1, task=f"t{t}", role="neg", group=t, neg_class="incorrect" if t % 2 else "compile_error")
        groups.append([p, q])
    return groups


def test_heldout_and_train_reads(tmp_path):
    ho = _ho_groups()
    rows = [r for g in ho for r in g]
    ref = {B.R0.row_id(r): -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32) for r in rows}
    lps = {}
    for r in rows:
        lp = -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32)
        if r["role"] == "pos":
            a, b = r["code_span"]
            lp[a:b] += 0.1  # the adapter raises the positive's code span uniformly
        lps[B.R0.row_id(r)] = lp
    masks = DD.pair_masks(ho, 5)
    rd = B.heldout_read(ho, lps, ref, masks, DD, s_ho={"t0", "t1"})
    assert rd["heldout"]["D"] == pytest.approx(0.1, abs=1e-6) and rd["heldout"]["n_tasks"] == 4
    assert rd["heldout"]["p_signflip"] == pytest.approx(1 / 16)
    assert rd["ddiff"]["D_diff"] == pytest.approx(0.1, abs=1e-6) and rd["ddiff"]["pairs"] == 4
    assert rd["S_ho"]["n_tasks"] == 2 and rd["S_ho"]["D"] == pytest.approx(0.1, abs=1e-6)
    assert rd["style"]["dP_code"] == pytest.approx(0.1, abs=1e-6) and rd["style"]["dP_prose"] == 0.0
    assert rd["ddiff"]["pairs_incorrect"] == 2 and rd["ddiff"]["pairs_compile"] == 2
    z = B.heldout_read(ho, {k: v.copy() for k, v in ref.items()}, ref, masks, DD)
    assert z["heldout"]["D"] == 0.0 and z["ddiff"]["D_diff"] == 0.0 and all(r["c"] == 0.0 and r["c_full"] == 0.0 for r in z["rows"])
    # train readouts on the same groups as a "training subset": masks M from the ctx-10 diff
    for g in ho:
        g[0]["nc_spans"] = [g[0]["code_span"]]
        g[0]["mask"], g[0]["mask_info"] = B.diff_mask(DD, g[0], g[1], 10)
    tr = B.train_read(ho, lps, ref, masks, DD)
    assert tr["masked_nll"]["mean"] == pytest.approx(0.9, abs=1e-6) and tr["train_D"] == pytest.approx(0.1, abs=1e-6)
    assert tr["train_D_diff"] == pytest.approx(0.1, abs=1e-6)
    assert B.dose_zone(0.004) == "UNDOSED" and B.dose_zone(0.01) == "U-DOSE" and B.dose_zone(0.03) == "DOSED"
    assert B.dose_zone(float("nan")) == "unmeasurable"


class _FakeModel:
    def __init__(self):
        self.single = 0

    def logprob(self, row, lora, scale):
        self.single += 1
        return -np.ones(len(row["input_ids"]) - row["loss_start"], np.float32) * (1 + scale)

    def _comp_for(self, lora, scale):  # compwkv patch: the Reader asks the model for its comp_wkv pair
        return None

    def load_row(self, d, n, comp=None):
        raise AssertionError("not used by the fake batched path")


def test_reader_parity_fallback_and_reference_cache(tmp_path):
    rows = [r for g in _ho_groups(3) for r in g]
    for r in rows:
        r["entry"] = tmp_path / f"e{r['i']}"
    logs = []
    good = type("DD", (), {"logprobs_batched": staticmethod(
        lambda T_, model, chunk, lora, scale: [model.logprob(r, lora, scale) for r in chunk])})
    bad = type("DD", (), {"logprobs_batched": staticmethod(
        lambda T_, model, chunk, lora, scale: [model.logprob(r, lora, scale) + 1e-3 for r in chunk])})
    m = _FakeModel()
    rd = B.Reader(good, m, 2, logs.append)
    lps, mode = rd(rows, None, 2.0, "x")
    assert mode == "batched" and len(lps) == 6 and m.single == 2 + 6  # parity check (2) + the fake's own calls
    assert logs[0]["event"] == "batch_check" and logs[0]["ok"] and logs[-1]["mode"] == "batched"
    m = _FakeModel()
    rd = B.Reader(bad, m, 2, logs.append)
    lps, mode = rd(rows, None, 2.0, "y")
    assert mode == "single" and not [l for l in logs if l.get("pass") == "y" and l["event"] == "batch_check"][0]["ok"]
    assert all(np.all(v == -3.0) for v in lps.values())  # single-row values, not the perturbed batched ones
    # reference cache: scale 0 through the reader; a --ref-dir is reused only all-or-nothing with matching sidecars
    out = tmp_path / "run"
    out.mkdir()
    esha = {str(r["entry"]): f"sha{r['i']}" for r in rows}
    rd = B.Reader(good, _FakeModel(), 2, logs.append)
    ref, reused = B.reference_cache(rd, {"heldout": rows}, None, out, None, "chipX", esha)
    assert reused == {"heldout": False} and all(np.all(v == -1.0) for v in ref.values())
    side = json.loads((out / "ref" / f"{B.R0.row_id(rows[0])}.json").read_text())
    assert side["chip"] == "chipX" and side["reader"] == "batched" and side["batch"] == 2 and side["entry_sha256"] == "sha0"
    out2 = tmp_path / "run2"
    out2.mkdir()
    ref2, reused2 = B.reference_cache(rd, {"heldout": rows}, None, out2, out / "ref", "chipX", esha)
    assert reused2 == {"heldout": True}
    out3 = tmp_path / "run3"
    out3.mkdir()
    _, reused3 = B.reference_cache(rd, {"heldout": rows}, None, out3, out / "ref", "chipY", esha)  # other chip
    assert reused3 == {"heldout": False}
    out4 = tmp_path / "run4"
    out4.mkdir()
    _, reused4 = B.reference_cache(rd, {"heldout": rows[:4]}, None, out4, out / "ref", "chipX", esha)  # other list
    assert reused4 == {"heldout": False}
    (tmp_path / "run5").mkdir()
    with pytest.raises(SystemExit, match="fell back"):
        B.reference_cache(B.Reader(bad, _FakeModel(), 2, logs.append), {"heldout": rows}, None, tmp_path / "run5", None,
                          "chipX", esha)


# ------------------------------------------------------------------------------------------------ main() end to end
import zlib  # noqa: E402

SITES8 = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w3", "w2")
DIMS = {"wq_a": (8, 4), "wq_b": (4, 8), "wkv": (8, 4), "wo_b": (16, 8), "w1": (8, 6), "w3": (8, 6), "w2": (6, 8)}


class _Lin:
    def __init__(self, din, dout):
        self.m = np.zeros((din, dout))


class _W:
    def __init__(self):
        for k, (i, o) in DIMS.items():
            setattr(self, k, _Lin(i, o))
        self.wo_a = [_Lin(4, 2) for _ in range(8)]


class FakeB20:
    """A LoRA-like linear fake: logp = base_row + scale * u_row * sum_k <v_k, B_k> (B = 0 or scale 0 -> base exactly),
    so grads are dL/dB_k = -scale * (cot . u_row) * v_k. Records the role of every row it computes grads for."""
    calls, ctor = [], []

    def __init__(self, pack, layers=T.LAYERS, boundary=36, frozen_spec_layers=()):
        FakeB20.ctor.append((pack, tuple(layers), boundary, tuple(frozen_spec_layers)))
        self.layers, self.boundary, self.spec_layers = tuple(layers), boundary, tuple(frozen_spec_layers)
        self.kv_ratio, self.spec_kv_source = (2 if boundary == 20 else 1), (20 if frozen_spec_layers else None)
        self.cfg = {"rms_norm_eps": 1e-6}
        self.weights = {L: _W() for L in self.layers}
        self._v = {}

    def _feats(self, row, P):
        g = np.random.default_rng(int(B.R0.row_id(row)[:8], 16))
        n = len(row["input_ids"]) - row["loss_start"]
        base = (-1.5 + 0.3 * g.standard_normal(n)).astype(np.float32)
        u = g.standard_normal(n).astype(np.float32)
        for k in P:
            if k not in self._v:
                self._v[k] = (0.05 * np.random.default_rng(zlib.crc32(k.encode())).standard_normal(P[k].shape)).astype(np.float32)
        return base, u

    def logprob(self, row, lora, scale):
        P = T.lora_to_tensors(lora)
        base, u = self._feats(row, P)
        s = sum(float(np.sum(self._v[k] * P[k])) for k in P if k.endswith("lora_b"))
        return (base + np.float32(scale) * u * np.float32(s)).astype(np.float32)

    def row_grads(self, row, lora, scale, fn):
        logp = self.logprob(row, lora, scale)
        P = T.lora_to_tensors(lora)
        _, u = self._feats(row, P)
        cot = np.asarray(fn(-logp), np.float32)
        cu = float(np.dot(cot.astype(np.float64), u.astype(np.float64)))
        g = {k: (-np.float32(scale) * np.float32(cu) * self._v[k]).astype(np.float32) if k.endswith("lora_b")
             else np.zeros(P[k].shape, np.float32) for k in P}
        FakeB20.calls.append(row["role"])
        sites = tuple(x for x in SITES8 if x in lora[self.layers[0]])  # the adapter's own sites (RT1-P: 3)
        return T.tensors_to_lora(g, self.layers, sites), {"logp": logp, "nll_sum": float(-logp.sum()), "cot": cot,
                                                            "route_flips_recompute": 0}

    def rows_grads(self, rows, lora, scale, fns):
        return [self.row_grads(r, lora, scale, f) for r, f in zip(rows, fns)]

    def _comp_for(self, lora, scale):
        return None

    def load_row(self, entry, n, comp=None):
        raise AssertionError("the fake never loads entries (the batched shim calls logprob)")


def _entry_dir(d, ids, boundary=20, binding="b" * 64):
    d.mkdir(parents=True)
    st = d / "state.safetensors"
    st.write_bytes(bytes([x % 256 for x in ids[:16]]))
    n = len(ids) - 1
    (d / "entry.json").write_text(json.dumps({
        "format": "exl3-frozen-prefix-disk-v1", "boundary": boundary, "producer": "dsv41-cpu", "binding_sha256": binding,
        "producer_class": "dsv41-cpu/fake", "host_id": "fake", "sha256": T.file_sha256(st), "file_bytes": st.stat().st_size,
        "tensors": {"h": {"shape": [1, n, 4, 5120]}}, "key": {"tokens_hex": T.tokens_hex(ids[:-1]), "shape": [1, n]}}))


def _groups_file(tmp, name, n_groups, task_prefix, counter, ents, boundary=20, training=True):
    rows, meta = [], []
    for k in range(n_groups):
        base_tok = 2000 + 100 * counter[0]
        counter[0] += 1
        code = list(range(base_tok + 20, base_tok + 40))
        neg = list(code)
        neg[5 + k % 7] = 3
        p, q = _pair(code, neg)
        p["input_ids"][:6] = list(range(base_tok, base_tok + 6))
        q["input_ids"][:6] = list(range(base_tok + 6, base_tok + 12))
        a, b = p["code_span"]
        for r, m in ((p, {"role": "pos", "weight": 1.0, "code_spans_nocomment": [[a, b]], "stratum": "numeric" if k % 2 else "compile"}),
                     (q, {"role": "neg", "weight": -1.0, "neg_class": "incorrect" if k % 2 else "compile_error"})):
            rows.append({"input_ids": r["input_ids"], "loss_start": r["loss_start"]})
            m.update(task=f"{task_prefix}{k}", group=k, tokens=len(r["input_ids"]) - r["loss_start"],
                     code_span=list(r["code_span"]), format_clean=True)
            if not training:
                m.pop("code_spans_nocomment", None)
                m.pop("stratum", None)
            meta.append(m)
            _entry_dir(ents / f"e{counter[0]}_{len(rows)}", r["input_ids"], boundary)
    path = tmp / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(path) + ".meta.json").write_text(json.dumps(meta))
    return path, meta


def _setup(tmp, boundary=20, n_train=6, n_ho=40):
    ents = tmp / "entries"
    counter = [0]
    data, _ = _groups_file(tmp, "b20.rows.jsonl", n_train, "tr", counter, ents, boundary)
    ho, hmeta = _groups_file(tmp, "round0.rows.jsonl", n_ho, "ho", counter, ents, boundary, training=False)
    (tmp / "ho-groups.txt").write_text("# gid\ttask\n" + "".join(f"{m['group']}\t{m['task']}\n" for m in hmeta if m["role"] == "pos"))
    (tmp / "S_ho.json").write_text(json.dumps({"S_ho": [f"ho{k}" for k in range(0, n_ho, 3)], "n": len(range(0, n_ho, 3))}))
    (tmp / "bind.json").write_text(json.dumps([{"producer": "dsv41-cpu", "binding_sha256": "b" * 64}]))
    (tmp / "base.json").write_text(json.dumps({"base_identity": {"fake": True}}))
    import hashlib
    argv = ["--pack", str(tmp / "pack"), "--entries", str(ents), "--data", str(data), "--arm", "B20-TEST",
            "--data-sha", hashlib.sha256(data.read_bytes()).hexdigest(), "--train-bindings", str(tmp / "bind.json"),
            "--heldout-data", str(ho), "--heldout-groups", str(tmp / "ho-groups.txt"), "--s-ho", str(tmp / "S_ho.json"),
            "--base-identity", str(tmp / "base.json"), "--lr", "1e-4", "--no-power-check"]
    return argv


def _patch(mp):
    FakeB20.calls.clear()
    FakeB20.ctor.clear()
    mp.setattr(B.T, "Model", FakeB20)
    mp.setattr(B, "require_tier_a", lambda: {"fake": True})
    mp.setattr(B.benchlib, "environment", lambda tree: {"device": {"device_name": "fakechip"}})
    mp.setattr(B.mx, "set_cache_limit", lambda n: None)
    shim = {name: getattr(DD, name) for name in ("diff_masks", "pair_masks", "aggregate", "classic_D", "subset_rows")}
    shim["logprobs_batched"] = lambda T_, model, chunk, lora, scale: [model.logprob(r, lora, scale) for r in chunk]
    mp.setattr(B, "load_ddiff", lambda path: type("DDShim", (), {k: staticmethod(v) for k, v in shim.items()}))


def _log(out):
    return [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]


def test_main_pilot_end_to_end(tmp_path, monkeypatch):
    _patch(monkeypatch)
    out = tmp_path / "run"
    argv = _setup(tmp_path)
    B.main(argv + ["--out", str(out), "--pilot"])
    assert FakeB20.ctor == [(str(tmp_path / "pack"), tuple(range(21, 40)), 20, (20,))]
    run = json.loads((out / "run.json").read_text())
    assert run["mode"] == "PILOT" and run["steps_total"] == 16 and run["ckpt_steps"] == [16] and run["judged"] == 16
    assert run["model"] == {"layers": list(range(21, 40)), "boundary": 20, "frozen_spec_layers": [20], "kv_ratio": 2, "spec_kv_source": 20}
    assert run["init_sha256"] == T.file_sha256(out / "init.safetensors") and run["init"]["source"] == "fresh"
    assert run["groups"] == 6 and run["rows"] == 12 and run["masked_tokens_per_epoch"] == 65 and run["strata"] == {"compile": 3, "numeric": 3}
    assert run["heldout"]["groups_used"] == 40 and run["s_ho"]["n"] == 14 and run["ref_reused"] == {"heldout": False, "train_subset": False}
    assert run["reader"]["mode"] == "batched" and all(c["ok"] for c in run["reader"]["checks"])
    init = T.load_tensors(out / "init.safetensors")
    assert len(init) == 19 * (7 * 2 + 8 * 2) and all(not np.any(v) for k, v in init.items() if k.endswith("lora_b"))
    assert all(v.shape[1] == 64 for k, v in init.items() if k.endswith("lora_a"))
    rd0 = json.loads((out / "heldout-step-000000.json").read_text())
    assert rd0["heldout"]["D"] == 0.0 and rd0["ddiff"]["D_diff"] == 0.0 and rd0["S_ho"]["n_tasks"] == 14 and rd0["train"]["train_D_diff"] == 0.0
    assert rd0["heldout"]["n_tasks"] == 40 and rd0["ddiff"]["pairs"] == 40 and rd0["train"]["masked_nll"]["mean"] > 0
    rd = json.loads((out / "heldout-step-000016.json").read_text())
    assert rd["step"] == 16 and "masked_nll_drop" in rd["train"] and rd["train"]["dose_zone"] in ("UNDOSED", "U-DOSE", "DOSED")
    assert set(rd["ddiff"]) >= {"D_diff", "p_one_sided", "f_plus_diff", "D_diff_incorrect", "D_diff_compile"} and "task_corr_Ddiff_D" in rd
    steps = [e for e in _log(out) if e["event"] == "step"]
    assert len(steps) == 16 and all(k in steps[0] for k in ("loss", "grad_norm", "clip_scale", "masked_tokens", "rows", "t_step_s", "peak_gb"))
    assert all(e["rows"] == 4 and e["groups"] == 4 and e["masked_tokens"] in (43, 44) for e in steps[:1])  # 4 positives per step
    assert steps[1]["rows"] == 2 and steps[1]["epoch"] == 0 and steps[2]["epoch"] == 1  # 6 groups: 4 + 2, then the next epoch
    assert all(np.isfinite(e["loss"]) and e["grad_norm"] > 0 for e in steps)
    assert set(FakeB20.calls) == {"pos"} and len(FakeB20.calls) == 8 * 4 + 8 * 2  # negatives never forwarded; 6 groups / gps 4
    cfg = json.loads((out / "ckpt" / "step-000016" / "adapter" / "adapter_config.json").read_text())
    assert cfg["adapter_layers"] == list(range(21, 40)) and cfg["rank"] == 64 and cfg["alpha"] == 128.0 and len(cfg["targets"]) == 8
    assert cfg["training"]["objective"] == "sft_diff"
    assert (out / "JUDGED").read_text().strip().endswith("step-000016") and (out / "PILOT").exists()
    assert [e["event"] for e in _log(out)][-1] == "end"
    # the trained adapter moves the held-out and train reads away from zero
    assert rd["train"]["masked_nll_drop"] != 0.0 and rd["heldout"]["D"] != 0.0
    # a second run from the same init file reuses the draw and the references
    out2 = tmp_path / "run2"
    B.main(argv + ["--out", str(out2), "--smoke", "--max-steps", "1", "--init", str(out / "init.safetensors"),
                   "--ref-dir", str(out / "ref")])
    run2 = json.loads((out2 / "run.json").read_text())
    assert run2["init_sha256"] == run["init_sha256"] and run2["init"]["source"] == "file"
    assert run2["ref_reused"] == {"heldout": True, "train_subset": True} and run2["mode"] == "SMOKE" and (out2 / "SMOKE").exists()


def test_main_smoke_path_and_boundary_plumbing(tmp_path, monkeypatch):
    _patch(monkeypatch)
    out = tmp_path / "smoke"
    B.main(_setup(tmp_path, n_ho=5) + ["--out", str(out), "--smoke", "--max-steps", "1", "--smoke-groups", "2", "--smoke-heldout", "3"])
    run = json.loads((out / "run.json").read_text())
    assert run["mode"] == "SMOKE" and run["groups"] == 2 and run["heldout"]["groups_used"] == 3 and run["steps_total"] == 1
    assert len([e for e in _log(out) if e["event"] == "step"]) == 1 and (out / "heldout-step-000001.json").exists()
    # without --smoke the 40-group requirement holds
    with pytest.raises(SystemExit, match="held-out groups"):
        B.main(_setup(tmp_path / "b", n_ho=5) + ["--out", str(tmp_path / "b" / "run")])
    # boundary-36 entries are refused for the boundary-20 model (entry_receipt takes the model's boundary)
    with pytest.raises(ValueError, match="boundary 36 != .* / 20"):
        B.main(_setup(tmp_path / "c", boundary=36) + ["--out", str(tmp_path / "c" / "run"), "--pilot"])
    # a training task that is also held out is a leak
    argv = _setup(tmp_path / "d")
    (tmp_path / "d" / "ho-groups.txt").write_text("0\tho0\n")
    with pytest.raises(SystemExit):
        B.main(argv + ["--out", str(tmp_path / "d" / "run"), "--smoke", "--max-steps", "1", "--smoke-heldout", "1"])
