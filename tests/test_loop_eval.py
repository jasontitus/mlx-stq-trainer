"""CPU tests of tools/loop_eval.py's scoring on the synthetic looped model (test_loop._model): the scorer's per-item NLL
equals the trainer's log-probs (row_head_tokens) exactly; greedy 'exact' agrees with an independent full-logit argmax;
a choice item's prediction is the argmax over its candidates; the paired statistics and arm parsing."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import loop_eval as LE  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx.hc import final_collapse  # noqa: E402
from test_block_synthetic import D  # noqa: E402
from test_loop import V, _all_lora, _model  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _items():
    g = np.random.default_rng(11)
    out = []
    for i in range(4):
        s = 30 + 3 * i
        ids = [int(x) for x in g.integers(0, V, s + 1)]
        if i % 3 == 0:
            out.append({"id": f"ev{i}", "task": "mmlu", "kind": "choice", "input_ids": ids, "loss_start": s,
                        "candidates": [3, 4, 5, 6], "gold": int(ids[-1]) % 4})
        elif i % 3 == 1:
            out.append({"id": f"ev{i}", "task": "gsm8k_direct", "kind": "greedy", "input_ids": ids,
                        "loss_start": s - 3, "answer_tokens": 3})
        else:
            out.append({"id": f"ev{i}", "task": "nll", "kind": "nll", "input_ids": ids, "loss_start": s - 8})
    return out


@pytest.mark.parametrize("passes", [1, 2])
def test_scores_match_trainer_logprobs_and_argmax(passes):
    m = _model(passes=2)
    lora = _all_lora(m)
    m.set_loop(LP.init_loop(m.spec, lora, D))
    loop = m.loop
    loop["entry"][1]["gs"] = mx.full((4, D), 0.2, dtype=mx.float32)
    m.set_loop(loop)
    m.passes = passes
    items = _items()
    rows = [{"entry": 200 + k, "input_ids": it["input_ids"], "loss_start": it["loss_start"], "i": k}
            for k, it in enumerate(items)]
    hs, pres = m.final_states(rows, lora, 2.0)
    want = m.logprobs_batched(rows, lora, 2.0)
    for it, h, p, lp in zip(items, hs, pres, want):
        sc = LE.head_scores(m, h, p, it)
        assert sc["nll"] == pytest.approx(float(-np.asarray(lp, np.float64).mean()), rel=1e-6, abs=1e-6)
        hidden = final_collapse(h, p, m.norm, m.cfg["rms_norm_eps"])
        ls, s = it["loss_start"], len(it["input_ids"]) - 1
        logits = np.array((hidden[ls - 1:s].astype(mx.bfloat16) @ m.head.T).astype(mx.float32))
        if it["kind"] == "greedy":
            hit = logits.argmax(-1) == np.asarray(it["input_ids"][ls:])
            assert sc["exact"] == bool(hit.all()) and sc["answer_exact"] == bool(hit[:3].all())
        if it["kind"] == "choice":
            assert sc["pred"] == int(np.argmax(logits[0, it["candidates"]]))


def test_sign_test_and_summary():
    assert LE.sign_test_p(0, 0) == 1.0
    assert LE.sign_test_p(10, 0) == pytest.approx(2 / 2 ** 10)
    assert LE.sign_test_p(3, 3) == 1.0
    res = {"base": [{"id": "a", "task": "t", "kind": "choice", "correct": False, "nll": 1.0},
                    {"id": "b", "task": "t", "kind": "choice", "correct": True, "nll": 1.0}],
           "loop": [{"id": "a", "task": "t", "kind": "choice", "correct": True, "nll": 0.5},
                    {"id": "b", "task": "t", "kind": "choice", "correct": True, "nll": 0.8}]}
    s = LE.summarize(res, ["base", "loop"], None)
    assert s["arms"]["loop"]["t"]["acc"] == 1.0 and s["arms"]["base"]["t"]["acc"] == 0.5
    p = s["paired"]["loop_vs_base"]["t"]
    assert (p["wins"], p["losses"], p["nll_improved"]) == (1, 0, 2) and p["nll_delta"] == pytest.approx(-0.35)


def test_summary_pairs_by_item_position_when_ids_repeat():
    # the pilot's 32-row val reuses row ids across sources (direct and think rows share task "jackrong"): keyed by id,
    # 7 of 24 rows were dropped from the paired stats
    mk = lambda i, nll: {"id": i, "task": "t", "kind": "nll", "nll": nll}  # noqa: E731
    res = {"base": [mk("a", 1.0), mk("a", 1.0), mk("b", 1.0)], "loop": [mk("a", 0.5), mk("a", 1.5), mk("b", 0.7)]}
    p = LE.summarize(res, ["base", "loop"], None)["paired"]["loop_vs_base"]["t"]
    assert p["n"] == 3 and p["nll_improved"] == 2 and p["nll_delta"] == pytest.approx((-0.5 + 0.5 - 0.3) / 3)
    with pytest.raises(ValueError):
        LE.summarize({"base": res["base"], "loop": res["loop"][:2]}, ["base", "loop"], None)


def test_apply_fast_sets_the_combined_flags_and_spec_batch(monkeypatch):
    monkeypatch.delenv("EXL3_METAL_XRAY_FAST", raising=False)

    class M:
        fast_spec_batch = False
    m = M()
    try:
        got = LE.apply_fast(m, 6.0)
        assert m.fast_spec_batch is True
        assert got == {"prefetch": 4, "lazy_decode": True, "expert_f32": True, "expert_cache_gb": 6.0, "compile": True,
                       "spec_batch": True, "metal_xray": False}
        from exl3_mlx import stq_metal_xray
        installed = []
        monkeypatch.setattr(stq_metal_xray, "install", lambda: installed.append(1))
        monkeypatch.setenv("EXL3_METAL_XRAY_FAST", "1")
        got = LE.apply_fast(m, 6.0)
        assert installed == [1] and got["metal_xray"] is True and got["expert_f32"] is False
    finally:
        LE.block.set_fast()  # back to the defaults (OFF)
    assert LE.block.FAST == LE.block.FAST_DEFAULTS


def test_main_fast_runs_and_xray_results_are_cached_apart(tmp_path, monkeypatch):
    """main() with --fast on a stand-in model: it used to stop on a NameError after the model had loaded."""
    entry = tmp_path / "e" / "x"
    entry.mkdir(parents=True)
    (entry / "entry.json").write_text(json.dumps({"key": {"tokens_hex": LE.T.tokens_hex([1, 2])}}))
    (tmp_path / "items.jsonl").write_text(json.dumps({"id": "a", "task": "t", "kind": "nll", "input_ids": [1, 2, 3],
                                                      "loss_start": 1}) + "\n")
    from exl3_mlx import stq_metal_xray
    monkeypatch.setattr(stq_metal_xray, "install", lambda: True)
    monkeypatch.setattr(LE.LP, "LoopModel", lambda *a, **k: type("M", (), {"fast_spec_batch": False})())
    ran = []
    monkeypatch.setattr(LE, "run_arm", lambda *a, **k: ran.append(1) or [{"id": "a", "task": "t", "kind": "nll",
                                                                         "nll": 1.0}])
    args = ["--pack", "p", "--entries", str(tmp_path / "e"), "--items", str(tmp_path / "items.jsonl"), "--out",
            str(tmp_path / "o"), "--arm", "base=base"]
    monkeypatch.setattr(sys, "argv", ["loop_eval.py", *args, "--fast"])
    try:
        for env, runs in (("0", 1), ("0", 1), ("1", 2), ("1", 2)):  # each kernel set reuses only its own results
            monkeypatch.setenv("EXL3_METAL_XRAY_FAST", env)
            LE.main()
            assert len(ran) == runs
    finally:
        LE.block.set_fast()


def test_results_of_another_base_model_are_not_reused(tmp_path, monkeypatch):
    entry = tmp_path / "e" / "x"
    entry.mkdir(parents=True)
    (entry / "entry.json").write_text(json.dumps({"key": {"tokens_hex": LE.T.tokens_hex([1, 2])}}))
    (tmp_path / "items.jsonl").write_text(json.dumps({"id": "a", "task": "t", "kind": "nll", "input_ids": [1, 2, 3],
                                                      "loss_start": 1}) + "\n")
    for pack, index in (("stq", "1"), ("mxfp4", "2")):
        (tmp_path / pack).mkdir()
        (tmp_path / pack / "config.json").write_text("{}")
        (tmp_path / pack / "model.safetensors.index.json").write_text(index)
    monkeypatch.setattr(LE.LP, "LoopModel", lambda *a, **k: object())
    ran = []
    monkeypatch.setattr(LE, "run_arm", lambda *a, **k: ran.append(1) or [{"id": "a", "task": "t", "kind": "nll",
                                                                         "nll": float(len(ran))}])
    for pack, qmm, runs in (("stq", "", 1), ("stq", "", 1), ("mxfp4", "", 2), ("mxfp4", "affine4", 3),
                            ("mxfp4", "affine4", 3)):
        monkeypatch.setenv("EXL3_QMM_MOE", qmm)
        monkeypatch.setattr(sys, "argv", ["loop_eval.py", "--pack", str(tmp_path / pack), "--entries", str(tmp_path / "e"),
                                          "--items", str(tmp_path / "items.jsonl"), "--out", str(tmp_path / "o"),
                                          "--arm", "base=base"])
        LE.main()
        summary = json.loads((tmp_path / "o" / "summary.json").read_text())
        assert len(ran) == runs and summary["arms"]["base"]["t"]["nll"] == runs
        assert summary["base"]["pack"] == str(tmp_path / pack) and summary["base"]["qmm_moe"] == qmm
        if len(ran) == 1:
            first = [(tmp_path / "o" / f"results-base.{x}").read_text() for x in ("jsonl", "meta.json")]
        elif len(ran) == 2:  # replaced, not lost
            assert [next((tmp_path / "o").glob(f"results-base.{x}.*.old")).read_text()
                    for x in ("jsonl", "meta.json")] == first


def test_parse_arm():
    assert LE.parse_arm("b=base") == {"name": "b", "kind": "base"}
    assert LE.parse_arm("l=loop:runs/x/ckpt/step-000112@3")["T"] == 3
    assert LE.parse_arm("c=adapter:runs/y")["T"] is None
    with pytest.raises(SystemExit):
        LE.parse_arm("nope")


def test_parse_arm_loop0():
    a = LE.parse_arm("z=loop0:runs/x/ckpt/step-000300@2")
    assert a["kind"] == "loop0" and a["T"] == 2


def test_parse_arm_loopcd():
    a = LE.parse_arm("c=loopcd:runs/x/ckpt/step-000300@3:0.15")
    assert (a["kind"], a["path"], a["T"], a["omega"], a["ref"]) == ("loopcd", "runs/x/ckpt/step-000300", 3, 0.15, "prev")
    assert LE.parse_arm("c=loopcd:runs/x@2:0.25:first")["ref"] == "first"
    for bad in ("c=loopcd:runs/x", "c=loopcd:runs/x@2", "c=loopcd:runs/x@1:0.25", "c=loopcd:runs/x@2:-0.1",
                "c=loopcd:runs/x@2:0.25:last", "c=loopcd:runs/x@2:nan", "c=loopcd:runs/x@2:0.25:prev:x"):
        with pytest.raises(SystemExit):
            LE.parse_arm(bad)


def _stem_ckpt(tmp_path, passes=2):
    """A stem checkpoint with open gates (its passes differ) and nonzero core / coda LoRA, as the SFT run saves it."""
    from test_loop_stem import _open
    m = _model(core=(22, 24), passes=passes, mode="stem")
    loop = _open(m.new_loop(), np.random.default_rng(4))
    d = tmp_path / "ckpt" / "step-000010"
    LP.save_loop(d / "loop", m.spec, loop, training={"step": 10, "cfg": {"scale": 2.0}})
    return m, d


def _arm_scores(m, spec, items, rows):
    return LE.run_arm(m, LE.parse_arm(spec), items, rows, 2, lambda rec: None)


def test_an_adapter_arm_beside_a_stem_loop_arm_is_scored_with_its_lora(tmp_path, monkeypatch):
    m, d = _stem_ckpt(tmp_path)
    tied = _model(core=(22, 24))  # the same weights, without a stem arm
    lora = _all_lora(tied)
    monkeypatch.setattr(LE, "load_adapter", lambda path, layers: (lora, 2.0, {}))
    items = _items()
    rows = [{"entry": 300 + k, "input_ids": it["input_ids"], "loss_start": it["loss_start"], "i": k}
            for k, it in enumerate(items)]
    want = _arm_scores(tied, "b20=adapter:x", items, rows)
    assert want != _arm_scores(tied, "base=base", items, rows)
    assert _arm_scores(m, "b20=adapter:x", items, rows) == want  # the model has the stem arm's spec
    loop = _arm_scores(m, f"l=loop:{d}", items, rows)
    assert _arm_scores(m, "b20=adapter:x", items, rows) == want  # and after a stem arm
    assert _arm_scores(m, f"l=loop:{d}", items, rows) == loop


def test_an_arm_is_scored_with_the_lora_rounding_it_was_trained_with(tmp_path):
    m, d = _stem_ckpt(tmp_path)
    items = _items()
    rows = [{"entry": 300 + k, "input_ids": it["input_ids"], "loss_start": it["loss_start"], "i": k}
            for k, it in enumerate(items)]
    arm = LE.parse_arm(f"l=loop:{d}")
    plain, ident = _arm_scores(m, f"l=loop:{d}", items, rows), LE.arm_identity(arm, "i")
    f = d / "loop" / "loop_config.json"
    cfg = json.loads(f.read_text())
    try:
        cfg["training"]["cfg"]["lora_round"] = "sushi"
        f.write_text(json.dumps(cfg))
        rounded = _arm_scores(m, f"l=loop:{d}", items, rows)
        assert LE.block.LORA_ROUND == ["sushi"] and rounded != plain and LE.arm_identity(arm, "i") != ident
        _arm_scores(m, "base=base", items, rows)
        assert LE.block.LORA_ROUND == ["trainer"]
        cfg["training"]["cfg"]["lora_round"] = ""  # a run without --lora-round
        f.write_text(json.dumps(cfg))
        assert _arm_scores(m, f"l=loop:{d}", items, rows) == plain and LE.arm_identity(arm, "i") == ident
    finally:
        LE.block.set_lora_round()
    b20 = tmp_path / "step-000002"
    (b20 / "adapter").mkdir(parents=True)
    assert LE.arm_lora_round(LE.parse_arm(f"b=adapter:{b20}")) == "trainer"
    (b20 / "state.json").write_text('{"lora_round": "sushi"}')
    for path in (b20, b20 / "adapter"):
        assert LE.arm_lora_round(LE.parse_arm(f"b=adapter:{path}")) == "sushi"


def test_loopcd_arm_at_omega_0_is_the_loop_arm_bit_for_bit_and_moves_the_scores_above(tmp_path):
    m, d = _stem_ckpt(tmp_path)
    items = _items()
    rows = [{"entry": 300 + k, "input_ids": it["input_ids"], "loss_start": it["loss_start"], "i": k}
            for k, it in enumerate(items)]
    for t in (2, 3):
        plain = _arm_scores(m, f"l=loop:{d}@{t}", items, rows)
        for ref in ("first", "prev"):
            assert _arm_scores(m, f"c=loopcd:{d}@{t}:0:{ref}", items, rows) == plain
        moved = {ref: _arm_scores(m, f"c=loopcd:{d}@{t}:0.25:{ref}", items, rows) for ref in ("first", "prev")}
        for ref, res in moved.items():
            assert all(r["nll"] != p["nll"] for r, p in zip(res, plain)), (t, ref)
        # T = 2: the pass before the last is the first; T = 3: they differ
        assert (moved["first"] == moved["prev"]) == (t == 2)
        # the next arm of another kind runs without LoopCD again
        assert _arm_scores(m, f"l=loop:{d}@{t}", items, rows) == plain


def test_loop_cd_keeps_each_token_and_stream_rms_and_is_the_last_pass_at_omega_0():
    g = np.random.default_rng(3)
    final = mx.array((g.standard_normal((7, 4, D)) * g.uniform(0.5, 3.0, (7, 4, 1))).astype(np.float32))
    ref = final + mx.array((0.3 * g.standard_normal((7, 4, D))).astype(np.float32))
    rms = lambda x: np.sqrt(np.mean(np.asarray(x, np.float64) ** 2, axis=-1))  # noqa: E731
    out = LP.loop_cd(final, ref, 0.25)
    np.testing.assert_allclose(rms(out), rms(final), rtol=1e-5)
    h = np.asarray(final, np.float64) + 0.25 * (np.asarray(final, np.float64) - np.asarray(ref, np.float64))
    np.testing.assert_allclose(np.asarray(out, np.float64), h * (rms(final) / rms(h))[..., None], rtol=1e-4, atol=1e-6)
    assert mx.array_equal(LP.loop_cd(final, ref, 0.0), final).item()
    fb, rb = final.astype(mx.bfloat16), ref.astype(mx.bfloat16)
    ob = LP.loop_cd(fb, rb, 0.25)
    assert ob.dtype == mx.bfloat16
    np.testing.assert_allclose(rms(ob.astype(mx.float32)), rms(fb.astype(mx.float32)), rtol=1e-2)
    np.testing.assert_allclose(rms(LP.rms_match(mx.array(h.astype(np.float32)), final)), rms(final), rtol=1e-5)
    assert LP.loop_cd_pass(0.25, "first", 3) == 0 and LP.loop_cd_pass(0.15, "prev", 3) == 1
    assert LP.loop_cd_pass(0.0, "prev", 3) is None and LP.loop_cd_pass(0.25, "prev", 1) is None
    with pytest.raises(ValueError):
        LP.loop_cd_pass(0.25, "last", 2)


def test_loop_model_loop_cd_is_forward_only():
    m = _model(passes=2)
    lora = _all_lora(m)
    m.set_loop(LP.init_loop(m.spec, lora, D))
    loop = m.loop
    loop["entry"][1]["gs"] = mx.full((4, D), 0.2, dtype=mx.float32)
    m.set_loop(loop)
    rows = [{"entry": 500 + k, "input_ids": list(range(20 + k)), "loss_start": 5, "i": k} for k in range(2)]
    def train_chain():  # the forward rows_grads runs (keep=True)
        return m._forward_rows(*m._load_rows(rows, None), lora, 2.0, True)[0]

    plain, kept = m.final_states(rows, lora, 2.0), train_chain()
    m.loop_cd_omega = 0.25
    cd = m.final_states(rows, lora, 2.0)
    assert not any(mx.array_equal(a, b).item() for a, b in zip(cd[0], plain[0]))
    assert all(mx.array_equal(a, b).item() for a, b in zip(train_chain(), kept))  # training never takes it
    m.loop_cd_omega = 0.0
    again = m.final_states(rows, lora, 2.0)
    assert all(mx.array_equal(a, b).item() for a, b in zip(again[0], plain[0]))


def _entries(root, producer, shas):
    out = []
    for k, sha in enumerate(shas):
        d = root / producer / f"e{k:03d}"
        d.mkdir(parents=True)
        (d / "entry.json").write_text(json.dumps({"sha256": sha, "producer": producer, "key": {"tokens_hex": str(k)}}))
        out.append({"entry": d, "input_ids": [1, 2, 3], "loss_start": 1, "i": k})
    return out


def test_arm_identity_takes_the_entries_and_a_cache_from_other_entries_is_recomputed(tmp_path):
    cpu_rows = _entries(tmp_path / "cpu", "dsv41-cpu", ["aa", "bb", "cc"])
    gpu_rows = _entries(tmp_path / "gpu", "mlx-stq", ["a1", "b1", "c1"])  # the same rows, GPU-produced states
    dc, mix_c = LE.entries_identity(cpu_rows)
    dg, mix_g = LE.entries_identity(gpu_rows)
    assert dc != dg and mix_c == {"dsv41-cpu": 3} and mix_g == {"mlx-stq": 3}
    assert LE.entries_identity(cpu_rows[:2] + gpu_rows[2:])[1] == {"dsv41-cpu": 2, "mlx-stq": 1}
    assert LE.entries_identity(list(reversed(cpu_rows)))[0] != dc  # the order of the items is part of it
    arm = {"name": "b", "kind": "base"}
    ic, ig = LE.arm_identity(arm, "items1", dc), LE.arm_identity(arm, "items1", dg)
    assert ic != ig
    f, fm = tmp_path / "results-b.jsonl", tmp_path / "results-b.meta.json"
    f.write_text("".join(json.dumps({"id": i}) + "\n" for i in range(3)))
    fm.write_text(json.dumps(ic) + "\n")
    assert LE.cached_results(f, fm, json.loads(json.dumps(ic)), 3) == [{"id": 0}, {"id": 1}, {"id": 2}]
    assert LE.cached_results(f, fm, ig, 3) is None  # other entries: recompute
    assert LE.cached_results(f, fm, ic, 4) is None  # a partial run: recompute


def test_arm_identity_names_the_loopcd_weight_and_reference(tmp_path):
    m, d = _stem_ckpt(tmp_path)
    a = LE.parse_arm(f"c=loopcd:{d}@2:0.25")
    base = LE.arm_identity(a, "items1", "e1")
    assert base == LE.arm_identity(dict(a), "items1", "e1")
    assert base != LE.arm_identity(dict(a, omega=0.15), "items1", "e1")
    assert base != LE.arm_identity(dict(a, ref="first"), "items1", "e1")
    assert base != LE.arm_identity(LE.parse_arm(f"l=loop:{d}@2"), "items1", "e1")
    assert "omega" not in LE.arm_identity(LE.parse_arm(f"l=loop:{d}@2"), "items1", "e1")["arm"]


def test_stop_item_scores_the_stop_token_logprob():
    m = _model(passes=2)
    m.set_loop(LP.init_loop(m.spec, _all_lora(m), D))
    m.passes = 1
    g = np.random.default_rng(5)
    ids = [int(x) for x in g.integers(0, V, 25)]
    item = {"id": "s0", "task": "think_stop", "kind": "stop", "input_ids": ids, "loss_start": 10, "stop_id": 7}
    row = {"entry": 900, "input_ids": ids, "loss_start": 10, "i": 0}
    hs, pres = m.final_states([row], {L: {} for L in m.layers}, 2.0)
    sc = LE.head_scores(m, hs[0], pres[0], item)
    hidden = final_collapse(hs[0], pres[0], m.norm, m.cfg["rms_norm_eps"])
    logits = np.array((hidden[9:24].astype(mx.bfloat16) @ m.head.T).astype(mx.float32), np.float64)
    lse = np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1)) + logits.max(-1)
    want = logits[:, 7] - lse
    assert sc["stop_logp"] == pytest.approx(float(want.mean()), abs=1e-4)
    assert sc["stop_logp_last"] == pytest.approx(float(want[-1]), abs=1e-4)
    s = LE.summarize({"a": [sc], "base": [dict(sc, stop_logp=sc["stop_logp"] - 1.0)]}, ["base", "a"], None)
    assert s["arms"]["a"]["think_stop"]["stop_logp"] == pytest.approx(sc["stop_logp"])
    assert s["paired"]["a_vs_base"]["think_stop"]["stop_logp_delta"] == pytest.approx(1.0)


def test_arm_identity_changes_with_checkpoint_depth_and_items(tmp_path):
    m = _model(passes=2)
    m.set_loop(LP.init_loop(m.spec, _all_lora(m), D))
    c1, c2 = tmp_path / "c1", tmp_path / "c2"
    LP.save_loop(c1 / "loop", m.spec, m.loop)
    loop = m.loop
    loop["entry"][1]["gs"] = mx.full((4, D), 0.1, dtype=mx.float32)
    LP.save_loop(c2 / "loop", m.spec, loop)
    a = {"name": "x", "kind": "loop", "path": str(c1), "T": 2}
    base = LE.arm_identity(a, "items1")
    assert base == LE.arm_identity(dict(a), "items1")
    assert base != LE.arm_identity(dict(a, path=str(c2)), "items1")  # another checkpoint (different loop sha)
    assert base != LE.arm_identity(dict(a, T=3), "items1")
    assert base != LE.arm_identity(dict(a, kind="loop0"), "items1")
    assert base != LE.arm_identity(a, "items2")
    assert LE.arm_identity({"name": "b", "kind": "base"}, "items1")["arm"]["kind"] == "base"


# ---------------------------------------------------------------------------------------------- agent trajectories
def _mask_item():
    """A synthetic nll_mask item: [template x6 | reasoning 6..10 | </think> 11 | toolcall 12..15 | eos 16 |
    tool_result 17..24 | content 25..30 | eos 31]."""
    g = np.random.default_rng(13)
    ids = [int(x) for x in g.integers(0, V, 32)]
    segs = [[0, 6, "template"], [6, 11, "asst_reasoning"], [11, 12, "asst_stop"], [12, 16, "asst_toolcall"],
            [16, 17, "asst_eos"], [17, 25, "tool_result"], [25, 31, "asst_content"], [31, 32, "asst_eos"]]
    mask = [0] * 6 + [1] * 11 + [0] * 8 + [1] * 7
    return {"id": "ag0", "task": "agent:swe", "kind": "nll_mask", "input_ids": ids, "loss_start": 6,
            "loss_mask": mask, "segments": segs, "think_spans": [[6, 11]]}


def test_nll_mask_item_scores_per_group():
    m = _model(passes=2)
    m.set_loop(LP.init_loop(m.spec, _all_lora(m), D))
    m.passes = 1
    it = _mask_item()
    row = {"entry": 950, "input_ids": it["input_ids"], "loss_start": 6, "i": 0}
    hs, pres = m.final_states([row], {L: {} for L in m.layers}, 2.0)
    sc = LE.head_scores(m, hs[0], pres[0], it)
    nll = -np.asarray(m.logprobs_batched([row], {L: {} for L in m.layers}, 2.0)[0], np.float64)  # targets 6..31
    rel = lambda a, b: nll[a - 6:b - 6]  # noqa: E731
    want = {"reasoning": rel(6, 12), "toolcall": rel(12, 16), "content": rel(25, 31),
            "all": np.concatenate([rel(6, 17), rel(25, 32)])}
    for g, v in want.items():
        assert sc["tokens_by_group"][g] == len(v)
        assert sc["nll_by_group"][g] == pytest.approx(float(v.mean()), rel=1e-5, abs=1e-6)
        assert sc["nll_sum_by_group"][g] == pytest.approx(float(v.sum()), rel=1e-5, abs=1e-5)
    assert sc["nll"] == pytest.approx(sc["nll_by_group"]["all"]) and sc["n_tokens"] == 18
    no_tc = dict(it, segments=[[0, 6, "template"], [6, 11, "asst_reasoning"], [11, 12, "asst_stop"],
                               [12, 17, "asst_content"], [17, 25, "tool_result"], [25, 32, "asst_content"]])
    sc2 = LE.head_scores(m, hs[0], pres[0], no_tc)
    assert sc2["nll_by_group"]["toolcall"] is None and sc2["tokens_by_group"]["toolcall"] == 0


def test_summary_and_paired_stats_per_group():
    def res(i, base_shift, tc):
        g = {"reasoning": 1.0 + base_shift, "toolcall": (0.5 + base_shift) if tc else None, "content": 2.0,
             "all": 1.2 + base_shift}
        t = {"reasoning": 4, "toolcall": 3 if tc else 0, "content": 5, "all": 13}
        return {"id": f"a{i}", "task": "agent:swe", "kind": "nll_mask", "nll": g["all"], "n_tokens": 13,
                "nll_by_group": g, "tokens_by_group": t,
                "nll_sum_by_group": {k: (g[k] or 0.0) * t[k] for k in g}}
    results = {"base": [res(0, 0.0, True), res(1, 0.0, False), res(2, 0.0, True)],
               "loop": [res(0, -0.2, True), res(1, -0.1, False), res(2, -0.3, True)]}
    s = LE.summarize(results, ["base", "loop"], None)
    gb = s["arms"]["base"]["agent:swe"]["groups"]
    assert gb["toolcall"]["n"] == 2 and gb["toolcall"]["tokens"] == 6 and gb["reasoning"]["n"] == 3
    gl = s["arms"]["loop"]["agent:swe"]["groups"]
    assert gl["reasoning"]["nll"] == pytest.approx(1.0 - 0.2)
    assert gl["toolcall"]["nll_tok"] == pytest.approx(((0.3 * 3) + (0.2 * 3)) / 6)
    p = s["paired"]["loop_vs_base"]["agent:swe"]
    assert p["groups"]["toolcall"]["n"] == 2 and p["groups"]["toolcall"]["nll_delta"] == pytest.approx(-0.25)
    assert p["groups"]["reasoning"]["nll_improved"] == 3 and p["groups"]["content"]["nll_delta"] == 0.0
    assert p["nll_delta"] == pytest.approx(-0.2)


def test_eval_build_agent_items_and_training_exclusion(tmp_path):
    import json
    import subprocess

    from test_dsv41_turns import TOK
    from test_loop_data_build import _traj
    if not TOK.exists():
        pytest.skip(f"no DeepSeek-V4.1 tokenizer at {TOK}")
    tree = Path(__file__).resolve().parent.parent
    trajs = [_traj(i, split="heldout" if i < 3 else "train") for i in range(6)]
    trajs[5]["task_id"] = trajs[0]["task_id"]  # a training row of a held-out task
    f = tmp_path / "agent.jsonl"
    f.write_text("".join(json.dumps(t) + "\n" for t in trajs))
    env = {"PYTHONPATH": str(tree / "src")}
    r = subprocess.run([sys.executable, str(tree / "tools/loop_eval_build.py"), "--tokenizer", str(TOK), "--agent",
                        str(f), "--out", str(tmp_path / "ev")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    items = [json.loads(x) for x in (tmp_path / "ev/items.jsonl").read_text().splitlines()]
    assert sorted(it["src_id"] for it in items) == ["traj0", "traj1", "traj2"]
    from exl3_mlx import dsv41_turns as DT
    for it in items:
        assert it["kind"] == "nll_mask" and it["task"] == "agent:swe-test"
        labels = DT.labels_of(it["segments"], len(it["input_ids"]))
        assert [int(lab in DT.SUPERVISED) for lab in labels] == it["loss_mask"]
        assert it["prompt_text"].startswith("Task ") and it["task_id"]
    man = json.loads((tmp_path / "ev/manifest.json").read_text())
    assert man["agent"]["items"] == 3 and man["agent"]["modes"]["think"] == 3
    npz = np.load(tmp_path / "ev/rows.npz")
    assert len(npz.files) == 3
    r = subprocess.run([sys.executable, str(tree / "tools/loop_data_build.py"), "--tokenizer", str(TOK), "--source",
                        f"agent:{f}", "--exclude", str(tmp_path / "ev/items.jsonl"), "--max-tokens", "8192",
                        "--out", str(tmp_path / "tr")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(x) for x in (tmp_path / "tr/rows.jsonl").read_text().splitlines()]
    assert sorted(x["src_id"] for x in rows) == ["traj3", "traj4"]  # traj5 shares a held-out task_id


def test_batches_by_rows_and_by_token_budget():
    import loop_eval as LE
    rows = [{"input_ids": [0] * (n + 1)} for n in (100, 200, 30000, 50, 50, 900)]
    assert LE.batches(rows, 2) == [(0, 2), (2, 4), (4, 6)]
    assert LE.batches(rows, 2, 1000) == [(0, 2), (2, 3), (3, 6)]  # a row over the budget alone, order kept
    assert LE.batches([], 2, 1000) == []


def test_loopanc_arm_under_delta_rms_match_is_the_trainers_anchor_only_model(tmp_path):
    """Under delta_rms_match the anchor-only entry must drop gm too (rms_match would re-inflate the anchor-only delta to
    full size): the trainer's validation passes spec.delta_rms_match to LP.anchor_only_loop, and so must the eval arm."""
    from dataclasses import replace
    m, d = _stem_ckpt(tmp_path)
    spec, loop = LP.load_loop(d / "loop")
    d2 = tmp_path / "ckpt" / "step-000020"
    LP.save_loop(d2 / "loop", replace(spec, delta_rms_match=True), loop, training={"step": 20, "cfg": {"scale": 2.0}})
    items = _items()
    rows = [{"entry": 300 + k, "input_ids": it["input_ids"], "loss_start": it["loss_start"], "i": k}
            for k, it in enumerate(items)]
    full = _arm_scores(m, f"l=loop:{d2}@2", items, rows)
    anc = _arm_scores(m, f"a=loopanc:{d2}@2", items, rows)
    assert anc != full
    m.set_loop(LP.anchor_only_loop(loop, delta_rms_match=True))  # what loop_sft.val_nll_multi's anchor_t2 scores
    m.passes = 2
    want = []
    for k in range(0, len(rows), 2):
        hs, pres = m.final_states(rows[k:k + 2], LE.base_lora(m.layers), 2.0)
        want += [LE.head_scores(m, h, p, it) for it, h, p in zip(items[k:k + 2], hs, pres)]
    assert anc == want


def test_loopanc_arm_sits_between_loop0_and_loop_and_has_its_own_cache(tmp_path):
    a = LE.parse_arm("z=loopanc:runs/x/ckpt/step-000100@2")
    assert a["kind"] == "loopanc" and a["T"] == 2 and a["path"] == "runs/x/ckpt/step-000100"
    m, d = _stem_ckpt(tmp_path)
    items = _items()
    rows = [{"entry": 300 + k, "input_ids": it["input_ids"], "loss_start": it["loss_start"], "i": k}
            for k, it in enumerate(items)]
    full = _arm_scores(m, f"l=loop:{d}@2", items, rows)
    zero = _arm_scores(m, f"z=loop0:{d}@2", items, rows)
    anc = _arm_scores(m, f"a=loopanc:{d}@2", items, rows)
    assert anc != zero and anc != full  # the anchor adapter is kept, the looped state is cut
    assert _arm_scores(m, f"l=loop:{d}@2", items, rows) == full  # the next arm runs the trained loop again
    arm = {"name": "a", "kind": "loopanc", "path": str(d), "T": 2}
    assert LE.arm_identity(arm, "i") != LE.arm_identity(dict(arm, kind="loop0"), "i")


def test_stem_cache_shares_prefix_across_arms_exact(tmp_path):
    """With stem_cache_gb > 0, multi-arm loop_eval loads each row and runs Pass-0 core once across base/loop/loop0/loopanc/loopcd while matching uncached run_arm bit-for-bit (including delta_rms_match loopanc)."""
    from test_block_synthetic import CFG, D, NEXP, TOPK, SynthW, _inputs
    LAYERS = (21, 22, 23, 24, 25)
    V = 96
    weights = {L: SynthW(seed=40 + i) for i, L in enumerate(LAYERS)}
    for i, L in enumerate(LAYERS):
        W = weights[L]
        W.layer = L
        fixed = mx.array(((np.arange(64)[:, None] * 3 + np.arange(TOPK)[None, :] * 2 + i) % NEXP).astype(np.int32))
        W.gate.select = lambda scores, fixed=fixed: fixed[: scores.shape[0]]
    g = np.random.default_rng(77)
    norm = mx.array((1.0 + 0.05 * g.standard_normal(D)).astype(np.float32))
    head = mx.array((0.05 * g.standard_normal((V, D))).astype(np.float32)).astype(mx.bfloat16)
    loads = {"n": 0}

    def load_row(entry_id, seq_len, comp=None):
        loads["n"] += 1
        h, pre, st, _, _ = _inputs(int(entry_id), s=seq_len)
        return h, pre, st

    spec = LP.LoopSpec(22, 24, passes=3, lora_mode="stem", entry_rank=8, lora_rank=4, seed=42,
                       coda_lora_layers=1, b_init_scale=4.0, delta_rms_match=True)
    m = LP.LoopModel.from_parts(spec, cfg={**CFG, "hidden_size": D}, layers=LAYERS, weights=weights,
                                head=head, norm=norm, load_row=load_row)
    loop = m.new_loop()
    rg = np.random.default_rng(123)
    for e in loop["entry"].values():
        e["gs"] = mx.array((0.35 * rg.standard_normal(e["gs"].shape)).astype(np.float32))
        e["gm"] = mx.array((0.25 * rg.standard_normal(e["gm"].shape)).astype(np.float32))
    for part in ("core_lora", "coda_lora"):
        for sites in loop[part].values():
            for s, (a, b) in sites.items():
                sites[s] = (a, mx.array((0.08 * rg.standard_normal(b.shape)).astype(np.float32)))
    m.set_loop(loop)
    ckpt = tmp_path / "step-000010"
    LP.save_loop(ckpt / "loop", m.spec, m.loop, training={"cfg": {"scale": 2.0, "control": False}})

    rows = [{"entry": 700 + i, "input_ids": list(range(1, 12 + i)), "loss_start": 3} for i in range(4)]
    items = [{"id": f"r{i}", "task": "t", "kind": "nll", "input_ids": r["input_ids"], "loss_start": r["loss_start"]}
             for i, r in enumerate(rows)]
    arms = [
        LE.parse_arm("base=base"),
        LE.parse_arm(f"t2=loop:{ckpt}@2"),
        LE.parse_arm(f"t2_g0=loop0:{ckpt}@2"),
        LE.parse_arm(f"t2_anc=loopanc:{ckpt}@2"),
        LE.parse_arm(f"t3_cd=loopcd:{ckpt}@3:0.2:first"),
    ]
    m.set_stem_cache_gb(0.0)
    uncached = {arm["name"]: LE.run_arm(m, arm, items, rows, batch=2, log=lambda _: None) for arm in arms}
    assert loads["n"] == len(rows) * len(arms)

    loads["n"] = 0
    m.set_stem_cache_gb(0.25)
    cached = {arm["name"]: LE.run_arm(m, arm, items, rows, batch=2, log=lambda _: None) for arm in arms}
    assert loads["n"] == len(rows)  # loaded once across all 5 arms
    for name in uncached:
        for u, c in zip(uncached[name], cached[name]):
            assert abs(u["nll"] - c["nll"]) < 1e-12
