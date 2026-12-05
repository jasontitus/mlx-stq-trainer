"""CPU tests of the looped-DeepSeek SFT loop (exl3_mlx.loop_sft) on the synthetic stem-mode model: depth sampling,
replayable data plans, training lowers the supervised loss with the KL anchor and the </think> guard on, an exact
resume, and held-out NLL at T = 1 staying the stock model's."""
import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import loop as LP
from exl3_mlx import loop_sft as S
from test_loop import V, _model

STOP = 7


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _rows():
    g = np.random.default_rng(3)
    rows = []
    for i in range(4):
        s = 26 + 2 * i
        ids = [int(x) for x in g.integers(10, V, s + 1)]
        r = {"entry": 300 + i, "input_ids": ids, "loss_start": 8, "kind": "sup", "mode": "direct", "think_end": None,
             "think_tokens": 0, "i": i}
        if i == 1:  # a thinking row: </think> at position 15
            ids[15] = STOP
            r.update(mode="think", think_end=15, think_tokens=7)
        rows.append(r)
    ret = [{"entry": 400, "input_ids": [int(x) for x in g.integers(10, V, 31)], "loss_start": 1, "kind": "ret",
            "mode": "direct", "think_end": None, "i": 9}]
    return rows, ret


def _trainer(tmp_path, rows=None, **kw):
    m = _model(core=(22, 24), passes=3, mode="stem")
    m.stop_id = STOP
    m.set_loop(m.new_loop())
    sup, ret = rows or _rows()
    base = dict(steps=8, rows_per_step=2, rows_per_pass=2, max_train_passes=3, ret_frac=0.25, lr=3e-2, gate_lr_mult=1.0,
                lora_lr=1e-2, kl_window=8, kl_topk=16, lam_stop=0.5, stop_ce_mask_below=10, seed=1)
    cfg = S.SFTConfig(**{**base, **kw})
    return S.LoopSFT(m, sup, ret, cfg, tmp_path, log=lambda r: None)


def test_sample_depth_distribution():
    import random
    rng = random.Random(0)
    d = [S.sample_depth(rng, 4, 0.5) for _ in range(4000)]
    assert set(d) == {2, 3, 4} and abs(d.count(2) / 4000 - 0.5) < 0.03
    assert {S.sample_depth(rng, 3, 0.65) for _ in range(200)} == {2, 3}


def test_plan_is_replayable(tmp_path):
    a, b = _trainer(tmp_path / "a"), _trainer(tmp_path / "b")
    for step in range(5):
        pa, pb = a.plan(step), b.plan(step)
        assert [([r["i"] for r in g], t) for g, t in pa] == [([r["i"] for r in g], t) for g, t in pb]


def test_training_lowers_supervised_loss_and_keeps_T1_stock(tmp_path):
    tr = _trainer(tmp_path)
    sup = tr.sup
    stock = S.val_nll(tr.m, sup, [1])[1]
    before = S.val_nll(tr.m, sup, [2])[2]
    assert before == pytest.approx(stock)  # the loop at init is the stock model
    recs = [tr.train_step() for _ in range(8)]
    assert all(np.isfinite(r["grad_norm"]) for r in recs)
    assert any(r["kl"] > 0 for r in recs)
    after = S.val_nll(tr.m, sup, [1, 2])
    assert after[1] == pytest.approx(stock, abs=0)  # T = 1 never moves (stem: no adapter at one pass)
    assert after[2] < before - 1e-3
    assert LP.entry_stats(tr.m.loop)["p1"]["gs_absmax"] > 0


def test_resume_is_exact(tmp_path):
    a = _trainer(tmp_path / "a")
    for _ in range(3):
        a.train_step()
    b = _trainer(tmp_path / "b")
    for _ in range(2):
        b.train_step()
    d = b.save()
    c = _trainer(tmp_path / "c")
    c.load(d)
    c.train_step()
    pa, pc = LP.loop_to_tensors(a.m.loop), LP.loop_to_tensors(c.m.loop)
    assert all(np.array_equal(pa[k], pc[k]) for k in pa)
    assert c.step == a.step == 3


def test_estimate_rule():
    est = S.estimate([10, 10, 12, 11, 30], 100)
    assert est["p90_s"] > est["p50_s"] and est["projected_h"] >= 100 * est["p90_s"] * 1.15 / 3600


def test_control_arm_trains_at_T1_against_the_stock_teacher(tmp_path):
    """--control: the same core + coda LoRA trained at one pass (no loop); its KL teacher is still the stock model."""
    tr = _trainer(tmp_path, control=True)
    m, sup = tr.m, tr.sup
    m.control = False
    stock = S.val_nll(m, sup, [1])[1]
    m.control = True
    assert S.val_nll(m, sup, [1])[1] == pytest.approx(stock, abs=0)  # control at init == stock
    # the teacher recomputes the stock core even when the control's adapters are open
    g = np.random.default_rng(4)
    for part in ("core_lora", "coda_lora"):
        for L, d in m.loop[part].items():
            m.loop[part][L] = {s: (x, mx.array((0.2 * g.standard_normal(y.shape)).astype(np.float32)))
                               for s, (x, y) in d.items()}
    m.passes = 1
    m.control = False
    sh, sp = m.final_states(sup[:2], tr.none, 2.0)
    m.control = True
    seen = {}

    def head_fn(i, h, pre, teacher):
        seen[i] = teacher
        return mx.ones(h.shape, dtype=h.dtype), mx.ones(pre.shape, dtype=pre.dtype), {}

    m.rows_grads_fn(sup[:2], tr.none, 2.0, head_fn, teacher=True)
    assert all(mx.array_equal(seen[i][0], sh[i]).item() for i in range(2))
    tr2 = _trainer(tmp_path / "b", control=True)
    before = S.val_nll(tr2.m, tr2.sup, [1])[1]
    recs = [tr2.train_step() for _ in range(6)]
    assert all(set(r["depths"]) == {1} for r in recs)
    assert S.val_nll(tr2.m, tr2.sup, [1])[1] < before - 1e-3
    assert LP.entry_stats(tr2.m.loop)["p1"]["gs_absmax"] == 0  # the control never touches the entries


def test_lr_groups_give_the_gates_their_own_rate():
    cfg = S.SFTConfig(lr=1e-4, gate_lr_mult=20.0, lora_lr=3e-5)
    lr_of, wd_of = S.lr_groups(cfg, 0.5)
    assert lr_of("loop.entry.p1.gs") == pytest.approx(1e-3) and lr_of("loop.entry.p2.gm") == pytest.approx(5e-5)
    assert lr_of("loop.entry.p1.a") == pytest.approx(5e-5) and lr_of("loop.entry.p1.b") == pytest.approx(5e-5)
    assert lr_of("loop.core.lora.24.wq_a.a") == pytest.approx(1.5e-5)
    assert wd_of("loop.entry.p1.gs") == 0.0 and wd_of("loop.entry.p1.a") == cfg.wd
    assert S.SFTConfig().gate_lr_mult == 20.0  # the default lifts the Adam ceiling (review 2026-11-27)


def test_gate_mult_opens_the_gate_at_the_real_lr_and_the_ablation_sees_it(tmp_path):
    """At the real lr (1e-4) a 1x gate stays inside its tiny Adam budget; 20x moves it ~20x further, and the
    gates-zeroed T=2 ablation then differs from the trained T=2 (the loop is doing something)."""
    real = dict(lr=1e-4, lora_lr=3e-5, steps=40, lam_stop=0.0)
    runs = {}
    for mult in (1.0, 20.0):
        tr = _trainer(tmp_path / f"m{mult}", gate_lr_mult=mult, **real)
        recs = [tr.train_step() for _ in range(12)]
        runs[mult] = (tr, recs)
        b = recs[-1]["gate_budget"]
        assert b == pytest.approx(S.gate_budget(tr.cfg, 12)) and b > 0
        assert 0 < recs[-1]["entry"]["p1"]["gs_budget_frac"] <= 1.0 + 1e-6
        assert all(r["grad_norm_entry"] > 0 and r["grad_norm_lora"] > 0 for r in recs)
    g1 = runs[1.0][1][-1]["entry"]["p1"]["gs_absmax"]
    g20 = runs[20.0][1][-1]["entry"]["p1"]["gs_absmax"]
    assert g20 > 10 * g1
    tr = runs[20.0][0]
    trained = S.val_nll(tr.m, tr.sup, [2])[2]
    zeroed = S.val_nll(tr.m, tr.sup, [2], zero_gates=True)[2]
    assert abs(zeroed - trained) > 1e-6
    assert S.val_nll(tr.m, tr.sup, [2])[2] == trained  # the ablation restored the trained gates
    assert LP.entry_stats(tr.m.loop)["p1"]["gs_absmax"] == g20


def test_resume_refuses_another_config_or_other_rows(tmp_path):
    a = _trainer(tmp_path / "a", control=True)
    a.train_step()
    d = a.save()
    with pytest.raises(ValueError, match="control"):
        _trainer(tmp_path / "b").load(d)  # the control resumed without --control
    with pytest.raises(ValueError, match="steps"):
        _trainer(tmp_path / "c", control=True, steps=9).load(d)
    sup, ret = _rows()
    with pytest.raises(ValueError, match="rows differ"):
        _trainer(tmp_path / "e", rows=(sup[1:], ret), control=True).load(d)
    ok = _trainer(tmp_path / "f", control=True)
    ok.load(d)
    assert ok.step == 1


# ---------------------------------------------------------------------------------------------- multi-turn (loss_mask)
def _old_head(tr, rows, metrics):
    """LoopSFT._head as of 1ee5a87 (before loss_mask), verbatim: the reference a row without a mask must match."""
    cfg, m = tr.cfg, tr.m

    def head_fn(i, h, pre, teacher):
        r = rows[i]
        ids, ls = r["input_ids"], int(r["loss_start"])
        n = len(ids) - ls
        sup = r.get("kind", "sup") == "sup"
        ce_w = np.full(n, (1.0 / n) if sup else 0.0, np.float32)
        think_end = r.get("think_end")
        if sup and think_end is not None and cfg.stop_ce_mask_below and \
                int(r.get("think_tokens", 0)) < cfg.stop_ce_mask_below:
            ce_w[int(think_end) - ls] = 0.0
        w_kl = cfg.lam_kl * (0.5 if sup else 1.0)
        want_kl = w_kl > 0 and (not sup or cfg.kl_on_all)
        kl = stop = None
        if want_kl or (cfg.lam_stop > 0 and think_end is not None):
            rel = np.arange(max(0, n - cfg.kl_window), n)
            guard = cfg.lam_stop > 0 and think_end is not None and tr.stop_id is not None
            pos = np.arange(n) if guard else rel
            idx, lp, ex = LP.teacher_topk(m, teacher[0], teacher[1], pos + ls - 1, k=cfg.kl_topk,
                                          extra_ids=(tr.stop_id,) if guard else ())
            if want_kl:
                sel = mx.array((rel - pos[0]).astype(np.int32))
                kl = {"rel": rel, "idx": idx[sel], "lp": lp[sel], "w": w_kl}
            if guard:
                stop = {"id": tr.stop_id, "mask": np.arange(n) < (int(think_end) - ls), "ref": ex[:, 0],
                        "w": cfg.lam_stop}
        dh, dpre, info = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=stop)
        metrics.append({"kind": r.get("kind", "sup"), "ce": info["ce_sum"], "kl": info["kl_mean"],
                        "stop": info["stop_mean"], "tokens": len(ids) - 1, "sup_tokens": n})
        return dh, dpre, {}
    return head_fn


def _old_digest(sup, ret):
    import hashlib
    import json
    h = hashlib.sha256()
    for tag, rows in (("sup", sup), ("ret", ret)):
        for r in rows:
            h.update(json.dumps([tag, [int(x) for x in r["input_ids"]], int(r["loss_start"]), r.get("kind", "sup"),
                                 r.get("think_end")]).encode())
    return h.hexdigest()


def _perturb(m, seed=4):
    """Random LoRA B and entry gates: a looped model well away from the stock teacher."""
    g = np.random.default_rng(seed)
    loop = m.loop
    for part in ("core_lora", "coda_lora"):
        for L, d in loop[part].items():
            loop[part][L] = {s: (x, mx.array((0.3 * g.standard_normal(y.shape)).astype(np.float32)))
                             for s, (x, y) in d.items()}
    for p, e in loop["entry"].items():
        for k in ("gs", "gm"):
            if k in e:
                e[k] = mx.array((0.5 * g.standard_normal(e[k].shape)).astype(np.float32))
    m.set_loop(loop)


def _grads(tr, rows, head, depth=2):
    tr.m.passes = depth
    metrics = []
    res = tr.m.rows_grads_fn(rows, tr.none, tr.cfg.scale, head(tr, rows, metrics), teacher=True)
    return [info["loop_grads"] for _, info in res], metrics


def _masked(r):
    """The same row with an explicit all-supervised mask (and its think span): must train exactly like r."""
    ls = r["loss_start"]
    out = dict(r, loss_mask=[0] * ls + [1] * (len(r["input_ids"]) - ls))
    if r.get("think_end") is not None:
        out["think_spans"] = [[ls, r["think_end"]]]
    out["think_end"] = None
    return out


@pytest.mark.parametrize("kw", [dict(), dict(lam_stop=0.0, stop_ce_mask_below=0), dict(kl_window=100),
                                dict(lam_kl=0.0)])
def test_rows_without_a_mask_train_bit_identical_to_before(tmp_path, kw):
    """The masked-row support leaves an unmasked row's losses and gradients bit for bit as they were (the old head
    above), with the KL window, the </think> guard and stop_ce_mask_below all in play; and an all-ones mask
    reproduces the unmasked row exactly."""
    tr = _trainer(tmp_path, **kw)
    _perturb(tr.m)  # off init, where the student is the teacher and the KL and the guard vanish
    sup, ret = _rows()
    rows = [sup[1], sup[0], ret[0]]  # thinking row (guard + CE mask on its </think>), direct row, retention row
    for depth in (2, 3):
        g_old, m_old = _grads(tr, rows, _old_head, depth)
        g_new, m_new = _grads(tr, rows, lambda t, rs, ms: t._head(rs, ms), depth)
        assert m_old == m_new
        if tr.cfg.lam_kl > 0:
            assert all(x["kl"] > 0 for x in m_new)
        if tr.cfg.lam_stop > 0:
            assert m_new[0]["stop"] > 0 and m_new[0]["kind"] == "sup"
        for a, b in zip(g_old, g_new):
            assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
        masked = [_masked(r) for r in rows]
        g_m, m_m = _grads(tr, masked, lambda t, rs, ms: t._head(rs, ms), depth)
        assert m_m == m_new
        for a, b in zip(g_m, g_new):
            assert all(np.array_equal(a[k], b[k]) for k in a)
    assert S.rows_digest(sup, ret) == _old_digest(sup, ret)  # resume digests of old row sets are unchanged


def _multi_rows():
    """Two synthetic multi-turn rows: [prompt | turn A (think span + answer) | tool result | turn B | tool | turn C]."""
    g = np.random.default_rng(21)
    out = []
    for j in range(2):
        s = 44 + 4 * j
        ids = [int(x) for x in g.integers(10, V, s + 1)]
        mask = [0] * (s + 1)
        for a, b in ((6, 16), (22, 30), (36, s + 1)):  # supervised assistant turns (b exclusive)
            mask[a:b] = [1] * (b - a)
        ids[11] = STOP  # turn A: reasoning 6..10, </think> at 11
        ids[25] = STOP  # turn B: reasoning 22..24 (3 tokens), </think> at 25
        out.append({"entry": 500 + j, "input_ids": ids, "loss_start": 6, "loss_mask": mask, "kind": "sup",
                    "mode": "think", "think_end": None, "think_spans": [[6, 11], [22, 25]], "think_tokens": 5,
                    "i": 20 + j})
    return out


def test_row_objective_on_a_masked_row():
    r = _multi_rows()[0]
    cfg = S.SFTConfig(kl_window=8, stop_ce_mask_below=4)
    o = S.row_objective(r, cfg)
    ls, n = 6, len(r["input_ids"]) - 6
    m = np.asarray(r["loss_mask"][ls:], bool)
    assert o["n_sup"] == int(m.sum()) and o["n"] == n
    assert np.all(o["ce_w"][~m] == 0)
    assert o["ce_w"][25 - ls] == 0  # turn B's think block is 3 tokens < 4: no CE on its </think>
    assert o["ce_w"][11 - ls] > 0  # turn A's (5 tokens) keeps it
    assert o["ce_w"].sum() == pytest.approx(1.0 - 1.0 / m.sum(), abs=1e-6)
    sup_rel = np.flatnonzero(m)
    assert np.array_equal(o["rel"], sup_rel[-8:])  # the last kl_window SUPERVISED positions
    want_stop = np.zeros(n, bool)
    want_stop[0:5] = True
    want_stop[16:19] = True
    assert np.array_equal(o["stop_mask"], want_stop)  # targets inside each think block
    ret = dict(r, kind="ret")
    assert not S.row_objective(ret, cfg)["ce_w"].any()


def test_masked_rows_ce_is_the_supervised_token_mean_and_kl_sees_only_supervised(tmp_path, monkeypatch):
    rows = _multi_rows()
    sup, ret = _rows()
    tr = _trainer(tmp_path, rows=(rows + sup[:1], ret), lam_kl=0.2, lam_stop=0.5, kl_window=6, stop_ce_mask_below=0)
    seen = []
    real = LP.head_ce_kl

    def spy(model, h, pre, ids, ls, *, ce_w, kl=None, stop=None, chunk=32):
        seen.append({"ce_w": np.array(ce_w), "rel": None if kl is None else np.array(kl["rel"]),
                     "stop": None if stop is None else np.array(stop["mask"])})
        return real(model, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=stop, chunk=chunk)
    monkeypatch.setattr(LP, "head_ce_kl", spy)
    tr.m.passes = 2
    metrics = []
    tr.m.rows_grads_fn(rows, tr.none, tr.cfg.scale, tr._head(rows, metrics), teacher=True)
    lps = tr.m.logprobs_batched(rows, tr.none, tr.cfg.scale)
    for r, met, sp, lp in zip(rows, metrics, seen, lps):
        m = np.asarray(r["loss_mask"][r["loss_start"]:], bool)
        assert met["ce"] == pytest.approx(float(-np.mean(np.asarray(lp, np.float64)[m])), rel=1e-4)
        assert met["sup_tokens"] == int(m.sum())
        assert np.all(m[sp["rel"]]) and len(sp["rel"]) == 6  # KL on supervised positions only
        assert not np.any(sp["stop"] & ~m)
    assert S.val_nll(tr.m, rows, [2])[2] == pytest.approx(
        float(np.mean([-np.mean(np.asarray(lp, np.float64)[np.asarray(r["loss_mask"][r["loss_start"]:], bool)])
                       for r, lp in zip(rows, lps)])))


def test_masked_rows_train_and_resume(tmp_path):
    rows = _multi_rows()
    sup, ret = _rows()
    tr = _trainer(tmp_path / "a", rows=(rows + sup[2:], ret))
    before = S.val_nll(tr.m, rows, [2])[2]
    recs = [tr.train_step() for _ in range(8)]
    assert all(np.isfinite(r["grad_norm"]) for r in recs)
    assert S.val_nll(tr.m, rows, [2])[2] < before - 1e-3
    d = tr.save()
    moved = [dict(r, loss_mask=r["loss_mask"][:-1] + [0]) for r in rows]  # same ids, another mask
    with pytest.raises(ValueError, match="rows differ"):
        _trainer(tmp_path / "b", rows=(moved + sup[2:], ret)).load(d)
    spans = [dict(r, think_spans=[[6, 11]]) for r in rows]
    with pytest.raises(ValueError, match="rows differ"):
        _trainer(tmp_path / "c", rows=(spans + sup[2:], ret)).load(d)
    ok = _trainer(tmp_path / "d", rows=(_multi_rows() + sup[2:], ret))
    ok.load(d)
    assert ok.step == 8


def test_bad_masks_are_refused(tmp_path):
    r = _multi_rows()[0]
    sup, ret = _rows()
    for bad in (dict(r, loss_mask=r["loss_mask"][:-1]), dict(r, loss_mask=[1] + r["loss_mask"][1:]),
                dict(r, loss_mask=[0] * len(r["input_ids"])), dict(r, think_spans=[[2, 11]])):
        with pytest.raises(ValueError):
            _trainer(tmp_path, rows=([bad], ret))


@pytest.mark.parametrize("depth", [2, 3])
def test_one_step_from_init_moves_only_the_last_entrys_gate(tmp_path, monkeypatch, depth):
    """At init every gate is 0, so pass q's input is the anchor whatever pass q-1 produced: at depth T only p{T-1} can get
    a gate gradient and the other entries' gates stay exactly 0 (what tools/loop_sft_gate.py S3 checks)."""
    monkeypatch.setattr(S, "sample_depth", lambda rng, mtp, p: depth)
    tr = _trainer(tmp_path, ret_frac=0.0, lam_stop=0.0)
    rec = tr.train_step()
    assert rec["depths"] == [depth]
    st = LP.entry_stats(tr.m.loop)
    assert st[f"p{depth - 1}"]["gs_absmax"] > 0
    assert all(st[q]["gs_absmax"] == 0 for q in st if q != f"p{depth - 1}")


def test_pass_groups_by_token_budget():
    rows = [{"input_ids": [0] * (n + 1), "i": i} for i, n in enumerate([500, 400, 24000, 300, 300, 30000, 100])]
    g = S.pass_groups(rows, 2, 0)
    assert [[r["i"] for r in x] for x in g] == [[0, 1], [2, 3], [4, 5], [6]]  # rows_per_pass unchanged when off
    g = S.pass_groups(rows, 2, 24576)
    assert [[r["i"] for r in x] for x in g] == [[0, 1], [2, 3], [4], [5], [6]]  # in order; a row over budget alone
    assert [r["i"] for x in g for r in x] == list(range(7))
    assert all(sum(len(r["input_ids"]) - 1 for r in x) <= 24576 or len(x) == 1 for x in g)


def test_plan_with_a_pass_token_budget(tmp_path):
    """Short rows share a pass (one depth per pass), the plan stays replayable, and it trains."""
    a, b = _trainer(tmp_path / "a", rows_per_step=3, pass_tokens=64), _trainer(tmp_path / "b", rows_per_step=3,
                                                                                  pass_tokens=64)
    for step in range(4):
        pa = a.plan(step)
        assert [([r["i"] for r in g], t) for g, t in pa] == [([r["i"] for r in g], t) for g, t in b.plan(step)]
        assert sum(len(g) for g, _ in pa) == 3 and all(sum(len(r["input_ids"]) - 1 for r in g) <= 64 for g, _ in pa)
        assert len(pa) < 3  # rows of 26-34 tokens: two share a pass
    rec = a.train_step()
    assert np.isfinite(rec["grad_norm"]) and rec["rows"] == 3 and len(rec["depths"]) == len(a.plan(0))


def test_resume_of_a_checkpoint_saved_before_pass_tokens_existed(tmp_path):
    import json
    a = _trainer(tmp_path / "a")
    a.train_step()
    d = a.save()
    st = json.loads((d / "state.json").read_text())
    del st["cfg"]["pass_tokens"]  # a checkpoint written before the field: its default (0) is what it trained with
    (d / "state.json").write_text(json.dumps(st))
    ok = _trainer(tmp_path / "b")
    ok.load(d)
    assert ok.step == 1
    with pytest.raises(ValueError, match="pass_tokens"):
        _trainer(tmp_path / "c", pass_tokens=64).load(d)


def test_val_nll_batched_by_tokens_is_the_same_numbers(tmp_path):
    tr = _trainer(tmp_path)
    for _ in range(2):
        tr.train_step()
    rows = tr.sup + tr.ret
    for zero in (False, True):
        a = S.val_nll(tr.m, rows, [1, 2, 3], zero_gates=zero)
        b = S.val_nll(tr.m, rows, [1, 2, 3], zero_gates=zero, batch_tokens=10_000)  # every row in one forward
        assert b == pytest.approx(a, rel=1e-6)


def test_checkpoint_is_written_before_on_step(tmp_path):
    tr = _trainer(tmp_path, steps=2)
    order = []
    tr.log = lambda rec: order.append(rec["event"]) if rec.get("event") == "ckpt" else None
    tr.run(2, ckpt_every=1, on_step=lambda rec: order.append("on_step"))
    assert order == ["ckpt", "on_step", "ckpt", "on_step"]


def test_anchor_only_ablation_cuts_the_state_and_keeps_the_anchor_adapter(tmp_path):
    tr = _trainer(tmp_path, gate_lr_mult=20.0)
    for _ in range(4):
        tr.train_step()
    loop = tr.m.loop
    anc = LP.anchor_only_loop(loop)
    trained_entries = 0
    for q, e in anc["entry"].items():
        d = e["a"].shape[0] // 2
        assert not bool(mx.any(e["gs"] != 0).item()) and not bool(mx.any(e["a"][:d] != 0).item())
        assert bool(mx.all(e["a"][d:] == loop["entry"][q]["a"][d:]).item())
        assert bool(mx.all(e["gm"] == loop["entry"][q]["gm"]).item())
        anchor = mx.random.normal((3, e["gs"].shape[0], e["gs"].shape[1]))
        s1, s2 = mx.random.normal(anchor.shape), 5 * mx.random.normal(anchor.shape)
        o1 = LP.entry_apply(anchor, s1, e["gs"], e["gm"], e["a"], e["b"])
        assert bool(mx.all(o1 == LP.entry_apply(anchor, s2, e["gs"], e["gm"], e["a"], e["b"])).item())  # no state
        if bool(mx.any(e["gm"] != 0).item()):  # an entry its depth draws have trained
            trained_entries += 1
            assert not bool(mx.all(o1 == anchor).item())  # the anchor adapter is still there (gm != 0)
    assert trained_entries >= 1
    rows = tr.sup
    trained = S.val_nll(tr.m, rows, [2])[2]
    a_only = S.val_nll(tr.m, rows, [2], ablate=LP.anchor_only_loop)[2]
    zeroed = S.val_nll(tr.m, rows, [2], zero_gates=True)[2]
    assert len({trained, a_only, zeroed}) == 3
    assert S.val_nll(tr.m, rows, [2])[2] == trained  # the ablation restored the trained loop


def test_val_record_step0_and_ablations(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import loop_sft_train as M
    tr = _trainer(tmp_path, gate_lr_mult=20.0)
    rows = tr.sup
    r0 = M.val_record(tr.m, rows, [1, 2, 3], 2.0, 0, False, 0)
    assert list(r0["nll_by_T"]) == [1] and "nll_by_T_gates0" not in r0  # init: every depth is the stock model
    assert r0["nll_by_T"][1] == S.val_nll(tr.m, rows, [2])[2]  # (which is why the deeper columns are skipped)
    for _ in range(3):
        tr.train_step()
    r = M.val_record(tr.m, rows, [1, 2, 3], 2.0, 0, False, 3)
    assert list(r["nll_by_T"]) == [1, 2, 3]
    g = S.val_nll(tr.m, rows, [2, 3], zero_gates=True)
    assert g[2] == g[3] == r["nll_by_T_gates0"][2] == r["nll_by_T_gates0"][3]  # gates 0: the same at every T >= 2
    assert r["loop_gain_by_T"][3] == g[3] - r["nll_by_T"][3]
    assert r["loop_state_gain_by_T"][2] == S.val_nll(tr.m, rows, [2], ablate=LP.anchor_only_loop)[2] - r["nll_by_T"][2]
    p = M.val_record(tr.m, rows, [1, 2, 3], 2.0, 0, False, 0, "probe_val")  # a probe at step 0 is a full record
    assert list(p["nll_by_T"]) == [1, 2, 3]
    c = M.val_record(tr.m, rows, [1, 2, 3], 2.0, 0, True, 3)  # the control has no gates
    assert "nll_by_T_gates0" not in c and "loop_state_gain_by_T" not in c


def test_check_row_validates_unmasked_loss_start_and_active_mask_token_nll(tmp_path):
    for bad_ls in (0, -1, 10, 12):
        with pytest.raises(ValueError):
            S.check_row({"id": "bad", "input_ids": list(range(10)), "loss_start": bad_ls})
    # Multi-turn masked row under prog_margin_w > 0 skips zero-mask tool chunks bit-identically
    mrows = _multi_rows()
    _, ret = _rows()
    tr = _trainer(tmp_path, rows=(mrows, ret), prog_margin_w=0.2)
    m = tr.m
    r = mrows[0]
    ids, ls = r["input_ids"], r["loss_start"]
    m.passes = 1
    (h,), (pre,) = m.final_states([r], tr.none, 2.0)
    am = np.asarray(r["loss_mask"][ls:], bool)
    full = LP.token_nll(m, h, pre, ids, ls, chunk=4)
    masked = LP.token_nll(m, h, pre, ids, ls, chunk=4, active_mask=am)
    assert np.array_equal(full[am], masked[am])
    rec = tr.train_step()
    assert np.isfinite(rec["grad_norm"])
