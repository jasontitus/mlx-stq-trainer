"""CPU tests for the repair-trajectory variant of tools/b20_r0_train.py (`--objective sft_full`, PREREG_RT; kforge
PLAN_REPAIRTRAIN_2026-11-07): B20's PREREG / default path unchanged, the fail-closed RT argument checks, the full-Turn-2
mask and cotangent, the positive-only loader (+ refusals), the schedule, every branch of the judged-checkpoint rule,
the RT reads, and END-TO-END main() runs of the RT path on test_b20_sft_diff's FakeB20 harness, incl. a
power-stop + --resume continuation (no pack, no GPU)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import b20_r0_train as B  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

if not Path(B.DDIFF_DEFAULT).is_file():
    pytest.skip(f"requires external {B.DDIFF_DEFAULT}", allow_module_level=True)
DD = B.load_ddiff(B.DDIFF_DEFAULT)
B20_PREREG = {"objective": "sft_diff", "layers": [21, 39], "boundary": 20, "frozen_spec_layers": [20],
              "sites": "wq_a,wq_b,wkv,wo_a,wo_b,w1,w2,w3", "rank": 64, "alpha": 128.0, "lr_choices": (1e-4, 3e-4),
              "groups_per_step": 4, "rows_per_pass": 2, "seed": 1031, "data_seed": 1031, "steps": 224,
              "ckpt_steps": (56, 112, 168, 224), "judged": 112, "pilot_steps": 16, "ctx_train": 10, "ctx_read": 5,
              "train_subset_groups": 32, "train_subset_seed": 20261104, "heldout_groups": 40, "parity_tol": 1e-4}


def _argv(**over):
    base = {"--pack": "p", "--entries": "e", "--data": "d", "--arm": "RT1", "--data-sha": "x",
            "--train-bindings": "b", "--heldout-data": "h", "--heldout-groups": "g", "--base-identity": "i",
            "--out": "o", "--lr": "5e-5", "--objective": "sft_full", "--variant": "RT1-Q",
            "--repair-heldout": "rho", "--repair-heldout-sha": "s"}
    base.update(over)
    return [t for k, v in base.items() for t in (k, v) if v is not None]


# ------------------------------------------------------------------------------------------------ B20 unchanged
def test_b20_prereg_and_default_path_unchanged():
    assert B.PREREG == B20_PREREG
    a = B.parse_args(_argv(**{"--objective": None, "--variant": None, "--repair-heldout": None,
                              "--repair-heldout-sha": None, "--lr": "1e-4"}))
    assert a.objective == "sft_diff" and B.check_prereg(a) == (224, (56, 112, 168, 224), 112, "FULL")
    with pytest.raises(SystemExit, match="belong to --objective sft_full"):
        B.check_prereg(B.parse_args(_argv(**{"--objective": None, "--repair-heldout": None,
                                             "--repair-heldout-sha": None, "--lr": "1e-4"})))
    assert B._Args.objective == "sft_diff" and B._ArgsRT.objective == "sft_full"


def test_b20_loader_still_refuses_positive_only_groups(tmp_path):
    path, idx = _write_rt(tmp_path, 3)
    with pytest.raises(SystemExit, match="1-3 negs"):
        B.R0.load_groups(path, idx, 8192)


# ------------------------------------------------------------------------------------------------ RT args
def test_rt_prereg_and_checks():
    P = B.PREREG_RT
    for k in ("layers", "boundary", "frozen_spec_layers", "sites", "rank", "alpha", "groups_per_step", "rows_per_pass",
              "seed", "data_seed", "train_subset_groups", "train_subset_seed", "heldout_groups"):
        assert P[k] == B.PREREG[k], k
    assert P["lr_choices"] == (5e-5, 1e-4) and P["epochs"] == 2 and P["drift_max"] == -0.015
    assert B.check_prereg(B.parse_args(_argv())) == (None, None, None, "FULL")
    assert B.check_prereg(B.parse_args(_argv(**{"--variant": "RT1-KV"}) + ["--comp-wkv"]))[3] == "FULL"
    assert B.check_prereg(B.parse_args(_argv(**{"--lr": "1e-4"})))[3] == "FULL"
    smoke = _argv(**{"--repair-heldout": None, "--repair-heldout-sha": None}) + ["--smoke", "--max-steps", "2"]
    assert B.check_prereg(B.parse_args(smoke))[3] == "SMOKE"
    bad = [_argv(**{"--variant": None}), _argv(**{"--variant": "B20-39-KV"}), _argv(**{"--variant": "RT1-KV"}),
           _argv() + ["--comp-wkv"], _argv(**{"--lr": "3e-4"}), _argv(**{"--lr": "2e-5"}), _argv() + ["--pilot"],
           _argv(**{"--repair-heldout": None, "--repair-heldout-sha": None}), _argv(**{"--repair-heldout-sha": None}),
           _argv() + ["--max-steps", "3"], _argv() + ["--smoke-groups", "3"]]
    for argv in bad:
        with pytest.raises(SystemExit):
            B.check_prereg(B.parse_args(argv))


# ------------------------------------------------------------------------------------------------ mask / loader
def _rt_row(k, n_prompt=8, pre=3, code=12, post=2):
    ids = list(range(100 + k, 100 + k + n_prompt)) + list(range(900, 900 + pre)) + \
        list(range(2000 + 31 * k, 2000 + 31 * k + code)) + list(range(950, 950 + post)) + [B.EOS]
    return {"input_ids": ids, "loss_start": n_prompt}, (pre, pre + code)


def _write_rt(tmp, n, stratum="repair_t2", over=None, name="rt", task0=0):
    rows, meta = [], []
    for k in range(n):
        r, span = _rt_row(k + task0)
        rows.append(r)
        meta.append({"task": f"t{k + task0}", "group": k, "role": "pos", "weight": 1.0,
                     "tokens": len(r["input_ids"]) - r["loss_start"], "code_span": list(span),
                     "code_spans_nocomment": [list(span)], "stratum": stratum if not callable(stratum) else stratum(k)})
    for i, o in (over or {}).items():
        meta[i].update(o)
    path = tmp / f"{name}.rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(path) + ".meta.json").write_text(json.dumps(meta))
    idx = {T.tokens_hex(r["input_ids"][:-1]): tmp / "entries" / f"{name}{i}" for i, r in enumerate(rows)}
    return path, idx


def test_sft_full_mask_covers_every_turn2_token_incl_eos(tmp_path):
    path, idx = _write_rt(tmp_path, 3)
    groups, sha, strata = B.load_rt_groups(path, idx, 8192)
    assert len(groups) == 3 and all(len(g) == 1 for g in groups) and strata == {"repair_t2": 3} and len(sha) == 64
    for g in groups:
        p = g[0]
        n = len(p["input_ids"]) - p["loss_start"]
        assert p["mask"].all() and p["mask"].shape == (n,) and p["mask_info"]["m_size"] == n
        w = B.sft_diff_scale(p["mask"])(None)  # the training loop's cotangent on this row
        assert np.allclose(w, 1.0 / n) and w[-1] == np.float32(1.0 / n)  # EOS supervised too
        assert p["code_span"][0] > 0  # prose before the code is inside the supervised span


def test_rt_loader_refusals(tmp_path):
    for over, match in (({0: {"stratum": "test_only"}}, "test_only"), ({1: {"stratum": "ho_solve"}}, "ho_solve"),
                        ({2: {"stratum": None}}, "stratum"), ({0: {"code_span": [0, 999]}}, "code_span")):
        path, idx = _write_rt(tmp_path, 3, over=over)
        with pytest.raises(SystemExit, match=match):
            B.load_rt_groups(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 3, over={1: {"group": 0}})  # two rows in one group
    with pytest.raises(SystemExit, match="exactly one positive"):
        B.load_rt_groups(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 3, over={1: {"role": "neg", "weight": -1.0, "group": 0}})
    with pytest.raises(SystemExit):
        B.load_rt_groups(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 3)
    idx.pop(next(iter(idx)))
    with pytest.raises(SystemExit, match="no prefix entry"):
        B.load_rt_groups(path, idx, 8192)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    rows[0]["input_ids"][-1] = 5  # no EOS
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    idx = {T.tokens_hex(r["input_ids"][:-1]): tmp_path / f"e{i}" for i, r in enumerate(rows)}
    with pytest.raises(SystemExit, match="EOS"):
        B.load_rt_groups(path, idx, 8192)
    assert meta[0]["stratum"] == "repair_t2"


def test_rt_heldout_loader(tmp_path):
    path, idx = _write_rt(tmp_path, 6, stratum=lambda k: "ho_solve" if k < 3 else "ho_fail", name="ho")
    groups, sha, counts = B.load_rt_heldout(path, idx, 8192)
    assert counts == {"ho_solve": 3, "ho_fail": 3}
    path, idx = _write_rt(tmp_path, 4, stratum=lambda k: "ho_solve" if k < 3 else "ho_fail", name="ho2")
    with pytest.raises(SystemExit, match=">= 3 rows per stratum"):
        B.load_rt_heldout(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 6, name="ho3")  # training stratum in the held-out file
    with pytest.raises(SystemExit):
        B.load_rt_heldout(path, idx, 8192)


# ------------------------------------------------------------------------------------------------ schedule / judged
def test_rt_schedule():
    assert B.rt_schedule(150) == (76, (19, 38, 57, 76), (38, 76), 38)
    assert B.rt_schedule(60) == (30, (8, 15, 22, 30), (15, 30), 15)
    assert B.rt_schedule(200) == (100, (25, 50, 75, 100), (50, 100), 50)
    for g in (59, 401):
        with pytest.raises(SystemExit):
            B.rt_schedule(g)


def test_rt_judged_every_branch():
    assert B.rt_judged({38: -0.001, 76: -0.010}, 38, 76)[:2] == (76, "E2")
    assert B.rt_judged({38: -0.010, 76: -0.015}, 38, 76)[:2] == (76, "E2")  # the bar itself is within
    assert B.rt_judged({38: -0.010, 76: -0.020}, 38, 76)[:2] == (38, "E1")
    assert B.rt_judged({38: -0.030, 76: -0.020}, 38, 76)[:2] == (38, "DRIFTED")
    assert B.rt_judged({38: -0.001}, 38, 76)[:2] == (38, "UNDECIDABLE")
    assert B.rt_judged({38: float("nan"), 76: 0.0}, 38, 76)[:2] == (38, "UNDECIDABLE")
    assert B.rt_judged({38: None, 76: 0.0}, 38, 76)[:2] == (38, "UNDECIDABLE")


# ------------------------------------------------------------------------------------------------ reads
def test_rt_reads(tmp_path):
    path, idx = _write_rt(tmp_path, 8, stratum=lambda k: "ho_solve" if k < 4 else "ho_fail", name="ho")
    groups, _, _ = B.load_rt_heldout(path, idx, 8192)
    rows = [g[0] for g in groups]
    ref = {B.R0.row_id(r): -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32) for r in rows}
    lps = {}
    for r in rows:
        lp = -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32)
        lp += 0.2 if r["stratum"] == "ho_solve" else -0.1
        lps[B.R0.row_id(r)] = lp
    rd = B.repair_ho_read(rows, lps, ref)
    assert rd["n_solve"] == 4 and rd["n_fail"] == 4
    assert rd["dP_solve"] == pytest.approx(0.2, abs=1e-6) and rd["dP_fail"] == pytest.approx(-0.1, abs=1e-6)
    assert rd["contrast"] == pytest.approx(0.3, abs=1e-6) and rd["p_solve_up"] == pytest.approx(1 / 16)
    assert rd["p_contrast"] < 0.05  # 1 / C(8, 4) = 0.014 exactly; seeded estimate
    z = B.repair_ho_read(rows, {k: v.copy() for k, v in ref.items()}, ref)
    assert z["dP_solve"] == 0.0 and all(x["dP_full"] == 0.0 for x in z["rows"]) and z["p_contrast"] > 0.5
    tr = B.train_read_rt(groups, lps, ref)
    assert tr["masked_nll"]["mean"] == pytest.approx(0.95, abs=1e-6)
    assert tr["dP_full"] == pytest.approx(0.05, abs=1e-6) and tr["dP_code"] == pytest.approx(0.05, abs=1e-6)
    assert B.label_perm_p([1.0, 1.0], []) != B.label_perm_p([1.0, 1.0], [])  # nan when a side is empty
    assert B.drift_of({"rows": [{"c_full": -0.01}, {"c_full": -0.03}]}) == pytest.approx(-0.02)


# ------------------------------------------------------------------------------------------------ end-to-end (FakeB20)
def _rt_setup(tmp, n_train=60, n_rho=6):
    """test_b20_sft_diff's harness (real init_lora / export / save_ckpt / entry receipts) with RT data: positive-only
    training groups, the 40 round-0 held-out groups, and a repair held-out file (3 ho_solve + 3 ho_fail)."""
    import hashlib
    import test_b20_sft_diff as H
    ents = tmp / "entries"
    counter = [0]
    ho, hmeta = H._groups_file(tmp, "round0.rows.jsonl", 40, "ho", counter, ents, 20, training=False)
    (tmp / "ho-groups.txt").write_text("".join(f"{m['group']}\t{m['task']}\n" for m in hmeta if m["role"] == "pos"))

    def pos_file(name, n, strat, task):
        rows, meta = [], []
        for k in range(n):
            base_tok = 50000 + 100 * counter[0]
            counter[0] += 1
            ids = list(range(base_tok, base_tok + 8)) + [900, 901, 902] + list(range(base_tok + 20, base_tok + 40)) + [950, B.EOS]
            rows.append({"input_ids": ids, "loss_start": 8})
            meta.append({"task": task(k), "group": k, "role": "pos", "weight": 1.0, "tokens": len(ids) - 8,
                         "code_span": [3, 23], "code_spans_nocomment": [[3, 23]], "stratum": strat(k)})
            H._entry_dir(ents / f"rt{counter[0]}", ids, 20)
        p = tmp / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        Path(str(p) + ".meta.json").write_text(json.dumps(meta))
        return p
    data = pos_file("rt.rows.jsonl", n_train, lambda k: "repair_t2", lambda k: f"tr{k}")
    rho = pos_file("rt-ho.rows.jsonl", n_rho, lambda k: "ho_solve" if k < n_rho // 2 else "ho_fail", lambda k: f"dv{k}")
    (tmp / "bind.json").write_text(json.dumps([{"producer": "dsv41-cpu", "binding_sha256": "b" * 64}]))
    (tmp / "base.json").write_text(json.dumps({"base_identity": {"fake": True}}))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    return ["--pack", str(tmp / "pack"), "--entries", str(ents), "--data", str(data), "--arm", "RT1-TEST",
            "--data-sha", sha(data), "--train-bindings", str(tmp / "bind.json"), "--heldout-data", str(ho),
            "--heldout-groups", str(tmp / "ho-groups.txt"), "--base-identity", str(tmp / "base.json"), "--lr", "5e-5",
            "--no-power-check", "--objective", "sft_full", "--variant", "RT1-Q", "--repair-heldout", str(rho),
            "--repair-heldout-sha", sha(rho)]


def test_main_rt_full_end_to_end_fakeb20(tmp_path, monkeypatch):
    import test_b20_sft_diff as H
    H._patch(monkeypatch)
    out = tmp_path / "run"
    B.main(_rt_setup(tmp_path) + ["--out", str(out)])
    run = json.loads((out / "run.json").read_text())
    assert run["mode"] == "FULL" and run["steps_total"] == 30 and run["ckpt_steps"] == [8, 15, 22, 30]
    assert run["judged"] == "rt_judged" and run["rt"]["read_steps"] == [15, 30] and run["prereg"]["objective"] == "sft_full"
    assert run["strata"] == {"repair_t2": 60} and run["masked_tokens_per_epoch"] == 60 * 25 and run["mask_frac"]["mean"] == 1.0
    assert run["ref_reused"] == {"heldout": False, "train_subset": False, "repair_ho": False}
    assert run["init"]["source"] == "fresh" and run["init"]["comp_wkv"] == []
    assert set(H.FakeB20.calls) == {"pos"} and len(H.FakeB20.calls) == 2 * 60
    assert sorted(p.name for p in out.glob("heldout-step-*.json")) == [f"heldout-step-{s:06d}.json" for s in (0, 15, 30)]
    cfg = json.loads((out / "ckpt" / "step-000030" / "adapter" / "adapter_config.json").read_text())
    assert cfg["training"]["objective"] == "sft_full" and cfg["adapter_layers"] == list(range(21, 40))
    rd0 = json.loads((out / "heldout-step-000000.json").read_text())
    assert rd0["drift"] == 0.0 and rd0["train"]["dP_full"] == 0.0 and rd0["repair_ho"]["n_solve"] == 3
    rd = json.loads((out / "heldout-step-000030.json").read_text())
    assert rd["train"]["masked_nll_drop"] != 0.0 and rd["drift"] != 0.0 and rd["repair_ho"]["dP_solve"] != 0.0
    j = json.loads((out / "RT_JUDGED.json").read_text())
    d15 = json.loads((out / "heldout-step-000015.json").read_text())["drift"]
    assert (j["step"], j["label"]) == B.rt_judged({15: d15, 30: rd["drift"]}, 15, 30)[:2]
    assert (out / "JUDGED").read_text().strip().endswith(f"step-{j['step']:06d}") and (out / "FULL").exists()


def test_main_rt_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    """The RT run power-stopped after step 17 (past the E1 read at 15) and resumed with --resume / --resume-run ends in
    the SAME step-30 adapter as the uninterrupted run, judges with the original run's E1 drift, and skips nothing."""
    import test_b20_sft_diff as H
    H._patch(monkeypatch)
    argv = _rt_setup(tmp_path)
    full = tmp_path / "full"
    B.main(argv + ["--out", str(full)])
    H._patch(monkeypatch)
    calls = {"n": 0}

    def midrun(rec=None, stop_pct=15):
        calls["n"] += 1
        return "battery 14%" if calls["n"] == 17 else None
    monkeypatch.setattr(B.power, "midrun", midrun)
    monkeypatch.setattr(B.power, "recharge_pause", lambda log: 0.0)
    monkeypatch.setattr(B.power, "preflight", lambda: None)
    a1 = [x for x in argv if x != "--no-power-check"]
    with pytest.raises(SystemExit, match="power stop"):
        B.main(a1 + ["--out", str(tmp_path / "r")])
    assert (tmp_path / "r" / "heldout-step-000015.json").exists() and (tmp_path / "r" / "ckpt" / "step-000017").exists()
    B.main(argv + ["--out", str(tmp_path / "r2"), "--resume", str(tmp_path / "r" / "ckpt" / "step-000017"),
                   "--resume-run", str(tmp_path / "r")])
    fa = T.load_tensors(full / "ckpt" / "step-000030" / "adapter" / "adapter.safetensors")
    ra = T.load_tensors(tmp_path / "r2" / "ckpt" / "step-000030" / "adapter" / "adapter.safetensors")
    assert set(fa) == set(ra) and all(np.array_equal(fa[k], ra[k]) for k in fa)
    j = json.loads((tmp_path / "r2" / "RT_JUDGED.json").read_text())
    jf = json.loads((full / "RT_JUDGED.json").read_text())
    assert j["drift"] == jf["drift"] and (j["step"], j["label"]) == (jf["step"], jf["label"])
    assert Path(j["ckpt"]).exists() and (tmp_path / "r2" / "JUDGED").read_text().strip() == j["ckpt"]


# ------------------------------------------------------------------------------------------------ RT1-P (q+o pilot)
def test_rt1p_prereg_sites_rank_alpha_lr():
    P = B.PREREG_RT
    assert P["variants"] == ("RT1-Q", "RT1-KV", "RT1-P")
    assert P["variant_lora"] == {"RT1-P": {"sites": "wq_a,wq_b,wo_b", "rank": 16, "alpha": 32.0, "lr_choices": (5e-5,)}}
    a = B.parse_args(_argv(**{"--variant": "RT1-P"}))
    assert B.check_prereg(a) == (None, None, None, "FULL")
    assert B.lora_cfg(a) == ("wq_a,wq_b,wo_b", 16, 32.0) and B.model_sites(a) == ("wq_a", "wq_b", "wo_b")
    ck = B._CkArgs(a)
    assert (ck.rank, ck.alpha, ck.objective) == (16, 32.0, "sft_full")
    for argv in (_argv(**{"--variant": "RT1-P", "--lr": "1e-4"}), _argv(**{"--variant": "RT1-P"}) + ["--comp-wkv"]):
        with pytest.raises(SystemExit):
            B.check_prereg(B.parse_args(argv))
    # RT1-Q / RT1-KV / B20 keep the 8-site r64 a128 values
    q = B.parse_args(_argv())
    assert B.lora_cfg(q) == (B.PREREG["sites"], 64, 128.0) and len(B.model_sites(q)) == 8
    assert B.lora_cfg(None) == (B.PREREG["sites"], 64, 128.0) and len(B.model_sites()) == 8
    b20 = B.parse_args(_argv(**{"--objective": None, "--variant": "RT1-P", "--repair-heldout": None,
                                "--repair-heldout-sha": None, "--lr": "1e-4"}))
    assert B.lora_cfg(b20) == (B.PREREG["sites"], 64, 128.0)  # a stray --variant never changes a B20 run's adapter


def test_main_rt1p_end_to_end_exports_the_pilot_adapter(tmp_path, monkeypatch):
    import test_b20_sft_diff as H
    H._patch(monkeypatch)
    out = tmp_path / "run"
    argv = _rt_setup(tmp_path)
    argv[argv.index("RT1-Q")] = "RT1-P"
    B.main(argv + ["--out", str(out)])
    run = json.loads((out / "run.json").read_text())
    assert run["sites"] == ["wq_a", "wq_b", "wo_b"] and run["rt"]["variant"] == "RT1-P"
    assert (run["rt"]["rank"], run["rt"]["alpha"]) == (16, 32.0) and run["init"]["rank"] == 16
    for s in ("step-000008", "step-000030"):
        d = out / "ckpt" / s / "adapter"
        cfg = json.loads((d / "adapter_config.json").read_text())
        assert (cfg["rank"], cfg["alpha"]) == (16, 32.0) and cfg["adapter_layers"] == list(range(21, 40))
        t = T.load_tensors(d / "adapter.safetensors")
        assert len(t) == 19 * 3 * 2
        assert all(any(f".{x}." in k for x in ("wq_a", "wq_b", "wo_b")) for k in t), sorted(t)[:4]
        assert all((v.shape[1] if k.endswith("lora_a") else v.shape[0]) == 16 for k, v in t.items())
    t30 = T.load_tensors(out / "ckpt" / "step-000030" / "adapter" / "adapter.safetensors")
    assert any(np.any(v) for k, v in t30.items() if k.endswith("lora_b"))


def test_main_rt1p_resume_refuses_an_rt1q_checkpoint(tmp_path, monkeypatch):
    import test_b20_sft_diff as H
    H._patch(monkeypatch)
    argv = _rt_setup(tmp_path)
    q = tmp_path / "q"
    B.main(argv + ["--out", str(q)])
    H._patch(monkeypatch)
    p_argv = list(argv)
    p_argv[p_argv.index("RT1-Q")] = "RT1-P"
    with pytest.raises(SystemExit) as ei:
        B.main(p_argv + ["--out", str(tmp_path / "p"), "--resume", str(q / "ckpt" / "step-000015"), "--resume-run", str(q)])
    print("refusal:", ei.value)
    assert "init_sha256" in str(ei.value) or "do not match" in str(ei.value)
