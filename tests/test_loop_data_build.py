"""tools/loop_data_build.py on conversations (CPU, the real tokenizer, no model): the `agent` source kind (train split
only, full multi-turn render, loss mask, think spans, truncation at assistant-turn ends, refusals counted), the old
`messages` path rendering every turn, eval exclusion by task id, and the manifest's counts."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_dsv41_turns import TOK, TOOLS

from exl3_mlx import dsv41_turns as DT

TREE = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not TOK.exists(), reason=f"no DeepSeek-V4.1 tokenizer at {TOK}")


def _call(cid, cmd):
    return {"id": cid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}


def _traj(i, *, steps=2, split="train", task=None, effort=None, bad=False, tools=TOOLS):
    msgs = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": f"Task {i}: make the tests in repo {i} pass. " + "Context. " * 8}]
    for s in range(steps):
        msgs.append({"role": "assistant", "content": "", "reasoning_content": f"Step {s}: run the tests.",
                     "tool_calls": [_call(f"c{s}", f"pytest -q tests/test_{s}.py")]})
        if bad and s == 0:
            msgs[-1]["tool_calls"][0]["function"]["arguments"] = "not json"
        msgs.append({"role": "tool", "tool_call_id": f"c{s}", "name": "bash",
                     "content": f"FAILED tests/test_{s}.py::test_x - AssertionError\n" + "log line\n" * 20})
    msgs.append({"role": "assistant", "content": "All tests pass now.", "reasoning_content": "Done."})
    return {"id": f"traj{i}", "source": "swe-test", "repo": f"org/repo{i}", "task_id": task or f"task-{i}",
            "effort": effort, "split": split, "tools": tools, "messages": msgs}


def _build(tmp_path, sources, *extra):
    out = tmp_path / "out"
    cmd = [sys.executable, str(TREE / "tools/loop_data_build.py"), "--tokenizer", str(TOK), "--out", str(out)]
    for s in sources:
        cmd += ["--source", s]
    r = subprocess.run(cmd + list(extra), capture_output=True, text=True, env={"PYTHONPATH": str(TREE / "src")})
    assert r.returncode == 0, r.stderr
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    return rows, json.loads((out / "manifest.json").read_text()), out


def test_agent_source(tmp_path):
    trajs = [_traj(0), _traj(1, steps=6), _traj(2, split="heldout"), _traj(3, bad=True), _traj(4, effort=87),
             _traj(5, task="banned-task"), _traj(6, tools=None)]
    p = tmp_path / "agent.jsonl"
    p.write_text("".join(json.dumps(t) + "\n" for t in trajs))
    ex = tmp_path / "eval_items.jsonl"
    ex.write_text(json.dumps({"id": "ev0", "task_id": "banned-task", "prompt_text": "unrelated", "input_ids": [0]})
                  + "\n")
    tenc = DT.TurnEncoder(TOK)
    full1 = DT.conversation_row(tenc, trajs[1]["messages"], TOOLS)
    one = DT.conversation_row(tenc, trajs[0]["messages"], TOOLS)
    cap = len(one["input_ids"]) + 40  # traj 0 fits, traj 1 (6 tool steps) must be cut
    assert len(full1["input_ids"]) - 1 > cap
    rows, man, out = _build(tmp_path, [f"agent:{p}"], "--max-tokens", str(cap), "--exclude", str(ex))
    by = {r["src_id"]: r for r in rows}
    assert set(by) == {"traj0", "traj1", "traj4", "traj6"}  # heldout skipped, bad args refused, banned task excluded
    assert man["skipped_not_train"] == 1 and man["dropped_conversation"] == {"bad_tool_arguments": 1}
    assert man["dropped_excluded"] == 1
    r0 = by["traj0"]
    assert r0["input_ids"] == one["input_ids"] and r0["loss_mask"] == one["loss_mask"]
    assert r0["kind"] == "sup" and r0["source"] == "agent" and r0["task_id"] == "task-0" and r0["origin"] == "swe-test"
    assert r0["turns_supervised"] == 3 and len(r0["think_spans"]) == 3 and r0["mode"] == "think"
    r1 = by["traj1"]
    assert r1["truncated"] and r1["turns_kept"] < r1["turns_total"] == 7 and len(r1["input_ids"]) - 1 <= cap
    assert r1["input_ids"] == full1["input_ids"][:len(r1["input_ids"])]  # with tools a cut is a prefix
    assert r1["input_ids"][-1] == tenc.eos and r1["loss_mask"][-1] == 1  # ends on an assistant <eos>
    assert by["traj4"]["effort"] == 87 and r0["effort"] == 50
    labels6 = DT.labels_of(by["traj6"]["segments"], len(by["traj6"]["input_ids"]))
    assert "asst_history" in labels6 and by["traj6"]["turns_supervised"] == 1  # no tools: earlier thoughts dropped
    for r in rows:
        assert len(r["loss_mask"]) == len(r["input_ids"]) and r["loss_mask"][r["loss_start"]] == 1
        assert sum(r["loss_mask"][:r["loss_start"]]) == 0 and sum(r["loss_mask"]) == r["sup_tokens"]
        assert all(r["input_ids"][e] == tenc.think_end for _, e in r["think_spans"])
    c = man["conversation"]
    assert c["rows"] == 4 and c["truncated_rows"] == 1 and c["turns_dropped"] == r1["turns_total"] - r1["turns_kept"]
    assert c["turns_kept"] == sum(r["turns_kept"] for r in rows) and 0 < c["supervised_frac"] < 1
    toks = sum(len(r["input_ids"]) - 1 for r in rows)
    assert man["entry_bytes_per_token"] == 40960 and man["est_entry_gb"] == round(toks * 40960 / 1e9, 1)
    assert man["supervised_frac"] == round(sum(r["sup_tokens"] for r in rows) / toks, 4)
    npz = np.load(out / "rows.npz")
    assert sorted(npz.files) == sorted(f"row_{r['id']}" for r in rows)
    assert all(np.array_equal(npz[f"row_{r['id']}"], np.asarray(r["input_ids"][:-1])) for r in rows)


def test_messages_rows_render_every_turn(tmp_path):
    """The old `messages` path kept only the last user + assistant; now the whole conversation is in the row."""
    conv = {"id": "m1", "messages": [{"role": "user", "content": "First question about apples."},
                                     {"role": "assistant", "content": "Apples are red."},
                                     {"role": "user", "content": "Second question about pears."},
                                     {"role": "assistant", "content": "Pears are green."}]}
    single = {"id": "s1", "prompt": "Single prompt here.", "answer": "Single answer."}
    p = tmp_path / "traces.jsonl"
    p.write_text(json.dumps(conv) + "\n" + json.dumps(single) + "\n")
    rows, man, _ = _build(tmp_path, [f"traces:{p}"], "--think-frac", "0")
    tenc = DT.TurnEncoder(TOK)
    by = {r["src_id"]: r for r in rows}
    text = tenc.decode(by["m1"]["input_ids"], skip_special_tokens=False)
    assert "apples" in text and "pears" in text and by["m1"]["turns_supervised"] == 2
    assert "loss_mask" not in by["s1"]  # single-turn prompt/answer rows keep the old form
    assert man["conversation"]["rows"] == 1
