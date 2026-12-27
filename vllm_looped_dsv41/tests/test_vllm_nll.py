"""vllm_nll against a fake OpenAI completions server that returns vLLM-shaped prompt_logprobs."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vllm_nll as V  # noqa: E402


def fake_lp(j, tid):  # a deterministic log-prob per (position, token)
    return -0.01 * (j + 1) - 0.001 * tid


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids = body["prompt"]
        pl = [None] + [{str(t): {"logprob": fake_lp(j, t), "rank": 1}, "99999": {"logprob": -9.0}}
                       for j, t in enumerate(ids) if j > 0]
        out = json.dumps({"choices": [{"prompt_logprobs": pl, "text": "x"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    s = HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=s.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def test_positions_follow_loop_eval():
    assert V.positions({"kind": "nll", "loss_start": 2, "input_ids": [1, 2, 3, 4]}) == [2, 3]
    it = {"kind": "nll_mask", "loss_start": 1, "input_ids": [1, 2, 3, 4], "loss_mask": [0, 1, 0, 1]}
    assert V.positions(it) == [1, 3]
    with pytest.raises(ValueError):
        V.positions({"kind": "choice", "loss_start": 1, "input_ids": [1, 2], "id": "x"})
    with pytest.raises(ValueError, match="zero scored positions"):
        V.positions({"kind": "nll", "loss_start": 4, "input_ids": [1, 2, 3, 4], "id": "empty_nll"})
    with pytest.raises(ValueError, match="zero scored positions"):
        V.positions({"kind": "nll_mask", "loss_start": 1, "input_ids": [1, 2, 3], "loss_mask": [0, 0, 0], "id": "empty_mask"})


def test_score_resume_pairing_and_guards(server, tmp_path):
    d = tmp_path / "pilot-val"
    d.mkdir()
    # duplicate ids (the pilot val reuses row ids across sources) and one kind that is not scored
    items = [{"id": "dup" if k < 2 else f"r{k}", "task": "a" if k % 2 else "b", "kind": "nll", "loss_start": 2,
              "input_ids": [5, 6, 7 + k, 8, 9]} for k in range(4)]
    items.append({"id": "c", "task": "a", "kind": "choice", "loss_start": 1, "input_ids": [1, 2]})
    f = d / "items.jsonl"
    f.write_text("".join(json.dumps(i) + "\n" for i in items))
    out = tmp_path / "out"
    args = ["--server", server, "--model", "m", "--items", str(f), "--out", str(out), "--concurrency", "2"]
    V.main(["score", "--arm", "stock", "--spec", "stock official"] + args)
    V.main(["score", "--arm", "stock", "--spec", "stock official"] + args)  # resume: nothing rescored
    sha = V.items_sha(f)
    res, meta, err = V.arm_paths(out, "stock", sha)
    rows = V.read_jsonl(res)
    assert sorted(r["i"] for r in rows) == [0, 1, 2, 3]  # both "dup" rows kept, the choice item skipped
    r0 = next(r for r in rows if r["i"] == 0)
    want = -(fake_lp(2, 7) + fake_lp(3, 8) + fake_lp(4, 9)) / 3
    assert abs(r0["nll"] - want) < 1e-12 and r0["n_tokens"] == 3
    with pytest.raises(SystemExit):  # same arm name, other spec: refused
        V.main(["score", "--arm", "stock", "--spec", "something else"] + args)
    # a second arm 10% better on every item, written in a different order
    res2, meta2, _ = V.arm_paths(out, "loop", sha)
    res2.write_text("".join(json.dumps({**r, "nll": r["nll"] * 0.9}) + "\n" for r in reversed(rows)))
    meta2.write_text(json.dumps({"spec": "loop B", "model": "m", "items_sha256": sha}))
    V.main(["compare", "--out", str(out), "--base", "stock", "--arm", "loop", "--items", str(f)])
    s = json.loads((out / f"compare.loop-vs-stock.{sha[:12]}.json").read_text())
    g = s["groups"]["all"]
    assert g["n"] == 4 and g["wins"] == 4 and g["losses"] == 0
    assert abs(g["rel"] + 0.1) < 1e-9
    assert set(s["groups"]) == {"all", "task=a", "task=b"}
