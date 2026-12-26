"""tools/loop_data_build.py keeps the effort a single-turn trace was sampled with (CPU, a toy tokenizer, no model)."""
import json
import subprocess
import sys
from pathlib import Path

from test_packing_and_fast_encode import _make_dsv41_toy_tokenizer

from exl3_mlx.dsv41_chat import BOS, SYSTEM, USER, Encoder, effort_line

TREE = Path(__file__).resolve().parent.parent


def _row(i, n, effort, **kw):
    r = {"id": f"r{i}", "prompt": f"question {i}", "answer": "b", "reasoning": "a" * n, **kw}
    return r if effort == "unset" else dict(r, effort=effort)


def test_recorded_effort_is_the_header_and_only_unlabelled_rows_use_the_length(tmp_path):
    tok = _make_dsv41_toy_tokenizer(tmp_path)
    want = {}
    rows = []
    for i, (n, effort, header) in enumerate([
            (100, 75, 75), (9000, 75, 75), (3000, 50, 50), (100, "high", 75), (3000, 100, 100),  # as sampled
            (100, "unset", 50), (3000, None, 75), (9000, "unset", 100)]):  # no record: by length, as before
        rows.append(_row(i, n, effort))
        want[f"r{i}"] = ("think", header)
    rows.append({"id": "direct", "prompt": "question d", "answer": "b", "reasoning": None, "effort": None})
    rows.append(_row(99, 20000, 75))  # too long with its reasoning: the direct form, which has no effort header
    want |= {"direct": ("direct", None), "r99": ("direct", None)}
    (tmp_path / "t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = subprocess.run([sys.executable, str(TREE / "tools/loop_data_build.py"), "--tokenizer", str(tok), "--out",
                        str(tmp_path / "out"), "--source", f"traces:{tmp_path / 't.jsonl'}", "--think-frac", "1.0",
                        "--max-tokens", "12000"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    got = {r["src_id"]: r for r in map(json.loads, (tmp_path / "out" / "rows.jsonl").read_text().splitlines())}
    assert {k: (r["mode"], r["effort"]) for k, r in got.items()} == want
    enc = Encoder(tok)
    for k, (_, header) in want.items():
        head = SYSTEM + effort_line(header) if header else USER
        assert enc.ids(BOS + head) == got[k]["input_ids"][:len(enc.ids(BOS + head))], k
