"""tools/bench/summarize_benchmarks.py on small results directories, as run_vllm_fullres_eval.sh leaves them."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "bench"))
import summarize_benchmarks as B  # noqa: E402


def _run(tmp_path, rows, metrics):
    """Four problems, two of them in smoke4 -> the board."""
    bench, arm = tmp_path / "bench", tmp_path / "arm"
    for d in (bench, arm):
        d.mkdir()
    (bench / "lcb_smoke4.txt").write_text("a b")
    (bench / "lcb_all33.txt").write_text("a b c d")
    (arm / "results.jsonl").write_text("".join(json.dumps(
        {"question_id": q, "passed": True, "completion_tokens": 600, "wall_s": 60}) + "\n" for q in rows))
    (arm / "subsets_summary.json").write_text(json.dumps({"_batch_metrics": metrics}))
    B.main(["--bench-root", str(bench), "--run", f"x::host::vllm::{arm / 'results.jsonl'}",
            "--json-out", str(tmp_path / "board.json")])
    return json.loads((tmp_path / "board.json").read_text())


def test_batch_speed_is_given_for_the_whole_run_only(tmp_path, capsys):
    board = _run(tmp_path, "abcd", {"batch_wall_s": 120})
    assert (board["all33"]["x"]["batch_tok_per_s"], board["all33"]["x"]["batch_wall_min"]) == (20.0, 2.0)
    smoke = board["smoke4"]["x"]
    assert smoke["pass"] == 2 and smoke["batch_tok_per_s"] is None and smoke["batch_wall_min"] is None
    assert smoke["req_tok_per_s"] == 10.0
    assert ["(batch 2.0m)" in x for x in capsys.readouterr().out.splitlines()[2:]] == [False, True]
