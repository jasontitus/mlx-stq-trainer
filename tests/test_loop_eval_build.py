"""tools/loop_eval_build.py E3 'stop' items: a thinking-mode prompt (effort max) + a reasoning prefix cut well before the
trace's own </think>, scored after a warm-up skip, with the stop id the real </think> token."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import loop_eval_build as B  # noqa: E402

TOK = Path("/Volumes/Mover/model-work/loop/tokenizer-r1-snapshot/tokenizer.json")


@pytest.mark.skipif(not TOK.exists(), reason="DeepSeek tokenizer snapshot not on this host")
def test_think_prefix_items():
    enc = B.Enc(TOK)
    long_r = " ".join(f"step {i} check the invariant" for i in range(900))
    rows = [{"prompt": "Count inversions.", "reasoning": long_r, "src_id": "a"},
            {"prompt": "Too short.", "reasoning": "just answer", "src_id": "b"}]
    items = B.think_prefix_items(rows, enc, 10, random.Random(0), prefix_tokens=512, skip=64)
    assert [it["src_id"] for it in items] == ["a"]  # the short trace cannot be cut mid-reasoning
    it = items[0]
    text = enc.decode(it["input_ids"], skip_special_tokens=False)
    assert "Reasoning Effort: 100" in text
    assert it["input_ids"][-20:] == enc.ids(long_r)[:512][-20:]  # the prefix ends exactly at the cut
    assert "</think>" not in text and it["stop_id"] == enc.think_end and it["kind"] == "stop"
    p_len = len(it["input_ids"]) - 512
    assert it["loss_start"] == p_len + 64 and it["full_reasoning_tokens"] > 512 + 1024
