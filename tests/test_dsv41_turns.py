"""The multi-turn DeepSeek-V4.1 renderer (exl3_mlx.dsv41_turns) against sushi: the release encoder's renders sushi pins
(tests/fixtures/dsv41_template_cases.json), and many more conversations rendered by jinja2 from sushi's own template
(tests/fixtures/dsv41_chat_template.jinja) under transformers' chat-template environment, text byte for byte and
tokens id for id; plus the labels, the loss mask, think spans, truncation at turn ends, and the single-turn API."""
import json
import os
import random
from pathlib import Path

import pytest

from exl3_mlx import dsv41_turns as DT
from exl3_mlx.dsv41_chat import Encoder

FIX = Path(__file__).resolve().parent / "fixtures"
TOK = Path(os.environ.get("DSV41_TOKENIZER", "/Volumes/Mover/model-work/loop/tokenizer-r1-snapshot/tokenizer.json"))
need_tok = pytest.mark.skipif(not TOK.exists(), reason=f"no DeepSeek-V4.1 tokenizer at {TOK}")


# ------------------------------------------------------------------------------------------------- the jinja2 oracle
def _jinja():
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    assert jinja2.__version__ >= "3.1"  # the `items` filter
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):  # transformers' tojson
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.filters["tojson"] = tojson
    return env.from_string((FIX / "dsv41_chat_template.jinja").read_text())


def _server_messages(messages):
    """What sushi hands the template (independent of dsv41_turns): results in call order, arguments as objects
    ({} unless the JSON is an object), no empty reasoning_content."""
    msgs = []
    for m in messages:
        m = json.loads(json.dumps(m))
        if not m.get("reasoning_content"):
            m.pop("reasoning_content", None)
        for tc in m.get("tool_calls") or []:
            a = tc["function"]["arguments"]
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    a = {}
            tc["function"]["arguments"] = a if isinstance(a, dict) else {}
        msgs.append(m)
    calls, i = None, 0
    while i < len(msgs):
        if msgs[i]["role"] not in ("user", "tool"):
            if msgs[i]["role"] == "assistant" and msgs[i].get("tool_calls"):
                calls = msgs[i]["tool_calls"]
            i += 1
            continue
        end = i
        while end < len(msgs) and msgs[end]["role"] in ("user", "tool"):
            end += 1
        if calls and any(c.get("id") for c in calls):
            def place(m):
                return max([j for j, c in enumerate(calls) if c.get("id") and c["id"] == m.get("tool_call_id")] or [0])
            slots = [k for k in range(i, end) if msgs[k]["role"] == "tool"]
            for k, m in zip(slots, sorted([msgs[k] for k in slots], key=place)):
                msgs[k] = m
        i = end
    return msgs


def _oracle(tpl, c, agp=False):
    ctx = {"messages": _server_messages(c["messages"]), "add_generation_prompt": agp,
           "thinking_mode": "thinking" if c["thinking"] else "chat"}
    if c["effort"] is not None:
        ctx["reasoning_effort"] = {"medium": 62, "xhigh": 87}.get(c["effort"], c["effort"])  # what the server sends
    if c["tools"]:
        ctx["tools"] = c["tools"]
    return tpl.render(**ctx)


# ------------------------------------------------------------------------------------------------- conversations
TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command — returns stdout/stderr.",
                                      "parameters": {"type": "object", "properties": {
                                          "command": {"type": "string"}, "timeout": {"type": "integer"}},
                                          "required": ["command"]}}},
    {"type": "function", "function": {"name": "str_replace_editor", "description": "View/édit files 日本",
                                      "parameters": {"type": "object", "properties": {
                                          "command": {"type": "string", "enum": ["view", "create", "str_replace"]},
                                          "path": {"type": "string"}, "old_str": {"type": "string"},
                                          "new_str": {"type": "string"}, "view_range": {"type": "array"}}}}},
    {"type": "function", "function": {"name": "submit", "description": "Finish.", "parameters": {
        "type": "object", "properties": {}}}},
]
TEXTS = ["Fix the failing test in `pkg/util.py`.", "naïve café — 日本語のテキスト 中文 🎉 ok", "é (decomposed)",
         "line1\nline2\r\n\ttabbed  spaces ", "", "x" * 300, "def f(a, b):\n    return a<b>0 and {'k': [1, 2.5]}",
         "Error: command not found: pytestt\nexit code 127", "Traceback (most recent call last):\n  File \"a.py\"",
         "12345678901234567890 3.14159 -0.0 1e-7"]


def _args(g):
    pool = [{"command": "ls -la /repo && cat setup.cfg"}, {"command": "python -m pytest -q tests/", "timeout": 120},
            {"command": "view", "path": "/repo/pkg/util.py", "view_range": [1, 40]},
            {"command": "str_replace", "path": "/repo/a.py", "old_str": "x = 1\n", "new_str": "x = 2  # é 日本\n"},
            {}, {"flag": True, "none": None, "nested": {"a": [1, {"b": "c"}], "f": 0.5}, "big": 12345678901234567890},
            {"s": "quote \" and backslash \\ and <tag>"}]
    a = g.choice(pool)
    return json.dumps(a, ensure_ascii=g.random() < 0.5)


def _conv(seed):
    g = random.Random(seed)
    tools = g.choice([None, None, [], TOOLS, TOOLS[:1], TOOLS])
    thinking = g.random() < 0.6
    effort = g.choice([None, "low", "high", "max", "medium", "xhigh", 1, 37, 100]) if thinking else None
    msgs = []
    if g.random() < 0.6:
        msgs.append({"role": "system", "content": g.choice(TEXTS[:4] + ["You are a coding agent."])})
    n_users = g.randint(1, 3)
    cid = 0
    for u in range(n_users):
        if u and g.random() < 0.2:
            msgs.append({"role": "system", "content": "Late note: be terse."})
        msgs.append({"role": "user", "content": g.choice(TEXTS)})
        if g.random() < 0.15:
            msgs.append({"role": "user", "content": "And also this."})
        for _ in range(g.randint(0, 3) if tools is not None else g.randint(0, 1)):
            calls = []
            for _ in range(g.randint(1, 3)):
                cid += 1
                name = g.choice(["bash", "str_replace_editor", "submit"])
                calls.append({"id": f"call_{cid}", "type": "function",
                              "function": {"name": name, "arguments": _args(g)}})
            rc = g.choice([None, "", "Let me look at the file first.", "思考：先运行测试。", "a" * 50])
            msgs.append({"role": "assistant", "content": g.choice(["", "", "Running it.", "On it — 日本"]),
                         "reasoning_content": rc, "tool_calls": calls})
            res = [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                    "content": g.choice(TEXTS[1:] + ["OK", "Error: file not found"])} for c in calls]
            if g.random() < 0.4:
                g.shuffle(res)
            if g.random() < 0.1:
                res.insert(g.randint(0, len(res)), {"role": "user", "content": "(interjection)"})
            msgs += res
        msgs.append({"role": "assistant", "content": g.choice(TEXTS[:4] + ["Done.", "The fix is in."]),
                     "reasoning_content": g.choice([None, "", "Tests pass now.", "Ok — vérifié ✓"])})
    return {"messages": msgs, "tools": tools, "thinking": thinking, "effort": effort}


HAND = [
    # a SWE-style trajectory with reasoning on every turn and a tool error
    {"messages": [{"role": "system", "content": "You are an agent."},
                  {"role": "user", "content": "Fix bug #12."},
                  {"role": "assistant", "content": "", "reasoning_content": "Look first.", "tool_calls": [
                      {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}},
                      {"id": "b", "type": "function", "function": {"name": "bash",
                                                                   "arguments": "{\"command\": \"cat x\", \"timeout\": 5}"}}]},
                  {"role": "tool", "tool_call_id": "b", "content": "Error: cat: x: No such file or directory"},
                  {"role": "tool", "tool_call_id": "a", "content": "a.py\nb.py"},
                  {"role": "assistant", "content": "Editing.", "reasoning_content": "It is in a.py.", "tool_calls": [
                      {"id": "c", "type": "function", "function": {"name": "str_replace_editor", "arguments": json.dumps(
                          {"command": "str_replace", "path": "a.py", "old_str": "1", "new_str": "2"})}}]},
                  {"role": "tool", "tool_call_id": "c", "content": "ok"},
                  {"role": "assistant", "content": "Fixed: a.py now returns 2.", "reasoning_content": "Done."}],
     "tools": TOOLS, "thinking": True, "effort": None},
    # no tools, several user turns, thinking: earlier reasoning dropped
    {"messages": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1", "reasoning_content": "r1"},
                  {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2", "reasoning_content": "r2"}],
     "tools": None, "thinking": True, "effort": "max"},
    # bad (non-object) arguments render as no parameters
    {"messages": [{"role": "user", "content": "go"},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "[1, 2]"}},
                      {"id": "b", "type": "function", "function": {"name": "bash", "arguments": "not json"}}]},
                  {"role": "tool", "tool_call_id": "a", "content": None}],
     "tools": TOOLS, "thinking": False, "effort": None},
]
CASES = HAND + [_conv(s) for s in range(160)]


def _render(c, agp=False):
    return DT.render_text(c["messages"], c["tools"], thinking=c["thinking"], effort=c["effort"],
                          add_generation_prompt=agp)


# ------------------------------------------------------------------------------------------------- tests: text
def test_sushi_reference_cases_byte_exact():
    """The 21 renders sushi pins against the release's encoding.py (generation prompt on)."""
    for c in json.loads((FIX / "dsv41_template_cases.json").read_text()):
        got = DT.render_text(c["messages"], c["tools"], thinking=c["thinking_mode"] == "thinking",
                             effort=c["reasoning_effort"], add_generation_prompt=True)
        assert got == c["expected"], c["label"]


@pytest.mark.parametrize("agp", [False, True])
def test_matches_sushi_template_rendered_by_jinja2(agp):
    tpl = _jinja()
    n_tool_turns = n_multi = 0
    for k, c in enumerate(CASES):
        msgs = c["messages"]
        if not agp and msgs[-1]["role"] != "assistant":
            continue
        assert _render(c, agp) == _oracle(tpl, c, agp), f"case {k}"
        n_tool_turns += any(m.get("tool_calls") for m in msgs)
        n_multi += sum(m["role"] == "assistant" for m in msgs) > 1
    assert n_tool_turns > 40 and n_multi > 40  # the generator covers what it claims


def test_reasoning_retention_rule():
    """With tools every assistant turn keeps its reasoning; without tools (thinking) only turns after the last
    user-side message do; chat mode never renders reasoning."""
    h = HAND[1]
    t = _render(h)
    assert "r1" not in t and "<｜Assistant｜></think>A1" in t and "<｜Assistant｜><think>r2</think>A2" in t
    t = DT.render_text(h["messages"], TOOLS, thinking=True)
    assert "<｜Assistant｜><think>r1</think>A1" in t and "<think>r2</think>A2" in t
    t = DT.render_text(h["messages"], None, thinking=False)
    assert "r1" not in t and "r2" not in t and t.count("<｜Assistant｜></think>") == 2


# ------------------------------------------------------------------------------------------------- tests: tokens
@pytest.fixture(scope="module")
def tenc():
    if not TOK.exists():
        pytest.skip(f"no DeepSeek-V4.1 tokenizer at {TOK}")
    return DT.TurnEncoder(TOK)


def _plain(tok, s):
    return [t.id for p, _ in tok.pre_tokenizer.pre_tokenize_str(s) for t in tok.model.tokenize(p)]


@need_tok
def test_token_ids_match_encoding_the_oracle_text(tenc):
    """Without special-token text inside client/assistant strings, sushi's origin-aware encode is the plain
    tokenizer's encode of the rendered text."""
    tpl = _jinja()
    for k, c in enumerate(CASES):
        if c["messages"][-1]["role"] != "assistant":
            continue
        ids, labels, _ = tenc.conversation(c["messages"], c["tools"], thinking=c["thinking"], effort=c["effort"])
        assert ids == tenc._fast.encode(_oracle(tpl, c), add_special_tokens=False).ids, f"case {k}"
        assert len(labels) == len(ids)


@need_tok
def test_special_text_follows_its_origin(tenc):
    """Added-token text in a tool result / user / system string stays text; in assistant text it is the token unless
    the model never writes it inside a turn (BOS/EOS, role framing, special=True)."""
    tok = tenc.tok
    msgs = [{"role": "user", "content": "say <｜User｜> and </think>"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"cat t\"}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "<think>x</think> <｜end▁of▁sentence｜>"},
            {"role": "assistant", "content": "ok ｜DSML｜ <｜User｜> <｜end▁of▁sentence｜> </think>"}]
    ids, labels, _ = tenc.conversation(msgs, TOOLS, thinking=False)
    text = DT.render_text(msgs, TOOLS, thinking=False)
    # the user and tool strings sit between two recognised framing tokens: each is one plain-BPE segment
    u0 = text.index("<｜User｜>") + len("<｜User｜>")
    seg_user = text[u0:text.index("<｜Assistant｜>", u0)]
    t0 = text.index("<｜User｜><tool_result>") + len("<｜User｜>")
    seg_tool = text[t0:text.index("<｜Assistant｜>", t0)]
    want_user, want_tool = _plain(tok, seg_user), _plain(tok, seg_tool)
    flat = ",".join(map(str, ids))
    assert ",".join(map(str, want_user)) in flat and ",".join(map(str, want_tool)) in flat
    eos, user, dsml, think_end = (tenc.specials[x] for x in ("<｜end▁of▁sentence｜>", "<｜User｜>", "｜DSML｜",
                                                              "</think>"))
    last = [i for i, lab in enumerate(labels) if lab == "asst_content"]
    a_ids = ids[last[0]:last[-1] + 1]
    assert dsml in a_ids and think_end in a_ids  # recognised in assistant text
    assert user not in a_ids and eos not in a_ids  # blocked: spelled as text
    assert ids.count(eos) == 2 and labels[-1] == "asst_eos"
    assert tok.decode(ids, skip_special_tokens=False) == text


@need_tok
def test_labels_mask_and_think_spans(tenc):
    h = HAND[0]
    row = DT.conversation_row(tenc, h["messages"], h["tools"])
    ids, mask = row["input_ids"], row["loss_mask"]
    labels = DT.labels_of(row["segments"], len(ids))
    tok = tenc.tok
    # supervised = exactly each assistant turn from after its opener through its <eos>
    runs = [r for r in DT.runs_of(["s" if m else "u" for m in mask]) if r[2] == "s"]
    assert len(runs) == 3 and row["turns_supervised"] == 3
    for (s, e, _), want in zip(runs, ("Look first.</think>", "It is in a.py.</think>Editing.", "Done.</think>Fixed")):
        assert ids[s - 1] == tenc.think_start and ids[s - 2] == tenc.specials["<｜Assistant｜>"]
        assert ids[e - 1] == tenc.eos and labels[e - 1] == "asst_eos"
        assert tok.decode(ids[s:e], skip_special_tokens=False).startswith(want)
    assert [ids[e] for _, e in row["think_spans"]] == [tenc.think_end] * 3
    assert all(labels[e] == "asst_stop" and labels[s] == "asst_reasoning" for s, e in row["think_spans"])
    assert row["loss_start"] == runs[0][0] == row["think_spans"][0][0]
    assert "asst_toolcall" in labels and "tool_result" in labels and "system" in labels
    tc = [t for t, lab in zip(ids, labels) if lab == "asst_toolcall"]
    assert tok.decode(tc, skip_special_tokens=False).startswith("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">")
    assert row["effort"] == 50 and row["mode"] == "think"  # short reasoning -> low (by tokens)
    # no tools + thinking: the first turn is context only
    r2 = DT.conversation_row(tenc, HAND[1]["messages"], None, effort=HAND[1]["effort"])
    lab2 = DT.labels_of(r2["segments"])
    assert "asst_history" in lab2 and r2["turns_supervised"] == 1 and len(r2["think_spans"]) == 1
    assert r2["effort"] == 100  # an explicit effort is kept ("max")


@need_tok
def test_tools_render_is_prefix_stable_and_truncation_cuts_at_turn_ends(tenc):
    h = HAND[0]
    full = DT.conversation_row(tenc, h["messages"], h["tools"])
    ids = full["input_ids"]
    eos_at = [i for i, t in enumerate(ids) if t == tenc.eos]
    for k, n_asst in zip((2, 5), (1, 2)):  # every assistant turn's prefix re-renders to the same tokens
        pre = DT.conversation_row(tenc, h["messages"][:k + 1], h["tools"])
        assert pre["input_ids"] == ids[:eos_at[n_asst - 1] + 1]
    cut = DT.conversation_row(tenc, h["messages"], h["tools"], max_tokens=eos_at[1] + 3)
    assert cut["input_ids"] == ids[:eos_at[1] + 1] and cut["truncated"] and cut["turns_kept"] == 2
    assert cut["turns_total"] == 3 and cut["tokens_full"] == len(ids)
    with pytest.raises(DT.Reject, match="too_long"):
        DT.conversation_row(tenc, h["messages"], h["tools"], max_tokens=eos_at[0] - 1)
    # without tools a cut re-renders: the kept last turn gets its reasoning back
    msgs = HAND[1]["messages"]
    full2 = DT.conversation_row(tenc, msgs, None)
    first = DT.conversation_row(tenc, msgs[:2], None)
    assert full2["input_ids"][:len(first["input_ids"])] != first["input_ids"]
    cut2 = DT.conversation_row(tenc, msgs, None, max_tokens=len(first["input_ids"]) + 1)
    assert cut2["input_ids"] == first["input_ids"] and len(cut2["think_spans"]) == 1


@need_tok
def test_single_turn_api_unchanged_and_equal_to_the_conversation_path(tenc):
    enc = Encoder(TOK)
    for prompt, answer, reasoning, system in [("What is 2+2?", "4", None, None), ("Prove it.", "QED", "Because.", None),
                                              ("Hi", "Hello — 日本", "Greet them.", "Be brief.")]:
        ids, ls, info = enc.row(prompt, answer, reasoning=reasoning, system=system)
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": answer, "reasoning_content": reasoning}]
        row = DT.conversation_row(tenc, msgs, None)
        assert row["input_ids"] == ids and row["loss_start"] == ls
        assert row["loss_mask"] == [0] * ls + [1] * (len(ids) - ls)
        if reasoning:
            assert row["think_spans"] == [[ls, info["think_end"]]] and row["effort"] == info["effort"]


def test_rejects():
    with pytest.raises(DT.Reject, match="bad_role"):
        DT.normalize_messages([{"role": "critic", "content": "x"}])
    with pytest.raises(DT.Reject, match="assistant_without_opener"):
        DT.render_text([{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}], None,
                       thinking=False)
    with pytest.raises(DT.Reject, match="assistant_without_opener"):
        DT.render_text([{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"},
                        {"role": "assistant", "content": "b"}], None, thinking=False)
    with pytest.raises(DT.Reject, match="bad_tool_arguments"):
        DT.conversation_row(None, HAND[2]["messages"] + [{"role": "assistant", "content": "x"}], TOOLS)
    with pytest.raises(DT.Reject, match="think_tag_in_reasoning"):
        DT.conversation_row(None, [{"role": "user", "content": "u"},
                                   {"role": "assistant", "content": "a", "reasoning_content": "x</think>y"}], None)
    with pytest.raises(DT.Reject, match="bad_effort"):
        DT.budget_of(101)
    assert DT.parse_arguments("{\"a\": 1, \"a\": 2}") == ({"a": 2}, True)  # json.loads: the last value wins
    assert DT.parse_arguments("\"{\\\"a\\\": 1}\"") == ({}, False)  # double-encoded: sushi reads {}


@need_tok
def test_lone_surrogates_become_replacement_characters(tenc):
    """Terminal output a producer decoded with surrogateescape: sushi mends it to U+FFFD; the row must not crash."""
    msgs = [{"role": "user", "content": "run it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"cat b\"}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "bytes: \udcff\udcfe ok \U0001F389"},
            {"role": "developer", "content": "late note"}, {"role": "user", "content": "again"},
            {"role": "assistant", "content": "done"}]
    t = DT.render_text(msgs, TOOLS, thinking=False)
    assert "bytes: \ufffd\ufffd ok \U0001F389" in t and "<｜System｜>late note" in t
    row = DT.conversation_row(tenc, msgs, TOOLS)
    assert tenc.decode(row["input_ids"], skip_special_tokens=False) == t


def test_runs_round_trip():
    labels = ["template", "template", "user", "asst_reasoning", "asst_stop", "asst_eos"]
    assert DT.labels_of(DT.runs_of(labels), 6) == labels
    with pytest.raises(ValueError):
        DT.labels_of([[0, 2, "user"], [3, 4, "user"]])
