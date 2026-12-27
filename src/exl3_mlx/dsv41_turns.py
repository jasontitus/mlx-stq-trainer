"""DeepSeek-V4.1 multi-turn and tool-use rows, rendered and tokenized exactly as sushi does at inference.

The text is the pinned template's (sushi src/fixtures/dsv41_chat_template.jinja, copied to
tests/fixtures/dsv41_chat_template.jinja), with the request preprocessing sushi does before it renders:
  - a turn's tool results are put in the order of the calls they answer (`dsv41_chat.zig orderMessages`);
  - tool-call `arguments` are read as JSON; anything but an object is `{}` (`chat.zig Arguments.of`);
  - an empty `reasoning_content` is absent (`request_parse.messageReasoningFromObj`).

Rendering rules (the template's, checked token for token against jinja2 in tests/test_dsv41_turns.py):
  <bos>[<|System|>[Reasoning Effort: N (...)\\n\\n][lead system content][\\n\\n## Tools ... schemas ... calls.\\n]]
  user:       <|User|>{content}          (a user/tool message right after another user/tool joins with \\n\\n)
  tool:       <|User|><tool_result>{content}</tool_result>
  late system <|System|>{content}        (counts as a user turn: it opens the next assistant turn)
  opener:     <|Assistant|><think>  in thinking mode when the turn keeps its reasoning, else <|Assistant|></think>
  assistant:  [{reasoning}</think>]{content}[\\n\\n<|DSML| calls>\\n<|DSML| invoke name="N">\\n
              <|DSML| parameter name="K" string="true|false">V</|DSML| parameter>(\\n-joined)\\n</|DSML| invoke>\\n
              ...</|DSML| calls>]<eos>
Reasoning retention: with ANY tools every assistant turn keeps its reasoning (and opens with <think>); without tools,
in thinking mode, only the assistant turns after the last user/tool/late-system message keep it, earlier ones render
<|Assistant|></think>{content}<eos>. Chat mode never renders reasoning.

Tokenization (`tokenizer.zig encodeSpans`): every byte has an origin. An added token's text is that token where all of
it is the template's, or an assistant message's and not a token the model never writes inside a turn (the special=True
ones, BOS/EOS and the <|System|>/<|User|>/<|Assistant|> framing). In system/user/tool text and tool schemas it is
plain text. Text between tokens is one BPE segment across origins (BPE merges across them).

Per-token segment labels: template, system, user, tool_result, asst_reasoning, asst_stop (the </think> that ends a kept
think block), asst_content, asst_toolcall, asst_eos, and asst_history (an assistant turn rendered with its reasoning
dropped: context only, never generated in this form). asst_* except asst_history are the supervised labels: every
token from the turn's opener to its <eos> is what the model wrote, so a turn is supervised exactly when its rendered
form is its generation form.
"""
from __future__ import annotations

import bisect
import json
import re
from pathlib import Path
from typing import NamedTuple

from .dsv41_chat import (
    ASSISTANT,
    BOS,
    EFFORT,
    EOS,
    SYSTEM,
    THINK_END,
    THINK_START,
    USER,
    effort_for_think_tokens,
    effort_line,
)

DSML = "｜DSML｜"
TOOLS_HEAD = (
    "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
    f"writing a \"<{DSML} calls>\" block like the following:\n\n"
    f"<{DSML} calls>\n<{DSML} invoke name=\"$TOOL_NAME\">\n"
    f"<{DSML} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML} parameter>\n...\n"
    f"</{DSML} invoke>\n<{DSML} invoke name=\"$TOOL_NAME2\">\n...\n</{DSML} invoke>\n</{DSML} calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
    "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
    "<think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n")
TOOLS_TAIL = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"

LABELS = ("template", "system", "user", "tool_result", "asst_reasoning", "asst_stop", "asst_content", "asst_toolcall",
          "asst_eos", "asst_history")
SUPERVISED = frozenset(("asst_reasoning", "asst_stop", "asst_content", "asst_toolcall", "asst_eos"))
# eval read-out groups (tools/loop_eval.py): the think block with its close, the DSML call block, the answer text, and
# every supervised token (the EOS counts only in "all")
GROUPS = {"reasoning": ("asst_reasoning", "asst_stop"), "toolcall": ("asst_toolcall",), "content": ("asst_content",),
          "all": tuple(sorted(SUPERVISED))}
ROLES = ("system", "user", "assistant", "tool")
CANONICAL_ROLE = {"developer": "system", "function": "tool"}  # chat.zig canonicalRole
ENTRY_BYTES_PER_TOKEN = 40960


class Piece(NamedTuple):
    text: str
    origin: str  # template | assistant | input
    label: str
    turn: int  # message index of the assistant turn the piece belongs to, else -1


class Reject(ValueError):
    """A row the builders refuse, with a short reason the manifest counts."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


# ---------------------------------------------------------------------------------------------------------- messages
def parse_arguments(args):
    """(dict, ok): sushi reads a call's arguments as a JSON object; anything else (empty, malformed, an array, a
    scalar, a double-encoded string) renders as {} (`chat.zig Arguments.of`). A dict passes through."""
    if isinstance(args, dict):
        return args, True
    if args is None:
        return {}, False
    try:
        v = json.loads(args)
    except (TypeError, ValueError):
        return {}, False
    return (v, True) if isinstance(v, dict) else ({}, False)


def normalize_messages(messages):
    """The schema's messages as the template reads them: {role, content, reasoning (str|None), calls [{id, name,
    arguments, ok}], tool_call_id}. Raises Reject on what sushi refuses or the schema does not allow."""
    if not isinstance(messages, list) or not messages:
        raise Reject("no_messages")
    out = []
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") in CANONICAL_ROLE:
            m = dict(m, role=CANONICAL_ROLE[m["role"]])
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise Reject("bad_role", f"message {i}: {m.get('role') if isinstance(m, dict) else type(m).__name__}")
        content = m.get("content")
        if content is not None and not isinstance(content, str):
            raise Reject("bad_content", f"message {i}: content must be a string (content parts are not supported)")
        rc = None
        if m["role"] == "assistant":
            for key in ("reasoning_content", "reasoning"):  # sushi's spelling, then vLLM's; empty = absent
                v = m.get(key)
                if isinstance(v, str) and v:
                    rc = v
                    break
        calls = []
        for j, tc in enumerate((m.get("tool_calls") or []) if m["role"] == "assistant" else []):
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise Reject("bad_tool_call", f"message {i} call {j}")
            args, ok = parse_arguments(fn.get("arguments"))
            calls.append({"id": tc.get("id") or "", "name": fn["name"], "arguments": args, "ok": ok})
        tcid = m.get("tool_call_id") if m["role"] == "tool" else None
        out.append({"role": m["role"], "content": content or "", "reasoning": rc, "calls": calls,
                    "tool_call_id": tcid if isinstance(tcid, str) else None})
    return out


def order_tool_results(msgs):
    """sushi's orderMessages (dsv41_chat.zig), = the release encoder's sort_tool_results_by_call_order: in each run of
    user/tool messages the tool results take the order of the calls they answer (the calls of the last assistant
    message that made any; an unknown id sorts with the first call; ties keep their order); user messages keep their
    places. Returns a new list."""
    msgs = list(msgs)
    calls, i = None, 0
    user_side = lambda m: m["role"] in ("user", "tool")  # noqa: E731

    def place(m):
        p = 0
        for j, c in enumerate(calls):
            if c["id"] and c["id"] == m.get("tool_call_id"):
                p = j
        return p

    while i < len(msgs):
        if not user_side(msgs[i]):
            if msgs[i]["role"] == "assistant" and msgs[i]["calls"]:
                calls = msgs[i]["calls"]
            i += 1
            continue
        end = i
        while end < len(msgs) and user_side(msgs[end]):
            end += 1
        if calls and any(c["id"] for c in calls):
            slots = [k for k in range(i, end) if msgs[k]["role"] == "tool"]
            for k, m in zip(slots, sorted((msgs[k] for k in slots), key=place)):
                msgs[k] = m
        i = end
    return msgs


def budget_of(effort):
    """The effort the template prints: an int 1-100, or a word (low 50, medium 62, high 75, xhigh 87, max 100)."""
    if effort is None:
        return EFFORT["high"]
    if isinstance(effort, str):
        if effort not in EFFORT:
            raise Reject("bad_effort", repr(effort))
        return EFFORT[effort]
    if isinstance(effort, bool) or not isinstance(effort, int) or not 1 <= effort <= 100:
        raise Reject("bad_effort", repr(effort))
    return int(effort)


def thinking_of(msgs, effort=None):
    """Auto mode for a row: thinking when any assistant turn carries reasoning, or an effort was given."""
    return effort is not None or any(m["role"] == "assistant" and m["reasoning"] for m in msgs)


def _utf8(s):
    """Text as sushi's engine reads it: valid UTF-8, each lone surrogate (e.g. a terminal byte a producer decoded with
    surrogateescape) U+FFFD, as chat.zig utf8Text mends an ill-formed sequence."""
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:
        return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _tool_json(t):
    return json.dumps(t["function"] if isinstance(t, dict) and "function" in t else t, ensure_ascii=False)


# ------------------------------------------------------------------------------------------------------------ render
def render_pieces(msgs, tools=None, *, thinking, effort=None, add_generation_prompt=False):
    """Normalized, ORDERED messages (normalize_messages, order_tool_results) -> [Piece], the template's text with each
    piece's origin, label and assistant turn. Raises Reject("assistant_without_opener") for an assistant message the
    template gives no <|Assistant|> opener (first message, right after another assistant or the lead system)."""
    P = []

    def add(text, origin, label, turn=-1):
        if text:
            P.append(Piece(_utf8(text), origin, label, turn))

    last_user = -1
    for i, m in enumerate(msgs):
        if m["role"] in ("user", "tool") or (m["role"] == "system" and i > 0):
            last_user = i
    drop = not tools
    lead_system = bool(msgs) and msgs[0]["role"] == "system"
    add(BOS, "template", "template")
    if thinking or lead_system or tools:
        add(SYSTEM, "template", "template")
    if thinking:
        add(effort_line(budget_of(effort)), "template", "template")
    if lead_system:
        add(msgs[0]["content"], "input", "system")
    if tools:
        add(TOOLS_HEAD, "template", "template")
        for k, t in enumerate(tools):
            if k:
                add("\n", "template", "template")
            add(_tool_json(t), "input", "system")
        add(TOOLS_TAIL, "template", "template")
    prev, opened = "", False
    for idx, m in enumerate(msgs):
        role = m["role"]
        if role == "system":
            if idx > 0:
                add(SYSTEM, "template", "template")
                add(m["content"], "input", "system")
        elif role in ("user", "tool"):
            add("\n\n" if prev == "user" else USER, "template", "template")
            if role == "user":
                add(m["content"], "input", "user")
            else:
                add("<tool_result>", "template", "template")
                add(m["content"], "input", "tool_result")
                add("</tool_result>", "template", "template")
        else:
            if not opened:
                raise Reject("assistant_without_opener", f"message {idx}")
            keep = thinking and (not drop or idx > last_user)
            hist = thinking and not keep  # reasoning dropped: context only
            lab = (lambda x: "asst_history") if hist else (lambda x: x)  # noqa: E731
            if keep:
                add(m["reasoning"] or "", "assistant", lab("asst_reasoning"), idx)
                add(THINK_END, "template", lab("asst_stop"), idx)
            add(m["content"], "assistant", lab("asst_content"), idx)
            if m["calls"]:
                tc = lab("asst_toolcall")
                add(f"\n\n<{DSML} calls>\n", "template", tc, idx)
                for c in m["calls"]:
                    add(f"<{DSML} invoke name=\"", "template", tc, idx)
                    add(c["name"], "assistant", tc, idx)
                    add("\">\n", "template", tc, idx)
                    items = list(c["arguments"].items())
                    for j, (k, v) in enumerate(items):
                        add(f"<{DSML} parameter name=\"", "template", tc, idx)
                        add(str(k), "assistant", tc, idx)
                        add(f"\" string=\"{'true' if isinstance(v, str) else 'false'}\">", "template", tc, idx)
                        add(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False), "assistant", tc, idx)
                        add(f"</{DSML} parameter>" + ("\n" if j < len(items) - 1 else ""), "template", tc, idx)
                    add(f"\n</{DSML} invoke>\n", "template", tc, idx)
                add(f"</{DSML} calls>", "template", tc, idx)
            add(EOS, "template", lab("asst_eos"), idx)
        user_side = role in ("user", "tool") or (role == "system" and idx > 0)
        prev = "user" if role in ("user", "tool") else role
        last = idx == len(msgs) - 1
        opened = False
        if user_side and ((last and add_generation_prompt) or (not last and msgs[idx + 1]["role"] == "assistant")):
            add(ASSISTANT, "template", "template")
            add(THINK_START if thinking and (not drop or idx >= last_user) else THINK_END, "template", "template")
            opened = True
    return P


def render_text(messages, tools=None, *, thinking, effort=None, add_generation_prompt=False):
    """The schema's messages -> the exact prompt text sushi renders (preprocessing included)."""
    msgs = order_tool_results(normalize_messages(messages))
    return "".join(p.text for p in render_pieces(msgs, tools, thinking=thinking, effort=effort,
                                                 add_generation_prompt=add_generation_prompt))


# -------------------------------------------------------------------------------------------------------- tokenizing
class TurnEncoder:
    """Origin-aware encoder over the pack's tokenizer.json (a path, a dsv41_chat.Encoder or a tokenizers.Tokenizer)."""

    def __init__(self, tok):
        if hasattr(tok, "tok") and hasattr(tok, "path"):
            self.tok, self.path = tok.tok, tok.path
            self._fast = getattr(tok, "_fast", None)
        elif isinstance(tok, (str, Path)):
            from tokenizers import Tokenizer
            p = Path(tok)
            self.path = p / "tokenizer.json" if p.is_dir() else p
            self.tok = Tokenizer.from_file(str(self.path))
            self._fast = None
        else:
            self.tok, self.path = tok, None
            self._fast = None
        had_tp = getattr(self.tok, "truncation", None) is not None or getattr(self.tok, "padding", None) is not None
        if callable(getattr(self.tok, "no_truncation", None)):
            self.tok.no_truncation()
        elif getattr(self.tok, "truncation", None) is not None:
            try:
                self.tok.truncation = None
            except AttributeError:
                pass
        if callable(getattr(self.tok, "no_padding", None)):
            self.tok.no_padding()
        elif getattr(self.tok, "padding", None) is not None:
            try:
                self.tok.padding = None
            except AttributeError:
                pass
        if self._fast is None or had_tp:
            self._fast = self.tok.compile() if callable(getattr(self.tok, "compile", None)) else self.tok
        self._id_lookup = self._fast if hasattr(self._fast, "id_to_token") else self.tok
        added = self.tok.get_added_tokens_decoder()
        self.specials = {t.content: i for i, t in added.items() if t.content}
        framing = {self.specials[x] for x in (BOS, EOS, SYSTEM, USER, ASSISTANT)}
        self.assistant_blocked = frozenset({i for i, t in added.items() if t.special} | framing)
        lens = {}
        for s in self.specials:
            lens.setdefault(s[0], set()).add(len(s))
        self._lens = {c: sorted(v, reverse=True) for c, v in lens.items()}
        self._first = re.compile("[" + "".join(re.escape(c) for c in sorted(self._lens)) + "]")
        self.eos, self.think_start, self.think_end = (self.specials[x] for x in (EOS, THINK_START, THINK_END))
        self._blen = {}

    def _recognised(self, origin, tid):
        return origin == "template" or (origin == "assistant" and tid not in self.assistant_blocked)

    def _plain(self, seg):
        """BPE without added-token matching: the pre-tokenizer + model, as encode() runs between added tokens."""
        out = []
        for piece, _ in self.tok.pre_tokenizer.pre_tokenize_str(seg):
            out += [t.id for t in self.tok.model.tokenize(piece)]
        return out

    def decode(self, ids, *, skip_special_tokens=False):
        runner = self._fast if hasattr(self._fast, "decode") else self.tok
        return runner.decode(ids, skip_special_tokens=skip_special_tokens)

    def _segment(self, seg, dirty):
        ids = self._plain(seg) if dirty else self._fast.encode(seg, add_special_tokens=False).ids
        lens = []
        for t in ids:
            n = self._blen.get(t)
            if n is None:
                n = self._blen[t] = len(self._id_lookup.id_to_token(t))  # byte-level: one char per byte
            lens.append(n)
        if sum(lens) != len(seg.encode("utf-8")):
            raise AssertionError("segment tokens do not cover the segment's bytes")
        return ids, lens

    def encode_text(self, text, origin="input"):
        """One origin's text alone (e.g. reasoning between its think tags): ids."""
        return self.encode_pieces([Piece(text, origin, "template", -1)])[0]

    def encode_pieces(self, pieces):
        """[Piece] -> (ids, labels, turns): sushi's encodeSpans, plus each token's label and turn (those of its first
        byte)."""
        text = "".join(p.text for p in pieces)
        runs, c = [], 0  # merged origin runs: (char start, char end, origin)
        p_bytes, b = [], 0
        for p in pieces:
            if runs and runs[-1][2] == p.origin:
                runs[-1][1] = c + len(p.text)
            else:
                runs.append([c, c + len(p.text), p.origin])
            p_bytes.append(b)
            c += len(p.text)
            b += len(p.text.encode("utf-8"))
        run_starts = [r[0] for r in runs]
        tok_ids, tok_bytes = [], []
        seg_start, byte_at, dirty, skip_to = 0, 0, False, 0

        def flush(end):
            nonlocal byte_at
            if end > seg_start:
                seg = text[seg_start:end]
                ids, lens = self._segment(seg, dirty)
                for t, n in zip(ids, lens):
                    tok_ids.append(t)
                    tok_bytes.append(byte_at)
                    byte_at += n

        for mt in self._first.finditer(text):
            pos = mt.start()
            if pos < skip_to:
                continue
            r = runs[bisect.bisect_right(run_starts, pos) - 1]
            found, seen = None, False
            for L in self._lens[text[pos]]:  # the longest recognised special here (sushi's scan)
                tid = self.specials.get(text[pos:pos + L])
                if tid is None:
                    continue
                if pos + L <= r[1] and self._recognised(r[2], tid):
                    found = (tid, L)
                    break
                seen = True  # special text that stays text: this segment needs the plain BPE path
            if found is None:
                dirty = dirty or seen
                continue
            flush(pos)
            tok_ids.append(found[0])
            tok_bytes.append(byte_at)
            byte_at += len(text[pos:pos + found[1]].encode("utf-8"))
            seg_start = skip_to = pos + found[1]
            dirty = False
        flush(len(text))
        labels, turns = [], []
        for bb in tok_bytes:
            p = pieces[bisect.bisect_right(p_bytes, bb) - 1]
            labels.append(p.label)
            turns.append(p.turn)
        return tok_ids, labels, turns

    def conversation(self, messages, tools=None, *, thinking=None, effort=None, add_generation_prompt=False,
                     ordered=False):
        """(ids, labels, turns) of a conversation in the schema's form (or normalized+ordered with ordered=True)."""
        msgs = messages if ordered else order_tool_results(normalize_messages(messages))
        if thinking is None:
            thinking = thinking_of(msgs, effort)
        return self.encode_pieces(render_pieces(msgs, tools, thinking=thinking, effort=effort,
                                                add_generation_prompt=add_generation_prompt))


# ------------------------------------------------------------------------------------------------------- row helpers
def runs_of(labels):
    """Run-length segments: [[start, end, label], ...] over token positions."""
    out = []
    for i, lab in enumerate(labels):
        if out and out[-1][2] == lab:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1, lab])
    return out


def labels_of(segments, n=None):
    """Expand runs_of() back to one label per token."""
    out = []
    for s, e, lab in segments:
        if s != len(out):
            raise ValueError("segments are not contiguous")
        out += [lab] * (e - s)
    if n is not None and len(out) != n:
        raise ValueError(f"segments cover {len(out)} tokens, not {n}")
    return out


def think_spans_of(ids, labels, think_end_id):
    """[[start, end], ...] per supervised think block: start = its first reasoning position (right after <think>),
    end = the index of its </think> (the single-turn row's think_end)."""
    spans = []
    for i, lab in enumerate(labels):
        if lab == "asst_stop":
            if ids[i] != think_end_id:
                raise AssertionError(f"asst_stop at {i} is not </think>")
            s = i
            while s > 0 and labels[s - 1] == "asst_reasoning":
                s -= 1
            spans.append([s, i])
    return spans


def conversation_row(tenc, messages, tools=None, *, thinking=None, effort=None, max_tokens=None):
    """A schema conversation -> a training/eval row dict: input_ids, loss_start, loss_mask, segments, think_spans,
    mode, effort and turn counts. Over max_tokens (len(ids) - 1, the entry length) it keeps the longest prefix of
    whole messages that ends with an assistant turn, fits and holds a supervised turn, RE-RENDERED (without tools,
    dropping later user turns changes which turn keeps its reasoning); none fits: Reject("too_long").
    Effort (thinking rows with effort None): effort_for_think_tokens of the longest kept reasoning, in TOKENS."""
    msgs = order_tool_results(normalize_messages(messages))
    while msgs and msgs[-1]["role"] != "assistant":  # trailing user/tool turns train nothing
        msgs = msgs[:-1]
    asst = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    if not asst:
        raise Reject("no_assistant")
    any_thinking = thinking_of(msgs, effort) if thinking is None else bool(thinking)
    for i in asst:
        if any_thinking and msgs[i]["reasoning"] and (THINK_END in msgs[i]["reasoning"] or
                                                      THINK_START in msgs[i]["reasoning"]):
            raise Reject("think_tag_in_reasoning", f"message {i}")
        if any(not c["ok"] for c in msgs[i]["calls"]):
            raise Reject("bad_tool_arguments", f"message {i}")
    r_tok = {}

    def kept_asst(upto):
        if tools:
            return [i for i in asst if i <= upto]
        last_u = -1
        for i in range(upto + 1):
            if msgs[i]["role"] in ("user", "tool") or (msgs[i]["role"] == "system" and i > 0):
                last_u = i
        return [i for i in asst if last_u < i <= upto]

    def mode_and_eff(upto):
        kept = kept_asst(upto)
        th = (effort is not None or any(bool(msgs[i]["reasoning"]) for i in kept)) if thinking is None else bool(thinking)
        if not th:
            return False, None
        if effort is not None:
            return True, budget_of(effort)
        n = 0
        for i in kept:
            if msgs[i]["reasoning"]:
                if i not in r_tok:
                    r_tok[i] = len(tenc.encode_text(msgs[i]["reasoning"], "assistant"))
                n = max(n, r_tok[i])
        return True, effort_for_think_tokens(n)

    def build(k):
        th, e = mode_and_eff(k)
        ids, labels, turns = tenc.encode_pieces(render_pieces(msgs[:k + 1], tools, thinking=th, effort=e))
        return th, e, ids, labels, turns

    full = build(asst[-1])
    cands = [asst[-1]]
    if max_tokens is not None and len(full[2]) - 1 > max_tokens:
        # An earlier prefix can drop the Reasoning Effort header (if th flips True -> False) or shrink effort digits.
        eos = {}
        for j, t in enumerate(full[4]):
            if t >= 0:
                eos[t] = j
        full_hdr = len(tenc.encode_pieces(render_pieces([], tools, thinking=full[0], effort=full[1]))[0]) if full[0] else 0
        base_hdr = len(tenc.encode_pieces(render_pieces([], tools, thinking=False))[0]) if full[0] else 0
        hdr_slack = max(0, full_hdr - base_hdr)
        cands = [
            k for k in reversed(asst[:-1])
            if eos[k] - (hdr_slack if not mode_and_eff(k)[0] else 2) <= max_tokens
        ]
    for k in cands:
        th, e, ids, labels, turns = full if k == asst[-1] else build(k)
        if max_tokens is not None and len(ids) - 1 > max_tokens:
            continue
        mask = [1 if lab in SUPERVISED else 0 for lab in labels]
        if not any(mask):
            continue
        spans = think_spans_of(ids, labels, tenc.think_end)
        return {"input_ids": ids, "loss_start": mask.index(1), "loss_mask": mask, "segments": runs_of(labels),
                "think_spans": spans, "mode": "think" if th else "direct", "effort": e,
                "think_tokens": max((b - a for a, b in spans), default=0), "think_end": None,
                "turns_total": len(asst), "turns_kept": sum(1 for i in asst if i <= k),
                "turns_supervised": len({t for t, mk in zip(turns, mask) if mk}), "sup_tokens": sum(mask),
                "truncated": k != asst[-1], "tokens_full": len(full[2])}
    raise Reject("too_long" if max_tokens is not None else "no_supervised_turn")
