"""DeepSeek-V4.1 chat rows for the loop trainer and its reads: the release encoding's single-turn text path as sushi
pins it (src/fixtures/dsv41_chat_template.jinja, transcribed from the release's encoding/encoding.py):

  chat (thinking off):  <bos><|User|>{prompt}<|Assistant|></think>{answer}<eos>
  thinking:             <bos><|System|>Reasoning Effort: {N} (range 1-100, the higher the value, the more thorough the
                        reasoning)\\n\\n<|User|>{prompt}<|Assistant|><think>{reasoning}</think>{answer}<eos>

The supervised span starts right after the assistant opener (</think> for chat, <think> for thinking). Before training
on a new pack or encoder, compare a few rendered rows against sushi's `tests/dsv41/dump_dsv41_template_cases.py`.

Effort (looped-Qwen v3 lesson, Fix 2): tag a thinking row by the TOKEN length of its reasoning, never by characters,
and never tag short traces with a high effort (that taught looped Qwen to stop thinking early at xhigh).
"""
from __future__ import annotations

BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
SYSTEM, USER, ASSISTANT = "<｜System｜>", "<｜User｜>", "<｜Assistant｜>"
THINK_START, THINK_END = "<think>", "</think>"
EFFORT = {"low": 50, "medium": 62, "high": 75, "xhigh": 87, "max": 100}


def _resolve_effort_int(n):
    if isinstance(n, str) and n in EFFORT:
        return EFFORT[n]
    return int(n)


def effort_line(n):
    return f"Reasoning Effort: {_resolve_effort_int(n)} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"


def effort_for_think_tokens(n_tokens, *, low_max=2048, high_max=8192):
    """low (< 2k reasoning tokens), high (2k-8k), max (>= 8k): the release's three words, bucketed by tokens."""
    if n_tokens < low_max:
        return EFFORT["low"]
    if n_tokens < high_max:
        return EFFORT["high"]
    return EFFORT["max"]


def prompt_text(prompt, *, thinking, effort=None, system=None):
    """Everything up to and including the assistant opener."""
    head = BOS
    if thinking or system:
        head += SYSTEM
        if thinking:
            head += effort_line(EFFORT["high"] if effort is None else effort)
        if system:
            head += system
    return head + USER + str(prompt) + ASSISTANT + (THINK_START if thinking else THINK_END)


def continuation_text(answer, *, reasoning=None):
    """The supervised continuation (the EOS token is appended by the caller as an id)."""
    if reasoning is not None:
        return str(reasoning) + THINK_END + str(answer)
    return str(answer)


class Encoder:
    """tokenizers.Tokenizer (and v1 CompiledTokenizer when available) over the pack's tokenizer.json;
    special tokens are matched inside the text."""

    def __init__(self, path):
        from pathlib import Path

        from tokenizers import Tokenizer
        p = Path(path)
        self.path = p / "tokenizer.json" if p.is_dir() else p
        self.tok = Tokenizer.from_file(str(self.path))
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
        self._fast = self.tok.compile() if callable(getattr(self.tok, "compile", None)) else self.tok
        self.eos = self.single(EOS)
        self.think_end = self.single(THINK_END)
        self.think_start = self.single(THINK_START)
        added_map = self.tok.get_added_tokens_decoder() if hasattr(
            self.tok, "get_added_tokens_decoder") else {}
        by_content = {t.content: t for t in added_map.values() if t.content}
        framing_tokens = (BOS, SYSTEM, USER, ASSISTANT, THINK_START, THINK_END)
        clean_flags = all(
            t in by_content
            and not getattr(by_content[t], "lstrip", False)
            and not getattr(by_content[t], "rstrip", False)
            and not getattr(by_content[t], "single_word", False)
            for t in framing_tokens
        )
        self._max_added_len = max((len(c) for c in by_content), default=0)
        self._added_first = frozenset(c[0] for c in by_content)
        self._has_full_turn_specials = bool(
            all(t in by_content for t in (BOS, EOS, SYSTEM, USER, ASSISTANT, THINK_START, THINK_END))
            and getattr(self.tok, "pre_tokenizer", None) is not None
            and getattr(self.tok, "model", None) is not None
        )
        self._added_tokens = tuple(by_content) if self._has_full_turn_specials else ()
        self._lazy_turn_enc = None
        self._direct_prefix = self.ids(BOS + USER) if clean_flags else None
        self._direct_open = self.ids(ASSISTANT + THINK_END) if clean_flags else None
        self._think_open = self.ids(ASSISTANT + THINK_START) if clean_flags else None
        self._effort_prefix = (
            {e: self.ids(BOS + SYSTEM + effort_line(e) + USER) for e in set(EFFORT.values())}
            if clean_flags else {}
        )
        self._can_splice = bool(
            clean_flags
            and all(
                self._direct_prefix + self.ids(probe) + self._direct_open
                == self.ids(BOS + USER + probe + ASSISTANT + THINK_END)
                for probe in ("a", " a ", "\na\n")
            )
        )

    def _has_added_token(self, text: str) -> bool:
        return bool(text and self._added_tokens) and any(t in text for t in self._added_tokens)

    def _turn_encoder(self):
        if self._lazy_turn_enc is None:
            from exl3_mlx.dsv41_turns import TurnEncoder
            self._lazy_turn_enc = TurnEncoder(self)
        return self._lazy_turn_enc

    def _row_origin_aware(self, prompt, answer, *, reasoning=None, effort=None, system=None):
        from exl3_mlx.dsv41_turns import Piece
        te = self._turn_encoder()
        thinking = reasoning is not None
        r_ids = te.encode_text(str(reasoning), "assistant") if thinking else []
        if thinking and effort is None:
            effort = effort_for_think_tokens(len(r_ids))
        elif effort is not None and isinstance(effort, str) and effort in EFFORT:
            effort = EFFORT[effort]
        pieces = [Piece(BOS, "template", "template", -1)]
        if thinking or system:
            pieces.append(Piece(SYSTEM, "template", "template", -1))
            if thinking:
                pieces.append(Piece(effort_line(EFFORT["high"] if effort is None else effort), "template", "template", -1))
            if system:
                pieces.append(Piece(str(system), "input", "system", -1))
        pieces.append(Piece(USER, "template", "template", -1))
        pieces.append(Piece(str(prompt), "input", "user", -1))
        pieces.append(Piece(ASSISTANT + (THINK_START if thinking else THINK_END), "template", "template", -1))
        p_ids = te.encode_pieces(pieces)[0]
        a_ids = te.encode_text(str(answer), "assistant")
        return self._assemble_row(p_ids, a_ids, r_ids, thinking=thinking, effort=effort)

    def ids(self, text):
        return self._fast.encode(text, add_special_tokens=False).ids

    def ids_batch(self, texts):
        if not texts:
            return []
        if hasattr(self._fast, "encode_batch"):
            return [enc.ids for enc in self._fast.encode_batch(texts, add_special_tokens=False)]
        return [self.ids(t) for t in texts]

    def decode(self, ids, *, skip_special_tokens=False):
        runner = self._fast if hasattr(self._fast, "decode") else self.tok
        return runner.decode(ids, skip_special_tokens=skip_special_tokens)

    def single(self, text):
        ids = self.ids(text)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is not one token: {ids}")
        return ids[0]

    def _assemble_row(self, p_ids, a_ids, r_ids, *, thinking, effort):
        if p_ids[-1] != (self.think_start if thinking else self.think_end):
            raise ValueError("prompt does not end in the assistant opener")
        c_ids = r_ids + [self.think_end] + a_ids if thinking else a_ids
        ids = p_ids + c_ids + [self.eos]
        info = {"mode": "think" if thinking else "direct", "effort": effort, "think_tokens": len(r_ids),
                "think_end": len(p_ids) + len(r_ids) if thinking else None}
        return ids, len(p_ids), info

    def _tail_safe_for_splice(self, s_prompt: str) -> bool:
        if not self._can_splice:
            return False
        if not self._max_added_len or not s_prompt:
            return True
        tail = s_prompt[-self._max_added_len:]
        return not any(ch in self._added_first for ch in tail)

    def row(self, prompt, answer, *, reasoning=None, effort=None, system=None):
        """(input_ids, loss_start, info): the full row with EOS; loss_start = first supervised position; info has
        think_end (index of the </think> id in input_ids, thinking rows) and think_tokens."""
        s_prompt, s_answer = str(prompt), str(answer)
        s_reasoning = str(reasoning) if reasoning is not None else ""
        s_system = str(system) if system else ""
        if self._added_tokens and (
            self._has_added_token(s_prompt)
            or self._has_added_token(s_answer)
            or self._has_added_token(s_reasoning)
            or self._has_added_token(s_system)
        ):
            return self._row_origin_aware(prompt, answer, reasoning=reasoning, effort=effort, system=system)
        thinking = reasoning is not None
        r_ids = self.ids(s_reasoning) if thinking else []
        if thinking and effort is None:
            effort = effort_for_think_tokens(len(r_ids))
        elif effort is not None and isinstance(effort, str) and effort in EFFORT:
            effort = EFFORT[effort]
        if system is None and self._tail_safe_for_splice(s_prompt):
            eff_val = (EFFORT["high"] if effort is None else _resolve_effort_int(effort)) if thinking else None
            pref = self._effort_prefix.get(eff_val) if thinking else self._direct_prefix
            if pref is not None:
                opener = self._think_open if thinking else self._direct_open
                p_ids = pref + self.ids(s_prompt) + opener
                return self._assemble_row(p_ids, self.ids(s_answer), r_ids, thinking=thinking, effort=effort)
        p_ids = self.ids(prompt_text(prompt, thinking=thinking, effort=effort, system=system))
        return self._assemble_row(p_ids, self.ids(s_answer), r_ids, thinking=thinking, effort=effort)

    def rows_batch(self, records):
        """Multi-core batched `row()` over `[(prompt, answer, reasoning, effort, system), ...]`.
        100% bit-identical to serial `row()` while batching BPE across CPU cores."""
        if not records:
            return []
        dirty = {}
        clean_indices = []
        clean_records = []
        for idx, rec in enumerate(records):
            prompt, answer, reasoning, effort, system = rec
            if self._added_tokens and (
                self._has_added_token(str(prompt))
                or self._has_added_token(str(answer))
                or (reasoning is not None and self._has_added_token(str(reasoning)))
                or (system and self._has_added_token(str(system)))
            ):
                dirty[idx] = self._row_origin_aware(prompt, answer, reasoning=reasoning, effort=effort, system=system)
            else:
                clean_indices.append(idx)
                clean_records.append(rec)
        if not clean_records:
            return [dirty[i] for i in range(len(records))]
        pass1_texts = []
        r_slots = []
        a_slots = []
        for prompt, answer, reasoning, effort, system in clean_records:
            if reasoning is not None:
                r_slots.append(len(pass1_texts))
                pass1_texts.append(str(reasoning))
            else:
                r_slots.append(None)
            a_slots.append(len(pass1_texts))
            pass1_texts.append(str(answer))
        enc1 = self.ids_batch(pass1_texts)

        pass2_texts = []
        p_plans = []
        efforts = []
        for idx, (prompt, answer, reasoning, effort, system) in enumerate(clean_records):
            thinking = reasoning is not None
            r_ids = enc1[r_slots[idx]] if thinking else []
            if thinking and effort is None:
                eff = effort_for_think_tokens(len(r_ids))
            elif effort is not None and isinstance(effort, str) and effort in EFFORT:
                eff = EFFORT[effort]
            else:
                eff = effort
            efforts.append(eff)
            s_prompt = str(prompt)
            eff_val = (EFFORT["high"] if eff is None else _resolve_effort_int(eff)) if thinking else None
            pref = (self._effort_prefix.get(eff_val) if thinking else self._direct_prefix) if (
                system is None and self._tail_safe_for_splice(s_prompt)
            ) else None
            if pref is not None:
                p_plans.append(("splice", pref, len(pass2_texts), self._think_open if thinking else self._direct_open))
                pass2_texts.append(s_prompt)
            else:
                p_plans.append(("full", None, len(pass2_texts), None))
                pass2_texts.append(prompt_text(prompt, thinking=thinking, effort=eff, system=system))
        enc2 = self.ids_batch(pass2_texts)

        out = [None] * len(records)
        for k, orig_idx in enumerate(clean_indices):
            _, _, reasoning, _, _ = clean_records[k]
            thinking = reasoning is not None
            r_ids = enc1[r_slots[k]] if thinking else []
            a_ids = enc1[a_slots[k]]
            kind, pref, slot, opener = p_plans[k]
            p_ids = (pref + enc2[slot] + opener) if kind == "splice" else enc2[slot]
            out[orig_idx] = self._assemble_row(p_ids, a_ids, r_ids, thinking=thinking, effort=efforts[k])
        for orig_idx, val in dirty.items():
            out[orig_idx] = val
        return out
