"""Tests for O(1) 3-level hierarchical bitset BFD packing, single-pass/batch dsv41 encoding,
and interned word-ID decontamination shingle indexing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from exl3_mlx import dsv41_chat as DC
from exl3_mlx import dsv41_turns as DT
from exl3_mlx.packing import MAX_BITSET_CAPACITY, HierarchicalBitset262K, pack_bfd_bitset

TREE = Path(__file__).resolve().parent.parent


def _load_decontam():
    spec = importlib.util.spec_from_file_location("loop_decontam", TREE / "tools" / "loop_decontam.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_dsv41_toy_tokenizer(tmp_path: Path) -> Path:
    vocab = {
        "a": 0,
        "b": 1,
        "c": 2,
        " ": 3,
        "\n": 4,
        "Ġ": 5,
        "Ċ": 6,
        "<": 7,
        ">": 8,
        "R": 9,
        "e": 10,
        "s": 11,
        "o": 12,
        "n": 13,
        "i": 14,
        "g": 15,
        "E": 16,
        "f": 17,
        "r": 18,
        "t": 19,
        ":": 20,
        "5": 21,
        "0": 22,
        "7": 23,
        "1": 24,
        "(": 25,
        ")": 26,
        "-": 27,
        ",": 28,
        "h": 29,
        "v": 30,
        "l": 31,
        "u": 32,
        "m": 33,
    }
    # Add full GPT-2 byte-level alphabet so arbitrary ASCII/UTF-8 encodes cleanly
    for cp in range(33, 127):
        ch = chr(cp)
        if ch not in vocab:
            vocab[ch] = len(vocab)
    for cp in range(0x100, 0x145):
        ch = chr(cp)
        if ch not in vocab:
            vocab[ch] = len(vocab)
    merges = [("Ġ", "r"), ("e", "t")]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.add_special_tokens(
        [
            AddedToken(DC.BOS, special=True),
            AddedToken(DC.EOS, special=True),
            AddedToken(DC.SYSTEM, special=True),
            AddedToken(DC.USER, special=True),
            AddedToken(DC.ASSISTANT, special=True),
        ]
    )
    tok.add_tokens(
        [
            AddedToken(DC.THINK_START, special=False),
            AddedToken(DC.THINK_END, special=False),
        ]
    )
    out = tmp_path / "tokenizer.json"
    tok.save(str(out))
    return out


def test_hierarchical_bitset_and_pass_groups_bfd() -> None:
    bs = HierarchicalBitset262K()
    for cap in (1, 64, 65, 4096, 4097, MAX_BITSET_CAPACITY):
        bs.insert_capacity(cap)
    assert bs.find_best_fit(65) == 65
    assert bs.find_best_fit(66) == 4096
    assert bs.find_best_fit(4098) == MAX_BITSET_CAPACITY
    for bad in (0, -1, MAX_BITSET_CAPACITY + 1):
        with pytest.raises(ValueError):
            bs.insert_capacity(bad)
        with pytest.raises(ValueError):
            bs.remove_capacity(bad)

    # Compare sequential Next-Fit vs BFD on the test_loop_sft fixture
    rows = [{"input_ids": [0] * (n + 1), "i": i} for i, n in enumerate([500, 400, 24000, 300, 300, 30000, 100])]
    bfd_groups = pack_bfd_bitset(rows, lambda r: len(r["input_ids"]) - 1, 24576)
    assert len(bfd_groups) == 3  # Saves 2 full 90s passes vs 5 sequential passes!
    assert sorted(r["i"] for g in bfd_groups for r in g) == list(range(7))
    assert all(sum(len(r["input_ids"]) - 1 for r in g) <= 24576 or len(g) == 1 for g in bfd_groups)
    assert len(pack_bfd_bitset([1000, 2000], int, 4096)) == 1


@pytest.mark.gpu
def test_loop_sft_pass_groups_bfd_integration() -> None:
    from exl3_mlx import loop_sft as S

    rows = [{"input_ids": [0] * (n + 1), "i": i} for i, n in enumerate([500, 400, 24000, 300, 300, 30000, 100])]
    assert len(S.pass_groups(rows, 2, 24576, bfd=False)) == 5
    assert len(S.pass_groups(rows, 2, 24576, bfd=True)) == 3


def test_dsv41_encoder_splice_and_batch_exact_parity(tmp_path: Path) -> None:
    tok_path = _make_dsv41_toy_tokenizer(tmp_path)
    enc = DC.Encoder(tok_path)
    assert enc._can_splice

    cases = [
        ("Write a fast BPE merge.", "Use integer IDs.", None, None, None),
        ("Explain bitset packing.", "3 levels of u64.", "Check l0, l1, l2 ctz.", None, None),
        ("Trailing angle bracket <", "Still exact!", "Edge case <｜", None, None),
        ("With custom system prompt", "Answer here", "Reasoning trace", 75, "Be concise."),
        ("String effort tag", "Works cleanly", "Reasoning trace", "high", None),
    ]
    batched = enc.rows_batch(cases)

    for (p, a, r, eff, sys_msg), b_out in zip(cases, batched):
        # Compare against both single-row enc.row() AND unspliced full prompt_text reference
        s_out = enc.row(p, a, reasoning=r, effort=eff, system=sys_msg)
        assert s_out == b_out

        thinking = r is not None
        r_ids = enc._fast.encode(str(r), add_special_tokens=False).ids if thinking else []
        ref_eff = (
            DC.effort_for_think_tokens(len(r_ids))
            if (thinking and eff is None)
            else (DC.EFFORT[eff] if isinstance(eff, str) and eff in DC.EFFORT else eff)
        )
        ref_p = enc._fast.encode(
            DC.prompt_text(p, thinking=thinking, effort=ref_eff, system=sys_msg),
            add_special_tokens=False,
        ).ids
        ref_a = enc._fast.encode(str(a), add_special_tokens=False).ids
        ref_ids = ref_p + (r_ids + [enc.think_end] + ref_a if thinking else ref_a) + [enc.eos]
        assert s_out[0] == ref_ids
        assert s_out[1] == len(ref_p)

    # Verify TurnEncoder shares _fast and .decode() cleanly (compatible with tokenizers >= 1.0)
    tenc = DT.TurnEncoder(enc)
    ids, _, _ = tenc.encode_pieces([DT.Piece("hello world", "input", "user", -1)])
    assert ids == enc.ids("hello world")
    assert isinstance(tenc.decode(ids), str)


def test_decontam_interned_index_exact_parity() -> None:
    mod = _load_decontam()
    bench = [
        {
            "bench": "livecodebench",
            "id": "lcb_1",
            "repo": "https://github.com/owner/secret-bench.git",
            "text": " ".join(f"tok_{i}" for i in range(30)),
        },
        {
            "bench": "mbpp",
            "id": "mbpp_2",
            "repo": None,
            "text": "def solve_palindrome_check_fast(s): return s == s[::-1]",
        },
    ]
    idx = mod.Index(bench)
    # Clean text with novel words -> fast skip, zero hits
    assert idx.hits("completely unrelated training trajectory " * 10, "other/repo", 0.2) == []
    # 15-token overlap out of 18 shingles (>= 0.2 threshold) -> exact ngram hit
    contaminated = "prefix words " + " ".join(f"tok_{i}" for i in range(16)) + " suffix"
    hits = idx.hits(contaminated, None, 0.2)
    assert len(hits) == 1 and hits[0]["rule"] == "ngram" and hits[0]["id"] == "lcb_1"
    # Repo link match
    link_hits = idx.hits("See https://github.com/owner/secret-bench for details", None, 0.9)
    assert any(h["rule"] == "repo_link" for h in link_hits)
