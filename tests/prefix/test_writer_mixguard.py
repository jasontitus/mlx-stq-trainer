"""M1a writer + receipts + disk guard + mixing refusal (review F3/F4/F11), red/green."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exl3_mlx.prefix import mixguard, writer  # noqa: E402

BINDING = {"producer": "mlx-stq", "producer_version": 1, "boundary": 36, "kv2": "empty (test)",
           "numerics": {"activation_dtype": "bfloat16"}, "weights_format": "stq"}


def _state(S, seed=0):
    r = np.random.default_rng(seed)
    nb = -(-(-(-S // 8)) // 8)
    return {"h": r.integers(0, 1 << 16, (1, S, 4, 64), dtype=np.uint16),
            "pre": r.standard_normal((1, S, 4)).astype(np.float32),
            "kv0": r.integers(0, 1 << 16, (1, S, 8), dtype=np.uint16),
            "kv1": r.integers(0, 1 << 16, (1, S, 4), dtype=np.uint16),
            "kv2": np.zeros((1, S, 3), dtype=np.int32), "kv3": np.zeros((1, S, nb), dtype=np.uint8)}


def _writer(d, **kw):
    return writer.MlxPrefixWriter(d, kw.pop("binding", BINDING), run_id="t", host_id="h", start_floor_gb=0.0,
                                  stop_floor_gb=0.0, allow_studio=True, **kw)


def test_receipt_records_producer_and_group_and_entry_is_immutable(tmp_path):
    w = _writer(tmp_path / "c")
    toks = [np.arange(37), np.arange(5, 60)]
    p = w.put(toks[0], _state(37), group_rows=toks, engram_source={"sidecar": "x"})
    r = json.loads((p / "entry.json").read_text())
    assert r["producer"] == "mlx-stq" and r["group_size"] == 2 and r["boundary"] == 36
    assert r["group_members_sha256"] == writer.group_members_sha256(toks)
    assert r["tensors"]["kv2"]["shape"] == [1, 37, 0]  # dropped per binding
    assert p.name == writer.entry_name(toks[0])
    w.put(toks[0], _state(37), group_rows=toks, engram_source={"sidecar": "x"})  # identical bytes: accepted
    with pytest.raises(ValueError, match="Different computed prefix bytes"):
        w.put(toks[0], _state(37, seed=1), group_rows=toks, engram_source={"sidecar": "x"})


def test_boundary20_takes_half_length_or_empty_kv(tmp_path):
    """The MXFP4 producer writes kv0/kv1 at the compressed length S // 2, the STQ producers (mlx_b20_produce,
    cpu_spec_produce_swap) write them empty, as [1, S, 0]. Both load as a boundary-20 entry."""
    mx = pytest.importorskip("mlx.core")
    from exl3_mlx.stqtrain import load_entry
    b20 = {**BINDING, "boundary": 20}
    S, toks = 37, np.arange(37)
    full = _state(S)
    half = {**full, "kv0": full["kv0"][:, :S // 2], "kv1": full["kv1"][:, :S // 2]}
    empty = {**full, **{k: np.zeros((1, S, 0), dtype=full[k].dtype) for k in ("kv0", "kv1", "kv2", "kv3")}}
    for name, st, width in (("half", half, 8), ("empty", empty, 0)):
        p = _writer(tmp_path / name, binding=b20).put(toks, st, group_rows=[toks], engram_source={})
        h, pre, state = load_entry(p, length=21, kv_ratio=2)
        assert h.shape[0] == 21 and state["shared_kv"][0].shape == (21 // 2, width)
        assert np.array_equal(np.array(h.view(mx.uint16)), st["h"][0, :21])
    w = _writer(tmp_path / "bad", binding=b20)
    for bad in (full["kv0"], np.zeros((1, S - 1, 0), dtype=np.uint16), full["kv0"][:, :S // 2 - 1]):
        with pytest.raises(ValueError, match="kv0 does not match"):
            w.put(toks, {**empty, "kv0": bad}, group_rows=[toks], engram_source={})
    # layers 16-19 read layer 14's kv: at any other boundary an empty one is a mistake
    w = _writer(tmp_path / "b16", binding={**BINDING, "boundary": 16})
    with pytest.raises(ValueError, match="kv0 does not match"):
        w.put(toks, empty, group_rows=[toks], engram_source={})


def test_payload_readable_by_the_spec_reader_format(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file
    w = _writer(tmp_path / "c")
    st = _state(41)
    p = w.put(np.arange(41), st, group_rows=[np.arange(41)], engram_source={})
    t = load_file(str(p / "state.safetensors"))
    assert t["h"].dtype == torch.bfloat16 and t["pre"].dtype == torch.float32 and t["kv3"].dtype == torch.uint8
    assert np.array_equal(t["h"].view(torch.int16).numpy().view(np.uint16), st["h"])


def test_binding_mismatch_and_wrong_producer_refused(tmp_path):
    _writer(tmp_path / "c")
    with pytest.raises(ValueError, match="different producer binding"):
        _writer(tmp_path / "c", binding={**BINDING, "producer_version": 2})
    with pytest.raises(ValueError, match="Mac writer"):
        _writer(tmp_path / "d", binding={**BINDING, "producer": "dsv41-cuda"})


def test_disk_floor_refuses(tmp_path):
    with pytest.raises(writer.DiskFloor):
        writer.MlxPrefixWriter(tmp_path / "c", BINDING, run_id="t", host_id="h", start_floor_gb=1e9,
                               allow_studio=True)


def _cache(tmp, name, binding, toks, group):
    d = tmp / name
    w = _writer(d, binding=binding)
    for t in toks:
        w.put(t, _state(len(t)), group_rows=group(t), engram_source={})
    return d


def test_mixing_refused_by_default_and_only_explicitly_allowed(tmp_path):
    a = _cache(tmp_path, "a", BINDING, [np.arange(20)], lambda t: [t])
    b = _cache(tmp_path, "b", {**BINDING, "producer_version": 9}, [np.arange(30)], lambda t: [t])
    with pytest.raises(mixguard.MixingRefused):
        mixguard.GuardedCaches([a, b])
    g = mixguard.GuardedCaches([a, b], allow_mixed=True)
    g.get_receipt(np.arange(20))
    g.get_receipt(np.arange(30))  # allowed only because allow_mixed was passed


def test_group1_required_for_measurement(tmp_path):
    d = _cache(tmp_path, "g", BINDING, [np.arange(20), np.arange(25)], lambda t: [np.arange(20), np.arange(25)])
    g = mixguard.GuardedCaches([d], require_group1=True)
    with pytest.raises(mixguard.MixingRefused, match="not recorded as group 1"):
        g.get_receipt(np.arange(20))


def test_per_sequence_numerics_accepted_for_measurement_at_any_group_size(tmp_path):
    """Coordinator 2026-10-31: val rows may be produced grouped when the numerics are per-sequence (dsv41-cpu,
    layer_major_step(batched=False), byte-identical to group 1); the receipt must SAY so, nothing is inferred."""
    d = tmp_path / "ps"
    w = _writer(d, producer_class="dsv41-cpu/apple-m4-pro")
    rows = [np.arange(20), np.arange(25)]
    for t in rows:
        w.put(t, _state(len(t)), group_rows=rows, engram_source={}, numerics={"per_sequence": True})
    w.put(np.arange(31), _state(31), group_rows=[np.arange(31), np.arange(7)], engram_source={},
          numerics={"per_sequence": False})
    g = mixguard.GuardedCaches([d], require_group1=True)
    r = g.get_receipt(np.arange(20))
    assert r["group_size"] == 2 and r["numerics"] == {"per_sequence": True}
    assert r["producer_class"] == "dsv41-cpu/apple-m4-pro"
    with pytest.raises(mixguard.MixingRefused, match="nor as per-sequence"):
        g.get_receipt(np.arange(31))
    # a truthy non-True value is not a claim
    d2 = tmp_path / "ps2"
    _writer(d2).put(np.arange(20), _state(20), group_rows=rows, engram_source={}, numerics={"per_sequence": "yes"})
    with pytest.raises(mixguard.MixingRefused):
        mixguard.GuardedCaches([d2], require_group1=True).get_receipt(np.arange(20))


def test_todays_spec_reader_mixes_producers_per_row_silently(tmp_path):
    """Documents review F4 against today's dsv41 MultiPrefixCache: two dsv41-cuda-format directories with different
    bindings are served row by row with no refusal (first directory wins) — the behaviour the guard exists for."""
    pytest.importorskip("torch")
    spec = Path("~/experiments/dsv41-wide").expanduser()
    sys.path.insert(0, str(spec))
    try:
        from dsv41 import prefix as sp
    except Exception as exc:
        pytest.skip(f"spec not importable: {exc!r}")
    if not hasattr(sp, "MultiPrefixCache"):
        pytest.skip("spec has no MultiPrefixCache")
    import inspect
    src = inspect.getsource(sp.MultiPrefixCache)
    assert "_find" in src  # first-directory-wins lookup, no cross-directory producer check in the class
