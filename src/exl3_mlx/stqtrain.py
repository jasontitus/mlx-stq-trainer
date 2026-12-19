"""Round-0 trainer (P2-min, per Jason 13:00): the layers 36-39 suffix on MLX prefix entries, the D19 step, the round-0
GAW objective (PLAN_ROUND0 section 2, amendment 13:20) behind an objective flag, CPU Adam, checkpoints and the sushi wide1
adapter export.

Row pass (one row at a time, layer-major, the low-mem manual chain of block.Layer):
  forward 36..39 -> collapse + exact bf16 head -> per-token NLL over ids[loss_start:] -> token cotangents -> backward.
Objectives (the per-token cotangent of NLL_t; no gradient flows through it):
  sft  (spec sft_step): d mean NLL = fp32(1/n) per token; the row grads are then multiplied by sft_weight.
  gaw  (round 0): L = -(1/C) sum_r w_r sum_t m_rt logpi_t, C = 2048 (a constant, not the row length).
       Delta_t = logpi_t - logpi_ref_t (logpi_ref cached once per row at lora_scale 0, never recomputed);
       positives (w > 0): m = 1[Delta < log 2]; negatives (w < 0): m = 1[Delta > log 0.8]. dL/dNLL_t = w_r m_t / C.
Step (D19, API.md v0.1): rows in data order, left fold acc += g_r (fp32), g = acc / pairs_per_step, global L2 norm in
  fp32-per-tensor / float64-across (sorted key order), clip 1.0, MLXAdam(bias_correction=True) with the bias factors in
  fp32, on the CPU (numpy). Finite checks before the update and after it.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import block, cpu_fastpath, stq
from .block import Layer, LayerWeights
from .suffix import head_dense, row_head_tokens

LAYERS = (36, 37, 38, 39)
C_GAW = 2048.0
LOG2, LOG08 = math.log(2.0), math.log(0.8)
TARGET_OF = {"wq_a": "wq_a", "wq_b": "wq_b", "wkv": "wkv", "wo_a": "wo_a", "wo_b": "wo_b",
             "w1": "shexp_w1", "w2": "shexp_w2", "w3": "shexp_w3"}
SITE_OF = {v: k for k, v in TARGET_OF.items()}
FORMAT, FORMAT_WIDE = "exl3-mlx-deepseek-short-text-v1", "exl3-mlx-deepseek-short-text-v1-wide1"
ENGINE_SEMANTICS = "deepseek-v41-sparse-prefill-v4-grouped-vjp-nested-attention"
KNOWN_TARGETS = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shexp_w1", "shexp_w2", "shexp_w3", "xexp", "comp_wkv")
TARGET_OF["xexp"] = "xexp"
# comp_wkv: the ratio-1 compressor projection (attn.compressor.wkv) of a KV-source layer - the compressed KV every later
# ratio-1 layer reads. It lives on its own layer list (adapter_config.json comp_wkv_layers), outside adapter_layers.
COMP = "comp_wkv"
TARGET_OF[COMP] = COMP


# ---------------------------------------------------------------------------------------------------------------- keys
def adapter_key(layer, site, part, group=None):
    if site == COMP:
        return f"blocks.{layer}.attn.compressor.wkv.lora_{part}"
    if site in ("wq_a", "wq_b", "wkv", "wo_b"):
        return f"blocks.{layer}.attn.linears.{site}.lora_{part}"
    if site == "wo_a":
        return f"blocks.{layer}.attn.linears.wo_a.g{group}.lora_{part}"
    return f"blocks.{layer}.ffn.shared_experts.{site}.lora_{part}"


def xexp_key(layer, expert, proj, part):
    """Spec per-expert key (dsv41-wide/dsv41/adapter.py target_prefixes 'xexp')."""
    return f"blocks.{layer}.ffn.experts.{int(expert)}.{proj}.lora_{part}"


def xexp_experts(tensors):
    """{layer: [expert ids]} found among xexp keys."""
    out = {}
    for k in tensors:
        p = k.split(".")
        if len(p) == 7 and p[2] == "ffn" and p[3] == "experts":
            out.setdefault(int(p[1]), set()).add(int(p[4]))
    return {L: sorted(v) for L, v in out.items()}


def lora_to_tensors(lora):
    """{layer: {site: (a, b)}} -> {sushi/spec key: fp32 numpy} (wo_a split into its 8 groups; xexp per expert and
    projection, the spec 'xexp' keys)."""
    out = {}
    for L, d in lora.items():
        for s, v in d.items():
            if s == block.XEXP:
                for e, pd in v.items():
                    for proj, (a, b) in pd.items():
                        out[xexp_key(L, e, proj, "a")] = np.array(a, np.float32)
                        out[xexp_key(L, e, proj, "b")] = np.array(b, np.float32)
                continue
            a, b = v
            a, b = np.array(a, np.float32), np.array(b, np.float32)
            if s == "wo_a":
                for g in range(a.shape[0]):
                    out[adapter_key(L, s, "a", g)], out[adapter_key(L, s, "b", g)] = a[g], b[g]
            else:
                out[adapter_key(L, s, "a")], out[adapter_key(L, s, "b")] = a, b
    return out


def tensors_to_lora(tensors, layers, sites):
    lora = {}
    xe = xexp_experts(tensors) if block.XEXP in sites else {}
    for L in layers:
        d = {}
        for s in sites:
            if s == block.XEXP:
                d[s] = {e: {p: (mx.array(tensors[xexp_key(L, e, p, "a")]), mx.array(tensors[xexp_key(L, e, p, "b")]))
                            for p in block.XPROJ} for e in xe.get(L, [])}
                continue
            if s == "wo_a":
                d[s] = (mx.array(np.stack([tensors[adapter_key(L, s, "a", g)] for g in range(8)])),
                        mx.array(np.stack([tensors[adapter_key(L, s, "b", g)] for g in range(8)])))
            else:
                d[s] = (mx.array(tensors[adapter_key(L, s, "a")]), mx.array(tensors[adapter_key(L, s, "b")]))
        lora[L] = d
    for L in comp_layers(tensors):  # a comp_wkv pair (if the tensors hold one) joins its layer's dict
        lora.setdefault(L, {})[COMP] = (mx.array(tensors[adapter_key(L, COMP, "a")]),
                                        mx.array(tensors[adapter_key(L, COMP, "b")]))
    return lora


def comp_layers(tensors):
    """Layers holding a comp_wkv pair among the tensor keys."""
    return sorted({int(k.split(".")[1]) for k in tensors if ".attn.compressor.wkv.lora_" in k})


def init_comp_lora(lora, comp_weights, layer, rank, seed):
    """Add a comp_wkv pair at `layer` (a ratio-1 KV source; comp_weights = its prefix.layers.PrefixWeights) to `lora`:
    the spec init (A ~ U(-1/sqrt(in), 1/sqrt(in)), B = 0) from its own numpy PCG64(seed) stream, so the other sites' init
    draws are unchanged."""
    if not getattr(comp_weights, "kv_source", False) or comp_weights.ratio != 1:
        raise ValueError(f"comp_wkv needs a ratio-1 kv source layer, not layer {layer}")
    din, dout = comp_weights.comp_wkv.m.shape
    a = np.random.default_rng(seed).uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
    lora.setdefault(layer, {})[COMP] = (mx.array(a), mx.zeros((rank, dout), dtype=mx.float32))
    return lora


def init_lora(weights, layers, sites, rank, seed, experts=None):
    """Spec init contract: A ~ U(-1/sqrt(in), 1/sqrt(in)), B = 0 (step 0 == the base model). numpy PCG64(seed), drawn in
    (layer, site, group) order; xexp (experts = {layer: [ids]}) after a layer's other sites, in (expert, w1, w3, w2)
    order, dims from the expert's own projections. Ship the result as a content-addressed file - never redraw it."""
    g = np.random.default_rng(seed)
    lora = {}
    if block.XEXP in sites and not experts:
        raise ValueError("xexp needs the expert selection {layer: [ids]}")
    for L in layers:
        W, d = weights[L], {}
        for s in block.SITES:
            if s not in sites:
                continue
            if s == "wo_a":
                din, dout = W.wo_a[0].m.shape
                a = np.stack([g.uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
                              for _ in range(8)])
                d[s] = (mx.array(a), mx.zeros((8, rank, dout), dtype=mx.float32))
            else:
                din, dout = getattr(W, s).m.shape
                a = g.uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
                d[s] = (mx.array(a), mx.zeros((rank, dout), dtype=mx.float32))
        if block.XEXP in sites:
            xd = {}
            for e in sorted(int(x) for x in experts.get(L, experts.get(str(L), []))):
                ms = W.expert(e)
                pd = {}
                for proj, m in zip(block.XPROJ, ms):  # expert() returns (w1 gate, w3 up, w2 down)
                    din, dout = m.m.shape
                    a = g.uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
                    pd[proj] = (mx.array(a), mx.zeros((rank, dout), dtype=mx.float32))
                xd[e] = pd
            d[block.XEXP] = xd
        lora[L] = d
    return lora


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def save_tensors(tensors, path):
    mx.save_safetensors(str(path), {k: mx.array(tensors[k]) for k in sorted(tensors)})
    return file_sha256(path)


def load_tensors(path):
    return {k: np.array(v, np.float32) for k, v in mx.load(str(path)).items()}


# ---------------------------------------------------------------------------------------------------------------- export
def export_adapter(lora, directory, *, rank, alpha, base_identity, training=None, activation_mode="checkpoint"):
    """dsv41.adapter.save_adapter (spec) in numpy: adapter.safetensors (F32, sorted keys) + adapter_config.json; wide1
    format whenever the target set is not exactly {wq_a, wo_b}."""
    directory = Path(directory)
    layers = sorted(L for L, d in lora.items() if set(d) - {COMP})
    comp = sorted(L for L, d in lora.items() if COMP in d)
    sites = sorted({s for d in lora.values() for s in d})
    targets = tuple(t for t in KNOWN_TARGETS if t in {TARGET_OF[s] for s in sites})
    if not {"wq_a", "wo_b"} <= set(targets) and "xexp" not in targets:
        raise ValueError("wide1 adapters hold wq_a and wo_b (or are an xexp per-expert adapter)")
    default = set(targets) == {"wq_a", "wo_b"}
    if comp and not layers:
        raise ValueError("a comp_wkv adapter also holds the wq_a / wo_b layers (the wide1 contract)")
    tensors = lora_to_tensors(lora)
    for k, t in tensors.items():
        if t.dtype != np.float32 or not np.isfinite(t).all():
            raise ValueError(f"{k}: adapter tensors must be finite float32")
        r = t.shape[1] if k.endswith("lora_a") else t.shape[0]
        if r != rank:
            raise ValueError(f"{k}: rank {r} != {rank}")
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "adapter.safetensors"
    sha = save_tensors(tensors, path)
    config = {"format": FORMAT if default else FORMAT_WIDE, "adapter_sha256": sha, "rank": int(rank),
              "alpha": float(alpha), "adapter_layers": layers, "expert_adapter_layers": [],
              "activation_mode": activation_mode, "base_identity": base_identity, "max_seq_length": 32768,
              "engine_semantics": ENGINE_SEMANTICS,
              "activation_quantization": "fp8/fp4 activation roundtrips with identity STE",
              "training": training or {}}
    if not default:
        config["targets"] = sorted(targets)
        if "wo_a" in targets:
            config["wo_a_groups"] = 8
        if comp:
            config["comp_wkv_layers"] = comp
        if "xexp" in targets:  # spec dsv41.adapter save_adapter 'per_expert_lora'
            config["per_expert_lora"] = {"rank": int(rank), "alpha": float(alpha),
                                         "experts": {str(L): sorted(int(e) for e in lora[L].get(block.XEXP, {}))
                                                     for L in layers}}
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    back = load_tensors(path)
    if set(back) != set(tensors) or any(not np.array_equal(back[k], tensors[k]) for k in tensors):
        raise AssertionError("adapter serialization mismatch")
    return config


# ---------------------------------------------------------------------------------------------------------------- data
def tokens_hex(ids):
    return np.asarray(ids, dtype="<i8").tobytes().hex()


ENTRY_FORMAT = "exl3-frozen-prefix-disk-v1"
PRODUCERS = ("dsv41-cpu", "dsv41-cuda", "mlx-stq", "mlx-gpu")  # mlx-*: training rows only, via a recorded list


RSYNC_TMP = ".~tmp~"  # rsync --delay-updates staging directory name


def index_entries(*roots, skip_rsync_tmp=False):
    """tokens_hex of the entry key (= input_ids[:-1]) -> entry dir. skip_rsync_tmp (the B20 --stream poll only): an
    entry.json under an rsync --delay-updates staging directory (.~tmp~) is not yet an entry and is not indexed; two
    real directories holding the same key are still refused."""
    idx = {}
    for root in roots:
        for d in sorted(Path(root).rglob("entry.json")):  # also <root>/<producer-class>/<entry>/ layouts
            if skip_rsync_tmp and RSYNC_TMP in d.relative_to(root).parts:
                continue
            key = json.loads(d.read_text())["key"]["tokens_hex"]
            if key in idx:
                raise ValueError(f"row key found in two entry directories: {idx[key]} and {d.parent} (refused)")
            idx[key] = d.parent
    return idx


def entry_receipt(d, boundary=36, check_sha=True):
    """One entry's receipt, checked: format, boundary, key length == state length, and (check_sha) the sha256 of
    state.safetensors against the receipt. Returns {producer, binding_sha256, host_id, bytes}. The binding's model block
    is not read (dsv41-cpu bindings omit the engram .bin sizes)."""
    d = Path(d)
    e = json.loads((d / "entry.json").read_text())
    if e.get("format") != ENTRY_FORMAT or int(e.get("boundary", -1)) != boundary:
        raise ValueError(f"{d}: format {e.get('format')} / boundary {e.get('boundary')} != {ENTRY_FORMAT} / {boundary}")
    if e.get("producer") not in PRODUCERS:
        raise ValueError(f"{d}: unknown producer {e.get('producer')!r}")
    n = e["key"]["shape"][1]
    if e.get("tensors", {}).get("h", {}).get("shape", [0, n])[1] != n:
        raise ValueError(f"{d}: key length {n} != state length")
    if check_sha:
        got = file_sha256(d / "state.safetensors")
        if got != e.get("sha256"):
            raise ValueError(f"{d}: state.safetensors sha256 {got} != receipt {e.get('sha256')}")
    return {"producer": e.get("producer"), "binding_sha256": e.get("binding_sha256"), "host_id": e.get("host_id"),
            "producer_class": e.get("producer_class"), "bytes": int(e.get("file_bytes", 0))}


def verify_entries(dirs, producer, boundary=36, check_sha=True, binding=None):
    """A MEASUREMENT set (val / probe / gate rows): every entry from ONE producer and ONE binding (== `binding` when
    given); mixing is refused (coordinator 2026-10-31: the CPU spec is not byte-identical across chip generations)."""
    if producer not in PRODUCERS:
        raise ValueError(f"unknown producer {producer!r}; known {PRODUCERS}")
    recs = {str(d): entry_receipt(d, boundary, check_sha) for d in sorted(set(map(str, dirs)))}
    prods = {r["producer"] for r in recs.values()}
    binds = {r["binding_sha256"] for r in recs.values()}
    if prods != {producer}:
        raise ValueError(f"measurement entries come from producers {sorted(map(str, prods))}; only {producer!r} allowed")
    classes = {r["producer_class"] for r in recs.values()}
    if len(classes) != 1:
        raise ValueError(f"measurement entries come from producer classes {sorted(map(str, classes))}; one required")
    if len(binds) != 1 or (binding is not None and binds != {binding}):
        raise ValueError(f"measurement entries carry bindings {sorted(map(str, binds))}; one binding"
                         f"{' == ' + binding if binding else ''} required")
    return {"producer": producer, "binding_sha256": binds.pop(), "producer_class": classes.pop(), "entries": len(recs),
            "bytes": sum(r["bytes"] for r in recs.values()), "per_entry": recs}


def verify_training_entries(dirs, allowed, boundary=36, check_sha=True):
    """TRAINING rows: each entry's (producer, binding_sha256) must be in the recorded `allowed` list
    ([{"producer", "binding_sha256", ...}, ...]); several producers/hosts are allowed (grouping exception O12).
    Returns {per_entry, mix (binding -> count)}."""
    ok = {(a["producer"], a["binding_sha256"]) for a in allowed}
    if not ok:
        raise ValueError("empty training binding list")
    recs, mix = {}, {}
    for d in sorted(set(map(str, dirs))):
        r = entry_receipt(d, boundary, check_sha)
        if (r["producer"], r["binding_sha256"]) not in ok:
            raise ValueError(f"{d}: training entry binding ({r['producer']}, {r['binding_sha256']}) is not in the "
                             f"recorded list")
        recs[d] = r
        k = f"{r['producer']}@{(r['binding_sha256'] or '')[:12]}"
        mix[k] = mix.get(k, 0) + 1
    return {"per_entry": recs, "mix": mix, "allowed": sorted(f"{p}@{b[:12]}" for p, b in ok)}


def load_entry(d, length=None, kv_ratio=1):
    """state.safetensors -> (h [S,4,D] bf16, pre [S,4] fp32, state dict) for the first `length` positions (a causal
    prefix of an entry is the entry of that prefix). kv_ratio = the compress ratio of the kv source that wrote the
    entry's kv0/kv1 (boundary 36: layer 20, ratio 1; boundary 20: layer 14, ratio 2): a prefix of n positions sees
    n // ratio compressed rows. kv2 (selected) is never read (the first index source after the boundary re-selects;
    boundary-20 entries store it EMPTY), and an empty kv3 (candidates; written before the candidate source, layer
    20) loads as a [n, 0] array that layer 20 overwrites."""
    st = mx.load(str(Path(d) / "state.safetensors"))
    n = st["h"].shape[1] if length is None else length
    if n > st["h"].shape[1]:
        raise ValueError(f"{d}: entry has {st['h'].shape[1]} positions, need {n}")
    if int(kv_ratio) < 1:
        raise ValueError(f"kv_ratio {kv_ratio} < 1")
    c = n // int(kv_ratio)
    kv3 = st["kv3"]
    cand = kv3[0, :n] if kv3.shape[1] else mx.zeros((n, 0), dtype=mx.uint8)
    state = {"shared_kv": [st["kv0"][0, :c]], "index_keys": [st["kv1"][0, :c]], "candidates": [cand],
             "selected": [mx.zeros((n, 0), dtype=mx.int32)]}
    return st["h"][0, :n], st["pre"][0, :n].astype(mx.float32), state


def spec_chain(cfg, layers, boundary, frozen_spec_layers):
    """Validate the (boundary, frozen spec layers, core layers) chain of a Model against the pack config and return
    {kv_ratio (of the entry's kv arrays), spec_kv_ratio (of the kv the core layers read)}. The spec layers must be
    exactly boundary .. min(layers)-1 (forward-only prefix.layers port; no LoRA, no backward), none of them an Engram
    layer (no Engram rows in an entry), and every core layer a ratio-1 consumer that block.Layer can run."""
    layers, spec = tuple(int(L) for L in layers), tuple(int(L) for L in frozen_spec_layers)
    if not layers or list(layers) != sorted(set(layers)):
        raise ValueError(f"core layers must be distinct and ascending: {layers}")
    if spec != tuple(range(int(boundary), layers[0])):
        raise ValueError(f"frozen spec layers {spec} must be exactly boundary {boundary} .. {layers[0] - 1}")
    ratios = cfg["compress_ratios"]
    eng = set(cfg.get("engram_layer_ids", ()))
    for L in spec:
        if L in eng:
            raise ValueError(f"spec layer {L} is an Engram layer: entries carry no Engram rows")
        if ratios[L] < 1:
            raise ValueError(f"spec layer {L} has compress ratio {ratios[L]} (needs a compressed-kv layer)")
    for L in layers:
        if ratios[L] != 1 or L in cfg["kv_source_layer_ids"] or L in eng:
            raise ValueError(f"core layer {L} is not a ratio-1 consumer (kv source / engram / ratio {ratios[L]})")
    srcs = [L for L in cfg["kv_source_layer_ids"] if L < int(boundary)]
    if not srcs:
        raise ValueError(f"no kv source before boundary {boundary}")
    kv_ratio = int(ratios[srcs[-1]])
    spec_src = [L for L in spec if L in cfg["kv_source_layer_ids"]]
    spec_kv_ratio = int(ratios[spec_src[-1]]) if spec_src else kv_ratio
    if spec_kv_ratio != 1:
        raise ValueError(f"the core layers read ratio-{spec_kv_ratio} kv (last kv source before them is not ratio 1)")
    return {"kv_ratio": kv_ratio, "spec_kv_ratio": spec_kv_ratio, "spec_kv_source": spec_src[-1] if spec_src else None}


# ---------------------------------------------------------------------------------------------------------------- model
def _spec_stats0():
    """Instrumentation: expert read/decode spent inside the frozen spec layers (PROF spec_t_read / spec_t_decode)."""
    return block.STATS["t_read"], block.STATS["t_decode"], block.STATS["bytes_read"]


def _spec_stats1(s0):
    block.PROF["spec_t_read"] = block.PROF.get("spec_t_read", 0.0) + block.STATS["t_read"] - s0[0]
    block.PROF["spec_t_decode"] = block.PROF.get("spec_t_decode", 0.0) + block.STATS["t_decode"] - s0[1]
    block.STATS["spec_bytes_read"] = block.STATS.get("spec_bytes_read", 0) + block.STATS["bytes_read"] - s0[2]


BOUNDARY = 36
STATE_KEYS = ("shared_kv", "index_keys", "candidates", "selected")


class _CompLoRA:
    """A spec layer's ratio-1 comp_wkv with its LoRA delta (block.lora_apply: the trainer's formula at every site);
    records the rows it saw so the backward can re-run the compressor tail on them."""

    def __init__(self, base, a, b, scale):
        self.base, self.a, self.b, self.scale = base, a, b, scale
        self.m, self.suh, self.svh = base.m, base.suh, base.svh
        self.last_x = None
        self.xs = None  # b20fast spec_batch: every row's input, in call (= row) order

    def __call__(self, x):
        self.last_x = x
        if self.xs is not None:
            self.xs.append(x)
        return block.lora_apply(self.base, x, self.a, self.b, self.scale)

    def f32(self, x):
        raise ValueError("comp_wkv LoRA is ratio-1 only (a pooled compressor has no hook)")


def comp_tail(W, x, a, b, scale, cfg):
    """prefix.layers.attention_row's ratio-1 shared_kv write as a function of the comp_wkv LoRA: lora_apply -> comp
    norm -> rope at the compressed positions -> fp4 round trip (identity STE). Bit-identical to the spec forward's
    st['shared_kv'] (tests/test_comp_wkv.py); its VJP is the comp_wkv gradient given d shared_kv."""
    from .act_quant import quantize_activation
    from .hc import rms_norm
    from .prefix.layers import rope_pos
    latent = rms_norm(block.lora_apply(W.comp_wkv if not isinstance(W.comp_wkv, _CompLoRA) else W.comp_wkv.base,
                                       x, a, b, scale), W.comp_norm, cfg["rms_norm_eps"])
    cpos = np.arange(latent.shape[0]) * W.ratio
    return quantize_activation(rope_pos(latent, cpos, cfg, compressed=bool(W.ratio)), "fp4")


class Model:
    """The trainable suffix: frozen spec layers (boundary .. first core layer - 1; forward-only prefix.layers port,
    no LoRA, no backward; the B20 arm runs layer 20 = kv source + index source + candidate source this way) followed
    by the core block.Layer layers (LoRA, manual backward). Model(pack) is the round-0/1 model: layers 36-39 on
    boundary-36 entries, no spec layer. Model(pack, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,)) is
    the B20 arm on boundary-20 entries (h/pre after layer 19; kv0/kv1 from layer 14 at ratio 2, empty kv2/kv3)."""

    def __init__(self, pack, layers=LAYERS, boundary=BOUNDARY, frozen_spec_layers=(),
                 keep_attn_side=False):
        pack = Path(pack)
        self.keep_attn_side = keep_attn_side
        raw_cfg = json.loads((pack / "config.json").read_text())
        self.cfg = raw_cfg.get("text_config", raw_cfg)
        chain = spec_chain(self.cfg, layers, boundary, frozen_spec_layers)
        self.boundary, self.kv_ratio = int(boundary), chain["kv_ratio"]
        self.spec_kv_source = chain["spec_kv_source"]
        self.layers = tuple(int(L) for L in layers)
        self.spec_layers = tuple(int(L) for L in frozen_spec_layers)
        self.spec_weights = {}
        from . import qmm_moe
        if qmm_moe.is_mxfp4_checkpoint(pack):
            idx = qmm_moe._SafetensorIndex(pack)
            pinned = qmm_moe.parse_pin_layers(self.layers)
            if self.spec_layers:
                self.spec_weights = {
                    L: qmm_moe.MXFP4PrefixWeights(idx, L, self.cfg, pin_gpu=(L in pinned))
                    for L in self.spec_layers
                }
            self.weights = {
                L: qmm_moe.MXFP4LayerWeights(idx, L, self.cfg, pin_gpu=(L in pinned))
                for L in self.layers
            }
            self.fast_spec_batch = False
            self.head, self.norm = qmm_moe.load_mxfp4_head_norm(idx)
            idx.close_all()
            return
        trunk = stq.quant_from_config(str(pack / "config.json"), "trunk_quant")
        expert = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
        if self.spec_layers:
            from .prefix.layers import PrefixWeights  # the forward-only spec port (compressor, index keys, candidates)
            self.spec_weights = {L: PrefixWeights(str(pack), L, self.cfg, trunk, expert) for L in self.spec_layers}
        self.weights = {L: LayerWeights(str(pack), L, self.cfg, trunk, expert) for L in self.layers}
        # b20fast: run the frozen spec layers over a whole sub-batch (one expert-bank decode per layer per sub-batch
        # instead of one per row; per-row ops unchanged). Default False = the per-row load_row path.
        self.fast_spec_batch = False
        self.head = head_dense(str(pack / "model-globals.safetensors"), trunk)
        self.norm = stq.read_tensor(str(pack / "model-globals.safetensors"), "norm.weight")
        mx.eval(self.head, self.norm)

    # ---- entry -> the first core layer's input (frozen spec layers run here, per row, forward-only)
    def _comp_for(self, lora, scale):
        """(a, b, scale) of a comp_wkv pair at the spec kv source, else None; a comp_wkv anywhere else is refused (a
        core layer reads the compressed kv but writes none)."""
        at = [L for L, d in lora.items() if isinstance(d, dict) and COMP in d]
        if not at:
            return None
        if at != [self.spec_kv_source] or self.spec_weights[at[0]].ratio != 1:
            raise ValueError(f"comp_wkv at {at}: only the ratio-1 spec kv source ({self.spec_kv_source}) takes it")
        a, b = lora[at[0]][COMP]
        return a, b, float(scale)

    def _spec_forward(self, h, pre, st, n, comp=None):
        """Run the frozen spec layers on one row's entry state (mutating st: a kv/index/candidate source overwrites
        shared_kv / index_keys / selected / candidates; the incoming arrays are only the initial state). Deterministic
        (expert-sorted per-row MoE, no atomics), no stores kept. Returns (h, pre) at the first core layer's input.
        comp = (a, b, scale): the kv source's comp_wkv runs with that LoRA; its input rows land in st['comp_x']."""
        from .prefix.layers import prefix_layer_group
        hs, pres = [h], [pre]
        for L in self.spec_layers:
            W = self.spec_weights[L]
            hook = _CompLoRA(W.comp_wkv, *comp) if comp is not None and L == self.spec_kv_source else None
            if hook is not None:
                W.comp_wkv = hook
            try:
                hs, pres, _idx = prefix_layer_group(W, hs, pres, [st], None)
            finally:
                if hook is not None:
                    W.comp_wkv = hook.base
            if hook is not None:
                st["comp_x"] = hook.last_x
            del _idx
        h, pre = hs[0], pres[0]
        mx.eval(h, pre, *[v for v in st.values()])
        self._check_state(st, n)
        return h, pre

    def _check_state(self, st, n):
        """What the core layers read after the spec layers: ratio-1 compressed kv for every position, one selection
        row per position (a spec kv/index source wrote them; refuse a pass-through of the entry's kv arrays)."""
        c = self.cfg
        if st["shared_kv"].shape != (n, c["head_dim"]):
            raise ValueError(f"shared_kv {st['shared_kv'].shape} != ({n}, {c['head_dim']}) after the spec layers")
        if st["index_keys"].shape[0] != n or st["selected"].shape[0] != n or st["selected"].shape[1] == 0:
            raise ValueError(f"index_keys {st['index_keys'].shape} / selected {st['selected'].shape} for {n} positions")
        if st["candidates"].shape[0] != n or st["candidates"].shape[1] == 0:
            raise ValueError(f"candidates {st['candidates'].shape}: the candidate source did not run")

    def load_row(self, entry, n, comp=None):
        """load_entry (with the entry's kv ratio) + the frozen spec layers. Returns (h, pre, state) with the state
        values as one-element lists (the block.Layer per-row state layout). The twin of load_entry for callers that
        feed Layer directly (ddiff_probe.logprobs_batched gets this as its T.load_entry)."""
        t0 = time.perf_counter()
        h, pre, state = load_entry(entry, n, self.kv_ratio)
        mx.eval(h, pre, *state["shared_kv"], *state["index_keys"], *state["candidates"])
        block._tick("load_entry", t0)
        if self.spec_layers:
            t0 = time.perf_counter()
            s0 = _spec_stats0()
            try:
                st = {k: v[0] for k, v in state.items()}
                h, pre = self._spec_forward(h, pre, st, n, comp)
            finally:
                _spec_stats1(s0)
            state = {k: [st[k]] for k in STATE_KEYS + (("comp_x",) if "comp_x" in st else ())}
            block._tick("spec_layers", t0)
        return h, pre, state

    def _load_rows_spec_batch(self, rows, comp=None):
        """b20fast spec_batch: per-row load_entry, then the frozen spec layers over the sub-batch's rows together
        (prefix_layer_group with every row's state: per-row attention and GEMMs, one expert-bank decode per layer)."""
        hs, pres, sts, ns = [], [], [], []
        for r in rows:
            t0 = time.perf_counter()
            n = len(r["input_ids"]) - 1
            h, pre, state = load_entry(r["entry"], n, self.kv_ratio)
            mx.eval(h, pre, *state["shared_kv"], *state["index_keys"], *state["candidates"])
            block._tick("load_entry", t0)
            hs.append(h); pres.append(pre); ns.append(n)
            sts.append({k: v[0] for k, v in state.items()})
        t0 = time.perf_counter()
        s0 = _spec_stats0()
        try:
            hs, pres = self._spec_group(hs, pres, sts, ns, comp)
        finally:
            _spec_stats1(s0)
        block._tick("spec_layers", t0)
        state = {k: [st[k] for st in sts] for k in STATE_KEYS + (("comp_x",) if comp is not None else ())}
        mx.eval(*hs, *pres)
        return hs, pres, state

    def _spec_group(self, hs, pres, sts, ns, comp):
        from .prefix.layers import prefix_layer_group
        for L in self.spec_layers:
            W = self.spec_weights[L]
            hook = _CompLoRA(W.comp_wkv, *comp) if comp is not None and L == self.spec_kv_source else None
            if hook is not None:
                hook.xs = []
                W.comp_wkv = hook
            try:
                hs, pres, _idx = prefix_layer_group(W, hs, pres, sts, None)
            finally:
                if hook is not None:
                    W.comp_wkv = hook.base
            if hook is not None:
                if len(hook.xs) != len(sts):
                    raise AssertionError(f"comp_wkv hook saw {len(hook.xs)} rows, expected {len(sts)}")
                for st, x in zip(sts, hook.xs):
                    st["comp_x"] = x
            del _idx
        for i, st in enumerate(sts):
            mx.eval(hs[i], pres[i], *[v for v in st.values()])
            self._check_state(st, ns[i])
        return hs, pres

    def forward(self, row, lora, scale, *, keep=True):
        """Spec layers + core layers on one row; returns (h_last, pre_last, saved per core layer or None, state)."""
        h, pre, state = self.load_row(row["entry"], len(row["input_ids"]) - 1, self._comp_for(lora, scale))
        hs, pres, saved = [h], [pre], {}
        for L in self.layers:
            layer = Layer(self.weights[L], scale, keep_ffn_side=keep, keep_attn_side=keep and self.keep_attn_side)
            outs, nxt, store = layer.forward(hs, pres, lora[L], state)
            if keep:
                saved[L] = (hs, pres, store, layer)
            hs, pres = outs, nxt
        return hs[0], pres[0], saved, state

    def _load_rows(self, rows, comp=None):
        """Per-row entry load + spec layers, then the per-row states merged into the layer-major state layout."""
        if getattr(self, "fast_spec_batch", False) and self.spec_layers and len(rows) > 1:
            return self._load_rows_spec_batch(rows, comp)
        hs, pres, states = [], [], []
        for r in rows:
            h, pre, st = self.load_row(r["entry"], len(r["input_ids"]) - 1, comp)
            hs.append(h)
            pres.append(pre)
            states.append(st)
        state = {k: [st[k][0] for st in states] for k in STATE_KEYS + (("comp_x",) if comp is not None else ())}
        mx.eval(*hs, *pres)
        return hs, pres, state

    def logprobs_batched(self, rows, lora, scale):
        """Forward-only twin of rows_grads (layer-major core layers, the rows share each layer's expert decode), ending
        in row_head_tokens with a zero cotangent; per-token log-probs in row order. Callers check its first batch
        against logprob (max abs diff <= 1e-4) before trusting it (ddiff_probe.run_pass's parity rule)."""
        hs, pres, state = self._load_rows(rows, self._comp_for(lora, scale))
        for L in self.layers:
            layer = Layer(self.weights[L], scale, keep_ffn_side=False)
            hs, pres, _store = layer.forward(hs, pres, lora[L], state)
            del _store
        out = []
        for i, r in enumerate(rows):
            nll, _, _, _, _ = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"], r["input_ids"],
                                              r["loss_start"], self.head, lambda x: np.zeros_like(x))
            out.append(-nll)
        return out

    def rows_grads(self, rows, lora, scale, token_scale_fns):
        """Layer-major sub-batch: the rows go through each layer together (one expert read/decode serves them all),
        the head runs per row, then the backward runs layer by layer with per-row (unsummed) grads. Returns
        [(grads, info)] in row order; the caller folds them in that order (D19), so the result is the row-at-a-time
        computation. The spec layers run per row inside load_row before the core layers."""
        comp = self._comp_for(lora, scale)
        hs, pres, state = self._load_rows(rows, comp)
        if comp is not None:  # the consumer layers' backward sums d shared_kv here (fp32, one per row)
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        saved, routes = {}, [dict() for _ in rows]
        layer_list = list(self.layers)
        for idx_l, L in enumerate(layer_list):
            nxt_l = layer_list[idx_l + 1] if idx_l + 1 < len(layer_list) else None
            cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_l)
            layer = Layer(self.weights[L], scale, keep_attn_side=self.keep_attn_side)
            outs, nxt, store = layer.forward(hs, pres, lora[L], state)
            saved[L] = (hs, pres, store, layer)
            for i in range(len(rows)):  # route indices as the forward computed them (xexp dose logging)
                routes[i][L] = np.array(store["idx"][i]).astype(np.int16)
            hs, pres = outs, nxt
        d_out, d_pre, infos = [], [], []
        for i, r in enumerate(rows):
            t0 = time.perf_counter()
            nll, nll_sum, dh, dpre, cot = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"],
                                                          r["input_ids"], r["loss_start"], self.head, token_scale_fns[i])
            mx.eval(dh, dpre)
            block._tick("head_fwd_bwd", t0)
            d_out.append(dh)
            d_pre.append(dpre)
            infos.append({"logp": -nll, "nll_sum": nll_sum, "cot": cot, "route_idx": routes[i]})
        flips0 = block.STATS["route_flips_recompute"]
        per = [dict() for _ in rows]
        rev_layers = list(reversed(layer_list))
        with cpu_fastpath.cpu_lora_dw_session() as dw_sess:
            for idx_b, L in enumerate(rev_layers):
                nxt_b = rev_layers[idx_b + 1] if idx_b + 1 < len(rev_layers) else None
                cpu_fastpath.maybe_prefetch_qmm_layer(self.weights, nxt_b)
                lh, lp, store, layer = saved[L]
                d_out, d_pre, rg = layer.backward(lh, lp, lora[L], state, store, d_out, d_pre, per_row=True)
                for i, g in enumerate(rg):
                    per[i][L] = g
                del saved[L]
        if dw_sess is not None:
            dw_sess.join()
            per = cpu_fastpath.materialize_deferred_tree(per)
        if comp is not None:  # comp_wkv: the compressor tail's VJP given d shared_kv summed over layers 39 .. 21
            t0 = time.perf_counter()
            for i in range(len(rows)):
                per[i].setdefault(self.spec_kv_source, {})[COMP] = self._comp_grads(comp, state["comp_x"][i],
                                                                                     state["d_shared_kv"][i])
            self.last_d_shared_kv = state.pop("d_shared_kv")  # per-row fp32 (tests; KV-path share of the gradient)
            block._tick("bwd_comp_wkv", t0)
        flips = block.STATS["route_flips_recompute"] - flips0
        for info in infos:
            info["route_flips_recompute"] = flips
        return list(zip(per, infos))

    def _comp_grads(self, comp, x, dkv):
        """(d a, d b) fp32 of the comp_wkv pair for one row: VJP of comp_tail with the summed d shared_kv cast once to
        the kv's dtype (as core_backward casts its window gradient once). L20's own attention over the rows it just
        wrote is NOT on this path (the spec layer has no backward): the gradient is the consumers' 21..39 term."""
        a, b, sc = comp
        W = self.spec_weights[self.spec_kv_source]
        x = mx.stop_gradient(x)
        out, (da, db) = mx.vjp(lambda a_, b_: comp_tail(W, x, a_, b_, sc, self.cfg), [a, b],
                               [dkv.astype(mx.bfloat16)])
        mx.eval(da, db)
        return da.astype(mx.float32), db.astype(mx.float32)

    def routing(self, row, lora, scale):
        """Forward-only routing dump (DESIGN_CAPACITY_RUN_v2 2): per layer (route indices [S, top_k] int16, route weights
        [S, top_k] fp32) as Layer.forward computes them; no store is kept."""
        h, pre, state = self.load_row(row["entry"], len(row["input_ids"]) - 1, self._comp_for(lora, scale))
        hs, pres, out = [h], [pre], {}
        for L in self.layers:
            layer = Layer(self.weights[L], scale, keep_ffn_side=False)
            outs, nxt, store = layer.forward(hs, pres, lora[L], state)
            out[L] = (np.array(store["idx"][0]).astype(np.int16), np.array(store["w"][0].astype(mx.float32)))
            hs, pres = outs, nxt
        return out

    def logprob(self, row, lora, scale):
        """Per-token log-prob over the supervised span (fp32 numpy), forward only."""
        h39, pre39, _, _ = self.forward(row, lora, scale, keep=False)
        nll, _, _, _, _ = row_head_tokens(h39, pre39, self.norm, self.cfg["rms_norm_eps"], row["input_ids"],
                                          row["loss_start"], self.head, lambda x: np.zeros_like(x))
        return -nll

    def row_grads(self, row, lora, scale, token_scale_fn):
        if self._comp_for(lora, scale) is not None:
            raise ValueError("row_grads has no comp_wkv backward: use rows_grads")
        h39, pre39, saved, state = self.forward(row, lora, scale)
        t0 = time.perf_counter()
        nll, nll_sum, dh, dpre, cot = row_head_tokens(h39, pre39, self.norm, self.cfg["rms_norm_eps"],
                                                      row["input_ids"], row["loss_start"], self.head, token_scale_fn)
        mx.eval(dh, dpre)
        block._tick("head_fwd_bwd", t0)
        d_out, d_pre, grads = [dh], [dpre], {}
        flips0 = block.STATS["route_flips_recompute"]
        for L in reversed(self.layers):
            hs, pres, store, layer = saved[L]
            d_out, d_pre, g = layer.backward(hs, pres, lora[L], state, store, d_out, d_pre)
            grads[L] = g
        return grads, {"logp": -nll, "nll_sum": nll_sum, "cot": cot,
                       "route_idx": {L: np.array(saved[L][2]["idx"][0]).astype(np.int16) for L in self.layers},
                       "route_flips_recompute": block.STATS["route_flips_recompute"] - flips0}


# ---------------------------------------------------------------------------------------------------------------- objective
def gaw_token_scale(w, logp_ref):
    """Round-0 GAW: d L / d NLL_t = w * m_t / C, m from Delta_t = logpi_t - logpi_ref_t (no gradient)."""
    ref = np.asarray(logp_ref, np.float32)

    def fn(nll):
        delta = (-nll).astype(np.float64) - ref.astype(np.float64)
        m = (delta < LOG2) if w > 0 else (delta > LOG08)
        return (np.float32(w) * m.astype(np.float32) / np.float32(C_GAW)).astype(np.float32)
    return fn


class R0TokenScale:
    """Round-0 GAW (PLAN_ROUND0 section 2) plus the 14:20 flags, all OFF by default (then identical to
    gaw_token_scale). For one row with signed weight w, cached reference logpi_ref and Delta_t = logpi_t - logpi_ref_t:
      positives: m = 1[Delta < log 2] over the full supervised span;
      negatives: m = 1[Delta > log 0.8] over the code span [a, b) when code_span (else the full span), AND, with
                 neg_row_hinge=d, the whole row only while mean_{[a,b)} Delta > -d (per row per step, no gradient);
      cotangent of NLL_t = w m_t / C;
      pos_anchor=e (positives): + anchor_w * max(0, (mean logpi_ref - e) - mean logpi) over the full span, i.e. a
                 cotangent of anchor_w / n on every token while active (mean-normalised, not C).
    After a call, .info holds {masked, size, hinge_off, anchor_active, anchor_loss, dbar}."""

    def __init__(self, w, logp_ref, *, code_span=None, spans=None, neg_row_hinge=None, pos_anchor=None, anchor_w=1.0):
        """code_span (a, b) or spans [(a, b), ...] (--neg-mask-spans: a union inside the code span) restrict a
        negative's loss, masks and hinge mean; positives always use the full span."""
        self.w, self.ref = float(w), np.asarray(logp_ref, np.float32)
        self.spans = [tuple(x) for x in spans] if spans is not None else ([tuple(code_span)] if code_span else None)
        self.hinge, self.anchor, self.anchor_w = neg_row_hinge, pos_anchor, anchor_w
        self.info = {}

    def __call__(self, nll):
        n = nll.shape[0]
        logp = (-nll).astype(np.float64)
        delta = logp - self.ref.astype(np.float64)
        sel = np.zeros(n, bool)
        if self.w > 0 or self.spans is None:
            sel[:] = True
        else:
            for a, b in self.spans:
                sel[int(a):int(b)] = True
        if self.w > 0:
            m = (delta < LOG2) & sel
        else:
            m = (delta > LOG08) & sel
        dbar = float(delta[sel].mean()) if sel.any() else 0.0
        hinge_off = bool(self.w < 0 and self.hinge is not None and not dbar > -float(self.hinge))
        if hinge_off:
            m[:] = False
        cot = (np.float32(self.w) * m.astype(np.float32) / np.float32(C_GAW)).astype(np.float32)
        anchor_loss, active = 0.0, False
        if self.w > 0 and self.anchor is not None:
            gap = (float(self.ref.astype(np.float64).mean()) - float(self.anchor)) - float(logp.mean())
            if gap > 0:
                active, anchor_loss = True, float(self.anchor_w) * gap
                cot = (cot + np.float32(float(self.anchor_w) / n)).astype(np.float32)
        self.info = {"masked": int((~m & sel).sum()), "size": int(sel.sum()), "hinge_off": hinge_off,
                     "anchor_active": active, "anchor_loss": anchor_loss, "dbar": dbar}
        return cot


def sft_token_scale(n):
    return lambda nll: np.full(nll.shape, np.float32(1.0 / n), np.float32)


# ---------------------------------------------------------------------------------------------------------------- optimizer
def tree_keys(lora):
    return sorted(lora_to_tensors(lora))


def grads_to_np(grads):
    return lora_to_tensors(grads)


def clip_and_adam(params, grads_sum, n_div, opt, *, lr, clip=1.0, b1=0.9, b2=0.999, eps=1e-8):
    """CPU (numpy) D19 step on {key: fp32}: g = acc / n_div; spec clip_grad_norm; spec MLXAdam(bias_correction=True)
    with fp32 bias factors. Returns (params, opt, stats). Raises on non-finite (no update)."""
    keys = sorted(params)
    g = {k: (grads_sum[k] / np.float32(n_div)).astype(np.float32) for k in keys}
    if not all(np.isfinite(g[k]).all() for k in keys):
        raise FloatingPointError("non-finite gradient; optimizer not updated")
    total = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in keys))
    scale = min(clip / (total + 1e-6), 1.0)
    if scale < 1.0:
        g = {k: (g[k] * np.float32(scale)).astype(np.float32) for k in keys}
    t = opt["t"] + 1
    c1 = np.float32(lr) / (np.float32(1) - np.float32(b1) ** np.float32(t))
    c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(b2) ** np.float32(t))
    new = {}
    for k in keys:
        m = opt["m"][k] * np.float32(b1) + np.float32(1 - b1) * g[k]
        v = opt["v"][k] * np.float32(b2) + np.float32(1 - b2) * (g[k] * g[k])
        opt["m"][k], opt["v"][k] = m.astype(np.float32), v.astype(np.float32)
        new[k] = (params[k] - (c1 * m) / (np.sqrt(v) * c2 + np.float32(eps))).astype(np.float32)
        if not np.isfinite(new[k]).all():
            raise FloatingPointError(f"non-finite updated adapter {k}")
    opt["t"] = t
    return new, opt, {"grad_norm": total, "clip_scale": scale}


def new_opt(params):
    return {"t": 0, "m": {k: np.zeros_like(v) for k, v in params.items()},
            "v": {k: np.zeros_like(v) for k, v in params.items()}}
