"""Read a looped-core export (tools/loop_export_sushi.py's `sushi-dsv41-loop-v1` directory) into torch tensors.

Checked the way sushi's loader checks it: format, sha256 of entry.safetensors and of each adapter, shapes, finiteness,
the LoRA scale (alpha / rank == loop.json lora_scale), and the rounding mode (only "trainer" is supported here).

    meta, entry, core, coda = load_export(dir)
      entry[q] = {"gs", "gm" [hc, D], "a" [2D, r], "b" [r, D]}            q = 1 .. passes - 1
      core[L][site] / coda[L][site] = (a [in, r], b [r, out])            site in SITES; wo_a = list over groups
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

FORMAT = "sushi-dsv41-loop-v1"
ATTN_SITES = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
SHARED_SITES = ("w1", "w3", "w2")
SITES = ATTN_SITES + SHARED_SITES


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite(name, t):
    if not torch.isfinite(t).all():
        raise ValueError(f"{name}: non-finite values")
    return t


def _adapters(d: Path, info: dict, scale: float):
    cfg = json.loads((d / "adapter_config.json").read_text())
    f = d / "adapter.safetensors"
    if _sha(f) != info["adapter_sha256"] or cfg["adapter_sha256"] != info["adapter_sha256"]:
        raise ValueError(f"{f}: adapter sha256 mismatch")
    if abs(cfg["alpha"] / cfg["rank"] - scale) > 1e-12:
        raise ValueError(f"{d}: alpha / rank {cfg['alpha'] / cfg['rank']} != lora_scale {scale}")
    t = load_file(str(f))
    out = {}
    for L in info["layers"]:
        sites = {}
        for s in SITES:
            pre = f"blocks.{L}.attn.linears.{s}" if s in ATTN_SITES else f"blocks.{L}.ffn.shared_experts.{s}"
            if s == "wo_a":
                g = 0
                pairs = []
                while f"{pre}.g{g}.lora_a" in t:
                    pairs.append((_finite(f"{pre}.g{g}.lora_a", t[f"{pre}.g{g}.lora_a"].float()),
                                  _finite(f"{pre}.g{g}.lora_b", t[f"{pre}.g{g}.lora_b"].float())))
                    g += 1
                if pairs:
                    sites[s] = pairs
            elif f"{pre}.lora_a" in t:
                sites[s] = (_finite(f"{pre}.lora_a", t[f"{pre}.lora_a"].float()),
                            _finite(f"{pre}.lora_b", t[f"{pre}.lora_b"].float()))
        out[int(L)] = sites
    consumed = set()
    for L, sites in out.items():
        for s, v in sites.items():
            pre = f"blocks.{L}.attn.linears.{s}" if s in ATTN_SITES else f"blocks.{L}.ffn.shared_experts.{s}"
            if s == "wo_a":
                consumed |= {f"{pre}.g{g}.lora_{ab}" for g in range(len(v)) for ab in "ab"}
            else:
                consumed |= {f"{pre}.lora_a", f"{pre}.lora_b"}
    if consumed != set(t):  # an unknown site (routed experts, compressor, ...) would be silently dropped otherwise
        raise ValueError(f"{f}: tensors not bound to a supported site: {sorted(set(t) - consumed)[:4]}")
    want = set(info.get("targets") or [])
    have = {("shexp_" + s if s in SHARED_SITES else s) for sites in out.values() for s in sites}
    if want and want != have:
        raise ValueError(f"{f}: loop.json targets {sorted(want)} != bound sites {sorted(have)}")
    return out


def load_export(directory):
    d = Path(directory)
    meta = json.loads((d / "loop.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{d}: format {meta.get('format')!r}, want {FORMAT!r}")
    if meta.get("lora_round") != "trainer":
        raise ValueError(f"{d}: lora_round {meta.get('lora_round')!r}; only 'trainer' is supported")
    if meta.get("control"):
        raise ValueError(f"{d}: control exports are not supported")
    if meta.get("horizon_cond"):
        raise ValueError(f"{d}: horizon_cond exports are not supported; use vllm_loop_next")
    ef = d / "entry.safetensors"
    if _sha(ef) != meta["entry_sha256"]:
        raise ValueError(f"{ef}: sha256 mismatch")
    et = load_file(str(ef))
    D, hc, r = int(meta["hidden"]), int(meta["hc_mult"]), int(meta["entry_rank"])
    entry = {}
    consumed_entry = set()
    for q in range(1, int(meta["passes"])):
        keys = {k: f"entry.p{q}.{k}" for k in ("gs", "gm", "a", "b")}
        consumed_entry.update(keys.values())
        e = {k: _finite(fk, et[fk].float()) for k, fk in keys.items()}
        want = {"gs": (hc, D), "gm": (hc, D), "a": (2 * D, r), "b": (r, D)}
        for k, shp in want.items():
            if tuple(e[k].shape) != shp:
                raise ValueError(f"entry.p{q}.{k}: shape {tuple(e[k].shape)} != {shp}")
        e["zero"] = not (bool((e["gs"] != 0).any()) or bool((e["gm"] != 0).any()))
        entry[q] = e
    if set(et) != consumed_entry:
        raise ValueError(f"{ef}: unexpected entry tensors: {sorted(set(et) - consumed_entry)[:4]}")
    scale = float(meta["lora_scale"])
    ad = meta.get("adapters", {})
    core = _adapters(d / "core", ad["core"], scale) if "core" in ad else {}
    coda = _adapters(d / "coda", ad["coda"], scale) if "coda" in ad else {}
    c0, c1 = meta["core"]
    if core and sorted(core) != list(range(c0, c1)):
        raise ValueError(f"core adapter layers {sorted(core)} != core span [{c0}, {c1})")
    return meta, entry, core, coda
