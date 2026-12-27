"""Export a looped-DeepSeek SFT checkpoint (stem layout, exl3_mlx.loop) for sushi's looped decoder (`--loop <dir>`).

    python tools/loop_export_sushi.py <ckpt/step-N | ckpt/step-N/loop> --out <dir> [--base-identity F] [--zero]

Reads `loop/loop_config.json` + `loop/loop.safetensors` (exl3_mlx.loop.save_loop: sha-checked, spec-checked) and writes

    <out>/loop.json            what sushi needs to run the loop (below)
    <out>/entry.safetensors    entry.p<q>.{gs, gm} [hc, D], .a [2D, r], .b [r, D], F32, sorted keys, q = 1..passes-1
    <out>/core/                the core LoRA (passes >= 1 of layers core_start..core_end-1) as a stqtrain.export_adapter dir
    <out>/coda/                the coda LoRA (layers >= core_end; active only at T > 1, or always for a --control run)

loop.json: format, core [start, end), coda layers, passes (trained T; pass p >= T reuses entry T-1), entry_rank,
hidden, hc_mult, lora_rank, lora_scale (the trainer's SFTConfig.scale; alpha = scale * rank in the adapter configs so
sushi's alpha / rank is the same f32), lora_round (the trainer's LoRA rounding: `trainer` = (base_f32 + scale z) rounded
once, unless the run recorded --lora-round sushi), control, zero_gates per pass, and the source checkpoint's sha256s.

--zero writes the same layout with every entry gate and every LoRA B at zero: sushi at any depth must then be the stock
model bit for bit (V1's identity check of the per-pass rings, anchor and re-selection).
Only the stem layout is exported (tied / separate reuse B20's adapter on every visit; sushi's --loop does not serve
them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

FORMAT = "sushi-dsv41-loop-v1"
ENTRY_KEYS = LP.ENTRY_NAMES


def loop_dir_of(path):
    p = Path(path)
    if (p / "loop_config.json").is_file():
        return p
    if (p / "loop" / "loop_config.json").is_file():
        return p / "loop"
    raise SystemExit(f"{p}: neither a loop dir (loop_config.json) nor a checkpoint holding loop/")


def _lora_round(loop_dir, cfg):
    """The LoRA rounding the run trained with: loop_config training.cfg / the ckpt's state.json, else the default.
    An empty value is a run without --lora-round (loop_sft_train's default): it trained with the default rounding."""
    tr = cfg.get("training") or {}
    for src in (tr, tr.get("cfg") or {}):
        if src.get("lora_round"):
            return str(src["lora_round"])
    st = loop_dir.parent / "state.json"
    if st.is_file():
        s = json.loads(st.read_text())
        if s.get("lora_round"):
            return str(s["lora_round"])
    return "trainer"


def _zeroed(loop):
    out = dict(LP.zero_loop(loop))
    out.pop("entry_horizon", None)
    for part in ("core_lora", "coda_lora"):
        out[part] = {L: {s: (a, b * 0) for s, (a, b) in d.items()} for L, d in loop[part].items()}
    return out


def entry_tensors(loop):
    out = {}
    for q, e in loop["entry"].items():
        for k in ENTRY_KEYS:
            out[f"entry.p{int(q)}.{k}"] = np.array(e[k], np.float32)
    for key, h in (loop.get("entry_horizon") or {}).items():
        tag = f"p{int(key[0])}_r{int(key[1])}" if isinstance(key, tuple) else str(key)
        for k in ("gs", "gm"):
            out[f"entry.horizon.{tag}.{k}"] = np.array(h[k], np.float32)
    return out


def _pass_is_zero(loop, q: int) -> bool:
    if not LP.entry_is_zero(loop["entry"][q]):
        return False
    for key, h in (loop.get("entry_horizon") or {}).items():
        hq = int(key[0]) if isinstance(key, tuple) else int(str(key).split("_r", 1)[0][1:])
        if hq == int(q):
            if np.any(np.asarray(h["gs"], np.float32) != 0) or np.any(np.asarray(h["gm"], np.float32) != 0):
                return False
    return True


def export(src, out, *, base_identity=None, zero=False):
    loop_dir = loop_dir_of(src)
    cfg = json.loads((loop_dir / "loop_config.json").read_text())
    spec, loop = LP.load_loop(loop_dir)
    if spec.lora_mode != "stem":
        raise SystemExit(f"{loop_dir}: lora_mode {spec.lora_mode!r}; sushi's --loop serves the stem layout only")
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    scale = float(tcfg.get("scale", 2.0))
    control = bool(tcfg.get("control", False))
    if zero:
        loop = _zeroed(loop)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    et = entry_tensors(loop)
    hc, hidden = et["entry.p1.gs"].shape
    entry_sha = T.save_tensors(et, out / "entry.safetensors")
    rank = int(spec.lora_rank)
    alpha = scale * rank
    if np.float32(alpha / rank) != np.float32(scale):  # sushi: f32(alpha / rank) in f64
        raise SystemExit(f"scale {scale} does not round-trip through alpha / rank at rank {rank}")
    ident = base_identity or {"note": "not recorded by the exporter"}
    training = {"source": str(loop_dir), "loop_sha256": cfg["loop_sha256"], "step": (cfg.get("training") or {}).get("step"),
                "zeroed": bool(zero)}
    parts = {}
    for part in ("core", "coda"):
        lora = {L: d for L, d in loop[f"{part}_lora"].items() if d}
        if not lora:
            continue
        c = T.export_adapter(lora, out / part, rank=rank, alpha=alpha, base_identity=ident, training=training)
        groups = {int(np.asarray(d["wo_a"][0]).shape[0]) for d in lora.values() if "wo_a" in d}
        if groups and groups != {c.get("wo_a_groups")}:  # export_adapter assumes the release's 8
            if len(groups) != 1:
                raise SystemExit(f"{part}: wo_a group counts differ across layers: {sorted(groups)}")
            c["wo_a_groups"] = groups.pop()
            (out / part / "adapter_config.json").write_text(json.dumps(c, indent=2) + "\n")
        parts[part] = {"layers": c["adapter_layers"], "adapter_sha256": c["adapter_sha256"],
                       "targets": c.get("targets", ["wo_b", "wq_a"])}
    coda = sorted(int(L) for L in loop["coda_lora"]) if loop.get("coda_lora") else []
    has_horizon = bool(loop.get("entry_horizon"))
    meta = {
        "format": FORMAT,
        "core": [int(spec.core_start), int(spec.core_end)],
        "coda": coda,
        "passes": int(spec.passes),
        "entry_rank": int(spec.entry_rank),
        "hidden": int(hidden),
        "hc_mult": int(hc),
        "lora_rank": rank,
        "lora_scale": scale,
        "lora_round": _lora_round(loop_dir, cfg),
        "control": control,
        "delta_rms_match": bool(spec.delta_rms_match),
        "zero_gates": {f"p{q}": _pass_is_zero(loop, q) for q in sorted(loop["entry"])},
        "entry_sha256": entry_sha,
        "adapters": parts,
        "entry": cfg.get("entry"),
        "source": training,
    }
    if has_horizon and not zero:
        meta["horizon_cond"] = True
    if spec.coda_lora_layers is not None:
        meta["coda_lora_layers"] = int(spec.coda_lora_layers)
    (out / "loop.json").write_text(json.dumps(meta, indent=2) + "\n")
    check(out)
    return meta


def check(out):
    """Read an export back: sha256s, keys, shapes and finiteness (what sushi's loader refuses, checked here first)."""
    out = Path(out)
    meta = json.loads((out / "loop.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{out}: format {meta.get('format')} != {FORMAT}")
    if hashlib.sha256((out / "entry.safetensors").read_bytes()).hexdigest() != meta["entry_sha256"]:
        raise ValueError(f"{out}: entry.safetensors sha256 mismatch")
    et = T.load_tensors(out / "entry.safetensors")
    D, hc, r = meta["hidden"], meta["hc_mult"], meta["entry_rank"]
    want = {}
    for q in range(1, meta["passes"]):
        want |= {f"entry.p{q}.gs": (hc, D), f"entry.p{q}.gm": (hc, D), f"entry.p{q}.a": (2 * D, r),
                 f"entry.p{q}.b": (r, D)}
    extra = set(et) - set(want)
    if extra:
        for k in sorted(extra):
            parts = k.split(".")
            if (
                len(parts) != 4
                or parts[0] != "entry"
                or parts[1] != "horizon"
                or parts[3] not in ("gs", "gm")
                or "_r" not in parts[2]
                or not parts[2].startswith("p")
            ):
                raise ValueError(f"{out}: unexpected entry tensor key {k!r}")
            q_s, rem_s = parts[2][1:].split("_r", 1)
            if not (q_s.isdigit() and rem_s.isdigit() and 1 <= int(q_s) < meta["passes"]):
                raise ValueError(f"{out}: invalid horizon entry key {k!r}")
            mate = f"entry.horizon.{parts[2]}.{'gm' if parts[3] == 'gs' else 'gs'}"
            if mate not in et or tuple(et[k].shape) not in ((hc, 1), (hc, D)):
                raise ValueError(f"{out}: invalid horizon entry shape or missing pair for {k!r}")
    if not set(want).issubset(set(et)) or any(tuple(et[k].shape) != s for k, s in want.items()):
        raise ValueError(f"{out}: entry tensors {sorted(et)} do not match passes {meta['passes']}, D {D}, rank {r}")
    if meta.get("horizon_cond") and not extra:
        raise ValueError(f"{out}: horizon_cond=True in loop.json without entry.horizon.* tensors")
    if extra and not meta.get("horizon_cond"):
        raise ValueError(f"{out}: entry.horizon.* tensors present without horizon_cond=True in loop.json")
    if not all(np.isfinite(v).all() for v in et.values()):
        raise ValueError(f"{out}: entry tensors must be finite")
    for part, info in meta["adapters"].items():
        c = json.loads((out / part / "adapter_config.json").read_text())
        if c["adapter_sha256"] != info["adapter_sha256"] or c["alpha"] / c["rank"] != meta["lora_scale"]:
            raise ValueError(f"{out}/{part}: adapter config disagrees with loop.json")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="ckpt/step-N (holding loop/) or the loop dir itself")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-identity", help="a JSON file with a base_identity object (tools/base_identity_stq175.json)")
    ap.add_argument("--zero", action="store_true", help="every entry gate and every LoRA B at zero (identity export)")
    a = ap.parse_args(argv)
    ident = None
    if a.base_identity:
        j = json.loads(Path(a.base_identity).read_text())
        ident = j.get("base_identity", j)
    meta = export(a.src, a.out, base_identity=ident, zero=a.zero)
    print(json.dumps({k: meta[k] for k in ("core", "coda", "passes", "lora_scale", "lora_round", "control",
                                           "zero_gates")}))


if __name__ == "__main__":
    main()
