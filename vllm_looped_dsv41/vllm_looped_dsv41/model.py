"""LoopedDeepseekV41ForCausalLM: vLLM's DeepSeek-V4.1 with kforge's stem-layout looped core (exl3_mlx/loop.py).

    h_c = prelude(x)                anchor = (S_a, P_a)   (materialized hc stream entering the core, carried pre-mix)
    pass 0: core(...)               the stock chain, bit for bit
    pass q >= 1: S_in = Entry_q(S_a, S_{q-1});  core_q(S_in, P_a) with the core LoRA, its own sliding-window caches
    [LoopCD-Hidden: S = loop_cd(S_last, S_ref, omega)]
    coda (with the coda LoRA when depth > 1), head

How it sits in vLLM v0.34 (see the study notes in README.md):
  * Pass q reuses the SAME decoder-layer modules (no weight copy). Only the sliding-window KV depends on a pass's
    input stream (layers 21+ read layer 20's compressed KV and indexer K; an index source in the core re-selects
    into the shared top-k buffer before its own attention reads it), so each core layer gets one extra
    DeepseekV4SWACache per pass, swapped into attn.swa_cache_layer for that pass.
  * The core's first layer must be an index source (24 is): it rewrites the top-k buffer on every pass, which is
    the trainer's reset of the selection to the anchor's (state["selected"] = sel0) with nothing left to restore.
  * The loop runs in DeepseekV4Model._run_layers (replaced per instance). It needs: decoder replay off
    (--no-swa-bounded-replay), no fused mHC all-reduce, no sequence parallel, no pipeline parallel.

Configuration (env, read in the worker):
  VLLM_LOOPED_DSV41_EXPORT     the sushi-dsv41-loop-v1 export directory (tools/loop_export_sushi.py)
  VLLM_LOOPED_DSV41_DEPTH      T (default: the export's trained passes); 1 = the stock model exactly
  VLLM_LOOPED_DSV41_CD_OMEGA   LoopCD-Hidden omega (default 0 = off)
  VLLM_LOOPED_DSV41_CD_REF     first | prev (default prev)
  VLLM_LOOPED_DSV41_MATERIALIZE_PASS0=1   (tests) pass 0 also starts from the materialized anchor, so an identity
                               export at T = 2 must equal T = 1 bit for bit
"""
from __future__ import annotations

import logging
import os
import types

import torch

from .export import load_export
from .lora import _on, bind_attention, bind_shared_expert, override_query_fuse
from .ops import entry_forward, loop_cd, loop_cd_pass

log = logging.getLogger("vllm_looped_dsv41")

ENV = "VLLM_LOOPED_DSV41_"


def _env(name, default=None):
    v = os.environ.get(ENV + name, "").strip()
    return v if v else default


def _find_model(root):
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model
    found = [m for m in root.modules() if isinstance(m, DeepseekV4Model)]
    if len(found) != 1:
        raise RuntimeError(f"expected one DeepseekV4Model inside {type(root).__name__}, found {len(found)}")
    return found[0]


class _State:
    def __init__(self):
        self.pass_idx = 0


def install_loop(model, export_dir, depth=None, cd_omega=0.0, cd_ref="prev", materialize0=False):
    """Bind the loop onto a constructed DeepseekV4Model (inside the vLLM model __init__: needs the vLLM config)."""
    from vllm.config import get_current_vllm_config
    from vllm.models.deepseek_v41.nvidia import model as NM
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

    meta, entry, core_lora, coda_lora = load_export(export_dir)
    cfg = model.config
    c0, c1 = (int(x) for x in meta["core"])
    passes = int(meta["passes"])
    depth = passes if depth is None else int(depth)
    if not 1 <= depth <= 4:
        raise ValueError(f"depth {depth}: 1..4")
    cd_omega = float(cd_omega)
    delta_rms_match = bool(meta.get("delta_rms_match", False))
    if model.start_layer != 0 or model.end_layer != cfg.num_hidden_layers:
        raise RuntimeError("pipeline parallelism is not supported by the loop")
    if list(meta["coda"]) != list(range(c1, model.end_layer)):
        raise ValueError(f"coda {meta['coda']} != layers [{c1}, {model.end_layer})")
    if c0 not in cfg.index_source_layer_ids:
        raise NotImplementedError(f"core start {c0} is not an index source: the selection reset needs a snapshot")
    if max(cfg.kv_source_layer_ids) >= c0:
        raise NotImplementedError("a kv source inside the core would make a pass rewrite the compressed KV")
    vcfg = get_current_vllm_config()
    if getattr(vcfg.cache_config, "swa_bounded_replay", False) or model.decoder_replay_layers is not None:
        raise RuntimeError("run with --no-swa-bounded-replay (decoder replay skips the loop's layers)")
    for L in range(model.start_layer, model.end_layer):
        lay = model.layers[L]
        if getattr(lay, "fuse_mhc_all_reduce", False) or getattr(lay, "use_sequence_parallel", False):
            raise RuntimeError(f"layer {L}: fused mHC all-reduce / sequence parallel are not supported by the loop")
    if int(meta["hidden"]) != cfg.hidden_size or int(meta["hc_mult"]) != cfg.hc_mult:
        raise ValueError("export hidden / hc_mult do not match the model config")
    for L in list(range(c0, c1)) + list(meta["coda"]):
        if L in getattr(cfg, "engram_layer_ids", ()):
            raise NotImplementedError(f"engram layer {L} inside the loop span")

    state = _State()
    scale = float(meta["lora_scale"])
    if materialize0:  # test mode: every pass takes the unfused query path, so an identity export is exact
        for L in list(range(c0, c1)) + list(meta["coda"]):
            override_query_fuse(model.layers[L].attn, lambda orig: False)
    if depth > 1:
        for L, sites in core_lora.items():
            bind_attention(model.layers[L].attn, sites, scale, active=lambda: state.pass_idx >= 1)
            bind_shared_expert(_shared_mlp(model.layers[L]), sites, scale, active=lambda: state.pass_idx >= 1)
        for L, sites in coda_lora.items():
            bind_attention(model.layers[L].attn, sites, scale, active=lambda: True)
            bind_shared_expert(_shared_mlp(model.layers[L]), sites, scale, active=lambda: True)

    # one extra sliding-window cache per core layer per pass >= 1
    swa = {}
    for q in range(1, depth):
        for L in range(c0, c1):
            o = model.layers[L].attn.swa_cache_layer
            swa[q, L] = DeepseekV4SWACache(
                head_dim=o.head_dim, window_size=o.window_size, dtype=o.dtype, prefix=f"{o.prefix}_p{q}",
                cache_config=o.cache_config, backend_cls=o.backend_cls, block_size=o.block_size,
                packed_bytes_per_token=o.packed_bytes_per_token, packed_page_alignment=o.packed_page_alignment,
                packed_block_stride_alignment=o.packed_block_stride_alignment, bounded_replay=o.bounded_replay)
    model._loop_swa = torch.nn.ModuleList(list(swa.values()))  # registered (kept alive, moved with the model)

    cd_at = loop_cd_pass(cd_omega, cd_ref, depth)
    orig_run = model._run_layers
    post = NM.mhc_post_tilelang

    def materialize(x, r, p, c):
        if not isinstance(x, torch.Tensor):
            raise RuntimeError(f"unfinalized MoE output ({type(x).__name__}) at a loop boundary")
        return post(x, r, p, c)

    def run_looped(self, layer_ids, h, pos, ids_in, pre, post_mix, res_mix, resid, aux, eh=None, em=None):
        if layer_ids != range(self.start_layer, self.end_layer):
            raise RuntimeError(f"loop: unexpected layer range {layer_ids}")
        x, r, p, c, pre = orig_run(range(self.start_layer, c0), h, pos, ids_in, pre, post_mix, res_mix, resid,
                                   aux, eh, em)
        if depth == 1 and not materialize0:
            return orig_run(range(c0, self.end_layer), x, pos, ids_in, pre, p, c, r, aux, eh, em)
        s_a, p_a = materialize(x, r, p, c), pre
        if materialize0:
            x, r, p, c, pre = orig_run(range(c0, c1), s_a, pos, ids_in, p_a, None, None, None, aux, eh, em)
        else:
            x, r, p, c, pre = orig_run(range(c0, c1), x, pos, ids_in, pre, p, c, r, aux, eh, em)
        outs = {}
        for q in range(1, depth):
            s_prev = materialize(x, r, p, c)
            outs[q - 1] = s_prev
            e = entry[min(q, passes - 1)]
            ed = {k: _on(e[k], s_a) for k in ("gs", "gm", "a", "b")}  # loaded on CPU; moved once per device
            s_in = entry_forward(s_a, s_prev, ed, zero=e["zero"], delta_rms_match=delta_rms_match)
            saved = {L: self.layers[L].attn._modules["swa_cache_layer"] for L in range(c0, c1)}
            state.pass_idx = q
            try:
                for L in range(c0, c1):
                    self.layers[L].attn._modules["swa_cache_layer"] = swa[q, L]
                x, r, p, c, pre = orig_run(range(c0, c1), s_in, pos, ids_in, p_a, None, None, None, aux, eh, em)
            finally:
                for L, m in saved.items():
                    self.layers[L].attn._modules["swa_cache_layer"] = m
                state.pass_idx = 0
        if cd_at is not None:
            s_cd = loop_cd(materialize(x, r, p, c), outs[cd_at], cd_omega)
            return orig_run(range(c1, self.end_layer), s_cd, pos, ids_in, pre, None, None, None, aux, eh, em)
        return orig_run(range(c1, self.end_layer), x, pos, ids_in, pre, p, c, r, aux, eh, em)

    model._run_layers = types.MethodType(run_looped, model)
    model._loop_info = {"export": str(export_dir), "core": [c0, c1], "depth": depth, "cd_omega": cd_omega,
                        "cd_ref": cd_ref, "materialize0": materialize0, "passes": passes,
                        "delta_rms_match": delta_rms_match,
                        "entry_zero": {q: entry[q]["zero"] for q in entry}}
    log.warning("looped DSV4.1: %s", model._loop_info)
    return model


def _shared_mlp(layer):
    ffn = layer.ffn
    mlp = getattr(ffn, "shared_experts", None)
    if mlp is None:  # the fused runner may hold it
        mlp = getattr(getattr(ffn, "experts", None), "shared_experts", None)
    if mlp is None or not hasattr(mlp, "gate_up_proj"):
        raise RuntimeError(f"no shared-expert MLP found on {type(ffn).__name__} (mega-MoE shared fusion on?)")
    return mlp


def _check_modes(vcfg):
    """Refuse the execution modes the loop is not validated in (the per-pass cache swap, pass index and first-use
    device copies are Python state that CUDA graphs / torch.compile would capture once)."""
    if not getattr(vcfg.model_config, "enforce_eager", False):
        raise RuntimeError("the looped model needs --enforce-eager")
    extra = getattr(vcfg, "additional_config", None) or {}
    if isinstance(extra, dict) and extra.get("decode_backend") not in (None, "", "default"):
        raise RuntimeError(f"decode_backend={extra.get('decode_backend')!r} bypasses _run_layers; not supported")
    tp = vcfg.parallel_config.tensor_parallel_size
    if tp > 1 and os.environ.get("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "") != "1":
        raise RuntimeError("set VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 at TP > 1: the shared-expert w2 LoRA all-reduces "
                           "inside down_proj, which must not run on the overlapped aux stream (NCCL ordering)")
    if vcfg.parallel_config.pipeline_parallel_size > 1:
        raise RuntimeError("pipeline parallelism is not supported by the loop")


def _base_cls():
    from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM
    return DeepseekV41ForCausalLM


def _patch_no_mhc_fusion():
    from vllm.models.deepseek_v41.nvidia import model as NM
    for name in ("supports_mhc_overlap", "supports_mhc_all_reduce"):
        if hasattr(NM, name):
            setattr(NM, name, lambda *a, **k: False)


def make_class():
    Base = _base_cls()

    class LoopedDeepseekV41ForCausalLM(Base):
        def __init__(self, *, vllm_config, prefix: str = ""):
            export = _env("EXPORT")
            if not export:  # no export: the stock model, nothing patched or bound
                super().__init__(vllm_config=vllm_config, prefix=prefix)
                self._loop_test_scale = _env("TEST_SCALE_WEIGHTS", "0") == "1"
                log.warning("looped DSV4.1 plugin: %sEXPORT unset, serving the stock model", ENV)
                return
            _check_modes(vllm_config)
            _patch_no_mhc_fusion()
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            self._loop_test_scale = _env("TEST_SCALE_WEIGHTS", "0") == "1"
            install_loop(_find_model(self), export, depth=_env("DEPTH"),
                         cd_omega=float(_env("CD_OMEGA", "0")), cd_ref=_env("CD_REF", "prev"),
                         materialize0=_env("MATERIALIZE_PASS0", "0") == "1")

        def forward(self, *args, **kw):
            if getattr(self, "_loop_test_scale", False):
                _test_scale_weights(self)
                self._loop_test_scale = False
            return super().forward(*args, **kw)

    return LoopedDeepseekV41ForCausalLM


@torch.no_grad()
def _test_scale_weights(root):
    """PROBE ONLY (--load-format dummy): vLLM's dummy init draws bf16 params from U(+-1e-3), so norms scale activations
    by ~1e-3 and the logits are ~1e-5: no gate could see anything. Set every RMSNorm weight to 1 and scale the LM head
    by 30 (logit std ~1). Deterministic, so every probe server (stock included: see the stock path) gets the same."""
    n = 0
    for name, mod in root.named_modules():
        if type(mod).__name__ == "RMSNorm" and isinstance(getattr(mod, "weight", None), torch.Tensor):
            mod.weight.fill_(1.0)
            n += 1
        elif name.endswith("lm_head") and isinstance(getattr(mod, "weight", None), torch.Tensor):
            mod.weight.mul_(30.0)
    log.warning("looped DSV4.1 TEST: %d RMSNorm weights set to 1, lm_head x30", n)


_CLS = {}


def __getattr__(name):  # lazy (PEP 562): the vLLM base class is imported only when vLLM asks for ours
    if name == "LoopedDeepseekV41ForCausalLM":
        if name not in _CLS:
            _CLS[name] = make_class()
        return _CLS[name]
    raise AttributeError(name)
