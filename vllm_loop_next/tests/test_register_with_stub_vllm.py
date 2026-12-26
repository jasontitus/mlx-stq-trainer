"""Plugin hooks against a stand-in `vllm` package with the module layout of vLLM 0.34 (no GPU, no vLLM)."""

from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dsv41_loop import plugin, sm121_tilelang  # noqa: E402
from dsv41_loop.math_ops import LoopAdapterBundle  # noqa: E402

BUNDLE = LoopAdapterBundle(core_start=2, core_end=6, passes=3, hidden_size=8, hc_mult=4, entry_rank=2, lora_rank=2,
                           lora_scale=1.0, control=False, entries={}, core_lora={}, coda_lora={})


class VLLMValidationError(Exception):
    """As in vLLM: not a ValueError."""


class EngineCore:
    def preprocess_add_request(self, request):
        return request, 0


class ModelState:
    def __init__(self, vllm_config, model, encoder_cache, device):
        self.added = []

    def add_request(self, req_index, new_req_data):
        self.added.append(new_req_data.req_id)

    def remove_request(self, req_id): ...
    def prepare_inputs(self, input_batch, req_states): ...
    def prepare_dummy_inputs(self, num_reqs, num_tokens): ...


def _cls(name, *methods):
    return type(name, (nn.Module,), {m: lambda self, *a, **k: None for m in methods})


@pytest.fixture
def vllm(monkeypatch):
    """Installs the stand-in; returns `add(dotted name, **attributes)` for more modules."""
    def add(name, **attrs):
        parent = ""
        for part in name.split("."):
            full = f"{parent}.{part}" if parent else part
            if full not in sys.modules:
                m = types.ModuleType(full)
                m.__path__ = []
                m.__spec__ = importlib.machinery.ModuleSpec(full, None, is_package=True)
                monkeypatch.setitem(sys.modules, full, m)
                if parent:
                    setattr(sys.modules[parent], part, m)
            parent = full
        for k, v in attrs.items():
            setattr(sys.modules[name], k, v)
        return sys.modules[name]

    def model_state():
        return type("DeepseekV41ModelState", (ModelState,), {})

    add("vllm.platforms", current_platform=types.SimpleNamespace(
        is_cuda=lambda: True, is_device_capability_family=lambda family: False))
    add("vllm.envs")
    add("vllm.exceptions", VLLMValidationError=VLLMValidationError)
    add("vllm.model_executor.models.utils", extract_layer_index=lambda prefix: 0)
    add("vllm.v1.engine.core", EngineCore=type("EngineCore", (EngineCore,), {
        "preprocess_add_request": EngineCore.preprocess_add_request}))
    add("vllm.v1.worker.gpu.cudagraph_utils")
    add("vllm.models.deepseek_v41.nvidia.model_state", DeepseekV41ModelState=model_state())
    add("vllm.models.deepseek_v41.nvidia.model",
        DeepseekV4Model=_cls("DeepseekV4Model", "forward", "load_weights"),
        DeepseekV41LLMForCausalLM=_cls("DeepseekV41LLMForCausalLM"),
        DeepseekV4MoE=_cls("DeepseekV4MoE", "defer_finalize"),
        _select_dsv4_attn_cls=lambda cfg: nn.Module)
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(plugin, "load_loop_bundle", lambda *a, **k: BUNDLE)
    for k, v in {"DIR": "x", "DEPTH": "3", "DYNAMIC_DEPTH": "1"}.items():
        monkeypatch.setenv(f"DSV41_LOOP_{k}", v)
    add.model_state = model_state
    return add


def _req(i, extra_args):
    return types.SimpleNamespace(req_id=f"r{i}", request_id=f"r{i}", prefill_token_ids=[1, 2], num_computed_tokens=0,
                                 sampling_params=types.SimpleNamespace(extra_args=extra_args))


BAD = [{"loop_depth": 4}, {"loop_depth": 2.0}, {"loop_cd_omega": 3}, {"dsv41_loop": {"loop_cd_ref": "x"}}]
NESTED: list = []
for _ in range(100_000):
    NESTED = [NESTED]
# numbers no float holds, NaN, and a value too deep to be printed: other errors than ValueError, or none at all
ODD = [{"loop_cd_omega": 10**400}, {"loop_halt_threshold": 10**400}, {"loop_depth": 10**5000},
       {"loop_halt_threshold": float("nan")}, {"loop_cd_omega": float("nan")}, {"loop_cd_ref": NESTED}]


def test_invalid_override_is_refused_when_the_engine_takes_the_request_in(vllm):
    plugin.register()
    core = sys.modules["vllm.v1.engine.core"].EngineCore()
    for i, bad in enumerate(BAD + ODD):
        with pytest.raises(VLLMValidationError, match="loop_" if bad in BAD else None):
            core.preprocess_add_request(_req(i, bad))
    for ok in (None, {}, {"loop_depth": 2, "loop_cd_omega": 0.25}, {"other": 1}):
        req = _req(9, ok)
        assert core.preprocess_add_request(req) == (req, 0)


def test_no_admission_check_when_overrides_are_ignored(vllm, monkeypatch):
    monkeypatch.setenv("DSV41_LOOP_DYNAMIC_DEPTH", "0")
    plugin.register()
    req = _req(0, BAD[0])
    assert sys.modules["vllm.v1.engine.core"].EngineCore().preprocess_add_request(req) == (req, 0)


def test_register_survives_a_vllm_without_the_admission_hook(vllm):
    del sys.modules["vllm.v1.engine.core"].EngineCore
    plugin.register()
    assert plugin._REGISTERED


@pytest.mark.parametrize("which", ["hopper", "sm121"])
def test_invalid_override_never_raises_in_the_worker(vllm, which, caplog):
    cfg = plugin.LoopRuntimeConfig.from_env()
    mod = sys.modules["vllm.models.deepseek_v41.nvidia.model"]
    if which == "hopper":
        cls = sys.modules["vllm.models.deepseek_v41.nvidia.model_state"].DeepseekV41ModelState
        plugin._install_hopper_state_and_graph_hooks(cfg, BUNDLE, mod)
    else:
        cls = vllm.model_state()
        vllm("vllm.models.deepseek_v4_1.nvidia.model_state", DeepseekV41ModelState=cls)
        sm121_tilelang._install_sm121_state_and_graph_hooks(cfg, BUNDLE, mod)
    state = cls(None, nn.Module(), None, torch.device("cpu"))
    for i, bad in enumerate(BAD + ODD):
        state.add_request(i, _req(i, bad))
        ctrl = state._dsv41_phase_tracker.get_request_state(f"r{i}")[2]
        assert (ctrl.depth, ctrl.cd_omega, ctrl.cd_ref, ctrl.halt_threshold) == (3, 0.0, "prev", None)
        assert f"request r{i} has an invalid loop override" in caplog.text
    state.add_request(20, _req(20, {"loop_depth": 2}))
    assert state._dsv41_phase_tracker.get_request_state("r20")[2].depth == 2
    assert state.added == [f"r{i}" for i in range(10)] + ["r20"]


def _on_sm12x(monkeypatch):
    calls = []
    monkeypatch.setattr(sys.modules["vllm.platforms"].current_platform, "is_device_capability_family",
                        lambda family: family == 120)
    monkeypatch.setattr(sm121_tilelang, "register_sm121", lambda cfg, bundle: calls.append(cfg.depth))
    return calls


def test_sm12x_without_the_fork_package_uses_the_generic_hooks(vllm, monkeypatch):
    calls = _on_sm12x(monkeypatch)
    mod = sys.modules["vllm.models.deepseek_v41.nvidia.model"]
    before = mod.DeepseekV4Model.forward
    plugin.register()
    assert calls == [] and mod.DeepseekV4Model.forward is not before


def test_sm12x_with_the_fork_package_uses_the_sm121_hooks(vllm, monkeypatch):
    calls = _on_sm12x(monkeypatch)
    vllm("vllm.models.deepseek_v4_1.nvidia.model")
    plugin.register()
    assert calls == [3]


def test_sm12x_a_broken_fork_package_is_not_mistaken_for_a_missing_one(vllm, monkeypatch, tmp_path):
    _on_sm12x(monkeypatch)
    pkg = tmp_path / "deepseek_v4_1"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("import surely_not_installed\n")
    monkeypatch.setattr(sys.modules["vllm.models"], "__path__", [str(tmp_path)])
    with pytest.raises(ModuleNotFoundError, match="surely_not_installed"):
        plugin.register()
