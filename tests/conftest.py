"""Test isolation: the laptop power checks in tools/r0_train.py report 'fine' unless a test overrides them, so results
do not depend on the battery of the machine running the tests."""
import sys

import pytest


@pytest.fixture(autouse=True)
def _power_ok(monkeypatch, request):
    if request.node.fspath.basename == "test_power.py" and "r0_train" not in request.node.name:
        return
    G = sys.modules.get("test_r0_gaw")
    if G is None:
        return
    pw = getattr(G.R0, "power", None)
    if pw is not None:
        monkeypatch.setattr(pw, "preflight", lambda *a, **k: None)
        monkeypatch.setattr(pw, "midrun", lambda *a, **k: None)
        monkeypatch.setattr(pw, "record", lambda *a, **k: {"test": True})
