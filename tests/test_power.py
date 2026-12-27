"""Laptop power checks (tools/power.py) and their wiring in r0_train: parsing real pmset output; preflight refuses
battery / a weak adapter / low battery without fast charge; the mid-run check stops a run cleanly with a checkpoint
(event power_stop, ABORTED, no JUDGED). Desktops always pass."""
import importlib.util
import json
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("power", TREE / "tools" / "power.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

VEJAS_BATT = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=36503651)\t7%; charging; 20:00 remaining present: true\n"
VEJAS_15W = " Wattage = 15W\n Current = 3000mA\n Voltage = 5000mV\n"
GOOD_70W = " Wattage = 70W\n"
ON_BATT = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t64%; discharging; 3:10 remaining present: true\n"
STUDIO = "Now drawing from 'AC Power'\n"


def test_parse_real_outputs():
    r = P.parse(VEJAS_BATT, VEJAS_15W)
    assert r == {"on_ac": True, "battery_pct": 7, "battery_state": "charging", "has_battery": True, "adapter_watts": 15}
    assert P.parse(STUDIO, " Family Code = 0x0000\n")["has_battery"] is False


@pytest.mark.parametrize("batt,adapter,ok", [
    (VEJAS_BATT, VEJAS_15W, False),   # 15 W charger: refused (the 2026-10-31 case)
    (VEJAS_BATT, GOOD_70W, True),     # 7% but fast-charging on 70 W: allowed
    (ON_BATT, GOOD_70W, False),       # on battery
    (STUDIO, "", True),               # desktop
    ("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t12%; AC attached; not charging present: true\n",
     GOOD_70W, False),                # low and not charging
])
def test_preflight(batt, adapter, ok):
    assert (P.preflight(P.parse(batt, adapter)) is None) == ok


def test_midrun():
    assert P.midrun(P.parse(ON_BATT, "")) and P.midrun(P.parse(VEJAS_BATT, GOOD_70W))  # battery / 7% < 15%
    assert P.midrun(P.parse(VEJAS_BATT.replace("7%", "60%"), GOOD_70W)) is None
    assert P.midrun(P.parse(STUDIO, "")) is None
    assert P.preflight(P.parse("", "")) == "no AC power"
    assert P.midrun(P.parse("", "")) == "no AC power"


def test_r0_train_power_stop_midrun(tmp_path, monkeypatch):
    import test_r0_flags as F
    import test_r0_round0 as RR
    F._write_rows(tmp_path, n_groups=8, pos_spans=True)
    R0 = RR.R0
    calls = {"n": 0}

    def midrun():
        calls["n"] += 1
        return "dropped to battery (40%)" if calls["n"] >= 1 else None
    monkeypatch.setattr(R0.power, "midrun", midrun)
    monkeypatch.setattr(R0.power, "preflight", lambda: None)
    monkeypatch.setattr(R0.power, "record", lambda: {"on_ac": False})
    with pytest.raises(SystemExit) as e:
        RR._main(monkeypatch, RR._round0_argv(tmp_path))
    assert "power" in str(e.value)
    r = tmp_path / "r"
    ev = [json.loads(l) for l in (r / "log.jsonl").read_text().splitlines() if '"power_stop"' in l]
    assert ev and Path(ev[0]["ckpt"]).joinpath("optimizer.safetensors").exists()  # resumable state written
    assert (r / "ABORTED").exists() and not (r / "JUDGED").exists()


def test_r0_train_power_preflight_refuses(tmp_path, monkeypatch):
    import test_r0_flags as F
    import test_r0_round0 as RR
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    monkeypatch.setattr(RR.R0.power, "preflight", lambda: "AC adapter 15 W < 60 W")
    with pytest.raises(SystemExit) as e:
        RR._main(monkeypatch, RR._round0_argv(tmp_path))
    assert "power preflight" in str(e.value)
