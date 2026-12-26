"""The memory plan of EXL3_AUTO_ACCEL=1 (apple_silicon_profile), with the host's figures given instead of read."""
import shutil
from types import SimpleNamespace

import pytest

from exl3_mlx import apple_silicon_profile as asp

DIR = "EXL3_QMM_DISK_CACHE_DIR"


@pytest.fixture
def mac(monkeypatch, tmp_path):
    def host(ram_gb, disk_free_gb=500):
        monkeypatch.setattr(asp, "detect_apple_silicon_host", lambda: asp.AppleSiliconHostProfile(
            "Apple M5 Max", "arm64", ram_gb, 12, 4, True, False, "SME2", 2))
        monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=int(disk_free_gb * 1e9)))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(DIR, raising=False)
    return host


def test_a_128_gb_mac_streams_the_non_core_layers_without_further_settings(mac, tmp_path):
    mac(128.0)
    env = asp.recommended_accel_env(total_moe_layers=20)  # as tools/loop_sft_train.py calls it
    assert env["EXL3_QMM_PREFETCH"] == "1" and env["EXL3_QMM_ALL_LAYERS"] == "0"
    assert env[DIR] == str(tmp_path / "Library/Caches/exl3_mlx/qmm")
    assert not (tmp_path / "Library").exists()  # studio_accel_check only asks; the first bank creates the directory


def test_the_cache_directory_given_wins(mac, monkeypatch, tmp_path):
    mac(128.0)
    for given in ("/elsewhere", ""):  # empty: these layers stay in host RAM, as before
        monkeypatch.setenv(DIR, given)
        assert asp.recommended_accel_env(total_moe_layers=20)[DIR] == given
    assert asp.recommended_accel_env(total_moe_layers=20, disk_cache_dir=tmp_path / "arg")[DIR] == str(tmp_path / "arg")


def test_no_streaming_where_it_is_not_needed_or_does_not_fit(mac, capsys, tmp_path):
    mac(192.0)
    assert DIR not in asp.recommended_accel_env(total_moe_layers=20)
    mac(128.0)
    assert DIR not in asp.recommended_accel_env(total_moe_layers=4)
    mac(0.0)  # not a Mac
    assert DIR not in asp.recommended_accel_env(total_moe_layers=20)
    assert capsys.readouterr().err == ""
    mac(128.0, disk_free_gb=67)  # 43 for the files, and 25 stay free: run_guard.sh stops a run below 20 GiB
    assert DIR not in asp.recommended_accel_env(total_moe_layers=20)
    mac(128.0, disk_free_gb=69)
    assert DIR in asp.recommended_accel_env(total_moe_layers=20)
    mac(128.0, disk_free_gb=10)
    assert DIR not in asp.recommended_accel_env(total_moe_layers=20)
    assert "expert streaming is off" in capsys.readouterr().err
    cache = tmp_path / "Library/Caches/exl3_mlx/qmm"  # already converted: no more room is needed
    cache.mkdir(parents=True)
    with (cache / "layer_36_h128_affine3_0.safetensors").open("wb") as f:
        f.truncate(43 * 10**9)
    assert asp.recommended_accel_env(total_moe_layers=20)[DIR] == str(cache)
