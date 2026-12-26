"""tools/friend_eval/install_mac.sh on a stand-in Mac: uname, sysctl, sw_vers, df, curl, sushi and the download Python are
stubs first on PATH, HOME is a temporary directory. Nothing is downloaded or served."""
import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

FRIEND = Path(__file__).resolve().parent.parent / "tools" / "friend_eval"
INSTALL = FRIEND / "install_mac.sh"
BASH = os.environ.get("TEST_BASH", "bash")  # macOS ships 3.2


class Mac:
    def __init__(self, tmp):
        self.home, self.bin, self.log = tmp / "home", tmp / "bin", tmp / "calls"
        kit = self.home / ".dsv41-loop" / "dsv41-loop-friend-eval-kit"
        (kit / "adapters" / "r5a-000300").mkdir(parents=True)
        (kit / "adapters" / "r5a-000300" / "loop.json").write_text("{}")
        self.bin.mkdir()
        self.log.write_text("")
        self.stub("uname", 'case "$1" in -m) echo arm64 ;; *) echo Darwin ;; esac')
        self.stub("sysctl", "echo 137438953472")
        self.stub("sw_vers", "echo 26.3")
        self.stub("curl", "exit 22")
        self.stub("df", 'echo head; echo "disk 1 1 $(( ${FREE_GIB:-1000} * 1048576 )) 1% /"')
        # stand-ins for the two ways to download: both write the files named in $GETS into the target
        get = 'mkdir -p "$t"; for f in ${GETS:-}; do echo x > "$t/$f"; done'
        self.stub("sushi", f'[ "$2" = pull ] || exit 0; echo "sushi pull $3" >> {self.log}; '
                           f't="$HOME/.sushi/models/$3"; {get}')
        venv = self.home / ".dsv41-loop" / ".venv" / "bin"
        venv.mkdir(parents=True)
        self.stub("python", f'cat > /dev/null; echo "hf $2 $3" >> {self.log}; t="$3"; {get}', venv)

    def stub(self, name, body, where=None):
        p = (where or self.bin) / name
        p.write_text(f"#!/bin/bash\n{body}\n")
        p.chmod(0o755)

    def env(self, **more):
        return {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.home), "NO_SERVE": "1",
                "SUSHI_BIN": str(self.bin / "sushi"), **{k: str(v) for k, v in more.items()}}

    def install(self, **env):
        p = subprocess.run([BASH, str(INSTALL)], env=self.env(**env), capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout + p.stderr

    def calls(self):
        out = self.log.read_text().splitlines()
        self.log.write_text("")
        return out


@pytest.fixture
def mac(tmp_path):
    return Mac(tmp_path)


def test_the_external_disk_command_reaches_the_installer(mac):
    rc, out = mac.install(FREE_GIB=10)
    assert rc == 1 and "GiB free" in out
    printed = [l.strip() for l in out.splitlines() if "| " in l and "curl" in l]
    readme = [l.strip() for l in (FRIEND / "README.md").read_text().splitlines()
              if "STQ_PACK_DIR=/Volumes" in l and "curl" in l]
    assert len(printed) == len(readme) == 1
    mac.stub("curl", "echo 'echo \"installer sees: $STQ_PACK_DIR\"'")
    for cmd in printed + readme:
        p = subprocess.run([BASH, "-c", re.sub("<YourDrive>", "Disk", cmd)], env=mac.env(), capture_output=True, text=True)
        assert p.stdout == "installer sees: /Volumes/Disk/dsv41-stq\n", cmd


REPO = "beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-"
INDEX = '{"weight_map": {"a": "model-layer-00.safetensors", "b": "model-layer-01.safetensors", "c": "model-layer-00.safetensors"}}'


def _partial(d):
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text(INDEX)
    (d / "model-layer-00.safetensors").write_text("x")


def test_an_interrupted_download_goes_on_at_the_next_run(mac, tmp_path):
    ssd = tmp_path / "ssd"
    _partial(ssd)
    default = mac.home / ".sushi" / "models" / f"{REPO}1.75bpw"
    _partial(default)
    for env, call in (({"STQ_PACK_DIR": ssd}, f"hf {REPO}1.75bpw {ssd}"), ({}, f"sushi pull {REPO}1.75bpw")):
        rc, out = mac.install(**env)  # interrupted again
        assert rc == 0 and mac.calls() == [call], out
        rc, out = mac.install(GETS="model-layer-01.safetensors", **env)
        assert rc == 0 and mac.calls() == [call], out
        rc, out = mac.install(FREE_GIB=0, **env)  # all there: no download, no disk check
        assert rc == 0 and mac.calls() == [] and "0 GB re-downloaded" in out, out


def test_unfinished_hugging_face_files_and_packs_without_an_index(mac, tmp_path):
    ssd = tmp_path / "ssd"
    ssd.mkdir()
    (ssd / "config.json").write_text("{}")
    assert mac.install(STQ_PACK_DIR=ssd)[0] == 0 and len(mac.calls()) == 1  # config.json alone is not a pack
    (ssd / "model-layer-00.safetensors").write_text("x")
    left = ssd / ".cache" / "huggingface" / "download" / "engram" / "x.incomplete"
    left.parent.mkdir(parents=True)
    left.write_text("")
    assert mac.install(STQ_PACK_DIR=ssd)[0] == 0 and len(mac.calls()) == 1
    assert not left.exists()  # the download went through, so nothing of it is unfinished
    assert mac.install(STQ_PACK_DIR=ssd)[0] == 0 and mac.calls() == []


def test_leftovers_of_another_download_do_not_outlive_a_sushi_pull(mac):
    """run_friend_eval gets the pack with huggingface_hub; if that was interrupted, sushi pull completes the same directory."""
    default = mac.home / ".sushi" / "models" / f"{REPO}1.75bpw"
    _partial(default)
    left = default / ".cache" / "huggingface" / "download" / "x.incomplete"
    left.parent.mkdir(parents=True)
    left.write_text("")
    rc, out = mac.install(GETS="model-layer-01.safetensors")
    assert rc == 0 and mac.calls() == [f"sushi pull {REPO}1.75bpw"], out
    rc, out = mac.install(FREE_GIB=0)
    assert rc == 0 and mac.calls() == [], out


def test_a_resumed_download_keeps_its_tier_and_needs_only_the_rest_of_the_space(mac, tmp_path):
    ssd = tmp_path / "ssd"
    get = {"STQ_PACK_DIR": ssd, "GETS": "config.json"}
    assert mac.install(QUANT="2.7bpw", FREE_GIB=440, **get)[0] == 1 and mac.calls() == []
    assert mac.install(QUANT="2.7bpw", **get)[0] == 0 and mac.calls() == [f"hf {REPO}2.7bpw {ssd}"]
    mac.stub("du", f'echo "$(( 300 * 1048576 )) {ssd}"')
    rc, out = mac.install(FREE_GIB=149, **get)
    assert rc == 1 and "still needs ~150 GiB" in out, out
    rc, out = mac.install(FREE_GIB=151, **get)
    assert rc == 0 and mac.calls() == [f"hf {REPO}2.7bpw {ssd}"], out
    rc, out = mac.install(QUANT="1.75bpw", **get)
    assert rc == 1 and mac.calls() == [] and "unfinished download of" in out, out


def test_the_printed_evaluation_command_uses_the_installed_weights(mac, tmp_path):
    ssd = tmp_path / "My SSD" / "stq"
    rc, out = mac.install(STQ_PACK_DIR=ssd, GETS="config.json model-layer-00.safetensors")
    assert rc == 0, out
    (cmd,) = [l for l in out.splitlines() if "./run_friend_eval 2" in l]
    mac.stub("run_friend_eval", 'echo "eval sees: $STQ_PACK_DIR"', mac.home / ".dsv41-loop" / "dsv41-loop-friend-eval-kit")
    p = subprocess.run([BASH, "-c", cmd], env=mac.env(), capture_output=True, text=True)
    assert p.stdout == f"eval sees: {ssd}\n", p.stderr


def test_a_relative_weights_path_means_the_same_from_every_directory(mac, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc, out = mac.install(STQ_PACK_DIR="ssd/stq", GETS="config.json model-layer-00.safetensors")
    assert rc == 0, out
    (cmd,) = [l for l in out.splitlines() if "./run_friend_eval 2" in l]
    assert f"STQ_PACK_DIR={tmp_path}/ssd/stq " in cmd  # it changes into the kit first
    assert f"PACK=\"${{STQ_PACK_DIR:-{tmp_path}/ssd/stq}}\"" in (mac.home / ".local/bin/dsv41-loop-serve").read_text()


def test_an_interrupted_kit_download_is_not_taken_for_an_installed_kit(mac, tmp_path):
    kit = mac.home / ".dsv41-loop" / "dsv41-loop-friend-eval-kit"
    src = tmp_path / "src" / kit.name
    shutil.move(kit, src)
    (src / "bench_data").mkdir()
    (src / "bench_data" / "problems.jsonl").write_bytes(random.Random(0).randbytes(300_000))
    (src / "run_friend_eval").write_text("kit")
    tar = tmp_path / "kit.tar.gz"  # loop.json comes before the rest, as it may in the released kit
    names = [f"{kit.name}/{n}" for n in ("adapters", "bench_data", "run_friend_eval")]
    subprocess.run(["tar", "czf", tar, "-C", src.parent, *names], check=True)
    env = {"SUSHI_BIN": mac.bin / "sushi", "GETS": "config.json"}
    for body in (f"head -c 100000 {tar}; exit 18", f"head -c 100000 {tar}"):  # a broken transfer; a short one
        mac.stub("curl", f'case "$*" in *.tar.gz*) {body} ;; *) exit 22 ;; esac')
        rc, out = mac.install(**env)
        assert rc != 0 and not (kit / "adapters" / "r5a-000300" / "loop.json").exists(), out
    (kit / "results").mkdir(parents=True)  # what is there already stays
    (kit / "results" / "mine").write_text("x")
    mac.stub("curl", f'case "$*" in *.tar.gz*) cat {tar} ;; *) exit 22 ;; esac')
    rc, out = mac.install(**env)
    assert rc == 0, out
    for f in ("adapters/r5a-000300/loop.json", "bench_data/problems.jsonl", "run_friend_eval"):
        assert (kit / f).read_bytes() == (src / f).read_bytes()
    assert (kit / "results" / "mine").exists() and not (kit.parent / ".kit-download").exists()
    mac.stub("curl", f"echo curl >> {mac.log}; exit 22")
    mac.calls()
    assert mac.install(**env)[0] == 0 and "Downloading Looped" not in mac.install(**env)[1]


def test_both_scripts_tell_a_whole_pack_in_the_same_way():
    def text(f):
        s = (FRIEND / f).read_text()
        return s[s.index("# True if $1 holds"):s.index("find_existing_pack() {")]
    assert text("install_mac.sh") == text("run_friend_eval")
