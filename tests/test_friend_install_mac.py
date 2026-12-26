"""tools/friend_eval/install_mac.sh on a stand-in Mac: uname, sysctl, sw_vers, df, curl, sushi and the download Python are
stubs first on PATH, HOME is a temporary directory. Nothing is downloaded or served."""
import os
import re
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
