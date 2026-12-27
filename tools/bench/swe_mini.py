#!/usr/bin/env python3
"""SWE-bench Verified-mini (50 instances, django + sphinx) on arm64 against a local sushi (OpenAI chat API).

mini-swe-agent drives the model inside each instance's container and the official swebench harness grades the patch.
Every arm gets the same fixed scaffold: the bash-block protocol (no tool calls), the stock `swebench_backticks.yaml`
prompts and observation/format-error templates, step limit 100, and no cost or wall-clock limit, since a slower looped
decode must not lose steps. The sampling is the run card's: reasoning_effort high, max_tokens 32768 per turn,
temperature 1.0, top_p 1.0, a fixed seed, one request at a time.

reasoning_content is stripped. It is kept in the trajectory (extra.response) but never sent back to the server, either
as content or as a field. mini-swe-agent's design does not need it: the text protocol parses only `content`. Its v2
LitellmModel echoes the whole message object back only because it stores that object. DeepSeek's own API drops
prior-turn reasoning once a user turn follows, and here every step ends with a user observation. Sending only
role+content also makes each request a near-strict extension of the last one, which keeps sushi's prefix cache hitting.

Images are built natively for arm64 by swebench 4.1.0's builder with an explicit arch="arm64" TestSpec. swebench 5.x
can only build amd64 from its task repos, and 4.x defaults to x86_64 and would pull x86_64 images. A non-namespaced
spec never pulls.

Run everything with the swebench venv (pinned: swebench==4.1.0, mini-swe-agent==2.4.6), under nice:

  PY=~/kforge-mlxtrainer/swebench-venv/bin/python
  nice -n 15 $PY tools/bench/swe_mini.py build    --work ~/kforge-mlxtrainer/runs/swe-mini-harness
  nice -n 15 $PY tools/bench/swe_mini.py validate --work ~/kforge-mlxtrainer/runs/swe-mini-harness
  nice -n 15 $PY tools/bench/swe_mini.py run --server http://127.0.0.1:11434 --arm base \
      --out ~/kforge-mlxtrainer/runs/bench/swe-mini-base          # resumable; grades and writes summary.json
  nice -n 15 $PY tools/bench/swe_mini.py grade --out ~/kforge-mlxtrainer/runs/bench/swe-mini-base   # re-grade only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
KFORGE = Path.home() / "kforge-mlxtrainer"
VENV_PY = KFORGE / "swebench-venv" / "bin" / "python"
LOCAL_DATASET = KFORGE / "loopsrc/agentic/decontam-swebench-verified-mini/data/test-00000-of-00001.parquet"
HF_DATASET = "MariusHobbhahn/swe-bench-verified-mini"
DATASET_SHA256 = "f9ba19dea78884f1081355d2d8afb671899981f24180aa0c4c1aa14d2c23e855"  # HF revision b316c349
VALID_IDS = REPO / "bench" / "swe_mini_valid.txt"
VALIDATION_JSON = REPO / "bench" / "swe_mini_validation.json"
DEFAULT_WORK = KFORGE / "runs" / "swe-mini-harness"

PINS = {"swebench": "4.1.0", "mini-swe-agent": "2.4.6"}
TEMPLATE_FILE = "config/benchmarks/swebench_backticks.yaml"  # inside the minisweagent package
TEMPLATE_SHA256 = "fdc45d1310b045814a0bca7fa4c9e0ed42d86142b5b5f6139d204fd4a0546677"
ACTION_REGEX = r"```mswea_bash_command\s*\n(.*?)\n```"  # == LitellmTextbasedModelConfig.action_regex (2.4.6)
ARCH = "arm64"
STEP_LIMIT = 100
CONTAINER_TIMEOUT = "24h"  # mini-swe-agent's default sleep of 2h would kill a slow-decode instance mid-run
# Stands in for the empty patch in validation: swebench skips an empty prediction outright, so the tests are run
# with this file-only patch, which touches no code.
NOOP_PATCH = ("diff --git a/.swe_mini_noop b/.swe_mini_noop\nnew file mode 100644\n--- /dev/null\n"
              "+++ b/.swe_mini_noop\n@@ -0,0 +1 @@\n+noop\n")
# This machine also trains (one job peaks at ~90 of 128 GB), so Docker work stays small: at most 2 concurrent builds
# or eval containers, and every job waits while system-wide free memory is under the floor.
MAX_WORKERS = 2
MEM_FREE_FLOOR_PCT = 15
DISK_BUDGET_GB = 45.0     # new Docker usage (images + containers + volumes + build cache) over the recorded baseline
HOME_FREE_FLOOR_GB = 25.0  # stop building before the home volume (checkpoints land there too) drops below this


# ---- environment -----------------------------------------------------------------------------------------------------
def _quiet_env():
    # mini-swe-agent: no banner, and no reading the user's global ~/.config .env (API keys etc.).
    os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
    os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(DEFAULT_WORK / "mswea-config"))
    os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")


def _renice(level=15):
    try:
        cur = os.nice(0)
        if cur < level:
            os.nice(level - cur)
    except OSError:
        pass


def mem_free_pct():
    """macOS `memory_pressure` system-wide free percentage (None where unavailable)."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001 - not macOS, or the tool failed: do not block on it
        return None
    m = re.search(r"System-wide memory free percentage:\s*(\d+)%", out)
    return int(m.group(1)) if m else None


_mem_lock = threading.Lock()


def wait_for_memory(label=""):
    """Hold the next Docker job while system-wide free memory is below MEM_FREE_FLOOR_PCT."""
    with _mem_lock:  # one poller; the other workers queue behind it
        paused = None
        while (p := mem_free_pct()) is not None and p < MEM_FREE_FLOOR_PCT:
            if paused is None:
                paused = time.perf_counter()
                print(f"[mem] free {p}% < {MEM_FREE_FLOOR_PCT}%: pausing before {label}", flush=True)
            time.sleep(60)
        if paused is not None:
            print(f"[mem] resumed after {time.perf_counter() - paused:.0f}s ({label})", flush=True)


def check_pins():
    from importlib.metadata import version
    got = {k: version(k) for k in PINS}
    if got != PINS:
        raise SystemExit(f"version pins differ: want {PINS}, have {got} (use {VENV_PY})")
    tpl = template_path()
    sha = hashlib.sha256(tpl.read_bytes()).hexdigest()
    if sha != TEMPLATE_SHA256:
        raise SystemExit(f"{tpl} sha256 {sha} != pinned {TEMPLATE_SHA256}")
    return got


def template_path() -> Path:
    import importlib.util
    spec = importlib.util.find_spec("minisweagent")
    return Path(spec.origin).parent / TEMPLATE_FILE


def git_head():
    try:
        return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--oneline"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


# ---- dataset ---------------------------------------------------------------------------------------------------------
def load_instances(path=None) -> list[dict]:
    """The 50 rows (local parquet copy of the HF dataset if present, else the HF dataset)."""
    path = Path(path) if path else (LOCAL_DATASET if LOCAL_DATASET.exists() else None)
    if path is None:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(HF_DATASET, "data/test-00000-of-00001.parquet", repo_type="dataset"))
    if path.suffix == ".jsonl":
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    return sorted(rows, key=lambda r: r["instance_id"])


def dataset_sha(path=None):
    p = Path(path) if path else LOCAL_DATASET
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def read_ids(path) -> list[str]:
    return [x for x in Path(path).read_text().split() if x and not x.startswith("#")]


def arm64_spec(inst):
    from swebench.harness.test_spec.test_spec import make_test_spec
    return make_test_spec(inst, namespace=None, arch=ARCH)


def image_name(instance_id: str) -> str:
    return f"sweb.eval.{ARCH}.{instance_id.lower()}:latest"


# ---- disk guard ------------------------------------------------------------------------------------------------------
_UNITS = {"B": 1, "kB": 1e3, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}


def _bytes(s: str) -> float:
    m = re.match(r"([\d.]+)\s*([kKMGT]?B)", s.strip())
    return float(m.group(1)) * _UNITS[m.group(2)] if m else 0.0


def docker_df() -> dict:
    out = subprocess.run(["docker", "system", "df", "--format", "{{json .}}"], capture_output=True, text=True,
                         timeout=300, check=True).stdout
    rows = [json.loads(x) for x in out.splitlines() if x.strip()]
    d = {r["Type"]: _bytes(r["Size"]) / 1e9 for r in rows}
    d["total_gb"] = sum(v for k, v in d.items())
    return d


def home_free_gb() -> float:
    st = os.statvfs(str(Path.home()))
    return st.f_bavail * st.f_frsize / 1e9


def disk_state(work: Path) -> dict:
    base_f = work / "disk_baseline.json"
    now = docker_df()
    if not base_f.exists():
        base_f.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **now}, indent=1) + "\n")
    base = json.loads(base_f.read_text())
    return {"docker_total_gb": round(now["total_gb"], 2), "baseline_gb": round(base["total_gb"], 2),
            "new_gb": round(now["total_gb"] - base["total_gb"], 2), "home_free_gb": round(home_free_gb(), 1)}


def over_budget(st: dict) -> str | None:
    if st["new_gb"] > DISK_BUDGET_GB:
        return f"new Docker usage {st['new_gb']} GB > budget {DISK_BUDGET_GB} GB"
    if st["home_free_gb"] < HOME_FREE_FLOOR_GB:
        return f"home volume free {st['home_free_gb']} GB < floor {HOME_FREE_FLOOR_GB} GB"
    return None


# ---- build -----------------------------------------------------------------------------------------------------------
def _log_tail(path: Path, n=15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except Exception:  # noqa: BLE001
        return ""


def cmd_build(a):
    """Base + env + instance images, arm64, native; per-instance status in <work>/build_status.json."""
    import docker
    from swebench.harness.constants import INSTANCE_IMAGE_BUILD_DIR
    from swebench.harness.docker_build import build_env_images, build_instance_image

    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # swebench writes logs/build_images/... relative to the cwd
    insts = load_instances(a.dataset)
    if a.ids:
        want = set(read_ids(a.ids))
        insts = [x for x in insts if x["instance_id"] in want]
    specs = [arm64_spec(x) for x in insts]
    st_f = work / "build_status.json"
    status = json.loads(st_f.read_text()) if st_f.exists() else {}
    lock = threading.Lock()

    def save():
        with lock:
            st_f.write_text(json.dumps(dict(sorted(status.items())), indent=1) + "\n")

    st = disk_state(work)
    print("disk:", st, flush=True)
    if (why := over_budget(st)):
        raise SystemExit(f"refusing to build: {why}")
    client = docker.from_env(timeout=3600)
    t0 = time.perf_counter()
    try:
        wait_for_memory("base/env build")
        _, env_failed = build_env_images(client, specs, False, min(a.workers, MAX_WORKERS))
        env_failed = {p[0] for p in env_failed}
    except Exception as e:  # noqa: BLE001 - a base-image failure stops everything; say so per instance
        print(f"base/env build failed: {e}", flush=True)
        env_failed = {s.env_image_key for s in specs}
    print(f"base+env images: {time.perf_counter() - t0:.0f}s, failed: {sorted(env_failed) or 'none'}", flush=True)
    todo = []
    for s in specs:
        try:
            client.images.get(s.env_image_key)
        except docker.errors.ImageNotFound:
            log = work / "logs/build_images/env" / s.env_image_key.replace(":", "__") / "build_image.log"
            status[s.instance_id] = {"status": "env_failed", "image": s.instance_image_key, "env": s.env_image_key,
                                     "error": _log_tail(log)}
            continue
        todo.append(s)
    save()
    stop = threading.Event()
    done_n = [0]

    def one(s):
        wait_for_memory(f"build {s.instance_id}")
        if stop.is_set():
            return
        t = time.perf_counter()
        rec = {"image": s.instance_image_key, "env": s.env_image_key}
        try:
            build_instance_image(s, client, None, False)
            rec.update(status="ok", seconds=round(time.perf_counter() - t, 1))
        except Exception as e:  # noqa: BLE001 - recorded per instance
            log = work / INSTANCE_IMAGE_BUILD_DIR / s.instance_image_key.replace(":", "__") / "build_image.log"
            rec.update(status="failed", seconds=round(time.perf_counter() - t, 1), error=str(e)[:500],
                       log_tail=_log_tail(log))
        prev = status.get(s.instance_id, {})
        if prev.get("status") == "ok" and rec["status"] == "ok" and "seconds" in prev:
            rec["seconds"] = prev["seconds"]  # an already-built image: keep the original build time
        with lock:
            status[s.instance_id] = rec
            done_n[0] += 1
        save()
        print(json.dumps({"instance_id": s.instance_id, **{k: rec.get(k) for k in ("status", "seconds")}}),
              f"[{done_n[0]}/{len(todo)}]", flush=True)
        if done_n[0] % 4 == 0:
            ds = disk_state(work)
            print("disk:", ds, flush=True)
            if (why := over_budget(ds)):
                print(f"STOPPING: {why}", flush=True)
                stop.set()

    with ThreadPoolExecutor(max_workers=min(a.workers, MAX_WORKERS)) as ex:
        list(ex.map(one, todo))
    st = disk_state(work)
    c = Counter(v["status"] for v in status.values())
    print(json.dumps({"build": dict(c), "disk": st, "wall_s": round(time.perf_counter() - t0)}), flush=True)
    if stop.is_set():
        raise SystemExit("stopped on the disk guard")


# ---- grading (official harness, arm64 specs) -------------------------------------------------------------------------
def _image_id(client, key):
    try:
        return client.images.get(key).id
    except Exception:  # noqa: BLE001 - no such image, or no docker: a report that is there stays usable
        return None


def _set_stale_report_aside(log_dir: Path, patch: str, image: str | None) -> bool:
    """swebench returns an existing report.json whatever patch it is asked about. True when the one in log_dir answers
    for this patch on this image; one that does not is moved aside with its logs, so that the patch is really run.
    Reports from before 2026-12-26 do not name their image: for those only the patch is compared."""
    if not (log_dir / "report.json").exists():
        return False
    ran, on = log_dir / "patch.diff", log_dir / "image_id.txt"  # swebench writes the first, eval_patch the second
    same_patch = ran.exists() and ran.read_bytes() == patch.encode(errors="surrogatepass")
    if same_patch and (image is None or not on.exists() or on.read_text() == image):
        return True
    aside = log_dir.with_name(f"{log_dir.name}.stale-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{time.time_ns() % 1000000}")
    log_dir.rename(aside)
    print(f"{log_dir.name}: the report there is of another {'image' if same_patch else 'patch'}; grading again "
          f"(old logs: {aside})", flush=True)
    return False


def eval_patch(spec, patch, model_name, run_id, client, timeout=1800):
    """swebench run_instance on one prediction; returns the report fields we use. Never removes images.

    Must be called with the cwd at the directory that holds logs/ (swebench's paths are relative)."""
    from swebench.harness.constants import RUN_EVALUATION_LOG_DIR
    from swebench.harness.run_evaluation import run_instance
    iid = spec.instance_id
    log_dir = Path(RUN_EVALUATION_LOG_DIR / run_id / model_name.replace("/", "__") / iid)
    image = _image_id(client, spec.instance_image_key)
    cached = _set_stale_report_aside(log_dir, patch, image)
    t = time.perf_counter()
    run_instance(spec, {"instance_id": iid, "model_name_or_path": model_name, "model_patch": patch}, False, False,
                 client, run_id, timeout)
    wall = time.perf_counter() - t
    out = {"completed": False, "resolved": False, "wall_s": None if cached else round(wall, 1), "test_s": None,
           "log_dir": str(Path(log_dir).resolve())}
    inst_log = Path(log_dir) / "run_instance.log"
    txt = inst_log.read_text(errors="replace") if inst_log.exists() else ""
    if (m := re.search(r"Test runtime: ([\d_.]+) seconds", txt)):
        out["test_s"] = round(float(m.group(1).replace("_", "")), 1)
    rep_f = Path(log_dir) / "report.json"
    if rep_f.exists():
        if not cached and image:
            (log_dir / "image_id.txt").write_text(image)
        rep = json.loads(rep_f.read_text())[iid]
        ts = rep.get("tests_status") or {}
        out.update(completed=True, resolved=bool(rep.get("resolved")), applied=rep.get("patch_successfully_applied"),
                   f2p_pass=ts.get("FAIL_TO_PASS", {}).get("success", []),
                   f2p_fail=ts.get("FAIL_TO_PASS", {}).get("failure", []),
                   p2p_fail=ts.get("PASS_TO_PASS", {}).get("failure", []))
    else:
        reason = "error"
        if "Patch Apply Failed" in txt or ">>>>> Patch Apply Failed" in txt:
            reason = "patch_apply_failed"
        elif "Test timed out" in txt:
            reason = "test_timeout"
        out["error"] = reason
        out["log_tail"] = _log_tail(inst_log, 8)
    return out


def cmd_validate(a):
    """The gold patch must pass FAIL_TO_PASS + PASS_TO_PASS; the empty (no-op) patch must fail every FAIL_TO_PASS."""
    import docker
    work = Path(a.work).resolve()
    os.chdir(work)
    insts = {x["instance_id"]: x for x in load_instances(a.dataset)}
    if a.ids:
        want = set(read_ids(a.ids))
        insts = {k: v for k, v in insts.items() if k in want}
    build = json.loads((work / "build_status.json").read_text())
    client = docker.from_env(timeout=3600)
    runs_f = work / "validation_runs.jsonl"
    runs = {}
    if runs_f.exists():
        for x in runs_f.read_text().splitlines():
            if not x.strip():
                continue
            r = json.loads(x)
            runs[(r["instance_id"], r["kind"])] = r
    lock = threading.Lock()
    jobs = []
    for iid, inst in sorted(insts.items()):
        if build.get(iid, {}).get("status") != "ok":
            continue
        for kind, patch in (("gold", inst["patch"]), ("empty", NOOP_PATCH)):
            if (iid, kind) not in runs:
                jobs.append((iid, kind, patch))
    print(f"{len(jobs)} validation runs to do ({len(runs)} recorded)", flush=True)
    t0 = time.perf_counter()

    def one(job):
        iid, kind, patch = job
        wait_for_memory(f"{kind} eval {iid}")
        r = eval_patch(arm64_spec(insts[iid]), patch, kind, f"swe_mini_{kind}", client, a.timeout)
        rec = {"instance_id": iid, "kind": kind, **r}
        with lock:
            runs[(iid, kind)] = rec
            with runs_f.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("instance_id", "kind", "completed", "resolved", "wall_s", "test_s",
                                                    "error")}), flush=True)

    with ThreadPoolExecutor(max_workers=min(a.workers, MAX_WORKERS)) as ex:
        list(ex.map(one, jobs))
    wall = time.perf_counter() - t0
    per, excluded, valid = {}, {}, []
    for iid in sorted(insts):
        b = build.get(iid, {"status": "not_built"})
        g, e = runs.get((iid, "gold")), runs.get((iid, "empty"))
        row = {"build": b.get("status"), "build_s": b.get("seconds")}
        reason = None
        if b.get("status") != "ok":
            reason = f"image build {b.get('status')}: {(b.get('error') or '')[:200]}"
        elif not g or not g.get("completed"):
            reason = f"gold eval error: {(g or {}).get('error', 'not run')}"
        elif not g["resolved"]:
            reason = (f"gold patch not resolved: FAIL_TO_PASS failing {g.get('f2p_fail', [])[:5]}, "
                      f"PASS_TO_PASS failing {g.get('p2p_fail', [])[:5]}")
        elif not e or not e.get("completed"):
            reason = f"empty-patch eval error: {(e or {}).get('error', 'not run')}"
        elif e.get("f2p_pass"):
            reason = f"FAIL_TO_PASS passes without the fix: {e['f2p_pass'][:5]}"
        if g:
            row.update(gold_resolved=g.get("resolved"), gold_wall_s=g.get("wall_s"), gold_test_s=g.get("test_s"))
        if e:
            row.update(empty_f2p_pass=len(e.get("f2p_pass") or []), empty_wall_s=e.get("wall_s"))
        row["valid"] = reason is None
        if reason:
            row["reason"] = reason
            excluded[iid] = reason
        else:
            valid.append(iid)
        per[iid] = row
    gold_w = sorted(r["gold_wall_s"] for r in per.values() if r.get("gold_wall_s") is not None)
    gold_t = sorted(r["gold_test_s"] for r in per.values() if r.get("gold_test_s") is not None)
    med = lambda v: v[len(v) // 2] if v else None  # noqa: E731
    summary = {"arch": ARCH, "pins": PINS, "dataset": {"hf": HF_DATASET, "sha256": DATASET_SHA256},
               "n": len(insts), "n_valid": len(valid), "excluded": excluded,
               "gold_wall_s": {"median": med(gold_w), "max": gold_w[-1] if gold_w else None,
                               "mean": round(sum(gold_w) / len(gold_w), 1) if gold_w else None},
               "gold_test_s": {"median": med(gold_t), "max": gold_t[-1] if gold_t else None},
               "workers": min(a.workers, MAX_WORKERS), "disk": disk_state(work), "per_instance": per}
    if not a.ids:  # only the full validation writes the committed artifacts
        VALID_IDS.write_text("".join(i + "\n" for i in valid))
        VALIDATION_JSON.write_text(json.dumps(summary, indent=1) + "\n")
    (work / "validation_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("n", "n_valid", "excluded", "gold_wall_s", "gold_test_s", "disk")},
                     indent=1), f"wall {wall:.0f}s", flush=True)


# ---- model: mini-swe-agent Model over the local OpenAI chat server, text protocol -----------------------------------
class ServerDown(RuntimeError):
    """The model server failed (connection, 5xx, timeout, unexpected 4xx): stop the run, record nothing."""


class ContextOverflow(RuntimeError):
    """The server refused the prompt as longer than its context: the instance ends there (recorded)."""


# not "the upstream took too long to respond": that is a request to repeat
TOO_LONG_RE = re.compile(r"context length|maximum context|context_length|exceeds the \d+-token context|"
                         r"(?<!took )(?<!takes )(?<!taking )(?<!waited )(?<!running )too long", re.I)


def api_messages(messages: list[dict]) -> list[dict]:
    """What goes back to the server: role + content only. reasoning_content, extra, tool fields never do."""
    return [{"role": m["role"], "content": m.get("content") or ""} for m in messages if m.get("role") != "exit"]


def model_id(server, timeout=30):
    with urllib.request.urlopen(server.rstrip("/") + "/v1/models", timeout=timeout) as r:
        return json.loads(r.read())["data"][0]["id"]


class SushiTextModel:
    """mini-swe-agent Model protocol (query / format_message / format_observation_messages / get_template_vars /
    serialize) for the bash-block protocol, speaking the OpenAI chat API directly (no litellm in between, so the
    request is exactly the payload below). Format errors and observations use mini-swe-agent's own actions_text."""

    def __init__(self, *, server, model, sampling, observation_template, format_error_template, retries=3,
                 request_timeout=7200.0):
        self.server = server.rstrip("/")
        self.sampling = dict(sampling)
        self.retries = retries
        self.request_timeout = request_timeout
        self.config = SimpleNamespace(model_name=model, observation_template=observation_template,
                                      format_error_template=format_error_template, action_regex=ACTION_REGEX,
                                      **self.sampling)
        self.calls: list[dict] = []

    def payload(self, messages):
        p = {"model": self.config.model_name, "messages": api_messages(messages), "stream": False}
        for k in ("max_tokens", "temperature", "top_p", "seed"):
            if self.sampling.get(k) is not None:
                p[k] = self.sampling[k]
        if self.sampling.get("reasoning_effort"):
            p["reasoning_effort"] = self.sampling["reasoning_effort"]
        return p

    def _post(self, payload):
        data = json.dumps(payload).encode()
        last = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(min(120, 15 * 2 ** (attempt - 1)))
            req = urllib.request.Request(self.server + "/v1/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.request_timeout) as r:
                    resp = json.loads(r.read())
                if isinstance(resp, dict) and resp.get("choices"):
                    return resp
                last = f"HTTP 200 without an answer: {json.dumps(resp)[:2000]}"  # some gateways send errors this way
                if isinstance(resp, dict) and resp.get("error") and TOO_LONG_RE.search(last):
                    raise ContextOverflow(last)
            except ContextOverflow:
                raise
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:2000]
                if e.code == 400 and TOO_LONG_RE.search(body):
                    raise ContextOverflow(body) from e
                last = f"HTTP {e.code}: {body}"
                if e.code < 500 and e.code not in (408, 429):
                    break  # a request the server will never accept: retrying cannot help
            except Exception as e:  # noqa: BLE001 - connection refused/reset, timeout, bad JSON
                last = repr(e)
        raise ServerDown(last)

    def query(self, messages, **kwargs):
        from minisweagent.exceptions import FormatError
        from minisweagent.models.utils.actions_text import parse_regex_actions
        payload = self.payload(messages)
        t = time.perf_counter()
        resp = self._post(payload)
        wall = time.perf_counter() - t
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        usage = resp.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        stat = {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": details.get("reasoning_tokens"), "finish_reason": choice.get("finish_reason"),
                "content_chars": len(content), "reasoning_chars": len(msg.get("reasoning_content") or ""),
                "n_messages": len(payload["messages"]), "wall_s": round(wall, 2), "format_error": False}
        self.calls.append(stat)
        extra = {"response": resp, "cost": 0.0, "timestamp": time.time(), "stats": stat}
        try:
            actions = parse_regex_actions(content, action_regex=ACTION_REGEX,
                                          format_error_template=self.config.format_error_template,
                                          template_kwargs={"finish_reason": choice.get("finish_reason")})
        except FormatError as e:
            stat["format_error"] = True
            e.messages[0]["extra"].update(extra)
            raise
        return {"role": "assistant", "content": content, "extra": {"actions": actions, **extra}}

    def format_message(self, **kwargs):
        return dict(kwargs)

    def format_observation_messages(self, message, outputs, template_vars=None):
        from minisweagent.models.utils.actions_text import format_observation_messages
        return format_observation_messages(outputs, observation_template=self.config.observation_template,
                                           template_vars=template_vars)

    def get_template_vars(self, **kwargs):
        return {**vars(self.config), **kwargs}

    def serialize(self):
        return {"info": {"config": {"model": {**vars(self.config), "server": self.server},
                                    "model_type": f"{__name__}.SushiTextModel"}}}


# ---- scaffold --------------------------------------------------------------------------------------------------------
def scaffold(step_limit=STEP_LIMIT):
    """The fixed per-arm config: stock swebench_backticks.yaml + the overrides named here. Hashed into config.json."""
    import yaml
    cfg = yaml.safe_load(template_path().read_text())
    env = dict(cfg["environment"])
    env.pop("environment_class", None)
    env.update(cwd="/testbed", container_timeout=CONTAINER_TIMEOUT)
    agent = {"system_template": cfg["agent"]["system_template"], "instance_template": cfg["agent"]["instance_template"],
             "step_limit": step_limit, "cost_limit": 0.0, "wall_time_limit_seconds": 0,
             "max_consecutive_format_errors": 3}
    model = {"observation_template": cfg["model"]["observation_template"],
             "format_error_template": cfg["model"]["format_error_template"], "action_regex": ACTION_REGEX}
    return {"template": TEMPLATE_FILE, "template_sha256": TEMPLATE_SHA256, "agent": agent, "environment": env,
            "model": model, "reasoning_replay": "stripped (role+content only)", "arch": ARCH}


def scaffold_hash(sc, sampling):
    return hashlib.sha256(json.dumps({"scaffold": sc, "sampling": sampling}, sort_keys=True).encode()).hexdigest()[:16]


def run_one(inst, sc, server, model, sampling, out: Path, a) -> dict:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.docker import DockerEnvironment
    iid = inst["instance_id"]
    traj = out / "traj" / f"{iid}.traj.json"
    mdl = SushiTextModel(server=server, model=model, sampling=sampling, retries=a.retries,
                         request_timeout=a.request_timeout, **{k: sc["model"][k] for k in
                                                               ("observation_template", "format_error_template")})
    env = DockerEnvironment(image=image_name(iid), **sc["environment"])
    agent = DefaultAgent(mdl, env, output_path=traj, **sc["agent"])
    t0 = time.perf_counter()
    exit_status, patch, err = None, "", None
    try:
        info = agent.run(task=inst["problem_statement"])
        exit_status, patch = info.get("exit_status"), info.get("submission") or ""
    except ServerDown:
        raise
    except ContextOverflow as e:
        exit_status, err = "ContextOverflow", str(e)[:500]
    except Exception as e:  # noqa: BLE001 - an agent/env failure is this instance's outcome; recorded
        exit_status, err = type(e).__name__, traceback.format_exc()[-2000:]
    finally:
        final_diff = ""
        try:
            r = subprocess.run(["docker", "exec", "-w", "/testbed", env.container_id, "git", "-c",
                                "core.fileMode=false", "diff"], capture_output=True, text=True, timeout=60)
            final_diff = r.stdout
        except Exception:  # noqa: BLE001
            pass
        env.cleanup()
    wall = time.perf_counter() - t0
    calls = mdl.calls
    s = lambda k: sum(c[k] or 0 for c in calls)  # noqa: E731
    (out / "patches").mkdir(exist_ok=True)
    (out / "patches" / f"{iid}.diff").write_text(patch)
    return {"instance_id": iid, "repo": inst["repo"], "arm": a.arm, "exit_status": exit_status,
            "steps": agent.n_calls, "patch": patch, "patch_chars": len(patch), "final_diff": final_diff,
            "prompt_tokens": s("prompt_tokens"), "completion_tokens": s("completion_tokens"),
            "reasoning_tokens": s("reasoning_tokens"),
            "peak_prompt_tokens": max((c["prompt_tokens"] or 0 for c in calls), default=0),
            "cap_hits": sum(c["finish_reason"] == "length" for c in calls),
            "format_errors": sum(c["format_error"] for c in calls), "wall_s": round(wall, 1),
            "model_wall_s": round(s("wall_s"), 1), "error": err}


def preflight_images(ids):
    missing = []
    for iid in ids:
        r = subprocess.run(["docker", "image", "inspect", "--format", "{{.Architecture}}", image_name(iid)],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0 or r.stdout.strip() != ARCH:
            missing.append(iid)
    return missing


def cmd_run(a):
    _quiet_env()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    pins = check_pins()
    insts = {x["instance_id"]: x for x in load_instances(a.dataset)}
    ids = read_ids(a.ids)
    unknown = [i for i in ids if i not in insts]
    if unknown:
        raise SystemExit(f"ids not in the dataset: {unknown}")
    sampling = {"reasoning_effort": a.effort or None, "max_tokens": a.max_tokens, "temperature": a.temperature,
                "top_p": a.top_p, "seed": a.seed}
    sc = scaffold(a.step_limit)
    h = scaffold_hash(sc, sampling)
    res_f = out / "results.jsonl"
    done = {json.loads(x)["instance_id"] for x in res_f.read_text().splitlines() if x.strip()} if res_f.exists() else set()
    pending = [i for i in ids if i not in done]
    prev = sorted(out.glob("config.*.json"))
    if prev:
        prev_cfg = json.loads(prev[-1].read_text())
        if prev_cfg.get("scaffold_hash") != h:
            raise SystemExit(f"{out} was started with a different scaffold/sampling (hash != {h}); use a new --out")
        if prev_cfg.get("arm") not in (None, a.arm):
            raise SystemExit(f"{out} was started with arm {prev_cfg.get('arm')!r}, now {a.arm!r}; use a new --out")
    if pending:
        if (miss := preflight_images(pending)):
            raise SystemExit(f"arm64 instance images missing for {miss}; run `build` first")
        model = a.model or model_id(a.server)
        if prev and (was := json.loads(prev[-1].read_text()).get("model")) != model:
            raise SystemExit(f"{out} was started against model {was!r}, the server now serves {model!r}; "
                             "an arm must not mix checkpoints (use a new --out)")
        (out / f"config.{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(
            {"arm": a.arm, "server": a.server, "model": model, "sampling": sampling, "scaffold": sc,
             "scaffold_hash": h, "pins": pins, "git": git_head(), "dataset_sha256": dataset_sha(a.dataset),
             "ids_file": str(Path(a.ids).resolve()), "n_ids": len(ids), "n_pending": len(pending)}, indent=1) + "\n")
    for k, iid in enumerate(ids):
        if iid in done:
            continue
        try:
            wait_for_memory(f"agent {iid}")
            rec = run_one(insts[iid], sc, a.server, model, sampling, out, a)
        except ServerDown as e:
            raise SystemExit(f"model server failed on {iid} (nothing recorded for it; rerun to resume): {e}")
        with res_f.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k2: rec[k2] for k2 in ("instance_id", "exit_status", "steps", "completion_tokens",
                                                  "peak_prompt_tokens", "patch_chars", "wall_s")}),
              f"[{k + 1}/{len(ids)}]", flush=True)
    if not a.no_grade:
        cmd_grade(a)


def cmd_grade(a):
    """Grade results.jsonl with the swebench harness (arm64 images, logs under <out>/logs) and write summary.json."""
    import docker
    if a.ids and a.ids != str(VALID_IDS) and not Path(a.ids).exists():  # the rate would be over the finished rows only
        raise SystemExit(f"no such --ids file: {a.ids}")
    out = Path(a.out).resolve()
    os.chdir(out)
    results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines() if x.strip()]
    valid_id_list = list(dict.fromkeys(read_ids(a.ids))) if a.ids and Path(a.ids).exists() else None
    if valid_id_list is not None:
        want_ids = set(valid_id_list)
        results = [r for r in results if r["instance_id"] in want_ids]
    insts = {x["instance_id"]: x for x in load_instances(a.dataset)}
    arm = results[0]["arm"] if results else a.arm
    run_id = "swe_mini_" + re.sub(r"[^A-Za-z0-9_.-]", "_", arm)
    (out / "preds.jsonl").write_text("".join(json.dumps(
        {"instance_id": r["instance_id"], "model_name_or_path": arm, "model_patch": r["patch"]}) + "\n"
        for r in results))  # swebench's prediction format
    client = docker.from_env(timeout=3600)
    grades = {}
    lock = threading.Lock()

    def one(r):
        iid = r["instance_id"]
        wait_for_memory(f"grade {iid}")
        if not r["patch"].strip():
            g = {"completed": False, "resolved": False, "error": "empty_patch"}
        else:
            g = eval_patch(arm64_spec(insts[iid]), r["patch"], arm, run_id, client, a.timeout)
        with lock:
            grades[iid] = g

    with ThreadPoolExecutor(max_workers=min(a.grade_workers, MAX_WORKERS)) as ex:
        list(ex.map(one, results))
    n_valid = len(valid_id_list) if valid_id_list is not None else len(results)
    summ = summarize(results, grades, n_valid)
    summ["run_id"] = run_id
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps({k: summ[k] for k in ("arm", "n", "n_ids", "resolved", "resolved_rate", "submitted",
                                           "empty_patch", "grade_errors", "mean_steps", "wall_h")}), flush=True)
    return summ


def summarize(results, grades, n_ids):
    per = []
    for r in results:
        g = grades.get(r["instance_id"], {})
        per.append({**{k: r.get(k) for k in ("instance_id", "repo", "exit_status", "steps", "patch_chars",
                                             "prompt_tokens", "completion_tokens", "reasoning_tokens",
                                             "peak_prompt_tokens", "cap_hits", "format_errors", "wall_s")},
                    "resolved": bool(g.get("resolved")), "graded": bool(g.get("completed")),
                    "grade_error": g.get("error"), "f2p_fail": len(g.get("f2p_fail") or []),
                    "p2p_fail": len(g.get("p2p_fail") or [])})
    n = len(per)
    res = sum(p["resolved"] for p in per)
    by = defaultdict(list)
    for p in per:
        by[p["repo"]].append(p["resolved"])
    return {"arm": results[0]["arm"] if results else None, "n": n, "n_ids": n_ids, "resolved": res,
            "resolved_rate": res / max(1, n_ids), "resolved_rate_attempted": res / max(1, n),
            "submitted": sum(p["exit_status"] == "Submitted" for p in per),
            "empty_patch": sum(p["grade_error"] == "empty_patch" for p in per),
            "grade_errors": sum(bool(p["grade_error"]) and p["grade_error"] != "empty_patch" for p in per),
            "exit_status": dict(Counter(p["exit_status"] for p in per)),
            "mean_steps": sum(p["steps"] or 0 for p in per) / max(1, n),
            "completion_tokens": sum(p["completion_tokens"] or 0 for p in per),
            "prompt_tokens": sum(p["prompt_tokens"] or 0 for p in per),
            "max_peak_prompt_tokens": max((p["peak_prompt_tokens"] or 0 for p in per), default=0),
            "cap_hits": sum(p["cap_hits"] or 0 for p in per),
            "format_errors": sum(p["format_errors"] or 0 for p in per),
            "wall_h": sum(p["wall_s"] or 0 for p in per) / 3600,
            "by_repo": {k: {"n": len(v), "resolved": sum(v), "rate": sum(v) / len(v)}
                        for k, v in sorted(by.items())},
            "per_instance": per}


# ---- cli -------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", default=None, help="parquet/jsonl (default: the local copy of the HF dataset)")
    common.add_argument("--timeout", type=int, default=1800, help="per-instance test timeout in grading")
    b = sub.add_parser("build", parents=[common])
    b.add_argument("--work", default=str(DEFAULT_WORK))
    b.add_argument("--ids", default=None)
    b.add_argument("--workers", type=int, default=MAX_WORKERS)
    v = sub.add_parser("validate", parents=[common])
    v.add_argument("--work", default=str(DEFAULT_WORK))
    v.add_argument("--ids", default=None, help="subset (does not rewrite bench/swe_mini_valid.txt)")
    v.add_argument("--workers", type=int, default=MAX_WORKERS)
    for name in ("run", "grade"):
        r = sub.add_parser(name, parents=[common])
        r.add_argument("--out", required=True)
        r.add_argument("--ids", default=str(VALID_IDS), help="instances to run (default: the validated set)")
        r.add_argument("--arm", default="arm", help="label stored with every result (base, ctl, loop_T2, ...)")
        r.add_argument("--grade-workers", type=int, default=2)
        if name == "run":
            r.add_argument("--server", default="http://127.0.0.1:11434")
            r.add_argument("--model", default=None)
            r.add_argument("--effort", default="high")
            r.add_argument("--max-tokens", type=int, default=32768)
            r.add_argument("--temperature", type=float, default=1.0)
            r.add_argument("--top-p", type=float, default=1.0)
            r.add_argument("--seed", type=int, default=42)
            r.add_argument("--step-limit", type=int, default=STEP_LIMIT)
            r.add_argument("--retries", type=int, default=3)
            r.add_argument("--request-timeout", type=float, default=7200)
            r.add_argument("--no-grade", action="store_true")
    a = ap.parse_args(argv)
    for k in ("dataset", "ids"):  # build, validate and grade change the directory before they read these
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    _renice()
    _quiet_env()
    if a.cmd != "run":
        check_pins()
    {"build": cmd_build, "validate": cmd_validate, "run": cmd_run, "grade": cmd_grade}[a.cmd](a)


if __name__ == "__main__":
    main()
