import pytest

from exl3_mlx.memory import MemoryBudget


def test_budget_fails_before_more_work(monkeypatch):
    guard = MemoryBudget(16, reserve_gib=0)
    monkeypatch.setattr(guard, "usage", lambda: 17 * 2**30)
    with pytest.raises(MemoryError, match="budget exceeded"):
        guard.check()
    monkeypatch.setattr(guard, "usage", lambda: 8 * 2**30)
    guard.check()


def test_advisory_allocator_limits_and_watchdog_are_restored(monkeypatch):
    import mlx.core as mx

    calls = []
    monkeypatch.setattr(mx, "set_memory_limit", lambda size: calls.append(("memory", size)) or 123)
    monkeypatch.setattr(mx, "set_cache_limit", lambda size: calls.append(("cache", size)) or 456)
    monkeypatch.setattr(MemoryBudget, "usage", lambda self: 0)
    with MemoryBudget(16, cache_mib=64, reserve_gib=0):
        pass
    assert calls == [("memory", 16 * 2**30), ("cache", 64 * 2**20), ("cache", 456), ("memory", 123)]


def test_system_reserve_is_monitored_after_startup(monkeypatch):
    from types import SimpleNamespace

    import exl3_mlx.memory as memory

    monkeypatch.setattr(memory.sys, "platform", "darwin")

    def available(gib):
        text = (
            f"Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            f"Pages free: {int(gib * 2**30 / 16384)}.\nPages inactive: 0.\nPages speculative: 0.\n"
        )
        monkeypatch.setattr(memory.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=text))

    guard = MemoryBudget(16, reserve_gib=32)
    available(49)
    guard.check_startup_headroom()
    available(40)
    guard.check_system_headroom()
    with pytest.raises(MemoryError, match="budget plus reserve"):
        guard.check_startup_headroom()
    available(31)
    with pytest.raises(MemoryError, match="system reserve"):
        guard.check_system_headroom()
    monkeypatch.setattr(
        memory.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="bad data")
    )
    with pytest.raises(MemoryError, match="Could not measure"):
        guard.check_system_headroom()


@pytest.mark.parametrize("terminal", ["open", "gone"])
@pytest.mark.parametrize(
    "answers, aborts_after",
    [
        ("G" + "F" * 5 + "G" + "F" * 5 + "G", None),  # a reading in between starts the count again
        ("G" + "F" * 6 + "G", 7),
        ("GFL", 3),  # a measured violation still ends the run at once
    ],
)
def test_watchdog_survives_failed_measurements_but_not_a_missing_reserve(
    monkeypatch, tmp_path, answers, aborts_after, terminal
):
    import json
    import subprocess
    import threading
    from types import SimpleNamespace

    import exl3_mlx.memory as memory

    done, seen, exits, now = threading.Event(), [], [], [0.0]

    def vm_stat(*_a, **_kw):
        if len(seen) == len(answers):
            done.set()
            return SimpleNamespace(stdout=page(99))
        seen.append(answers[len(seen)])
        if seen[-1] == "F":
            raise subprocess.TimeoutExpired("vm_stat", 5)
        return SimpleNamespace(stdout=page(99 if seen[-1] == "G" else 1))

    def page(gib):
        return (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            f"Pages free: {gib * 2**30 // 16384}.\nPages inactive: 0.\nPages speculative: 0.\n"
        )

    def clock():
        now[0] += 5
        return now[0]

    def leave(code):
        exits.append(code)
        guard._stop.set()  # ends the watchdog thread, as os._exit would
        done.set()

    def gone(_text):
        raise OSError(5, "Input/output error")  # what a write to a closed terminal gives

    if terminal == "gone":
        monkeypatch.setattr(memory.sys, "stderr", SimpleNamespace(write=gone, flush=lambda: None))
    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(memory.subprocess, "run", vm_stat)
    monkeypatch.setattr(memory, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(memory.os, "_exit", leave)
    monkeypatch.setattr(MemoryBudget, "usage", lambda self: 0)
    guard = MemoryBudget(16, reserve_gib=32)
    guard.abort_path = tmp_path / "abort.json"
    monkeypatch.setattr(guard._stop, "wait", lambda _s: threading.Event().wait(0.001) or guard._stop.is_set())
    with guard:
        assert done.wait(20)
    if aborts_after is None:
        assert not exits and len(seen) == len(answers) and not guard.abort_path.exists()
    else:
        assert exits == [75] and len(seen) == aborts_after
        reason = json.loads(guard.abort_path.read_text())["reason"]
        assert ("system reserve" if answers[aborts_after - 1] == "L" else "Could not measure") in reason


def test_development_budget_still_requires_budget_plus_system_reserve(monkeypatch):
    from types import SimpleNamespace

    import exl3_mlx.memory as memory

    monkeypatch.setattr(memory.sys, "platform", "darwin")
    guard = MemoryBudget(80, cache_mib=256, reserve_gib=32)
    for available, passes in ((111, False), (112, True)):
        text = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            f"Pages free: {available * 2**30 // 16384}.\nPages inactive: 0.\nPages speculative: 0.\n"
        )
        monkeypatch.setattr(memory.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=text))
        if passes:
            guard.check_startup_headroom()
        else:
            with pytest.raises(MemoryError, match="budget plus reserve"):
                guard.check_startup_headroom()


@pytest.mark.parametrize(
    "change",
    [{"gib": 81}, {"gib": float("nan")}, {"reserve_gib": float("inf")}, {"cache_mib": True}],
)
def test_memory_budget_rejects_invalid_limits_without_allocator_calls(change):
    with pytest.raises(ValueError):
        MemoryBudget(**change)
