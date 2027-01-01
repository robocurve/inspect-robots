"""Signal handling tests for ``inspect-robots run`` (SIGTERM and SIGHUP)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import inspect_robots
import inspect_robots.cli as cli
import inspect_robots.registry as registry
from inspect_robots._claims import DeviceClaim
from inspect_robots.log import EvalLog
from inspect_robots.logging import LiveLogSink
from inspect_robots.mock import CubePickEmbodiment


def _sig_list() -> list[signal.Signals]:
    sigs = [signal.SIGTERM]
    sighup = getattr(signal, "SIGHUP", None)
    if sighup is not None:
        sigs.append(sighup)
    return sigs


def test_termination_signals_context_installs_and_restores() -> None:
    sigs = _sig_list()
    before = {sig: signal.getsignal(sig) for sig in sigs}
    inside: dict[signal.Signals, Any] = {}

    with cli._termination_signals_as_interrupt():
        for sig in sigs:
            inside[sig] = signal.getsignal(sig)
            assert inside[sig] is not before[sig]
            assert callable(inside[sig])

    for sig in sigs:
        assert signal.getsignal(sig) == before[sig]


def test_termination_signals_skipped_on_non_main_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[signal.Signals] = []
    real_signal = signal.signal

    def spy_signal(sig: int, handler: Any) -> Any:
        calls.append(signal.Signals(sig))
        return real_signal(sig, handler)

    monkeypatch.setattr(signal, "signal", spy_signal)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            with cli._termination_signals_as_interrupt():
                pass
        except BaseException as exc:  # pragma: no cover - defensive test capture
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=5)
    assert not errors
    assert calls == []


def test_termination_signals_skips_missing_sighup_and_restores_sig_dfl_from_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(signal, "SIGHUP", None, raising=False)
    installed: list[tuple[int, Any]] = []
    real_sigterm_prev = signal.getsignal(signal.SIGTERM)

    def fake_getsignal(sig: int) -> Any:
        assert sig == signal.SIGTERM
        return None

    def fake_signal(sig: int, handler: Any) -> Any:
        installed.append((sig, handler))
        return real_sigterm_prev

    monkeypatch.setattr(signal, "getsignal", fake_getsignal)
    monkeypatch.setattr(signal, "signal", fake_signal)

    with cli._termination_signals_as_interrupt():
        assert len(installed) == 1
        assert installed[0][0] == signal.SIGTERM
        assert callable(installed[0][1])

    assert installed[1] == (signal.SIGTERM, signal.SIG_DFL)


def test_termination_signals_suppresses_reentrant_signal_until_exit() -> None:
    before = signal.getsignal(signal.SIGTERM)
    cleanup_completed = False

    with cli._termination_signals_as_interrupt():
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            raise AssertionError("expected KeyboardInterrupt")  # pragma: no cover
        except KeyboardInterrupt:
            # A second signal while finally cleanup runs must be suppressed.
            os.kill(os.getpid(), signal.SIGTERM)
            sighup = getattr(signal, "SIGHUP", None)
            if sighup is not None:
                os.kill(os.getpid(), sighup)
            cleanup_completed = True

    assert cleanup_completed
    assert signal.getsignal(signal.SIGTERM) == before


@pytest.mark.parametrize(
    "sig",
    [signal.SIGTERM, *([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])],
)
def test_cli_run_signal_during_eval_and_reentrant_during_close(
    sig: signal.Signals,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", str(tmp_path / "missing.ini"))
    events: list[str] = []
    leaked_live: list[Path] = []
    before_handler = signal.getsignal(sig)

    class _TrackingEmbodiment(CubePickEmbodiment):
        def close(self) -> None:
            events.append("close_start")
            # Re-entrant termination signal during close() must not abort torque release.
            os.kill(os.getpid(), sig)
            events.append("close_end")
            super().close()

    class _TrackingClaim(DeviceClaim):
        def release(self) -> None:
            events.append("claim_release")

    registry.registered("embodiment")
    monkeypatch.setitem(registry._FACTORIES["embodiment"], "cubepick", _TrackingEmbodiment)
    monkeypatch.setattr(cli, "claim_devices", lambda *args: _TrackingClaim([]))

    def interrupted_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        sinks = kwargs["sinks"]
        assert isinstance(sinks, list)
        live = next(s for s in sinks if isinstance(s, LiveLogSink))
        assert live.path is None
        live.path = tmp_path / "run.live.json"
        live.path.write_text("{}", encoding="utf-8")
        leaked_live.append(live.path)
        os.kill(os.getpid(), sig)
        raise AssertionError("unreachable")  # pragma: no cover

    monkeypatch.setattr(inspect_robots, "eval", interrupted_eval)

    rc = cli.main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--no-prompt",
            "--log-dir",
            str(tmp_path),
        ]
    )

    assert rc == 130
    assert events == ["close_start", "close_end", "claim_release"]
    assert len(leaked_live) == 1
    assert not leaked_live[0].exists()
    assert signal.getsignal(sig) == before_handler
    assert "cancelled: no log written" in capsys.readouterr().out


def test_cli_run_signal_before_eval_closes_embodiment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", str(tmp_path / "missing.ini"))
    events: list[str] = []

    class _TrackingEmbodiment(CubePickEmbodiment):
        def close(self) -> None:
            events.append("close")
            super().close()

    class _TrackingClaim(DeviceClaim):
        def release(self) -> None:
            events.append("release")

    registry.registered("embodiment")
    monkeypatch.setitem(registry._FACTORIES["embodiment"], "cubepick", _TrackingEmbodiment)
    monkeypatch.setattr(cli, "claim_devices", lambda *args: _TrackingClaim([]))

    def signal_during_setup(*args: object, **kwargs: object) -> object:
        del args, kwargs
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("unreachable")  # pragma: no cover

    monkeypatch.setattr(cli, "_build_voice_input", signal_during_setup)

    rc = cli.main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--no-prompt",
            "--log-dir",
            str(tmp_path),
        ]
    )

    assert rc == 130
    assert events == ["close", "release"]
    assert "cancelled: no log written" in capsys.readouterr().out


def test_cli_run_signal_during_component_resolution_returns_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", str(tmp_path / "missing.ini"))

    def signal_during_resolve(*args: object, **kwargs: object) -> cli._ResolvedComponents:
        del args, kwargs
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("unreachable")  # pragma: no cover

    monkeypatch.setattr(cli, "_resolve_components", signal_during_resolve)

    rc = cli.main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--no-prompt",
            "--log-dir",
            str(tmp_path),
        ]
    )

    assert rc == 130
    assert "cancelled: no log written" in capsys.readouterr().out


@pytest.mark.parametrize(
    "sig_name",
    ["SIGINT", "SIGTERM", *(["SIGHUP"] if hasattr(signal, "SIGHUP") else [])],
)
def test_cli_run_subprocess_cubepick_signal_calls_close(
    sig_name: str,
    tmp_path: Path,
) -> None:
    hook_log = tmp_path / "hooks.log"
    run_dir = tmp_path / "logs"
    script = tmp_path / "stand_in.py"
    script.write_text(
        "\n".join(
            [
                "import os, time",
                "from inspect_robots import cli",
                "from inspect_robots.mock import cubepick",
                "def log(m):",
                '    with open(os.environ["HOOK_LOG"], "a", encoding="utf-8") as f:',
                '        f.write(m + "\\n")',
                "C = cubepick.CubePickEmbodiment",
                "step0, close0 = C.step, C.close",
                "def step(self, a):",
                "    time.sleep(0.02)",
                '    log("step")',
                "    return step0(self, a)",
                "def close(self):",
                '    log("close")',
                "    return close0(self)",
                "C.step, C.close = step, close",
                'C.park = lambda self: log("park")',
                'log("start")',
                'raise SystemExit(cli.main(["run", "--task", "cubepick-reach", "--policy", '
                '"random", "--embodiment", "cubepick", "--no-prompt", "--log-dir", '
                'os.environ["RUN_DIR"]]))',
            ]
        ),
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        HOOK_LOG=str(hook_log),
        RUN_DIR=str(run_dir),
        INSPECT_ROBOTS_CONFIG=str(tmp_path / "missing.ini"),
    )
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(tmp_path),
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if hook_log.exists() and hook_log.read_text(encoding="utf-8").count("step") >= 5:
                break
            time.sleep(0.02)
        else:  # pragma: no cover - timeout guard
            raise AssertionError("subprocess did not reach 5 steps in time")
        os.killpg(proc.pid, getattr(signal, sig_name))
        rc = proc.wait(timeout=20)
    finally:
        if proc.poll() is None:  # pragma: no cover - defensive cleanup
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)

    assert rc == 130
    hooks = [
        entry
        for entry in hook_log.read_text(encoding="utf-8").split()
        if entry not in ("start", "step")
    ]
    assert hooks == ["close"]
