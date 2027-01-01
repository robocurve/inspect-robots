"""Registry resolution, entry-point discovery, and the CLI."""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, ClassVar

import pytest

import inspect_robots.cli as cli
import inspect_robots.registry as reg
from inspect_robots._claims import claim_devices
from inspect_robots.cli import main
from inspect_robots.conformance import DeviceSlot
from inspect_robots.console import USAGE, USAGE_END_ONLY, ConsolePoll
from inspect_robots.defaults import (
    _ENV_EMBODIMENT as ENV_EMBODIMENT,
)
from inspect_robots.defaults import (
    _ENV_POLICY as ENV_POLICY,
)
from inspect_robots.defaults import (
    _ENV_SIM_EMBODIMENT as ENV_SIM_EMBODIMENT,
)
from inspect_robots.log import EvalLog, EvalResults, EvalSpec, EvalStats, SceneResult
from inspect_robots.mock import ScriptedPolicy
from inspect_robots.registry import registered, resolve
from inspect_robots.session import OperatorSession
from inspect_robots.types import ActionChunk, Observation


class _ConsolePolicy(ScriptedPolicy):
    """Opt into the framework's attended operator-message channel."""

    accepts_operator_messages = True


@pytest.fixture(autouse=True)
def _hermetic_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Keep CLI runs blind to the developer's real config file and env vars."""
    config_home = tmp_path / "config-home"
    config_home.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.delenv(ENV_POLICY, raising=False)
    monkeypatch.delenv(ENV_EMBODIMENT, raising=False)
    monkeypatch.delenv(ENV_SIM_EMBODIMENT, raising=False)
    monkeypatch.delenv("INSPECT_ROBOTS_CONFIG", raising=False)
    return config_home


def _write_config(config_home: Path, body: str) -> Path:
    path = config_home / "inspect-robots" / "config.ini"
    path.parent.mkdir()
    path.write_text(body, encoding="utf-8")
    return path


def test_builtins_are_registered() -> None:
    assert "cubepick" in registered("embodiment")
    assert "scripted" in registered("policy")
    assert "success_at_end" in registered("scorer")
    assert "cubepick-reach" in registered("task")
    assert "live-json" in registered("sink")


def test_resolve_constructs_with_args() -> None:
    policy = resolve("policy", "scripted", chunk_size=6)
    assert isinstance(policy, ScriptedPolicy)
    assert policy.chunk_size == 6


def test_resolve_unknown_raises() -> None:
    with pytest.raises(KeyError, match="no policy named"):
        resolve("policy", "does-not-exist")


def test_entrypoint_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeEP:
        name = "plugin_policy"

        def load(self) -> object:
            return ScriptedPolicy

    def fake_entry_points(*, group: str) -> list[object]:
        return [_FakeEP()] if group == "inspect_robots.policies" else []

    # Reset discovery state and inject a fake installed plugin.
    monkeypatch.setattr(reg, "entry_points", fake_entry_points)
    monkeypatch.setattr(reg, "_loaded_entrypoints", False)
    assert "plugin_policy" in registered("policy")


def test_autoload_opt_out_skips_entrypoints_but_keeps_builtins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = "optout-skip-probe-policy"

    loaded: list[str] = []

    class _FakeEP:
        name = probe

        def load(self) -> object:
            # Record instead of raising: discovery turns load() exceptions into
            # warnings, so a raising tripwire could never fail this test.
            loaded.append(probe)
            return ScriptedPolicy

    def fake_entry_points(*, group: str) -> list[object]:
        return [_FakeEP()] if group == "inspect_robots.policies" else []

    monkeypatch.setattr(reg, "entry_points", fake_entry_points)
    monkeypatch.setattr(reg, "_loaded_entrypoints", False)
    monkeypatch.setenv(reg.DISABLE_AUTOLOAD_ENV, "1")

    try:
        policies = registered("policy")
    finally:
        reg._FACTORIES["policy"].pop(probe, None)  # keep the shared registry clean
    assert loaded == []  # discovery skipped: load() never called
    assert probe not in policies
    assert "scripted" in policies  # in-tree builtins still resolve


def test_autoload_opt_out_is_not_latched(monkeypatch: pytest.MonkeyPatch) -> None:
    probe = "optout-latch-probe-policy"

    class _FakeEP:
        name = probe

        def load(self) -> object:
            return ScriptedPolicy

    def fake_entry_points(*, group: str) -> list[object]:
        return [_FakeEP()] if group == "inspect_robots.policies" else []

    monkeypatch.setattr(reg, "entry_points", fake_entry_points)
    monkeypatch.setattr(reg, "_loaded_entrypoints", False)

    try:
        monkeypatch.setenv(reg.DISABLE_AUTOLOAD_ENV, "1")
        assert probe not in registered("policy")

        # Clearing the opt-out re-enables discovery in the same process: the
        # skip must not have marked entry points as already loaded.
        monkeypatch.delenv(reg.DISABLE_AUTOLOAD_ENV)
        assert probe in registered("policy")
    finally:
        reg._FACTORIES["policy"].pop(probe, None)  # keep the shared registry clean


def test_entrypoint_discovery_retries_after_a_failed_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising entry-point scan must not mark discovery done (#255)."""
    calls: list[str] = []

    def exploding_entry_points(*, group: str) -> list[object]:
        calls.append(group)
        raise RuntimeError("simulated broken entry-point scan")

    monkeypatch.setattr(reg, "entry_points", exploding_entry_points)
    monkeypatch.setattr(reg, "_loaded_entrypoints", False)

    with pytest.raises(RuntimeError, match="simulated broken entry-point scan"):
        reg._ensure_loaded()
    # The flag stays clear, so the next call retries instead of silently
    # serving a registry that is missing every plugin.
    assert reg._loaded_entrypoints is False
    with pytest.raises(RuntimeError, match="simulated broken entry-point scan"):
        reg._ensure_loaded()
    assert len(calls) == 2


def test_builtin_loading_retries_after_a_failed_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising builtins import must not mark builtins loaded (#255)."""
    import builtins

    real_import = builtins.__import__

    def exploding_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "inspect_robots._builtins":
            raise RuntimeError("simulated broken builtins import")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "inspect_robots._builtins", raising=False)
    monkeypatch.setattr(builtins, "__import__", exploding_import)
    monkeypatch.setattr(reg, "_loaded_builtins", False)
    monkeypatch.setattr(reg, "_loaded_entrypoints", True)

    with pytest.raises(RuntimeError, match="simulated broken builtins import"):
        reg._ensure_loaded()
    assert reg._loaded_builtins is False


def test_cli_list_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", "policies"]) == 0
    out = capsys.readouterr().out
    assert "scripted" in out


def test_cli_list_operator_inputs_renders_registered_factories(
    capsys: pytest.CaptureFixture[str],
) -> None:
    name = "operator-input-for-list-test"

    @reg.operator_input(name)
    def factory() -> object:
        return object()

    try:
        assert main(["list", "operator_inputs"]) == 0
    finally:
        reg._FACTORIES["operator_input"].pop(name)

    out = capsys.readouterr().out
    assert "operator_inputs:" in out
    assert name in out


def test_cli_list_all(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "embodiments:" in out and "tasks:" in out


def test_cli_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "-P",
            "chunk_size=6",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "run status: completed" in out
    assert "success_at_end" in out
    (written,) = tmp_path.glob("*.json")
    assert f"log: {written}" in out  # the CLI tells the user where the log went
    assert "error:" not in out
    # A clean run teaches both terminal and browser read-back commands.
    assert f"hint: inspect it with: inspect-robots inspect {written}" in out
    assert f"hint: HTML viewer: inspect-robots view {written}" in out
    assert f"hint: browse all logs: inspect-robots view {tmp_path}" in out
    assert out.count("hint:") == 3
    assert out.rstrip().endswith(f"hint: browse all logs: inspect-robots view {tmp_path}")
    # The live-view tip is reserved for agent runs; a scripted policy is silent.
    assert "live: watch this run" not in out


@pytest.mark.parametrize("command", ["run", "eval-set"])
@pytest.mark.parametrize("no_live", [False, True])
def test_cli_live_sink_order_flag_eval_set_threading_and_agent_tip(
    command: str,
    no_live: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots
    from inspect_robots.logging import JsonLogSink, LiveLogSink

    monkeypatch.setitem(reg._FACTORIES["policy"], "agent", ScriptedPolicy)
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    log_dir = tmp_path / "log dir"
    observed: list[list[object]] = []
    live_paths: list[Path] = []
    log = _step_limit_log(task="cubepick-reach", reasons=("success",))

    def inspect_sinks(kwargs: dict[str, object]) -> None:
        sinks = kwargs["sinks"]
        assert isinstance(sinks, list)
        observed.append(sinks)
        assert isinstance(sinks[0], JsonLogSink)
        sinks[0].on_eval_end(log)
        if no_live:
            assert len(sinks) == 1
        else:
            assert len(sinks) == 2
            assert isinstance(sinks[1], LiveLogSink)
            sinks[1].on_eval_start(log.eval)
            assert sinks[1].path is not None
            live_paths.append(sinks[1].path)

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        inspect_sinks(kwargs)
        return [log]

    def fake_eval_set(*args: object, **kwargs: object) -> tuple[bool, list[EvalLog]]:
        del args
        inspect_sinks(kwargs)
        return True, [log]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(inspect_robots, "eval_set", fake_eval_set)
    argv = (
        ["run", "--task", "cubepick-reach"] if command == "run" else ["eval-set", "cubepick-reach"]
    )
    argv.extend(["--policy", "agent", "--embodiment", "cubepick", "--log-dir", str(log_dir)])
    if no_live:
        argv.append("--no-live-log")

    assert main(argv) == 0

    assert len(observed) == 1
    assert all(not path.exists() for path in live_paths)
    out = capsys.readouterr().out
    command_text = f"inspect-robots view {shlex.quote(str(log_dir))} --serve --open"
    if no_live:
        assert "live: watch this run" not in out
    else:
        assert f"live: watch this run in your browser →  {command_text}" in out
        assert "each agent turn, notes, and operator/voice input, updating live" in out


@pytest.mark.parametrize("command", ["run", "eval-set"])
def test_cli_eval_and_eval_set_forward_provenance_flags(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect_robots

    captured_kwargs: dict[str, object] = {}
    log = _step_limit_log(task="cubepick-reach", reasons=("success",))

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        captured_kwargs.update(kwargs)
        return [log]

    def fake_eval_set(*args: object, **kwargs: object) -> tuple[bool, list[EvalLog]]:
        del args
        captured_kwargs.update(kwargs)
        return True, [log]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(inspect_robots, "eval_set", fake_eval_set)

    argv = (
        ["run", "--task", "cubepick-reach"] if command == "run" else ["eval-set", "cubepick-reach"]
    )
    argv.extend(
        [
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(tmp_path),
            "--environment-id",
            "test-env-123",
            "--environment-revision",
            "rev-sha-abc",
            "--policy-checkpoint",
            "ckpt-v1.0",
        ]
    )

    assert main(argv) == 0
    assert captured_kwargs["environment_id"] == "test-env-123"
    assert captured_kwargs["environment_revision"] == "rev-sha-abc"
    assert captured_kwargs["policy_checkpoint"] == "ckpt-v1.0"


@pytest.mark.parametrize(
    ("env", "platform", "expected"),
    [
        ({"SSH_CONNECTION": "client 1 server 2"}, "linux", True),
        ({"DISPLAY": ":0"}, "linux", False),
        ({"WAYLAND_DISPLAY": "wayland-0"}, "linux", False),
        ({"SSH_CONNECTION": "client 1 server 2", "DISPLAY": ":0"}, "linux", True),
        ({}, "linux", True),
        ({}, "darwin", False),
        ({}, "win32", False),
    ],
)
def test_headless_session_matrix(env: dict[str, str], platform: str, expected: bool) -> None:
    assert cli._headless_session(env, platform) is expected


def test_live_view_tip_uses_local_and_headless_variants_with_quoted_log_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_dir = tmp_path / "rig logs' current"
    args = cli.build_parser().parse_args(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "agent",
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(log_dir),
        ]
    )
    resolved = cli._ResolvedComponents(
        None,
        "agent",
        "cli",
        None,
        "arm",
        "cli",
        None,  # type: ignore[arg-type]
    )

    cli._announce_live_view(args, resolved, {"DISPLAY": ":0"})
    local = capsys.readouterr().out
    assert f"inspect-robots view {shlex.quote(str(log_dir))} --serve --open" in local
    assert "; open http://" not in local

    cli._announce_live_view(
        args,
        resolved,
        {"SSH_CONNECTION": "2001:db8::2 50123 2001:db8::10 22", "DISPLAY": ":0"},
    )
    remote = capsys.readouterr().out
    assert f"inspect-robots view {shlex.quote(str(log_dir))} --serve --host 0.0.0.0" in remote

    cli._announce_live_view(
        args,
        resolved,
        {"SSH_CONNECTION": "192.0.2.2 50123 192.0.2.10 22", "DISPLAY": ":0"},
    )
    assert "open http://192.0.2.10:8300/" in capsys.readouterr().out

    monkeypatch.setattr("socket.gethostname", lambda: "robot-host")
    cli._announce_live_view(args, resolved, {"SSH_CONNECTION": "malformed"})
    assert "open http://robot-host:8300/" in capsys.readouterr().out


def test_live_view_tip_never_points_at_an_ipv6_address_the_ipv4_server_cannot_accept(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The tip pairs its URL with `view --serve --host 0.0.0.0`, and that
    # ThreadingHTTPServer listens on IPv4 only: an SSH session that arrived
    # over IPv6 must not be sent to http://[<its IPv6 address>]:8300/.
    args = cli.build_parser().parse_args(
        ["run", "--task", "cubepick-reach", "--policy", "agent", "--embodiment", "cubepick"]
    )
    resolved = cli._ResolvedComponents(
        None,
        "agent",
        "cli",
        None,
        "arm",
        "cli",
        None,  # type: ignore[arg-type]
    )
    monkeypatch.setattr("socket.gethostname", lambda: "robot-host")

    cli._announce_live_view(
        args,
        resolved,
        {"SSH_CONNECTION": "2001:db8::2 50123 2001:db8::10 22", "DISPLAY": ":0"},
    )
    remote = capsys.readouterr().out
    assert "--serve --host 0.0.0.0" in remote
    assert "2001:db8::10" not in remote
    assert "open http://robot-host:8300/" in remote


@pytest.mark.parametrize("command", ["run", "eval-set"])
def test_cli_finally_unlinks_live_snapshot_after_prompt_interrupt(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect_robots
    from inspect_robots.logging import LiveLogSink

    leaked: list[Path] = []

    def interrupt(kwargs: dict[str, object]) -> None:
        sinks = kwargs["sinks"]
        assert isinstance(sinks, list)
        live_sink = next(sink for sink in sinks if isinstance(sink, LiveLogSink))
        live_sink.on_eval_start(_step_limit_log().eval)
        live_sink.on_trial_start("scene-0", 0)
        assert live_sink.path is not None and live_sink.path.exists()
        leaked.append(live_sink.path)
        raise KeyboardInterrupt

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        interrupt(kwargs)
        raise AssertionError("unreachable")

    def fake_eval_set(*args: object, **kwargs: object) -> tuple[bool, list[EvalLog]]:
        del args
        interrupt(kwargs)
        raise AssertionError("unreachable")

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(inspect_robots, "eval_set", fake_eval_set)
    argv = (
        ["run", "--task", "cubepick-reach"] if command == "run" else ["eval-set", "cubepick-reach"]
    )
    argv.extend(["--policy", "scripted", "--embodiment", "cubepick", "--log-dir", str(tmp_path)])

    assert main(argv) == 130
    assert len(leaked) == 1
    assert not leaked[0].exists()


@pytest.mark.parametrize("command", ["run", "eval-set"])
def test_cli_failing_live_unlink_still_closes_embodiment(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read-only-disk unlink failure must not skip close() or mask the interrupt."""
    import inspect_robots
    from inspect_robots.logging import LiveLogSink
    from inspect_robots.mock import CubePickEmbodiment

    closes: list[str] = []

    class _RecordingEmbodiment(CubePickEmbodiment):
        """Record close() so the test can prove the release chain still ran."""

        def close(self) -> None:
            """Mark the close and defer to the real teardown."""
            closes.append("closed")
            super().close()

    monkeypatch.setitem(reg._FACTORIES["embodiment"], "cubepick", _RecordingEmbodiment)

    leaked: list[Path] = []

    def interrupt(kwargs: dict[str, object]) -> None:
        sinks = kwargs["sinks"]
        assert isinstance(sinks, list)
        live_sink = next(sink for sink in sinks if isinstance(sink, LiveLogSink))
        live_sink.on_eval_start(_step_limit_log().eval)
        assert live_sink.path is not None and live_sink.path.exists()
        leaked.append(live_sink.path)
        raise KeyboardInterrupt

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        interrupt(kwargs)
        raise AssertionError("unreachable")

    def fake_eval_set(*args: object, **kwargs: object) -> tuple[bool, list[EvalLog]]:
        del args
        interrupt(kwargs)
        raise AssertionError("unreachable")

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(inspect_robots, "eval_set", fake_eval_set)

    real_unlink = Path.unlink

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".live.json"):
            raise PermissionError("read-only filesystem")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    argv = (
        ["run", "--task", "cubepick-reach"] if command == "run" else ["eval-set", "cubepick-reach"]
    )
    argv.extend(["--policy", "scripted", "--embodiment", "cubepick", "--log-dir", str(tmp_path)])

    assert main(argv) == 130
    assert closes == ["closed"]
    assert len(leaked) == 1
    assert leaked[0].exists()  # the unlink failed; the file stays, nothing raised


@pytest.mark.parametrize(
    ("path_state", "expected"),
    [
        ("existing", "partial log written"),
        ("none", "no log written"),
        ("missing", "no log written"),
    ],
)
def test_cli_cancelled_run_reports_partial_log_state(
    path_state: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots
    import inspect_robots.logging

    path = tmp_path / f"{path_state}.json"
    if path_state == "existing":
        path.write_text("{}", encoding="utf-8")

    class _CancelSink:
        def __init__(self, log_dir: str) -> None:
            del log_dir
            self.path: Path | None = None if path_state == "none" else path

    def interrupted_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(inspect_robots.logging, "JsonLogSink", _CancelSink)
    monkeypatch.setattr(inspect_robots, "eval", interrupted_eval)

    rc = main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(tmp_path),
        ]
    )

    assert rc == 130
    assert f"cancelled: {expected}" in capsys.readouterr().out


def test_cli_run_embodiment_fault_prints_error_scene_and_inspect_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.scene import Scene

    class _FaultOnSecondScene(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self._resets = 0

        def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
            self._resets += 1
            if self._resets == 2:
                raise RuntimeError("reset exploded")
            return super().reset(scene, seed=seed)

    name = "fault-on-second-scene-for-cli-test"
    embodiment_decorator(name)(_FaultOnSecondScene)
    try:
        rc = main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "-T",
                "num_scenes=2",
                "--policy",
                "scripted",
                "--embodiment",
                name,
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(name)

    assert rc == 1
    out = capsys.readouterr().out
    assert "run status: error" in out
    assert "error: EmbodimentFault: reset exploded" in out
    assert "  [error] scene-1\n" in out
    assert "scene-0" not in out  # successful scenes are not failure context
    assert out.count("EmbodimentFault: reset exploded") == 1
    (written,) = tmp_path.glob("*.json")
    assert f"hint: inspect it with: inspect-robots inspect {written}" in out


def test_cli_run_prints_distinct_scene_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from inspect_robots.registry import policy as policy_decorator
    from inspect_robots.scene import Scene

    class _ResetFailurePolicy(ScriptedPolicy):
        def reset(self, scene: Scene) -> None:
            raise RuntimeError("policy reset exploded")

    name = "reset-failure-for-cli-test"
    policy_decorator(name)(_ResetFailurePolicy)
    try:
        rc = main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "-T",
                "num_scenes=1",
                "--policy",
                name,
                "--embodiment",
                "cubepick",
                "--fail-on-error",
                "1",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(name)

    assert rc == 1
    out = capsys.readouterr().out
    assert "error: fail_on_error threshold exceeded (1 errors)" in out
    assert "[error] scene-0: PolicyError: policy reset exploded" in out


def test_cli_all_errored_run_exits_nonzero_with_diagnostics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Issue #73: a run in which every trial errored must not look healthy.
    from inspect_robots.registry import policy as policy_decorator
    from inspect_robots.scene import Scene

    class _AlwaysBoomPolicy(ScriptedPolicy):
        def reset(self, scene: Scene) -> None:
            raise RuntimeError("invalid API key")

    name = "always-boom-for-cli-test"
    policy_decorator(name)(_AlwaysBoomPolicy)
    try:
        rc = main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "-T",
                "num_scenes=1",
                "--policy",
                name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(name)

    assert rc == 1
    out = capsys.readouterr().out
    assert "run status: error" in out
    assert "error: all 1 trial(s) errored; nothing was scored" in out
    assert "[error] scene-0: PolicyError: invalid API key" in out
    assert "trials: 1 (1 errored)" in out
    (written,) = tmp_path.glob("*.json")
    assert f"hint: inspect it with: inspect-robots inspect {written}" in out
    # And `inspect` on the written log shows the same headline facts.
    assert main(["inspect", str(written)]) == 1
    out = capsys.readouterr().out
    assert "run status:  error" in out
    assert "trials: 1 (1 errored)" in out


def test_cli_partial_errors_stay_success_but_are_visible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Issue #73: errored trials in an overall-success run must still be legible.
    from inspect_robots.registry import policy as policy_decorator
    from inspect_robots.scene import Scene

    class _BoomOnSecondScenePolicy(ScriptedPolicy):
        def __init__(self) -> None:
            super().__init__()
            self._resets = 0

        def reset(self, scene: Scene) -> None:
            self._resets += 1
            if self._resets == 2:
                raise RuntimeError("policy reset exploded")
            super().reset(scene)

    name = "boom-on-second-scene-for-cli-test"
    policy_decorator(name)(_BoomOnSecondScenePolicy)
    try:
        rc = main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "-T",
                "num_scenes=2",
                "--policy",
                name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(name)

    assert rc == 0  # data survived; library semantics unchanged for partials
    out = capsys.readouterr().out
    assert "run status: completed" in out
    assert "trials: 2 (1 errored)" in out
    assert "[error] scene-1: PolicyError: policy reset exploded" in out
    (written,) = tmp_path.glob("*.json")
    assert f"hint: inspect it with: inspect-robots inspect {written}" in out


def test_cli_run_epochs_fail_on_error_store_frames(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "-T",
            "num_scenes=1",
            "--epochs",
            "2",
            "--fail-on-error",
            "1",
            "--store-frames",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "trials: 2" in out  # --epochs overrode the task's epoch count
    assert list((tmp_path / "frames").rglob("*.npy"))  # --store-frames streamed (per-run subdir)


@pytest.mark.parametrize("epochs_value", ["0", "-1", "-5"])
def test_cli_run_zero_epochs_exits_with_guided_error(epochs_value: str) -> None:
    """--epochs 0 / negative must produce a guided SystemExit, not a raw traceback (#145)."""
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--epochs",
                epochs_value,
            ]
        )
    # Pin the whole message: the flag speaks in its own terms rather than
    # echoing Epochs' internal wording, so a regression to "--epochs: Epochs
    # count must be >= 1" fails here instead of passing a substring check.
    assert str(excinfo.value) == f"--epochs must be >= 1, got {epochs_value}"


@pytest.mark.parametrize("epochs_value", ["0", "-1"])
def test_cli_eval_set_zero_epochs_exits_with_guided_error(epochs_value: str) -> None:
    """eval-set --epochs 0 / negative must produce a guided SystemExit naming the task (#145)."""
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "eval-set",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--epochs",
                epochs_value,
            ]
        )
    # eval-set runs several tasks, so the message must name which one rejected
    # the flag — pinned exactly for the same reason as the run case above.
    expected = f"--epochs (task 'cubepick-reach') must be >= 1, got {epochs_value}"
    assert str(excinfo.value) == expected


def test_apply_epochs_keeps_the_task_reducer() -> None:
    """--epochs overrides the count only; the task's declared reducer must survive."""
    from inspect_robots.scene import Scene
    from inspect_robots.scorer import success_at_end
    from inspect_robots.task import Epochs, Task

    task = Task(
        name="reducer-owner",
        scenes=[Scene(id="s0", instruction="reach", init_seed=0)],
        scorer=success_at_end(),
        max_steps=20,
        epochs=Epochs(count=5, reducer="pass_at_2"),
    )

    patched = cli._apply_epochs_or_exit(task, 3)

    assert patched.epoch_spec == Epochs(count=3, reducer="pass_at_2")


def test_cli_run_epochs_override_keeps_the_task_reducer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task reduced with ``max`` must still be reduced with ``max`` under --epochs."""
    from inspect_robots.scene import Scene, Target
    from inspect_robots.scorer import Score
    from inspect_robots.task import Epochs, Task

    class _EpochIndexScorer:
        name = "epoch_index"

        def __call__(self, record: Any, target: Target | None) -> Score:
            return Score(value=float(record.epoch))

    def _factory() -> Task:
        return Task(
            name="max-reduced",
            scenes=[Scene(id="s0", instruction="reach", init_seed=0)],
            scorer=_EpochIndexScorer(),
            max_steps=20,
            epochs=Epochs(count=1, reducer="max"),
        )

    monkeypatch.setitem(reg._FACTORIES["task"], "max-reduced", _factory)
    rc = main(
        [
            "run",
            "--task",
            "max-reduced",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--epochs",
            "2",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    from inspect_robots import read_eval_log

    (log_path,) = tmp_path.glob("*.json")
    log = read_eval_log(str(log_path))
    assert log.results.total_trials == 2
    # Epoch values are 0.0 and 1.0: ``max`` reduces to 1.0, a silently
    # substituted ``mean`` would report 0.5.
    assert log.results.metrics["epoch_index"] == 1.0


def _register_task(name: str, *, num_scenes: int = 1, max_steps: int = 20) -> None:
    from inspect_robots.registry import task as task_decorator
    from inspect_robots.scene import Scene
    from inspect_robots.scorer import success_at_end
    from inspect_robots.task import Task

    @task_decorator(name)
    def _factory() -> Task:
        return Task(
            name=name,
            scenes=[Scene(id=f"s{i}", instruction="reach", init_seed=i) for i in range(num_scenes)],
            scorer=success_at_end(),
            max_steps=max_steps,
        )


_DEVICE_CLAIM_SLOTS = (DeviceSlot(arg="channel", kind="can", label="bus"),)
_DEVICE_CLAIM_EMBODIMENT = "device-claim-test-embodiment"


def _register_device_claim_embodiment(monkeypatch: pytest.MonkeyPatch) -> str:
    from inspect_robots.mock import CubePickEmbodiment

    class _DeviceClaimEmbodiment(CubePickEmbodiment):
        DEVICE_SLOTS = _DEVICE_CLAIM_SLOTS

        def __init__(self, channel: str) -> None:
            super().__init__()
            self.channel = channel

    monkeypatch.setitem(
        reg._FACTORIES["embodiment"], _DEVICE_CLAIM_EMBODIMENT, _DeviceClaimEmbodiment
    )
    return _DEVICE_CLAIM_EMBODIMENT


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl is POSIX-only")
def test_run_claims_and_releases_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = _register_device_claim_embodiment(monkeypatch)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    args = [
        "run",
        "--task",
        "cubepick-reach",
        "--policy",
        "scripted",
        "--embodiment",
        name,
        "-E",
        "channel=can9",
        "--log-dir",
        str(tmp_path / "logs"),
    ]
    existing = claim_devices(_DEVICE_CLAIM_SLOTS, {"channel": "can9"}, os.environ)

    try:
        with pytest.raises(SystemExit) as exc_info:
            main(args)
        assert "can9" in str(exc_info.value)
        assert "already claimed" in str(exc_info.value)
    finally:
        existing.release()

    assert main(args) == 0
    after = claim_devices(_DEVICE_CLAIM_SLOTS, {"channel": "can9"}, os.environ)
    after.release()


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl is POSIX-only")
def test_run_without_device_slots_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    assert (
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path / "logs"),
            ]
        )
        == 0
    )
    assert not (tmp_path / "inspect-robots" / "locks").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl is POSIX-only")
def test_claim_released_when_embodiment_construction_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BrokenDeviceClaimEmbodiment:
        DEVICE_SLOTS = _DEVICE_CLAIM_SLOTS

        def __init__(self, channel: str) -> None:
            raise TypeError(f"construction exploded for {channel}")

    monkeypatch.setitem(
        reg._FACTORIES["embodiment"], _DEVICE_CLAIM_EMBODIMENT, _BrokenDeviceClaimEmbodiment
    )
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    with pytest.raises(SystemExit, match="construction exploded"):
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                _DEVICE_CLAIM_EMBODIMENT,
                "-E",
                "channel=can9",
                "--log-dir",
                str(tmp_path / "logs"),
            ]
        )

    after = claim_devices(_DEVICE_CLAIM_SLOTS, {"channel": "can9"}, os.environ)
    after.release()


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl is POSIX-only")
def test_eval_set_claims_once_for_the_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = _register_device_claim_embodiment(monkeypatch)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    _register_task("claim/a")
    _register_task("claim/b")
    args = [
        "eval-set",
        "claim/a",
        "claim/b",
        "--policy",
        "scripted",
        "--embodiment",
        name,
        "-E",
        "channel=can9",
        "--log-dir",
        str(tmp_path / "logs"),
    ]

    try:
        existing = claim_devices(_DEVICE_CLAIM_SLOTS, {"channel": "can9"}, os.environ)
        try:
            with pytest.raises(SystemExit) as exc_info:
                main(args)
            assert "can9" in str(exc_info.value)
            assert "already claimed" in str(exc_info.value)
        finally:
            existing.release()

        assert main(args) == 0
        after = claim_devices(_DEVICE_CLAIM_SLOTS, {"channel": "can9"}, os.environ)
        after.release()
    finally:
        reg._FACTORIES["task"].pop("claim/a", None)
        reg._FACTORIES["task"].pop("claim/b", None)


def test_cli_eval_set_runs_multiple_exact_tasks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_task("kb/a")
    _register_task("kb/b")
    try:
        rc = main(
            [
                "eval-set",
                "kb/a",
                "kb/b",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["task"].pop("kb/a", None)
        reg._FACTORIES["task"].pop("kb/b", None)
    assert rc == 0
    out = capsys.readouterr().out
    assert "tasks: kb/a, kb/b" in out
    assert "run status: completed" in out
    assert "[completed] kb/a" in out
    assert "[completed] kb/b" in out
    assert out.count("log dir:") == 1  # one shared line, not one per task
    assert f"hint: browse all logs: inspect-robots view {tmp_path}" in out
    assert "HTML viewer: inspect-robots view" not in out
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_cli_eval_set_reports_failed_task_and_keeps_good_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Render an error row after a completed task and exit unsuccessfully."""
    from inspect_robots.registry import task as task_decorator
    from inspect_robots.scene import Scene
    from inspect_robots.scorer import success_at_end
    from inspect_robots.task import Epochs, Task

    _register_task("kb/good")

    @task_decorator("kb/bad")
    def _bad_task() -> Task:
        return Task(
            name="kb/bad",
            scenes=[Scene(id="s0", instruction="reach", init_seed=0)],
            scorer=success_at_end(),
            max_steps=20,
            epochs=Epochs(count=1, reducer="bogus"),
        )

    try:
        rc = main(
            [
                "eval-set",
                "kb/good",
                "kb/bad",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["task"].pop("kb/good", None)
        reg._FACTORIES["task"].pop("kb/bad", None)

    assert rc == 1
    out = capsys.readouterr().out
    assert "[completed] kb/good" in out
    assert "[error] kb/bad" in out
    assert "ConfigError: unknown epoch reducer 'bogus'" in out
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_cli_eval_set_glob_matches_by_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_task("kb/a")
    _register_task("kb/b")
    _register_task("other/c")
    try:
        rc = main(
            [
                "eval-set",
                "kb/*",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["task"].pop("kb/a", None)
        reg._FACTORIES["task"].pop("kb/b", None)
        reg._FACTORIES["task"].pop("other/c", None)
    assert rc == 0
    out = capsys.readouterr().out
    assert "tasks: kb/a, kb/b" in out
    assert "other/c" not in out


def test_cli_eval_set_dedups_overlapping_patterns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_task("kb/a")
    _register_task("kb/b")
    try:
        rc = main(
            [
                "eval-set",
                "kb/*",
                "kb/a",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["task"].pop("kb/a", None)
        reg._FACTORIES["task"].pop("kb/b", None)
    assert rc == 0
    out = capsys.readouterr().out
    assert "tasks: kb/a, kb/b" in out  # kb/a not repeated despite matching twice
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_cli_eval_set_unmatched_pattern_errors() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "eval-set",
                "does-not-exist/*",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
            ]
        )
    message = str(excinfo.value)
    assert "no task matches 'does-not-exist/*'" in message
    assert "registered tasks: " in message


def test_cli_eval_set_epochs_override_applies_to_every_task(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_task("kb/a")
    _register_task("kb/b")
    try:
        rc = main(
            [
                "eval-set",
                "kb/a",
                "kb/b",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--epochs",
                "2",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["task"].pop("kb/a", None)
        reg._FACTORIES["task"].pop("kb/b", None)
    assert rc == 0
    from inspect_robots import read_eval_log

    logs = [read_eval_log(str(p)) for p in tmp_path.glob("*.json")]
    assert len(logs) == 2
    assert all(log.results.total_trials == 2 for log in logs)  # --epochs overrode both tasks


def test_cli_eval_set_sim_and_embodiment_conflict() -> None:
    with pytest.raises(SystemExit, match="drop one"):
        main(["eval-set", "cubepick-reach", "--sim", "--embodiment", "cubepick"])


def test_cli_eval_set_guardrail_flags_conflict() -> None:
    with pytest.raises(SystemExit, match="drop one"):
        main(
            [
                "eval-set",
                "cubepick-reach",
                "--disable-guardrails",
                "--max-action-delta",
                "0.1",
            ]
        )


def test_cli_eval_set_disable_guardrails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "eval-set",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--disable-guardrails",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out, err = capsys.readouterr()
    assert "guardrails: disabled (--disable-guardrails)" in out
    assert "WARNING: guardrails disabled" in err


def test_cli_eval_set_degraded_guardrails_warn_but_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Same bare-space case as test_cli_degraded_guardrails_warn_but_run, via eval-set.
    from dataclasses import replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.spaces import Box

    class _BareSpaceEmbodiment(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self.info = replace(self.info, action_space=Box(shape=(2,)))

    name = "bare-cubepick-for-eval-set-test"
    embodiment_decorator(name)(_BareSpaceEmbodiment)
    try:
        rc = main(
            [
                "eval-set",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                name,
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(name, None)
    assert rc == 0
    captured = capsys.readouterr()
    assert "guardrails: none active" in captured.out
    assert "no guardrails" in captured.err


def test_cli_eval_set_sim_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_SIM_EMBODIMENT, "cubepick")
    rc = main(
        [
            "eval-set",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--sim",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert f"embodiment: cubepick (--sim, from ${ENV_SIM_EMBODIMENT})" in out


def test_eval_set_prompts_when_operator_ends_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace as dc_replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.types import OPERATOR_END, Action, StepResult

    class _OperatorEndsEmbodiment(CubePickEmbodiment):
        def step(self, action: Action) -> StepResult:  # every step: human ends the episode
            result = super().step(action)
            return dc_replace(
                result, terminated=True, truncated=False, termination_reason=OPERATOR_END
            )

    name = "operator-ends-cubepick-for-eval-set-test"
    embodiment_decorator(name)(_OperatorEndsEmbodiment)
    _tty_stdin(monkeypatch)
    answers = iter(["y", ""] * 4)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "eval-set",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                name,
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(name, None)
    assert rc == 0
    log = _read_only_log(log_dir)
    assert [s.operator_judgements for s in log.samples] == [("y",)] * 4
    assert [s.operator_notes for s in log.samples] == [(None,)] * 4
    capsys.readouterr()


def test_eval_set_operator_end_does_not_prompt_without_tty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace as dc_replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.types import OPERATOR_END, Action, StepResult

    class _OperatorEndsEmbodiment(CubePickEmbodiment):
        def step(self, action: Action) -> StepResult:  # every step: human ends the episode
            result = super().step(action)
            return dc_replace(
                result, terminated=True, truncated=False, termination_reason=OPERATOR_END
            )

    name = "operator-ends-cubepick-for-eval-set-test"
    embodiment_decorator(name)(_OperatorEndsEmbodiment)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr(
        "builtins.input", lambda _prompt: pytest.fail("non-TTY eval-set must not prompt")
    )
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "eval-set",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                name,
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(name, None)
    assert rc == 0
    log = _read_only_log(log_dir)
    assert [s.operator_judgements for s in log.samples] == [(None,)] * 4
    capsys.readouterr()


def test_eval_set_operator_end_respects_no_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace as dc_replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.types import OPERATOR_END, Action, StepResult

    class _OperatorEndsEmbodiment(CubePickEmbodiment):
        def step(self, action: Action) -> StepResult:  # every step: human ends the episode
            result = super().step(action)
            return dc_replace(
                result, terminated=True, truncated=False, termination_reason=OPERATOR_END
            )

    name = "operator-ends-cubepick-for-eval-set-test"
    embodiment_decorator(name)(_OperatorEndsEmbodiment)
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(
        "builtins.input", lambda _prompt: pytest.fail("--no-prompt eval-set must not prompt")
    )
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "eval-set",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                name,
                "--no-prompt",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(name, None)
    assert rc == 0
    log = _read_only_log(log_dir)
    assert [s.operator_judgements for s in log.samples] == [(None,)] * 4
    capsys.readouterr()


def test_cli_eval_set_one_task_fails_aggregate_status_is_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.scene import Scene

    class _FaultOnSecondTask(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self._resets = 0

        def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
            self._resets += 1
            if self._resets == 2:
                raise RuntimeError("reset exploded")
            return super().reset(scene, seed=seed)

    name = "fault-on-second-task-for-eval-set-test"
    embodiment_decorator(name)(_FaultOnSecondTask)
    _register_task("kb/a")
    _register_task("kb/b")
    try:
        rc = main(
            [
                "eval-set",
                "kb/a",
                "kb/b",
                "--policy",
                "scripted",
                "--embodiment",
                name,
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(name, None)
        reg._FACTORIES["task"].pop("kb/a", None)
        reg._FACTORIES["task"].pop("kb/b", None)
    assert rc == 1
    out = capsys.readouterr().out
    assert "run status: error" in out
    assert "[completed] kb/a" in out
    assert "[error] kb/b" in out
    assert "reset exploded" in out


def test_cli_eval_set_policy_errors_every_reset_without_fail_on_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A task where every trial errors degrades to a top-level error log even
    without --fail-on-error (issue #73): there is no surviving data for
    fail_on_error's flaky-trial tolerance to protect, so eval-set surfaces it
    as [error] with the "all N trial(s) errored" detail, not a silent success.
    """
    from inspect_robots.registry import policy as policy_decorator
    from inspect_robots.scene import Scene

    class _AlwaysFailsPolicy(ScriptedPolicy):
        def reset(self, scene: Scene) -> None:
            raise RuntimeError("policy reset exploded")

    name = "always-fails-for-eval-set-test"
    policy_decorator(name)(_AlwaysFailsPolicy)
    _register_task("kb/a")
    try:
        rc = main(
            [
                "eval-set",
                "kb/a",
                "--policy",
                name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(name, None)
        reg._FACTORIES["task"].pop("kb/a", None)
    assert rc == 1
    out = capsys.readouterr().out
    assert "run status: error" in out
    assert "[error] kb/a  all 1 trial(s) errored; nothing was scored" in out


def test_cli_eval_set_zero_scene_task_has_no_metric_or_error_detail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No metrics, no top-level error: a task with zero scenes succeeds
    trivially (nothing ran, nothing to reduce), so its eval-set summary row
    has neither a metric nor an error to show (see _print_eval_set_summary).
    """
    _register_task("kb/a", num_scenes=0)
    try:
        rc = main(
            [
                "eval-set",
                "kb/a",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["task"].pop("kb/a", None)
    assert rc == 0
    out = capsys.readouterr().out
    assert "run status: completed" in out
    assert "[completed] kb/a\n" in out  # no trailing metric/error detail


def test_eval_set_summary_surfaces_seconds_horizon(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log(task="timed", max_seconds=120.0, control_hz=10.0)
    cli._print_eval_set_summary(True, [log], "logs")
    out = capsys.readouterr().out
    assert "[completed] timed [120s -> 1200 steps at 10 Hz]" in out


def test_eval_set_summary_formats_none_metric_as_na(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log(task="unscored_task")
    log = dataclasses.replace(
        log,
        results=dataclasses.replace(log.results, metrics={"custom_metric": None}),
    )
    cli._print_eval_set_summary(True, [log], "logs")
    out = capsys.readouterr().out
    assert "custom_metric=n/a" in out


def test_cli_eval_set_ctrl_c_reports_partial_logs_and_exits_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-C mid-set points at the log dir and returns 130 instead of a traceback.

    eval_set writes per-task logs and eval() persists a cancelled log for the
    interrupted task (#118), but eval-set doesn't hold the sink paths, so the
    hint points at the shared dir.
    """
    import inspect_robots

    def interrupted_eval_set(*args: object, **kwargs: object) -> tuple[bool, list[EvalLog]]:
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(inspect_robots, "eval_set", interrupted_eval_set)
    _register_task("kb/a")
    try:
        rc = main(
            [
                "eval-set",
                "kb/a",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["task"].pop("kb/a", None)
    assert rc == 130
    out = capsys.readouterr().out
    assert f"cancelled: partial logs are under {tmp_path}" in out
    assert "inspect-robots inspect" in out
    assert f"hint: browse all logs: inspect-robots view {tmp_path}" in out
    assert "HTML viewer: inspect-robots view" not in out


def test_cli_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "Inspect Robots" in capsys.readouterr().out


def test_cli_help_lists_setup(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "setup" in capsys.readouterr().out


def test_view_is_protected_by_instruction_sugar_guard() -> None:
    assert "view" in cli._SUBCOMMANDS


def test_setup_is_protected_by_instruction_sugar_guard() -> None:
    assert "setup" in cli._SUBCOMMANDS


def test_cli_setup_requires_an_interactive_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="setup is interactive"):
        main(["setup"])


def test_cli_setup_dispatches_to_wizard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []

    def fake_run_setup(_env: object, *, input_fn: object, out: object, interactive: bool) -> int:
        del input_fn, out
        calls.append(interactive)
        return 7

    monkeypatch.setattr("inspect_robots._setup.run_setup", fake_run_setup)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert main(["setup"]) == 7
    assert calls == [True]


# --------------------------------------------------------------------------- #
# Zero-config CLI (plan 0005): instruction sugar, defaults chain, operator flow.
# --------------------------------------------------------------------------- #
def _read_only_log(log_dir: Path) -> EvalLog:
    from inspect_robots import read_eval_log

    (path,) = log_dir.glob("*.json")
    return read_eval_log(str(path))


def _step_limit_log(
    *,
    task: str = "adhoc",
    reasons: tuple[str | None, ...] = ("max_steps",),
    max_steps: int | None = 1200,
    max_seconds: float | None = None,
    control_hz: object = 10.0,
) -> EvalLog:
    return EvalLog(
        version=1,
        status="success",
        eval=EvalSpec(
            task=task,
            policy="p",
            embodiment="e",
            created="x",
            inspect_robots_version="0",
            embodiment_info={"control_hz": control_hz},
            max_steps=max_steps,
            max_seconds=max_seconds,
        ),
        results=EvalResults(
            total_scenes=1,
            total_trials=len(reasons),
            metrics={"success_at_end": 0.0},
        ),
        stats=EvalStats(started_at="a", completed_at="b", duration_s=0.0, total_steps=1),
        samples=(
            SceneResult(
                scene_id="s0",
                status="success",
                epochs=tuple({} for _ in reasons),
                termination_reasons=reasons,
            ),
        ),
    )


def _transcript_log(*, status: str = "success") -> EvalLog:
    chat = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look at the workspace"},
                {"type": "image_url", "image_url": {"url": "omitted"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_move",
                    "type": "function",
                    "function": {"name": "move_by", "arguments": '{"dx": 0.1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_move", "content": "moved 2 steps"},
    ]
    return EvalLog(
        version=1,
        status=status,
        eval=EvalSpec(
            task="agent-task",
            policy="agent",
            embodiment="e",
            created="x",
            inspect_robots_version="0",
        ),
        results=EvalResults(total_scenes=1, total_trials=3, metrics={}),
        stats=EvalStats(started_at="a", completed_at="b", duration_s=0.0, total_steps=1),
        samples=(
            SceneResult(
                scene_id="s0",
                status=status,
                epochs=({}, {}, {}),
                policy_transcripts=(chat, None, {"custom": [1, 2]}),
            ),
        ),
        error="trial failed" if status == "error" else None,
    )


def _run_with_synthesized_log(log: EvalLog, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> int:
    import inspect_robots

    def synthesized_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args, kwargs
        return [log]

    monkeypatch.setattr(inspect_robots, "eval", synthesized_eval)
    return main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(tmp_path),
        ]
    )


def _write_log(log: EvalLog, tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(log.to_dict()), encoding="utf-8")
    return path


def _write_wire_log(
    tmp_path: Path,
    trials: tuple[list[dict[str, object]], ...],
    *,
    pointer_override: str | None = None,
) -> tuple[Path, Path]:
    log = _step_limit_log(reasons=tuple("success" for _ in trials))
    pointers: list[dict[str, object]] = []
    for epoch, rows in enumerate(trials):
        pointer = (
            pointer_override
            if pointer_override is not None
            else f"wire/run/s0-e{epoch}/calls.jsonl"
        )
        pointers.append({"wire_capture": pointer})
        if pointer_override is None:
            calls_path = tmp_path / pointer
            calls_path.parent.mkdir(parents=True, exist_ok=True)
            calls_path.write_text(
                "".join(f"{json.dumps(row)}\n" for row in rows),
                encoding="utf-8",
            )
    scene = dataclasses.replace(log.samples[0], trial_metadata=tuple(pointers))
    log_path = _write_log(dataclasses.replace(log, samples=(scene,)), tmp_path, "wire.json")
    blob_dir = tmp_path / "wire" / "run" / "blobs"
    return log_path, blob_dir


def _view_frame_log(frames_dir: str) -> EvalLog:
    log = _transcript_log()
    chat = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "camera 'top_cam' (step 4):"},
                {"type": "text", "text": "[image omitted: streamed camera frame]"},
            ],
        }
    ]
    scene = dataclasses.replace(log.samples[0], epochs=({},), policy_transcripts=(chat,))
    return dataclasses.replace(
        log,
        stats=dataclasses.replace(log.stats, frames_dir=frames_dir),
        samples=(scene,),
    )


def _write_view_frame_fixture(tmp_path: Path) -> tuple[Path, Path]:
    import numpy as np

    log_dir = tmp_path / "logs"
    frames_dir = log_dir / "frames" / "run-stamp"
    frames_dir.mkdir(parents=True)
    np.save(
        frames_dir / "s0-e0_top_cam_000004.npy",
        np.zeros((3, 4, 3), dtype=np.uint8),
    )
    recorded = "old-machine/logs/frames/run-stamp"
    path = _write_log(_view_frame_log(recorded), log_dir, "run.json")
    return path, frames_dir


def _directory_view_log(
    *,
    created: str,
    instruction: str = "pick up the cube",
    status: str = "success",
    metrics: dict[str, float | None] | None = None,
    errored_trials: int = 0,
) -> EvalLog:
    log = _step_limit_log(reasons=("success",))
    scene = dataclasses.replace(
        log.samples[0],
        status=status,
        instruction=instruction,
        termination_reasons=("success",),
    )
    return dataclasses.replace(
        log,
        status=status,
        eval=dataclasses.replace(
            log.eval,
            created=created,
            policy_config={"model": "provider/models/claude-test"},
        ),
        results=dataclasses.replace(
            log.results,
            metrics={"success_at_end": 1.0} if metrics is None else metrics,
            errored_trials=errored_trials,
        ),
        samples=(scene,),
    )


@pytest.mark.parametrize("name", ["run.json", "run"])
def test_view_derives_default_html_path(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, name)
    expected = path.with_suffix(".html")

    assert main(["view", str(path)]) == 0

    document = expected.read_text(encoding="utf-8")
    assert document.startswith("<!doctype html>")
    assert f"<title>adhoc - {name}</title>" in document
    assert capsys.readouterr().out == f"wrote {expected}\n"


def test_view_honors_output_override(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    output = tmp_path / "report.htm"

    assert main(["view", str(path), "-o", str(output)]) == 0

    assert output.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert capsys.readouterr().out == f"wrote {output}\n"


def test_view_stdout_contains_only_the_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")

    assert main(["view", str(path), "-o", "-"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("<!doctype html>")
    assert "wrote " not in out


def test_view_renders_null_metric_from_sanitized_non_finite_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression for #253: a single-file `view` must render a sanitized
    null metric as "n/a" instead of crashing on ``.4g`` formatting."""
    log = _step_limit_log(reasons=("success",))
    log = dataclasses.replace(
        log,
        results=dataclasses.replace(log.results, metrics={"min_distance_to_goal": None}),
    )
    path = _write_log(log, tmp_path, "null-metric.json")

    assert main(["view", str(path)]) == 0

    document = path.with_suffix(".html").read_text(encoding="utf-8")
    assert '<div class="stat-value">n/a</div>' in document


def test_view_embeds_frames_resolved_from_log_relative_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, _frames_dir = _write_view_frame_fixture(tmp_path)
    output = tmp_path / "report.html"
    elsewhere = tmp_path / "different-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    assert main(["view", str(path), "-o", str(output)]) == 0

    document = output.read_text(encoding="utf-8")
    assert 'src="data:image/png;base64,' in document
    assert document.count("[image omitted: streamed camera frame]") == 1
    capsys.readouterr()


def test_view_no_frames_precedes_the_served_live_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, _frames_dir = _write_view_frame_fixture(tmp_path)
    from inspect_robots import read_eval_log

    live_log = dataclasses.replace(read_eval_log(str(path)), status="started")
    path.unlink()
    live_path = _write_log(live_log, path.parent, "run.live.json")
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)

    assert (
        main(
            [
                "view",
                str(live_path.parent),
                "--serve",
                "--no-frames",
                "--live-frames-budget",
                "0",
            ]
        )
        == 0
    )

    document = (live_path.parent / "html" / "run.live.html").read_text(encoding="utf-8")
    assert '<img class="frame"' not in document
    assert "[image omitted: streamed camera frame]" in document
    capsys.readouterr()


@pytest.mark.parametrize("serve", [False, True])
def test_view_started_pages_elide_wire_blobs_in_static_and_served_modes(
    serve: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import hashlib

    from inspect_robots import read_eval_log

    logs = tmp_path / "logs"
    logs.mkdir()
    png = b"wire image"
    sha = hashlib.sha256(png).hexdigest()
    row = {"call": 0, "request": {"messages": [{"content": f"$blob:{sha}"}]}}
    path, blob_dir = _write_wire_log(logs, ([row],))
    blob_dir.mkdir()
    (blob_dir / f"{sha}.png").write_bytes(png)
    live_log = dataclasses.replace(read_eval_log(str(path)), status="started")
    path.unlink()
    _write_log(live_log, logs, "run.live.json")
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)
    argv = ["view", str(logs)]
    if serve:
        argv.append("--serve")

    assert main(argv) == 0

    document = (logs / "html" / "run.live.html").read_text(encoding="utf-8")
    assert "[blob elided: live page]" in document
    assert "data:image/png;base64" not in document
    capsys.readouterr()


def test_view_no_frames_keeps_placeholders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _frames_dir = _write_view_frame_fixture(tmp_path)
    output = tmp_path / "no-frames.html"

    assert main(["view", str(path), "-o", str(output), "--no-frames"]) == 0

    document = output.read_text(encoding="utf-8")
    assert '<img class="frame"' not in document
    assert "[image omitted: streamed camera frame]" in document
    capsys.readouterr()


def test_view_unresolvable_recorded_frames_degrade_without_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_view_frame_log(str(tmp_path / "missing" / "stamp")), tmp_path, "run.json")
    output = tmp_path / "missing.html"

    assert main(["view", str(path), "-o", str(output)]) == 0

    document = output.read_text(encoding="utf-8")
    assert '<img class="frame"' not in document
    assert "[image omitted: streamed camera frame]" in document
    capsys.readouterr()


def test_view_frames_budget_is_forwarded_as_decimal_megabytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    received: list[int] = []

    def fake_render_html(
        log: EvalLog,
        *,
        title: str,
        log_path: Path,
        frames_dir: Path | None,
        frames_budget_bytes: int,
        live_frames_budget_bytes: int | None,
        wire_media_elided: bool,
        refresh_seconds: int | None = None,
        no_video: bool = False,
        serve_pass: bool = False,
        index_href: str | None = None,
    ) -> str:
        del (
            log,
            title,
            frames_dir,
            live_frames_budget_bytes,
            wire_media_elided,
            refresh_seconds,
            no_video,
            serve_pass,
            index_href,
        )
        assert log_path == path
        received.append(frames_budget_bytes)
        return "<html></html>"

    monkeypatch.setattr(cli, "render_html", fake_render_html)

    assert main(["view", str(path), "--frames-budget", "1.25"]) == 0
    assert received == [1_250_000]
    capsys.readouterr()


@pytest.mark.parametrize(
    ("mode", "expected_live_budget", "expected_refresh"),
    [
        ("serve-directory", 8_000_000, 2),
        ("static-directory", None, None),
        ("single-file", None, None),
    ],
)
def test_view_live_frames_budget_matrix(
    mode: str,
    expected_live_budget: int | None,
    expected_refresh: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _directory_view_log(created="2026-08-07T12:00:00Z", status="started")
    if mode == "single-file":
        target = _write_log(log, tmp_path, "run.live.json")
    else:
        target = tmp_path / "logs"
        target.mkdir()
        _write_log(log, target, "run.live.json")
    received: list[tuple[int | None, bool, int | None]] = []

    def fake_render_html(
        rendered_log: EvalLog,
        *,
        title: str,
        log_path: Path,
        frames_dir: Path | None,
        frames_budget_bytes: int,
        live_frames_budget_bytes: int | None,
        wire_media_elided: bool,
        refresh_seconds: int | None,
        no_video: bool,
        serve_pass: bool,
        index_href: str | None = None,
    ) -> str:
        del (
            rendered_log,
            title,
            log_path,
            frames_dir,
            frames_budget_bytes,
            no_video,
            serve_pass,
            index_href,
        )
        received.append((live_frames_budget_bytes, wire_media_elided, refresh_seconds))
        return "<html></html>"

    monkeypatch.setattr(cli, "render_html", fake_render_html)
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)
    argv = ["view", str(target)]
    if mode == "serve-directory":
        argv.append("--serve")

    assert main(argv) == 0
    assert received == [(expected_live_budget, True, expected_refresh)]
    capsys.readouterr()


def test_view_zero_live_frames_budget_is_forwarded_as_unlimited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-08-07T12:00:00Z", status="started"),
        logs,
        "run.live.json",
    )
    received: list[int | None] = []

    def fake_render_html(*args: object, **kwargs: object) -> str:
        del args
        value = kwargs["live_frames_budget_bytes"]
        assert value is None or isinstance(value, int)
        received.append(value)
        return "<html></html>"

    monkeypatch.setattr(cli, "render_html", fake_render_html)
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)

    assert main(["view", str(logs), "--serve", "--live-frames-budget", "0"]) == 0
    assert received == [0]
    capsys.readouterr()


def test_view_forwards_tighter_full_budget_with_larger_live_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-08-07T12:00:00Z", status="started"),
        logs,
        "run.live.json",
    )
    received: list[tuple[int, int | None]] = []

    def fake_render_html(*args: object, **kwargs: object) -> str:
        del args
        full = kwargs["frames_budget_bytes"]
        live = kwargs["live_frames_budget_bytes"]
        assert isinstance(full, int)
        assert live is None or isinstance(live, int)
        received.append((full, live))
        return "<html></html>"

    monkeypatch.setattr(cli, "render_html", fake_render_html)
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)

    assert (
        main(
            [
                "view",
                str(logs),
                "--serve",
                "--frames-budget",
                "2",
                "--live-frames-budget",
                "8",
            ]
        )
        == 0
    )
    assert received == [(2_000_000, 8_000_000)]
    capsys.readouterr()


@pytest.mark.parametrize(
    ("document_size", "suffix"),
    [(1_000_000, ""), (1_234_567, " (1.2 MB)")],
)
def test_view_wrote_line_reports_only_documents_over_one_megabyte(
    document_size: int,
    suffix: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    output = tmp_path / "report.html"
    monkeypatch.setattr(cli, "render_html", lambda *args, **kwargs: "x" * document_size)

    assert main(["view", str(path), "-o", str(output)]) == 0

    assert capsys.readouterr().out == f"wrote {output}{suffix}\n"


def test_view_stdout_embeds_resolved_frames(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _frames_dir = _write_view_frame_fixture(tmp_path)

    assert main(["view", str(path), "-o", "-"]) == 0

    out = capsys.readouterr().out
    assert 'src="data:image/png;base64,' in out
    assert out.count("[image omitted: streamed camera frame]") == 1
    assert "wrote " not in out


@pytest.mark.parametrize("budget", ["-0.1", "nan", "inf"])
def test_view_rejects_non_finite_or_negative_frames_budget(budget: str, tmp_path: Path) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")

    with pytest.raises(SystemExit, match="--frames-budget must be a non-negative finite number"):
        main(["view", str(path), "--frames-budget", budget])


@pytest.mark.parametrize("budget", ["-0.1", "nan", "inf"])
def test_view_rejects_non_finite_or_negative_live_frames_budget(
    budget: str, tmp_path: Path
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")

    with pytest.raises(
        SystemExit,
        match="--live-frames-budget must be a non-negative finite number",
    ):
        main(["view", str(path), "--live-frames-budget", budget])


def test_view_rejects_directory_output_with_guidance(tmp_path: Path) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    output = tmp_path / "existing-directory"
    output.mkdir()

    with pytest.raises(SystemExit, match="is a directory; pass an HTML file path"):
        main(["view", str(path), "-o", str(output)])


def test_view_rejects_overwriting_the_input_log(tmp_path: Path) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")

    with pytest.raises(SystemExit, match="would overwrite the input log"):
        main(["view", str(path), "-o", str(path)])


def test_view_rejects_open_with_stdout(tmp_path: Path) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")

    with pytest.raises(SystemExit, match="no file to open"):
        main(["view", str(path), "-o", "-", "--open"])


def test_view_creates_missing_output_parents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    output = tmp_path / "new" / "nested" / "report.html"

    assert main(["view", str(path), "-o", str(output)]) == 0

    assert output.is_file()
    assert capsys.readouterr().out == f"wrote {output}\n"


@pytest.mark.parametrize("stdout_mode", [False, True])
def test_view_degrades_lone_surrogates_in_both_output_modes(
    stdout_mode: bool,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log()
    scene = dataclasses.replace(log.samples[0], instruction="bad \ud800 data")
    path = _write_log(dataclasses.replace(log, samples=(scene,)), tmp_path, "hostile.json")

    if stdout_mode:
        assert main(["view", str(path), "-o", "-"]) == 0
        document = capsys.readouterr().out
    else:
        output = tmp_path / "hostile.html"
        assert main(["view", str(path), "-o", str(output)]) == 0
        capsys.readouterr()
        document = output.read_text(encoding="utf-8")

    assert "\ud800" not in document
    assert "bad ? data" in document


def test_view_open_receives_resolved_file_uri(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    output = tmp_path / "report.html"
    opened: list[str] = []

    def open_browser(uri: str) -> bool:
        opened.append(uri)
        return True

    monkeypatch.setattr("webbrowser.open", open_browser)

    assert main(["view", str(path), "-o", str(output), "--open"]) == 0
    assert opened == [output.resolve().as_uri()]
    assert capsys.readouterr().err == ""


def test_view_false_browser_result_warns_without_changing_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    monkeypatch.setattr("webbrowser.open", lambda _uri: False)

    assert main(["view", str(path), "--open"]) == 0

    assert "warning: could not open browser" in capsys.readouterr().err


def test_view_browser_exception_warns_without_changing_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")

    def fail_to_open(_uri: str) -> bool:
        raise RuntimeError("browser unavailable")

    monkeypatch.setattr("webbrowser.open", fail_to_open)

    assert main(["view", str(path), "--open"]) == 0

    err = capsys.readouterr().err
    assert "warning: could not open browser" in err
    assert "browser unavailable" in err


@pytest.mark.parametrize("status", ["success", "error"])
def test_view_exit_code_reports_artifact_production_not_eval_status(
    status: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_transcript_log(status=status), tmp_path, f"{status}.json")

    assert main(["view", str(path)]) == 0
    capsys.readouterr()


def test_view_single_log_has_no_index_back_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_transcript_log(), tmp_path, "run.json")
    out = tmp_path / "run.html"

    assert main(["view", str(path), "-o", str(out)]) == 0
    capsys.readouterr()

    assert '<a class="back-link"' not in out.read_text(encoding="utf-8")


def test_view_directory_end_to_end_and_unreadable_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-07-29T12:00:00Z"),
        logs,
        "older.json",
    )
    _write_log(
        _directory_view_log(
            created="2026-07-30T12:00:00Z",
            instruction="place the cube",
        ),
        logs,
        "newer.json",
    )
    (logs / "foreign.json").write_text("{not json", encoding="utf-8")

    assert main(["view", str(logs)]) == 0

    out = capsys.readouterr()
    html_dir = logs / "html"
    assert (html_dir / "older.html").is_file()
    assert (html_dir / "newer.html").is_file()
    assert not (html_dir / "foreign.html").exists()
    index = (html_dir / "index.html").read_text(encoding="utf-8")
    assert index.index("newer.json") < index.index("older.json")
    assert 'href="newer.html"' in index and 'href="older.html"' in index
    page = (html_dir / "newer.html").read_text(encoding="utf-8")
    assert '<a class="back-link" href="index.html">' in page
    assert "foreign.json" in index and "unreadable:" in index
    assert out.out.startswith(f"index: {html_dir / 'index.html'} (3 logs, 2 pages, ")
    assert "[1/3] rendering foreign.json" not in out.err
    assert "warning: could not read or render foreign.json" in out.err
    assert out.err.count(" rendering ") == 2


def test_view_directory_includes_log_with_sanitized_null_metric(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression for #253: a log the sink itself wrote (null metric from a
    non-finite score) reads fine and must appear in the directory index
    rather than being dropped as "could not read or render"."""
    logs = tmp_path / "logs"
    logs.mkdir()
    log = _directory_view_log(
        created="2026-07-30T12:00:00Z",
        metrics={"min_distance_to_goal": None},
    )
    _write_log(log, logs, "null-metric.json")

    assert main(["view", str(logs)]) == 0

    out = capsys.readouterr()
    assert "could not read or render" not in out.err
    assert (logs / "html" / "null-metric.html").is_file()
    index = (logs / "html" / "index.html").read_text(encoding="utf-8")
    assert "null-metric.json" in index
    assert "min_distance_to_goal=n/a" in index
    assert out.out.startswith(f"index: {logs / 'html' / 'index.html'} (1 logs, 1 pages, ")


def test_view_directory_multi_scene_metrics_empty_samples_and_errored_trials(
    tmp_path: Path,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    base = _directory_view_log(
        created="2026-07-30T12:00:00Z",
        metrics={"mean_score": 0.333333},
        errored_trials=1,
    )
    first = dataclasses.replace(
        base.samples[0],
        scene_id="first",
        instruction="shared instruction",
        termination_reasons=("success", None),
    )
    second = dataclasses.replace(
        base.samples[0],
        scene_id="second",
        instruction="shared instruction",
        termination_reasons=("max_steps", "success"),
    )
    multi = dataclasses.replace(
        base,
        results=dataclasses.replace(base.results, total_scenes=2, total_trials=4),
        samples=(first, second),
    )
    empty = dataclasses.replace(
        _directory_view_log(
            created="2026-07-29T12:00:00Z",
            status="cancelled",
            metrics={},
        ),
        results=EvalResults(total_scenes=0, total_trials=0, metrics={}),
        samples=(),
    )
    _write_log(multi, logs, "multi.json")
    _write_log(empty, logs, "empty.json")

    assert main(["view", str(logs)]) == 0

    index = (logs / "html" / "index.html").read_text(encoding="utf-8")
    assert "shared instruction" in index
    assert "mean_score=0.3333" in index
    assert "succeeded, hit step limit" in index
    assert '<span class="badge status-completed">completed</span>' in index
    assert '<span class="errored">(1 errored)</span>' in index
    assert "0 scenes" in index
    assert '<span class="badge status-cancelled">cancelled</span>' in index


def test_view_directory_incremental_mtime_and_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    first = _write_log(
        _directory_view_log(created="2026-07-29T12:00:00Z"),
        logs,
        "a.json",
    )
    _write_log(
        _directory_view_log(created="2026-07-30T12:00:00Z"),
        logs,
        "b.json",
    )

    assert main(["view", str(logs)]) == 0
    capsys.readouterr()

    assert main(["view", str(logs)]) == 0
    second = capsys.readouterr()
    assert " rendering " not in second.err
    assert "(2 logs, 0 pages, " in second.out

    from inspect_robots._html import render_html

    calls: list[str] = []

    def record_render(
        log: EvalLog,
        *,
        title: str,
        log_path: Path,
        frames_dir: Path | None,
        frames_budget_bytes: int,
        live_frames_budget_bytes: int | None,
        wire_media_elided: bool,
        refresh_seconds: int | None = None,
        no_video: bool = False,
        serve_pass: bool = False,
        index_href: str | None = None,
    ) -> str:
        calls.append(log.eval.created)
        return render_html(
            log,
            title=title,
            log_path=log_path,
            frames_dir=frames_dir,
            frames_budget_bytes=frames_budget_bytes,
            live_frames_budget_bytes=live_frames_budget_bytes,
            wire_media_elided=wire_media_elided,
            refresh_seconds=refresh_seconds,
            no_video=no_video,
            serve_pass=serve_pass,
            index_href=index_href,
        )

    monkeypatch.setattr(cli, "render_html", record_render)
    page_mtime = (logs / "html" / "a.html").stat().st_mtime
    os.utime(first, (page_mtime + 10, page_mtime + 10))

    assert main(["view", str(logs)]) == 0
    refreshed = capsys.readouterr()
    assert calls == ["2026-07-29T12:00:00Z"]
    assert refreshed.err.count(" rendering ") == 1
    assert "rendering a.json" in refreshed.err

    calls.clear()
    assert main(["view", str(logs), "--force"]) == 0
    forced = capsys.readouterr()
    assert len(calls) == 2
    assert forced.err.count(" rendering ") == 2
    assert "(2 logs, 2 pages, " in forced.out


def test_view_directory_index_log_uses_collision_free_page(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-07-30T12:00:00Z"),
        logs,
        "index.json",
    )

    assert main(["view", str(logs)]) == 0

    html_dir = logs / "html"
    assert (html_dir / "index.html").is_file()
    assert (html_dir / "index_log.html").is_file()
    assert 'href="index_log.html"' in (html_dir / "index.html").read_text(encoding="utf-8")


def test_view_directory_index_log_suffix_uses_run_targets_not_filesystem(
    tmp_path: Path,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-07-30T12:00:00Z"),
        logs,
        "index.json",
    )
    _write_log(
        _directory_view_log(created="2026-07-29T12:00:00Z"),
        logs,
        "index_log.json",
    )

    assert main(["view", str(logs)]) == 0
    assert (logs / "html" / "index_log_2.html").is_file()

    assert main(["view", str(logs)]) == 0
    assert not (logs / "html" / "index_log_3.html").exists()


def test_view_directory_rejects_default_html_regular_file(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    (logs / "html").write_text("occupied", encoding="utf-8")

    with pytest.raises(SystemExit, match="exists and is not a directory; move it or pass -o DIR"):
        main(["view", str(logs)])


def test_view_directory_rejects_stdout_output(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")

    with pytest.raises(SystemExit, match="cannot be used with a logs directory"):
        main(["view", str(logs), "-o", "-"])


def test_view_directory_rejects_existing_output_file(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    output = tmp_path / "reports"
    output.write_text("occupied", encoding="utf-8")

    with pytest.raises(SystemExit, match="is not a directory; pass an output directory"):
        main(["view", str(logs), "-o", str(output)])


def test_view_directory_out_dir_replaces_html_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    output = tmp_path / "reports" / "nested"

    assert main(["view", str(logs), "-o", str(output)]) == 0

    assert (output / "run.html").is_file()
    assert (output / "index.html").is_file()
    assert not (logs / "html").exists()
    assert capsys.readouterr().out.startswith(f"index: {output / 'index.html'} (1 logs, 1 pages, ")


def test_unreadable_index_entry_tolerates_vanished_file(tmp_path: Path) -> None:
    entry = cli._unreadable_index_entry(tmp_path / "gone.json", ValueError("boom"))

    assert entry.created == ""
    assert entry.error == "unreadable: boom"
    assert entry.page is None


def test_view_directory_empty_is_runtime_error(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()

    with pytest.raises(SystemExit, match=r"no top-level \*\.json") as excinfo:
        main(["view", str(logs)])

    assert excinfo.value.code
    assert not (logs / "html" / "index.html").exists()


def test_view_serve_initial_live_refresh_and_static_live_page_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    live = _directory_view_log(created="2026-08-06T12:00:00Z", status="started")
    _write_log(live, logs, "run.live.json")
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)

    assert main(["view", str(logs), "--serve"]) == 0

    index = (logs / "html" / "index.html").read_text(encoding="utf-8")
    page = (logs / "html" / "run.live.html").read_text(encoding="utf-8")
    assert '<meta http-equiv="refresh" content="2">' in index
    assert '<meta http-equiv="refresh" content="2">' in page
    assert "RUNNING — refreshes every 2s" in page
    assert '<span class="badge status-running">running</span>' in index

    assert main(["view", str(logs), "--force"]) == 0
    static_page = (logs / "html" / "run.live.html").read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' not in static_page


@pytest.mark.parametrize("missing", [False, True])
def test_view_serve_empty_or_missing_directory_starts_with_no_logs_index(
    missing: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    if not missing:
        logs.mkdir()
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)

    assert main(["view", str(logs), "--serve"]) == 0

    assert logs.is_dir()
    index = (logs / "html" / "index.html").read_text(encoding="utf-8")
    assert "no evaluation logs found" in index
    assert '<meta http-equiv="refresh" content="60">' in index


def test_orphan_live_page_redirect_is_filesystem_derived_and_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    html_dir = logs / "html"
    html_dir.mkdir()
    orphan = html_dir / "old.live.html"
    orphan.write_text("stale running page", encoding="utf-8")
    args = cli.build_parser().parse_args(["view", str(logs), "--serve"])

    cli._render_view_directory(
        args,
        logs,
        force=False,
        quiet=True,
        refresh_seconds=60,
    )
    stub = orphan.read_text(encoding="utf-8")
    assert stub.splitlines()[0] == "<!-- inspect-robots live redirect stub -->"
    assert 'content="0; url=index.html"' in stub

    monkeypatch.setattr(
        cli,
        "_write_live_redirect_stub",
        lambda _path: (_ for _ in ()).throw(AssertionError("stub rewritten")),
    )
    cli._render_view_directory(
        args,
        logs,
        force=False,
        quiet=True,
        refresh_seconds=60,
    )


def test_vanished_live_log_is_skipped_silently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots

    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-08-06T12:00:00Z", status="started"),
        logs,
        "gone.live.json",
    )
    args = cli.build_parser().parse_args(["view", str(logs), "--serve"])
    monkeypatch.setattr(
        inspect_robots,
        "read_eval_log",
        lambda _path: (_ for _ in ()).throw(FileNotFoundError("vanished")),
    )

    cli._render_view_directory(
        args,
        logs,
        force=False,
        quiet=True,
        refresh_seconds=2,
    )

    assert "could not read or render" not in capsys.readouterr().err
    assert "gone.live.json" not in (logs / "html" / "index.html").read_text(encoding="utf-8")


def test_vanished_completed_log_and_orphan_redirect_failure_warn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots

    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-08-06T12:00:00Z"), logs, "gone.json")
    html_dir = logs / "html"
    html_dir.mkdir()
    (html_dir / "orphan.live.html").write_text("stale", encoding="utf-8")
    args = cli.build_parser().parse_args(["view", str(logs), "--serve"])
    monkeypatch.setattr(
        inspect_robots,
        "read_eval_log",
        lambda _path: (_ for _ in ()).throw(FileNotFoundError("vanished")),
    )
    monkeypatch.setattr(
        cli,
        "_write_live_redirect_stub",
        lambda _path: (_ for _ in ()).throw(OSError("read-only")),
    )

    cli._render_view_directory(
        args,
        logs,
        force=False,
        quiet=True,
        refresh_seconds=60,
    )

    err = capsys.readouterr().err
    assert "could not read or render gone.json" in err
    assert "could not redirect orphan.live.html: read-only" in err


def test_directory_atomic_live_stub_and_index_writes_and_quiet_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-08-06T12:00:00Z", status="started"),
        logs,
        "run.live.json",
    )
    html_dir = logs / "html"
    html_dir.mkdir()
    (html_dir / "orphan.live.html").write_text("old", encoding="utf-8")
    args = cli.build_parser().parse_args(["view", str(logs), "--serve"])
    replaced: list[Path] = []
    real_replace = os.replace

    def record_replace(source: str | Path, target: str | Path) -> None:
        replaced.append(Path(target))
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", record_replace)
    cli._render_view_directory(
        args,
        logs,
        force=False,
        quiet=True,
        refresh_seconds=2,
    )

    assert set(replaced) == {
        html_dir / "run.live.html",
        html_dir / "orphan.live.html",
        html_dir / "index.html",
    }
    assert " rendering " not in capsys.readouterr().err


def test_completed_page_pins_source_nanosecond_mtime_and_live_always_renders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    source = _write_log(_directory_view_log(created="2026-08-06T12:00:00Z"), logs, "done.json")
    args = cli.build_parser().parse_args(["view", str(logs)])
    utimes: list[tuple[Path, tuple[int, int]]] = []

    def record_utime(path: str | Path, *, ns: tuple[int, int]) -> None:
        utimes.append((Path(path), ns))

    source_stat = source.stat()
    monkeypatch.setattr(os, "utime", record_utime)
    cli._render_view_directory(
        args,
        logs,
        force=False,
        quiet=True,
        refresh_seconds=None,
    )
    assert utimes == [
        (
            logs / "html" / "done.html",
            (source_stat.st_atime_ns, source_stat.st_mtime_ns),
        )
    ]

    live_source = _write_log(
        _directory_view_log(created="2026-08-06T12:01:00Z", status="started"),
        logs,
        "run.live.json",
    )
    page = logs / "html" / "run.live.html"
    page.write_text("newer", encoding="utf-8")
    newer = live_source.stat().st_mtime_ns + 10_000_000_000
    real_utime = os.utime
    monkeypatch.setattr(os, "utime", real_utime)
    os.utime(page, ns=(newer, newer))
    rendered: list[str] = []

    def record_render(log: EvalLog, log_path: Path, out_path: Path, **kwargs: Any) -> int:
        del log, out_path, kwargs
        rendered.append(log_path.name)
        return 0

    monkeypatch.setattr(cli, "_render_log_page", record_render)
    cli._render_view_directory(
        cli.build_parser().parse_args(["view", str(logs), "--serve"]),
        logs,
        force=False,
        quiet=True,
        refresh_seconds=2,
    )
    # Plan 0058: started logs re-render every pass, even when the page looks
    # newer than the log; the mtime gate is a completed-page contract only.
    assert rendered == ["run.live.json"]


def test_view_directory_two_level_video_stamp_skips_then_upgrades(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    source = _write_log(_directory_view_log(created="2026-08-07T12:00:00Z"), logs, "done.json")
    source_ns = 2_000_000_000
    os.utime(source, ns=(source_ns, source_ns))
    monkeypatch.setattr(cli, "_serve_view_directory", lambda *_args: 0)

    assert main(["view", str(logs), "--serve"]) == 0
    page = logs / "html" / "done.html"
    # source_ns and the delta are both multiples of 100 ns, so the expected
    # stamp survives NTFS's 100 ns timestamp tick exactly.
    suppressed_ns = source_ns - cli._SUPPRESSED_STAMP_DELTA_NS
    assert page.stat().st_mtime_ns == suppressed_ns
    capsys.readouterr()

    calls: list[bool] = []
    render_page = cli._render_log_page

    def record_render(*args: Any, **kwargs: Any) -> int:
        calls.append(bool(kwargs["serve_pass"]))
        return render_page(*args, **kwargs)

    monkeypatch.setattr(cli, "_render_log_page", record_render)
    serve_args = cli.build_parser().parse_args(["view", str(logs), "--serve"])
    cli._render_view_directory(
        serve_args,
        logs,
        force=False,
        quiet=True,
        refresh_seconds=60,
    )
    assert calls == []
    assert page.stat().st_mtime_ns == suppressed_ns

    assert main(["view", str(logs)]) == 0
    assert calls == [False]
    assert page.stat().st_mtime_ns == source_ns


def test_serve_entry_cache_writes_what_an_uncached_pass_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Twin directories get the same changes; only one is rendered with a cache."""
    import inspect_robots

    read_log = inspect_robots.read_eval_log
    render_page = cli._render_log_page
    reads: dict[str, list[str]] = {"cached": [], "plain": []}
    renders: dict[str, list[str]] = {"cached": [], "plain": []}

    def counting_read(path: str) -> EvalLog:
        reads[Path(path).parent.parent.name].append(Path(path).name)
        return read_log(path)

    def counting_render(log: EvalLog, log_path: Path, out_path: Path, **kwargs: Any) -> int:
        renders[log_path.parent.parent.name].append(log_path.name)
        return render_page(log, log_path, out_path, **kwargs)

    monkeypatch.setattr(inspect_robots, "read_eval_log", counting_read)
    monkeypatch.setattr(cli, "_render_log_page", counting_render)
    twins = {name: tmp_path / name / "logs" for name in reads}
    for logs in twins.values():
        logs.mkdir(parents=True)
    cache: dict[Path, cli._CachedIndexEntry] = {}
    seconds = iter(range(1, 100))

    def write(name: str, log: EvalLog | None, *, mtime_ns: int | None = None) -> int:
        """Give both directories the same file, with the same content and mtime."""
        stamp = next(seconds) * 1_000_000_000 if mtime_ns is None else mtime_ns
        text = "not json" if log is None else json.dumps(log.to_dict())
        for logs in twins.values():
            (logs / name).write_text(text, encoding="utf-8")
            os.utime(logs / name, ns=(stamp, stamp))
        return stamp

    def serve_pass(*, force: bool = False) -> list[str]:
        """Run one pass per directory, compare them, and return what the cached one parsed."""
        for names in (*reads.values(), *renders.values()):
            names.clear()
        written = {}
        for name, logs in twins.items():
            cli._render_view_directory(
                cli.build_parser().parse_args(["view", str(logs), "--serve"]),
                logs,
                force=force,
                quiet=True,
                refresh_seconds=2,
                entry_cache=cache if name == "cached" else None,
            )
            pages = {page.name: page.read_bytes() for page in (logs / "html").iterdir()}
            written[name] = (pages, capsys.readouterr().err)
        assert written["cached"] == written["plain"]
        assert renders["cached"] == renders["plain"]
        assert sorted(reads["plain"]) == sorted(path.name for path in twins["plain"].glob("*.json"))
        return sorted(reads["cached"])

    def cached_logs() -> set[str]:
        assert all(path.parent == twins["cached"] for path in cache)
        return {path.name for path in cache}

    write("done-a.json", _directory_view_log(created="2026-08-06T12:00:00Z"))
    stamp_b = write(
        "done-b.json", _directory_view_log(created="2026-08-06T12:01:00Z", instruction="stack")
    )
    write("run.live.json", _directory_view_log(created="2026-08-06T12:02:00Z", status="started"))
    write("broken.json", None)

    # Nothing is cached yet, so the first pass parses every log.
    assert serve_pass() == ["broken.json", "done-a.json", "done-b.json", "run.live.json"]
    assert cached_logs() == {"done-a.json", "done-b.json"}
    # Nothing changed: only the running log and the unreadable file are read.
    assert serve_pass() == ["broken.json", "run.live.json"]
    assert renders["cached"] == ["run.live.json"]

    # A rewritten log is parsed again, and its row and page follow.
    write(
        "done-a.json",
        _directory_view_log(created="2026-08-06T12:00:00Z", status="error", errored_trials=1),
    )
    assert serve_pass() == ["broken.json", "done-a.json", "run.live.json"]
    assert renders["cached"] == ["done-a.json", "run.live.json"]
    # So is one replaced by an older file of the same length, which the page's
    # own stamp does not notice: the row follows the file either way.
    write(
        "done-a.json",
        _directory_view_log(created="2026-08-06T12:09:00Z", status="error", errored_trials=1),
        mtime_ns=500_000_000,
    )
    assert serve_pass() == ["broken.json", "done-a.json", "run.live.json"]
    assert renders["cached"] == ["run.live.json"]
    # And one replaced without its mtime moving: its size gives it away.
    write(
        "done-b.json",
        _directory_view_log(created="2026-08-06T12:01:00Z", instruction="stack the red cubes"),
        mtime_ns=stamp_b,
    )
    assert serve_pass() == ["broken.json", "done-b.json", "run.live.json"]
    # A page that went missing has to be rendered, which takes the log.
    for logs in twins.values():
        (logs / "html" / "done-b.html").unlink()
    assert serve_pass() == ["broken.json", "done-b.json", "run.live.json"]
    assert renders["cached"] == ["done-b.json", "run.live.json"]

    # The run finishes: its snapshot goes, the final log arrives, another log is deleted.
    for logs in twins.values():
        (logs / "run.live.json").unlink()
        (logs / "done-a.json").unlink()
    write("run.json", _directory_view_log(created="2026-08-06T12:02:00Z"))
    assert serve_pass() == ["broken.json", "run.json"]
    assert cached_logs() == {"done-b.json", "run.json"}
    assert serve_pass() == ["broken.json"]
    assert renders["cached"] == []
    # A forced pass renders every page again, cached row or not.
    assert serve_pass(force=True) == ["broken.json", "done-b.json", "run.json"]
    assert renders["cached"] == ["done-b.json", "run.json"]


def test_serve_entry_cache_does_not_keep_a_row_under_a_reassigned_page_name(
    tmp_path: Path,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    reserved = _write_log(_directory_view_log(created="2026-08-06T12:00:00Z"), logs, "index.json")
    claimant = _write_log(
        _directory_view_log(created="2026-08-06T12:01:00Z"), logs, "index_log.json"
    )
    os.utime(reserved, ns=(1_000_000_000, 1_000_000_000))
    os.utime(claimant, ns=(2_000_000_000, 2_000_000_000))
    args = cli.build_parser().parse_args(["view", str(logs), "--serve"])
    cache: dict[Path, cli._CachedIndexEntry] = {}

    def index(entry_cache: dict[Path, cli._CachedIndexEntry] | None) -> str:
        result = cli._render_view_directory(
            args, logs, force=False, quiet=True, refresh_seconds=60, entry_cache=entry_cache
        )
        return result.index_path.read_text(encoding="utf-8")

    index(cache)
    # index.json cannot take index.html, and index_log.json owns index_log.html.
    assert cache[reserved].entry.page == "index_log_2.html"

    # With the claimant gone, index.json's report is named index_log.html, a
    # page that already exists. The cached row still names the old page, so
    # it must not be reused.
    claimant.unlink()
    cached_index = index(cache)
    assert cache[reserved].entry.page == "index_log.html"
    assert cached_index == index(None)


def test_view_no_video_is_parsed_and_forwarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")
    received: list[tuple[bool, bool]] = []

    def fake_render(*args: object, **kwargs: object) -> str:
        del args
        received.append((bool(kwargs["no_video"]), bool(kwargs["serve_pass"])))
        return "<html></html>"

    monkeypatch.setattr(cli, "render_html", fake_render)

    assert main(["view", str(path), "--no-video"]) == 0
    assert received == [(True, False)]
    capsys.readouterr()


def test_view_renderer_popen_oserror_degrades_and_exits_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import numpy as np

    frames = tmp_path / "frames"
    frames.mkdir()
    for step in (0, 1):
        np.save(frames / f"s0-e0_top_cam_{step:06d}.npy", np.zeros((2, 2, 3), dtype=np.uint8))
    log = _view_frame_log(str(frames))
    transcript = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"camera 'top_cam' (step {step}):"},
                {"type": "text", "text": "[image omitted: streamed camera frame]"},
            ],
        }
        for step in (0, 1)
    ]
    scene = dataclasses.replace(log.samples[0], policy_transcripts=(transcript,))
    path = _write_log(dataclasses.replace(log, samples=(scene,)), tmp_path, "run.json")
    monkeypatch.setattr(shutil, "which", lambda _name: "/fake/ffmpeg")

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("bad shebang")

    monkeypatch.setattr(subprocess, "Popen", boom)

    assert main(["view", str(path)]) == 0
    document = path.with_suffix(".html").read_text(encoding="utf-8")
    assert 'class="flipbook-player"' in document
    assert "data:video/mp4" not in document
    assert "warning: report video unavailable" in capsys.readouterr().err


def test_view_directory_open_targets_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    opened: list[str] = []

    def open_browser(uri: str) -> bool:
        opened.append(uri)
        return True

    monkeypatch.setattr("webbrowser.open", open_browser)

    assert main(["view", str(logs), "--open"]) == 0

    assert opened == [(logs / "html" / "index.html").resolve().as_uri()]


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--port", "8300"),
        ("--host", "127.0.0.1"),
    ],
)
def test_view_serve_options_require_serve(
    flag: str,
    value: str,
    tmp_path: Path,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")

    with pytest.raises(SystemExit, match=rf"{flag} requires --serve"):
        main(["view", str(logs), flag, value])


@pytest.mark.parametrize("port", ["-1", "65536", "99999"])
def test_view_serve_rejects_out_of_range_port(port: str, tmp_path: Path) -> None:
    """An out-of-range --port must exit cleanly, not raise OverflowError (#249)."""
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")

    with pytest.raises(SystemExit) as excinfo:
        main(["view", str(logs), "--serve", "--port", port])

    # Pin the whole message: the flag states its own range instead of letting
    # socket's "bind(): port must be 0-65535" surface as a traceback.
    assert str(excinfo.value) == f"--port must be between 0 and 65535, got {port}"


def test_view_serve_requires_logs_directory(tmp_path: Path) -> None:
    path = _write_log(_step_limit_log(), tmp_path, "run.json")

    with pytest.raises(SystemExit, match="--serve requires a logs directory"):
        main(["view", str(path), "--serve"])


def test_view_serve_end_to_end_uses_bound_port_and_refreshes_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    bound_ports: list[int] = []
    response_status: list[int] = []
    response_bodies: list[str] = []
    display_urls = cli._serve_display_urls

    def record_display_urls(bind_host: str, port: int) -> tuple[str, ...]:
        bound_ports.append(port)
        return display_urls(bind_host, port)

    def probe_server(seconds: float) -> None:
        assert seconds == cli._SERVE_LIVE_RERENDER_SECONDS
        url = f"http://127.0.0.1:{bound_ports[0]}/index.html"
        with urllib.request.urlopen(url, timeout=2) as response:
            response_status.append(response.status)
            response_bodies.append(response.read().decode())
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_serve_display_urls", record_display_urls)
    monkeypatch.setattr(cli, "_serve_sleep", probe_server)

    assert main(["view", str(logs), "--serve", "--port", "0"]) == 0

    out = capsys.readouterr()
    assert response_status == [200]
    assert '<meta http-equiv="refresh" content="60">' in response_bodies[0]
    assert bound_ports[0] != 0
    assert f"serving logs at: http://127.0.0.1:{bound_ports[0]}/" in out.out
    assert "serving to this machine only; pass --host 0.0.0.0" in out.out
    assert out.out.index("index: ") < out.out.index("serving logs at: ")


class _FakeHTTPServer:
    """Provide the server lifecycle without opening a sandboxed socket."""

    server_address = ("127.0.0.1", 18300)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.shutdown_calls = 0
        self.close_calls = 0

    def serve_forever(self) -> None:
        return None

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    def server_close(self) -> None:
        self.close_calls += 1


def test_serve_helpers_wildcard_open_and_prethread_interrupt_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = object.__new__(cli._QuietHTTPRequestHandler)
    handler.log_message("ignored %s", "request")
    with pytest.raises(KeyboardInterrupt):
        cli._raise_keyboard_interrupt(15, None)

    logs = tmp_path / "logs"
    logs.mkdir()
    html_dir = logs / "html"
    html_dir.mkdir()
    render_result = cli._DirectoryRenderResult(html_dir, html_dir / "index.html")
    args = cli.build_parser().parse_args(
        ["view", str(logs), "--serve", "--host", "0.0.0.0", "--port", "0", "--open"]
    )
    opened: list[str] = []
    monkeypatch.setattr(cli, "ThreadingHTTPServer", _FakeHTTPServer)
    monkeypatch.setattr(
        cli, "_serve_sleep", lambda _seconds: (_ for _ in ()).throw(KeyboardInterrupt)
    )
    monkeypatch.setattr(
        cli,
        "_open_browser",
        lambda uri, _display: opened.append(uri),
    )

    assert cli._serve_view_directory(args, logs, render_result) == 0
    assert opened == ["http://127.0.0.1:18300/"]

    class _InterruptedThread:
        """Interrupt before serve_forever starts to exercise safe shutdown."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def start(self) -> None:
            raise KeyboardInterrupt

    args.host = "127.0.0.1"
    args.open = False
    monkeypatch.setattr(threading, "Thread", _InterruptedThread)
    assert cli._serve_view_directory(args, logs, render_result) == 0


def test_serve_rerender_warning_path_without_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "run.live.json").write_text("live", encoding="utf-8")
    html_dir = logs / "html"
    html_dir.mkdir()
    render_result = cli._DirectoryRenderResult(html_dir, html_dir / "index.html")
    args = cli.build_parser().parse_args(["view", str(logs), "--serve", "--port", "0"])
    args.host = "127.0.0.1"
    ticks = 0

    def tick(_seconds: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "ThreadingHTTPServer", _FakeHTTPServer)
    monkeypatch.setattr(cli, "_serve_sleep", tick)
    monkeypatch.setattr(
        cli,
        "_render_view_directory",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("changing")),
    )

    assert cli._serve_view_directory(args, logs, render_result) == 0
    assert "warning: re-render failed: changing" in capsys.readouterr().err


def test_view_serve_fast_live_and_disappearance_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    html_dir = logs / "html"
    html_dir.mkdir()
    render_result = cli._DirectoryRenderResult(html_dir, html_dir / "index.html")
    args = cli.build_parser().parse_args(["view", str(logs), "--serve", "--port", "0"])
    args.host = "127.0.0.1"
    passes: list[int | None] = []
    caches: list[dict[Path, Any]] = []
    ticks = 0
    live_path = logs / "turns.live.json"

    def tick(seconds: float) -> None:
        nonlocal ticks
        assert seconds == 2
        ticks += 1
        if ticks == 1:
            live_path.write_text("live", encoding="utf-8")
        elif ticks == 2:
            live_path.unlink()
        else:
            raise KeyboardInterrupt

    def record_pass(
        _args: Any,
        _log_dir: Path,
        *,
        force: bool,
        quiet: bool,
        refresh_seconds: int | None,
        entry_cache: dict[Path, Any],
    ) -> cli._DirectoryRenderResult:
        assert not force and quiet
        passes.append(refresh_seconds)
        caches.append(entry_cache)
        return render_result

    monkeypatch.setattr(cli, "ThreadingHTTPServer", _FakeHTTPServer)
    monkeypatch.setattr(cli, "_serve_sleep", tick)
    monkeypatch.setattr(cli, "_render_view_directory", record_pass)

    assert cli._serve_view_directory(args, logs, render_result) == 0
    assert passes == [2, 60]
    # One dictionary for the life of the loop, or no pass could reuse a row.
    assert caches[0] == {} and caches[0] is caches[1]


def test_view_serve_preserves_sixty_second_idle_cadence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    html_dir = logs / "html"
    html_dir.mkdir()
    render_result = cli._DirectoryRenderResult(html_dir, html_dir / "index.html")
    args = cli.build_parser().parse_args(["view", str(logs), "--serve", "--port", "0"])
    args.host = "127.0.0.1"
    ticks = 0
    passes: list[int | None] = []

    def tick(seconds: float) -> None:
        nonlocal ticks
        assert seconds == 2
        ticks += 1
        if ticks == 31:
            raise KeyboardInterrupt

    def record_pass(
        _args: Any,
        _log_dir: Path,
        *,
        force: bool,
        quiet: bool,
        refresh_seconds: int | None,
        entry_cache: dict[Path, Any],
    ) -> cli._DirectoryRenderResult:
        del force, quiet, entry_cache
        passes.append(refresh_seconds)
        return render_result

    monkeypatch.setattr(cli, "ThreadingHTTPServer", _FakeHTTPServer)
    monkeypatch.setattr(cli, "_serve_sleep", tick)
    monkeypatch.setattr(cli, "_render_view_directory", record_pass)

    assert cli._serve_view_directory(args, logs, render_result) == 0
    assert ticks == 31
    assert passes == [60]


@pytest.mark.parametrize(
    "rerender_error",
    [
        RuntimeError("directory changing"),
        SystemExit("no logs left"),
    ],
)
def test_view_serve_rerender_failure_warns_and_continues(
    rerender_error: BaseException,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-07-30T12:00:00Z", status="started"),
        logs,
        "run.live.json",
    )
    bound_ports: list[int] = []
    sleep_calls = 0
    quiet_calls = 0
    pass_force_values: list[bool] = []
    render_directory = cli._render_view_directory
    display_urls = cli._serve_display_urls

    def record_display_urls(bind_host: str, port: int) -> tuple[str, ...]:
        bound_ports.append(port)
        return display_urls(bind_host, port)

    def flaky_render(
        args: Any,
        log_dir: Path,
        *,
        force: bool,
        quiet: bool,
        refresh_seconds: int | None,
        entry_cache: dict[Path, Any] | None = None,
    ) -> cli._DirectoryRenderResult:
        nonlocal quiet_calls
        pass_force_values.append(force)
        if quiet:
            quiet_calls += 1
            if quiet_calls == 1:
                raise rerender_error
        return render_directory(
            args,
            log_dir,
            force=force,
            quiet=quiet,
            refresh_seconds=refresh_seconds,
            entry_cache=entry_cache,
        )

    def advance_loop(_seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 2:
            url = f"http://127.0.0.1:{bound_ports[0]}/index.html"
            with urllib.request.urlopen(url, timeout=2) as response:
                assert response.status == 200
        elif sleep_calls == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_serve_display_urls", record_display_urls)
    monkeypatch.setattr(cli, "_render_view_directory", flaky_render)
    monkeypatch.setattr(cli, "_serve_sleep", advance_loop)

    assert main(["view", str(logs), "--serve", "--port", "0", "--force"]) == 0

    out = capsys.readouterr()
    assert f"warning: re-render failed: {rerender_error}" in out.err
    assert quiet_calls == 2
    assert pass_force_values == [True, False, False]
    assert out.out.count("index: ") == 1


def test_view_serve_keyboard_interrupt_mid_render_exits_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(
        _directory_view_log(created="2026-07-30T12:00:00Z", status="started"),
        logs,
        "run.live.json",
    )
    render_directory = cli._render_view_directory

    def interrupted_render(
        args: Any,
        log_dir: Path,
        *,
        force: bool,
        quiet: bool,
        refresh_seconds: int | None,
        entry_cache: dict[Path, Any] | None = None,
    ) -> cli._DirectoryRenderResult:
        if quiet:
            raise KeyboardInterrupt
        return render_directory(
            args,
            log_dir,
            force=force,
            quiet=quiet,
            refresh_seconds=refresh_seconds,
            entry_cache=entry_cache,
        )

    monkeypatch.setattr(cli, "_render_view_directory", interrupted_render)
    monkeypatch.setattr(cli, "_serve_sleep", lambda _seconds: None)

    assert main(["view", str(logs), "--serve", "--port", "0"]) == 0

    out = capsys.readouterr()
    assert "re-render failed" not in out.err


def test_view_serve_interrupt_before_thread_start_skips_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")

    class InterruptedThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            return None

        def start(self) -> None:
            # Interrupt delivered before serve_forever ever runs: shutdown()
            # must be skipped or this test hangs forever.
            raise KeyboardInterrupt

    monkeypatch.setattr(threading, "Thread", InterruptedThread)

    assert main(["view", str(logs), "--serve", "--port", "0"]) == 0


def test_view_serve_localhost_bind_prints_loopback_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")

    def interrupt(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_serve_sleep", interrupt)

    assert main(["view", str(logs), "--serve", "--port", "0", "--host", "localhost"]) == 0

    out = capsys.readouterr()
    assert "serving to this machine only" in out.out
    assert "serving to your network" not in out.out


def test_view_serve_wildcard_prints_hostname_localhost_and_exposure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    bound_ports: list[int] = []
    display_urls = cli._serve_display_urls

    def record_display_urls(bind_host: str, port: int) -> tuple[str, ...]:
        bound_ports.append(port)
        return display_urls(bind_host, port)

    monkeypatch.setattr("socket.gethostname", lambda: "robot-host")
    monkeypatch.setattr(cli, "_serve_display_urls", record_display_urls)

    def stop_server(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_serve_sleep", stop_server)

    result = main(["view", str(logs), "--serve", "--host", "0.0.0.0", "--port", "0"])

    assert result == 0

    out = capsys.readouterr().out
    assert f"serving logs at: http://robot-host:{bound_ports[0]}/" in out
    assert f"http://localhost:{bound_ports[0]}/" in out
    assert "serving to your network: anyone who can reach this machine can view these logs" in out


def test_view_serve_url_helpers_follow_bind_address_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cli._serve_display_urls("127.0.0.1", 8300) == ("http://127.0.0.1:8300/",)
    monkeypatch.setattr("socket.gethostname", lambda: "robot-host")
    assert cli._serve_display_urls("0.0.0.0", 8300) == (
        "http://robot-host:8300/",
        "http://localhost:8300/",
    )
    assert cli._serve_open_url("127.0.0.1", 8300) == "http://127.0.0.1:8300/"
    assert cli._serve_open_url("0.0.0.0", 8300) == "http://127.0.0.1:8300/"
    assert cli._serve_open_url("192.0.2.10", 8300) == "http://192.0.2.10:8300/"


def test_view_serve_sigterm_handler_is_scoped_to_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    original_handler = signal.getsignal(signal.SIGTERM)
    serving_handlers: list[object] = []

    def record_handler_and_stop(_seconds: float) -> None:
        serving_handlers.append(signal.getsignal(signal.SIGTERM))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_serve_sleep", record_handler_and_stop)

    assert main(["view", str(logs), "--serve", "--port", "0"]) == 0

    assert serving_handlers == [cli._raise_keyboard_interrupt]
    assert signal.getsignal(signal.SIGTERM) == original_handler
    with pytest.raises(KeyboardInterrupt):
        cli._raise_keyboard_interrupt(signal.SIGTERM, None)


def test_view_serve_bind_failure_is_clean_system_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")

    def fail_to_bind(_address: tuple[str, int], _handler: object) -> None:
        raise OSError("address already in use")

    monkeypatch.setattr(cli, "ThreadingHTTPServer", fail_to_bind)

    with pytest.raises(SystemExit, match="address already in use"):
        main(["view", str(logs), "--serve"])


def test_view_serve_open_url_rules_and_loopback_browser_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_log(_directory_view_log(created="2026-07-30T12:00:00Z"), logs, "run.json")
    opened: list[str] = []

    def open_browser(uri: str) -> bool:
        opened.append(uri)
        return True

    monkeypatch.setattr("webbrowser.open", open_browser)

    def stop_server(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_serve_sleep", stop_server)

    assert main(["view", str(logs), "--serve", "--port", "0", "--open"]) == 0

    assert len(opened) == 1
    assert opened[0].startswith("http://127.0.0.1:")
    assert opened[0].endswith("/")


def test_run_outcome_shows_timeout_without_a_count(
    _hermetic_defaults: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = scripted\n"
        "embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "max_steps = 3\n",
    )

    assert main(["reach the cube", "--log-dir", str(tmp_path / "logs")]) == 0

    out = capsys.readouterr().out
    assert "run status: completed" in out
    assert "outcome: hit step limit" in out


def test_run_outcome_groups_counts_and_orders_by_count_then_phrase(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Insertion order (max_steps first) differs from the required order, so
    # this fails if the count-descending sort is dropped.
    log = _step_limit_log(reasons=("max_steps", "success", "success"))

    assert _run_with_synthesized_log(log, monkeypatch, tmp_path) == 0

    assert "outcome: 2 succeeded, 1 hit step limit" in capsys.readouterr().out


def test_run_outcome_breaks_count_ties_alphabetically_by_phrase(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Insertion order ("succeeded" first) differs from alphabetical order, so
    # this fails if the tie-break is dropped.
    log = _step_limit_log(reasons=("success", "max_steps"))

    assert _run_with_synthesized_log(log, monkeypatch, tmp_path) == 0

    assert "outcome: 1 hit step limit, 1 succeeded" in capsys.readouterr().out


def test_inspect_renders_null_metric_from_sanitized_non_finite_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression for #253: json_log.py writes inf/nan metrics as JSON null
    so the log stays RFC 8259 valid; `inspect` must tolerate that null."""
    log = _step_limit_log(reasons=("success",))
    log = dataclasses.replace(
        log,
        results=dataclasses.replace(log.results, metrics={"min_distance_to_goal": None}),
    )
    path = _write_log(log, tmp_path, "null-metric.json")

    assert main(["inspect", str(path)]) == 0

    assert "min_distance_to_goal: n/a" in capsys.readouterr().out


def test_inspect_outcome_maps_give_up_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(reasons=("give_up",)), tmp_path, "give-up.json")

    assert main(["inspect", str(path)]) == 0

    assert "outcome:     gave up" in capsys.readouterr().out


def test_run_outcome_keeps_errored_trial_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log(reasons=(None,))
    scene = dataclasses.replace(
        log.samples[0], status="error", error="PolicyError: policy exploded"
    )
    log = dataclasses.replace(
        log,
        status="error",
        results=dataclasses.replace(log.results, errored_trials=1),
        samples=(scene,),
        error="all 1 trial(s) errored; nothing was scored",
    )

    assert _run_with_synthesized_log(log, monkeypatch, tmp_path) == 1

    out = capsys.readouterr().out
    assert "outcome: no reason recorded" in out
    assert "[error] s0: PolicyError: policy exploded" in out
    assert "trials: 1 (1 errored)" in out


def test_unmapped_outcome_degrades_lone_surrogate_in_run_and_inspect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log(reasons=("bad \ud800 reason",))

    assert _run_with_synthesized_log(log, monkeypatch, tmp_path / "run") == 0
    run_out = capsys.readouterr().out
    assert "\ud800" not in run_out
    # encode(errors="replace") substitutes ASCII "?" on the encode side.
    assert "outcome: bad ? reason" in run_out

    path = _write_log(log, tmp_path, "hostile-reason.json")
    assert main(["inspect", str(path)]) == 0
    inspect_out = capsys.readouterr().out
    assert "\ud800" not in inspect_out
    assert "outcome:     bad ? reason" in inspect_out


def test_outcome_is_omitted_without_recorded_reasons_in_run_and_inspect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _transcript_log()

    assert _run_with_synthesized_log(log, monkeypatch, tmp_path / "run") == 0
    assert "outcome:" not in capsys.readouterr().out

    path = _write_log(log, tmp_path, "old-log.json")
    assert main(["inspect", str(path)]) == 0
    assert "outcome:" not in capsys.readouterr().out


def test_inspect_cancelled_status_and_singular_no_reason_outcome_are_aligned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _step_limit_log(reasons=(None,))
    scene = dataclasses.replace(log.samples[0], status="cancelled")
    log = dataclasses.replace(log, status="cancelled", samples=(scene,))
    path = _write_log(log, tmp_path, "cancelled.json")

    assert main(["inspect", str(path)]) == 1

    out = capsys.readouterr().out
    assert "run status:  cancelled\n" in out
    assert "outcome:     no reason recorded\n" in out


def test_inspect_started_status_uses_raw_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = dataclasses.replace(_step_limit_log(reasons=("done",)), status="started")
    path = _write_log(log, tmp_path, "started.json")

    assert main(["inspect", str(path)]) == 1

    assert "run status:  running" in capsys.readouterr().out


def test_inspect_outcome_coerces_non_string_hand_edited_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _step_limit_log(reasons=("success", "success", "success")).to_dict()
    data["samples"][0]["termination_reasons"] = [3, True, ["nested"]]
    path = tmp_path / "non-string-reasons.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert main(["inspect", str(path)]) == 0

    assert "outcome:     1 3, 1 True, 1 ['nested']" in capsys.readouterr().out


def test_inspect_outcome_folds_empty_reason_into_no_reason_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(reasons=("",)), tmp_path, "empty-reason.json")

    assert main(["inspect", str(path)]) == 0

    assert "outcome:     no reason recorded" in capsys.readouterr().out


def test_inspect_outcome_merges_phrase_collision_and_uses_degraded_print(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_log(_step_limit_log(reasons=("give_up", "gave up")), tmp_path, "collision.json")
    degraded_lines: list[str] = []
    original_print_degraded = cli._print_degraded

    def record_degraded(line: str) -> None:
        degraded_lines.append(line)
        original_print_degraded(line)

    monkeypatch.setattr(cli, "_print_degraded", record_degraded)

    assert main(["inspect", str(path)]) == 0

    assert "outcome:     2 gave up" in capsys.readouterr().out
    assert "outcome:     2 gave up" in degraded_lines


def test_inspect_transcript_renders_chat_and_unknown_shapes_after_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "transcripts.json"
    path.write_text(json.dumps(_transcript_log().to_dict()), encoding="utf-8")

    assert main(["inspect", str(path), "--transcript"]) == 0

    out = capsys.readouterr().out
    assert out.index("policy transcripts:") > out.index("[success] s0")
    assert "scene s0, trial 0:" in out
    assert "user: look at the workspace\n[image]" in out
    assert '-> move_by({"dx": 0.1})' in out
    assert "moved 2 steps" in out
    assert '  "custom": [' in out


def test_inspect_transcript_keeps_error_status_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "error.json"
    path.write_text(json.dumps(_transcript_log(status="error").to_dict()), encoding="utf-8")
    assert main(["inspect", str(path), "--transcript"]) == 1
    assert "policy transcripts:" in capsys.readouterr().out


def test_inspect_transcript_reports_when_none_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "none.json"
    path.write_text(json.dumps(_step_limit_log(reasons=("success",)).to_dict()), encoding="utf-8")
    assert main(["inspect", str(path), "--transcript"]) == 0
    assert "no policy transcripts recorded" in capsys.readouterr().out


def test_plain_inspect_mentions_recorded_policy_transcripts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "transcripts.json"
    path.write_text(json.dumps(_transcript_log().to_dict()), encoding="utf-8")
    assert main(["inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "policy transcripts: recorded (--transcript to print)" in out
    assert f"hint: HTML viewer: inspect-robots view {path}" in out
    assert "scene s0, trial 0:" not in out


def test_inspect_wire_table_reports_attempts_images_and_new_blob_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sha = "a" * 64
    missing_sha = "c" * 64
    reference = f"data:image/png;base64,$blob:{sha}"
    rows: list[dict[str, object]] = [
        {
            "call": 0,
            "attempt": 0,
            "endpoint": "/chat/completions",
            "duration_s": 0.1251,
            "status": 429,
            "request": {
                "messages": [{"content": [reference, reference, f"$blob:{missing_sha}", 3]}]
            },
            "response": {"error": "retry"},
        },
        {
            "call": 0,
            "attempt": 1,
            "endpoint": "/chat/completions",
            "duration_s": True,
            "status": None,
            "request": {"messages": [{"content": reference}]},
            "response": None,
        },
    ]
    path, blob_dir = _write_wire_log(tmp_path, (rows,))
    blob_dir.mkdir(parents=True)
    (blob_dir / f"{sha}.png").write_bytes(b"blob")

    assert main(["inspect", str(path), "--wire"]) == 0

    out = capsys.readouterr().out
    assert "wire calls:" in out
    assert "trial  call  attempt  endpoint  status  duration  images  new blob bytes" in out
    assert "s0-e0  0  0  /chat/completions  429  0.125s  3  4" in out
    assert "s0-e0  0  1  /chat/completions  -  -  1  0" in out


def test_inspect_wire_call_dumps_every_retry_with_symbolic_blobs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sha = "b" * 64
    rows: list[dict[str, object]] = [
        {
            "call": 3,
            "attempt": attempt,
            "endpoint": "/responses",
            "duration_s": 0.2,
            "status": status,
            "request": {"input": [{"image_url": f"$blob:{sha}"}]},
            "response": response,
        }
        for attempt, status, response in (
            (0, 500, {"error": "retry"}),
            (1, 200, "raw response"),
        )
    ]
    rows[0]["error"] = "temporary transport detail"
    path, _ = _write_wire_log(tmp_path, (rows,))

    assert main(["inspect", str(path), "--wire", "3"]) == 0

    out = capsys.readouterr().out
    assert "wire trial s0-e0, call 3:" in out
    assert out.count("attempt ") == 2
    assert f"$blob:{sha}" in out
    assert '"error": "retry"' in out
    assert '"raw response"' in out
    assert "endpoint: /responses" in out
    assert "status: 500" in out
    assert "error: temporary transport detail" in out


def test_inspect_wire_call_requires_trial_for_multiple_captures(
    tmp_path: Path,
) -> None:
    row = {
        "call": 0,
        "attempt": 0,
        "endpoint": "/messages",
        "duration_s": 0.1,
        "status": 200,
        "request": {},
        "response": {},
    }
    path, _ = _write_wire_log(tmp_path, ([row], [row]))

    with pytest.raises(
        SystemExit,
        match=r"--trial is required.*available trials: s0-e0, s0-e1",
    ):
        main(["inspect", str(path), "--wire", "0"])


def test_inspect_wire_trial_selects_one_capture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = {
        "call": 0,
        "attempt": 0,
        "endpoint": "/first",
        "duration_s": 0.1,
        "status": 200,
        "request": {},
        "response": {},
    }
    second = {**first, "endpoint": "/second"}
    path, _ = _write_wire_log(tmp_path, ([first], [second]))

    assert main(["inspect", str(path), "--wire", "0", "--trial", "s0-e1"]) == 0

    out = capsys.readouterr().out
    assert "wire trial s0-e1, call 0:" in out
    assert "/first" not in out


def test_inspect_wire_missing_capture_is_non_error_for_table_and_error_for_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(reasons=("success",)), tmp_path, "none-wire.json")

    assert main(["inspect", str(path), "--wire"]) == 0
    assert "no wire capture recorded" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="no wire capture recorded"):
        main(["inspect", str(path), "--wire", "0"])


def test_inspect_wire_hostile_pointer_is_treated_as_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = _write_wire_log(tmp_path, ([],), pointer_override="../outside/calls.jsonl")

    assert main(["inspect", str(path), "--wire"]) == 0
    assert "no wire capture recorded" in capsys.readouterr().out


def test_inspect_wire_keeps_rows_before_a_torn_tail_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    row = {"call": 0, "attempt": 0, "endpoint": "/chat/completions", "status": 200}
    path, _ = _write_wire_log(tmp_path, ([row],))
    calls_path = tmp_path / "wire/run/s0-e0/calls.jsonl"
    with calls_path.open("a", encoding="utf-8") as handle:
        handle.write('{"call": 1, "attempt": 0, "sta')

    assert main(["inspect", str(path), "--wire"]) == 0
    out = capsys.readouterr().out
    assert "/chat/completions" in out


def test_inspect_wire_shallow_pointer_is_treated_as_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "calls.jsonl").write_text('{"call": 0}\n', encoding="utf-8")
    path, _ = _write_wire_log(tmp_path, ([],), pointer_override="calls.jsonl")

    assert main(["inspect", str(path), "--wire"]) == 0
    assert "no wire capture recorded" in capsys.readouterr().out


def test_inspect_wire_guides_invalid_trial_call_and_trial_without_dump(
    tmp_path: Path,
) -> None:
    row = {
        "call": 1,
        "attempt": 0,
        "endpoint": "/responses",
        "duration_s": 0.1,
        "status": 200,
        "request": {},
        "response": {},
    }
    path, _ = _write_wire_log(tmp_path, ([row],))

    with pytest.raises(SystemExit, match=r"wire trial 'missing' not found.*s0-e0"):
        main(["inspect", str(path), "--wire", "1", "--trial", "missing"])
    with pytest.raises(SystemExit, match="wire call 2 not found in trial s0-e0"):
        main(["inspect", str(path), "--wire", "2"])
    with pytest.raises(SystemExit, match="--trial requires an integer --wire CALL"):
        main(["inspect", str(path), "--wire", "--trial", "s0-e0"])
    with pytest.raises(SystemExit, match="--trial requires --wire CALL"):
        main(["inspect", str(path), "--trial", "s0-e0"])


@pytest.mark.parametrize("contents", [None, "", "[]\n", "{\n"])
def test_inspect_wire_unreadable_or_invalid_sidecars_are_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    contents: str | None,
) -> None:
    path, _ = _write_wire_log(tmp_path, ([{}],))
    calls_path = tmp_path / "wire" / "run" / "s0-e0" / "calls.jsonl"
    if contents is None:
        calls_path.unlink()
    else:
        calls_path.write_text(contents, encoding="utf-8")

    assert main(["inspect", str(path), "--wire"]) == 0
    assert "no wire capture recorded" in capsys.readouterr().out


def test_run_summary_adds_agent_conversation_hint_when_recorded(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli._print_run_summary(_transcript_log(), "run.json", is_adhoc=False)
    out = capsys.readouterr().out
    assert "hint: inspect it with: inspect-robots inspect run.json" in out
    assert "hint: HTML viewer: inspect-robots view run.json" in out
    assert "hint: agent conversation: inspect-robots inspect run.json --transcript" in out


def test_run_summary_shows_cancelled_scene_detail(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _transcript_log(status="cancelled")
    cancelled_scene = dataclasses.replace(
        log.samples[0], status="cancelled", error="cancelled by user"
    )
    log = dataclasses.replace(log, samples=(cancelled_scene,))

    cli._print_run_summary(log, "run.json", is_adhoc=False)

    assert "[cancelled] s0: cancelled by user" in capsys.readouterr().out


def test_run_summary_formats_none_metric_as_na(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _transcript_log()
    log = dataclasses.replace(
        log,
        results=dataclasses.replace(log.results, metrics={"custom_metric": None}),
    )
    cli._print_run_summary(log, "run.json", is_adhoc=False)
    out = capsys.readouterr().out
    assert "custom_metric: n/a" in out


def test_transcript_rendering_degrades_lone_surrogates_instead_of_crashing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A hostile/buggy model server can emit lone UTF-16 surrogates; they
    # survive the log's JSON round-trip (ensure_ascii escapes them on disk)
    # and must degrade at print time, not crash the forensic reader.
    log = _transcript_log()
    hostile = dataclasses.replace(
        log.samples[0],
        policy_transcripts=([{"role": "assistant", "content": "bad \ud800 data"}],),
        epochs=({},),
    )
    path = tmp_path / "hostile.json"
    path.write_text(
        json.dumps(dataclasses.replace(log, samples=(hostile,)).to_dict()), encoding="utf-8"
    )

    assert main(["inspect", str(path), "--transcript"]) == 0

    out = capsys.readouterr().out
    assert "\ud800" not in out
    assert "bad � data" in out or "bad ? data" in out


def test_inspect_shows_shared_instruction_in_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two scenes with the same instruction collapse to ONE header line: the
    # collapse is by value equality across scenes, not by scene count.
    log = _step_limit_log(reasons=("success",))
    first = dataclasses.replace(log.samples[0], instruction="wipe the table")
    second = dataclasses.replace(first, scene_id="s1")
    path = tmp_path / "shared.json"
    path.write_text(
        json.dumps(dataclasses.replace(log, samples=(first, second)).to_dict()),
        encoding="utf-8",
    )

    assert main(["inspect", str(path)]) == 0

    out = capsys.readouterr().out
    assert "instruction: wipe the table\n" in out
    # Run-level identity: directly under the task line, not repeated per scene.
    assert out.index("task:") < out.index("instruction:") < out.index("policy:")
    assert "      instruction:" not in out
    assert out.count("instruction:") == 1


def test_inspect_shows_differing_instructions_per_scene(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _step_limit_log(reasons=("success",))
    first = dataclasses.replace(log.samples[0], instruction="fold the towel")
    second = dataclasses.replace(log.samples[0], scene_id="s1", instruction="stack the cups")
    third = dataclasses.replace(log.samples[0], scene_id="s2")
    path = tmp_path / "differing.json"
    path.write_text(
        json.dumps(dataclasses.replace(log, samples=(first, second, third)).to_dict()),
        encoding="utf-8",
    )

    assert main(["inspect", str(path)]) == 0

    out = capsys.readouterr().out
    assert "      instruction: fold the towel\n" in out
    assert "      instruction: stack the cups\n" in out
    assert out.index("[success] s0") < out.index("      instruction:") < out.index("[success] s1")
    # No shared header line, and the instruction-less scene prints no sub-line.
    assert out.index("instruction:") > out.index("scenes:")
    assert out.count("instruction:") == 2


@pytest.mark.parametrize("instruction", [None, ""])
def test_inspect_stays_silent_without_a_real_instruction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], instruction: str | None
) -> None:
    # Logs written before SceneResult.instruction existed (None) and empty
    # strings must render exactly as today: no blank-value header line.
    log = _step_limit_log(reasons=("success",))
    scene = dataclasses.replace(log.samples[0], instruction=instruction)
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(dataclasses.replace(log, samples=(scene,)).to_dict()), encoding="utf-8"
    )
    assert main(["inspect", str(path)]) == 0
    assert "instruction:" not in capsys.readouterr().out


def test_inspect_degrades_lone_surrogates_in_instructions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Instructions are foreign text and survive the JSON round-trip; a lone
    # UTF-16 surrogate must degrade at print time, not crash the reader.
    log = _step_limit_log(reasons=("success",))
    scene = dataclasses.replace(log.samples[0], instruction="wipe \ud800 the table")
    path = tmp_path / "hostile.json"
    path.write_text(
        json.dumps(dataclasses.replace(log, samples=(scene,)).to_dict()), encoding="utf-8"
    )

    assert main(["inspect", str(path)]) == 0

    out = capsys.readouterr().out
    assert "\ud800" not in out
    assert "wipe � the table" in out or "wipe ? the table" in out


def test_transcript_empty_list_falls_back_to_json_rendering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # all() is vacuously true on [], which must not classify as a chat
    # transcript: the JSON fallback at least prints the empty list.
    log = _transcript_log()
    empty = dataclasses.replace(log.samples[0], policy_transcripts=([],), epochs=({},))
    path = tmp_path / "empty.json"
    path.write_text(
        json.dumps(dataclasses.replace(log, samples=(empty,)).to_dict()), encoding="utf-8"
    )
    assert main(["inspect", str(path), "--transcript"]) == 0
    assert "    []" in capsys.readouterr().out


def test_chat_renderer_tolerates_malformed_tool_call_entries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli._render_chat_transcript(
        [
            "not a message",
            {
                "role": "assistant",
                "tool_calls": [
                    "not a call",
                    {"function": "not a function"},
                    {"function": {"name": "move", "arguments": {"dx": 1}}},
                ],
            },
        ]
    )
    assert '-> move({"dx": 1})' in capsys.readouterr().out


@pytest.mark.parametrize(
    ("control_hz", "parenthetical"),
    [
        (10.0, " (max_steps=1200, ~120s at 10 Hz)"),
        (None, " (max_steps=1200)"),
        (0, " (max_steps=1200)"),
        # bool is an int subclass; a hand-edited log must not print "at 1 Hz".
        (True, " (max_steps=1200)"),
    ],
)
def test_run_summary_surfaces_step_limit_for_adhoc_runs(
    control_hz: object,
    parenthetical: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli._print_run_summary(_step_limit_log(control_hz=control_hz), "run.json", is_adhoc=True)
    out = capsys.readouterr().out
    note = f"note: 1/1 trials hit the step limit before terminating{parenthetical}"
    assert note in out
    assert out.index(note) < out.index("success_at_end")
    assert ("hint: raise it with --max-steps N or: inspect-robots config set max_steps N") in out


def test_run_summary_uses_registered_task_hint(capsys: pytest.CaptureFixture[str]) -> None:
    cli._print_run_summary(_step_limit_log(task="registered-task"), "run.json", is_adhoc=False)
    out = capsys.readouterr().out
    assert "hint: task 'registered-task' defines its own max_steps" in out
    assert "--max-steps N" not in out


def test_run_summary_surfaces_seconds_horizon_for_registered_task(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log(task="timed-task", max_seconds=120.0, control_hz=10.0)
    cli._print_run_summary(log, "run.json", is_adhoc=False)
    out = capsys.readouterr().out
    assert "(max_seconds=120, resolved max_steps=1200 at 10 Hz)" in out
    assert "hint: task 'timed-task' defines its own max_seconds" in out


def test_run_summary_surfaces_seconds_horizon_without_logged_control_rate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log(task="timed-task", max_seconds=120.0, control_hz=None)
    cli._print_run_summary(log, "run.json", is_adhoc=False)
    out = capsys.readouterr().out
    assert "(max_seconds=120, resolved max_steps=1200)" in out
    assert "resolved max_steps=1200 at" not in out


def test_seconds_horizon_text_tolerates_missing_rate_and_malformed_limits() -> None:
    assert (
        cli._seconds_horizon_text(_step_limit_log(max_seconds=120.0, control_hz=None))
        == "120s -> 1200 steps"
    )
    assert cli._seconds_horizon_text(_step_limit_log(max_seconds=0.0)) is None
    assert cli._seconds_horizon_text(_step_limit_log(max_seconds=120.0, max_steps=None)) is None


def test_run_summary_omits_step_limit_note_without_truncation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli._print_run_summary(_step_limit_log(reasons=("success",)), "run.json", is_adhoc=True)
    out = capsys.readouterr().out
    assert "step limit" not in out
    assert "raise it" not in out


def test_run_summary_omits_parenthetical_without_horizon(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli._print_run_summary(_step_limit_log(max_steps=None), "run.json", is_adhoc=True)
    out = capsys.readouterr().out
    assert "note: 1/1 trials hit the step limit before terminating\n" in out
    assert "max_steps=None" not in out


def test_inspect_surfaces_step_limit_note_hint_and_scene_marker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _step_limit_log(reasons=("max_steps", "success"), control_hz=None)
    path = tmp_path / "timeout.json"
    path.write_text(json.dumps(log.to_dict()), encoding="utf-8")

    assert main(["inspect", str(path)]) == 0

    out = capsys.readouterr().out
    assert out.startswith(
        "note: 1/2 trials hit the step limit before terminating (max_steps=1200)\n"
    )
    assert "hint: raise it with --max-steps N" in out
    assert "[success] s0: (1/2 trials hit max_steps)" in out


def test_inspect_treats_auto_task_step_limit_as_adhoc(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(task="auto"), tmp_path, "auto.json")

    assert main(["inspect", str(path)]) == 0

    out = capsys.readouterr().out
    assert "hint: raise it with --max-steps N" in out
    assert "task 'auto' defines its own max_steps" not in out


def test_inspect_tolerates_non_numeric_max_steps_in_hand_edited_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # from_dict does no field validation, so a hand-edited log can carry a
    # string horizon; the note must degrade to no parenthetical, not crash.
    data = _step_limit_log().to_dict()
    data["eval"]["max_steps"] = "1200"
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert main(["inspect", str(path)]) == 0

    out = capsys.readouterr().out
    assert "note: 1/1 trials hit the step limit before terminating\n" in out
    assert "max_steps=1200" not in out


def test_inspect_prints_seconds_horizon(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_log(_step_limit_log(max_seconds=120.0, control_hz=10.0), tmp_path, "timed.json")
    assert main(["inspect", str(path)]) == 0
    assert "horizon:     120s -> 1200 steps at 10 Hz" in capsys.readouterr().out


def test_bare_instruction_runs_adhoc_task_from_env_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    log_dir = tmp_path / "logs"
    rc = main(["reach the cube", "--scorer", "success_at_end", "--log-dir", str(log_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert f"policy: scripted (from ${ENV_POLICY})" in out
    assert f"embodiment: cubepick (from ${ENV_EMBODIMENT})" in out
    log = _read_only_log(log_dir)
    assert log.eval.task == "adhoc"
    assert log.samples[0].instruction == "reach the cube"
    assert log.results.metrics["success_at_end"] == 1.0


def test_config_file_supplies_defaults_and_adhoc_settings(
    _hermetic_defaults: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = scripted\n"
        "embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "max_steps = 50\n"
        "[policy.args]\n"
        "chunk_size = 6\n",
    )
    log_dir = tmp_path / "logs"
    rc = main(["reach the cube", "--log-dir", str(log_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert f"policy: scripted (from {config})" in out
    log = _read_only_log(log_dir)
    assert log.samples[0].instruction == "reach the cube"
    # The config's scorer (not the "operator" fallback) actually scored the run.
    assert log.results.metrics == {"success_at_end": 1.0}
    # [policy.args] chunk_size=6 reached the policy constructor (recorded in
    # the log as the policy's action_horizon).
    assert log.eval.policy_config["action_horizon"] == 6


def test_config_max_steps_truncates_adhoc_run(
    _hermetic_defaults: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = scripted\n"
        "embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "max_steps = 3\n",
    )
    log_dir = tmp_path / "logs"
    rc = main(["reach the cube", "--log-dir", str(log_dir)])
    assert rc == 0  # truncation is not an error; the eval itself succeeded
    # Three steps cannot reach the cube: the config horizon (not the 300
    # fallback, which would succeed) governed the rollout.
    assert _read_only_log(log_dir).results.metrics["success_at_end"] == 0.0
    capsys.readouterr()


def test_cli_flags_beat_config_defaults_and_args(
    _hermetic_defaults: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = noop\n"
        "embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "[policy.args]\n"
        "chunk_size = 6\n",
    )
    log_dir = tmp_path / "logs"
    rc = main(
        [
            "run",
            "--instruction",
            "reach the cube",
            "--policy",
            "scripted",
            "-P",
            "chunk_size=4",
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc == 0
    assert "policy: scripted (--policy)" in capsys.readouterr().out
    # The -P flag's chunk_size=4 overrode the same-named [policy.args] key.
    assert _read_only_log(log_dir).eval.policy_config["action_horizon"] == 4


def test_config_args_do_not_leak_to_explicitly_selected_components(
    _hermetic_defaults: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Issue #44: the [*.args] sections belong to the configured defaults; before
    # the fix they followed *whatever* was selected, so a persisted rig arg
    # (rest_pose here) TypeErrored an unrelated --embodiment. Now the run is
    # green and each dropped section is noted on stderr.
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = noop\n"
        "embodiment = yam-arms\n"
        "scorer = success_at_end\n"
        "[policy.args]\n"
        "bogus_policy_knob = 1\n"
        "[embodiment.args]\n"
        "rest_pose = 0.5\n",
    )
    log_dir = tmp_path / "logs"
    rc = main(
        [
            "run",
            "--instruction",
            "reach the cube",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert "note: ignoring [policy.args] for 'scripted': they apply to 'noop'" in err
    assert "note: ignoring [embodiment.args] for 'cubepick': they apply to 'yam-arms'" in err
    assert _read_only_log(log_dir).results.metrics["success_at_end"] == 1.0


def test_config_args_apply_when_flag_names_the_configured_default(
    _hermetic_defaults: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Selecting the configured default *explicitly* must keep its args: a lab
    # operator typing --policy for the component the file already names cannot
    # silently lose the configured calibration (gate on name, not provenance).
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = scripted\n"
        "embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "[policy.args]\n"
        "chunk_size = 6\n",
    )
    log_dir = tmp_path / "logs"
    args = ["run", "--instruction", "reach the cube", "--policy", "scripted"]
    rc = main([*args, "--log-dir", str(log_dir)])
    assert rc == 0
    assert "note: ignoring" not in capsys.readouterr().err
    assert _read_only_log(log_dir).eval.policy_config["action_horizon"] == 6


def test_env_selected_component_does_not_inherit_config_args(
    _hermetic_defaults: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # An env var swaps the component name but the file's args stay owned by the
    # file's name — they must not follow the env-selected component.
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = noop\n"
        "embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "[policy.args]\n"
        "bogus_policy_knob = 1\n",
    )
    monkeypatch.setenv(ENV_POLICY, "scripted")
    log_dir = tmp_path / "logs"
    rc = main(["run", "--instruction", "reach the cube", "--log-dir", str(log_dir)])
    assert rc == 0
    assert "note: ignoring [policy.args] for 'scripted': they apply to 'noop'" in (
        capsys.readouterr().err
    )


def test_mistyped_subcommand_never_starts_a_rollout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Even with defaults fully configured, a single-token typo (no interior
    # whitespace) and a whitespace-padded subcommand both error out.
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    for argv in (["isnpect"], ["runs"], [" list "]):
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2  # argparse invalid-choice, not a run
    capsys.readouterr()


def test_run_requires_exactly_one_of_task_or_instruction() -> None:
    with pytest.raises(SystemExit, match="not both"):
        main(["run", "--task", "cubepick-reach", "--instruction", "reach it"])
    with pytest.raises(SystemExit, match="--task name or an --instruction"):
        main(["run", "--policy", "scripted", "--embodiment", "cubepick"])


@pytest.mark.parametrize(
    "modes",
    [
        ["--task", "cubepick-reach", "--auto-task"],
        ["--instruction", "reach it", "--auto-task"],
    ],
)
def test_auto_task_is_mutually_exclusive_with_other_task_modes(modes: list[str]) -> None:
    with pytest.raises(SystemExit, match="exactly one"):
        main(["run", *modes])


def test_auto_task_specific_args_require_auto_mode() -> None:
    with pytest.raises(SystemExit, match="-A requires --auto-task"):
        main(["run", "--instruction", "reach it", "-A", "model=vision"])


def test_task_constructor_args_are_invalid_with_auto_task() -> None:
    with pytest.raises(SystemExit, match=r"-T.*--auto-task"):
        main(["run", "--auto-task", "-T", "num_scenes=1"])


def test_auto_task_full_run_prints_contract_forwards_args_and_persists_rubric(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots.taskgen
    from inspect_robots.scene import Scene

    calls: list[tuple[object, int | None, dict[str, Any]]] = []

    def fake_generate_scene(embodiment: object, *, seed: int | None = 0, **kwargs: Any) -> Scene:
        calls.append((embodiment, seed, kwargs))
        return Scene(
            id="auto-0",
            instruction="Reach the cube.",
            metadata={"rubric": "Touch the green cube.\nDo not move it off the table."},
        )

    monkeypatch.setattr(inspect_robots.taskgen, "generate_scene", fake_generate_scene)
    log_dir = tmp_path / "logs"

    result = main(
        [
            "run",
            "--auto-task",
            "-A",
            "model=vision-model",
            "-A",
            "max_cameras=2",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--seed",
            "17",
            "--epochs",
            "2",
            "--max-steps",
            "60",
            "--scorer",
            "success_at_end",
            "--no-prompt",
            "--log-dir",
            str(log_dir),
        ]
    )

    assert result == 0
    assert len(calls) == 1
    assert calls[0][1:] == (17, {"model": "vision-model", "max_cameras": 2})
    out = capsys.readouterr().out
    assert "auto task: Reach the cube.\n" in out
    assert "rubric:\n  Touch the green cube.\n  Do not move it off the table.\n" in out
    log = _read_only_log(log_dir)
    assert log.eval.task == "auto"
    assert log.eval.max_steps == 60
    assert log.results.total_trials == 2
    assert log.results.metrics["success_at_end"] == 1.0
    assert log.samples[0].instruction == "Reach the cube."
    assert log.samples[0].scene_metadata == {
        "rubric": "Touch the green cube.\nDo not move it off the table."
    }


def test_auto_task_uses_adhoc_scorer_and_step_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import inspect_robots.taskgen
    from inspect_robots.scene import Scene

    monkeypatch.setattr(
        inspect_robots.taskgen,
        "generate_scene",
        lambda embodiment, **kwargs: Scene(
            id="auto-0",
            instruction="Reach the cube.",
            metadata={"rubric": "Touch the cube."},
        ),
    )
    log_dir = tmp_path / "logs"

    assert (
        main(
            [
                "run",
                "--auto-task",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--no-prompt",
                "--log-dir",
                str(log_dir),
            ]
        )
        == 0
    )

    log = _read_only_log(log_dir)
    assert log.eval.max_steps == 300
    assert set(log.results.metrics) == {"operator"}


@pytest.mark.parametrize("failure", ["unknown", "config"])
def test_auto_task_generation_errors_exit_with_guidance(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    import inspect_robots.taskgen
    from inspect_robots.errors import ConfigError
    from inspect_robots.scene import Scene

    def fake_generate_scene(
        embodiment: object, *, seed: int | None = 0, model: str | None = None
    ) -> Scene:
        del embodiment, seed, model
        if failure == "config":
            raise ConfigError("injected generation failure\nfix: injected remedy")
        return Scene(id="unused", instruction="unused")

    monkeypatch.setattr(inspect_robots.taskgen, "generate_scene", fake_generate_scene)
    extra = ["-A", "unknown_key=value"] if failure == "unknown" else []

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "run",
                "--auto-task",
                *extra,
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--no-prompt",
            ]
        )

    message = str(exc_info.value)
    if failure == "unknown":
        # TypeError earns the CLI's guided wrapper naming both knobs.
        assert "invalid arguments for automatic task generation:" in message
        assert "unexpected keyword argument 'unknown_key'" in message
        assert "check [taskgen.args] and -A k=v" in message
    else:
        # ConfigError already carries its own fix: hint and exits verbatim,
        # mirroring _resolve_or_exit: no second, vaguer hint on top.
        assert "injected generation failure" in message
        assert "fix: injected remedy" in message
        assert "-A k=v" not in message


def _capture_generate_scene(
    monkeypatch: pytest.MonkeyPatch, captured: list[dict[str, Any]]
) -> None:
    """Route auto-task generation to a canned scene, recording the kwargs it got."""
    import inspect_robots.taskgen
    from inspect_robots.scene import Scene

    def fake_generate_scene(embodiment: object, *, seed: int | None = 0, **kwargs: Any) -> Scene:
        del embodiment, seed
        captured.append(kwargs)
        return Scene(id="auto-0", instruction="Reach.", metadata={"rubric": "Touch it."})

    monkeypatch.setattr(inspect_robots.taskgen, "generate_scene", fake_generate_scene)


def _run_auto_task(tmp_path: Path, extra: list[str]) -> int:
    return main(
        [
            "run",
            "--auto-task",
            *extra,
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--no-prompt",
            "--log-dir",
            str(tmp_path / "logs"),
        ]
    )


def test_taskgen_config_args_reach_generation_on_bare_auto_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _hermetic_defaults: Path
) -> None:
    """[taskgen.args] alone configures --auto-task: no -A flags needed."""
    _write_config(_hermetic_defaults, "[taskgen.args]\nmodel = cfg-model\nmax_cameras = 3\n")
    captured: list[dict[str, Any]] = []
    _capture_generate_scene(monkeypatch, captured)

    assert _run_auto_task(tmp_path, []) == 0
    assert captured == [{"model": "cfg-model", "max_cameras": 3}]


def test_explicit_auto_task_args_override_config_per_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _hermetic_defaults: Path
) -> None:
    """-A wins per key; unrelated [taskgen.args] keys still apply."""
    _write_config(_hermetic_defaults, "[taskgen.args]\nmodel = cfg-model\nmax_cameras = 3\n")
    captured: list[dict[str, Any]] = []
    _capture_generate_scene(monkeypatch, captured)

    assert _run_auto_task(tmp_path, ["-A", "model=cli-model"]) == 0
    assert captured == [{"model": "cli-model", "max_cameras": 3}]


def test_persisted_taskgen_seed_key_exits_with_guided_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _hermetic_defaults: Path
) -> None:
    """A [taskgen.args] seed key collides with the explicit kwarg and fails loudly (plan 0071)."""
    _write_config(_hermetic_defaults, "[taskgen.args]\nmodel = cfg-model\nseed = 5\n")
    captured: list[dict[str, Any]] = []
    _capture_generate_scene(monkeypatch, captured)

    with pytest.raises(SystemExit) as exc_info:
        _run_auto_task(tmp_path, [])
    message = str(exc_info.value)
    assert "invalid arguments for automatic task generation:" in message
    assert "check [taskgen.args] and -A k=v" in message
    assert captured == []


def test_task_run_ignores_taskgen_args_section(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _hermetic_defaults: Path
) -> None:
    """The section is inert outside --auto-task: a registered task run never reads it."""
    _write_config(_hermetic_defaults, "[taskgen.args]\nmodel = cfg-model\n")
    import inspect_robots.taskgen

    def explode(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("generate_scene must not run for a registered task")

    monkeypatch.setattr(inspect_robots.taskgen, "generate_scene", explode)

    assert (
        main(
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
                str(tmp_path / "logs"),
            ]
        )
        == 0
    )


def test_adhoc_only_flags_rejected_with_task() -> None:
    base = ["run", "--task", "cubepick-reach", "--policy", "scripted", "--embodiment", "cubepick"]
    with pytest.raises(SystemExit, match="--max-steps only applies"):
        main([*base, "--max-steps", "10"])
    with pytest.raises(SystemExit, match="--scorer only applies"):
        main([*base, "--scorer", "operator"])


@pytest.mark.parametrize("max_steps_value", ["0", "-5"])
def test_cli_run_zero_max_steps_exits_with_guided_error(max_steps_value: str) -> None:
    """--max-steps 0 / negative must produce a guided SystemExit, not a raw traceback (#248)."""
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "run",
                "--instruction",
                "wipe the table",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--max-steps",
                max_steps_value,
                "--no-prompt",
            ]
        )
    # Pin the whole message: the flag speaks in its own terms rather than
    # echoing Task's internal wording, so a regression to
    # "--max-steps: Task 'adhoc': max_steps must be >= 1" fails here.
    assert str(excinfo.value) == f"--max-steps must be >= 1, got {max_steps_value}"


def test_task_args_rejected_with_instruction() -> None:
    with pytest.raises(SystemExit, match="-T only applies"):
        main(["run", "--instruction", "reach it", "-T", "num_scenes=1"])


def test_missing_defaults_error_lists_registered_components() -> None:
    with pytest.raises(SystemExit, match=r"registered policies: .*scripted") as excinfo:
        main(["run", "--instruction", "reach the cube"])
    assert ENV_POLICY in str(excinfo.value)  # the message shows the remedies


def test_unknown_scorer_name_exits_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    with pytest.raises(SystemExit, match="no scorer named 'nope'"):
        main(["run", "--instruction", "reach it", "--scorer", "nope"])


def test_adhoc_flags_override_config(
    _hermetic_defaults: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\nscorer = operator\nmax_steps = 7\n",
    )
    log_dir = tmp_path / "logs"
    rc = main(
        [
            "run",
            "--instruction",
            "reach the cube",
            "--scorer",
            "success_at_end",
            "--max-steps",
            "60",
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc == 0
    log = _read_only_log(log_dir)
    # config max_steps=7 would truncate before success; the flag's 60 won.
    assert log.results.metrics["success_at_end"] == 1.0
    assert "operator" not in log.results.metrics  # --scorer replaced the config scorer
    capsys.readouterr()


def _tty_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)


def _voice_cli_argv(
    command: str,
    tmp_path: Path,
    *,
    policy: str,
    voice: bool = True,
    extra: tuple[str, ...] = (),
) -> list[str]:
    if command == "run":
        argv = ["run", "--task", "cubepick-reach"]
    else:
        argv = ["eval-set", "cubepick-reach"]
    argv.extend(
        [
            "--policy",
            policy,
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(tmp_path),
        ]
    )
    if voice:
        argv.append("--voice")
    argv.extend(extra)
    return argv


def _speak_cli_argv(
    tmp_path: Path,
    *,
    speak: bool = True,
    extra: tuple[str, ...] = (),
) -> list[str]:
    argv = [
        "run",
        "--task",
        "cubepick-reach",
        "--policy",
        "scripted",
        "--embodiment",
        "cubepick",
        "--log-dir",
        str(tmp_path),
    ]
    if speak:
        argv.append("--speak")
    argv.extend(extra)
    return argv


def test_speaker_args_require_speak_flag(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"^-S requires --speak$"):
        main(_speak_cli_argv(tmp_path, speak=False, extra=("-S", "voice=af_sarah")))


def test_eval_set_rejects_speak_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["eval-set", "cubepick-reach", "--speak"])

    assert exc_info.value.code == 2
    assert "unrecognized arguments: --speak" in capsys.readouterr().err


def test_eval_set_rejects_speaker_kv_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["eval-set", "cubepick-reach", "-S", "voice=af_sarah"])

    assert exc_info.value.code == 2
    assert "unrecognized arguments: -S" in capsys.readouterr().err


def test_missing_speaker_plugin_exits_with_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force entry-point loading before deletion so resolve() cannot restore the
    # real dev-installed plugin while this missing-plugin path is under test.
    reg.registered("sink")
    monkeypatch.delitem(reg._FACTORIES["sink"], "speaker", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        main(_speak_cli_argv(tmp_path))

    message = str(exc_info.value)
    assert "no sink named 'speaker'" in message
    assert "pip install inspect-robots-voice" in message
    assert "\n" not in message


def test_speaker_factory_key_error_does_not_get_missing_plugin_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_factory(**kwargs: Any) -> object:
        del kwargs
        raise KeyError("speaker factory exploded")

    monkeypatch.setitem(reg._FACTORIES["sink"], "speaker", broken_factory)

    with pytest.raises(SystemExit) as exc_info:
        main(_speak_cli_argv(tmp_path))

    message = str(exc_info.value)
    assert message == "speaker factory exploded"
    assert "pip install inspect-robots-voice" not in message


def test_bad_speaker_argument_is_reported_against_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rejecting_factory(**kwargs: Any) -> object:
        del kwargs
        raise TypeError("unexpected speaker argument")

    monkeypatch.setitem(reg._FACTORIES["sink"], "speaker", rejecting_factory)

    with pytest.raises(SystemExit) as exc_info:
        main(_speak_cli_argv(tmp_path, extra=("-S", "typoed_key=1")))

    message = str(exc_info.value)
    assert "invalid arguments for sink 'speaker'" in message
    assert "-S k=v" in message
    assert "pip install inspect-robots-voice" not in message


@pytest.mark.parametrize("eval_fails", [False, True])
def test_speaker_lifecycle_coerced_args_and_sink_wiring(
    eval_fails: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect_robots

    order: list[str] = []
    instances: list[FakeSpeaker] = []

    class FakeSpeaker:
        def __init__(self, kwargs: dict[str, Any]) -> None:
            self.kwargs = kwargs
            self.start_calls = 0
            self.close_calls = 0

        def start(self) -> None:
            self.start_calls += 1
            order.append("start")

        def close(self) -> None:
            self.close_calls += 1
            order.append("close")

    def speaker_factory(**kwargs: Any) -> FakeSpeaker:
        speaker = FakeSpeaker(kwargs)
        instances.append(speaker)
        return speaker

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        order.append("eval")
        assert order[:2] == ["start", "eval"]
        sinks = kwargs["sinks"]
        assert isinstance(sinks, list)
        assert instances[0] in sinks
        if eval_fails:
            raise RuntimeError("evaluation failed")
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setitem(reg._FACTORIES["sink"], "speaker", speaker_factory)
    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    argv = _speak_cli_argv(
        tmp_path,
        extra=(
            "-S",
            "device=4",
            "-S",
            "enabled=true",
            "-S",
            "optional=none",
            "-S",
            "ratio=1.5",
            "-S",
            "voice=af_sarah",
        ),
    )

    if eval_fails:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            main(argv)
    else:
        assert main(argv) == 0

    assert len(instances) == 1
    assert instances[0].kwargs == {
        "device": 4,
        "enabled": True,
        "optional": None,
        "ratio": 1.5,
        "voice": "af_sarah",
    }
    assert instances[0].start_calls == 1
    assert instances[0].close_calls == 1
    assert order == ["start", "eval", "close"]


def test_run_without_speak_keeps_default_sink_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect_robots

    def unexpected_factory(**kwargs: Any) -> object:
        del kwargs
        pytest.fail("speaker factory called without --speak")

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        sinks = kwargs["sinks"]
        assert isinstance(sinks, list)
        # The default list is the JSON log plus the live snapshot sink — no
        # speaker without --speak.
        assert [type(sink).__name__ for sink in sinks] == ["JsonLogSink", "LiveLogSink"]
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setitem(reg._FACTORIES["sink"], "speaker", unexpected_factory)
    monkeypatch.setattr(inspect_robots, "eval", fake_eval)

    assert main(_speak_cli_argv(tmp_path, speak=False)) == 0


def test_speaker_startup_error_exits_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingSpeaker:
        def __init__(self) -> None:
            self.close_calls = 0

        def start(self) -> None:
            raise RuntimeError("audio output unavailable")

        def close(self) -> None:
            self.close_calls += 1

    speaker = FailingSpeaker()
    monkeypatch.setitem(reg._FACTORIES["sink"], "speaker", lambda: speaker)

    with pytest.raises(SystemExit) as exc_info:
        main(_speak_cli_argv(tmp_path))

    assert str(exc_info.value) == "audio output unavailable"
    assert speaker.close_calls == 1


def test_speaker_without_callable_start_is_still_wired_and_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect_robots

    class StartlessSpeaker:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    speaker = StartlessSpeaker()
    monkeypatch.setitem(reg._FACTORIES["sink"], "speaker", lambda: speaker)

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        sinks = kwargs["sinks"]
        assert isinstance(sinks, list)
        assert speaker in sinks
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)

    assert main(_speak_cli_argv(tmp_path)) == 0
    assert speaker.close_calls == 1


def test_speaker_without_callable_close_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect_robots

    class CloselessSpeaker:
        def __init__(self) -> None:
            self.start_calls = 0

        def start(self) -> None:
            self.start_calls += 1

    speaker = CloselessSpeaker()
    monkeypatch.setitem(reg._FACTORIES["sink"], "speaker", lambda: speaker)
    monkeypatch.setattr(
        inspect_robots,
        "eval",
        lambda *args, **kwargs: [_step_limit_log(reasons=("success",))],
    )

    assert main(_speak_cli_argv(tmp_path)) == 0
    assert speaker.start_calls == 1


@pytest.mark.parametrize("command", ["run", "eval-set"])
def test_voice_args_require_voice_flag(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = _voice_cli_argv(
        command,
        tmp_path,
        policy="scripted",
        voice=False,
        extra=("-V", "model=small"),
    )

    with pytest.raises(SystemExit, match=r"^-V requires --voice$"):
        main(argv)


@pytest.mark.parametrize("attendance", ["no-tty", "no-prompt"])
def test_voice_requires_attended_mode(
    attendance: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_name = "voice-attendance-policy"
    monkeypatch.setitem(reg._FACTORIES["policy"], policy_name, _ConsolePolicy)
    if attendance == "no-tty":
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        extra: tuple[str, ...] = ()
    else:
        _tty_stdin(monkeypatch)
        extra = ("--no-prompt",)

    with pytest.raises(SystemExit) as excinfo:
        main(_voice_cli_argv("run", tmp_path, policy=policy_name, extra=extra))

    assert str(excinfo.value) == "--voice requires attended mode (a TTY without --no-prompt)"
    assert "\n" not in str(excinfo.value)


def test_voice_requires_live_operator_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tty_stdin(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        main(_voice_cli_argv("run", tmp_path, policy="scripted"))

    assert str(excinfo.value) == "--voice requires a live operator input channel"
    assert "\n" not in str(excinfo.value)


def test_missing_voice_plugin_exits_with_install_hint_only_on_key_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_name = "voice-missing-plugin-policy"
    monkeypatch.setitem(reg._FACTORIES["policy"], policy_name, _ConsolePolicy)
    # Force entry-point loading NOW: resolve() lazily loads entry points, and in a
    # workspace dev env that would re-register the real voice plugin after the
    # delitem below, opening an actual microphone instead of exiting.
    reg.registered("operator_input")
    monkeypatch.delitem(reg._FACTORIES["operator_input"], "voice", raising=False)
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")  # win32 has no live console channel

    with pytest.raises(SystemExit) as excinfo:
        main(_voice_cli_argv("run", tmp_path, policy=policy_name))

    message = str(excinfo.value)
    assert "no operator_input named 'voice'" in message
    assert "pip install inspect-robots-voice" in message
    assert "\n" not in message


def test_bad_voice_argument_is_reported_against_v_not_as_missing_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_name = "voice-bad-arg-policy"
    monkeypatch.setitem(reg._FACTORIES["policy"], policy_name, _ConsolePolicy)
    monkeypatch.setitem(reg._FACTORIES["operator_input"], "voice", lambda: object())
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")  # win32 has no live console channel

    with pytest.raises(SystemExit) as excinfo:
        main(
            _voice_cli_argv(
                "run",
                tmp_path,
                policy=policy_name,
                extra=("-V", "typoed_key=1"),
            )
        )

    message = str(excinfo.value)
    assert "invalid arguments for operator_input 'voice'" in message
    assert "-V k=v" in message
    assert "pip install inspect-robots-voice" not in message
    assert "\n" not in message


@pytest.mark.parametrize("command", ["run", "eval-set"])
@pytest.mark.parametrize("eval_fails", [False, True])
def test_voice_lifecycle_and_coerced_args_for_both_eval_commands(
    command: str,
    eval_fails: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots

    policy_name = f"voice-lifecycle-policy-{command}-{eval_fails}"
    monkeypatch.setitem(reg._FACTORIES["policy"], policy_name, _ConsolePolicy)
    instances: list[VoiceInput] = []

    class VoiceInput:
        def __init__(self, kwargs: dict[str, Any]) -> None:
            self.kwargs = kwargs
            self.start_calls = 0
            self.close_calls = 0

        def poll(self) -> ConsolePoll:
            return ConsolePoll()

        def begin_trial(self) -> None:
            return None

        def start(self) -> str:
            self.start_calls += 1
            return "listening on test microphone"

        def close(self) -> None:
            self.close_calls += 1

    def voice_factory(**kwargs: Any) -> VoiceInput:
        instance = VoiceInput(kwargs)
        instances.append(instance)
        return instance

    monkeypatch.setitem(reg._FACTORIES["operator_input"], "voice", voice_factory)

    def assert_attached(kwargs: dict[str, object]) -> None:
        session = kwargs["operator_input"]
        assert isinstance(session, OperatorSession)
        assert session._attached_inputs == [(instances[0], "voice")]
        if eval_fails:
            raise RuntimeError("evaluation failed")

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        assert_attached(kwargs)
        return [_step_limit_log(reasons=("success",))]

    def fake_eval_set(*args: object, **kwargs: object) -> tuple[bool, list[EvalLog]]:
        del args
        assert_attached(kwargs)
        return True, [_step_limit_log(task="cubepick-reach", reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(inspect_robots, "eval_set", fake_eval_set)
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")  # win32 has no live console channel
    argv = _voice_cli_argv(
        command,
        tmp_path,
        policy=policy_name,
        extra=(
            "-V",
            "device=4",
            "-V",
            "enabled=true",
            "-V",
            "optional=none",
            "-V",
            "ratio=1.5",
            "-V",
            "model=small",
        ),
    )

    if eval_fails:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            main(argv)
    else:
        assert main(argv) == 0

    assert len(instances) == 1
    assert instances[0].kwargs == {
        "device": 4,
        "enabled": True,
        "optional": None,
        "ratio": 1.5,
        "model": "small",
    }
    assert instances[0].start_calls == 1
    assert instances[0].close_calls == 1
    assert "listening on test microphone" in capsys.readouterr().out


def test_hookless_voice_input_still_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots

    policy_name = "hookless-voice-policy"
    monkeypatch.setitem(reg._FACTORIES["policy"], policy_name, _ConsolePolicy)

    class HooklessVoiceInput:
        def poll(self) -> ConsolePoll:
            return ConsolePoll()

        def begin_trial(self) -> None:
            return None

    voice = HooklessVoiceInput()
    monkeypatch.setitem(reg._FACTORIES["operator_input"], "voice", lambda: voice)
    monkeypatch.setattr(
        inspect_robots,
        "eval",
        lambda *args, **kwargs: [_step_limit_log(reasons=("success",))],
    )
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")  # win32 has no live console channel

    assert main(_voice_cli_argv("run", tmp_path, policy=policy_name)) == 0
    assert capsys.readouterr().out.count("operator console:") == 1


def test_voice_start_announces_model_before_startup_hook() -> None:
    output: list[str] = []
    session = OperatorSession(write=output.append)

    class ModelVoiceInput:
        model = "parakeet-tdt-0.6b-v3"

        def poll(self) -> ConsolePoll:
            return ConsolePoll()

        def begin_trial(self) -> None:
            return None

        def start(self) -> str:
            output.append("start-hook ran")
            return "listening on test microphone"

    voice = ModelVoiceInput()
    policy = type("VoicePolicy", (), {"accepts_operator_messages": True})()

    cli._start_voice_input(voice, session, policy)

    assert output == [
        "voice: loading speech-to-text model parakeet-tdt-0.6b-v3 (a first run downloads it)\n",
        "start-hook ran",
        "listening on test microphone\n",
    ]


def test_non_string_voice_start_result_is_not_printed() -> None:
    output: list[str] = []
    session = OperatorSession(write=output.append)

    class SilentVoiceInput:
        def poll(self) -> ConsolePoll:
            return ConsolePoll()

        def begin_trial(self) -> None:
            return None

        def start(self) -> None:
            return None

    voice = SilentVoiceInput()
    policy = type("VoicePolicy", (), {"accepts_operator_messages": True})()

    cli._start_voice_input(voice, session, policy)

    assert output == []
    assert session._attached_inputs == [(voice, "voice")]


def test_voice_startup_error_exits_with_original_message_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_name = "failing-start-voice-policy"
    monkeypatch.setitem(reg._FACTORIES["policy"], policy_name, _ConsolePolicy)

    class FailingVoiceInput:
        def __init__(self) -> None:
            self.close_calls = 0

        def poll(self) -> ConsolePoll:
            return ConsolePoll()

        def begin_trial(self) -> None:
            return None

        def start(self) -> None:
            raise RuntimeError("microphone unavailable")

        def close(self) -> None:
            self.close_calls += 1

    voice = FailingVoiceInput()
    monkeypatch.setitem(reg._FACTORIES["operator_input"], "voice", lambda: voice)
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")  # win32 has no live console channel

    with pytest.raises(SystemExit) as excinfo:
        main(_voice_cli_argv("run", tmp_path, policy=policy_name))

    assert str(excinfo.value) == "microphone unavailable"
    assert voice.close_calls == 1


def test_end_only_voice_mode_prints_log_only_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots
    from inspect_robots.mock import CubePickEmbodiment

    class EndOnlyEmbodiment(CubePickEmbodiment):
        def connect_operator_session(self, session: OperatorSession) -> None:
            self.session = session

    class VoiceInput:
        def poll(self) -> ConsolePoll:
            return ConsolePoll()

        def begin_trial(self) -> None:
            return None

    embodiment_name = "end-only-voice-embodiment"
    monkeypatch.setitem(reg._FACTORIES["embodiment"], embodiment_name, EndOnlyEmbodiment)
    monkeypatch.setitem(reg._FACTORIES["operator_input"], "voice", VoiceInput)
    monkeypatch.setattr(
        inspect_robots,
        "eval",
        lambda *args, **kwargs: [_step_limit_log(reasons=("success",))],
    )
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")  # win32 has no live console channel
    argv = _voice_cli_argv("run", tmp_path, policy="scripted")
    embodiment_index = argv.index("cubepick")
    argv[embodiment_index] = embodiment_name

    assert main(argv) == 0

    out = capsys.readouterr().out
    assert USAGE_END_ONLY in out
    assert "voice notes go to the log only; the policy does not receive them" in out


@pytest.mark.parametrize(
    (
        "embodiment_kind",
        "accepts_messages",
        "platform",
        "console_on",
        "expected_output",
        "expected_connect_calls",
        "expected_defer_calls",
        "expected_footer_label",
    ),
    [
        ("new", True, "linux", True, f"{USAGE}\n", 1, 0, "sent"),
        ("new", False, "linux", True, f"{USAGE_END_ONLY}\n", 1, 0, "noted"),
        (
            "new",
            True,
            "win32",
            False,
            "operator console unavailable: select cannot watch stdin on Windows; "
            "feedback typing stays off\n",
            0,
            0,
            None,
        ),
        (
            "new",
            False,
            "win32",
            False,
            "operator console unavailable: select cannot watch stdin on Windows; "
            "feedback typing stays off\n",
            0,
            0,
            None,
        ),
        ("defer", True, "linux", True, f"{USAGE}\n", 0, 1, "sent"),
        ("defer", False, "win32", False, "", 0, 0, None),
        ("simulated", True, "linux", True, f"{USAGE}\n", 0, 0, "sent"),
        ("simulated", False, "linux", False, "", 0, 0, None),
        (
            "bare",
            True,
            "linux",
            False,
            "operator console unavailable: this embodiment predates the operator console "
            "and still owns the end-of-episode keypress; feedback typing stays off\n",
            0,
            0,
            None,
        ),
        ("bare", False, "win32", False, "", 0, 0, None),
    ],
)
def test_build_operator_session_enablement_matrix(
    embodiment_kind: str,
    accepts_messages: bool,
    platform: str,
    console_on: bool,
    expected_output: str,
    expected_connect_calls: int,
    expected_defer_calls: int,
    expected_footer_label: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from inspect_robots.mock import CubePickEmbodiment

    class NewHookEmbodiment(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self.connect_calls = 0
            self.connected_session: OperatorSession | None = None

        def connect_operator_session(self, session: OperatorSession) -> None:
            self.connect_calls += 1
            self.connected_session = session

    class DeferredEmbodiment(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self.info = dataclasses.replace(self.info, is_simulated=False)
            self.defer_calls = 0

        def defer_operator_end(self) -> None:
            self.defer_calls += 1

    class BareEmbodiment(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self.info = dataclasses.replace(self.info, is_simulated=False)

    policy = type("PolicyStub", (), {"accepts_operator_messages": accepts_messages})()
    embodiment: CubePickEmbodiment
    if embodiment_kind == "new":
        embodiment = NewHookEmbodiment()
    elif embodiment_kind == "defer":
        embodiment = DeferredEmbodiment()
    elif embodiment_kind == "simulated":
        embodiment = CubePickEmbodiment()
    else:
        embodiment = BareEmbodiment()
    monkeypatch.setattr(sys, "platform", platform)
    footer_labels: list[str] = []
    original_enable_footer = OperatorSession.enable_footer

    def record_enable_footer(
        self: OperatorSession, *, label: str, echo_interval_s: float | None = None
    ) -> None:
        footer_labels.append(label)
        original_enable_footer(self, label=label, echo_interval_s=echo_interval_s)

    monkeypatch.setattr(OperatorSession, "enable_footer", record_enable_footer)

    session, operator_input = cli._build_operator_session(policy, embodiment)

    assert isinstance(session, OperatorSession)
    assert (operator_input is session) is console_on
    assert getattr(embodiment, "connect_calls", 0) == expected_connect_calls
    assert getattr(embodiment, "defer_calls", 0) == expected_defer_calls
    if expected_connect_calls:
        assert getattr(embodiment, "connected_session", None) is session
    assert footer_labels == ([] if expected_footer_label is None else [expected_footer_label])
    assert capsys.readouterr().out == expected_output
    # The bare-Enter usage reminder must match the mode: end-only sessions remind
    # with USAGE_END_ONLY, not the type-a-message text.
    assert session._console._usage == (USAGE if accepts_messages else USAGE_END_ONLY)


def test_build_operator_session_enables_echo_pump(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Attended CLI sessions get the background echo pump at the module's default cadence."""
    from inspect_robots import session as session_module
    from inspect_robots.mock import CubePickEmbodiment

    monkeypatch.setattr(sys, "platform", "linux")  # win32 returns before enable_footer
    policy = type("PolicyStub", (), {"accepts_operator_messages": True})()

    session, operator_input = cli._build_operator_session(policy, CubePickEmbodiment())

    assert operator_input is session
    assert session._echo_interval_s == session_module.ECHO_INTERVAL_S

    class HookEmbodiment(CubePickEmbodiment):
        def connect_operator_session(self, session: OperatorSession) -> None:
            del session

    hook_session, hook_input = cli._build_operator_session(policy, HookEmbodiment())

    assert hook_input is hook_session
    assert hook_session._echo_interval_s == session_module.ECHO_INTERVAL_S
    capsys.readouterr()


def test_new_session_hook_runs_before_eval_and_owns_prompt_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots
    from inspect_robots.mock import CubePickEmbodiment

    order: list[str] = []
    connected: list[OperatorSession] = []

    class SessionAwareEmbodiment(CubePickEmbodiment):
        def connect_operator_session(self, session: OperatorSession) -> None:
            order.append("connect")
            connected.append(session)

    embodiment_name = "session-aware-for-order-test"
    reg.embodiment(embodiment_name)(SessionAwareEmbodiment)

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        order.append("eval")
        operator_input = kwargs.get("operator_input")
        grader = kwargs.get("grader")
        assert operator_input is connected[0]
        assert getattr(grader, "name", None) == "operator"
        assert getattr(grader, "_session", None) is operator_input
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(sys, "platform", "linux")
    _tty_stdin(monkeypatch)
    try:
        rc = main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                embodiment_name,
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(embodiment_name, None)

    assert rc == 0
    assert order == ["connect", "eval"]
    assert capsys.readouterr().out.count(USAGE_END_ONLY) == 1


def test_attended_opted_in_run_builds_console_calls_defer_and_prints_usage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots
    from inspect_robots.mock import CubePickEmbodiment

    class _DeferredHardware(CubePickEmbodiment):
        hook_calls: ClassVar[int] = 0

        def __init__(self) -> None:
            super().__init__()
            self.info = dataclasses.replace(self.info, is_simulated=False)

        def defer_operator_end(self) -> None:
            type(self).hook_calls += 1

    policy_name = "console-policy-for-run-test"
    embodiment_name = "deferred-hardware-for-console-test"
    reg.policy(policy_name)(_ConsolePolicy)
    reg.embodiment(embodiment_name)(_DeferredHardware)
    operator_inputs: list[object] = []

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        operator_inputs.append(kwargs.get("operator_input"))
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(sys, "platform", "linux")
    _tty_stdin(monkeypatch)
    try:
        rc = main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                policy_name,
                "--embodiment",
                embodiment_name,
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
        reg._FACTORIES["embodiment"].pop(embodiment_name, None)

    assert rc == 0
    assert len(operator_inputs) == 1
    assert isinstance(operator_inputs[0], OperatorSession)
    assert _DeferredHardware.hook_calls == 1
    assert capsys.readouterr().out.count(USAGE) == 1


def test_attended_opted_in_eval_set_uses_simulated_console_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots

    policy_name = "console-policy-for-eval-set-test"
    reg.policy(policy_name)(_ConsolePolicy)
    operator_inputs: list[object] = []

    def fake_eval_set(*args: object, **kwargs: object) -> tuple[bool, list[EvalLog]]:
        del args
        operator_inputs.append(kwargs.get("operator_input"))
        return True, [_step_limit_log(task="cubepick-reach", reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval_set", fake_eval_set)
    monkeypatch.setattr(sys, "platform", "darwin")
    _tty_stdin(monkeypatch)
    try:
        rc = main(
            [
                "eval-set",
                "cubepick-reach",
                "--policy",
                policy_name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)

    assert rc == 0
    assert len(operator_inputs) == 1
    assert isinstance(operator_inputs[0], OperatorSession)
    assert capsys.readouterr().out.count(USAGE) == 1


def test_attended_console_stays_off_for_legacy_real_hardware(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots
    from inspect_robots.mock import CubePickEmbodiment

    class _LegacyHardware(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self.info = dataclasses.replace(self.info, is_simulated=False)

    policy_name = "console-policy-for-legacy-hardware-test"
    embodiment_name = "legacy-hardware-for-console-test"
    reg.policy(policy_name)(_ConsolePolicy)
    reg.embodiment(embodiment_name)(_LegacyHardware)
    operator_inputs: list[object] = []

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        operator_inputs.append(kwargs.get("operator_input"))
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(sys, "platform", "linux")
    _tty_stdin(monkeypatch)
    try:
        assert (
            main(
                [
                    "run",
                    "--task",
                    "cubepick-reach",
                    "--policy",
                    policy_name,
                    "--embodiment",
                    embodiment_name,
                    "--log-dir",
                    str(tmp_path),
                ]
            )
            == 0
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
        reg._FACTORIES["embodiment"].pop(embodiment_name, None)

    assert operator_inputs == [None]
    out = capsys.readouterr().out
    assert out.count("predates the operator console") == 1
    assert "still owns the end-of-episode keypress" in out
    assert "feedback typing stays off" in out
    assert USAGE not in out


def test_attended_console_stays_off_on_windows_before_calling_defer_hook(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots
    from inspect_robots.mock import CubePickEmbodiment

    class _DeferredHardware(CubePickEmbodiment):
        hook_calls: ClassVar[int] = 0

        def __init__(self) -> None:
            super().__init__()
            self.info = dataclasses.replace(self.info, is_simulated=False)

        def defer_operator_end(self) -> None:
            type(self).hook_calls += 1

    policy_name = "console-policy-for-windows-test"
    embodiment_name = "deferred-hardware-for-windows-test"
    reg.policy(policy_name)(_ConsolePolicy)
    reg.embodiment(embodiment_name)(_DeferredHardware)
    operator_inputs: list[object] = []

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        operator_inputs.append(kwargs.get("operator_input"))
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(sys, "platform", "win32")
    _tty_stdin(monkeypatch)
    try:
        assert (
            main(
                [
                    "run",
                    "--task",
                    "cubepick-reach",
                    "--policy",
                    policy_name,
                    "--embodiment",
                    embodiment_name,
                    "--log-dir",
                    str(tmp_path),
                ]
            )
            == 0
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
        reg._FACTORIES["embodiment"].pop(embodiment_name, None)

    assert operator_inputs == [None]
    assert _DeferredHardware.hook_calls == 0
    out = capsys.readouterr().out
    assert out.count("select cannot watch stdin on Windows") == 1
    assert USAGE not in out


@pytest.mark.parametrize(("tty", "extra_args"), [(False, ()), (True, ("--no-prompt",))])
def test_operator_console_requires_attendance(
    tty: bool,
    extra_args: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots

    policy_name = f"console-policy-unattended-{tty}"
    reg.policy(policy_name)(_ConsolePolicy)
    operator_inputs: list[object] = []

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        operator_inputs.append(kwargs.get("operator_input"))
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("sys.stdin.isatty", lambda: tty)
    try:
        assert (
            main(
                [
                    "run",
                    "--task",
                    "cubepick-reach",
                    "--policy",
                    policy_name,
                    "--embodiment",
                    "cubepick",
                    "--log-dir",
                    str(tmp_path),
                    *extra_args,
                ]
            )
            == 0
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)

    assert operator_inputs == [None]
    assert USAGE not in capsys.readouterr().out


def test_policy_without_opt_in_skips_console_silently_before_platform_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect_robots

    operator_inputs: list[object] = []

    def fake_eval(*args: object, **kwargs: object) -> list[EvalLog]:
        del args
        operator_inputs.append(kwargs.get("operator_input"))
        return [_step_limit_log(reasons=("success",))]

    monkeypatch.setattr(inspect_robots, "eval", fake_eval)
    monkeypatch.setattr(sys, "platform", "win32")
    _tty_stdin(monkeypatch)

    assert (
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    assert operator_inputs == [None]
    out = capsys.readouterr().out
    assert "operator console" not in out
    assert USAGE not in out


def test_operator_prompt_records_verdict_and_reprompts_on_typos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    _tty_stdin(monkeypatch)
    answers = iter(["yse", "y", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    log_dir = tmp_path / "logs"
    rc = main(
        ["reach the cube", "--max-steps", "3", "--log-dir", str(log_dir)]
    )  # default scorer: operator
    assert rc == 0
    assert "unrecognized answer 'yse'" in capsys.readouterr().out
    log = _read_only_log(log_dir)
    assert log.samples[0].operator_judgements == ("y",)
    assert log.results.metrics["operator"] == 1.0


def test_operator_prompt_persists_grader_note_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    _tty_stdin(monkeypatch)
    answers = iter(["n", "  Gripper Closed Early  "])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    log_dir = tmp_path / "logs"

    rc = main(["reach the cube", "--max-steps", "3", "--log-dir", str(log_dir)])

    assert rc == 0
    log = _read_only_log(log_dir)
    assert log.samples[0].operator_judgements == ("n",)
    assert log.samples[0].operator_notes == ("Gripper Closed Early",)
    capsys.readouterr()


def test_operator_prompt_adopts_self_confirming_embodiment_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    _tty_stdin(monkeypatch)
    prompts: list[str] = []

    def _answer(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", _answer)
    log_dir = tmp_path / "logs"
    rc = main(["reach the cube", "--log-dir", str(log_dir)])
    assert rc == 0
    assert prompts == []
    assert "operator verdict adopted from embodiment: success" in capsys.readouterr().out
    log = _read_only_log(log_dir)
    assert log.samples[0].operator_judgements == ("y",)
    assert log.results.metrics["operator"] == 1.0


def test_operator_prompt_suppressed_without_tty_or_with_no_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    monkeypatch.setattr(
        "builtins.input", lambda _prompt: pytest.fail("operator prompt must not fire")
    )

    # Non-TTY stdin (the pytest default): never prompts.
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    log_dir_a = tmp_path / "a"
    assert main(["reach the cube", "--log-dir", str(log_dir_a)]) == 0
    assert _read_only_log(log_dir_a).samples[0].operator_judgements == (None,)

    # TTY but --no-prompt: never prompts either.
    _tty_stdin(monkeypatch)
    log_dir_b = tmp_path / "b"
    assert main(["reach the cube", "--no-prompt", "--log-dir", str(log_dir_b)]) == 0
    log = _read_only_log(log_dir_b)
    assert log.samples[0].operator_judgements == (None,)
    assert log.results.metrics["operator"] == 0.0  # unjudged scores honestly as failure
    capsys.readouterr()


def test_registered_task_attended_adopts_definitive_verdict_without_prompting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from inspect_robots.registry import task as task_decorator
    from inspect_robots.scene import Scene
    from inspect_robots.scorer import operator_scorer
    from inspect_robots.task import Task

    @task_decorator("operator-task-for-test")
    def _operator_task() -> Task:
        return Task(
            name="operator-task-for-test",
            scenes=[Scene(id="s0", instruction="reach", init_seed=0)],
            scorer=operator_scorer(),
            max_steps=40,
        )

    _tty_stdin(monkeypatch)
    monkeypatch.setattr(
        "builtins.input",
        lambda _prompt: pytest.fail("a definitive embodiment verdict must be adopted, not asked"),
    )
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "run",
                "--task",
                "operator-task-for-test",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        # Don't leak the ad-hoc registration into later tests' registry views.
        reg._FACTORIES["task"].pop("operator-task-for-test", None)
    assert rc == 0
    # Plan 0049: attended registered tasks are graded by default; the scripted
    # policy self-confirms success, so the verdict is adopted, never prompted.
    assert _read_only_log(log_dir).samples[0].operator_judgements == ("y",)
    assert "operator verdict adopted from embodiment: success" in capsys.readouterr().out


def test_registered_task_prompts_when_operator_ends_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace as dc_replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.types import OPERATOR_END, Action, StepResult

    class _OperatorEndsEmbodiment(CubePickEmbodiment):
        def step(self, action: Action) -> StepResult:  # every step: human ends the episode
            result = super().step(action)
            return dc_replace(
                result, terminated=True, truncated=False, termination_reason=OPERATOR_END
            )

    name = "operator-ends-cubepick-for-test"
    embodiment_decorator(name)(_OperatorEndsEmbodiment)
    _tty_stdin(monkeypatch)
    answers = iter(["y", "smooth grasp"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "-T",
                "num_scenes=1",
                "--policy",
                "scripted",
                "--embodiment",
                name,
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["embodiment"].pop(name, None)
    assert rc == 0
    log = _read_only_log(log_dir)
    assert log.samples[0].operator_judgements == ("y",)
    assert log.samples[0].operator_notes == ("smooth grasp",)
    capsys.readouterr()


@pytest.mark.parametrize("suppress", ["no_tty", "no_prompt_flag"])
def test_registered_task_operator_end_suppressed_without_tty_or_with_no_prompt(
    suppress: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The run-command twin of the eval-set suppression tests: the gate is
    # evaluated per command, so each command needs its own negative coverage.
    from dataclasses import replace as dc_replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.types import OPERATOR_END, Action, StepResult

    class _OperatorEndsEmbodiment(CubePickEmbodiment):
        def step(self, action: Action) -> StepResult:  # every step: human ends the episode
            result = super().step(action)
            return dc_replace(
                result, terminated=True, truncated=False, termination_reason=OPERATOR_END
            )

    name = "operator-ends-cubepick-suppressed-for-test"
    embodiment_decorator(name)(_OperatorEndsEmbodiment)
    argv = [
        "run",
        "--task",
        "cubepick-reach",
        "-T",
        "num_scenes=1",
        "--policy",
        "scripted",
        "--embodiment",
        name,
        "--log-dir",
        str(tmp_path / "logs"),
    ]
    if suppress == "no_tty":
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    else:
        _tty_stdin(monkeypatch)
        argv.insert(1, "--no-prompt")
    monkeypatch.setattr(
        "builtins.input", lambda _prompt: pytest.fail("suppressed run must not prompt")
    )
    try:
        rc = main(argv)
    finally:
        reg._FACTORIES["embodiment"].pop(name, None)
    assert rc == 0
    assert _read_only_log(tmp_path / "logs").samples[0].operator_judgements == (None,)
    capsys.readouterr()


def test_outcome_phrase_maps_operator_end() -> None:
    from inspect_robots.cli import _OUTCOME_PHRASES

    assert _OUTCOME_PHRASES["operator_end"] == "ended by operator"


# --------------------------------------------------------------------------- #
# --sim (plan 0006): swap the default embodiment for its sim counterpart.
# --------------------------------------------------------------------------- #
_SIM_SWAP_CONFIG = (
    "[defaults]\n"
    "policy = scripted\n"
    "embodiment = missing-real-arm\n"  # would explode if ever resolved
    "sim_embodiment = cubepick\n"
    "scorer = success_at_end\n"
    "[embodiment.args]\n"
    "port = 1\n"  # real-rig arg cubepick would reject
)


def test_sim_flag_swaps_embodiment_and_is_load_bearing(
    _hermetic_defaults: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(_hermetic_defaults, _SIM_SWAP_CONFIG)
    log_dir = tmp_path / "logs"

    # With --sim: runs green on cubepick — the real default (which does not
    # exist) was never resolved, and [embodiment.args] port=1 never leaked
    # into the sim constructor (it would TypeError).
    rc = main(["reach the cube", "--sim", "--log-dir", str(log_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert f"embodiment: cubepick (--sim, from {config})" in out
    assert _read_only_log(log_dir).results.metrics["success_at_end"] == 1.0

    # Without --sim the same command dies resolving the real default,
    # proving --sim was load-bearing.
    with pytest.raises(SystemExit, match="no embodiment named 'missing-real-arm'"):
        main(["reach the cube", "--log-dir", str(log_dir)])


def test_sim_embodiment_args_reach_constructor_and_e_flag_overrides(
    _hermetic_defaults: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = scripted\n"
        "sim_embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "[sim_embodiment.args]\n"
        "max_step = 0.001\n",  # crawls: cube is >=0.5 away, 300 steps max
    )
    log_dir_a = tmp_path / "a"
    assert main(["reach the cube", "--sim", "--log-dir", str(log_dir_a)]) == 0
    assert _read_only_log(log_dir_a).results.metrics["success_at_end"] == 0.0

    # An explicit -E overrides the same-named [sim_embodiment.args] key.
    log_dir_b = tmp_path / "b"
    assert main(["reach the cube", "--sim", "-E", "max_step=0.1", "--log-dir", str(log_dir_b)]) == 0
    assert _read_only_log(log_dir_b).results.metrics["success_at_end"] == 1.0
    capsys.readouterr()


def test_env_selected_sim_drops_args_owned_by_configured_sim(
    _hermetic_defaults: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = scripted\n"
        "sim_embodiment = other-sim\n"
        "scorer = success_at_end\n"
        "[sim_embodiment.args]\n"
        "bogus_sim_knob = 1\n",
    )
    monkeypatch.setenv(ENV_SIM_EMBODIMENT, "cubepick")
    log_dir = tmp_path / "logs"

    assert main(["reach the cube", "--sim", "--log-dir", str(log_dir)]) == 0
    assert (
        "note: ignoring [sim_embodiment.args] for 'cubepick': they apply to 'other-sim'"
    ) in capsys.readouterr().err
    assert _read_only_log(log_dir).results.metrics["success_at_end"] == 1.0


def test_sim_conflicts_with_explicit_embodiment() -> None:
    with pytest.raises(SystemExit, match="drop one"):
        main(["run", "--instruction", "reach it", "--sim", "--embodiment", "cubepick"])


def test_sim_without_configuration_exits_with_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_POLICY, "scripted")
    with pytest.raises(SystemExit, match="no sim embodiment configured") as excinfo:
        main(["run", "--instruction", "reach it", "--sim"])
    message = str(excinfo.value)
    assert ENV_SIM_EMBODIMENT in message and "config set sim_embodiment NAME" in message


def test_sim_works_with_registered_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_SIM_EMBODIMENT, "cubepick")
    log_dir = tmp_path / "logs"
    rc = main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--sim",
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    # env beats config for the sim chain, and the header says so.
    assert f"embodiment: cubepick (--sim, from ${ENV_SIM_EMBODIMENT})" in out
    assert "run status: completed" in out


def test_sim_ignores_real_embodiment_env_var(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A persistent real-embodiment env var must not break (or leak into)
    # --sim runs: the sim chain simply doesn't consult it.
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "bogus-real-arm")
    monkeypatch.setenv(ENV_SIM_EMBODIMENT, "cubepick")
    log_dir = tmp_path / "logs"
    rc = main(["reach the cube", "--sim", "--scorer", "success_at_end", "--log-dir", str(log_dir)])
    assert rc == 0
    assert "embodiment: cubepick" in capsys.readouterr().out


def test_cli_run_closes_the_embodiment_it_resolved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The CLI resolves the embodiment itself (so eval() does not own it); it
    must close what it opened — real-hardware embodiments release motor torque
    in close(), and skipping it leaves arms energized after the run."""
    from inspect_robots.mock import CubePickEmbodiment

    closed: list[bool] = []

    class _Tracked(CubePickEmbodiment):
        def close(self) -> None:
            closed.append(True)
            super().close()

    monkeypatch.setitem(reg._FACTORIES["embodiment"], "tracked-cubepick", _Tracked)
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "tracked-cubepick")
    rc = main(["reach the cube", "--scorer", "success_at_end", "--log-dir", str(tmp_path / "logs")])
    assert rc == 0
    assert closed == [True]


def test_cli_run_closes_embodiment_when_validation_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failure between resolving the embodiment and eval() (here: --epochs 0
    raising ConfigError) must still close the embodiment — otherwise a bad flag
    leaves real arms energized.

    The fix converts the raw ConfigError into a guided SystemExit; the
    important invariant is that close() still fires via the outer try/finally.
    """
    from inspect_robots.mock import CubePickEmbodiment

    closed: list[bool] = []

    class _Tracked(CubePickEmbodiment):
        def close(self) -> None:
            closed.append(True)
            super().close()

    monkeypatch.setitem(reg._FACTORIES["embodiment"], "tracked-cubepick", _Tracked)
    monkeypatch.setenv(ENV_POLICY, "scripted")
    monkeypatch.setenv(ENV_EMBODIMENT, "tracked-cubepick")
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "reach the cube",
                "--scorer",
                "success_at_end",
                "--epochs",
                "0",
                "--log-dir",
                str(tmp_path / "logs"),
            ]
        )
    assert "--epochs" in str(excinfo.value)
    assert closed == [True]


def test_config_store_frames_enables_frame_capture(
    _hermetic_defaults: Path, tmp_path: Path
) -> None:
    """store_frames = true in the config file captures frames with no CLI flag."""
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nstore_frames = true\n",
    )
    log_dir = tmp_path / "logs"
    rc = main(["reach the cube", "--log-dir", str(log_dir)])
    assert rc == 0
    assert list((log_dir / "frames").rglob("*.npy"))
    assert _read_only_log(log_dir).stats.frames_dir is not None


def test_no_store_frames_flag_overrides_config_default(
    _hermetic_defaults: Path, tmp_path: Path
) -> None:
    """--no-store-frames must win over store_frames = true in the config file."""
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nstore_frames = true\n",
    )
    log_dir = tmp_path / "logs"
    rc = main(["reach the cube", "--no-store-frames", "--log-dir", str(log_dir)])
    assert rc == 0
    assert not (log_dir / "frames").exists()
    assert _read_only_log(log_dir).stats.frames_dir is None


class _FakeRerunSink:
    """Stands in for RerunSink: records construction and step traffic."""

    instances: ClassVar[list[_FakeRerunSink]] = []
    next_resolved_recording_path: ClassVar[Path | None] = None

    def __init__(
        self,
        recording_path: str | None = None,
        *,
        recording_dir: str | None = None,
        spawn: bool = False,
        spawn_port: int = 9876,
        connect_url: str | None = None,
    ) -> None:
        self.recording_path = recording_path
        self.recording_dir = recording_dir
        self.spawn = spawn
        self.spawn_port = spawn_port
        self.connect_url = connect_url
        self.resolved_recording_path = self.next_resolved_recording_path
        self.steps = 0
        _FakeRerunSink.instances.append(self)

    def on_eval_start(self, spec: object) -> None: ...

    def on_trial_start(self, scene_id: str, epoch: int) -> None: ...

    def log_step(self, t: int, observation: object, action: object, result: object) -> None:
        self.steps += 1

    def on_trial_end(self, record: object) -> None: ...

    def on_eval_end(self, log: object) -> None: ...


@pytest.fixture()
def _fake_rerun(monkeypatch: pytest.MonkeyPatch) -> type[_FakeRerunSink]:
    import inspect_robots.logging.rerun_sink as rrs

    _FakeRerunSink.instances = []
    _FakeRerunSink.next_resolved_recording_path = None
    monkeypatch.setattr(rrs, "RerunSink", _FakeRerunSink)
    return _FakeRerunSink


def _run_adhoc(config_home: Path, tmp_path: Path, *extra: str) -> int:
    _write_config(
        config_home,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nrerun = true\n",
    )
    return main(["reach the cube", "--log-dir", str(tmp_path / "logs"), *extra])


def test_config_rerun_attaches_live_viewer_sink(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    assert _run_adhoc(_hermetic_defaults, tmp_path) == 0
    (sink,) = _fake_rerun.instances  # constructed exactly once
    assert sink.spawn is True  # live viewer, not just a recording
    assert sink.spawn_port == 9876
    assert sink.recording_dir == str(tmp_path / "logs")
    assert sink.steps > 0  # actually received rollout traffic


def test_no_rerun_flag_overrides_config(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    assert _run_adhoc(_hermetic_defaults, tmp_path, "--no-rerun") == 0
    assert _fake_rerun.instances == []


def test_rerun_flag_enables_without_config(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\nscorer = success_at_end\n",
    )
    rc = main(["reach the cube", "--log-dir", str(tmp_path / "logs"), "--rerun"])
    assert rc == 0
    (sink,) = _fake_rerun.instances
    assert sink.recording_dir == str(tmp_path / "logs")


def test_spawn_no_rerun_save_passes_no_recording_dir(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    """The explicit save opt-out preserves live spawn without a file target."""
    assert _run_adhoc(_hermetic_defaults, tmp_path, "--no-rerun-save") == 0
    (sink,) = _fake_rerun.instances
    assert sink.spawn is True
    assert sink.recording_dir is None


def test_bare_rerun_connect_uses_default_url(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    """A bare --rerun-connect streams to the documented localhost URL."""
    assert _run_adhoc(_hermetic_defaults, tmp_path, "--rerun-connect") == 0
    (sink,) = _fake_rerun.instances
    assert sink.connect_url == cli.DEFAULT_RERUN_CONNECT_URL
    assert sink.spawn is False
    assert sink.recording_dir == str(tmp_path / "logs")


def test_rerun_connect_honors_explicit_url(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    """An explicit --rerun-connect URL is passed through to RerunSink."""
    url = "rerun+http://viewer.example:9988/proxy"
    assert _run_adhoc(_hermetic_defaults, tmp_path, "--rerun-connect", url) == 0
    (sink,) = _fake_rerun.instances
    assert sink.connect_url == url


def test_connect_no_rerun_save_passes_no_recording_dir(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    """The explicit save opt-out preserves a remote live stream without a file target."""
    assert (
        _run_adhoc(
            _hermetic_defaults,
            tmp_path,
            "--rerun-connect",
            "--no-rerun-save",
        )
        == 0
    )
    (sink,) = _fake_rerun.instances
    assert sink.connect_url == cli.DEFAULT_RERUN_CONNECT_URL
    assert sink.recording_dir is None


def test_rerun_connect_takes_precedence_over_rerun(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    """Remote connection wins when both --rerun modes are requested."""
    assert _run_adhoc(_hermetic_defaults, tmp_path, "--rerun", "--rerun-connect") == 0
    (sink,) = _fake_rerun.instances
    assert sink.connect_url == cli.DEFAULT_RERUN_CONNECT_URL
    assert sink.spawn is False


def test_rerun_port_flag_spawns_viewer_on_that_port(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\nscorer = success_at_end\n",
    )
    rc = main(
        [
            "reach the cube",
            "--log-dir",
            str(tmp_path / "logs"),
            "--rerun-port",
            "9877",
        ]
    )
    assert rc == 0
    (sink,) = _fake_rerun.instances
    assert sink.spawn is True
    assert sink.spawn_port == 9877
    assert sink.recording_dir == str(tmp_path / "logs")


def test_explicit_rerun_save_builds_record_only_sink(
    _hermetic_defaults: Path,
    tmp_path: Path,
    _fake_rerun: type[_FakeRerunSink],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An explicit save request without a viewer constructs one viewer-less sink."""
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\nscorer = success_at_end\n",
    )
    log_dir = tmp_path / "logs"
    assert main(["reach the cube", "--log-dir", str(log_dir), "--rerun-save"]) == 0
    (sink,) = _fake_rerun.instances
    assert sink.spawn is False
    assert sink.connect_url is None
    assert sink.recording_dir == str(log_dir)
    assert "rerun: recording .rrd" in capsys.readouterr().out


def test_config_rerun_save_false_suppresses_default_tee(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    """A false config key keeps the configured live viewer but removes its file target."""
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nrerun = true\nrerun_save = false\n",
    )
    assert main(["reach the cube", "--log-dir", str(tmp_path / "logs")]) == 0
    (sink,) = _fake_rerun.instances
    assert sink.spawn is True
    assert sink.recording_dir is None


def test_config_rerun_save_true_does_not_create_viewerless_sink(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    """A config default alone never changes a run that has no viewer."""
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nrerun_save = true\n",
    )
    assert main(["reach the cube", "--log-dir", str(tmp_path / "logs")]) == 0
    assert _fake_rerun.instances == []


def test_post_eval_reports_resolved_rrd_path(
    _hermetic_defaults: Path,
    tmp_path: Path,
    _fake_rerun: type[_FakeRerunSink],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run summary prints the file path only after the sink resolves one."""
    target = tmp_path / "logs" / "demo_deadbeef.rrd"
    _fake_rerun.next_resolved_recording_path = target
    assert _run_adhoc(_hermetic_defaults, tmp_path) == 0
    assert f"rrd: {target}" in capsys.readouterr().out


def test_post_eval_suppresses_unresolved_rrd_path(
    _hermetic_defaults: Path,
    tmp_path: Path,
    _fake_rerun: type[_FakeRerunSink],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run summary omits the file line when startup attached no recording."""
    assert _run_adhoc(_hermetic_defaults, tmp_path) == 0
    assert "rrd:" not in capsys.readouterr().out


def test_config_rerun_port_reaches_spawned_viewer(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nrerun = true\nrerun_port = 9878\n",
    )
    assert main(["reach the cube", "--log-dir", str(tmp_path / "logs")]) == 0
    (sink,) = _fake_rerun.instances
    assert sink.spawn is True
    assert sink.spawn_port == 9878


def test_rerun_port_flag_beats_config(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nrerun_port = 9878\n",
    )
    rc = main(
        [
            "reach the cube",
            "--log-dir",
            str(tmp_path / "logs"),
            "--rerun-port",
            "9879",
        ]
    )
    assert rc == 0
    (sink,) = _fake_rerun.instances
    assert sink.spawn_port == 9879


def test_config_rerun_port_alone_does_not_enable_viewer(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = scripted\nembodiment = cubepick\n"
        "scorer = success_at_end\nrerun_port = 9878\n",
    )
    assert main(["reach the cube", "--log-dir", str(tmp_path / "logs")]) == 0
    assert _fake_rerun.instances == []


def test_rerun_port_conflicts_with_rerun_connect(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    with pytest.raises(SystemExit, match=r"--rerun-port.*--rerun-connect"):
        _run_adhoc(
            _hermetic_defaults,
            tmp_path,
            "--rerun-port",
            "9877",
            "--rerun-connect",
        )
    assert _fake_rerun.instances == []


def test_rerun_port_conflicts_with_no_rerun(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    with pytest.raises(SystemExit, match=r"--no-rerun.*--rerun-port"):
        _run_adhoc(_hermetic_defaults, tmp_path, "--no-rerun", "--rerun-port", "9877")
    assert _fake_rerun.instances == []


def test_rerun_port_rejects_out_of_range(
    _hermetic_defaults: Path, tmp_path: Path, _fake_rerun: type[_FakeRerunSink]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _run_adhoc(_hermetic_defaults, tmp_path, "--rerun-port", "0")
    assert excinfo.value.code == 2
    assert _fake_rerun.instances == []


def test_styled_plain_when_not_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    from inspect_robots.cli import _styled

    monkeypatch.setattr(sys.stdout, "isatty", lambda: False, raising=False)
    assert _styled("policy:", "36") == "policy:"


def test_styled_emits_ansi_on_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    from inspect_robots.cli import _styled

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert _styled("policy:", "36") == "\x1b[36mpolicy:\x1b[0m"


def test_styled_respects_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    from inspect_robots.cli import _styled

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    assert _styled("x", "1") == "x"


# --- guardrails by default (plan 0008 §3e) -----------------------------------


def _guard_space(**kwargs: object) -> object:
    from inspect_robots.spaces import Box

    return Box(**kwargs)  # type: ignore[arg-type]


def test_build_guardrails_full_chain_on_bounded_displacement_space() -> None:
    import numpy as np

    from inspect_robots.cli import _build_guardrails
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.types import Action

    space = CubePickEmbodiment().info.action_space
    guard, active, warnings = _build_guardrails(space, None)
    assert active == ["clamp", "delta-limit"]
    assert warnings == []
    out = guard.review(Action(data=np.array([5.0, 5.0])), {})
    assert out.meta.get("clamped") is True  # box bounds enforced


def test_contributed_guardrail_follows_delta_limit_and_has_exact_banner(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import argparse

    import numpy as np

    from inspect_robots.cli import _build_and_announce_guardrails
    from inspect_robots.guard import GuardContribution
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box
    from inspect_robots.types import Action

    seen: list[float] = []

    class _Observer:
        def review(self, action: Action, store: dict[str, Any]) -> Action:
            seen.append(float(action.data[0]))
            return action

    class _ContributingEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> GuardContribution:
            return GuardContribution(guards=(("collision", _Observer()),))

    embodiment = _ContributingEmbodiment()
    args = argparse.Namespace(disable_guardrails=False, max_action_delta=0.05)
    guard = _build_and_announce_guardrails(args, embodiment.info.action_space, embodiment)
    assert guard is not None
    guard.review(Action(data=np.array([0.08, 0.0])), {})

    assert seen == [0.05]
    assert capsys.readouterr().out == "guardrails: clamp + delta-limit + collision\n"


def test_contributed_approvers_keep_declaration_order_and_warnings() -> None:
    import numpy as np

    from inspect_robots.cli import _build_guardrails
    from inspect_robots.guard import GuardContribution
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box
    from inspect_robots.types import Action

    calls: list[str] = []

    class _Recorder:
        def __init__(self, name: str) -> None:
            self._name = name

        def review(self, action: Action, store: dict[str, Any]) -> Action:
            calls.append(self._name)
            return action

    class _ContributingEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> GuardContribution:
            return GuardContribution(
                guards=(
                    ("first", _Recorder("first")),
                    ("second", _Recorder("second")),
                ),
                warnings=("collision model is running without table geometry",),
            )

    embodiment = _ContributingEmbodiment()
    guard, active, warnings = _build_guardrails(embodiment.info.action_space, None, embodiment)
    guard.review(Action(data=np.array([0.01, 0.01])), {})

    assert calls == ["first", "second"]
    assert active == ["clamp", "delta-limit", "first", "second"]
    assert warnings == ["collision model is running without table geometry"]


def test_warnings_only_contribution_keeps_the_generic_chain(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import argparse

    import numpy as np

    from inspect_robots.cli import _build_and_announce_guardrails
    from inspect_robots.guard import GuardContribution
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box
    from inspect_robots.types import Action

    class _WarningEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> GuardContribution:
            return GuardContribution(warnings=("collision guardrail unavailable",))

    embodiment = _WarningEmbodiment()
    args = argparse.Namespace(disable_guardrails=False, max_action_delta=None)
    guard = _build_and_announce_guardrails(args, embodiment.info.action_space, embodiment)
    assert guard is not None
    action = Action(data=np.array([0.01, 0.01]))

    assert guard.review(action, {}) is action
    captured = capsys.readouterr()
    assert captured.out == "guardrails: clamp + delta-limit\n"
    assert captured.err == "guardrails warning: collision guardrail unavailable\n"


def test_non_callable_guardrail_hook_is_a_hard_error() -> None:
    from inspect_robots.cli import _build_guardrails
    from inspect_robots.mock import CubePickEmbodiment

    class _BrokenEmbodiment(CubePickEmbodiment):
        contribute_guards = 7

    embodiment = _BrokenEmbodiment()
    with pytest.raises(SystemExit, match=r"cubepick.*int"):
        _build_guardrails(embodiment.info.action_space, None, embodiment)


def test_the_pre_paper_guardrail_hook_is_a_hard_error() -> None:
    from inspect_robots.cli import _build_guardrails
    from inspect_robots.mock import CubePickEmbodiment

    class _UnmigratedEmbodiment(CubePickEmbodiment):
        def contribute_guardrails(self, action_space: object) -> object:
            raise AssertionError("never called")

    embodiment = _UnmigratedEmbodiment()
    with pytest.raises(SystemExit, match=r"cubepick.*contribute_guardrails.*contribute_guards"):
        _build_guardrails(embodiment.info.action_space, None, embodiment)


def test_the_pre_paper_hook_on_an_embodiment_base_subclass_is_a_hard_error() -> None:
    from inspect_robots.cli import _build_guardrails
    from inspect_robots.embodiment import EmbodimentBase
    from inspect_robots.mock import CubePickEmbodiment

    cube = CubePickEmbodiment()

    class _UnmigratedBase(EmbodimentBase):
        info = cube.info

        def reset(self, scene: Any, *, seed: int | None = None) -> Any:
            raise AssertionError("never called")

        def step(self, action: Any) -> Any:
            raise AssertionError("never called")

        def contribute_guardrails(self, action_space: object) -> object:
            raise AssertionError("never called")

    class _Migrated(_UnmigratedBase):
        def contribute_guards(self, action_space: Any) -> Any:
            from inspect_robots.guard import GuardContribution

            return GuardContribution()

    with pytest.raises(SystemExit, match=r"contribute_guardrails.*contribute_guards"):
        _build_guardrails(cube.info.action_space, None, _UnmigratedBase())
    # An override of the new hook is a migrated adapter, even with the old name left behind.
    _, active, _ = _build_guardrails(cube.info.action_space, None, _Migrated())
    assert active == ["clamp", "delta-limit"]


def test_none_guardrail_hook_is_a_hard_error() -> None:
    from inspect_robots.cli import _build_guardrails
    from inspect_robots.mock import CubePickEmbodiment

    class _BrokenEmbodiment(CubePickEmbodiment):
        contribute_guards = None

    embodiment = _BrokenEmbodiment()
    with pytest.raises(SystemExit, match=r"cubepick.*NoneType"):
        _build_guardrails(embodiment.info.action_space, None, embodiment)


def test_wrong_guardrail_contribution_type_is_a_hard_error() -> None:
    from inspect_robots.cli import _build_guardrails
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box

    class _BrokenEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> object:
            return "not a contribution"

    embodiment = _BrokenEmbodiment()
    with pytest.raises(SystemExit, match=r"cubepick.*str"):
        _build_guardrails(embodiment.info.action_space, None, embodiment)


def test_contribution_is_the_only_gate_for_an_unbounded_space() -> None:
    import numpy as np

    from inspect_robots.cli import _build_guardrails
    from inspect_robots.guard import GuardChain, GuardContribution
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box
    from inspect_robots.types import Action

    calls: list[Action] = []

    class _OnlyGate:
        def review(self, action: Action, store: dict[str, Any]) -> Action:
            calls.append(action)
            return action

    class _ContributingEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> GuardContribution:
            return GuardContribution(guards=(("only-gate", _OnlyGate()),))

    embodiment = _ContributingEmbodiment()
    space = Box(shape=(2,))
    guard, active, warnings = _build_guardrails(space, None, embodiment)
    action = Action(data=np.array([4.0, 5.0]))

    assert isinstance(guard, GuardChain)
    assert guard.review(action, {}) is action
    assert calls == [action]
    assert active == ["only-gate"]
    assert not any("no guardrails" in warning for warning in warnings)


def test_disable_guardrails_does_not_invoke_contribution(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import argparse

    from inspect_robots.cli import _build_and_announce_guardrails
    from inspect_robots.guard import GuardContribution
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box

    calls: list[Box] = []

    class _ContributingEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> GuardContribution:
            calls.append(action_space)
            return GuardContribution()

    embodiment = _ContributingEmbodiment()
    args = argparse.Namespace(disable_guardrails=True, max_action_delta=None)

    guard = _build_and_announce_guardrails(args, embodiment.info.action_space, embodiment)
    assert guard is None
    assert calls == []
    assert "guardrails: disabled" in capsys.readouterr().out


def test_embodiment_base_default_matches_an_absent_hook() -> None:
    from inspect_robots.cli import _build_guardrails
    from inspect_robots.embodiment import EmbodimentBase
    from inspect_robots.guard import GuardContribution
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.scene import Scene
    from inspect_robots.types import Action, StepResult

    class _BaseEmbodiment(EmbodimentBase):
        def __init__(self) -> None:
            self._delegate = CubePickEmbodiment()
            self.info = self._delegate.info

        def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
            return self._delegate.reset(scene, seed=seed)

        def step(self, action: Action) -> StepResult:
            return self._delegate.step(action)

    absent = CubePickEmbodiment()
    base = _BaseEmbodiment()

    _, absent_active, absent_warnings = _build_guardrails(absent.info.action_space, None, absent)
    _, base_active, base_warnings = _build_guardrails(base.info.action_space, None, base)

    assert base.contribute_guards(base.info.action_space) == GuardContribution()
    assert (base_active, base_warnings) == (absent_active, absent_warnings)


def test_guardrail_contribution_conformance_passes_absent_and_valid_hooks() -> None:
    from inspect_robots.conformance import (
        assert_guardrail_contribution_conformant,
        check_guardrail_contribution,
    )
    from inspect_robots.guard import GuardContribution
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box

    class _ValidEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> GuardContribution:
            return GuardContribution()

    absent = CubePickEmbodiment()
    valid = _ValidEmbodiment()

    assert check_guardrail_contribution(absent, absent.info.action_space).ok
    assert check_guardrail_contribution(valid, valid.info.action_space).ok
    assert_guardrail_contribution_conformant(valid, valid.info.action_space)


def test_guardrail_contribution_conformance_flags_the_pre_paper_hook() -> None:
    from inspect_robots.conformance import check_guardrail_contribution
    from inspect_robots.mock import CubePickEmbodiment

    class _Unmigrated(CubePickEmbodiment):
        def contribute_guardrails(self, action_space: object) -> object:
            raise AssertionError("never called")

    unmigrated = _Unmigrated()
    report = check_guardrail_contribution(unmigrated, unmigrated.info.action_space)
    assert not report.ok
    assert "contribute_guardrails" in report.summary()


def test_guardrail_contribution_conformance_reports_bad_hooks() -> None:
    from inspect_robots.conformance import (
        assert_guardrail_contribution_conformant,
        check_guardrail_contribution,
    )
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.spaces import Box

    class _NonCallableEmbodiment(CubePickEmbodiment):
        contribute_guards = 7

    class _WrongTypeEmbodiment(CubePickEmbodiment):
        def contribute_guards(self, action_space: Box) -> object:
            return "not a contribution"

    non_callable = _NonCallableEmbodiment()
    wrong_type = _WrongTypeEmbodiment()

    report = check_guardrail_contribution(non_callable, non_callable.info.action_space)
    assert not report.ok
    assert "int" in report.summary()

    report = check_guardrail_contribution(wrong_type, wrong_type.info.action_space)
    assert not report.ok
    assert "str" in report.summary()
    with pytest.raises(AssertionError, match="GuardContribution"):
        assert_guardrail_contribution_conformant(wrong_type, wrong_type.info.action_space)


def test_build_guardrails_threads_max_action_delta() -> None:
    import numpy as np

    from inspect_robots.cli import _build_guardrails
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.types import Action

    guard, _, _ = _build_guardrails(CubePickEmbodiment().info.action_space, 0.05)
    out = guard.review(Action(data=np.array([0.08, 0.0])), {})
    assert float(out.data[0]) == pytest.approx(0.05)
    assert out.meta.get("delta_clamped") is True


def test_build_guardrails_degrades_per_component() -> None:
    import numpy as np

    from inspect_robots.cli import _build_guardrails
    from inspect_robots.spaces import ActionSemantics, Box

    # Bounds-less absolute space (the isaacsim shape): nothing is applicable.
    bare = Box(shape=(2,), semantics=ActionSemantics("joint_pos"))
    _approver, active, warnings = _build_guardrails(bare, None)
    assert active == []
    assert any("no guardrails" in w for w in warnings)
    # ...but an explicit max delta re-enables the delta limiter.
    _, active, warnings = _build_guardrails(bare, 0.1)
    assert active == ["delta-limit"]
    assert not any("no guardrails" in w for w in warnings)

    # Semantics-less bounded space: clamp works, delta limiter refuses.
    blind = Box(shape=(2,), low=np.zeros(2), high=np.ones(2))
    _, active, warnings = _build_guardrails(blind, None)
    assert active == ["clamp"]
    assert any("semantics" in w for w in warnings)

    # Quat-repr pose space: the delta limiter names the rotation refusal.
    quat = Box(
        shape=(7,),
        low=np.full(7, -1.0),
        high=np.full(7, 1.0),
        semantics=ActionSemantics("eef_abs_pose", rotation_repr="quat_wxyz"),
    )
    _, active, warnings = _build_guardrails(quat, None)
    assert active == ["clamp"]
    assert any("rotation_repr" in w for w in warnings)


def test_cli_run_header_names_active_guardrails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert "guardrails: clamp + delta-limit" in capsys.readouterr().out


def test_cli_disable_guardrails_warns_loudly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "cubepick",
            "--log-dir",
            str(tmp_path),
            "--disable-guardrails",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "guardrails: disabled" in captured.out
    assert "WARNING" in captured.err and "guardrails" in captured.err


def test_cli_max_action_delta_conflicts_with_disable(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="disable-guardrails"):
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
                "--disable-guardrails",
                "--max-action-delta",
                "0.1",
            ]
        )


@pytest.mark.parametrize("value", ["-1", "0", "inf", "nan"])
def test_cli_run_rejects_invalid_max_action_delta(value: str, tmp_path: Path) -> None:
    """An explicit malformed --max-action-delta fails fast (#154), not a soft warning:
    it is a CLI input error, distinct from a derived limit an embodiment's space
    cannot support (test_cli_degraded_guardrails_warn_but_run stays a warning)."""
    with pytest.raises(SystemExit, match="finite and > 0"):
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
                "--max-action-delta",
                value,
            ]
        )


@pytest.mark.parametrize("value", ["-1", "0", "inf", "nan"])
def test_cli_eval_set_rejects_invalid_max_action_delta(value: str) -> None:
    """Same guard as run, exercised through eval-set's shared conflict check (#154)."""
    with pytest.raises(SystemExit, match="finite and > 0"):
        main(["eval-set", "cubepick-reach", "--max-action-delta", value])


@pytest.mark.parametrize("value", ["-1", "-0.5", "inf", "nan"])
def test_cli_run_rejects_invalid_fail_on_error(value: str, tmp_path: Path) -> None:
    """An out-of-range --fail-on-error is rejected rather than silently reinterpreted.

    A negative reaches ``errors >= fail_on_error`` and halts on the first error
    like ``1``; a NaN fails every comparison and never halts. ``0`` stays valid —
    it is the documented "never halt" value — so it is not in this list.
    """
    with pytest.raises(SystemExit, match="finite and >= 0"):
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
                "--fail-on-error",
                value,
            ]
        )


@pytest.mark.parametrize("value", ["-1", "-0.5", "inf", "nan"])
def test_cli_eval_set_rejects_invalid_fail_on_error(value: str) -> None:
    """Same guard as run, exercised through eval-set's shared conflict check."""
    with pytest.raises(SystemExit, match="finite and >= 0"):
        main(["eval-set", "cubepick-reach", "--fail-on-error", value])


def test_cli_degraded_guardrails_warn_but_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A semantics-less, bounds-less action space: every guardrail component
    # refuses, the CLI says so on stderr, and the run still proceeds.
    from dataclasses import replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.spaces import Box

    class _BareSpaceEmbodiment(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self.info = replace(self.info, action_space=Box(shape=(2,)))

    embodiment_decorator("bare-cubepick")(_BareSpaceEmbodiment)
    rc = main(
        [
            "run",
            "--task",
            "cubepick-reach",
            "--policy",
            "scripted",
            "--embodiment",
            "bare-cubepick",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "guardrails: none active" in captured.out
    assert "no guardrails" in captured.err


def test_guided_error_mentions_config_set() -> None:
    with pytest.raises(SystemExit, match="inspect-robots config set policy") as excinfo:
        main(["run", "--instruction", "reach the cube"])
    assert "inspect-robots setup" in str(excinfo.value)


# --- config set / show (plan 0008 §3e) ----------------------------------------


def test_config_show_honors_config_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", "placeholder")
    path = tmp_path / "rig-b.ini"
    path.write_text("[defaults]\npolicy = rig-b\n", encoding="utf-8")

    assert main(["config", "show", "--config", str(path)]) == 0

    out = capsys.readouterr().out
    assert "policy: rig-b" in out
    assert f"policy: rig-b  ({path})" in out


def test_config_set_honors_config_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", "placeholder")
    path = tmp_path / "rig-b.ini"
    xdg = tmp_path / "decoy"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

    assert main(["config", "set", "policy", "x", "--config", str(path)]) == 0

    assert "policy = x" in path.read_text(encoding="utf-8")
    assert not (xdg / "inspect-robots" / "config.ini").exists()


def test_config_flag_beats_env_var(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", "placeholder")
    path_a = tmp_path / "rig-a.ini"
    path_b = tmp_path / "rig-b.ini"
    path_a.write_text("[defaults]\npolicy = rig-a\n", encoding="utf-8")
    path_b.write_text("[defaults]\npolicy = rig-b\n", encoding="utf-8")
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", str(path_a))

    assert main(["config", "show", "--config", str(path_b)]) == 0

    out = capsys.readouterr().out
    assert f"policy: rig-b  ({path_b})" in out
    assert "rig-a" not in out


def test_config_flag_expands_tilde(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", "placeholder")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    path = tmp_path / "rig.ini"
    path.write_text("[defaults]\npolicy = tilde-rig\n", encoding="utf-8")

    assert main(["config", "show", "--config", "~/rig.ini"]) == 0

    assert f"policy: tilde-rig  ({path})" in capsys.readouterr().out


def test_config_flag_anchors_relative_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rig.ini"
    path.write_text("[defaults]\npolicy = relative-rig\n", encoding="utf-8")
    monkeypatch.setenv("INSPECT_ROBOTS_CONFIG", "placeholder")

    assert main(["config", "show", "--config", "rig.ini"]) == 0

    assert "policy: relative-rig" in capsys.readouterr().out
    assert os.environ["INSPECT_ROBOTS_CONFIG"] == str(path)


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--config", "p"],
        ["eval-set", "t", "--config", "p"],
        ["doctor", "--config", "p"],
        ["setup", "--config", "p"],
        ["config", "set", "policy", "x", "--config", "p"],
        ["config", "show", "--config", "p"],
    ],
)
def test_config_flag_is_wired_to_every_config_reading_subcommand(argv: list[str]) -> None:
    args = cli.build_parser().parse_args(argv)

    assert args.config == "p"


def test_no_config_flag_leaves_environ_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INSPECT_ROBOTS_CONFIG", raising=False)

    assert main(["list"]) == 0

    assert "INSPECT_ROBOTS_CONFIG" not in os.environ


def test_cli_config_set_writes_and_show_reads(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["config", "set", "embodiment", "cubepick"]) == 0
    assert main(["config", "set", "policy", "scripted"]) == 0
    path = _hermetic_defaults / "inspect-robots" / "config.ini"
    body = path.read_text(encoding="utf-8")
    assert "embodiment = cubepick" in body and "policy = scripted" in body
    capsys.readouterr()
    assert main(["config", "show"]) == 0
    out = capsys.readouterr().out
    assert f"embodiment: cubepick  ({path})" in out
    assert "sim_embodiment: (unset)" in out
    assert "rerun_save: True" in out


def test_cli_config_set_preserves_unknown_sections(_hermetic_defaults: Path) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\nscorer = success_at_end\n[embodiment.args]\nleft_channel = can2\n",
    )
    assert main(["config", "set", "embodiment", "cubepick"]) == 0
    body = (_hermetic_defaults / "inspect-robots" / "config.ini").read_text(encoding="utf-8")
    assert "[embodiment.args]" in body and "left_channel = can2" in body
    assert "scorer = success_at_end" in body
    assert "embodiment = cubepick" in body


def test_cli_config_set_validates_values(_hermetic_defaults: Path) -> None:
    with pytest.raises(SystemExit, match="max_steps"):
        main(["config", "set", "max_steps", "zero"])
    with pytest.raises(SystemExit, match="store_frames"):
        main(["config", "set", "store_frames", "maybe"])
    # Unknown keys are rejected by argparse itself (exit code 2).
    with pytest.raises(SystemExit) as excinfo:
        main(["config", "set", "frobnicate", "1"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit, match="rerun"):
        main(["config", "set", "rerun", "sometimes"])
    with pytest.raises(SystemExit, match="rerun_save"):
        main(["config", "set", "rerun_save", "sometimes"])
    # Valid values round-trip.
    assert main(["config", "set", "max_steps", "50"]) == 0
    assert main(["config", "set", "store_frames", "true"]) == 0
    assert main(["config", "set", "rerun", "true"]) == 0
    assert main(["config", "set", "rerun_save", "false"]) == 0


def test_cli_config_set_rejects_bad_rerun_port(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="rerun_port must be an integer in 1-65535"):
        main(["config", "set", "rerun_port", "sometimes"])

    assert main(["config", "set", "rerun_port", "9877"]) == 0
    capsys.readouterr()
    assert main(["config", "show"]) == 0
    assert "rerun_port: 9877" in capsys.readouterr().out


def test_component_config_error_exits_cleanly(tmp_path: Path) -> None:
    """A factory's guided ConfigError must exit cleanly, not print a traceback."""
    from inspect_robots.errors import ConfigError
    from inspect_robots.registry import policy as policy_decorator

    @policy_decorator("misconfigured-policy")
    def _factory(**kwargs: object) -> object:
        raise ConfigError("no model configured.\nfix: set $SOME_KEY")

    with pytest.raises(SystemExit, match="no model configured") as excinfo:
        main(
            [
                "run",
                "--instruction",
                "reach it",
                "--policy",
                "misconfigured-policy",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(tmp_path),
            ]
        )
    assert "Traceback" not in str(excinfo.value)


def test_component_type_error_from_config_args_exits_cleanly(
    _hermetic_defaults: Path, tmp_path: Path
) -> None:
    """Invalid persisted kwargs must identify their component and both sources."""
    from inspect_robots.registry import policy as policy_decorator

    name = "strict-args-policy-for-cli-test"

    @policy_decorator(name)
    def _factory() -> ScriptedPolicy:
        return ScriptedPolicy()

    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        f"policy = {name}\n"
        "embodiment = cubepick\n"
        "scorer = success_at_end\n"
        "[policy.args]\n"
        "typoed_option = 1\n",
    )
    try:
        with pytest.raises(SystemExit) as excinfo:
            main(["reach it", "--log-dir", str(tmp_path)])
    finally:
        reg._FACTORIES["policy"].pop(name)

    message = str(excinfo.value)
    assert f"invalid arguments for policy {name!r}" in message
    assert "unexpected keyword argument 'typoed_option'" in message
    assert "[policy.args]" in message and "-P k=v" in message
    assert "Traceback" not in message


def test_sim_embodiment_type_error_names_sim_args_section(
    _hermetic_defaults: Path, tmp_path: Path
) -> None:
    """Invalid sim kwargs must identify the sim-specific config section."""
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator

    name = "strict-args-sim-embodiment-for-cli-test"

    @embodiment_decorator(name)
    def _factory() -> CubePickEmbodiment:
        return CubePickEmbodiment()

    _write_config(
        _hermetic_defaults,
        "[defaults]\n"
        "policy = scripted\n"
        "scorer = success_at_end\n"
        f"sim_embodiment = {name}\n"
        "[sim_embodiment.args]\n"
        "typoed_option = 1\n",
    )
    try:
        with pytest.raises(SystemExit) as excinfo:
            main(["reach it", "--sim", "--log-dir", str(tmp_path)])
    finally:
        reg._FACTORIES["embodiment"].pop(name)

    message = str(excinfo.value)
    assert f"invalid arguments for embodiment {name!r}" in message
    assert "unexpected keyword argument 'typoed_option'" in message
    assert "check [sim_embodiment.args]" in message
    assert "-E k=v" in message
    assert "check [embodiment.args]" not in message
    assert "Traceback" not in message


# --- doctor (adapter conformance) ---------------------------------------------


def test_doctor_passes_on_conformant_embodiment(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", "--embodiment", "cubepick"]) == 0
    assert "conformant" in capsys.readouterr().out


def test_doctor_reports_missing_runtime_requirement_before_conformance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator

    name = "missing-runtime-doctor-cubepick"

    class _MissingRuntimeCubePick(CubePickEmbodiment):
        RUNTIME_REQUIREMENTS: ClassVar[dict[str, str]] = {
            "definitely_missing_xyz": "uv pip install thing"
        }

    embodiment_decorator(name)(_MissingRuntimeCubePick)
    assert main(["doctor", "--embodiment", name]) == 1
    out = capsys.readouterr().out
    error = "[error] runtime-requirement: definitely_missing_xyz missing → uv pip install thing"
    assert error in out
    assert out.index(error) < out.index("conformant")


def test_doctor_accepts_present_runtime_requirements(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator

    name = "present-runtime-doctor-cubepick"

    class _PresentRuntimeCubePick(CubePickEmbodiment):
        RUNTIME_REQUIREMENTS: ClassVar[dict[str, str]] = {"os": "install os"}

    embodiment_decorator(name)(_PresentRuntimeCubePick)
    assert main(["doctor", "--embodiment", name]) == 0
    assert "runtime-requirement" not in capsys.readouterr().out


def test_doctor_unknown_embodiment_keeps_guided_exit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    name = "definitely-missing-doctor-embodiment"

    with pytest.raises(SystemExit, match=f"no embodiment named '{name}'") as excinfo:
        main(["doctor", "--embodiment", name])

    message = str(excinfo.value)
    assert "available:" in message
    assert "cubepick" in message
    assert "Traceback" not in message
    assert f"embodiment: {name} (--embodiment)" in capsys.readouterr().out


def test_doctor_fails_on_nonconformant_embodiment(capsys: pytest.CaptureFixture[str]) -> None:
    from dataclasses import replace

    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator
    from inspect_robots.spaces import Box

    class _UndeclaredEmbodiment(CubePickEmbodiment):
        def __init__(self) -> None:
            super().__init__()
            self.info = replace(self.info, action_space=Box(shape=(2,)))

    embodiment_decorator("undeclared-cubepick")(_UndeclaredEmbodiment)
    assert main(["doctor", "--embodiment", "undeclared-cubepick"]) == 1
    out = capsys.readouterr().out
    assert "[error] semantics" in out and "[error] bounds" in out


def test_doctor_uses_default_embodiment_and_guides_when_unset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="no embodiment given"):
        main(["doctor"])
    monkeypatch.setenv(ENV_EMBODIMENT, "cubepick")
    assert main(["doctor"]) == 0
    assert "cubepick" in capsys.readouterr().out


def _register_device_embodiment(name: str) -> None:
    from inspect_robots.conformance import DeviceSlot
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator

    class _DeviceCubePick(CubePickEmbodiment):
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = (
            DeviceSlot(arg="wrist_cam", kind="v4l2", label="wrist camera"),
            DeviceSlot(arg="gripper", kind="serial", label="gripper serial"),
        )

        def __init__(self, **_kwargs: Any) -> None:
            super().__init__()

    embodiment_decorator(name)(_DeviceCubePick)


def test_doctor_reports_missing_device_paths_together(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_device_embodiment("device-doctor-missing")
    rc = main(
        [
            "doctor",
            "--embodiment",
            "device-doctor-missing",
            "-E",
            f"wrist_cam={tmp_path / 'no-cam'}",
            "-E",
            f"gripper={tmp_path / 'no-serial'}",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "[error] device: wrist camera (wrist_cam): v4l2 path" in out
    assert "[error] device: gripper serial (gripper): serial path" in out
    assert out.index("device: wrist camera") < out.index("conformant")


def test_doctor_passes_when_configured_device_paths_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cam = tmp_path / "cam"
    cam.write_text("", encoding="utf-8")
    gripper = tmp_path / "gripper"
    gripper.write_text("", encoding="utf-8")
    _register_device_embodiment("device-doctor-present")
    rc = main(
        [
            "doctor",
            "--embodiment",
            "device-doctor-present",
            "-E",
            f"wrist_cam={cam}",
            "-E",
            f"gripper={gripper}",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "[error] device" not in out


def test_doctor_reports_unreadable_device_path_and_continues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    locked = tmp_path / "locked" / "cam0"
    real_exists = Path.exists

    def failing_exists(self: Path, *args: Any, **kwargs: Any) -> bool:
        if self == locked:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", failing_exists)
    _register_device_embodiment("device-doctor-unreadable")
    rc = main(
        [
            "doctor",
            "--embodiment",
            "device-doctor-unreadable",
            "-E",
            f"wrist_cam={locked}",
            "-E",
            f"gripper={tmp_path / 'no-serial'}",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "[error] device: wrist camera (wrist_cam): v4l2 path" in out
    assert "could not be checked: Permission denied" in out
    assert "[error] device: gripper serial (gripper): serial path" in out
    assert out.index("device: gripper serial") < out.index("conformant")


def test_doctor_ignores_config_args_for_a_different_embodiment(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The issue-#44 repro: a lab machine's persisted rig args must not crash a
    # conformance check of an unrelated, explicitly-selected embodiment.
    _write_config(
        _hermetic_defaults,
        "[defaults]\nembodiment = yam-arms\n[embodiment.args]\nrest_pose = 0.5\n",
    )
    assert main(["doctor", "--embodiment", "cubepick"]) == 0
    captured = capsys.readouterr()
    assert "conformant" in captured.out
    assert "note: ignoring [embodiment.args] for 'cubepick': they apply to 'yam-arms'" in (
        captured.err
    )


def test_doctor_config_args_without_a_default_owner_never_apply(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An [embodiment.args] section with no [defaults] embodiment has no owner,
    # so it applies to nothing (and says so).
    _write_config(_hermetic_defaults, "[embodiment.args]\nrest_pose = 0.5\n")
    assert main(["doctor", "--embodiment", "cubepick"]) == 0
    err = capsys.readouterr().err
    assert "no default embodiment is configured" in err


def test_doctor_closes_the_embodiment_it_constructs() -> None:
    from inspect_robots.mock import CubePickEmbodiment
    from inspect_robots.registry import embodiment as embodiment_decorator

    closed: list[str] = []

    class _ClosableCubePick(CubePickEmbodiment):
        def close(self) -> None:
            closed.append("closed")

    embodiment_decorator("closable-doctor-cubepick")(_ClosableCubePick)
    assert main(["doctor", "--embodiment", "closable-doctor-cubepick"]) == 0
    assert closed == ["closed"]


def test_doctor_reports_unresolved_policy_and_still_checks_embodiment(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = definitely-missing-doctor-policy\nembodiment = cubepick\n",
    )
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    finding = "[error] resolution: no policy named 'definitely-missing-doctor-policy'; available: ["
    assert finding in out
    assert "'scripted'" in out[out.index(finding) :].splitlines()[0]
    assert "cubepick: conformant" in out


def test_doctor_reports_every_unresolved_configured_name_together(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = no-such-policy\nembodiment = cubepick\n"
        "sim_embodiment = no-such-sim\nscorer = no-such-scorer\ngrader = no-such-grader\n",
    )
    main(["doctor"])
    out = capsys.readouterr().out
    assert "resolution: no policy named 'no-such-policy'; available: [" in out
    assert "sim_embodiment: no-such-sim" in out
    sim_finding = "resolution: no embodiment named 'no-such-sim'; available: ["
    assert "'cubepick'" in out[out.index(sim_finding) :].splitlines()[0]
    assert "resolution: no scorer named 'no-such-scorer'; available: [" in out
    assert "resolution: no grader named 'no-such-grader'; available: [" in out


def test_doctor_reports_unresolved_policy_before_unknown_embodiment_guided_exit(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(
        _hermetic_defaults,
        "[defaults]\npolicy = no-such-policy\nembodiment = no-such-embodiment\n",
    )
    with pytest.raises(SystemExit, match="no embodiment named 'no-such-embodiment'"):
        main(["doctor"])
    assert "resolution: no policy named 'no-such-policy'; available: [" in capsys.readouterr().out


def test_doctor_reports_unresolved_policy_before_unset_embodiment_guided_exit(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(_hermetic_defaults, "[defaults]\npolicy = no-such-policy\n")
    with pytest.raises(SystemExit, match="no embodiment given"):
        main(["doctor"])
    assert "resolution: no policy named 'no-such-policy'; available: [" in capsys.readouterr().out


def test_doctor_skips_grader_none_and_unset_kinds(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(_hermetic_defaults, "[defaults]\nembodiment = cubepick\ngrader = none\n")
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "policy:" not in out
    assert "sim_embodiment:" not in out
    assert "scorer:" not in out
    assert "grader:" not in out


def test_doctor_reports_missing_policy_runtime_requirement_before_construction(
    _hermetic_defaults: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from inspect_robots.errors import ConfigError

    name = "missing-runtime-doctor-policy"

    class _MissingRuntimePolicy(ScriptedPolicy):
        RUNTIME_REQUIREMENTS: ClassVar[dict[str, str]] = {
            "definitely_missing_policy_dep": "uv pip install policy-thing"
        }

    class _UnconstructableEmbodiment:
        def __init__(self) -> None:
            raise ConfigError("embodiment cannot construct itself")

    monkeypatch.setitem(reg._FACTORIES["policy"], name, _MissingRuntimePolicy)
    monkeypatch.setitem(
        reg._FACTORIES["embodiment"],
        "unconstructable-doctor-embodiment",
        _UnconstructableEmbodiment,
    )
    _write_config(
        _hermetic_defaults,
        f"[defaults]\npolicy = {name}\nembodiment = unconstructable-doctor-embodiment\n",
    )
    with pytest.raises(SystemExit, match="embodiment cannot construct itself"):
        main(["doctor"])
    assert (
        "[error] runtime-requirement: definitely_missing_policy_dep missing → "
        "uv pip install policy-thing"
    ) in capsys.readouterr().out


# Plan 0049 / issue #320: a trial the policy ends via done()/give_up() must be
# graded on every attended path, whatever the scorer.


class _DoneStopperPolicy(ScriptedPolicy):
    """Request a policy stop ('done') on the first inference, like agent done()."""

    def act(self, observation: Observation) -> ActionChunk:
        """Stamp the agent-style stop request onto the scripted action."""
        chunk = super().act(observation)
        return ActionChunk(
            actions=[
                dataclasses.replace(a, meta={**a.meta, "request_stop": True, "stop_reason": "done"})
                for a in chunk.actions
            ]
        )


def _register_stopper(name: str) -> None:
    reg.policy(name)(_DoneStopperPolicy)


def _single_scene_task_factory() -> Any:
    from inspect_robots.scene import Scene
    from inspect_robots.scorer import episode_length
    from inspect_robots.task import Task

    return Task(
        name="stopper-task-for-test",
        scenes=[Scene(id="s0", instruction="reach", init_seed=0)],
        scorer=episode_length(),
        max_steps=40,
    )


def test_agent_stop_prompts_on_adhoc_run_with_non_operator_scorer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_name = "done-stopper-adhoc"
    _register_stopper(policy_name)
    _tty_stdin(monkeypatch)
    answers = iter(["y", "stopped itself cleanly"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "reach the cube",
                "--scorer",
                "episode_length",
                "--policy",
                policy_name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
    assert rc == 0
    assert "note: this trial ended early ('done')" in capsys.readouterr().out
    log = _read_only_log(log_dir)
    assert log.samples[0].operator_judgements == ("y",)
    assert log.samples[0].operator_notes == ("stopped itself cleanly",)


def test_agent_stop_prompts_on_registered_task_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_name = "done-stopper-task"
    _register_stopper(policy_name)
    reg.task("stopper-task-for-test")(_single_scene_task_factory)
    _tty_stdin(monkeypatch)
    answers = iter(["n", "gave up on contact"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "run",
                "--task",
                "stopper-task-for-test",
                "--policy",
                policy_name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
        reg._FACTORIES["task"].pop("stopper-task-for-test", None)
    assert rc == 0
    log = _read_only_log(log_dir)
    assert log.samples[0].operator_judgements == ("n",)
    assert log.samples[0].operator_notes == ("gave up on contact",)
    capsys.readouterr()


def test_agent_stop_prompts_on_eval_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_name = "done-stopper-eval-set"
    _register_stopper(policy_name)
    reg.task("stopper-task-for-test")(_single_scene_task_factory)
    _tty_stdin(monkeypatch)
    answers = iter(["partial", "half the reach"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "eval-set",
                "stopper-task-for-test",
                "--policy",
                policy_name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
        reg._FACTORIES["task"].pop("stopper-task-for-test", None)
    assert rc == 0
    log = _read_only_log(log_dir)
    assert log.samples[0].operator_judgements == ("partial",)
    assert log.samples[0].operator_notes == ("half the reach",)
    capsys.readouterr()


def test_grader_none_suppresses_prompt_on_attended_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_name = "done-stopper-none"
    _register_stopper(policy_name)
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(
        "builtins.input", lambda _prompt: pytest.fail("--grader none must not prompt")
    )
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "reach the cube",
                "--scorer",
                "episode_length",
                "--grader",
                "none",
                "--policy",
                policy_name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
    assert rc == 0
    assert _read_only_log(log_dir).samples[0].operator_judgements == (None,)
    capsys.readouterr()


@pytest.mark.parametrize("suppress", ["no_prompt_flag", "no_tty"])
def test_config_operator_grader_downgrades_when_run_cannot_be_attended(
    suppress: str,
    _hermetic_defaults: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_config(_hermetic_defaults, "[defaults]\ngrader = operator\n")
    policy_name = f"done-stopper-downgrade-{suppress}"
    _register_stopper(policy_name)
    extra: list[str] = []
    if suppress == "no_prompt_flag":
        _tty_stdin(monkeypatch)
        extra = ["--no-prompt"]
    else:
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr(
        "builtins.input", lambda _prompt: pytest.fail("downgraded grader must not prompt")
    )
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "reach the cube",
                "--scorer",
                "episode_length",
                "--policy",
                policy_name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
                *extra,
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
    assert rc == 0
    assert "grading is off for this run" in capsys.readouterr().err
    assert _read_only_log(log_dir).samples[0].operator_judgements == (None,)


def test_config_grader_none_disables_grading(
    _hermetic_defaults: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_config(_hermetic_defaults, "[defaults]\ngrader = none\n")
    policy_name = "done-stopper-config-none"
    _register_stopper(policy_name)
    _tty_stdin(monkeypatch)
    monkeypatch.setattr(
        "builtins.input", lambda _prompt: pytest.fail("config grader none must not prompt")
    )
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "reach the cube",
                "--scorer",
                "episode_length",
                "--policy",
                policy_name,
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["policy"].pop(policy_name, None)
    assert rc == 0
    assert _read_only_log(log_dir).samples[0].operator_judgements == (None,)


def test_no_prompt_with_explicit_operator_grader_is_a_conflict() -> None:
    with pytest.raises(SystemExit, match="drop one"):
        main(
            [
                "run",
                "--task",
                "cubepick-reach",
                "--no-prompt",
                "--grader",
                "operator",
            ]
        )


def test_explicit_custom_config_grader_is_honored_unattended(
    _hermetic_defaults: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from inspect_robots.rollout import Record
    from inspect_robots.scene import Scene

    graded: list[str] = []

    class _MarkerGrader:
        name = "marker"

        def grade(self, record: Record, scene: Scene) -> None:
            graded.append(record.scene_id)
            record.operator_judgement = "y"

    reg.grader("marker-for-test")(_MarkerGrader)
    _write_config(_hermetic_defaults, "[defaults]\ngrader = marker-for-test\n")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    log_dir = tmp_path / "logs"
    try:
        rc = main(
            [
                "reach the cube",
                "--scorer",
                "episode_length",
                "--max-steps",
                "3",
                "--policy",
                "scripted",
                "--embodiment",
                "cubepick",
                "--log-dir",
                str(log_dir),
            ]
        )
    finally:
        reg._FACTORIES["grader"].pop("marker-for-test", None)
    assert rc == 0
    assert graded == ["scene-0"]
    assert _read_only_log(log_dir).samples[0].operator_judgements == ("y",)


def test_list_includes_graders(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", "graders"]) == 0
    assert "operator" in capsys.readouterr().out


# --- -G grader args and [grader.args] (plan 0069) ------------------------------


def _run_adhoc_args(log_dir: Path) -> list[str]:
    return [
        "reach the cube",
        "--scorer",
        "episode_length",
        "--max-steps",
        "3",
        "--policy",
        "scripted",
        "--embodiment",
        "cubepick",
        "--log-dir",
        str(log_dir),
    ]


def _register_argcap_grader(captured: list[dict[str, object]]) -> None:
    from inspect_robots.rollout import Record
    from inspect_robots.scene import Scene

    class _ArgcapGrader:
        name = "argcap"

        def grade(self, record: Record, scene: Scene) -> None:
            record.operator_judgement = "y"

    def factory(**kwargs: object) -> _ArgcapGrader:
        captured.append(dict(kwargs))
        return _ArgcapGrader()

    reg.grader("argcap-test")(factory)


def test_grader_args_merge_config_then_cli_flags(
    _hermetic_defaults: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: list[dict[str, object]] = []
    _register_argcap_grader(captured)
    _write_config(
        _hermetic_defaults,
        "[defaults]\ngrader = argcap-test\n[grader.args]\nfoo = 1\nbar = base\n",
    )
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    try:
        assert main([*_run_adhoc_args(tmp_path / "logs"), "-G", "bar=cli"]) == 0
    finally:
        reg._FACTORIES["grader"].pop("argcap-test", None)
    assert captured == [{"foo": 1, "bar": "cli"}]


def test_grader_config_args_are_dropped_for_a_different_grader(
    _hermetic_defaults: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: list[dict[str, object]] = []
    _register_argcap_grader(captured)
    _write_config(_hermetic_defaults, "[grader.args]\nfoo = 1\n")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    try:
        rc = main([*_run_adhoc_args(tmp_path / "logs"), "--grader", "argcap-test", "-G", "x=2"])
    finally:
        reg._FACTORIES["grader"].pop("argcap-test", None)
    assert rc == 0
    assert captured == [{"x": 2}]
    assert "ignoring [grader.args]" in capsys.readouterr().err


def test_grader_args_on_operator_grader_exit_with_guidance(
    _hermetic_defaults: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match=r"invalid arguments for grader 'operator'.*-G"):
        main([*_run_adhoc_args(tmp_path / "logs"), "--grader", "operator", "-G", "model=x"])


def test_dangling_grader_args_exit_loudly(
    _hermetic_defaults: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match=r"-G requires a grader"):
        main([*_run_adhoc_args(tmp_path / "logs"), "-G", "model=x"])


def test_vlm_grader_without_api_key_exits_before_any_rollout(
    _hermetic_defaults: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    log_dir = tmp_path / "logs"
    with pytest.raises(SystemExit, match=r"no API key found in \$ANTHROPIC_API_KEY"):
        main([*_run_adhoc_args(log_dir), "--grader", "vlm", "-G", "model=judge"])
    assert not log_dir.exists()


def test_config_show_displays_the_grader_default(
    _hermetic_defaults: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_config(_hermetic_defaults, "[defaults]\ngrader = vlm\n")
    assert main(["config", "show"]) == 0
    out = capsys.readouterr().out
    assert "grader" in out
    assert "vlm" in out


def _survivor_log() -> EvalLog:
    """A tolerated run in which the only scene errored but one trial survived."""
    log = _step_limit_log(reasons=("success", None, None))
    scene = dataclasses.replace(log.samples[0], status="error", error="policy failed")
    return dataclasses.replace(
        log,
        results=dataclasses.replace(log.results, errored_trials=2),
        samples=(scene,),
    )


def test_run_summary_warns_when_no_scene_completed_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Issue #440: the status stays success, but the summary must say why to distrust it."""
    assert _run_with_synthesized_log(_survivor_log(), monkeypatch, tmp_path) == 0

    out = capsys.readouterr().out
    assert "warning: no scene completed cleanly (2 of 3 trial(s) errored)" in out


def test_inspect_warns_when_no_scene_completed_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_survivor_log(), tmp_path, "survivor.json")

    assert main(["inspect", str(path)]) == 0

    assert "warning: no scene completed cleanly" in capsys.readouterr().out


def test_inspect_does_not_warn_when_a_scene_completed_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_log(_step_limit_log(reasons=("success",)), tmp_path, "clean.json")

    assert main(["inspect", str(path)]) == 0

    assert "no scene completed cleanly" not in capsys.readouterr().out


def test_inspect_and_view_show_abstention_counts_beside_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A metric averaged over judged trials only must show how many abstained."""
    log = _step_limit_log(reasons=("success",))
    log = dataclasses.replace(
        log,
        results=dataclasses.replace(
            log.results,
            metrics={"judged": 0.5, "other": 1.0},
            abstentions={"judged": 3},
        ),
    )
    path = _write_log(log, tmp_path, "abstained.json")

    assert main(["inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "judged: 0.5 (3 abstained)" in out
    assert "other: 1\n" in out

    assert main(["view", str(path)]) == 0
    document = path.with_suffix(".html").read_text(encoding="utf-8")
    assert '<div class="stat-name">judged (3 abstained)</div>' in document
    assert '<div class="stat-name">other</div>' in document


@pytest.mark.parametrize("command", ["run", "eval-set"])
def test_vlm_preflight_rejection_exits_before_any_component_is_built(
    _hermetic_defaults: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """Plan 0085: a rejected grader stops the CLI before the robot is touched."""
    import inspect_robots._chatwire as chatwire

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        chatwire, "_urllib_post", lambda url, headers, body: (400, b'{"error": "bad effort"}')
    )

    def no_components(*args: object, **kwargs: object) -> object:
        raise AssertionError("components resolved despite a rejected preflight")

    monkeypatch.setattr(cli, "_resolve_components", no_components)
    log_dir = tmp_path / "logs"
    head = (
        _run_adhoc_args(log_dir)
        if command == "run"
        else ["eval-set", "cubepick-reach", "--log-dir", str(log_dir)]
    )
    with pytest.raises(SystemExit) as info:
        main([*head, "--grader", "vlm", "-G", "model=judge", "-G", "effort=none"])

    message = str(info.value.code)
    assert message.startswith(
        'grading preflight request failed with HTTP 400: {"error": "bad effort"}'
    )
    assert message.count("fix:") == 1
    assert "Traceback" not in capsys.readouterr().err
    assert not log_dir.exists()


def test_eval_set_summary_shows_why_a_run_with_metrics_failed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _step_limit_log(task="graded")
    log = dataclasses.replace(
        log,
        status="error",
        error="1 of 3 trial(s) ungraded: grader failed (HTTP 400)",
        results=dataclasses.replace(log.results, metrics={"operator": 1.0}),
    )
    cli._print_eval_set_summary(False, [log], "logs")
    out = capsys.readouterr().out
    assert "operator=1  (1 of 3 trial(s) ungraded: grader failed (HTTP 400))" in out
