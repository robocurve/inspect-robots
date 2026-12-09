"""Plugin scaffold: generation, validation, and generated-package behavior."""

from __future__ import annotations

import ast
import importlib
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

import inspect_robots.registry as reg
from inspect_robots._scaffold import SCAFFOLD_KINDS, init_plugin
from inspect_robots.cli import main
from inspect_robots.conformance import check_plugin
from inspect_robots.scene import Scene
from inspect_robots.task import Task

_GROUPS = {"policy": "inspect_robots.policies", "embodiment": "inspect_robots.embodiments"}


def _generate(tmp_path: Path, name: str, kind: str) -> Path:
    return init_plugin(name, kind, tmp_path / f"inspect-robots-{name}")


def _load_generated(
    root: Path, name: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> ModuleType:
    """Import a generated package from its src tree and register its factory."""
    module = name.replace("-", "_")
    module_name = f"inspect_robots_{module}"
    monkeypatch.syspath_prepend(str(root / "src"))
    imported = importlib.import_module(module_name)
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.delitem(sys.modules, f"{module_name}.{kind}", raising=False)
    factory = getattr(imported, f"{module}_{kind}")
    monkeypatch.setitem(reg._FACTORIES[kind], name, factory)
    return imported


def test_init_generates_installable_layout_for_both_kinds(tmp_path: Path) -> None:
    for kind in SCAFFOLD_KINDS:
        name = f"layout-{kind}-probe"
        root = _generate(tmp_path, name, kind)
        module = name.replace("-", "_")
        pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        assert pyproject["project"]["name"] == f"inspect-robots-{name}"
        assert pyproject["build-system"]["build-backend"] == "hatchling.build"
        entry_points = pyproject["project"]["entry-points"][_GROUPS[kind]]
        assert entry_points == {name: f"inspect_robots_{module}:{module}_{kind}"}
        assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
            f"src/inspect_robots_{module}"
        ]
        for relative in (
            "README.md",
            ".gitignore",
            f"src/inspect_robots_{module}/__init__.py",
            f"src/inspect_robots_{module}/{kind}.py",
            "tests/test_plugin.py",
        ):
            assert (root / relative).is_file(), relative
        readme = (root / "README.md").read_text(encoding="utf-8")
        assert "CONTRIBUTING" in readme
        assert f"inspect-robots list {_GROUPS[kind].split('.')[1]}" in readme
        test_source = (root / "tests/test_plugin.py").read_text(encoding="utf-8")
        ast.parse(test_source)  # the generated suite must be valid Python
        assert 'assert_plugin_conformant("' + kind + '", "' + name + '")' in test_source
        assert "def test_smoke_rollout" in test_source


def test_generated_policy_imports_conforms_and_smokes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inspect_robots import eval

    name = "gen-policy-probe"
    root = _generate(tmp_path, name, "policy")
    module = _load_generated(root, name, "policy", monkeypatch)
    assert hasattr(module, "GenPolicyProbePolicy")
    assert check_plugin("policy", name).ok

    task = Task(
        name="smoke",
        scenes=[Scene(id="s0", instruction="reach the cube")],
        scorer="success_at_end",
        max_steps=20,
    )
    (log,) = eval(task, policy=name, embodiment="cubepick", log_dir=str(tmp_path / "logs"))
    assert log.status == "success"
    assert log.results.metrics["success_at_end"] == 0.0


def test_generated_embodiment_imports_conforms_and_smokes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inspect_robots import eval

    name = "gen-embodiment-probe"
    root = _generate(tmp_path, name, "embodiment")
    module = _load_generated(root, name, "embodiment", monkeypatch)
    assert hasattr(module, "GenEmbodimentProbeEmbodiment")
    assert check_plugin("embodiment", name).ok

    task = Task(
        name="smoke",
        scenes=[Scene(id="s0", instruction="reach the cube")],
        scorer="success_at_end",
        max_steps=80,
    )
    (log,) = eval(task, policy="scripted", embodiment=name, log_dir=str(tmp_path / "logs"))
    assert log.status == "success"
    assert log.results.metrics["success_at_end"] == 1.0


def test_init_rejects_invalid_names(tmp_path: Path) -> None:
    for bad in ("", "Bad", "1bad", "bad_name", "bad-", "-bad", "bad--arm", "bad arm"):
        with pytest.raises(ValueError, match="invalid plugin name"):
            init_plugin(bad, "policy", tmp_path / "never-created")
    assert not (tmp_path / "never-created").exists()


def test_init_rejects_unknown_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown plugin kind 'scorer'"):
        init_plugin("some-plugin", "scorer", tmp_path / "never-created")


def test_init_rejects_registered_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="policy 'scripted' is already registered"):
        init_plugin("scripted", "policy", tmp_path / "never-created")
    with pytest.raises(ValueError, match="embodiment 'cubepick' is already registered"):
        init_plugin("cubepick", "embodiment", tmp_path / "never-created")


def test_init_rejects_existing_directory(tmp_path: Path) -> None:
    existing = tmp_path / "occupied"
    existing.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        init_plugin("fresh-name", "policy", existing)
    assert list(existing.iterdir()) == []


def test_cli_plugin_init_creates_package_and_prints_next_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "cli-probe-package"
    assert main(["plugin", "init", "cli-probe", "--kind", "embodiment", "--dir", str(target)]) == 0
    out = capsys.readouterr().out
    assert f"created {target}" in out
    assert "pyproject.toml" in out
    assert "tests/test_plugin.py" in out
    assert "next steps:" in out
    assert 'uv pip install -e ".[dev]"' in out
    assert (target / "src" / "inspect_robots_cli_probe" / "embodiment.py").is_file()


def test_cli_plugin_init_defaults_to_cwd_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["plugin", "init", "cwd-probe"]) == 0
    assert (tmp_path / "inspect-robots-cwd-probe" / "pyproject.toml").is_file()
    assert "created" in capsys.readouterr().out


def test_cli_plugin_init_errors_exit_loudly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="invalid plugin name"):
        main(["plugin", "init", "Bad", "--dir", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="already registered"):
        main(["plugin", "init", "scripted", "--dir", str(tmp_path / "x")])
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        main(["plugin", "init", "fresh-name", "--dir", str(occupied)])
    assert not (tmp_path / "x").exists()


def test_cli_plugin_requires_subcommand_and_valid_kind() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["plugin"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        main(["plugin", "init", "some-name", "--kind", "scorer"])
    assert excinfo.value.code == 2
