"""Scaffold a pip-installable plugin package (``inspect-robots plugin init``).

Templates live in ``_templates/`` as ``.tmpl`` files rendered with
``string.Template``. Shared files (pyproject, README, package init, test
header, gitignore) are reused across kinds; each kind contributes its
component module, smoke test, and README usage block.
"""

from __future__ import annotations

import re
import string
from pathlib import Path

from inspect_robots.registry import registered

SCAFFOLD_KINDS: tuple[str, ...] = ("policy", "embodiment")

_NAME = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
_TEMPLATES = Path(__file__).parent / "_templates"
# The generated tests call check_plugin/assert_plugin_conformant, which ship
# in the next minor release after v1.0.0; a floor of 1.0 would install a core
# without them.
_CORE_FLOOR = "1.1"

_KIND_META: dict[str, dict[str, str]] = {
    "policy": {
        "title": "Policy",
        "plural": "policies",
        "group": "inspect_robots.policies",
        "args_flag": "-P",
    },
    "embodiment": {
        "title": "Embodiment",
        "plural": "embodiments",
        "group": "inspect_robots.embodiments",
        "args_flag": "-E",
    },
}


def _render(template: str, context: dict[str, str]) -> str:
    return string.Template((_TEMPLATES / template).read_text(encoding="utf-8")).substitute(context)


def init_plugin(name: str, kind: str, directory: Path) -> Path:
    """Generate a plugin package skeleton at ``directory`` and return that path.

    ``name`` is the registry component name (lowercase letters, digits, and
    hyphens, starting with a letter); the distribution becomes
    ``inspect-robots-<name>`` and the module ``inspect_robots_<name>`` with
    hyphens replaced by underscores. Raises ``ValueError`` for an unknown
    kind, an invalid name, a name already registered under ``kind``, or an
    existing target directory. Nothing is written unless every check passes.
    """
    if kind not in _KIND_META:
        raise ValueError(f"unknown plugin kind {kind!r}; valid: {', '.join(SCAFFOLD_KINDS)}")
    if not _NAME.fullmatch(name):
        raise ValueError(
            f"invalid plugin name {name!r}; use lowercase letters, digits, and hyphens, "
            "starting with a letter (e.g. my-arm)"
        )
    if name in registered(kind):
        raise ValueError(f"{kind} {name!r} is already registered; choose a different name")
    if directory.exists():
        raise ValueError(f"{directory} already exists; choose a different directory")

    module = name.replace("-", "_")
    meta = _KIND_META[kind]
    context = {
        "dist_name": f"inspect-robots-{name}",
        "module_name": f"inspect_robots_{module}",
        "component_name": name,
        "class_name": f"{''.join(part.capitalize() for part in name.split('-'))}{meta['title']}",
        "factory_name": f"{module}_{kind}",
        "kind": kind,
        "kind_title": meta["title"],
        "kind_plural": meta["plural"],
        "group": meta["group"],
        "args_flag": meta["args_flag"],
        "core_floor": _CORE_FLOOR,
    }
    context["usage_block"] = _render(f"usage_{kind}.md.tmpl", context)
    context["smoke_test"] = _render(f"smoke_{kind}.py.tmpl", context)

    module_dir = f"src/{context['module_name']}"
    files = {
        "pyproject.toml": "pyproject.toml.tmpl",
        "README.md": "README.md.tmpl",
        ".gitignore": "gitignore.tmpl",
        f"{module_dir}/__init__.py": "__init__.py.tmpl",
        f"{module_dir}/{kind}.py": f"{kind}.py.tmpl",
        "tests/test_plugin.py": "test_plugin.py.tmpl",
    }
    for relative, template in files.items():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_render(template, context), encoding="utf-8")
    return directory
