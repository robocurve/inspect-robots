"""Registry and decorators for framework extension components.

Mirrors Inspect AI's extension model: components register by name via decorators
and are resolved from strings (so ``eval(policy="scripted")`` and the CLI work).
Out-of-tree packages publish components through ``importlib.metadata`` entry-point
groups, so an installed ``inspect-robots-openvla`` appears in ``inspect-robots list`` without
the user importing it: discovery imports each entry point on first use of
``list``/``resolve``.

Duplicate names fail loudly: ``register()`` rejects a second, different factory
under an existing name, and discovery warns when an entry-point name is shadowed
by an already-registered component (first registration wins).

Entry-point groups:
``inspect_robots.tasks``, ``inspect_robots.policies``, ``inspect_robots.embodiments``,
``inspect_robots.scorers``, ``inspect_robots.graders``, ``inspect_robots.sinks``,
``inspect_robots.operator_inputs``.

Set ``INSPECT_ROBOTS_DISABLE_PLUGIN_AUTOLOAD`` to any non-empty value to skip
entry-point discovery: only in-tree builtins and components registered by hand
are then resolvable. This is a defense-in-depth and reproducibility switch for
locked-down eval environments, mirroring pytest's
``PYTEST_DISABLE_PLUGIN_AUTOLOAD``. It is not a security boundary: an installed
package can still run code when imported. The switch only stops this framework
from importing plugins on your behalf during discovery.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, TypeVar

# "task" | "policy" | "embodiment" | "scorer" | "grader" | "sink" | "operator_input"
# | "analyzer" | "guard" | "benchmark"
Kind = str
KINDS: tuple[Kind, ...] = (
    "task",
    "policy",
    "embodiment",
    "scorer",
    "grader",
    "sink",
    "operator_input",
    "analyzer",
    "guard",
    "benchmark",
)

# Any non-empty value opts out of entry-point plugin autoloading (see module
# docstring). Read at discovery time, not import time, so it stays togglable.
DISABLE_AUTOLOAD_ENV = "INSPECT_ROBOTS_DISABLE_PLUGIN_AUTOLOAD"

_GROUPS: dict[Kind, str] = {
    "task": "inspect_robots.tasks",
    "policy": "inspect_robots.policies",
    "embodiment": "inspect_robots.embodiments",
    "scorer": "inspect_robots.scorers",
    "grader": "inspect_robots.graders",
    "sink": "inspect_robots.sinks",
    "operator_input": "inspect_robots.operator_inputs",
    "analyzer": "inspect_robots.analyzers",
    "guard": "inspect_robots.guards",
    "benchmark": "inspect_robots.benchmarks",
}

_FACTORIES: dict[Kind, dict[str, Callable[..., Any]]] = {k: {} for k in KINDS}
_loaded_entrypoints = False
_loaded_builtins = False

F = TypeVar("F", bound=Callable[..., Any])


def register(kind: Kind, name: str | None = None) -> Callable[[F], F]:
    """Register a factory under ``kind``/``name`` (defaults to its ``__name__``).

    Re-registering the *same* factory object is a no-op (module re-imports stay
    harmless); registering a *different* factory under an existing name raises
    ``ValueError`` instead of silently replacing the component.
    """
    if kind not in _FACTORIES:
        raise ValueError(f"unknown registry kind {kind!r}; valid: {KINDS}")

    def decorator(factory: F) -> F:
        key = name or getattr(factory, "__name__", None)
        if key is None:
            raise ValueError("cannot determine a registry name for the factory")
        existing = _FACTORIES[kind].get(key)
        if existing is not None and existing is not factory:
            raise ValueError(
                f"a different factory is already registered as {kind} {key!r}; "
                "choose a different name for this component"
            )
        _FACTORIES[kind][key] = factory
        return factory

    return decorator


def task(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register a task factory under ``name``."""
    return register("task", name)


def policy(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register a policy factory under ``name``."""
    return register("policy", name)


def embodiment(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register an embodiment factory under ``name``."""
    return register("embodiment", name)


def scorer(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register a scorer factory under ``name``."""
    return register("scorer", name)


def grader(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register a grader factory under ``name``."""
    return register("grader", name)


def sink(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register a log-sink factory under ``name``."""
    return register("sink", name)


def benchmark(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register a benchmark factory (returns a ``Benchmark``) under ``name``."""
    return register("benchmark", name)


def guard(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register a guard factory, called as ``factory(action_space=..., **params)``."""
    return register("guard", name)


def analyzer(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register an analyzer factory under ``name``."""
    return register("analyzer", name)


def operator_input(name: str | None = None) -> Callable[[F], F]:
    """Decorator: register an operator-input factory under ``name``."""
    return register("operator_input", name)


def _autoload_disabled() -> bool:
    """Whether entry-point plugin autoloading is turned off via the environment."""
    return bool(os.environ.get(DISABLE_AUTOLOAD_ENV))


def _ensure_loaded() -> None:
    global _loaded_builtins, _loaded_entrypoints
    if not _loaded_builtins:
        # Set the flag only once the import has succeeded: a raising import that
        # left it set would make every later call take the "already loaded" path
        # and serve an empty registry instead of re-raising.
        import inspect_robots._builtins  # noqa: F401  (registers builtin components)

        _loaded_builtins = True
    # The opt-out is deliberately not latched: it skips discovery without
    # marking it done, so clearing the env var later still loads plugins.
    if not _loaded_entrypoints and not _autoload_disabled():
        for kind, group in _GROUPS.items():
            for ep in entry_points(group=group):
                already_registered = ep.name in _FACTORIES[kind]
                try:
                    factory = ep.load()
                except Exception as exc:
                    # A broken plugin must not crash discovery, but it must not
                    # vanish silently either — that is undebuggable.
                    warnings.warn(
                        f"failed to load inspect_robots plugin {ep.name!r} from "
                        f"entry-point group {group!r}: {exc!r}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                if ep.name in _FACTORIES[kind]:
                    if already_registered:
                        # First registration wins, but a shadowed plugin must be
                        # visible: two packages fighting over one name is a
                        # packaging bug the user needs to see.
                        warnings.warn(
                            f"inspect_robots plugin {ep.name!r} from entry-point group "
                            f"{group!r} is shadowed by an already-registered {kind}; "
                            "rename the entry point to expose it",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    # Otherwise the load itself registered the name (a decorator
                    # inside the plugin module); that registration stands.
                    continue
                _FACTORIES[kind][ep.name] = factory
        _loaded_entrypoints = True


def registered(kind: Kind) -> dict[str, Callable[..., Any]]:
    """Return all registered factories for ``kind`` (builtins + plugins)."""
    if kind not in _FACTORIES:
        raise ValueError(f"unknown registry kind {kind!r}; valid: {KINDS}")
    _ensure_loaded()
    return dict(_FACTORIES[kind])


def resolve(kind: Kind, name: str, /, **kwargs: Any) -> Any:
    """Construct a registered component by name with the given keyword args."""
    factories = registered(kind)
    if name not in factories:
        raise KeyError(f"no {kind} named {name!r}; available: {sorted(factories)}")
    return factories[name](**kwargs)
