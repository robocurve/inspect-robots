# 0090: Plugin SDK v1: scaffold, conformance, and duplicate-name checks

Addresses item 38: contributors have no scaffold for the plugin packages
CONTRIBUTING requires, and the registry resolves duplicate names silently.

## Problem

Backend adapters must ship as separate packages registering entry points,
but nothing generated a correct starting point: contributors copied
first-party plugins by hand and got the entry-point group, factory shape, or
test wiring wrong. The conformance kit checked embodiment declarations only;
there was no one-line check that a registered component satisfies its
interface. And two packages claiming one registry name resolved silently:
`register()` overwrote, entry-point discovery used `setdefault`.

## Scope

- `inspect-robots plugin init NAME --kind policy|embodiment [--dir PATH]`
  generates a pip-installable skeleton: hatchling src-layout pyproject with
  the kind's entry-point group, a NumPy-only template adapter, a README, and
  tests (registration, conformance, smoke rollout against the mock world).
  Templates are shared `.tmpl` files under `src/inspect_robots/_templates/`
  rendered with `string.Template`; each kind adds only its component module,
  smoke test, and usage block. The policy template is embodiment-adaptive
  (zero actions, `bind` adopts the spaces); the embodiment template is a 2D
  reach world whose interface matches the built-in `scripted` oracle, so the
  smoke test runs a full `eval()` with no model dependencies.
- `conformance.check_plugin(kind, name, **kwargs)` /
  `assert_plugin_conformant`: registration, construction, Protocol hooks,
  metadata types, and (for embodiments) the existing declaration and
  evaluation-interface checks, closing the constructed embodiment afterwards.
  Like `check_guardrail_contribution`, it executes plugin code.
- Registry: `register()` raises `ValueError` when a different factory claims
  an existing name (same object stays idempotent); discovery warns when an
  entry-point name is shadowed by a pre-existing registration, keeping
  first-wins. A decorator registration during `ep.load()` is not shadowing.

## Decisions

- Duplicate direct registration is an error, not a warning: silent replacement
  made two packages fighting over one name undebuggable, and no in-tree code
  re-registers a different factory under one name. Discovery stays warn-only:
  a broken or shadowed plugin must not crash the registry for everyone else.
- The scaffold refuses names already registered under the chosen kind, so a
  generated package is never dead on arrival.
- Templates ship as package data (`.tmpl`, not `.py`) so ruff, mypy, and the
  coverage gate never see placeholder code; the generated package is verified
  by importing it and running its smoke eval in the core tests, plus a real
  `pip install -e` run during review.
- Kinds are limited to policy and embodiment for v1; the shared template
  layout leaves room for scorer/grader kinds without rework.

## Out of scope

Specific simulators, model weights, and benchmarks (CONTRIBUTING). A
`plugin check` CLI verb: `doctor` already preflights configured components,
and the pytest helper covers plugin CI.