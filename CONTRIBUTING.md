# Contributing to Inspect Robots

Thanks for your interest in improving Inspect Robots — the evaluation framework for
physical AI. This guide covers how to get set up and what we expect from a change.

## Scope

This repository is the **framework** (the "Inspect AI for robotics"). Concrete
benchmarks live in a separate repository (the "Inspect Evals for robotics").
Backend adapters (simulators, real VLA models) are expected to ship as **separate
plugin packages** that register components through entry points — see below.

So, in scope here: core abstractions, the rollout engine, scoring, logging,
compatibility checking, the registry/plugin mechanism, and the dependency-free
mock world. Out of scope: specific sims, specific model weights, specific
benchmarks.

## Development setup

We use [uv](https://github.com/astral-sh/uv):

```bash
uv venv && uv pip install -e ".[dev]"
uv run pre-commit install      # set up the git hooks (do this once)
uv run pytest
```

Before opening a PR, the same gates CI runs must pass locally:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov            # must report 100% coverage
```

Ruff's D1 rules require a docstring on every public module, class, and function.
State the contract or invariant the caller needs; do not restate the symbol name.

## Git hooks (pre-commit)

This repo ships a [pre-commit](https://pre-commit.com/) configuration
([`.pre-commit-config.yaml`](.pre-commit-config.yaml)). Install it once per clone
with `uv run pre-commit install` — this wires up **both** a `pre-commit` and a
`pre-push` hook. After that:

| Stage | When | Hooks |
|-------|------|-------|
| **pre-commit** | every `git commit` | trailing-whitespace / EOF / YAML / TOML / merge-conflict / large-file checks, **ruff** (lint + autofix), **ruff format**, **mypy** (strict) |
| **pre-push** | every `git push` | **pytest** with the **100% coverage** gate |

The `ruff`/`mypy`/`pytest` hooks are *local* — they run the exact tool versions
in your dev environment, so the hooks, your terminal, and CI all agree.

Useful commands:

```bash
uv run pre-commit run --all-files                      # run the commit-stage hooks now
uv run pre-commit run --all-files --hook-stage pre-push  # also run the coverage gate
uv run pre-commit autoupdate                           # bump the pinned hook repos
```

In a genuine emergency you can bypass hooks with `git commit --no-verify` /
`git push --no-verify`, but CI runs the same checks and **will block the PR**, so
prefer fixing the issue.

## Conventions

- **Test-driven, 100% coverage.** Write or update tests with every change; the
  mock `CubePick` world lets you exercise the whole stack without hardware or a
  simulator. **Coverage must stay at 100%** (line *and* branch) — it is enforced
  by `--cov-fail-under=100` in the pre-push hook and as a blocking PR check in CI.
  For the rare line that is genuinely unexecutable (a `Protocol` stub, a
  `__main__` guard, a defensive branch), add it to `tool.coverage.report`'s
  `exclude_also` or mark it `# pragma: no cover` with a one-line justification —
  do not lower the threshold.
- **Typed.** The package is `mypy --strict` clean and ships `py.typed`. The
  `dict[str, Any]` escape hatches (`info`/`extra`/`meta`) are the deliberate
  boundary of typing — don't widen the public API to `Any` beyond them.
- **Light core.** The core depends only on NumPy and the standard library.
  Anything else (rerun, sim/model backends) is an optional extra and must be
  lazily imported so the core-only import test stays green.
- **Small, focused units.** Prefer files and functions with one clear purpose.
- **Design first for non-trivial work.** Larger features start with a short
  design note under [`plans/`](plans/); see the existing ones for the format.

## Documentation

Guides are plain Markdown in `docs/`, rendered by GitHub; there is no docs
site or build step. [`docs/README.md`](docs/README.md) is the index, so add new
pages there. The source docstrings are the API reference, so keep public
docstrings accurate.

- Link an API symbol to the source file that defines it, relative to the page:
  `` [`Observation`](../../src/inspect_robots/types.py) ``.
- Use GitHub alert syntax for callouts (`> [!NOTE]`, `> [!WARNING]`).
- `tests/test_docs_links.py` checks that relative links, heading anchors and
  linked symbols resolve, so run `uv run pytest tests/test_docs_links.py`
  after editing docs.

## Adding a plugin (out-of-tree)

Scaffold a package with the CLI instead of copying files by hand:

```bash
inspect-robots plugin init my-arm --kind embodiment   # or --kind policy
cd inspect-robots-my-arm
uv pip install -e ".[dev]"    # or: pip install -e ".[dev]"
pytest                        # registration, conformance, and a smoke rollout
```

The skeleton is pip-installable: a `pyproject.toml` that registers `my-arm`
through the right entry-point group, a minimal NumPy-only template adapter,
and tests that check the registration, run
[`assert_plugin_conformant`](src/inspect_robots/conformance.py), and roll out
against the dependency-free mock world. Replace the template adapter in
`src/inspect_robots_my_arm/embodiment.py` with your simulator or robot driver
and keep the tests green. The [plugin guide](docs/guide/plugins.md) has a
worked example.

Register your component(s) by publishing entry points in your package's
`pyproject.toml`:

```toml
[project.entry-points."inspect_robots.embodiments"]
maniskill = "inspect_robots_maniskill:ManiSkillEmbodiment"

[project.entry-points."inspect_robots.policies"]
openvla = "inspect_robots_openvla:OpenVLAPolicy"
```

Groups: `inspect_robots.tasks`, `inspect_robots.policies`, `inspect_robots.embodiments`,
`inspect_robots.scorers`, `inspect_robots.sinks`. They will then appear in `inspect-robots list`
and resolve by name in `eval()` / the CLI. Names must be unique: registering a
different factory under an existing name raises `ValueError`, and an entry
point whose name is already registered warns and stays shadowed.

## Submitting changes

1. Branch from `main`.
2. Make the change with tests and docs (keep coverage at 100%).
3. Ensure all gates pass — the pre-commit/pre-push hooks run them for you.
4. Add a changelog fragment: `changelog.d/<issue>.<type>.md`, or
   `changelog.d/+<slug>.<type>.md` if there is no issue (slug: lowercase
   letters, digits, hyphens). `<type>` is `added`, `changed`, `deprecated`,
   `removed`, `fixed` or `security`. See `changelog.d/README.md`. Do not edit
   `CHANGELOG.md`; that is how PRs stopped conflicting with each other.
5. Open a PR describing the motivation and approach. CI re-runs lint, strict
   typing, the test matrix, and the 100% coverage gate as **required, blocking
   checks** before the PR can merge.

By contributing you agree your contributions are licensed under the project's
[MIT license](LICENSE).

## Releasing (maintainers)

Releases are dispatched from Actions (Release, Run workflow, pick
patch/minor/major). Compile the changelog in a PR first:

1. Work out the version the workflow will tag: the latest `v*` tag plus the
   bump you will pick (`git tag --list 'v*' --sort=-v:refname | head -1`).
2. Preview with `uv run towncrier build --draft --version X.Y.Z`, then run
   `uv run towncrier build --version X.Y.Z --yes`. This writes
   `## [X.Y.Z] - <date>` into `CHANGELOG.md` and deletes the compiled
   fragments. Commit both in a PR (the plugin version-bump PR, if there is one).
3. After it merges, dispatch the release with the same bump.

Fragments merged after step 2, or a skipped changelog PR, are not lost: those
entries are listed under a later version. towncrier's output uses tight lists
and indents wrapped lines; leave that as is.

Before merging a PR that still edits `CHANGELOG.md` (opened before fragments),
move its entry into a `changelog.d/` fragment on the PR branch and drop the
`CHANGELOG.md` change, whether or not it conflicts.
