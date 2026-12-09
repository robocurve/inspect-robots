# Plugins & the registry

Inspect Robots components register by name and resolve from strings: the mechanism the
CLI and `eval("...", "...", "...")` use. In-tree builtins register via decorators;
out-of-tree packages publish entry points, so an installed plugin appears in
`inspect-robots list` without being imported first.

## Decorators

```python
from inspect_robots.registry import embodiment, operator_input, policy, scorer, task

@policy("my-vla")
class MyVLA: ...

@embodiment("my-arm")
class MyArm: ...

@scorer("smooth")
def smooth(): ...

@task("my-bench")
def my_bench(): ...

@operator_input("push-to-talk")
def push_to_talk(): ...
```

## Resolving

```python
from inspect_robots.registry import registered, resolve

registered("policy")          # {"scripted": ..., "random": ..., "my-vla": ...}
policy = resolve("policy", "my-vla", checkpoint="...")   # constructor kwargs forwarded
```

## Shipping an out-of-tree plugin

Publish entry points from your package's `pyproject.toml`:

```toml
[project.entry-points."inspect_robots.embodiments"]
maniskill = "inspect_robots_maniskill:ManiSkillEmbodiment"

[project.entry-points."inspect_robots.policies"]
openvla = "inspect_robots_openvla:OpenVLAPolicy"
```

Groups: `inspect_robots.tasks`, `inspect_robots.policies`, `inspect_robots.embodiments`,
`inspect_robots.scorers`, `inspect_robots.sinks`, and `inspect_robots.operator_inputs`. After
`pip install inspect-robots-maniskill`, it shows up in `inspect-robots list` and resolves by name
in `eval()` and the CLI.

This is how the ecosystem stays decoupled: this repository is the framework;
specific simulators, VLA weights, and benchmarks live in their own packages.

### Scaffolding with the CLI

`inspect-robots plugin init` generates a pip-installable skeleton so you do
not have to copy the conventions by hand:

```bash
inspect-robots plugin init reach-world --kind embodiment
cd inspect-robots-reach-world
uv pip install -e ".[dev]"    # or: pip install -e ".[dev]"
pytest
```

The generated package contains:

- `pyproject.toml` registering `reach-world` in the
  `inspect_robots.embodiments` entry-point group (hatchling build, src layout,
  the same conventions as the first-party plugins).
- `src/inspect_robots_reach_world/embodiment.py`: a minimal NumPy-only 2D
  reach world. Replace `reset`/`step` with your simulator or robot driver.
- `tests/test_plugin.py`: an entry-point registration test, a conformance
  test, and a smoke rollout against the built-in `scripted` oracle.

`--kind policy` scaffolds a policy instead: an embodiment-adaptive template
that adopts the embodiment's spaces through the `bind` hook and emits zero
actions, with a smoke rollout on the `cubepick` mock world. `--dir PATH`
chooses the package directory (default: `./inspect-robots-<name>`). The name
must be lowercase letters, digits, and hyphens, and must not already be
registered under the chosen kind.

After installing, the component appears in `inspect-robots list` and runs
like any builtin:

```bash
inspect-robots run --instruction "reach the cube" \
    --policy scripted --embodiment reach-world --no-prompt
```

### Conformance tests

[`check_plugin`](../../src/inspect_robots/conformance.py) validates a
registered component by name: registration, factory construction, the kind's
Protocol (callable hooks), `info`/`config`/space metadata types, and, for
embodiments, the declaration and evaluation-interface checks. It constructs
the component (and closes an embodiment afterwards), so it executes plugin
code; pass constructor arguments as keywords.
[`assert_plugin_conformant`](../../src/inspect_robots/conformance.py) is the
pytest-friendly wrapper the generated package ships:

```python
from inspect_robots.conformance import assert_plugin_conformant

def test_conformant() -> None:
    assert_plugin_conformant("embodiment", "reach-world")
```

Existing plugins can add the same one-line test for their own entry points.
For embodiments, the declarative
[`assert_embodiment_conformant`](../../src/inspect_robots/conformance.py)
check on `info` remains the hardware-free option; see
[Authoring an embodiment adapter](adapters.md).

### Duplicate names

Registry names are unique. `register()` raises `ValueError` when a different
factory claims an existing name (re-registering the same object is a no-op).
During entry-point discovery the first registration wins: an entry point
whose name is already registered emits a `RuntimeWarning` and stays shadowed,
so rename the entry point to expose it.

### Turning off plugin autoloading

Discovery imports every installed entry point the first time components are
listed or resolved. To stop that, set `INSPECT_ROBOTS_DISABLE_PLUGIN_AUTOLOAD`
to any non-empty value:

```bash
INSPECT_ROBOTS_DISABLE_PLUGIN_AUTOLOAD=1 inspect-robots list
```

Only in-tree builtins and components registered by hand (with the decorators
above) then resolve. Any non-empty value counts, so `=0` also disables
autoloading, as with pytest's `PYTEST_DISABLE_PLUGIN_AUTOLOAD`. The variable is
read on each lookup, so clearing it later in the same process re-enables
discovery. Use it for locked-down or reproducibility-sensitive runs; it is not
a security boundary, since an installed package can still run code when
something imports it.

### Reading user defaults

Plugin CLIs can read the configuration written by `inspect-robots setup`
through `inspect_robots.defaults`. Constructor args belong to the component
named by their owner field — apply `embodiment_args` only when the owner is
the embodiment *your* plugin drives, or args recorded for another rig will
configure yours:

```python
import os

from inspect_robots.defaults import load_defaults

defaults = load_defaults(os.environ)
if defaults.embodiment_args_owner == "my_embodiment":
    args = defaults.embodiment_args
```

A plugin that ships several embodiments (or expects subclasses registered by
other packages) can resolve the owner with
`inspect_robots.registry.registered("embodiment")` and check the factory's
class instead of comparing names.

## First-party plugins

Six plugins ship from the Inspect Robots repository as separate packages, covering policies,
embodiments, and attended operator input:

- [`inspect-robots-ros`](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-ros):
  run evals on ROS 1 or ROS 2 arms through rosbridge, with no ROS installation
  on the eval machine (`--embodiment ros`).
- [`inspect-robots-isaacsim`](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-isaacsim):
  run evals against an [Isaac Lab](https://isaac-sim.github.io/IsaacLab/)
  simulation (`--embodiment isaacsim`).
- [`inspect-robots-xpolicylab`](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-xpolicylab):
  drive any [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)-served policy.
  One adapter puts its zoo of 40+ VLAs (π0/π0.5, GR00T, OpenVLA-OFT, RDT-1B,
  SmolVLA, ACT, …) behind `--policy xpolicylab -P url=ws://gpu-box:19000`.
- [`inspect-robots-agent`](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-agent):
  let a frontier LLM (Claude, GPT, or anything behind an OpenAI-compatible API)
  drive any embodiment through tool calls as a first-class policy. The same
  `--policy agent` runs ad-hoc instructions and scores on registered tasks next
  to fine-tuned VLAs.
- [`inspect-robots-capx`](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-capx):
  evaluate CaP-X-style code-as-policy agents against a joint-space embodiment.
  Model-generated Python calls separately served SAM3, Contact-GraspNet, and
  Pyroki helpers, then queues guard-checked joint targets behind `--policy
  capx`.
- [`inspect-robots-voice`](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-voice):
  transcribe local microphone speech into feedback during an attended run with
  `--voice`, or narrate streamed policy notes through local Kokoro speech with
  `run --speak`. Silence filtering protects the input path. Speech synthesis and
  playback always run on a worker, while blocking speech may wait boundedly on
  that work from the control thread.

### `inspect-robots-isaacsim`: the body

Wraps an [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) simulation as an
embodiment. Installing it makes `isaacsim` resolvable; only `reset()`/`step()`
need a working Isaac install (listing and compatibility checks run anywhere):

```bash
pip install inspect-robots-isaacsim
inspect-robots run --task my-task --policy my-vla --embodiment isaacsim \
    -E task_id=Isaac-Lift-Cube-Franka-v0
```

### `inspect-robots-xpolicylab`: the brain

Drives any [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)-served
policy. XPolicyLab wraps 40+ VLA / imitation-learning policies (π0/π0.5,
GR00T, OpenVLA-OFT, RDT-1B, SmolVLA, ACT, …) behind one websocket
policy-server contract; this adapter speaks that protocol directly, so the
whole zoo becomes evaluable without installing any model dependencies locally:

```bash
pip install inspect-robots-xpolicylab

# terminal 1 — serve a policy from an XPolicyLab checkout (its own env/machine)
cd XPolicyLab/policy/Pi_0 && bash setup_eval_policy_server.sh ... 19000 0.0.0.0

# terminal 2 — evaluate it
inspect-robots run --task my-task --policy xpolicylab --embodiment isaacsim \
    -P url=ws://gpu-box:19000 -P cameras=cam_head:base_rgb
```

See each plugin's linked README for its full configuration reference.
