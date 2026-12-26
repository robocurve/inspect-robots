"""LLMAgentPolicy — a frontier LLM as a first-class Inspect Robots policy.

The conversation loop lives inside ``act()``: observation in (labeled state
text, plus camera frames unless ``images=on_demand``), one validated tool call
out, synthesized into an open-loop ``ActionChunk`` by the motion layer. The
LLM never sees raw actuation, and every emitted action still passes the
rollout's approver chain — this module contains no safety-critical code path
of its own (plan 0008 §4b). Chat-format history stays canonical while the
selected client translates it to the configured API wire format.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx
import numpy as np
import numpy.typing as npt

from inspect_robots.embodiment import EmbodimentInfo
from inspect_robots.errors import ConfigError
from inspect_robots.policy import PolicyBase, PolicyConfig, PolicyInfo
from inspect_robots.policy_adapter import (
    ToolAdapter,
    observation_lines,
    state_lines,
)
from inspect_robots.scene import Scene
from inspect_robots.spaces import Box
from inspect_robots.task import TaskEnvelope
from inspect_robots.tools import PreCheck, ToolLibrary
from inspect_robots.types import DONE, GIVE_UP, ActionChunk, Observation

if TYPE_CHECKING:
    from inspect_robots.rollout import Record
from inspect_robots_agent._anthropic import _DEFAULT_MAX_OUTPUT_TOKENS, AnthropicClient
from inspect_robots_agent._depth import depth_parts, resolve_depth
from inspect_robots_agent._gemini_live import GeminiLiveClient
from inspect_robots_agent._interactions import InteractionsClient
from inspect_robots_agent._llm import (
    _DIRECT_PROVIDERS,
    _OPENROUTER_BASE,
    ENV_MODEL,
    ChatClient,
    ContentFilteredError,
    Provider,
    _direct_claim,
    _has_openrouter_variant,
    resolve_provider,
)
from inspect_robots_agent._plus import KinematicsFactory, PlusTools, load_kinematics
from inspect_robots_agent._png import png_data_url
from inspect_robots_agent._responses import ResponsesClient

from ._capture import WireCapture, _safe

_MAX_CONSECUTIVE_FAILURES = 3
# Shared by the camera label writer and the reader that recovers revealed
# camera names from it, so the two cannot drift apart again.
_CAMERA_LABEL_PREFIX = "camera "

#: Anthropic's base URL, allowlisted by the Messages-endpoint guard below.
_ANTHROPIC_BASE = _DIRECT_PROVIDERS["anthropic"].base_url

#: The HTTP endpoint resolution must land on before it can be upgraded to Live.
_GOOGLE_BASE = _DIRECT_PROVIDERS["google"].base_url

#: Key-free endpoint recorded in policy configuration and capture rows.
_GEMINI_LIVE_BASE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

#: Google's native stateful HTTP endpoint, after direct-provider resolution.
_INTERACTIONS_BASE = "https://generativelanguage.googleapis.com/v1beta"

# reasoning_effort values accepted across OpenAI-compatible endpoints
# (Anthropic compat maps these to thinking effort; OpenRouter forwards them).
# The Messages wire reuses the set: "none" becomes thinking-disabled client-side
# and the rest go out as output_config.effort, of which Anthropic rejects
# "minimal", and its endpoint requires streaming for the cap xhigh/max
# need; Tinker accepts xhigh/max without streaming. Rejections get guided errors.
_EFFORT_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
# Some servers also take a continuous effort alongside the named levels: Tinker's
# OpenAI-compatible endpoint accepts a fraction (probed 2026-08-06 — 0.0 through
# 0.99 return 200, 0.995 and above 422). A fraction is passed through untouched
# rather than quantized into a level, so a sweep keeps the resolution the server
# offers. The range is half-open by construction: 1.0 means "past max effort",
# and servers that cap lower reject it with a guided 4xx.
_EFFORT_FRACTION_LIMIT = 1.0
_WIRE_FORMATS = frozenset({"chat", "responses", "messages", "gemini-live", "interactions"})
_WIRE_ALIASES = {"anthropic": "messages"}
_AGENT_NATIVE_WIRES = frozenset({"chat", "messages"})
_MESSAGES_CAPABLE_PREFIXES = frozenset(
    {"anthropic"}
    | {prefix for prefix, direct in _DIRECT_PROVIDERS.items() if direct.wire == "messages"}
)
# The terminal part of the agent's action space: its done and give_up tools.
_TERMINAL_ACTIONS = frozenset({DONE, GIVE_UP})
_SPEEDS = frozenset({"fast"})
_SERVICE_TIERS = frozenset({"auto", "default", "flex", "priority", "fast", "ultrafast"})
_INTERACTIONS_SERVICE_TIERS = frozenset({"standard", "flex", "priority"})
_IMAGE_MODES = frozenset({"always", "on_demand"})
#: ``default``: one motion tool call per turn. ``plus`` (IR+): the controller
#: functions coding agents write for themselves, several calls per turn (_plus.py).
_TOOLSETS = frozenset({"default", "plus"})
#: Stateful wires keep the conversation server-side; IR+'s deferred tool results are untested there.
_PLUS_WIRES = frozenset({"chat", "responses", "messages"})
_DEPTH_MODES = frozenset({"render", "off"})


class _Unset:
    """Marker type for constructor defaults resolved per wire."""


_UNSET: Final = _Unset()

# Duplicated in inspect_robots_capx/policy.py; keep both limits in sync.
_PRIOR_LEARNINGS_TEXT_LIMIT = 32 * 1024
_EVAL_NOTES_TEXT_LIMIT = 8 * 1024

# Native action units: 0.1 mm for eef_pos, 0.1 mrad for joints.
_TARGET_REACHED_TOLERANCE = 1e-4

_SYSTEM_TEMPLATE = """You are controlling a real robot embodiment named {name!r} \
through tool calls. Each observation message gives you the current \
proprioceptive state and camera images, and after your first move the \
setpoint your commands hold next to that readback, with the dimensions where \
the two differ. Work toward the user's goal in \
small, deliberate motions; re-check the observation after every motion. \
Every move tool call must include a `note`: in one or two sentences, say what \
you observe in the current observation and why you chose this motion. The user \
is watching these notes to see what you see and what you decide, so write them \
for a human reader. \
Safety approvers clamp out-of-bounds and too-fast actions below you. \
You may receive operator feedback lines mid-run; treat them as trusted guidance \
from the human supervising the robot. \
Respond with exactly one tool call per turn. When the goal is achieved call \
done; if it cannot be achieved call give_up. Note what you are learning about \
this rig and task as you go: done and give_up will ask what you wish you had \
known from the start. You have a budget of \
{budget} LLM calls for the whole trial."""

_ON_DEMAND_SYSTEM_TEMPLATE = """You are controlling a real robot embodiment named {name!r} \
through tool calls. Each observation message gives you the current \
proprioceptive state, and after your first move the setpoint your commands \
hold next to that readback, with the dimensions where the two differ. Camera \
images are not attached automatically; call \
`take_pic` to see them. A camera already shown for the current observation \
cannot be re-taken until the robot moves. Work toward the user's goal in \
small, deliberate motions; re-check the observation after every motion. \
Every move tool call must include a `note`: in one or two sentences, say what \
you observe in the current observation and why you chose this motion. The user \
is watching these notes to see what you see and what you decide, so write them \
for a human reader. \
Safety approvers clamp out-of-bounds and too-fast actions below you. \
You may receive operator feedback lines mid-run; treat them as trusted guidance \
from the human supervising the robot. \
Respond with exactly one motion tool call per turn; `take_pic` may be chained \
in the same turn. Placed after a motion, its frames arrive with the next \
observation, after the controller has played the motion; the narration reports \
how much actually played. Placed alone, it looks before you decide what motion \
to make. When the goal is achieved call done; if it cannot be achieved call \
give_up. Note what you are learning about this rig and task as you go: done and \
give_up will ask what you wish you had known from the start. You have a budget \
of {budget} LLM calls for the whole trial."""

#: IR+ prompt edits: several calls per turn, notes optional.
_PLUS_PROMPT_EDITS = (
    (
        "Work toward the user's goal in small, deliberate motions; re-check the "
        "observation after every motion. ",
        "Work toward the user's goal in deliberate steps; check the result (with "
        "`look`, or in the next observation) wherever it matters. ",
    ),
    (
        "Every move tool call must include a `note`: in one or two sentences, say what "
        "you observe in the current observation and why you chose this motion. The user "
        "is watching these notes to see what you see and what you decide, so write them "
        "for a human reader. ",
        "Tool calls take an optional `note`: say what you observe and why you chose the "
        "call. The user reads these notes live and in the saved transcript. ",
    ),
    (
        "Respond with exactly one tool call per turn. ",
        "You may make several tool calls in one turn: they run one after another, in "
        "order, each motion playing out before the next call starts, and a call that "
        "fails skips the rest of the turn. `sequence` holds several steps in one call "
        "and runs them the same way. `state` and `look` report what is true at "
        "their place in the turn. The next observation arrives when the turn's calls "
        "have run. ",
    ),
)
_PLUS_NUDGE = "Respond with one or more tool calls."

_PRE_CHECK_PROMPT_CLAUSE = (
    " A motion pre-check may reject a move with a stated reason. Adjust the target "
    "rather than repeating a rejected move."
)

_ON_DEMAND_NUDGE = (
    "Respond with one motion tool call, one motion followed by take_pic, or take_pic alone."
)


def _validated_effort(effort: object) -> str | float:
    """Return the wire value for an accepted effort, else raise ``ConfigError``.

    Accepts a named level verbatim, or a number in ``[0.0, 1.0)`` normalized to
    ``float`` for the servers that read effort as a fraction. ``bool`` is not a
    number here: ``-P effort=false`` parses to ``False``, which would otherwise
    silently mean zero effort instead of failing as the typo it is.
    """
    if isinstance(effort, str):
        if effort in _EFFORT_LEVELS:
            return effort
    # The range check rejects nan and inf too: every nan comparison is False, and
    # inf fails the upper bound.
    elif (
        isinstance(effort, int | float)
        and not isinstance(effort, bool)
        and 0.0 <= effort < _EFFORT_FRACTION_LIMIT
    ):
        return float(effort)
    raise ConfigError(
        f"effort must be one of {sorted(_EFFORT_LEVELS)}, or a number in "
        f"[0.0, {_EFFORT_FRACTION_LIMIT}) on servers that take a fractional "
        f"effort, got {effort!r}.\n"
        "fix: omit -P effort= to use the provider default"
    )


def _sanitize(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return an image-free deep copy suitable for persistence or visualization."""
    sanitized: list[dict[str, Any]] = []
    for message in messages:
        msg_copy: dict[str, Any] = {}
        for key, val in message.items():
            if key != "content":
                msg_copy[key] = copy.deepcopy(val)
        content = message.get("content")
        if isinstance(content, list):
            content_copy: list[Any] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    content_copy.append(
                        {
                            "type": "text",
                            "text": "[image omitted: streamed camera frame]",
                        }
                    )
                else:
                    content_copy.append(copy.deepcopy(part))
            msg_copy["content"] = content_copy
        elif content is not None:
            msg_copy["content"] = copy.deepcopy(content)
        sanitized.append(msg_copy)
    return sanitized


def _evicted_view(
    messages: list[dict[str, Any]],
    horizon: int,
    *,
    mark_anchor: bool = False,
) -> list[dict[str, Any]]:
    """Return a view with camera frames older than the image horizon stubbed."""
    image_message_indices = [
        index
        for index, message in enumerate(messages)
        if isinstance((content := message.get("content")), list)
        and any(isinstance(part, dict) and part.get("type") == "image_url" for part in content)
    ]
    stubbed_indices = image_message_indices[:-horizon]
    if not stubbed_indices:
        return list(messages)

    newest_stubbed = stubbed_indices[-1]
    view = list(messages)
    for message_index in stubbed_indices:
        message = messages[message_index]
        content = message["content"]
        assert isinstance(content, list)
        image_indices = [
            index
            for index, part in enumerate(content)
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        removed_indices = set(image_indices)
        for image_index in image_indices:
            if image_index == 0:
                continue
            label = content[image_index - 1]
            if isinstance(label, dict) and label.get("type") == "text":
                removed_indices.add(image_index - 1)
        stubbed_content = [
            part for index, part in enumerate(content) if index not in removed_indices
        ]
        stubbed_content.append(
            {
                "type": "text",
                "text": f"[{len(image_indices)} camera frame(s) elided]",
            }
        )
        stubbed_message = {**message, "content": stubbed_content}
        if mark_anchor and message_index == newest_stubbed:
            stubbed_message["cache_anchor"] = True
        view[message_index] = stubbed_message
    return view


@dataclass(frozen=True)
class AgentPolicyConfig(PolicyConfig):
    """Inference-time configuration recorded in the eval log.

    Extends the core ``PolicyConfig``; ``eval()`` serializes configs with
    ``dataclasses.asdict``, so these fields land in ``EvalSpec.policy_config``
    for free.
    """

    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    #: Canonical wire name; constructor input ``anthropic`` aliases ``messages``.
    wire: str = "chat"
    wire_capture: bool = True
    speed: str | None = None
    #: Requested Responses processing tier; None preserves the project default.
    service_tier: str | None = None
    #: Effective per-response cap on ``wire=messages``; ``None`` on the other
    #: wires, where nothing constrained the output.
    max_output_tokens: int | None = None
    max_llm_calls: int = 100
    #: Resolved effort level; ``None`` means the field is omitted and the
    #: provider default applies. A number is a fractional effort, recorded as
    #: sent rather than snapped to a level.
    effort: str | float | None = None
    max_speed_frac: float = 0.1
    transcript_echo: bool = False
    images: str = "always"
    depth: str = "render"
    image_horizon: int | None = 2
    #: Resolved absolute path to the injected prior-learnings file.
    prior_learnings: str | None = None
    #: SHA-256 hexdigest of the injected prior-learnings text.
    prior_learnings_sha256: str | None = None
    #: Best-effort module and qualified-name identity of the motion pre-check.
    pre_check: str | None = None
    max_retries: int = 3
    backoff_s: float = 1.0
    #: Per-request HTTP timeout in seconds; ``None`` keeps each wire's default.
    timeout_s: float | None = None
    #: Evaluation notes appended verbatim to every trial's system prompt
    #: (scoring regime, budget use); ``None`` when not configured.
    eval_notes: str | None = None
    #: ``default`` or ``plus`` (IR+: controller tools, several calls per turn).
    toolset: str = "default"
    #: IR+'s arm model: the ``module:factory`` it was given (``None`` for the default toolset).
    kinematics: str | None = None


@dataclass(frozen=True, eq=False)
class _PendingMotion:
    """A move whose playout and residual are narrated with the next observation."""

    issued_step: object
    chunk_len: int
    target: npt.NDArray[np.float64] | None


@dataclass(eq=False)
class _PlusSequence:
    """A ``sequence`` call being run: its step results, sent as one tool result at the end."""

    call_id: str
    size: int
    lines: list[str]


@dataclass(frozen=True, eq=False)
class _PlusCall:
    """One call (or one step of a ``sequence``) waiting to run in an IR+ turn."""

    id: str
    name: str
    arguments: str
    #: The sequence this is a step of, and its 1-based place there.
    sequence: _PlusSequence | None = None
    number: int = 0


@dataclass(eq=False)
class _PlusTurn:
    """An IR+ turn in progress: its calls still to run, and what the next observation completes."""

    calls: list[_PlusCall]
    #: The call whose motion or wait is playing: (call, its report from the next observation).
    in_flight: tuple[_PlusCall, Callable[[Observation], str]] | None = None
    #: Camera frames taken by ``look`` during the turn, delivered with the next observation.
    frames: list[dict[str, Any]] | None = None
    #: A call failed or ended the trial: the rest are skipped with this reason.
    skip: str | None = None


@dataclass(frozen=True, eq=False)
class _PendingCapture:
    """A capture request waiting for the observation produced after motion playout."""

    requested: tuple[str, ...] | None


@dataclass(frozen=True, eq=False)
class _ThermalStatus:
    """One observation's ``extra["motor_temps"]`` reduced to what a cool-down needs."""

    limit: float
    margin: float
    #: Per tracked arm: the hottest motor's label and temperature.
    hottest: dict[str, tuple[str, float]]

    def text(self) -> str:
        """The tracked hottest motors as ``left_j1 58 C`` fragments."""
        return ", ".join(f"{label} {celsius:.0f} C" for label, celsius in self.hottest.values())


@dataclass(frozen=True, eq=False)
class _PendingSleep:
    """A ``sleep`` whose outcome is narrated with the next observation."""

    seconds: float
    before: _ThermalStatus | None
    #: The rollout step the sleep was issued at and its hold length, so a sleep a
    #: replan cut short is reported as such.
    issued_step: int | None = None
    steps: int | None = None


class LLMAgentPolicy(PolicyBase):
    """Drives whatever embodiment it is bound to via LLM tool calls.

    Embodiment-adaptive: ``bind()`` (called by ``eval()`` before the
    compatibility check) adopts the embodiment's spaces and builds the tool
    surface from them. Conversation state is per-trial (``reset``), and the
    selected wire client translates that state without changing the loop.
    Metric camera depth is rendered by default; pass ``depth="off"`` to omit
    it without resolving any depth entries.
    ``prior_learnings`` optionally loads a UTF-8 notes file once at construction
    and appends its text to every trial's system prompt. ``eval_notes`` appends
    a short benchmark-level brief (how trials are scored, how to spend the
    budget) ahead of it, so an evaluation can override the generic prompt's
    stopping advice without touching the task instruction.
    """

    #: The framework console checks this duck-typed opt-in before enabling the channel.
    accepts_operator_messages: bool = True

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        wire: str | _Unset = _UNSET,
        wire_capture: bool = True,
        speed: str | None = None,
        max_output_tokens: int | None = None,
        max_llm_calls: int = 100,
        temperature: float | None = None,
        effort: str | float | _Unset | None = _UNSET,
        max_speed_frac: float = 0.1,
        transcript_echo: bool = False,
        images: str = "always",
        depth: str = "render",
        image_horizon: int | _Unset | None = _UNSET,
        prior_learnings: str | None = None,
        eval_notes: str | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        env: dict[str, str] | None = None,
        pre_check: PreCheck | None = None,
        service_tier: str | None = None,
        max_retries: int = 3,
        backoff_s: float = 1.0,
        timeout_s: float | None = None,
        toolset: str = "default",
        kinematics: str | KinematicsFactory | None = None,
    ) -> None:
        # Reject non-strings with a guided ConfigError to prevent unquoted CLI
        # values (e.g. -P model=42) from causing downstream errors or silent bypasses.
        for name, val in [
            ("model", model),
            ("base_url", base_url),
            ("api_key_env", api_key_env),
            ("speed", speed),
            ("service_tier", service_tier),
        ]:
            if val is not None and not isinstance(val, str):
                raise ConfigError(
                    f"{name} must be a string, got {val!r}.\n"
                    f"fix: the -P parser coerces unquoted values; pass "
                    f"-P '{name}=\"value\"'"
                )

        prior_learnings_path: str | None = None
        prior_learnings_text: str | None = None
        prior_learnings_sha256: str | None = None
        if prior_learnings is not None:
            if not isinstance(prior_learnings, str) or not prior_learnings:
                raise ConfigError(
                    "prior_learnings must be a non-empty filesystem path string, "
                    f"got {prior_learnings!r}.\n"
                    "fix: the -P parser coerces unquoted values; pass "
                    "-P 'prior_learnings=\"path/to/learnings.md\"'"
                )
            path = Path(prior_learnings)
            try:
                prior_learnings_text = path.read_text(encoding="utf-8")
                prior_learnings_path = str(path.resolve())
            except (OSError, UnicodeDecodeError) as exc:
                raise ConfigError(
                    f"prior_learnings file {prior_learnings!r} could not be read as UTF-8 "
                    f"({exc}).\n"
                    "fix: pass the path to a readable UTF-8 learnings file"
                ) from exc
            if not prior_learnings_text.strip():
                raise ConfigError(
                    f"prior_learnings file {prior_learnings!r} is empty or whitespace-only.\n"
                    "fix: add concise notes to the file or omit -P prior_learnings="
                )
            if len(prior_learnings_text) > _PRIOR_LEARNINGS_TEXT_LIMIT:
                raise ConfigError(
                    f"prior_learnings file {prior_learnings!r} has "
                    f"{len(prior_learnings_text)} characters; the limit is "
                    f"{_PRIOR_LEARNINGS_TEXT_LIMIT}.\n"
                    "fix: summarize it first and pass the path to the shorter learnings file"
                )
            prior_learnings_sha256 = hashlib.sha256(
                prior_learnings_text.encode("utf-8")
            ).hexdigest()

        eval_notes_text: str | None = None
        if eval_notes is not None:
            if not isinstance(eval_notes, str):
                raise ConfigError(
                    f"eval_notes must be a string, got {eval_notes!r}.\n"
                    "fix: the -P parser coerces unquoted values; pass "
                    "-P 'eval_notes=\"Scoring: ...\"'"
                )
            eval_notes_text = eval_notes.strip()
            if not eval_notes_text:
                raise ConfigError(
                    "eval_notes is empty or whitespace-only.\n"
                    "fix: pass the brief as text or omit -P eval_notes="
                )
            if len(eval_notes_text) > _EVAL_NOTES_TEXT_LIMIT:
                raise ConfigError(
                    f"eval_notes has {len(eval_notes_text)} characters; the limit is "
                    f"{_EVAL_NOTES_TEXT_LIMIT}.\n"
                    "fix: keep the brief short; longer material belongs in prior_learnings"
                )

        pre_check_identity: str | None = None
        if pre_check is not None:
            if not callable(pre_check):
                raise ConfigError(
                    f"pre_check must be callable or None, got {pre_check!r}.\n"
                    "fix: -P CLI flags cannot carry callables; the pre_check hook is "
                    "programmatic-only"
                )
            module = getattr(pre_check, "__module__", None)
            qualname = getattr(pre_check, "__qualname__", None)
            if module is not None and qualname is not None:
                pre_check_identity = f"{module}.{qualname}"
            else:
                hook_type = type(pre_check)
                type_module = getattr(hook_type, "__module__", None)
                type_qualname = getattr(hook_type, "__qualname__", None)
                pre_check_identity = f"{type_module}.{type_qualname}"

        if not np.isfinite(max_speed_frac) or max_speed_frac <= 0:
            raise ConfigError("max_speed_frac must be finite and > 0")
        if max_llm_calls < 1:
            raise ConfigError("max_llm_calls must be >= 1")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 1:
            raise ConfigError("max_retries must be an int >= 1")
        if (
            isinstance(backoff_s, bool)
            or not isinstance(backoff_s, (int, float))
            or not math.isfinite(backoff_s)
            or backoff_s < 0
        ):
            raise ConfigError("backoff_s must be finite and >= 0")
        resolved_backoff_s = float(backoff_s)
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ConfigError(
                f"timeout_s must be finite and > 0, or None, got {timeout_s!r}.\n"
                "fix: pass -P timeout_s=300 (seconds per LLM request), or drop it"
            )
        resolved_timeout_s = None if timeout_s is None else float(timeout_s)
        # Only an explicit timeout overrides; each wire's client keeps its own default.
        timeout_kw: dict[str, float] = (
            {} if resolved_timeout_s is None else {"timeout_s": resolved_timeout_s}
        )
        environ = dict(os.environ) if env is None else env
        requested_model = model or environ.get(ENV_MODEL)
        direct_claim = (
            _direct_claim(requested_model, environ, native_wires=_AGENT_NATIVE_WIRES)
            if not base_url
            else None
        )
        # Order matters from here down (plan 0026): wire is validated before
        # the params that are only legal on one wire, the api_key_env default
        # is applied before resolution, and the OpenRouter check after it.
        # Every construction check raises ConfigError so the CLI renders a
        # guided message instead of a traceback (#168).
        wire_was_explicit = not isinstance(wire, _Unset)
        if isinstance(wire, _Unset):
            wire = direct_claim[1].wire if direct_claim is not None else "chat"
        else:
            wire = _WIRE_ALIASES.get(wire, wire)
            if wire not in _WIRE_FORMATS:
                raise ConfigError(f"wire must be one of {sorted(_WIRE_FORMATS)}, got {wire!r}")
        resolved_effort: str | float | None = None
        if not isinstance(effort, _Unset):
            resolved_effort = _validated_effort("none" if effort is None else effort)
        if wire == "gemini-live" and effort is not _UNSET:
            raise ConfigError(
                "effort is not supported on wire='gemini-live'.\nfix: drop -P effort="
            )
        if wire == "interactions" and resolved_effort not in {
            None,
            "minimal",
            "low",
            "medium",
            "high",
        }:
            raise ConfigError(
                "effort on wire='interactions' must be minimal, low, medium, or high, "
                f"got {resolved_effort!r}.\n"
                "fix: pass -P effort=minimal|low|medium|high (maps to thinking_level), "
                "or drop -P effort="
            )
        if speed is not None and speed not in _SPEEDS:
            raise ConfigError(f"speed must be one of {sorted(_SPEEDS)}, or None, got {speed!r}")
        if service_tier is not None:
            allowed_tiers = (
                _INTERACTIONS_SERVICE_TIERS if wire == "interactions" else _SERVICE_TIERS
            )
            if service_tier not in allowed_tiers:
                raise ConfigError(
                    f"service_tier must be one of {sorted(allowed_tiers)}, "
                    f"or None, got {service_tier!r}"
                )
            if wire not in {"responses", "interactions"}:
                raise ConfigError(
                    f"service_tier requires wire=responses or interactions, got wire={wire!r}.\n"
                    "fix: use a supported wire, or drop -P service_tier="
                )
        if images not in _IMAGE_MODES:
            raise ConfigError(
                f"images must be one of {sorted(_IMAGE_MODES)}, got {images!r}.\n"
                "fix: pass -P images=always or -P images=on_demand"
            )
        if toolset not in _TOOLSETS:
            raise ConfigError(
                f"toolset must be one of {sorted(_TOOLSETS)}, got {toolset!r}.\n"
                "fix: pass -P toolset=default or -P toolset=plus"
            )
        if toolset == "plus" and images != "always":
            raise ConfigError(
                "toolset=plus attaches camera images to every observation and offers `look` "
                f"between moves; it does not combine with images={images!r}.\n"
                "fix: drop -P images= when using -P toolset=plus"
            )
        if toolset == "plus" and kinematics is None:
            raise ConfigError(
                "toolset=plus moves the arms by IK on their kinematic model and needs it.\n"
                "fix: pass -P kinematics=<module>:<factory> (a factory returning one ArmModel "
                "per arm; see inspect_robots_agent._plus)"
            )
        if toolset == "plus" and wire not in _PLUS_WIRES:
            raise ConfigError(
                f"toolset=plus supports wire={sorted(_PLUS_WIRES)}, got wire={wire!r}.\n"
                "fix: use -P wire=chat, responses or messages with -P toolset=plus"
            )
        if depth not in _DEPTH_MODES:
            raise ConfigError(
                f"depth must be one of {sorted(_DEPTH_MODES)}, got {depth!r}.\n"
                "fix: pass -P depth=render or -P depth=off"
            )
        if wire != "messages":
            # Claude fast mode and the Messages output cap cannot apply on
            # other wires, so reject those mismatches during construction.
            # A Messages server may still ignore speed itself, as Tinker does.
            if speed is not None:
                raise ConfigError(
                    f"speed is only supported on wire='messages', got wire={wire!r}.\n"
                    "fix: pass -P wire=messages, or drop -P speed="
                )
            if max_output_tokens is not None:
                raise ConfigError(
                    "max_output_tokens is only supported on wire='messages', got "
                    f"wire={wire!r}.\nfix: pass -P wire=messages, or drop "
                    "-P max_output_tokens="
                )
        if max_output_tokens is not None and (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens < 1
        ):
            raise ConfigError("max_output_tokens must be an int >= 1")
        if (
            image_horizon is not _UNSET
            and image_horizon is not None
            and (
                isinstance(image_horizon, bool)
                or not isinstance(image_horizon, int)
                or image_horizon < 1
            )
        ):
            raise ConfigError(
                "image_horizon must be an int >= 1, or None to send full image history.\n"
                "fix: pass -P image_horizon=N or -P image_horizon=none"
            )
        resolved_image_horizon: int | None = None if wire in {"gemini-live", "interactions"} else 2
        if not isinstance(image_horizon, _Unset):
            resolved_image_horizon = image_horizon
        if wire == "gemini-live" and image_horizon is not _UNSET and image_horizon is not None:
            raise ConfigError(
                "image_horizon is not supported on wire='gemini-live'.\n"
                "fix: drop -P image_horizon=; the Live API's own context-window "
                "compression is the equivalent mechanism because already-streamed "
                "frames cannot be evicted"
            )
        if wire == "interactions" and image_horizon is not _UNSET and image_horizon is not None:
            raise ConfigError(
                "image_horizon is not supported on wire='interactions'.\n"
                "fix: drop -P image_horizon=; the Interactions API's server-side history "
                "is the equivalent mechanism because frames already absorbed by the chain "
                "cannot be evicted client-side"
            )

        if wire == "gemini-live" and base_url and not base_url.startswith(("ws://", "wss://")):
            raise ConfigError(
                "wire='gemini-live' requires a ws:// or wss:// base_url, got "
                f"{base_url!r}.\nfix: drop -P base_url= to use Google's Live API, "
                "or pass a websocket endpoint"
            )
        if wire == "interactions" and base_url and not base_url.startswith(("http://", "https://")):
            raise ConfigError(
                "wire='interactions' requires an http:// or https:// base_url, got "
                f"{base_url!r}.\nfix: wire='interactions' is HTTP; drop -P base_url= "
                "or pass the Live wire a websocket endpoint via -P wire=gemini-live"
            )

        # resolve_provider reads api_key_env only when base_url is set, where
        # it otherwise defaults to OPENROUTER_API_KEY and would send an
        # OpenRouter key as x-api-key to a third-party gateway.
        # `not api_key_env` matches resolve_provider's own `api_key_env or
        # _OPENROUTER_KEY`, because `-P api_key_env=` parses to "": an
        # `is None` spelling here would let the empty form slip past and hand
        # that gateway the wrong secret. The base_url test is truthy for
        # consistency only, since resolve_provider ignores api_key_env when
        # base_url is falsy; it is load-bearing in the guard below.
        effective_key_env = api_key_env
        if wire == "messages" and base_url and not api_key_env:
            effective_key_env = "ANTHROPIC_API_KEY"
        if wire == "gemini-live" and base_url and not api_key_env:
            effective_key_env = "GEMINI_API_KEY"
        if wire == "interactions" and base_url and not api_key_env:
            effective_key_env = "GEMINI_API_KEY"
        try:
            provider = resolve_provider(
                model=requested_model,
                base_url=base_url,
                api_key_env=effective_key_env,
                env=environ,
                native_wires=_AGENT_NATIVE_WIRES,
            )
        except ConfigError as exc:
            if wire not in {"gemini-live", "interactions"} or base_url:
                raise
            if wire == "interactions":
                raise ConfigError(
                    "wire='interactions' needs Google's direct provider.\n"
                    "fix: use -P model=google/... and set $GEMINI_API_KEY"
                ) from exc
            raise ConfigError(
                "wire='gemini-live' needs Google's direct Live API provider.\n"
                "fix: use -P model=google/... and set $GEMINI_API_KEY"
            ) from exc
        if (
            direct_claim is not None
            and direct_claim[1].wire != "chat"
            and wire_was_explicit
            and wire != direct_claim[1].wire
        ):
            prefix, direct = direct_claim
            fix = f"fix: drop -P wire= ({prefix}/* defaults to wire={direct.wire})"
            if wire in {"chat", "responses"}:
                fix += (
                    ", or pass -P base_url=... (+ -P api_key_env=NAME) to route this wire "
                    "through a gateway such as OpenRouter deliberately"
                )
            raise ConfigError(
                f"wire={wire!r} cannot drive {prefix}/* — the provider's direct "
                "endpoint serves only the Messages API.\n"
                f"{fix}"
            )
        if (
            wire == "messages"
            and not base_url
            and provider.wire != "messages"
            and provider.base_url != _ANTHROPIC_BASE
        ):
            # Resolution can land elsewhere through OpenRouter or another
            # direct provider. An explicit -P base_url= is the user's call.
            # Branch on the requested id, not provider.model: a direct
            # provider strips its own prefix, so the resolved id would read
            # as bare and draw a nonsense 'anthropic/gpt-5.6' suggestion.
            # The likeliest cause is a missing model prefix, not a missing
            # key: a bare id misses the direct-provider table and falls
            # through to OpenRouter even when $ANTHROPIC_API_KEY is set.
            asked = requested_model or ""
            stripped = asked.rpartition(":")[0] if _has_openrouter_variant(asked) else asked
            prefix, separator, body = stripped.partition("/")
            domestic = prefix in _MESSAGES_CAPABLE_PREFIXES
            stripped_body = body if domestic and separator else stripped
            example = (
                "thinkingmachines/Inkling"
                if prefix == "thinkingmachines"
                else "anthropic/claude-opus-5"
            )
            if not stripped_body:
                # ':free', 'anthropic/', 'anthropic/:free': nothing usable is
                # left once the suffix comes off, so echoing the remainder
                # would name an empty id. Give a whole command instead.
                fix = f"fix: pass a full model id (-P model={example})"
            elif "/" in stripped and not domestic:
                # A foreign prefix cannot resolve to a Messages endpoint.
                # Decide this before the variant branch, which would otherwise
                # remove a suffix that was never the real problem.
                fix = "fix: use an anthropic/ or thinkingmachines/ model id"
            elif stripped != asked:
                # A :variant id routes here whatever keys are set, so naming
                # the key would send the user to fix something already right.
                # Repair the prefix in the same breath when both are wrong;
                # advice that earns a second refusal is worse than none.
                fix = f"fix: drop the OpenRouter variant suffix (-P model={stripped})"
                if "/" not in stripped:
                    # A bare provider prefix must not be prefixed again:
                    # 'anthropic/thinkingmachines' would name no model.
                    fix = (
                        f"fix: pass a full model id (-P model={example})"
                        if stripped in _MESSAGES_CAPABLE_PREFIXES
                        else (
                            f"fix: use -P model=anthropic/{stripped} "
                            "(the :variant suffix routes to OpenRouter)"
                        )
                    )
            elif "/" not in asked:
                fix = (
                    f"fix: pass a full model id (-P model={example})"
                    if asked in _MESSAGES_CAPABLE_PREFIXES
                    else f"fix: prefix the model id (-P model=anthropic/{asked})"
                )
            else:
                # A Messages-capable prefix with a usable body has only its
                # direct-provider key left to fix. Reaching here implies
                # `domestic` (a foreign prefix took the branch above), so the
                # prefix is always a table entry.
                fix = f"fix: set ${_DIRECT_PROVIDERS[prefix].key_env}"
            where = "OpenRouter" if provider.base_url == _OPENROUTER_BASE else provider.base_url
            raise ConfigError(
                "wire='messages' needs a Messages API endpoint, but the model "
                f"{asked!r} resolved to {where}, which does not serve one.\n"
                f"{fix}, or pass -P base_url=... for a gateway that serves /v1/messages"
            )
        if wire == "gemini-live" and not base_url:
            if provider.base_url != _GOOGLE_BASE:
                raise ConfigError(
                    "wire='gemini-live' needs Google's direct Live API provider.\n"
                    "fix: use -P model=google/... and set $GEMINI_API_KEY"
                )
            provider = Provider(
                base_url=_GEMINI_LIVE_BASE,
                api_key=provider.api_key,
                model=provider.model,
            )
        if wire == "interactions" and not base_url:
            if provider.base_url != _GOOGLE_BASE:
                raise ConfigError(
                    "wire='interactions' needs Google's direct provider.\n"
                    "fix: use -P model=google/... and set $GEMINI_API_KEY"
                )
            provider = Provider(
                base_url=_INTERACTIONS_BASE,
                api_key=provider.api_key,
                model=provider.model,
            )

        resolved_max_output_tokens = (
            (max_output_tokens if max_output_tokens is not None else _DEFAULT_MAX_OUTPUT_TOKENS)
            if wire == "messages"
            else None
        )
        self._capture = WireCapture() if wire_capture else None
        self._client: (
            ChatClient | ResponsesClient | AnthropicClient | GeminiLiveClient | InteractionsClient
        )
        if wire == "messages":
            assert resolved_max_output_tokens is not None
            self._client = AnthropicClient(
                provider,
                max_output_tokens=resolved_max_output_tokens,
                speed=speed,
                max_retries=max_retries,
                backoff_s=resolved_backoff_s,
                transport=transport,
                capture=self._capture,
                **timeout_kw,
            )
        elif wire == "responses":
            self._client = ResponsesClient(
                provider,
                service_tier=service_tier,
                max_retries=max_retries,
                backoff_s=resolved_backoff_s,
                transport=transport,
                capture=self._capture,
                **timeout_kw,
            )
        elif wire == "gemini-live":
            self._client = GeminiLiveClient(
                provider,
                max_retries=max_retries,
                backoff_s=resolved_backoff_s,
                capture=self._capture,
                **timeout_kw,
            )
        elif wire == "interactions":
            self._client = InteractionsClient(
                provider,
                service_tier=service_tier,
                max_retries=max_retries,
                backoff_s=resolved_backoff_s,
                transport=transport,
                capture=self._capture,
                **timeout_kw,
            )
        else:
            self._client = ChatClient(
                provider,
                max_retries=max_retries,
                backoff_s=resolved_backoff_s,
                transport=transport,
                capture=self._capture,
                **timeout_kw,
            )
        self._max_llm_calls = max_llm_calls
        self._temperature = temperature
        # Preserve the operator's requested effort exactly; when it is unset,
        # omit the field so the provider's own default applies.
        self._effort = resolved_effort
        self._max_speed_frac = max_speed_frac
        self._transcript_echo = transcript_echo
        self._clock = clock
        self._images = images
        self._depth = depth
        self._image_horizon = resolved_image_horizon
        self._prior_learnings_text = prior_learnings_text
        self._eval_notes = eval_notes_text
        self._pre_check = pre_check
        self._toolset = toolset
        self._kinematics = kinematics
        self._plus: PlusTools | None = None
        self._plus_turn: _PlusTurn | None = None
        self._explicit_base_url = bool(base_url)
        self._wire = wire
        self.config = AgentPolicyConfig(
            temperature=temperature,
            model=provider.model,
            base_url=provider.base_url,
            api_key_env=api_key_env,
            wire=wire,
            wire_capture=wire_capture,
            speed=speed,
            service_tier=service_tier,
            max_output_tokens=resolved_max_output_tokens,
            max_llm_calls=max_llm_calls,
            max_retries=max_retries,
            backoff_s=resolved_backoff_s,
            timeout_s=resolved_timeout_s,
            effort=resolved_effort,
            max_speed_frac=max_speed_frac,
            transcript_echo=transcript_echo,
            images=images,
            depth=depth,
            image_horizon=resolved_image_horizon,
            prior_learnings=prior_learnings_path,
            prior_learnings_sha256=prior_learnings_sha256,
            pre_check=pre_check_identity,
            eval_notes=eval_notes_text,
            toolset=toolset,
            kinematics=(
                kinematics
                if kinematics is None or isinstance(kinematics, str)
                else f"{getattr(kinematics, '__module__', '?')}:"
                f"{getattr(kinematics, '__qualname__', repr(kinematics))}"
            ),
        )
        # Placeholder until bind(); eval() always binds before compat/rollout.
        self.info = PolicyInfo(
            name="agent", action_space=Box(shape=(1,)), terminal_actions=_TERMINAL_ACTIONS
        )
        self._adapter: ToolAdapter | None = None
        self._embodiment_name = "(unbound)"
        self._embodiment_docs: str | None = None
        self._state_labels: tuple[str, tuple[str, ...]] | None = None
        self._hindsight: str | None = None
        self._messages: list[dict[str, Any]] = []
        self._delta_cursor = 0
        self._calls_used = 0
        self._usage_totals: dict[str, int | float] = {}
        self._pending: _PendingCapture | None = None
        self._pending_motion: _PendingMotion | None = None
        self._pending_sleep: _PendingSleep | None = None
        self._trial_started: float | None = None
        self._revealed: set[str] = set()
        self._max_steps: int | None = None

    # -- lifecycle ---------------------------------------------------------------

    def bind(self, embodiment_info: EmbodimentInfo) -> None:
        """Adopt the embodiment's spaces and build the tool surface from them."""
        adapter = ToolAdapter(
            max_speed_frac=self._max_speed_frac,
            images=self._images,
            pre_check=self._pre_check,
        )
        adapter.bind(embodiment_info)
        self._adapter = adapter
        self._plus = None
        if self._toolset == "plus":
            space = embodiment_info.action_space
            semantics = space.semantics
            if semantics is None or semantics.control_mode != "joint_pos":
                mode = None if semantics is None else semantics.control_mode
                raise ConfigError(
                    "toolset=plus commands joint positions, as the coding agents' controllers "
                    f"did; this embodiment's action space is {mode!r}.\n"
                    "fix: use the embodiment's joint-position interface, or drop -P toolset=plus"
                )
            labels = semantics.dim_labels or tuple(str(i) for i in range(space.shape[0]))
            assert self._kinematics is not None
            try:
                models = load_kinematics(self._kinematics)(embodiment_info)
                self._plus = PlusTools(
                    adapter.control,
                    tuple(labels),
                    np.asarray(space.low, dtype=np.float64),
                    np.asarray(space.high, dtype=np.float64),
                    models,
                    max_step=semantics.max_step,
                )
            except (ValueError, ImportError, AttributeError) as exc:
                raise ConfigError(
                    f"toolset=plus: {exc}.\nfix: check -P kinematics= for this embodiment"
                ) from exc
        self._state_labels = adapter.control.state_labels()
        self._embodiment_name = embodiment_info.name
        self._embodiment_docs = getattr(embodiment_info, "docs", None)
        self.info = PolicyInfo(
            name="agent",
            action_space=embodiment_info.action_space,
            observation_space=embodiment_info.observation_space,
            control_hz=embodiment_info.control_hz,
            terminal_actions=_TERMINAL_ACTIONS,
        )

    def bind_tools(self, tools: ToolLibrary) -> None:
        """Offer the embodiment's contributed tools to the model, after the built-in ones."""
        if self._adapter is None:
            raise RuntimeError("bind_tools() before bind(); eval() binds the embodiment first")
        self._adapter.add_tools(tools)

    def bind_task(self, envelope: TaskEnvelope) -> None:
        """Learn the trial's rollout horizon from the task envelope."""
        self._max_steps = envelope.max_steps

    def reset(self, scene: Scene) -> None:
        """Start a fresh per-trial conversation with the scene goal and call budget."""
        if isinstance(self._client, ResponsesClient):
            self._client._reset_cache_tracking()
        self._hindsight = None
        if self._adapter is not None:
            self._adapter.start_trial()
        if self._plus is not None:
            self._plus.start_trial()
        self._plus_turn = None
        template = _ON_DEMAND_SYSTEM_TEMPLATE if self._images == "on_demand" else _SYSTEM_TEMPLATE
        if self._toolset == "plus":
            for old, new in _PLUS_PROMPT_EDITS:
                template = template.replace(old, new)
        formatted = template.format(name=self._embodiment_name, budget=self._max_llm_calls)
        if self._pre_check is not None:
            formatted += _PRE_CHECK_PROMPT_CLAUSE
        if self._adapter is not None:
            formatted += "\n\n" + self._adapter.instructions()
        if self._max_steps is not None:
            formatted += (
                f"\n\nEnvironment step budget:\nYou have {self._max_steps} environment steps "
                "for the trial. Every move tool result reports its step count (e.g. "
                "`executing move_to over N steps (X.Xs)`). Pace yourself against the "
                "environment step budget, not only the call budget."
            )
        if self._eval_notes is not None:
            # After the budget lines, so "use the whole budget" sits next to
            # the numbers, and before prior learnings, which are advisory.
            formatted += "\n\nEvaluation notes:\n" + self._eval_notes
        if self._prior_learnings_text is not None:
            formatted = (
                formatted
                + "\n\nNotes from a previous attempt at tasks like this one. They may "
                + "be wrong or stale; the current observation always wins:\n"
                + self._prior_learnings_text
            )
        self._messages = [
            {
                "role": "system",
                "content": formatted,
            },
            {"role": "user", "content": f"Goal: {scene.instruction}"},
        ]
        self._echo(f"[agent] goal: {scene.instruction}")
        self._delta_cursor = 0
        self._calls_used = 0
        self._usage_totals.clear()
        self._pending = None
        self._pending_motion = None
        self._pending_sleep = None
        self._trial_started = self._clock()
        self._revealed.clear()

    def on_trial_start(self, scene_id: str, epoch: int, log_dir: str, run_id: str) -> None:
        """Begin streaming wire attempts for the next trial when enabled."""
        if self._capture is not None:
            self._capture.begin_trial(log_dir, run_id, f"{_safe(scene_id)}-e{epoch}")

    def on_trial_end(self, record: Record, log_dir: str, run_id: str) -> None:
        """Persist wire capture, hindsight, usage, and the transcript at trial end."""
        if isinstance(self._client, GeminiLiveClient):
            # Trial finalization must stay successful even if a half-dead Live
            # transport violates close()'s own best-effort contract.
            with suppress(Exception):
                self._client.close()
        if self._capture is not None:
            capture_path = self._capture.end_trial()
            if capture_path is not None:
                record.metadata["wire_capture"] = capture_path
            self._capture.warn_if_never_began()

        hindsight = self._hindsight.strip() if isinstance(self._hindsight, str) else ""
        if hindsight:
            record.metadata["hindsight"] = hindsight

        messages = self.transcript()
        if not messages:
            return

        transcript_dir = Path(log_dir) / "transcripts" / run_id
        transcript_dir.mkdir(parents=True, exist_ok=True)

        trial_id = f"{_safe(record.scene_id)}-e{record.epoch}"
        path = transcript_dir / f"{trial_id}.jsonl"

        with path.open("w", encoding="utf-8") as f:
            for msg in messages:
                f.write(json.dumps(msg) + "\n")

        # Make path relative to log_dir for portability
        record.metadata["transcript"] = f"transcripts/{run_id}/{trial_id}.jsonl"
        if self._calls_used:
            record.metadata["llm_usage"] = {
                "llm_calls": self._calls_used,
                **{key: value for key, value in self._usage_totals.items() if key != "llm_calls"},
            }

    def transcript(self) -> list[dict[str, Any]] | None:
        """Return an image-free deep copy of the current trial's conversation."""
        if not self._messages:
            return None
        return _sanitize(self._messages)

    def transcript_delta(self) -> list[dict[str, Any]] | None:
        """Sanitized messages appended since the previous call (core live-stream hook)."""
        new = self._messages[self._delta_cursor :]
        self._delta_cursor = len(self._messages)
        return _sanitize(new) if new else None

    # -- the loop ------------------------------------------------------------------

    def act(self, observation: Observation) -> ActionChunk:
        """Run LLM turns until one validated tool call yields an action chunk."""
        adapter = self._adapter
        if adapter is None:
            raise RuntimeError(
                "LLMAgentPolicy.act() before bind(); run it through eval() or call "
                "policy.bind(embodiment.info) first"
            )
        if self._plus is not None:
            return self._act_plus(adapter, self._plus, observation)
        depth = resolve_depth(observation) if self._depth == "render" else {}
        self._revealed.clear()
        reveal: tuple[str, ...] | None = None
        narration: str | None = None
        slept = self._pending_sleep
        self._pending_sleep = None
        if slept is not None:
            narration = _sleep_narration(slept, _thermal_status(observation), observation)
        motion = self._pending_motion
        self._pending_motion = None
        if motion is not None:
            narration = self._motion_narration(
                motion, observation, with_frames=self._pending is not None
            )
        if self._images == "on_demand":
            reveal = ()
            pending = self._pending
            self._pending = None
            if pending is not None:
                requested = (
                    tuple(observation.images)
                    if pending.requested is None
                    else _unique_names(pending.requested)
                )
                reveal = tuple(name for name in requested if name in observation.images)
                missing = tuple(name for name in requested if name not in observation.images)
                self._revealed.update(reveal)
                if missing:
                    # A capture only ever rides behind a motion, so its
                    # narration already exists.
                    assert narration is not None
                    narration += (
                        f" Missing camera(s) in this observation: {_quoted_names(missing)}."
                    )
        observation_content = _observation_content(
            observation,
            self._state_labels,
            max_steps=self._max_steps,
            reveal=reveal,
            narration=narration,
            depth=depth,
            setpoint_lines=adapter.control.setpoint_lines(observation),
            wall_s=None if self._trial_started is None else self._clock() - self._trial_started,
        )
        if self._images == "on_demand":
            available = _quoted_names(tuple(observation.images))
            camera_line = (
                f"Cameras available to take_pic: {available}."
                if available
                else "No camera images are available to take_pic in this observation."
            )
            observation_content[0]["text"] += f"\n{camera_line}"
        self._messages.append({"role": "user", "content": observation_content})
        summary = f"{len(observation.images)} camera(s)"
        if self._images == "on_demand":
            summary += " available"
        state_summary = " | ".join(state_lines(observation, self._state_labels))
        if state_summary:
            summary = f"{summary}, {state_summary}"
        step_label = _step_label(observation, self._max_steps)
        if step_label:
            self._echo(f"[agent] >> {step_label}: {summary}")
        else:
            self._echo(f"[agent] >> observation: {summary}")
        failures = 0
        rejections = 0
        while True:
            if self._calls_used >= self._max_llm_calls:
                return self._forced_give_up(adapter, observation, "LLM call budget exhausted")
            outgoing = self._messages
            if self._image_horizon is not None:
                outgoing = _evicted_view(
                    self._messages,
                    self._image_horizon,
                    mark_anchor=isinstance(self._client, (AnthropicClient, ResponsesClient)),
                )
            try:
                message = self._client.complete(
                    outgoing,
                    adapter.tools.schemas(),
                    temperature=self._temperature,
                    reasoning_effort=self._effort,
                )
            except ContentFilteredError as exc:
                self._calls_used += 1
                return self._forced_give_up(adapter, observation, str(exc))
            self._calls_used += 1
            if message.usage is not None:
                for key, value in message.usage.items():
                    self._usage_totals[key] = self._usage_totals.get(key, 0) + value
                self._echo(
                    "[agent] -- usage: "
                    f"in={message.usage.get('input_tokens', 0)} "
                    f"cache_read={message.usage.get('cache_read_input_tokens', 0)} "
                    f"out={message.usage.get('output_tokens', 0)}"
                )
            raw_message = message.raw()
            self._messages.append(raw_message)
            content = raw_message.get("content")
            if isinstance(content, str) and content:
                self._echo(f"[agent] << {content}")
            for tool_call in message.tool_calls:
                self._echo(f"[agent] << tool_call {tool_call.name}({tool_call.arguments})")

            if not message.tool_calls:
                failures += 1
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    error = f"LLM produced no tool call in {failures} consecutive turns"
                    if self._wire == "chat" and self._explicit_base_url:
                        error += (
                            "\nnote: some OpenAI-compatible endpoints accept `tools` but "
                            "silently ignore them (Tinker's OpenAI-compatible API is one). "
                            "If the provider serves the Messages API, retry with "
                            "-P wire=messages and its Messages base_url."
                        )
                    raise RuntimeError(error)
                self._messages.append(
                    {
                        "role": "user",
                        "content": (
                            _ON_DEMAND_NUDGE
                            if self._images == "on_demand"
                            else "Respond with exactly one tool call."
                        ),
                    }
                )
                continue

            chunk: ActionChunk | None = None
            target: npt.NDArray[np.float64] | None = None
            immediate_frames: tuple[str, ...] = ()
            closed = False
            closed_after_failure = False
            stopped = False
            sleep_request: float | None = None
            last_error: str | None = None
            for call in message.tool_calls:
                result_text: str
                echo_text: str | None = None
                is_capture = self._images == "on_demand" and call.name == "take_pic"
                if not closed:
                    result = adapter.tools.execute(call.name, call.arguments, observation)
                    if is_capture:
                        closed = True
                        if result.error is not None:
                            result_text = result.error
                            failures += 1
                            last_error = result.error
                            closed_after_failure = True
                        elif result.capture == ():
                            result_text = "no camera images are available in this observation"
                            rejections += 1
                            if rejections > 1:
                                failures += 1
                                last_error = result_text
                            closed_after_failure = True
                        else:
                            requested = (
                                tuple(observation.images)
                                if result.capture is None
                                else _unique_names(result.capture)
                            )
                            # Exclude cameras from self._revealed if their image-bearing message
                            # was evicted by image_horizon
                            if self._image_horizon is not None:
                                active_camera_names: set[str] = set()
                                for msg in outgoing:
                                    content_list = msg.get("content")
                                    if isinstance(content_list, list):
                                        for part in content_list:
                                            if (
                                                isinstance(part, dict)
                                                and part.get("type") == "text"
                                            ):
                                                text = part.get("text", "")
                                                # The label is written with !r, and
                                                # repr() uses double quotes for a
                                                # name holding an apostrophe, so
                                                # accept whichever quote it chose.
                                                start = len(_CAMERA_LABEL_PREFIX) + 1
                                                quote = text[start - 1 : start]
                                                if (
                                                    text.startswith(_CAMERA_LABEL_PREFIX)
                                                    and quote in ("'", '"')
                                                    and (end := text.find(quote, start)) != -1
                                                ):
                                                    active_camera_names.add(text[start:end])
                                self._revealed.intersection_update(active_camera_names)

                            skipped = tuple(name for name in requested if name in self._revealed)
                            immediate_frames = tuple(
                                name for name in requested if name not in self._revealed
                            )
                            if immediate_frames:
                                self._revealed.update(immediate_frames)
                                result_text = (
                                    f"captured {len(immediate_frames)} frame(s): "
                                    f"{_quoted_names(immediate_frames)}"
                                )
                                if skipped:
                                    result_text += f" (already shown: {_quoted_names(skipped)})"
                                failures = 0
                                echo_text = f"captured {len(immediate_frames)} frame(s)"
                            else:
                                result_text = (
                                    "already shown for this observation: "
                                    f"{_quoted_names(skipped)}; the view cannot change until "
                                    "the robot moves"
                                )
                                rejections += 1
                                if rejections > 1:
                                    failures += 1
                                    last_error = result_text
                                closed_after_failure = True
                    else:
                        if result.error is not None:
                            result_text = result.error
                            failures += 1
                            last_error = result.error
                            closed = True
                            closed_after_failure = True
                        else:
                            result_text = result.note
                            if result.chunk is not None:
                                chunk = result.chunk
                                target = result.target
                                sleep_request = result.sleep
                                stopped = chunk.terminal is not None
                                if stopped:
                                    # A terminal tool may stop without a hold action;
                                    # only an action can carry hindsight.
                                    self._hindsight = (
                                        chunk.actions[0].meta.get("stop_hindsight")
                                        if chunk.actions
                                        else None
                                    )
                                closed = True
                elif is_capture and chunk is not None and not stopped and self._pending is None:
                    # The closed-state exception validates only the capture
                    # that may ride behind a motion. A failed validation keeps
                    # the queue slot open for a later call in this same turn.
                    result = adapter.tools.execute(call.name, call.arguments, observation)
                    if result.error is not None:
                        result_text = result.error
                    elif result.capture == ():
                        result_text = "no camera images are available in this observation"
                    else:
                        self._pending = _PendingCapture(requested=result.capture)
                        result_text = (
                            "queued: frames arrive with the next observation, "
                            "after the motion plays"
                        )
                        requested = (
                            tuple(observation.images) if result.capture is None else result.capture
                        )
                        echo_text = f"queued capture: {_quoted_names(requested)}"
                elif is_capture and chunk is not None and stopped:
                    result_text = "ignored: the trial ends with this call"
                elif closed_after_failure:
                    result_text = "ignored: an earlier call in this turn failed"
                else:
                    result_text = "ignored: one tool call per turn"

                self._messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result_text}
                )
                self._echo(f"[agent] -- {echo_text or result_text}")

            if immediate_frames:
                self._messages.append(
                    {
                        "role": "user",
                        "content": _image_parts(
                            observation,
                            reveal=immediate_frames,
                            depth=depth,
                        ),
                    }
                )
            if chunk is not None:
                if sleep_request is not None:
                    issued = observation.extra.get("env_step")
                    self._pending_sleep = _PendingSleep(
                        seconds=sleep_request,
                        before=_thermal_status(observation),
                        issued_step=issued if isinstance(issued, int) else None,
                        steps=len(chunk),
                    )
                elif not stopped:
                    # Narrated with the next observation in every image mode:
                    # how much played and how far the readback sits from the
                    # target, so a short move never passes silently.
                    self._pending_motion = _PendingMotion(
                        issued_step=observation.extra.get("env_step"),
                        chunk_len=len(chunk),
                        target=target,
                    )
                return chunk
            if failures >= _MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(
                    f"LLM tool calls kept failing; last error: {last_error or 'unknown'}"
                )

    # -- IR+ (toolset=plus) ---------------------------------------------------------

    def _plus_library(self, adapter: ToolAdapter, plus: PlusTools) -> ToolLibrary:
        """IR+'s tools, then termination and contributed tools (not the core move tools)."""
        core = set(adapter.control.library.names)
        return plus.library + ToolLibrary(tool for tool in adapter.tools if tool.name not in core)

    def _act_plus(
        self, adapter: ToolAdapter, plus: PlusTools, observation: Observation
    ) -> ActionChunk:
        """IR+'s loop: run a turn's calls in order, one chunk per motion, then ask the model again.

        A motion's tool result is written when the next observation shows how it
        played; ``state`` and ``look`` answer from the observation at their place
        in the turn, and ``look``'s frames go out with the turn's next observation.
        The model sees a new observation only once every call of its turn has run.
        """
        plus.observe(observation)
        tools = self._plus_library(adapter, plus)
        depth = resolve_depth(observation) if self._depth == "render" else {}
        turn = self._plus_turn
        if turn is not None:
            chunk = self._plus_continue(turn, tools, observation, depth)
            if chunk is not None:
                return chunk
        frames = turn.frames if turn is not None and turn.frames else []
        self._plus_turn = None
        content = _observation_content(
            observation,
            self._state_labels,
            max_steps=self._max_steps,
            depth=depth,
            setpoint_lines=adapter.control.setpoint_lines(observation),
            wall_s=None if self._trial_started is None else self._clock() - self._trial_started,
        )
        self._messages.append({"role": "user", "content": content + frames})
        step_label = _step_label(observation, self._max_steps)
        state_summary = " | ".join(state_lines(observation, self._state_labels))
        self._echo(f"[agent] >> {step_label or 'observation'}: {state_summary}")
        failures = 0
        while True:
            if self._calls_used >= self._max_llm_calls:
                return self._forced_give_up(adapter, observation, "LLM call budget exhausted")
            outgoing = self._messages
            if self._image_horizon is not None:
                outgoing = _evicted_view(
                    self._messages,
                    self._image_horizon,
                    mark_anchor=isinstance(self._client, (AnthropicClient, ResponsesClient)),
                )
            try:
                message = self._client.complete(
                    outgoing,
                    tools.schemas(),
                    temperature=self._temperature,
                    reasoning_effort=self._effort,
                )
            except ContentFilteredError as exc:
                self._calls_used += 1
                return self._forced_give_up(adapter, observation, str(exc))
            self._calls_used += 1
            if message.usage is not None:
                for key, value in message.usage.items():
                    self._usage_totals[key] = self._usage_totals.get(key, 0) + value
            raw_message = message.raw()
            self._messages.append(raw_message)
            content_text = raw_message.get("content")
            if isinstance(content_text, str) and content_text:
                self._echo(f"[agent] << {content_text}")
            for tool_call in message.tool_calls:
                self._echo(f"[agent] << tool_call {tool_call.name}({tool_call.arguments})")
            if not message.tool_calls:
                failures += 1
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(f"LLM produced no tool call in {failures} consecutive turns")
                self._messages.append({"role": "user", "content": _PLUS_NUDGE})
                continue
            calls = [_PlusCall(c.id, c.name, c.arguments) for c in message.tool_calls]
            turn = _PlusTurn(calls=calls, frames=[])
            self._plus_turn = turn
            chunk = self._plus_continue(turn, tools, observation, depth)
            if chunk is not None:
                return chunk
            # The turn moved nothing (state, look, or a failed call): show what it
            # asked for and ask again, without a new observation.
            self._plus_turn = None
            failed = turn.skip is not None and turn.skip.startswith("an earlier call")
            failures = failures + 1 if failed else 0
            if failures >= _MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("LLM tool calls kept failing in IR+ turns")
            follow = [
                {"type": "text", "text": "The turn moved nothing; the observation is unchanged."}
            ]
            self._messages.append({"role": "user", "content": follow + (turn.frames or [])})

    def _plus_continue(
        self,
        turn: _PlusTurn,
        tools: ToolLibrary,
        observation: Observation,
        depth: Mapping[str, Any],
    ) -> ActionChunk | None:
        """Finish the call whose motion just played, then run the turn's next calls.

        A ``sequence`` call is replaced by its steps, which run as separate calls
        would and report together. Returns the next motion's chunk, or ``None``
        once every call has run.
        """
        if turn.in_flight is not None:
            call, report = turn.in_flight
            turn.in_flight = None
            self._plus_report(call, report(observation))
        while turn.calls:
            call = turn.calls.pop(0)
            if turn.skip is not None:
                self._plus_report(call, f"skipped: {turn.skip}")
                continue
            if call.name == "sequence" and call.sequence is None:
                steps = self._plus_sequence_steps(call.arguments)
                if isinstance(steps, str):
                    turn.skip = "an earlier call in this turn failed"
                    self._plus_report(call, steps)
                    continue
                sequence = _PlusSequence(call.id, len(steps), [])
                turn.calls[:0] = [
                    _PlusCall(f"{call.id}#{number}", name, arguments, sequence, number)
                    for number, (name, arguments) in enumerate(steps, start=1)
                ]
                continue
            result = tools.execute(call.name, call.arguments, observation)
            if result.error is not None:
                turn.skip = "an earlier call in this turn failed"
                self._plus_report(call, result.error)
                continue
            if call.name == "look":
                names = _unique_names(result.capture or ())
                parts = _image_parts(observation, reveal=names, depth=depth)
                if parts:
                    where = _step_label(observation) or "this point in the turn"
                    assert turn.frames is not None
                    turn.frames += [{"type": "text", "text": f"From look at {where}:"}, *parts]
                    self._plus_report(call, f"captured {_quoted_names(names)}; the frames follow")
                else:
                    self._plus_report(call, "no camera images are available in this observation")
                continue
            chunk = result.chunk
            if chunk is None:
                self._plus_report(call, result.note)
                continue
            if chunk.terminal is not None:
                self._hindsight = (
                    chunk.actions[0].meta.get("stop_hindsight") if chunk.actions else None
                )
                self._plus_report(call, result.note)
                for rest in turn.calls:
                    self._plus_report(rest, "skipped: the trial ends with an earlier call")
                turn.calls.clear()
                self._plus_turn = None
                return chunk
            assert self._plus is not None
            taken = self._plus.take_report()
            fallback = result.note or "moved"
            turn.in_flight = (call, taken if taken is not None else _constant(fallback))
            self._echo(f"[agent] -- {result.note}")
            return chunk
        return None

    def _plus_sequence_steps(self, arguments: str) -> list[tuple[str, str]] | str:
        """Decode a ``sequence`` call's arguments into its steps, or an error to report."""
        assert self._plus is not None
        try:
            decoded = json.loads(arguments)
        except (TypeError, ValueError):
            return "arguments for sequence are not valid JSON"
        if not isinstance(decoded, dict):
            return "arguments for sequence must be a JSON object"
        return self._plus.sequence_steps(decoded)

    def _plus_report(self, call: _PlusCall, text: str) -> None:
        """Answer a call; a sequence's steps are gathered and answered together after the last."""
        sequence = call.sequence
        if sequence is None:
            self._plus_result(call.id, text)
            return
        line = f"{call.number}. {call.name}: {text}"
        sequence.lines.append(line)
        self._echo(f"[agent] -- sequence {line}")
        if len(sequence.lines) == sequence.size:
            self._messages.append(
                {
                    "role": "tool",
                    "tool_call_id": sequence.call_id,
                    "content": "\n".join(sequence.lines),
                }
            )

    def _plus_result(self, call_id: str, text: str) -> None:
        self._messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
        self._echo(f"[agent] -- {text}")

    def _forced_give_up(
        self, adapter: ToolAdapter, observation: Observation, why: str
    ) -> ActionChunk:
        # Echoed but never appended to _messages: the synthetic call is not
        # model output, so it stays out of the transcript.
        self._echo(f"[agent] -- {why}; forcing give_up")
        result = adapter.tools.execute("give_up", json.dumps({"reason": why}), observation)
        if result.chunk is None:  # pragma: no cover - synthetic stop is structurally valid
            raise RuntimeError(f"forced give_up failed: {result.error}")
        return result.chunk

    def _motion_narration(
        self,
        motion: _PendingMotion,
        observation: Observation,
        *,
        with_frames: bool,
    ) -> str:
        """Describe how much of the last move played and the readback's offset from its target."""
        arriving_step = observation.extra.get("env_step")
        if (
            isinstance(motion.issued_step, int)
            and isinstance(arriving_step, int)
            and (advanced := arriving_step - motion.issued_step) > 0
        ):
            if advanced >= motion.chunk_len:
                narration = (
                    f"The motion finished playing ({motion.chunk_len} of {motion.chunk_len} steps)."
                )
            else:
                narration = (
                    f"The motion played {advanced} of {motion.chunk_len} steps before "
                    "this observation; it did not run to the end."
                )
        elif with_frames:
            narration = "These frames follow the motion."
        else:
            narration = "This observation follows the motion."

        adapter = self._adapter
        if motion.target is not None and adapter is not None:
            residual = adapter.control.residual(motion.target, observation)
            if residual is not None:
                label, magnitude = residual
                if magnitude > _TARGET_REACHED_TOLERANCE:
                    narration += (
                        " Largest remaining offset from the requested target is "
                        f"{magnitude:.4g} on {label}."
                    )
                else:
                    narration += " Target reached."
        return narration + _replan_note(observation)

    def _echo(self, text: str) -> None:
        if self._transcript_echo:
            print(text, file=sys.stderr, flush=True)


def _step_label(observation: Observation, max_steps: int | None = None) -> str:
    """Shared prompt/echo step gate: "step {n}" (or "step {n}/{max_steps}"), else ""."""
    step = observation.extra.get("env_step")
    if not isinstance(step, int):
        return ""
    if max_steps is not None:
        return f"step {step}/{max_steps}"
    return f"step {step}"


def _thermal_status(observation: Observation) -> _ThermalStatus | None:
    """Reduce ``extra["motor_temps"]`` to each arm's hottest reading, or ``None``.

    A report without a numeric limit or arm map is treated as absent.
    """
    report = observation.extra.get("motor_temps")
    if not isinstance(report, Mapping):
        return None
    limit = report.get("limit")
    margin = report.get("warn_margin", 0.0)
    reported = report.get("arms")
    if (
        isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not isinstance(reported, Mapping)
    ):
        return None
    hottest: dict[str, tuple[str, float]] = {}
    for name, entry in reported.items():
        if not isinstance(entry, Mapping):
            continue
        label = entry.get("hottest")
        celsius = entry.get("celsius")
        if (
            isinstance(label, str)
            and not isinstance(celsius, bool)
            and isinstance(celsius, (int, float))
        ):
            hottest[str(name)] = (label, float(celsius))
    return _ThermalStatus(limit=float(limit), margin=float(margin), hottest=hottest)


def _sleep_narration(
    slept: _PendingSleep, after: _ThermalStatus | None, observation: Observation
) -> str:
    """Describe a sleep, how much of it played, and the hottest motors before and after."""
    arriving = observation.extra.get("env_step")
    played = (
        arriving - slept.issued_step
        if isinstance(arriving, int) and isinstance(slept.issued_step, int)
        else None
    )
    if played is not None and slept.steps is not None and 0 < played < slept.steps:
        narration = (
            f"Slept {played} of {slept.steps} steps of the requested {slept.seconds:g} s "
            "holding the setpoint; it did not run to the end."
        )
    else:
        narration = f"Slept {slept.seconds:g} s holding the setpoint."
    before = slept.before.text() if slept.before is not None else ""
    now = after.text() if after is not None else ""
    if before and now:
        narration += f" Hottest motors: {before} before, {now} now."
    return narration + _replan_note(observation)


def _replan_note(observation: Observation) -> str:
    """The sentence telling the model a replan trigger cut the last chunk short, or ""."""
    replan = observation.extra.get("replan")
    if isinstance(replan, Mapping) and isinstance(replan.get("reason"), str):
        return f" The motion was cut short to look again: {replan['reason']}."
    return ""


def _observation_content(
    observation: Observation,
    state_labels: tuple[str, tuple[str, ...]] | None = None,
    *,
    max_steps: int | None = None,
    reveal: tuple[str, ...] | None = None,
    narration: str | None = None,
    depth: Mapping[str, Any] | None = None,
    setpoint_lines: Sequence[str] = (),
    wall_s: float | None = None,
) -> list[dict[str, Any]]:
    """State as readable text plus camera frames as inline PNG data URLs.

    ``setpoint_lines`` (from ``ControlTools.setpoint_lines``) follow the state
    lines so the readback and the setpoint it is compared against sit
    together. ``wall_s`` is the wall-clock time since the trial began; it
    follows the step budget so the model can pace motion against real time.
    """
    lines = ["Current observation."]
    if observation.instruction:
        lines.append(f"Instruction: {observation.instruction}")
    step = observation.extra.get("env_step")
    if isinstance(step, int) and max_steps is not None:
        remaining = max_steps - step
        lines.append(f"Step budget: step {step}/{max_steps} ({remaining} env steps remaining).")
    if wall_s is not None:
        lines.append(f"Wall clock: {max(0.0, wall_s):.0f} s since the trial began.")
    lines.extend(observation_lines(observation, state_labels, setpoint_lines))
    if narration is not None:
        lines.append(narration)
    parts: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]
    parts.extend(_image_parts(observation, reveal=reveal, depth=depth))
    return parts


def _image_parts(
    observation: Observation,
    *,
    reveal: tuple[str, ...] | None = None,
    depth: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build frame labels and payloads without changing the report's label join key."""
    parts: list[dict[str, Any]] = []
    step_label = _step_label(observation)
    suffix = f" ({step_label})" if step_label else ""
    names = tuple(observation.images) if reveal is None else reveal
    for name in names:
        image = observation.images.get(name)
        if image is None:
            continue
        parts.append({"type": "text", "text": f"{_CAMERA_LABEL_PREFIX}{name!r}{suffix}:"})
        parts.append({"type": "image_url", "image_url": {"url": png_data_url(image)}})
        if depth is not None and name in depth:
            parts.extend(depth_parts(name, depth[name], step_label))
    return parts


def _quoted_names(names: tuple[str, ...]) -> str:
    """Render camera names in stable request order for model-facing narration."""
    return ", ".join(repr(name) for name in names)


def _unique_names(names: tuple[str, ...]) -> tuple[str, ...]:
    """Deduplicate requested cameras without changing their first-seen order."""
    return tuple(dict.fromkeys(names))


def agent_policy(**kwargs: Any) -> LLMAgentPolicy:
    """Factory the Inspect Robots registry calls (entry point ``agent``).

    Accepts the same keyword arguments as
    [`LLMAgentPolicy`][inspect_robots_agent.policy.LLMAgentPolicy]; the CLI
    forwards ``-P key=value`` pairs here.
    """
    return LLMAgentPolicy(**kwargs)


def _constant(text: str) -> Callable[[Observation], str]:
    """A report that says ``text`` whatever the observation."""
    return lambda _: text
