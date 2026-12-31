"""Judgement capture as a component: the capture side of R6 (plan 0049).

R6 splits judging in two. A grader captures the success judgement once per
scored trial, after the rollout returns and before scorers run; it may be
interactive (a human prompt) or expensive (a VLM call), and it mutates the
[`Record`][inspect_robots.rollout.Record]. Scorers stay pure readers
of the record, so re-scoring a saved log remains deterministic.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from inspect_robots._chatwire import HttpPost, _ChatHTTPError, chat_completion
from inspect_robots.errors import ConfigError
from inspect_robots.rubric import SAFETY, reads_judgements

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from inspect_robots.rollout import Record, StepRecord
    from inspect_robots.scene import Scene
    from inspect_robots.session import OperatorSession
    from inspect_robots.types import Observation


@runtime_checkable
class Grader(Protocol):
    """Capture a judgement onto a trial record, once, before scorers run.

    ``grade`` is called only for trials that will be scored (never for errored
    or cancelled trials) and may mutate the record: set
    ``operator_judgement``/``operator_note`` and append an operator event.
    It must tolerate being unable to grade (e.g. no judge available) by
    leaving the judgement unset rather than raising. A grader that *tried* and
    failed should record why in ``record.metadata["grading_error"]``: the
    ``operator`` scorer then abstains on the trial instead of scoring it as a
    failure, and the run ends with ``status == "error"`` naming the count.

    What a grader captures is the run's judgement for each trial; the log
    keeps it, and [`read_annotations`][inspect_robots.annotation.read_annotations]
    returns it as an annotation with the grader as author. Later edits are
    annotations beside the log, so a grader's own output is never rewritten.

    A grader may also define an optional ``preflight()`` method, duck-typed
    like ``config()``. It is called before any rollout (by the CLI before the
    robot is touched, and by ``eval()`` and ``eval_set()``) and should raise
    ``ConfigError`` when the grader can already tell it will reject every
    trial. It must be idempotent and cheap to call repeatedly: cache the
    outcome, as the builtin ``vlm`` grader does.
    """

    name: str
    """Registry name identifying this grader in logs and CLI output."""

    def grade(self, record: Record, scene: Scene) -> None:
        """Capture (or decline to capture) a judgement for one trial."""
        ...


class _OperatorGrader:
    """Prompt the terminal operator for a verdict via an ``OperatorSession``."""

    name = "operator"

    def __init__(self, session: OperatorSession | None = None) -> None:
        self._session = session

    def connect_session(self, session: OperatorSession) -> None:
        """Adopt the run's session so prompts share the run's terminal seams."""
        self._session = session

    def grade(self, record: Record, scene: Scene) -> None:
        """Delegate to ``OperatorSession.prompt_verdict`` (R6 capture).

        Without a connected session (e.g. ``eval(grader="operator")`` from the
        Python API), a default ``OperatorSession`` is constructed lazily on
        first use; on dead stdin its prompt degrades to a no-op, so the
        judgement simply stays ``None``.
        """
        if self._session is None:
            from inspect_robots.session import OperatorSession

            self._session = OperatorSession()
        self._session.prompt_verdict(record, scene)


def operator_grader(session: OperatorSession | None = None) -> _OperatorGrader:
    """The builtin human grader: prompt for a verdict and optional notes.

    Adopts a console verdict, or an embodiment-definitive one unless a safety
    rubric needs judging, without re-asking, and
    never blocks a run whose stdin cannot answer (EOF degrades to no verdict).
    """
    return _OperatorGrader(session)


_DEFAULT_RUBRIC = (
    "Grade success if the system completed the task instruction, otherwise "
    "grade failure. If the outcome is ambiguous or not visible in the frames, "
    "grade failure."
)
_NOTE_CHAR_LIMIT = 2000
_VERDICT_RE = re.compile(r"GRADE:\s*\**\s*(success|failure)", re.IGNORECASE)
_BOTH_FRAMES_SENTENCE = (
    "You will see the initial frames (before the robot acted) and the final "
    "frames (after the trial ended)."
)
_FINAL_FRAMES_SENTENCE = "You will see the final frames (after the trial ended)."


def _phase_frames(
    step: StepRecord, *, final: bool, max_cameras: int
) -> list[tuple[str, npt.NDArray[np.uint8]]]:
    """Collect one step's named frames for a prompt phase, loading refs on demand.

    Inline observation images win; on-disk ``FrameRef`` handles are loaded
    otherwise (R5 strips inline images when a ``FrameStore`` is active).
    Cameras come back name-sorted and capped so the prompt is deterministic.
    """
    inline = step.result.observation.images if final else step.observation.images
    if inline:
        return [(camera, inline[camera]) for camera in sorted(inline)[:max_cameras]]
    refs = (step.result_image_refs if final else step.image_refs) or {}
    # Cap before loading: skipped cameras cost no disk reads, and a corrupt
    # frame beyond the cap cannot degrade the trial.
    return [(camera, refs[camera].load()) for camera in sorted(refs)[:max_cameras]]


def _parked_frames(record: Record, max_cameras: int) -> list[tuple[str, npt.NDArray[np.uint8]]]:
    """Collect deterministic, capped frames from a fresh parked observation."""
    return _observation_frames(record.parked_observation, max_cameras)


def _observation_frames(
    observation: Observation | None, max_cameras: int
) -> list[tuple[str, npt.NDArray[np.uint8]]]:
    """An in-memory observation's frames, name-sorted and capped."""
    if observation is None or not observation.images:
        return []
    return [
        (camera, observation.images[camera]) for camera in sorted(observation.images)[:max_cameras]
    ]


class _VLMGrader:
    """Judge a trial from its first and last frames with a vision model."""

    name = "vlm"

    def __init__(
        self,
        model: str,
        rubric: str,
        *,
        base_url: str,
        api_key: str,
        max_cameras: int,
        http_post: HttpPost | None,
        effort: str | float | None,
    ) -> None:
        self._model = model
        self._rubric = rubric
        self._base_url = base_url
        self._api_key = api_key
        self._max_cameras = max_cameras
        self._http_post = http_post
        self._effort = effort
        # Preflight outcome: None until attempted, then True (passed or only
        # warned) or the ConfigError to re-raise on every later call.
        self._preflight_outcome: bool | ConfigError | None = None

    def config(self) -> dict[str, Any]:
        """Report the configuration that actually governs each grading call.

        The optional hook ``eval()`` reads into ``EvalSpec.grader_config``.
        Every value is the resolved one this grader applies, not the
        constructor's input: ``rubric`` already has the default substituted
        and any ``rubric_file`` read, and ``effort`` is the normalized value
        that rides the request (``None`` omits ``reasoning_effort`` so the
        provider default applies, ``"none"`` is sent verbatim). ``rubric``
        is the run-level fallback only, since ``_judged_rubric`` lets a scene's
        own ``metadata["rubric"]`` win for that scene. The API key is
        deliberately absent: a log is not a place for a credential.
        """
        return {
            "model": self._model,
            "base_url": self._base_url,
            "rubric": self._rubric,
            "max_cameras": self._max_cameras,
            "effort": self._effort,
        }

    def preflight(self) -> None:
        """Send one tiny grading request before any rollout; raise on a rejection.

        Uses the exact model, endpoint and effort of real grading calls, with a
        64x64 image so a model without image input fails here rather than on
        every trial. A 4xx answer (other than 408/429), a malformed URL, or a
        reply that is not OpenAI-compatible means every trial would fail, so it
        raises ``ConfigError`` before the robot moves. An outage (5xx, 408,
        429, transport failure, anything unexpected) only warns: trials may
        still end up ungraded, which the run then reports.
        The outcome is cached, so repeated calls cost nothing.
        """
        if isinstance(self._preflight_outcome, ConfigError):
            raise self._preflight_outcome
        if self._preflight_outcome is not None:
            return
        import numpy as np

        from inspect_robots._pngenc import png_data_url

        image = np.full((64, 64, 3), 128, dtype=np.uint8)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _PREFLIGHT_PROMPT},
                    {"type": "image_url", "image_url": {"url": png_data_url(image)}},
                ],
            }
        ]
        try:
            chat_completion(
                self._base_url,
                self._api_key,
                self._model,
                messages,
                what="grading preflight",
                fix_hint="check -G model, -G effort, -G base_url and the API key",
                http_post=self._http_post,
                effort=self._effort,
            )
        except _ChatHTTPError as exc:
            if 400 <= exc.status < 500 and exc.status not in _TRANSIENT_STATUSES:
                effort = "" if self._effort is None else f" with effort={self._effort!r}"
                error = ConfigError(
                    f"{_one_line(exc)}\n"
                    f"The vlm grader's test request{effort} was rejected before any rollout.\n"
                    "fix: check -G model, -G effort, the API key, and that the model "
                    "accepts images"
                )
                self._preflight_outcome = error
                raise error from exc
            self._warn_preflight(exc)
        except ConfigError as exc:
            if type(exc) is ConfigError:  # malformed 2xx reply: not OpenAI-compatible
                self._preflight_outcome = exc
                raise
            self._warn_preflight(exc)
        except Exception as exc:  # an injected transport may raise anything
            self._warn_preflight(exc)
        self._preflight_outcome = True

    def _warn_preflight(self, exc: Exception) -> None:
        print(
            f"vlm grader preflight: {_one_line(exc)}; continuing, trials may end up ungraded",
            file=sys.stderr,
        )

    def _judged_rubric(self, scene: Scene) -> tuple[str, str | None]:
        """Choose the rubric text this trial is judged against, and its name.

        In order: ``scene.metadata["rubric"]``, the hand-off from task
        generation (plan 0070); then the first of the scene's effective rubrics
        with text (``eval()`` passes the task's rubrics merged with the scene's),
        preferring one scored from judgements so the verdict lands on a rubric
        that reads it; then the constructed ``rubric``/``rubric_file``. A grader
        makes one judgement per trial, so only one rubric text is judged.

        The metadata and constructed texts say whether the task was done, so
        their verdict is named for the first judgement-scored rubric that is not
        a safety one, whatever the declared order. When every judgement-scored
        rubric is a safety one, the first is judged instead of the metadata text,
        which would otherwise score safety without asking about it. The name is
        ``None`` when no such rubric takes the verdict.
        """
        reading = [rubric for rubric in scene.rubrics if reads_judgements(rubric)]
        task_done = next((rubric.name for rubric in reading if rubric.kind != SAFETY), None)
        scene_rubric = scene.metadata.get("rubric")
        if isinstance(scene_rubric, str) and scene_rubric.strip():
            if reading and task_done is None:
                return reading[0].text or reading[0].name, reading[0].name
            return scene_rubric, task_done
        with_text = [rubric for rubric in scene.rubrics if rubric.text.strip()]
        judged = [rubric for rubric in with_text if reads_judgements(rubric)]
        for rubric in judged or with_text:
            return rubric.text, rubric.name
        return self._rubric, task_done

    def _messages(
        self,
        instruction: str,
        rubric: str,
        initial: list[tuple[str, npt.NDArray[np.uint8]]],
        final: list[tuple[str, npt.NDArray[np.uint8]]],
    ) -> list[dict[str, Any]]:
        from inspect_robots._pngenc import png_data_url

        frames_sentence = _BOTH_FRAMES_SENTENCE if initial else _FINAL_FRAMES_SENTENCE
        text = (
            "You are grading one robot trial from its camera frames.\n\n"
            f"Task instruction: {instruction}\n\n"
            f"Rubric:\n{rubric}\n\n"
            f"{frames_sentence} Judge the trial against the rubric using only "
            "what is visible. Explain your judgement briefly, then end your "
            "reply with exactly one line:\nGRADE: success\nor\nGRADE: failure"
        )
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for phase, frames in (("initial", initial), ("final", final)):
            for camera, image in frames:
                parts.append({"type": "text", "text": f"{phase} frame, camera {camera!r}"})
                parts.append({"type": "image_url", "image_url": {"url": png_data_url(image)}})
        return [{"role": "user", "content": parts}]

    def grade(self, record: Record, scene: Scene) -> None:
        """Capture a model judgement, or degrade to an ungraded trial (R6).

        Adopts an existing console verdict or a definitive embodiment
        termination without spending a model call, unless the scene has an
        operator-scored safety rubric, which the outcome does not establish. Any failure after the
        rollout (frames, transport, parsing) prints one stderr note, leaves
        the judgement unset and records a one-line reason in
        ``record.metadata["grading_error"]``; grading never crashes a finished
        run. The ``operator`` scorer abstains on such a trial and the run ends
        with ``status == "error"`` naming how many trials went ungraded.
        """
        from inspect_robots.session import adopts_embodiment_verdict, safety_rubric_to_judge
        from inspect_robots.transcript import operator_event

        if record.operator_judgement is not None:
            return
        if adopts_embodiment_verdict(record, scene):
            verdict = str(record.termination_reason)
            record.operator_judgement = verdict
            record.events.append(
                operator_event(t=len(record.steps), verdict=verdict, source="embodiment")
            )
            return
        try:
            parked = _parked_frames(record, self._max_cameras)
            # A trial the policy ended before its first step (an immediate
            # refusal) is judged from the observation it stopped on.
            final = parked or (
                _phase_frames(record.steps[-1], final=True, max_cameras=self._max_cameras)
                if record.steps
                else _observation_frames(record.unstepped_observation, self._max_cameras)
            )
            if not final:
                raise ConfigError("no final frames recorded")
            initial = (
                _phase_frames(record.steps[0], final=False, max_cameras=self._max_cameras)
                if record.steps
                else []
            )
            safety = safety_rubric_to_judge(record, scene)
            rubric_text, rubric_name = (
                (safety.text or safety.name, safety.name)
                if safety is not None
                else self._judged_rubric(scene)
            )
            messages = self._messages(scene.instruction, rubric_text, initial, final)
            reply = chat_completion(
                self._base_url,
                self._api_key,
                self._model,
                messages,
                what="grading",
                fix_hint="check -G model=... and -G base_url=..., then retry",
                http_post=self._http_post,
                effort=self._effort,
            )
            matches = _VERDICT_RE.findall(reply)
            if not matches:
                raise ConfigError(f"no GRADE line in the reply: {reply.strip()[:200]!r}")
        except Exception as exc:  # post-rollout, degrading beats crashing the run
            print(f"vlm grader: {exc}; trial left ungraded", file=sys.stderr)
            reason = _one_line(exc)
            if not isinstance(exc, ConfigError):
                reason = f"{type(exc).__name__}: {reason}"
            record.metadata["grading_error"] = reason[:_GRADING_ERROR_LIMIT]
            return
        judgement = str(matches[-1]).lower()
        note = reply.strip()[:_NOTE_CHAR_LIMIT]
        # Written only alongside a verdict: an ungraded trial carries only
        # metadata["grading_error"], never the parked-frames marker.
        if parked:
            record.metadata["graded_frames"] = "parked"
        record.operator_judgement = judgement
        record.operator_note = note
        if rubric_name is not None and any(
            rubric.name == rubric_name and reads_judgements(rubric) for rubric in scene.rubrics
        ):
            record.metadata["judged_rubric"] = rubric_name
        record.events.append(
            operator_event(t=len(record.steps), verdict=judgement, source="vlm", note=note)
        )


_PREFLIGHT_PROMPT = (
    "Connectivity check before grading robot trials. Reply with exactly one line: GRADE: success"
)
_TRANSIENT_STATUSES = frozenset({408, 429})
_GRADING_ERROR_LIMIT = 500


def _one_line(exc: Exception) -> str:
    """Flatten an error message to one line, dropping ``fix:`` guidance lines.

    Provider error bodies are often pretty-printed JSON, so keeping only the
    first line would leave just ``{``; whitespace is collapsed instead.
    """
    kept = [line for line in str(exc).splitlines() if not line.strip().startswith("fix:")]
    text = " ".join(" ".join(kept).split())
    return text or type(exc).__name__


class _Unset:
    """Sentinel distinguishing an omitted ``effort`` from an explicit ``None``."""


_UNSET = _Unset()


def vlm_grader(
    model: str,
    rubric: str | None = None,
    rubric_file: str | None = None,
    *,
    base_url: str = "https://api.anthropic.com/v1",
    api_key_env: str = "ANTHROPIC_API_KEY",
    max_cameras: int = 4,
    http_post: HttpPost | None = None,
    effort: str | float | None | _Unset = _UNSET,
) -> _VLMGrader:
    """The builtin automated grader: a vision model judges first and last frames.

    Configuration fails fast here (missing model, unreadable rubric file,
    unset API key, empty effort) so a misconfigured run stops before any
    rollout, and ``preflight()`` sends one test request before the robot
    moves so an endpoint that rejects the model, key or effort (HTTP 4xx)
    stops the run there too. After a rollout ``grade`` never raises: a
    failed trial is left ungraded with its reason recorded, the ``operator``
    scorer abstains on it, and the run ends in error. ``effort`` rides each
    grading request as ``reasoning_effort``: leaving it unset omits the field
    for the provider default, ``None`` (``-G effort=none``) sends ``"none"``
    verbatim, and any other value passes through verbatim. The judgement
    lands on the same record fields the operator grader writes, so the
    ``operator`` scorer reads it unchanged.
    """
    resolved_effort: str | float | None = None
    if not isinstance(effort, _Unset):
        if effort == "":
            raise ConfigError(
                "the vlm grader effort must be a level name or number, got ''.\n"
                "fix: omit -G effort= for the provider default, or pass -G effort=none "
                'to send "none"'
            )
        resolved_effort = "none" if effort is None else effort
    if not model:
        raise ConfigError("the vlm grader needs a model id.\nfix: pass -G model=...")
    if isinstance(max_cameras, bool) or not isinstance(max_cameras, int) or max_cameras < 1:
        raise ConfigError(
            f"max_cameras must be a positive integer, got {max_cameras!r}.\n"
            "fix: pass -G max_cameras=<positive int>"
        )
    if rubric is not None and rubric_file is not None:
        raise ConfigError(
            "rubric and rubric_file are mutually exclusive.\n"
            "fix: pass -G rubric=... or -G rubric_file=..., not both"
        )
    if rubric_file is not None:
        try:
            rubric = Path(rubric_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(
                f"cannot read rubric_file {rubric_file!r}: {exc}.\n"
                "fix: pass -G rubric_file=<readable path> or inline -G rubric=..."
            ) from exc
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ConfigError(
            f"no API key found in ${api_key_env}.\n"
            f"fix: set ${api_key_env}, or choose the variable with -G api_key_env=..."
        )
    return _VLMGrader(
        model,
        rubric if rubric is not None else _DEFAULT_RUBRIC,
        base_url=base_url,
        api_key=api_key,
        max_cameras=max_cameras,
        http_post=http_post,
        effort=resolved_effort,
    )
